"""
The 3D ViT-MAE family: nanobrain and walnut checkpoints.

Both save the same ViTMAE3D checkpoint and load it with `<package>.model.vit_mae_3d`: nanobrain
from the nanobrain repo, walnut (pretrained, or a Walnut+ clinical fine-tune) from its successor.
`src` is the source tree the checkpoint was trained with: the package is imported from there and
nowhere else.

The transform is the checkpoint's own transform and transform_cuda, run on CPU in the loader
workers with the precomputed brain mask. The dense embedding is the encoder's token of every
patch that touches the mask, on the model's own patch grid, zeros elsewhere.

walnut_legacy is the earlier public release (walnut-v0-1, medarc/walnut on the HF hub), a
different codebase: 8 mm patches on a 208x240x208 grid, with the resampling and the encoder from
brainmarks_smri.models.walnut, so the code path matches its brainmarks numbers.
"""

import importlib
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from dura.data import DATA_ROOT
from dura.models.base import ModelTransform, ModelWrapper
from dura.models.registry import register_model

MASKS_ROOT = DATA_ROOT / "brain_masks"


class WalnutTransform(ModelTransform):
    def __init__(self, model: nn.Module):
        self.model = model

    def __call__(self, img: nib.Nifti1Image) -> dict:
        brain_path = MASKS_ROOT / Path(img.get_filename()).relative_to(DATA_ROOT)
        sample = self.model.transform({"image": img, "brain_mask": nib.load(brain_path)})
        sample = self.model.transform_cuda(sample)
        return {
            "image": sample["image"].float(),
            "mask": sample["mask"].float(),
            "affine": torch.as_tensor(sample["affine"]).double().numpy(),
        }


class WalnutModelWrapper(ModelWrapper):
    def __init__(self, backbone: nn.Module, patchify3d):
        super().__init__()
        self.backbone = backbone
        self.patchify3d = patchify3d

    @torch.inference_mode()
    def dense_embed(
        self, images: Float[Tensor, "B X Y Z"], mask: Float[Tensor, "B X Y Z"]
    ) -> Float[Tensor, "B Gx Gy Gz D"]:
        m = self.backbone
        patch = m.patch_size[0]
        grid = [size // patch for size in m.grid_size]
        out = []
        for image, foreground in zip(images, mask):
            patches = self.patchify3d(image[None], patch)
            live = (self.patchify3d(foreground[None], patch) > 0).any(dim=2)[0]
            with (
                sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]),
                torch.autocast(image.device.type, dtype=torch.bfloat16, enabled=image.is_cuda),
            ):
                tokens = m.forward_encoder(patches[:, live], m.coord_grid[:, live])
            tokens = tokens[0, m.class_tokens :].float()
            dense = tokens.new_zeros(len(live), tokens.shape[-1])
            dense[live] = tokens
            out.append(dense.reshape(*grid, tokens.shape[-1]))
        return torch.stack(out)


def load(
    package: str, ckpt_path: str, src: str, random_weights: bool = False
) -> tuple[WalnutTransform, WalnutModelWrapper]:
    sys.path.insert(0, src)
    library = importlib.import_module(f"{package}.model")
    assert Path(library.__file__).is_relative_to(src), (
        f"{package} was imported from {library.__file__}, not from {src}"
    )
    model = library.vit_mae_3d(ckpt_path, random_weights=random_weights)
    return WalnutTransform(model), WalnutModelWrapper(model, library.patchify3d)


@register_model
def nanobrain(
    ckpt_path: str, src: str, seed: str | None = None
) -> tuple[WalnutTransform, WalnutModelWrapper]:
    """With a seed, the checkpoint's architecture with random init weights, as a no-pretraining
    baseline."""
    if seed is None:
        return load("nanobrain", ckpt_path, src)
    torch.manual_seed(int(seed))
    return load("nanobrain", ckpt_path, src, random_weights=True)


@register_model
def walnut(ckpt_path: str, src: str) -> tuple[WalnutTransform, WalnutModelWrapper]:
    return load("walnut", ckpt_path, src)


class LegacyWalnutTransform(ModelTransform):
    """Output: image [208 240 208] z-scored inside the brain mask, zero outside; the mask on the
    same grid; the grid's voxel -> world affine. Upstream's eval transform (RAS, 1 mm, centred,
    trilinear), with the precomputed brain mask."""

    def __init__(self, library):
        self.library = library

    def __call__(self, img: nib.Nifti1Image) -> dict:
        brain_path = MASKS_ROOT / Path(img.get_filename()).relative_to(DATA_ROOT)
        mask = np.asarray(nib.load(brain_path).dataobj) > 0
        image = nib.funcs.squeeze_image(nib.Nifti1Image(img.dataobj, img.affine, img.header))
        data = np.nan_to_num(image.get_fdata(dtype=np.float32))
        mask = mask.reshape(data.shape)
        input_affine = self.library.upstream_input_affine(image)
        # model input voxel -> image voxel
        sampling_affine = torch.from_numpy(np.linalg.inv(image.affine) @ input_affine)
        resample = self.library.resample
        volume = resample(torch.from_numpy(data), sampling_affine, mode="bilinear")
        live = resample(torch.from_numpy(mask).float(), sampling_affine, mode="nearest") > 0.5
        brain = volume[live]
        volume = torch.where(
            live, (volume - brain.mean()) / brain.std(correction=0).clamp_min(1e-6), 0.0
        )
        return {"image": volume, "mask": live, "affine": input_affine}


class LegacyWalnutModelWrapper(ModelWrapper):
    def __init__(self, encoder: nn.Module, grid_size: tuple[int, int, int]):
        super().__init__()
        self.encoder = encoder
        self.grid_size = grid_size
        self.requires_grad_(False)
        self.eval()

    def dense_embed(
        self, images: Float[Tensor, "B X Y Z"], mask: Float[Tensor, "B X Y Z"]
    ) -> Float[Tensor, "B Gx Gy Gz D"]:
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
            # patch_ids are the live patches in raster order, padded to the longest sample
            _, _, tokens, _, patch_ids, token_mask = self.encoder(
                images[:, None].float(), mask=mask[:, None].bool()
            )
        tokens = tokens.float()
        dense = tokens.new_zeros(len(tokens), int(np.prod(self.grid_size)), tokens.shape[-1])
        for b in range(len(tokens)):
            dense[b, patch_ids[b][token_mask[b]]] = tokens[b][token_mask[b]]
        # Patchify3D flattens patches in C order, so ids are (x y z) ordered
        return dense.reshape(len(tokens), *self.grid_size, tokens.shape[-1])


@register_model
def walnut_legacy(ckpt_path: str) -> tuple[LegacyWalnutTransform, LegacyWalnutModelWrapper]:
    """A local walnut-v0-1 ViT-L MAE checkpoint; only the encoder is loaded."""
    library = importlib.import_module("brainmarks_smri.models.walnut")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)["model"]
    state = {k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")}
    encoder = library.vit_large()
    encoder.load_state_dict(state)
    return LegacyWalnutTransform(library), LegacyWalnutModelWrapper(encoder, library.GRID_SIZE)

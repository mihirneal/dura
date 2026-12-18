"""Brain masks for the aneurysm TOF-MRAs: SynthStrip (mri_synthstrip, FreeSurfer's or the
freesurfer/synthstrip:1.8 image's, on PATH) on CPU, widened by MARGIN_MM, written on the scan's grid
to DATA_ROOT/brain_masks/aneurysm/images/<sub>/tof.nii.gz, where the models' transforms read them.
The brain mask alone cuts the internal carotid at the skull base, where many aneurysms are; the
margin takes it back in without the eyes, scalp and neck. Existing masks are kept. --shard i
--shards n strips every n-th scan from the i-th, to split the work across jobs.

    uv run python datasets/aneurysm/make_brain_masks.py [--shard i --shards n]
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from dura.data import DATA_ROOT

MARGIN_MM = 5.0


def widen(mask: np.ndarray, zooms: np.ndarray) -> np.ndarray:
    return ndimage.distance_transform_edt(~mask, sampling=zooms) <= MARGIN_MM


def write_mask(image: Path) -> None:
    out = DATA_ROOT / "brain_masks" / image.relative_to(DATA_ROOT)
    with tempfile.TemporaryDirectory() as tmp:
        stripped = Path(tmp) / "mask.nii.gz"
        subprocess.run(
            ["mri_synthstrip", "-i", str(image), "-m", str(stripped)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        img = nib.load(image)
        mask = widen(
            np.asarray(nib.load(stripped).dataobj) > 0, np.array(img.header.get_zooms()[:3])
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name.replace(".nii.gz", ".tmp.nii.gz"))
    nib.Nifti1Image(mask.astype(np.uint8), img.affine).to_filename(tmp)
    tmp.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()

    images = sorted((DATA_ROOT / "aneurysm" / "images").glob("sub-*/tof.nii.gz"))
    assert images, f"no scans in {DATA_ROOT / 'aneurysm' / 'images'}"
    for image in images[args.shard :: args.shards]:
        if not (DATA_ROOT / "brain_masks" / image.relative_to(DATA_ROOT)).exists():
            write_mask(image)
    print(f"{len(images[args.shard :: args.shards])} scans -> {DATA_ROOT / 'brain_masks'}")

"""Build DURA_DATA_ROOT/harvard_habs from the frozen manifest: every image as a 3D copy at
images/sub-<id>/ses-<YYYYMMDD>/ (the release's T1s are 4D (x, y, z, 1), same voxels and affine),
each task's <task>.tsv, and synthstrip_manifest.tsv, the image and mask paths
make_brain_masks.sbatch runs through.

    uv run --group datasets python datasets/harvard_habs/make_dataset.py \
        <raw Harvard HABS dir> $DURA_DATA_ROOT/harvard_habs
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from harvard_habs import T1_DIR, cohorts, link_path

MANIFEST = Path(__file__).parent / "manifest.tsv"


def write_3d(src: Path, dst: Path) -> None:
    img = nib.load(src)
    data = np.asanyarray(img.dataobj)
    assert data.shape[3:] in ((), (1,)), f"{src} has shape {data.shape}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.reshape(data.shape[:3]), img.affine), dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_root", type=Path, help="Harvard HABS dir with t1w/ and synapse/")
    parser.add_argument("out_root", type=Path, help="DURA_DATA_ROOT/harvard_habs")
    args = parser.parse_args()

    manifest = pd.read_csv(MANIFEST, sep="\t", dtype=str, keep_default_na=False)
    tables, selected_scans = cohorts(args.raw_root)
    for task, table in tables.items():
        frozen = manifest[manifest["task"] == task].drop(columns="task").to_numpy()
        current = table[["subject", "image"]].to_numpy()
        assert frozen.shape == current.shape and (frozen == current).all(), (
            f"{task} no longer matches {MANIFEST}: the tables or scans changed"
        )

    masks_root = args.out_root.parent / "brain_masks" / args.out_root.name
    mask_rows = []
    for row in selected_scans.itertuples():
        image = args.out_root / link_path(row.name)
        if not image.exists():
            write_3d(args.raw_root / T1_DIR / row.raw_name, image)
        mask_rows.append({"image": image, "mask": masks_root / link_path(row.name)})

    args.out_root.mkdir(parents=True, exist_ok=True)
    for task, table in tables.items():
        table.assign(image=table["image"].map(link_path)).to_csv(
            args.out_root / f"{task}.tsv", sep="\t", index=False
        )
        print(f"{task}: {len(table)} subjects")
    pd.DataFrame(mask_rows).to_csv(args.out_root / "synthstrip_manifest.tsv", sep="\t", index=False)
    print(f"{len(selected_scans)} images in {args.out_root}")

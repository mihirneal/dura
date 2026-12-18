"""Build DURA_DATA_ROOT/habs_hd from the frozen manifest: every image copied to
images/sub-<id>/ses-<YYYYMMDD>/, each task's <task>.tsv, habs_hd_metadata.tsv (each image's
participant demographics, for baselines.py) and synthstrip_manifest.tsv, the image and mask paths
make_brain_masks.sbatch runs through.

    uv run --group datasets python datasets/habs_hd/make_dataset.py \
        <raw HABS-HD dir> $DURA_DATA_ROOT/habs_hd
"""

import argparse
import shutil
from pathlib import Path

import nibabel as nib
import pandas as pd
from habs_hd import cohorts, link_path

MANIFEST = Path(__file__).parent / "manifest.tsv"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "raw_root", type=Path, help="HABS-HD dir with t1_series.tsv, t1_nifti and the meta zip"
    )
    parser.add_argument("out_root", type=Path, help="DURA_DATA_ROOT/habs_hd")
    args = parser.parse_args()

    manifest = pd.read_csv(MANIFEST, sep="\t", dtype=str, keep_default_na=False)
    tables, scans = cohorts(args.raw_root)
    for task, table in tables.items():
        frozen = manifest[manifest["task"] == task].drop(columns="task").to_numpy()
        current = table[["subject", "image"]].to_numpy()
        assert frozen.shape == current.shape and (frozen == current).all(), (
            f"{task} no longer matches {MANIFEST}: the tables or scans changed"
        )

    masks_root = args.out_root.parent / "brain_masks" / args.out_root.name
    mask_rows = []
    for row in scans.itertuples():
        image = args.out_root / row.image
        if not image.exists():
            image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(row.nifti_path, image)
        assert nib.load(image).ndim == 3, image
        mask_rows.append({"image": image, "mask": masks_root / row.image})

    for task, table in tables.items():
        table.assign(image=table["image"].map(link_path)).to_csv(
            args.out_root / f"{task}.tsv", sep="\t", index=False
        )
        print(f"{task}: {len(table)} subjects")
    scans[["subject", "image", "scan_date", "ethnicity", "age", "female", "education"]].to_csv(
        args.out_root / "habs_hd_metadata.tsv", sep="\t", index=False
    )
    pd.DataFrame(mask_rows).to_csv(args.out_root / "synthstrip_manifest.tsv", sep="\t", index=False)
    print(f"{len(scans)} images in {args.out_root}")

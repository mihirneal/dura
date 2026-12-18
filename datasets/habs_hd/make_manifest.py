"""Freeze each HABS-HD task's subjects and T1w image names to manifest.tsv.

uv run --group datasets python datasets/habs_hd/make_manifest.py <raw HABS-HD dir>
"""

import argparse
from pathlib import Path

import pandas as pd
from habs_hd import cohorts

MANIFEST = Path(__file__).parent / "manifest.tsv"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "raw_root", type=Path, help="HABS-HD dir with t1_series.tsv, t1_nifti and the meta zip"
    )
    args = parser.parse_args()

    tables, scans = cohorts(args.raw_root)
    manifest = pd.concat(
        table[["subject", "image"]].assign(task=task) for task, table in tables.items()
    )[["task", "subject", "image"]]
    manifest.to_csv(MANIFEST, sep="\t", index=False)
    for task, table in tables.items():
        print(f"{task}: {len(table)} subjects")
    print(f"{len(scans)} images, {scans['subject'].nunique()} subjects -> {MANIFEST}")

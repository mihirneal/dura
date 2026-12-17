"""Freeze each Harvard HABS task's subjects and canonical T1w image names to manifest.tsv.

uv run --group datasets python datasets/harvard_habs/make_manifest.py /data/mihir-stuff/HABS
"""

import argparse
from pathlib import Path

import pandas as pd
from harvard_habs import cohorts

MANIFEST = Path(__file__).parent / "manifest.tsv"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_root", type=Path, help="Harvard HABS dir with t1w/ and synapse/")
    args = parser.parse_args()

    tables, _ = cohorts(args.raw_root)
    manifest = pd.concat(
        [table[["subject", "image"]].assign(task=task) for task, table in tables.items()],
        ignore_index=True,
    )[["task", "subject", "image"]]
    manifest.to_csv(MANIFEST, sep="\t", index=False)
    for task, table in tables.items():
        print(f"{task}: {len(table)} subjects")
    print(f"{manifest['subject'].nunique()} subjects, {manifest['image'].nunique()} images")

"""Convert the TOF-MRA series of the RSNA Intracranial Aneurysm Detection training set to NIfTI with
dcm2niix, and each aneurysm's localizer point to RAS world coordinates from its DICOM slice.

A localizer is a pixel (x = column, y = row) on one slice, or on frame f of a multiframe file. Each
series goes to <out>/<uid>.nii.gz, or is listed as skipped when dcm2niix makes anything but one 3D
volume; points.json maps each series to its points [x, y, z, location].

    uv run --no-project --with dcm2niix --with pydicom --with pandas --with nibabel python datasets/aneurysm/convert_rsna.py \
        <raw RSNA dir> <RSNA nifti dir>
"""

import argparse
import ast
import json
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom

LPS_TO_RAS = np.array([-1.0, -1.0, 1.0])


def slice_geometry(
    ds: pydicom.Dataset, frame: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Position of the first pixel, row and column direction cosines and [row, column] spacing."""
    if frame is None:
        return (
            np.array(ds.ImagePositionPatient, float),
            np.array(ds.ImageOrientationPatient, float),
            np.array(ds.PixelSpacing, float),
        )
    shared = ds.SharedFunctionalGroupsSequence[0]
    per_frame = ds.PerFrameFunctionalGroupsSequence[frame]
    measures = (
        per_frame if "PixelMeasuresSequence" in per_frame else shared
    ).PixelMeasuresSequence[0]
    orientation = (
        per_frame if "PlaneOrientationSequence" in per_frame else shared
    ).PlaneOrientationSequence[0]
    position = per_frame.PlanePositionSequence[0].ImagePositionPatient
    return (
        np.array(position, float),
        np.array(orientation.ImageOrientationPatient, float),
        np.array(measures.PixelSpacing, float),
    )


def point_ras(dicom: Path, coordinates: dict) -> list[float]:
    ds = pydicom.dcmread(dicom, stop_before_pixels=True)
    position, orientation, spacing = slice_geometry(ds, coordinates.get("f"))
    lps = (
        position
        + coordinates["x"] * spacing[1] * orientation[:3]
        + coordinates["y"] * spacing[0] * orientation[3:]
    )
    return (lps * LPS_TO_RAS).round(3).tolist()


def convert(series: Path, out: Path) -> bool:
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        subprocess.run(
            ["dcm2niix", "-z", "y", "-b", "n", "-o", tmp, str(series)],
            check=True,
            capture_output=True,
        )
        volumes = sorted(Path(tmp).glob("*.nii.gz"))
        if len(volumes) != 1 or len(nib.load(volumes[0]).shape) != 3:
            return False
        volumes[0].rename(out)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "rsna_root", type=Path, help="train.csv, train_localizers.csv and series/<uid>/"
    )
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    train = pd.read_csv(args.rsna_root / "train.csv")
    mra = train[train.Modality == "MRA"].SeriesInstanceUID
    localizers = pd.read_csv(args.rsna_root / "train_localizers.csv")
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [uid for uid in mra if not (args.out / f"{uid}.nii.gz").exists()]
    skipped = [
        uid
        for uid in todo
        if not convert(args.rsna_root / "series" / uid, args.out / f"{uid}.nii.gz")
    ]
    points = {
        uid: [
            [
                *point_ras(
                    args.rsna_root / "series" / uid / f"{row.SOPInstanceUID}.dcm",
                    ast.literal_eval(row.coordinates),
                ),
                row.location,
            ]
            for row in rows.itertuples()
        ]
        for uid, rows in localizers[localizers.SeriesInstanceUID.isin(mra)].groupby(
            "SeriesInstanceUID"
        )
    }
    (args.out / "points.json").write_text(json.dumps(points) + "\n")
    (args.out / "skipped.txt").write_text("".join(f"{uid}\n" for uid in skipped))
    print(
        f"{len(mra) - len(skipped)} of {len(mra)} series -> {args.out}, {sum(map(len, points.values()))} points"
    )

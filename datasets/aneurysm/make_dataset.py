"""Build the aneurysm eval data: intracranial aneurysms on TOF-MRA, one scan per patient.

Only scans with aneurysms are kept, 300 in all:

- chuv: TopAneu 2026 center-1, Lausanne University Hospital, 88 scans.
- hug: TopAneu 2026 center-2, Geneva University Hospitals, 40 scans.
- rsna: N_RSNA of the 547 MRA with aneurysms of the RSNA Intracranial Aneurysm Detection training
  set, converted by convert_rsna.py. Each aneurysm is one point, drawn as a ball of POINT_RADIUS_MM.

TopAneu's center-5 (public data) is left out: its 4xx cases are the Lausanne OpenNeuro cohort. The
TopAneu images and location masks (each aneurysm voxel holds the class of its location,
0 = background) and the RSNA images are symlinks.

Subjects are sub-<source><id>. aneurysm_segmentation.tsv lists each one's image and mask;
labels.json has the source, scan, voxel size and each aneurysm's location (and for TopAneu its type
and volume).

    uv run python datasets/aneurysm/make_dataset.py $DURA_DATA_ROOT/aneurysm --topaneu <raw TopAneu dir> \
        --rsna <raw RSNA dir> --rsna-nifti <RSNA nifti dir>
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

CENTERS = {"center1": "chuv", "center2": "hug"}
N_SCANS = {"chuv": 88, "hug": 40, "rsna": 547}
# with TopAneu's 128 scans, 300
N_RSNA = 172
SEED = 0
# a sphere of the median TopAneu aneurysm's volume, 0.03 mL
POINT_RADIUS_MM = 2.0


def add_scan(
    image: Path, raw_root: Path, mappings: dict[str, dict[int, str]], out_root: Path
) -> dict | None:
    """Add a TopAneu scan, unless it has no aneurysm."""
    case = image.name.removesuffix("_0000.nii.gz")
    _, center, _, case_id = case.split("_")
    subject = f"sub-{CENTERS[center]}{case_id}"
    location_ids = json.loads((raw_root / "location_jsons" / f"{case}.json").read_text())[
        "locations"
    ]
    if not location_ids:
        return None
    location = raw_root / "location_masks" / f"{case}.nii.gz"
    image_img, location_img = nib.load(image), nib.load(location)
    type_img = nib.load(raw_root / "type_masks" / f"{case}.nii.gz")
    for img in (location_img, type_img):
        assert img.shape == image_img.shape and np.allclose(
            img.affine, image_img.affine, atol=1e-3
        ), f"{case}: mask off the image grid"
    locations = np.asarray(location_img.dataobj)
    types = np.asarray(type_img.dataobj)
    assert ((locations > 0) == (types > 0)).all(), f"{case}: location and type masks differ"
    assert sorted(location_ids) == sorted(set(np.unique(locations)) - {0}), f"{case}: json vs mask"

    voxel_ml = abs(np.linalg.det(image_img.affine[:3, :3])) / 1000
    aneurysms = []
    for location_id in location_ids:
        voxels = locations == location_id
        (type_id,) = np.unique(types[voxels])
        aneurysms.append(
            {
                "location": mappings["location"][location_id],
                "type": mappings["type"][int(type_id)],
                "ml": round(float(voxels.sum() * voxel_ml), 5),
            }
        )
    img_dir, label_dir = out_root / "images" / subject, out_root / "labels" / subject
    img_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    (img_dir / "tof.nii.gz").symlink_to(image)
    (label_dir / "aneurysms.nii.gz").symlink_to(location)
    info = {
        "source": CENTERS[center],
        "scan": image.name,
        "voxel_mm": [round(float(z), 3) for z in image_img.header.get_zooms()[:3]],
        "aneurysms": aneurysms,
    }
    (label_dir / "labels.json").write_text(json.dumps(info) + "\n")
    return {"subject": subject.removeprefix("sub-"), "source": info["source"]}


def ball(shape: tuple[int, ...], zooms: np.ndarray, points: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    reach = np.ceil(POINT_RADIUS_MM / zooms).astype(int)
    offsets = np.stack(
        np.meshgrid(*[np.arange(-r, r + 1) for r in reach], indexing="ij"), -1
    ).reshape(-1, 3)
    offsets = offsets[np.linalg.norm(offsets * zooms, axis=1) <= POINT_RADIUS_MM]
    for point in points:
        voxels = point + offsets
        voxels = voxels[((voxels >= 0) & (voxels < shape)).all(axis=1)]
        mask[tuple(voxels.T)] = True
    return mask


def rsna_scans(rsna_root: Path, nifti_root: Path) -> pd.DataFrame:
    """Each converted MRA series with an aneurysm, and its points."""
    train = pd.read_csv(rsna_root / "train.csv")
    scans = train[train.Modality == "MRA"].set_index("SeriesInstanceUID")
    skipped = set((nifti_root / "skipped.txt").read_text().split())
    scans = scans[~scans.index.isin(skipped)]
    points = json.loads((nifti_root / "points.json").read_text())
    scans["points"] = [points.get(uid, []) for uid in scans.index]
    assert ((scans.points.str.len() > 0) == (scans["Aneurysm Present"] == 1)).all(), (
        "points vs Aneurysm Present"
    )
    scans["image"] = [nifti_root / f"{uid}.nii.gz" for uid in scans.index]
    scans["subject"] = "rsna" + scans.index.str.rsplit(".", n=1).str[1].str[-10:]
    assert scans.subject.is_unique
    return scans[scans.points.str.len() > 0]


def add_rsna(uid: str, scan: pd.Series, out_root: Path) -> dict:
    image_img = nib.load(scan.image)
    ras = np.array([point[:3] for point in scan.points]).reshape(-1, 3)
    ijk = np.round(
        (np.linalg.inv(image_img.affine) @ np.c_[ras, np.ones(len(ras))].T)[:3].T
    ).astype(int)
    assert ((ijk >= 0) & (ijk < image_img.shape)).all(), f"{uid}: point off the scan"
    mask = ball(image_img.shape, np.array(image_img.header.get_zooms()[:3]), ijk)
    img_dir, label_dir = (
        out_root / "images" / f"sub-{scan.subject}",
        out_root / "labels" / f"sub-{scan.subject}",
    )
    img_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    (img_dir / "tof.nii.gz").symlink_to(scan.image)
    nib.Nifti1Image(mask.astype(np.uint8), image_img.affine).to_filename(
        label_dir / "aneurysms.nii.gz"
    )
    info = {
        "source": "rsna",
        "scan": uid,
        "voxel_mm": [round(float(z), 3) for z in image_img.header.get_zooms()[:3]],
        "aneurysms": [
            {"location": point[3], "ijk": voxel} for point, voxel in zip(scan.points, ijk.tolist())
        ],
    }
    (label_dir / "labels.json").write_text(json.dumps(info) + "\n")
    return {"subject": scan.subject, "source": "rsna"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out_root", type=Path)
    parser.add_argument("--topaneu", type=Path, required=True, help="TopAneu 2026 training release")
    parser.add_argument("--rsna", type=Path, required=True, help="RSNA-ICA, with train.csv")
    parser.add_argument("--rsna-nifti", type=Path, required=True, help="convert_rsna.py output")
    args = parser.parse_args()

    assert not args.out_root.exists(), f"{args.out_root} exists, delete it first"
    mappings = {
        name: {
            value: label
            for label, value in json.loads((args.topaneu / f"{name}_mapping.json").read_text())[
                "labels"
            ].items()
        }
        for name in ("location", "type")
    }
    rows = []
    for center in CENTERS:
        for image in sorted((args.topaneu / "images").glob(f"topaneu_{center}_mr_*_0000.nii.gz")):
            if row := add_scan(image, args.topaneu, mappings, args.out_root):
                rows.append(row)

    scans = rsna_scans(args.rsna, args.rsna_nifti)
    counts = pd.Series([row["source"] for row in rows]).value_counts().to_dict() | {
        "rsna": len(scans)
    }
    assert counts == N_SCANS, f"scans with aneurysms: {counts}"
    chosen = scans.sample(N_RSNA, random_state=SEED)
    rows += [add_rsna(uid, chosen.loc[uid], args.out_root) for uid in sorted(chosen.index)]

    table = pd.DataFrame(rows)
    table["image"] = "images/sub-" + table.subject + "/tof.nii.gz"
    table["label"] = "labels/sub-" + table.subject + "/aneurysms.nii.gz"
    table = table[["subject", "image", "label", "source"]].sort_values("subject")
    table.to_csv(args.out_root / "aneurysm_segmentation.tsv", sep="\t", index=False)
    print(f"{len(table)} subjects -> {args.out_root}")

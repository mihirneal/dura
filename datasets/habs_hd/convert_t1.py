"""List every T1w series in the HABS-HD DICOM archive to <raw HABS-HD dir>/t1_series.tsv, then
convert the eval's scans to NIfTI with dcm2niix under <raw HABS-HD dir>/t1_nifti.

    uv run --group datasets python datasets/habs_hd/convert_t1.py \
        <habs-hd-t1.zip> <raw HABS-HD dir>
"""

import argparse
import shutil
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
from habs_hd import SERIES_FILE, cohorts

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path, help="zip of the T1w DICOM series")
    parser.add_argument("raw_root", type=Path, help="HABS-HD dir with the meta zip")
    args = parser.parse_args()

    with zipfile.ZipFile(args.archive) as zf:
        # <series description>/<scan time>/<image id>/HABS_HD_<participant>_MR_*.dcm
        members = defaultdict(list)
        series = {}
        for member in zf.namelist():
            if member.lower().endswith(".dcm"):
                description, scan_time, image_id, name = member.split("/")[-4:]
                members[image_id].append(member)
                series[image_id] = {
                    "med_id": int(name.split("_")[2]),
                    "session_date": scan_time[:10],
                    "series_desc": description,
                    "image_id": image_id,
                }
        listing = pd.DataFrame(series.values()).sort_values(["med_id", "session_date", "image_id"])
        listing.to_csv(args.raw_root / SERIES_FILE, sep="\t", index=False)
        print(f"{len(listing)} series -> {args.raw_root / SERIES_FILE}")

        _, scans = cohorts(args.raw_root)
        for row in scans.itertuples():
            if row.nifti_path.exists():
                continue
            with tempfile.TemporaryDirectory() as tmp:
                zf.extractall(tmp, members[row.image_id])
                subprocess.run(
                    ["dcm2niix", "-z", "y", "-b", "n", "-x", "n", "-f", "t1", "-o", tmp, tmp],
                    check=True,
                    capture_output=True,
                )
                row.nifti_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(Path(tmp, "t1.nii.gz"), row.nifti_path)
        print(f"{len(scans)} scans in {args.raw_root / 't1_nifti'}")

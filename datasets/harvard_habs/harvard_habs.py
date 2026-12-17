"""Harvard Aging Brain Study (HABS) eval cohorts: 3T ADNI MPRAGE T1w scans (<raw_root>/t1w,
Data Release 3), targets from the Synapse PDR3 clinical and PET tables (<raw_root>/synapse).

Tasks, all from the image alone and scored by R2:
  - harvard_habs_pacc_decline: OLS slope of PACC96 (points/yr) on a participant's earliest T1w
    scan, over >=4 assessments spanning >=2 years, counting assessments from 180 days before the
    scan onward.
  - harvard_habs_tau_metatemporal: volume-weighted mean Flortaucipir (FTP) SUVR over the 12
    bilateral temporal meta-ROI regions (amygdala, entorhinal, parahippocampal, fusiform,
    inferior temporal, middle temporal), on the T1w scan nearest a participant's first tau PET
    that has one within 180 days.
  - harvard_habs_amyloid: PiB amyloid PET, the frontal, lateral and retrosplenial (FLR) DVR, on
    a participant's earliest T1w scan, from the PET nearest it within 180 days.
  - harvard_habs_ptau217: log plasma %p-tau217 (C2N), on a participant's earliest T1w scan, from
    the draw nearest it within 365 days.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SYNAPSE = Path("synapse")
T1_DIR = Path("t1w")
TAU_MRI_MAX_DAYS = 180
AMYLOID_MRI_MAX_DAYS = 180
PTAU217_MRI_MAX_DAYS = 365
PACC_PRE_SCAN_DAYS = 180
PACC_MIN_VISITS = 4
PACC_MIN_SPAN_YEARS = 2.0

TAU_ROIS = ["Amygdala_lh", "Amygdala_rh"] + [
    f"{region}_{hemi}"
    for hemi in ["lh", "rh"]
    for region in [
        "entorhinal",
        "parahippocampal",
        "fusiform",
        "inferiortemporal",
        "middletemporal",
    ]
]


def link_path(name: str) -> str:
    """sub-P_024447_ses-20340413_T1w.nii.gz -> images/sub-P_024447/ses-20340413/..."""
    sub, rest = name.split("_ses-", 1)
    ses = "ses-" + rest.split("_", 1)[0]
    return f"images/{sub}/{ses}/{name}"


def list_t1_scans(raw_root: Path) -> pd.DataFrame:
    """The T1w scans in raw_root/t1w, named <subject>_<date>_*.nii.gz, one per subject and
    date."""
    files = sorted(path.name for path in (raw_root / T1_DIR).glob("*.nii.gz"))
    assert files, f"no T1w NIfTIs in {raw_root / T1_DIR}"
    df = pd.DataFrame({"raw_name": files})
    df["subject"] = df["raw_name"].str.split("_").str[:2].str.join("_").astype(str)
    df["scan_date"] = pd.to_datetime(df["raw_name"].str.split("_").str[2])
    df = df.drop_duplicates(["subject", "scan_date"]).reset_index(drop=True)
    df["name"] = [
        f"sub-{subject}_ses-{date:%Y%m%d}_T1w.nii.gz"
        for subject, date in zip(df["subject"], df["scan_date"])
    ]
    return df


def pacc_decline(raw_root: Path, t1: pd.DataFrame) -> pd.DataFrame:
    """Each participant's earliest scan and PACC96 slope."""
    pacc = pd.read_csv(raw_root / SYNAPSE / "clinical_data/HABS_PDR3_PACC.csv")
    pacc["NP_date"] = pd.to_datetime(pacc["NP_date"])
    pacc = pacc.dropna(subset=["NP_PACC_PACC96"])
    rows = []
    for scan in t1.sort_values("scan_date").drop_duplicates("subject").itertuples():
        visits = pacc[
            (pacc["subject_id"] == scan.subject)
            & (pacc["NP_date"] >= scan.scan_date - pd.Timedelta(days=PACC_PRE_SCAN_DAYS))
        ]
        years = (visits["NP_date"] - scan.scan_date).dt.days.to_numpy() / 365.25
        if len(years) >= PACC_MIN_VISITS and years.max() - years.min() >= PACC_MIN_SPAN_YEARS:
            slope = np.polyfit(years, visits["NP_PACC_PACC96"].to_numpy(float), 1)[0]
            rows.append({"subject": scan.subject, "image": scan.name, "target": float(slope)})
    return pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)


def tau_metatemporal(raw_root: Path, t1: pd.DataFrame) -> pd.DataFrame:
    """Each participant's first tau PET with a scan within TAU_MRI_MAX_DAYS, and that scan."""
    imaging = raw_root / SYNAPSE / "imaging_data"
    suvr_cols = [f"TAU_FS_SUVR_{roi}" for roi in TAU_ROIS]
    nvox_cols = [f"FTP_FS_nvox_{roi}" for roi in TAU_ROIS]
    ftp = pd.read_csv(imaging / "HABS_PDR3_FTP_FS6_SUVR.csv")[
        ["subject_id", "TAU_date", *suvr_cols]
    ].merge(
        pd.read_csv(imaging / "HABS_PDR3_FTP_FS6_NVOX.csv")[["subject_id", "TAU_date", *nvox_cols]],
        on=["subject_id", "TAU_date"],
    )
    suvr = ftp[suvr_cols].to_numpy(float)
    nvox = ftp[nvox_cols].to_numpy(float)
    ftp["target"] = (suvr * nvox).sum(1) / nvox.sum(1)
    ftp = ftp.dropna(subset=["target"]).rename(columns={"subject_id": "subject"})
    ftp["subject"] = ftp["subject"].astype(str)
    ftp["TAU_date"] = pd.to_datetime(ftp["TAU_date"])
    matched = pd.merge_asof(
        ftp.sort_values("TAU_date"),
        t1.sort_values("scan_date"),
        left_on="TAU_date",
        right_on="scan_date",
        by="subject",
        direction="nearest",
        tolerance=pd.Timedelta(days=TAU_MRI_MAX_DAYS),
    ).dropna(subset=["name"])
    first = matched.sort_values("TAU_date").drop_duplicates("subject")
    return (
        first.rename(columns={"name": "image"})[["subject", "image", "target"]]
        .sort_values("subject")
        .reset_index(drop=True)
    )


def nearest_measure(
    t1: pd.DataFrame, table: pd.DataFrame, date_col: str, value_col: str, max_days: int
) -> pd.DataFrame:
    """Each participant's earliest scan and the measurement nearest it, within max_days."""
    table = table.dropna(subset=[value_col]).rename(columns={"subject_id": "subject"})
    table["subject"] = table["subject"].astype(str)
    table[date_col] = pd.to_datetime(table[date_col])
    matched = pd.merge_asof(
        t1.sort_values("scan_date").drop_duplicates("subject"),
        table.sort_values(date_col),
        left_on="scan_date",
        right_on=date_col,
        by="subject",
        direction="nearest",
        tolerance=pd.Timedelta(days=max_days),
    ).dropna(subset=[value_col])
    return (
        matched.rename(columns={"name": "image", value_col: "target"})[
            ["subject", "image", "target"]
        ]
        .sort_values("subject")
        .reset_index(drop=True)
    )


def amyloid(raw_root: Path, t1: pd.DataFrame) -> pd.DataFrame:
    pib = pd.read_csv(raw_root / SYNAPSE / "imaging_data/HABS_PDR3_PIB_FS6_DVR_SUVR.csv")
    return nearest_measure(t1, pib, "PIB_date", "PIB_FS_DVR_FLR", AMYLOID_MRI_MAX_DAYS)


def ptau217(raw_root: Path, t1: pd.DataFrame) -> pd.DataFrame:
    plasma = pd.read_csv(raw_root / SYNAPSE / "biofluid_data/HABS_PDR3_plasma_C2N_pTau217.csv")
    plasma["log_ratio"] = np.log(plasma["plasma_c2n_ptau217_ratio"])
    return nearest_measure(t1, plasma, "pTau_date", "log_ratio", PTAU217_MRI_MAX_DAYS)


def cohorts(raw_root: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Each task's subjects, image names and targets, and the scans the tasks use."""
    t1 = list_t1_scans(raw_root)
    tables = {
        "harvard_habs_pacc_decline": pacc_decline(raw_root, t1),
        "harvard_habs_tau_metatemporal": tau_metatemporal(raw_root, t1),
        "harvard_habs_amyloid": amyloid(raw_root, t1),
        "harvard_habs_ptau217": ptau217(raw_root, t1),
    }
    images = {image for table in tables.values() for image in table["image"]}
    return tables, t1[t1["name"].isin(images)].sort_values("name").reset_index(drop=True)

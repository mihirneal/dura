"""HABS-HD eval cohorts: 3T SAG_MPRAGE T1w scans (listed in t1_series.tsv and converted from
DICOM by convert_t1.py), labels from Release 8 (HABS-HD-meta.zip, 06 Dec 2026).

One scan per participant per task, MAX_SUBJECTS participants drawn at random in equal thirds of
Black, Hispanic and Non-Hispanic White:
  - habs_hd_diagnosis: adjudicated CDX_COG (0=CU, 1=MCI, 2=dementia) at the participant's first
    scan with a clinical visit within VISIT_MAX_DAYS, balanced across diagnosis too.
  - habs_hd_white_matter: the clinical read's white matter hyperintensity rating (0-3) at that
    visit.
  - habs_hd_amyloid: florbetaben centiloids on the scan nearest the PET, within PET_MAX_DAYS.
  - habs_hd_tau: PI-2620 medial temporal SUVR on the scan nearest the PET, within PET_MAX_DAYS.
"""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SERIES_FILE = "t1_series.tsv"
META_ZIP = "HABS-HD-meta.zip"
VISIT_MAX_DAYS = 90
PET_MAX_DAYS = 180
SAMPLE_SEED = 0
ETHNICITIES = ("Black", "Hispanic", "White")
MAX_SUBJECTS = 500
DIAGNOSES = (0, 1, 2)  # CU, MCI, dementia
# participants per (ethnicity, diagnosis): every row and column sums to 167, 167, 166
DIAGNOSIS_CELLS = ((56, 56, 55), (56, 55, 56), (55, 56, 55))
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


def image_name(med_id: int, scan_date: pd.Timestamp) -> str:
    return f"sub-{int(med_id)}_ses-{scan_date:%Y%m%d}_T1w.nii.gz"


def nifti_path(raw_root: Path, name: str, image_id: str) -> Path:
    """Where convert_t1.py writes a series: t1_nifti/sub-<id>/ses-<date>/anat/."""
    sub, ses = name.split("_")[:2]
    return raw_root / "t1_nifti" / sub / ses / "anat" / f"{sub}_{ses}_acq-{image_id}_T1w.nii.gz"


def link_path(name: str) -> str:
    sub, ses = name.split("_")[:2]
    return f"images/{sub}/{ses}/{name}"


def read_table(zf: zipfile.ZipFile, prefix: str) -> pd.DataFrame:
    """The release table whose file name starts with prefix."""
    [member] = [
        n
        for n in zf.namelist()
        if not n.startswith("__MACOSX") and n.split("/")[-1].startswith(prefix)
    ]
    data = io.BytesIO(zf.read(member))
    return pd.read_excel(data) if member.endswith(".xlsx") else pd.read_csv(data, low_memory=False)


def mid_month(month: pd.Series, year: pd.Series) -> pd.Series:
    """The release gives visit and PET dates as month and year: the 15th of that month."""
    named = (
        month.astype(str)
        .str.strip()
        .str.lower()
        .str[:3]
        .map({name: number for number, name in enumerate(MONTHS, start=1)})
    )
    month = pd.to_numeric(month, errors="coerce").fillna(named)
    year = pd.to_numeric(year, errors="coerce")
    return pd.to_datetime({"year": year, "month": month, "day": 15}, errors="coerce")


def select_t1(raw_root: Path) -> pd.DataFrame:
    """One MPRAGE T1w per (participant, scan date): primary series over repeat."""
    idx = pd.read_csv(raw_root / SERIES_FILE, sep="\t")
    idx["scan_date"] = pd.to_datetime(idx["session_date"])
    idx["is_repeat"] = idx["series_desc"].astype(str).str.lower().str.contains("repeat")
    idx = idx.sort_values(["med_id", "scan_date", "is_repeat", "image_id"])
    idx = idx.drop_duplicates(["med_id", "scan_date"])
    idx["name"] = [image_name(m, d) for m, d in zip(idx["med_id"], idx["scan_date"])]
    idx["nifti_path"] = [nifti_path(raw_root, n, i) for n, i in zip(idx["name"], idx["image_id"])]
    return idx[["med_id", "scan_date", "name", "nifti_path", "image_id"]]


def clinical_visits(zf: zipfile.ZipFile) -> pd.DataFrame:
    """One row per clinical visit: date, demographics, diagnosis and white matter rating. Negative
    codes (missing) become NaN."""
    keys = ["MED_ID", "VISIT_ID"]
    visits = read_table(zf, "interviewdemographics_")[
        [*keys, "VISIT_MONTH", "VISIT_YEAR", "ETHNICITY", "AGE", "ID_GENDER"]
    ]
    for prefix, columns in [
        ("dx_", ["CDX_COG", "CDX_QUESTIONABLEVALIDITY"]),
        ("residence_", ["ID_EDUCATION"]),
        ("clinicalreads_", ["KING_MRI_SCALE"]),
    ]:
        visits = visits.merge(read_table(zf, prefix)[[*keys, *columns]], on=keys, how="left")
    visits["visit_date"] = mid_month(visits["VISIT_MONTH"], visits["VISIT_YEAR"])
    numeric = visits.columns.drop([*keys, "VISIT_MONTH", "VISIT_YEAR", "ETHNICITY", "visit_date"])
    values = visits[numeric].apply(pd.to_numeric, errors="coerce")
    visits[numeric] = values.where(values >= 0)
    # undetermined (9) and questionable-validity diagnoses
    unusable = (visits["CDX_COG"] == 9) | (visits["CDX_QUESTIONABLEVALIDITY"] == 1)
    visits["CDX_COG"] = visits["CDX_COG"].where(~unusable)
    visits = visits.dropna(subset=["visit_date"]).rename(
        columns={
            "MED_ID": "med_id",
            "ETHNICITY": "ethnicity",
            "AGE": "age",
            "ID_GENDER": "female",
            "ID_EDUCATION": "education",
            "CDX_COG": "diagnosis",
            "KING_MRI_SCALE": "white_matter",
        }
    )
    return visits[visits["ethnicity"].isin(ETHNICITIES)].sort_values("visit_date")


def first_visit_scans(t1: pd.DataFrame, visits: pd.DataFrame) -> pd.DataFrame:
    """Each participant's first scan with a clinical visit within VISIT_MAX_DAYS, and that visit."""
    matched = pd.merge_asof(
        t1.sort_values("scan_date"),
        visits,
        left_on="scan_date",
        right_on="visit_date",
        by="med_id",
        direction="nearest",
        tolerance=pd.Timedelta(days=VISIT_MAX_DAYS),
    ).dropna(subset=["visit_date"])
    return matched.sort_values("scan_date").drop_duplicates("med_id")


def pet_scans(t1: pd.DataFrame, pet: pd.DataFrame, tracer: str, column: str) -> pd.DataFrame:
    """Each participant's PET value as target, on their scan nearest the PET within PET_MAX_DAYS."""
    pet = pd.DataFrame(
        {
            "med_id": pd.to_numeric(pet["Med_ID"], errors="coerce"),
            "pet_date": mid_month(pet[f"{tracer}_PET_month"], pet[f"{tracer}_PET_year"]),
            "target": pd.to_numeric(pet[column], errors="coerce"),
        }
    ).dropna()
    assert pet["med_id"].is_unique
    return pd.merge_asof(
        pet.astype({"med_id": int}).sort_values("pet_date"),
        t1.sort_values("scan_date"),
        left_on="pet_date",
        right_on="scan_date",
        by="med_id",
        direction="nearest",
        tolerance=pd.Timedelta(days=PET_MAX_DAYS),
    ).dropna(subset=["name"])


def sample(pool: pd.DataFrame, n: int) -> pd.DataFrame:
    return pool.sort_values("med_id").sample(n=n, random_state=SAMPLE_SEED)


def balanced(eligible: pd.DataFrame) -> pd.DataFrame:
    sizes = MAX_SUBJECTS // 3 + (np.arange(3) < MAX_SUBJECTS % 3)
    return pd.concat(
        sample(eligible[eligible["ethnicity"] == eth], n) for eth, n in zip(ETHNICITIES, sizes)
    )


def balanced_diagnosis(eligible: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(
        sample(eligible[(eligible["ethnicity"] == eth) & (eligible["target"] == dx)], n)
        for eth, cells in zip(ETHNICITIES, DIAGNOSIS_CELLS)
        for dx, n in zip(DIAGNOSES, cells)
    )


def cohorts(raw_root: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Each task's (subject, image, target) table, and every selected scan with its participant's
    demographics (age at the scan)."""
    t1 = select_t1(raw_root)
    with zipfile.ZipFile(raw_root / META_ZIP) as zf:
        visits = clinical_visits(zf)
        amyloid = read_table(zf, "HABS_HD_RP_8_FBB_PET_data")
        tau = read_table(zf, "HABS_HD_RP_8_PI2620_PET_Data")
    first = first_visit_scans(t1, visits)
    people = visits.groupby("med_id")[["ethnicity", "female", "education"]].first()
    born = visits["visit_date"] - pd.to_timedelta(visits["age"] * 365.25, unit="D")
    people["born"] = born.groupby(visits["med_id"]).median()

    eligible = {
        "habs_hd_diagnosis": first.assign(target=first["diagnosis"]),
        "habs_hd_white_matter": first.assign(target=first["white_matter"]),
        "habs_hd_amyloid": pet_scans(t1, amyloid, "FBB", "Centiloid_Units_GlobalAmyloid"),
        "habs_hd_tau": pet_scans(t1, tau, "PI2620", "Medial_Temporal_PI2620_SUVR"),
    }
    tables = {}
    for task, table in eligible.items():
        table = table[["med_id", "name", "target"]].dropna()
        table = table.join(people["ethnicity"], on="med_id", how="inner")
        chosen = balanced_diagnosis(table) if task == "habs_hd_diagnosis" else balanced(table)
        tables[task] = pd.DataFrame(
            {
                "subject": chosen["med_id"].astype(str),
                "image": chosen["name"],
                "target": chosen["target"],
            }
        ).sort_values("subject", ignore_index=True)
    tables["habs_hd_diagnosis"] = tables["habs_hd_diagnosis"].astype({"target": int})

    names = {name for table in tables.values() for name in table["image"]}
    scans = t1[t1["name"].isin(names)].join(people, on="med_id")
    scans["age"] = (scans["scan_date"] - scans["born"]).dt.days / 365.25
    scans = scans.assign(subject=scans["med_id"].astype(str), image=scans["name"].map(link_path))
    return tables, scans.drop(columns=["med_id", "born"]).sort_values("name", ignore_index=True)

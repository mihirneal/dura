import csv
import json
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np

from dura.data import DATA_ROOT
from dura.probe import (
    probe_binary_classification,
    probe_binary_segmentation,
    probe_multiclass_classification,
    probe_regression,
)

Probe = Callable[..., tuple[dict[str, Any], dict[str, Any]]]

UCSF_EDEMA = 2
UCSF_ENHANCING = 3
# SynthSeg labels, left and right
SYNTHSEG_HIPPOCAMPUS = (17, 53)
SYNTHSEG_AMYGDALA = (18, 54)
SYNTHSEG_INFERIOR_LATERAL_VENTRICLES = (5, 44)
SYNTHSEG_LATERAL_VENTRICLES = (4, 43)
SYNTHSEG_CORTEX = (3, 42)
MAX_NEGATIVE_RATIO = 10.0
# the scan of each microbleeds source: T2* gradient echo or susceptibility weighted
MICROBLEED_SCANS = {"valdo": "t2s", "aibl": "swi", "adni": "t2s"}


def select_labels(label: np.ndarray, label_ids: tuple[int, ...]) -> np.ndarray:
    return np.isin(label.round(), label_ids)


def nonzero(label: np.ndarray) -> np.ndarray:
    return label > 0


def ucsf_bmsr_samples(modality: str) -> list[dict[str, Any]]:
    """One visit per patient, visit 100101A is stored as sub-100101/ses-A. The images and the
    BraTS labels (2 edema, 3 enhancing tumor) are all on the T1post grid."""
    root = DATA_ROOT / "ucsf_bmsr"
    sessions = sorted((root / "images").glob("sub-*/ses-*"))
    assert sessions, f"no sessions in {root / 'images'}"
    return [
        {
            "subject": f"{ses.parent.name.removeprefix('sub-')}{ses.name.removeprefix('ses-')}",
            "image": ses / f"{modality}.nii.gz",
            "label": root / "labels" / ses.parent.name / ses.name / "seg.nii.gz",
        }
        for ses in sessions
    ]


def ucsf_bmsr_label(modality: str, label_id: int, lesion_metrics: bool = False) -> Probe:
    return partial(
        probe_binary_segmentation,
        samples=ucsf_bmsr_samples(modality),
        label_fn=partial(select_labels, label_ids=(label_id,)),
        max_negative_ratio=MAX_NEGATIVE_RATIO,
        lesion_metrics=lesion_metrics,
    )


def ucsf_bmsr_t1c_enhancing() -> Probe:
    # metastases are often many and small, so also score them lesion-wise
    return ucsf_bmsr_label("t1c", UCSF_ENHANCING, lesion_metrics=True)


def ucsf_bmsr_t1c_edema() -> Probe:
    return ucsf_bmsr_label("t1c", UCSF_EDEMA)


def ucsf_bmsr_flair_edema() -> Probe:
    return ucsf_bmsr_label("flair", UCSF_EDEMA)


def ms_samples() -> list[dict[str, Any]]:
    """One FLAIR per patient with its MS lesion mask on the same grid."""
    root = DATA_ROOT / "ms"
    subjects = sorted((root / "images").glob("sub-*"))
    assert subjects, f"no subjects in {root / 'images'}"
    return [
        {
            "subject": sub.name.removeprefix("sub-"),
            "image": sub / "flair.nii.gz",
            "label": root / "labels" / sub.name / "ms_lesions.nii.gz",
        }
        for sub in subjects
    ]


def ms_flair_lesions() -> Probe:
    return partial(
        probe_binary_segmentation,
        samples=ms_samples(),
        label_fn=partial(select_labels, label_ids=(1,)),
        max_negative_ratio=MAX_NEGATIVE_RATIO,
        lesion_metrics=True,
    )


def stroke_samples() -> list[dict[str, Any]]:
    """One DWI per patient with its acute infarct mask on the same grid."""
    root = DATA_ROOT / "stroke"
    subjects = sorted((root / "images").glob("sub-*"))
    assert subjects, f"no subjects in {root / 'images'}"
    return [
        {
            "subject": sub.name.removeprefix("sub-"),
            "image": sub / "dwi.nii.gz",
            "label": root / "labels" / sub.name / "infarct.nii.gz",
        }
        for sub in subjects
    ]


def stroke_dwi_infarct() -> Probe:
    return partial(
        probe_binary_segmentation,
        samples=stroke_samples(),
        label_fn=partial(select_labels, label_ids=(1,)),
        max_negative_ratio=MAX_NEGATIVE_RATIO,
        lesion_metrics=True,
    )


def microbleeds_samples() -> list[dict[str, Any]]:
    """One scan per person, sub-<source><id>/<scan>.nii.gz, with its microbleed mask on the same
    grid."""
    root = DATA_ROOT / "microbleeds"
    subjects = sorted((root / "images").glob("sub-*"))
    assert subjects, f"no subjects in {root / 'images'}"
    samples = []
    for sub in subjects:
        labels = root / "labels" / sub.name
        info = json.loads((labels / "labels.json").read_text())
        samples.append(
            {
                "subject": sub.name.removeprefix("sub-"),
                "image": sub / f"{MICROBLEED_SCANS[info['source']]}.nii.gz",
                "label": labels / "microbleeds.nii.gz",
            }
        )
    return samples


def microbleeds_segmentation() -> Probe:
    """Segmentation of the microbleeds, all sources pooled, also scored lesion-wise."""
    return partial(
        probe_binary_segmentation,
        samples=microbleeds_samples(),
        label_fn=partial(select_labels, label_ids=(1,)),
        max_negative_ratio=MAX_NEGATIVE_RATIO,
        lesion_metrics=True,
    )


def vs_segmentation() -> Probe:
    """Vestibular schwannoma on contrast T1, one scan per person from crossMoDA and VS-MC-RC2."""
    return partial(
        probe_binary_segmentation,
        samples=tsv_samples("vestibular_schwannoma", "vs_segmentation"),
        label_fn=partial(select_labels, label_ids=(1,)),
        max_negative_ratio=MAX_NEGATIVE_RATIO,
    )


def aneurysm_segmentation() -> Probe:
    """Intracranial aneurysms on TOF-MRA, one scan per patient from TopAneu and RSNA, also scored
    lesion-wise. A TopAneu mask holds the location class of each aneurysm."""
    return partial(
        probe_binary_segmentation,
        samples=tsv_samples("aneurysm", "aneurysm_segmentation"),
        label_fn=nonzero,
        max_negative_ratio=MAX_NEGATIVE_RATIO,
        lesion_metrics=True,
    )


def tsv_samples(dataset: str, task: str, target_type: type = float) -> list[dict[str, Any]]:
    """One subject per row of DATA_ROOT/<dataset>/<task>.tsv: its image and label, relative to
    DATA_ROOT/<dataset>, or its target."""
    root = DATA_ROOT / dataset
    with (root / f"{task}.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert rows, f"no subjects in {root / f'{task}.tsv'}"
    return [
        {
            "subject": row["subject"],
            "image": root / row["image"],
            **(
                {"label": root / row["label"]}
                if "label" in row
                else {"target": target_type(row["target"])}
            ),
        }
        for row in rows
    ]


def adni_diagnosis() -> Probe:
    return partial(
        probe_multiclass_classification, samples=tsv_samples("adni", "adni_diagnosis", int)
    )


def adni_mci_conversion() -> Probe:
    return partial(
        probe_binary_classification, samples=tsv_samples("adni", "adni_mci_conversion", int)
    )


def adni_wmh_flair() -> Probe:
    return partial(probe_regression, samples=tsv_samples("adni", "adni_wmh_flair"))


def adni_wmh_t1() -> Probe:
    return partial(probe_regression, samples=tsv_samples("adni", "adni_wmh_t1"))


def adni_anatomy_label(label_ids: tuple[int, ...]) -> Probe:
    return partial(
        probe_binary_segmentation,
        samples=tsv_samples("adni", "adni_anatomy"),
        label_fn=partial(select_labels, label_ids=label_ids),
        max_negative_ratio=MAX_NEGATIVE_RATIO,
    )


def adni_hippocampus() -> Probe:
    return adni_anatomy_label(SYNTHSEG_HIPPOCAMPUS)


def adni_amygdala() -> Probe:
    return adni_anatomy_label(SYNTHSEG_AMYGDALA)


def adni_temporal_horns() -> Probe:
    return adni_anatomy_label(SYNTHSEG_INFERIOR_LATERAL_VENTRICLES)


def adni_lateral_ventricles() -> Probe:
    return adni_anatomy_label(SYNTHSEG_LATERAL_VENTRICLES)


def adni_cortex() -> Probe:
    return adni_anatomy_label(SYNTHSEG_CORTEX)


def harvard_habs_pacc_decline() -> Probe:
    return partial(
        probe_regression, samples=tsv_samples("harvard_habs", "harvard_habs_pacc_decline")
    )


def harvard_habs_tau_metatemporal() -> Probe:
    return partial(
        probe_regression, samples=tsv_samples("harvard_habs", "harvard_habs_tau_metatemporal")
    )


def harvard_habs_amyloid() -> Probe:
    return partial(probe_regression, samples=tsv_samples("harvard_habs", "harvard_habs_amyloid"))


def harvard_habs_ptau217() -> Probe:
    return partial(probe_regression, samples=tsv_samples("harvard_habs", "harvard_habs_ptau217"))


def habs_hd_diagnosis() -> Probe:
    return partial(
        probe_multiclass_classification,
        samples=tsv_samples("habs_hd", "habs_hd_diagnosis", int),
    )


def habs_hd_amyloid() -> Probe:
    return partial(probe_regression, samples=tsv_samples("habs_hd", "habs_hd_amyloid"))


def habs_hd_tau() -> Probe:
    return partial(probe_regression, samples=tsv_samples("habs_hd", "habs_hd_tau"))


def habs_hd_white_matter() -> Probe:
    return partial(probe_regression, samples=tsv_samples("habs_hd", "habs_hd_white_matter"))


# tasks on the same images are listed together: run in this order, they share one embedding
TASKS: dict[str, Callable[[], Probe]] = {
    task.__name__: task
    for task in [
        ucsf_bmsr_t1c_enhancing,
        ucsf_bmsr_t1c_edema,
        ucsf_bmsr_flair_edema,
        ms_flair_lesions,
        stroke_dwi_infarct,
        microbleeds_segmentation,
        vs_segmentation,
        aneurysm_segmentation,
        adni_diagnosis,
        adni_hippocampus,
        adni_amygdala,
        adni_temporal_horns,
        adni_lateral_ventricles,
        adni_cortex,
        adni_mci_conversion,
        adni_wmh_flair,
        adni_wmh_t1,
        harvard_habs_pacc_decline,
        harvard_habs_amyloid,
        harvard_habs_ptau217,
        harvard_habs_tau_metatemporal,
        habs_hd_diagnosis,
        habs_hd_white_matter,
        habs_hd_amyloid,
        habs_hd_tau,
    ]
}

HEADLINE_METRICS: dict[str, str] = {
    "ucsf_bmsr_t1c_enhancing": "dice",
    "ucsf_bmsr_t1c_edema": "dice",
    "ucsf_bmsr_flair_edema": "dice",
    "ms_flair_lesions": "dice",
    "stroke_dwi_infarct": "dice",
    "microbleeds_segmentation": "dice",
    "vs_segmentation": "dice",
    "aneurysm_segmentation": "dice",
    # macro one-vs-rest
    "adni_diagnosis": "auroc",
    "adni_hippocampus": "dice",
    "adni_amygdala": "dice",
    "adni_temporal_horns": "dice",
    "adni_lateral_ventricles": "dice",
    "adni_cortex": "dice",
    "adni_mci_conversion": "auroc",
    "adni_wmh_flair": "r2",
    "adni_wmh_t1": "r2",
    "harvard_habs_pacc_decline": "r2",
    "harvard_habs_amyloid": "r2",
    "harvard_habs_ptau217": "r2",
    "harvard_habs_tau_metatemporal": "r2",
    "habs_hd_diagnosis": "auroc",
    "habs_hd_amyloid": "r2",
    "habs_hd_tau": "r2",
    "habs_hd_white_matter": "r2",
}

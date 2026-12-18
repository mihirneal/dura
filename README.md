# Dura

Dura is an evaluation suite for structural MRI foundation models on restricted-access datasets: ones that can't be redistributed publicly. The evals are model-agnostic: each model is a wrapper file in [src/dura/models/](src/dura/models/) with its own transform, and its code comes in as an optional dependency.

## Installation

```bash
git clone <dura repo> dura && cd dura
uv sync --extra nanobrain   # one extra per model you want to run
uv run pytest               # needs a GPU
```

Model extras point at local clones next to dura (see `[tool.uv.sources]` in [pyproject.toml](pyproject.toml)).

## Usage

```bash
uv run python -m dura.run <model> <output_dir> --model-kwargs ckpt_path=/path/to/ckpt.pt
```

Each task writes `<output_dir>/<task>.json`, and tasks that already have a result are skipped. `--tasks` runs a subset, and `--help` lists the registered models and tasks.

Tasks on the same images (the two UCSF-BMSR T1c tasks, ADNI diagnosis and the five anatomy tasks) are listed together, and run one after another in one call they embed the images once.

The global tasks (classification and regression) use a light attention probe in 5-fold CV. It pools the model's last-layer patch tokens with one learned query (a softmax over the tokens, then a linear head), so it can weight the regions that matter, and its weights are a per-subject attention map. Its weight decay and epochs are picked by inner CV, and it is refit with three seeds. It needs a GPU, and keeps every subject's tokens on it (~25 GB for 500 subjects at patch 4). Segmentation uses a linear probe on each patch token.

| Model | Extra | Kwargs |
|---|---|---|
| `nanobrain` | `nanobrain` | `ckpt_path`, `src` (the source tree the checkpoint was trained with); with `seed`, the same architecture with random init weights, a no-pretraining baseline |
| `walnut` | none | `ckpt_path`, `src`. Pretrained checkpoints and Walnut+ clinical fine-tunes |
| `walnut_legacy` | brainmarks-smri | `ckpt_path` |

nanobrain and walnut are one family, the 3D ViT-MAE, and share one wrapper ([walnut.py](src/dura/models/walnut.py)): it imports the model code from `src` and nowhere else, runs the checkpoint's own transform with a precomputed brain mask (see below) and reads the encoder's tokens on the model's own patch grid, e.g. 4 mm for patch 4. `walnut_legacy`, in the same file, is the earlier public release (walnut-v0-1 on the HF hub), a different codebase with 8 mm patches.

## Datasets

The releases sit behind logins or data use agreements, so each one is downloaded by hand and nothing here downloads data. The data lives in `DURA_DATA_ROOT` (default `/data/mihir-stuff/dura`), a release's eval subjects in `<name>/`. The nii.gz are used exactly as released: dura does no preprocessing, each model's `transform` does its own on the fly.

Brain masks live in `DURA_DATA_ROOT/brain_masks/<image path relative to DURA_DATA_ROOT>` (uint8 on the image grid, 1 = SynthSeg label > 0). They are made by nanobrain's `experiments/climb/dura_brain_masks.py`, which skips masks that already exist, so rerun it after adding images.

| Dataset | Tasks | Metric |
|---|---|---|
| ucsf_bmsr | `ucsf_bmsr_t1c_enhancing`, `ucsf_bmsr_t1c_edema`, `ucsf_bmsr_flair_edema` | dice; lesion F1 on enhancing |
| ms | `ms_flair_lesions` | dice, lesion F1 |
| stroke | `stroke_dwi_infarct` | dice, lesion F1 |
| microbleeds | `microbleeds_segmentation` | dice, lesion F1 |
| vestibular_schwannoma | `vs_segmentation` | dice |
| aneurysm | `aneurysm_segmentation` | dice, lesion F1 |
| adni | `adni_diagnosis`, `adni_mci_conversion`, `adni_wmh_flair`, `adni_wmh_t1`, `adni_hippocampus`, `adni_amygdala`, `adni_temporal_horns`, `adni_lateral_ventricles`, `adni_cortex` | AUROC, R², dice |
| harvard_habs | `harvard_habs_pacc_decline`, `harvard_habs_amyloid`, `harvard_habs_ptau217`, `harvard_habs_tau_metatemporal` | R² |
| habs_hd | `habs_hd_diagnosis`, `habs_hd_white_matter`, `habs_hd_amyloid`, `habs_hd_tau` | AUROC, R² |

**ucsf_bmsr**: [UCSF-BMSR](https://imagingdatasets.ucsf.edu/dataset/1) v1.3 ([Rudie et al. 2024](https://doi.org/10.1148/ryai.230126)), brain metastasis segmentation. 199 visits, one per patient, with T1post, FLAIR and the BraTS-METS 2023 labels. Each task segments one label: enhancing tumor on T1c, and edema on T1c and on FLAIR. Enhancing tumor is also scored lesion-wise like `ms_flair_lesions`, since the number of metastases matters and small ones barely move dice.

```bash
uv run python datasets/ucsf_bmsr/make_manifest.py /data/smri-datasets/UCSF-BMSR   # freeze the subjects
uv run python datasets/ucsf_bmsr/make_dataset.py /data/smri-datasets/UCSF-BMSR $DURA_DATA_ROOT/ucsf_bmsr
```

**ms**: multiple sclerosis white matter lesions on FLAIR, 200 patients with one scan each, pooled from three releases. Every patient has MS, so there are no healthy controls.

| Source | Patients | FLAIR | Labels |
|---|---|---|---|
| [MS3SEG](https://huggingface.co/Bawil/MS3SEG) | 100 | 2D axial, 0.9 mm in-plane, ~7 mm between slices; one center, 1.5T Toshiba Vantage Elan | expert lesion mask |
| [3D-MR-MS](https://lit.fe.uni-lj.si/en/research/resources/3D-MR-MS/) ([Lesjak et al. 2018](https://doi.org/10.1007/s12021-017-9348-7)) | 30 | 3D, 0.8 × 0.47 × 0.47 mm; 3T Siemens | 3-rater consensus lesion mask |
| [MSLesSeg](https://doi.org/10.6084/m9.figshare.27919209) ([Guarnera et al. 2025](https://doi.org/10.1038/s41597-025-05250-y)) | 70 of 75 | first native scan, mostly 2D with 2.3-5 mm slices; Philips, GE and Siemens at 1.5T and 3T | lesion mask, drawn in MNI space |

`ms_flair_lesions` segments the lesions, with patients from all three sources in every CV fold, and reports:
- dice;
- lesion-wise detection (26-connected components, detected on any overlap): per-subject lesion F1, sensitivity by lesion size, false positive lesions per scan and lesion count r.

The images are the released FLAIRs (symlinks); [make_dataset.py](datasets/ms/make_dataset.py) only touches labels, writing every mask as uint8 0/1 on its FLAIR grid (MS3SEG releases 0/255). Most 3D-MR-MS masks put the origin half a voxel off the FLAIR's, so they are rewritten with the FLAIR's affine. MSLesSeg's masks were drawn on FLAIRs registered to MNI152 1 mm (FSL flirt), so each is mapped back to the native grid with the released flirt matrix; the five patients whose raw FLAIR doesn't match its matrix (correlation < 0.95 with the released registered FLAIR) are left out. Brain masks are SynthSeg 2.0 `--robust` on each FLAIR, cut to the nonzero voxels on the MSLesSeg FLAIRs released skull stripped.

```bash
uv run python datasets/ms/make_dataset.py $DURA_DATA_ROOT/ms --ms3seg /data/mihir-stuff/ms3seg \
    --ljubljana /data/mihir-stuff/ms_raw/3D-MR-MS --mslesseg /data/mihir-stuff/ms_raw/MSLesSeg
uv run python datasets/ms/make_brain_masks.py   # SynthSeg --robust, GPU, or --cpu
```

**stroke**: acute ischemic infarcts on DWI (b1000), 495 patients with one scan each, from two releases. Every patient has an infarct.

| Source | Patients | DWI | Labels |
|---|---|---|---|
| [ISLES 2022](https://zenodo.org/record/7153326) ([Hernandez Petzsche et al. 2022](https://doi.org/10.1038/s41597-022-01875-5)) | 245 of 250 | mostly 2 mm isotropic, some 4.8 mm slices; 3 centers | expert infarct mask; median 7.2 mL (IQR 2.1-24) |
| [SOOP](https://openneuro.org/datasets/ds004889) ([Absher et al. 2024](https://doi.org/10.1038/s41597-024-03667-5)) | 250 of 253 | TRACE, 0.6-1.1 mm in-plane, 6 mm slices; one stroke center | acute lesion mask; median 8.4 mL (IQR 1.7-32) |

`stroke_dwi_infarct` segments the infarct, with patients from both sources in every CV fold, and reports dice and the lesion-wise detection of `ms_flair_lesions`.

The SOOP patients are [soop_manifest.txt](datasets/stroke/soop_manifest.txt): 253 with an acute lesion mask, stratified by lesion volume, none in the nanobrain pretraining split. Left out after review: ISLES cases with empty masks or lesions not bright on DWI, and SOOP patients whose lesion is not bright on DWI, whose chronic infarct is labeled acute, or whose acute and chronic masks are identical. SOOP's chronic infarct masks are not labels: an old infarct is not bright on DWI. The ISLES DWIs are symlinked as released; the SOOP TRACE is written squeezed (it is released with a trailing singleton axis). Masks are written as uint8 0/1 on the DWI grid. Brain masks are SynthStrip 1.8 on each DWI, on CPU.

```bash
uv run python datasets/stroke/make_dataset.py $DURA_DATA_ROOT/stroke \
    --isles /data/smri-datasets/ISLES-2022 --soop /data/connor/brain_datasets/datasets/soop/source
uv run python datasets/stroke/make_brain_masks.py   # SynthStrip 1.8, CPU; --shard i/n per slurm job
**microbleeds**: cerebral microbleeds, the small dark dots on T2*-weighted scans left by small vessel disease and cerebral amyloid angiopathy, one scan per person, 300 scans with microbleeds. Most are a few mm across, below one 4 mm patch.

| Source | People | Scan | Labels |
|---|---|---|---|
| [VALDO 2021](https://valdo.grand-challenge.org) Task 2 | 50 (236 microbleeds) | T2* gradient echo, skull stripped; 3 sites: 0.45 × 0.45 × 4 mm, 0.49 × 0.49 × 0.8 mm, 1 × 1 × 3-4 mm | microbleed masks |
| [AIBL microbleeds](https://data.csiro.au/collection/csiro:50304) (CSIRO collection 50304) | 30 (65) | SWI, 0.94 × 0.94 × 1.75 mm | one voxel per definite microbleed |
| [ADNI](https://adni.loni.usc.edu) GRE, ADNIGO to ADNI3 | 220 of the 395 with microbleeds, sampled with a fixed seed (1,677) | 2D axial T2* GRE, ~0.8 × 0.8 × 4 mm, 3T | Mayo Clinic reads (`MAYOADIRL_MRI_MCH`): a world coordinate per definite microbleed |

- `microbleeds_segmentation` segments the microbleeds, with all sources pooled, and reports dice and the lesion-wise scores of `ms_flair_lesions`.
- An AIBL or ADNI point is drawn as a 1.5 mm ball (a 3 × 3 voxel cross-section), so a prediction counts if it reaches the dot's voxel or its neighbours: the points sit within a voxel of the darkest voxel of the dot (AIBL 1-based voxel indices; ADNI RAS world coordinates, which land on the dots in the dcm2niix affine). Only definite microbleeds are labelled.
- ADNI: each subject's first scan that Mayo read and that IDA still serves (24 of the 6,662 read scans are missing). A 3-echo acquisition is one series per echo in IDA; the read series is used.
- AIBL people are scanned at several visits, and 12 of the 30 also have visits without microbleeds: each keeps their first visit with them.
- Brain masks are [SynthStrip](https://synthstrip.io) 1.8 on each scan (`mri_synthstrip` from FreeSurfer or the `freesurfer/synthstrip:1.8` image, on CPU), cut to the scan's nonzero voxels with their holes filled (the darkest microbleed cores are 0 in some VALDO scans).

```bash
uv run --with dcm2niix==1.0.20250506 python datasets/microbleeds/convert_adni_gre.py \
    /data/mihir-stuff/adni_gre/archive/ADNI_T2Star.zip /data/mihir-stuff/adni_gre/nifti   # IDA download of the read scans
uv run --with openpyxl --with pyreadr python datasets/microbleeds/make_dataset.py $DURA_DATA_ROOT/microbleeds \
    --valdo /data/mihir-stuff/valdo2021/Task2 --aibl /data/mihir-stuff/aibl_cmb_csiro/PublicDataShare_2020 \
    --adni-nifti /data/mihir-stuff/adni_gre/nifti \
    --adni-reads /data/smri-datasets/ADNI/metadata/Tables_18Jun2026/ADNIMERGE2/data/MAYOADIRL_MRI_MCH.rda
uv run python datasets/microbleeds/make_brain_masks.py   # SynthStrip on CPU, mri_synthstrip on PATH
```

**vestibular_schwannoma**: vestibular schwannoma (acoustic neuroma) on contrast enhanced T1. The tumor grows from the vestibular nerve in the bony ear canal and pushes into the cistern beside the brainstem, so it lies outside the brain. Most tumors are small, a median 1 mL, about 15 patches of 4 mm.

| Source | People | Scan | Labels |
|---|---|---|---|
| [crossMoDA 2022](https://crossmoda2022.grand-challenge.org) training source (London, Tilburg) | 210 | ceT1, 0.4 × 0.4 × 1.5 mm (London) and 0.8 × 0.8 × 1.5 mm (Tilburg), whole head | tumor masks (the cochlea label is dropped), 28 after surgery |
| VS-MC-RC2 (TCIA, Oct 2025 metadata) | 185, 534 scans | T1C from routine follow-up, 87% a slab under 80 mm thick over the ear canals, mostly 1.5T, Siemens, GE and Philips | tumor masks |

- `vs_segmentation` segments the tumor on one scan per person, 395 in all: every crossMoDA scan and each VS-MC-RC2 patient's first, scored by dice and the predicted volume against the label's.
- Brain masks are [SynthStrip](https://synthstrip.io) 1.8 on each scan (`mri_synthstrip` from FreeSurfer or the `freesurfer/synthstrip:1.8` image, on CPU), widened by 10 mm and cut to the scan's nonzero voxels with their holes filled. SynthStrip alone keeps on average 55% of each tumor and none of those under 0.1 mL; widened, it keeps every tumor.
- In 3 of the 395 scans part of the mask lies where the image is 0 (beyond the slab), so up to 13% of their tumor can't be seen.
- `scans.tsv` lists every scan with its tumor volume. The VS-MC-RC2 follow-up scans are kept for a growth task, which is on hold: between consecutive untreated visits 18% of the tumors measure at least 20% smaller even when the slice thickness stays the same, while untreated vestibular schwannomas rarely shrink, so a growth label from these masks would mostly be measurement error.

```bash
uv run python datasets/vestibular_schwannoma/make_dataset.py /data/mihir-stuff/crossmoda2022 \
    /data/mihir-stuff/tumor_raw/Vestibular-Schwannoma-MC-RC2 $DURA_DATA_ROOT/vestibular_schwannoma
uv run python datasets/vestibular_schwannoma/make_brain_masks.py   # SynthStrip on CPU, mri_synthstrip on PATH
```

**aneurysm**: intracranial aneurysms on time-of-flight MR angiography, one scan per patient, 300 scans with aneurysms. TOF-MRA images flowing blood: the arteries are bright on flat, saturated tissue in a thin slab around the circle of Willis, at sub-mm resolution. Most aneurysms are a few mm across (median 0.03 mL), below one 4 mm patch.

| Source | Patients (aneurysms) | TOF-MRA | Labels |
|---|---|---|---|
| CHUV, Lausanne ([TopAneu 2026](https://drive.switch.ch/index.php/s/O36U43RkChkNcHd) center-1) | 88 (114) | 0.23-0.44 mm in-plane, 0.45-0.7 mm slices | traced aneurysm masks, each aneurysm labeled with its location (52 classes) and type |
| HUG, Geneva (TopAneu 2026 center-2) | 40 (57) | 0.3-0.39 mm in-plane, 0.5-0.6 mm slices | as above |
| [RSNA Intracranial Aneurysm Detection](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection) training set, many sites | 172 of the 547 with aneurysms, sampled with a fixed seed (206) | 0.2-0.69 mm in-plane, 0.3-1.1 mm slices; Siemens, GE, Philips and Canon, 1.5T and 3T | one point per aneurysm with its location (13 classes) |

- `aneurysm_segmentation` segments the aneurysms, with all sources pooled, and reports dice and the lesion-wise scores of `ms_flair_lesions`. Two TopAneu masks split one aneurysm into two components, so its lesion count holds 173 aneurysms instead of 171.
- An RSNA point sits on the aneurysm sac and is drawn as a 2 mm ball, the size of the median TopAneu aneurysm. Its 9 series that dcm2niix splits into several volumes are left out.
- Scans without aneurysms are left out, and there is no presence task: the share of scans with an aneurysm follows the protocol in both sources (matrix, voxel size, slice count and field strength alone give AUROC 0.67 on RSNA).
- TopAneu's center-5 is left out: its 4xx cases are the Lausanne OpenNeuro cohort (ds003949) and its other 32 cases come from another challenge (INSTED). RSNA patients are anonymized per series and the institution is blank, so RSNA can't be checked for overlap with TopAneu by ID.
- Brain masks are [SynthStrip](https://synthstrip.io) 1.8 on each scan, widened by 5 mm. SynthStrip alone cuts the internal carotid at the skull base: it left 61 of TopAneu's 171 aneurysms partly or entirely outside (5 entirely), and 51 of the 206 RSNA points. With the margin, 366 of the 374 lesions are entirely inside and 4 entirely outside, without the eyes, scalp and neck that a head mask adds.

```bash
uv run --no-project --with dcm2niix --with pydicom --with pandas --with nibabel python datasets/aneurysm/convert_rsna.py \
    <raw RSNA dir> <RSNA nifti dir>
uv run python datasets/aneurysm/make_dataset.py $DURA_DATA_ROOT/aneurysm --topaneu <raw TopAneu dir> \
    --rsna <raw RSNA dir> --rsna-nifti <RSNA nifti dir>
uv run python datasets/aneurysm/make_brain_masks.py   # SynthStrip on CPU, mri_synthstrip on PATH; --shard i --shards n per slurm job
```

**adni**: [ADNI](https://adni.loni.usc.edu) 3T scans from ADNIGO to ADNI4, converted from the DICOMs with dcm2niix, with labels from the ADNIMERGE2 tables of the 18 Jun 2026 download. ADNI1 is left out: it is mostly 1.5T and has no FLAIR. Each task has its own 500 subjects with one scan each, except the five anatomy tasks, which segment the diagnosis subjects: 1,225 subjects in all. ADNI's diagnosis comes from the same cognitive tests a clinician already has, so it is only a sanity check. The other tasks are things MRI itself shows: prognosis, small vessel disease and atrophy of the regions that separate Alzheimer's disease from normal aging.

| Task | Input | Target | Subjects | Metric |
|---|---|---|---|---|
| `adni_diagnosis` | T1 | CN, MCI or dementia | 167, 166, 167 | macro one-vs-rest AUROC |
| `adni_mci_conversion` | T1 of an MCI subject | dementia within 3 years | 500, 119 convert | AUROC |
| `adni_wmh_flair` | 3D FLAIR | log white matter hyperintensity volume as a % of cranial volume (UC Davis) | 500 | R² |
| `adni_wmh_t1` | T1 of the same session | the same | 500 | R² |
| `adni_hippocampus` | T1 | hippocampus segmentation (SynthSeg) | the diagnosis subjects | dice |
| `adni_amygdala` | T1 | the same for the amygdala | the same | dice |
| `adni_temporal_horns` | T1 | the same for the temporal horns (inferior lateral ventricles) | the same | dice |
| `adni_lateral_ventricles` | T1 | the same for the lateral ventricles | the same | dice |
| `adni_cortex` | T1 | the same for the cerebral cortex | the same | dice |

- Each task takes each subject's first eligible scan and samples 500 subjects with a fixed seed: diagnosis with balanced classes, MCI conversion keeping every converter.
- The anatomy labels are SynthSeg 2.0 robust segmentations of each T1 as released, on SynthSeg's 1 mm grid, with both hemispheres as one region ([make_labels.py](datasets/adni/make_labels.py)). The regions are the ones that separate Alzheimer's disease from normal aging: the lateral ventricles grow with age in everyone, the hippocampus, amygdala and temporal horns change much faster in Alzheimer's disease, and the cortex thins. The cortex is a 2-3 mm ribbon, so it also tests fine detail. The probe also scores the predicted volumes against SynthSeg's across subjects (`volume_r2`, `volume_r`), so the atrophy is measured as well as the boundaries.
- WMH uses 3D FLAIR only. ADNIGO/2 FLAIR is 2D with 5mm slices, on which UC Davis measures about twice as much WMH at the same age.
- Each session uses one T1: distortion corrected before the uncorrected copy, first scan before repeat, full before accelerated.

```bash
uv run --group datasets python datasets/adni/make_manifest.py /data/smri-datasets/ADNI   # freeze the subjects
uv run --group datasets python datasets/adni/make_dataset.py /data/smri-datasets/ADNI $DURA_DATA_ROOT/adni
uv run --group datasets python datasets/adni/make_labels.py $DURA_DATA_ROOT/adni   # SynthSeg, GPU, or --cpu
```

**harvard_habs**: [Harvard Aging Brain Study (HABS)](https://habs.mgh.harvard.edu) (Data Release 3, Synapse PDR3), 3T ADNI MPRAGE T1w scans (350 participants, 572 scans across the four tasks): the cognitive trajectory from the scan onward, PiB amyloid PET, plasma p-tau217 and Flortaucipir (FTP) tau PET in the temporal meta-ROI, all from the image alone. Each task keeps everyone with its target.

| Task | Input | Target | Subjects | Metric |
|---|---|---|---|---|
| `harvard_habs_pacc_decline` | baseline T1 | OLS PACC96 slope (points/yr) over ≥4 assessments spanning ≥2 years (as in A4), counting assessments from 180 d before the scan onward | 321 | R² |
| `harvard_habs_amyloid` | baseline T1 | PiB DVR in the frontal, lateral and retrosplenial (FLR) composite, from the PET nearest the scan within 180 d | 324 | R² |
| `harvard_habs_ptau217` | baseline T1 | log plasma %p-tau217 (C2N), from the draw nearest the scan within 365 d | 300 | R² |
| `harvard_habs_tau_metatemporal` | T1 nearest the first FTP PET that has a T1 within 180 d | volume-weighted Flortaucipir SUVR over the 12 bilateral temporal meta-ROI regions (FreeSurfer 6) | 254 | R² |

- The release's T1s are 4D `(x, y, z, 1)`, so [make_dataset.py](datasets/harvard_habs/make_dataset.py) writes 3D copies (same voxels and affine) into `$DURA_DATA_ROOT/harvard_habs/images/`.
- Brain masks are [SynthStrip](https://synthstrip.io) 1.8 on each T1w scan, run on CPU ([make_brain_masks.sbatch](datasets/harvard_habs/make_brain_masks.sbatch)).

```bash
uv run --group datasets python datasets/harvard_habs/make_manifest.py <raw Harvard HABS dir>
uv run --group datasets python datasets/harvard_habs/make_dataset.py <raw Harvard HABS dir> $DURA_DATA_ROOT/harvard_habs
sbatch datasets/harvard_habs/make_brain_masks.sbatch $DURA_DATA_ROOT/harvard_habs/synthstrip_manifest.tsv   # SynthStrip 1.8 on CPU, mri_synthstrip on PATH
```

**habs_hd**: [HABS-HD](https://apps.unthsc.edu/itr/researchers) (Health & Aging Brain Study - Health Disparities, Release 8, 06 Dec 2026), 3T `SAG_MPRAGE` T1w scans (Siemens Vida and Skyra, converted from DICOMs with dcm2niix), 1,758 participants and 1,783 scans across the four tasks. The suite's one multi-ethnic cohort: each task draws 500 participants at random in equal thirds of Black, Hispanic and Non-Hispanic White, so every score can also be read within each group.

| Task | Input | Target | Subjects | Metric |
|---|---|---|---|---|
| `habs_hd_diagnosis` | first T1 with a clinical visit within 90 d | adjudicated CU, MCI or dementia (`CDX_COG`), balanced across diagnosis and group (55 or 56 per cell) | 500 | macro one-vs-rest AUROC |
| `habs_hd_white_matter` | same rule | the clinical read's white matter hyperintensity rating (0 to 3) at that visit | 500 | R² |
| `habs_hd_amyloid` | T1 nearest the florbetaben PET, within 180 d | global centiloids | 500 | R² |
| `habs_hd_tau` | T1 nearest the PI-2620 PET, within 180 d | medial temporal SUVR | 500 | R² |

- [convert_t1.py](datasets/habs_hd/convert_t1.py) lists every T1w series in the DICOM archive and converts the 1,783 scans the tasks use with dcm2niix 1.0.20260724; `<raw HABS-HD dir>` also holds the release's `HABS-HD-meta.zip`.
- Brain masks are [SynthStrip](https://synthstrip.io) 1.8 on each T1w scan, run on CPU ([make_brain_masks.sbatch](datasets/habs_hd/make_brain_masks.sbatch)).
- [baselines.py](datasets/habs_hd/baselines.py) prints what demographics predict on every task, for everyone and within each group, with linear models in the probes' 5 folds. Given a model's results directory it adds the model's score, the score of demographics plus the model's predictions, and the gain with a bootstrap interval.

Demographics alone (age, sex, education, ethnicity), the bar a model's features have to add to:

| Task | Metric | All | Black | Hispanic | White |
|---|---|---|---|---|---|
| `habs_hd_diagnosis` | AUROC | 0.615 | 0.628 | 0.648 | 0.567 |
| `habs_hd_white_matter` | R² | 0.302 | 0.299 | 0.194 | 0.325 |
| `habs_hd_amyloid` | R² | 0.152 | 0.087 | 0.093 | 0.154 |
| `habs_hd_tau` | R² | 0.129 | 0.158 | 0.164 | 0.050 |

```bash
uv run --group datasets python datasets/habs_hd/convert_t1.py <habs-hd-t1.zip> <raw HABS-HD dir>   # list the series, convert the eval's scans
uv run --group datasets python datasets/habs_hd/make_manifest.py <raw HABS-HD dir>
uv run --group datasets python datasets/habs_hd/make_dataset.py <raw HABS-HD dir> $DURA_DATA_ROOT/habs_hd
sbatch datasets/habs_hd/make_brain_masks.sbatch $DURA_DATA_ROOT/habs_hd/synthstrip_manifest.tsv   # SynthStrip 1.8 on CPU, mri_synthstrip on PATH
uv run python datasets/habs_hd/baselines.py
```

## Adding a model

1. Add `src/dura/models/my_model.py`. Import your official model code rather than copying it, and add it as an optional dependency in [pyproject.toml](pyproject.toml):

    ```toml
    [project.optional-dependencies]
    my-model = ["my-model"]
    ```

2. Implement a `ModelTransform` and a `ModelWrapper` ([src/dura/models/base.py](src/dura/models/base.py)), and a `@register_model` constructor that takes string kwargs (`--model-kwargs key=value`) and returns both:

    ```python
    @register_model
    def my_model(ckpt_path: str) -> tuple[MyTransform, MyModelWrapper]:
        return MyTransform(), MyModelWrapper(load_my_model(ckpt_path))
    ```

    - `transform(img)`: the raw `nib.Nifti1Image` → `{"image": [X Y Z], "mask": [X Y Z], "affine": [4 4]}`. All of the model's preprocessing (reorienting, resampling, cropping, masking, normalization) happens here, on the fly in the data loader workers. The shape must be the same for every image, and the affine maps the grid to world space. An optional `fit(images)` precomputes global parameters on a task's raw images.
    - `dense_embed(images, mask)`: `[B X Y Z]` → `[B Gx Gy Gz C]`, a patch grid that tiles `X Y Z` exactly. Every probe reads these tokens.

    Segmentation labels are resampled onto the model's grid to train the probe, and the predictions are mapped back to the labels' native grid for scoring, so every model is scored on the same voxels. [src/dura/models/walnut.py](src/dura/models/walnut.py) is a full example.

To keep a model out of this repo instead, put the same file in `my_repo/src/dura/models/` (no `__init__.py` files) and install dura in your repo's environment: models are found by [namespace package plugin discovery](https://packaging.python.org/en/latest/guides/creating-and-discovering-plugins/#using-namespace-packages).

## Adding a dataset

- **Curation scripts** live in [datasets/](datasets/), one folder per dataset: `make_manifest.py` picks the eval subjects and freezes them in the tracked `manifest.txt`, and `make_dataset.py` links them in from the release unchanged.
- **Tasks** live in [src/dura/tasks.py](src/dura/tasks.py): each lists its samples' nii.gz paths and binds them to a probe in [src/dura/probe.py](src/dura/probe.py).

## License

The code is under the [MIT License](LICENSE). Each dataset keeps its original license.

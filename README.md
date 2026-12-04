# ECG deep learning: fine-grained ST supervision and multi-stream models (PTB-XL → CPSC2018, PhysioNet ecg-arrhythmia)

Analysis code for the manuscript on zero-shot transfer of ST-T abnormality detection from PTB-XL to external 12-lead ECG cohorts (CPSC2018; PhysioNet/CinC `ecg-arrhythmia` 1.0.0, Chapman-Shaoxing and Ningbo).

This repository contains code only. No ECG data, labels, model weights or result files are included. All datasets are public and must be downloaded separately:

- PTB-XL 1.0.3 (PhysioNet, CC BY 4.0)
- CPSC2018 (PhysioNet/CinC Challenge 2020 redistribution, CC BY 4.0)
- ecg-arrhythmia 1.0.0 (PhysioNet, CC BY 4.0)

## Requirements

Python 3 with numpy, pandas, scipy, scikit-learn, torch (CUDA optional; CPU works), wfdb, python-docx (only for manuscript conversion scripts, which are not included here).

## Paths

Scripts were written for Windows and use hard-coded local paths (for example `D:\Cby\AI_public_data\...`). Edit the `LABELS`, `CACHE`, `OUT` and `PTBXL_ROOT` constants at the top of each script to match your local layout before running.

## Scripts

Pre-specified baseline (SAP v1, PTB-XL → CPSC2018):

- `build_labels.py` – SCP-ECG to diagnostic-class mapping for PTB-XL and CPSC2018
- `cache_signals.py` – float16 signal cache (first 5,000 samples; short records zero-padded)
- `train_eval.py` – 1D-ResNet baseline, 12/6/3-lead variants, seeds 0–2
- `aggregate.py` – summary tables

Fine-grained ST supervision and three-stream model (SAP v2):

- `check_fold9_v2.py` … `check_fold9_v5.py` – fold-9-only design studies (folds 1–8 for training, fold 9 for validation)
- `cache_v2.py` – 0.5–45 Hz zero-phase filtering, R-peak detection and median-beat extraction
- `train_eval_v2.py` – M0–M3 models (M3 = BeatOD-VRep), PTB-XL fold 10 and CPSC2018 evaluation
- `aggregate_v2.py` – summary tables

Second external cohort (PhysioNet ecg-arrhythmia 1.0.0):

- `download_ecg_arrhythmia.py`, `inspect_chapman.py` – acquisition, integrity checks and subcohort split (Chapman: record IDs JS00001–JS10646; Ningbo: JS10647–JS45551)
- `prep_chapman_v2.py` – SNOMED-CT label mapping (code sets are defined at the top of the file) and median-beat cache
- `eval_chapman_v2.py` – zero-shot evaluation of the 24 trained checkpoints; no retraining or threshold changes

Post hoc analyses reported as such in the manuscript:

- `compare_m3_vs_m2.py` – paired comparison of M3 and M2
- `audit_chapman_subcohort.py` – within-site label-coding audit
- `sensitivity_af_flutter.py` – AF-or-flutter sensitivity analysis

## Reproducibility notes

- Fixed seeds `{0, 1, 2}`; ensemble = mean of the three seed probabilities.
- Thresholds (Youden) are selected on PTB-XL fold 9 and fixed for external cohorts.
- Patient-level bootstrap for PTB-XL fold 10; record-level bootstrap for external cohorts; 2,000 resamples.

## Citation

Manuscript: [title and journal to be added on acceptance].

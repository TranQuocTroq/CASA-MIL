# CASA-MIL: reproducibility materials (BrainSAIL, 4-shot and 8-shot)

This folder holds everything needed to check and re-run the CASA-MIL results on BrainSAIL:
the exact fold splits and support sets, the configuration, the per-run results of all
20 fold–seed runs per setting, and the full training log of every run.

Code version: commit `a2ab83a` of this repository.

## Contents

| Path | What it is |
|---|---|
| `splits/4shot/split_{0..3}.csv`, `splits/8shot/split_{0..3}.csv` | Patient-level 4-fold splits. Columns `train` (the K-shot support set), `val`, `test`. Case IDs are de-identified (`MRI_xx`). |
| `configs/casa_mil_4shot.yaml`, `configs/casa_mil_8shot.yaml` | All hyperparameters used for the runs below. |
| `results/fold_by_seed_results.csv` | One row per run (2 settings × 5 seeds × 4 folds = 40 rows): test AUC / F1 / BACC, the validation scores of the selected snapshot, and the per-class thresholds tuned on validation. |
| `results/seed_level_results.csv` | Per seed: mean over the 4 test folds, and the pooled (all test folds concatenated) metrics. |
| `results/summary.csv` | Mean ± SD across the 5 seed-level averages. |
| `logs/casa_mil_<shot>shot_seed<seed>.log` | Full console log of each run: per-epoch training loss, validation loss, validation AUC / F1 / BACC, early stopping, selected thresholds and per-fold test results. |
| `scripts/run_all.py` | Re-runs (from the repository root) all 10 (shot, seed) jobs with the settings above. |
| `scripts/aggregate_results.py` | Rebuilds the result tables from the runs' `summary.json` files. |

## Protocol

- 81 patients, 4 patient-level folds. Every patient appears in exactly one test fold; train, val and test are disjoint within each fold.
- The K-shot support set (`train` column) is fixed per fold and shared by all seeds. The 4-shot support set of each fold is a subset of the 8-shot one.
- Seeds 42, 123, 999, 2024 and 777 control model initialisation, feature augmentation and test-time-augmentation noise.
- Model selection (early stopping, top-5 snapshot ensemble) and per-class thresholds use the validation split only. The test fold is evaluated once.
- Reported numbers: average the 4 test folds within each seed, then mean ± SD (ddof = 1) across the 5 seed-level averages.

## Results (BrainSAIL, 5 labels, frozen UniMed-CLIP ViT-L/14 features)

| Setting | AUC (%) | F1 (%) | BACC (%) |
|---|---|---|---|
| 4-shot | 69.42 ± 0.95 | 51.25 ± 1.79 | 62.13 ± 1.11 |
| 8-shot | 71.53 ± 2.16 | 56.71 ± 1.78 | 67.24 ± 2.25 |

Runs were executed on Kaggle with an NVIDIA Tesla T4. GPU kernels are not bit-exact across hardware, so a re-run can differ slightly from these values.

## How to re-run

The raw MRI cannot be shared (hospital privacy rules). Re-running needs the precomputed
UniMed-CLIP feature tensors, the label file `brain_dataset.csv` and the text-anchor file.

```bash
# from the repository root
pip install -r requirements.txt
python reproducibility/scripts/run_all.py \
    --split_root   reproducibility/splits \
    --features_dir /path/to/unimedclip_features \
    --dataset_csv  /path/to/brain_dataset.csv \
    --anchor_path  /path/to/text_anchors_brain_5class_header_final.pt
python reproducibility/scripts/aggregate_results.py --runs_dir runs --out_dir results_reproduced
```

A single run can also be started directly:

```bash
python main.py --split_dir reproducibility/splits/8shot --seed 42 \
    --max_epochs 50 --lr 1e-4 --patience 15 --n_tta 20 \
    --features_dir ... --dataset_csv ... --anchor_path ... --results_dir runs/8shot
```

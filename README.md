# CASA-MIL: Cross-modal Attention Semantic-Aligned Multiple Instance Learning

[![Watch Demo on YouTube](https://img.shields.io/badge/YouTube-Watch%20Demo-red?style=for-the-badge&logo=youtube)](https://youtu.be/gsW3Ix-EyuQ)
> 🎬 **Video Demo:** [https://youtu.be/gsW3Ix-EyuQ](https://youtu.be/gsW3Ix-EyuQ)

CASA-MIL is a multi-label, few-shot classification framework for brain MRI. It combines a
**Multiple Instance Learning (MIL)** formulation over 2-D FLAIR slices with **CLIP-style
text anchors** for each pathology class, so the model can be trained with very few labeled
cases per class (4-shot / 8-shot) while still aligning visual and semantic representations.

Target classes: `Normal`, `WMH`, `Atrophy`, `Old_Lesion`, `Special`.

## Pipeline

![Pipeline overview](assets/pipeline_overview.png)

## How it works

Each patient case is treated as a *bag* of slice-level feature vectors (extracted once,
offline, by a frozen visual encoder). CASA-MIL extends a cosine-similarity MIL baseline
with three lightweight, parameter-efficient improvements on top of frozen foundation-model
features:

1. **Visual Adapter (CT1)** — a single-layer Transformer models inter-slice context across
   the bag, followed by a near-zero-initialized bottleneck MLP adapter that reduces domain
   discrepancy without disrupting the original pretrained representation.
2. **Semantic-guided Aggregation (CT2)** — a class-specific attention scorer, biased by the
   cosine similarity between slice features and clinical text anchors, builds a separate bag
   representation for each pathology instead of one shared bag for all classes.
3. **Clinical Logic Gate (CT3)** — a parameter-free constraint that suppresses disease
   probabilities whenever the `Normal` class is predicted:
   `P(disease) = P(disease) × (1 − P(Normal))`.

Training combines a **Focal Loss** with a clinical consistency penalty that discourages
Normal and pathological labels from simultaneously receiving high confidence.

📄 For the full architecture (formulas, ablation studies, backbone comparisons, and
experimental results on the BrainSAIL dataset), see the paper below.

## Dataset

Experiments are conducted on **BrainSAIL**, a real-world clinical cohort of 81 FLAIR
brain MRI examinations collected at Hanoi Medical University Hospital (26 axial slices
per case, patient-level multi-label annotations across 5 classes). Robustness is also
evaluated on a cross-source stress test built from the public WMH Challenge, BraTS2020,
and ISLES 2022 datasets.

Patient data is **not** included in this repository (see `.gitignore` and the Notes
section below).

## Results

Main results on BrainSAIL (frozen UniMedCLIP ViT-L/14 features, patient-level 4-fold
cross-validation, mean over 3 seeds):

| Setting | AUC | F1 | Balanced ACC |
|---|---|---|---|
| 4-shot | 62.97% | 53.41% | 64.04% |
| 8-shot | 75.76% | 59.11% | 70.43% |

CASA-MIL outperforms established MIL and few-shot baselines (AB-MIL, DS-MIL, TransMIL,
DTFD-MIL, MHIM-MIL, BiGRU/BiLSTM, MINiT, TOP-MIL, ViLa-MIL) on most metrics in the
8-shot setting, and leads on F1 at 4-shot. Component ablation shows all three modules
(CT1 visual adapter, CT2 semantic-guided aggregation, CT3 clinical logic gate)
contribute cumulative gains over frozen features alone.

Full comparison tables, backbone analysis, cross-source stress test, gate-variant study,
and anchor-source robustness results are reported in the paper.

## Limitations

- BrainSAIL contains only 81 patients from a single clinical center; the `Special`
  class is underrepresented and `Atrophy` frequently co-occurs with `WMH`.
- The cross-source stress test confounds disease label with source cohort (each class
  comes from a different public dataset), so it should not be read as independent
  external clinical validation.
- The model uses frozen 2-D encoders, is evaluated retrospectively, and has not been
  compared against radiologists in a prospective setting.

See Section 6 of the paper for the full discussion.

## Paper

**CASA-MIL: Clinically Aware Spatial-Anchored Few-Shot Multiple Instance Learning
for Brain Disorder Classification from MRI**
Dat Tran, Quoc Trong Tran, Khanh Linh Nguyen — Thuyloi University, Hanoi, Vietnam

📄 [Read the paper](https://drive.google.com/file/d/1I-P9fEz2cODCiGCNsc3h37lyBeALqRX-/view?usp=drive_link)

## Citation

If you use this work, please cite:

```bibtex
@article{tran2026casamil,
  title   = {CASA-MIL: Clinically Aware Spatial-Anchored Few-Shot Multiple Instance
             Learning for Brain Disorder Classification from MRI},
  author  = {Tran, Dat and Tran, Quoc Trong and Nguyen, Khanh Linh},
  institution = {Thuyloi University},
  year    = {2026}
}
```

## Repository structure

```
CASA_MIL/
├── main.py                      # Training + cross-validation entry point
├── models/
│   └── casa_mil.py               # CASA-MIL architecture and loss
├── mil_datasets/
│   └── bag_dataset.py            # MIL bag dataset loader
├── utils/
│   ├── core_utils.py             # Training loop, EMA, TTA inference
│   └── eval_utils.py             # Metrics and optimal threshold search
├── preprocess/
│   ├── skull_strip.py            # DICOM -> NIfTI -> SynthStrip
│   ├── extract_image_features.py # Visual feature extraction
│   ├── extract_text_anchors.py   # Text anchor extraction
│   └── create_splits.py          # Few-shot cross-validation splits
└── requirements.txt
```

## Installation

```bash
git clone <this-repo-url>
cd CASA_MIL
pip install -r requirements.txt
```

`extract_text_anchors.py` additionally clones and installs
[UniMed-CLIP](https://github.com/mbzuai-oryx/UniMed-CLIP) at runtime.
`skull_strip.py` requires [`dcm2niix`](https://github.com/rordenlab/dcm2niix) on your
`PATH` and the [SynthStrip](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/) model
weights.

## Usage

### 1. Preprocess: DICOM → skull-stripped NIfTI

```bash
python preprocess/skull_strip.py \
    --config config.yaml \
    --dicom_dir data/raw_dicom/MRI_001 \
    --case_name MRI_001
```

### 2. Extract slice-level image features

```bash
python preprocess/extract_image_features.py \
    --weights_path /path/to/unimed_clip_vit_l14.pt \
    --nifti_dir    data/stripped/ \
    --output_dir   data/features/ \
    --gpu_id       0 \
    --batch_size   32
```

### 3. Extract text anchors for each class

```bash
python preprocess/extract_text_anchors.py \
    --prompts_csv  data/brain_prompts_5class.csv \
    --weights_path /path/to/unimed_clip_vit_l14_large_text_encoder.pt \
    --output_dir   data/ \
    --output_name  text_anchors.pt
```

### 4. Build few-shot cross-validation splits

```bash
python preprocess/create_splits.py \
    --dataset_csv data/brain_dataset.csv \
    --splits_dir  data/splits \
    --num_folds   4 \
    --val_size    22 \
    --n_fewshot_repeats 1
```

### 5. Train and evaluate CASA-MIL

```bash
python main.py \
    --features_dir data/features/ \
    --split_dir    data/splits/4shot/ \
    --dataset_csv  data/brain_dataset.csv \
    --anchor_path  data/text_anchors.pt \
    --results_dir  results/ \
    --max_epochs   100 \
    --lr           1e-4 \
    --patience     25 \
    --seed         42
```

This runs 4-fold cross-validation, evaluates each fold's test set with a weighted
ensemble of the top-5 snapshots and test-time augmentation, and writes one
`fold_X.pth` checkpoint plus a `summary.json` report to `results/run_seed42/checkpoints/`.

## Notes

- Data (`data/`), trained weights, and results are **not** tracked in this repository —
  see `.gitignore`. Patient data must never be committed.
- Random seeds are fixed throughout (dataset splitting, few-shot sampling, and training)
  for reproducibility.

## License

_TBD — add a license (e.g. MIT, Apache-2.0) before making this repository public._

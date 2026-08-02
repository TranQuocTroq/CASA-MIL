# CASA-MIL: Cross-modal Attention Semantic-Aligned Multiple Instance Learning

[![Watch Demo on YouTube](https://img.shields.io/badge/YouTube-Watch%20Demo-red?style=for-the-badge&logo=youtube)](https://youtu.be/gsW3Ix-EyuQ)
> 🎬 **Video Demo:** [https://youtu.be/gsW3Ix-EyuQ](https://youtu.be/gsW3Ix-EyuQ)

CASA-MIL is a multi-label, few-shot classification framework for brain MRI. It combines a
**Multiple Instance Learning (MIL)** formulation over 2-D FLAIR slices with **CLIP-style
text anchors** for each pathology class, so the model can be trained with very few labeled
cases per class (4-shot / 8-shot) while still aligning visual and semantic representations.

Target classes: `Normal`, `WMH`, `Atrophy`, `Old_Lesion`, `Special`.
## Pipeline

![Pipeline overview](assets/pipeline_overview.jpg)
## How it works

Each patient case is treated as a *bag* of slice-level feature vectors (extracted once,
offline, by a frozen visual encoder). CASA-MIL extends a cosine-similarity MIL baseline
with a visual alignment adapter and a clinical logic gate:

![Base model vs. proposed CASA-MIL model](assets/model_comparison.jpg)

At training time, CASA-MIL:

1. **Dynamic Positional Encoding** — sinusoidal positional encoding, interpolated at
   run time to the actual number of slices in each bag.
2. **Spatial Transformer** — a single-layer Transformer encoder that models context
   across slices within a bag.
3. **Visual Adapter** — a lightweight bottleneck MLP (`d → d/8 → d`) refining
   per-slice features after self-attention.

   ![Visual adapter detail](assets/visual_adapter_detail.jpg)

4. **Semantic-guided Attention** — one attention scorer per class, whose logits are
   biased by the cosine similarity between slice features and learnable text anchors
   (a frozen CLIP text embedding plus a small trainable per-class shift).

   ![Semantic-guided attention detail](assets/semantic_attention_detail.jpg)

5. **Clinical Logic Gate** — a parameter-free constraint that suppresses disease
   probabilities whenever the `Normal` class is predicted:
   `P(disease) = P(disease) × (1 − P(Normal))`.

   ![Clinical logic gate example](assets/clinical_logic_gate_example.jpg)

6. **Focal loss** plus a clinical consistency penalty for training.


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

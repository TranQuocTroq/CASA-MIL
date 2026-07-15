"""CASA-MIL training script with 6-fold cross-validation.

Trains CASA-MIL over all folds defined by the split CSV files, evaluates
each fold on the held-out test set using weighted ensemble + TTA, and saves
one ``.pth`` checkpoint per fold together with a ``summary.json`` report.

Usage:
    python main.py \\
        --features_dir   data/features/ \\
        --split_dir      data/splits/4shot/ \\
        --dataset_csv    data/brain_dataset.csv \\
        --anchor_path    data/text_anchors.pt \\
        --results_dir    results/ \\
        --max_epochs     100 \\
        --lr             1e-4 \\
        --patience       25 \\
        --seed           42
"""

import argparse
import glob
import json
import os
import sys
import warnings

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())

from mil_datasets.bag_dataset import BagDataset
from models.casa_mil import CASA_MIL
from utils.core_utils import train_loop, predict_with_tta
from utils.eval_utils import compute_metrics, find_optimal_thresholds

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def seed_everything(seed: int = 42) -> None:
    """Set seeds for Python, NumPy, and PyTorch for reproducible runs."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


# ---------------------------------------------------------------------------
# Feature augmentation
# ---------------------------------------------------------------------------

def augment_features(features: torch.Tensor, noise_std: float = 0.01) -> torch.Tensor:
    """Apply on-the-fly augmentation to a bag of slice features.

    Three stochastic operations are applied independently:
    - Random slice permutation (p=0.5).
    - Random slice dropout, keeping 70-90 % of slices (p=0.3).
    - Additive Gaussian noise (always applied).

    Args:
        features: Slice feature tensor of shape (S, D).
        noise_std: Standard deviation of the additive noise (default 0.01).

    Returns:
        Augmented feature tensor.
    """
    if torch.rand(1).item() < 0.5:
        features = features[torch.randperm(features.shape[0])]

    if torch.rand(1).item() < 0.3:
        keep_n   = max(int(features.shape[0] * np.random.uniform(0.7, 0.9)), 1)
        features = features[torch.randperm(features.shape[0])[:keep_n]]

    features = features + torch.randn_like(features) * noise_std
    return features


# ---------------------------------------------------------------------------
# Checkpoint saving
# ---------------------------------------------------------------------------

def save_fold_checkpoint(
    fold: int,
    best_snap: dict,
    feat_dim: int,
    n_classes: int,
    save_dir: str,
) -> str:
    """Persist the best EMA snapshot for a fold to a ``.pth`` file.

    The saved dictionary contains:
    - ``model_state``: EMA weight dictionary compatible with ``load_state_dict``.
    - ``opt_thresholds``: Per-class decision thresholds tuned on the val set.
    - ``metadata``: Fold index, validation metrics, and architecture constants.

    Args:
        fold: Zero-based fold index.
        best_snap: Top snapshot dict returned by ``train_loop``.
        feat_dim: Input feature dimension used for this fold.
        n_classes: Number of output classes.
        save_dir: Directory where the ``.pth`` file will be written.

    Returns:
        Absolute path to the saved checkpoint.
    """
    save_path = os.path.join(save_dir, f"fold_{fold}.pth")
    torch.save(
        {
            "model_state":    best_snap["model_state"],
            "opt_thresholds": best_snap["ths"],
            "metadata": {
                "fold":      fold,
                "epoch":     best_snap["epoch"],
                "val_auc":   best_snap["val_auc"],
                "val_bacc":  best_snap["val_bacc"],
                "val_f1":    best_snap["val_f1"],
                "feat_dim":  feat_dim,
                "n_classes": n_classes,
            },
        },
        save_path,
    )
    print(
        f"  [saved] fold_{fold}.pth  "
        f"AUC={best_snap['val_auc']:.4f}  BACC={best_snap['val_bacc']:.4f}"
    )
    return save_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train CASA-MIL with 6-fold cross-validation.")
    parser.add_argument("--features_dir",    type=str, required=True)
    parser.add_argument("--split_dir",       type=str, required=True)
    parser.add_argument("--dataset_csv",     type=str, required=True)
    parser.add_argument("--anchor_path",     type=str, required=True)
    parser.add_argument("--results_dir",     type=str, default="./results")
    parser.add_argument("--checkpoints_dir", type=str, default=None,
                        help="Directory for fold_X.pth files (default: <results_dir>/checkpoints)")
    parser.add_argument("--max_epochs",      type=int,   default=100)
    parser.add_argument("--lr",              type=float, default=1e-4)
    parser.add_argument("--patience",        type=int,   default=25)
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--n_tta",           type=int,   default=10)
    parser.add_argument("--label_cols",      nargs="+",
                        default=["Normal", "WMH", "Atrophy", "Old_Lesion", "Special"])
    args = parser.parse_args()

    seed_everything(args.seed)
    args.n_classes = len(args.label_cols)

    exp_dir = os.path.join(
        args.results_dir,
        f"run_seed{args.seed}",
    )
    os.makedirs(exp_dir, exist_ok=True)

    ckpt_save_dir = args.checkpoints_dir or os.path.join(exp_dir, "checkpoints")
    os.makedirs(ckpt_save_dir, exist_ok=True)
    print(f"\nCheckpoints will be saved to: {ckpt_save_dir}")

    split_files = sorted(glob.glob(os.path.join(args.split_dir, "split_*.csv")))
    if not split_files:
        raise FileNotFoundError(f"No split CSV files found in: {args.split_dir}")
    args.k = len(split_files)
    print(f"Folds: {args.k}")

    text_anchors = torch.load(args.anchor_path, map_location="cpu")
    print(f"Text anchors: {text_anchors.shape}")

    all_test_probs  = []
    all_test_labels = []
    all_test_preds  = []
    fold_results    = []
    saved_ckpts     = []

    for fold in range(args.k):
        split_csv = os.path.join(args.split_dir, f"split_{fold}.csv")
        if not os.path.exists(split_csv):
            print(f"[WARNING] {split_csv} not found, skipping fold {fold}.")
            continue

        print(f"\n{'=' * 60}")
        print(f"Fold {fold + 1} / {args.k}")

        train_ds = BagDataset(split_csv, args.features_dir, "train", args.dataset_csv, args.label_cols)
        val_ds   = BagDataset(split_csv, args.features_dir, "val",   args.dataset_csv, args.label_cols)
        test_ds  = BagDataset(split_csv, args.features_dir, "test",  args.dataset_csv, args.label_cols)
        print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

        sample_feat, _, _ = train_ds[0]
        feat_dim          = sample_feat.shape[-1]
        print(f"Feature dim: {feat_dim}")

        # Compute class-balanced positive weights for the loss.
        train_labels = np.array([train_ds[i][1].numpy() for i in range(len(train_ds))])
        pos_count    = train_labels.sum(axis=0)
        neg_count    = len(train_ds) - pos_count
        pos_weight   = torch.tensor(
            np.clip((neg_count + 1) / (pos_count + 1), 0.8, 4.0), device=DEVICE
        )
        pos_weight[0] = 1.0  # Normal class is balanced by design.

        model = CASA_MIL(
            num_classes=args.n_classes,
            feat_dim=feat_dim,
            text_anchors=text_anchors,
        )

        _, top_ckpts = train_loop(
            model, train_ds, val_ds, args, fold, exp_dir,
            pos_weight=pos_weight, augment_fn=augment_features,
        )

        best_snap = top_ckpts[0]
        saved_path = save_fold_checkpoint(
            fold, best_snap, feat_dim, args.n_classes, ckpt_save_dir
        )
        saved_ckpts.append(saved_path)

        # Weighted ensemble of top-K snapshots on the test set.
        val_ths = best_snap["ths"]
        print(f"Val thresholds: {[f'{t:.3f}' for t in val_ths]}")

        ensemble_probs, ensemble_labels, total_w = None, None, 0.0
        for snap in top_ckpts:
            w = snap["val_auc"] + snap["val_bacc"]
            m = CASA_MIL(
                num_classes=args.n_classes,
                feat_dim=feat_dim,
                text_anchors=text_anchors,
            ).to(DEVICE)
            m.load_state_dict(snap["model_state"], strict=True)
            probs, labels = predict_with_tta(m, test_ds, n_aug=args.n_tta)
            ensemble_probs  = probs * w if ensemble_probs is None else ensemble_probs + probs * w
            ensemble_labels = labels
            total_w        += w

        ensemble_probs /= total_w
        fold_preds      = (ensemble_probs >= np.array(val_ths).reshape(1, -1)).astype(int)

        aucs = [
            roc_auc_score(ensemble_labels[:, i], ensemble_probs[:, i])
            for i in range(ensemble_labels.shape[1])
            if ensemble_labels[:, i].sum() > 0 and (1 - ensemble_labels[:, i]).sum() > 0
        ]
        fold_auc = float(np.mean(aucs)) if aucs else 0.5
        f1, _, bacc = compute_metrics(ensemble_labels, fold_preds, threshold=None)

        print(f"Fold {fold + 1} test: AUC={fold_auc:.4f} | F1={f1:.4f} | BACC={bacc:.4f}")
        fold_results.append({"fold": fold, "auc": fold_auc, "f1": f1, "bacc": bacc})

        all_test_probs.append(ensemble_probs)
        all_test_labels.append(ensemble_labels)
        all_test_preds.append(fold_preds)

    # ---------------------------------------------------------------------------
    # Aggregate results across all folds
    # ---------------------------------------------------------------------------
    if all_test_probs:
        all_probs  = np.concatenate(all_test_probs,  axis=0)
        all_labels = np.concatenate(all_test_labels, axis=0)
        all_preds  = np.concatenate(all_test_preds,  axis=0)

        global_aucs = [
            roc_auc_score(all_labels[:, i], all_probs[:, i])
            for i in range(all_labels.shape[1])
            if all_labels[:, i].sum() > 0 and (1 - all_labels[:, i]).sum() > 0
        ]
        global_auc  = float(np.mean(global_aucs)) if global_aucs else 0.5
        global_f1, _, global_bacc = compute_metrics(all_labels, all_preds, threshold=None)

        print("\n" + "=" * 60)
        print("Global test results (val thresholds per fold)")
        print(f"  AUC  : {global_auc:.4f}")
        print(f"  F1   : {global_f1:.4f}")
        print(f"  BACC : {global_bacc:.4f}")

        print("\nPer-fold averages")
        for metric in ("auc", "f1", "bacc"):
            vals = [r[metric] for r in fold_results]
            print(f"  {metric.upper():<5}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

        summary = {
            "global":       {"auc": global_auc, "f1": global_f1, "bacc": global_bacc},
            "fold_results": fold_results,
            "checkpoints":  saved_ckpts,
            "label_cols":   args.label_cols,
        }
        summary_path = os.path.join(ckpt_save_dir, "summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\nSummary saved: {summary_path}")

    print(f"\nCheckpoints saved ({len(saved_ckpts)} folds):")
    for p in saved_ckpts:
        print(f"  {p}")


if __name__ == "__main__":
    main()

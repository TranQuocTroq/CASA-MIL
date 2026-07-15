import heapq
import os

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from torch.optim.lr_scheduler import CosineAnnealingLR

from utils.eval_utils import compute_metrics, find_optimal_thresholds

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class EMA:
    """Exponential Moving Average of model parameters.

    Maintains a shadow copy of model weights updated with a running average
    after each optimiser step. The shadow weights are typically used for
    validation and inference instead of the live weights.

    Args:
        model: The PyTorch model to track.
        decay: EMA decay coefficient (default 0.99).
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.99) -> None:
        self.model  = model
        self.decay  = decay
        self.shadow = {name: val.clone().float() for name, val in model.state_dict().items()}

    def update(self) -> None:
        """Update shadow weights with the current model parameters."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = (
                    (1.0 - self.decay) * param.data.float()
                    + self.decay * self.shadow[name]
                )

    def apply_shadow(self) -> None:
        """Copy shadow weights into the model (for evaluation)."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name].float())


def train_loop(model, train_ds, val_ds, args, fold: int, exp_dir: str,
               pos_weight=None, augment_fn=None):
    """Train CASA-MIL for one fold and return the top-K checkpoints.

    Uses cosine annealing LR, gradient clipping, and EMA.  The top-K epoch
    snapshots (by 0.5 * AUC + 0.5 * BACC on the validation set) are kept in
    memory and returned for ensembling at test time.

    Args:
        model: Uninitialised CASA-MIL instance.
        train_ds: Training dataset.
        val_ds: Validation dataset.
        args: Namespace with ``lr``, ``max_epochs``, and ``patience``.
        fold: Zero-based fold index (used for checkpoint naming).
        exp_dir: Directory for intermediate epoch checkpoints.
        pos_weight: Per-class positive weight tensor for loss weighting.
        augment_fn: Optional callable ``(features) -> features`` for on-the-fly
                    feature augmentation.

    Returns:
        Tuple of (best_val_auc, top_snapshots) where ``top_snapshots`` is a
        list of up to 5 snapshot dicts sorted by descending composite score.
    """
    model = model.to(DEVICE).float()

    if hasattr(model, "build_optimizer"):
        optimizer = model.build_optimizer(lr_base=args.lr, weight_decay=0.01)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)

    max_epochs = min(getattr(args, "max_epochs", 100), 100)
    scheduler  = CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    ema        = EMA(model, decay=0.99)

    TOP_K      = 5
    ckpt_heap  = []
    best_score = -1e9
    best_val_auc = 0.0
    patience   = getattr(args, "patience", 25)
    no_improve = 0
    all_snapshots = []

    print(f"\n[Fold {fold + 1}] max_epochs={max_epochs} | lr={args.lr:.0e}")

    for epoch in range(max_epochs):
        model.train()
        total_train_loss = 0.0

        for features, label, _ in train_ds:
            features = features.to(DEVICE).float()
            label    = label.to(DEVICE).float()

            if augment_fn is not None:
                features = augment_fn(features)

            logits, loss = model(features, label, pos_weight=pos_weight)
            if torch.isnan(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            ema.update()
            total_train_loss += loss.item()

        scheduler.step()

        # Evaluate with EMA weights; restore live weights afterwards.
        orig = {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}
        ema.apply_shadow()
        v_loss, v_auc, _, v_f1, v_bacc, val_probs, val_labels, _ = validate(model, val_ds)
        for name, param in model.named_parameters():
            if name in orig:
                param.data.copy_(orig[name])

        current_score = 0.5 * v_auc + 0.5 * v_bacc
        ckpt_path     = os.path.join(exp_dir, f"fold_{fold}_ep{epoch + 1:02d}.pt")
        best_th       = find_optimal_thresholds(val_labels, val_probs)

        # Keep only the top-K epoch checkpoints on disk.
        if len(ckpt_heap) < TOP_K or current_score > ckpt_heap[0][0]:
            torch.save(
                {
                    "model_state": {k: v.cpu().clone() for k, v in ema.shadow.items()},
                    "opt_thresholds": best_th,
                },
                ckpt_path,
            )
            heapq.heappush(ckpt_heap, (current_score, epoch, ckpt_path))
            if len(ckpt_heap) > TOP_K:
                _, _, old = heapq.heappop(ckpt_heap)
                if os.path.exists(old):
                    os.remove(old)

        snapshot = {
            "epoch":       epoch + 1,
            "model_state": {k: v.cpu().clone() for k, v in ema.shadow.items()},
            "val_auc":     v_auc,
            "val_bacc":    v_bacc,
            "val_f1":      v_f1,
            "ths":         best_th,
        }
        all_snapshots.append(snapshot)

        if current_score > best_score:
            best_score, best_val_auc, no_improve = current_score, v_auc, 0
            status = f"* Best (score={best_score:.4f})"
        else:
            no_improve += 1
            status = f"patience {no_improve}/{patience}"

        tr_loss = total_train_loss / max(len(train_ds), 1)
        print(
            f"  Ep{epoch + 1:02d} | loss={tr_loss:.3f} | val_loss={v_loss:.3f} "
            f"| AUC={v_auc:.4f} | F1={v_f1:.4f} | BACC={v_bacc:.4f} | {status}"
        )

        if no_improve >= patience:
            break

    all_snapshots.sort(key=lambda x: 0.5 * x["val_auc"] + 0.5 * x["val_bacc"], reverse=True)
    return best_val_auc, all_snapshots[:TOP_K]


def validate(model, dataset):
    """Run inference on a dataset and return aggregated metrics.

    Args:
        model: Model in evaluation mode (EMA weights applied by caller).
        dataset: Iterable dataset yielding (features, label, slide_id).

    Returns:
        Tuple of (avg_loss, macro_auc, 0.0, macro_f1, macro_bacc,
                  all_probs, all_labels, 1.0).
    """
    model.eval()
    all_labels, all_probs = [], []
    total_loss = 0.0

    with torch.no_grad():
        for features, label, _ in dataset:
            features = features.to(DEVICE).float()
            label    = label.to(DEVICE).float()
            logits, loss = model(features, label, epoch=0)
            total_loss  += loss.item()
            all_probs.append(torch.sigmoid(logits).cpu().float().numpy()[0])
            all_labels.append(label.cpu().float().numpy())

    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    auc_list = [
        roc_auc_score(all_labels[:, i], all_probs[:, i])
        for i in range(all_labels.shape[1])
        if all_labels[:, i].sum() > 0 and (1 - all_labels[:, i]).sum() > 0
    ]
    macro_auc = np.mean(auc_list) if auc_list else 0.5
    best_ths  = find_optimal_thresholds(all_labels, all_probs)
    macro_f1, _, macro_bacc = compute_metrics(all_labels, all_probs, threshold=best_ths)

    return (total_loss / len(dataset), macro_auc, 0.0, macro_f1, macro_bacc,
            all_probs, all_labels, 1.0)


def predict_with_tta(model, dataset, n_aug: int = 10, device: str = DEVICE):
    """Run test-time augmentation inference over a dataset.

    Each sample is forwarded ``n_aug`` times with small Gaussian noise added to
    the input features.  The final prediction is the mean over all runs.

    Args:
        model: Model with weights already loaded.
        dataset: Iterable dataset yielding (features, label, slide_id).
        n_aug: Number of augmented forward passes per sample.
        device: Target device string.

    Returns:
        Tuple of (all_probs, all_labels) as numpy arrays of shape (N, C).
    """
    model.eval()
    all_probs_list, all_labels = [], []

    with torch.no_grad():
        for features, label, _ in dataset:
            features = features.to(device).float()
            runs = []
            for _ in range(n_aug):
                noise  = torch.randn_like(features) * 0.01
                logits, _ = model(features + noise, epoch=0)
                runs.append(torch.sigmoid(logits).cpu().float().numpy()[0])
            all_probs_list.append(np.mean(runs, axis=0))
            all_labels.append(label.numpy())

    return np.array(all_probs_list), np.array(all_labels)

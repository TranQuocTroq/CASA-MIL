import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score


def compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold=0.5):
    """Compute macro F1, F2, and balanced accuracy for multi-label classification.

    Args:
        labels: Ground-truth binary array of shape (N, C).
        probs: Predicted probability array of shape (N, C), or binary preds
               when ``threshold`` is None.
        threshold: Decision threshold. Accepts a scalar, a per-class array/list,
                   or None (treats ``probs`` as already-binarised predictions).

    Returns:
        Tuple of (macro_f1, macro_f2, macro_bacc).
    """
    if isinstance(threshold, (list, np.ndarray)):
        preds = (probs >= np.array(threshold).reshape(1, -1)).astype(int)
    elif threshold is None:
        preds = probs.astype(int)
    else:
        preds = (probs >= threshold).astype(int)

    labels = np.atleast_2d(labels)
    preds  = np.atleast_2d(preds)

    from sklearn.metrics import fbeta_score as _fbeta

    n_classes = labels.shape[1]
    f1s, f2s, baccs = [], [], []

    for i in range(n_classes):
        y_true = labels[:, i].astype(int).ravel()
        y_pred = preds[:, i].astype(int).ravel()
        f1s.append(f1_score(y_true, y_pred, zero_division=0))
        f2s.append(_fbeta(y_true, y_pred, beta=2, zero_division=0))
        if y_true.sum() > 0 and (1 - y_true).sum() > 0:
            baccs.append(balanced_accuracy_score(y_true, y_pred))

    macro_f1   = float(np.mean(f1s))
    macro_f2   = float(np.mean(f2s))
    macro_bacc = float(np.mean(baccs)) if baccs else 0.0

    return macro_f1, macro_f2, macro_bacc


def find_optimal_thresholds(labels: np.ndarray, probs: np.ndarray, metric: str = "f1") -> list:
    """Find the per-class decision threshold that maximises a given metric.

    Searches over a dense linear grid combined with empirical quantiles of the
    predicted probabilities for each class.

    Args:
        labels: Ground-truth binary array of shape (N, C).
        probs: Predicted probability array of shape (N, C).
        metric: One of ``"f1"``, ``"bacc"``, or ``"f1+bacc"``.

    Returns:
        List of optimal thresholds, one per class.
    """
    n_classes = labels.shape[1]
    best_thresholds = [0.5] * n_classes

    for i in range(n_classes):
        y_true = labels[:, i]
        y_prob = probs[:, i]

        if y_true.sum() == 0 or (1 - y_true).sum() == 0:
            best_thresholds[i] = 0.5
            continue

        quantiles   = np.quantile(y_prob, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        linear      = np.linspace(max(1e-3, y_prob.min()), min(0.999, y_prob.max()), 100)
        search_grid = np.unique(np.concatenate([linear, quantiles]))

        best_score = -1.0
        best_th    = 0.5

        for th in search_grid:
            preds = (y_prob >= th).astype(int)
            f1   = f1_score(y_true, preds, zero_division=0)
            bacc = balanced_accuracy_score(y_true, preds)

            score = {"f1": f1, "bacc": bacc, "f1+bacc": 0.5 * f1 + 0.5 * bacc}.get(metric, f1)

            if score > best_score:
                best_score = score
                best_th    = th

        best_thresholds[i] = float(best_th)

    return best_thresholds

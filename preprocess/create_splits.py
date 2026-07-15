"""
Multi-label few-shot dataset splitting for BrainSAIL / BrainTACA.

Pipeline:
  1. Fixed, mutually exclusive test sets across outer folds - split ONCE using
     iterative stratification on the entire dataset. The union of test sets
     across K folds covers 100% of the dataset, with each case appearing in
     the test set exactly once.
  2. Fixed validation set for each outer fold, also selected via multi-label
     stratification. Validation sets do not change across few-shot repeats.
  3. Few-shot sampling (one draw per scenario in FEWSHOT_KS, e.g. 4-shot and
     8-shot) occurs ONLY within the training pool of each outer fold, fully
     decoupled from validation/test selection. Supports multiple repeats
     (--n_fewshot_repeats) to evaluate selection variance.
  4. Larger shot scenarios are built incrementally on top of smaller ones
     (e.g. 8-shot contains the 4-shot cases), prioritizing single-label
     cases first to maximize class coverage per slot.

Usage:
    python preprocess/create_splits.py \
        --dataset_csv data/brain_dataset.csv \
        --splits_dir  data/splits \
        --num_folds   6 \
        --val_size    22 \
        --n_fewshot_repeats 1
"""

import argparse
import os
import random

import numpy as np
import pandas as pd

try:
    from skmultilearn.model_selection import IterativeStratification
except ImportError as e:
    raise ImportError(
        "Required dependency 'scikit-multilearn' is missing. "
        "Please install it using: pip install scikit-multilearn"
    ) from e

CLASSES         = ["Normal", "WMH", "Atrophy", "Old_Lesion", "Special"]
PATHO_COLS      = ["WMH", "Atrophy", "Old_Lesion", "Special"]
ORDERED_CLASSES = ["Atrophy", "Old_Lesion", "Special", "WMH", "Normal"]

# Few-shot scenarios to generate, in increasing order. Each scenario is built
# incrementally on top of the previous one (e.g. 8-shot extends 4-shot).
FEWSHOT_KS = [4, 8]


# ---------------------------------------------------------------------------
# Few-shot Sampling
# ---------------------------------------------------------------------------

def get_sorted_candidates(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Returns cases with the target label == 1, sorted by the number of pathological labels (ascending).

    Prioritizes single-label cases to maximize class diversity per sample during few-shot selection.
    """
    subset = df[df[label] == 1].copy()
    subset["num_patho_labels"] = subset[PATHO_COLS].sum(axis=1)
    return subset.sort_values("num_patho_labels")


def select_kshot_train(
    df: pd.DataFrame,
    k: int,
    seed: int,
    initial_set: set = None,
) -> list:
    """Selects `k` training cases per class, prioritizing single-label cases.

    If `initial_set` is provided, starts with those cases and only adds missing ones to reach `k`
    for each class (used to build a larger shot scenario on top of a smaller one).

    IMPORTANT: The input `df` MUST be the training pool of the current outer fold (with val/test excluded)
    to prevent label leakage.
    """
    random.seed(seed)
    np.random.seed(seed)

    selected = set(initial_set) if initial_set is not None else set()

    for cls in ORDERED_CLASSES:
        current_count = sum(
            1 for cid in selected
            if df.loc[df["case_id"] == cid, cls].values[0] == 1
        )
        needed = k - current_count
        if needed <= 0:
            continue

        candidates = get_sorted_candidates(df, cls)
        candidates = candidates[~candidates["case_id"].isin(selected)]

        for _, group in sorted(candidates.groupby("num_patho_labels")):
            group_ids = group["case_id"].tolist()
            random.shuffle(group_ids)
            take       = min(needed, len(group_ids))
            selected.update(group_ids[:take])
            needed    -= take
            if needed == 0:
                break

    return list(selected)


# ---------------------------------------------------------------------------
# Outer-loop Partitioning (Fixed Test/Val Sets)
# ---------------------------------------------------------------------------

def make_outer_test_folds(df: pd.DataFrame, num_folds: int, seed: int) -> list:
    """Partitions the entire dataset into `num_folds` mutually exclusive, multi-label stratified test folds.

    Run only once to establish fixed test sets for each outer fold.

    Returns:
        A list of length `num_folds`, where each element is a list of case_ids belonging
        to the test set of that fold. The union of these sets covers 100% of the dataset
        without duplicates.
    """
    # IterativeStratification does not accept a random_state directly, so the dataframe
    # is shuffled manually beforehand to ensure reproducibility.
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    X = np.arange(len(df)).reshape(-1, 1)
    y = df[CLASSES].values

    stratifier = IterativeStratification(n_splits=num_folds, order=2)

    # skmultilearn uses np.random.choice internally to resolve ties between folds,
    # so numpy must be seeded globally immediately before calling .split().
    np.random.seed(seed)

    test_ids_per_fold = []
    covered = set()
    for _, test_idx in stratifier.split(X, y):
        ids = df.iloc[test_idx]["case_id"].tolist()
        test_ids_per_fold.append(ids)
        covered.update(ids)

    assert len(covered) == len(df), (
        f"Test folds do not cover the entire dataset: covered={len(covered)} / total={len(df)}"
    )
    total_test_rows = sum(len(x) for x in test_ids_per_fold)
    assert total_test_rows == len(df), (
        f"Duplicate case_ids found across test folds: total={total_test_rows} / total={len(df)}"
    )
    return test_ids_per_fold


def make_val_from_pool(pool_df: pd.DataFrame, val_size: int, seed: int) -> list:
    """Extracts a fixed validation set for an outer fold using multi-label stratification.

    Approximates the requested `val_size` (subject to stratification constraints).
    """
    n_splits = max(2, round(len(pool_df) / val_size))

    pool_df = pool_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    X = np.arange(len(pool_df)).reshape(-1, 1)
    y = pool_df[CLASSES].values

    stratifier = IterativeStratification(n_splits=n_splits, order=2)
    np.random.seed(seed)
    _, val_idx = next(stratifier.split(X, y))
    return pool_df.iloc[val_idx]["case_id"].tolist()


def save_split_csv(train_ids: list, val_ids: list, test_ids: list, path: str) -> None:
    """Saves a split to a CSV file, padding columns with NaN to match lengths."""
    max_len = max(len(train_ids), len(val_ids), len(test_ids))
    pad     = lambda lst: lst + [None] * (max_len - len(lst))  # noqa: E731

    out_df = pd.DataFrame({
        "train": pad(train_ids),
        "val":   pad(val_ids),
        "test":  pad(test_ids),
    })
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out_df.to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Main Split Generation Loop
# ---------------------------------------------------------------------------

def generate_splits(
    dataset_csv: str,
    splits_dir: str,
    num_folds: int = 6,
    val_size: int = 22,
    n_fewshot_repeats: int = 1,
    seed: int = 42,
) -> None:
    df = pd.read_csv(dataset_csv)
    print(f"Total cases: {len(df)}")
    for c in CLASSES:
        print(f"  {c}: {int(df[c].sum())} cases")

    # Step 1: Create fixed, mutually exclusive outer test folds (run once).
    test_folds = make_outer_test_folds(df, num_folds=num_folds, seed=seed)
    print(f"\nCreated {num_folds} fixed, mutually exclusive outer test folds covering 100% of the dataset.")
    for i, ids in enumerate(test_folds):
        sub = df[df["case_id"].isin(ids)]
        print(f"  Outer fold {i}: {len(ids)} test cases | " +
              " | ".join(f"{c}={int(sub[c].sum())}" for c in CLASSES))

    for fold in range(num_folds):
        print(f"\n--- Outer Fold {fold} ---")
        test_ids = test_folds[fold]
        pool_df  = df[~df["case_id"].isin(test_ids)].reset_index(drop=True)

        # Step 2: Extract a fixed validation set for this fold.
        val_ids = make_val_from_pool(pool_df, val_size=val_size, seed=seed + fold)
        train_pool_df = pool_df[~pool_df["case_id"].isin(val_ids)].reset_index(drop=True)

        print(f"  Test: {len(test_ids)} | Val: {len(val_ids)} | Train pool: {len(train_pool_df)}")

        assert set(val_ids).isdisjoint(set(test_ids)), "Validation and Test sets overlap!"
        assert set(train_pool_df["case_id"]).isdisjoint(set(val_ids)), "Train pool and Validation sets overlap!"
        assert set(train_pool_df["case_id"]).isdisjoint(set(test_ids)), "Train pool and Test sets overlap!"

        for rep in range(n_fewshot_repeats):
            fewshot_seed = 1000 * fold + rep
            suffix = "" if n_fewshot_repeats == 1 else f"_rep{rep}"

            # Step 3: Build each few-shot scenario incrementally on top of the previous one.
            prev_ids = None
            for i, k in enumerate(FEWSHOT_KS):
                shot_seed = fewshot_seed + 100 * i
                train_ids = select_kshot_train(
                    train_pool_df, k=k, seed=shot_seed, initial_set=prev_ids
                )
                df_train = train_pool_df[train_pool_df["case_id"].isin(train_ids)]
                shot_name = f"{k}shot"
                print(f"  [rep {rep}] {shot_name} train: {len(train_ids)} cases | " +
                      " | ".join(f"{c}={int(df_train[c].sum())}" for c in CLASSES))

                assert set(train_ids).issubset(set(train_pool_df["case_id"])), \
                    f"{shot_name} IDs leaked outside the train pool!"
                if prev_ids is not None:
                    assert set(prev_ids).issubset(train_ids), \
                        f"{shot_name} must encapsulate the previous shot scenario."

                split_path = os.path.join(splits_dir, shot_name, f"split_{fold}{suffix}.csv")
                save_split_csv(train_ids, val_ids, test_ids, split_path)
                print(f"    Saved: {shot_name}/split_{fold}{suffix}.csv")

                prev_ids = set(train_ids)

    print("\nSplitting completed. Test sets are fixed and reused across all experiments.")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-label few-shot dataset splitter.")
    parser.add_argument("--dataset_csv", required=True, help="Path to the source labels CSV file")
    parser.add_argument("--splits_dir",  required=True, help="Directory to save the split CSV files")
    parser.add_argument("--num_folds",   type=int, default=6, help="Number of outer folds (default: 6)")
    parser.add_argument("--val_size",    type=int, default=22, help="Target validation set size per fold")
    parser.add_argument("--n_fewshot_repeats", type=int, default=1,
                         help="Number of few-shot repeat draws per outer fold "
                              "(>1 to evaluate variance, keeping test/val fixed)")
    parser.add_argument("--seed", type=int, default=42, help="Global seed for test/val partitioning")
    args = parser.parse_args()

    generate_splits(
        dataset_csv=args.dataset_csv,
        splits_dir=args.splits_dir,
        num_folds=args.num_folds,
        val_size=args.val_size,
        n_fewshot_repeats=args.n_fewshot_repeats,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

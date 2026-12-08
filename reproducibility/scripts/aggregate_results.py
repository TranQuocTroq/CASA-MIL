"""Collect summary.json files from scripts/run_all.py into the tables in results/.

    python reproducibility/scripts/aggregate_results.py --runs_dir runs --out_dir results_reproduced

Protocol (as in the paper): average the 4 test folds within each seed, then report
mean +/- SD (ddof=1) across the 5 seed-level averages.
"""
import argparse
import json
import os

import pandas as pd

SEEDS = [42, 123, 999, 2024, 777]
SHOTS = [4, 8]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--out_dir", default="results_reproduced")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    for shot in SHOTS:
        for seed in SEEDS:
            path = os.path.join(args.runs_dir, f"{shot}shot", f"run_seed{seed}", "checkpoints", "summary.json")
            with open(path, encoding="utf-8") as f:
                s = json.load(f)
            for r in s["fold_results"]:
                rows.append({"method": "CASA-MIL", "shot": shot, "seed": seed, "fold": r["fold"],
                             "test_AUC": r["auc"], "test_F1": r["f1"], "test_BACC": r["bacc"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "fold_by_seed_results.csv"), index=False, float_format="%.4f")

    seed_level = df.groupby(["method", "shot", "seed"])[["test_AUC", "test_F1", "test_BACC"]].mean()
    summary = (seed_level * 100).groupby(["method", "shot"]).agg(["mean", "std"]).round(2)
    print(summary)
    summary.to_csv(os.path.join(args.out_dir, "summary.csv"))


if __name__ == "__main__":
    main()

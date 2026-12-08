"""Re-run every CASA-MIL experiment behind results/ (2 shot settings x 5 seeds x 4 folds).

Run from the repository root:

    python reproducibility/scripts/run_all.py \
        --split_root   reproducibility/splits \
        --features_dir /path/to/unimedclip_features \
        --dataset_csv  /path/to/brain_dataset.csv \
        --anchor_path  /path/to/text_anchors_brain_5class_header_final.pt

Each run writes runs/<shot>shot/run_seed<seed>/checkpoints/summary.json and
logs/casa_mil_<shot>shot_seed<seed>.log. Runs that already have a summary are skipped,
so the script can be restarted after an interruption.
"""
import argparse
import os
import subprocess
import sys
import time

SEEDS = [42, 123, 999, 2024, 777]
SHOTS = [4, 8]
HPARAMS = {"--max_epochs": "50", "--lr": "1e-4", "--patience": "15", "--n_tta": "20"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features_dir", required=True)
    p.add_argument("--dataset_csv", required=True)
    p.add_argument("--anchor_path", required=True)
    p.add_argument("--split_root", default="splits")
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--log_dir", default="logs")
    args = p.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)

    for shot in SHOTS:
        for seed in SEEDS:
            out_dir = os.path.join(args.runs_dir, f"{shot}shot")
            summary = os.path.join(out_dir, f"run_seed{seed}", "checkpoints", "summary.json")
            if os.path.exists(summary):
                print(f"[skip] {shot}-shot seed {seed}")
                continue
            cmd = [sys.executable, "main.py",
                   "--features_dir", args.features_dir,
                   "--split_dir", os.path.join(args.split_root, f"{shot}shot"),
                   "--dataset_csv", args.dataset_csv,
                   "--anchor_path", args.anchor_path,
                   "--results_dir", out_dir,
                   "--seed", str(seed)]
            for k, v in HPARAMS.items():
                cmd += [k, v]
            log_path = os.path.join(args.log_dir, f"casa_mil_{shot}shot_seed{seed}.log")
            print(f"[start] {shot}-shot seed {seed}", flush=True)
            t0 = time.time()
            with open(log_path, "w", encoding="utf-8") as lf:
                lf.write("# " + " ".join(cmd) + "\n")
                lf.flush()
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                sys.exit(f"{shot}-shot seed {seed} failed, see {log_path}")
            print(f"[done] {shot}-shot seed {seed}: {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

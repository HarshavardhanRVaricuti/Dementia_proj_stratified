"""
Run the proposed project pipeline on stratified_subset.

Steps:
1) Prepare cleaned/verbatim splits with resolved local audio paths.
2) Run text baseline matrix (TF-IDF, optionally dense E5).
3) Run multimodal gated-fusion experiment.
"""
import argparse
import os
import subprocess
import sys
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd):
    print(f"\n>>> {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def main():
    parser = argparse.ArgumentParser(description="Run proposal pipeline on stratified_subset")
    parser.add_argument("--mode", default="verbatim", choices=["cleaned", "verbatim", "both"])
    parser.add_argument("--test_language", default="en", choices=["en", "es", "zh", "el", "ko", "de"])
    parser.add_argument("--task", default="ternary", choices=["binary", "ternary"])
    parser.add_argument("--train_languages", nargs="+", default=["en", "es", "zh", "el"])
    parser.add_argument("--skip_baselines", action="store_true")
    parser.add_argument("--include_dense", action="store_true")
    parser.add_argument("--skip_multimodal", action="store_true")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(PROJECT_ROOT, "results", f"proposal_subset_{stamp}")
    os.makedirs(out_dir, exist_ok=True)

    run([
        sys.executable, "scripts/prepare_stratified_subset.py",
        "--mode", args.mode,
    ])

    if not args.skip_baselines:
        run([
            sys.executable, "scripts/run_baselines.py",
            "--mode", "verbatim" if args.mode == "both" else args.mode,
            "--languages", "en", "es", "zh", "el",
            "--tasks", args.task,
            "--results_dir", os.path.join(out_dir, "baselines"),
        ] + (["--include_dense"] if args.include_dense else []))

    if not args.skip_multimodal:
        run([
            sys.executable, "Experiments/multimodal_fusion_classifier.py",
            "--mode", "verbatim" if args.mode == "both" else args.mode,
            "--task", args.task,
            "--test_language", args.test_language,
            "--train_languages", *args.train_languages,
            "--output_json", os.path.join(out_dir, "multimodal_result.json"),
        ])

    print(f"\nDone. Outputs at: {out_dir}")


if __name__ == "__main__":
    main()

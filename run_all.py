"""Unified CLI runner for reproducing the UA-TCN-PC experimental pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"

STAGES = {
    "cohort": ("Stage 1: Symmetrized Cohort Construction & Imputation Audit", SRC_DIR / "e1_pipeline.py"),
    "benchmarks": ("Stage 2: Nested CV, 5-Fold Benchmarks, Ablations & Statistical Tests", SRC_DIR / "e2_benchmarks.py"),
    "audits": ("Stage 3: Clinical Attribution, Fairness, Uncertainty, DCA & Shift Audits", SRC_DIR / "e3_audits.py"),
    "figures": ("Stage 4: Generate Publication Figures 1-5 (300 DPI PDF/PNG)", SRC_DIR / "generate_figures.py"),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the UA-TCN-PC longitudinal EHR experimental pipeline."
    )
    parser.add_argument(
        "--stage",
        choices=["all", *STAGES.keys()],
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    args = parser.parse_args()

    selected = list(STAGES.keys()) if args.stage == "all" else [args.stage]
    for key in selected:
        label, script = STAGES[key]
        print(f"\n>>> Running {label} ({script.name})")
        subprocess.run([sys.executable, str(script)], check=True)


if __name__ == "__main__":
    main()

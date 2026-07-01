#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sdl_guard.plotting import make_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SDL-Guard reference plots.")
    parser.add_argument("--results", default="results/reference", help="Directory containing summary_metrics.csv and capability_matrix.csv.")
    parser.add_argument("--out", default="figures", help="Output directory for figures.")
    args = parser.parse_args()
    make_all_figures(args.results, args.out)
    print(f"Wrote figures to {args.out}")


if __name__ == "__main__":
    main()

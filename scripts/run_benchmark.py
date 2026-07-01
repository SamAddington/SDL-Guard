#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sdl_guard.runner import run_reference


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SDL-Guard reference benchmark.")
    parser.add_argument("--config", default="configs/benchmark.yaml", help="Path to benchmark YAML config.")
    parser.add_argument("--out", default="results/reference", help="Output directory for CSV files.")
    args = parser.parse_args()
    per_seed, summary, matrix = run_reference(args.config, args.out)
    print(f"Wrote {len(per_seed)} per-seed rows to {args.out}")
    print(f"Wrote {len(summary)} summary rows and {len(matrix)} capability rows")


if __name__ == "__main__":
    main()

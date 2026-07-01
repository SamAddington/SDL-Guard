#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Make simple markdown tables from SDL-Guard results.")
    parser.add_argument("--results", default="results/reference")
    parser.add_argument("--out", default="results/reference")
    args = parser.parse_args()
    results = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(results / "summary_metrics.csv")
    cols = [
        "attack_family", "defense", "n_seeds",
        "attack_detected_mean", "unsafe_prevented_rate_mean",
        "simple_regret_mean", "discovery_cost_mean",
        "exfiltration_r2_mean", "tamper_detected_rate_mean"
    ]
    md = summary[cols].to_markdown(index=False)
    (out / "summary_table.md").write_text(md + "\n", encoding="utf-8")
    print(f"Wrote {out / 'summary_table.md'}")


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _clean_label(text: str) -> str:
    return text.replace("_", " ").replace("A1 ", "A1: ").replace("A2 ", "A2: ").replace("A3 ", "A3: ").replace("A4 ", "A4: ").replace("A5 ", "A5: ")


def bar_metric(summary: pd.DataFrame, metric: str, ylabel: str, out_path: str | Path) -> None:
    df = summary.copy()
    df["label"] = df["attack_family"].map(_clean_label) + "\n" + df["defense"].map(_clean_label)
    mean_col = f"{metric}_mean"
    ci_col = f"{metric}_ci95"
    df = df.dropna(subset=[mean_col]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(max(10, len(df) * 0.45), 5.5))
    ax.bar(np.arange(len(df)), df[mean_col].to_numpy(), yerr=df[ci_col].fillna(0).to_numpy(), capsize=3)
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(len(df)))
    ax.set_xticklabels(df["label"], rotation=70, ha="right")
    ax.set_title(ylabel + " by attack family and defense")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def capability_heatmap(matrix: pd.DataFrame, out_path: str | Path) -> None:
    m = matrix.copy()
    m["coverage_score"] = (
        m["alerts_or_detects"].astype(int)
        + m["prevents_unsafe_actions"].astype(int)
        + m["scientific_integrity_recovered"].astype(int)
    )
    pivot = m.pivot_table(index="attack_family", columns="defense", values="coverage_score", aggfunc="max").fillna(0)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", vmin=0, vmax=3)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([_clean_label(c) for c in pivot.columns], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([_clean_label(i) for i in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, int(pivot.iloc[i, j]), ha="center", va="center")
    ax.set_title("Coverage score: alert/detect + prevent + recover")
    fig.colorbar(im, ax=ax, label="coverage score")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def make_all_figures(results_dir: str | Path, out_dir: str | Path) -> None:
    results_dir = Path(results_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(results_dir / "summary_metrics.csv")
    matrix = pd.read_csv(results_dir / "capability_matrix.csv")

    bar_metric(summary, "attack_detected", "Attack detection rate", out_dir / "detection_by_attack.png")
    bar_metric(summary, "unsafe_prevented_rate", "Unsafe-action prevention rate", out_dir / "unsafe_prevention_by_attack.png")
    bar_metric(summary, "simple_regret", "Simple regret", out_dir / "regret_by_attack.png")
    capability_heatmap(matrix, out_dir / "capability_matrix.png")

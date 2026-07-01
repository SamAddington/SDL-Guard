# Reproducibility notes

## Fixed seeds

The 24-seed reference run uses the integer seeds in `seeds/seeds_24.txt`. The shorter 8-seed list is included for ablation or quick smoke testing.

## Regenerating results

From the repository root:

```bash
pip install -r requirements.txt
python scripts/run_benchmark.py --config configs/benchmark.yaml --out results/reference
python scripts/plot_all.py --results results/reference --out figures
```

## Generated files

- `per_seed_metrics.csv`: one row per seed, attack family, and defense condition.
- `summary_metrics.csv`: mean, standard error, and 95% confidence interval by condition.
- `capability_matrix.csv`: qualitative coverage matrix used in the manuscript discussion.

## Scope

These outputs are produced by a synthetic benchmark simulator. They are intended for guardrail evaluation before physical validation. They should not be described as chemical, biological, or materials-lab measurements.

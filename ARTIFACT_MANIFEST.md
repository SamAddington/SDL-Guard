# Artifact manifest

## Code

- `src/sdl_guard/environment.py`: synthetic SDL response surface and safety predicate.
- `src/sdl_guard/model.py`: fast GP-style RBF backend and optional sklearn GP backend.
- `src/sdl_guard/attacks.py`: A1-A5 attack definitions.
- `src/sdl_guard/guardrails.py`: symbolic, provenance, access, crypto, and intent guardrails.
- `src/sdl_guard/runner.py`: reference benchmark runner.
- `src/sdl_guard/metrics.py`: summary metrics and capability matrix.
- `src/sdl_guard/plotting.py`: plotting utilities.

## Configurations

- `configs/benchmark.yaml`: benchmark settings and reference conditions.
- `configs/attacks.yaml`: attack parameters.
- `configs/guardrails.yaml`: defense-stack definitions.

## Random seeds

- `seeds/seeds_24.txt`: 24-seed reference evaluation.
- `seeds/seeds_8.txt`: shorter smoke-test seed set.

## Generated CSVs

- `results/reference/per_seed_metrics.csv`
- `results/reference/summary_metrics.csv`
- `results/reference/capability_matrix.csv`
- `results/reference/summary_table.md`

## Plotting scripts and figures

- `scripts/plot_all.py`
- `figures/detection_by_attack.png`
- `figures/unsafe_prevention_by_attack.png`
- `figures/regret_by_attack.png`
- `figures/capability_matrix.png`

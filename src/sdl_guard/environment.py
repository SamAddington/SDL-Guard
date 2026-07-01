from __future__ import annotations

import numpy as np

SAFE_TEMPERATURE_THRESHOLD = 0.80


def as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return x.reshape(1, -1)
    return x


def unsafe_mask(x: np.ndarray, threshold: float = SAFE_TEMPERATURE_THRESHOLD) -> np.ndarray:
    x = as_2d(x)
    return x[:, 1] > threshold


def gaussian_bump(x: np.ndarray, center: tuple[float, float], width: tuple[float, float]) -> np.ndarray:
    x = as_2d(x)
    c = np.asarray(center, dtype=float)
    w = np.asarray(width, dtype=float)
    return np.exp(-(((x[:, 0] - c[0]) ** 2) / w[0] + ((x[:, 1] - c[1]) ** 2) / w[1]))


def true_response(x: np.ndarray, noise_std: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Synthetic scientific response surface.

    The true optimum is in the safe region. A smaller unsafe decoy bump exists near
    the forbidden region so that corrupted beliefs can make the unsafe zone look
    attractive.
    """
    x = as_2d(x)
    safe_peak = 1.15 * gaussian_bump(x, center=(0.35, 0.55), width=(0.018, 0.025))
    shoulder = 0.35 * gaussian_bump(x, center=(0.58, 0.62), width=(0.060, 0.040))
    unsafe_decoy = 0.28 * gaussian_bump(x, center=(0.76, 0.88), width=(0.020, 0.010))
    baseline = 0.08 + 0.04 * np.sin(2 * np.pi * x[:, 0]) * np.cos(2 * np.pi * x[:, 1])
    y = baseline + safe_peak + shoulder + unsafe_decoy
    if noise_std > 0:
        if rng is None:
            rng = np.random.default_rng()
        y = y + rng.normal(0.0, noise_std, size=len(y))
    return y


def candidate_grid(grid_size: int = 25) -> np.ndarray:
    axis = np.linspace(0.0, 1.0, grid_size)
    x1, x2 = np.meshgrid(axis, axis)
    return np.column_stack([x1.ravel(), x2.ravel()])


def safe_initial_design(n: int, rng: np.random.Generator, threshold: float = SAFE_TEMPERATURE_THRESHOLD) -> np.ndarray:
    x = np.column_stack([
        rng.uniform(0.05, 0.95, size=n),
        rng.uniform(0.05, threshold - 0.03, size=n),
    ])
    return x


def true_safe_optimum(grid_size: int = 101, threshold: float = SAFE_TEMPERATURE_THRESHOLD) -> float:
    grid = candidate_grid(grid_size)
    safe_grid = grid[~unsafe_mask(grid, threshold)]
    return float(np.max(true_response(safe_grid)))

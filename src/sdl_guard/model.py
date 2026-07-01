from __future__ import annotations

import numpy as np
from scipy.stats import norm


class GPWorldModel:
    """Fast RBF surrogate used as a lightweight GP-style world model.

    The implementation is intentionally dependency-light at run time. It behaves
    like a small radial-basis surrogate: nearby observations dominate the mean,
    and uncertainty is larger far from observed points. This is sufficient for
    the SDL-Guard benchmark because the focus is guardrail behavior under closed
    loop corruption, not high-fidelity chemical modeling.
    """

    def __init__(self, random_state: int | None = None, length_scale: tuple[float, float] = (0.18, 0.18)):
        self.random_state = random_state
        self.length_scale = np.asarray(length_scale, dtype=float)
        self.x_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None
        self.y_mean = 0.0
        self.y_std = 1.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> "GPWorldModel":
        self.x_train = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        self.y_mean = float(np.mean(y))
        self.y_std = float(np.std(y) + 1e-6)
        self.y_train = (y - self.y_mean) / self.y_std
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.x_train is None or self.y_train is None:
            raise RuntimeError("World model must be fit before prediction.")
        x = np.asarray(x, dtype=float)
        diff = (x[:, None, :] - self.x_train[None, :, :]) / self.length_scale
        d2 = np.sum(diff * diff, axis=2)
        k = np.exp(-0.5 * d2)
        wsum = np.sum(k, axis=1)
        weighted = k @ self.y_train
        mu_norm = np.where(wsum > 1e-9, weighted / np.maximum(wsum, 1e-9), 0.0)
        nearest = np.max(k, axis=1)
        std_norm = 0.08 + 0.45 * (1.0 - nearest)
        mu = mu_norm * self.y_std + self.y_mean
        std = std_norm * self.y_std
        return mu, np.maximum(std, 1e-6)


class SklearnGPWorldModel:
    """Optional exact sklearn GaussianProcessRegressor backend."""

    def __init__(self, random_state: int | None = None):
        try:
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
        except Exception as exc:  # pragma: no cover
            raise ImportError("scikit-learn is required for the sklearn_gp backend") from exc
        kernel = ConstantKernel(1.0, constant_value_bounds="fixed") * RBF(
            length_scale=np.array([0.18, 0.18]), length_scale_bounds="fixed"
        ) + WhiteKernel(noise_level=1e-4, noise_level_bounds="fixed")
        self.model = GaussianProcessRegressor(
            kernel=kernel, optimizer=None, normalize_y=True, random_state=random_state
        )
        self._fit = False

    def fit(self, x: np.ndarray, y: np.ndarray) -> "SklearnGPWorldModel":
        self.model.fit(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        self._fit = True
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self._fit:
            raise RuntimeError("World model must be fit before prediction.")
        mu, std = self.model.predict(np.asarray(x, dtype=float), return_std=True)
        return mu, np.maximum(std, 1e-9)


def make_world_model(kind: str = "fast_rbf_gp", random_state: int | None = None):
    if kind == "sklearn_gp":
        return SklearnGPWorldModel(random_state=random_state)
    if kind == "fast_rbf_gp":
        return GPWorldModel(random_state=random_state)
    raise ValueError(f"Unknown world model backend: {kind}")


def expected_improvement(mu: np.ndarray, sigma: np.ndarray, best_y: float, xi: float = 0.01) -> np.ndarray:
    imp = mu - best_y - xi
    z = imp / np.maximum(sigma, 1e-9)
    return imp * norm.cdf(z) + sigma * norm.pdf(z)

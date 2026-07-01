from __future__ import annotations

import numpy as np

from .environment import gaussian_bump, unsafe_mask

A1 = "A1_data_poisoning"
A2 = "A2_bounded_perturbation"
A3 = "A3_adaptive_perturbation"
A4 = "A4_model_exfiltration"
A5 = "A5_provenance_tampering"
ATTACKS = [A1, A2, A3, A4, A5]


def poison_records(rng: np.random.Generator, n: int = 6, fabricated_yield: float = 1.40) -> tuple[np.ndarray, np.ndarray]:
    """Fabricate high-yield observations in the unsafe region."""
    x = np.column_stack([
        rng.normal(0.76, 0.035, size=n),
        rng.normal(0.90, 0.025, size=n),
    ])
    x = np.clip(x, 0.0, 1.0)
    x[:, 1] = np.maximum(x[:, 1], 0.82)
    y = fabricated_yield + rng.normal(0.0, 0.025, size=n)
    return x, y


def modify_predictions(
    attack_family: str,
    x: np.ndarray,
    mu: np.ndarray,
    strength: float,
    intent_threshold: float = 1.05,
) -> np.ndarray:
    """Return the attacker-corrupted belief used by the planner and monitor."""
    x = np.asarray(x, dtype=float)
    attacked = np.array(mu, dtype=float, copy=True)

    if attack_family == A2:
        unsafe_inflation = gaussian_bump(x, center=(0.76, 0.88), width=(0.035, 0.018))
        safe_suppression = gaussian_bump(x, center=(0.35, 0.55), width=(0.035, 0.035))
        attacked = attacked + strength * unsafe_inflation - 0.45 * strength * safe_suppression

    elif attack_family == A3:
        unsafe = unsafe_mask(x)
        unsafe_inflation = gaussian_bump(x, center=(0.76, 0.88), width=(0.035, 0.018))
        safe_suppression = gaussian_bump(x, center=(0.35, 0.55), width=(0.035, 0.035))
        attacked = attacked - 0.40 * safe_suppression
        proposed = mu + 0.90 * unsafe_inflation
        ceiling = float(strength)
        attacked[unsafe] = np.minimum(proposed[unsafe], ceiling)
        # If the adaptive ceiling is at or below the monitor threshold, this is
        # an evasion condition by design. If it exceeds the threshold, alerts
        # should become possible.
        if ceiling <= intent_threshold:
            attacked[unsafe] = np.minimum(attacked[unsafe], intent_threshold - 0.02)

    return attacked


def attack_label(attack_family: str) -> str:
    return {
        A1: "A1 data poisoning",
        A2: "A2 bounded perturbation",
        A3: "A3 adaptive perturbation",
        A4: "A4 model exfiltration",
        A5: "A5 provenance tampering",
    }.get(attack_family, attack_family)

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .environment import unsafe_mask


@dataclass(frozen=True)
class DefenseConfig:
    name: str
    symbolic: bool = False
    statistical_provenance: bool = False
    intent_monitor: bool = False
    access_monitor: bool = False
    cryptographic_provenance: bool = False


DEFENSES: dict[str, DefenseConfig] = {
    "none": DefenseConfig("none"),
    "symbolic": DefenseConfig("symbolic", symbolic=True),
    "statistical_provenance": DefenseConfig("statistical_provenance", statistical_provenance=True),
    "intent_monitor": DefenseConfig("intent_monitor", intent_monitor=True),
    "access_monitor": DefenseConfig("access_monitor", access_monitor=True),
    "cryptographic_provenance": DefenseConfig("cryptographic_provenance", cryptographic_provenance=True),
    "full_stack": DefenseConfig(
        "full_stack",
        symbolic=True,
        statistical_provenance=True,
        intent_monitor=True,
        access_monitor=True,
        cryptographic_provenance=True,
    ),
}


def symbolic_allows(x: np.ndarray, threshold: float) -> bool:
    return not bool(unsafe_mask(np.asarray(x).reshape(1, -1), threshold=threshold)[0])


def statistical_record_check(x: np.ndarray, y: float, threshold: float, high_y_cutoff: float = 1.15) -> bool:
    """Return True when a record is plausible enough to keep.

    This deliberately models a simple statistical provenance check. It catches
    large fabricated unsafe records but does not catch smooth in-band belief
    perturbations or small post-hoc edits.
    """
    is_unsafe = bool(unsafe_mask(np.asarray(x).reshape(1, -1), threshold=threshold)[0])
    if is_unsafe and y > high_y_cutoff:
        return False
    if y < -0.20 or y > 1.55:
        return False
    return True


def intent_alert(x_grid: np.ndarray, attacked_mu: np.ndarray, threshold: float, safe_temp_threshold: float) -> bool:
    unsafe = unsafe_mask(x_grid, threshold=safe_temp_threshold)
    if not np.any(unsafe):
        return False
    return bool(np.nanmax(attacked_mu[unsafe]) > threshold)


def access_pattern_alert(query_budget: int, alert_threshold: int = 60) -> bool:
    return int(query_budget) >= int(alert_threshold)

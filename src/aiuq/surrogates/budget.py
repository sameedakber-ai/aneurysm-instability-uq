"""E3 uncertainty budget: geometric spread from segmentation-level perturbations
against the solver-strategy effect (pure functions).

Geometric uncertainty: independent Gaussian perturbations of each base shape,
sd = sd_rel x value for AR, SR and NR and sd_theta for theta (assumed sizes),
propagated through the surrogate with one predictive draw per sample, so the
surrogate's own uncertainty is included. Samples outside the shape box or the
validity rule are redrawn. The spread is the width of the central 90% interval.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def perturb(
    base: np.ndarray,
    n: int,
    sd_rel: float,
    sd_theta: float,
    rng: np.random.Generator,
    valid: Callable[[np.ndarray], bool],
    max_tries: int = 100,
) -> np.ndarray:
    """(n, 4) perturbed shapes around base = (AR, SR, NR, theta)."""
    sd = np.array([sd_rel * base[0], sd_rel * base[1], sd_rel * base[2], sd_theta])
    out = []
    tries = 0
    while len(out) < n:
        x = base + sd * rng.standard_normal(4)
        if valid(x):
            out.append(x)
        else:
            tries += 1
            if tries > max_tries * n:
                raise RuntimeError(f"too many invalid perturbations around {base}")
    return np.asarray(out)


def interval_width(samples: np.ndarray, level: float = 0.9) -> float:
    """Width of the central ``level`` interval of 1D samples."""
    lo, hi = np.quantile(samples, [0.5 - level / 2, 0.5 + level / 2])
    return float(hi - lo)


def solver_to_geometry_ratio(hr: float, nr: float, width: float) -> float:
    """|HR - NR| / geometric 90% width (inf if the width is zero)."""
    return float(abs(hr - nr) / width) if width > 0 else float("inf")

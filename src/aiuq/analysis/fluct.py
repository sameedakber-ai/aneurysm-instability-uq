"""Spatial scale of a velocity fluctuation field on a mesh (v2; pure).

The fluctuation is the velocity minus its centred moving average over 1 / f_cut
in time (snapshots), so it holds the content above about f_cut. Its dominant
wavelength is estimated from neighbouring cells: for a plane wave of
wavenumber k with random orientation and neighbour spacing h,
E[(u_i - u_j)^2] / E[u^2] = 2 (1 - J0(k h)). The ratio R measured over all
neighbour pairs in the fluctuating region is inverted for k h on
[0, 2.405] (J0's first zero) and the wavelength in cells is 2 pi / (k h).
Content at 2 cells per wavelength (odd-even, grid-scale) gives R >= 2 and the
smallest value the estimator returns, about 2.6 cells; neighbour differences
are used instead of a least-squares gradient, which is blind to such content.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import j0

KH_MAX = 2.404825557695773  # first zero of J0


def highpass(u: np.ndarray, dt: float, f_cut: float) -> np.ndarray:
    """u (n_t, ...) minus its centred moving average over 1 / f_cut; the
    half-window at each end is dropped."""
    w = max(3, round(1.0 / (f_cut * dt)) | 1)  # odd window
    kern = np.ones(w) / w
    flat = u.reshape(u.shape[0], -1)
    avg = np.apply_along_axis(lambda x: np.convolve(x, kern, mode="valid"), 0, flat)
    half = w // 2
    return (flat[half : half + avg.shape[0]] - avg).reshape((avg.shape[0], *u.shape[1:]))


def kh_from_ratio(R: float) -> float:
    """Solve 2 (1 - J0(kh)) = R for kh in [0, KH_MAX]."""
    if R <= 0:
        return 0.0
    if R >= 2.0:
        return KH_MAX
    return float(brentq(lambda x: 2.0 * (1.0 - j0(x)) - R, 1e-9, KH_MAX))


def wavelength_cells(
    u: np.ndarray, xy: np.ndarray, pairs: np.ndarray, active_frac: float = 0.1
) -> dict[str, float]:
    """Dominant wavelength of the fluctuation field u (n_t, n_cells, n_comp).

    Cells whose r.m.s. fluctuation exceeds ``active_frac`` of the largest form
    the region; ``pairs`` (n, 2) are neighbouring cells. Returns the wavelength
    in units of the mean neighbour spacing and in metres, the ratio R, the
    spacing and the number of pairs used.
    """
    rms = np.sqrt((u**2).mean(axis=(0, 2)))
    if not np.isfinite(rms).all() or rms.max() == 0:
        return {
            "wavelength_cells": math.nan,
            "wavelength_m": math.nan,
            "ratio": math.nan,
            "spacing_m": math.nan,
            "n_pairs": 0,
            "rms_max": 0.0,
        }
    act = rms > active_frac * rms.max()
    p = pairs[act[pairs[:, 0]] & act[pairs[:, 1]]]
    if len(p) == 0:
        return {
            "wavelength_cells": math.nan,
            "wavelength_m": math.nan,
            "ratio": math.nan,
            "spacing_m": math.nan,
            "n_pairs": 0,
            "rms_max": float(rms.max()),
        }
    ui, uj = u[:, p[:, 0]], u[:, p[:, 1]]
    R = float(((ui - uj) ** 2).sum() / (0.5 * (ui**2 + uj**2)).sum())
    kh = kh_from_ratio(R)
    spacing = float(np.linalg.norm(xy[p[:, 1]] - xy[p[:, 0]], axis=1).mean())
    lam = 2 * math.pi / kh if kh > 0 else math.inf
    return {
        "wavelength_cells": lam,
        "wavelength_m": lam * spacing,
        "ratio": R,
        "spacing_m": spacing,
        "n_pairs": len(p),
        "rms_max": float(rms.max()),
    }

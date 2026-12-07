"""Wall shear stress metrics on the sac wall (2D: wall length replaces area).

For a WSS vector history tau(t) on a wall face:
    TAWSS = (1/T) int |tau| dt,
    OSI   = (1/2) (1 - |(1/T) int tau dt| / TAWSS).
Sac averages are length-weighted over the sac faces. Normalization divides by
the parent-vessel TAWSS on the upstream reference segment.
LSA = fraction of the sac wall length with TAWSS below a fraction (10%) of the
parent TAWSS.
"""

from __future__ import annotations

import numpy as np


def tawss_osi_from_history(
    tau: np.ndarray, dt: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """TAWSS and OSI from uniformly sampled histories tau (n_t, n_faces, n_dim)."""
    mag = np.linalg.norm(tau, axis=-1).mean(axis=0)
    mean_vec = np.linalg.norm(tau.mean(axis=0), axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        osi = np.where(mag > 0, 0.5 * (1.0 - mean_vec / mag), 0.0)
    return mag, osi


def tawss_osi_from_means(
    mean_mag: np.ndarray, mean_vec: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """TAWSS and OSI from per-cycle time means.

    mean_mag: (n_cycles, n_faces) cycle means of |tau|;
    mean_vec: (n_cycles, n_faces, n_dim) cycle means of tau. Cycles have equal length.
    """
    tawss = np.asarray(mean_mag).mean(axis=0)
    mv = np.linalg.norm(np.asarray(mean_vec).mean(axis=0), axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        osi = np.where(tawss > 0, 0.5 * (1.0 - mv / tawss), 0.0)
    return tawss, np.clip(osi, 0.0, 0.5)


def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(x * w) / np.sum(w))


def low_shear_fraction(tawss: np.ndarray, length: np.ndarray, threshold: float) -> float:
    """Fraction of wall length with TAWSS below ``threshold`` (Pa)."""
    return float(np.sum(length[tawss < threshold]) / np.sum(length))

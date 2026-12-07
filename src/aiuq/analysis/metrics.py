"""Sac metrics from processed run data (pure).

Inputs are the processed series stored for every run: probe velocities on a
uniform grid over the analysed cycles, and per-cycle time means of the WSS
vector and magnitude on the sac and parent-reference wall faces.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from aiuq.analysis import cycles, spectral, wss

METRICS = ("tawss", "osi", "lsa", "max_wss", "spi", "fke")
METRIC_LABELS = {
    "tawss": "sac TAWSS / parent TAWSS",
    "osi": "sac OSI",
    "lsa": "low-shear area fraction",
    "max_wss": "max sac TAWSS / parent TAWSS",
    "spi": "sac SPI",
    "fke": "fluctuating KE / U_mean^2",
}


def wall_metrics(
    sac_mag: np.ndarray,
    sac_vec: np.ndarray,
    sac_len: np.ndarray,
    ref_mag: np.ndarray,
    ref_len: np.ndarray,
    lsa_threshold: float,
) -> dict[str, float]:
    """Normalized sac WSS metrics from per-cycle means over the analysed cycles.

    sac_mag (n_cyc, n_faces) Pa; sac_vec (n_cyc, n_faces, 2) Pa; *_len (n_faces,) m;
    ref_mag (n_cyc, n_ref) Pa.
    """
    tawss_f, osi_f = wss.tawss_osi_from_means(sac_mag, sac_vec)
    ref = wss.weighted_mean(np.asarray(ref_mag).mean(axis=0), ref_len)
    sac = wss.weighted_mean(tawss_f, sac_len)
    return {
        "tawss": sac / ref,
        "osi": wss.weighted_mean(osi_f, sac_len),
        "lsa": wss.low_shear_fraction(tawss_f, sac_len, lsa_threshold * ref),
        "max_wss": float(tawss_f.max()) / ref,
        "tawss_sac_pa": sac,
        "tawss_ref_pa": ref,
    }


def flow_metrics(
    u: np.ndarray, fs: float, n_per_cycle: int, f_cut: float, u_mean: float
) -> dict[str, Any]:
    """SPI and fluctuating KE from probe velocities u (n_samples, n_probes, 2), m/s."""
    speed = np.linalg.norm(u, axis=-1).T  # (n_probes, n_samples)
    spi_p = spectral.spi(speed, fs, f_cut)
    fke_p = cycles.fluctuating_ke(u, n_per_cycle)
    return {
        "spi": float(spi_p.mean()),
        "spi_probes": spi_p.tolist(),
        "fke": float(fke_p.mean()) / u_mean**2,
        "fke_m2s2": float(fke_p.mean()),
        "f_dominant": spectral.dominant_frequency(speed, fs, f_cut),
    }

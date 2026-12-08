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


def cycle_metrics(
    sac_mag: np.ndarray,
    sac_vec: np.ndarray,
    sac_len: np.ndarray,
    ref_mag: np.ndarray,
    ref_len: np.ndarray,
    u: np.ndarray,
    fs: float,
    n_per_cycle: int,
    f_cut: float,
    u_mean: float,
    lsa_threshold: float,
) -> dict[str, np.ndarray]:
    """Every sac metric per analysed cycle (v2), arrays of length n_cycles.

    Wall arrays hold the analysed cycles only (n_cyc, ...); u is
    (n_cyc * n_per_cycle, n_probes, 2) m/s. SPI and the dominant frequency use
    the spectrum of one cycle (1/T resolution). FKE per cycle is the mean of
    |u - phase average|^2 / 2 within that cycle, with the factor N / (N - 1)
    for N cycles, so the mean over cycles equals ``flow_metrics``'s FKE.
    """
    n_cyc = sac_mag.shape[0]
    out: dict[str, list[float]] = {m: [] for m in (*METRICS, "f_dominant")}
    _, up = cycles.phase_average(u, n_per_cycle)
    k = 0.5 * (up**2).sum(axis=-1).mean(axis=(1, 2)) * n_cyc / max(n_cyc - 1, 1)
    for c in range(n_cyc):
        w = wall_metrics(
            sac_mag[c : c + 1],
            sac_vec[c : c + 1],
            sac_len,
            ref_mag[c : c + 1],
            ref_len,
            lsa_threshold,
        )
        for m in ("tawss", "osi", "lsa", "max_wss"):
            out[m].append(w[m])
        seg = u[c * n_per_cycle : (c + 1) * n_per_cycle]
        speed = np.linalg.norm(seg, axis=-1).T
        out["spi"].append(float(spectral.spi(speed, fs, f_cut).mean()))
        out["f_dominant"].append(spectral.dominant_frequency(speed, fs, f_cut))
        out["fke"].append(float(k[c]) / u_mean**2)
    return {m: np.asarray(v) for m, v in out.items()}

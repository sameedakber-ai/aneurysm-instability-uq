"""Uniform resampling, cycle splitting, phase averaging and fluctuating kinetic energy.

The cycle-to-cycle (triple) decomposition: u(t) = <u>(phase) + u'(t), where
<u> is the phase average over the analysed cycles. The fluctuating kinetic
energy per unit mass is k' = (1/2) |u'|^2, reported time-averaged; with N cycles
the sample variance is scaled by N / (N - 1) so that it is unbiased.
"""

from __future__ import annotations

import numpy as np


def resample_uniform(t: np.ndarray, x: np.ndarray, t0: float, t1: float, fs: float) -> np.ndarray:
    """Sample x(t) (samples along axis 0) at t0 + k / fs, k = 0..n-1, n = (t1 - t0) fs,
    by linear interpolation of the native series.

    The native step (at most 1e-4 s for the fine resolution, 1e-3 s for the
    coarse one) is at or below the output step, so the interpolation is close
    to point sampling. Content above fs / 2 would alias; E0 reports the power
    near the Nyquist frequency as a check. Returns shape (n, ...).
    """
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    n = round((t1 - t0) * fs)
    grid = t0 + np.arange(n) / fs
    flat = x.reshape(len(t), -1)
    xi = np.column_stack([np.interp(grid, t, flat[:, j]) for j in range(flat.shape[1])])
    return xi.reshape((n, *x.shape[1:]))


def split_cycles(x: np.ndarray, n_per_cycle: int) -> np.ndarray:
    """Reshape (n_cycles * n_per_cycle, ...) into (n_cycles, n_per_cycle, ...)."""
    n = x.shape[0] // n_per_cycle
    return x[: n * n_per_cycle].reshape((n, n_per_cycle, *x.shape[1:]))


def phase_average(x: np.ndarray, n_per_cycle: int) -> tuple[np.ndarray, np.ndarray]:
    """Phase average and fluctuation: returns (<x> (n_per_cycle, ...), x' like split)."""
    c = split_cycles(x, n_per_cycle)
    mean = c.mean(axis=0)
    return mean, c - mean[None]


def fluctuating_ke(u: np.ndarray, n_per_cycle: int) -> np.ndarray:
    """Time-averaged fluctuating kinetic energy per unit mass, m^2/s^2, per probe.

    u: (n_samples, n_probes, n_components) velocity over whole analysed cycles.
    """
    _, up = phase_average(u, n_per_cycle)
    n_cyc = up.shape[0]
    if n_cyc < 2:
        raise ValueError("need at least 2 cycles")
    k = 0.5 * (up**2).sum(axis=-1)  # (n_cyc, n_per_cycle, n_probes)
    return k.mean(axis=(0, 1)) * n_cyc / (n_cyc - 1)


def cycle_means(t: np.ndarray, x: np.ndarray, period: float, n_cycles: int) -> np.ndarray:
    """Time-weighted mean of x over each cycle [k T, (k+1) T), k = 0..n_cycles-1
    (trapezoidal rule on the native samples, linear interpolation at cycle ends)."""
    out = []
    for k in range(n_cycles):
        a, b = k * period, (k + 1) * period
        sel = (t > a) & (t < b)
        tt = np.concatenate([[a], t[sel], [b]])
        xx = np.concatenate([[np.interp(a, t, x)], x[sel], [np.interp(b, t, x)]])
        out.append(np.trapezoid(xx, tt) / period)
    return np.asarray(out)


def relative_change(a: float, b: float) -> float:
    """|b - a| / |b|."""
    return float(abs(b - a) / abs(b)) if b != 0 else float("inf")

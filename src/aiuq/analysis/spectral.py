"""Spectral power index (SPI) and related spectral quantities.

SPI (Khan et al. 2017, adapted from the harmonic index): for a signal x(t)
sampled uniformly over an integer number of cardiac cycles, with one-sided
power spectrum P(f) = |X(f)|^2,

    SPI = sum_{f > f_c} P(f) / sum_{f > 0} P(f),

so the mean (f = 0) is excluded and f_c is the cutoff frequency (25 Hz by
default). A rectangular window is used: over whole cycles the cardiac harmonics
fall exactly on frequency bins and do not leak. SPI lies in [0, 1].
"""

from __future__ import annotations

import numpy as np


def power_spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """One-sided power |X(f)|^2 of signal(s) along the last axis; returns (f, P)."""
    x = np.asarray(x, dtype=float)
    X = np.fft.rfft(x, axis=-1)
    f = np.fft.rfftfreq(x.shape[-1], d=1.0 / fs)
    return f, np.abs(X) ** 2


def spi(x: np.ndarray, fs: float, f_cut: float) -> np.ndarray:
    """SPI of signal(s) along the last axis (array of shape x.shape[:-1])."""
    f, P = power_spectrum(x, fs)
    total = P[..., f > 0].sum(axis=-1)
    high = P[..., f > f_cut].sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(total > 0, high / total, 0.0)
    return out


def dominant_frequency(x: np.ndarray, fs: float, f_min: float) -> float:
    """Frequency (Hz) of the largest power above f_min in the mean spectrum of the
    rows of x (signals along the last axis)."""
    f, P = power_spectrum(np.atleast_2d(x), fs)
    Pm = P.mean(axis=0)
    sel = f > f_min
    if not sel.any() or Pm[sel].max() <= 0:
        return float("nan")
    return float(f[sel][np.argmax(Pm[sel])])

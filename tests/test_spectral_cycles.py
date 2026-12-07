import numpy as np
import pytest

from aiuq.analysis import cycles, spectral, wss

FS, T, NC = 1000.0, 1.0, 3


def _t():
    return np.arange(int(FS * T * NC)) / FS


def test_spi_low_frequency_only_is_zero():
    t = _t()
    x = 1.0 + 0.5 * np.sin(2 * np.pi * 1 * t) + 0.2 * np.cos(2 * np.pi * 7 * t)
    assert spectral.spi(x, FS, 25.0) == pytest.approx(0.0, abs=1e-12)


def test_spi_known_ratio():
    t = _t()
    a1, a2 = 0.5, 0.1  # power ratio a2^2 / (a1^2 + a2^2)
    x = 2.0 + a1 * np.sin(2 * np.pi * 3 * t) + a2 * np.sin(2 * np.pi * 60 * t)
    expect = a2**2 / (a1**2 + a2**2)
    assert spectral.spi(x, FS, 25.0) == pytest.approx(expect, rel=1e-9)
    assert spectral.dominant_frequency(x, FS, 25.0) == pytest.approx(60.0)


def test_phase_average_and_fke():
    rng = np.random.default_rng(0)
    n = int(FS * T)
    t = _t()
    base = np.sin(2 * np.pi * t)[:, None, None] * np.ones((1, 4, 2))
    sigma = 0.05
    noise = rng.normal(0.0, sigma, base.shape)
    u = base + noise
    mean, _ = cycles.phase_average(u, n)
    assert np.allclose(mean, base[:n], atol=5 * sigma / np.sqrt(NC))
    k = cycles.fluctuating_ke(u, n)
    assert k.mean() == pytest.approx(0.5 * 2 * sigma**2, rel=0.03)
    assert cycles.fluctuating_ke(base, n) == pytest.approx(0.0, abs=1e-20)


def test_resample_uniform_preserves_mean_and_sine():
    t = np.sort(np.random.default_rng(1).uniform(0, 3, 40000))
    x = 1.0 + np.sin(2 * np.pi * 2 * t)
    xr = cycles.resample_uniform(t, x, 0.0, 3.0, FS)
    tg = np.arange(len(xr)) / FS
    assert np.max(np.abs(xr - (1 + np.sin(2 * np.pi * 2 * tg)))) < 1e-3


def test_cycle_means():
    t = np.linspace(0, 3, 3001)
    x = np.where(t < 1, 1.0, 2.0) + np.sin(2 * np.pi * t)
    m = cycles.cycle_means(t, x, 1.0, 3)
    assert m == pytest.approx([1.0, 2.0, 2.0], abs=2e-3)


def test_tawss_osi_known_values():
    t = np.linspace(0, 1, 2000, endpoint=False)
    # face 0: unidirectional constant -> OSI 0; face 1: pure reversal -> OSI 0.5
    # face 2: tau = 1 + 2 sin -> TAWSS and OSI from closed form
    tau = np.zeros((len(t), 3, 2))
    tau[:, 0, 0] = 2.0
    tau[:, 1, 0] = np.sin(2 * np.pi * t)
    tau[:, 2, 0] = 1 + 2 * np.sin(2 * np.pi * t)
    tawss, osi = wss.tawss_osi_from_history(tau)
    assert tawss[0] == pytest.approx(2.0)
    assert osi[0] == pytest.approx(0.0)
    assert tawss[1] == pytest.approx(2 / np.pi, rel=1e-4)
    assert osi[1] == pytest.approx(0.5, abs=1e-6)
    # |1 + 2 sin| mean: sin < -1/2 on an interval of length 1/3
    phi = np.arcsin(0.5)
    exact = (2 * (np.pi / 2 + phi) / (2 * np.pi)) * 1 + (4 * np.cos(phi)) / np.pi - (1 / 3)
    exact = np.mean(np.abs(1 + 2 * np.sin(2 * np.pi * t)))  # numeric reference
    assert tawss[2] == pytest.approx(exact, rel=1e-9)
    assert osi[2] == pytest.approx(0.5 * (1 - 1 / exact), rel=1e-9)


def test_tawss_from_means_matches_history():
    rng = np.random.default_rng(3)
    tau = rng.normal(0.5, 1.0, (3, 500, 5, 2))  # (cycles, steps, faces, dims)
    hist = tau.reshape(-1, 5, 2)
    a = wss.tawss_osi_from_history(hist)
    b = wss.tawss_osi_from_means(np.linalg.norm(tau, axis=-1).mean(axis=1), tau.mean(axis=1))
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_low_shear_fraction():
    tawss = np.array([0.1, 0.5, 2.0, 0.05])
    length = np.array([1.0, 1.0, 2.0, 1.0])
    assert wss.low_shear_fraction(tawss, length, 0.2) == pytest.approx(2 / 5)

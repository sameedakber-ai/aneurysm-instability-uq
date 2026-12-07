"""Cache keys and the analysis pipeline end to end on stored synthetic series."""

import numpy as np
import pytest

from aiuq.cache import ResultCache
from aiuq.cfd.run import cache_key, metrics_from_series
from aiuq.cfd.strategies import NR, RunSpec

SHAPE = (1.5, 2.0, 1.0, 45.0)


def test_cache_key_changes_with_shape_and_strategy(cfg):
    base = RunSpec(shape=SHAPE, re=400.0)
    k0 = cache_key(cfg, base)
    assert cache_key(cfg, RunSpec(shape=SHAPE, re=400.0)) == k0
    other_shape = base.with_(shape=(1.5, 2.0, 1.05, 45.0))
    other_numerics = base.with_(numerics=NR[0])
    other_resolution = base.with_(resolution=NR[1])
    other_dt = base.with_(dt_factor=2.0)
    keys = {k0} | {
        cache_key(cfg, s) for s in (other_shape, other_numerics, other_resolution, other_dt)
    }
    assert len(keys) == 5


def synthetic_series(fs: float, u_mean: float, eps: float, d: float) -> dict[str, np.ndarray]:
    """Two spin-up and two analysed cycles of T = 1 s with known metrics.

    Probe 1: x velocity u_mean (1 + 0.5 cos(2 pi t)) + eps sin(2 pi 40 t), periodic per cycle.
    Probe 2: x velocity u_mean + d cos(pi t), which alternates sign from cycle to cycle.
    Wall: two sac faces (lengths 1 and 3 m) with cycle-mean WSS vectors (2, 0) Pa and
    (0, 0) Pa and magnitudes 2 and 1 Pa; parent reference 5 Pa. Spin-up cycles hold
    other values that must be ignored.
    """
    n_spin, n_an, T = 2, 2, 1.0
    t = np.arange(round(fs * T * n_an)) / fs
    p1 = u_mean * (1 + 0.5 * np.cos(2 * np.pi * t)) + eps * np.sin(2 * np.pi * 40 * t)
    p2 = u_mean + d * np.cos(np.pi * t)
    u = np.zeros((t.size, 2, 2))
    u[:, 0, 0], u[:, 1, 0] = p1, p2
    n_cyc = n_spin + n_an
    sac_mag = np.tile([2.0, 1.0], (n_cyc, 1))
    sac_vec = np.zeros((n_cyc, 2, 2))
    sac_vec[:, 0, 0] = 2.0
    ref_mag = np.full((n_cyc, 3), 5.0)
    sac_mag[:n_spin] = 50.0
    ref_mag[:n_spin] = 0.1
    return {
        "meta": np.array([fs, T, n_spin, n_an, u_mean]),
        "u_probes": u.astype(np.float32),
        "sac_mag": sac_mag,
        "sac_vec": sac_vec,
        "sac_len": np.array([1.0, 3.0]),
        "ref_mag": ref_mag,
        "ref_len": np.ones(3),
    }


def test_pipeline_on_stored_synthetic_series(cfg, tmp_path):
    u_mean, eps, d = 0.3, 0.03, 0.06
    cache = ResultCache(tmp_path)
    cache.put("synthetic", {"status": "ok"}, synthetic_series(2000.0, u_mean, eps, d))
    m = metrics_from_series(cfg, cache.series("synthetic"))
    assert m["tawss"] == pytest.approx(1.25 / 5.0)
    assert m["max_wss"] == pytest.approx(2.0 / 5.0)
    assert m["osi"] == pytest.approx(0.375)
    assert m["lsa"] == pytest.approx(0.0)
    spi1 = eps**2 / ((0.5 * u_mean) ** 2 + eps**2)
    assert m["spi_probes"][0] == pytest.approx(spi1, rel=1e-3)
    assert m["spi_probes"][1] == pytest.approx(0.0, abs=1e-6)
    assert m["spi"] == pytest.approx(spi1 / 2, rel=1e-3)
    # probe 2: u' = d cos(pi t), mean |u'|^2 / 2 = d^2 / 4, times N / (N - 1) = 2
    assert m["fke"] == pytest.approx((d**2 / 2) / 2 / u_mean**2, rel=1e-3)
    assert m["f_dominant"] == pytest.approx(40.0)


def test_re_selection_rule():
    from aiuq.experiments.e0_verify import select_re_from_counts

    assert select_re_from_counts({250.0: 0, 400.0: 2, 550.0: 4})["re"] == 400.0
    assert select_re_from_counts({250.0: 1, 400.0: 3, 550.0: 4})["re"] == 250.0
    assert select_re_from_counts({250.0: 0, 325.0: 4, 400.0: 4})["re"] == 325.0
    assert select_re_from_counts({250.0: 0, 400.0: 0})["re"] == 400.0

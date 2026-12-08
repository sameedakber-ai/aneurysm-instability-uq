"""v2 analysis: batch means, differences, Richardson, mesh quality, wavelength,
per-cycle metrics and the v2 run-spec fields (known answers)."""

import math

import numpy as np
import pytest

from aiuq.analysis import fluct, meshq, stats
from aiuq.analysis.metrics import cycle_metrics, flow_metrics, wall_metrics
from aiuq.cfd.run import cache_key
from aiuq.cfd.strategies import RunSpec


def test_batch_means_iid():
    rng = np.random.default_rng(0)
    x = rng.normal(5.0, 2.0, 4000)
    b = stats.batch_means(x)
    assert b["mean"] == pytest.approx(5.0, abs=0.1)
    assert b["se"] == pytest.approx(2.0 / math.sqrt(4000), rel=0.1)
    assert abs(b["lag1"]) < 0.05
    assert math.isnan(stats.batch_means([1.0])["se"])


def test_batch_means_detects_autocorrelation():
    x = np.repeat(np.arange(50.0), 2)  # pairs of equal values
    assert stats.batch_means(x)["lag1"] > 0.4


def test_difference_resolution():
    a = {"mean": 1.10, "se": 0.02}
    b = {"mean": 1.00, "se": 0.02}
    d = stats.difference(a, b)
    assert d["diff"] == pytest.approx(0.10)
    assert d["z"] == pytest.approx(0.10 / math.hypot(0.02, 0.02))
    assert d["resolved"]
    assert not stats.difference({"mean": 1.01, "se": 0.02}, b)["resolved"]
    assert stats.difference({"mean": 1.01, "se": 0.0}, {"mean": 1.0, "se": 0.0})["resolved"]


def test_richardson_second_order():
    f = lambda h: 2.0 + 0.5 * h**2  # noqa: E731
    r = 1.3
    res = stats.richardson(f(r**2), f(r), f(1.0), r)
    assert res["applicable"]
    assert res["order"] == pytest.approx(2.0)
    assert res["extrapolated"] == pytest.approx(2.0)
    assert not stats.richardson(1.0, 2.0, 1.5, r)["applicable"]
    assert not stats.richardson(1.0, 1.1, 1.3, r)["applicable"]


def grid(n: int, jump_row: int | None = None):
    xs = np.arange(n + 1, dtype=float)
    ys = xs.copy()
    if jump_row is not None:  # rows above jump_row are 3 times taller
        ys = np.concatenate([xs[: jump_row + 1], jump_row + 3 * (xs[jump_row + 1 :] - jump_row)])
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    xy = np.column_stack([X.ravel(), Y.ravel()])
    idx = lambda i, j: i * (n + 1) + j  # noqa: E731
    cells = [
        [idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)]
        for i in range(n)
        for j in range(n)
    ]
    return xy, cells


def test_mesh_quality_uniform_and_jump():
    xy, cells = grid(6)
    q = meshq.quality(xy, cells)["all"]
    assert q["max_nonorth_deg"] == pytest.approx(0.0, abs=1e-9)
    assert q["max_skewness"] == pytest.approx(0.0, abs=1e-9)
    assert q["max_size_jump"] == pytest.approx(1.0)
    assert q["max_aspect"] == pytest.approx(1.0)
    xy2, cells2 = grid(6, jump_row=2)
    q2 = meshq.quality(xy2, cells2)["all"]
    assert q2["max_size_jump"] == pytest.approx(math.sqrt(3.0))
    assert q2["max_aspect"] == pytest.approx(3.0)


def neighbours(n: int) -> tuple[np.ndarray, np.ndarray]:
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    xy = np.column_stack([ii.ravel(), jj.ravel()]).astype(float)
    k = lambda i, j: i * n + j  # noqa: E731
    pairs = [(k(i, j), k(i + 1, j)) for i in range(n - 1) for j in range(n)]
    pairs += [(k(i, j), k(i, j + 1)) for i in range(n) for j in range(n - 1)]
    return xy, np.asarray(pairs)


@pytest.mark.parametrize("lam", [8.0, 12.0, 20.0])
def test_wavelength_of_resolved_waves(lam):
    xy, pairs = neighbours(80)
    rng = np.random.default_rng(1)
    k = 2 * math.pi / lam
    snaps = []
    for t in range(12):
        th = rng.uniform(0, math.pi)
        ph = k * (xy[:, 0] * math.cos(th) + xy[:, 1] * math.sin(th)) + 0.7 * t
        snaps.append(np.column_stack([np.sin(ph), np.cos(ph)]))
    w = fluct.wavelength_cells(np.asarray(snaps), xy, pairs)
    assert w["wavelength_cells"] == pytest.approx(lam, rel=0.15)


def test_wavelength_of_grid_scale_content():
    xy, pairs = neighbours(40)
    sign = (-1.0) ** (xy[:, 0] + xy[:, 1])
    u = np.stack([np.column_stack([sign * s, 0 * sign]) for s in (1.0, -0.5, 0.8)])
    w = fluct.wavelength_cells(u, xy, pairs)
    assert w["wavelength_cells"] <= 4.0


def test_highpass_removes_slow_signal():
    dt, f_cut = 0.0025, 25.0
    t = np.arange(400) * dt
    slow = np.sin(2 * math.pi * 2 * t)
    fast = 0.1 * np.sin(2 * math.pi * 100 * t)
    hp = fluct.highpass((slow + fast)[:, None], dt, f_cut)[:, 0]
    assert np.abs(hp).max() < 0.2
    assert np.std(hp) == pytest.approx(np.std(fast), rel=0.3)


def test_cycle_metrics_match_whole_window():
    rng = np.random.default_rng(2)
    n_cyc, n_per, fs = 4, 200, 200.0
    t = np.arange(n_cyc * n_per) / fs
    u = np.zeros((t.size, 3, 2))
    for p in range(3):
        u[:, p, 0] = 0.3 * (1 + 0.5 * np.cos(2 * np.pi * t)) + 0.01 * np.sin(2 * np.pi * 40 * t)
        u[:, p, 1] = 0.01 * rng.normal(size=t.size)
    sac_mag = rng.uniform(1, 2, (n_cyc, 5))
    sac_vec = np.stack([sac_mag * 0.9, sac_mag * 0.1], axis=-1)
    ref_mag = rng.uniform(4, 5, (n_cyc, 3))
    L, Lr = np.ones(5), np.ones(3)
    cm = cycle_metrics(sac_mag, sac_vec, L, ref_mag, Lr, u, fs, n_per, 25.0, 0.3, 0.1)
    fm = flow_metrics(u, fs, n_per, 25.0, 0.3)
    assert cm["fke"].mean() == pytest.approx(fm["fke"], rel=1e-9)
    assert len(cm["tawss"]) == n_cyc
    w0 = wall_metrics(sac_mag[:1], sac_vec[:1], L, ref_mag[:1], Lr, 0.1)
    assert cm["tawss"][0] == pytest.approx(w0["tawss"])
    assert cm["f_dominant"] == pytest.approx(np.full(n_cyc, 40.0))


def test_v2_spec_fields_keep_v1_keys(cfg):
    base = RunSpec(shape=(1.5, 2.0, 1.0, 45.0), re=400.0)
    assert "analysed_cycles" not in base.key_dict()
    assert "nu_factor" not in base.key_dict()
    k0 = cache_key(cfg, base)
    others = [
        base.with_(analysed_cycles=10),
        base.with_(mesh_variant="neck_graded"),
        base.with_(snapshots=True),
        base.with_(nu_factor=4.0),
    ]
    keys = {cache_key(cfg, s) for s in others}
    assert k0 not in keys and len(keys) == 4

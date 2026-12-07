import numpy as np
import pytest

from aiuq.design import maximin_valid_lhs, min_distance, to_unit
from aiuq.surrogates.budget import interval_width, perturb, solver_to_geometry_ratio
from aiuq.surrogates.gp import GP, r2_score
from aiuq.surrogates.information import gaussian_mi, ksg_mi, mi_with_null
from aiuq.surrogates.sensitivity import sobol_indices


def test_gp_recovers_analytic_function(cfg):
    rng = np.random.default_rng(0)
    b = cfg.bounds
    X = b[:, 0] + rng.random((40, 4)) * (b[:, 1] - b[:, 0])

    def f(X):
        u = to_unit(X, b)
        return np.exp(0.8 * u[:, 0] - 0.5 * u[:, 1] ** 2 + 0.3 * np.sin(3 * u[:, 3]))

    gp = GP(cfg, b, log=True).fit(X, f(X))
    Xt = b[:, 0] + rng.random((200, 4)) * (b[:, 1] - b[:, 0])
    assert r2_score(f(Xt), gp.predict(Xt)) > 0.98
    lo, hi = gp.interval(Xt, 0.9)
    assert np.all(lo <= hi)
    ls = gp.length_scales()
    assert ls[3] < ls[2]  # theta enters f through a sine, NR not at all


def test_sobol_on_additive_function():
    b = np.array([[0.0, 1.0]] * 3)
    res = sobol_indices(lambda X: 4 * X[:, 0] + X[:, 1], ["a", "b", "c"], b, 1024, 100, 1)
    # variances 16/12 and 1/12 -> S1 = 16/17 and 1/17
    assert res["S1"][0] == pytest.approx(16 / 17, abs=0.03)
    assert res["S1"][1] == pytest.approx(1 / 17, abs=0.03)
    assert abs(res["ST"][2]) < 0.02


def test_ksg_on_gaussian_with_known_mi():
    rng = np.random.default_rng(2)
    rho = 0.8
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=2000)
    assert ksg_mi(z[:, 0], z[:, 1], k=4) == pytest.approx(gaussian_mi(rho), abs=0.05)
    indep = rng.normal(size=(2000, 2))
    assert abs(ksg_mi(indep[:, 0], indep[:, 1], k=4)) < 0.03


def test_mi_permutation_null():
    rng = np.random.default_rng(3)
    x = rng.random((60, 2))
    y = x[:, 0] + 0.05 * rng.normal(size=60)
    r = mi_with_null(x, y, 4, 100, rng)
    assert r["mi"] > r["null_q95"] and r["p_value"] < 0.05


def test_design_valid_and_spread(cfg):
    rng = np.random.default_rng(4)
    from aiuq.geometry.shapes import ShapeParams, check_shape

    def valid(x):
        return check_shape(ShapeParams.from_array(x), cfg)[0]

    X = maximin_valid_lhs(12, cfg.bounds, valid, rng, n_restarts=5)
    assert X.shape == (12, 4)
    assert all(valid(x) for x in X)
    assert min_distance(to_unit(X, cfg.bounds)) > 0.15


def test_budget_helpers():
    rng = np.random.default_rng(5)
    base = np.array([1.5, 2.0, 1.0, 45.0])
    P = perturb(base, 2000, 0.05, 3.0, rng, lambda x: True)
    assert P[:, 0].std() == pytest.approx(0.075, rel=0.08)
    assert P[:, 3].std() == pytest.approx(3.0, rel=0.08)
    s = rng.normal(size=100000)
    assert interval_width(s, 0.9) == pytest.approx(2 * 1.6449, rel=0.02)
    assert solver_to_geometry_ratio(1.2, 1.0, 0.1) == pytest.approx(2.0)

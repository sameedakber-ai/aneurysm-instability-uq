"""E2: geometry sensitivity under the HR strategy at the frozen Re_mean.

Design: maximin Latin hypercube of valid shapes for training and a separate
maximin set of held-out shapes kept away from the training points (fixed
seeds). Per metric: a GP surrogate (log transform for positive metrics), holdout
R2 and 90% interval coverage, Sobol indices of the surrogate, and KSG mutual
information between the metric and the shape parameters with a permutation
null. Instability: a GP classifier on the frozen SPI flag, and the
probability of SPI above the threshold from the SPI surrogate.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from aiuq.analysis.metrics import METRICS
from aiuq.cfd.strategies import RunSpec
from aiuq.config import Config
from aiuq.design import maximin_valid_lhs
from aiuq.geometry.shapes import ShapeParams, check_shape
from aiuq.surrogates.gp import GP, fit_classifier, r2_score, scale_inputs
from aiuq.surrogates.information import mi_with_null
from aiuq.surrogates.sensitivity import sobol_indices

log = logging.getLogger(__name__)


def valid(cfg: Config, x: np.ndarray) -> bool:
    return check_shape(ShapeParams.from_array(x), cfg)[0]


def design(cfg: Config) -> dict[str, np.ndarray]:
    """Training and holdout shapes (parameter units)."""
    d = cfg.designs.e2
    f = lambda x: valid(cfg, x)  # noqa: E731
    train = maximin_valid_lhs(
        int(d.n_train), cfg.bounds, f, np.random.default_rng(cfg.seed + 2), int(d.n_lhs_restarts)
    )
    hold = maximin_valid_lhs(
        int(d.n_holdout),
        cfg.bounds,
        f,
        np.random.default_rng(cfg.seed + 3),
        int(d.n_lhs_restarts),
        fixed=train,
    )
    return {"train": train, "holdout": hold}


def specs(cfg: Config, X: np.ndarray) -> list[RunSpec]:
    return [RunSpec(tuple(float(v) for v in x), cfg.re) for x in X]


def make_gp(cfg: Config, metric: str) -> GP:
    s = cfg.surrogates.metrics[metric]
    return GP(cfg, cfg.bounds, log=bool(s.log), floor=float(s.floor))


def ok_xy(recs: list[dict[str, Any]], metric: str) -> tuple[np.ndarray, np.ndarray]:
    good = [r for r in recs if r["status"] == "ok"]
    X = np.array([r["spec"]["shape"] for r in good], dtype=float)
    y = np.array([r["metrics"][metric] for r in good], dtype=float)
    return X, y


def fit_all(cfg: Config, recs: list[dict[str, Any]]) -> dict[str, GP]:
    out = {}
    for m in METRICS:
        X, y = ok_xy(recs, m)
        out[m] = make_gp(cfg, m).fit(X, y)
    return out


def analyse(
    cfg: Config, train: list[dict[str, Any]], hold: list[dict[str, Any]], thr: float
) -> dict[str, Any]:
    """Surrogate gates, Sobol indices, mutual information and the instability flag."""
    t = cfg.targets.e2
    level = float(t.coverage_level)
    gps = fit_all(cfg, train)
    names = list(cfg.param_names)
    res: dict[str, Any] = {"metrics": {}, "threshold": thr}
    rng = np.random.default_rng(cfg.seed + 4)
    pooled = [r for r in train + hold if r["status"] == "ok"]
    Xp = np.array([r["spec"]["shape"] for r in pooled], dtype=float)
    for m in METRICS:
        gp = gps[m]
        Xh, yh = ok_xy(hold, m)
        pred = gp.predict(Xh)
        lo, hi = gp.interval(Xh, level)
        inside = (yh >= lo) & (yh <= hi)
        sob = sobol_indices(
            gp.predict,
            names,
            cfg.bounds,
            int(cfg.sobol.n_base),
            int(cfg.sobol.n_bootstrap),
            int(cfg.seed),
            valid=lambda X: np.array([valid(cfg, x) for x in X]),
        )
        yp = np.array([r["metrics"][m] for r in pooled], dtype=float)
        info = cfg.information
        mi = {"joint": mi_with_null(Xp, yp, int(info.k), int(info.n_permutations), rng)}
        for j, nm in enumerate(names):
            mi[nm] = mi_with_null(Xp[:, j], yp, int(info.k), int(info.n_permutations), rng)
        res["metrics"][m] = {
            "holdout_r2": r2_score(yh, pred),
            "holdout_coverage": float(inside.mean()),
            "holdout": {"y": yh, "pred": pred, "lo": lo, "hi": hi},
            "length_scales": gp.length_scales(),
            "noise_level": gp.noise_level,
            "sobol": sob,
            "mi": mi,
            "n_train": len(ok_xy(train, m)[0]),
        }
    gates = {
        "r2_tawss": res["metrics"]["tawss"]["holdout_r2"] >= t.r2_tawss,
        "r2_osi": res["metrics"]["osi"]["holdout_r2"] >= t.r2_osi,
        "r2_lsa": res["metrics"]["lsa"]["holdout_r2"] >= t.r2_lsa,
        "coverage_tawss": t.coverage_low
        <= res["metrics"]["tawss"]["holdout_coverage"]
        <= t.coverage_high,
    }
    res["gates"] = {k: bool(v) for k, v in gates.items()}
    res["flag"] = flag_analysis(cfg, train, hold, gps["spi"], thr)
    return res


def flag_analysis(
    cfg: Config, train: list[dict[str, Any]], hold: list[dict[str, Any]], spi_gp: GP, thr: float
) -> dict[str, Any]:
    """Instability flag: GP classifier and the SPI surrogate, on the holdout."""
    Xt, st = ok_xy(train, "spi")
    Xh, sh = ok_xy(hold, "spi")
    ft, fh = st > thr, sh > thr
    out: dict[str, Any] = {
        "n_unstable_train": int(ft.sum()),
        "n_train": len(ft),
        "n_unstable_holdout": int(fh.sum()),
        "n_holdout": len(fh),
    }
    clf = fit_classifier(cfg, cfg.bounds, Xt, ft)
    if clf is not None:
        p = clf.predict_proba(scale_inputs(Xh, cfg.bounds))[:, 1]
        out["classifier_holdout_accuracy"] = float(np.mean((p > 0.5) == fh))
        out["classifier_p"] = p
    m, s = spi_gp.predict_latent(Xh)
    from scipy.stats import norm

    z = (spi_gp._fwd(np.array([thr])) - m) / s
    p_spi = 1.0 - norm.cdf(z)
    out["spi_gp_holdout_accuracy"] = float(np.mean((p_spi > 0.5) == fh))
    out["spi_gp_p"] = p_spi
    return out

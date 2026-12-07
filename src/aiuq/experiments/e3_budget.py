"""E3: the uncertainty budget. Solver effect |HR - NR| against the 90% width of
each metric under segmentation-level shape perturbations.

Base-shape rule (fixed before E3): from the E2 training shapes with a
successful HR run, split by the frozen instability flag; in each class take
the shape nearest the centre of the unit box, then add shapes of that class by
greedy maximin (unit-box distance to the shapes already chosen) until 3 per
class. If a class has fewer than 3 members, the remainder is filled from the
other class by the same rule, and this is reported.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from aiuq.analysis.metrics import METRICS
from aiuq.cfd.strategies import NR, RunSpec
from aiuq.config import Config
from aiuq.design import maximin_subset
from aiuq.geometry.shapes import ShapeParams, check_shape
from aiuq.surrogates.budget import interval_width, perturb, solver_to_geometry_ratio
from aiuq.surrogates.gp import GP

log = logging.getLogger(__name__)


def valid(cfg: Config, x: np.ndarray) -> bool:
    return check_shape(ShapeParams.from_array(x), cfg)[0]


def choose_bases(cfg: Config, train: list[dict[str, Any]], thr: float) -> dict[str, Any]:
    """Indices into ``train`` of the base shapes, and which class each is in."""
    n_half = int(cfg.designs.e3.n_base) // 2
    ok = [i for i, r in enumerate(train) if r["status"] == "ok"]
    X = np.array([train[i]["spec"]["shape"] for i in ok], dtype=float)
    unst = np.array([train[i]["metrics"]["spi"] > thr for i in ok])
    picked: dict[str, list[int]] = {}
    for name, mask in (("unstable", unst), ("stable", ~unst)):
        idx = np.flatnonzero(mask)
        k = min(n_half, len(idx))
        sel = maximin_subset(X[idx], k, cfg.bounds) if k > 0 else np.array([], int)
        picked[name] = [ok[i] for i in idx[sel]]
    note = None
    for name, other in (("unstable", "stable"), ("stable", "unstable")):
        short = n_half - len(picked[name])
        if short > 0:
            taken = set(picked[other])
            rest = [i for i in ok if i not in taken and i not in picked[name]]
            if rest:
                Xr = np.array([train[i]["spec"]["shape"] for i in rest], dtype=float)
                start = np.array([train[i]["spec"]["shape"] for i in picked[other]], dtype=float)
                sel = maximin_subset(Xr, min(short, len(rest)), cfg.bounds, start=start)
                picked[other] += [rest[i] for i in sel]
            note = f"only {n_half - short} {name} shapes available; filled from {other}"
    return {"indices": picked["unstable"] + picked["stable"], "classes": picked, "note": note}


def nr_specs(cfg: Config, shapes: np.ndarray) -> list[RunSpec]:
    num, res = NR
    return [RunSpec(tuple(float(v) for v in x), cfg.re, num, res) for x in shapes]


def perturbations(cfg: Config, bases: np.ndarray) -> list[np.ndarray]:
    d = cfg.designs.e3
    rng = np.random.default_rng(cfg.seed + 5)
    return [
        perturb(
            b,
            int(d.n_samples),
            float(d.sd_rel),
            float(d.sd_theta_deg),
            rng,
            lambda x: valid(cfg, x),
        )
        for b in bases
    ]


def fresh_shapes(cfg: Config, bases: np.ndarray) -> np.ndarray:
    """n_fresh perturbed shapes per base for the HR check (own random stream)."""
    d = cfg.designs.e3
    rng = np.random.default_rng(cfg.seed + 6)
    out = [
        perturb(
            b, int(d.n_fresh), float(d.sd_rel), float(d.sd_theta_deg), rng, lambda x: valid(cfg, x)
        )
        for b in bases
    ]
    return np.vstack(out)


def budget(
    cfg: Config,
    gps: dict[str, GP],
    base_recs: list[dict[str, Any]],
    nr_recs: list[dict[str, Any]],
    samples: list[np.ndarray],
) -> dict[str, Any]:
    """Per base shape and metric: geometric 90% width (surrogate draws), HR and
    NR values, solver effect and ratio."""
    rng = np.random.default_rng(cfg.seed + 7)
    rows = []
    for rb, rn, P in zip(base_recs, nr_recs, samples, strict=True):
        row: dict[str, Any] = {
            "shape": rb["spec"]["shape"],
            "nr_status": rn["status"],
            "metrics": {},
        }
        for m in METRICS:
            draws = gps[m].sample(P, rng)
            w = interval_width(draws, 0.9)
            hr = rb["metrics"][m]
            nr = rn["metrics"][m] if rn["status"] == "ok" else None
            row["metrics"][m] = {
                "hr": hr,
                "nr": nr,
                "width90": w,
                "q05": float(np.quantile(draws, 0.05)),
                "q95": float(np.quantile(draws, 0.95)),
                "solver_effect": None if nr is None else abs(hr - nr),
                "ratio": None if nr is None else solver_to_geometry_ratio(hr, nr, w),
            }
        rows.append(row)
    summary = {}
    for m in METRICS:
        r = [row["metrics"][m]["ratio"] for row in rows if row["metrics"][m]["ratio"] is not None]
        summary[m] = {
            "median_ratio": float(np.median(r)) if r else None,
            "n_ratio_above_1": int(np.sum(np.array(r) > 1)),
            "n": len(r),
        }
    return {"bases": rows, "summary": summary}


def fresh_check(cfg: Config, gp: GP, recs: list[dict[str, Any]]) -> dict[str, Any]:
    """TAWSS of fresh HR runs against the surrogate's 95% interval."""
    good = [r for r in recs if r["status"] == "ok"]
    X = np.array([r["spec"]["shape"] for r in good], dtype=float)
    y = np.array([r["metrics"]["tawss"] for r in good], dtype=float)
    lo, hi = gp.interval(X, 0.95)
    inside = (y >= lo) & (y <= hi)
    n_in = int(inside.sum())
    return {
        "n_runs": len(recs),
        "n_ok": len(good),
        "n_inside_95": n_in,
        "pass": n_in >= int(cfg.targets.e3.inside_95_min),
        "y": y,
        "lo": lo,
        "hi": hi,
        "shapes": X,
    }

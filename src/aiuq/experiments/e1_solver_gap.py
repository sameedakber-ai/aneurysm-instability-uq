"""E1: the solver gap. A 2 x 2 design, numerics {low dissipation, dissipative} x
resolution {fine, coarse}, on 8 idealized 2D shapes at the frozen Re_mean.

Shape selection (fixed before E1): the 4 pilot shapes plus 4 shapes chosen by
greedy maximin (unit-box distance) from a fixed-seed candidate set of valid
shapes. If fewer than ``min_unstable`` of the 8 are unstable under HR, the
added shape farthest from every unstable shape is replaced by the valid
candidate nearest to an unstable pilot, one at a time, at most 4 times; every
replacement is recorded.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from aiuq.cfd.strategies import CELLS, RunSpec
from aiuq.config import Config
from aiuq.design import maximin_subset, to_unit
from aiuq.experiments.common import cache, paths
from aiuq.geometry.shapes import ShapeParams, check_shape
from aiuq.runner import run_specs

log = logging.getLogger(__name__)
CELL_ORDER = ("HR", "NRnum_fine", "HRnum_coarse", "NR")


def valid(cfg: Config, x: np.ndarray) -> bool:
    return check_shape(ShapeParams.from_array(x), cfg)[0]


def candidates(cfg: Config) -> np.ndarray:
    rng = np.random.default_rng(cfg.seed + 1)
    b = cfg.bounds
    out = []
    n = int(cfg.designs.e1.n_candidates)
    while len(out) < n // 10:  # valid candidates kept (a tenth of the nominal count)
        x = b[:, 0] + rng.random(4) * (b[:, 1] - b[:, 0])
        if valid(cfg, x):
            out.append(x)
    return np.asarray(out)


def select_shapes(cfg: Config) -> np.ndarray:
    pilots = np.asarray(cfg.verification.pilots, dtype=float)
    cands = candidates(cfg)
    k = int(cfg.designs.e1.n_shapes) - len(pilots)
    idx = maximin_subset(cands, k, cfg.bounds, start=pilots)
    return np.vstack([pilots, cands[idx]])


def specs_for(shapes: np.ndarray, re: float) -> list[RunSpec]:
    out = []
    for x in shapes:
        for cell in CELL_ORDER:
            num, res = CELLS[cell]
            out.append(RunSpec(tuple(float(v) for v in x), re, num, res))
    return out


def ensure_unstable(cfg: Config, shapes: np.ndarray, thr: float) -> tuple[np.ndarray, list]:
    """Run HR on the shapes and apply the replacement rule. Returns final shapes
    and the list of replacements."""
    p = paths(cfg)
    re = cfg.re
    pilots = np.asarray(cfg.verification.pilots, dtype=float)
    cands = candidates(cfg)
    replacements = []
    for _ in range(5):
        recs = run_specs(
            cfg, [RunSpec(tuple(map(float, x)), re) for x in shapes], cache(cfg), p["runs"]
        )
        unstable = np.array([r["status"] == "ok" and r["metrics"]["spi"] > thr for r in recs])
        if unstable.sum() >= int(cfg.designs.e1.min_unstable) or len(replacements) >= 4:
            return shapes, replacements
        U = to_unit(shapes, cfg.bounds)
        uref = U[unstable] if unstable.any() else to_unit(pilots, cfg.bounds)
        added = np.arange(len(pilots), len(shapes))
        far = added[np.argmax([np.min(np.linalg.norm(uref - U[i], axis=1)) for i in added])]
        upil = [i for i in range(len(pilots)) if unstable[i]] or list(range(len(pilots)))
        Uc = to_unit(cands, cfg.bounds)
        used = {tuple(np.round(s, 9)) for s in shapes}
        d = np.min(np.linalg.norm(Uc[:, None] - U[upil][None], axis=2), axis=1)
        for j in np.argsort(d):
            if tuple(np.round(cands[j], 9)) not in used:
                break
        replacements.append({"removed": shapes[far].tolist(), "added": cands[j].tolist()})
        shapes = shapes.copy()
        shapes[far] = cands[j]
    return shapes, replacements


def effects(vals: dict[str, float]) -> dict[str, float | None]:
    """Two-way decomposition of one metric over the 2 x 2 cells of one shape.

    numerics = mean over resolutions of (low dissipation - dissipative);
    resolution = mean over numerics of (fine - coarse); interaction = half the
    difference of the numerics contrasts. When a cross cell is missing (a run
    diverged), only the contrasts available at fixed level are returned:
    numerics at fine resolution (HR - NRnum_fine) and resolution with
    dissipative numerics (NRnum_fine - NR).
    """
    LF, DF, LC, DC = (vals.get(c) for c in ("HR", "NRnum_fine", "HRnum_coarse", "NR"))
    out: dict[str, float | None] = {
        "numerics_at_fine": None if LF is None or DF is None else LF - DF,
        "resolution_at_dissipative": None if DF is None or DC is None else DF - DC,
        "numerics": None,
        "resolution": None,
        "interaction": None,
    }
    if None not in (LF, DF, LC, DC):
        out["numerics"] = 0.5 * ((LF - DF) + (LC - DC))
        out["resolution"] = 0.5 * ((LF - LC) + (DF - DC))
        out["interaction"] = 0.5 * ((LF - DF) - (LC - DC))
    return out


def summarize(cfg: Config, recs: list[dict[str, Any]], thr: float) -> dict[str, Any]:
    """Per-shape cells, effects, the hypotheses H1 to H3 and wall times."""
    from aiuq.analysis.metrics import METRICS

    t = cfg.targets.e1
    by_shape: dict[tuple, dict[str, dict]] = {}
    for r in recs:
        by_shape.setdefault(tuple(r["spec"]["shape"]), {})[r["cell"]] = r
    shapes_out = []
    for shape, cells in by_shape.items():
        row: dict[str, Any] = {"shape": list(shape), "cells": {}}
        for c in CELL_ORDER:
            r = cells.get(c)
            if r is None:
                continue
            row["cells"][c] = {
                "key": r["key"],
                "status": r["status"],
                "wall_time_s": r.get("wall_time_s"),
                "max_courant": r.get("max_courant"),
                "metrics": {m: r["metrics"][m] for m in METRICS} if r["status"] == "ok" else None,
            }
        row["effects"] = {}
        for m in METRICS:
            vals = {
                c: v["metrics"][m]
                for c, v in row["cells"].items()
                if v["status"] == "ok" and v["metrics"] is not None
            }
            row["effects"][m] = effects(vals)
        shapes_out.append(row)

    def val(row: dict, c: str, m: str) -> float | None:
        v = row["cells"].get(c)
        return None if v is None or v["metrics"] is None else v["metrics"][m]

    hr_unst = [r for r in shapes_out if (val(r, "HR", "spi") or 0) > thr]
    nr_unst = [r for r in shapes_out if (val(r, "NR", "spi") or 0) > thr]
    lower = [
        r
        for r in hr_unst
        if val(r, "NR", "spi") is not None and val(r, "NR", "spi") < val(r, "HR", "spi")
    ]
    frac_lower = len(lower) / len(hr_unst) if hr_unst else float("nan")
    h1 = len(nr_unst) < len(hr_unst) and frac_lower >= t.h1_fraction
    ratios = [
        val(r, "NR", "spi") / val(r, "HR", "spi")
        for r in hr_unst
        if val(r, "NR", "spi") is not None
    ]
    dt = [
        abs(val(r, "NR", "tawss") - val(r, "HR", "tawss")) / val(r, "HR", "tawss")
        for r in shapes_out
        if val(r, "NR", "tawss") is not None and val(r, "HR", "tawss") is not None
    ]
    frac_h2 = float(np.mean(np.array(dt) < t.h2_tawss_rel)) if dt else float("nan")
    h2 = frac_h2 >= t.h2_fraction

    def mean_abs(m: str, key: str) -> float | None:
        v = [abs(r["effects"][m][key]) for r in shapes_out if r["effects"][m][key] is not None]
        return float(np.mean(v)) if v else None

    full = all(r["effects"]["spi"]["numerics"] is not None for r in shapes_out)
    if full:
        num_spi, res_spi, basis = (
            mean_abs("spi", "numerics"),
            mean_abs("spi", "resolution"),
            "full 2 x 2",
        )
    else:
        num_spi = mean_abs("spi", "numerics_at_fine")
        res_spi = mean_abs("spi", "resolution_at_dissipative")
        basis = "fixed-level contrasts (a cross cell diverged)"
    h3 = num_spi is not None and res_spi is not None and num_spi > res_spi
    effects_table = {
        m: {
            k: mean_abs(m, k)
            for k in (
                "numerics",
                "resolution",
                "interaction",
                "numerics_at_fine",
                "resolution_at_dissipative",
            )
        }
        for m in METRICS
    }
    walls: dict[str, list[float]] = {}
    for r in shapes_out:
        for c, v in r["cells"].items():
            if v["wall_time_s"] is not None:
                walls.setdefault(c, []).append(v["wall_time_s"])
    return {
        "threshold": thr,
        "shapes": shapes_out,
        "n_hr_unstable": len(hr_unst),
        "n_nr_unstable": len(nr_unst),
        "n_hr_unstable_flagged_by_nr": sum(1 for r in hr_unst if (val(r, "NR", "spi") or 0) > thr),
        "median_spi_ratio_nr_hr": float(np.median(ratios)) if ratios else None,
        "H1": {"supported": bool(h1), "fraction_nr_lower": frac_lower},
        "H2": {"supported": bool(h2), "fraction_within": frac_h2, "rel_diffs": dt},
        "H3": {"supported": bool(h3), "numerics": num_spi, "resolution": res_spi, "basis": basis},
        "mean_abs_effects": effects_table,
        "wall_time_s": {c: {"median": float(np.median(v)), "n": len(v)} for c, v in walls.items()},
    }

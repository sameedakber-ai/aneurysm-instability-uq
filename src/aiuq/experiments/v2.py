"""v2: verify the HR solution, then redo E1 on the verified level.

Stages (plan and statistics in docs/DECISIONS.md, "v2 plan"):

- V1, the moderate-Re artifact on shape A at Re_mean 400: near-neck mesh
  quality, fluctuation wavelength in cells, frequency test, and two reruns on
  the HR resolution (a mesh graded near the neck; the LUST scheme).
- V2, mesh, time-step and outlet study at Re_mean 550 with 10 analysed cycles
  and batch-means standard errors; the verification level.
- V3, E1 on the verification level, the upwind mesh sweep and the
  effective-viscosity reference runs (post hoc).

Every run goes through ``run_budgeted``: a run starts only while the CFD wall
time spent by v2 runs (sum of run wall times / 2 for two runs in parallel) is
below ``v2.budget_wall_h``.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from aiuq.analysis import fluct, meshq, stats
from aiuq.analysis.metrics import METRICS
from aiuq.cfd.case import geometry_for
from aiuq.cfd.run import cache_key, cycle_metrics_from_series, run_case
from aiuq.cfd.strategies import RunSpec, strategy_settings
from aiuq.config import Config
from aiuq.experiments.common import cache, paths, read_json, write_json
from aiuq.geometry.mesh import generate_2d

log = logging.getLogger(__name__)
STAT_METRICS = (*METRICS, "f_dominant")
_LOCK = threading.Lock()


# ---- budgeted runner ---------------------------------------------------------------
def ledger_path(cfg: Config) -> Path:
    return paths(cfg)["processed"] / "v2" / "ledger.json"


def ledger(cfg: Config) -> dict[str, Any]:
    p = ledger_path(cfg)
    return read_json(p) if p.exists() else {"runs": {}}


def used_wall_h(cfg: Config) -> float:
    """CFD wall time used by v2 runs so far, h (two runs in parallel)."""
    return sum(ledger(cfg)["runs"].values()) / 3600.0 / 2.0


def run_budgeted(cfg: Config, specs: list[RunSpec], fallback: bool = False) -> list[dict]:
    """Run specs two at a time, longest first as given; a run that is not
    cached starts only while the v2 wall time is under the cap. Records are
    returned in input order; a skipped run has status "not run (budget)"."""
    c = cache(cfg)
    runs_dir = paths(cfg)["runs"]
    cap = float(cfg.v2.budget_wall_h)

    def one(spec: RunSpec) -> dict[str, Any]:
        key = cache_key(cfg, spec)
        if c.has(key):
            return c.get(key)
        with _LOCK:
            if used_wall_h(cfg) >= cap:
                log.warning("budget cap reached; not starting %s", key)
                return {"key": key, "spec": spec.key_dict(), "status": "not run (budget)"}
        rec = run_case(cfg, spec, c, runs_dir)
        with _LOCK:
            led = ledger(cfg)
            led["runs"][key] = float(rec.get("wall_time_s", 0.0))
            write_json(ledger_path(cfg), led)
        log.info(
            "v2 run %s %s: status=%s spi=%s wall=%.0fs (v2 wall used %.2f h)",
            key,
            spec.key_dict(),
            rec["status"],
            (rec.get("metrics") or {}).get("spi"),
            rec.get("wall_time_s", 0.0),
            used_wall_h(cfg),
        )
        if (
            fallback
            and rec["status"] != "ok"
            and spec.numerics == "low_dissipation"
            and not spec.use_fallback
        ):
            rec2 = one(spec.with_(use_fallback=True))
            return dict(rec2, fallback_of=key)
        return rec

    with ThreadPoolExecutor(max_workers=int(cfg.compute.n_workers)) as pool:
        return list(pool.map(one, specs))


# ---- statistics of one run -----------------------------------------------------------
def run_stats(cfg: Config, rec: dict[str, Any]) -> dict[str, Any] | None:
    """Mean over analysed cycles, batch-means SE and lag-1 autocorrelation of
    every metric, plus the whole-window metrics (v1 definitions)."""
    if rec.get("status") != "ok":
        return None
    s = cache(cfg).series(rec["key"])
    cm = cycle_metrics_from_series(cfg, s)
    out = {m: stats.batch_means(cm[m]) for m in STAT_METRICS}
    out["cycles"] = {m: cm[m].tolist() for m in STAT_METRICS}
    out["whole_window"] = {k: rec["metrics"][k] for k in (*METRICS, "f_dominant")}
    out["n_cells"] = (rec.get("mesh") or {}).get("n_cells")
    out["wall_time_s"] = rec.get("wall_time_s")
    return out


def summarize_run(cfg: Config, rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "key": rec.get("key"),
        "spec": rec.get("spec"),
        "status": rec.get("status"),
        "error": rec.get("error"),
        "fallback_of": rec.get("fallback_of"),
        "mass_imbalance_max": rec.get("mass_imbalance_max"),
        "max_courant": rec.get("max_courant"),
        "wall_time_s": rec.get("wall_time_s"),
        "stats": run_stats(cfg, rec),
    }


def compare(a: dict | None, b: dict | None, z: float) -> dict[str, Any] | None:
    """Per-metric difference a - b (statistics dicts from ``run_stats``)."""
    if a is None or b is None:
        return None
    return {m: stats.difference(a[m], b[m], z) for m in STAT_METRICS}


def peak_ratio(cfg: Config) -> tuple[float, float]:
    """(Q_peak / Q_mean, t_peak / T) of the inflow waveform."""
    t = np.linspace(0, 1, 20001)[:-1]
    q = np.ones_like(t)
    for n, (a, b) in enumerate(zip(cfg.waveform.a, cfg.waveform.b, strict=True), start=1):
        q += a * np.cos(2 * np.pi * n * t) + b * np.sin(2 * np.pi * n * t)
    i = int(np.argmax(q))
    return float(q[i]), float(t[i])


def strouhal(cfg: Config, shape: list[float], re: float, f: float | None) -> float | None:
    """f w / U_peak with w = NR D the neck width and U_peak the bulk inlet
    velocity at peak flow."""
    if f is None or not np.isfinite(f):
        return None
    U = cfg.u_mean(re) * peak_ratio(cfg)[0]
    return float(f * shape[2] * cfg.geometry.D / U)


# ---- V1 ------------------------------------------------------------------------------
def v1_specs(cfg: Config) -> dict[str, RunSpec]:
    v = cfg.v2
    base = RunSpec(
        tuple(v.shape_a), float(v.re_v1), analysed_cycles=int(v.v1_analysed_cycles), snapshots=True
    )
    return {
        "hr": base,
        "hr_neck_graded": base.with_(mesh_variant="neck_graded"),
        "hr_lust": base.with_(use_fallback=True),
    }


def mesh_quality_table(cfg: Config, shape: list[float], region_D: float = 0.5) -> dict:
    """Quality near the neck (cells within region_D of either neck corner) and
    overall, for the coarse, HR, fine and neck-graded HR meshes of a shape.
    Meshes are generated afresh (gmsh output can differ slightly between runs)."""
    geo = geometry_for(cfg, RunSpec(tuple(shape), cfg.re))
    out = {}
    for name, level, variant in (
        ("hr_coarse", "hr_coarse", None),
        ("hr", "hr", None),
        ("hr_fine", "hr_fine", None),
        ("hr_neck_graded", "hr", "neck_graded"),
    ):
        m2, _ = generate_2d(geo, cfg, level, 0, variant)
        pos = {int(t): i for i, t in enumerate(m2["tags"])}
        cells = [[pos[n] for n in c] for c in m2["cells"]]
        cen, _a = meshq.cell_geometry(m2["xy"], [m2["xy"][c] for c in cells])
        d = np.min([np.linalg.norm(cen - np.asarray(p), axis=1) for p in geo.neck], axis=0)
        out[name] = meshq.quality(m2["xy"], cells, d < region_D * cfg.geometry.D)
    return out


def snapshot_wavelength(cfg: Config, rec: dict[str, Any]) -> dict[str, Any] | None:
    if rec.get("status") != "ok":
        return None
    s = cache(cfg).series(rec["key"])
    if "snap_u" not in s:
        return None
    t = s["snap_t"]
    dt = float(np.median(np.diff(t)))
    hp = fluct.highpass(s["snap_u"].astype(float), dt, float(cfg.metrics.spi_cutoff_hz))
    w = fluct.wavelength_cells(hp, s["snap_xy"], s["snap_pairs"].astype(int))
    w["median_cell_h_m"] = float(np.median(np.sqrt(s["snap_area"])))
    return w


def run_v1(cfg: Config) -> dict[str, Any]:
    sp = v1_specs(cfg)
    recs = dict(zip(sp, run_budgeted(cfg, list(sp.values())), strict=True))
    thr = float(cfg.reynolds.threshold)
    runs = {k: summarize_run(cfg, r) for k, r in recs.items()}
    for k, r in recs.items():
        runs[k]["wavelength"] = snapshot_wavelength(cfg, r)
    shape = list(cfg.v2.shape_a)
    # frequency test: every stored HR-numerics run of shape A (v1 and V1 runs)
    freq = []
    c = cache(cfg)
    from aiuq.experiments.e0_verify import LEVELS

    for re in (325.0, 400.0, 550.0):
        for lv in LEVELS:
            rec = c.get(
                cache_key(cfg, RunSpec(tuple(shape), re, mesh_level=None if lv == "hr" else lv))
            )
            if rec is None or rec["status"] != "ok":
                continue
            m = rec["metrics"]
            unstable = m["spi"] > thr
            f = m["f_dominant"] if unstable else None
            freq.append(
                {
                    "re": re,
                    "mesh": lv,
                    "variant": None,
                    "scheme": "linear",
                    "cycles": 2,
                    "spi": m["spi"],
                    "unstable": unstable,
                    "f_dominant": f,
                    "strouhal": strouhal(cfg, shape, re, f),
                }
            )
    for k, r in runs.items():
        st = r["stats"]
        if st is None:
            continue
        unstable = st["spi"]["mean"] > thr
        f = st["f_dominant"]["mean"] if unstable else None
        freq.append(
            {
                "re": float(cfg.v2.re_v1),
                "mesh": "hr",
                "variant": "neck_graded" if "graded" in k else None,
                "scheme": "LUST" if "lust" in k else "linear",
                "cycles": int(cfg.v2.v1_analysed_cycles),
                "spi": st["spi"]["mean"],
                "spi_se": st["spi"]["se"],
                "unstable": unstable,
                "f_dominant": f,
                "strouhal": strouhal(cfg, shape, float(cfg.v2.re_v1), f),
            }
        )

    def gone(k: str) -> bool | None:
        st = runs[k]["stats"]
        return None if st is None else bool(st["spi"]["mean"] <= thr)

    g, lu = gone("hr_neck_graded"), gone("hr_lust")
    base_unstable = runs["hr"]["stats"] is not None and not gone("hr")
    verdict = (
        "numerical"
        if (g and lu and base_unstable)
        else "unresolved"
        if base_unstable
        else "baseline not unstable"
    )
    return {
        "shape": shape,
        "re": float(cfg.v2.re_v1),
        "threshold": thr,
        "runs": runs,
        "mesh_quality": mesh_quality_table(cfg, shape),
        "frequency": freq,
        "verdict": verdict,
        "graded_removes": g,
        "lust_removes": lu,
        "use_neck_grading_in_v2": bool(g and base_unstable),
    }


# ---- V2 ------------------------------------------------------------------------------
def v2_variant(cfg: Config) -> str | None:
    p = paths(cfg)["processed"] / "v2" / "v1.json"
    if not p.exists():
        raise FileNotFoundError("run V1 first (aiuq v2-v1)")
    return "neck_graded" if read_json(p)["use_neck_grading_in_v2"] else None


def v2_specs(cfg: Config) -> dict[str, RunSpec]:
    v = cfg.v2
    var = v2_variant(cfg)
    n = int(v.v2_analysed_cycles)
    re = cfg.re
    A, B = tuple(v.shape_a), tuple(v.shape_b)
    out: dict[str, RunSpec] = {}
    for sname, shape, levels in (
        ("A", A, ("hr_finer", "hr_fine", "hr", "nr")),
        ("B", B, ("hr_fine", "hr", "nr")),
    ):
        for lv in levels:
            out[f"{sname}/{lv}"] = RunSpec(
                shape,
                re,
                mesh_level=None if lv == "hr" else lv,
                analysed_cycles=n,
                mesh_variant=var,
            )
    base = out["A/hr"]
    out["A/hr_dt_half"] = base.with_(dt_factor=float(v.dt_factor_half_co))
    out["A/hr_outlet_long"] = base.with_(outlet_length_D=float(v.outlet_long_D))
    return out


def sweep_specs(cfg: Config) -> dict[str, RunSpec]:
    """Upwind numerics with the HR time step (Courant 0.5) on several mesh
    levels, the v1 NR runs (upwind, Euler, T / 1000, NR mesh), and HR numerics
    with raised viscosity on the HR level (post hoc references)."""
    v = cfg.v2
    var = v2_variant(cfg)
    out: dict[str, RunSpec] = {}
    for sname, shape in (("A", tuple(v.shape_a)), ("B", tuple(v.shape_b))):
        for lv in v.sweep_levels:
            out[f"{sname}/upwind/{lv}"] = RunSpec(
                shape,
                cfg.re,
                numerics="dissipative",
                resolution="fine",
                mesh_level=None if lv == "hr" else lv,
                mesh_variant=var,
            )
        out[f"{sname}/NR"] = RunSpec(shape, cfg.re, numerics="dissipative", resolution="coarse")
        for f in v.viscosity_ladder:
            out[f"{sname}/nu{f:g}"] = RunSpec(shape, cfg.re, nu_factor=float(f), mesh_variant=var)
    return out


LEVEL_ORDER = ("nr", "hr", "hr_fine", "hr_finer")
V1_TOL = {"tawss": "mesh_tawss", "spi": "mesh_spi"}


def choose_level(cfg: Config, levels: dict[str, dict | None]) -> dict[str, Any]:
    """Coarsest level whose difference from the next finer level is, for both
    sac TAWSS and sac SPI, unresolved (|z| <= z_resolved) or within the v1
    tolerance (3% TAWSS, 15% SPI); otherwise the finest level run."""
    z = float(cfg.v2.z_resolved)
    t = cfg.targets.e0
    run = [lv for lv in LEVEL_ORDER if levels.get(lv) is not None]
    steps = []
    chosen = None
    for a, b in itertools.pairwise(run):
        d = compare(levels[a], levels[b], z)
        ok = {}
        for m, tol in (("tawss", t.mesh_tawss), ("spi", t.mesh_spi)):
            ok[m] = bool((not d[m]["resolved"]) or abs(d[m]["rel"]) < float(tol))
        steps.append(
            {
                "level": a,
                "next": b,
                "tawss_ok": ok["tawss"],
                "spi_ok": ok["spi"],
                "tawss_only_ok": ok["tawss"],
            }
        )
        if chosen is None and all(ok.values()):
            chosen = a
    tawss_only = next((s["level"] for s in steps if s["tawss_only_ok"]), run[-1] if run else None)
    return {
        "chosen": chosen or (run[-1] if run else None),
        "converged": chosen is not None,
        "steps": steps,
        "tawss_only_choice": tawss_only,
    }


def run_v2(cfg: Config) -> dict[str, Any]:
    sp = v2_specs(cfg)
    sw = sweep_specs(cfg)
    allspecs = list(sp.values()) + list(sw.values())
    recs = run_budgeted(cfg, allspecs)
    r_v2 = dict(zip(sp, recs[: len(sp)], strict=True))
    z = float(cfg.v2.z_resolved)
    runs = {k: summarize_run(cfg, r) for k, r in r_v2.items()}
    st = {k: r["stats"] for k, r in runs.items()}
    out: dict[str, Any] = {"variant": v2_variant(cfg), "runs": runs, "shapes": {}}
    choices = {}
    for sname in ("A", "B"):
        lv = {L: st.get(f"{sname}/{L}") for L in LEVEL_ORDER}
        steps = {}
        for a, b in itertools.pairwise(LEVEL_ORDER):
            steps[f"{a}->{b}"] = compare(lv.get(a), lv.get(b), z)
        rich = {}
        if all(lv.get(L) is not None for L in ("hr", "hr_fine", "hr_finer")):
            for m in STAT_METRICS:
                rich[m] = stats.richardson(
                    lv["hr"][m]["mean"], lv["hr_fine"][m]["mean"], lv["hr_finer"][m]["mean"], 1.3
                )
        choices[sname] = choose_level(cfg, lv)
        out["shapes"][sname] = {
            "level_differences": steps,
            "richardson_hr_fine_finer": rich,
            "choice": choices[sname],
        }
    out["dt"] = compare(st.get("A/hr_dt_half"), st.get("A/hr"), z)
    out["outlet"] = compare(st.get("A/hr_outlet_long"), st.get("A/hr"), z)
    ranks = [LEVEL_ORDER.index(c["chosen"]) for c in choices.values() if c["chosen"]]
    chosen = LEVEL_ORDER[max(ranks)] if ranks else None
    out["verification_level"] = chosen
    out["mesh_converged"] = all(c["converged"] for c in choices.values())
    return out


# ---- V3 ------------------------------------------------------------------------------
def e1_shapes(cfg: Config) -> list[tuple[float, ...]]:
    from aiuq.experiments.e1_solver_gap import select_shapes

    e1 = read_json(paths(cfg)["processed"] / "e1" / "summary.json")
    full = [tuple(float(v) for v in x) for x in select_shapes(cfg)]
    stored = [r["shape"] for r in e1["shapes"]]
    shapes = []
    for s in stored:  # the stored shapes are rounded; match them to full precision
        m = min(full, key=lambda f: max(abs(a - b) for a, b in zip(f, s, strict=True)))
        if max(abs(a - b) for a, b in zip(m, s, strict=True)) > 1e-6:
            raise ValueError(f"E1 shape {s} not reproduced")
        shapes.append(m)
    return shapes


def v3_specs(cfg: Config, level: str, n_shapes: int | None = None) -> dict[str, RunSpec]:
    var = v2_variant(cfg)
    out = {}
    v2runs = read_json(paths(cfg)["processed"] / "v2" / "v2.json")["runs"]
    shapes = e1_shapes(cfg)[: n_shapes or None]
    for i, s in enumerate(shapes):
        reuse = None
        for k, r in v2runs.items():
            sp = r["spec"] or {}
            if (
                r["status"] == "ok"
                and tuple(sp.get("shape", ())) == tuple(float(f"{v:.10g}") for v in s)
                and (sp.get("mesh_level") or "hr") == level
                and sp.get("dt_factor", 1.0) == 1.0
                and sp.get("outlet_length_D") is None
            ):
                reuse = k
        hr = RunSpec(
            s,
            cfg.re,
            mesh_level=None if level == "hr" else level,
            analysed_cycles=int(cfg.v2.v3_analysed_cycles),
            mesh_variant=var,
        )
        if reuse is not None:  # the V2 run of this shape on this level (10 cycles)
            sp = v2runs[reuse]["spec"]
            hr = RunSpec(
                s,
                cfg.re,
                mesh_level=sp.get("mesh_level"),
                analysed_cycles=sp.get("analysed_cycles"),
                mesh_variant=sp.get("mesh_variant"),
            )
        out[f"{i}/HR"] = hr
        out[f"{i}/upwind"] = RunSpec(
            s,
            cfg.re,
            numerics="dissipative",
            resolution="fine",
            mesh_level=None if level == "hr" else level,
            mesh_variant=var,
        )
        out[f"{i}/NR"] = RunSpec(s, cfg.re, numerics="dissipative", resolution="coarse")
    return out


def run_v3(cfg: Config, n_shapes: int | None = None) -> dict[str, Any]:
    v2 = read_json(paths(cfg)["processed"] / "v2" / "v2.json")
    level = v2["verification_level"]
    sp = v3_specs(cfg, level, n_shapes)
    keys = list(sp)
    order = sorted(keys, key=lambda k: (not k.endswith("HR"), k))  # long runs first
    recs_o = run_budgeted(cfg, [sp[k] for k in order], fallback=True)
    recs = dict(zip(order, recs_o, strict=True))
    z = float(cfg.v2.z_resolved)
    thr = float(cfg.reynolds.threshold)
    t1 = cfg.targets.e1
    shapes = []
    n = len({k.split("/")[0] for k in keys})
    for i in range(n):
        cells = {c: summarize_run(cfg, recs[f"{i}/{c}"]) for c in ("HR", "upwind", "NR")}
        st = {c: v["stats"] for c, v in cells.items()}
        row: dict[str, Any] = {"shape": list(sp[f"{i}/HR"].shape), "cells": cells}
        if all(st.values()):
            row["numerics"] = compare(st["HR"], st["upwind"], z)
            row["resolution"] = compare(st["upwind"], st["NR"], z)
            row["hr_minus_nr"] = compare(st["HR"], st["NR"], z)
            hs = st["HR"]["spi"]
            row["hr_unstable"] = bool(hs["mean"] > thr)
            row["hr_unstable_resolved"] = bool(hs["mean"] - z * (hs["se"] or 0.0) > thr)
            row["nr_unstable"] = bool(st["NR"]["spi"]["mean"] > thr)
        shapes.append(row)
    ok = [r for r in shapes if "numerics" in r]
    hr_unst = [r for r in ok if r["hr_unstable"]]
    h1_frac = (
        float(np.mean([r["hr_minus_nr"]["spi"]["diff"] > 0 for r in hr_unst])) if hr_unst else None
    )
    gaps = [r["hr_minus_nr"]["tawss"] for r in ok]
    h2_within = [
        abs(g["diff"]) / abs(r["cells"]["HR"]["stats"]["tawss"]["mean"]) < t1.h2_tawss_rel
        for g, r in zip(gaps, ok, strict=True)
    ]

    def mean_abs(kind: str, m: str) -> dict[str, float]:
        d = [r[kind][m] for r in ok]
        return {
            "mean_abs": float(np.mean([abs(x["diff"]) for x in d])),
            "se": float(math.sqrt(sum(x["se"] ** 2 for x in d)) / len(d)),
        }

    effects = (
        {
            m: {"numerics": mean_abs("numerics", m), "resolution": mean_abs("resolution", m)}
            for m in STAT_METRICS
        }
        if ok
        else {}
    )
    v2s = v2["shapes"]
    band = {}
    nxt = LEVEL_ORDER[LEVEL_ORDER.index(level) + 1] if level != LEVEL_ORDER[-1] else None
    for sname in ("A", "B"):
        d = v2s[sname]["level_differences"].get(f"{level}->{nxt}") if nxt else None
        if d is not None:
            band[sname] = {"rel": d["tawss"]["rel"], "rel_se": d["tawss"]["rel_se"]}
    n_flag = sum(r["hr_unstable"] for r in ok)
    return {
        "level": level,
        "variant": v2_variant(cfg),
        "mesh_converged": v2["mesh_converged"],
        "shapes": shapes,
        "n_shapes": len(ok),
        "n_hr_unstable": n_flag,
        "n_hr_unstable_resolved": sum(r["hr_unstable_resolved"] for r in ok),
        "n_nr_unstable": sum(r["nr_unstable"] for r in ok),
        "H1": {
            "fraction_nr_lower": h1_frac,
            "supported": bool(
                h1_frac is not None
                and sum(r["nr_unstable"] for r in ok) < n_flag
                and h1_frac >= t1.h1_fraction
            ),
        },
        "H2": {
            "rel_gaps": [
                g["diff"] / abs(r["cells"]["HR"]["stats"]["tawss"]["mean"])
                for g, r in zip(gaps, ok, strict=True)
            ],
            "fraction_within": float(np.mean(h2_within)) if ok else None,
            "supported": bool(ok and np.mean(h2_within) >= t1.h2_fraction),
            "mesh_band_tawss_rel": band,
        },
        "H3": {
            "numerics": effects.get("spi", {}).get("numerics"),
            "resolution": effects.get("spi", {}).get("resolution"),
            "supported": bool(
                effects
                and effects["spi"]["numerics"]["mean_abs"]
                > effects["spi"]["resolution"]["mean_abs"]
            ),
            "resolved": bool(
                effects
                and effects["spi"]["numerics"]["mean_abs"]
                - effects["spi"]["resolution"]["mean_abs"]
                > z
                * math.hypot(effects["spi"]["numerics"]["se"], effects["spi"]["resolution"]["se"])
            ),
        },
        "effects": effects,
    }


# ---- numerical viscosity (post hoc) ---------------------------------------------------
def sweep_analysis(cfg: Config) -> dict[str, Any]:
    """Upwind runs on several levels and HR-numerics runs with raised viscosity:
    sac TAWSS and SPI against the viscosity ratio. The numerical viscosity of
    upwinding is estimated as |u| h / 2, in the sac (|u| the probe-mean speed at
    peak inflow, h the median sac cell size) and in the parent vessel (|u| the
    bulk inlet velocity at peak flow, h the median parent cell size near the
    neck)."""
    sw = sweep_specs(cfg)
    c = cache(cfg)
    nu = cfg.nu
    q_pk, t_pk = peak_ratio(cfg)
    rows = []
    for k, spec in sw.items():
        rec = c.get(cache_key(cfg, spec))
        if rec is None or rec["status"] != "ok":
            rows.append({"name": k, "status": None if rec is None else rec["status"]})
            continue
        s = c.series(rec["key"])
        fs, T, _ns, n_an, u_mean = (float(v) for v in s["meta"])
        n_per = round(fs * T)
        idx = [round(t_pk * n_per) + j * n_per for j in range(int(n_an))]
        u_sac = float(np.linalg.norm(s["u_probes"][idx].astype(float), axis=-1).mean())
        row: dict[str, Any] = {
            "name": k,
            "status": "ok",
            "shape": list(spec.shape),
            "spec": spec.key_dict(),
            "tawss": rec["metrics"]["tawss"],
            "spi": rec["metrics"]["spi"],
            "u_sac_peak": u_sac,
            "u_parent_peak": u_mean * q_pk,
        }
        if spec.numerics == "dissipative":
            geo = geometry_for(cfg, spec)
            level = strategy_settings(cfg, spec)["mesh_level"]
            _m, st = generate_2d(geo, cfg, level, 0, spec.mesh_variant)
            u_par = u_mean * q_pk
            row["h_sac"], row["h_parent"] = st["h_sac_median"], st["h_parent_median"]
            row["nu_ratio_sac"] = 1.0 + 0.5 * u_sac * st["h_sac_median"] / nu
            row["nu_ratio_parent"] = 1.0 + 0.5 * u_par * st["h_parent_median"] / nu
            if spec.resolution == "coarse":  # fixed step: add Euler's u^2 dt / 2
                dt = T / strategy_settings(cfg, spec)["steps_per_cycle"]
                row["dt"] = dt
                row["nu_ratio_sac_with_dt"] = row["nu_ratio_sac"] + 0.5 * u_sac**2 * dt / nu
                row["nu_ratio_parent_with_dt"] = row["nu_ratio_parent"] + 0.5 * u_par**2 * dt / nu
        else:
            row["nu_ratio"] = float(spec.nu_factor)
        rows.append(row)
    v2p = paths(cfg)["processed"] / "v2" / "v2.json"
    v2runs = read_json(v2p)["runs"] if v2p.exists() else {}
    for sname in ("A", "B"):  # factor 1: the 10-cycle V2 run on the HR level
        r = v2runs.get(f"{sname}/hr")
        if r and r["status"] == "ok":
            ww = r["stats"]["whole_window"]
            rows.append(
                {
                    "name": f"{sname}/nu1",
                    "status": "ok",
                    "shape": r["spec"]["shape"],
                    "spec": r["spec"],
                    "tawss": ww["tawss"],
                    "spi": ww["spi"],
                    "nu_ratio": 1.0,
                }
            )
    tol = float(cfg.v2.collapse_tol)

    def devs_for(est: str, which: str) -> list[dict[str, Any]]:
        out = []
        for sname in ("A", "B"):
            lad = sorted(
                (r["nu_ratio"], r["tawss"])
                for r in rows
                if r.get("status") == "ok" and "nu_ratio" in r and r["name"].startswith(sname)
            )
            if len(lad) < 2:
                continue
            x, y = np.log([q[0] for q in lad]), np.log([q[1] for q in lad])
            for r in rows:
                if (
                    r.get("status") == "ok"
                    and est in r
                    and r["name"].startswith(sname)
                    and which in r["name"]
                ):
                    xv = math.log(r[est])
                    yi = float(np.exp(np.interp(xv, x, y)))
                    out.append(
                        {
                            "name": r["name"],
                            "nu_ratio": r[est],
                            "inside_ladder": bool(x[0] <= xv <= x[-1]),
                            "rel_dev": r["tawss"] / yi - 1.0,
                        }
                    )
        return out

    collapse = {}
    for est in ("nu_ratio_sac", "nu_ratio_parent"):
        d = devs_for(est, "/upwind/")
        inside = [x for x in d if x["inside_ladder"]]
        collapse[est] = {
            "deviations": d,
            "max_abs_rel_dev_inside": max((abs(x["rel_dev"]) for x in inside), default=None),
            "n_inside": len(inside),
            "n": len(d),
            "collapses": bool(
                d and len(inside) == len(d) and all(abs(x["rel_dev"]) <= tol for x in d)
            ),
        }
    nr = {
        est: devs_for(est, "/NR")
        for est in (
            "nu_ratio_sac",
            "nu_ratio_parent",
            "nu_ratio_sac_with_dt",
            "nu_ratio_parent_with_dt",
        )
    }
    return {
        "rows": rows,
        "collapse": collapse,
        "collapse_tol": tol,
        "nr_points": nr,
        "peak_ratio": q_pk,
        "t_peak": t_pk,
    }


def dump(obj: Any) -> str:
    return json.dumps(obj, indent=1, default=float)

"""v2 figures and the ``v2`` part of ``results/summary.json`` (no CFD needed).

Everything is read from ``data/processed/v2/*.json`` and the run cache; no
number is typed by hand. Results are for idealized 2D models.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aiuq.config import Config
from aiuq.experiments.common import paths, read_json

LEVEL_LABEL = {"nr": "NR mesh", "hr": "HR", "hr_fine": "fine", "hr_finer": "finer"}
SHAPE_LABEL = {"A": "shape A (1.6, 2.0, 1.0, 45 deg)", "B": "shape B (1.0, 1.4, 0.8, 15 deg)"}


def _load(path: Path) -> Any:
    return read_json(path) if path.exists() else None


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _st(runs: dict, k: str) -> dict | None:
    r = runs.get(k)
    return None if r is None else r.get("stats")


def _ms(st: dict | None, m: str) -> tuple[float, float]:
    if st is None:
        return (math.nan, math.nan)
    return (st[m]["mean"], st[m]["se"])


def _absrel(d: dict | None, m: str) -> dict[str, Any] | None:
    if d is None:
        return None
    x = d[m]
    return {
        "value": abs(x["rel"]),
        "rel_se": x["rel_se"],
        "z": x["z"],
        "resolved": x["resolved"],
    }


# ---- gate table ----------------------------------------------------------------------
def gate_table(cfg: Config, v1_summary: dict | None, v2: dict | None) -> list[dict[str, Any]]:
    """The v1 gates with their v1 values, and the v2 value of each with its
    basis. v1 targets are unchanged; a v2 value "passes" its v1 target when
    it is below the target or the difference is unresolved (|z| <= 2), and the
    two cases are reported separately."""
    t = cfg.targets.e0
    g1 = (v1_summary or {}).get("gates", {})
    runs = (v2 or {}).get("runs", {})
    sh = (v2 or {}).get("shapes", {})
    rows: list[dict[str, Any]] = []

    def v1(name: str) -> dict[str, Any]:
        g = g1.get(name) or {}
        return {"v1_value": g.get("value"), "v1_pass": g.get("pass")}

    def row(name, target, v1name, v2val, basis, shape=None):
        r = {"gate": name, "target": target, **v1(v1name), "v2": v2val, "basis": basis}
        if shape is not None:
            r["v2_shape"] = shape
        if v2val is not None and v2val.get("value") is not None:
            v = v2val["value"]
            r["v2_below_target"] = bool(v < target)
            r["v2_unresolved"] = (
                None if v2val.get("resolved") is None else bool(not v2val["resolved"])
            )
        rows.append(r)

    for name, _key in (
        ("E0 Womersley velocity L2 (HR)", None),
        ("E0 Womersley WSS amplitude (HR, harmonics 1-3)", None),
        ("E0 Womersley WSS phase deg (HR)", None),
        ("E0 SPI on synthetic signals", None),
    ):
        g = g1.get(name) or {}
        rows.append(
            {
                "gate": name,
                "target": g.get("target"),
                **v1(name),
                "v2": None,
                "basis": "not repeated in v2 (code unchanged)",
            }
        )
    for sname in ("A", "B"):
        d = (sh.get(sname) or {}).get("level_differences", {}).get("hr->hr_fine")
        for m, tgt, nm in (
            ("tawss", t.mesh_tawss, "E0 mesh study: sac TAWSS, medium to fine"),
            ("spi", t.mesh_spi, "E0 mesh study: sac SPI, medium to fine"),
            ("f_dominant", t.mesh_frequency, "E0 mesh study: dominant frequency, medium to fine"),
        ):
            row(
                nm,
                tgt,
                nm,
                _absrel(d, m),
                f"v2: {SHAPE_LABEL[sname]}, HR vs fine mesh, 10 analysed cycles, mean of "
                "cycle values; v1: shape B, 2 cycles",
                sname,
            )
    dt = (v2 or {}).get("dt")
    for m, tgt, nm in (
        ("tawss", t.dt_tawss, "E0 time-step study: sac TAWSS"),
        ("spi", t.dt_spi, "E0 time-step study: sac SPI"),
    ):
        row(
            nm,
            tgt,
            nm,
            _absrel(dt, m),
            "v2: shape A, HR mesh, Courant 0.5 vs 0.25, 10 cycles; v1: shape B, 2 cycles",
        )
    ol = (v2 or {}).get("outlet")
    if ol is not None:
        worst = max(("tawss", "osi", "max_wss"), key=lambda m: abs(ol[m]["rel"]))
        v = _absrel(ol, worst) | {"metric": worst}
        v["resolved"] = any(ol[m]["resolved"] for m in ("tawss", "osi", "max_wss"))
    else:
        v = None
    row(
        "E0 outlet length: sac metrics",
        t.outlet_length,
        "E0 outlet length: sac metrics",
        v,
        "v2: shape A, HR mesh, 15 D vs 25 D outlet, 10 cycles, largest of TAWSS, OSI, max WSS; "
        "v1: shape B, 15 D vs 20 D, 2 cycles",
    )
    cyc = []
    for k in ("A/hr", "B/hr"):
        st = _st(runs, k)
        if st is not None:
            c = np.asarray(st["cycles"]["tawss"])
            cyc.append(float(np.max(np.abs(np.diff(c)) / np.abs(c[:-1]))))
    row(
        "E0 cycle-to-cycle sac TAWSS (pilots at the study Re)",
        t.cycle_tawss,
        "E0 cycle-to-cycle sac TAWSS (pilots at the study Re)",
        {"value": max(cyc), "resolved": None} if cyc else None,
        "v2: largest change between consecutive analysed cycles, shapes A and B on the HR "
        "mesh, 10 cycles (a property of the flow, not a convergence error)",
    )
    mass = [r.get("mass_imbalance_max") for r in runs.values() if r.get("status") == "ok"]
    mass = [x for x in mass if x is not None]
    row(
        "E0 mass balance, worst run",
        t.mass_balance,
        "E0 mass balance, worst run",
        {"value": max(mass), "resolved": None} if mass else None,
        "v2: worst V2 run",
    )
    return rows


# ---- new checks ----------------------------------------------------------------------
def new_checks(
    cfg: Config, v1: dict | None, v2: dict | None, v3: dict | None, visc: dict | None
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if v1 is not None:
        for k, r in v1["runs"].items():
            st = r.get("stats")
            w = r.get("wavelength") or {}
            out.append(
                {
                    "check": f"v2-V1 sac SPI at Re_mean 400, shape A, {k}",
                    "value": None if st is None else st["spi"]["mean"],
                    "se": None if st is None else st["spi"]["se"],
                    "threshold": v1["threshold"],
                    "status": r["status"],
                }
            )
            out.append(
                {
                    "check": f"v2-V1 fluctuation wavelength near the neck, cells, {k}",
                    "value": w.get("wavelength_cells"),
                    "numerical_if_at_most": 4.0,
                }
            )
        out.append(
            {"check": "v2-V1 verdict on the Re_mean 400 fluctuations", "value": v1["verdict"]}
        )
    if v2 is not None:
        out.append(
            {
                "check": "v2-V2 verification level (Re_mean 550)",
                "value": v2["verification_level"],
                "mesh_converged": v2["mesh_converged"],
            }
        )
        for s, d in v2["shapes"].items():
            out.append(
                {
                    "check": f"v2-V2 level choice, shape {s}",
                    "value": d["choice"]["chosen"],
                    "converged": d["choice"]["converged"],
                    "tawss_only": d["choice"]["tawss_only_choice"],
                }
            )
    if v3 is not None:
        out.append(
            {
                "check": "v2-V3 HR-unstable shapes (SPI > threshold)",
                "value": v3["n_hr_unstable"],
                "of": v3["n_shapes"],
                "beyond_2_se": v3["n_hr_unstable_resolved"],
            }
        )
    if visc is not None:
        for est, c in visc["collapse"].items():
            out.append(
                {
                    "check": f"v2 numerical viscosity collapse ({est}, post hoc)",
                    "value": c["collapses"],
                    "max_abs_rel_dev_inside": c["max_abs_rel_dev_inside"],
                    "n_inside": c["n_inside"],
                    "n": c["n"],
                }
            )
    return out


# ---- figures -------------------------------------------------------------------------
def fig_v1(cfg: Config, v1: dict, mesh_rows: list[dict], out: Path) -> None:
    """V1: sac SPI of the three reruns and of the v1 mesh levels at Re_mean 400,
    the fluctuation wavelength in cells and the Strouhal numbers."""
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    a = ax[0]
    lab, val, err, col = [], [], [], []
    for r in mesh_rows:
        if r["shape"] == list(cfg.v2.shape_a) and r["re"] == float(cfg.v2.re_v1) and r["spi"]:
            lab.append(f"v1 {r['level']}\n(2 cycles)")
            val.append(r["spi"])
            err.append(0.0)
            col.append("#bbbbbb")
    names = {"hr": "HR mesh", "hr_neck_graded": "neck-graded", "hr_lust": "HR mesh, LUST"}
    for k, r in v1["runs"].items():
        st = r.get("stats")
        if st is None:
            continue
        lab.append(f"V1 {names.get(k, k)}\n(4 cycles)")
        val.append(st["spi"]["mean"])
        err.append(2 * (st["spi"]["se"] or 0.0))
        col.append("#1f4e79")
    x = np.arange(len(val))
    a.bar(x, val, color=col)
    a.errorbar(
        x,
        val,
        yerr=[np.minimum(err, np.array(val) * 0.999), err],
        fmt="none",
        ecolor="k",
        capsize=3,
    )
    a.axhline(v1["threshold"], color="r", ls="--", lw=1, label="instability threshold")
    a.set_yscale("log")
    a.set_xticks(x, lab, fontsize=7, rotation=35, ha="right")
    a.set_ylabel("sac SPI (mean of cycles, bars 2 SE)")
    a.set_title(f"Re_mean {cfg.v2.re_v1:g}, shape A")
    a.legend(fontsize=7)
    b = ax[1]
    wl = []
    for k, r in v1["runs"].items():
        st = r.get("stats")
        w = (r.get("wavelength") or {}).get("wavelength_cells")
        if st is not None and st["spi"]["mean"] > v1["threshold"] and w is not None:
            wl.append((names.get(k, k), w))  # only runs with fluctuations above threshold
    if wl:
        b.bar(range(len(wl)), [w for _, w in wl], color="#7fa7d1")
        b.set_xticks(range(len(wl)), [n for n, _ in wl], fontsize=8)
    b.axhline(4.0, color="r", ls="--", lw=1, label="4 cells")
    b.set_ylabel("fluctuation wavelength (cells)")
    b.set_title("near the neck, t/T 0.15 to 0.40 (runs above threshold)", fontsize=9)
    b.legend(fontsize=7)
    c = ax[2]
    mk = {"hr_coarse": "v", "hr": "o", "hr_fine": "^"}
    for f in v1["frequency"]:
        if f.get("strouhal") is None:
            continue
        face = "none" if f["variant"] or f["scheme"] != "linear" else None
        c.scatter(
            f["re"],
            f["strouhal"],
            marker=mk.get(f["mesh"], "s"),
            facecolors=face,
            edgecolors="#1f4e79",
            color="#1f4e79",
        )
    for lv, m in mk.items():
        c.scatter([], [], marker=m, color="#1f4e79", label=f"{lv} mesh")
    c.set_xlabel("Re_mean")
    c.set_ylabel("St = f NR D / U_peak")
    c.set_title("unstable HR-numerics runs, shape A")
    c.legend(fontsize=7)
    fig.suptitle("v2-V1: the Re_mean 400 fluctuations (idealized 2D)", fontsize=10)
    fig.tight_layout()
    _save(fig, out)


def fig_v2(cfg: Config, v2: dict, out: Path) -> None:
    """V2: sac metrics against mesh level with 2 SE bars; the time-step and
    outlet runs of shape A next to the HR level."""
    runs = v2["runs"]
    ms = [
        ("tawss", "sac TAWSS / parent"),
        ("spi", "sac SPI"),
        ("osi", "sac OSI"),
        ("max_wss", "max sac WSS (Pa)"),
        ("fke", "FKE"),
        ("f_dominant", "dominant f (Hz)"),
    ]
    levels = ["nr", "hr", "hr_fine", "hr_finer"]
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5))
    for a, (m, lab) in zip(axs.ravel(), ms, strict=True):
        for sname, col, off in (("A", "#1f4e79", -0.08), ("B", "#c55a11", 0.08)):
            xs, ys, es = [], [], []
            for i, lv in enumerate(levels):
                st = _st(runs, f"{sname}/{lv}")
                if st is None:
                    continue
                mu, se = _ms(st, m)
                xs.append(i + off)
                ys.append(mu)
                es.append(2 * (se if np.isfinite(se) else 0.0))
            a.errorbar(xs, ys, yerr=es, fmt="o-", color=col, capsize=3, label=f"shape {sname}")
        for k, mk, lab2 in (
            ("A/hr_dt_half", "s", "A, Courant 0.25"),
            ("A/hr_outlet_long", "D", "A, 25 D outlet"),
        ):
            st = _st(runs, k)
            if st is not None:
                mu, se = _ms(st, m)
                a.errorbar(
                    1.25,
                    mu,
                    yerr=2 * (se if np.isfinite(se) else 0),
                    fmt=mk,
                    mfc="none",
                    color="#1f4e79",
                    capsize=3,
                    label=lab2,
                )
        if m == "spi":
            a.axhline(cfg.reynolds.threshold, color="r", ls="--", lw=1)
            a.set_yscale("log")
        a.set_xticks(range(len(levels)), [LEVEL_LABEL[lv] for lv in levels])
        a.set_ylabel(lab)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(
        f"v2-V2: mesh, time-step and outlet study at Re_mean {cfg.re:g}, HR numerics, "
        "10 analysed cycles, bars 2 SE (idealized 2D)",
        fontsize=10,
    )
    fig.tight_layout()
    _save(fig, out)


def fig_v3(cfg: Config, v3: dict, v1_e1: dict | None, out: Path) -> None:
    """V3: sac SPI and TAWSS per E1 shape for HR (verification level), upwind on
    the same level and NR, with 2 SE bars; v1 HR values as open markers."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    cols = {"HR": "#1f4e79", "upwind": "#7fa7d1", "NR": "#f4b183"}
    v1hr = {}
    if v1_e1 is not None:
        for r in v1_e1.get("shapes", []):
            if r.get("HR"):
                v1hr[tuple(round(v, 6) for v in r["shape"])] = r["HR"]
    for a, m, lab in ((axs[0], "spi", "sac SPI"), (axs[1], "tawss", "sac TAWSS / parent")):
        for i, row in enumerate(v3["shapes"]):
            for j, (c, col) in enumerate(cols.items()):
                st = (row["cells"].get(c) or {}).get("stats")
                if st is None:
                    continue
                mu, se = _ms(st, m)
                a.errorbar(
                    i + 0.15 * (j - 1),
                    mu,
                    yerr=2 * (se if np.isfinite(se) else 0),
                    fmt="o",
                    color=col,
                    capsize=2,
                    label=c if i == 0 else None,
                )
            v = v1hr.get(tuple(round(x, 6) for x in row["shape"]))
            if v is not None:
                a.plot(
                    i - 0.15,
                    v[m],
                    "o",
                    mfc="none",
                    color="k",
                    ms=8,
                    label="v1 HR (HR mesh, 2 cycles)" if i == 0 else None,
                )
        if m == "spi":
            a.axhline(cfg.reynolds.threshold, color="r", ls="--", lw=1)
            a.set_yscale("log")
        a.set_xticks(range(len(v3["shapes"])), [f"S{i + 1}" for i in range(len(v3["shapes"]))])
        a.set_ylabel(lab)
        a.set_xlabel("E1 shape")
    axs[0].legend(fontsize=7)
    fig.suptitle(
        f"v2-V3: E1 on the {LEVEL_LABEL.get(v3['level'], v3['level'])} level, "
        f"Re_mean {cfg.re:g}, bars 2 SE (idealized 2D)",
        fontsize=10,
    )
    fig.tight_layout()
    _save(fig, out)


def fig_viscosity(cfg: Config, visc: dict, out: Path) -> None:
    """Post hoc: sac TAWSS and SPI against nu_eff / nu for the viscosity ladder
    (HR numerics), the upwind sweep (two estimates of nu_num) and the v1 NR runs."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    rows = [r for r in visc["rows"] if r.get("status") == "ok"]
    for a, m, lab in ((axs[0], "tawss", "sac TAWSS / parent"), (axs[1], "spi", "sac SPI")):
        for sname, col in (("A", "#1f4e79"), ("B", "#c55a11")):
            lad = sorted(
                (r["nu_ratio"], r[m])
                for r in rows
                if "nu_ratio" in r and r["name"].startswith(sname)
            )
            if lad:
                a.plot(
                    *zip(*lad, strict=True),
                    "-",
                    color=col,
                    lw=1.5,
                    label=f"{sname}: HR numerics, raised nu",
                )
            up = [r for r in rows if r["name"].startswith(sname) and "/upwind/" in r["name"]]
            a.scatter(
                [r["nu_ratio_sac"] for r in up],
                [r[m] for r in up],
                marker="o",
                color=col,
                label=f"{sname}: upwind, nu_num in sac",
            )
            a.scatter(
                [r["nu_ratio_parent"] for r in up],
                [r[m] for r in up],
                marker="^",
                facecolors="none",
                edgecolors=col,
                label=f"{sname}: upwind, nu_num parent",
            )
            nr = [r for r in rows if r["name"] == f"{sname}/NR"]
            a.scatter(
                [r["nu_ratio_sac_with_dt"] for r in nr],
                [r[m] for r in nr],
                marker="*",
                s=80,
                color=col,
                label=f"{sname}: NR (v1), sac with Euler term",
            )
        a.set_xscale("log")
        if m == "spi":
            a.set_yscale("log")
            a.axhline(cfg.reynolds.threshold, color="r", ls="--", lw=1)
        a.set_xlabel("nu_eff / nu")
        a.set_ylabel(lab)
    axs[0].legend(fontsize=6)
    fig.suptitle(
        f"Post hoc: numerical viscosity of upwinding, Re_mean {cfg.re:g} (idealized 2D)",
        fontsize=10,
    )
    fig.tight_layout()
    _save(fig, out)


# ---- summary -------------------------------------------------------------------------
def _brief_stats(st: dict | None) -> dict | None:
    if st is None:
        return None
    from aiuq.experiments.v2 import STAT_METRICS

    return {m: {k: st[m][k] for k in ("mean", "se", "lag1", "n")} for m in STAT_METRICS}


def build_v2(cfg: Config, v1_summary: dict | None, mesh_rows: list[dict]) -> dict[str, Any]:
    p = paths(cfg)["processed"] / "v2"
    v1, v2, v3 = _load(p / "v1.json"), _load(p / "v2.json"), _load(p / "v3.json")
    visc = _load(p / "viscosity.json")
    led = _load(p / "ledger.json")
    out: dict[str, Any] = {
        "scope": "idealized 2D aneurysm models (not patient geometries; no clinical claims)",
        "gate_table": gate_table(cfg, v1_summary, v2),
        "new_checks": new_checks(cfg, v1, v2, v3, visc),
    }
    if led is not None:
        out["budget"] = {
            "n_runs": len(led["runs"]),
            "run_time_h": sum(led["runs"].values()) / 3600.0,
            "wall_time_h_two_parallel": sum(led["runs"].values()) / 7200.0,
            "cap_h": float(cfg.v2.budget_wall_h),
        }
    if v1 is not None:
        out["v1_artifact"] = {
            "verdict": v1["verdict"],
            "graded_removes": v1["graded_removes"],
            "lust_removes": v1["lust_removes"],
            "use_neck_grading_in_v2": v1["use_neck_grading_in_v2"],
            "mesh_quality": v1["mesh_quality"],
            "runs": {
                k: {
                    "status": r["status"],
                    "stats": _brief_stats(r.get("stats")),
                    "wavelength": r.get("wavelength"),
                }
                for k, r in v1["runs"].items()
            },
            "frequency": v1["frequency"],
        }
    if v2 is not None:
        out["v2_mesh"] = {
            "verification_level": v2["verification_level"],
            "mesh_converged": v2["mesh_converged"],
            "variant": v2["variant"],
            "runs": {
                k: {
                    "status": r["status"],
                    "error": r.get("error"),
                    "stats": _brief_stats(r.get("stats")),
                    "n_cells": (r.get("stats") or {}).get("n_cells"),
                }
                for k, r in v2["runs"].items()
            },
            "shapes": v2["shapes"],
            "dt": v2["dt"],
            "outlet": v2["outlet"],
        }
    if v3 is not None:
        out["v3_e1"] = {
            k: v3[k]
            for k in (
                "level",
                "variant",
                "mesh_converged",
                "n_shapes",
                "n_hr_unstable",
                "n_hr_unstable_resolved",
                "n_nr_unstable",
                "H1",
                "H2",
                "H3",
                "effects",
            )
        }
        out["v3_e1"]["shapes"] = [
            {
                "shape": r["shape"],
                **{
                    c: {
                        "status": v["status"],
                        "fallback_of": v.get("fallback_of"),
                        "stats": _brief_stats(v.get("stats")),
                    }
                    for c, v in r["cells"].items()
                },
            }
            for r in v3["shapes"]
        ]
    if visc is not None:
        out["viscosity_post_hoc"] = {
            "rows": [{k: v for k, v in r.items() if k != "spec"} for r in visc["rows"]],
            "collapse": visc["collapse"],
            "collapse_tol": visc["collapse_tol"],
            "nr_points": visc["nr_points"],
        }
    return out


def make_v2_report(cfg: Config, v1_summary: dict | None, mesh_rows: list[dict]) -> dict:
    pp = paths(cfg)
    figs = pp["figures"]
    p = pp["processed"] / "v2"
    v1, v2, v3 = _load(p / "v1.json"), _load(p / "v2.json"), _load(p / "v3.json")
    visc = _load(p / "viscosity.json")
    if v1 is not None:
        fig_v1(cfg, v1, mesh_rows, figs / "fig5_v1_artifact.png")
    if v2 is not None:
        fig_v2(cfg, v2, figs / "fig6_v2_mesh.png")
    if v3 is not None:
        fig_v3(cfg, v3, v1_summary.get("e1") if v1_summary else None, figs / "fig7_v3_e1.png")
    if visc is not None and any(r.get("status") == "ok" for r in visc["rows"]):
        fig_viscosity(cfg, visc, figs / "fig8_viscosity.png")
    return build_v2(cfg, v1_summary, mesh_rows)

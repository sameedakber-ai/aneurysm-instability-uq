"""Command-line entry points (``uv run aiuq <command>``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import typer

from aiuq.config import load_config
from aiuq.experiments.common import ROOT, paths, read_json, setup_logging, write_json

app = typer.Typer(add_completion=False, no_args_is_help=True)
CONFIG = typer.Option(ROOT / "configs" / "default.yaml", "--config", help="YAML configuration")


def _cfg(config: Path):
    cfg = load_config(config)
    setup_logging(paths(cfg)["results"] / "logs" / "aiuq.log")
    return cfg


@app.command()
def womersley(config: Path = CONFIG) -> None:
    """E0 stage 1-2: Womersley channel and synthetic SPI checks."""
    from aiuq.experiments import e0_verify as e0

    cfg = _cfg(config)
    out = {
        "hr": e0.womersley_check(cfg, "low_dissipation", "fine"),
        "nr": e0.womersley_check(cfg, "dissipative", "coarse"),
        "spi": e0.synthetic_spi_check(cfg),
    }
    for k in ("hr", "nr"):
        r = out[k]
        print(
            k,
            "L2",
            r["velocity_l2"],
            "amp",
            r["wss_amplitude_error"],
            "phase",
            r["wss_phase_error_deg"],
        )
    print("spi", out["spi"]["max_error"])
    write_json(
        paths(cfg)["processed"] / "e0" / "stage12.json",
        {k: {kk: vv for kk, vv in v.items() if kk not in ("profiles",)} for k, v in out.items()},
    )


@app.command()
def pilots(config: Path = CONFIG) -> None:
    """E0 stage 3: Re pilots, instability threshold and Re selection."""
    from aiuq.experiments import e0_verify as e0

    cfg = _cfg(config)
    out = e0.run_pilots(cfg)
    write_json(paths(cfg)["processed"] / "e0" / "pilots.json", out)
    print(out["threshold"], out["selection"])


@app.command()
def studies(config: Path = CONFIG) -> None:
    """E0 stage 4: mesh, time-step and outlet studies, cycle and mass checks."""
    from aiuq.experiments import e0_verify as e0

    cfg = _cfg(config)
    pil = read_json(paths(cfg)["processed"] / "e0" / "pilots.json")
    out = e0.run_studies(cfg, pil)
    write_json(paths(cfg)["processed"] / "e0" / "studies.json", out)
    for k, v in out.get("checks", {}).items():
        print(f"{k:16s} {v['value']:.4g} < {v['target']} {'PASS' if v['pass'] else 'FAIL'}")


@app.command()
def diagnostics(config: Path = CONFIG) -> None:
    """E0 diagnostics: HR numerics on three mesh levels at several Re, and the
    fallback scheme in the E1 cross cell (partly post hoc, see DECISIONS)."""
    from aiuq.experiments import e0_verify as e0

    cfg = _cfg(config)
    out = e0.run_diagnostics(cfg)
    write_json(paths(cfg)["processed"] / "e0" / "diagnostics.json", out)
    for r in out:
        print(r["spec"]["shape"], r["spec"]["re"], r["spec"]["mesh_level"], r["status"])


@app.command()
def e1(config: Path = CONFIG) -> None:
    """E1: the 2 x 2 solver-strategy design (shapes: designs.e1.n_shapes)."""
    from aiuq.experiments import e1_solver_gap as e1m
    from aiuq.experiments.common import cache
    from aiuq.runner import run_specs

    cfg = _cfg(config)
    thr = float(cfg.reynolds.threshold)
    shapes, repl = e1m.ensure_unstable(cfg, e1m.select_shapes(cfg), thr)
    recs = run_specs(cfg, e1m.specs_for(shapes, cfg.re), cache(cfg), paths(cfg)["runs"])
    out = e1m.summarize(cfg, recs, thr)
    out["replacements"] = repl
    write_json(paths(cfg)["processed"] / "e1" / "summary.json", out)
    print("H1", out["H1"], "H2", out["H2"]["supported"], "H3", out["H3"])


@app.command()
def e2(config: Path = CONFIG) -> None:
    """E2: HR runs on the training and holdout designs; surrogates, Sobol, MI."""
    from aiuq.experiments import e2_geometry as e2m
    from aiuq.experiments.common import cache
    from aiuq.runner import run_specs

    cfg = _cfg(config)
    d = e2m.design(cfg)
    p = paths(cfg)
    tr = run_specs(cfg, e2m.specs(cfg, d["train"]), cache(cfg), p["runs"])
    ho = run_specs(cfg, e2m.specs(cfg, d["holdout"]), cache(cfg), p["runs"])
    out = e2m.analyse(cfg, tr, ho, float(cfg.reynolds.threshold))
    out["design"] = d
    out["status"] = {"train": [r["status"] for r in tr], "holdout": [r["status"] for r in ho]}
    write_json(p["processed"] / "e2" / "summary.json", out)
    print({m: round(v["holdout_r2"], 3) for m, v in out["metrics"].items()}, out["gates"])


@app.command()
def e3(config: Path = CONFIG) -> None:
    """E3: NR on 6 base shapes, perturbation spread from the E2 surrogates, fresh HR check."""
    from aiuq.experiments import e2_geometry as e2m
    from aiuq.experiments import e3_budget as e3m
    from aiuq.experiments.common import cache
    from aiuq.runner import run_specs

    cfg = _cfg(config)
    p = paths(cfg)
    thr = float(cfg.reynolds.threshold)
    d = read_json(p["processed"] / "e2" / "summary.json")["design"]
    tr = run_specs(cfg, e2m.specs(cfg, np.asarray(d["train"])), cache(cfg), p["runs"])
    gps = e2m.fit_all(cfg, tr)
    pick = e3m.choose_bases(cfg, tr, thr)
    base_recs = [tr[i] for i in pick["indices"]]
    bases = np.array([r["spec"]["shape"] for r in base_recs], dtype=float)
    nr = run_specs(cfg, e3m.nr_specs(cfg, bases), cache(cfg), p["runs"])
    fresh_x = e3m.fresh_shapes(cfg, bases)
    fresh = run_specs(cfg, e2m.specs(cfg, fresh_x), cache(cfg), p["runs"])
    out = e3m.budget(cfg, gps, base_recs, nr, e3m.perturbations(cfg, bases))
    out["bases_rule"] = pick
    out["fresh_check"] = e3m.fresh_check(cfg, gps["tawss"], fresh)
    write_json(p["processed"] / "e3" / "summary.json", out)
    print(out["summary"], "fresh inside 95%:", out["fresh_check"]["n_inside_95"])


@app.command("v2-v1")
def v2_v1(config: Path = CONFIG) -> None:
    """v2 V1: the moderate-Re fluctuations on shape A (mesh quality, wavelength,
    frequency, neck-graded mesh and LUST reruns)."""
    from aiuq.experiments import v2

    cfg = _cfg(config)
    out = v2.run_v1(cfg)
    write_json(paths(cfg)["processed"] / "v2" / "v1.json", out)
    print("V1 verdict:", out["verdict"], "grading in V2:", out["use_neck_grading_in_v2"])


@app.command("v2-mesh")
def v2_mesh(config: Path = CONFIG) -> None:
    """v2 V2: mesh, time-step and outlet study at Re_mean 550 with batch-means
    standard errors, plus the upwind sweep and viscosity reference runs."""
    from aiuq.experiments import v2

    cfg = _cfg(config)
    out = v2.run_v2(cfg)
    write_json(paths(cfg)["processed"] / "v2" / "v2.json", out)
    write_json(paths(cfg)["processed"] / "v2" / "viscosity.json", v2.sweep_analysis(cfg))
    print("verification level:", out["verification_level"], "converged:", out["mesh_converged"])


@app.command("v2-e1")
def v2_e1(config: Path = CONFIG, n_shapes: int = 0) -> None:
    """v2 V3: E1 restated on the verification level (n_shapes 0 = all six)."""
    from aiuq.experiments import v2

    cfg = _cfg(config)
    out = v2.run_v3(cfg, n_shapes or None)
    write_json(paths(cfg)["processed"] / "v2" / "v3.json", out)
    write_json(paths(cfg)["processed"] / "v2" / "viscosity.json", v2.sweep_analysis(cfg))
    print("H1", out["H1"], "H2", out["H2"]["supported"], "H3", out["H3"])


@app.command()
def report(config: Path = CONFIG) -> None:
    """Figures and results/summary.json from the processed data (no CFD)."""
    from aiuq.report import make_report

    cfg = _cfg(config)
    s = make_report(cfg)
    for k, v in s["gates"].items():
        print(f"{'PASS' if v['pass'] else 'FAIL'}  {k}: {v['value']}")


if __name__ == "__main__":
    app()

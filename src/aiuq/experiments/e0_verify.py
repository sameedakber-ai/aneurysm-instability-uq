"""E0: verification. No campaign run counts until these checks pass.

Stages (each cached, so they can be run separately):
1. Planar Womersley channel driven by the analytical pressure gradient
   (cyclic, HR numerics and wall resolution): velocity L2 error over the last
   cycle, WSS fundamental amplitude and phase.
2. SPI code on synthetic signals with known spectra, through the same
   resampling as the CFD probes.
3. Re pilots: 4 pilot shapes x 3 candidate Re_mean, HR strategy. Sets the
   instability threshold and selects Re_mean (pre-registered rules below).
4. At the selected Re: HR mesh study (3 meshes) and time-step study on one
   unstable pilot, cycle-to-cycle convergence on stable pilots, mass balance
   and the outlet-length check.
"""

from __future__ import annotations

import logging
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from aiuq.analysis import cycles, spectral
from aiuq.analysis import womersley as wom
from aiuq.cache import hash_payload
from aiuq.cfd import parse
from aiuq.cfd.case import SimulationError, bash, render_case, template_files
from aiuq.cfd.strategies import RunSpec, strategy_settings
from aiuq.config import Config
from aiuq.experiments.common import ROOT, cache, paths, read_json, write_json
from aiuq.geometry.mesh import cross_distribution, mesh_settings
from aiuq.runner import run_specs

log = logging.getLogger(__name__)
CHANNEL_TEMPLATE = ROOT / "cases" / "womersley"
SPI_FLOOR = 1e-3  # pre-registered: an SPI below this is never flagged unstable
WOMERSLEY_RE = 400.0  # Re_mean of the channel check (the problem is linear in Q)


# ---- 1. Womersley channel ---------------------------------------------------------
def channel_context(cfg: Config, numerics: str, resolution: str) -> dict[str, Any]:
    v = cfg.verification.womersley
    D = cfg.geometry.D
    level = cfg.strategies.resolution[resolution].mesh
    ms = mesh_settings(cfg, level)
    cd = cross_distribution(ms, D)
    # the CFD mesh splits every generator cell in two across the vessel: 2 n cells
    # per section with per-cell growth sqrt(ratio)
    sections = [
        (cd["t_bl"], 2 * cd["n_bl"], math.sqrt(cd["r_bl"]) ** (2 * cd["n_bl"] - 1)),
        (0.5 * D - cd["t_bl"], 2 * cd["n_core"], math.sqrt(cd["q_core"]) ** (2 * cd["n_core"] - 1)),
    ]
    grading = [(f / D, n, e) for f, n, e in sections] + [
        (f / D, n, 1.0 / e) for f, n, e in reversed(sections)
    ]
    n_y = sum(n for _, n, _ in grading)
    T = float(cfg.waveform.period)
    spec = RunSpec((1.0, 1.0, 1.0, 0.0), WOMERSLEY_RE, numerics, resolution)
    st = strategy_settings(cfg, spec)
    steps = int(cfg.strategies.resolution[resolution].steps_per_cycle)
    omega = 2 * math.pi / T
    q = wom.flow_harmonics(cfg.u_mean(WOMERSLEY_RE) * D, cfg.waveform.a, cfg.waveform.b)
    G = wom.pressure_gradient_harmonics(q, 0.5 * D, omega, cfg.nu)
    tt = np.linspace(0.0, T, 2001)
    gt = wom.synthesize(G, tt, omega)
    pc = cfg.strategies.piso
    return {
        "h": 0.5 * D,
        "length": v.length_D * D,
        "depth": cfg.geometry.depth,
        "n_x": int(v.n_cells_x),
        "n_y": n_y,
        "grading_y": grading,
        "end_time": v.cycles * T,
        "delta_t": T / steps,
        "write_interval": T / v.n_profile_samples,
        "force_table": list(zip(tt.tolist(), gt.tolist(), strict=True)),
        "ddt": st["ddt"],
        "div_U": st["div_U"],
        "p_tolerance": pc.p_tolerance,
        "p_rel_tol": pc.p_rel_tol,
        "p_final_rel_tol": pc.p_final_rel_tol,
        "U_tolerance": pc.U_tolerance,
        "n_correctors": pc.n_correctors,
        "n_non_orth": pc.n_non_orth,
        "nu": cfg.nu,
    }


def womersley_check(cfg: Config, numerics: str, resolution: str) -> dict[str, Any]:
    """Run (or load) the channel case and compare with the analytical solution."""
    ctx = channel_context(cfg, numerics, resolution)
    key = hash_payload(
        {"ctx": ctx, "templates": [p.read_text() for p in template_files(CHANNEL_TEMPLATE)]}
    )
    out_path = paths(cfg)["processed"] / "e0" / f"womersley_{key}.json"
    if out_path.exists():
        return read_json(out_path)
    run_dir = paths(cfg)["runs"] / f"womersley_{key}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    render_case(CHANNEL_TEMPLATE, run_dir, ctx)
    proc = bash(
        "blockMesh > log.blockMesh 2>&1 && foamPostProcess -func writeCellCentres -time 0 "
        "> log.C 2>&1 && foamRun > log.foamRun 2>&1",
        cfg,
        run_dir,
        cfg.compute.timeout_s,
    )
    if proc.returncode != 0:
        raise SimulationError("Womersley channel failed", run_dir / "log.foamRun")
    res = analyse_channel(cfg, run_dir, ctx)
    res.update({"numerics": numerics, "resolution": resolution, "key": key})
    write_json(out_path, res)
    return res


def analyse_channel(cfg: Config, run_dir: Path, ctx: dict[str, Any]) -> dict[str, Any]:
    v = cfg.verification.womersley
    T = float(cfg.waveform.period)
    omega = 2 * math.pi / T
    D, h = cfg.geometry.D, 0.5 * cfg.geometry.D
    q = wom.flow_harmonics(cfg.u_mean(WOMERSLEY_RE) * D, cfg.waveform.a, cfg.waveform.b)
    C = parse.parse_internal_field((run_dir / "0" / "C").read_text())
    y = C[:, 1]
    t_last0 = (v.cycles - 1) * T
    times = sorted(
        float(p.name)
        for p in run_dir.iterdir()
        if p.is_dir() and _is_float(p.name) and float(p.name) > t_last0 + 1e-9
    )
    num, den = 0.0, 0.0
    prof = []
    order = np.argsort(y)
    for t in times:
        U = parse.parse_internal_field((run_dir / _tname(run_dir, t) / "U").read_text())[:, 0]
        ue = wom.profile(y, [t], q, h, omega, cfg.nu)[0]
        num += float(np.sum((U - ue) ** 2))
        den += float(np.sum(ue**2))
        sel = order[np.isclose(C[order, 0], C[order[0], 0])]
        prof.append(
            {"t": t, "y": y[sel].tolist(), "u": U[sel].tolist(), "u_exact": ue[sel].tolist()}
        )
    l2 = math.sqrt(num / den)

    dat = run_dir / "postProcessing" / "bottomWss" / "0" / "surfaceFieldValue.dat"
    ts, vals = parse.parse_series(dat.read_text())
    tau = cfg.fluid.rho * vals[:, 0]
    sel = ts > t_last0 + 1e-9
    tau_c, t_c = tau[sel], ts[sel]
    if np.mean(tau_c) < 0:
        tau_c = -tau_c
    n = len(tau_c)
    X = np.fft.rfft(tau_c) / n
    # harmonic n of Re(sum tau_n exp(i n w t)) at samples t_c = t_last0 + (k + 1) dt
    shift = np.exp(-1j * omega * np.arange(len(X)) * (t_c[0] - t_last0))
    tau_cfd = np.concatenate([[X[0].real], 2 * X[1:4] * shift[1:4]])
    tau_ex = wom.wall_shear_harmonics(q, h, omega, cfg.nu, cfg.fluid.mu)[:4]
    amp_err = [
        float(abs(abs(a) - abs(b)) / abs(b)) for a, b in zip(tau_cfd[1:], tau_ex[1:], strict=True)
    ]
    ph_err = [
        float(abs(np.degrees(np.angle(a / b))))
        for a, b in zip(tau_cfd[1:], tau_ex[1:], strict=True)
    ]
    tt = np.linspace(0, T, 200, endpoint=False)
    return {
        "velocity_l2": l2,
        "wss_mean_error": float(abs(tau_cfd[0] - tau_ex[0].real) / tau_ex[0].real),
        "wss_amplitude_error": amp_err,
        "wss_phase_error_deg": ph_err,
        "profiles": prof,
        "wss_t": (t_c - t_last0).tolist()[:: max(1, n // 400)],
        "wss_cfd": tau_c.tolist()[:: max(1, n // 400)],
        "wss_exact_t": tt.tolist(),
        "wss_exact": wom.synthesize(
            wom.wall_shear_harmonics(q, h, omega, cfg.nu, cfg.fluid.mu), tt, omega
        ).tolist(),
        "n_cells_y": ctx["n_y"],
    }


def _is_float(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


def _tname(run_dir: Path, t: float) -> str:
    for p in run_dir.iterdir():
        if p.is_dir() and _is_float(p.name) and abs(float(p.name) - t) < 1e-9:
            return p.name
    raise FileNotFoundError(t)


# ---- 2. synthetic SPI ---------------------------------------------------------------
def synthetic_spi_check(cfg: Config) -> dict[str, Any]:
    """SPI of synthetic signals with known spectra, sampled on an irregular
    adaptive-like time grid and passed through the CFD resampling."""
    v = cfg.verification.synthetic_spi
    fs = float(cfg.probes.sample_rate)
    fc = float(cfg.metrics.spi_cutoff_hz)
    rng = np.random.default_rng(cfg.seed)
    dur = float(v.duration_s)
    # irregular native grid with steps between 3e-5 and 1e-4 s
    steps = rng.uniform(3e-5, 1e-4, int(dur / 3e-5) + 10)
    t = np.concatenate([[0.0], np.cumsum(steps)])
    t = t[t <= dur + 1e-3]
    a, b = np.asarray(cfg.waveform.a), np.asarray(cfg.waveform.b)

    def wave(tt: np.ndarray) -> np.ndarray:
        n = np.arange(1, len(a) + 1)
        w = 2 * np.pi * np.outer(tt, n) / float(cfg.waveform.period)
        return 0.5 * (1.0 + np.cos(w) @ a + np.sin(w) @ b)

    low_power = 0.5 * 0.25 * float(np.sum(a**2 + b**2))  # sum over harmonics of A^2 / 2
    cases = {}
    cases["waveform_only"] = (wave(t), 0.0)
    amp = 0.05
    cases["plus_60Hz"] = (
        wave(t) + amp * np.sin(2 * np.pi * 60 * t),
        (amp**2 / 2) / (low_power + amp**2 / 2),
    )
    freqs = np.arange(26, 200, 7.0)
    amps = 0.02 * rng.uniform(0.5, 1.5, len(freqs))
    phases = rng.uniform(0, 2 * np.pi, len(freqs))
    hf = (amps[None] * np.sin(2 * np.pi * np.outer(t, freqs) + phases[None])).sum(axis=1)
    hp = float(np.sum(amps**2 / 2))
    cases["broadband_26_200Hz"] = (wave(t) + hf, hp / (low_power + hp))
    out = {}
    for name, (x, exact) in cases.items():
        xr = cycles.resample_uniform(t, x, 0.0, dur, fs)
        val = float(spectral.spi(xr, fs, fc))
        err = abs(val - exact) / exact if exact > 0 else abs(val)
        out[name] = {"spi": val, "exact": exact, "error": err}
    out["max_error"] = max(v["error"] for v in out.values() if isinstance(v, dict))
    return out


# ---- 3. pilots ----------------------------------------------------------------------
def pilot_specs(cfg: Config) -> list[RunSpec]:
    return [
        RunSpec(tuple(float(v) for v in p), float(re))
        for re in cfg.reynolds.candidates
        for p in cfg.verification.pilots
    ]


def instability_threshold(spis: list[float]) -> float:
    """Pre-registered rule: geometric midpoint of the largest gap in log10 SPI over
    all pilot runs, and not below SPI_FLOOR."""
    v = np.sort(np.log10(np.maximum(np.asarray(spis, float), 1e-300)))
    if len(v) < 2:
        return SPI_FLOOR
    k = int(np.argmax(np.diff(v)))
    thr = 10 ** (0.5 * (v[k] + v[k + 1]))
    return float(max(thr, SPI_FLOOR))


def select_re_from_counts(counts: dict[float, int], n_pilots: int = 4) -> dict[str, Any]:
    """Pre-registered rule on unstable-pilot counts per candidate Re_mean.

    The lowest candidate with 1 to n_pilots - 1 pilots unstable. If none qualifies,
    the lowest candidate with at least one unstable pilot (closest to the condition
    while keeping unstable shapes in the study); if no pilot is unstable anywhere,
    the highest candidate.
    """
    ok = [re for re, c in counts.items() if 1 <= c <= n_pilots - 1]
    if ok:
        return {"re": float(min(ok)), "rule": f"lowest Re with 1 to {n_pilots - 1} pilots unstable"}
    some = [re for re, c in counts.items() if c >= 1]
    if some:
        return {
            "re": float(min(some)),
            "rule": "no candidate qualified; lowest Re with an unstable pilot",
        }
    return {"re": float(max(counts)), "rule": "no pilot unstable; highest candidate"}


def select_re(cfg: Config, recs: list[dict[str, Any]], thr: float) -> dict[str, Any]:
    """Unstable-pilot counts per candidate Re_mean and the selection rule."""
    counts = {}
    for re in cfg.reynolds.candidates:
        rs = [r for r in recs if math.isclose(r["spec"]["re"], re)]
        counts[float(re)] = sum(1 for r in rs if r["status"] == "ok" and r["metrics"]["spi"] > thr)
    n_pilots = len(cfg.verification.pilots)
    return {**select_re_from_counts(counts, n_pilots), "unstable_counts": counts}


def run_pilots(cfg: Config) -> dict[str, Any]:
    p = paths(cfg)
    recs = run_specs(cfg, pilot_specs(cfg), cache(cfg), p["runs"])
    spis = [r["metrics"]["spi"] for r in recs if r["status"] == "ok"]
    thr = instability_threshold(spis)
    sel = select_re(cfg, recs, thr)
    override = cfg.reynolds.get("override")
    if override is not None:  # post hoc, after the E0 mesh study (DECISIONS)
        sel = {
            **sel,
            "rule_selection": sel["re"],
            "re": float(override),
            "rule": "post-hoc override after the E0 mesh study (docs/DECISIONS.md)",
        }
    return {"records": [_brief(r) for r in recs], "threshold": thr, "selection": sel}


def _brief(r: dict[str, Any]) -> dict[str, Any]:
    out = {
        k: r.get(k)
        for k in ("key", "spec", "cell", "status", "wall_time_s", "max_courant", "n_steps")
    }
    out["mesh_cells"] = (r.get("mesh") or {}).get("n_cells")
    if r["status"] == "ok":
        m = r["metrics"]
        out["metrics"] = {
            k: m[k] for k in ("tawss", "osi", "lsa", "max_wss", "spi", "fke", "f_dominant")
        }
        out["mass_imbalance_max"] = r["mass_imbalance_max"]
        out["sac_cycle_tawss_pa"] = r["sac_cycle_tawss_pa"]
    if "fallback_of" in r:
        out["fallback_of"] = r["fallback_of"]
    return out


# ---- diagnostics (partly post hoc; docs/DECISIONS.md) ---------------------------------
# HR numerics on the three mesh levels for the study shapes, and the fallback
# low-dissipation scheme in the E1 cross cell (low dissipation, coarse).
MESH_DIAG = (
    ((1.6, 2.0, 1.0, 45.0), (325.0, 400.0, 550.0)),
    ((1.0, 1.4, 0.8, 15.0), (550.0,)),
)
LEVELS = ("hr_coarse", "hr", "hr_fine")


def diagnostic_specs(cfg: Config) -> list[RunSpec]:
    specs = [
        RunSpec(shape, re, mesh_level=None if lv == "hr" else lv)
        for shape, res in MESH_DIAG
        for re in res
        for lv in LEVELS
    ]
    specs.append(
        RunSpec(
            (1.0, 1.4, 0.8, 15.0),
            cfg.re,
            numerics="low_dissipation",
            resolution="coarse",
            use_fallback=True,
        )
    )
    return specs


def run_diagnostics(cfg: Config) -> list[dict[str, Any]]:
    recs = run_specs(cfg, diagnostic_specs(cfg), cache(cfg), paths(cfg)["runs"], fallback=False)
    return [_brief(r) for r in recs]


# ---- 4. convergence studies at the selected Re ---------------------------------------
def study_specs(cfg: Config, base: RunSpec) -> dict[str, RunSpec]:
    v = cfg.verification
    return {
        "mesh_coarse": base.with_(mesh_level="hr_coarse"),
        "mesh_medium": base,
        "mesh_fine": base.with_(mesh_level="hr_fine"),
        "dt_half": base.with_(dt_factor=float(v.dt_study_factor)),
        "outlet_long": base.with_(outlet_length_D=float(v.outlet_length_alt_D)),
    }


def rel(a: float, b: float) -> float:
    return float(abs(a - b) / abs(b)) if b else float("inf")


def study_base(cfg: Config, pilots: dict[str, Any]) -> RunSpec:
    """Pre-registered: the pilot with the highest SPI at the selected Re (an
    unstable pilot whenever one exists)."""
    re = float(pilots["selection"]["re"])
    rs = [
        r
        for r in pilots["records"]
        if r["status"] == "ok" and math.isclose(r["spec"]["re"], re) and "fallback_of" not in r
    ]
    best = max(rs, key=lambda r: r["metrics"]["spi"])
    return RunSpec(tuple(best["spec"]["shape"]), re)


def run_studies(cfg: Config, pilots: dict[str, Any]) -> dict[str, Any]:
    """Mesh, time-step and outlet-length studies, cycle convergence and mass balance."""
    t = cfg.targets.e0
    p = paths(cfg)
    base = study_base(cfg, pilots)
    sp = study_specs(cfg, base)
    recs = dict(zip(sp, run_specs(cfg, list(sp.values()), cache(cfg), p["runs"]), strict=True))
    out: dict[str, Any] = {"base": base.key_dict(), "runs": {k: _brief(r) for k, r in recs.items()}}
    ok = all(r["status"] == "ok" for r in recs.values())
    if not ok:
        out["error"] = "a study run failed"
        return out
    m = {k: r["metrics"] for k, r in recs.items()}
    med, fine, crs = m["mesh_medium"], m["mesh_fine"], m["mesh_coarse"]
    chk = {
        "mesh_tawss": (rel(med["tawss"], fine["tawss"]), t.mesh_tawss),
        "mesh_spi": (rel(med["spi"], fine["spi"]), t.mesh_spi),
        "mesh_frequency": (rel(med["f_dominant"], fine["f_dominant"]), t.mesh_frequency),
        "dt_tawss": (rel(med["tawss"], m["dt_half"]["tawss"]), t.dt_tawss),
        "dt_spi": (rel(med["spi"], m["dt_half"]["spi"]), t.dt_spi),
        "outlet_length": (
            max(rel(med[k], m["outlet_long"][k]) for k in ("tawss", "osi", "max_wss")),
            t.outlet_length,
        ),
    }
    out["coarse_to_medium"] = {k: rel(crs[k], med[k]) for k in ("tawss", "spi", "f_dominant")}
    # cycle-to-cycle: last two spin-up cycles on stable pilots at the selected Re
    thr = float(pilots["threshold"])
    re = float(pilots["selection"]["re"])
    n_spin = int(cfg.protocol.spinup_cycles)
    # gate: last spin-up cycle against the first analysed cycle; the brief's
    # literal pair (the two spin-up cycles) is reported too: the first cycle
    # holds the start-up ramp (see DECISIONS)
    # if no pilot is stable at the selected Re, all pilots there are used (DECISIONS)
    at_re = [
        r for r in pilots["records"] if r["status"] == "ok" and math.isclose(r["spec"]["re"], re)
    ]
    stable = [r for r in at_re if r["metrics"]["spi"] <= thr]
    out["cycle_tawss_runs"] = "stable pilots" if stable else "all pilots (none stable)"
    cyc, cyc_lit = [], []
    for r in stable or at_re:
        c = r["sac_cycle_tawss_pa"]
        cyc.append(rel(c[n_spin], c[n_spin - 1]))
        cyc_lit.append(rel(c[n_spin - 1], c[n_spin - 2]))
    chk["cycle_tawss"] = (max(cyc) if cyc else float("nan"), t.cycle_tawss)
    out["cycle_tawss_spinup_pair"] = max(cyc_lit) if cyc_lit else None
    mass = [r["mass_imbalance_max"] for r in pilots["records"] if r["status"] == "ok"]
    mass += [r["mass_imbalance_max"] for r in out["runs"].values()]
    chk["mass_balance"] = (max(mass), t.mass_balance)
    out["checks"] = {
        k: {"value": v, "target": tgt, "pass": bool(v < tgt)} for k, (v, tgt) in chk.items()
    }
    return out

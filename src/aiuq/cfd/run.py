"""Run protocol for one case: prepare, advance one cycle per solver call, process.

Each solver call advances one cardiac cycle, so ``fieldAverage`` (restarted on
every call) writes the per-cycle time means of the WSS vector and magnitude at
the end of each cycle. After the last cycle the probe and wall series are
processed onto uniform grids and stored with the per-cycle wall means in the
content-addressed cache. Metrics are always recomputed from the stored series
(``metrics_from_series``), so metric definitions can change without new CFD.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from aiuq.analysis import cycles, metrics
from aiuq.cache import ResultCache, hash_payload
from aiuq.cfd import parse
from aiuq.cfd.case import SimulationError, bash, case_context, prepare_case, template_hash
from aiuq.cfd.strategies import RunSpec, strategy_settings
from aiuq.config import Config

log = logging.getLogger(__name__)

BACKEND_VERSION = 2  # bump when the run protocol or the stored series change
ROOT = Path(__file__).resolve().parents[3]
DYNCODE = ROOT / "cases" / "_build" / "dynamicCode"
DIVERGED_SPEED = 50.0  # probe speed above this multiple of U_mean counts as divergence


def cache_key(cfg: Config, spec: RunSpec) -> str:
    ctx = case_context(cfg, spec)
    level = ctx["mesh_level"]
    payload = {
        "backend_version": BACKEND_VERSION,
        "openfoam": cfg.openfoam.expected_version,
        "spec": spec.key_dict(),
        "settings": strategy_settings(cfg, spec),
        "context": ctx,
        "mesh": {
            "level": cfg.mesh.levels[level].to_dict(),
            "options": {k: v for k, v in cfg.mesh.to_dict().items() if k != "levels"},
        },
        "geometry": cfg.geometry.to_dict(),
        "fluid": cfg.fluid.to_dict(),
        "protocol": cfg.protocol.to_dict(),
        "probes": cfg.probes.to_dict(),
        "templates": template_hash(),
    }
    return hash_payload(payload)


def _time_dirs(case: Path) -> dict[float, Path]:
    out = {}
    for p in case.iterdir():
        if p.is_dir():
            try:
                out[float(p.name)] = p
            except ValueError:
                continue
    return out


def _set_end_time(run_dir: Path, end: float) -> None:
    import re

    p = run_dir / "system" / "controlDict"
    p.write_text(
        re.sub(r"^endTime\s+[^;]+;", f"endTime         {end!r};", p.read_text(), flags=re.M)
    )


def _read_merged(pp: Path, fo: str, name: str, parser: Any) -> tuple[np.ndarray, np.ndarray]:
    dirs = sorted((d for d in (pp / fo).iterdir() if d.is_dir()), key=lambda d: float(d.name))
    segs = [parser((d / name).read_text()) for d in dirs if (d / name).exists()]
    if not segs:
        raise FileNotFoundError(f"no {name} under {pp / fo}")
    return parse.merge_segments(segs)


def run_case(cfg: Config, spec: RunSpec, cache: ResultCache, runs_dir: Path) -> dict[str, Any]:
    """Return the cached record for ``spec`` or run it. Never raises for a solver
    failure: the record then has status "diverged" or "failed"."""
    key = cache_key(cfg, spec)
    hit = cache.get(key)
    if hit is not None:
        return hit
    run_dir = runs_dir / key
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    t_start = time.perf_counter()
    record: dict[str, Any] = {"key": key, "spec": spec.key_dict(), "cell": spec.cell}
    record["settings"] = strategy_settings(cfg, spec)
    try:
        record["mesh"] = prepare_case(cfg, spec, run_dir, DYNCODE if DYNCODE.exists() else None)
        series, diag = _advance_and_process(cfg, spec, run_dir, record)
        record.update(diag)
        record["status"] = "ok"
        cache_series = series
    except SimulationError as exc:
        log.warning("run %s failed: %s", key, exc)
        record["status"] = "diverged" if "diverged" in str(exc) or "exit" in str(exc) else "failed"
        record["error"] = str(exc)
        cache_series = None
    record["wall_time_s"] = time.perf_counter() - t_start
    if record["status"] == "ok":
        record["metrics"] = metrics_from_series(cfg, cache_series)
    cache.put(key, record, cache_series)
    _cleanup(run_dir)
    return record


def _advance_and_process(
    cfg: Config, spec: RunSpec, run_dir: Path, record: dict[str, Any]
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    T = float(cfg.waveform.period)
    n_spin, n_an = int(cfg.protocol.spinup_cycles), int(cfg.protocol.analysed_cycles)
    n_tot = n_spin + n_an
    rho = cfg.fluid.rho
    sac_mag, sac_vec, ref_mag = [], [], []
    cyc_stats = []
    for n in range(1, n_tot + 1):
        _set_end_time(run_dir, n * T)
        try:
            proc = bash(f"foamRun > log.cycle{n} 2>&1", cfg, run_dir, cfg.compute.timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise SimulationError("timeout", run_dir / f"log.cycle{n}") from exc
        text = (run_dir / f"log.cycle{n}").read_text()
        st = parse.log_stats(text)
        cyc_stats.append(st)
        if proc.returncode != 0:
            raise SimulationError(
                f"diverged: exit {proc.returncode} in cycle {n}", run_dir / f"log.cycle{n}"
            )
        if n == 1 and not DYNCODE.exists() and (run_dir / "dynamicCode").exists():
            tmp = DYNCODE.with_name(f"dynamicCode.{record['key']}")
            shutil.copytree(run_dir / "dynamicCode", tmp)
            try:
                tmp.rename(DYNCODE)
            except OSError:
                shutil.rmtree(tmp, ignore_errors=True)
        dirs = _time_dirs(run_dir)
        latest = max(dirs)
        if abs(latest - n * T) > 1e-6 * T:
            raise SimulationError(f"last write at {latest} s, expected {n * T}", run_dir)
        d = dirs[latest]
        wv = parse.parse_patch_field((d / "wallShearStressMean").read_text(), "sac")
        wm = parse.parse_patch_field((d / "magWssMean").read_text(), "sac")
        rm = parse.parse_patch_field((d / "magWssMean").read_text(), "parent_ref")
        sac_vec.append(rho * wv[:, :2])
        sac_mag.append(rho * wm)
        ref_mag.append(rho * rm)
        for t, p in dirs.items():
            if 0.0 < t < latest - 1e-9 * T:
                shutil.rmtree(p)

    pm = run_dir / "constant" / "polyMesh"
    bnd = parse.parse_boundary((pm / "boundary").read_text())
    pts = parse.parse_points((pm / "points").read_text())
    faces_text = (pm / "faces").read_text()
    geo = {}
    for patch in ("sac", "parent_ref"):
        b = bnd[patch]
        faces = parse.parse_faces(faces_text, b["startFace"], b["nFaces"])
        geo[patch] = parse.patch_geometry(pts, faces, cfg.geometry.depth)

    pp = run_dir / "postProcessing"
    fs = float(cfg.probes.sample_rate)
    t0, t1 = n_spin * T, n_tot * T
    tp, U = _read_merged(pp, "probes", "U", parse.parse_probes)
    if not np.isfinite(U).all() or np.abs(U).max() > DIVERGED_SPEED * cfg.u_mean(spec.re):
        raise SimulationError("diverged: non-finite or runaway probe velocity", run_dir)
    u_uni = cycles.resample_uniform(tp, U[:, :, :2], t0, t1, fs).astype(np.float32)

    ts, sw = _read_merged(pp, "sacWss", "surfaceFieldValue.dat", parse.parse_series)
    tr, rw = _read_merged(pp, "refWss", "surfaceFieldValue.dat", parse.parse_series)
    ti, qi = _read_merged(pp, "inletFlux", "surfaceFieldValue.dat", parse.parse_series)
    to, qo = _read_merged(pp, "outletFlux", "surfaceFieldValue.dat", parse.parse_series)
    sac_t = cycles.resample_uniform(ts, rho * sw[:, 0], 0.0, t1, fs).astype(np.float32)
    ref_t = cycles.resample_uniform(tr, rho * rw[:, 0], 0.0, t1, fs).astype(np.float32)
    qo_i = np.interp(ti, to, qo[:, 0])
    an = ti > t0
    q_mean = float(np.mean(np.abs(qi[an, 0])))
    imbalance = float(np.max(np.abs(qi[an, 0] + qo_i[an])) / q_mean)
    cyc_imb = float(
        abs(np.trapezoid(qi[an, 0] + qo_i[an], ti[an])) / np.trapezoid(np.abs(qi[an, 0]), ti[an])
    )
    sac_cycle_tawss = cycles.cycle_means(ts, rho * sw[:, 0], T, n_tot)

    series = {
        "u_probes": u_uni,
        "sac_wss_t": sac_t,
        "ref_wss_t": ref_t,
        "sac_mag": np.asarray(sac_mag, dtype=np.float64),
        "sac_vec": np.asarray(sac_vec, dtype=np.float64),
        "ref_mag": np.asarray(ref_mag, dtype=np.float64),
        "sac_xy": geo["sac"][0],
        "sac_len": geo["sac"][1],
        "ref_len": geo["parent_ref"][1],
        "meta": np.array([fs, T, n_spin, n_an, cfg.u_mean(spec.re)], dtype=np.float64),
    }
    diag = {
        "cycles": cyc_stats,
        "max_courant": max(s["max_courant"] for s in cyc_stats),
        "n_steps": int(sum(s["n_steps"] for s in cyc_stats)),
        "mass_imbalance_max": imbalance,
        "mass_imbalance_cycle": cyc_imb,
        "sac_cycle_tawss_pa": sac_cycle_tawss.tolist(),
        "n_sac_faces": len(geo["sac"][1]),
    }
    return series, diag


def metrics_from_series(cfg: Config, s: dict[str, np.ndarray]) -> dict[str, Any]:
    """All sac metrics of a run from its stored series."""
    fs, T, n_spin, n_an, u_mean = (float(v) for v in s["meta"])
    n_spin, n_an = int(n_spin), int(n_an)
    a = slice(n_spin, n_spin + n_an)
    out = metrics.wall_metrics(
        s["sac_mag"][a],
        s["sac_vec"][a],
        s["sac_len"],
        s["ref_mag"][a],
        s["ref_len"],
        cfg.metrics.lsa_threshold,
    )
    out.update(
        metrics.flow_metrics(
            s["u_probes"].astype(np.float64),
            fs,
            round(fs * T),
            cfg.metrics.spi_cutoff_hz,
            u_mean,
        )
    )
    return out


def _cleanup(run_dir: Path) -> None:
    """Delete bulky raw output; keep logs and the summary."""
    for p in run_dir.iterdir():
        if p.name.startswith("log."):
            continue
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink()


def write_summary(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True))

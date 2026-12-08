"""OpenFOAM case preparation: geometry, template values, rendering, patch types.

Template values come from pure functions of (configuration, run spec); the
side effects (rendering, meshing, ``gmshToFoam``) are in ``prepare_case``.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
from pathlib import Path
from typing import Any

import jinja2
import numpy as np

from aiuq.cache import hash_files
from aiuq.cfd.strategies import RunSpec, strategy_settings
from aiuq.config import Config
from aiuq.geometry.shapes import Geometry, ShapeParams, build_geometry

TEMPLATE = Path(__file__).resolve().parents[3] / "cases" / "aneurysm"
PATCH_TYPES = {
    "front": "empty",
    "back": "empty",
    "wall": "wall",
    "parent_ref": "wall",
    "sac": "wall",
}


class SimulationError(RuntimeError):
    """A CFD run failed; ``log_path`` points to the relevant log."""

    def __init__(self, message: str, log_path: Path) -> None:
        super().__init__(f"{message} (log: {log_path})")
        self.log_path = log_path


def template_files(template_dir: Path = TEMPLATE) -> list[Path]:
    return sorted(p for p in template_dir.rglob("*") if p.is_file())


def template_hash() -> str:
    return hash_files(template_files())


def geometry_for(cfg: Config, spec: RunSpec) -> Geometry:
    """Geometry of a run, with the outlet length override applied."""
    c = cfg
    if spec.outlet_length_D is not None:
        raw = cfg.to_dict()
        raw["geometry"]["outlet_length_D"] = float(spec.outlet_length_D)
        c = type(cfg)(raw)
    return build_geometry(ShapeParams.from_array(spec.shape), c)


def probe_points(geo: Geometry, cfg: Config) -> np.ndarray:
    """(n, 3) sac probe locations, m.

    Rule: depth fractions f_z of the sac depth h above the neck chord, and at
    each depth lateral fractions f_x of the local half-width, on the mid-plane
    of the extrusion. The grid scales with every sac, so probes sample the same
    relative regions of each shape.
    """
    pts = []
    for fz in cfg.probes.depth_fractions:
        z = fz * geo.depth
        hw = float(geo.half_width(np.array([z]))[0])
        for fx in cfg.probes.lateral_fractions:
            pts.append(geo.to_global(np.array([fx * hw]), np.array([z]))[0])
    P = np.asarray(pts)
    return np.column_stack([P, np.full(len(P), 0.5 * cfg.geometry.depth)])


def case_context(cfg: Config, spec: RunSpec) -> dict[str, Any]:
    """All template values for one run (pure)."""
    st = strategy_settings(cfg, spec)
    geo = geometry_for(cfg, spec)
    inlet = next(pc.prim for pc in geo.pieces if pc.label == "inlet")
    T = float(cfg.waveform.period)
    dt = T / st["steps_per_cycle"]
    pc = cfg.strategies.piso
    return {
        "end_time": T,
        "delta_t": dt,
        "adjust_time_step": "yes" if st["adjustable"] else "no",
        "max_courant": st["max_courant"] if st["adjustable"] else 1000.0,
        "write_control": "adjustableRunTime" if st["adjustable"] else "runTime",
        "write_interval": T,
        "series_interval": 1,
        "probes": probe_points(geo, cfg).tolist(),
        "ddt": st["ddt"],
        "div_U": st["div_U"],
        "p_tolerance": pc.p_tolerance,
        "p_rel_tol": pc.p_rel_tol,
        "p_final_rel_tol": pc.p_final_rel_tol,
        "U_tolerance": pc.U_tolerance,
        "n_correctors": pc.n_correctors,
        "n_non_orth": pc.n_non_orth,
        "nu": cfg.nu * spec.nu_factor,
        "period": T,
        "u_mean": cfg.u_mean(spec.re),
        "t_ramp": float(cfg.protocol.ramp_time),
        "wave_a": list(cfg.waveform.a),
        "wave_b": list(cfg.waveform.b),
        "inlet_p0": list(inlet.p0),
        "inlet_p1": list(inlet.p1),
        "mesh_level": st["mesh_level"],
    }


def render_case(template_dir: Path, out_dir: Path, context: dict[str, Any]) -> list[Path]:
    """Render every template file into ``out_dir`` (undefined variables raise)."""
    env = jinja2.Environment(
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
        variable_start_string="{{",
        variable_end_string="}}",
        block_start_string="{%",
        block_end_string="%}",
        comment_start_string="{##",
        comment_end_string="##}",
    )
    written = []
    for src in template_files(template_dir):
        dest = out_dir / src.relative_to(template_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(env.from_string(src.read_text()).render(**context))
        written.append(dest)
    return written


def set_patch_types(boundary_file: Path) -> None:
    """Set OpenFOAM patch types after ``gmshToFoam`` (empty front/back, walls)."""
    text = boundary_file.read_text()
    for name, typ in PATCH_TYPES.items():
        pat = re.compile(rf"(\n\s*{name}\s*\{{[^}}]*?type\s+)\w+;(\s*physicalType\s+\w+;)?", re.S)
        text, n = pat.subn(rf"\g<1>{typ};", text)
        if n == 0 and name in ("front", "back", "sac"):
            raise ValueError(f"patch {name} not found in {boundary_file}")
    boundary_file.write_text(text)


def bash(cmd: str, cfg: Config, cwd: Path, timeout: float) -> subprocess.CompletedProcess:
    """Run ``cmd`` in an OpenFOAM environment in its own process group.

    On timeout the whole group is killed so that no solver outlives its driver.
    Adapted from the author's ``synjet-cooling-surrogate`` project.
    """
    full = (
        f"source {cfg.openfoam.bashrc} > /dev/null 2>&1; "
        f'[ "$WM_PROJECT_VERSION" = "{cfg.openfoam.expected_version}" ] && {cmd}'
    )
    proc = subprocess.Popen(
        ["bash", "-c", full],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def prepare_case(cfg: Config, spec: RunSpec, run_dir: Path, dyncode: Path | None) -> dict:
    """Render, mesh and convert one case. Returns mesh statistics.

    ``dyncode``: a directory holding the compiled coded inlet condition
    (``dynamicCode``) to copy, so the identical code is compiled only once.
    """
    from aiuq.geometry.mesh import MESH_ATTEMPTS, write_mesh

    ctx = case_context(cfg, spec)
    render_case(TEMPLATE, run_dir, ctx)
    geo = geometry_for(cfg, spec)
    for attempt in range(MESH_ATTEMPTS):
        try:
            stats = write_mesh(
                geo, cfg, ctx["mesh_level"], run_dir / "mesh.msh", attempt, spec.mesh_variant
            )
        except Exception as exc:  # gmsh raises a bare Exception on meshing failure
            (run_dir / f"log.gmsh{attempt}").write_text(str(exc))
            continue
        shutil.rmtree(run_dir / "constant" / "polyMesh", ignore_errors=True)
        proc = bash("gmshToFoam mesh.msh > log.gmshToFoam 2>&1", cfg, run_dir, 600)
        if proc.returncode != 0:
            continue
        (run_dir / "mesh.msh").unlink()
        set_patch_types(run_dir / "constant" / "polyMesh" / "boundary")
        proc = bash("checkMesh > log.checkMesh 2>&1", cfg, run_dir, 600)
        if proc.returncode == 0 and "Failed" not in (run_dir / "log.checkMesh").read_text():
            break
        shutil.copy(run_dir / "log.checkMesh", run_dir / f"log.checkMesh{attempt}")
    else:
        raise SimulationError("no mesh variant passed checkMesh", run_dir / "log.checkMesh")
    if dyncode is not None and dyncode.exists():
        subprocess.run(["cp", "-r", str(dyncode), str(run_dir / "dynamicCode")], check=True)
    return stats


__all__ = [
    "SimulationError",
    "bash",
    "case_context",
    "geometry_for",
    "prepare_case",
    "probe_points",
    "render_case",
    "set_patch_types",
    "template_hash",
]

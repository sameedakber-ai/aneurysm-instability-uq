"""Solver strategies and run specifications (pure).

A strategy is a pair (numerics, resolution):
- numerics: convection scheme and time scheme ("low_dissipation" or "dissipative");
- resolution: mesh level, time steps per cycle and Courant limit ("fine" or "coarse").
HR = (low_dissipation, fine) and NR = (dissipative, coarse); the cross cases
of the 2 x 2 design combine one strategy's numerics with the other's mesh and
time step.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from aiuq.config import Config

HR = ("low_dissipation", "fine")
NR = ("dissipative", "coarse")
CELLS = {
    "HR": HR,
    "NR": NR,
    "HRnum_coarse": ("low_dissipation", "coarse"),
    "NRnum_fine": ("dissipative", "fine"),
}


V2_DEFAULTS: dict[str, Any] = {
    "analysed_cycles": None,
    "mesh_variant": None,
    "snapshots": False,
    "nu_factor": 1.0,
}


@dataclass(frozen=True)
class RunSpec:
    """Everything that defines one CFD run.

    Attributes:
        shape: (AR, SR, NR, theta in degrees).
        re: Re_mean.
        numerics, resolution: strategy names (see module docstring).
        mesh_level: overrides the resolution's mesh level (mesh study).
        dt_factor: time step divided by this factor and Courant limit too (time-step study).
        outlet_length_D: overrides the outlet length (outlet-length check).
        use_fallback: use the fallback low-dissipation convection scheme.
        analysed_cycles: overrides ``protocol.analysed_cycles`` (v2).
        mesh_variant: a mesh variant, e.g. "neck_graded" (v2).
        snapshots: after the analysed cycles, run part of one extra cycle and
            store velocity snapshots near the neck (v2, not used by metrics).
        nu_factor: kinematic viscosity multiplied by this factor at the same
            U_mean (v2 effective-viscosity reference runs).

    Fields added in v2 are left out of ``key_dict`` at their defaults, so the
    cache keys of v1 runs do not change.
    """

    shape: tuple[float, float, float, float]
    re: float
    numerics: str = HR[0]
    resolution: str = HR[1]
    mesh_level: str | None = None
    dt_factor: float = 1.0
    outlet_length_D: float | None = None
    use_fallback: bool = False
    analysed_cycles: int | None = None
    mesh_variant: str | None = None
    snapshots: bool = False
    nu_factor: float = 1.0

    def with_(self, **kw: Any) -> RunSpec:
        return replace(self, **kw)

    def key_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["shape"] = [float(f"{v:.10g}") for v in self.shape]
        d["re"] = float(f"{self.re:.10g}")
        for k, default in V2_DEFAULTS.items():
            if d[k] == default:
                del d[k]
        return d

    @property
    def cell(self) -> str:
        for name, pair in CELLS.items():
            if pair == (self.numerics, self.resolution):
                return name
        raise ValueError((self.numerics, self.resolution))


def strategy_settings(cfg: Config, spec: RunSpec) -> dict[str, Any]:
    """Resolved numerical settings of a run (pure)."""
    num = cfg.strategies.numerics[spec.numerics]
    res = cfg.strategies.resolution[spec.resolution]
    div = num.div_U
    if spec.use_fallback:
        div = num.fallback_div_U
    steps = round(res.steps_per_cycle * spec.dt_factor)
    co = res.max_courant
    return {
        "ddt": num.ddt,
        "div_U": div,
        "mesh_level": spec.mesh_level or res.mesh,
        "steps_per_cycle": steps,
        "max_courant": None if co is None else co / spec.dt_factor,
        "adjustable": co is not None,
    }

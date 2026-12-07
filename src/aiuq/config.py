"""Configuration loaded from YAML.

Every number used by the pipeline is defined in ``configs/default.yaml``. The
file is loaded into nested read-only namespaces so that a typo raises an error
instead of silently falling back to a default. Adapted from the loaders of the
author's earlier projects, simplified to an attribute view of the YAML tree.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml


class Node(Mapping):
    """Read-only attribute and key access to a YAML mapping."""

    def __init__(self, data: Mapping[str, Any], path: str = "config") -> None:
        object.__setattr__(self, "_data", dict(data))
        object.__setattr__(self, "_path", path)

    def __getattr__(self, name: str) -> Any:
        try:
            return _wrap(self._data[name], f"{self._path}.{name}")
        except KeyError:
            raise AttributeError(f"{self._path}: no key {name!r}") from None

    def __getitem__(self, name: str) -> Any:
        return self.__getattr__(name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("configuration is read-only")

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def to_dict(self) -> dict[str, Any]:
        """A deep copy as plain Python data."""
        return copy.deepcopy(self._data)


def _wrap(value: Any, path: str) -> Any:
    if isinstance(value, Mapping):
        return Node(value, path)
    if isinstance(value, list):
        return [_wrap(v, f"{path}[{i}]") for i, v in enumerate(value)]
    return value


class Config(Node):
    """Top-level configuration with derived quantities."""

    @property
    def param_names(self) -> list[str]:
        return [p.name for p in self.geometry.params]

    @property
    def bounds(self) -> np.ndarray:
        """(4, 2) shape-parameter box in the order AR, SR, NR, theta (degrees)."""
        return np.array([[p.low, p.high] for p in self.geometry.params], dtype=float)

    @property
    def nu(self) -> float:
        """Kinematic viscosity mu / rho, m^2/s."""
        return self.fluid.mu / self.fluid.rho

    def u_mean(self, re: float) -> float:
        """Bulk mean velocity U_mean = Re mu / (rho D), m/s, for Re_mean = re."""
        return re * self.fluid.mu / (self.fluid.rho * self.geometry.D)

    @property
    def womersley(self) -> float:
        """Womersley number alpha = (D/2) sqrt(omega rho / mu)."""
        omega = 2.0 * math.pi / self.waveform.period
        return 0.5 * self.geometry.D * math.sqrt(omega * self.fluid.rho / self.fluid.mu)

    @property
    def re(self) -> float:
        """The frozen Re_mean; raises before the E0 selection has frozen it."""
        if self.reynolds.frozen is None:
            raise RuntimeError("Re_mean is not frozen yet (run E0 and freeze it)")
        return float(self.reynolds.frozen)


REQUIRED = (
    "seed compute openfoam paths fluid geometry waveform reynolds mesh strategies "
    "protocol probes metrics verification targets designs gp sobol information"
).split()


def load_config(path: str | Path) -> Config:
    """Load and check a YAML configuration file."""
    with Path(path).open() as fh:
        raw = yaml.safe_load(fh)
    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise KeyError(f"config: missing sections {missing}")
    cfg = Config(raw)
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    """Basic consistency checks; raise ValueError on failure."""
    if len(cfg.waveform.a) != len(cfg.waveform.b):
        raise ValueError("waveform: a and b must have the same length")
    if cfg.compute.n_workers < 1:
        raise ValueError("compute.n_workers must be at least 1")
    if (cfg.bounds[:, 0] >= cfg.bounds[:, 1]).any():
        raise ValueError("geometry.params: low must be below high")
    for name in ("hr", "nr"):
        if name not in cfg.mesh.levels:
            raise ValueError(f"mesh.levels: missing level {name!r}")

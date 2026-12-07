"""Shared helpers for the experiment drivers (paths, cache, logging, JSON)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from aiuq.cache import ResultCache
from aiuq.config import Config

ROOT = Path(__file__).resolve().parents[3]


def paths(cfg: Config) -> dict[str, Path]:
    p = cfg.paths
    return {
        "runs": ROOT / p.runs,
        "processed": ROOT / p.processed,
        "cache": ROOT / p.processed / "runs",
        "results": ROOT / p.results,
        "figures": ROOT / p.results / "figures",
    }


def cache(cfg: Config) -> ResultCache:
    return ResultCache(paths(cfg)["cache"])


def setup_logging(log_file: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=handlers,
        force=True,
    )


def _default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_default) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())

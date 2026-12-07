"""Content-addressed cache of processed run results.

The key is a SHA-256 hash of a canonical JSON payload holding every input that
can change a result: the run spec, the relevant configuration subsets, the
backend version and the case-template content. Each entry is a small JSON file
of metrics and diagnostics plus a compressed ``.npz`` of processed time series,
under ``data/processed/runs/``, so a fresh clone reproduces every figure
without rerunning CFD. Adapted from the author's earlier projects.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def hash_payload(payload: dict[str, Any]) -> str:
    """Stable 16-hex-character SHA-256 digest of a JSON-serialisable mapping."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_default)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def hash_files(paths: list[Path]) -> str:
    """Digest of the names and contents of a list of files (order independent)."""
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


class ResultCache:
    """Directory of ``<key>.json`` results and ``<key>.npz`` series."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def json_path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def npz_path(self, key: str) -> Path:
        return self.root / f"{key}.npz"

    def has(self, key: str) -> bool:
        return self.json_path(key).exists()

    def get(self, key: str) -> dict[str, Any] | None:
        p = self.json_path(key)
        if not p.exists():
            return None
        return json.loads(p.read_text())

    def series(self, key: str) -> dict[str, np.ndarray]:
        with np.load(self.npz_path(key)) as z:
            return {k: z[k] for k in z.files}

    def put(self, key: str, record: dict[str, Any], series: dict[str, np.ndarray] | None) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if series is not None:
            tmp = self.root / f"{key}.tmp.npz"
            np.savez_compressed(tmp, **series)
            tmp.replace(self.npz_path(key))
        p = self.json_path(key)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1, sort_keys=True, default=_default))
        tmp.replace(p)

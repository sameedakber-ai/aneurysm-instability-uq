"""Parsers for OpenFOAM 12 output (pure functions of file text)."""

from __future__ import annotations

import re

import numpy as np

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def parse_probes(text: str) -> tuple[np.ndarray, np.ndarray]:
    """``probes`` output for a vector field: returns t (n,) and U (n, n_probes, 3)."""
    rows = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    t = np.empty(len(rows))
    vals = []
    for i, ln in enumerate(rows):
        head, _, rest = ln.partition("(")
        t[i] = float(head)
        vals.append(np.array(re.findall(_NUM, "(" + rest), dtype=float))
    U = np.vstack(vals)
    return t, U.reshape(len(rows), -1, 3)


def parse_series(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Whitespace table of a ``surfaceFieldValue`` .dat file: (t (n,), values (n, m))."""
    rows = [ln.split() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    arr = np.array([[float(v.strip("()")) for v in r] for r in rows], dtype=float)
    return arr[:, 0], arr[:, 1:]


def merge_segments(segs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate restart segments in time order, later segments win on overlap."""
    segs = sorted(segs, key=lambda s: s[0][0] if len(s[0]) else np.inf)
    ts, xs = [], []
    for k, (t, x) in enumerate(segs):
        if k + 1 < len(segs) and len(segs[k + 1][0]):
            keep = t < segs[k + 1][0][0] - 1e-12
            t, x = t[keep], x[keep]
        ts.append(t)
        xs.append(x)
    return np.concatenate(ts), np.concatenate(xs)


def parse_patch_field(text: str, patch: str) -> np.ndarray:
    """Values of a vol field on one patch: (n,) for scalars, (n, 3) for vectors."""
    m = re.search(rf"\n\s*{re.escape(patch)}\s*\{{(.*?)\n\s*\}}", text, re.S)
    if m is None:
        raise KeyError(f"patch {patch} not found")
    body = m.group(1)
    vm = re.search(r"value\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\((.*?)\)\s*;", body, re.S)
    if vm is None:
        um = re.search(r"value\s+uniform\s+(\(.*?\)|\S+?);", body)
        if um is None:
            raise ValueError(f"no value for patch {patch}")
        return np.array(re.findall(_NUM, um.group(1)), dtype=float)
    kind, n, data = vm.group(1), int(vm.group(2)), vm.group(3)
    nums = np.array(re.findall(_NUM, data), dtype=float)
    if kind == "vector":
        return nums.reshape(n, 3)
    return nums.reshape(n)


def _foam_list(text: str) -> str:
    """Body of the top-level list in an OpenFOAM polyMesh file."""
    body = text[text.index("FoamFile") :]
    body = body[body.index("}") + 1 :]
    return body


def parse_points(text: str) -> np.ndarray:
    body = _foam_list(text)
    n = int(re.search(r"^\s*(\d+)\s*$", body, re.M).group(1))
    nums = np.array(re.findall(_NUM, body[body.index("(") :]), dtype=float)
    return nums[: 3 * n].reshape(n, 3)


def parse_faces(text: str, start: int, count: int) -> list[list[int]]:
    """Faces start..start+count-1 of a polyMesh ``faces`` file (ASCII faceList)."""
    body = _foam_list(text)
    items = re.findall(r"\d+\(([\d\s]+)\)", body)
    return [list(map(int, items[i].split())) for i in range(start, start + count)]


def parse_boundary(text: str) -> dict[str, dict[str, int | str]]:
    out = {}
    for m in re.finditer(r"\n\s*(\w+)\s*\{([^}]*)\}", text):
        body = m.group(2)
        nf = re.search(r"nFaces\s+(\d+);", body)
        sf = re.search(r"startFace\s+(\d+);", body)
        tp = re.search(r"type\s+(\w+);", body)
        if nf and sf:
            out[m.group(1)] = {
                "nFaces": int(nf.group(1)),
                "startFace": int(sf.group(1)),
                "type": tp.group(1),
            }
    return out


def patch_geometry(
    points: np.ndarray, faces: list[list[int]], depth: float
) -> tuple[np.ndarray, np.ndarray]:
    """Face centres (n, 2) and wall lengths (n,) of planar patch faces of a
    one-cell extruded mesh: length = face area / extrusion depth."""
    C, L = [], []
    for f in faces:
        P = points[f]
        c = P.mean(axis=0)
        area = 0.0
        for i in range(len(P)):
            area += 0.5 * np.linalg.norm(np.cross(P[i] - c, P[(i + 1) % len(P)] - c))
        C.append(c[:2])
        L.append(area / depth)
    return np.asarray(C), np.asarray(L)


def log_stats(text: str) -> dict[str, float]:
    co = [float(v) for v in re.findall(r"Courant Number mean: \S+ max: (\S+)", text)]
    ex = re.findall(r"ExecutionTime = (\S+)", text)
    return {
        "n_steps": len(re.findall(r"^Time = ", text, flags=re.M)),
        "max_courant": max(co) if co else float("nan"),
        "exec_s": float(ex[-1]) if ex else 0.0,
    }


def parse_internal_field(text: str) -> np.ndarray:
    """internalField of a vol field: (n,) scalars or (n, 3) vectors."""
    m = re.search(r"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\((.*?)\)\s*;", text, re.S)
    if m is None:
        raise ValueError("no nonuniform internalField")
    nums = np.array(re.findall(_NUM, m.group(3)), dtype=float)
    n = int(m.group(2))
    return nums.reshape(n, 3) if m.group(1) == "vector" else nums.reshape(n)


def parse_label_list(text: str) -> np.ndarray:
    """An OpenFOAM labelList file (e.g. polyMesh owner or neighbour)."""
    body = _foam_list(text)
    m = re.search(r"^\s*(\d+)\s*\(", body, re.M)
    if m is None:
        raise ValueError("no labelList")
    n = int(m.group(1))
    start = body.index("(", m.start())
    nums = np.array(re.findall(r"-?\d+", body[start : body.index(")", start)]), dtype=np.int64)
    return nums[:n]

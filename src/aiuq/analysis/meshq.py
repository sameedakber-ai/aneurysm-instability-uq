"""Cell-quality measures of a 2D mesh, near the neck and overall (v2; pure).

Definitions (2D, per internal edge between cells a and b, with centroids
c_a, c_b, d = c_b - c_a, edge midpoint m and unit edge normal n):

- non-orthogonality: the angle between d and n, degrees (OpenFOAM's measure);
- skewness: the distance from m to the point where the line c_a c_b crosses
  the edge line, divided by |d|;
- size jump: max(h_a, h_b) / min(h_a, h_b) with h = sqrt(cell area);
- aspect ratio (per cell): longest edge / shortest edge.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def cell_geometry(xy: np.ndarray, cells: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Centroids (n, 2) and areas (n,) of polygonal cells (vertex arrays)."""
    cen, area = [], []
    for P in cells:
        x, y = P[:, 0], P[:, 1]
        xs, ys = np.roll(x, -1), np.roll(y, -1)
        cr = x * ys - xs * y
        a = 0.5 * cr.sum()
        cen.append([((x + xs) * cr).sum() / (6 * a), ((y + ys) * cr).sum() / (6 * a)])
        area.append(abs(a))
    return np.asarray(cen), np.asarray(area)


def quality(
    xy: np.ndarray,
    cells: list[list[int]],
    region: np.ndarray | None = None,
) -> dict[str, Any]:
    """Quality measures over all cells and over the cells flagged by ``region``.

    xy: (n_nodes, 2) node coordinates; cells: node indices per cell (polygon
    order); region: boolean mask over cells (edges count when either cell is in
    the region).
    """
    polys = [xy[np.asarray(c)] for c in cells]
    cen, area = cell_geometry(xy, polys)
    h = np.sqrt(area)
    owner: dict[tuple[int, int], list[int]] = {}
    aspect = np.empty(len(cells))
    for i, c in enumerate(cells):
        L = []
        for j in range(len(c)):
            a, b = int(c[j]), int(c[(j + 1) % len(c)])
            owner.setdefault((min(a, b), max(a, b)), []).append(i)
            L.append(np.linalg.norm(xy[b] - xy[a]))
        aspect[i] = max(L) / min(L)
    rows = []
    for (a, b), cs in owner.items():
        if len(cs) != 2:
            continue
        i, j = cs
        d = cen[j] - cen[i]
        e = xy[b] - xy[a]
        n = np.array([e[1], -e[0]]) / np.linalg.norm(e)
        cosang = abs(float(np.dot(d, n))) / np.linalg.norm(d)
        nonorth = math.degrees(math.acos(min(1.0, cosang)))
        m = 0.5 * (xy[a] + xy[b])
        # intersection of c_i + t d with the edge line through xy[a] with normal n
        t = float(np.dot(xy[a] - cen[i], n) / np.dot(d, n)) if np.dot(d, n) else 0.5
        skew = float(np.linalg.norm(m - (cen[i] + t * d)) / np.linalg.norm(d))
        jump = max(h[i], h[j]) / min(h[i], h[j])
        rows.append((i, j, nonorth, skew, jump))
    R = np.asarray(rows)
    ii, jj = R[:, 0].astype(int), R[:, 1].astype(int)

    def summary(edge_mask: np.ndarray, cell_mask: np.ndarray) -> dict[str, float]:
        return {
            "n_cells": int(cell_mask.sum()),
            "max_nonorth_deg": float(R[edge_mask, 2].max()),
            "max_skewness": float(R[edge_mask, 3].max()),
            "max_size_jump": float(R[edge_mask, 4].max()),
            "max_aspect": float(aspect[cell_mask].max()),
            "median_h": float(np.median(h[cell_mask])),
        }

    out = {"all": summary(np.ones(len(R), bool), np.ones(len(cells), bool))}
    if region is not None:
        em = region[ii] | region[jj]
        out["region"] = summary(em, region)
    return out

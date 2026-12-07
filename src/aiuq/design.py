"""Space-filling designs in the shape box restricted to valid shapes (pure).

Latin hypercube, maximin: many random LHS designs of the oversized size
n / (valid fraction) are drawn with a fixed seed; invalid shapes are dropped,
designs are trimmed to n by greedily removing the point closest to its
nearest neighbour, and the design with the largest minimum pairwise distance
(in unit-box coordinates) is kept.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.spatial.distance import pdist, squareform


def to_unit(X: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    return (np.asarray(X, float) - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])


def from_unit(U: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    return bounds[:, 0] + np.asarray(U, float) * (bounds[:, 1] - bounds[:, 0])


def lhs(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Random Latin hypercube (n, d) in [0, 1)."""
    u = (rng.random((n, d)) + np.arange(n)[:, None]) / n
    for j in range(d):
        u[:, j] = u[rng.permutation(n), j]
    return u


def _trim(U: np.ndarray, n: int, fixed: np.ndarray | None) -> np.ndarray:
    """Greedily drop points until n remain (never dropping ``fixed`` rows)."""
    U = U.copy()
    while len(U) > n:
        allp = U if fixed is None else np.vstack([U, fixed])
        D = squareform(pdist(allp))
        np.fill_diagonal(D, np.inf)
        nn = D[: len(U)].min(axis=1)
        U = np.delete(U, int(np.argmin(nn)), axis=0)
    return U


def min_distance(U: np.ndarray, fixed: np.ndarray | None = None) -> float:
    allp = U if fixed is None else np.vstack([U, fixed])
    return float(pdist(allp).min()) if len(allp) > 1 else float("inf")


def maximin_valid_lhs(
    n: int,
    bounds: np.ndarray,
    valid: Callable[[np.ndarray], bool],
    rng: np.random.Generator,
    n_restarts: int,
    fixed: np.ndarray | None = None,
) -> np.ndarray:
    """(n, d) maximin LHS of valid shapes, in parameter units. ``fixed`` (m, d)
    are existing points (parameter units) the design keeps its distance from."""
    d = bounds.shape[0]
    probe = from_unit(rng.random((2000, d)), bounds)
    frac = max(np.mean([valid(x) for x in probe]), 0.05)
    m = int(np.ceil(n / frac * 1.15))
    fixed_u = None if fixed is None else to_unit(fixed, bounds)
    best, best_d = None, -1.0
    for _ in range(n_restarts):
        U = lhs(m, d, rng)
        ok = np.array([valid(from_unit(u, bounds)) for u in U])
        U = U[ok]
        if len(U) < n:
            continue
        U = _trim(U, n, fixed_u)
        dist = min_distance(U, fixed_u)
        if dist > best_d:
            best, best_d = U, dist
    if best is None:
        raise RuntimeError("no design with enough valid points")
    return from_unit(best, bounds)


def maximin_subset(
    cands: np.ndarray, n: int, bounds: np.ndarray, start: np.ndarray | None = None
) -> np.ndarray:
    """Greedy maximin selection of n rows from candidate shapes (parameter units),
    keeping any ``start`` rows. Returns the selected indices into ``cands``."""
    U = to_unit(cands, bounds)
    chosen: list[int] = []
    ref = [] if start is None else list(to_unit(start, bounds))
    if not ref:
        centre = np.full(U.shape[1], 0.5)
        chosen.append(int(np.argmin(np.linalg.norm(U - centre, axis=1))))
        ref.append(U[chosen[0]])
    while len(chosen) < n:
        D = np.min(np.linalg.norm(U[:, None, :] - np.asarray(ref)[None], axis=2), axis=1)
        D[chosen] = -1
        k = int(np.argmax(D))
        chosen.append(k)
        ref.append(U[k])
    return np.asarray(chosen)

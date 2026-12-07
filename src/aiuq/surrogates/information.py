"""Mutual information between a metric and shape descriptors (a tool).

Kraskov, Stoegbauer and Grassberger (2004), estimator 1 (KSG-1): for samples
(x_i, y_i), with eps_i the distance to the k-th neighbour in the joint space
(max norm), n_x(i) and n_y(i) the number of points strictly within eps_i in the
marginal spaces,

    I(X; Y) = psi(k) + psi(N) - < psi(n_x + 1) + psi(n_y + 1) >   (nats).

Each variable is rank-transformed to uniform margins first (copula transform;
MI is invariant under monotone transforms, and this makes the max norm
comparable across variables). Significance: a permutation null (shuffle y).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma
from scipy.stats import rankdata


def _copula(a: np.ndarray) -> np.ndarray:
    a = np.atleast_2d(np.asarray(a, float).T).T if np.ndim(a) == 1 else np.asarray(a, float)
    if a.ndim == 1:
        a = a[:, None]
    return np.column_stack([rankdata(a[:, j]) / len(a) for j in range(a.shape[1])])


def ksg_mi(x: np.ndarray, y: np.ndarray, k: int = 4) -> float:
    """KSG-1 mutual information estimate (nats) between x (n,) or (n, d) and y (n,)."""
    X = _copula(x)
    Y = _copula(y)
    n = len(X)
    J = np.column_stack([X, Y])
    tree = cKDTree(J)
    d, _ = tree.query(J, k=k + 1, p=np.inf)
    eps = d[:, -1]
    tx, ty = cKDTree(X), cKDTree(Y)
    # strictly within eps: shrink the radius by a relative tolerance
    r = np.nextafter(eps, 0)
    nx = np.array([len(tx.query_ball_point(X[i], r[i], p=np.inf)) - 1 for i in range(n)])
    ny = np.array([len(ty.query_ball_point(Y[i], r[i], p=np.inf)) - 1 for i in range(n)])
    return float(digamma(k) + digamma(n) - np.mean(digamma(nx + 1) + digamma(ny + 1)))


def mi_with_null(
    x: np.ndarray, y: np.ndarray, k: int, n_perm: int, rng: np.random.Generator
) -> dict[str, float]:
    """MI estimate, the permutation-null 95th percentile and the p-value."""
    mi = ksg_mi(x, y, k)
    null = np.array([ksg_mi(x, rng.permutation(y), k) for _ in range(n_perm)])
    return {
        "mi": mi,
        "null_q95": float(np.quantile(null, 0.95)),
        "null_mean": float(null.mean()),
        "p_value": float((1 + np.sum(null >= mi)) / (1 + n_perm)),
    }


def gaussian_mi(rho: float) -> float:
    """Exact MI (nats) of a bivariate normal with correlation rho."""
    return -0.5 * np.log(1.0 - rho**2)

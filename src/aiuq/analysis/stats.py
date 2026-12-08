"""Statistics for metrics of flows that are not periodic (v2; pure functions).

Every metric is first computed per analysed cycle. The reported value is the
mean over cycles, and its uncertainty the batch-means standard error with one
cycle per batch: SE = s / sqrt(n), s the sample standard deviation of the
cycle values. The lag-1 autocorrelation of the cycle values is reported with
it; a clearly positive value means that SE underestimates the uncertainty.
"""

from __future__ import annotations

import math

import numpy as np


def batch_means(x: np.ndarray | list[float], batch: int = 1) -> dict[str, float]:
    """Mean, batch-means standard error and lag-1 autocorrelation of ``x``.

    Values are grouped into consecutive batches of ``batch`` (incomplete last
    batch dropped). With fewer than 2 batches the standard error is NaN.
    """
    v = np.asarray(x, dtype=float)
    nb = len(v) // batch
    b = v[: nb * batch].reshape(nb, batch).mean(axis=1) if nb else np.array([])
    mean = float(v.mean()) if len(v) else float("nan")
    se = float(b.std(ddof=1) / math.sqrt(nb)) if nb >= 2 else float("nan")
    rho = float("nan")
    if len(v) >= 3 and v.std() > 0:
        d = v - v.mean()
        rho = float(np.dot(d[:-1], d[1:]) / np.dot(d, d))
    return {"mean": mean, "se": se, "n": len(v), "lag1": rho}


def difference(a: dict[str, float], b: dict[str, float], z_resolved: float = 2.0) -> dict:
    """a - b with its standard error and z-score; relative to |b|.

    ``resolved`` is True when |a - b| exceeds ``z_resolved`` standard errors.
    With both standard errors zero (periodic flows), any nonzero difference is
    resolved.
    """
    d = a["mean"] - b["mean"]
    se = math.hypot(a["se"], b["se"]) if np.isfinite([a["se"], b["se"]]).all() else float("nan")
    if se > 0:
        z = d / se
    elif se == 0:
        z = math.inf if d != 0 else 0.0
    else:
        z = float("nan")
    rel = d / abs(b["mean"]) if b["mean"] else float("nan")
    return {
        "diff": d,
        "se": se,
        "z": z,
        "rel": rel,
        "rel_se": se / abs(b["mean"]) if b["mean"] else float("nan"),
        "resolved": bool(abs(z) > z_resolved) if np.isfinite(z) or math.isinf(z) else False,
    }


def richardson(f_coarse: float, f_mid: float, f_fine: float, r: float) -> dict:
    """Richardson extrapolation from three levels with a constant ratio ``r``.

    Applied only when the changes are monotone (same sign) and shrink; the
    observed order p and the extrapolated value are returned then, otherwise
    ``applicable`` is False and the reason is given.
    """
    d1, d2 = f_mid - f_coarse, f_fine - f_mid
    if d1 == 0 or d2 == 0 or np.sign(d1) != np.sign(d2):
        return {"applicable": False, "reason": "not monotone"}
    if abs(d2) >= abs(d1):
        return {"applicable": False, "reason": "changes do not shrink"}
    p = math.log(abs(d1 / d2)) / math.log(r)
    return {
        "applicable": True,
        "order": p,
        "extrapolated": f_fine + d2 / (r**p - 1.0),
    }

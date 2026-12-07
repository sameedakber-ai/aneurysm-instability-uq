"""Gaussian-process surrogate for one scalar metric (a tool, not a result).

Kernel: constant * Matern(nu = 2.5, one length scale per shape parameter, ARD)
+ white noise. Inputs are scaled with the fixed shape-parameter box (not with
training statistics): u = (x - low) / (high - low), z = (u - 1/2) / sqrt(1/12).
Outputs are optionally log-transformed (positive metrics) and standardised with
the training mean and standard deviation. Hyperparameters are fitted by maximum
marginal likelihood with L-BFGS-B restarts (scikit-learn). Predictions are
returned in the original output units; with a log transform the predictive
distribution is log-normal and intervals are transformed quantiles.
Adapted from the author's ``pcm-heatsink-surrogate`` and
``synjet-cooling-surrogate`` projects.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Kernel, Matern, WhiteKernel

from aiuq.config import Config

UNIFORM_STD = np.sqrt(1.0 / 12.0)  # standard deviation of U(0, 1)


def scale_inputs(X: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Map (n, d) inputs to standardised box coordinates; bounds is (d, 2)."""
    u = (np.asarray(X, dtype=float) - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    return (u - 0.5) / UNIFORM_STD


def make_kernel(cfg: Config, d: int) -> Kernel:
    g = cfg.gp
    return ConstantKernel(1.0, tuple(g.constant_bounds)) * Matern(
        length_scale=np.ones(d), length_scale_bounds=tuple(g.length_scale_bounds), nu=g.nu
    ) + WhiteKernel(1e-3, tuple(g.noise_level_bounds))


@dataclass
class GP:
    """GP regressor for one metric.

    Attributes:
        cfg: configuration (GP settings).
        bounds: (d, 2) input box.
        log: fit log(y) (positive metrics).
        floor: added to y before the log (metrics that can be zero, e.g. LSA).
    """

    cfg: Config
    bounds: np.ndarray
    log: bool = False
    floor: float = 0.0
    model: GaussianProcessRegressor | None = None
    y_mean: float = 0.0
    y_std: float = 1.0

    def _fwd(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        return np.log(y + self.floor) if self.log else y

    def _inv(self, z: np.ndarray) -> np.ndarray:
        return np.exp(z) - self.floor if self.log else z

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int | None = None) -> GP:
        z = self._fwd(y)
        self.y_mean = float(z.mean())
        self.y_std = float(z.std()) if z.std() > 0 else 1.0
        zs = (z - self.y_mean) / self.y_std
        self.model = GaussianProcessRegressor(
            kernel=make_kernel(self.cfg, X.shape[1]),
            alpha=1e-10,
            normalize_y=False,
            n_restarts_optimizer=int(self.cfg.gp.n_restarts),
            random_state=int(self.cfg.seed if seed is None else seed),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.model.fit(scale_inputs(X, self.bounds), zs)
        return self

    def predict_latent(
        self, X: np.ndarray, include_noise: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation in the transformed (log or linear) space."""
        if self.model is None:
            raise RuntimeError("GP is not fitted")
        m, s = self.model.predict(scale_inputs(X, self.bounds), return_std=True)
        if not include_noise:
            noise = self.noise_level
            s = np.sqrt(np.maximum(s**2 - noise, 1e-12))
        return self.y_mean + self.y_std * m, self.y_std * s

    @property
    def noise_level(self) -> float:
        k = self.model.kernel_  # type: ignore[union-attr]
        return float(getattr(k.k2, "noise_level", 0.0))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Median prediction in output units (mean for a linear GP)."""
        m, _ = self.predict_latent(X)
        return self._inv(m)

    def interval(self, X: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
        """Central predictive interval at ``level`` (e.g. 0.9), output units."""
        m, s = self.predict_latent(X)
        q = norm.ppf(0.5 + level / 2)
        return self._inv(m - q * s), self._inv(m + q * s)

    def sample(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One predictive draw per row of X (independent), output units."""
        m, s = self.predict_latent(X)
        return self._inv(m + s * rng.standard_normal(len(m)))

    def length_scales(self) -> np.ndarray:
        k = self.model.kernel_  # type: ignore[union-attr]
        return np.atleast_1d(k.k1.k2.length_scale).astype(float)


def fit_classifier(cfg: Config, bounds: np.ndarray, X: np.ndarray, flag: np.ndarray):
    """GP classifier (Laplace approximation, ARD Matern) for the instability flag,
    or None when the training flags are all one class."""
    if len(np.unique(flag)) < 2:
        return None
    g = cfg.gp
    kernel = ConstantKernel(1.0, tuple(g.constant_bounds)) * Matern(
        length_scale=np.ones(X.shape[1]), length_scale_bounds=tuple(g.length_scale_bounds), nu=g.nu
    )
    clf = GaussianProcessClassifier(
        kernel=kernel, n_restarts_optimizer=int(g.n_restarts), random_state=int(cfg.seed)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(scale_inputs(X, bounds), flag.astype(int))
    return clf


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    """Coefficient of determination 1 - SS_res / SS_tot."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - yhat) ** 2)) / ss if ss > 0 else float("nan")

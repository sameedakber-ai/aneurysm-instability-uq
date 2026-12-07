"""Analytical oscillatory flow in a 2D plane channel (Womersley 1955, planar form).

Channel of half-width h, wall-normal coordinate y from the centre line
(-h <= y <= h), kinematic viscosity nu. For a flow rate per unit depth
Q(t) = Re sum_n Qhat_n exp(i n w t), each harmonic n >= 1 has the profile

    u_n(y) = Qhat_n [1 - cosh(k y) / cosh(k h)] / [2 h - 2 tanh(k h) / k],
    k = sqrt(i n w / nu),

and the mean (n = 0) is plane Poiseuille flow u_0 = 3 Qhat_0 / (4 h) (1 - y^2 / h^2).
The driving kinematic pressure gradient G = -(1/rho) dp/dx has harmonics
G_n = i n w Qhat_n / [2 h - 2 tanh(k h) / k] and G_0 = 3 nu Qhat_0 / (2 h^3).
Wall shear stress (on the wall y = -h, positive along +x) is
tau_n = mu k tanh(k h) Qhat_n / [2 h - 2 tanh(k h) / k], tau_0 = 3 mu Qhat_0 / (2 h^2).
Units: SI.
"""

from __future__ import annotations

import numpy as np


def flow_harmonics(q_mean: float, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Complex harmonics Qhat_n (n = 0..N) of Q(t) = q_mean (1 + sum a_n cos + b_n sin)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.concatenate([[q_mean + 0j], q_mean * (a - 1j * b)])


def _k(n: int, omega: float, nu: float) -> complex:
    return np.sqrt(1j * n * omega / nu)


def _den(k: complex, h: float) -> complex:
    return 2.0 * h - 2.0 * np.tanh(k * h) / k


def profile(
    y: np.ndarray, t: np.ndarray, qhat: np.ndarray, h: float, omega: float, nu: float
) -> np.ndarray:
    """Velocity u(t, y), shape (len(t), len(y)), m/s."""
    y, t = np.atleast_1d(y).astype(float), np.atleast_1d(t).astype(float)
    u = np.outer(np.ones_like(t), 0.75 * qhat[0].real / h * (1.0 - (y / h) ** 2))
    for n in range(1, len(qhat)):
        k = _k(n, omega, nu)
        shape = (1.0 - np.cosh(k * y) / np.cosh(k * h)) / _den(k, h)
        u += np.real(np.outer(np.exp(1j * n * omega * t), qhat[n] * shape))
    return u


def wall_shear_harmonics(
    qhat: np.ndarray, h: float, omega: float, nu: float, mu: float
) -> np.ndarray:
    """Complex WSS harmonics tau_n, Pa (n = 0 real)."""
    out = [3.0 * mu * qhat[0] / (2.0 * h * h)]
    for n in range(1, len(qhat)):
        k = _k(n, omega, nu)
        out.append(mu * k * np.tanh(k * h) * qhat[n] / _den(k, h))
    return np.asarray(out, dtype=complex)


def pressure_gradient_harmonics(qhat: np.ndarray, h: float, omega: float, nu: float) -> np.ndarray:
    """Complex harmonics of G = -(1/rho) dp/dx, m/s^2."""
    out = [3.0 * nu * qhat[0] / (2.0 * h**3)]
    for n in range(1, len(qhat)):
        k = _k(n, omega, nu)
        out.append(1j * n * omega * qhat[n] / _den(k, h))
    return np.asarray(out, dtype=complex)


def synthesize(harm: np.ndarray, t: np.ndarray, omega: float) -> np.ndarray:
    """Real signal sum_n Re(harm_n exp(i n w t)) at times t."""
    t = np.atleast_1d(t).astype(float)
    n = np.arange(len(harm))
    return np.real(np.exp(1j * np.outer(t, n) * omega) @ harm)


def poiseuille_limit(y: np.ndarray, q: float, h: float) -> np.ndarray:
    """Quasi-steady plane Poiseuille profile for flow rate per depth q, m/s."""
    return 0.75 * q / h * (1.0 - (np.asarray(y) / h) ** 2)

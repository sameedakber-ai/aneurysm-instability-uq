import numpy as np
import pytest

from aiuq.analysis import womersley as w

H, NU, MU = 2e-3, 3.5e-3 / 1050, 3.5e-3


def test_quasi_steady_limit():
    """At small alpha each harmonic is a scaled Poiseuille profile."""
    omega = 2 * np.pi * 1e-4  # alpha ~ 0.01
    q = np.array([1e-3 + 0j, 0.5e-3 * (1 - 1j)])
    y = np.linspace(-H, H, 41)
    t = np.linspace(0, 2 * np.pi / omega, 7)
    u = w.profile(y, t, q, H, omega, NU)
    qt = w.synthesize(q, t, omega)
    expect = np.array([w.poiseuille_limit(y, qq, H) for qq in qt])
    assert np.max(np.abs(u - expect)) < 1e-4 * np.abs(expect).max()


def test_flow_rate_and_wall_shear_consistent():
    omega = 2 * np.pi
    q = w.flow_harmonics(1.3e-3, [0.3, -0.2], [0.4, 0.1])
    y = np.linspace(-H, H, 4001)
    t = np.linspace(0, 1, 13)
    u = w.profile(y, t, q, H, omega, NU)
    assert np.trapezoid(u, y, axis=1) == pytest.approx(w.synthesize(q, t, omega), rel=1e-6)
    dy = y[1] - y[0]
    tau_fd = MU * (u[:, 1] - u[:, 0]) / dy  # one-sided at y = -H
    tau = w.synthesize(w.wall_shear_harmonics(q, H, omega, NU, MU), t, omega)
    assert tau_fd == pytest.approx(tau, rel=2e-3)


def test_pressure_gradient_momentum_balance():
    """Integrated momentum: dQ/dt = 2 h G - 2 tau_w / rho (per unit depth)."""
    omega = 2 * np.pi
    q = w.flow_harmonics(1e-3, [0.2], [0.3])
    G = w.pressure_gradient_harmonics(q, H, omega, NU)
    tau = w.wall_shear_harmonics(q, H, omega, NU, MU)
    n = np.arange(len(q))
    lhs = 1j * n * omega * q
    rhs = 2 * H * G - 2 * tau * NU / MU
    assert np.allclose(lhs, rhs, atol=1e-12)

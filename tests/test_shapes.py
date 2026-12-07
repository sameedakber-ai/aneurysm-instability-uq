import numpy as np
import pytest

from aiuq.geometry.shapes import (
    ShapeParams,
    build_geometry,
    check_shape,
    measured_params,
    polygon_area,
)

SHAPES = [
    (1.0, 1.4, 0.8, 15.0),
    (2.2, 2.6, 1.2, 75.0),
    (0.8, 1.0, 1.0, 0.0),
    (2.5, 3.0, 1.5, 90.0),
    (2.0, 2.0, 0.6, 90.0),
]


@pytest.mark.parametrize("x", SHAPES)
def test_parameters_reproduced(cfg, x):
    p = ShapeParams(*x)
    geo = build_geometry(p, cfg)
    m = measured_params(geo, cfg.geometry.D)
    assert m.AR == pytest.approx(p.AR, rel=1e-3)
    assert m.SR == pytest.approx(p.SR, rel=2e-3)
    assert m.NR == pytest.approx(p.NR, rel=1e-6)


@pytest.mark.parametrize("x", SHAPES)
def test_valid_closed_counter_clockwise(cfg, x):
    p = ShapeParams(*x)
    assert check_shape(p, cfg) == (True, "ok")
    geo = build_geometry(p, cfg)
    pieces = geo.pieces
    for a, b in zip(pieces, pieces[1:] + pieces[:1], strict=True):
        assert np.allclose(a.prim.p1, b.prim.p0, atol=1e-12)
    assert polygon_area(geo.polygon(cfg.geometry.D / 20)) > 0


def test_bend_angle_sets_outlet_direction(cfg):
    for theta in (0.0, 30.0, 90.0):
        geo = build_geometry(ShapeParams(1.5, 2.0, 1.0, theta), cfg)
        out = next(p.prim for p in geo.pieces if p.label == "outlet")
        mid = 0.5 * (np.asarray(out.p0) + np.asarray(out.p1))
        # outlet centre lies along the outlet direction from the bend end
        Rc = cfg.geometry.bend_radius_D * cfg.geometry.D
        t = np.radians(theta)
        end = np.array([Rc * np.sin(t), Rc - Rc * np.cos(t)])
        d = mid - end
        assert np.degrees(np.arctan2(d[1], d[0])) == pytest.approx(theta, abs=1e-6)


def test_rejections(cfg):
    assert check_shape(ShapeParams(1.5, 1.0, 1.4, 30.0), cfg)[0] is False  # SR < NR
    assert check_shape(ShapeParams(3.0, 2.0, 1.0, 30.0), cfg)[0] is False  # outside box
    ok, reason = check_shape(ShapeParams(1.5, 1.2, 1.3, 30.0), cfg)
    assert not ok and "narrower" in reason
    ok, reason = check_shape(ShapeParams(0.8, 3.0, 0.6, 90.0), cfg)  # flat, wide sac
    assert not ok and "wedge" in reason

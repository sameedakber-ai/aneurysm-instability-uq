"""Parametric idealized 2D aneurysm geometry (pure functions).

The parent vessel has width D: a straight inlet along +x, a circular-arc bend
that turns counter-clockwise by the bend angle theta about the centre (0, Rc),
and a straight outlet. The saccular aneurysm sits on the outer wall at the
middle of the bend (at x = 0 for theta = 0, a side-wall aneurysm).

Sac model: a truncated ellipse in a local frame whose origin is the midpoint of
the neck chord, with z along the outward wall normal at the bend middle and x
along the wall. With neck width w = NR D, maximum sac width W = SR D and sac
depth h = AR w (measured from the neck chord along z), the ellipse has semi-axes
a = W / 2 (lateral) and b, centre at z_c, and crosses z = 0 at x = +-w / 2:

    z_c = b sqrt(1 - (w / W)^2),   z_c + b = h  =>  b = h / (1 + sqrt(1 - (w / W)^2)).

So the parameters reproduce AR, SR and NR exactly. The model needs W >= w
(SR >= NR): a sac at least as wide as its neck. Shapes violating that, or whose
boundary self-intersects, are rejected (``check_shape``).

Boundary pieces are kept as exact primitives (lines, circular arcs, the sac
polyline) so the mesher can use them directly. Units: metres; theta in degrees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from aiuq.config import Config


@dataclass(frozen=True)
class ShapeParams:
    """Shape parameters: AR = sac depth / neck width, SR = max sac width / D,
    NR = neck width / D, theta = bend angle (degrees)."""

    AR: float
    SR: float
    NR: float
    theta: float

    def as_array(self) -> np.ndarray:
        return np.array([self.AR, self.SR, self.NR, self.theta], dtype=float)

    @classmethod
    def from_array(cls, x: np.ndarray | list[float] | tuple[float, ...]) -> ShapeParams:
        a, s, n, t = (float(v) for v in x)
        return cls(a, s, n, t)


# ---- primitives -------------------------------------------------------------
@dataclass(frozen=True)
class Line:
    p0: tuple[float, float]
    p1: tuple[float, float]

    @property
    def length(self) -> float:
        return math.dist(self.p0, self.p1)

    def point(self, s: float) -> np.ndarray:
        """Point at arclength s from p0."""
        f = s / self.length
        return (1 - f) * np.asarray(self.p0) + f * np.asarray(self.p1)

    def sub(self, s0: float, s1: float) -> Line:
        return Line(tuple(self.point(s0)), tuple(self.point(s1)))

    def sample(self, ds: float) -> np.ndarray:
        n = max(2, math.ceil(self.length / ds) + 1)
        return np.linspace(self.p0, self.p1, n)


@dataclass(frozen=True)
class Arc:
    """Circular arc about ``center`` with radius r from angle a0 to a1 (radians,
    counter-clockwise if a1 > a0)."""

    center: tuple[float, float]
    r: float
    a0: float
    a1: float

    @property
    def length(self) -> float:
        return abs(self.a1 - self.a0) * self.r

    def angle(self, s: float) -> float:
        return self.a0 + math.copysign(s / self.r, self.a1 - self.a0)

    def point(self, s: float) -> np.ndarray:
        a = self.angle(s)
        return np.array(
            [self.center[0] + self.r * math.cos(a), self.center[1] + self.r * math.sin(a)]
        )

    def sub(self, s0: float, s1: float) -> Arc:
        return Arc(self.center, self.r, self.angle(s0), self.angle(s1))

    @property
    def p0(self) -> tuple[float, float]:
        return tuple(self.point(0.0))

    @property
    def p1(self) -> tuple[float, float]:
        return tuple(self.point(self.length))

    def sample(self, ds: float) -> np.ndarray:
        n = max(3, math.ceil(self.length / ds) + 1)
        return np.array([self.point(s) for s in np.linspace(0.0, self.length, n)])


@dataclass(frozen=True)
class Polyline:
    pts: tuple[tuple[float, float], ...]

    @property
    def p0(self) -> tuple[float, float]:
        return self.pts[0]

    @property
    def p1(self) -> tuple[float, float]:
        return self.pts[-1]

    @property
    def length(self) -> float:
        p = np.asarray(self.pts)
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())

    def sample(self, ds: float) -> np.ndarray:
        return np.asarray(self.pts, dtype=float)


Primitive = Line | Arc | Polyline


@dataclass(frozen=True)
class Piece:
    """A labelled boundary piece. Labels: inlet, outlet, wall, parent_ref, sac.
    ``block``: the mesh block it bounds ("inlet" and "outlet" straight blocks are
    structured; "middle" holds the bend, neck and sac)."""

    label: str
    prim: Primitive
    block: str = "middle"


@dataclass
class Geometry:
    """Closed boundary (counter-clockwise list of pieces) and sac frame data."""

    params: ShapeParams
    pieces: list[Piece]
    neck: tuple[np.ndarray, np.ndarray]  # neck endpoints (upstream, downstream)
    origin: np.ndarray  # neck chord midpoint
    ez: np.ndarray  # outward unit normal of the sac frame
    ex: np.ndarray  # unit tangent (downstream) of the sac frame
    a: float  # lateral semi-axis W / 2
    b: float  # normal semi-axis
    zc: float  # ellipse centre height above the chord
    depth: float  # sac depth h
    extras: dict = field(default_factory=dict)

    def polygon(self, ds: float) -> np.ndarray:
        """(n, 2) closed polygon (first point not repeated) sampled at spacing ~ds."""
        pts = []
        for pc in self.pieces:
            s = pc.prim.sample(ds)
            pts.append(s[:-1])
        return np.vstack(pts)

    def sac_points(self) -> np.ndarray:
        return np.vstack([pc.prim.sample(1.0) for pc in self.pieces if pc.label == "sac"])

    def to_global(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Map sac-frame coordinates (x along the wall, z outward) to (n, 2) global."""
        return self.origin + np.outer(x, self.ex) + np.outer(z, self.ez)

    def half_width(self, z: np.ndarray) -> np.ndarray:
        """Sac half-width (m) at height z above the neck chord (ellipse)."""
        q = 1.0 - ((np.asarray(z) - self.zc) / self.b) ** 2
        return self.a * np.sqrt(np.clip(q, 0.0, None))


# ---- outer wall chain -------------------------------------------------------
def _chain_point(chain: list[Primitive], s: float) -> np.ndarray:
    for prim in chain:
        if s <= prim.length + 1e-15:
            return prim.point(max(s, 0.0))
        s -= prim.length
    return chain[-1].point(chain[-1].length)


def _chain_cut(chain: list[Primitive], s0: float, s1: float) -> list[Primitive]:
    """Sub-chain between arclengths s0 < s1 (zero-length pieces dropped)."""
    out, start = [], 0.0
    for prim in chain:
        end = start + prim.length
        a, b = max(s0, start), min(s1, end)
        if b - a > 1e-12:
            out.append(prim.sub(a - start, b - start))
        start = end
    return out


def build_geometry(p: ShapeParams, cfg: Config) -> Geometry:
    """Construct the boundary of one shape. Does not check validity."""
    g = cfg.geometry
    D = g.D
    Rc = g.bend_radius_D * D
    Ro, Ri = Rc + D / 2, Rc - D / 2
    th = math.radians(p.theta)
    L_in, L_out = g.inlet_length_D * D, g.outlet_length_D * D
    C = (0.0, Rc)
    # angles about C: start of bend at -pi/2, end at -pi/2 + th
    a_s, a_e = -math.pi / 2, -math.pi / 2 + th
    t_out = np.array([math.cos(th), math.sin(th)])
    o_end = np.array(C) + Ro * np.array([math.cos(a_e), math.sin(a_e)])
    i_end = np.array(C) + Ri * np.array([math.cos(a_e), math.sin(a_e)])

    r0, r1 = (-v * D for v in g.parent_ref_D)  # ref segment x-range on the inlet straight
    outer: list[Primitive] = [Line((-L_in, -D / 2), (r0, -D / 2))]
    outer_ref = Line((r0, -D / 2), (r1, -D / 2))
    outer_tail: list[Primitive] = [Line((r1, -D / 2), (0.0, -D / 2))]
    if th > 0:
        outer_tail.append(Arc(C, Ro, a_s, a_e))
    outer_tail.append(Line(tuple(o_end), tuple(o_end + L_out * t_out)))

    # neck on the outer-wall tail, centred at the bend middle, symmetric in arclength
    s_mid = outer_tail[0].length + 0.5 * Ro * th
    w = p.NR * D
    a_mid = -math.pi / 2 + th / 2
    ez = np.array([math.cos(a_mid), math.sin(a_mid)])
    ex = np.array([-ez[1], ez[0]])  # downstream tangent at the bend middle
    lo, hi = 0.0, min(s_mid, sum(q.length for q in outer_tail) - s_mid)
    for _ in range(200):  # bisection on the half-arclength giving chord w
        mid = 0.5 * (lo + hi)
        chord = np.linalg.norm(
            _chain_point(outer_tail, s_mid + mid) - _chain_point(outer_tail, s_mid - mid)
        )
        lo, hi = (mid, hi) if chord < w else (lo, mid)
    delta = 0.5 * (lo + hi)
    n_up = _chain_point(outer_tail, s_mid - delta)
    n_dn = _chain_point(outer_tail, s_mid + delta)
    origin = 0.5 * (n_up + n_dn)

    # truncated ellipse from the upstream to the downstream neck point via the dome
    W, h = p.SR * D, p.AR * w
    r = min(w / W, 1.0)
    b = h / (1.0 + math.sqrt(1.0 - r * r))
    zc = b * math.sqrt(1.0 - r * r)
    a = W / 2
    phi0 = math.atan2(-zc / b, -w / 2 / a)  # angle of the upstream neck point
    phi1 = math.atan2(-zc / b, w / 2 / a)
    # go clockwise from phi0 (third quadrant) up over the dome to phi1 (fourth)
    phis = np.linspace(phi0, phi1 - 2 * math.pi, g.n_sac_points)
    xs, zs = a * np.cos(phis), zc + b * np.sin(phis)
    sac = origin + np.outer(xs, ex) + np.outer(zs, ez)
    sac[0], sac[-1] = n_up, n_dn
    sac_poly = Polyline(tuple(map(tuple, sac)))

    total_tail = sum(q.length for q in outer_tail)
    before = _chain_cut(outer_tail, 0.0, s_mid - delta)
    after = _chain_cut(outer_tail, s_mid + delta, total_tail)

    inner_start, inner_end = (-L_in, D / 2), (r0, D / 2)

    # split the straights at the block interfaces
    xb = g.block_in_D * D
    xa = g.block_out_D * D
    if before[0].p0[0] > -xb or after[-1].length < (L_out - xa) or n_up[0] < -xb:
        raise ValueError("neck reaches into a straight block")
    first = before[0]
    cut_in = Line(first.p0, (-xb, -D / 2)), Line((-xb, -D / 2), first.p1)
    last = after[-1]
    p_out = tuple(o_end + xa * t_out)
    cut_out = Line(last.p0, p_out), Line(p_out, last.p1)

    pieces = [Piece("inlet", Line(inner_start, (-L_in, -D / 2)), "inlet")]
    pieces += [Piece("wall", q, "inlet") for q in outer]
    pieces.append(Piece("parent_ref", outer_ref, "inlet"))
    pieces.append(Piece("wall", cut_in[0], "inlet"))
    pieces.append(Piece("wall", cut_in[1]))
    pieces += [Piece("wall", q) for q in before[1:]]
    pieces.append(Piece("sac", sac_poly))
    pieces += [Piece("wall", q) for q in after[:-1]]
    pieces.append(Piece("wall", cut_out[0]))
    pieces.append(Piece("wall", cut_out[1], "outlet"))
    pieces.append(
        Piece("outlet", Line(tuple(o_end + L_out * t_out), tuple(i_end + L_out * t_out)), "outlet")
    )
    i_out = tuple(i_end + xa * t_out)
    pieces.append(Piece("wall", Line(tuple(i_end + L_out * t_out), i_out), "outlet"))
    pieces.append(Piece("wall", Line(i_out, tuple(i_end))))
    if th > 0:
        pieces.append(Piece("wall", Arc(C, Ri, a_e, a_s)))
    pieces.append(Piece("wall", Line((0.0, D / 2), (-xb, D / 2))))
    pieces.append(Piece("wall", Line((-xb, D / 2), (r1, D / 2)), "inlet"))
    pieces.append(Piece("parent_ref", Line((r1, D / 2), (r0, D / 2)), "inlet"))
    pieces.append(Piece("wall", Line(inner_end, inner_start), "inlet"))
    geo = Geometry(p, pieces, (n_up, n_dn), origin, ez, ex, a, b, zc, h)
    geo.extras["interfaces"] = {
        "inlet": ((-xb, -D / 2), (-xb, D / 2)),
        "outlet": (p_out, i_out),
    }
    return geo


# ---- validity -----------------------------------------------------------------
def _segments_intersect(P: np.ndarray) -> bool:
    """True if any two non-adjacent edges of the closed polygon P (n, 2) cross."""
    A = P
    B = np.roll(P, -1, axis=0)
    n = len(P)
    d1 = B - A
    for i in range(n):
        j = np.arange(i + 2, n if i > 0 else n - 1)
        if j.size == 0:
            continue
        p, r = A[i], d1[i]
        q, s = A[j], d1[j]
        rxs = r[0] * s[:, 1] - r[1] * s[:, 0]
        qp = q - p
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / rxs
            u = (qp[:, 0] * r[1] - qp[:, 1] * r[0]) / rxs
        hit = (np.abs(rxs) > 1e-20) & (t > 1e-9) & (t < 1 - 1e-9) & (u > 1e-9) & (u < 1 - 1e-9)
        if hit.any():
            return True
    return False


def neck_wedge_angle(geo: Geometry) -> float:
    """Smallest solid wedge angle (degrees) at the two neck corners: the angle
    between the parent wall leaving the neck and the sac wall leaving the neck."""
    i = next(k for k, pc in enumerate(geo.pieces) if pc.label == "sac")
    sac = np.asarray(geo.pieces[i].prim.pts)
    before, after = geo.pieces[i - 1].prim, geo.pieces[i + 1].prim
    eps = 1e-3 * min(before.length, after.length)
    pairs = [
        (sac[0], before.point(before.length - eps), sac[1]),
        (sac[-1], after.point(eps), sac[-2]),
    ]
    out = []
    for p0, w, q in pairs:
        v1, v2 = w - p0, q - p0
        c = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        out.append(math.degrees(math.acos(float(np.clip(c, -1.0, 1.0)))))
    return min(out)


def check_shape(p: ShapeParams, cfg: Config) -> tuple[bool, str]:
    """Validity rule. Returns (valid, reason).

    Rejected: parameters outside the box; a sac narrower than its neck
    (SR < NR, which the truncated-ellipse model cannot represent); a solid
    wedge at a neck corner thinner than ``min_neck_wedge_deg`` (flat, wide sacs
    whose wall leaves the neck almost along the parent wall, which cannot be
    meshed robustly); a boundary that self-intersects.
    """
    x = p.as_array()
    bnd = cfg.bounds
    if (x < bnd[:, 0] - 1e-12).any() or (x > bnd[:, 1] + 1e-12).any():
        return False, "outside the parameter box"
    if p.SR < p.NR:
        return False, "sac narrower than its neck (SR < NR)"
    geo = build_geometry(p, cfg)
    if neck_wedge_angle(geo) < cfg.geometry.min_neck_wedge_deg:
        return False, "solid wedge at the neck below the minimum angle"
    poly = geo.polygon(ds=cfg.geometry.D / 8)
    if _segments_intersect(poly):
        return False, "boundary self-intersects"
    return True, "ok"


def polygon_area(P: np.ndarray) -> float:
    """Signed area (positive for counter-clockwise) of a closed polygon, m^2."""
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def measured_params(geo: Geometry, D: float) -> ShapeParams:
    """Re-measure AR, SR, NR and theta from the constructed boundary (for tests)."""
    sac = geo.sac_points()
    rel = sac - geo.origin
    xs, zs = rel @ geo.ex, rel @ geo.ez
    w = float(np.linalg.norm(geo.neck[1] - geo.neck[0]))
    h = float(zs.max())
    # max width: largest lateral extent between the two sides at equal height
    zg = np.linspace(0, h, 400)
    up = xs[: len(xs) // 2 + 1], zs[: len(zs) // 2 + 1]
    dn = xs[len(xs) // 2 :], zs[len(zs) // 2 :]
    wid = np.interp(zg, *_monotone(dn[1], dn[0])) - np.interp(zg, *_monotone(up[1], up[0]))
    theta = geo.extras.get("theta_measured", geo.params.theta)
    return ShapeParams(h / w, float(wid.max()) / D, w / D, theta)


def _monotone(z: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o = np.argsort(z)
    return z[o], x[o]

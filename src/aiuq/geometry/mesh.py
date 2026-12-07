"""gmsh meshing of a 2D shape for OpenFOAM.

Three blocks:
- the straight inlet and outlet sections are structured quads, uniform along
  the vessel (size h_far) and geometrically graded towards both walls (first
  cell bl_first, growth about bl_ratio);
- the middle block (bend, neck, sac) is quad-dominant unstructured, with a quad
  boundary layer on the walls whose layers continue those of the structured
  blocks, and cell size h_sac in and around the sac growing to h_far.
The 2D mesh is extruded by one cell. Physical groups become the OpenFOAM
patches: inlet, outlet, wall, parent_ref, sac, front, back. The mesh is
written as MSH 2.2 for ``gmshToFoam``.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import numpy as np

from aiuq.config import Config
from aiuq.geometry.shapes import Arc, Geometry, Line, Polyline

WALL_LABELS = ("wall", "parent_ref", "sac")
MESH_ATTEMPTS = 4  # variants tried before a shape is reported as failing to mesh
_GMSH_LOCK = threading.Lock()  # gmsh is a process-wide singleton


def mesh_settings(cfg: Config, level: str) -> dict[str, float]:
    """Absolute mesh sizes (m) for a mesh level."""
    lv = cfg.mesh.levels[level]
    D = cfg.geometry.D
    n = int(lv.bl_layers)
    thick = lv.bl_first * D * sum(lv.bl_ratio**k for k in range(n))
    return {
        "h_sac": lv.h_sac * D,
        "h_far": lv.h_far * D,
        "bl_first": lv.bl_first * D,
        "bl_ratio": float(lv.bl_ratio),
        "bl_layers": n,
        "bl_thickness": thick,
        "r_in": cfg.mesh.refine_radius_D * D,
        "r_ramp": cfg.mesh.refine_ramp_D * D,
        "depth": cfg.geometry.depth,
        "in_stretch": float(cfg.mesh.inlet_block_stretch),
        "out_stretch": float(cfg.mesh.outlet_block_stretch),
    }


def half_distribution(length: float, first: float, ratio: float) -> tuple[int, float]:
    """Cells n and growth r of a geometric distribution over ``length`` with first
    cell ``first``: first (r^n - 1) / (r - 1) = length, n from the nominal ratio."""
    n = math.ceil(math.log(1.0 + length * (ratio - 1.0) / first) / math.log(ratio))
    lo, hi = 1.0 + 1e-9, 3.0
    for _ in range(200):
        r = 0.5 * (lo + hi)
        s = first * (r**n - 1.0) / (r - 1.0)
        lo, hi = (r, hi) if s < length else (lo, r)
    return n, 0.5 * (lo + hi)


def stretched(length: float, first: float, end_ratio: float) -> tuple[int, float]:
    """Cells n and growth r of a geometric distribution over ``length`` whose
    first cell is ``first`` and last about ``end_ratio * first``."""
    if end_ratio <= 1.0:
        return max(2, round(length / first)), 1.0
    best = None
    for n in range(2, 10000):
        r = end_ratio ** (1.0 / (n - 1))
        total = first * (r**n - 1.0) / (r - 1.0)
        if total >= length:
            best = (n, r)
            break
    if best is None:  # pragma: no cover
        raise ValueError("could not fit the stretched distribution")
    n, _ = best
    lo, hi = 1.0 + 1e-12, 2.0  # refit r so the cells fill the length exactly
    for _ in range(200):
        r = 0.5 * (lo + hi)
        total = first * (r**n - 1.0) / (r - 1.0)
        lo, hi = (r, hi) if total < length else (lo, r)
    return n, 0.5 * (lo + hi)


def write_mesh(
    geo: Geometry, cfg: Config, level: str, out: Path, attempt: int = 0
) -> dict[str, Any]:
    """Mesh ``geo`` at ``level`` and write ``out`` (.msh, format 2.2).

    Returns mesh statistics (number of 2D cells, quads, triangles). Thread safe
    (calls are serialized).
    """
    with _GMSH_LOCK:
        return _write_mesh(geo, cfg, level, out, attempt)


def _write_mesh(geo: Geometry, cfg: Config, level: str, out: Path, attempt: int) -> dict[str, Any]:
    """``attempt`` selects a deterministic variant used when an earlier attempt
    failed checkMesh: 0 fans at the neck corners, 1 no fans, 2 and 3 the same
    with the plain frontal-Delaunay algorithm."""
    import gmsh  # imported here: tests of the pure geometry do not need the gmsh library

    s = mesh_settings(cfg, level)
    D = cfg.geometry.D
    n_half, r_half = half_distribution(0.5 * D, s["bl_first"], s["bl_ratio"])
    gmsh.initialize(["-noenv"], interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("aneurysm")
        geom = gmsh.model.geo
        point_tags: dict[tuple[float, float], int] = {}

        def pt(xy: Any) -> int:
            key = (round(float(xy[0]), 12), round(float(xy[1]), 12))
            if key not in point_tags:
                point_tags[key] = geom.addPoint(key[0], key[1], 0.0, s["h_far"])
            return point_tags[key]

        def cross_line(p0: Any, p1: Any) -> list[int]:
            """Two curves (wall to centre to wall) graded towards both ends."""
            mid = 0.5 * (np.asarray(p0) + np.asarray(p1))
            c1 = geom.addLine(pt(p0), pt(mid))
            c2 = geom.addLine(pt(mid), pt(p1))
            geom.mesh.setTransfiniteCurve(c1, n_half + 1, "Progression", r_half)
            geom.mesh.setTransfiniteCurve(c2, n_half + 1, "Progression", 1.0 / r_half)
            return [c1, c2]

        loops: dict[str, list[int]] = {"inlet": [], "middle": [], "outlet": []}
        labels: dict[int, str] = {}
        middle_walls: list[int] = []
        sac_curves: list[int] = []
        iface = geo.extras["interfaces"]
        iface_in = None
        iface_out = None
        prev_block = None
        for pc in geo.pieces:
            prim = pc.prim
            # insert the interfaces when the boundary crosses between blocks
            if prev_block == "inlet" and pc.block == "middle" and iface_in is None:
                iface_in = cross_line(*iface["inlet"])
                loops["inlet"] += iface_in
            if prev_block == "middle" and pc.block == "outlet" and iface_out is None:
                iface_out = cross_line(*iface["outlet"])
                loops["middle"] += iface_out
            if prev_block == "outlet" and pc.block == "middle":
                loops["outlet"] += [-c for c in reversed(iface_out)]
            if prev_block == "middle" and pc.block == "inlet" and iface_in is not None:
                loops["middle"] += [-c for c in reversed(iface_in)]
            prev_block = pc.block

            if pc.label in ("inlet", "outlet"):
                cs = cross_line(prim.p0, prim.p1)
            elif isinstance(prim, Line):
                cs = [geom.addLine(pt(prim.p0), pt(prim.p1))]
                if pc.block == "inlet":
                    n = max(2, round(prim.length / (s["h_far"] * s["in_stretch"])))
                    geom.mesh.setTransfiniteCurve(cs[0], n + 1)
                elif pc.block == "outlet":
                    n, r = stretched(prim.length, s["h_far"], s["out_stretch"])
                    # cells grow away from the middle block on both walls
                    towards_outlet = pc.label == "wall" and np.allclose(prim.p0, iface["outlet"][0])
                    geom.mesh.setTransfiniteCurve(
                        cs[0], n + 1, "Progression", r if towards_outlet else 1.0 / r
                    )
            elif isinstance(prim, Arc):
                ctr = geom.addPoint(prim.center[0], prim.center[1], 0.0)
                cs = [geom.addCircleArc(pt(prim.p0), ctr, pt(prim.p1))]
            elif isinstance(prim, Polyline):
                pts = np.asarray(prim.pts)
                tags = [pt(pts[0])]
                tags += [geom.addPoint(x, y, 0.0, s["h_sac"]) for x, y in pts[1:-1]]
                tags.append(pt(pts[-1]))
                cs = [geom.addSpline(tags)]
            else:  # pragma: no cover
                raise TypeError(type(prim))
            for c in cs:
                labels[c] = pc.label
            loops[pc.block] += cs
            if pc.block == "middle" and pc.label in WALL_LABELS:
                middle_walls += cs
            if pc.label == "sac":
                sac_curves += cs

        surfs = {}
        for blk, cl in loops.items():
            surfs[blk] = geom.addPlaneSurface([geom.addCurveLoop(cl)])
        corners = {
            "inlet": [
                pt(geo.pieces[0].prim.p0),
                pt(geo.pieces[0].prim.p1),
                pt(iface["inlet"][0]),
                pt(iface["inlet"][1]),
            ],
            "outlet": [
                pt(iface["outlet"][0]),
                pt(next(p.prim.p0 for p in geo.pieces if p.label == "outlet")),
                pt(next(p.prim.p1 for p in geo.pieces if p.label == "outlet")),
                pt(iface["outlet"][1]),
            ],
        }
        for blk in ("inlet", "outlet"):
            geom.mesh.setTransfiniteSurface(surfs[blk], cornerTags=corners[blk])
            geom.mesh.setRecombine(2, surfs[blk])
        geom.synchronize()
        gmsh.model.mesh.setSmoothing(2, surfs["middle"], 5)

        neck_pts = [pt(geo.neck[0]), pt(geo.neck[1])]
        f = gmsh.model.mesh.field
        dist = f.add("Distance")
        f.setNumbers(dist, "CurvesList", sac_curves)
        f.setNumbers(dist, "PointsList", neck_pts)
        f.setNumber(dist, "Sampling", 400)
        thr = f.add("Threshold")
        f.setNumber(thr, "InField", dist)
        f.setNumber(thr, "SizeMin", s["h_sac"])
        f.setNumber(thr, "SizeMax", s["h_far"])
        f.setNumber(thr, "DistMin", s["r_in"])
        f.setNumber(thr, "DistMax", s["r_in"] + s["r_ramp"])
        ball = f.add("Ball")  # the whole sac interior stays at h_sac
        ctr = geo.origin + geo.ez * (0.5 * geo.depth)
        f.setNumber(ball, "XCenter", float(ctr[0]))
        f.setNumber(ball, "YCenter", float(ctr[1]))
        f.setNumber(ball, "ZCenter", 0.0)
        f.setNumber(ball, "Radius", float(0.5 * geo.depth + geo.a + s["r_in"]))
        f.setNumber(ball, "VIn", s["h_sac"])
        f.setNumber(ball, "VOut", s["h_far"])
        fmin = f.add("Min")
        f.setNumbers(fmin, "FieldsList", [thr, ball])
        f.setAsBackgroundMesh(fmin)

        bl = f.add("BoundaryLayer")
        f.setNumbers(bl, "CurvesList", middle_walls)
        f.setNumber(bl, "Size", s["bl_first"])
        f.setNumber(bl, "Ratio", r_half)
        f.setNumber(bl, "Thickness", s["bl_thickness"])
        f.setNumber(bl, "Quads", 1)
        if attempt % 2 == 0:
            f.setNumbers(bl, "FanPointsList", neck_pts)  # sharp neck corners get fans
        f.setAsBoundaryLayer(bl)

        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        algorithm = 8 if attempt < 2 else 6  # frontal-Delaunay (for quads)
        gmsh.option.setNumber("Mesh.Algorithm", algorithm)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)  # blossom
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.Smoothing", 0)  # structured blocks stay exact
        gmsh.option.setNumber("Mesh.RandomSeed", 1 + attempt)

        # extrude each block by one cell; lateral surfaces follow the loop order
        by_label: dict[str, list[int]] = {}
        fronts, backs, vols = [], [], []
        for blk, sf in surfs.items():
            ext = geom.extrude([(2, sf)], 0, 0, s["depth"], numElements=[1], recombine=True)
            fronts.append(sf)
            backs.append(ext[0][1])
            vols.append(ext[1][1])
            for c, lat in zip(loops[blk], ext[2:], strict=True):
                lab = labels.get(abs(c))
                if lab is not None:
                    by_label.setdefault(lab, []).append(lat[1])
        geom.synchronize()
        for lab, tags in by_label.items():
            gmsh.model.addPhysicalGroup(2, tags, name=lab)
        gmsh.model.addPhysicalGroup(2, fronts, name="front")
        gmsh.model.addPhysicalGroup(2, backs, name="back")
        gmsh.model.addPhysicalGroup(3, vols, name="fluid")

        gmsh.model.mesh.generate(3)
        counts: dict[int, int] = {}
        for sf in fronts:
            types2d, tags2d, _ = gmsh.model.mesh.getElements(2, sf)
            for t, tg in zip(types2d, tags2d, strict=True):
                counts[int(t)] = counts.get(int(t), 0) + len(tg)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.Binary", 0)
        out.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(out))
    finally:
        gmsh.finalize()
    n_tri, n_quad = counts.get(2, 0), counts.get(3, 0)
    return {
        "n_cells": n_tri + n_quad,
        "n_quads": n_quad,
        "n_tris": n_tri,
        "level": level,
        "n_cross": 2 * n_half,
        "attempt": attempt,
    }

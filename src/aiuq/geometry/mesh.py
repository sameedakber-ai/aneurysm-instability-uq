"""gmsh meshing of a 2D shape for OpenFOAM.

Three blocks:
- the straight inlet and outlet sections are structured quads graded
  geometrically towards both walls (first cell bl_first, growth about
  bl_ratio); along the vessel the cells grow geometrically from h_mid at the
  middle block to h_straight (inlet block) or out_stretch h_straight (outlet);
- the middle block (bend, neck, sac) is unstructured with uniform size h_mid:
  Delaunay triangles in the core and a quad boundary layer on the walls whose
  layers continue those of the structured blocks.
After meshing, every cell is split into quads (triangle -> 3, quad -> 4) and
the nodes of the middle block are relocated to improve quality (gmsh
optimizers). The 2D mesh is extruded by one cell by ``write_extruded_msh``;
labelled boundary edges become the OpenFOAM patches inlet, outlet, wall,
parent_ref and sac, plus front and back. Written as MSH 2.2 for ``gmshToFoam``.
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
MESH_ATTEMPTS = 6  # variants tried before a shape is reported as failing to mesh
_GMSH_LOCK = threading.Lock()  # gmsh is a process-wide singleton


def mesh_settings(cfg: Config, level: str) -> dict[str, float]:
    """Absolute mesh sizes (m) for a mesh level."""
    lv = cfg.mesh.levels[level]
    D = cfg.geometry.D
    n = int(lv.bl_layers)
    thick = lv.bl_first * D * sum(lv.bl_ratio**k for k in range(n))
    return {
        "h_mid": lv.h_mid * D,
        "h_straight": lv.h_straight * D,
        "bl_first": lv.bl_first * D,
        "bl_ratio": float(lv.bl_ratio),
        "bl_layers": n,
        "bl_thickness": thick,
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


def cross_distribution(s: dict[str, float], D: float) -> dict[str, Any]:
    """Generator cells across half the vessel (wall to centre): n_bl boundary-layer
    cells (first bl_first, growth bl_ratio, thickness t_bl), then n_core cells
    growing geometrically (ratio q_core) to about h_mid at the centre."""
    n_bl, r_bl, t_bl = int(s["bl_layers"]), float(s["bl_ratio"]), float(s["bl_thickness"])
    s_core = s["bl_first"] * r_bl**n_bl  # first core cell continues the layer growth
    n_core, q_core = stretched(0.5 * D - t_bl, s_core, max(s["h_mid"] / s_core, 1.0))
    return {"n_bl": n_bl, "r_bl": r_bl, "t_bl": t_bl, "n_core": n_core, "q_core": q_core}


def write_mesh(
    geo: Geometry,
    cfg: Config,
    level: str,
    out: Path,
    attempt: int = 0,
    variant: str | None = None,
) -> dict[str, Any]:
    """Mesh ``geo`` at ``level`` and write ``out`` (.msh, format 2.2).

    Returns mesh statistics (number of 2D cells, quads, triangles, median cell
    sizes in the sac and the parent vessel near the neck). ``variant`` names an
    entry of ``v2.mesh_variants``. Thread safe (calls are serialized).
    """
    mesh2d, stats = generate_2d(geo, cfg, level, attempt, variant)
    counts = write_extruded_msh(mesh2d, mesh_settings(cfg, level)["depth"], out)
    return {
        **stats,
        "n_cells": counts["tri"] + counts["quad"],
        "n_quads": counts["quad"],
        "n_tris": counts["tri"],
    }


def generate_2d(
    geo: Geometry, cfg: Config, level: str, attempt: int = 0, variant: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The 2D mesh (nodes, cells, labelled edges) and its statistics."""
    with _GMSH_LOCK:
        optimize = str(cfg.mesh.optimize or "") if attempt < 4 else ""
        mesh2d, stats = _write_mesh(geo, cfg, level, attempt, optimize, variant)
    return mesh2d, {**stats, **region_sizes(mesh2d, geo, cfg.geometry.D)}


def region_sizes(mesh2d: dict[str, Any], geo: Geometry, D: float) -> dict[str, float]:
    """Median cell size sqrt(area) (m) of the sac cells (beyond the neck chord)
    and of the parent-vessel cells within 2 D of the neck midpoint."""
    xy = mesh2d["xy"]
    pos = {int(t): i for i, t in enumerate(mesh2d["tags"])}
    polys = [xy[[pos[n] for n in c]] for c in mesh2d["cells"]]
    cen = np.array([P.mean(axis=0) for P in polys])
    area = np.array([abs(_shoelace(P)) for P in polys])
    mid = 0.5 * (np.asarray(geo.neck[0]) + np.asarray(geo.neck[1]))
    z = (cen - mid) @ np.asarray(geo.ez)
    near = np.linalg.norm(cen - mid, axis=1) < 2 * D
    h = np.sqrt(area)
    return {
        "h_sac_median": float(np.median(h[z > 0])),
        "h_parent_median": float(np.median(h[(z < 0) & near])),
    }


def _shoelace(P: np.ndarray) -> float:
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _write_mesh(
    geo: Geometry, cfg: Config, level: str, attempt: int, optimize: str, variant: str | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``attempt`` selects a deterministic variant used when an earlier attempt
    failed checkMesh: 0 fans at the neck corners, 1 no fans (configured
    algorithm), 2 and 3 the same with the frontal-Delaunay algorithm, 4 and 5
    as 0 and 1 without node relocation (``write_mesh``)."""
    import gmsh  # imported here: tests of the pure geometry do not need the gmsh library

    s = mesh_settings(cfg, level)
    D = cfg.geometry.D
    cd = cross_distribution(s, D)
    n_bl, r_bl, t_bl, n_core, q_core = (cd[k] for k in ("n_bl", "r_bl", "t_bl", "n_core", "q_core"))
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
                point_tags[key] = geom.addPoint(key[0], key[1], 0.0, s["h_straight"])
            return point_tags[key]

        def cross_line(p0: Any, p1: Any) -> list[int]:
            """Four curves from wall to wall: the boundary-layer cells (bl_first,
            growth bl_ratio), then core cells growing to about h_mid at the
            centre, mirrored."""
            a, b = np.asarray(p0, float), np.asarray(p1, float)
            e = (b - a) / np.linalg.norm(b - a)
            q = [a, a + t_bl * e, 0.5 * (a + b), b - t_bl * e, b]
            cs = [geom.addLine(pt(q[k]), pt(q[k + 1])) for k in range(4)]
            geom.mesh.setTransfiniteCurve(cs[0], n_bl + 1, "Progression", r_bl)
            geom.mesh.setTransfiniteCurve(cs[1], n_core + 1, "Progression", q_core)
            geom.mesh.setTransfiniteCurve(cs[2], n_core + 1, "Progression", 1.0 / q_core)
            geom.mesh.setTransfiniteCurve(cs[3], n_bl + 1, "Progression", 1.0 / r_bl)
            return cs

        loops: dict[str, list[int]] = {"inlet": [], "middle": [], "outlet": []}
        labels: dict[int, str] = {}
        middle_walls: list[int] = []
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
                    end_in = s["h_straight"] * s["in_stretch"]
                    at_iface = [
                        np.allclose(q, iface["inlet"][0]) or np.allclose(q, iface["inlet"][1])
                        for q in (prim.p0, prim.p1)
                    ]
                    if any(at_iface):
                        # grow from h_mid at the middle block to the inlet-block size
                        n, r = stretched(prim.length, s["h_mid"], end_in / s["h_mid"])
                        geom.mesh.setTransfiniteCurve(
                            cs[0], n + 1, "Progression", r if at_iface[0] else 1.0 / r
                        )
                    else:
                        n = max(2, round(prim.length / end_in))
                        geom.mesh.setTransfiniteCurve(cs[0], n + 1)
                elif pc.block == "outlet":
                    end_out = s["h_straight"] * s["out_stretch"]
                    n, r = stretched(prim.length, s["h_mid"], end_out / s["h_mid"])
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
                tags += [geom.addPoint(x, y, 0.0, s["h_mid"]) for x, y in pts[1:-1]]
                tags.append(pt(pts[-1]))
                cs = [geom.addSpline(tags)]
            else:  # pragma: no cover
                raise TypeError(type(prim))
            for c in cs:
                labels[c] = pc.label
            loops[pc.block] += cs
            if pc.block == "middle" and pc.label in WALL_LABELS:
                middle_walls += cs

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
        size = f.add("MathEval")  # uniform size over the middle block
        f.setString(size, "F", repr(s["h_mid"]))
        if variant is None:
            f.setAsBackgroundMesh(size)
        else:  # v2: size graded from the neck corners out to h_mid
            vc = cfg.v2.mesh_variants[variant]
            dist = f.add("Distance")
            f.setNumbers(dist, "PointsList", neck_pts)
            thr = f.add("Threshold")
            f.setNumber(thr, "InField", dist)
            f.setNumber(thr, "SizeMin", float(vc.size_min_factor) * s["h_mid"])
            f.setNumber(thr, "SizeMax", s["h_mid"])
            f.setNumber(thr, "DistMin", float(vc.dist_min_D) * D)
            f.setNumber(thr, "DistMax", float(vc.dist_max_D) * D)
            mn = f.add("Min")
            f.setNumbers(mn, "FieldsList", [size, thr])
            f.setAsBackgroundMesh(mn)

        bl = f.add("BoundaryLayer")
        f.setNumbers(bl, "CurvesList", middle_walls)
        f.setNumber(bl, "Size", s["bl_first"])
        f.setNumber(bl, "Ratio", r_bl)
        f.setNumber(bl, "Thickness", s["bl_thickness"])
        f.setNumber(bl, "Quads", 1)
        if attempt % 2 == 0:
            f.setNumbers(bl, "FanPointsList", neck_pts)  # sharp neck corners get fans
        f.setAsBoundaryLayer(bl)

        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        mo = cfg.mesh
        algorithm = 6 if attempt in (2, 3) else int(mo.algorithm)
        gmsh.option.setNumber("Mesh.Algorithm", algorithm)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)  # blossom
        gmsh.option.setNumber("Mesh.RecombineAll", int(bool(mo.recombine)))
        gmsh.option.setNumber("Mesh.Smoothing", 0)  # structured blocks stay exact
        gmsh.option.setNumber("Mesh.RandomSeed", 1 + attempt)

        geom.synchronize()
        gmsh.model.mesh.generate(2)
        if cfg.mesh.subdivide:  # every triangle -> 3 quads, every quad -> 4
            gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)
            gmsh.model.mesh.refine()
        if optimize:
            gmsh.model.mesh.optimize(optimize, False, 5, [(2, surfs["middle"])])
        mesh2d = _collect_2d(gmsh, list(surfs.values()), labels)
    finally:
        gmsh.finalize()
    stats = {"level": level, "n_cross": 2 * (n_bl + n_core), "attempt": attempt}
    if variant is not None:
        stats["variant"] = variant
    return mesh2d, stats


def _collect_2d(gmsh: Any, surfaces: list[int], labels: dict[int, str]) -> dict[str, Any]:
    """Nodes, 2D cells and labelled boundary edges of the current 2D mesh."""
    tags, coords, _ = gmsh.model.mesh.getNodes()
    xy = coords.reshape(-1, 3)[:, :2]
    cells: list[list[int]] = []
    for sf in surfaces:
        types, _, nodes = gmsh.model.mesh.getElements(2, sf)
        for t, nd in zip(types, nodes, strict=True):
            k = {2: 3, 3: 4}[int(t)]  # linear triangles and quads only
            cells += nd.reshape(-1, k).astype(int).tolist()
    edges: dict[str, list[list[int]]] = {}
    for curve, lab in labels.items():
        _, _, nodes = gmsh.model.mesh.getElements(1, curve)
        for nd in nodes:
            edges.setdefault(lab, []).extend(nd.reshape(-1, 2).astype(int).tolist())
    return {"tags": tags.astype(int), "xy": xy, "cells": cells, "edges": edges}


def write_extruded_msh(mesh2d: dict[str, Any], depth: float, out: Path) -> dict[str, int]:
    """Extrude a 2D mesh by one cell of ``depth`` (m) and write MSH 2.2 for
    gmshToFoam: hexahedra and prisms in the volume group "fluid", one quad per
    labelled boundary edge, and the 2D cells as the "front" (z = 0) and "back"
    (z = depth) groups. Only nodes used by cells are written. Cells are ordered
    counter-clockwise in the x-y plane so that every volume is positive."""
    tags, xy = mesh2d["tags"], mesh2d["xy"]
    pos = {int(t): i for i, t in enumerate(tags)}
    cells = []
    for c in mesh2d["cells"]:
        P = xy[[pos[n] for n in c]]
        area2 = np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1))
        cells.append(c if area2 > 0 else c[::-1])
    used = sorted({n for c in cells for n in c})
    num = {n: k + 1 for k, n in enumerate(used)}  # bottom node ids; top = id + N
    N = len(used)
    names = [*sorted(mesh2d["edges"]), "front", "back"]
    phys = {nm: k + 1 for k, nm in enumerate(names)}
    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames", str(len(names) + 1)]
    lines += [f'2 {phys[nm]} "{nm}"' for nm in names]
    lines += [f'3 {len(names) + 1} "fluid"', "$EndPhysicalNames", "$Nodes", str(2 * N)]
    for z, off in ((0.0, 0), (depth, N)):
        for n in used:
            x, y = xy[pos[n]]
            lines.append(f"{num[n] + off} {x:.12g} {y:.12g} {z:.12g}")
    lines.append("$EndNodes")
    els: list[str] = []

    def add(etype: int, ph: int, nodes: list[int]) -> None:
        els.append(f"{len(els) + 1} {etype} 2 {ph} {ph} " + " ".join(map(str, nodes)))

    for nm in sorted(mesh2d["edges"]):
        for a, b in mesh2d["edges"][nm]:
            add(3, phys[nm], [num[a], num[b], num[b] + N, num[a] + N])
    n_tri = n_quad = 0
    for c in cells:
        b = [num[n] for n in c]
        add(2 if len(c) == 3 else 3, phys["front"], b[::-1])
        add(2 if len(c) == 3 else 3, phys["back"], [v + N for v in b])
    for c in cells:
        b = [num[n] for n in c]
        if len(c) == 3:
            add(6, len(names) + 1, b + [v + N for v in b])
            n_tri += 1
        else:
            add(5, len(names) + 1, b + [v + N for v in b])
            n_quad += 1
    lines += ["$Elements", str(len(els)), *els, "$EndElements"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return {"tri": n_tri, "quad": n_quad}

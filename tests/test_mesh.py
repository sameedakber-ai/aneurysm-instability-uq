import numpy as np
import pytest

from aiuq.geometry.mesh import half_distribution, stretched, write_extruded_msh


def test_half_distribution_fills_length():
    n, r = half_distribution(2e-3, 5e-5, 1.2)
    assert 5e-5 * (r**n - 1) / (r - 1) == pytest.approx(2e-3, rel=1e-9)
    assert 1.0 < r < 1.25


def test_stretched_end_ratio():
    n, r = stretched(10e-3, 1e-3, 3.0)
    assert 1e-3 * (r**n - 1) / (r - 1) == pytest.approx(10e-3, rel=1e-9)
    assert r ** (n - 1) == pytest.approx(3.0, rel=0.25)


def _parse(path):
    txt = path.read_text().split("\n")
    names = {}
    i = txt.index("$PhysicalNames")
    for line in txt[i + 2 : txt.index("$EndPhysicalNames")]:
        _dim, tag, nm = line.split()
        names[int(tag)] = nm.strip('"')
    i = txt.index("$Nodes")
    nodes = {}
    for line in txt[i + 2 : txt.index("$EndNodes")]:
        k, x, y, z = line.split()
        nodes[int(k)] = np.array([float(x), float(y), float(z)])
    i = txt.index("$Elements")
    els = [list(map(int, line.split())) for line in txt[i + 2 : txt.index("$EndElements")]]
    return names, nodes, els


def test_extruded_writer(tmp_path):
    # one quad and one triangle sharing an edge; node 9 is unused
    mesh2d = {
        "tags": np.array([1, 2, 3, 4, 5, 9]),
        "xy": np.array([[0, 0], [1, 0], [1, 1], [0, 1], [2, 0.5], [5, 5]], float),
        "cells": [[1, 4, 3, 2], [2, 5, 3]],  # quad given clockwise on purpose
        "edges": {"wall": [[1, 2], [2, 5], [5, 3], [3, 4]], "inlet": [[4, 1]]},
    }
    out = tmp_path / "m.msh"
    counts = write_extruded_msh(mesh2d, 0.1, out)
    assert counts == {"tri": 1, "quad": 1}
    names, nodes, els = _parse(out)
    assert len(nodes) == 10  # 5 used nodes, two layers
    assert sorted(names.values()) == ["back", "fluid", "front", "inlet", "wall"]
    by_type = {}
    for e in els:
        by_type.setdefault(e[1], []).append(e)
    assert len(by_type[5]) == 1 and len(by_type[6]) == 1  # hex and prism
    # every volume positive: bottom face counter-clockwise seen from +z
    for e in by_type[5] + by_type[6]:
        k = 4 if e[1] == 5 else 3
        P = np.array([nodes[n][:2] for n in e[5 : 5 + k]])
        area2 = np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1))
        assert area2 > 0
        assert all(nodes[n][2] == pytest.approx(0.1) for n in e[5 + k :])
    inv = {v: k for k, v in names.items()}
    patch = [e for e in els if e[1] == 3 and e[3] in (inv["wall"], inv["inlet"])]
    assert len(patch) == 5

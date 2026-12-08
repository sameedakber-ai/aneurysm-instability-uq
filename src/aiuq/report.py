"""Figures and ``results/summary.json`` from the processed data (no CFD needed).

Every number in the summary is read from the processed JSON files written by
the experiment drivers; nothing is typed by hand.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aiuq.analysis import spectral
from aiuq.analysis.metrics import METRIC_LABELS, METRICS
from aiuq.config import Config
from aiuq.experiments.common import cache, paths, read_json, write_json
from aiuq.experiments.e0_verify import LEVELS, MESH_DIAG
from aiuq.geometry.shapes import ShapeParams, build_geometry, check_shape

SCOPE = "idealized 2D aneurysm models (not patient geometries; no clinical claims)"
CELL_COLORS = {"HR": "#1f4e79", "NRnum_fine": "#7fa7d1", "HRnum_coarse": "#c55a11", "NR": "#f4b183"}
CELL_LABELS = {
    "HR": "HR: low dissipation, fine",
    "NRnum_fine": "dissipative, fine",
    "HRnum_coarse": "low dissipation, coarse",
    "NR": "NR: dissipative, coarse",
}
SHORT = {
    "tawss": "TAWSS",
    "osi": "OSI",
    "lsa": "LSA",
    "max_wss": "max WSS",
    "spi": "SPI",
    "fke": "FKE",
}


def _load(path: Path) -> Any:
    return read_json(path) if path.exists() else None


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---- figure 1 -----------------------------------------------------------------------
def fig_shapes(cfg: Config, out: Path) -> None:
    """A grid of example shapes across AR and theta (SR, NR at mid values)."""
    ars = np.linspace(cfg.bounds[0, 0], cfg.bounds[0, 1], 4)
    ths = np.linspace(cfg.bounds[3, 0], cfg.bounds[3, 1], 4)
    sr, nr = 2.0, 1.0
    fig, axs = plt.subplots(4, 4, figsize=(10, 10))
    D = cfg.geometry.D
    for i, th in enumerate(ths[::-1]):
        for j, ar in enumerate(ars):
            ax = axs[i, j]
            p = ShapeParams(ar, sr, nr, th)
            geo = build_geometry(p, cfg)
            P = geo.polygon(D / 40) / D
            ok = check_shape(p, cfg)[0]
            ax.fill(P[:, 0], P[:, 1], color="#dbe5f1" if ok else "#eeeeee", lw=0)
            for pc in geo.pieces:
                Q = pc.prim.sample(D / 40) / D
                ax.plot(Q[:, 0], Q[:, 1], color="#c00000" if pc.label == "sac" else "k", lw=0.8)
            ax.set_xlim(-3, 6)
            ax.set_ylim(-2, 7)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"AR {ar:.2f}, theta {th:.0f} deg" + ("" if ok else " (invalid)"), fontsize=8
            )
    fig.suptitle(f"Shape family (SR {sr}, NR {nr}); axes in units of D; {SCOPE}", fontsize=9)
    _save(fig, out)


def fig_meshes(cfg: Config, out: Path, shape: tuple[float, ...]) -> None:
    """HR and NR meshes near the sac of one shape."""
    import tempfile

    from aiuq.geometry.mesh import write_mesh

    geo = build_geometry(ShapeParams(*shape), cfg)
    D = cfg.geometry.D
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, level, title in ((axs[0], "hr", "HR mesh"), (axs[1], "nr", "NR mesh")):
        with tempfile.TemporaryDirectory() as td:
            msh = Path(td) / "m.msh"
            st = write_mesh(geo, cfg, level, msh)
            polys = _msh_polys(msh)
        from matplotlib.collections import PolyCollection

        ax.add_collection(
            PolyCollection([p / D for p in polys], facecolor="none", edgecolor="k", lw=0.15)
        )
        c = (geo.origin + geo.ez * 0.5 * geo.depth) / D
        r = 0.5 * geo.depth / D + 1.2
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_aspect("equal")
        ax.set_title(f"{title}: {st['n_cells']} cells (whole domain)", fontsize=9)
        ax.set_xlabel("x / D")
    axs[0].set_ylabel("y / D")
    fig.suptitle(
        f"Shape AR {shape[0]}, SR {shape[1]}, NR {shape[2]}, theta {shape[3]} deg", fontsize=9
    )
    _save(fig, out)


def _msh_polys(path: Path) -> list[np.ndarray]:
    txt = path.read_text().split("\n")
    i = txt.index("$Nodes")
    n = int(txt[i + 1])
    X = {}
    for line in txt[i + 2 : i + 2 + n]:
        k, x, y, _z = line.split()
        X[int(k)] = (float(x), float(y))
    polys = []
    for line in txt[txt.index("$Elements") + 2 : txt.index("$EndElements")]:
        e = list(map(int, line.split()))
        if e[1] in (5, 6):
            k = 4 if e[1] == 5 else 3
            polys.append(np.array([X[v] for v in e[5 : 5 + k]]))
    return polys


# ---- figure 2 -----------------------------------------------------------------------
# E0 mesh-sensitivity runs (diagnostics, partly post hoc; docs/DECISIONS.md),
# defined in e0_verify.MESH_DIAG and looked up in the cache.
def mesh_sensitivity(cfg: Config) -> list[dict[str, Any]]:
    """Sac metrics of the HR runs on the three mesh levels, from the cache."""
    from aiuq.cfd.run import cache_key
    from aiuq.cfd.strategies import RunSpec

    c = cache(cfg)
    rows = []
    for shape, res in MESH_DIAG:
        for re in res:
            for lv in LEVELS:
                spec = RunSpec(shape, re, mesh_level=None if lv == "hr" else lv)
                rec = c.get(cache_key(cfg, spec))
                ok = rec is not None and rec["status"] == "ok"
                m = rec["metrics"] if ok else {}
                rows.append(
                    {
                        "shape": list(shape),
                        "re": re,
                        "level": lv,
                        "status": rec["status"] if rec is not None else "not run",
                        "n_cells": (rec.get("mesh") or {}).get("n_cells") if ok else None,
                        "spi": m.get("spi"),
                        "tawss": m.get("tawss"),
                        "f_dominant": m.get("f_dominant"),
                    }
                )
    return rows


def cycle_tawss(pilots: dict[str, Any]) -> dict[str, Any]:
    """Largest relative change of sac TAWSS between consecutive cycles, per Re,
    over the pilots (all four cycles, spin-up included)."""
    out: dict[str, Any] = {}
    for r in pilots["records"]:
        if r["status"] != "ok" or "sac_cycle_tawss_pa" not in r:
            continue
        c = np.asarray(r["sac_cycle_tawss_pa"])
        d = float(np.max(np.abs(np.diff(c[1:])) / c[1:-1]))  # from the second cycle on
        key = f"{r['spec']['re']:.0f}"
        out[key] = max(out.get(key, 0.0), d)
    return out


def fig_e0(cfg: Config, e0: dict[str, Any], out: Path) -> None:
    st = e0.get("stage12")
    pilots = e0.get("pilots")
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    axs = axs.ravel()
    if st is not None:
        hr = _womersley_full(cfg)
        if hr is not None:
            ax = axs[0]
            prof = hr["profiles"]
            idx = np.linspace(0, len(prof) - 1, 5).astype(int)
            h = 0.5 * cfg.geometry.D
            for k, i in enumerate(idx):
                p = prof[i]
                y = np.asarray(p["y"]) / h
                ax.plot(p["u_exact"], y, "-", color=f"C{k}", lw=1)
                ax.plot(
                    p["u"][::2], y[::2], "o", color=f"C{k}", ms=3, label=f"t/T = {p['t'] % 1:.2f}"
                )
            ax.set_xlabel("u (m/s)")
            ax.set_ylabel("y / (D/2)")
            ax.set_title(
                f"(a) Womersley channel, HR: velocity L2 {hr['velocity_l2'] * 100:.2f}%"
                "\nlines analytical, dots CFD",
                fontsize=9,
            )
            ax.legend(fontsize=7)
            ax = axs[1]
            ax.plot(hr["wss_exact_t"], hr["wss_exact"], "k-", lw=1, label="analytical")
            ax.plot(hr["wss_t"], hr["wss_cfd"], "C3--", lw=1, label="CFD (HR)")
            ax.set_xlabel("t / T")
            ax.set_ylabel("wall shear stress (Pa)")
            amp = max(hr["wss_amplitude_error"]) * 100
            ph = max(hr["wss_phase_error_deg"])
            ax.set_title(f"(b) WSS: max harmonic error {amp:.2f}% and {ph:.2f} deg", fontsize=9)
            ax.legend(fontsize=7)
    ax = axs[2]
    rows = e0.get("mesh") or []
    floor = 1e-6
    for k, (shape, res) in enumerate(MESH_DIAG):
        for j, re in enumerate(res):
            sel = [r for r in rows if r["shape"] == list(shape) and r["re"] == re]
            x = [LEVELS.index(r["level"]) for r in sel if r["spi"] is not None]
            y = [max(r["spi"], floor) for r in sel if r["spi"] is not None]
            ax.plot(
                x,
                y,
                "o-" if k == 0 else "s--",
                color=f"C{j if k == 0 else 3}",
                label=f"AR {shape[0]}, SR {shape[1]}, NR {shape[2]}, theta {shape[3]:.0f}; "
                f"Re {re:.0f}",
            )
    ax.axhline(float(cfg.reynolds.threshold), color="k", ls=":", lw=1)
    ax.text(0.02, float(cfg.reynolds.threshold) * 1.3, "instability threshold", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(range(3), ["coarse", "HR mesh", "fine"])
    ax.set_xlim(-0.3, 2.3)
    ax.set_ylabel("sac SPI (HR numerics)")
    ax.set_title("(c) mesh sensitivity of sac SPI (ratio 1.3 between levels)", fontsize=9)
    ax.legend(fontsize=7)
    ax = axs[3]
    if pilots is not None:
        for r in pilots["records"]:
            if r["status"] != "ok" or "sac_cycle_tawss_pa" not in r:
                continue
            re = r["spec"]["re"]
            c = np.asarray(r["sac_cycle_tawss_pa"])
            ci = {250.0: 0, 325.0: 1, 400.0: 2, 550.0: 3}.get(re, 4)
            ax.plot(np.arange(1, len(c) + 1), c / c[-1], "o-", color=f"C{ci}", lw=0.8, ms=3)
        for re, ci in ((250, 0), (325, 1), (400, 2), (550, 3)):
            ax.plot([], [], "o-", color=f"C{ci}", label=f"Re {re}")
        ax.axvspan(0.5, 2.5, color="0.92", lw=0)
        ax.text(1.0, ax.get_ylim()[1], "spin-up", fontsize=7, va="top")
        ax.set_xlabel("cycle")
        ax.set_ylabel("sac TAWSS / last-cycle value")
        ax.set_title("(d) cycle-to-cycle sac TAWSS on the 4 pilots (HR)", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle(f"E0 verification; {SCOPE}", fontsize=9)
    _save(fig, out)


def _womersley_full(cfg: Config) -> dict[str, Any] | None:
    d = paths(cfg)["processed"] / "e0"
    for f in sorted(d.glob("womersley_*.json")):
        r = read_json(f)
        if r.get("numerics") == "low_dissipation":
            return r
    return None


# ---- figure 3 -----------------------------------------------------------------------
def fig_e1_signals(cfg: Config, e1: dict[str, Any], out: Path) -> dict[str, Any] | None:
    """Probe velocity and spectra of the four cells for the HR-unstable shape
    with the highest HR SPI."""
    thr = e1["threshold"]
    rows = [r for r in e1["shapes"] if (r["cells"].get("HR") or {}).get("metrics")]
    rows = [r for r in rows if r["cells"]["HR"]["metrics"]["spi"] > thr] or rows
    if not rows:
        return None
    c = cache(cfg)
    fine = {tuple(r["shape"]): fine_key(cfg, r["shape"]) for r in rows}
    with_ref = [r for r in rows if fine[tuple(r["shape"])] is not None] or rows
    row = max(with_ref, key=lambda r: r["cells"]["HR"]["metrics"]["spi"])
    keys = {cl: v.get("key") for cl, v in row["cells"].items()}
    fig, axs = plt.subplots(2, 1, figsize=(10, 7.5))
    fc = float(cfg.metrics.spi_cutoff_hz)
    probe = len(cfg.probes.depth_fractions) * len(cfg.probes.lateral_fractions) // 2  # centre
    for cell in ("HR", "NRnum_fine", "HRnum_coarse", "NR"):
        k = keys.get(cell)
        if k is None or row["cells"][cell]["status"] != "ok":
            continue
        s = c.series(k)
        fs, T, n_spin, _n_an, _u = (float(v) for v in s["meta"])
        u = np.linalg.norm(s["u_probes"][:, probe, :], axis=-1)
        t = n_spin * T + np.arange(len(u)) / fs
        axs[0].plot(t, u, color=CELL_COLORS[cell], lw=0.7, label=CELL_LABELS[cell])
        f, P = spectral.power_spectrum(u, fs)
        spi = row["cells"][cell]["metrics"]["spi"]
        axs[1].loglog(
            f[1:],
            P[1:],
            color=CELL_COLORS[cell],
            lw=0.7,
            label=f"{CELL_LABELS[cell]}: sac SPI {spi:.3g}",
        )
    fk = fine[tuple(row["shape"])]
    if fk is not None:
        s = c.series(fk)
        fs, T, n_spin, _n_an, _u = (float(v) for v in s["meta"])
        u = np.linalg.norm(s["u_probes"][:, probe, :], axis=-1)
        t = n_spin * T + np.arange(len(u)) / fs
        spi = c.get(fk)["metrics"]["spi"]
        axs[0].plot(t, u, color="k", lw=0.6, ls="--", label="HR numerics, finer mesh (E0)")
        f, P = spectral.power_spectrum(u, fs)
        axs[1].loglog(
            f[1:], P[1:], color="k", lw=0.6, ls="--", label=f"HR numerics, finer mesh: {spi:.3g}"
        )
    lo, hi = axs[1].get_ylim()
    axs[1].set_ylim(max(lo, hi * 1e-14), hi)
    axs[1].axvline(fc, color="k", ls=":", lw=1)
    axs[1].text(fc * 1.05, axs[1].get_ylim()[1] * 0.3, f"{fc:.0f} Hz cutoff", fontsize=8)
    axs[0].set_xlabel("t (s)")
    axs[0].set_ylabel("|u| at the centre probe (m/s)")
    axs[1].set_xlabel("frequency (Hz)")
    axs[1].set_ylabel("power spectral density")
    axs[0].legend(fontsize=7, loc="upper right")
    axs[1].legend(fontsize=7, loc="lower left")
    sh = row["shape"]
    fig.suptitle(
        f"E1: shape AR {sh[0]:.2f}, SR {sh[1]:.2f}, NR {sh[2]:.2f}, theta {sh[3]:.0f} deg at "
        f"Re_mean {cfg.re:.0f}; {SCOPE}",
        fontsize=9,
    )
    _save(fig, out)
    return {"shape": sh}


def fine_key(cfg: Config, shape: list[float]) -> str | None:
    """Cache key of an ok HR-numerics run on the finer mesh at the study Re, if any."""
    from aiuq.cfd.run import cache_key
    from aiuq.cfd.strategies import RunSpec

    k = cache_key(cfg, RunSpec(tuple(shape), cfg.re, mesh_level="hr_fine"))
    rec = cache(cfg).get(k)
    return k if rec is not None and rec["status"] == "ok" else None


def fine_reference(cfg: Config, e1: dict[str, Any]) -> list[dict[str, Any]]:
    """Post hoc: E1 shapes that also have a finer-mesh HR run; sac TAWSS and SPI
    on the finer mesh next to HR and NR."""
    out = []
    c = cache(cfg)
    for r in e1["shapes"]:
        k = fine_key(cfg, r["shape"])
        if k is None:
            continue
        m = c.get(k)["metrics"]
        row = {"shape": r["shape"], "fine": {x: m[x] for x in ("tawss", "spi")}}
        for cell in ("HR", "NR"):
            cm = (r["cells"].get(cell) or {}).get("metrics")
            row[cell] = {x: cm[x] for x in ("tawss", "spi")} if cm else None
        out.append(row)
    return out


# ---- figure 4 -----------------------------------------------------------------------
def fig_e1_effects(e1: dict[str, Any], out: Path, studies: dict[str, Any] | None = None) -> None:
    """Mean |effect| of numerics and of resolution per metric, relative to the
    mean |HR value| over the shapes."""
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(METRICS))
    num, res = [], []
    for m in METRICS:
        hr = [
            abs(r["cells"]["HR"]["metrics"][m])
            for r in e1["shapes"]
            if (r["cells"].get("HR") or {}).get("metrics")
        ]
        scale = np.mean(hr) if hr else 1.0
        eff = e1["mean_abs_effects"][m]
        nk = "numerics" if eff["numerics"] is not None else "numerics_at_fine"
        rk = "resolution" if eff["resolution"] is not None else "resolution_at_dissipative"
        num.append((eff[nk] or 0) / scale)
        res.append((eff[rk] or 0) / scale)
    fixed = e1["mean_abs_effects"]["spi"]["numerics"] is None
    ax.bar(
        x - 0.18,
        num,
        0.36,
        color="#1f4e79",
        label="numerics: low dissipation vs dissipative"
        + (" (at fine resolution)" if fixed else ""),
    )
    ax.bar(
        x + 0.18,
        res,
        0.36,
        color="#c55a11",
        label="resolution: fine vs coarse" + (" (with dissipative numerics)" if fixed else ""),
    )
    if studies is not None and "runs" in studies:
        med = studies["runs"]["mesh_medium"]["metrics"]
        fin = studies["runs"]["mesh_fine"]["metrics"]
        ref = [abs(med[m] - fin[m]) / abs(fin[m]) if fin[m] else np.nan for m in METRICS]
        ax.plot(
            x, ref, "k_", ms=28, mew=2, label="HR mesh to finer mesh (E0 study shape), relative"
        )
    ax.set_xticks(x, [SHORT[m] for m in METRICS])
    ax.set_ylabel("mean |effect| / mean |HR value|")
    ax.set_yscale("log")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.set_title(f"E1: two-way effects per metric, averaged over shapes; {SCOPE}", fontsize=9)
    _save(fig, out)


# ---- figure 5 -----------------------------------------------------------------------
def fig_e2(cfg: Config, e2: dict[str, Any], out: Path) -> None:
    names = list(cfg.param_names)
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
    ax = axs[0]
    w = 0.8 / len(names)
    x = np.arange(len(METRICS))
    for j, nm in enumerate(names):
        s1 = [e2["metrics"][m]["sobol"]["S1"][j] for m in METRICS]
        st = [e2["metrics"][m]["sobol"]["ST"][j] for m in METRICS]
        ax.bar(x + (j - 1.5) * w, st, w, color=f"C{j}", alpha=0.35)
        ax.bar(x + (j - 1.5) * w, s1, w, color=f"C{j}", label=nm)
    ax.set_xticks(x, [SHORT[m] for m in METRICS])
    ax.set_ylabel("Sobol index (solid S1, light ST)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("E2: variance shares of the shape parameters (surrogates)", fontsize=9)
    ax = axs[1]
    for k, m in enumerate(METRICS):
        r2 = e2["metrics"][m]["holdout_r2"]
        mi = e2["metrics"][m]["mi"]["joint"]
        ax.errorbar(mi["mi"], r2, fmt="o", color=f"C{k}", label=SHORT[m])
        ax.plot([mi["null_q95"]], [r2], "|", color=f"C{k}", ms=10)
    ax.set_xlabel("mutual information with (AR, SR, NR, theta) (nats); bar: null 95%")
    ax.set_ylabel("holdout R2 of the surrogate")
    ax.axhline(0, color="k", lw=0.5)
    ax.legend(fontsize=8)
    ax.set_title("E2: information shared with shape against predictability", fontsize=9)
    fig.suptitle(f"HR strategy at Re_mean {cfg.re:.0f}; {SCOPE}", fontsize=9)
    _save(fig, out)


# ---- figure 6 -----------------------------------------------------------------------
def fig_e3(cfg: Config, e3: dict[str, Any], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, m in enumerate(METRICS):
        r = [b["metrics"][m]["ratio"] for b in e3["bases"] if b["metrics"][m]["ratio"] is not None]
        r = np.clip(np.asarray(r, float), 1e-3, 1e3)
        xs = k + np.linspace(-0.2, 0.2, len(r)) if len(r) > 1 else np.full(len(r), k)
        ax.plot(xs, r, "o", color="#1f4e79", ms=5)
        if len(r):
            ax.plot([k - 0.3, k + 0.3], [np.median(r)] * 2, "k-", lw=1.5)
    ax.axhline(1.0, color="#c00000", lw=1, ls="--")
    ax.set_yscale("log")
    ax.set_xticks(range(len(METRICS)), [SHORT[m] for m in METRICS])
    ax.set_ylabel("|HR - NR| / geometric 90% width")
    ax.set_title(
        "E3: solver effect against segmentation-level geometric spread (dots: base shapes, "
        f"bar: median)\nabove 1: the solver strategy matters more; {SCOPE}",
        fontsize=9,
    )
    _save(fig, out)


# ---- summary ----------------------------------------------------------------------
def _gate(value: float | None, target: float, kind: str = "lt") -> dict[str, Any]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return {"value": None, "target": target, "pass": False}
    ok = value < target if kind == "lt" else value >= target
    return {"value": value, "target": target, "pass": bool(ok)}


def build_summary(cfg: Config) -> dict[str, Any]:
    p = paths(cfg)["processed"]
    t = cfg.targets
    st = _load(p / "e0" / "stage12.json")
    pil = _load(p / "e0" / "pilots.json")
    studies = _load(p / "e0" / "studies.json")
    e1 = _load(p / "e1" / "summary.json")
    e2 = _load(p / "e2" / "summary.json")
    e3 = _load(p / "e3" / "summary.json")
    gates: dict[str, Any] = {}
    if st is not None:
        hr = st["hr"]
        gates["E0 Womersley velocity L2 (HR)"] = _gate(
            hr["velocity_l2"], t.e0.womersley_velocity_l2
        )
        gates["E0 Womersley WSS amplitude (HR, harmonics 1-3)"] = _gate(
            max(hr["wss_amplitude_error"]), t.e0.womersley_wss_amplitude
        )
        gates["E0 Womersley WSS phase deg (HR)"] = _gate(
            max(hr["wss_phase_error_deg"]), t.e0.womersley_wss_phase_deg
        )
        gates["E0 SPI on synthetic signals"] = _gate(
            st["spi"]["max_error"], t.e0.spi_synthetic_error
        )
    if studies is not None and "checks" in studies:
        names = {
            "mesh_tawss": "E0 mesh study: sac TAWSS, medium to fine",
            "mesh_spi": "E0 mesh study: sac SPI, medium to fine",
            "mesh_frequency": "E0 mesh study: dominant frequency, medium to fine",
            "dt_tawss": "E0 time-step study: sac TAWSS",
            "dt_spi": "E0 time-step study: sac SPI",
            "cycle_tawss": "E0 cycle-to-cycle sac TAWSS (pilots at the study Re)",
            "mass_balance": "E0 mass balance, worst run",
            "outlet_length": "E0 outlet length: sac metrics",
        }
        for k, nm in names.items():
            c = studies["checks"][k]
            gates[nm] = _gate(c["value"], c["target"])
        if "cycle_tawss_spinup_pair" in studies:
            gates["E0 cycle-to-cycle sac TAWSS (pilots at the study Re)"]["spinup_pair"] = studies[
                "cycle_tawss_spinup_pair"
            ]
    if e2 is not None:
        g = t.e2
        gates["E2 holdout R2 TAWSS"] = _gate(e2["metrics"]["tawss"]["holdout_r2"], g.r2_tawss, "ge")
        gates["E2 holdout R2 OSI"] = _gate(e2["metrics"]["osi"]["holdout_r2"], g.r2_osi, "ge")
        gates["E2 holdout R2 LSA"] = _gate(e2["metrics"]["lsa"]["holdout_r2"], g.r2_lsa, "ge")
        cov = e2["metrics"]["tawss"]["holdout_coverage"]
        gates["E2 90% interval coverage TAWSS"] = {
            "value": cov,
            "target": [g.coverage_low, g.coverage_high],
            "pass": bool(g.coverage_low <= cov <= g.coverage_high),
        }
    if e3 is not None:
        fc = e3["fresh_check"]
        gates["E3 fresh HR runs inside the 95% TAWSS interval"] = {
            "value": fc["n_inside_95"],
            "of": fc["n_runs"],
            "target": int(t.e3.inside_95_min),
            "pass": bool(fc["pass"]),
        }
    out: dict[str, Any] = {
        "scope": SCOPE,
        "re_mean": cfg.reynolds.frozen,
        "womersley_alpha": cfg.womersley,
        "instability_threshold_spi": cfg.reynolds.threshold,
        "gates": gates,
    }
    if pil is not None:
        out["pilots"] = {
            "threshold": pil["threshold"],
            "selection": pil["selection"],
            "spi": [
                {"shape": r["spec"]["shape"], "re": r["spec"]["re"], "spi": r["metrics"]["spi"]}
                for r in pil["records"]
                if r["status"] == "ok"
            ],
            "max_cycle_tawss_change_by_re": cycle_tawss(pil),
        }
    if studies is not None:
        out["e0_studies"] = {
            "base": studies["base"],
            "runs": {
                k: {x: (r.get("metrics") or {}).get(x) for x in ("tawss", "spi", "f_dominant")}
                | {"status": r["status"], "fallback_of": r.get("fallback_of")}
                for k, r in studies["runs"].items()
            },
        }
    out["e0_mesh_sensitivity"] = mesh_sensitivity(cfg)
    if e1 is not None:
        out["e1"] = {
            k: e1[k]
            for k in (
                "n_hr_unstable",
                "n_nr_unstable",
                "n_hr_unstable_flagged_by_nr",
                "median_spi_ratio_nr_hr",
                "H1",
                "H3",
                "mean_abs_effects",
                "wall_time_s",
            )
        }
        out["e1"]["H2"] = {k: v for k, v in e1["H2"].items() if k != "rel_diffs"}
        out["e1"]["n_shapes"] = len(e1["shapes"])
        out["e1"]["H2"]["rel_diffs"] = e1["H2"]["rel_diffs"]
        out["e1"]["cells_ok"] = {
            cell: sum(1 for r in e1["shapes"] if (r["cells"].get(cell) or {}).get("status") == "ok")
            for cell in CELL_LABELS
        }
        out["e1"]["shapes"] = [
            {
                "shape": r["shape"],
                **{
                    cell: {x: r["cells"][cell]["metrics"][x] for x in METRICS}
                    for cell in CELL_LABELS
                    if (r["cells"].get(cell) or {}).get("metrics")
                },
            }
            for r in e1["shapes"]
        ]
        out["e1_fine_reference_post_hoc"] = fine_reference(cfg, e1)
    if e2 is not None:
        out["e2"] = {
            m: {
                "holdout_r2": v["holdout_r2"],
                "holdout_coverage90": v["holdout_coverage"],
                "S1": dict(zip(cfg.param_names, v["sobol"]["S1"], strict=True)),
                "ST": dict(zip(cfg.param_names, v["sobol"]["ST"], strict=True)),
                "mi_joint_nats": v["mi"]["joint"]["mi"],
                "mi_joint_p": v["mi"]["joint"]["p_value"],
                "mi_AR_nats": v["mi"]["AR"]["mi"],
                "mi_SR_nats": v["mi"]["SR"]["mi"],
            }
            for m, v in e2["metrics"].items()
        }
        out["e2_flag"] = {k: v for k, v in e2["flag"].items() if not k.endswith("_p")}
    if e3 is not None:
        out["e3"] = e3["summary"]
    out["metric_labels"] = METRIC_LABELS
    return out


def make_report(cfg: Config) -> dict[str, Any]:
    pp = paths(cfg)
    figs = pp["figures"]
    p = pp["processed"]
    fig_shapes(cfg, figs / "fig1a_shape_family.png")
    fig_meshes(cfg, figs / "fig1b_meshes.png", tuple(cfg.verification.pilots[1]))
    e0 = {
        "stage12": _load(p / "e0" / "stage12.json"),
        "pilots": _load(p / "e0" / "pilots.json"),
        "mesh": mesh_sensitivity(cfg),
    }
    fig_e0(cfg, e0, figs / "fig2_e0_verification.png")
    e1 = _load(p / "e1" / "summary.json")
    if e1 is not None:
        fig_e1_signals(cfg, e1, figs / "fig3_e1_signals.png")
        fig_e1_effects(e1, figs / "fig4_e1_effects.png", _load(p / "e0" / "studies.json"))
    e2 = _load(p / "e2" / "summary.json")
    if e2 is not None:
        fig_e2(cfg, e2, figs / "fig5_e2_sensitivity.png")
    e3 = _load(p / "e3" / "summary.json")
    if e3 is not None:
        fig_e3(cfg, e3, figs / "fig6_e3_budget.png")
    summary = build_summary(cfg)
    from aiuq.report_v2 import make_v2_report

    summary["v2"] = make_v2_report(cfg, summary, e0["mesh"])
    write_json(pp["results"] / "summary.json", summary)
    return summary

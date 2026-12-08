"""Print the Markdown tables of docs/RESULTS_SUMMARY.md from results/summary.json.

The tables are generated, not typed: run this after ``make report`` and paste
the output into the results regions of docs/RESULTS_SUMMARY.md (the document
check then confirms every number).

Usage: uv run python scripts/results_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("tawss", "osi", "lsa", "max_wss", "spi", "fke")
CELLS = {
    "HR": "HR",
    "NRnum_fine": "upwind, HR mesh",
    "NR": "NR",
}


def fmt(x: float | None) -> str:
    """Three significant digits; e-notation below 0.01."""
    if x is None:
        return "-"
    if x != 0 and abs(x) < 0.01:
        return f"{x:.2e}".replace("e-0", "e-")
    return f"{x:.3g}"


def shape(s: list[float]) -> str:
    return f"{s[0]:.3g}, {s[1]:.3g}, {s[2]:.3g}, {s[3]:.3g}"


def main() -> None:
    d = json.loads((ROOT / "results" / "summary.json").read_text())
    print("Pilot sac SPI (HR mesh)\n")
    print("| shape (AR, SR, NR, theta) | Re_mean | sac SPI |")
    print("|---|---|---|")
    for p in d["pilots"]["spi"]:
        print(f"| {shape(p['shape'])} | {p['re']:.0f} | {fmt(p['spi'])} |")
    print("\nLargest change of sac TAWSS between consecutive cycles (from cycle 2 on)\n")
    print("| Re_mean | change |")
    print("|---|---|")
    for re, v in d["pilots"]["max_cycle_tawss_change_by_re"].items():
        print(f"| {re} | {100 * v:.2g}% |")
    print("\nMesh sensitivity (HR numerics)\n")
    print("| shape | Re_mean | mesh | cells | sac SPI | sac TAWSS |")
    print("|---|---|---|---|---|---|")
    for r in d["e0_mesh_sensitivity"]:
        if r["status"] != "ok":
            continue
        print(
            f"| {shape(r['shape'])} | {r['re']:.0f} | {r['level']} | {r['n_cells']} | "
            f"{fmt(r['spi'])} | {fmt(r['tawss'])} |"
        )
    e1 = d["e1"]
    print("\nE1 per shape: sac TAWSS / parent TAWSS and sac SPI\n")
    head = " | ".join(f"TAWSS {c} | SPI {c}" for c in CELLS.values())
    print(f"| shape | {head} |")
    print("|---|" + "---|" * (2 * len(CELLS)))
    for r in e1["shapes"]:
        vals = " | ".join(
            f"{fmt(r[c]['tawss'])} | {fmt(r[c]['spi'])}" if c in r else "- | -" for c in CELLS
        )
        print(f"| {shape(r['shape'])} | {vals} |")
    print("\nE1 mean absolute effects over the shapes (fixed-level contrasts)\n")
    print("| metric | numerics, at fine resolution | resolution, with dissipative numerics |")
    print("|---|---|---|")
    for m in METRICS:
        e = e1["mean_abs_effects"][m]
        print(
            f"| {d['metric_labels'][m]} | {fmt(e['numerics_at_fine'])} | "
            f"{fmt(e['resolution_at_dissipative'])} |"
        )
    print("\nE1 median wall time per run (s)\n")
    print("| cell | median | runs |")
    print("|---|---|---|")
    for c, v in e1["wall_time_s"].items():
        print(f"| {c} | {v['median']:.0f} | {v['n']} |")


if __name__ == "__main__":
    main()

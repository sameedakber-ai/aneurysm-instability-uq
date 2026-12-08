# Walkthrough

A guided path through the code, in the order a run happens. Read it with the
files open. All results are for idealized 2D aneurysm models. Start with
`docs/RESULTS_SUMMARY.md` for what was found and `docs/DECISIONS.md` for why
the study changed course.

## 1. Configuration: `configs/default.yaml`, `src/aiuq/config.py`

Every number lives in the YAML file: geometry box, fluid, waveform, Reynolds
candidates, mesh levels, solver strategies, protocol, probes, metric settings,
verification cases, targets and designs. `load_config` returns a read-only
view with attribute access (`cfg.geometry.D`). Three derived quantities are
methods: `cfg.u_mean(re)` (U_mean = Re mu / (rho D)), `cfg.womersley`
(alpha) and `cfg.re`, which raises until E0 has frozen the Reynolds number.
The `targets` block holds the pre-registered gates and hypotheses; its
`frozen` flag and the freezing commit are recorded in `docs/DECISIONS.md`.

## 2. Shape: `src/aiuq/geometry/shapes.py`

`build_geometry(ShapeParams(AR, SR, NR, theta), cfg)` returns the closed
boundary as labelled pieces (inlet, wall, parent_ref, sac, outlet), each a
line, arc or polyline, plus the sac frame (neck points, origin, unit vectors
ez and ex, ellipse semi-axes). Read it in this order:

1. the outer wall chain (inlet straight, bend arc, outlet straight);
2. the bisection that places the two neck points symmetrically about the
   middle of the bend so that their chord equals w = NR D;
3. the truncated ellipse (the formulas for b and z_c make it pass through
   both neck points and reach the depth h = AR w);
4. the split of the straights at the block interfaces.

`check_shape` holds the validity rule. `measured_params` re-measures AR, SR
and NR from the boundary; `tests/test_shapes.py` checks that they round-trip.

## 3. Mesh: `src/aiuq/geometry/mesh.py`

`write_mesh` builds a gmsh geometry from the pieces: three surfaces (inlet,
middle, outlet). The two straight blocks are transfinite (structured): each
cross-line from wall to wall is four curves (`cross_distribution`): boundary
layer cells, then core cells growing to the middle-block size. The middle
block gets a uniform size field and a `BoundaryLayer` field (quads on the
walls, fans at the neck corners). After `generate(2)`, `refine()` with
subdivision splits every cell into quads, and `optimize("Relocate2D")` moves
middle-block nodes. `write_extruded_msh` then writes the 3D mesh by hand:
each 2D cell becomes a hexahedron or prism one cell deep, each labelled
boundary edge a quad patch face, and the 2D cells the front and back faces.
`tests/test_mesh.py` checks the writer on a two-cell mesh.

## 4. Case and run: `src/aiuq/cfd/`

- `strategies.py`: a `RunSpec` (shape, Re, numerics, resolution and study
  overrides) and `strategy_settings`, which turns the configuration into
  schemes, mesh level and time-step rules. `CELLS` names the four cells of
  the 2 x 2 design.
- `case.py`: renders the Jinja templates in `cases/aneurysm/` (`0/U` holds
  the coded Womersley inlet; `system/controlDict` the function objects for
  WSS, its time averages, fluxes and probes), meshes, runs `gmshToFoam` and
  `checkMesh`, and retries mesh variants if `checkMesh` fails.
- `run.py`: `cache_key` hashes everything that defines a run. `run_case`
  either returns the cached record or runs one `foamRun` per cycle, reads the
  per-cycle WSS averages, resamples the probe series to a uniform grid,
  checks mass balance and divergence, stores the processed series, computes
  the metrics and deletes the raw case.
- `parse.py`: readers for OpenFOAM ASCII fields, function-object outputs and
  logs.

`src/aiuq/runner.py` runs specs on a thread pool (2 workers) and repeats a
diverged HR run with the fallback convection scheme. `src/aiuq/cache.py`
stores records as JSON plus compressed arrays under `data/processed/runs/`.

## 5. Metrics: `src/aiuq/analysis/`

- `womersley.py`: the analytical planar Womersley solution (profile, wall
  shear stress and pressure gradient per harmonic). Used for the inlet, for
  E0 and in `tests/test_womersley.py` (Poiseuille limit, flow rate).
- `wss.py`: TAWSS and OSI per face from per-cycle means, length-weighted
  averages, the low-shear fraction.
- `spectral.py`: periodogram, SPI, dominant frequency.
- `cycles.py`: uniform resampling, phase averaging and the fluctuating
  kinetic energy.
- `metrics.py`: assembles the six sac metrics from a run's stored series.

## 6. Experiments: `src/aiuq/experiments/`, `src/aiuq/cli.py`

Each stage is a command (`uv run aiuq <command>`, see the Makefile):

- `womersley`, `pilots`, `studies`, `diagnostics` (`e0_verify.py`): the
  channel check, the synthetic SPI check, the Re pilots with the threshold and
  Re rules (and the post-hoc override in `reynolds.override`), the convergence
  studies, and the mesh diagnostics at several Re.
- `e1` (`e1_solver_gap.py`): shape selection, the 2 x 2 runs, the per-shape
  two-way effects and H1 to H3.
- `e2` (`e2_geometry.py`): designs, HR runs, surrogate gates, Sobol indices,
  mutual information, instability classification.
- `e3` (`e3_budget.py`): base-shape rule, NR runs, perturbation spread through
  the surrogates, ratios and the fresh HR check.

E2 and E3 were not run for the reported results (`docs/DECISIONS.md`); their
code is tested and kept for a verified setup.

v2 (`v2.py`; `make v2`) adds three commands. Every v2 run goes through
`run_budgeted`, which starts a run only while the v2 wall time in
`data/processed/v2/ledger.json` is below the cap.

- `v2-v1`: the Re_mean 400 reruns of shape A (HR mesh, neck-graded mesh, LUST)
  with snapshots, mesh quality near the neck, wavelength, Strouhal numbers and
  the verdict.
- `v2-mesh`: the Re_mean 550 mesh, time-step and outlet runs with 10 analysed
  cycles, level differences with z-scores, the level choice, and the upwind
  sweep and viscosity ladder (`sweep_analysis`, post hoc).
- `v2-e1`: E1 on the chosen level with standard errors (H1 to H3).

Each writes a JSON summary to `data/processed/<stage>/`.

## 7. Surrogates and statistics: `src/aiuq/surrogates/`, `src/aiuq/design.py`

v2 statistics are in `src/aiuq/analysis/`: `stats.py` (batch means, differences
with z-scores, Richardson), `meshq.py` (mesh quality), `fluct.py` (fluctuation
wavelength) and `metrics.cycle_metrics` (per-cycle metrics);
`tests/test_v2_analysis.py` and `tests/test_v2_driver.py` check them.


Tools serving the hemodynamic question. `gp.py` wraps scikit-learn's Gaussian
process with box scaling and an optional log transform; `sensitivity.py` calls
SALib for Sobol indices; `information.py` implements the KSG estimator with a
permutation null; `budget.py` draws the shape perturbations and computes
interval widths; `design.py` builds the maximin designs.
`tests/test_surrogates.py` checks each on problems with known answers.

## 8. Report: `src/aiuq/report.py`, `scripts/check_docs.py`

`uv run aiuq report` draws the figures into `results/figures/` and writes
`results/summary.json` (gates and headline numbers) from the processed JSON
files and the stored run records only; `report_v2.py` adds the v2 figures
(5 to 8) and the `v2` block (v1 gates with v2 values, new checks). `scripts/results_tables.py` prints the
tables of `docs/RESULTS_SUMMARY.md` from the summary. `scripts/check_docs.py`
checks that every result number in the
README and `docs/RESULTS_SUMMARY.md` appears in `results/summary.json`, and
the content rules.

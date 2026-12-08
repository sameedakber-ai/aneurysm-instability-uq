# Methods

All values below are read from `configs/default.yaml`; this page states the
definitions. Every result is for **idealized 2D** aneurysm models. Deviations
from the original plan are listed in `docs/DECISIONS.md`.

## 1. Geometry

A planar vessel of width D = 4 mm: a straight inlet of 10 D, a circular bend
of centreline radius 2 D through the angle theta, and a straight outlet of
15 D. A sac sits on the outer wall at the middle of the bend (for theta = 0, a
side-wall sac on a straight vessel). Four parameters define a shape:

| parameter | meaning | range |
|---|---|---|
| AR | aspect ratio, sac depth h / neck width w | 0.8 to 2.5 |
| SR | size ratio, maximum sac width W / D | 1.0 to 3.0 |
| NR | neck ratio, w / D | 0.6 to 1.5 |
| theta | bend angle (degrees) | 0 to 90 |

The neck is the chord of width w between two points on the outer wall, placed
symmetrically in arclength about the middle of the bend. The sac wall is a
truncated ellipse in a frame with x along the chord and z normal to it: lateral
semi-axis a = W / 2, and normal semi-axis b and centre height z_c chosen so
that the ellipse passes through both neck points and reaches the depth h:
b = h / (1 + sqrt(1 - (w/W)^2)), z_c = b sqrt(1 - (w/W)^2). A shape is
**valid** if SR >= NR, the solid wedge between the parent wall and the sac
wall at each neck corner is at least 15 degrees, and the boundary does not
self-intersect.

## 2. Flow problem

Incompressible Newtonian flow, density rho = 1050 kg/m^3, dynamic viscosity
mu = 3.5e-3 Pa s, rigid walls, no slip. The 2D domain is one cell deep with
`empty` front and back faces.

- **Reynolds number** Re_mean = rho U_mean D / mu, with U_mean the
  cycle-averaged mean inlet velocity. The value used is set in E0 (Section 6).
- **Womersley number** alpha = (D/2) (omega rho / mu)^(1/2) with
  omega = 2 pi / T and period T = 1 s, so alpha = 2.75.
- **Inflow.** A representative waveform (not patient-specific): flow rate per
  unit depth Q(t) = U_mean D (1 + sum_{n=1..8} [a_n cos(n omega t) +
  b_n sin(n omega t)]), coefficients in `waveform`; peak-to-mean ratio 2.50,
  no reverse flow. The inlet profile is the analytical planar Womersley
  profile of each harmonic, evaluated at every inlet face and time step. The
  inflow is ramped from rest by a half-cosine over the first 0.1 s.
- **Outlet.** Fixed pressure; velocity zero-gradient for outflow and zero for
  inflow (`inletOutlet`).

## 3. Mesh

gmsh (Python API) meshes the 2D domain in three blocks. The straight inlet
section (up to 2 D before the bend) and outlet section (from 3 D after the
bend) are structured quads graded geometrically towards both walls; along the
vessel their cells grow from the middle-block size at the block interface.
The middle block (bend, neck and sac) has a uniform size: Delaunay triangles
in the core and a quad boundary layer on the walls, with fans of cells at the
two sharp neck corners. Every cell is then split into quads (a triangle into
three, a quad into four), so the final mesh has only quadrilaterals, and the
middle-block nodes are relocated to improve cell quality. The 2D mesh is
extruded by one cell and converted with `gmshToFoam`. The levels (sizes as
fractions of D) are in `mesh.levels`; HR has about 4 times as many cells as
NR.

## 4. Solver strategies

OpenFOAM 12, `foamRun -solver incompressibleFluid`, laminar, PISO with two
pressure correctors (one outer iteration). Pressure: GAMG.

| | HR (high resolution, minimally dissipative) | NR (normal resolution, dissipative) |
|---|---|---|
| convection | `Gauss linear` (second order, central; fallback `Gauss LUST grad(U)` if a run diverges, logged) | `bounded Gauss upwind` (first order) |
| time scheme | `backward` (second order) | `Euler` (first order) |
| mesh | `hr` level | `nr` level |
| time step | adaptive: Courant number at most 0.5 everywhere and at all times, and at most T / 10,000 | fixed T / 1,000 |

Central differencing adds no numerical diffusion to the convection term;
first-order upwinding adds a numerical viscosity of about |u| h / 2 per cell,
which damps velocity fluctuations at the grid scale and above. E1 crosses the
two factors in a 2 x 2 design: numerics {low dissipation, dissipative} x
resolution {fine (HR mesh and time step), coarse (NR mesh and time step)}.

**Run protocol.** Two spin-up cycles, then two analysed cycles (reduced from
three for the budget; see DECISIONS). All metrics use the analysed cycles.

## 5. Metrics

Wall shear stress (WSS) is the wall-tangential traction per unit area, Pa. For
each wall face, the time average over each analysed cycle of the WSS vector
and of its magnitude are accumulated by OpenFOAM (`fieldAverage`).

- **TAWSS** (time-averaged WSS magnitude), sac-averaged (length-weighted over
  the sac wall faces) and normalized by the parent-vessel TAWSS: the
  length-weighted mean over both walls of the inlet straight between 7 D and
  3 D before the bend.
- **OSI** (oscillatory shear index) per face,
  OSI = (1 - |mean WSS vector| / mean |WSS|) / 2, then sac-averaged.
- **LSA** (low-shear area): fraction of the sac wall length with TAWSS below
  0.10 of the parent TAWSS.
- **Maximum sac TAWSS**, normalized by the parent TAWSS.
- **SPI** (spectral power index, Khan et al. 2017). Probes: 25 points in the
  sac on a grid in the sac frame, at depth fractions z/h = 0.15, 0.32, 0.50,
  0.68 and 0.85 above the neck chord, and at each depth at lateral fractions
  -0.6, -0.3, 0, 0.3 and 0.6 of the local half-width. The grid scales with
  each sac, so probes sample the same relative regions of every shape. The
  velocity is recorded at every time step and resampled linearly to a uniform
  2 kHz grid over the analysed cycles. For the velocity magnitude at each
  probe, SPI = (power above 25 Hz) / (power above 0 Hz), from the
  periodogram over the whole analysed window (a whole number of cycles, so
  the waveform harmonics fall on frequency bins). The sac SPI is the mean over
  the probes. The 25 Hz cutoff follows Khan et al. (2017); the waveform
  harmonics hold their power below it.
- **Fluctuating kinetic energy** (FKE). Velocity is split into its phase
  average over the analysed cycles and the cycle-to-cycle fluctuation
  u' = u - <u>. FKE = mean over time and probes of |u'|^2 / 2, multiplied by
  N / (N - 1) for N cycles (unbiased variance), normalized by U_mean^2.
- **Instability flag.** Sac SPI above a threshold set from the E0 pilots and
  frozen before E1.
- **Dominant fluctuation frequency** (E0 mesh study only): the frequency above
  25 Hz with the largest probe-averaged power.

## 6. Experiments

**E0 verification.**
1. Planar Womersley channel (cyclic, one cell long in the flow direction, the
   wall-normal resolution of the strategy's mesh, driven by the analytical
   pressure gradient): velocity relative L2 error over the last cycle, and
   amplitude and phase of the first three WSS harmonics.
2. SPI code on synthetic signals with known spectra, sampled on an irregular
   time grid and passed through the same resampling.
3. Re pilots: HR on 4 pilot shapes at Re_mean 250, 325, 400 and 550 (325
   added after the first grid). Threshold: the geometric midpoint of the
   largest gap in log10 SPI over all pilot runs, and at least 1e-3. Re: the
   lowest candidate with 1 to 3 of the 4 pilots above the threshold. This rule
   gave 325; after the mesh study at 325 failed (the instability was absent on
   the finer mesh), Re_mean was set to 550 post hoc, where the instability is
   present on the finer mesh (`docs/DECISIONS.md`).
4. At the selected Re, on the pilot with the highest SPI: a mesh study
   (levels `hr_coarse`, `hr`, `hr_fine`, ratio 1.3 in every size), a time-step
   study (half the HR step limits), and a longer outlet (20 D). On the stable
   pilots at the selected Re (all pilots there if none is stable): the change
   of sac TAWSS from the last spin-up cycle to the first analysed cycle. On all
   pilot and study runs: the worst inlet-outlet mass imbalance.

**E1 solver gap.** 6 shapes: the 4 pilots and 2 by greedy maximin distance in
the unit box from a fixed-seed sample of valid shapes, with a replacement rule
if fewer than 3 are unstable under HR. All 4 cells of the 2 x 2 design per
shape. Per shape and metric, the numerics effect is the mean over resolutions
of (low dissipation - dissipative), the resolution effect the mean over
numerics of (fine - coarse), and the interaction half the difference of the
numerics contrasts. Effects are then averaged (in absolute value) over the
shapes. Hypotheses H1 to H3 are in `configs/default.yaml` (`targets.e1`). The
low-dissipation numerics diverged on the NR mesh with the NR time step for
every shape (also with the fallback scheme), so the effects are reported as
fixed-level contrasts: numerics at fine resolution (HR against upwind on the
HR mesh and time step) and resolution with dissipative numerics (upwind on the
HR mesh against NR).

**E2 and E3 were not run** (`docs/DECISIONS.md`: the E0 gates failed at the
study Re, and HR metrics changed by up to 20% between cycles). Their design is
kept here and in the code for a later, verified setup.

**E2 geometry sensitivity (HR only), not run.** 20 training shapes (maximin Latin
hypercube of valid shapes, fixed seed) and 6 held-out shapes (a separate
maximin design kept away from the training points). The holdout shapes are
never used for fitting.
- *Surrogates* (tools): one Gaussian process per metric, constant times an
  anisotropic Matern 5/2 kernel plus white noise, hyperparameters by maximum
  marginal likelihood. Inputs are scaled with the fixed parameter box.
  TAWSS, maximum WSS, SPI and FKE are fitted in log space.
- *Gates*: holdout R^2 and the fraction of holdout values inside the 90%
  predictive interval.
- *Sobol indices*: first-order and total, from the surrogate median over the
  whole box (Saltelli sampling, SALib), with bootstrap 95% intervals. The
  fraction of the Sobol sample that is a valid shape is reported, because the
  surrogate is used outside the valid region there.
- *Mutual information*: Kraskov-Stoegbauer-Grassberger estimator 1 (k = 4)
  after a rank (copula) transform, between each metric and the 4 parameters
  jointly and each parameter alone, over the 26 HR shapes. Significance: 500
  permutations of the metric.
- *Instability*: a Gaussian-process classifier on the flag, and the probability
  that SPI exceeds the threshold from the SPI surrogate, each scored on the
  holdout.

**E3 uncertainty budget, not run.** 6 base shapes from the E2 training set, 3 unstable
and 3 stable (in each class, the shape nearest the box centre, then greedy
maximin). Geometric uncertainty (assumed sizes): independent Gaussian
perturbations with standard deviation 5% of AR, SR and NR and 3 degrees of
theta; 2,000 valid samples per base, each propagated through the surrogate
with one predictive draw, so the surrogate's own uncertainty is included. The
geometric spread is the width of the central 90% interval. The solver effect
is |HR - NR| at the base shape. Their ratio above 1 means that the solver
strategy matters more than the assumed geometric uncertainty for that metric
and shape. Check: 1 fresh HR run at a perturbed shape per base; at least 5 of
6 must fall inside the surrogate's 95% interval for TAWSS.

## 7. v2: verification of the HR solution

The v2 plan, rules and budget are in `docs/DECISIONS.md` ("v2 plan"); the
settings are under `v2:` in `configs/default.yaml`.

**Statistics.** The flows at the study Re are not periodic, so each metric is
computed per analysed cycle (`analysis/metrics.cycle_metrics`; the mean of the
per-cycle FKE equals the whole-window FKE). The reported value is the mean over
cycles with a batch-means standard error, SE = s / sqrt(n), one cycle per batch,
s the sample standard deviation (`analysis/stats.py`). The lag-1
autocorrelation of the cycle values is reported; a clearly positive value means
SE is too small. Two runs differ by d with SE_d = sqrt(SE_1^2 + SE_2^2) and
z = d / SE_d; |z| > 2 is "resolved". Richardson extrapolation (constant
refinement ratio 1.3) is used only for monotone, shrinking changes.

**Mesh quality** (`analysis/meshq.py`), per internal edge: non-orthogonality
(angle between the centroid-to-centroid vector and the edge normal), skewness
(distance from the edge midpoint to where the centroid line crosses the edge,
over the centroid distance), size jump (ratio of sqrt(area) of the two cells);
per cell, aspect ratio (longest over shortest edge). Reported near the neck
(cells within 0.5 D of a neck corner) and overall.

**Neck-graded mesh** (`neck_graded`): in the unstructured middle block the
target size grows linearly from 0.3 h_mid at 0.15 D from the neck corners to
h_mid at 0.6 D, and is h_mid elsewhere.

**Snapshots and wavelength** (`analysis/fluct.py`). After the analysed cycles
the run continues into one extra cycle and writes the velocity every 2.5 ms
from t/T = 0.15 to 0.40; the cells within 1.5 D of the neck midpoint are kept.
The fluctuation is the velocity minus its centred moving average over 40 ms
(1 / 25 Hz, the SPI cut-off). For a plane wave of wavenumber k with random
orientation, neighbouring cells at spacing h satisfy
E[(u_i - u_j)^2] / E[u^2] = 2 (1 - J0(k h)); the measured ratio over all
neighbour pairs in the region where the r.m.s. fluctuation exceeds 10% of its
maximum gives k h and the wavelength in cells, 2 pi / (k h). Grid-scale
(odd-even) content returns about 2.6 cells; known-answer tests recover 8, 12
and 20 cells within 15%.

**Strouhal number.** St = f w / U_peak with f the dominant sac-probe frequency
above 25 Hz, w = NR D the neck width and U_peak the bulk inlet velocity at
peak flow (U_mean times the peak of Q / Q_mean, 2.50).

**Numerical viscosity (post hoc).** First-order upwinding adds a diffusion of
about |u| h / 2 (h the cell size along the flow); implicit Euler with a fixed
step adds about |u|^2 dt / 2. Two estimates of nu_num use the sac (mean probe
speed at the peak-flow phase, median sac cell size) and the parent vessel (bulk
inlet velocity at peak flow, median parent cell size within 2 D of the neck).
Reference runs use HR numerics with the viscosity multiplied by 2 to 32 at the
same U_mean (the inlet Womersley profile uses the same viscosity), so that
nu_eff / nu = 1 + nu_num / nu maps upwind runs onto an effective Reynolds
number Re_mean / (nu_eff / nu).

**Verification level.** Per shape, the coarsest level whose difference from
the next finer level is unresolved or within the v1 tolerance (3% sac TAWSS,
15% sac SPI), for both metrics; overall, the finer of the choices for shapes A
and B. Without such a level, the finest level run, stated as not
mesh-converged.

## 8. Reproducibility

Seeds are fixed in the configuration; versions are pinned in `uv.lock` and
`docs/DECISIONS.md`. Every CFD run is stored under a content hash of its full
specification (configuration, templates, mesh options); `make report` rebuilds
all figures and `results/summary.json` from the stored processed series
without OpenFOAM.

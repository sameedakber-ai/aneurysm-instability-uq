# Decisions and deviations

Every default taken where the specification left a choice, and every deviation
from it, is listed here with the reason. Entries are in the order they were made.

## Setup

- **Reused code.** Modules were copied and adapted (no cross-repository
  dependency) from the author's earlier projects `synjet-cooling-surrogate`,
  `pcm-heatsink-surrogate` and `pcm-bayescal`: the YAML configuration loader
  (simplified to a read-only attribute view), the content-addressed result
  cache, the thread-pool runner, the Jinja2 case rendering and OpenFOAM process
  handling, the Gaussian-process wrapper and the Sobol wrapper.
- **Cores.** 2 concurrent serial OpenFOAM runs (the default). The machine has 2
  physical cores (4 hardware threads, Intel i7-6820HQ) and 15 GB RAM, and other
  jobs ran on it during the campaign, so wall times include that contention.
- **Git and GitHub.** Commits use the author's configured git identity. The
  repository is created private under the authenticated GitHub account.
- **Versions.** Python 3.11 managed by uv 0.12.3 (lock file committed);
  OpenFOAM 12 (openfoam.org, build 12-86e126a7bc4d) at `/opt/openfoam12`;
  gmsh 4.15.2 from the Python wheel (the system gmsh 4.12.1 is not used).

## Literature details

- **SPI reference.** The brief lists Khan et al. (2017) as J Biomech 57,
  179 to 182. The paper ("On the quantification and visualization of transient
  periodic instabilities in pulsatile flows") is in J Biomech **52**, 179 to 182,
  doi:10.1016/j.jbiomech.2016.12.037. The corrected volume is used.
- **SPI definition.** The publisher pages could not be read from this
  environment. The definition used follows the brief and secondary sources
  that cite the paper: the ratio of spectral power above a 25 Hz cutoff to the
  total power excluding the mean (0 Hz), computed from velocity at probe
  points. Several later papers state that 25 Hz was chosen because the driving
  waveform holds its energy below it. The signal is the velocity magnitude at
  each probe; SPI is averaged over the probes.
- **Waveform.** No published waveform with tabulated Fourier coefficients and
  a clear licence was used. The default is a representative waveform built for
  this project from a baseline, a systolic peak (t = 0.16 s) and a dicrotic
  wave (t = 0.42 s), truncated to 8 harmonics; peak-to-mean flow ratio 2.50,
  minimum 0.66 of the mean (no reverse flow), dicrotic notch at t = 0.31 s.
  It is representative, not patient-specific.

## Geometry and mesh

- **Bend radius.** Centreline radius of the bend Rc = 2 D (not specified).
- **Sac model.** A truncated ellipse whose semi-axes and centre are fixed
  exactly by AR, SR and NR (see `geometry/shapes.py`). The sac is centred on
  the outer wall at the middle of the bend; for theta = 0 it is a side-wall sac
  on the straight vessel.
- **Validity rules.** A shape is rejected if (1) SR < NR (a sac narrower than
  its neck, which the truncated ellipse cannot represent), (2) the solid wedge
  between the parent wall and the sac wall at either neck corner is thinner
  than 15 degrees, or (3) the boundary self-intersects. Rule 2 was added after
  a flat, very wide sac (AR 0.8, SR 3.0, NR 0.6, wedge 9 degrees) could not be
  meshed: the sac wall leaves the neck almost along the parent wall. In a
  uniform sample of the box, 86% of shapes are valid, 7% fail rule 1 and 7%
  fail rule 2 (rule 2 removes the corner of the box with SR / NR above about 3
  and small AR).
- **Reference segment.** The parent-vessel TAWSS used for normalization is the
  length-weighted mean over both walls of the inlet straight between 7 D and
  3 D before the bend start (fully developed, away from the inlet and the sac).
- **Extrusion depth.** 0.4 mm (one cell, `empty` front and back).
- **Mesh blocks.** The straight inlet (up to 2 D before the bend) and outlet
  (from 3 D after the bend) are structured quads graded geometrically towards
  both walls with the boundary-layer first height and growth. The middle block
  (bend, neck and sac) has a uniform cell size: Delaunay triangles in the core,
  a quad boundary layer on the walls that continues the structured grading, and
  fans at the two sharp neck corners. A first all-unstructured mesh gave a
  reference-wall WSS that varied by +-25% along a straight wall; the
  structured blocks fixed this.
- **All-quad split mesh.** After meshing, every cell is split into quads
  (triangle into 3, quad into 4; gmsh subdivision) and the middle-block nodes
  are relocated (gmsh `Relocate2D`). The first version recombined
  frontal-Delaunay triangles into quads (blossom). Its few leftover sliver
  cells were 4 to 5 times smaller than the median cell in the Courant sense.
  At peak flow one of them, inside the sac, held a spurious velocity of 4 m/s
  (the surrounding flow was about 1 m/s at Re_mean 400). It set the adaptive
  time step for the whole domain: about 100,000 steps per cycle at Re_mean
  400. Split Delaunay triangles have a smallest-to-median Courant cell size of
  about 0.38 on every pilot shape, against 0.20 to 0.26 before. Sizes in the
  configuration are generator sizes; final cells are about half as large.
- **One-cell extrusion.** The 2D mesh is extruded by our own MSH 2.2 writer
  (hexahedra and prisms, one cell deep) instead of gmsh extrusion, so that the
  2D mesh can be split and optimized first. Maximum skewness fell from 1.9 to
  0.5 on the first test shape.
- **Straight-block streamwise spacing.** 2 h_straight in the inlet block;
  growing from h_straight to 3 h_straight towards the outlet in the outlet
  block, to save cells where the flow is developed.
- **Mesh retries.** If a mesh fails `checkMesh`, up to three deterministic
  variants (no neck fans, then the frontal-Delaunay algorithm) are tried; the
  attempt used is stored with each run.
- **Mesh levels.** hr_coarse, hr and hr_fine differ by a factor 1.3 in every
  size (the E0 mesh study). NR sizes are chosen so that NR has about 4 times
  fewer cells than HR. At the final levels (after the downscaling below) NR
  has 1646 and HR 6825 cells on the pilot shape AR 2.2, SR 2.6, NR 1.2,
  theta 75 degrees (a ratio of 4.1).

## Solver

- **Inlet condition.** A coded fixed-value condition evaluates the analytical
  planar Womersley profile of the waveform at each face centre and time step.
  The coefficients are read from `constant/inletWaveform`, so the compiled code
  is identical for every case and is compiled once.
- **Start from rest.** The inflow is multiplied by a half-cosine ramp over the
  first 0.1 s of the first spin-up cycle (the impulsive start made the
  low-dissipation solver diverge in the first time steps).
- **Outlet.** Fixed pressure, `inletOutlet` velocity.
- **Pressure solver.** GAMG with relative tolerance 0.05 in the first corrector
  and, in the final corrector, the larger of 1e-6 absolute and 0.002 relative.
  An absolute-only final tolerance of 1e-6 roughly doubled the cost per step.
  PCG with a GAMG preconditioner was about 30% faster per step but diverged
  twice in the systolic acceleration of the first cycle, so it is not used.
  Mass conservation is checked in E0.
- **HR time step.** Adaptive with maximum Courant number 0.5 and maximum step
  T / 10,000, so both brief conditions hold at all times.
- **NR time step.** Fixed T / 1,000 with no Courant limit (typical practice);
  the peak Courant number is recorded.

## Budget and downscaling

Measured before the pilots (shape AR 2.2, SR 2.6, NR 1.2, theta 75 degrees,
first 0.17 s of the first cycle, two runs in parallel, other jobs running on
the machine). On the mesh first planned for HR (about 10,400 cells after the
split), the Courant limit needed a smallest step of 2.7e-5 s at Re_mean 250 and
2.1e-5 s at Re_mean 400. That is about 37,000 and 47,000 steps per cycle at
peak flow, against the 10,000 the brief anticipates. One step cost about 54 ms
of CPU time, so one HR run of 5 cycles would take about 1.5 h. The campaign
needs about 90 HR-cost runs (pilots at three Re, studies, E1, E2, E3), so it
could not fit in 24 h on 2 cores. In order:

1. **HR mesh one level coarser.** The planned HR sizes become the fine level of
   the E0 mesh study, the planned coarse level becomes HR, and a new coarse
   level is 1.3 times coarser again. HR then has about 6,800 cells on the shape
   above. The brief lets the E0 mesh study set the HR resolution; its
   medium-to-fine targets apply unchanged.
2. **E2 training set 40 to 32** (brief downscaling step 1; the 10 holdout
   shapes are kept).
3. **Analysed cycles 3 to 2** (brief step 2; the 2 spin-up cycles are kept).
   Phase averages for the fluctuating kinetic energy therefore use 2 cycles.

Both brief steps were taken before the pilots, so that the pilot runs at the
selected Re can be reused in E1 and in the E0 studies. Brief step 3 (HR steps
per cycle 10,000 to 7,500) does not apply: the Courant limit, not the step
cap, sets the HR step. Further steps, if needed, are added below with the
measured run times.

## E0 gate definitions

- **Cycle-to-cycle check.** The brief compares the sac TAWSS of the last two
  spin-up cycles. With 2 spin-up cycles these are cycles 1 and 2, and cycle 1
  holds the 0.1 s start-up ramp. On the first finished stable pilot (AR 1.0,
  SR 1.4, NR 0.8, theta 15 degrees, Re_mean 250) the change was 6% from cycle 1
  to 2 and below 1e-5 from cycle 2 to 3. The gate therefore compares the last
  spin-up cycle with the first analysed cycle, which tests whether the spin-up
  was long enough. This definition was changed after seeing that pilot; the
  value for the brief's pair is reported next to the gate
  (`cycle_tawss_spinup_pair` in `data/processed/e0/studies.json`).

## E0 Reynolds number selection

The first pilot grid (HR, 4 pilot shapes, Re_mean 250, 400 and 550) gave sac
SPI between 4.2e-6 and 6.2e-5 at Re_mean 250 and between 8.9e-3 and 0.12 at
400 and 550. The threshold rule (geometric midpoint of the largest log10 gap,
here between 6.2e-5 and 8.9e-3, floored at 1e-3) gives 1e-3. Unstable pilots:
0 of 4 at 250, 4 of 4 at 400 and 4 of 4 at 550, so no candidate met the
pre-registered condition (1 to 3 of 4). The brief's fallback ("the value
closest to that condition") is a three-way tie here (each candidate is one
pilot away). The tie-break written in the code before the pilots (lower Re)
would select 250, where no pilot is unstable; E1 hypotheses H1 and H3 and the
unstable E3 bases could then not be tested.

Deviation, decided after the first grid and before any further run:

1. One intermediate candidate, Re_mean 325 (the arithmetic midpoint of 250 and
   400), is added, and HR runs on the 4 pilots there. The threshold rule is
   applied unchanged to all 16 pilot SPIs.
2. The selection rule is unchanged (lowest candidate with 1 to 3 of 4 pilots
   unstable). Its fallback is replaced by: the lowest candidate with at least
   one unstable pilot; if no pilot is unstable anywhere, the highest candidate.
   This keeps unstable shapes in the study, which E1 and E3 need.

Result of the extended grid: sac SPI at Re_mean 325 was 7.9e-4, 2.8e-3,
3.5e-3 and 8.8e-4 on the 4 pilots. Over all 16 pilot SPIs the largest log10
gap is between 6.2e-5 and 7.9e-4; its geometric midpoint (2.2e-4) is below
the floor, so the threshold stays 1e-3. Unstable pilots: 0, 2, 4 and 4 of 4 at
250, 325, 400 and 550. Re_mean 325 meets the unchanged main rule, so the
modified fallback was not used. Two stable pilots at 325 (7.9e-4 and 8.8e-4)
lie just below the threshold; the flag is close to the threshold for such
shapes.

## E0 mesh study failure and the Re 550 test

The E0 studies at Re_mean 325 used the pilot with the highest SPI (AR 1.6,
SR 2.0, NR 1.0, theta 45 degrees). Sac SPI was 1.3e-5 on `hr_coarse`, 3.5e-3
on `hr` and 4.5e-5 on `hr_fine`; sac TAWSS changed 7.2% from `hr` to
`hr_fine`. The mesh gates for TAWSS and SPI fail. The time-step study passes
(SPI changes 12%), so the dependence is on the mesh. The high-frequency power
sits in the probe row nearest the neck.

Diagnostic (post hoc, not a gate): the same shape at Re_mean 400 gave sac SPI
1.3e-3 on `hr_coarse`, 2.4e-2 on `hr` and 9.2e-6 on `hr_fine`. The instability
seen on the HR mesh at 325 and 400 is therefore not present on the finer mesh;
it is taken to be a discretization artifact of central differencing on the
`hr` mesh near the neck, not a flow instability.

Decision (with the user), recorded before the next runs: run `hr_fine` at
Re_mean 550 on the two pilots with the highest SPI at 550 on `hr` (AR 1.0,
SR 1.4, NR 0.8, theta 15 degrees: 0.121; AR 1.6, SR 2.0, NR 1.0, theta 45
degrees: 0.070).
- If both are unstable on `hr_fine` (SPI above 1e-3), Re_mean becomes 550
  (a post-hoc deviation from the selection rule) and the E0 studies are
  repeated there; the campaign is downscaled to fit the remaining budget.
- Otherwise the campaign (E1 to E3) is not run, and the E0 result is reported
  as the finding.

Result: on `hr_fine` at Re_mean 550, sac SPI was 1.3e-2 (AR 1.0, SR 1.4,
NR 0.8, theta 15 degrees; 0.121 on `hr`) and 3.2e-2 (AR 1.6, SR 2.0, NR 1.0,
theta 45 degrees; 0.070 on `hr`). Both are above the threshold, so by the rule
stated above Re_mean is set to 550 (`reynolds.override`; the pre-registered
rule gave 325). The instability is present on the finer mesh at 550, but its
magnitude is not mesh-converged on `hr`: SPI on `hr` is 2 to 10 times that on
`hr_fine` for these shapes, and the dominant frequency differs. All SPI and
fluctuating kinetic energy values from HR runs are therefore reported as
resolution-dependent, and the HR instability flag as the more robust quantity.
The E0 studies are repeated at 550 on the pilot with the highest SPI there.

**Cycle check at 550.** All 4 pilots are unstable at 550, so the cycle-to-cycle
TAWSS check uses all pilots at the selected Re when none is stable (the flows
are phase-locked: consecutive analysed cycles agree to within the stored
precision).

## Freeze

Targets, hypotheses, Re_mean = 550 and the instability threshold SPI = 1e-3
are frozen in `configs/default.yaml` (`targets.frozen: true`) by the commit
recorded here, before any E1 run: commit 1b52edc.

## Budget and downscaling (continued)

Wall time used before E1: about 12.5 h of active time (the machine was
suspended for about 7.5 h overnight, and about 2.7 h passed idle after the Re
325 pilots because a wait loop matched its own command line; neither used
CPU). HR at Re_mean 550 takes 1,160 to 1,580 s per run with two runs in
parallel, about 2 times the cost at 250. Remaining budget about 11.5 h, so
further steps, in this order:

4. **E1 from 8 to 6 shapes** (brief step 4): the 4 pilots and 2 by maximin.
5. **E2 from 32 to 20 training shapes and 10 to 6 holdout shapes** (beyond the
   brief's list). Surrogate and Sobol results rest on a thin design and are
   reported with that caveat.
6. **E3 fresh HR check from 2 to 1 run per base** (6 runs); the gate becomes at
   least 5 of 6 inside the 95% interval (the same fraction as 10 of 12,
   rounded up).

Estimated: E0 studies at 550 about 1 h, E1 about 2 h, E2 about 4.8 h, E3
about 1.2 h.

**Mesh failure in the E0 studies at 550.** The `hr_coarse` mesh of the study
shape (AR 1.0, SR 1.4, NR 0.8, theta 15 degrees) failed `checkMesh` (one
inverted cell) in all 4 variants. The runner then repeated the run with the
fallback convection scheme, whose mesh passed at variant 0 with the same cell
count: node relocation (`Relocate2D`) is not always reproducible. Two further
variants without node relocation were added (variants 4 and 5; meshes that
passed earlier are unchanged). The failed record held no flow data; it was
deleted from the cache and the Gauss linear run repeated, so the mesh study
uses one convection scheme. The fallback-scheme run stays in the cache and is
not used.

## E0 at Re_mean 550 and the reduced scope

The E0 studies at 550 (pilot AR 1.0, SR 1.4, NR 0.8, theta 15 degrees, the
highest SPI there) failed every gate except mass balance. The main cause is
that the HR flow at 550 is not periodic: sac TAWSS changes by 5% to 20% from
one cycle to the next on the pilots, so with 2 analysed cycles the time-step
and outlet-length "changes" are mostly cycle-to-cycle variation. SPI on `hr`
was about 10 times that on `hr_fine`.

Decision (with the user, after E1 had finished and 2 E2 runs had completed):
E2 and E3 are not run. A Gaussian-process surrogate fitted to metrics that
change by up to 20% between cycles and are not mesh-converged would not answer
the geometry question. The deliverable is E0 (the verification result) and E1,
whose results are labelled unverified. The 2 completed E2 runs stay in the
cache and are not used.

**E1 cross cell.** The low-dissipation numerics on the NR mesh with the NR time
step (T / 1000) diverged on all 6 shapes during the inflow ramp (about
t = 0.07 s, Courant number already about 5 in some cells). A post-hoc test
with the fallback scheme (`Gauss LUST grad(U)`) on one shape diverged as well.
The 2 x 2 design therefore has an infeasible cell; numerics and resolution
effects are reported as fixed-level contrasts: numerics at fine resolution
(HR against upwind on the HR mesh and time step) and resolution with
dissipative numerics (upwind on the HR mesh against NR). The infeasibility is
itself reported: at NR resolution the low-dissipation schemes do not run.

**Mesh reproducibility.** The `hr` mesh of the same shape had 5772 cells in
one run and 5778 in another (Re_mean 325 and 400): gmsh does not always
produce the same mesh for the same input. The processed series of every run
are stored, so `make report` is reproducible; repeating the CFD may give
slightly different meshes and therefore slightly different metrics.

## Final budget

51 CFD runs are stored (pilots, studies, diagnostics, E1, and 2 unused E2
runs): 13.8 h of run time, about 7 h of wall time at two runs in parallel.
Active wall time for the whole project, including development, was about
15 h of the 24 h budget.

## v2 plan

Written and committed before any v2 run. v1 is tagged `v1` and its results are
kept in `results/v1/`. The v1 gates and targets are unchanged; v2 adds new,
labelled checks and reports v1 and v2 values side by side. All settings are in
`configs/default.yaml` under `v2:`. Shape A is (AR, SR, NR, theta) =
(1.6, 2.0, 1.0, 45 deg), shape B is (1.0, 1.4, 0.8, 15 deg), both used in the
v1 mesh diagnostics. Re_mean is the ratio U_mean D / nu of the bulk inlet
velocity, the parent diameter and the kinematic viscosity.

**Statistics (all stages).** Every metric is computed per analysed cycle. The
reported value is the mean over cycles with a batch-means standard error (SE)
of one cycle per batch; the lag-1 autocorrelation of the cycle values is
reported with it. A difference between two runs has SE = sqrt(SE_1^2 + SE_2^2)
and z = difference / SE; it is "resolved" when |z| > 2. This applies to mesh,
time-step, outlet and strategy comparisons. Richardson extrapolation is used
only where three levels change monotonically with shrinking changes. The
whole-window values (v1 definitions) are stored as well.

**V1, the moderate-Re fluctuations.** Shape A at Re_mean 400, HR numerics,
2 spin-up and 4 analysed cycles, each followed by velocity snapshots near the
neck in part of one extra cycle (t/T 0.15 to 0.40 every 2.5 ms, cells within
1.5 D of the neck midpoint; the extra cycle is not used by any metric). Runs:
(1) the HR mesh as in v1; (2) a mesh graded near the neck (cell size grows from
0.3 h_mid at the neck corners to h_mid at 0.6 D, `neck_graded`); (3) the HR
mesh with `Gauss LUST grad(U)`. Reported:
- mesh quality near the neck (cells within 0.5 D of a neck corner) and overall
  for the coarse, HR, fine and neck-graded meshes: non-orthogonality,
  skewness, aspect ratio and the largest size jump between neighbouring cells
  (meshes generated afresh; gmsh is not bit-reproducible);
- the wavelength of the fluctuation field (velocity minus its 40 ms moving
  average) near the neck, in cells, from neighbour differences; 4 cells or
  fewer points to a numerical origin;
- the frequency test: dominant frequency and Strouhal number
  St = f NR D / U_peak (U_peak the bulk inlet velocity at peak flow) of every
  unstable HR-numerics run of shape A (v1 diagnostics and V1). A frequency
  that is constant across meshes and scales with velocity over neck width
  points to a physical mode; otherwise not.
- Verdict rule: the fluctuations (sac SPI, mean of per-cycle values, above the
  frozen threshold 1e-3) are called numerical if the HR-mesh rerun keeps them
  and both the graded and the LUST reruns remove them. If either rerun keeps
  them, they are called unresolved. They are never called physical from this
  test alone.
- Grading rule for V2: the neck-graded mesh is used on all V2 and V3 levels if
  it removes the fluctuations while the HR-mesh rerun keeps them.

**V2, the mesh, time-step and outlet study at Re_mean 550.** HR numerics,
2 spin-up and 10 analysed cycles. Shape A on the levels nr (the NR mesh),
hr, hr_fine (1.3 times finer) and hr_finer (1.3 times finer again, new);
shape B on nr, hr and hr_fine (step (a) of the downscaling order already
applied: no finest level on B). No fallback scheme: a diverged run is recorded
as diverged. Time step: shape A on hr at Courant 0.5 and 0.25. Outlet: shape A
on hr with 15 D and 25 D outlets. Reported: TAWSS, OSI, maximum WSS, SPI, FKE,
dominant frequency (and LSA) with SE, level-to-level differences with
z-scores, Richardson where it applies.
- Verification level (per shape): the coarsest level whose difference from the
  next finer level is, for both sac TAWSS and sac SPI, unresolved (|z| <= 2)
  or within the v1 tolerance (3% TAWSS, 15% SPI). The overall level is the
  finer of the A and B choices. If no level qualifies on a shape, the finest
  level run is used and stated as not mesh-converged. The choice from TAWSS
  alone is reported as well.

**V3, E1 on the verification level.** The 6 v1 E1 shapes with (1) HR numerics
on the chosen level, 2 spin-up and 6 analysed cycles (the 10-cycle V2 runs are
reused for shapes A and B, which are E1 shapes 3 and 1); (2) upwind numerics
with the HR time step on the same level; (3) NR (v1 runs, v1 protocol). The HR
runs keep the v1 fallback policy (LUST after a divergence), flagged per run.
- H1 restated: fraction of HR-unstable shapes where NR SPI is lower, with the
  count of shapes whose HR SPI exceeds the threshold by more than 2 SE.
- H2 restated: the relative HR - NR TAWSS gap per shape with SE, set against
  the V2 mesh error band (the relative TAWSS difference between the chosen
  level and the next finer level on A and B).
- H3 restated: mean |numerics effect| (HR - upwind) against mean |resolution
  effect| (upwind - NR) with SE = sqrt(sum SE^2) / n; resolved if the
  difference exceeds 2 SE.

**Numerical viscosity (post hoc).** Upwind numerics with the HR time step on
4 levels (nr, hr_coarse, hr, hr_fine) for shapes A and B, 2 spin-up and
2 analysed cycles. The numerical viscosity of upwinding is estimated as
nu_num = |u| h / 2, in the sac (|u| the mean probe speed at the peak-flow
phase, h the median sac cell size) and in the parent vessel near the neck
(|u| the bulk inlet velocity at peak flow, h the median parent cell size
within 2 D of the neck midpoint). Reference: HR numerics on the hr level with
the viscosity raised by 2, 4, 8, 16 and 32 at the same U_mean (2 spin-up and
2 analysed cycles; factor 1 is the V2 run). Sac TAWSS and SPI are plotted
against nu_eff / nu = 1 + nu_num / nu. Upwind TAWSS "collapses" onto the
effective-Re trend if, for one estimate, every upwind run lies inside the
ladder and within 20% of its log-log interpolation. The v1 NR runs are shown
as extra points, with the Euler term u^2 dt / 2 added as a second estimate.
This analysis is post hoc and labelled so.

**Budget.** At most 24 h of CFD wall time for v2 on 2 cores, two serial runs
at a time. A ledger (`data/processed/v2/ledger.json`) sums the wall time of
the v2 runs; a run starts only while the sum / 2 is below 24 h. Estimated
from v1 timings (wall time per cycle with two runs in parallel, Re_mean 550):
V1 about 1.4 run-h; V2 about 15 run-h (hr_finer about 4.8 run-h alone);
numerical-viscosity runs about 5 run-h; V3 about 3 run-h on hr, 6 on
hr_fine, 13 on hr_finer. Total 24 to 34 run-h, 12 to 17 h of wall time. If
the cap comes near, the downscaling order is: (a) drop the finest level on B
(already applied), (b) analysed cycles from 10 to 6 (never fewer), (c) V3 from
6 shapes to 4. Each step taken is logged under "v2 execution notes".

**Tests before runs.** The statistics, mesh-quality, wavelength, per-cycle
metric, level-choice and budget code has known-answer tests. Two short smoke
runs in a scratch directory (shape A, Re_mean 250, coarse neck-graded mesh,
1 spin-up cycle, snapshots) checked the snapshot path with OpenFOAM: the first
found that OpenFOAM 12 names the cell-volume field `Vc` (fixed); the second
passed snapshots and series parsing and stopped at the metrics, which need at
least 2 analysed cycles (it had 1; every v2 run has 2 or more). Neither is
part of any result.

## v2 execution notes

The v2 plan was committed in f0a2b1f, before any v2 run.

**V1 (Re_mean 400, shape A, 2 spin-up and 4 analysed cycles).** Means over
cycles with SE:
- HR mesh as in v1: sac SPI 0.0323 (SE 0.0001), dominant frequency 40 Hz in
  every cycle, sac TAWSS / parent 0.0630. v1 had SPI 0.0235 from 2 cycles.
- Neck-graded HR mesh: SPI 0.0530 (SE 0.0002), 33 Hz, TAWSS 0.0682.
- HR mesh with `Gauss LUST grad(U)`: SPI 5.3e-6, TAWSS 0.0576.
- All three are periodic from cycle to cycle (FKE about 1e-9 and below).

Verdict by the pre-registered rule: **unresolved**. The LUST scheme removes the
fluctuations but the graded mesh keeps them (larger), so the rule for
"numerical" is not met. By the grading rule, V2 and V3 use the original
meshes (no `neck_graded`).

Wavelength of the fluctuation field near the neck: 9.0 cells on the HR mesh
and 9.3 cells on the graded mesh, above the 4-cell mark, so not grid-scale
(odd-even) content. Observation, not a pre-registered test: in metres the
wavelength follows the local cell size (1.87 mm on the HR mesh at a mean
neighbour spacing of 0.208 mm; 1.46 mm on the graded mesh at 0.157 mm), as
expected for a structure set by the grid rather than by the flow.

Frequency test: the dominant frequency of the unstable HR-numerics runs of
shape A is not constant across meshes (Re_mean 400: 26 Hz on the coarse mesh,
just above the SPI threshold, 40 to 42 Hz on the HR mesh, 33 Hz on the graded
mesh; Re_mean 550: 36.5, 69 and 76 Hz on coarse, HR and fine). The Strouhal
number f NR D / U_peak ranges from 0.12 to 0.27. A physical mode would keep
its frequency across meshes; these do not.

Mesh quality near the neck (`v1.json`): the HR mesh has a largest
non-orthogonality of 48 deg and a largest size jump of 3.7 between
neighbouring cells; the graded mesh 31 deg and 1.9. The fine mesh has a larger
non-orthogonality (54 deg) than the HR mesh. gmsh is not deterministic: two
generations of the coarse mesh gave 36 and 40 deg. Mesh quality alone does not
explain which meshes show the fluctuations at Re_mean 400 (HR and graded yes,
fine no).

**V2 interruption.** The V2 driver was started inside the agent's shell
session and was stopped with it on 2026-12-08 at 14:20, after one run had
finished (shape A, fine mesh). Two runs were lost partway: shape A on the
finer mesh (cycle 6 of 12, 2.8 h of run time) and shape A on the HR mesh
(cycle 8 of 12, 0.65 h). Their run time, taken from the file times of their
logs, is entered in the ledger as `interrupted/<key>` and counts against the
budget (1.7 h of wall time). The driver was restarted on 2026-12-09 in its own
session (`setsid`); the lost runs start again from the beginning, and the
finished run is reused from the cache.

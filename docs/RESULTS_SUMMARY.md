# Results summary

All results are for **idealized 2D** aneurysm models (a 4-parameter family of
planar sacs on a curved vessel, rigid walls, Newtonian blood, one
representative waveform). They are not predictions for real aneurysms and say
nothing about rupture. Every number below is generated from
`results/summary.json` (`scripts/results_tables.py`) and checked by
`scripts/check_docs.py`. Definitions are in `docs/METHODS.md`; every choice
and deviation, with the order in which it was made, is in `docs/DECISIONS.md`.

## What was done

- E0 verification: planar Womersley channel, SPI on synthetic signals, HR
  pilots on 4 shapes at Re_mean 250, 325, 400 and 550 (325 added after the
  first grid), convergence studies, and mesh diagnostics (partly post hoc).
- Re_mean: the pre-registered rule gave 325. The mesh study there showed that
  the HR-mesh instability was absent on the coarser and on the finer mesh;
  Re_mean was then set to 550 (post hoc), where the instability is present on
  the finer mesh.
- E1 at Re_mean 550 on 6 shapes (downscaled from 8): HR, NR and upwind
  numerics on the HR mesh. The fourth cell (low-dissipation numerics at NR
  resolution) diverged on every shape.
- E2 and E3 were not run: the E0 gates failed at the study Re.

## Headline

<!-- results -->
- In these idealized 2D models, the HR instability flag at Re_mean 325 and 400
  was a mesh artifact: sac SPI was above the 1e-3 threshold on the HR mesh
  only, with 3.47e-3 and 0.0235 there against 4.49e-5 and 9.17e-6 on the
  finer mesh.
- At Re_mean 550 the instability is present on all three meshes for the shape
  AR 1.6, SR 2.0, NR 1.0, theta 45 degrees (SPI 0.0445, 0.0696, 0.0325), but
  sac TAWSS changes by up to 20% from one cycle to the next, so no E0
  convergence gate except mass balance passes.
- NR flagged none of the 6 HR-unstable shapes (median NR/HR SPI ratio
  1.25e-4), and sac TAWSS differed by 153% to 319% between HR and NR. Upwind
  numerics on the HR mesh gave nearly the NR values: numerics, not resolution,
  set the gap. These differences exceed the HR mesh change measured in E0
  (14.9% for TAWSS); they are reported as unverified.
<!-- /results -->

## E0 tables

<!-- results -->
Pilot sac SPI (HR mesh)

| shape (AR, SR, NR, theta) | Re_mean | sac SPI |
|---|---|---|
| 1, 1.4, 0.8, 15 | 250 | 6.12e-6 |
| 2.2, 2.6, 1.2, 75 | 250 | 6.18e-5 |
| 1.6, 2, 1, 45 | 250 | 1.86e-5 |
| 2.4, 1.6, 0.7, 30 | 250 | 4.25e-6 |
| 1, 1.4, 0.8, 15 | 325 | 7.88e-4 |
| 2.2, 2.6, 1.2, 75 | 325 | 2.85e-3 |
| 1.6, 2, 1, 45 | 325 | 3.47e-3 |
| 2.4, 1.6, 0.7, 30 | 325 | 8.83e-4 |
| 1, 1.4, 0.8, 15 | 400 | 0.0197 |
| 2.2, 2.6, 1.2, 75 | 400 | 0.0238 |
| 1.6, 2, 1, 45 | 400 | 0.0235 |
| 2.4, 1.6, 0.7, 30 | 400 | 8.90e-3 |
| 1, 1.4, 0.8, 15 | 550 | 0.121 |
| 2.2, 2.6, 1.2, 75 | 550 | 0.0543 |
| 1.6, 2, 1, 45 | 550 | 0.0696 |
| 2.4, 1.6, 0.7, 30 | 550 | 0.0397 |

Largest change of sac TAWSS between consecutive cycles (from cycle 2 on)

| Re_mean | change |
|---|---|
| 250 | 0.34% |
| 325 | 0.26% |
| 400 | 1.3% |
| 550 | 20% |

Mesh sensitivity (HR numerics)

| shape | Re_mean | mesh | cells | sac SPI | sac TAWSS |
|---|---|---|---|---|---|
| 1.6, 2, 1, 45 | 325 | hr_coarse | 3880 | 1.31e-5 | 0.068 |
| 1.6, 2, 1, 45 | 325 | hr | 5772 | 3.47e-3 | 0.0606 |
| 1.6, 2, 1, 45 | 325 | hr_fine | 8480 | 4.49e-5 | 0.0565 |
| 1.6, 2, 1, 45 | 400 | hr_coarse | 3880 | 1.27e-3 | 0.0732 |
| 1.6, 2, 1, 45 | 400 | hr | 5778 | 0.0235 | 0.0626 |
| 1.6, 2, 1, 45 | 400 | hr_fine | 8480 | 9.17e-6 | 0.0543 |
| 1.6, 2, 1, 45 | 550 | hr_coarse | 3880 | 0.0445 | 0.101 |
| 1.6, 2, 1, 45 | 550 | hr | 5778 | 0.0696 | 0.0686 |
| 1.6, 2, 1, 45 | 550 | hr_fine | 8480 | 0.0325 | 0.0552 |
| 1, 1.4, 0.8, 15 | 550 | hr_coarse | 3304 | 0.119 | 0.118 |
| 1, 1.4, 0.8, 15 | 550 | hr | 4965 | 0.121 | 0.107 |
| 1, 1.4, 0.8, 15 | 550 | hr_fine | 7228 | 0.0127 | 0.0933 |
<!-- /results -->

The cycle change at 550 is the reason the time-step and outlet checks fail
there: with 2 analysed cycles, a 20% cycle-to-cycle variation dominates the
small changes those checks are designed to detect.

## E1 tables (Re_mean 550, unverified)

<!-- results -->
E1 per shape: sac TAWSS / parent TAWSS and sac SPI

| shape | TAWSS HR | SPI HR | TAWSS upwind, HR mesh | SPI upwind, HR mesh | TAWSS NR | SPI NR |
|---|---|---|---|---|---|---|
| 1, 1.4, 0.8, 15 | 0.107 | 0.121 | 0.255 | 1.11e-6 | 0.271 | 3.15e-5 |
| 2.2, 2.6, 1.2, 75 | 0.0635 | 0.0543 | 0.201 | 2.89e-6 | 0.202 | 7.98e-6 |
| 1.6, 2, 1, 45 | 0.0686 | 0.0696 | 0.233 | 5.08e-6 | 0.22 | 4.47e-6 |
| 2.4, 1.6, 0.7, 30 | 0.0494 | 0.0397 | 0.205 | 1.00e-5 | 0.207 | 6.60e-6 |
| 0.837, 2.81, 1.47, 6.07 | 0.126 | 0.12 | 0.312 | 1.21e-4 | 0.397 | 6.38e-7 |
| 0.825, 1.07, 0.664, 86.4 | 0.0895 | 0.163 | 0.289 | 2.38e-6 | 0.234 | 1.66e-5 |

E1 mean absolute effects over the shapes (fixed-level contrasts)

| metric | numerics, at fine resolution | resolution, with dissipative numerics |
|---|---|---|
| sac TAWSS / parent TAWSS | 0.165 | 0.0286 |
| sac OSI | 0.0495 | 7.33e-3 |
| low-shear area fraction | 0.378 | 0.0894 |
| max sac TAWSS / parent TAWSS | 1.3 | 1 |
| sac SPI | 0.0946 | 2.90e-5 |
| fluctuating KE / U_mean^2 | 8.68e-5 | 4.07e-13 |

E1 median wall time per run (s)

| cell | median | runs |
|---|---|---|
| HR | 1173 | 6 |
| HRnum_coarse | 7 | 6 |
| NR | 36 | 6 |
| NRnum_fine | 1008 | 6 |
<!-- /results -->

The cell "HRnum_coarse" (low-dissipation numerics on the NR mesh with the NR
time step) diverged during the inflow ramp on every shape; its wall time is the
time to divergence. Effects are therefore contrasts at a fixed level of the
other factor. For maximum TAWSS the resolution effect is close to the numerics
effect; for every other metric the numerics effect is larger.

## Hypotheses

<!-- results -->
- H1 (NR flags fewer shapes unstable, and its SPI is lower on at least 75% of
  HR-unstable shapes): supported. HR 6 of 6 unstable, NR 0 of 6; NR SPI lower
  on all 6.
- H2 (sac TAWSS within 10% between HR and NR on at least 75% of shapes): not
  supported. Within 10% on 0 of 6; differences 153% to 319%.
- H3 (for SPI, the numerics effect exceeds the resolution effect on average):
  supported on fixed-level contrasts, 0.0946 against 2.90e-5.
<!-- /results -->

## Post hoc

<!-- results -->
On the two E1 shapes with a finer-mesh HR run, sac TAWSS on the finer mesh was
0.093 and 0.055 against 0.107 and 0.069 for HR and 0.271 and 0.220 for NR; sac
SPI was 0.0127 and 0.0325 against 3.15e-5 and 4.47e-6 for NR. The finer mesh
therefore agrees with HR on the flag and is much closer to HR than to NR in
TAWSS.
<!-- /results -->

## Not answered

The geometry side of the question (E2: how much of each metric is explained by
shape; E3: solver effect against geometric uncertainty) was not run. A
verified setup for it would need a mesh on which the instability metrics
converge at the study Re, and enough analysed cycles to average non-periodic
flow.

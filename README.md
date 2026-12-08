# Solver strategy against geometry as sources of uncertainty in flow-instability metrics (idealized 2D aneurysm models)

For idealized 2D aneurysm models, this project asks which source of uncertainty
dominates each hemodynamic metric: the CFD solution strategy or the geometry.
The verification stage (E0) failed its mesh and time-step gates, so only the
solver comparison (E1) was run, and its results are labelled unverified: a
dissipative strategy suppressed every flow instability that the
low-dissipation strategy showed, and raised sac-averaged wall shear stress by
a factor of about 2.5 to 4.

## Motivation

Wall shear stress (WSS) metrics and flow-instability indices from image-based
computational fluid dynamics (CFD) are studied as indicators of aneurysm risk.
Two uncertainties affect them: how the flow is solved (numerical scheme, mesh
and time step) and the geometry, which comes from segmenting medical images.
High-resolution, minimally dissipative CFD shows laminar flow instabilities in
some aneurysms that typical dissipative "normal resolution" strategies miss
(Valen-Sendstad and Steinman 2014), and the numerical scheme can matter as
much as the resolution (Khan et al. 2015). Other work found that some metrics,
such as sac-averaged WSS, are largely explained by shape, while complex-flow
metrics are sensitive to small geometric changes (MacDonald et al. 2023). So,
for each metric: does the solver strategy or the geometry dominate its
uncertainty? This repository sets out to answer that for a 4-parameter family
of idealized 2D sacs with OpenFOAM, and reports how far a verified answer
could be taken.

## Headline figure

![E1 signals](results/figures/fig3_e1_signals.png)

Figure 3: velocity magnitude at the centre sac probe and its spectrum for one
idealized 2D shape at Re_mean 550, for the HR strategy, upwind numerics on the
HR mesh, the NR strategy, and HR numerics on a 1.3 times finer mesh (dashed).
The dissipative cells show negligible power above the 25 Hz cutoff; HR does, and the
finer mesh keeps the instability with less power.

## Gates

<!-- results -->
| check | target | value | pass |
|---|---|---|---|
| E0 Womersley channel, velocity L2 (HR) | 2% | 0.32% | yes |
| E0 Womersley WSS amplitude, harmonics 1 to 3 | 3% | 0.26% | yes |
| E0 Womersley WSS phase | 3 deg | 0.20 deg | yes |
| E0 SPI on synthetic signals | 1% | 0.044% | yes |
| E0 mesh study, sac TAWSS, HR mesh to fine | 3% | 14.9% | no |
| E0 mesh study, sac SPI, HR mesh to fine | 15% | 853% | no |
| E0 mesh study, dominant frequency | 5% | 134% | no |
| E0 time-step study, sac TAWSS | 3% | 10.5% | no |
| E0 time-step study, sac SPI | 15% | 35.7% | no |
| E0 cycle-to-cycle sac TAWSS, pilots at the study Re | 1% | 20.5% | no |
| E0 mass balance, worst run | 0.1% | 0.0019% | yes |
| E0 outlet length, sac TAWSS, OSI, max WSS | 1% | 24.8% | no |
<!-- /results -->

The mesh, time-step, cycle and outlet checks are at the study Re_mean 550 on
the pilot with the highest SPI. SPI tolerances are wider than WSS tolerances
because high-frequency content converges slowly. E2 and E3 gates do not apply:
those experiments were not run.

## Findings (idealized 2D models)

<!-- results -->
**1. Verification.** The HR numerics reproduce the planar Womersley solution
to 0.32% in velocity and 0.26% in WSS amplitude, and the SPI code recovers
known spectra to 0.044%. In the aneurysm models the instability flag is not
mesh-converged at moderate Re_mean. On the shape AR 1.6, SR 2.0, NR 1.0,
theta 45 degrees, sac SPI on the coarse, HR and fine meshes was 1.31e-5,
3.47e-3 and 4.49e-5 at Re_mean 325, and 1.27e-3, 2.35e-2 and 9.17e-6 at
Re_mean 400: the HR mesh showed an instability that both its neighbours did
not, with the high-frequency power next to the neck. This is taken to be a
discretization artifact of central differencing on the HR mesh. At Re_mean 550
the instability is present on the finer mesh (SPI 0.0325 on that shape, and
0.0127 on the shape AR 1.0, SR 1.4, NR 0.8, theta 15 degrees), so the study
moved there (post hoc, logged). There the flow is not periodic: sac TAWSS
changed by up to 20% between consecutive cycles, against 0.34%, 0.26% and
1.3% at Re_mean 250, 325 and 400. With 2 analysed cycles the time-step and
outlet checks fail mostly because of this variation, and SPI on the HR mesh is
about 10 times that on the finer mesh (0.121 against 0.0127).

**2. Solver gap (E1, 6 shapes, Re_mean 550, unverified).**
- H1, supported: HR flagged 6 of 6 shapes unstable and NR none; NR sac SPI was
  lower on all 6, with a median NR/HR ratio of 1.25e-4. The finer-mesh runs
  (post hoc) agree on the flag: SPI 0.0127 and 0.0325 there, against 3.15e-5
  and 4.47e-6 for NR on the same two shapes.
- H2, not supported: sac TAWSS differed between HR and NR by 153% to 319%
  (target: less than 10% on 75% of shapes). On the same two shapes the
  finer-mesh TAWSS (0.093 and 0.055, normalized by the parent vessel) is close
  to HR (0.107 and 0.069) and far from NR (0.271 and 0.220).
- H3, supported: for SPI the numerics effect (0.095) is far larger than the
  resolution effect (2.9e-5), both as mean absolute SPI differences. For
  TAWSS (in units of the parent-vessel TAWSS) it is 0.17 against 0.029. The
  low-dissipation numerics could not run at NR resolution: they diverged
  during the inflow ramp on all 6 shapes, also with the fallback scheme, so
  both effects are contrasts at a fixed level of the other factor.

Physical reading: first-order upwinding adds a numerical viscosity of about
|u| h / 2 (h the cell size). On these meshes that is several times the
kinematic viscosity of blood in the sac and tens of times in the parent vessel
at peak flow. The dissipative runs therefore behave like a much lower Reynolds
number flow: the sac vortex is smooth, periodic and more strongly driven, its
wall shear is higher, and no instability develops. Refining the mesh with upwinding kept that
behaviour (TAWSS resolution effect 0.029), so the numerics, not the
resolution, set the result. The gaps in TAWSS and in the instability flag are
larger than the HR mesh change measured in E0 (14.9% for TAWSS); the gaps in
SPI magnitude, OSI and fluctuating kinetic energy are not, and are not
interpreted. Median wall time per run was 1173 s for HR, 1008 s for upwind on
the HR mesh and 36 s for NR.

**3. Geometry sensitivity (E2) and 4. uncertainty budget (E3): not run.** With
metrics that change by up to 20% between cycles and are not mesh-converged, a
surrogate over shape would mostly fit numerical and sampling error. The
question of whether geometry or solver dominates each metric is therefore
answered here only on the solver side.
<!-- /results -->

## Methods in brief

Full definitions are in [docs/METHODS.md](docs/METHODS.md); every choice and
deviation is in [docs/DECISIONS.md](docs/DECISIONS.md); a guided tour of the
code is in [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

- **Shapes.** A planar vessel (D = 4 mm) with a bend of angle theta and a
  truncated-ellipse sac on the outer wall, set by aspect ratio AR, size ratio
  SR, neck ratio NR and theta.
- **Flow.** Rigid walls, Newtonian blood, a representative pulsatile waveform
  (not patient-specific) with an analytical Womersley inlet profile; Womersley
  number alpha = (D/2) (omega rho / mu)^(1/2) = 2.75. Re_mean = rho U_mean D / mu
  is 550: the pre-registered rule gave 325, changed post hoc after the E0 mesh
  study (docs/DECISIONS.md).
- **Strategies.** HR: central (`Gauss linear`) convection, second-order
  backward time stepping, fine all-quad mesh, Courant number at most 0.5. NR:
  bounded first-order upwind, Euler, about 4 times fewer cells, 1,000 steps
  per cycle. OpenFOAM 12, PISO.
- **Metrics.** Sac-averaged time-averaged WSS (TAWSS) and maximum TAWSS
  (normalized by the parent vessel), oscillatory shear index (OSI), low-shear
  area fraction (LSA), spectral power index (SPI, Khan et al. 2017: the
  fraction of velocity fluctuation power above 25 Hz) and fluctuating kinetic
  energy (FKE) from 25 sac probes. A shape is flagged unstable when sac SPI
  exceeds 1e-3.
- **Experiments.** E0 verification gates and mesh diagnostics; E1 a 2 x 2
  design (numerics x resolution) on 6 shapes. Planned but not run: E2
  Gaussian-process surrogates (tools), Sobol indices and mutual information
  over the shape box, and E3 the solver effect against the spread from
  segmentation-level shape perturbations; their code is tested and kept.

## Reproduce

```bash
make all      # all CFD (OpenFOAM 12 at /opt/openfoam12) and the report
make report   # figures and results/summary.json from the committed processed data
make test     # unit tests, no OpenFOAM needed
make check    # lint, tests and the document consistency check
```

Run times on 2 cores: `make report` about 10 s, `make test` about 1.5 min,
`make all` about 7 h of CFD (51 runs, of which E0 and its diagnostics take
most; HR runs at Re_mean 550 take about 20 min each).

## Limitations

- **2D.** Real aneurysm flows are 3D; 2D instabilities differ in onset and
  character from 3D transition, so thresholds and Reynolds numbers here do not
  carry over.
- **Idealized shapes,** not patient geometries.
- Rigid walls, Newtonian blood, one representative waveform.
- OpenFOAM finite-volume numerics, not the spectral or finite-element solvers
  used in high-fidelity aneurysm studies.
- E0 failed: at the study Re the HR results are not mesh-converged, change
  between cycles, and rest on 2 analysed cycles. E1 results are unverified;
  only differences much larger than these errors are interpreted.
- Re_mean 550 was chosen after the pre-registered rule (which gave 325), and
  E1, E2 and E3 were downscaled or dropped for the budget (docs/DECISIONS.md).
- The geometric perturbation sizes planned for E3 (5% of AR, SR, NR; 3
  degrees of theta) are assumptions.
- No clinical validity is claimed; nothing here predicts rupture.

## Next steps

- 3D idealized and then public patient-derived geometries.
- A minimally dissipative finite-element solver (for example Oasis) for the
  HR strategy.
- Shape families from a learned generative model instead of a 4-parameter
  family.
- Wall compliance (fluid-structure interaction) and non-Newtonian rheology as
  further uncertainty sources.
- Cheaper detection of instability from short simulations.

## References

- Valen-Sendstad K, Steinman DA (2014). Mind the gap: impact of computational
  fluid dynamics solution strategy on prediction of intracranial aneurysm
  hemodynamics and rupture status indicators. AJNR Am J Neuroradiol 35(3),
  536-543. doi:10.3174/ajnr.A3793
- Khan MO, Valen-Sendstad K, Steinman DA (2015). Narrowing the expertise gap
  for predicting intracranial aneurysm hemodynamics: impact of solver numerics
  versus mesh and time-step resolution. AJNR Am J Neuroradiol 36(7),
  1310-1316. doi:10.3174/ajnr.A4263
- Khan MO, Chnafa C, Gallo D, Molinari F, Morbiducci U, Steinman DA,
  Valen-Sendstad K (2017). On the quantification and visualization of
  transient periodic instabilities in pulsatile flows. J Biomech 52, 179-182.
  doi:10.1016/j.jbiomech.2016.12.037
- MacDonald ME, Cancelliere NM, Pereira VM, Steinman DA (2023). Sensitivity of
  hostile hemodynamics to aneurysm geometry via unsupervised shape
  interpolation. Comput Methods Programs Biomed 241, 107762.
  doi:10.1016/j.cmpb.2023.107762
- Womersley JR (1955). Method for the calculation of velocity, rate of flow
  and viscous drag in arteries when the pressure gradient is known. J Physiol
  127(3), 553-563. doi:10.1113/jphysiol.1955.sp005276
- Sobol IM (2001). Global sensitivity indices for nonlinear mathematical
  models and their Monte Carlo estimates. Math Comput Simul 55(1-3), 271-280.
  doi:10.1016/S0378-4754(00)00270-6
- Saltelli A, Annoni P, Azzini I, Campolongo F, Ratto M, Tarantola S (2010).
  Variance based sensitivity analysis of model output. Design and estimator
  for the total sensitivity index. Comput Phys Commun 181(2), 259-270.
  doi:10.1016/j.cpc.2009.09.018
- Kraskov A, Stoegbauer H, Grassberger P (2004). Estimating mutual
  information. Phys Rev E 69, 066138. doi:10.1103/PhysRevE.69.066138
- Akber S, DeGroot CT, Siddiqui K (2023). Numerical investigation of
  thermo-fluid behaviour in a channel with PCM-filled columns. Int J Therm Sci
  191, 108354. doi:10.1016/j.ijthermalsci.2023.108354

## Acknowledgements

This work uses open-source software:

- [OpenFOAM](https://openfoam.org) 12 (OpenFOAM Foundation) for the flow
  simulations (`foamRun`, `gmshToFoam`, `checkMesh`).
- [gmsh](https://gmsh.info) 4.15 for meshing, through its Python API.
- Python 3.11 with [NumPy](https://numpy.org), [SciPy](https://scipy.org),
  [scikit-learn](https://scikit-learn.org) (Gaussian processes),
  [SALib](https://salib.readthedocs.io) (Sobol indices),
  [Matplotlib](https://matplotlib.org) (figures), [Jinja](https://jinja.palletsprojects.com)
  (case templates), [PyYAML](https://pyyaml.org) and
  [Typer](https://typer.tiangolo.com).
- [uv](https://docs.astral.sh/uv/) for the pinned environment,
  [pytest](https://pytest.org) for tests, [Ruff](https://docs.astral.sh/ruff/)
  for linting and formatting, and GitHub Actions for continuous integration.

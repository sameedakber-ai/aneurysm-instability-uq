# Solver strategy against geometry as sources of uncertainty in flow-instability metrics (idealized 2D aneurysm models)

For idealized 2D aneurysm models, this project asks which source of uncertainty
dominates each hemodynamic metric: the CFD solution strategy or the geometry.
SUMMARY_SENTENCE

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
uncertainty? This repository answers that for a 4-parameter family of
idealized 2D sacs with a verified OpenFOAM setup.

FINDINGS_PLACEHOLDER

## Methods in brief

Full definitions are in [docs/METHODS.md](docs/METHODS.md); every choice and
deviation is in [docs/DECISIONS.md](docs/DECISIONS.md); a guided tour of the
code is in [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

- **Shapes.** A planar vessel (D = 4 mm) with a bend of angle theta and a
  truncated-ellipse sac on the outer wall, set by aspect ratio AR, size ratio
  SR, neck ratio NR and theta.
- **Flow.** Rigid walls, Newtonian blood, a representative pulsatile waveform
  (not patient-specific) with an analytical Womersley inlet profile; Womersley
  number alpha = 2.75. Re_mean = rho U_mean D / mu is chosen in E0 by a
  pre-registered rule.
- **Strategies.** HR: central (`Gauss linear`) convection, second-order
  backward time stepping, fine all-quad mesh, Courant number at most 0.5. NR:
  bounded first-order upwind, Euler, about 4 times fewer cells, 1,000 steps
  per cycle. OpenFOAM 12, PISO.
- **Metrics.** Sac-averaged TAWSS and maximum TAWSS (normalized by the parent
  vessel), OSI, low-shear area fraction, spectral power index (SPI, Khan et
  al. 2017) and fluctuating kinetic energy from 25 sac probes.
- **Experiments.** E0 verification gates; E1 a 2 x 2 design (numerics x
  resolution); E2 Gaussian-process surrogates, Sobol indices and mutual
  information over the shape box (HR only); E3 the solver effect |HR - NR|
  against the 90% spread from segmentation-level shape perturbations. The
  surrogates, Sobol indices and mutual information are tools serving the
  hemodynamic question.

## Reproduce

```bash
make all      # all CFD (OpenFOAM 12 at /opt/openfoam12) and the report
make report   # figures and results/summary.json from the committed processed data
make test     # unit tests, no OpenFOAM needed
make check    # lint, tests and the document consistency check
```

REPRODUCE_TIMES

## Limitations

- **2D.** Real aneurysm flows are 3D; 2D instabilities differ in onset and
  character from 3D transition, so thresholds and Reynolds numbers here do not
  carry over.
- **Idealized shapes,** not patient geometries.
- Rigid walls, Newtonian blood, one representative waveform.
- OpenFOAM finite-volume numerics, not the spectral or finite-element solvers
  used in high-fidelity aneurysm studies.
- The geometric perturbation sizes (5% of AR, SR, NR; 3 degrees of theta) are
  assumptions.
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

<!-- Acknowledgements and tooling note: to be written by the author -->

# Decisions and deviations

Every default taken where the specification left a choice, and every deviation
from it, is listed here with the reason. Entries are in the order they were made.

## Setup

- **Reused code.** Modules were copied and adapted (no cross-repository
  dependency) from the author's earlier projects `synjet-cooling-surrogate`,
  `pcm-heatsink-surrogate` and `pcm-bayescal`: the typed YAML configuration
  loader, the content-addressed result cache, the thread-pool runner, the
  Jinja2 case rendering and OpenFOAM process handling, the Gaussian-process
  wrapper and the Sobol wrapper.
- **Cores.** 2 concurrent serial OpenFOAM runs (the default). The machine has 2
  physical cores (4 hardware threads) and 15 GB RAM.
- **Git and GitHub.** Commits use the author's configured git identity. The
  repository is created private under the authenticated GitHub account.
- **Agent rules file.** The local `CLAUDE.md` holds working rules and is not
  tracked, following the author's earlier repositories.
- **Versions.** Python 3.11 managed by uv 0.12.3 (lock file committed);
  OpenFOAM 12 (openfoam.org) at `/opt/openfoam12`; gmsh 4.15.2 from the Python
  wheel (the system gmsh 4.12.1 is not used).

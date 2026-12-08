# Reproduce everything: make all (CFD, hours on 2 cores) or make report (from
# the committed processed data, no OpenFOAM needed).
UV ?= uv
RUN = $(UV) run aiuq

.PHONY: all cfd e0 e1 v2 e2 e3 report test lint check clean-runs

all: cfd report

# E2 and E3 are not part of the reported results (docs/DECISIONS.md); their
# targets are kept for a later, verified setup.
cfd: e0 e1 v2

e0:
	$(RUN) womersley
	$(RUN) pilots
	$(RUN) studies
	$(RUN) diagnostics

e1:
	$(RUN) e1

# v2: verification of the HR solution, then E1 on the verified level
v2:
	$(RUN) v2-v1
	$(RUN) v2-mesh
	$(RUN) v2-e1

e2:
	$(RUN) e2

e3:
	$(RUN) e3

report:
	$(RUN) report

test:
	$(UV) run pytest -q

lint:
	$(UV) run ruff check src tests scripts
	$(UV) run ruff format --check src tests scripts

check: lint test
	$(UV) run python scripts/check_docs.py

clean-runs:
	rm -rf runs

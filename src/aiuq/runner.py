"""Bounded-parallel execution of CFD runs.

Each OpenFOAM run is a chain of serial external processes, so a thread pool of
``n_workers`` threads keeps at most ``n_workers`` solver processes busy (the
compute-courtesy limit, 2 by default). Cache hits return immediately.
Adapted from the author's ``pcm-heatsink-surrogate`` and
``synjet-cooling-surrogate`` projects.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from aiuq.cache import ResultCache
from aiuq.cfd.run import run_case
from aiuq.cfd.strategies import RunSpec
from aiuq.config import Config

log = logging.getLogger(__name__)


def run_specs(
    cfg: Config,
    specs: Sequence[RunSpec],
    cache: ResultCache,
    runs_dir: Path,
    n_workers: int | None = None,
    fallback: bool = True,
) -> list[dict[str, Any]]:
    """Run specs concurrently; records are returned in input order.

    With ``fallback``, a low-dissipation run on the fine resolution (HR) that
    diverges with the primary convection scheme is repeated with the fallback
    scheme; both records are kept in the cache and the fallback record is
    returned with ``fallback_of`` set.
    """
    n = n_workers or int(cfg.compute.n_workers)
    out: list[dict[str, Any] | None] = [None] * len(specs)

    def one(spec: RunSpec) -> dict[str, Any]:
        rec = run_case(cfg, spec, cache, runs_dir)
        if (
            fallback
            and rec["status"] != "ok"
            and spec.numerics == "low_dissipation"
            and spec.resolution == "fine"
            and not spec.use_fallback
        ):
            log.warning("HR run %s diverged; repeating with the fallback scheme", rec["key"])
            rec2 = run_case(cfg, spec.with_(use_fallback=True), cache, runs_dir)
            rec2 = dict(rec2, fallback_of=rec["key"])
            return rec2
        return rec

    with ThreadPoolExecutor(max_workers=max(1, n)) as pool:
        futs = {pool.submit(one, s): i for i, s in enumerate(specs)}
        for k, fut in enumerate(as_completed(futs), start=1):
            i = futs[fut]
            rec = fut.result()
            out[i] = rec
            m = rec.get("metrics", {})
            log.info(
                "[%d/%d] %s %s Re=%g %s: status=%s spi=%s tawss=%s wall=%.0fs",
                k,
                len(specs),
                rec["cell"],
                specs[i].shape,
                specs[i].re,
                rec["key"],
                rec["status"],
                f"{m['spi']:.4f}" if "spi" in m else "-",
                f"{m['tawss']:.4f}" if "tawss" in m else "-",
                rec.get("wall_time_s", 0.0),
            )
    return [r for r in out if r is not None]

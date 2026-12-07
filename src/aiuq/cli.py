"""Command-line entry points (``uv run aiuq <command>``)."""

from __future__ import annotations

from pathlib import Path

import typer

from aiuq.config import load_config
from aiuq.experiments.common import ROOT, paths, setup_logging, write_json

app = typer.Typer(add_completion=False, no_args_is_help=True)
CONFIG = typer.Option(ROOT / "configs" / "default.yaml", "--config", help="YAML configuration")


def _cfg(config: Path):
    cfg = load_config(config)
    setup_logging(paths(cfg)["results"] / "logs" / "aiuq.log")
    return cfg


@app.command()
def womersley(config: Path = CONFIG) -> None:
    """E0 stage 1-2: Womersley channel and synthetic SPI checks."""
    from aiuq.experiments import e0_verify as e0

    cfg = _cfg(config)
    out = {
        "hr": e0.womersley_check(cfg, "low_dissipation", "fine"),
        "nr": e0.womersley_check(cfg, "dissipative", "coarse"),
        "spi": e0.synthetic_spi_check(cfg),
    }
    for k in ("hr", "nr"):
        r = out[k]
        print(
            k,
            "L2",
            r["velocity_l2"],
            "amp",
            r["wss_amplitude_error"],
            "phase",
            r["wss_phase_error_deg"],
        )
    print("spi", out["spi"]["max_error"])
    write_json(
        paths(cfg)["processed"] / "e0" / "stage12.json",
        {k: {kk: vv for kk, vv in v.items() if kk not in ("profiles",)} for k, v in out.items()},
    )


@app.command()
def pilots(config: Path = CONFIG) -> None:
    """E0 stage 3: Re pilots, instability threshold and Re selection."""
    from aiuq.experiments import e0_verify as e0

    cfg = _cfg(config)
    out = e0.run_pilots(cfg)
    write_json(paths(cfg)["processed"] / "e0" / "pilots.json", out)
    print(out["threshold"], out["selection"])


if __name__ == "__main__":
    app()

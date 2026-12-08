"""v2 driver logic without OpenFOAM: level choice, waveform peak and the
wall-time budget cap."""

import pytest

from aiuq.cfd.strategies import RunSpec
from aiuq.experiments import v2


def st(tawss: float, tse: float, spi: float, sse: float) -> dict:
    d = {m: {"mean": 1.0, "se": 0.0} for m in v2.STAT_METRICS}
    d["tawss"] = {"mean": tawss, "se": tse}
    d["spi"] = {"mean": spi, "se": sse}
    return d


def test_choose_level_coarsest_unresolved(cfg):
    levels = {
        "nr": st(0.5, 0.01, 0.01, 0.001),  # far from hr
        "hr": st(0.80, 0.02, 0.050, 0.010),
        "hr_fine": st(0.82, 0.02, 0.060, 0.010),  # within 2 SE of hr
        "hr_finer": st(0.81, 0.02, 0.055, 0.010),
    }
    c = v2.choose_level(cfg, levels)
    assert c["chosen"] == "hr" and c["converged"]
    assert not c["steps"][0]["tawss_ok"]


def test_choose_level_none_qualifies(cfg):
    levels = {
        "hr": st(0.80, 0.001, 0.05, 0.001),
        "hr_fine": st(0.90, 0.001, 0.08, 0.001),
    }
    c = v2.choose_level(cfg, levels)
    assert c["chosen"] == "hr_fine" and not c["converged"]


def test_choose_level_tolerance_counts(cfg):
    # resolved but within the v1 tolerances (3 % TAWSS, 15 % SPI): qualifies
    levels = {"hr": st(1.00, 0.0, 0.100, 0.0), "hr_fine": st(1.02, 0.0, 0.110, 0.0)}
    assert v2.choose_level(cfg, levels)["chosen"] == "hr"


def test_peak_ratio_and_strouhal(cfg):
    q, tp = v2.peak_ratio(cfg)
    assert 1.5 < q < 4.0 and 0.0 <= tp < 1.0
    shape = [1.6, 2.0, 1.0, 45.0]
    st_ = v2.strouhal(cfg, shape, 400.0, 30.0)
    assert st_ == pytest.approx(30.0 * cfg.geometry.D / (cfg.u_mean(400.0) * q))
    assert v2.strouhal(cfg, shape, 400.0, None) is None


def test_budget_cap_stops_new_runs(cfg, tmp_path, monkeypatch):
    p = {"runs": tmp_path / "runs", "processed": tmp_path, "cache": tmp_path / "c"}
    monkeypatch.setattr(v2, "paths", lambda _cfg: p)
    from aiuq.cache import ResultCache

    monkeypatch.setattr(v2, "cache", lambda _cfg: ResultCache(p["cache"]))
    calls = []

    def fake_run(_cfg, spec, c, _d):
        calls.append(spec)
        rec = {"key": v2.cache_key(_cfg, spec), "status": "ok", "wall_time_s": 50 * 3600.0}
        c.put(rec["key"], rec, None)
        return rec

    monkeypatch.setattr(v2, "run_case", fake_run)
    specs = [RunSpec((1.6, 2.0, 1.0, 45.0), 550.0, nu_factor=f) for f in (2.0, 4.0, 8.0)]
    recs = v2.run_budgeted(cfg, specs)
    # each fake run uses 50 h of run time = 25 h of wall time on 2 cores: two
    # runs start together, the third finds the cap (24 h) reached
    assert [r["status"] for r in recs] == ["ok", "ok", "not run (budget)"]
    assert len(calls) == 2
    again = v2.run_budgeted(cfg, specs[:1])  # cached runs are returned, not rerun
    assert again[0]["status"] == "ok" and len(calls) == 2

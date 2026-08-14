"""Block 1 gate as an executable test.

The eight quantities below are asserted as hard numbers, not tolerances. A
regression here is a panel-construction bug by definition (spec §1: "treat a
material discrepancy as a panel-construction bug"), so a soft check would defeat
the purpose.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from conftest import requires_clinical_data  # noqa: E402

import panel as P  # noqa: E402
from utils import load_config  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def built(cfg):
    cache = cfg.path("panel_cache")
    if cache.exists():
        pan = pd.read_parquet(cache)
    else:
        pan = P.build_panel(cfg)
    return pan, P.episode_summary(cfg, pan)


@requires_clinical_data
def test_episode_count(built):
    pan, _ = built
    assert pan["episode_id"].nunique() == 139


@requires_clinical_data
def test_window_rows_and_validity(built):
    pan, _ = built
    assert len(pan) == 127482
    assert int(pan["valid"].sum()) == 123630
    assert pan["valid"].mean() == pytest.approx(0.9698, abs=5e-4)


@requires_clinical_data
def test_median_window_length(built):
    _, summary = built
    assert summary["window_s"].median() == 816


@requires_clinical_data
def test_baseline_bradycardia_count(cfg, built):
    _, summary = built
    assert int((summary["hr_baseline"] < cfg["recovery_threshold"]).sum()) == 74


@requires_clinical_data
def test_ventilation_coverage(built):
    pan, summary = built
    assert int(summary["vent_onsets"].sum()) == 688
    assert int((pan.groupby("episode_id")[P.VENT].max() > 0).sum()) == 139


@requires_clinical_data
def test_suction_coverage(built):
    pan, _ = built
    per_episode = pan.groupby("episode_id")[
        ["Suction with a Tube", "Suction with Penguin", "Suction with Bulb"]
    ].max()
    assert int((per_episode["Suction with a Tube"] > 0).sum()) == 0
    assert int((per_episode["Suction with Bulb"] > 0).sum()) == 0
    assert int((per_episode["Suction with Penguin"] > 0).sum()) == 38


@requires_clinical_data
def test_domain_constraints(cfg, built):
    pan, _ = built
    checks = P.assert_domain_constraints(cfg, pan)
    assert checks["suction_multi_device_seconds"] == 0
    assert checks["vent_suction_cooccurring_seconds"] == 0
    assert checks["drying_without_stimulation_seconds"] == 0
    assert checks["stimulation_without_drying_seconds"] > 0


@requires_clinical_data
def test_position_zero_is_always_valid(built):
    """The trim contract: pos == 0 is the first valid second, in every episode."""
    pan, _ = built
    first = pan[pan["pos"] == 0]
    assert len(first) == 139
    assert bool(first["valid"].all())


@requires_clinical_data
def test_positions_are_contiguous_seconds(built):
    """`pos` must equal seconds from window start, or positional indexing lies."""
    pan, _ = built
    sizes = pan.groupby("episode_id")["pos"].agg(["size", "min", "max", "nunique"])
    assert (sizes["min"] == 0).all()
    assert (sizes["max"] == sizes["size"] - 1).all()
    assert (sizes["nunique"] == sizes["size"]).all()


@requires_clinical_data
def test_missing_hr_never_enters_valid(cfg, built):
    """The no-contact sentinel must never be readable as a heart rate."""
    pan, _ = built
    hr, sq = cfg["data"]["col_hr"], cfg["data"]["col_sq"]
    v = pan[pan["valid"]]
    assert int((v[hr] <= 0).sum()) == 0
    assert int((v[sq] < cfg["preprocessing"]["valid_sq_min"]).sum()) == 0


@requires_clinical_data
def test_gate1_report_all_pass(cfg, built):
    pan, summary = built
    report = P.gate1_report(cfg, pan, summary)
    failed = report.loc[~report["pass"], "quantity"].tolist()
    assert not failed, f"Gate 1 failed on {failed}"

"""Block 2 gate as an executable test.

Beyond the arm sizes, these tests pin the *temporal contract* of the landmark
design: nothing after L may leak into W or A, and nothing at or before L may
leak into Y. That contract is what the whole identification argument rests on,
and it is silent when broken — the estimates stay finite and plausible.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from conftest import requires_clinical_data  # noqa: E402

import cohort as C  # noqa: E402
import panel as P  # noqa: E402
from utils import load_config  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def panel(cfg):
    return pd.read_parquet(cfg.path("panel_cache"))


@pytest.fixture(scope="module")
def design(cfg, panel):
    return C.episode_design_frame(cfg, panel)


@requires_clinical_data
def test_both_eligibility_rules_exist(cfg):
    """Spec §7: both rules must exist regardless of which is selected."""
    assert set(C.ELIGIBILITY_RULES) == {"baseline_bradycardic", "landmark_bradycardic"}
    assert cfg["eligibility"] in C.ELIGIBILITY_RULES
    assert cfg["eligibility_sensitivity"] in C.ELIGIBILITY_RULES


@requires_clinical_data
def test_primary_cohort_arms(cfg, design):
    c = C.build_cohort(cfg, design, "baseline_bradycardic")
    assert len(c) == 46
    assert int((c["A"] == 1).sum()) == 21
    assert int((c["A"] == 0).sum()) == 25


@requires_clinical_data
def test_sensitivity_cohort_arms(cfg, design):
    c = C.build_cohort(cfg, design, "landmark_bradycardic")
    assert len(c) == 63
    assert int((c["A"] == 1).sum()) == 26
    assert int((c["A"] == 0).sum()) == 37


@requires_clinical_data
def test_open_design_question_count(cfg, design):
    """13, not single digits — the spec's pre-specified tiebreak does not fire."""
    odq = C.open_design_question(cfg, design)
    n = odq.loc[odq["cell"] == "bradycardic at L only", "n"].iloc[0]
    assert n == 13
    assert odq.loc[odq["cell"] == "TIEBREAK: count is single-digit", "n"].iloc[0] == 0


@requires_clinical_data
def test_eligible_are_actually_at_risk(cfg, design):
    """No enrolled unit may have already recovered before the landmark."""
    c = C.build_cohort(cfg, design, "baseline_bradycardic")
    assert (c["hr_max_pre_L"] < cfg["recovery_threshold"]).all()
    assert (c["hr_baseline"] < cfg["recovery_threshold"]).all()


@requires_clinical_data
def test_outcome_never_silently_zero(cfg, design):
    """Short follow-up with no recovery is undefined, not a non-event."""
    truncated = design[~design["full_followup"]]
    assert truncated["Y"].isna().equals(~truncated["Y"].notna())
    for _, r in truncated.iterrows():
        assert r["Y"] != 0 or bool(r["full_followup"])


@requires_clinical_data
def test_treatment_definitions_agree_on_this_data(cfg, panel):
    """`active_before_L` and `onset_before_L` coincide here; assert it explicitly."""
    import copy

    other = copy.deepcopy(cfg.data)
    other["treatment_def"] = "onset_before_L"
    alt = C.episode_design_frame(type(cfg)(other, cfg.hash, cfg.source), panel)
    base = C.episode_design_frame(cfg, panel)
    assert alt["A"].tolist() == base["A"].tolist()


@requires_clinical_data
def test_covariates_are_complete_in_primary_cohort(cfg, design):
    """Every adjustment covariate must be present for every enrolled unit."""
    c = C.build_cohort(cfg, design, cfg["eligibility"])
    for col in cfg["adjustment_set"]:
        assert col in c.columns, f"{col} missing from cohort"
        assert not c[col].isna().any(), f"{col} has {int(c[col].isna().sum())} missing values"


@requires_clinical_data
def test_no_post_landmark_leakage_into_covariates(cfg, panel, design):
    """W and A recomputed on a panel truncated at L must be unchanged.

    If any covariate or the treatment silently read a second at or after the
    landmark, deleting those seconds would move it. Y is expected to change and
    is excluded from the comparison.
    """
    L = cfg["landmark_s"]
    truncated = panel[panel["pos"] < L].copy()
    alt = C.episode_design_frame(cfg, truncated).set_index("episode_id")
    base = design.set_index("episode_id")
    cols = [*cfg["adjustment_set"], "A"]
    common = base.index.intersection(alt.index)
    assert len(common) == 139
    for col in cols:
        pd.testing.assert_series_equal(
            base.loc[common, col], alt.loc[common, col], check_names=False,
            obj=f"{col} changed when post-landmark seconds were removed",
        )


@requires_clinical_data
def test_outcome_reads_only_the_horizon(cfg, panel, design):
    """Y must be insensitive to everything after L+T."""
    L, T = cfg["landmark_s"], cfg["horizon_s"]
    truncated = panel[panel["pos"] <= L + T].copy()
    alt = C.episode_design_frame(cfg, truncated).set_index("episode_id")
    base = design.set_index("episode_id")
    # Episodes that lose full follow-up under truncation are excluded: their Y
    # legitimately becomes undefined.
    keep = base.index[base["full_followup"] & alt["full_followup"].reindex(base.index).fillna(False)]
    assert len(keep) > 100
    assert base.loc[keep, "Y"].equals(alt.loc[keep, "Y"])


@requires_clinical_data
def test_gate2_passes(cfg, design):
    cohorts = C.cohort_table(cfg, design)
    report = C.gate2_report(cfg, cohorts)
    failed = report.loc[~report["pass"], "check"].tolist()
    assert not failed, f"Gate 2 failed on {failed}"

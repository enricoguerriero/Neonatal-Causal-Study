"""Block 3 estimator tests.

Two jobs. First, prove the estimators recover a known answer on synthetic data
where the truth is constructed — without that, "all four agree" only shows they
are wrong in the same way. Second, one test per defect class the prior analysis
programme documented, each of which returned finite, plausible, wrong numbers on
real data and none of which is visible without a case built to expose it.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import estimators as E  # noqa: E402
from inference import cluster_bootstrap, evalue_risk_difference, iid_se_risk_difference, mde  # noqa: E402
from utils import Config, load_config  # noqa: E402


def synthetic_config(base: Config, covariates: list[str], **overrides) -> Config:
    data = copy.deepcopy(base.data)
    data["adjustment_set"] = covariates
    data.update(overrides)
    return Config(data=data, hash=base.hash, source=base.source)


def expit(z):
    return 1 / (1 + np.exp(-z))


def make_trial(n=4000, tau=1.0, confounding=0.0, seed=7):
    """Synthetic cohort with a computable true ATE.

    ``confounding`` controls how strongly W drives treatment. At 0 the design is
    a randomised trial and every estimator must recover the truth; above 0 the
    estimators must still recover it, because W is fully observed.
    """
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=n)
    w2 = rng.normal(size=n)
    a = rng.binomial(1, expit(confounding * (w1 + 0.5 * w2)))
    logit_y = -0.3 + 0.9 * w1 - 0.6 * w2 + tau * a
    y = rng.binomial(1, expit(logit_y))
    truth = float(np.mean(expit(logit_y - tau * a + tau) - expit(logit_y - tau * a)))
    df = pd.DataFrame(
        {"episode_id": [f"e{i}" for i in range(n)], "w1": w1, "w2": w2, "A": a, "Y": y}
    )
    return df, truth


@pytest.fixture(scope="module")
def base_cfg():
    return load_config()


@pytest.fixture(scope="module")
def trial_cfg(base_cfg):
    return synthetic_config(base_cfg, ["w1", "w2"], propensity_clip=0.01, crossfit_folds=5)


# --- known-truth recovery -------------------------------------------------


@pytest.mark.parametrize("name", ["gcomp", "ipw", "aipw", "tmle"])
def test_recovers_known_ate_under_randomisation(trial_cfg, name):
    df, truth = make_trial(confounding=0.0)
    psi = E.ESTIMATORS[name](trial_cfg, df, "logistic")
    assert abs(psi - truth) < 0.03, f"{name}: {psi:.4f} vs truth {truth:.4f}"


@pytest.mark.parametrize("name", ["gcomp", "ipw", "aipw", "tmle"])
def test_recovers_known_ate_under_observed_confounding(trial_cfg, name):
    """W drives both treatment and outcome, but W is observed, so adjustment works."""
    df, truth = make_trial(confounding=1.2)
    psi = E.ESTIMATORS[name](trial_cfg, df, "logistic")
    assert abs(psi - truth) < 0.04, f"{name}: {psi:.4f} vs truth {truth:.4f}"


def test_unadjusted_contrast_is_biased_when_adjustment_is_needed(trial_cfg):
    """Sanity on the test itself: the confounded case must actually be confounded."""
    df, truth = make_trial(confounding=1.2)
    y, a = df["Y"].to_numpy(), df["A"].to_numpy()
    crude = y[a == 1].mean() - y[a == 0].mean()
    assert abs(crude - truth) > 0.05


# --- defect class 1: exposure leakage -------------------------------------


def test_exposure_leakage_is_rejected(base_cfg):
    """A covariate that is a function of treatment must raise, not be adjusted for."""
    df, _ = make_trial(n=400)
    df["t_since_vent"] = np.where(df["A"] == 1, 0.0, df["w1"].abs() + 1.0)
    cfg = synthetic_config(base_cfg, ["w1", "t_since_vent"])
    with pytest.raises(ValueError, match="exposure leakage"):
        E.assert_no_exposure_leakage(cfg, df)


def test_clean_covariates_pass_the_leakage_guard(trial_cfg):
    df, _ = make_trial(n=400)
    assert E.assert_no_exposure_leakage(trial_cfg, df)["offenders"] == 0


# --- defect class 2: unnormalised doubly-robust weights -------------------


@pytest.mark.parametrize("name", ["gcomp", "ipw", "aipw", "tmle"])
def test_estimate_cannot_leave_the_risk_difference_range(base_cfg, name):
    """A risk difference lives in [-1, 1]. The prior programme once printed +1458.

    Severe propensity imbalance with a loose clip is the configuration that
    breaks an unnormalised Horvitz-Thompson form.
    """
    df, _ = make_trial(n=1200, confounding=3.0, seed=11)
    cfg = synthetic_config(base_cfg, ["w1", "w2"], propensity_clip=0.001, crossfit_folds=5)
    psi = E.ESTIMATORS[name](cfg, df, "logistic")
    assert -1.0 <= psi <= 1.0, f"{name} returned {psi}, outside the range of a risk difference"


def test_tmle_is_a_substitution_estimator(trial_cfg):
    """TMLE's fluctuated outcome predictions must stay valid probabilities."""
    df, _ = make_trial(n=800, confounding=2.0)
    fit = E._tmle_fit(trial_cfg, E.unpack(trial_cfg, df), "logistic")
    assert np.all((fit["q1"] >= 0) & (fit["q1"] <= 1))
    assert np.all((fit["q0"] >= 0) & (fit["q0"] <= 1))


def test_tmle_fluctuation_solves_the_efficient_score(trial_cfg):
    """The point of the targeting step: the score equation must be solved."""
    df, _ = make_trial(n=800, confounding=1.0)
    d = E.unpack(trial_cfg, df)
    fit = E._tmle_fit(trial_cfg, d, "logistic")
    qa = np.where(d.a == 1, fit["q1"], fit["q0"])
    ha = np.where(d.a == 1, 1 / fit["e"], -1 / (1 - fit["e"]))
    assert abs(float(np.mean(ha * (d.y - qa)))) < 1e-6


# --- defect class 3: regularisation silently disabling adjustment ---------


def test_regularisation_report_exposes_the_penalty(base_cfg):
    """Heavy shrinkage must show up as a smaller adjustment shift, not vanish."""
    df, truth = make_trial(n=300, confounding=1.5, seed=5)
    cfg = synthetic_config(base_cfg, ["w1", "w2"], propensity_clip=0.05, crossfit_folds=5)
    rep = E.regularisation_report(cfg, df)
    assert set(rep["learner"]) == {"logistic", "logistic_unpenalised"}
    assert rep["adjustment_shift"].abs().max() > 0
    assert rep["penalised_shift_over_unpenalised"].notna().any()


def test_heavy_penalty_annihilates_the_estimate(base_cfg):
    """Defect class 3, made to happen on purpose.

    In this parameterisation the treatment enters the outcome model as just
    another coefficient, so shrinkage does not merely disable *adjustment* — it
    shrinks the treatment coefficient too and drives the estimate to zero. That
    is the worse version of the defect: a heavily penalised nuisance returns a
    confident null that reflects the penalty rather than the data, and nothing
    about the output announces it.
    """
    df, truth = make_trial(n=300, confounding=1.5, seed=5)
    cfg = synthetic_config(base_cfg, ["w1", "w2"], propensity_clip=0.01)

    original = E.make_learner

    def crushed(kind, seed):
        if kind == "logistic":
            return original("logistic", seed).set_params(clf__C=1e-6)
        return original(kind, seed)

    E.make_learner = crushed
    try:
        psi_crushed = E.psi_gcomp(cfg, df, "logistic")
    finally:
        E.make_learner = original
    psi_normal = E.psi_gcomp(cfg, df, "logistic")

    assert abs(psi_crushed) < 0.01, f"expected shrinkage to the null, got {psi_crushed}"
    assert abs(psi_normal - truth) < abs(psi_crushed - truth)


# --- defect class 4: outcome-model extrapolation off common support -------


def test_overlap_diagnostics_detect_absent_common_support(base_cfg):
    """When the arms occupy disjoint covariate regions, say so before estimating."""
    rng = np.random.default_rng(3)
    n = 400
    a = np.repeat([0, 1], n // 2)
    w = np.where(a == 1, rng.normal(4, 0.4, n), rng.normal(-4, 0.4, n))
    df = pd.DataFrame(
        {"episode_id": [f"e{i}" for i in range(n)], "w1": w, "w2": rng.normal(size=n),
         "A": a, "Y": rng.binomial(1, 0.4, n)}
    )
    cfg = synthetic_config(base_cfg, ["w1", "w2"], propensity_clip=0.01)
    d = E.unpack(cfg, df)
    diag = E.overlap_diagnostics(cfg, d, E.propensity(cfg, d, "logistic"))
    assert diag["frac_outside_common_support"] > 0.5
    assert diag["e_treated_mean"] > 0.9 and diag["e_control_mean"] < 0.1


def test_propensity_clipping_is_applied(trial_cfg):
    df, _ = make_trial(n=600, confounding=4.0)
    d = E.unpack(trial_cfg, df)
    e = E.propensity(trial_cfg, d, "logistic")
    clip = float(trial_cfg["propensity_clip"])
    assert e.min() >= clip - 1e-12 and e.max() <= 1 - clip + 1e-12


# --- cross-fitting contract -----------------------------------------------


def test_crossfit_never_splits_within_an_episode(base_cfg):
    """Nuisances must never be fit on the observations their score is evaluated at."""
    df, _ = make_trial(n=200)
    # Give each episode several rows, as the Block 4 second-level analyses do.
    df = pd.concat([df.assign(rep=r) for r in range(3)], ignore_index=True)
    cfg = synthetic_config(base_cfg, ["w1", "w2"], crossfit_folds=5)
    d = E.unpack(cfg, df)
    seen = 0
    for train, test in E.crossfit_splits(cfg, d):
        assert not (set(d.groups[train]) & set(d.groups[test]))
        seen += 1
    assert seen == 5


def test_crossfit_rejects_a_non_episode_split_unit(base_cfg):
    df, _ = make_trial(n=100)
    cfg = synthetic_config(base_cfg, ["w1", "w2"], crossfit_split_unit="row")
    with pytest.raises(NotImplementedError):
        list(E.crossfit_splits(cfg, E.unpack(cfg, df)))


# --- inference layer ------------------------------------------------------


def test_cluster_bootstrap_widens_intervals_on_nested_data():
    """The whole reason for clustering: correlated rows carry less information.

    Ten rows per episode, all identical within an episode, so the effective n is
    the episode count and the naive i.i.d. SE understates it badly.
    """
    rng = np.random.default_rng(1)
    n_ep, per = 40, 10
    y_ep = rng.binomial(1, 0.5, n_ep)
    a_ep = rng.binomial(1, 0.5, n_ep)
    df = pd.DataFrame(
        {
            "episode_id": np.repeat([f"e{i}" for i in range(n_ep)], per),
            "Y": np.repeat(y_ep, per),
            "A": np.repeat(a_ep, per),
        }
    )
    draws, fails = cluster_bootstrap(
        lambda b: b.loc[b.A == 1, "Y"].mean() - b.loc[b.A == 0, "Y"].mean(),
        df, np.random.default_rng(2), 400,
    )
    assert fails < 20
    boot_se = float(np.std(draws, ddof=1))
    naive = iid_se_risk_difference(df["Y"].to_numpy(), df["A"].to_numpy())
    assert boot_se / naive > 2.0, f"clustering ratio {boot_se / naive:.2f} — too small"


def test_evalue_is_one_at_the_null():
    assert evalue_risk_difference(0.0, 0.5)["evalue"] == pytest.approx(1.0)


def test_evalue_grows_with_effect_size():
    small = evalue_risk_difference(0.05, 0.5)["evalue"]
    large = evalue_risk_difference(0.30, 0.5)["evalue"]
    assert 1.0 < small < large


def test_mde_is_about_2_8_se():
    assert mde(1.0) == pytest.approx(2.802, abs=0.01)

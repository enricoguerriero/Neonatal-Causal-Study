"""Block 3 — four estimators of the same estimand, built one at a time.

All four target

    psi = E[Y(1)] - E[Y(0)]

identified by the g-formula under the §4 assumptions, and each implements that
identification differently: g-computation models the outcome, IPW models
treatment, AIPW/DML and TMLE model both and stay consistent if either is right.
They will not agree exactly at n=46. A tenfold divergence is a bug; a spread is
information about which modelling bet the data punishes.

Four failure modes are guarded explicitly, because the prior analysis programme
on this dataset documented all four returning finite, plausible, wrong numbers:

1. Exposure leakage — any covariate derived from the treated group's own
   activity predicts treatment perfectly. ``assert_no_exposure_leakage``.
2. Unnormalised doubly-robust weights — a weighted sum over controls divided by
   a treated-row count once returned +1458 bpm. Every weighted mean here is
   Hájek-normalised, so it is a difference of weighted means and cannot leave
   the range of the outcome.
3. L2 shrinkage silently disabling adjustment — the penalty that prevents
   separation is also what destroys the large opposing coefficients adjustment
   needs. ``regularisation_report`` fits penalised and unpenalised side by side
   so the penalty's effect is a reported number.
4. Outcome-model extrapolation off common support — clinicians act where almost
   no untreated unit exists, so the control model must extrapolate.
   ``overlap_diagnostics`` quantifies it before any estimate is read.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from inference import (
    Estimate,
    cluster_bootstrap,
    iid_se_risk_difference,
    percentile_ci,
    wald_p,
)
from utils import Config, rng_for

EPS = 1e-6


# --------------------------------------------------------------------------
# Nuisance learners
# --------------------------------------------------------------------------


def make_learner(kind: str, seed: int):
    """Nuisance learner by name. Logistic is primary, GBM is the sensitivity arm."""
    if kind == "logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                # L2 with a moderate C: strong enough to prevent separation at
                # EPV ~3, weak enough that adjustment survives. The cost is
                # measured, not assumed — see regularisation_report.
                ("clf", LogisticRegression(l1_ratio=0, C=1.0, max_iter=5000, random_state=seed)),
            ]
        )
    if kind == "logistic_unpenalised":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(l1_ratio=0, C=np.inf, max_iter=5000, random_state=seed)),
            ]
        )
    if kind == "gbm":
        return GradientBoostingClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.05,
            min_samples_leaf=5, subsample=1.0, random_state=seed,
        )
    raise KeyError(f"unknown learner {kind!r}")


def _fit_predict_proba(model, X_fit, y_fit, X_pred) -> np.ndarray:
    """Fit and predict P(y=1), tolerating a degenerate outcome in a fold.

    With 46 units and 5 folds a resampled fold can be all-events or no-events.
    Returning the constant rate is correct there; silently crashing or emitting
    0.5 would not be.
    """
    y_fit = np.asarray(y_fit)
    if np.unique(y_fit).size < 2:
        return np.full(len(X_pred), float(y_fit.mean()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X_fit, y_fit)
    return model.predict_proba(X_pred)[:, 1]


@dataclass
class Data:
    """The cohort, unpacked into the arrays every estimator needs."""

    X: np.ndarray          # covariates W
    a: np.ndarray          # treatment A
    y: np.ndarray          # outcome Y
    groups: np.ndarray     # episode_id, for cross-fitting splits
    columns: list[str]

    @property
    def n(self) -> int:
        return len(self.y)

    def with_treatment(self, value: int) -> np.ndarray:
        """Design matrix with A set to a constant — the g-formula's intervention."""
        return np.column_stack([self.X, np.full(self.n, value, dtype=float)])

    @property
    def Xa(self) -> np.ndarray:
        return np.column_stack([self.X, self.a.astype(float)])


def unpack(cfg: Config, df: pd.DataFrame) -> Data:
    cols = list(cfg["adjustment_set"])
    return Data(
        X=df[cols].to_numpy(dtype=float),
        a=df["A"].to_numpy(dtype=int),
        y=df["Y"].to_numpy(dtype=int),
        groups=df[cfg["cluster_unit"]].to_numpy(),
        columns=cols,
    )


def assert_no_exposure_leakage(cfg: Config, df: pd.DataFrame) -> dict:
    """No covariate may be a deterministic function of treatment.

    Defect class 1. A feature that is zero exactly when the exposure is active
    predicts assignment perfectly and produces propensities that look plausible
    and are meaningless. Perfect separation on any single covariate is the
    signature.
    """
    a = df["A"].to_numpy(dtype=int)
    offenders = {}
    for col in cfg["adjustment_set"]:
        v = df[col].to_numpy(dtype=float)
        v1, v0 = v[a == 1], v[a == 0]
        if v1.size == 0 or v0.size == 0:
            continue
        # Separated iff the two arms' ranges do not overlap at all.
        if v1.max() < v0.min() or v0.max() < v1.min():
            offenders[col] = "perfectly separates the arms"
        elif np.unique(v).size == 1:
            offenders[col] = "constant"
    if offenders:
        raise ValueError(f"exposure leakage / degenerate covariates: {offenders}")
    return {"checked": len(cfg["adjustment_set"]), "offenders": 0}


# --------------------------------------------------------------------------
# Propensity score and overlap
# --------------------------------------------------------------------------


def propensity(cfg: Config, d: Data, learner: str, crossfit: bool = False) -> np.ndarray:
    """P(A=1 | W), optionally cross-fitted, always clipped."""
    seed = int(cfg["seed"])
    if not crossfit:
        e = _fit_predict_proba(make_learner(learner, seed), d.X, d.a, d.X)
    else:
        e = np.empty(d.n)
        for train, test in crossfit_splits(cfg, d):
            e[test] = _fit_predict_proba(
                make_learner(learner, seed), d.X[train], d.a[train], d.X[test]
            )
    clip = float(cfg["propensity_clip"])
    return np.clip(e, clip, 1 - clip)


def crossfit_splits(cfg: Config, d: Data):
    """K folds split on ``episode_id``, stratified on treatment.

    Splitting at the episode level is not optional: a nuisance function
    estimated on observations at which its own score is later evaluated makes
    the cross-fitting decorative. The assertion below enforces it rather than
    trusting the splitter.
    """
    if cfg["crossfit_split_unit"] != "episode":
        raise NotImplementedError(f"unsupported crossfit_split_unit: {cfg['crossfit_split_unit']}")
    n_splits = int(cfg["crossfit_folds"])
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(cfg["seed"]))
    for train, test in splitter.split(d.X, d.a, groups=d.groups):
        overlap = set(d.groups[train]) & set(d.groups[test])
        if overlap:
            raise AssertionError(f"episode(s) in both train and test: {sorted(overlap)[:5]}")
        yield train, test


def overlap_diagnostics(cfg: Config, d: Data, e: np.ndarray) -> dict:
    """How much of each arm lives where the other arm does not.

    Defect class 4. Where a treated unit's propensity exceeds every control's,
    the control outcome model has nothing to learn from and must extrapolate;
    the estimate there is the model's opinion, not the data's.
    """
    e1, e0 = e[d.a == 1], e[d.a == 0]
    lo, hi = max(e1.min(), e0.min()), min(e1.max(), e0.max())
    inside = (e >= lo) & (e <= hi)
    clip = float(cfg["propensity_clip"])
    return {
        "e_min": float(e.min()),
        "e_max": float(e.max()),
        "e_treated_mean": float(e1.mean()),
        "e_control_mean": float(e0.mean()),
        "common_support_low": float(lo),
        "common_support_high": float(hi),
        "n_outside_common_support": int((~inside).sum()),
        "frac_outside_common_support": round(float((~inside).mean()), 4),
        "n_at_clip_boundary": int(((e <= clip + EPS) | (e >= 1 - clip - EPS)).sum()),
        "max_ipw_weight": float(max((1 / e[d.a == 1]).max(), (1 / (1 - e[d.a == 0])).max())),
    }


# --------------------------------------------------------------------------
# The four estimators. Each returns a point estimate only; intervals come from
# the cluster bootstrap in run_estimator, so every estimator is interval'd the
# same way and the comparison across them is not confounded by the CI method.
# --------------------------------------------------------------------------


def psi_gcomp(cfg: Config, df: pd.DataFrame, learner: str) -> float:
    """3.1 — fit the outcome regression, standardise over the covariate distribution."""
    d = unpack(cfg, df)
    model = make_learner(learner, int(cfg["seed"]))
    q1 = _fit_predict_proba(model, d.Xa, d.y, d.with_treatment(1))
    model = make_learner(learner, int(cfg["seed"]))
    q0 = _fit_predict_proba(model, d.Xa, d.y, d.with_treatment(0))
    return float(np.mean(q1) - np.mean(q0))


def psi_ipw(cfg: Config, df: pd.DataFrame, learner: str) -> float:
    """3.2 — reweight by the estimated propensity score, Hájek-normalised.

    Defect class 2: the normalisation makes this a difference of weighted means,
    which cannot leave [-1, 1] for a binary outcome. The unnormalised
    Horvitz-Thompson form can, and once did.
    """
    d = unpack(cfg, df)
    e = propensity(cfg, d, learner)
    w1, w0 = d.a / e, (1 - d.a) / (1 - e)
    return float(np.sum(w1 * d.y) / np.sum(w1) - np.sum(w0 * d.y) / np.sum(w0))


def _aipw_scores(cfg: Config, d: Data, learner: str) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fitted augmented scores for each arm."""
    seed = int(cfg["seed"])
    e = np.empty(d.n)
    q1 = np.empty(d.n)
    q0 = np.empty(d.n)
    for train, test in crossfit_splits(cfg, d):
        e[test] = _fit_predict_proba(make_learner(learner, seed), d.X[train], d.a[train], d.X[test])
        q1[test] = _fit_predict_proba(
            make_learner(learner, seed), d.Xa[train], d.y[train], d.with_treatment(1)[test]
        )
        q0[test] = _fit_predict_proba(
            make_learner(learner, seed), d.Xa[train], d.y[train], d.with_treatment(0)[test]
        )
    clip = float(cfg["propensity_clip"])
    e = np.clip(e, clip, 1 - clip)

    # Hájek-normalised weights: each arm's weights sum to n, so each term below
    # is a weighted mean of residuals plus a plug-in, never a raw sum.
    w1, w0 = d.a / e, (1 - d.a) / (1 - e)
    w1 = w1 * (d.n / w1.sum()) if w1.sum() > 0 else w1
    w0 = w0 * (d.n / w0.sum()) if w0.sum() > 0 else w0
    return w1 * (d.y - q1) + q1, w0 * (d.y - q0) + q0


def psi_aipw(cfg: Config, df: pd.DataFrame, learner: str) -> float:
    """3.3 — cross-fitted AIPW / DML, episode-level folds."""
    d = unpack(cfg, df)
    s1, s0 = _aipw_scores(cfg, d, learner)
    return float(np.mean(s1) - np.mean(s0))


def _tmle_fit(cfg: Config, d: Data, learner: str) -> dict:
    """Cross-fitted initial fit, then a one-step logistic fluctuation."""
    seed = int(cfg["seed"])
    e = np.empty(d.n)
    q1 = np.empty(d.n)
    q0 = np.empty(d.n)
    for train, test in crossfit_splits(cfg, d):
        e[test] = _fit_predict_proba(make_learner(learner, seed), d.X[train], d.a[train], d.X[test])
        q1[test] = _fit_predict_proba(
            make_learner(learner, seed), d.Xa[train], d.y[train], d.with_treatment(1)[test]
        )
        q0[test] = _fit_predict_proba(
            make_learner(learner, seed), d.Xa[train], d.y[train], d.with_treatment(0)[test]
        )
    clip = float(cfg["propensity_clip"])
    e = np.clip(e, clip, 1 - clip)
    q1 = np.clip(q1, EPS, 1 - EPS)
    q0 = np.clip(q0, EPS, 1 - EPS)
    qa = np.where(d.a == 1, q1, q0)

    # Clever covariate, and the fluctuation that solves the efficient score.
    h1, h0 = 1 / e, -1 / (1 - e)
    ha = np.where(d.a == 1, h1, h0)
    offset = np.log(qa / (1 - qa))
    eps = _newton_epsilon(d.y, offset, ha)

    def expit(z):
        return 1 / (1 + np.exp(-z))

    q1s = expit(np.log(q1 / (1 - q1)) + eps * h1)
    q0s = expit(np.log(q0 / (1 - q0)) + eps * h0)
    qas = np.where(d.a == 1, q1s, q0s)
    psi = float(np.mean(q1s - q0s))
    ic = ha * (d.y - qas) + (q1s - q0s) - psi
    return {"psi": psi, "epsilon": float(eps), "ic": ic, "e": e, "q1": q1s, "q0": q0s}


def _newton_epsilon(y: np.ndarray, offset: np.ndarray, h: np.ndarray, iters: int = 100) -> float:
    """Solve sum h_i (y_i - expit(offset_i + eps h_i)) = 0 for eps.

    A one-parameter logistic fit with a fixed offset. Newton's method is used
    because sklearn's LogisticRegression has no offset argument, and fitting the
    offset as a free coefficient would target a different quantity.
    """
    eps = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(offset + eps * h)))
        grad = float(np.sum(h * (y - p)))
        hess = float(-np.sum(h * h * p * (1 - p)))
        if abs(hess) < 1e-12:
            break
        step = grad / hess
        eps -= step
        if abs(step) < 1e-10:
            break
    return eps if np.isfinite(eps) else 0.0


def psi_tmle(cfg: Config, df: pd.DataFrame, learner: str) -> float:
    """3.4 — TMLE. A substitution estimator, so it respects the outcome's bounds."""
    return _tmle_fit(cfg, unpack(cfg, df), learner)["psi"]


ESTIMATORS = {
    "gcomp": psi_gcomp,
    "ipw": psi_ipw,
    "aipw": psi_aipw,
    "tmle": psi_tmle,
}


# --------------------------------------------------------------------------
# Running an estimator end to end
# --------------------------------------------------------------------------


def run_estimator(
    cfg: Config,
    df: pd.DataFrame,
    name: str,
    learner: str,
    label: str | None = None,
    n_draws: int | None = None,
    seed_tag: str = "",
) -> Estimate:
    """Point estimate plus an episode-clustered bootstrap interval."""
    fn = ESTIMATORS[name]
    psi = fn(cfg, df, learner)
    draws, failures = cluster_bootstrap(
        lambda b: fn(cfg, b, learner),
        df,
        rng_for(cfg, f"bootstrap:{name}:{learner}:{seed_tag}"),
        n_draws if n_draws is not None else int(cfg["bootstrap_draws"]),
        cluster_col=cfg["cluster_unit"],
    )
    lo, hi = percentile_ci(draws)
    se = float(np.std(draws, ddof=1)) if draws.size > 1 else float("nan")
    naive = iid_se_risk_difference(df["Y"].to_numpy(), df["A"].to_numpy())
    return Estimate(
        name=label or f"{name}:{learner}",
        psi=psi,
        se=se,
        ci_low=lo,
        ci_high=hi,
        method="episode cluster bootstrap (percentile)",
        n=len(df),
        n_boot=int(draws.size),
        boot_fail=failures,
        extra={
            "estimator": name,
            "learner": learner,
            "p_value": wald_p(psi, se),
            "se_iid_naive": naive,
            "se_ratio_cluster_over_iid": round(se / naive, 4) if naive and np.isfinite(naive) else np.nan,
        },
    )


def regularisation_report(cfg: Config, df: pd.DataFrame) -> pd.DataFrame:
    """Defect class 3 — how much of the adjustment does the L2 penalty remove?

    Fits the penalised and unpenalised logistic nuisances side by side. If the
    penalised estimate sits much closer to the unadjusted contrast than the
    unpenalised one does, the penalty is not stabilising the fit, it is
    switching adjustment off.
    """
    y, a = df["Y"].to_numpy(), df["A"].to_numpy()
    unadjusted = float(y[a == 1].mean() - y[a == 0].mean())
    rows = []
    for learner in ("logistic", "logistic_unpenalised"):
        for name in ESTIMATORS:
            psi = ESTIMATORS[name](cfg, df, learner)
            rows.append(
                {
                    "learner": learner,
                    "estimator": name,
                    "psi": round(psi, 5),
                    "unadjusted": round(unadjusted, 5),
                    "adjustment_shift": round(psi - unadjusted, 5),
                }
            )
    out = pd.DataFrame(rows)
    pen = out[out.learner == "logistic"].set_index("estimator")["adjustment_shift"]
    unpen = out[out.learner == "logistic_unpenalised"].set_index("estimator")["adjustment_shift"]
    ratio = (pen.abs() / unpen.abs().replace(0, np.nan)).rename("penalised_shift_over_unpenalised")
    return out.merge(ratio.reset_index(), on="estimator", how="left")

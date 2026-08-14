"""Uncertainty, clustering, and sensitivity arithmetic.

Two units, never conflated (spec §5): the analysis unit is the decision second,
the inference unit is the episode. Everything here clusters on ``episode_id``.

A note on what that buys in Block 3 specifically. The landmark design collapses
each episode to exactly one row, so at that stage cluster and observation
coincide and the cluster bootstrap reduces to an ordinary one — the ratio to the
naive i.i.d. SE is expected to be ~1. That is not a failure of the check; it is
the check reporting that the landmark design has already removed the nesting.
The same functions are applied in Block 4 to second-level analyses where the
nesting is real and the ratio is informative.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Estimate:
    """A point estimate with an interval and the provenance of that interval."""

    name: str
    psi: float
    se: float
    ci_low: float
    ci_high: float
    method: str
    n: int
    n_boot: int = 0
    boot_fail: int = 0
    extra: dict | None = None

    def as_row(self) -> dict:
        row = {
            "estimator": self.name,
            "psi": self.psi,
            "se": self.se,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_method": self.method,
            "n": self.n,
            "n_boot": self.n_boot,
            "boot_fail": self.boot_fail,
        }
        row.update(self.extra or {})
        return row


def cluster_bootstrap(
    fn: Callable[[pd.DataFrame], float],
    data: pd.DataFrame,
    rng: np.random.Generator,
    n_draws: int,
    cluster_col: str = "episode_id",
    alpha: float = 0.05,
) -> tuple[np.ndarray, int]:
    """Resample whole clusters with replacement and refit.

    Resampling clusters rather than rows is what keeps the interval honest under
    within-episode dependence. A draw that fails to fit (a degenerate resample
    with one treatment arm empty, say) is discarded and counted, never silently
    replaced by the point estimate.
    """
    clusters = data[cluster_col].to_numpy()
    unique = np.unique(clusters)
    index_of = {c: np.flatnonzero(clusters == c) for c in unique}

    draws, failures = [], 0
    for _ in range(n_draws):
        picked = rng.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([index_of[c] for c in picked])
        boot = data.iloc[rows].copy()
        # Resampled clusters must stay distinguishable, or a cluster drawn twice
        # would look like one big cluster to anything downstream.
        boot[cluster_col] = np.repeat(np.arange(picked.size), [index_of[c].size for c in picked])
        try:
            value = fn(boot)
        except Exception:
            failures += 1
            continue
        if value is None or not np.isfinite(value):
            failures += 1
            continue
        draws.append(float(value))
    return np.asarray(draws), failures


def percentile_ci(draws: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    if draws.size == 0:
        return float("nan"), float("nan")
    return tuple(np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def iid_se_risk_difference(y: np.ndarray, a: np.ndarray) -> float:
    """Textbook two-sample SE for a risk difference, assuming i.i.d. rows.

    Deliberately naive. Its only purpose is to be divided into the cluster
    bootstrap SE, so that the cost of the i.i.d. assumption is a reported number
    rather than an unexamined default.
    """
    y1, y0 = y[a == 1], y[a == 0]
    if y1.size == 0 or y0.size == 0:
        return float("nan")
    p1, p0 = y1.mean(), y0.mean()
    return float(np.sqrt(p1 * (1 - p1) / y1.size + p0 * (1 - p0) / y0.size))


def evalue_risk_difference(rd: float, p_control: float) -> dict[str, float]:
    """E-value for a risk difference, via the approximate risk ratio.

    The E-value is the minimum strength of association, on the risk-ratio scale,
    that an unmeasured confounder would need with *both* treatment and outcome
    to explain the observed estimate away. Here the unmeasured confounder has a
    name — spontaneous breathing (BB) — so the E-value is the price of the
    exchangeability assumption the design cannot buy.
    """
    p1 = np.clip(p_control + rd, 1e-6, 1 - 1e-6)
    p0 = np.clip(p_control, 1e-6, 1 - 1e-6)
    rr = p1 / p0
    if rr < 1:
        rr = 1 / rr
    return {"risk_ratio": float(rr), "evalue": float(rr + np.sqrt(rr * (rr - 1)))}


def evalue_for_estimate(rd: float, ci_low: float, ci_high: float, p_control: float) -> dict:
    """E-value at the point estimate and at the confidence limit nearest the null.

    The limit matters more than the point: it is the weakest confounding that
    would suffice, given the data's own uncertainty.
    """
    point = evalue_risk_difference(rd, p_control)
    if not np.isfinite(ci_low) or not np.isfinite(ci_high):
        limit = {"risk_ratio": float("nan"), "evalue": float("nan")}
    elif ci_low <= 0 <= ci_high:
        # The interval already contains the null: no confounding is required.
        limit = {"risk_ratio": 1.0, "evalue": 1.0}
    else:
        nearest = ci_low if rd > 0 else ci_high
        limit = evalue_risk_difference(nearest, p_control)
    return {
        "evalue_point": point["evalue"],
        "risk_ratio_point": point["risk_ratio"],
        "evalue_ci_limit": limit["evalue"],
    }


def mde(se: float, power: float = 0.80, alpha: float = 0.05) -> float:
    """Minimum detectable effect at the given power, from an observed SE.

    ``(z_{1-alpha/2} + z_power) * se`` — about 2.8 * se at 80% power and 5%
    two-sided, which is the figure spec §8 asks for.
    """
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * se)


def wald_p(psi: float, se: float) -> float:
    if not np.isfinite(se) or se <= 0:
        return float("nan")
    return float(2 * stats.norm.sf(abs(psi / se)))

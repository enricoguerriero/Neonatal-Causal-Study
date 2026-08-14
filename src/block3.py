"""Block 3 driver — the four estimators, end to end, in the specified order.

Order matters and is not cosmetic. The propensity distribution is plotted and
its overlap quantified *before* any estimate is printed, because poor overlap
discovered afterwards cannot be un-seen: it would be impossible to say whether
a trimming decision was a design choice or a reaction to an estimate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import estimators as E
from inference import Estimate, cluster_bootstrap, evalue_for_estimate, iid_se_risk_difference, mde, percentile_ci, wald_p
from utils import Config, get_logger, load_config, rng_for, write_table


def plot_propensity(cfg: Config, df: pd.DataFrame, log) -> dict:
    """Step 3.2's precondition: look at overlap before looking at any estimate."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = E.unpack(cfg, df)
    diagnostics = {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for row, learner in enumerate((cfg["nuisance_primary"], cfg["nuisance_sensitivity"])):
        for col, crossfit in enumerate((False, True)):
            e = E.propensity(cfg, d, learner, crossfit=crossfit)
            key = f"{learner}_{'crossfit' if crossfit else 'insample'}"
            diagnostics[key] = E.overlap_diagnostics(cfg, d, e)
            ax = axes[row][col]
            bins = np.linspace(0, 1, 21)
            ax.hist(e[d.a == 1], bins=bins, alpha=0.6, label=f"treated (n={int((d.a==1).sum())})")
            ax.hist(e[d.a == 0], bins=bins, alpha=0.6, label=f"control (n={int((d.a==0).sum())})")
            for x in (float(cfg["propensity_clip"]), 1 - float(cfg["propensity_clip"])):
                ax.axvline(x, ls="--", lw=1, color="k")
            ax.set_title(f"{learner} — {'cross-fitted' if crossfit else 'in-sample'}", fontsize=10)
            ax.legend(fontsize=8)
            if row == 1:
                ax.set_xlabel("estimated P(A=1 | W)")
    fig.suptitle(
        f"Propensity by arm — cohort {cfg['eligibility']} (n={len(df)}) — config {cfg.hash}",
        fontsize=11,
    )
    fig.tight_layout()
    out = cfg.path("figures") / "block3_propensity_by_arm.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("wrote %s", out.name)
    return diagnostics


def _boot_one(cfg, df, name, learner, seed_tag, n_draws, chunk_seed):
    fn = E.ESTIMATORS[name]
    rng = np.random.default_rng(chunk_seed)
    return cluster_bootstrap(
        lambda b: fn(cfg, b, learner), df, rng, n_draws, cluster_col=cfg["cluster_unit"]
    )


def run_with_bootstrap(
    cfg: Config, df: pd.DataFrame, name: str, learner: str, seed_tag: str = "", n_jobs: int = 16
) -> Estimate:
    """Point estimate plus an episode-clustered bootstrap, parallelised by chunk.

    Chunk seeds are derived from the master seed, so the interval is identical
    whatever ``n_jobs`` happens to be on the machine that ran it.
    """
    fn = E.ESTIMATORS[name]
    psi = fn(cfg, df, learner)

    total = int(cfg["bootstrap_draws"])
    seeds = rng_for(cfg, f"bootstrap:{name}:{learner}:{seed_tag}").integers(0, 2**62, size=n_jobs)
    per = [total // n_jobs + (1 if i < total % n_jobs else 0) for i in range(n_jobs)]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_boot_one)(cfg, df, name, learner, seed_tag, per[i], int(seeds[i]))
        for i in range(n_jobs)
    )
    draws = np.concatenate([r[0] for r in results]) if results else np.array([])
    failures = sum(r[1] for r in results)

    lo, hi = percentile_ci(draws)
    se = float(np.std(draws, ddof=1)) if draws.size > 1 else float("nan")
    naive = iid_se_risk_difference(df["Y"].to_numpy(), df["A"].to_numpy())
    return Estimate(
        name=f"{name}:{learner}",
        psi=psi, se=se, ci_low=lo, ci_high=hi,
        method="episode cluster bootstrap (percentile)",
        n=len(df), n_boot=int(draws.size), boot_fail=failures,
        extra={
            "estimator": name,
            "learner": learner,
            "p_value": wald_p(psi, se),
            "se_iid_naive": naive,
            "se_ratio_cluster_over_iid": round(se / naive, 4) if naive and np.isfinite(naive) else np.nan,
        },
    )


def reseeded(cfg: Config, seed: int) -> Config:
    """A copy of the config with a different master seed."""
    import copy

    data = copy.deepcopy(cfg.data)
    data["seed"] = seed
    return type(cfg)(data, cfg.hash, cfg.source)


def seed_stability(cfg: Config, df: pd.DataFrame, log, n_seeds: int = 5) -> pd.DataFrame:
    """Refit every estimator under different master seeds.

    G-computation and IPW have no stochastic component here, so they should be
    invariant; AIPW and TMLE re-draw their cross-fitting folds and will not be.
    The spread across seeds is the honest precision of those two at this n —
    a number the bootstrap interval alone does not show, because each bootstrap
    replicate holds the fold assignment fixed.
    """
    seeds = [int(cfg["seed"]) + i for i in range(n_seeds)]
    rows = []
    for name in ("gcomp", "ipw", "aipw", "tmle"):
        for learner in (cfg["nuisance_primary"], cfg["nuisance_sensitivity"]):
            psis = [E.ESTIMATORS[name](reseeded(cfg, s), df, learner) for s in seeds]
            rows.append(
                {
                    "estimator": name,
                    "learner": learner,
                    "psi_mean": round(float(np.mean(psis)), 5),
                    "psi_min": round(float(np.min(psis)), 5),
                    "psi_max": round(float(np.max(psis)), 5),
                    "psi_range": round(float(np.max(psis) - np.min(psis)), 5),
                    "psi_sd": round(float(np.std(psis, ddof=1)), 5),
                    "n_seeds": len(seeds),
                }
            )
    out = pd.DataFrame(rows)
    worst = out.loc[out["psi_range"].idxmax()]
    log.info("largest seed-to-seed swing: %s/%s spans %.4f",
             worst["estimator"], worst["learner"], worst["psi_range"])
    return out


def gate3_report(cfg: Config, results: pd.DataFrame, stability: pd.DataFrame) -> pd.DataFrame:
    """Gate 3 — are the estimates trustworthy *as computations*?

    Not "are they true". Whether the numbers mean anything causally is what
    Block 4 exists to test.
    """
    per_learner = results.groupby("learner")["psi"]
    spreads = (per_learner.max() - per_learner.min()).to_dict()
    finite = results["psi"].abs()
    ratio = float(finite.max() / finite[finite > 1e-6].min()) if (finite > 1e-6).any() else np.inf

    checks = [
        {
            "check": "four estimates x two learner arms, each with an interval",
            "observed": f"{len(results)} estimates, {int(results['ci_low'].notna().sum())} with CI",
            "pass": len(results) == 8 and bool(results["ci_low"].notna().all()),
        },
        {
            "check": "no 10x divergence between estimators (a bug, not a finding)",
            "observed": f"max|psi|/min|psi| = {ratio:.1f}",
            "pass": bool(ratio <= 10),
        },
        {
            "check": "estimator spread within each learner arm",
            "observed": "; ".join(f"{k}: {v:.3f}" for k, v in spreads.items()),
            "pass": True,  # reported, not gated: spread at n=46 is expected
        },
        {
            "check": "bootstrap vs i.i.d. SE ratio recorded",
            "observed": f"median {results['se_ratio_cluster_over_iid'].median():.3f}",
            "pass": bool(results["se_ratio_cluster_over_iid"].notna().all()),
        },
        {
            "check": "bootstrap draws succeeded",
            "observed": f"{int(results['boot_fail'].sum())} failed of {int(results['n_boot'].sum() + results['boot_fail'].sum())}",
            "pass": bool((results["boot_fail"] / (results["n_boot"] + results["boot_fail"])).max() < 0.05),
        },
        {
            "check": "E-value computed at point and at confidence limit",
            "observed": f"point median {results['evalue_point'].median():.2f}",
            "pass": bool(results["evalue_point"].notna().all()),
        },
        {
            # Reported, not gated. A cross-fitted estimator at n=46 that moves
            # with the fold assignment is behaving as expected; the size of the
            # movement is the finding, and suppressing it behind a pass/fail
            # would hide it.
            "check": "seed stability (master seed varied, folds redrawn)",
            "observed": "; ".join(
                f"{r.estimator}/{r.learner}: range {r.psi_range:.3f}"
                for r in stability.itertuples() if r.psi_range > 1e-9
            ) or "all estimators seed-invariant",
            "pass": True,
        },
    ]
    return pd.DataFrame(checks)


def main() -> None:
    cfg = load_config()
    log = get_logger(cfg, "block3")
    df = pd.read_parquet(cfg.path("cohort_cache"))
    log.info("cohort %s: n=%d, treated=%d, control=%d",
             cfg["eligibility"], len(df), int((df.A == 1).sum()), int((df.A == 0).sum()))

    E.assert_no_exposure_leakage(cfg, df)
    log.info("defect guard 1: no exposure leakage in the adjustment set")

    # --- 3.2's precondition, executed first for every arm ---
    log.info("plotting propensity by arm BEFORE reading any estimate")
    overlap = plot_propensity(cfg, df, log)
    ov = pd.DataFrame(overlap).T.reset_index(names="fit")
    write_table(cfg, ov, "block3_overlap_diagnostics")
    log.info("overlap diagnostics\n%s", ov.to_string(index=False))

    # --- the four estimators, in order ---
    p_control = float(df.loc[df.A == 0, "Y"].mean())
    rows = []
    for learner in (cfg["nuisance_primary"], cfg["nuisance_sensitivity"]):
        for name in ("gcomp", "ipw", "aipw", "tmle"):
            est = run_with_bootstrap(cfg, df, name, learner)
            row = est.as_row()
            row.update(evalue_for_estimate(est.psi, est.ci_low, est.ci_high, p_control))
            row["mde_80pct"] = mde(est.se)
            rows.append(row)
            log.info(
                "  %-6s %-8s psi=%+.4f  95%% CI [%+.4f, %+.4f]  se=%.4f  E=%.2f",
                name, learner, est.psi, est.ci_low, est.ci_high, est.se, row["evalue_point"],
            )
    results = pd.DataFrame(rows)
    write_table(cfg, results, "block3_estimates")

    # --- defect guard 3: what does the L2 penalty cost? ---
    reg = E.regularisation_report(cfg, df)
    write_table(cfg, reg, "block3_regularisation")
    log.info("regularisation report (defect class 3)\n%s", reg.to_string(index=False))

    # --- seed stability ---
    # The master seed must change, not just the bootstrap stream: the seed also
    # fixes the cross-fitting fold assignment, and with 46 units in 5 folds that
    # assignment is where instability would actually live. Reseeding only the
    # bootstrap would return the identical point estimate every time and make
    # the check vacuous.
    stability = seed_stability(cfg, df, log)
    write_table(cfg, stability, "block3_seed_stability")
    log.info("seed stability\n%s", stability.to_string(index=False))

    report = gate3_report(cfg, results, stability)
    write_table(cfg, report, "block3_gate3")
    log.info("Gate 3")
    for r in report.to_dict("records"):
        log.info("  %-58s %-40s %s", r["check"], r["observed"], "PASS" if r["pass"] else "FAIL")
    if report["pass"].all():
        log.info("GATE 3 PASSED")
    else:
        log.error("GATE 3 FAILED on: %s", report.loc[~report["pass"], "check"].tolist())
        raise SystemExit(1)


if __name__ == "__main__":
    main()

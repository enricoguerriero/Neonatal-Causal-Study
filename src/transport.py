"""Empirical transportability: does the *bias floor* carry across populations?

The causal effect is not identifiable in either population, so there is no
effect to transport. That leaves a question worth asking in its place.

A negative-control bias floor is what an estimator returns on a problem whose
answer is exactly zero. If that floor measured at one site predicted the floor
at another, validating an estimator once would license it elsewhere. If it does
not, every population has to run its own controls, and a floor quoted from a
different cohort means nothing.

Three things are computed here:

1. **The floor in each population, measured directly.** Source is 2024, target
   is 2023 + 2025 — the split with the covariate shift documented in
   ``config/graph.yaml``.
2. **The floor transported from source to target**, via the transport formula
   for the S → HR_0 case: fit the nuisances on the source, then average the
   contrast over the *target's* covariate distribution,
   ``Σ_w [Q_src(w,1) − Q_src(w,0)] P*(w)``. Comparing this against (1) is a
   direct test of whether the graphical licence delivers empirically.
3. **An empirical probe of S → HR_1.** The graph work shows the outcome
   mechanism differing is the one scenario nothing can rescue, but graphs cannot
   say whether it *does* differ. If population predicts the outcome after
   conditioning on covariates and treatment, that is evidence for the fatal
   scenario rather than the benign one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import estimators as E
import falsify as F
from utils import Config, get_logger, load_config, write_table

SOURCE_YEARS = ("24",)
TARGET_YEARS = ("23", "25")


def year_of(episode_id: str) -> str | None:
    """Last two digits of the episode identifier encode the year."""
    s = episode_id[-2:]
    return s if s in ("23", "24", "25") else None


def split_populations(ds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ds = ds.copy()
    ds["year"] = [year_of(e) for e in ds["episode_id"]]
    src = ds[ds["year"].isin(SOURCE_YEARS)].reset_index(drop=True)
    tgt = ds[ds["year"].isin(TARGET_YEARS)].reset_index(drop=True)
    return src, tgt


def covariate_shift(cfg: Config, src: pd.DataFrame, tgt: pd.DataFrame) -> pd.DataFrame:
    """Standardised differences on W — the empirical content of the S-node."""
    rows = []
    for col in cfg["adjustment_set"]:
        a, b = src[col], tgt[col]
        sd = float(np.sqrt((a.var() + b.var()) / 2))
        rows.append(
            {
                "covariate": col,
                "source_mean": round(float(a.mean()), 3),
                "target_mean": round(float(b.mean()), 3),
                "smd": round((float(a.mean()) - float(b.mean())) / sd, 3) if sd else 0.0,
            }
        )
    return pd.DataFrame(rows)


def transport_gcomp(cfg: Config, src: pd.DataFrame, tgt: pd.DataFrame,
                    a_col: str, y_col: str, learner: str) -> float:
    """The transport formula, in its g-computation form.

    Nuisances are fit on the source only; the contrast is then averaged over the
    target's covariate distribution. This is exactly
    ``Σ_w [Q_src(w,1) − Q_src(w,0)] P*(w)``, which the s-admissible set {HR_0}
    licenses under the severity-shift scenario.
    """
    s = src.dropna(subset=[a_col, y_col]).copy()
    t = tgt.dropna(subset=[a_col, y_col]).copy()
    s["A"], s["Y"] = s[a_col].astype(int), s[y_col].astype(int)
    if s["A"].nunique() < 2 or s["Y"].nunique() < 2 or len(t) == 0:
        return float("nan")

    ds_src = E.unpack(cfg, s)
    cols = list(cfg["adjustment_set"])
    Xt = t[cols].to_numpy(float)

    seed = int(cfg["seed"])
    m1 = E.make_learner(learner, seed)
    q1 = E._fit_predict_proba(m1, ds_src.Xa, ds_src.y, np.column_stack([Xt, np.ones(len(t))]))
    m0 = E.make_learner(learner, seed)
    q0 = E._fit_predict_proba(m0, ds_src.Xa, ds_src.y, np.column_stack([Xt, np.zeros(len(t))]))
    return float(np.mean(q1) - np.mean(q0))


def floors(cfg: Config, src: pd.DataFrame, tgt: pd.DataFrame, learner: str, log) -> pd.DataFrame:
    """Negative-control estimates per lag, in each population and transported."""
    rows = []
    for lag in cfg["negative_control_lags"]:
        y_col = f"Y_nc{lag}"
        r_src = F._run(cfg, src, "A", y_col, learner)
        r_tgt = F._run(cfg, tgt, "A", y_col, learner)
        transported = transport_gcomp(cfg, src, tgt, "A", y_col, learner)
        rows.append(
            {
                "lag_s": lag,
                "source_psi": r_src["psi"],
                "source_se": r_src["se"],
                "source_n": r_src["n"],
                "target_psi": r_tgt["psi"],
                "target_se": r_tgt["se"],
                "target_n": r_tgt["n"],
                "transported_psi": transported,
                "target_minus_source": r_tgt["psi"] - r_src["psi"],
                "target_minus_transported": r_tgt["psi"] - transported,
            }
        )
    out = pd.DataFrame(rows)
    # Two independent estimates, so the difference's SE adds in quadrature.
    out["diff_se"] = np.sqrt(out["source_se"] ** 2 + out["target_se"] ** 2)
    out["diff_z"] = out["target_minus_source"] / out["diff_se"]
    return out


def s_node_probe(cfg: Config, ds: pd.DataFrame, log) -> pd.DataFrame:
    """Does population predict the outcome after conditioning on W and A?

    A test of the one scenario the graph work says is unrecoverable. Fitted with
    episode-clustered standard errors, because the rows are decision seconds and
    the inference unit is the episode.
    """
    import statsmodels.api as sm

    d = ds.copy()
    d["year"] = [year_of(e) for e in d["episode_id"]]
    d = d[d["year"].notna()].copy()
    d["S"] = d["year"].isin(SOURCE_YEARS).astype(int)

    cols = list(cfg["adjustment_set"])
    rows = []
    for label, outcome in (("forward outcome Y", "Y"),):
        X = sm.add_constant(d[cols + ["A", "S"]].astype(float))
        model = sm.GLM(d[outcome].astype(int), X, family=sm.families.Binomial())
        res = model.fit(cov_type="cluster", cov_kwds={"groups": d["episode_id"]})
        rows.append(
            {
                "outcome": label,
                "S_coefficient": round(float(res.params["S"]), 4),
                "S_se_clustered": round(float(res.bse["S"]), 4),
                "S_p_value": float(res.pvalues["S"]),
                "n": int(len(d)),
                "n_episodes": int(d["episode_id"].nunique()),
                "interpretation": (
                    "population predicts the outcome given W and A -> evidence for S -> HR_1"
                    if res.pvalues["S"] < 0.05
                    else "no detectable outcome-mechanism shift given W and A"
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    log = get_logger(cfg, "transport")
    learner = cfg["nuisance_primary"]
    panel = pd.read_parquet(cfg.path("panel_cache"))
    cfg = F.with_covariates(cfg, F.DS_COVARIATES)

    ds = F.build_decision_seconds(cfg, panel)
    ds = F.attach_negative_control_outcomes(cfg, ds, panel)
    src, tgt = split_populations(ds)
    log.info("source (2024): %d seconds, %d episodes, %d treated",
             len(src), src["episode_id"].nunique(), int(src["A"].sum()))
    log.info("target (2023+2025): %d seconds, %d episodes, %d treated",
             len(tgt), tgt["episode_id"].nunique(), int(tgt["A"].sum()))

    shift = covariate_shift(cfg, src, tgt)
    write_table(cfg, shift, "transport_covariate_shift")
    log.info("covariate shift between populations\n%s", shift.to_string(index=False))
    big = shift.loc[shift["smd"].abs() > 0.25, "covariate"].tolist()
    log.info("covariates with |SMD| > 0.25: %s", big or "none")

    fl = floors(cfg, src, tgt, learner, log)
    write_table(cfg, fl, "transport_bias_floors")
    log.info("negative-control estimates by population\n%s",
             fl[["lag_s", "source_psi", "target_psi", "transported_psi",
                 "target_minus_source", "target_minus_transported"]].round(4).to_string(index=False))

    f_src = float(fl["source_psi"].abs().max())
    f_tgt = float(fl["target_psi"].abs().max())
    f_trn = float(fl["transported_psi"].abs().max())
    log.info("BIAS FLOOR  source %.4f | target %.4f | transported %.4f", f_src, f_tgt, f_trn)
    log.info("  target/source ratio          %.2f", f_tgt / f_src if f_src else np.nan)
    log.info("  target/transported ratio     %.2f", f_tgt / f_trn if f_trn else np.nan)
    log.info("  max |target - source|        %.4f", fl["target_minus_source"].abs().max())
    log.info("  max |target - transported|   %.4f", fl["target_minus_transported"].abs().max())

    summary = pd.DataFrame([{
        "floor_source": round(f_src, 5),
        "floor_target_direct": round(f_tgt, 5),
        "floor_target_transported": round(f_trn, 5),
        "ratio_target_over_source": round(f_tgt / f_src, 3) if f_src else np.nan,
        "ratio_target_over_transported": round(f_tgt / f_trn, 3) if f_trn else np.nan,
        "max_abs_diff_direct": round(float(fl["target_minus_source"].abs().max()), 5),
        "max_abs_diff_transported": round(float(fl["target_minus_transported"].abs().max()), 5),
        "transport_improves": bool(
            fl["target_minus_transported"].abs().mean() < fl["target_minus_source"].abs().mean()
        ),
        "any_lag_differs_at_5pct": bool((fl["diff_z"].abs() > 1.96).any()),
    }])
    write_table(cfg, summary, "transport_floor_summary")
    log.info("floor transport summary\n%s", summary.to_string(index=False))

    probe = s_node_probe(cfg, ds, log)
    write_table(cfg, probe, "transport_s_node_probe")
    log.info("S-node probe\n%s", probe.to_string(index=False))


if __name__ == "__main__":
    main()

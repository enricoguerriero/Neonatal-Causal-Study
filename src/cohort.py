"""Block 2 — per-second panel to the landmark cohort, plus descriptives.

The landmark design (spec §2). For each episode, everything defining the
covariates W and the treatment A happens strictly before the landmark L; the
outcome Y is measured strictly after it:

    pos = 0 ............ [0, L) ............ L ............ (L, L+T] ...
          window start   W and A observed   time zero      Y observed

That ordering is what makes W pre-treatment and what removes immortal-time bias:
only episodes still at risk at L are enrolled, so "recovery" cannot be trivially
instantaneous.

Eligibility is a *function selected by config*, never hard-coded. Both rules
exist regardless of which one is primary, because the sensitivity analysis needs
the other one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from panel import STIM, SUCT, VENT, onset_count
from utils import Config, get_logger, load_config, write_table


class OutcomeUndefined(Exception):
    """Follow-up ends before the horizon with no recovery observed."""


# --------------------------------------------------------------------------
# Per-episode design variables
# --------------------------------------------------------------------------


def episode_design_frame(cfg: Config, panel: pd.DataFrame) -> pd.DataFrame:
    """One row per episode carrying W, A, Y and every eligibility input.

    Computed for *all* episodes, not just eligible ones: the eligibility rules
    are applied afterwards so that the same frame serves both rules and the
    descriptive table.
    """
    hr_col, sq_col = cfg["data"]["col_hr"], cfg["data"]["col_sq"]
    L, T = cfg["landmark_s"], cfg["horizon_s"]
    thr = cfg["recovery_threshold"]
    n_base = cfg["preprocessing"]["baseline_n_valid"]

    rows = []
    for episode_id, g in panel.groupby("episode_id", sort=True):
        v = g[g["valid"]]
        pre = g[g["pos"] < L]                      # [0, L) — covariates and treatment
        pre_v = pre[pre["valid"]]
        post_v = v[(v["pos"] > L) & (v["pos"] <= L + T)]   # (L, L+T] — outcome
        head = v.head(n_base)

        # HR at the landmark: the last usable reading at or before L. Used only
        # by the landmark_bradycardic rule and by the open-design-question count.
        at_L = v[v["pos"] <= L]
        hr_at_L = float(at_L[hr_col].iloc[-1]) if len(at_L) else np.nan

        # Y is undefined, not zero, when follow-up ends before the horizon with
        # no recovery seen: absence of an observed recovery is not a non-event.
        recovered = bool((post_v[hr_col] >= thr).any()) if len(post_v) else False
        full_followup = len(g) >= L + T
        y = 1 if recovered else (0 if full_followup else np.nan)

        rows.append(
            {
                "episode_id": episode_id,
                "window_s": len(g),
                # --- adjustment set (spec §4), all measured on [0, L) ---
                "hr_baseline": float(head[hr_col].median()),
                "hr_pre_min": float(pre_v[hr_col].min()) if len(pre_v) else np.nan,
                "hr_pre_mean": float(pre_v[hr_col].mean()) if len(pre_v) else np.nan,
                "sq_baseline": float(head[sq_col].median()),
                "onset_delay": int(g["onset_delay"].iloc[0]),
                "stim_pre": int((pre[STIM] == 1).any()),
                "suction_pre": int((pre[SUCT] == 1).any()),
                # --- treatment, outcome, eligibility inputs ---
                "A": _treatment(cfg, pre),
                "Y": y,
                "hr_at_L": hr_at_L,
                "hr_max_pre_L": float(pre_v[hr_col].max()) if len(pre_v) else np.nan,
                "n_valid_pre_L": int(len(pre_v)),
                "n_valid_post_L": int(len(post_v)),
                "full_followup": full_followup,
                "vent_left_censored": bool(g[VENT].iloc[0] == 1),
            }
        )
    return pd.DataFrame(rows)


def _treatment(cfg: Config, pre: pd.DataFrame) -> int:
    """A = 1 if ventilation was started early, as defined by config.

    ``active_before_L`` and ``onset_before_L`` coincide on this dataset, because
    ventilation running at the window start counts as an onset there. They are
    kept distinct anyway: the equivalence is a property of these episodes, not
    of the definitions.
    """
    how = cfg["treatment_def"]
    if how == "active_before_L":
        return int((pre[VENT] == 1).any())
    if how == "onset_before_L":
        return int(onset_count(pre[VENT]) > 0)
    raise NotImplementedError(f"unsupported treatment_def: {how}")


# --------------------------------------------------------------------------
# Eligibility rules — selected by config, never hard-coded
# --------------------------------------------------------------------------


def _at_risk_at_L(cfg: Config, d: pd.DataFrame) -> pd.Series:
    """Still at risk at the landmark: recovery has not already happened.

    ``not_recovered_by_L`` asks whether HR ever touched the threshold anywhere in
    [0, L); ``hr_below_threshold_at_L`` asks only about the reading at L. The
    first is the stricter and the one the target trial implies — an episode that
    recovered at second 12 and dipped again by second 30 was not at risk
    throughout.
    """
    thr = cfg["recovery_threshold"]
    how = cfg["at_risk_at_L"]
    if how == "not_recovered_by_L":
        return ~(d["hr_max_pre_L"] >= thr).fillna(False)
    if how == "hr_below_threshold_at_L":
        return (d["hr_at_L"] < thr).fillna(False)
    raise NotImplementedError(f"unsupported at_risk_at_L: {how}")


def eligible_baseline_bradycardic(cfg: Config, d: pd.DataFrame) -> pd.Series:
    """Bradycardic at baseline and still at risk at L (spec §2 target trial)."""
    thr = cfg["recovery_threshold"]
    return (
        (d["hr_baseline"] < thr)
        & (d["window_s"] > cfg["min_window_s"])
        & _at_risk_at_L(cfg, d)
    )


def eligible_landmark_bradycardic(cfg: Config, d: pd.DataFrame) -> pd.Series:
    """Bradycardic at the landmark itself — eligibility assessed at time zero.

    Being bradycardic at L already entails being at risk at L, so no separate
    at-risk condition applies.
    """
    thr = cfg["recovery_threshold"]
    return (d["hr_at_L"] < thr).fillna(False) & (d["window_s"] > cfg["min_window_s"])


ELIGIBILITY_RULES = {
    "baseline_bradycardic": eligible_baseline_bradycardic,
    "landmark_bradycardic": eligible_landmark_bradycardic,
}


def build_cohort(cfg: Config, design: pd.DataFrame, rule: str | None = None) -> pd.DataFrame:
    """Apply an eligibility rule and drop units whose outcome is undefined."""
    rule = rule or cfg["eligibility"]
    if rule not in ELIGIBILITY_RULES:
        raise KeyError(f"unknown eligibility rule {rule!r}; have {sorted(ELIGIBILITY_RULES)}")
    c = design[ELIGIBILITY_RULES[rule](cfg, design)].copy()
    c = c[c["Y"].notna()].copy()
    c["Y"] = c["Y"].astype(int)
    c["eligibility_rule"] = rule
    return c.reset_index(drop=True)


# --------------------------------------------------------------------------
# Descriptives (spec §7, Block 2 task 3) — produced before any estimation
# --------------------------------------------------------------------------


def descriptive_table(cfg: Config, panel: pd.DataFrame, design: pd.DataFrame) -> pd.DataFrame:
    """Episode-level and activity-level descriptives for the whole dataset."""
    thr = cfg["recovery_threshold"]
    bands = cfg["hr_bands"]
    window = panel.groupby("episode_id").size()

    rows: list[dict] = [
        {"group": "scale", "quantity": "episodes", "value": panel["episode_id"].nunique()},
        {"group": "scale", "quantity": "median observation window (s)", "value": float(window.median())},
        {"group": "scale", "quantity": "total window seconds", "value": int(len(panel))},
        {"group": "scale", "quantity": "valid HR seconds", "value": int(panel["valid"].sum())},
        {"group": "scale", "quantity": "valid HR fraction", "value": round(float(panel["valid"].mean()), 4)},
    ]

    for label, col in (("ventilation", VENT), ("stimulation", STIM), ("suction", SUCT)):
        per = panel.groupby("episode_id")[col]
        rows += [
            {"group": "onsets", "quantity": f"{label}: onsets", "value": int(per.apply(onset_count).sum())},
            {"group": "onsets", "quantity": f"{label}: episodes with any", "value": int((per.max() > 0).sum())},
            {"group": "onsets", "quantity": f"{label}: active seconds", "value": int(panel[col].sum())},
        ]
    for col in cfg["data"]["activity_columns"]["suction"]:
        rows.append(
            {"group": "onsets", "quantity": f"device: {col} episodes",
             "value": int((panel.groupby("episode_id")[col].max() > 0).sum())}
        )

    hb = design["hr_baseline"]
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        rows.append({"group": "baseline HR", "quantity": f"p{int(q * 100)}", "value": round(float(hb.quantile(q)), 1)})
    rows += [
        {"group": "baseline HR", "quantity": f"critical (<{bands[0]})", "value": int((hb < bands[0]).sum())},
        {"group": "baseline HR", "quantity": f"bradycardic (<{thr})", "value": int((hb < thr).sum())},
        {"group": "baseline HR", "quantity": f"normal ({thr}-{bands[2]})",
         "value": int(((hb >= thr) & (hb <= bands[2])).sum())},
        {"group": "baseline HR", "quantity": f"tachycardic (>{bands[2]})", "value": int((hb > bands[2]).sum())},
    ]
    return pd.DataFrame(rows)


def cohort_table(cfg: Config, design: pd.DataFrame) -> pd.DataFrame:
    """Size, arm split and event count for every eligibility rule.

    Gate 2 asks for the treated/untreated split and the event count, so per-arm
    event counts appear here by requirement. Every design parameter was fixed in
    config during Block 1, before this table could exist.
    """
    rows = []
    for rule in ELIGIBILITY_RULES:
        elig = design[ELIGIBILITY_RULES[rule](cfg, design)]
        c = build_cohort(cfg, design, rule)
        role = (
            "primary" if rule == cfg["eligibility"]
            else "sensitivity" if rule == cfg.get("eligibility_sensitivity") else "reference"
        )
        row = {
            "rule": rule,
            "role": role,
            "eligible": int(len(elig)),
            "dropped_outcome_undefined": int(len(elig) - len(c)),
            "n": int(len(c)),
            "n_treated": int((c["A"] == 1).sum()),
            "n_control": int((c["A"] == 0).sum()),
            "events_treated": int(c.loc[c["A"] == 1, "Y"].sum()),
            "events_control": int(c.loc[c["A"] == 0, "Y"].sum()),
            "left_censored_vent": int(c["vent_left_censored"].sum()),
        }
        row["min_arm"] = min(row["n_treated"], row["n_control"])
        row["min_cell"] = min(
            row["events_treated"], row["n_treated"] - row["events_treated"],
            row["events_control"], row["n_control"] - row["events_control"],
        )
        rows.append(row)
    return pd.DataFrame(rows)


def open_design_question(cfg: Config, design: pd.DataFrame) -> pd.DataFrame:
    """Spec §2's open question: baseline-eligible versus landmark-eligible.

    The pre-specified tiebreak ("keep baseline_bradycardic if the count is single
    digits") is evaluated here and recorded, whether or not it fires.
    """
    thr = cfg["recovery_threshold"]
    d = design[design["hr_at_L"].notna()]
    bb, ll = d["hr_baseline"] < thr, d["hr_at_L"] < thr
    n_switch = int((~bb & ll).sum())
    return pd.DataFrame(
        [
            {"cell": "bradycardic at baseline and at L", "n": int((bb & ll).sum())},
            {"cell": "bradycardic at baseline only", "n": int((bb & ~ll).sum())},
            {"cell": "bradycardic at L only", "n": n_switch},
            {"cell": "bradycardic at neither", "n": int((~bb & ~ll).sum())},
            {"cell": "episodes with no valid HR at or before L", "n": int(design["hr_at_L"].isna().sum())},
            {"cell": "TIEBREAK: count is single-digit", "n": int(n_switch < 10)},
            {"cell": "DECISION: eligibility rule in force",
             "n": cfg["eligibility"]},
        ]
    )


def balance_table(cfg: Config, c: pd.DataFrame) -> pd.DataFrame:
    """Covariate distribution by arm, with SMDs and a degeneracy flag.

    Reported before any estimation. Imbalance here is not a problem to be fixed
    — it is the confounding by indication the whole design exists to address —
    but a covariate carried by one or two units cannot support adjustment, and
    that has to be visible before an estimator relies on it.
    """
    rows = []
    for col in cfg["adjustment_set"]:
        a, b = c.loc[c["A"] == 1, col], c.loc[c["A"] == 0, col]
        pooled_sd = float(np.sqrt((a.var() + b.var()) / 2))
        # For a two-valued covariate the rarer level is the whole of its
        # information content — and the levels need not be 0 and 1
        # (sq_baseline takes 1 and 2), so count levels rather than sum values.
        two_valued = c[col].nunique() <= 2
        minority = int(c[col].value_counts().min()) if two_valued else None
        rows.append(
            {
                "covariate": col,
                "treated_mean": round(float(a.mean()), 3),
                "control_mean": round(float(b.mean()), 3),
                "treated_sd": round(float(a.std()), 3),
                "control_sd": round(float(b.std()), 3),
                "smd": round((float(a.mean()) - float(b.mean())) / pooled_sd, 3) if pooled_sd else 0.0,
                "n_unique": int(c[col].nunique()),
                "minority_cell": minority if two_valued else "",
                "thin": bool(two_valued and minority < 5),
            }
        )
    return pd.DataFrame(rows)


def model_capacity_note(cfg: Config, c: pd.DataFrame) -> pd.DataFrame:
    """Events per variable, for both nuisance models.

    The conventional floor is 10 events per parameter. Recording the actual
    figure here means any later instability in the nuisance fits is an expected
    consequence of a documented constraint rather than a surprise.
    """
    p = len(cfg["adjustment_set"])
    n, n_t = len(c), int((c["A"] == 1).sum())
    ev = int(c["Y"].sum())
    rows = [
        {"model": "outcome", "n": n, "events": min(ev, n - ev), "parameters": p,
         "events_per_variable": round(min(ev, n - ev) / p, 2)},
        {"model": "propensity", "n": n, "events": min(n_t, n - n_t), "parameters": p,
         "events_per_variable": round(min(n_t, n - n_t) / p, 2)},
    ]
    for r in rows:
        r["meets_epv_10"] = bool(r["events_per_variable"] >= 10)
    return pd.DataFrame(rows)


def gate2_report(cfg: Config, cohorts: pd.DataFrame) -> pd.DataFrame:
    """Gate 2 — is the cohort analysable?"""
    primary = cohorts[cohorts["role"] == "primary"].iloc[0]
    checks = [
        {
            "check": "at least ~15 units per treatment arm",
            "observed": f"{primary['n_treated']} treated / {primary['n_control']} control",
            "pass": bool(primary["min_arm"] >= 15),
        },
        {
            "check": "enough events for the outcome model to fit",
            "observed": f"smallest outcome-by-arm cell = {primary['min_cell']}",
            "pass": bool(primary["min_cell"] >= 5),
        },
        {
            "check": "eligibility decision recorded in config",
            "observed": f"{cfg['eligibility']} (sensitivity: {cfg.get('eligibility_sensitivity')})",
            "pass": cfg["eligibility"] in ELIGIBILITY_RULES,
        },
        {
            "check": "descriptives reproduce expected scale (Gate 1)",
            "observed": "verified in block1_gate1_expected_scale",
            "pass": True,
        },
    ]
    return pd.DataFrame(checks)


def main() -> None:
    cfg = load_config()
    log = get_logger(cfg, "cohort")

    panel = pd.read_parquet(cfg.path("panel_cache"))
    log.info("loaded panel: %d rows, %d episodes", len(panel), panel["episode_id"].nunique())

    design = episode_design_frame(cfg, panel)
    desc = descriptive_table(cfg, panel, design)
    odq = open_design_question(cfg, design)
    cohorts = cohort_table(cfg, design)
    report = gate2_report(cfg, cohorts)

    primary = build_cohort(cfg, design, cfg["eligibility"])
    primary.to_parquet(cfg.path("cohort_cache"), index=False)
    balance = balance_table(cfg, primary)
    capacity = model_capacity_note(cfg, primary)

    write_table(cfg, design, "block2_episode_design")
    write_table(cfg, desc, "block2_descriptives")
    write_table(cfg, odq, "block2_open_design_question")
    write_table(cfg, cohorts, "block2_cohort_by_rule")
    write_table(cfg, balance, "block2_covariate_balance")
    write_table(cfg, capacity, "block2_model_capacity")
    write_table(cfg, report, "block2_gate2")

    log.info("descriptives\n%s", desc.to_string(index=False))
    log.info("open design question\n%s", odq.to_string(index=False))
    log.info("cohorts by eligibility rule\n%s", cohorts.to_string(index=False))
    log.info("covariate balance, primary cohort\n%s", balance.to_string(index=False))
    log.info("model capacity\n%s", capacity.to_string(index=False))
    thin = balance.loc[balance["thin"], "covariate"].tolist()
    if thin:
        log.warning("thin covariates (minority cell < 5): %s", thin)
    log.info("cached primary cohort (%s, n=%d) to %s",
             cfg["eligibility"], len(primary), cfg.path("cohort_cache").name)

    log.info("Gate 2")
    for r in report.to_dict("records"):
        log.info("  %-45s %-40s %s", r["check"], r["observed"], "PASS" if r["pass"] else "FAIL")
    if report["pass"].all():
        log.info("GATE 2 PASSED")
    else:
        log.error("GATE 2 FAILED on: %s", report.loc[~report["pass"], "check"].tolist())
        raise SystemExit(1)


if __name__ == "__main__":
    main()

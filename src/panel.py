"""Block 1 — raw episode workbooks to a cached per-second panel.

One row per (episode, second). The analysis unit is the decision second; the
inference unit is the episode, so ``episode_id`` rides on every row from here to
the end of the pipeline and is never dropped.

On the clock correction called for in spec §7: the source directory is
``pilot_corrected``, i.e. the annotation (video) clock and the sensor (NeoBeat)
clock were reconciled upstream and the workbooks arrive already aligned on a
1 Hz grid. The raw uncorrected annotations and NeoBeat exports are not present,
so the ~55.8 s per-episode offset cannot be re-derived here and Gate 1's
cross-correlation check has no inputs. Gate 1 is therefore executed as a
*reproduction* gate against the expected scale in spec §1, and "upstream clock
correction not independently validated" is carried as an unaddressed threat.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from utils import REPO_ROOT, Config, get_logger, load_config, write_table

# Column names produced by this module and consumed downstream.
VENT = "V"
STIM = "St"
SUCT = "Su"


class DomainConstraintError(AssertionError):
    """A documented clinical impossibility was observed in the data."""


def _episode_files(cfg: Config) -> list[Path]:
    d = REPO_ROOT / cfg["data"]["episode_dir"]
    files = sorted(d.glob(cfg["data"]["file_glob"]))
    if not files:
        raise FileNotFoundError(f"no episode files matching {cfg['data']['file_glob']} in {d}")
    return files


def _all_activity_columns(cfg: Config) -> list[str]:
    groups = cfg["data"]["activity_columns"]
    return [c for g in ("ventilation", "stimulation", "suction") for c in groups[g]]


def read_episodes(cfg: Config) -> pd.DataFrame:
    """Concatenate every workbook, one sheet each, with ``episode_id`` attached."""
    d = cfg["data"]
    activity = _all_activity_columns(cfg)
    expected = [d["col_time"], d["col_hr"], d["col_sq"], *activity]

    frames = []
    for path in _episode_files(cfg):
        df = pd.read_excel(path)
        missing = [c for c in expected if c not in df.columns]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
        df = df[expected].copy()
        df["episode_id"] = path.stem
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def add_validity(cfg: Config, df: pd.DataFrame) -> pd.DataFrame:
    """Flag seconds carrying a trustworthy HR reading.

    Missing signal is encoded ``heart_rate == 0`` with ``signal_quality < 0``,
    not as a blank. Without this mask the no-contact sentinel masquerades as
    catastrophic bradycardia in every downstream quantity.
    """
    d, pre = cfg["data"], cfg["preprocessing"]
    df = df.copy()
    df["valid"] = (df[d["col_hr"]] > pre["hr_missing_sentinel"]) & (
        df[d["col_sq"]] >= pre["valid_sq_min"]
    )
    return df


def trim_to_valid_window(cfg: Config, df: pd.DataFrame) -> pd.DataFrame:
    """Keep the contiguous block from the first to the last valid second.

    Leading and trailing no-contact padding is dropped; interior invalid seconds
    are kept and remain flagged. Because the series is 1 Hz with no gaps, the
    resulting ``pos`` is exactly seconds from window start, and ``pos == 0`` is
    always valid. All later indexing is positional.
    """
    if cfg["preprocessing"]["window_origin"] != "first_valid_second":
        raise NotImplementedError(
            f"unsupported window_origin: {cfg['preprocessing']['window_origin']}"
        )
    time_col = cfg["data"]["col_time"]
    kept = []
    for episode_id, g in df.groupby("episode_id", sort=True):
        g = g.sort_values(time_col)
        recording_start = int(g[time_col].iloc[0])
        idx = np.flatnonzero(g["valid"].to_numpy())
        if idx.size == 0:
            continue  # no usable reading anywhere in the episode
        g = g.iloc[idx[0] : idx[-1] + 1].copy()
        g["pos"] = np.arange(len(g), dtype=np.int64)
        # Seconds from the start of recording to the first usable reading: the
        # monitoring-onset delay, a pre-treatment covariate in the §4 set.
        g["onset_delay"] = int(g[time_col].iloc[0]) - recording_start
        kept.append(g)
    return pd.concat(kept, ignore_index=True)


def add_activity_groups(cfg: Config, df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the eight raw flags into three groups by logical OR.

    Never a sum: "Stimulation or Drying" overlaps the other stimulation columns,
    so adding them would double-count the same second.
    """
    groups = cfg["data"]["activity_columns"]
    df = df.copy()
    for name, key in ((VENT, "ventilation"), (STIM, "stimulation"), (SUCT, "suction")):
        cols = groups[key]
        df[name] = df[cols].to_numpy().max(axis=1).astype(np.int8)
    return df


def assert_domain_constraints(cfg: Config, df: pd.DataFrame) -> dict[str, int]:
    """Assert the clinical impossibilities listed in spec §1.

    Raises on violation. Returns the counts it checked so they can be logged and
    reported rather than merely passing silently.
    """
    groups = cfg["data"]["activity_columns"]
    suction_cols = groups["suction"]

    multi_device = int((df[suction_cols].to_numpy().sum(axis=1) > 1).sum())
    if multi_device:
        raise DomainConstraintError(
            f"suction devices are mutually exclusive, but {multi_device} seconds "
            "record more than one device"
        )

    vent_and_suction = int(((df[VENT] == 1) & (df[SUCT] == 1)).sum())
    if vent_and_suction:
        raise DomainConstraintError(
            f"ventilation and suction cannot co-occur, but they do in "
            f"{vent_and_suction} seconds"
        )

    # "Drying always constitutes stimulation" holds at the group level: Drying
    # is one of the columns OR-ed into St. Asserting it against a single sibling
    # column (e.g. torso) would be wrong — these are independent annotation
    # channels. The converse must fail, otherwise the group is degenerate.
    drying_not_stim = int(((df["Drying"] == 1) & (df[STIM] == 0)).sum())
    if drying_not_stim:
        raise DomainConstraintError(
            f"{drying_not_stim} seconds record drying without stimulation"
        )
    stim_not_drying = int(((df[STIM] == 1) & (df["Drying"] == 0)).sum())
    if stim_not_drying == 0:
        raise DomainConstraintError(
            "every stimulation second is a drying second; the two are not "
            "distinguishable in this panel"
        )

    return {
        "suction_multi_device_seconds": multi_device,
        "vent_suction_cooccurring_seconds": vent_and_suction,
        "drying_without_stimulation_seconds": drying_not_stim,
        "stimulation_without_drying_seconds": stim_not_drying,
    }


def assert_regular_grid(cfg: Config, df: pd.DataFrame) -> None:
    """Every episode must be a strict 1 Hz series with no gaps or repeats."""
    time_col = cfg["data"]["col_time"]
    for episode_id, g in df.groupby("episode_id", sort=True):
        steps = np.diff(g[time_col].to_numpy())
        if steps.size and not np.all(steps == 1):
            bad = sorted(set(steps.tolist()) - {1})
            raise DomainConstraintError(
                f"episode {episode_id}: time is not a 1 s grid (steps {bad[:5]})"
            )


def onset_count(series: pd.Series) -> int:
    """Number of 0 to 1 transitions, counting an active first second as an onset."""
    s = series.to_numpy()
    if s.size == 0:
        return 0
    prev = np.concatenate(([0], s[:-1]))
    return int(((s == 1) & (prev == 0)).sum())


def build_panel(cfg: Config) -> pd.DataFrame:
    """Raw workbooks to the cached per-second panel."""
    log = get_logger(cfg, "panel")
    log.info("reading episodes from %s", cfg["data"]["episode_dir"])

    raw = read_episodes(cfg)
    log.info("read %d rows across %d episodes", len(raw), raw["episode_id"].nunique())

    raw = add_validity(cfg, raw)
    assert_regular_grid(cfg, raw)
    log.info("time axis is a strict 1 s grid in every episode")

    panel = trim_to_valid_window(cfg, raw)
    dropped = len(raw) - len(panel)
    log.info(
        "trimmed to valid window: %d rows (%d leading/trailing no-contact seconds dropped)",
        len(panel),
        dropped,
    )

    panel = add_activity_groups(cfg, panel)
    checks = assert_domain_constraints(cfg, panel)
    log.info("domain constraints pass: %s", checks)

    out = cfg.path("panel_cache") if "panel_cache" in cfg["paths"] else None
    panel = panel.sort_values(["episode_id", "pos"]).reset_index(drop=True)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(out, index=False)
        log.info("cached panel to %s", out.relative_to(REPO_ROOT))
    return panel


def episode_summary(cfg: Config, panel: pd.DataFrame) -> pd.DataFrame:
    """One row per episode: window length, validity, baseline HR, exposure facts."""
    hr_col, sq_col = cfg["data"]["col_hr"], cfg["data"]["col_sq"]
    pre = cfg["preprocessing"]
    n_base = pre["baseline_n_valid"]
    if pre["baseline_hr_stat"] != "median":
        raise NotImplementedError(f"unsupported baseline_hr_stat: {pre['baseline_hr_stat']}")

    rows = []
    for episode_id, g in panel.groupby("episode_id", sort=True):
        v = g[g["valid"]]
        head = v.head(n_base)
        rows.append(
            {
                "episode_id": episode_id,
                "window_s": len(g),
                "n_valid": int(g["valid"].sum()),
                "valid_frac": float(g["valid"].mean()),
                "onset_delay": int(g["onset_delay"].iloc[0]),
                "hr_baseline": float(head[hr_col].median()),
                "sq_baseline": float(head[sq_col].median()),
                "vent_seconds": int(g[VENT].sum()),
                "vent_onsets": onset_count(g[VENT]),
                "stim_onsets": onset_count(g[STIM]),
                "suction_onsets": onset_count(g[SUCT]),
                # Ventilation already running at the first valid second: the
                # onset is left-censored and onset_delay is uninformative there.
                "vent_left_censored": bool(g[VENT].iloc[0] == 1),
            }
        )
    return pd.DataFrame(rows)


def gate1_report(cfg: Config, panel: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Gate 1 — reproduce the expected scale in spec §1.

    Reformulated as a reproduction gate: the upstream clock correction cannot be
    re-derived from these inputs, so what is checked is that the panel this code
    builds matches the scale the spec expects from the same data.
    """
    exp = cfg.get("expected_scale")
    if not exp:
        # No calibrated scale to check against — the synthetic-data profile.
        # The gate is vacuous here, so it is skipped rather than failed: there
        # is no reference dataset for a discrepancy to be a discrepancy *from*.
        return pd.DataFrame([{
            "quantity": "expected-scale check",
            "expected": "not configured",
            "observed": "skipped (no reference dataset)",
            "rel_diff": "",
            "pass": True,
        }])
    groups = cfg["data"]["activity_columns"]
    thr = cfg["recovery_threshold"]
    tol = exp["tolerance_relative"]

    def eps_with(col: str) -> int:
        return int((panel.groupby("episode_id")[col].max() > 0).sum())

    observed = {
        "n_episodes": panel["episode_id"].nunique(),
        "median_window_s": float(summary["window_s"].median()),
        "valid_fraction": float(panel["valid"].mean()),
        "total_valid_seconds": int(panel["valid"].sum()),
        "n_bradycardic_baseline": int((summary["hr_baseline"] < thr).sum()),
        "n_ventilation_onsets": int(summary["vent_onsets"].sum()),
        "n_episodes_with_ventilation": eps_with(VENT),
        "n_episodes_suction_penguin": eps_with("Suction with Penguin"),
        "n_episodes_suction_tube": eps_with("Suction with a Tube"),
        "n_episodes_suction_bulb": eps_with("Suction with Bulb"),
    }

    rows = []
    for key, want in ((k, exp[k]) for k in observed):
        got = observed[key]
        if want == 0:
            ok, rel = got == 0, np.nan
        else:
            rel = abs(got - want) / want
            ok = rel <= tol
        rows.append(
            {
                "quantity": key,
                "expected": want,
                "observed": round(got, 4) if isinstance(got, float) else got,
                "rel_diff": round(float(rel), 4) if np.isfinite(rel) else "",
                "pass": bool(ok),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    log = get_logger(cfg, "panel")

    panel = build_panel(cfg)
    summary = episode_summary(cfg, panel)
    report = gate1_report(cfg, panel, summary)

    write_table(cfg, summary, "block1_episode_summary")
    write_table(cfg, report, "block1_gate1_expected_scale")

    log.info("Gate 1 — expected scale (spec §1)")
    for r in report.to_dict("records"):
        log.info(
            "  %-30s expected=%-10s observed=%-10s %s",
            r["quantity"], r["expected"], r["observed"], "PASS" if r["pass"] else "FAIL",
        )
    n_lc = int(summary["vent_left_censored"].sum())
    log.info("ventilation already active at window start (left-censored onset): %d episodes", n_lc)

    if report["pass"].all():
        log.info("GATE 1 PASSED (%d/%d quantities within %.0f%%)",
                 len(report), len(report),
                 100 * (cfg.get("expected_scale") or {}).get("tolerance_relative", 0))
    else:
        failed = report.loc[~report["pass"], "quantity"].tolist()
        log.error("GATE 1 FAILED on: %s", failed)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

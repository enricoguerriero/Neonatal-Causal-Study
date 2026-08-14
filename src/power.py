"""Minimum detectable effect for every estimate the report reports.

Spec: report the MDE regardless of the result, and state plainly whether any
clinically plausible effect is that large. At 80% power and a 5% two-sided test
the MDE is ``(z_{0.975} + z_{0.80}) * SE``, about 2.8 SE.

Produces ``power_mde.csv``, which Figure 4 reads.
"""

from __future__ import annotations

import pandas as pd

from inference import mde
from utils import Config, get_logger, load_config, write_table


def power_table(cfg: Config, block3: pd.DataFrame, forward_se: float) -> pd.DataFrame:
    rows = [
        {
            "analysis": "landmark cohort (n=46)",
            "estimator": f"{r.estimator}:{r.learner}",
            "se": round(float(r.se), 4),
            "mde_80pct": round(mde(float(r.se)), 4),
        }
        for r in block3.itertuples()
    ]
    rows.append(
        {
            "analysis": "decision seconds (n=3941, 72 episodes)",
            "estimator": "aipw:logistic",
            "se": round(float(forward_se), 4),
            "mde_80pct": round(mde(float(forward_se)), 4),
        }
    )
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    log = get_logger(cfg, "power")
    t = cfg.path("tables")

    block3 = pd.read_csv(t / "block3_estimates.csv")
    tests = pd.read_csv(t / "block4_tests_1_to_4.csv")
    forward_se = float(tests.loc[tests["test"] == "0_forward", "se"].iloc[0])

    power = power_table(cfg, block3, forward_se)
    write_table(cfg, power, "power_mde")
    log.info("minimum detectable effect at 80%% power\n%s", power.to_string(index=False))
    log.info(
        "decision-second MDE %.3f; landmark cohort %.3f-%.3f",
        power[power["analysis"].str.startswith("decision")]["mde_80pct"].iloc[0],
        power[power["analysis"].str.startswith("landmark")]["mde_80pct"].min(),
        power[power["analysis"].str.startswith("landmark")]["mde_80pct"].max(),
    )


if __name__ == "__main__":
    main()

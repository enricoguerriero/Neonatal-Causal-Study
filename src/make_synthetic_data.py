"""Generate synthetic episodes so the pipeline runs without the clinical data.

The real recordings are patient-level clinical data and are not distributed with
this repository (see README). This generator writes workbooks in exactly the
schema the pipeline expects, so every stage --- panel, cohort, estimation,
falsification, transportability, discovery, figures --- executes end to end.

**What this is for and what it is not for.** It exists so a reader can verify
that the code runs, inspect what each stage produces, and read the
implementation against real output shapes. It is *not* a reproduction of the
paper's numbers. The generator is a crude hand-written process, not a fitted
model of the real data: it has a latent breathing state driving both treatment
and outcome, so the qualitative structure (confounding by indication, a latent
common cause) is present, but nothing else is calibrated. Results obtained from
it should not be compared with the reported values.

Usage::

    python src/make_synthetic_data.py --n-episodes 139 --out data/synthetic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "time", "heart_rate", "signal_quality", "BMV-PPV",
    "Stimulation of Torso", "Stimulation Extremities", "Drying",
    "Stimulation or Drying", "Suction with a Tube", "Suction with Penguin",
    "Suction with Bulb",
]


def one_episode(rng: np.random.Generator, year: str) -> pd.DataFrame:
    """One synthetic resuscitation, on the same 1 Hz grid as the real files."""
    n = int(rng.integers(300, 1800))
    # Leading and trailing no-contact padding, as in the real recordings.
    lead, trail = int(rng.integers(3, 40)), int(rng.integers(0, 25))

    # Latent breathing state: the confounder. Drives both the clinical decision
    # and the heart-rate trajectory, and is never written to the file.
    bb = np.zeros(n)
    bb[0] = rng.uniform(0.0, 0.7)
    for t in range(1, n):
        bb[t] = np.clip(0.995 * bb[t - 1] + rng.normal(0, 0.02), 0, 1)

    hr = np.zeros(n)
    hr[0] = rng.uniform(45, 160)
    vent = np.zeros(n, int)
    stim = np.zeros(n, int)
    suct = np.zeros(n, int)

    vent_left = 0
    stim_left = 0
    suct_left = 0
    for t in range(1, n):
        # Reverse causality: a low heart rate and poor breathing raise the
        # hazard of starting an activity. The rate is set so that roughly a
        # third of episodes are ventilated within the first 30 s, which keeps
        # both treatment arms populated; a higher rate treats nearly everyone
        # and leaves the control arm empty.
        hazard = np.clip(0.005 * (1 - bb[t]) + 0.008 * (hr[t - 1] < 100), 0, 1)
        if vent_left == 0 and suct_left == 0 and rng.random() < hazard:
            vent_left = int(rng.integers(30, 200))
        if stim_left == 0 and rng.random() < 0.8 * hazard:
            stim_left = int(rng.integers(3, 25))
        # Ventilation and suction never co-occur: a hard domain constraint.
        if suct_left == 0 and vent_left == 0 and rng.random() < 0.30 * hazard:
            suct_left = int(rng.integers(2, 12))

        vent[t], stim[t], suct[t] = int(vent_left > 0), int(stim_left > 0), int(suct_left > 0)
        vent_left, stim_left, suct_left = (max(0, x - 1) for x in (vent_left, stim_left, suct_left))

        # Heart rate: autoregressive, pulled up by breathing and by ventilation
        # after a delay, with regression toward a breathing-dependent set point.
        lag = max(0, t - 15)
        target = 60 + 90 * bb[lag] + 18 * vent[lag]
        hr[t] = np.clip(hr[t - 1] + 0.05 * (target - hr[t - 1]) + rng.normal(0, 3.0), 20, 230)

    # Signal quality varies *between* episodes, not just within: sensor contact
    # is an episode-level property. Drawing it per second instead leaves the
    # per-episode median constant at 2, which makes baseline signal quality a
    # degenerate covariate that the leakage guard correctly rejects.
    level = rng.choice([0, 1, 2], p=[0.05, 0.22, 0.73])
    jitter = rng.random(n)
    sq = np.where(jitter < 0.12, np.clip(level - 1, 0, 2),
                  np.where(jitter > 0.94, np.clip(level + 1, 0, 2), level))
    # Missingness is treatment-dependent, as test 6 in the paper documents.
    drop = rng.random(n) < np.where(vent == 1, 0.015, 0.03)
    sq = np.where(drop, -2, sq)
    hr_out = np.where(drop, 0.0, np.round(hr))
    sq[:lead] = -2
    hr_out[:lead] = 0.0
    if trail:
        sq[-trail:] = -2
        hr_out[-trail:] = 0.0

    drying = (stim & (rng.random(n) < 0.3)).astype(int)
    return pd.DataFrame({
        "time": np.arange(n),
        "heart_rate": hr_out.astype(int),
        "signal_quality": sq.astype(int),
        "BMV-PPV": vent,
        "Stimulation of Torso": stim,
        "Stimulation Extremities": (stim & (rng.random(n) < 0.12)).astype(int),
        "Drying": drying,
        "Stimulation or Drying": (stim & (rng.random(n) < 0.06)).astype(int),
        "Suction with a Tube": np.zeros(n, int),
        "Suction with Penguin": suct,
        "Suction with Bulb": np.zeros(n, int),
    })[COLUMNS]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-episodes", type=int, default=139)
    p.add_argument("--seed", type=int, default=20260814)
    p.add_argument("--out", type=Path, default=Path("data/synthetic"))
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    # The last two digits of the filename encode the year, which is what the
    # transportability analysis splits source from target on.
    years = ["23"] * 49 + ["24"] * 54 + ["25"] * 36
    years = (years * (args.n_episodes // len(years) + 1))[: args.n_episodes]
    rng.shuffle(years)

    for i, year in enumerate(years):
        df = one_episode(rng, year)
        eid = f"{rng.integers(10_000, 99_999)}{i:02d}{year}"
        df.to_excel(args.out / f"{eid}.xlsx", index=False, sheet_name=f"{eid}.csv")

    print(f"wrote {args.n_episodes} synthetic episodes to {args.out}")
    print("Point config/analysis.yaml at this directory:")
    print(f"  data.episode_dir: {args.out}")
    print("\nThese are NOT the clinical recordings and will NOT reproduce the")
    print("paper's numbers. They exist so the pipeline can be run and inspected.")


if __name__ == "__main__":
    main()

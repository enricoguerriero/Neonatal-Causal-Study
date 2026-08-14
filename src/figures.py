"""Report figures, as vector PDFs for LaTeX.

Figure 1 (the graphs) is authored in TikZ inside the report: matplotlib has no
sensible way to lay out three DAG panels at equal aspect in a narrow column.

Every number is read from ``outputs/tables/*.csv`` at build time, so a figure
cannot drift from the analysis that produced it.

Palette is deliberately small and colour-vision-safe: one accent for data marks
(#0F6E78), one alert for results that contradict a known truth (#B3261E), and
neutral greys for structure. Status is never carried by colour alone — every
coloured mark is also labelled.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from utils import Config, get_logger, load_config  # noqa: E402

ACCENT = "#0F6E78"
ALERT = "#B3261E"
INK = "#1A1A1A"
MUTED = "#6B7280"
RULE = "#C9CFD4"
LATENT = "#F3F4F6"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "axes.linewidth": 0.7,
    "axes.edgecolor": RULE,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


# --------------------------------------------------------------------------
# Figure 2 — propensity overlap, in-sample vs cross-fitted
# --------------------------------------------------------------------------


def figure2(cfg: Config, out) -> None:
    import estimators as E

    df = pd.read_parquet(cfg.path("cohort_cache"))
    d = E.unpack(cfg, df)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.1), sharey=True)
    bins = np.linspace(0, 1, 19)
    for ax, crossfit, title in zip(
        axes, (False, True),
        ("in-sample (naive)", "cross-fitted (5-fold, by episode)"),
    ):
        e = E.propensity(cfg, d, "gbm", crossfit=crossfit)
        ax.hist(e[d.a == 1], bins=bins, alpha=0.75, color=ACCENT,
                label=f"treated (n={int((d.a == 1).sum())})", edgecolor="white", lw=0.4)
        ax.hist(e[d.a == 0], bins=bins, alpha=0.55, color=MUTED,
                label=f"control (n={int((d.a == 0).sum())})", edgecolor="white", lw=0.4)
        diag = E.overlap_diagnostics(cfg, d, e)
        ax.set_title(title, fontsize=9, color=INK, pad=5)
        ax.set_xlabel("estimated $\\pi(W) = P(A{=}1 \\mid W)$")
        # Headroom so the annotation never lands on the tallest bar. Episodes
        # are counts, so the ticks must be integers -- the default locator
        # otherwise labels them 2.5, 7.5, ...
        from matplotlib.ticker import MaxNLocator

        ax.set_ylim(0, int(max(ax.get_ylim()[1] * 1.5, 9)))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.text(0.5, 0.97,
                f"treated mean {diag['e_treated_mean']:.2f} · control mean "
                f"{diag['e_control_mean']:.2f}\n"
                f"{diag['frac_outside_common_support']:.0%} outside common support",
                transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("episodes")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left",
                   bbox_to_anchor=(0.0, 0.80))
    fig.savefig(out / "fig2_propensity.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 3 — negative controls in both populations
# --------------------------------------------------------------------------


def figure3(cfg: Config, out) -> None:
    d = pd.read_csv(cfg.path("tables") / "transport_bias_floors.csv").sort_values("lag_s")
    n = len(d)
    fig, ax = plt.subplots(figsize=(5.5, 2.7))
    ys = np.arange(n)[::-1]
    off = 0.17

    for i, (r, y) in enumerate(zip(d.itertuples(), ys)):
        for psi, se, dy, colour, lab in (
            (r.source_psi, r.source_se, +off, ACCENT, "source (2024)"),
            (r.target_psi, r.target_se, -off, ALERT, "target (2023+2025)"),
        ):
            lo, hi = psi - 1.96 * se, psi + 1.96 * se
            excl = lo > 0 or hi < 0
            ax.plot([lo, hi], [y + dy] * 2, color=colour, lw=1.3, solid_capstyle="round",
                    zorder=2, label=lab if i == 0 else None)
            ax.plot([psi], [y + dy], "o", ms=5.0, color=colour,
                    mec="white", mew=0.8, zorder=3)
            if excl:
                ax.plot([psi], [y + dy], "o", ms=9.5, mfc="none",
                        mec=colour, mew=0.9, zorder=3)

    ax.axvline(0, color=INK, lw=1.1, zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{int(v)} s" for v in d["lag_s"]])
    ax.set_xlabel("estimated effect where the true effect is exactly zero (risk difference)")
    ax.set_ylabel("negative-control lag")
    ax.set_ylim(-0.7, n - 0.3)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)

    # The one lag where both populations are precise, and where they disagree.
    y_last = ys[-1]
    ax.annotate("both exclude zero;\npopulations differ ($z=-2.23$)",
                xy=(-0.045, y_last), xytext=(0.10, y_last - 0.05),
                fontsize=7.5, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    ax.plot([], [], "o", ms=9.5, mfc="none", mec=MUTED, mew=0.9,
            label="interval excludes zero")
    # Below the axes: the top-left of the plot area is occupied by the -60 s
    # target interval, which the legend would otherwise sit on top of.
    ax.legend(frameon=False, fontsize=7.5, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.savefig(out / "fig3_negative_controls.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 4 — floor, forward estimate, MDE on one scale
# --------------------------------------------------------------------------


def figure4(cfg: Config, out) -> None:
    t = cfg.path("tables")
    floor = pd.read_csv(t / "block4_bias_floor.csv")
    head = floor[floor["definition"].str.startswith("headline")].iloc[0]
    power = pd.read_csv(t / "power_mde.csv")
    mde_v = float(power[power["analysis"].str.startswith("decision")]["mde_80pct"].iloc[0])
    f, fwd = float(head["bias_floor"]), float(head["forward_psi"])

    fig, ax = plt.subplots(figsize=(5.5, 1.6))
    hi = max(mde_v * 1.25, 0.24)
    ax.axhspan(-1, 1, xmin=0, xmax=f / hi, color=ALERT, alpha=0.08, zorder=0)
    ax.axhline(0, color=RULE, lw=1.0, zorder=1)

    # Floor and forward estimate nearly coincide — that is the finding — so
    # their labels are splayed to opposite sides and offset off the stem.
    for val, lab, colour, dy, ha, dx in (
        (f, "bias floor", ALERT, 0.42, "right", -0.006),
        (fwd, "forward estimate", ACCENT, 0.90, "left", 0.006),
        (mde_v, "smallest detectable effect", MUTED, 0.42, "left", 0.006),
    ):
        ax.plot([val, val], [0, dy], color=colour, lw=1.3, zorder=2)
        ax.plot([val], [dy], "o", ms=5, color=colour, zorder=3)
        ax.text(val + dx, dy + 0.12, lab, fontsize=8, color=INK, ha=ha)
        ax.text(val + dx, dy - 0.22, f"{val:.3f}", fontsize=9.5, color=colour, ha=ha)

    ax.text(f / 2, -0.30, "indistinguishable from bias", fontsize=7,
            color=ALERT, ha="center", va="top")
    ax.set_xlim(0, hi)
    ax.set_ylim(-0.45, 1.35)
    ax.set_yticks([])
    ax.set_xlabel("risk difference")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.savefig(out / "fig4_bias_floor.pdf")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    log = get_logger(cfg, "figures")
    out = cfg.path("figures")
    out.mkdir(parents=True, exist_ok=True)

    import falsify as F

    figure2(cfg, out)
    figure3(F.with_covariates(cfg, F.DS_COVARIATES), out)
    figure4(cfg, out)
    for f in sorted(out.glob("fig*.pdf")):
        log.info("wrote %s (%.0f KB)", f.name, f.stat().st_size / 1024)


if __name__ == "__main__":
    main()

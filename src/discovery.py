"""Causal discovery on the lagged panel: PC and FCI, with and without time order.

A check on the elicited prior, not a replacement for it. Two algorithms because
they make different assumptions, and the difference between them is the point:

- **PC** assumes causal sufficiency — no hidden common causes. That assumption is
  known to be false here, because BB is latent by construction. PC is run anyway
  so that the comparison is available.
- **FCI** relaxes causal sufficiency and returns a PAG. A bidirected edge
  ``A <-> B`` in a PAG is a data signature of a latent common cause, so FCI is
  the algorithm that could, in principle, see BB.

The question the report asks of this section: does FCI put a bidirected edge
between an activity and the later heart rate? That would be independent
empirical support for the structural claim the ID analysis makes.

Constraint-based discovery removes an edge whenever an independence test fails
to reject, so at this sample size an absent edge means *no detectable
dependence*, not *no effect*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils import Config, get_logger, load_config, write_table

# Edge marks in a PAG/CPDAG as causal-learn encodes them in its graph matrix:
#   G[j,i] =  1 and G[i,j] = -1   ->  i --> j      (tail at i, arrowhead at j)
#   G[i,j] =  1 and G[j,i] =  1   ->  i <-> j      (latent common cause)
#   G[i,j] = -1 and G[j,i] = -1   ->  i --- j      (undirected)
#   G[i,j] =  2                   ->  circle mark at i  (PAG only)


def discretise_hr(hr: np.ndarray, bands: list[int]) -> np.ndarray:
    """Clinical bands from the config, as ordinal codes 0..3."""
    return np.digitize(hr, bands)


def build_lagged(cfg: Config, panel: pd.DataFrame, lag: int, thin: int) -> pd.DataFrame:
    """One row per retained second: current state, activities, future HR.

    ``thin`` keeps every k-th second. Constraint-based discovery assumes i.i.d.
    rows; consecutive seconds of a 1 Hz heart-rate series are anything but, so
    thinning is the crudest possible mitigation and its effect is reported by
    running more than one value.
    """
    hr_col = cfg["data"]["col_hr"]
    bands = cfg["hr_bands"]
    rows = []
    for _, g in panel.groupby("episode_id", sort=True):
        g = g.sort_values("pos").reset_index(drop=True)
        hr = g[hr_col].to_numpy(float)
        valid = g["valid"].to_numpy(bool)
        n = len(g)
        idx = np.arange(0, n - lag, thin)
        ok = valid[idx] & valid[idx + lag]
        idx = idx[ok]
        if idx.size == 0:
            continue
        rows.append(
            pd.DataFrame(
                {
                    "HR_t": discretise_hr(hr[idx], bands),
                    "V_t": g["V"].to_numpy(int)[idx],
                    "St_t": g["St"].to_numpy(int)[idx],
                    "Su_t": g["Su"].to_numpy(int)[idx],
                    "HR_next": discretise_hr(hr[idx + lag], bands),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _edge_string(G, names: list[str], i: int, j: int) -> str | None:
    a, b = G[i, j], G[j, i]
    if a == 0 and b == 0:
        return None

    def mark(v):
        return {1: ">", -1: "-", 2: "o"}.get(int(v), "?")

    # G[i,j] is the mark at i's end; G[j,i] is the mark at j's end.
    left = mark(a).replace(">", "<")
    right = mark(b)
    return f"{names[i]} {left}-{right} {names[j]}"


def summarise(G, names: list[str]) -> pd.DataFrame:
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            e = _edge_string(G, names, i, j)
            if e:
                a, b = int(G[i, j]), int(G[j, i])
                kind = (
                    "bidirected (latent confounder)" if a == 1 and b == 1
                    else "directed" if {a, b} == {1, -1}
                    else "undirected" if a == -1 and b == -1
                    else "partially oriented"
                )
                rows.append({"edge": e, "type": kind, "from": names[i], "to": names[j]})
    return pd.DataFrame(rows)


def run(cfg: Config, data: pd.DataFrame, names: list[str], alpha: float,
        background: bool, log) -> dict:
    from causallearn.search.ConstraintBased.FCI import fci
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

    X = data[names].to_numpy(int)
    bk = None
    if background:
        # The one uncontroversial prior: the future cannot cause the past.
        # This orients the edges that cross the time gap, but deliberately does
        # NOT orient the reverse-causality edges (HR_t versus a contemporaneous
        # activity), which are the ones actually in question.
        #
        # Matched by name pattern rather than by constructing Node objects:
        # freshly built nodes do not compare equal to the ones the search
        # creates internally, so a node-based rule is silently ignored and an
        # impossible future-causes-past edge survives it.
        bk = BackgroundKnowledge()
        for nm in names:
            if nm != "HR_next":
                bk.add_forbidden_by_pattern("HR_next", nm)

    out = {}
    cg = pc(X, alpha, "chisq", node_names=names, background_knowledge=bk, show_progress=False)
    out["pc"] = summarise(cg.G.graph, names)

    g_fci, _ = fci(X, "chisq", alpha, node_names=names, background_knowledge=bk, verbose=False,
                   show_progress=False)
    out["fci"] = summarise(g_fci.graph, names)
    return out


def main() -> None:
    cfg = load_config()
    log = get_logger(cfg, "discovery")
    panel = pd.read_parquet(cfg.path("panel_cache"))
    names = ["HR_t", "V_t", "St_t", "Su_t", "HR_next"]
    alpha = 0.05
    lag = 15  # the expert's BB -> HR delay

    frames = []
    for thin in (1, 30, 60):
        data = build_lagged(cfg, panel, lag=lag, thin=thin)
        log.info("thin=%ds -> %d rows; HR_t bands %s",
                 thin, len(data), np.bincount(data["HR_t"], minlength=4).tolist())
        for background in (False, True):
            res = run(cfg, data, names, alpha, background, log)
            for algo in ("pc", "fci"):
                df = res[algo].copy()
                df.insert(0, "thin_s", thin)
                df.insert(1, "time_order", background)
                df.insert(2, "algorithm", algo.upper())
                df.insert(3, "n_rows", len(data))
                frames.append(df)
                log.info("  %s (time order=%s): %d edges", algo.upper(), background, len(df))
                for r in df.itertuples():
                    log.info("      %-24s %s", r.edge, r.type)

    out = pd.concat(frames, ignore_index=True)
    write_table(cfg, out, "discovery_edges")

    bidir = out[out["type"].str.startswith("bidirected")]
    log.info("bidirected edges found across all four runs: %d", len(bidir))
    if len(bidir):
        log.info("\n%s", bidir.to_string(index=False))
    act_hr = bidir[
        ((bidir["from"].isin(["V_t", "St_t", "Su_t"])) & (bidir["to"] == "HR_next"))
        | ((bidir["to"].isin(["V_t", "St_t", "Su_t"])) & (bidir["from"] == "HR_next"))
    ]
    log.info("activity <-> future HR bidirected edges (the BB signature): %d", len(act_hr))


if __name__ == "__main__":
    main()

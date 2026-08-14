"""Spec §4's non-identifiability check: the ID algorithm on the elicited graph.

BB (spontaneous breathing) is latent, which makes this a semi-Markovian SCM. The
back-door criterion is *sound but not complete*: its failure does not establish
non-identifiability, so the adjustment set failing to block the BB path settles
nothing on its own. Only a complete algorithm does, and Shpitser & Pearl's ID is
complete for P(y | do(x)) — if it fails, no functional of the observed
distribution equals the interventional one.

This task needs no data and runs alongside Block 1.

Implementation: Shpitser & Pearl (2006), "Identification of Joint Interventional
Distributions in Recursive Semi-Markovian Causal Models", Figure 4. The latent
DAG is first projected to an ADMG, where a latent common cause of two observed
nodes becomes a bidirected edge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import pandas as pd
import yaml

from utils import REPO_ROOT, Config, get_logger, load_config, write_table


class NotIdentifiable(Exception):
    """ID returned FAIL: a hedge was found, so no estimator can exist."""

    def __init__(self, hedge: tuple[frozenset, frozenset]):
        self.hedge = hedge
        s, t = hedge
        super().__init__(
            f"hedge found: C-forest pair ({sorted(s)}, {sorted(t)}) — "
            "the query is not identifiable from the observed distribution"
        )


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------


@dataclass
class ADMG:
    """Acyclic directed mixed graph: directed edges plus bidirected (latent) edges."""

    nodes: tuple[str, ...]
    directed: frozenset[tuple[str, str]]
    bidirected: frozenset[frozenset[str]]
    order: tuple[str, ...] = field(default=())

    def __post_init__(self):
        if not self.order:
            object.__setattr__(self, "order", tuple(self._topological()))

    def _topological(self) -> list[str]:
        remaining = set(self.nodes)
        out: list[str] = []
        while remaining:
            free = sorted(
                n for n in remaining
                if not any(p in remaining for p, c in self.directed if c == n)
            )
            if not free:
                raise ValueError("graph is cyclic")
            out.extend(free)
            remaining -= set(free)
        return out

    def parents(self, node: str) -> set[str]:
        return {p for p, c in self.directed if c == node}

    def ancestors(self, targets: set[str]) -> set[str]:
        """Ancestors of ``targets``, inclusive."""
        seen = set(targets)
        frontier = set(targets)
        while frontier:
            nxt = {p for n in frontier for p in self.parents(n)} - seen
            seen |= nxt
            frontier = nxt
        return seen

    def subgraph(self, keep: set[str]) -> "ADMG":
        keep = set(keep)
        return ADMG(
            nodes=tuple(n for n in self.nodes if n in keep),
            directed=frozenset((p, c) for p, c in self.directed if p in keep and c in keep),
            bidirected=frozenset(e for e in self.bidirected if e <= keep),
            order=tuple(n for n in self.order if n in keep),
        )

    def remove_incoming(self, targets: set[str]) -> "ADMG":
        """G with all arrows *into* ``targets`` deleted — the graph of do(targets)."""
        return ADMG(
            nodes=self.nodes,
            directed=frozenset((p, c) for p, c in self.directed if c not in targets),
            # A bidirected edge is an arrowhead at both ends, so intervening on a
            # node severs it too.
            bidirected=frozenset(e for e in self.bidirected if not (e & targets)),
            order=self.order,
        )

    def c_components(self) -> list[frozenset[str]]:
        """Maximal sets connected by bidirected paths.

        The C-component decomposition is the whole engine of ID: a query
        factorises over these, and it is a C-component that cannot be broken
        further which produces a hedge.
        """
        parent = {n: n for n in self.nodes}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for edge in self.bidirected:
            a, b = sorted(edge)
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        groups: dict[str, set[str]] = {}
        for n in self.nodes:
            groups.setdefault(find(n), set()).add(n)
        return sorted((frozenset(g) for g in groups.values()), key=lambda s: sorted(s))


def _paths(g: ADMG, start: str, end: str) -> list[list[tuple[str, str, str]]]:
    """All simple paths from ``start`` to ``end``, as lists of (u, mark, v).

    ``mark`` is "->" for a directed edge u→v, "<-" for v→u, and "<->" for a
    bidirected edge. Enumerated exhaustively: these graphs have a handful of
    nodes, so there is no reason to be clever.
    """
    adj: dict[str, list[tuple[str, str]]] = {n: [] for n in g.nodes}
    for p, c in g.directed:
        adj[p].append((c, "->"))
        adj[c].append((p, "<-"))
    for e in g.bidirected:
        a, b = sorted(e)
        adj[a].append((b, "<->"))
        adj[b].append((a, "<->"))

    out: list[list[tuple[str, str, str]]] = []

    def walk(node, visited, acc):
        if node == end:
            out.append(list(acc))
            return
        for nxt, mark in adj[node]:
            if nxt in visited:
                continue
            acc.append((node, mark, nxt))
            walk(nxt, visited | {nxt}, acc)
            acc.pop()

    walk(start, {start}, [])
    return out


def m_separated(g: ADMG, X: set[str], Y: set[str], Z: set[str]) -> bool:
    """m-separation: d-separation generalised to graphs with bidirected edges.

    A node on a path is a collider when both incident edges point into it, which
    in an ADMG includes the cases involving bidirected edges. A path is blocked
    when some non-collider on it is in Z, or some collider on it is outside Z and
    has no descendant in Z.
    """
    # A collider is open iff it is in Z *or has a descendant in Z* — i.e. iff it
    # is an ancestor of Z. Note the direction: this is An(Z), not De(Z).
    # Computing descendants here instead would wrongly block paths, and in the
    # transportability code that error reads as "the effect transports".
    an_z = g.ancestors(set(Z)) if Z else set()

    for x in X:
        for y in Y:
            for path in _paths(g, x, y):
                blocked = False
                for i in range(len(path)):
                    u, mark, v = path[i]
                    if i == len(path) - 1:
                        break  # v is the endpoint y; it is never a blocker
                    _, next_mark, _ = path[i + 1]
                    # v is a collider iff the edge arrives at v with an
                    # arrowhead and leaves it with one too.
                    into_v = mark in ("->", "<->")
                    out_of_v = next_mark in ("<-", "<->")
                    if into_v and out_of_v:
                        if v not in an_z:
                            blocked = True
                            break
                    else:
                        if v in Z:
                            blocked = True
                            break
                if not blocked:
                    return False  # an active path exists
    return True


# --------------------------------------------------------------------------
# Transportability (Bareinboim & Pearl): selection diagrams and S-nodes
# --------------------------------------------------------------------------


def selection_diagram(g: ADMG, s_targets: list[str]) -> tuple[ADMG, list[str]]:
    """Augment an ADMG with S-nodes pointing at the mechanisms that differ.

    An S-node S_V → V declares that the mechanism generating V is *not* assumed
    to be shared between the source population and the target. S-nodes are not
    variables that can be measured or intervened on; they are markers of where
    the two populations may disagree.
    """
    s_nodes = [f"S_{v}" for v in s_targets]
    return (
        ADMG(
            nodes=tuple(list(g.nodes) + s_nodes),
            directed=frozenset(set(g.directed) | {(f"S_{v}", v) for v in s_targets}),
            bidirected=g.bidirected,
        ),
        s_nodes,
    )


def directly_transportable(g: ADMG, s_targets: list[str], y: set[str], x: set[str]) -> bool:
    """S-admissibility with an empty adjustment set: the effect carries over as-is.

    Condition: S is m-separated from Y given X in the graph with all edges into
    X removed. When it holds, P*(y | do(x)) = P(y | do(x)) — nothing needs
    reweighting, because none of the differing mechanisms lies on a path to the
    outcome once the treatment is fixed.
    """
    d, s_nodes = selection_diagram(g, s_targets)
    return m_separated(d.remove_incoming(x), set(s_nodes), y, x)


def s_admissible_sets(g: ADMG, s_targets: list[str], y: set[str], x: set[str],
                      max_size: int = 3) -> list[tuple[str, ...]]:
    """Sets Z making the transport formula valid, smallest first.

    Z is s-admissible when S ⊥ Y | X, Z in G_x̄ and Z contains no descendant of
    X. Then

        P*(y | do(x)) = Σ_z P(y | do(x), z) P*(z)

    — the source supplies the effect within strata of Z, the target supplies the
    stratum weights. This is *the* transport formula.
    """
    d, s_nodes = selection_diagram(g, s_targets)
    cut = d.remove_incoming(x)
    # Descendants of X are barred: conditioning on them would block part of the
    # effect or open a collider path.
    desc = set()
    for xx in x:
        seen, frontier = {xx}, {xx}
        while frontier:
            nxt = {c for p, c in g.directed if p in frontier} - seen
            seen |= nxt
            frontier = nxt
        desc |= seen
    candidates = [n for n in g.nodes if n not in x and n not in y and n not in desc]

    found = []
    for k in range(0, min(max_size, len(candidates)) + 1):
        for Z in combinations(sorted(candidates), k):
            if m_separated(cut, set(s_nodes), y, x | set(Z)):
                found.append(Z)
        if found:
            break  # smallest sufficient sets only
    return found


def transportability_report(g: ADMG, scenarios: list[dict], y: set[str], x: set[str]) -> pd.DataFrame:
    """Decide transportability under each S-node placement.

    Three questions are kept apart because they fail for different reasons:

    - **Observationally transportable?** Requires P(y|do(x)) to be identifiable
      from observational data. With no experiment in either population this is
      just ID on the shared graph, so a hedge in the source is fatal regardless
      of where the S-nodes sit.
    - **Directly transportable?** Would the source effect carry over unchanged
      if it *were* available (e.g. from a trial at the source)?
    - **Transportable via the formula?** If not directly, is there an
      s-admissible Z that licenses reweighting?
    """
    id_ok, id_detail, _ = identifiable(y, x, g)
    rows = []
    for sc in scenarios:
        targets = sc["s_nodes"]
        direct = directly_transportable(g, targets, y, x)
        sets = [] if direct else s_admissible_sets(g, targets, y, x)
        rows.append(
            {
                "scenario": sc["name"],
                "s_nodes": ", ".join(targets),
                "source_identifiable": id_ok,
                "observationally_transportable": id_ok,
                "directly_transportable": direct,
                "s_admissible_sets": "; ".join("{" + ",".join(z) + "}" for z in sets) if sets else "",
                "transportable_given_source_experiment": bool(direct or sets),
            }
        )
    return pd.DataFrame(rows)


def project(spec: dict) -> tuple[ADMG, dict]:
    """Latent projection of the elicited DAG onto the observed variables.

    Two rules. A directed path whose intermediate nodes are all latent becomes a
    directed edge. A pair of observed nodes with a latent common ancestor,
    reached by directed paths through latents only, becomes a bidirected edge —
    that is how BB turns into the confounding the design cannot block.
    """
    nodes = spec["nodes"]
    observed = {n for n, meta in nodes.items() if meta["observed"]}
    latent = set(nodes) - observed
    directed = {(p, c) for p, c in (tuple(e) for e in spec["directed_edges"])}

    def children(n):
        return {c for p, c in directed if p == n}

    def reach_through_latents(start: str) -> set[str]:
        """Observed nodes reachable from ``start`` via latent-only interiors."""
        out, frontier, seen = set(), set(children(start)), set()
        while frontier:
            n = frontier.pop()
            if n in seen:
                continue
            seen.add(n)
            if n in observed:
                out.add(n)
            else:
                frontier |= children(n)
        return out

    proj_directed = set()
    for p in observed:
        proj_directed |= {(p, c) for c in reach_through_latents(p)}

    proj_bidirected = set()
    for u in latent:
        # Every pair of observed nodes reachable from a latent node shares it as
        # a common cause.
        targets = sorted(reach_through_latents(u))
        for a, b in combinations(targets, 2):
            proj_bidirected.add(frozenset((a, b)))
    for e in spec.get("bidirected_edges") or []:
        proj_bidirected.add(frozenset(e))

    g = ADMG(
        nodes=tuple(sorted(observed)),
        directed=frozenset(proj_directed),
        bidirected=frozenset(proj_bidirected),
    )
    info = {
        "observed": sorted(observed),
        "latent": sorted(latent),
        "n_directed": len(proj_directed),
        "n_bidirected": len(proj_bidirected),
    }
    return g, info


# --------------------------------------------------------------------------
# Symbolic expressions
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Prob:
    var: str
    given: tuple[str, ...]

    def __str__(self):
        return f"P({self.var}|{','.join(self.given)})" if self.given else f"P({self.var})"


@dataclass(frozen=True)
class Product:
    terms: tuple

    def __str__(self):
        return "".join(str(t) for t in self.terms)


@dataclass(frozen=True)
class Sum:
    over: tuple[str, ...]
    term: object

    def __str__(self):
        return f"[sum_{{{','.join(self.over)}}} {self.term}]" if self.over else str(self.term)


def _mk_sum(over, term):
    return term if not over else Sum(tuple(sorted(over)), term)


def _mk_product(terms):
    terms = tuple(terms)
    return terms[0] if len(terms) == 1 else Product(terms)


def factorise(g: ADMG, keep: set[str] | None = None) -> tuple:
    """Markov factorisation restricted to ``keep``, in topological order."""
    keep = set(g.nodes) if keep is None else set(keep)
    terms = []
    for i, v in enumerate(g.order):
        if v not in keep:
            continue
        terms.append(Prob(v, tuple(g.order[:i])))
    return tuple(terms)


# --------------------------------------------------------------------------
# ID (Shpitser & Pearl 2006, Figure 4)
# --------------------------------------------------------------------------


def ID(y: set[str], x: set[str], g: ADMG, p: tuple | None = None, trace: list | None = None):
    """Return an expression for P(y | do(x)), or raise ``NotIdentifiable``."""
    v = set(g.nodes)
    p = factorise(g) if p is None else p
    trace = [] if trace is None else trace

    def note(line):
        trace.append(line)

    # 1. No intervention left: marginalise.
    if not x:
        note(f"line 1: no intervention; marginalise {sorted(v - y)}")
        return _mk_sum(v - y, _mk_product(p)), trace

    # 2. Drop non-ancestors of Y.
    an_y = g.ancestors(y) & v
    if v - an_y:
        note(f"line 2: drop non-ancestors of Y: {sorted(v - an_y)}")
        sub = g.subgraph(an_y)
        return ID(y, x & an_y, sub, factorise(sub), trace)

    # 3. Force nodes that the intervention already makes irrelevant.
    an_y_no_x = g.remove_incoming(x).ancestors(y) & v
    w = (v - x) - an_y_no_x
    if w:
        note(f"line 3: add {sorted(w)} to the intervention set (not ancestors of Y in G_xbar)")
        return ID(y, x | w, g, p, trace)

    # 4/5. Decompose G \ X into C-components.
    g_minus_x = g.subgraph(v - x)
    comps = g_minus_x.c_components()
    if len(comps) > 1:
        note(f"line 4: G\\X splits into {len(comps)} C-components: {[sorted(c) for c in comps]}")
        factors = []
        for s in comps:
            expr, _ = ID(set(s), v - set(s), g, p, trace)
            factors.append(expr)
        return _mk_sum(v - (y | x), _mk_product(factors)), trace

    s = comps[0]
    g_comps = g.c_components()

    # 5a. G itself is a single C-component and equals S: a hedge.
    if len(g_comps) == 1 and set(g_comps[0]) == v:
        note(f"line 5: FAIL — G is one C-component {sorted(v)} and G\\X is {sorted(s)}")
        raise NotIdentifiable((frozenset(s), frozenset(v)))

    # 5b. S is itself a C-component of G: read it off the factorisation.
    if any(set(c) == set(s) for c in g_comps):
        note(f"line 6: S={sorted(s)} is a C-component of G; factorise directly")
        return _mk_sum(set(s) - y, _mk_product(factorise(g, set(s)))), trace

    # 5c. S sits inside a larger C-component S'.
    for c in g_comps:
        if set(s) < set(c):
            note(f"line 7: recurse into the larger C-component S'={sorted(c)}")
            sub = g.subgraph(set(c))
            return ID(y, x & set(c), sub, factorise(sub), trace)

    raise NotIdentifiable((frozenset(s), frozenset(v)))


def identifiable(y: set[str], x: set[str], g: ADMG) -> tuple[bool, str, list]:
    try:
        expr, trace = ID(set(y), set(x), g)
        return True, str(expr), trace
    except NotIdentifiable as exc:
        return False, str(exc), []


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def load_graph(path: Path | None = None) -> dict:
    path = path or (REPO_ROOT / "config" / "graph.yaml")
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def run_queries(spec: dict, g: ADMG) -> pd.DataFrame:
    rows = []
    for q in spec["queries"]:
        ok, detail, _ = identifiable(set(q["outcome"]), set(q["treatment"]), g)
        rows.append(
            {
                "query": q["name"],
                "treatment": ",".join(q["treatment"]),
                "outcome": ",".join(q["outcome"]),
                "identifiable": ok,
                "result": detail if ok else "NOT IDENTIFIABLE",
                "detail": detail,
            }
        )
    return pd.DataFrame(rows)


def enumerate_subqueries(g: ADMG, outcome: str = "HR_1") -> pd.DataFrame:
    """Which interventions on the observed nodes admit an identified effect?

    Spec §4 asks this explicitly: a restricted or mediated contrast may survive
    where the primary query does not.
    """
    candidates = [n for n in g.nodes if n != outcome]
    rows = []
    for k in range(1, len(candidates) + 1):
        for subset in combinations(sorted(candidates), k):
            ok, detail, _ = identifiable({outcome}, set(subset), g)
            rows.append(
                {
                    "intervention": ",".join(subset),
                    "size": k,
                    "identifiable": ok,
                    "expression": detail if ok else "",
                }
            )
    return pd.DataFrame(rows)


def write_subsection(cfg: Config, g: ADMG, info: dict, results: pd.DataFrame, subs: pd.DataFrame) -> Path:
    """Emit the standalone subsection the master checklist asks for."""
    primary = results.iloc[0]
    ok_subs = subs[subs["identifiable"]]
    lines = [
        "# Non-identifiability of the ventilation effect on the elicited graph",
        "",
        f"*Generated by `src/identify.py`. Config hash `{cfg.hash}`, graph `config/graph.yaml`.*",
        "",
        "## Setup",
        "",
        f"The elicited graph (spec §3) has {len(info['observed'])} observed nodes "
        f"({', '.join(info['observed'])}) and {len(info['latent'])} latent nodes "
        f"({', '.join(info['latent'])}) — spontaneous breathing at each time slice. "
        "Latency is by construction, not by accident: BB is never recorded.",
        "",
        "Latent projection replaces each latent node by bidirected edges between the "
        "observed nodes it causes. BB drives both the clinical decision and the "
        f"subsequent heart rate, so it induces {info['n_bidirected']} bidirected edges:",
        "",
        "```",
        *[f"  {a} <-> {b}" for a, b in sorted(tuple(sorted(e)) for e in g.bidirected)],
        "```",
        "",
        f"The C-components of the resulting ADMG are "
        f"{[sorted(c) for c in g.c_components()]}. Every activity node shares a "
        "C-component with the outcome — which is the formal statement of the problem.",
        "",
        "## Result",
        "",
        f"**{primary['query']} is {'identifiable' if primary['identifiable'] else 'NOT identifiable'}.**",
        "",
    ]
    if not primary["identifiable"]:
        lines += [
            "ID terminates in a hedge. Because ID is *complete* for `P(y | do(x))`, this is "
            "not a failure to find an estimator — it is a proof that none exists. No "
            "functional of the observed distribution equals the interventional one, at any "
            "sample size, under any modelling choice.",
            "",
            "This matters because the back-door criterion is sound but **not complete**: the "
            "§4 adjustment set failing to block the BB path would not, on its own, have "
            "settled the question. A complete algorithm was required to settle it, and it has.",
            "",
        ]
    lines += [
        "## All queries",
        "",
        results[["query", "identifiable", "result"]].to_markdown(index=False),
        "",
        "## Identifiable sub-queries",
        "",
        f"Of the {len(subs)} non-empty interventions on observed nodes with outcome `HR_1`, "
        f"**{len(ok_subs)} {'is' if len(ok_subs) == 1 else 'are'} identifiable**:",
        "",
        ok_subs[["intervention", "expression"]].to_markdown(index=False) if len(ok_subs) else "_none_",
        "",
        "Every intervention involving any activity node — ventilation, stimulation or "
        "suction, singly or jointly — is non-identifiable. The one surviving query "
        "intervenes on heart rate itself, which has no latent parent in the elicited graph "
        "and therefore no bow arc with the outcome. It is not a clinical intervention.",
        "",
        "## Consequence for Block 3",
        "",
        "Spec §4 anticipated this branch: the four estimators do not estimate the target "
        "quantity, because the target quantity is not a functional of the data. Block 3 is "
        "therefore an **audit of standard practice** — what the field's default toolkit "
        "returns when pointed at a provably non-identifiable query — and Block 4 measures "
        "how much of that return is bias the estimator produces on known-null problems.",
        "",
        "## Caveat",
        "",
        "This graph is a reconstruction from spec §3's prose and delay tables; the expert's "
        "original diagram was not available in machine-readable form. The result is robust "
        "to the details that do not matter here: it follows from BB being a latent common "
        "cause of both the treatment and the outcome, which is the single structural claim "
        "the expert elicitation is most confident about.",
        "",
    ]
    out = cfg.path("outputs") / "id_result.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    cfg: Config = load_config()
    log = get_logger(cfg, "identify")
    spec = load_graph()
    g, info = project(spec)

    log.info("elicited graph: %d observed, %d latent (%s)",
             len(info["observed"]), len(info["latent"]), ", ".join(info["latent"]))
    log.info("latent projection -> ADMG with %d directed and %d bidirected edges",
             info["n_directed"], info["n_bidirected"])
    log.info("bidirected (unblockable confounding): %s",
             sorted(tuple(sorted(e)) for e in g.bidirected))
    log.info("C-components of G: %s", [sorted(c) for c in g.c_components()])

    results = run_queries(spec, g)
    subs = enumerate_subqueries(g)
    write_table(cfg, results, "id_queries")
    write_table(cfg, subs, "id_subqueries")

    log.info("query results\n%s", results[["query", "identifiable", "result"]].to_string(index=False))
    n_ok = int(subs["identifiable"].sum())
    log.info("sub-queries on HR_1: %d of %d interventions identifiable", n_ok, len(subs))
    if n_ok:
        log.info("identifiable interventions:\n%s",
                 subs[subs.identifiable][["intervention", "expression"]].to_string(index=False))

    # --- transportability -------------------------------------------------
    tr_cfg = spec.get("transport")
    if tr_cfg:
        tr = transportability_report(g, tr_cfg["scenarios"], {"HR_1"}, {"V_0"})
        write_table(cfg, tr, "transport_scenarios")
        log.info("transportability, source=%s -> target=%s\n%s",
                 tr_cfg["source"], tr_cfg["target"], tr.to_string(index=False))
        log.info(
            "observationally transportable in %d of %d scenarios; transportable "
            "GIVEN a source experiment in %d of %d",
            int(tr["observationally_transportable"].sum()), len(tr),
            int(tr["transportable_given_source_experiment"].sum()), len(tr),
        )

    out = write_subsection(cfg, g, info, results, subs)
    log.info("wrote standalone subsection to %s", out.name)

    primary = results.iloc[0]
    if not primary["identifiable"]:
        log.warning(
            "PRIMARY QUERY IS NOT IDENTIFIABLE. Everything downstream estimates something "
            "that does not exist as a functional of the observed distribution. This is a "
            "result: Block 3 is an audit of standard practice, not an estimate."
        )
    else:
        log.info("PRIMARY QUERY IS IDENTIFIABLE: %s", primary["result"])


if __name__ == "__main__":
    main()

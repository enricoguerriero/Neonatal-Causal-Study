"""Validate the hand-rolled ID algorithm against graphs with known answers.

A complete algorithm that is subtly wrong would return "not identifiable" for
the elicited graph and look exactly like a correct one returning the expected
answer. These cases are the only thing separating those two states, so they run
before the elicited graph is trusted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from identify import ADMG, identifiable, load_graph, project  # noqa: E402


def admg(nodes, directed, bidirected=()):
    return ADMG(
        nodes=tuple(nodes),
        directed=frozenset(tuple(e) for e in directed),
        bidirected=frozenset(frozenset(e) for e in bidirected),
    )


# --- textbook cases -------------------------------------------------------


def test_backdoor_is_identifiable():
    """X <- Z -> Y, X -> Y. Confounder observed, so adjustment works."""
    g = admg(["X", "Y", "Z"], [("Z", "X"), ("Z", "Y"), ("X", "Y")])
    ok, expr, _ = identifiable({"Y"}, {"X"}, g)
    assert ok, expr
    assert "Z" in expr


def test_bow_arc_is_not_identifiable():
    """X -> Y with X <-> Y. The canonical non-identifiable graph."""
    g = admg(["X", "Y"], [("X", "Y")], [("X", "Y")])
    ok, expr, _ = identifiable({"Y"}, {"X"}, g)
    assert not ok, f"bow arc must fail, got {expr}"


def test_front_door_is_identifiable():
    """X -> M -> Y with X <-> Y. Identifiable, though no back-door set exists."""
    g = admg(["X", "M", "Y"], [("X", "M"), ("M", "Y")], [("X", "Y")])
    ok, expr, _ = identifiable({"Y"}, {"X"}, g)
    assert ok, expr
    assert "M" in expr


def test_unconfounded_chain_is_identifiable():
    g = admg(["X", "Y"], [("X", "Y")])
    ok, expr, _ = identifiable({"Y"}, {"X"}, g)
    assert ok, expr


def test_instrument_alone_does_not_identify():
    """Z -> X -> Y with X <-> Y. An IV gives a LATE, not P(y|do(x)) nonparametrically."""
    g = admg(["Z", "X", "Y"], [("Z", "X"), ("X", "Y")], [("X", "Y")])
    ok, _, _ = identifiable({"Y"}, {"X"}, g)
    assert not ok


def test_effect_on_a_non_descendant_is_the_marginal():
    """Intervening on Y cannot change X, so P(x | do(y)) = P(x)."""
    g = admg(["X", "Y"], [("X", "Y")])
    ok, expr, _ = identifiable({"X"}, {"Y"}, g)
    assert ok and expr.startswith("P(X)")


def test_c_components_split_on_bidirected_edges():
    g = admg(["A", "B", "C", "D"], [], [("A", "B"), ("C", "D")])
    comps = [sorted(c) for c in g.c_components()]
    assert comps == [["A", "B"], ["C", "D"]]


def test_intervention_cuts_bidirected_edges():
    """do(X) severs X <-> Y: a bidirected edge is an arrowhead at both ends."""
    g = admg(["X", "Y"], [("X", "Y")], [("X", "Y")])
    cut = g.remove_incoming({"X"})
    assert not cut.bidirected


# --- latent projection ----------------------------------------------------


def test_projection_turns_a_latent_common_cause_into_a_bidirected_edge():
    spec = {
        "nodes": {"U": {"observed": False}, "X": {"observed": True}, "Y": {"observed": True}},
        "directed_edges": [["U", "X"], ["U", "Y"], ["X", "Y"]],
        "bidirected_edges": [],
    }
    g, info = project(spec)
    assert info["latent"] == ["U"]
    assert frozenset({"X", "Y"}) in g.bidirected
    assert ("X", "Y") in g.directed


def test_projection_contracts_a_latent_mediator_into_a_directed_edge():
    spec = {
        "nodes": {"X": {"observed": True}, "M": {"observed": False}, "Y": {"observed": True}},
        "directed_edges": [["X", "M"], ["M", "Y"]],
        "bidirected_edges": [],
    }
    g, _ = project(spec)
    assert ("X", "Y") in g.directed
    assert not g.bidirected


# --- the elicited graph ---------------------------------------------------


@pytest.fixture(scope="module")
def elicited():
    return project(load_graph())


def test_elicited_graph_loads_and_projects(elicited):
    g, info = elicited
    assert set(info["latent"]) == {"BB_0", "BB_1"}
    assert set(g.nodes) == {"HR_0", "HR_1", "St_0", "Su_0", "V_0"}


def test_stimulation_has_no_direct_edge_to_heart_rate():
    """Mechanism asymmetry (spec §3): St reaches HR only through BB.

    After projection the edge appears, because BB_1 is latent and contracts —
    so the asymmetry must be asserted on the *elicited* graph, not the ADMG.
    """
    spec = load_graph()
    edges = {tuple(e) for e in spec["directed_edges"]}
    assert ("St_0", "HR_1") not in edges
    assert ("St_0", "BB_1") in edges
    assert ("V_0", "HR_1") in edges


# --- m-separation ---------------------------------------------------------


def test_m_separation_chain_and_fork():
    """Textbook: a chain and a fork are blocked by the middle node."""
    chain = admg(["X", "M", "Y"], [("X", "M"), ("M", "Y")])
    from identify import m_separated
    assert not m_separated(chain, {"X"}, {"Y"}, set())
    assert m_separated(chain, {"X"}, {"Y"}, {"M"})

    fork = admg(["X", "Z", "Y"], [("Z", "X"), ("Z", "Y")])
    assert not m_separated(fork, {"X"}, {"Y"}, set())
    assert m_separated(fork, {"X"}, {"Y"}, {"Z"})


def test_m_separation_collider_opens_when_conditioned():
    """A collider blocks until it, or a descendant, is conditioned on."""
    from identify import m_separated
    g = admg(["X", "Y", "C", "D"], [("X", "C"), ("Y", "C"), ("C", "D")])
    assert m_separated(g, {"X"}, {"Y"}, set())
    assert not m_separated(g, {"X"}, {"Y"}, {"C"})
    assert not m_separated(g, {"X"}, {"Y"}, {"D"})


def test_m_separation_treats_bidirected_ends_as_arrowheads():
    """X <-> C <-> Y is a collider at C, so it blocks until C is conditioned."""
    from identify import m_separated
    g = admg(["X", "C", "Y"], [], [("X", "C"), ("C", "Y")])
    assert m_separated(g, {"X"}, {"Y"}, set())
    assert not m_separated(g, {"X"}, {"Y"}, {"C"})


# --- transportability -----------------------------------------------------


def test_direct_transportability_when_s_touches_nothing_relevant():
    """S on a variable disconnected from Y: the effect carries over unchanged."""
    from identify import directly_transportable
    g = admg(["X", "Y", "Q"], [("X", "Y")])
    assert directly_transportable(g, ["Q"], {"Y"}, {"X"})


def test_s_on_the_outcome_mechanism_defeats_transport():
    """If the outcome mechanism itself differs, nothing licenses carrying it over."""
    from identify import directly_transportable, s_admissible_sets
    g = admg(["X", "W", "Y"], [("W", "X"), ("W", "Y"), ("X", "Y")])
    assert not directly_transportable(g, ["Y"], {"Y"}, {"X"})
    assert s_admissible_sets(g, ["Y"], {"Y"}, {"X"}) == []


def test_covariate_shift_is_transportable_by_reweighting():
    """The canonical case: S -> W only, so the transport formula applies over W."""
    from identify import directly_transportable, s_admissible_sets
    g = admg(["X", "W", "Y"], [("W", "X"), ("W", "Y"), ("X", "Y")])
    assert not directly_transportable(g, ["W"], {"Y"}, {"X"})
    sets = s_admissible_sets(g, ["W"], {"Y"}, {"X"})
    assert ("W",) in sets


def test_s_admissible_sets_exclude_descendants_of_treatment():
    """Conditioning on a mediator would block part of the very effect we transport."""
    from identify import s_admissible_sets
    g = admg(["X", "M", "Y"], [("X", "M"), ("M", "Y")])
    for z in s_admissible_sets(g, ["M"], {"Y"}, {"X"}):
        assert "M" not in z

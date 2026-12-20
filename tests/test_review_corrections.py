"""Regression cases for the corrections that followed the review of the shortcut fixes."""
import networkx as nx
import pytest

import flowpaths as fp


SOLVER = {"external_solver": "highs", "threads": 1, "tolerance": 1e-6}


def graph(*edges):
    g = nx.DiGraph()
    g.add_weighted_edges_from(edges, weight="f")
    return g


@pytest.mark.parametrize("edges", [
    [("s", "a", 2.5), ("a", "t", 2.5)],
    [("s", "a", 2.5), ("a", "t", 2.5), ("s", "b", 1.5), ("b", "t", 1.5)],
    [("s", "a", 1_000_000_000.25), ("a", "t", 1_000_000_000.25)],
])
def test_greedy_respects_integer_weights(edges):
    # A fractional flow has no decomposition with integer weights; the greedy shortcut returned its bottlenecks.
    g = graph(*edges)
    for k in (1, 2):
        model = fp.kFlowDecomp(g, "f", k=k, weight_type=int, solver_options=SOLVER)
        assert not model.solve()
    assert not fp.MinFlowDecomp(g, "f", weight_type=int, solver_options=SOLVER).solve()
    # with float weights the greedy still answers
    model = fp.MinFlowDecomp(g, "f", weight_type=float, solver_options=SOLVER)
    assert model.solve()
    assert "greedy_solve_time" in model.solve_statistics


def test_greedy_keeps_integral_float_observations():
    g = graph(("s", "a", 2.0), ("a", "t", 2.0), ("s", "b", 3.0), ("b", "t", 3.0))
    model = fp.kFlowDecomp(g, "f", k=2, weight_type=int, solver_options=SOLVER)
    assert model.solve()
    assert "greedy_solve_time" in model.solve_statistics
    assert sorted(model.get_solution()["weights"]) == [2, 3]

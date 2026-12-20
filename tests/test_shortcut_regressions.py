"""Regression cases for exact shortcuts and their solver fallbacks."""
import networkx as nx
import pytest

import flowpaths as fp


SOLVER = {"external_solver": "highs", "threads": 1, "tolerance": 1e-6}


def graph(*edges):
    g = nx.DiGraph()
    g.add_weighted_edges_from(edges, weight="f")
    return g


@pytest.mark.parametrize("mfdw", [True, False])
def test_fractional_counted_flow(mfdw):
    g = graph(("s", "a", 1_000_000_000.25), ("a", "t", 1))
    model = fp.MinFlowDecomp(g, "f", weight_type=int, elements_to_ignore=[("a", "t")],
                             optimization_options={"optimize_with_mfdw": mfdw}, solver_options=SOLVER)
    assert not model.solve()

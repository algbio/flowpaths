"""E28: kFlowDecomp computed the flow-safe paths (Khan et al.) from the flow values of ignored edges too, whenever the
flow was conserved. The explained flow of an ignored edge is free, so these paths need not be safe, and fixing them
could cut off every solution."""
import networkx as nx
import pytest

import flowpaths as fp

SOLVER_OPTIONS = {"threads": 1, "time_limit": 30}


def _graph():
    # With the flow of the ignored edges, the path a -> b -> d would be flow-safe; but the subpath constraint forces
    # the only solution path through a -> c -> d (the flow of the ignored edges does not need to be explained)
    G = nx.DiGraph()
    for u, v, f in [("a", "b", 5), ("a", "c", 5), ("b", "d", 5), ("c", "d", 5), ("x", "a", 10), ("d", "y", 10)]:
        G.add_edge(u, v, flow=f)
    ignored = [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]
    return G, ignored


@pytest.mark.parametrize("flow_safe_paths", [True, False])
def test_kflowdecomp_flow_safe_paths_with_ignored_edges(flow_safe_paths):
    G, ignored = _graph()
    model = fp.kFlowDecomp(G, flow_attr="flow", k=1, elements_to_ignore=ignored, subpath_constraints=[[("a", "c")]],
                           optimization_options={"optimize_with_flow_safe_paths": flow_safe_paths},
                           solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved()
    assert model.get_solution()["paths"] == [["x", "a", "c", "d", "y"]]


def test_minflowdecomp_with_ignored_edges():
    G, ignored = _graph()
    model = fp.MinFlowDecomp(G, flow_attr="flow", elements_to_ignore=ignored, subpath_constraints=[[("a", "c")]],
                             solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved()
    assert model.get_solution()["paths"] == [["x", "a", "c", "d", "y"]]

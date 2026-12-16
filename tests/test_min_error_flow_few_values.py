"""E38: MinErrorFlow(few_flow_values_epsilon=...) had no effect on the output (the second model, minimizing the number of
distinct flow values, was solved, but the cached solution of the first model was returned); it raised a KeyError on
node-weighted graphs; and the error of the second model was read from its error variables, which only bound the errors
from above."""
import networkx as nx
import pytest

import flowpaths as fp

SOLVER_OPTIONS = {"threads": 1, "time_limit": 30}


def _edge_graph():
    # Two s-t paths with flows (5, 6) and (7, 7). The minimum error is 1 (first path 5 or 6), with 2 distinct values;
    # with a large epsilon, all flows can be 7 (error 2 + 1 = 3), with 1 distinct value.
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 5), ("a", "t", 6), ("s", "b", 7), ("b", "t", 7)]:
        G.add_edge(u, v, flow=f)
    return G


def test_without_few_flow_values():
    model = fp.MinErrorFlow(_edge_graph(), flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS)
    model.solve()
    sol = model.get_solution()
    assert sol["error"] == 1 and sol["objective_value"] == pytest.approx(1)
    assert len({d["flow"] for _, _, d in sol["graph"].edges(data=True)}) == 2


@pytest.mark.parametrize("weight_type", [int, float])
def test_few_flow_values_edge_graph(weight_type):
    model = fp.MinErrorFlow(_edge_graph(), flow_attr="flow", weight_type=weight_type, few_flow_values_epsilon=10,
                            solver_options=SOLVER_OPTIONS)
    assert model.solve()
    sol = model.get_solution()
    values = {d["flow"] for _, _, d in sol["graph"].edges(data=True)}
    assert len(values) == 1
    assert model.solve_statistics["few_flow_values_number"] == 1
    # The error and the objective are those of the returned flow values
    expected = sum(abs(d["flow"] - _edge_graph().edges[u, v]["flow"]) for u, v, d in sol["graph"].edges(data=True))
    assert sol["error"] == pytest.approx(expected)
    assert sol["objective_value"] == pytest.approx(expected)
    assert sol["error"] <= 11 + 1e-6


def test_few_flow_values_node_graph():
    G = nx.DiGraph()
    for node, f in {"a": 5, "b": 6, "c": 7, "d": 7}.items():
        G.add_node(node, flow=f)
    G.add_edges_from([("a", "b"), ("c", "d")])
    model = fp.MinErrorFlow(G, flow_attr="flow", flow_attr_origin="node", weight_type=int, few_flow_values_epsilon=10,
                            solver_options=SOLVER_OPTIONS)
    assert model.solve()
    sol = model.get_solution()
    values = {d["flow"] for _, d in sol["graph"].nodes(data=True)}
    assert len(values) == 1
    assert sol["error"] == sum(abs(d["flow"] - G.nodes[v]["flow"]) for v, d in sol["graph"].nodes(data=True))
    assert sol["error"] <= 11

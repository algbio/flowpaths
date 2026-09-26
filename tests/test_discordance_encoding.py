"""
Regression tests for the encoding of discordant nodes in kMinDiscordantNodes and kMinDiscordantNodesCycles.

- The big-M constants of the HiGHS encoding must allow any explained flow, up to k times the maximum path weight
  (they used to be 2 times the maximum path weight, which is too small for k >= 3).
- With int path weights, every integer outside the interval of a node must be allowed, also when the ends of the
  interval are fractional (see also test_min_discordant_nodes_integer_intervals.py).
"""

import networkx as nx
import pytest
import flowpaths as fp

SOLVERS = ["highs", "gurobi"]
MODELS = [fp.kMinDiscordantNodes, fp.kMinDiscordantNodesCycles]


def solver_options(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 60}


def bottleneck_graph():
    # a1, a2, a3 (flow 100) -> b (flow 1) -> c1, c2, c3 (flow 100). Every node and edge must be covered, so we need
    # the 3 paths a_j -> b -> c_j; with weight 100 each, only b is discordant (explained flow 300).
    G = nx.DiGraph()
    G.graph["id"] = "bottleneck"
    G.add_node("b", flow=1)
    for j in range(1, 4):
        G.add_node(f"a{j}", flow=100)
        G.add_node(f"c{j}", flow=100)
        G.add_edge(f"a{j}", "b")
        G.add_edge("b", f"c{j}")
    return G


def fractional_interval_graph():
    # a1, a2 (flow 3) -> b (flow 5) -> c1, c2 (flow 3), discordance tolerance 0.1: the interval of b is [4.5, 5.5],
    # the one of the other nodes is [2.7, 3.3]. With int weights, the paths a_j -> b -> c_j of weight 3 leave only
    # b discordant (explained flow 6). With float weights, the weights 2.7 leave no node discordant.
    G = nx.DiGraph()
    G.graph["id"] = "fractional_interval"
    G.add_node("b", flow=5)
    for j in range(1, 3):
        G.add_node(f"a{j}", flow=3)
        G.add_node(f"c{j}", flow=3)
        G.add_edge(f"a{j}", "b")
        G.add_edge("b", f"c{j}")
    return G


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("model_type", MODELS)
@pytest.mark.parametrize("weight_type", [int, float])
def test_big_m_allows_large_explained_flow(model_type, weight_type, solver):
    model = model_type(G=bottleneck_graph(), flow_attr="flow", k=3, weight_type=weight_type, solver_options=solver_options(solver))
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_objective_value() == 1


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("model_type", MODELS)
@pytest.mark.parametrize("weight_type, expected", [(int, 1), (float, 0)])
def test_int_weights_with_fractional_interval(model_type, weight_type, expected, solver):
    model = model_type(G=fractional_interval_graph(), flow_attr="flow", k=2, weight_type=weight_type, solver_options=solver_options(solver))
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_objective_value() == expected

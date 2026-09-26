"""
Regression tests: in the models with cycles, a walk can use an edge of a strongly connected component several times,
so the explained flow of the walk on the edge (its weight times the number of times it uses the edge) can exceed
the upper bound of the walk weights. The product variables and the edge error variables must allow this.

In the graphs below, the optimal solution has one walk that goes twice through an edge, with a weight close to the
maximum edge flow; the product variables used to have upper bound k * (maximum edge flow), so it was cut off.
"""

import networkx as nx
import pytest
import flowpaths as fp

SOLVERS = ["highs", "gurobi"]


def solver_options(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 60}


def two_cycle_graph():
    # s0 -100-> a -150-> b -100-> t0, and b -100-> a.
    # The walk s0, a, b, a, b, t0 of weight 100 has errors 0, 50, 0, 0 (kLeastAbsErrorsCycles optimum 50);
    # of weight 87.5 it needs slack 12.5 (kMinPathErrorCycles optimum 12.5: |150 - 2 * 87.5| <= 2 * 12.5).
    G = nx.DiGraph()
    G.graph["id"] = "two_cycle"
    G.add_edge("s0", "a", flow=100)
    G.add_edge("a", "b", flow=150)
    G.add_edge("b", "a", flow=100)
    G.add_edge("b", "t0", flow=100)
    return G


def three_cycle_graph():
    # s0 -100-> a -50-> b -100-> t0, and b -100-> c -100-> a.
    # The walk s0, a, b, c, a, b, t0 of weight 100 has only the error 2 * 100 - 50 = 150 on (a, b),
    # which is larger than k * (maximum edge flow) = 100.
    G = nx.DiGraph()
    G.graph["id"] = "three_cycle"
    G.add_edge("s0", "a", flow=100)
    G.add_edge("a", "b", flow=50)
    G.add_edge("b", "c", flow=100)
    G.add_edge("c", "a", flow=100)
    G.add_edge("b", "t0", flow=100)
    return G


def node_weighted_cycle_graph():
    # Every node has flow 100; the only walk covering every node and edge goes twice through a and b.
    # With weight 100, only a and b are discordant; with a weight <= 55, the six chain nodes are discordant.
    G = nx.DiGraph()
    G.graph["id"] = "node_weighted_cycle"
    chain_in, chain_out = ["s0", "s1", "s2"], ["t0", "t1", "t2"]
    for v in chain_in + chain_out + ["a", "b"]:
        G.add_node(v, flow=100)
    nx.add_path(G, chain_in + ["a"])
    G.add_edge("a", "b")
    G.add_edge("b", "a")
    nx.add_path(G, ["b"] + chain_out)
    return G


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("graph, expected", [(two_cycle_graph, 50), (three_cycle_graph, 150)])
def test_least_abs_errors_cycles(graph, expected, weight_type, solver):
    model = fp.kLeastAbsErrorsCycles(G=graph(), flow_attr="flow", k=1, weight_type=weight_type, solver_options=solver_options(solver))
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_objective_value() == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("solver", SOLVERS)
def test_min_path_error_cycles(solver):
    model = fp.kMinPathErrorCycles(G=two_cycle_graph(), flow_attr="flow", k=1, weight_type=float, solver_options=solver_options(solver))
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_objective_value() == pytest.approx(12.5, abs=1e-4)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
def test_min_discordant_nodes_cycles(weight_type, solver):
    model = fp.kMinDiscordantNodesCycles(G=node_weighted_cycle_graph(), flow_attr="flow", k=1, weight_type=weight_type, solver_options=solver_options(solver))
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_objective_value() == 2

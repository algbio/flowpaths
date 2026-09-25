"""
Regression tests for the ranges of k (number of paths/walks/elements) tried by the models that iterate over k:
the optimum can be equal to the number of edges (MinFlowDecomp, MinFlowDecompCycles, MinPathCoverCycles),
or to len(numbers) + 1 (MinGenSet).
"""
import pytest
import networkx as nx
import flowpaths as fp


def single_edge():
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=3)
    return G


def two_disjoint_edges():
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=3)
    G.add_edge("c", "d", flow=4)
    return G


def star_with_three_sinks():
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    G.add_edge("a", "c", flow=2)
    G.add_edge("a", "d", flow=4)
    return G


graphs = [single_edge, two_disjoint_edges, star_with_three_sinks]


@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("optimize_with_greedy", [True, False])
@pytest.mark.parametrize("graph", graphs)
def test_mfd_optimum_equal_to_number_of_edges(graph, optimize_with_greedy, weight_type):
    G = graph()
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=weight_type, optimization_options={"optimize_with_greedy": optimize_with_greedy})
    assert model.solve()
    assert model.is_valid_solution()
    assert model.get_objective_value() == G.number_of_edges()
    assert sorted(model.get_solution()["weights"]) == sorted(G.edges[e]["flow"] for e in G.edges())


@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("graph", graphs)
def test_mfd_cycles_optimum_equal_to_number_of_edges(graph, weight_type):
    G = graph()
    model = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=weight_type)
    assert model.solve()
    assert model.is_valid_solution()
    assert model.get_objective_value() == G.number_of_edges()
    assert sorted(model.get_solution()["weights"]) == sorted(G.edges[e]["flow"] for e in G.edges())


@pytest.mark.parametrize("graph", graphs)
def test_min_path_cover_cycles_optimum_equal_to_number_of_edges(graph):
    G = graph()
    model = fp.MinPathCoverCycles(G, cover_type="edge")
    assert model.solve()
    assert model.get_objective_value() == G.number_of_edges()


def test_min_path_cover_cycles_node_cover_isolated_nodes():
    G = nx.DiGraph()
    G.add_node("a")
    G.add_node("b")
    model = fp.MinPathCoverCycles(G, cover_type="node")
    assert model.solve()
    assert model.get_objective_value() == 2


@pytest.mark.parametrize(
    "numbers, total, partition_constraints, expected_size",
    [
        ([3], 5, None, 2),               # {2, 3}
        ([1, 2, 4], 7, None, 3),         # {1, 2, 4}
        ([1, 2, 4], 8, None, 4),         # {1, 1, 2, 4}
        ([2], 5, [[1, 4]], 3),           # {1, 2, 2}: 2 = 2, and 1 = 1, 4 = 2 + 2
    ],
)
def test_min_gen_set_optimum_larger_than_number_of_numbers(numbers, total, partition_constraints, expected_size):
    model = fp.MinGenSet(numbers=numbers, total=total, weight_type=int, partition_constraints=partition_constraints)
    assert model.solve()
    solution = model.get_solution()
    assert len(solution) == expected_size
    assert sum(solution) == total


def test_min_gen_set_lowerbound_larger_than_numbers():
    # If the given lower bound is larger than needed, the generating set is padded with zeros
    model = fp.MinGenSet(numbers=[3], total=5, weight_type=int, lowerbound=4)
    assert model.solve()
    assert len(model.get_solution()) == 4
    assert sum(model.get_solution()) == 5

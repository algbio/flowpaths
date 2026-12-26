"""
get_width() is the minimum number of paths (walks) covering the edges of the graph. Without arguments, or with some
edges to ignore, it also counted the edges of the global source and sink, so an additional start (end) or a node
without edges could increase it; and stDAG.get_width() with all the edges ignored was the width of the whole graph. Checked against brute force.
"""
import random

import networkx as nx
import pytest

import flowpaths as fp
from test_width_lower_bounds import min_cover, random_graph

ONE_THREAD = {"threads": 1}


def test_additional_start_and_isolated_node():
    # a -> b -> c with the additional start b: one path covers the edges; (source, b) is not an edge of the graph
    G = nx.DiGraph([("a", "b"), ("b", "c")])
    for cls in (fp.stDAG, fp.stDiGraph):
        assert cls(G, additional_starts=["b"]).get_width() == 1
        assert cls(G, additional_ends=["b"]).get_width() == 1
        assert cls(G, additional_starts=["b"], additional_ends=["b"]).get_width() == 1
    G.add_node("isolated")
    for cls in (fp.stDAG, fp.stDiGraph):
        assert cls(G).get_width() == 1
        assert cls(G).get_width(edges_to_ignore=[("a", "b")]) == 1
        assert cls(G).get_width(edges_to_ignore=list(G.edges())) == 0
        assert cls(nx.DiGraph({"x": [], "y": []})).get_width() == 0


@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("seed", range(40))
def test_against_brute_force(seed, cyclic):
    rnd = random.Random(1000 * cyclic + seed)
    G = random_graph(rnd, cyclic)
    nodes = list(G.nodes())
    if rnd.random() < 0.3:
        G.add_node("isolated")
    starts = rnd.sample(nodes, rnd.randint(0, 2))
    ends = rnd.sample(nodes, rnd.randint(0, 2))
    graph = (fp.stDiGraph if cyclic else fp.stDAG)(G, additional_starts=starts, additional_ends=ends)
    traversals = 2 if cyclic else 1
    expected = min_cover(G, set(G.edges()), starts, ends, traversals)
    assert graph.get_width() == expected
    # (the stored value)
    assert graph.get_width() == expected and graph.get_width(edges_to_ignore=[]) == expected
    ignored = rnd.sample(list(G.edges()), rnd.randint(1, G.number_of_edges() - 1))
    expected_ignored = min_cover(G, set(G.edges()) - set(ignored), starts, ends, traversals)
    assert graph.get_width(edges_to_ignore=ignored) == expected_ignored <= expected
    # the edges of the global source and sink can be given explicitly (and twice)
    assert graph.get_width(edges_to_ignore=ignored + list(graph.source_sink_edges) + ignored) == expected_ignored
    assert graph.get_width() == expected


@pytest.mark.parametrize("model_class", [fp.kPathCover, fp.kPathCoverCycles])
def test_statistics(model_class):
    G = nx.DiGraph([("a", "b"), ("b", "c")])
    G.add_node("isolated")
    # (without the minimum flow, which answers without an (M)ILP and its statistics)
    options = {"optimize_with_min_flow_cover": False} if model_class is fp.kPathCover else {}
    model = model_class(G, k=2, additional_starts=["b"], optimization_options=options, solver_options=ONE_THREAD)
    assert model.solve()
    assert model.solve_statistics["graph_width"] == 1


def test_default_additional_edges_lambda():
    # max(1, 0.1 * (90% quantile of the flow values) / width): with node weights, a node without edges is an element to
    # cover, and counts, also if the width is the one stored when reading the graph
    G = nx.DiGraph([("a", "b"), ("b", "c")])
    G.add_node("isolated")
    nx.set_node_attributes(G, 100, "flow")
    nx.set_edge_attributes(G, 100, "flow")
    assert fp.utils.auto_additional_edges_lambda(G, "flow", flow_attr_origin="node") == pytest.approx(5)
    assert fp.utils.auto_additional_edges_lambda(G, "flow", flow_attr_origin="edge") == pytest.approx(10)
    G.graph["w"] = fp.stDiGraph(G).get_width()
    assert fp.utils.auto_additional_edges_lambda(G, "flow", flow_attr_origin="node") == pytest.approx(5)


@pytest.mark.parametrize("model_class", [fp.MinPathCover, fp.MinPathCoverCycles])
def test_path_cover_of_ignored_edges(model_class):
    # Nothing to cover: the smallest solution has 1 path (MinPathCover returned 2, the width of the whole graph)
    G = nx.DiGraph([("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")])
    model = model_class(G, elements_to_ignore=list(G.edges()), solver_options=ONE_THREAD)
    assert model.solve()
    assert model.get_objective_value() == 1


@pytest.mark.parametrize("model_class", [
    fp.kLeastAbsErrors, fp.kLeastSquares, fp.kMinPathError, fp.kLeastAbsErrorsCycles, fp.kLeastSquaresCycles, fp.kMinPathErrorCycles])
@pytest.mark.parametrize("seed", range(6))
def test_default_k_is_feasible(seed, model_class):
    # k=None with additional starts / ends, a node without edges, zero-flow and ignored edges
    # (a solution of kMinPathError(Cycles) with a path of one node is rejected by is_valid_solution())
    rnd = random.Random(seed)
    G = random_graph(rnd, "Cycles" in model_class.__name__)
    for (u, v) in G.edges():
        G.edges[u, v]["flow"] = rnd.randint(0, 3)
    nodes = list(G.nodes())
    if "MinPathError" not in model_class.__name__:
        G.add_node("isolated")
    ignored = rnd.sample(list(G.edges()), rnd.randint(0, G.number_of_edges()))
    model = model_class(G, "flow", k=None, weight_type=int, elements_to_ignore=ignored, additional_starts=[rnd.choice(nodes)],
                        additional_ends=[rnd.choice(nodes)], solver_options=ONE_THREAD)
    assert model.k >= 1
    assert model.solve() and model.is_valid_solution()

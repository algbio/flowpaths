"""
Regression tests for the lower bounds on the number of paths/walks:

- zero-flow edges (and zero-flow sources/sinks) never need to be covered by a positive-weight path,
  so they must not be counted by the width lower bounds, nor by `k=None`;
- the ceil(log2(...)) and the min generating set lower bounds of MinFlowDecomp must not use ignored edges;
- minimum flow decompositions never contain zero-weight paths/walks.
"""
import logging
import pytest
import networkx as nx
import flowpaths as fp

solver_options = {"external_solver": "highs"}


def assert_mfd(model, expected_size):
    assert model.solve(), "Model should be solved"
    assert model.is_valid_solution()
    solution = model.get_solution()
    sequences = solution["paths"] if "paths" in solution else solution["walks"]
    assert all(weight > 0 for weight in solution["weights"]), f"zero-weight path in {solution}"
    assert len(sequences) == expected_size
    assert model.get_lowerbound_k() <= expected_size


def dag_with_internal_zero_flow_edges():
    # s -> a -> b -> t carries 5; the detour a -> c -> b has flow 0
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=5)
    G.add_edge("a", "b", flow=5)
    G.add_edge("b", "t", flow=5)
    G.add_edge("a", "c", flow=0)
    G.add_edge("c", "b", flow=0)
    return G


def dag_with_zero_flow_source_and_sink():
    # s -> a -> t carries 5; the source x and the sink y are attached with zero-flow edges
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=5)
    G.add_edge("a", "t", flow=5)
    G.add_edge("x", "a", flow=0)
    G.add_edge("a", "y", flow=0)
    return G


def two_bubbles_dag(scale=1):
    # Optimum: 3 paths of weights 1, 2, 4 (s-x1-m-x2-t, s-x1-m-y2-t, s-y1-m-y2-t), but the width is 2.
    # The 4 distinct flow values 3, 4, 1, 6 need ceil(log2(4 + 1)) = 3 paths.
    G = nx.DiGraph()
    for u, v, f in [("s", "x1", 3), ("x1", "m", 3), ("s", "y1", 4), ("y1", "m", 4),
                    ("m", "x2", 1), ("x2", "t", 1), ("m", "y2", 6), ("y2", "t", 6)]:
        G.add_edge(u, v, flow=f * scale)
    return G


@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("optimize_with_greedy", [True, False])
@pytest.mark.parametrize("graph", [dag_with_internal_zero_flow_edges, dag_with_zero_flow_source_and_sink])
def test_mfd_zero_flow_edges(graph, optimize_with_greedy, weight_type):
    model = fp.MinFlowDecomp(
        graph(),
        flow_attr="flow",
        weight_type=weight_type,
        optimization_options={"optimize_with_greedy": optimize_with_greedy},
        solver_options=solver_options,
    )
    assert model.get_lowerbound_k() == 1
    assert_mfd(model, 1)


@pytest.mark.parametrize("use_min_gen_set_lowerbound", [False, True])
def test_mfd_ignored_edges_with_distinct_weights(use_min_gen_set_lowerbound):
    # The flow values 7 and 9 of the ignored edges must not be counted by the lower bounds
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=4)
    G.add_edge("a", "t", flow=4)
    G.add_edge("s", "x", flow=7)
    G.add_edge("x", "t", flow=9)
    model = fp.MinFlowDecomp(
        G,
        flow_attr="flow",
        weight_type=int,
        elements_to_ignore=[("s", "x"), ("x", "t")],
        optimization_options={"use_min_gen_set_lowerbound": use_min_gen_set_lowerbound},
        solver_options=solver_options,
    )
    assert model.get_lowerbound_k() == 1
    assert_mfd(model, 1)
    assert model.get_solution()["weights"] == [4]


@pytest.mark.parametrize("weight_type, scale", [(int, 1), (float, 1), (float, 0.25)])
def test_mfd_distinct_weights_lowerbound(weight_type, scale):
    # ceil(log2(D + 1)) with D distinct flow values; float flows must not be truncated to integers
    model = fp.MinFlowDecomp(two_bubbles_dag(scale), flow_attr="flow", weight_type=weight_type, solver_options=solver_options)
    assert model.get_lowerbound_k() == 3
    assert_mfd(model, 3)


def test_mfd_min_gen_set_lowerbound_valid():
    model = fp.MinFlowDecomp(
        two_bubbles_dag(),
        flow_attr="flow",
        weight_type=int,
        optimization_options={"use_min_gen_set_lowerbound": True},
        solver_options=solver_options,
    )
    assert_mfd(model, 3)


def single_path_with_unit_flow():
    G = nx.DiGraph()
    for u, v in [("s", "a"), ("a", "b"), ("b", "c"), ("c", "t")]:
        G.add_edge(u, v, flow=1)
    return G


@pytest.mark.parametrize("optimize_with_greedy", [True, False])
def test_mfd_removes_zero_weight_paths(caplog, optimize_with_greedy):
    # An (invalid) user-given lower bound forces 3 paths, two of which have weight 0; these must be removed
    model = fp.MinFlowDecomp(
        single_path_with_unit_flow(),
        flow_attr="flow",
        weight_type=int,
        optimization_options={"lowerbound_k": 3, "optimize_with_greedy": optimize_with_greedy, "optimize_with_catfish": False},
        solver_options=solver_options,
    )
    with caplog.at_level(logging.WARNING, logger=fp.utils.logger.name):
        assert model.solve()
    assert model.get_solution() == {"paths": [["s", "a", "b", "c", "t"]], "weights": [1]}
    assert model.get_objective_value() == 1
    assert model.is_valid_solution()
    assert "zero-weight paths" in caplog.text


def test_mfd_node_weighted_zero_flow_node():
    # Node x has zero flow, so it need not be covered
    G = nx.DiGraph()
    G.add_node("s", flow=5)
    G.add_node("a", flow=5)
    G.add_node("t", flow=5)
    G.add_node("x", flow=0)
    G.add_edges_from([("s", "a"), ("a", "t"), ("x", "a")])
    model = fp.MinFlowDecomp(G, flow_attr="flow", flow_attr_origin="node", weight_type=int, solver_options=solver_options)
    assert_mfd(model, 1)
    assert model.get_solution()["paths"] == [["s", "a", "t"]]


def test_kflowdecomp_lowerbound_zero_flow_edges():
    for G in [dag_with_internal_zero_flow_edges(), dag_with_zero_flow_source_and_sink()]:
        model = fp.kFlowDecomp(G, flow_attr="flow", k=1, weight_type=int, solver_options=solver_options)
        assert model.get_lowerbound_k() == 1
        npo = fp.NumPathsOptimization(
            model_type=fp.kFlowDecomp,
            stop_on_first_feasible=True,
            G=G,
            flow_attr="flow",
            weight_type=int,
            solver_options=solver_options,
        )
        assert npo.solve()
        assert npo.model.k == 1


@pytest.mark.parametrize("model_type", [fp.kMinPathError, fp.kLeastAbsErrors])
def test_error_models_k_none_zero_flow_edges(model_type):
    for G in [dag_with_internal_zero_flow_edges(), dag_with_zero_flow_source_and_sink()]:
        model = model_type(G, flow_attr="flow", k=None, weight_type=int, solver_options=solver_options)
        assert model.k == 1
        assert model.get_lowerbound_k() == 1
        assert model.solve()
        assert model.get_objective_value() == pytest.approx(0)
        assert model.get_solution()["weights"] == [5]


def test_klae_k_none_cover_every_edge_covers_zero_flow_edges():
    # When every edge must be covered, k=None must count also the zero-flow edges
    model = fp.kLeastAbsErrors(
        dag_with_internal_zero_flow_edges(), flow_attr="flow", k=None, weight_type=int, cover_every_edge=True, solver_options=solver_options
    )
    assert model.k == 2
    assert model.solve()


def cyclic_graph_with_zero_flow_edges():
    # The walk s -> a -> b -> c -> a -> b -> t has weight 5; the SCC edge (b, d) -> (d, a),
    # the source x and the path s -> y -> t have zero flow
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=5)
    G.add_edge("a", "b", flow=10)
    G.add_edge("b", "c", flow=5)
    G.add_edge("c", "a", flow=5)
    G.add_edge("b", "d", flow=0)
    G.add_edge("d", "a", flow=0)
    G.add_edge("b", "t", flow=5)
    G.add_edge("x", "a", flow=0)
    G.add_edge("s", "y", flow=0)
    G.add_edge("y", "t", flow=0)
    return G


@pytest.mark.parametrize("use_min_gen_set_lowerbound", [False, True])
def test_mfd_cycles_zero_flow_edges(use_min_gen_set_lowerbound):
    model = fp.MinFlowDecompCycles(
        cyclic_graph_with_zero_flow_edges(),
        flow_attr="flow",
        weight_type=int,
        optimization_options={"use_min_gen_set_lowerbound": use_min_gen_set_lowerbound},
        solver_options=solver_options,
    )
    assert model.get_lowerbound_k() == 1
    assert_mfd(model, 1)
    assert model.get_solution()["weights"] == [5]


def test_kflowdecompcycles_lowerbound_zero_flow_edges():
    model = fp.kFlowDecompCycles(cyclic_graph_with_zero_flow_edges(), flow_attr="flow", k=1, weight_type=int, solver_options=solver_options)
    assert model.get_lowerbound_k() == 1
    assert model.solve()


@pytest.mark.parametrize("model_type", [fp.kMinPathErrorCycles, fp.kLeastAbsErrorsCycles])
def test_error_models_cycles_k_none_zero_flow_edges(model_type):
    model = model_type(cyclic_graph_with_zero_flow_edges(), flow_attr="flow", k=None, weight_type=int, solver_options=solver_options)
    assert model.k == 1
    assert model.get_lowerbound_k() == 1
    assert model.solve()
    assert model.get_objective_value() == pytest.approx(0)


def test_mfd_cycles_removes_zero_weight_walks(caplog):
    model = fp.MinFlowDecompCycles(
        single_path_with_unit_flow(), flow_attr="flow", weight_type=int, optimization_options={"lowerbound_k": 3}, solver_options=solver_options
    )
    with caplog.at_level(logging.WARNING, logger=fp.utils.logger.name):
        assert model.solve()
    assert model.get_solution() == {"walks": [["s", "a", "b", "c", "t"]], "weights": [1]}
    assert model.get_objective_value() == 1
    assert model.is_valid_solution()
    assert "zero-weight walks" in caplog.text


def test_mfd_cycles_node_weighted_min_gen_set_lowerbound():
    # A single walk s a b a b c d c d c t of weight 1, with node flows = number of visits.
    # The min generating set must sum up to the flow out of the source (1), not to the sum of all node flows.
    G = nx.DiGraph()
    for v, f in dict(s=1, a=2, b=2, c=3, d=2, t=1).items():
        G.add_node(v, flow=f)
    G.add_edges_from([("s", "a"), ("a", "b"), ("b", "a"), ("b", "c"), ("c", "d"), ("d", "c"), ("c", "t")])
    model = fp.MinFlowDecompCycles(
        G,
        flow_attr="flow",
        flow_attr_origin="node",
        weight_type=int,
        optimization_options={"use_min_gen_set_lowerbound": True},
        solver_options=solver_options,
    )
    assert model.get_lowerbound_k() == 1
    assert_mfd(model, 1)


# Graphs 649 and 4089 of Mouse.PacBio_reads.flow_corrected.grp.gz (ESA 2025 IsoQuant dataset), which have
# zero-flow edges and zero-flow sources/sinks. Optimum sizes computed with the plain kFlowDecomp ILP (k = 1, 2, ...).
isoquant_graphs = fp.graphutils.read_graphs("./tests/acyclic_graphs/isoquant_zero_flow_edges.graph")
isoquant_optimum = {"Graph 649": 1, "Graph 4089": 4}


@pytest.mark.parametrize("optimize_with_greedy", [True, False])
@pytest.mark.parametrize("graph", isoquant_graphs, ids=[g.graph["id"] for g in isoquant_graphs])
def test_mfd_isoquant_zero_flow_graphs(graph, optimize_with_greedy):
    model = fp.MinFlowDecomp(
        graph,
        flow_attr="flow",
        weight_type=int,
        optimization_options={"optimize_with_greedy": optimize_with_greedy},
        solver_options=solver_options,
    )
    assert_mfd(model, isoquant_optimum[graph.graph["id"]])


@pytest.fixture(autouse=True)
def _without_affine_decomposition(monkeypatch):
    # These tests inspect the loop over k of MinFlowDecomp, which the route-exchange decomposition (default on for
    # small integer instances, solved before the loop) would bypass; it is tested in test_affine_decomposition.py
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_affine_decomposition", False)

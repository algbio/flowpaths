import networkx as nx
import pytest

import flowpaths as fp


def half_flow_cycle():
    # The only decomposition into one walk has weight 0.5 and traverses (a, b) twice: s, a, b, a, b, t.
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=0.5)
    G.add_edge("a", "b", flow=1.0)
    G.add_edge("b", "a", flow=0.5)
    G.add_edge("b", "t", flow=0.5)
    return G


def assert_explains_flows(G, walks, weights, edges_to_ignore=()):
    explained = {}
    for walk, weight in zip(walks, weights):
        for e in zip(walk[:-1], walk[1:]):
            explained[e] = explained.get(e, 0) + weight
    for u, v, data in G.edges(data=True):
        if (u, v) not in edges_to_ignore:
            assert abs(explained.get((u, v), 0) - data["flow"]) < 1e-6


def test_k_flow_decomp_cycles_float_weight_below_one():
    # This used to be infeasible: the multiplicity of an edge in a walk was bounded by its flow value (0.5).
    G = half_flow_cycle()
    model = fp.kFlowDecompCycles(G, flow_attr="flow", k=1, weight_type=float)
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    solution = model.get_solution()
    assert solution["walks"] == [["s", "a", "b", "a", "b", "t"]]
    assert abs(solution["weights"][0] - 0.5) < 1e-6


def test_min_flow_decomp_cycles_float_weight_below_one():
    G = half_flow_cycle()
    model = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=float)
    model.solve()
    assert model.is_solved()
    solution = model.get_solution()
    assert len(solution["walks"]) == 1
    assert_explains_flows(G, solution["walks"], solution["weights"])


def test_k_flow_decomp_cycles_float_weights_scaled_graph():
    # Scaling all flows by 1/1000 must not change the number of walks needed.
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 3), ("a", "b", 7), ("b", "a", 4), ("b", "t", 3), ("s", "c", 2), ("c", "t", 2)]:
        G.add_edge(u, v, flow=f / 1000)
    model = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=float)
    model.solve()
    assert model.is_solved()
    solution = model.get_solution()
    assert_explains_flows(G, solution["walks"], solution["weights"])
    G_int = nx.DiGraph()
    for u, v, data in G.edges(data=True):
        G_int.add_edge(u, v, flow=round(data["flow"] * 1000))
    model_int = fp.MinFlowDecompCycles(G_int, flow_attr="flow", weight_type=float)
    model_int.solve()
    assert model_int.is_solved()
    assert len(solution["walks"]) == len(model_int.get_solution()["walks"])


@pytest.mark.parametrize("weight_type", [int, float])
def test_k_flow_decomp_cycles_ignored_edge_does_not_bound_multiplicity(weight_type):
    # (b, a) is ignored and its flow value 0 is unreliable: the walk s, a, b, a, b, t must still be allowed.
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=1)
    G.add_edge("a", "b", flow=2)
    G.add_edge("b", "a", flow=0)
    G.add_edge("b", "t", flow=1)
    model = fp.kFlowDecompCycles(G, flow_attr="flow", k=1, weight_type=weight_type, elements_to_ignore=[("b", "a")])
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_solution()["walks"] == [["s", "a", "b", "a", "b", "t"]]


@pytest.mark.parametrize(
    "model_class",
    [fp.kLeastAbsErrorsCycles, fp.kMinPathErrorCycles],
)
def test_error_models_cycles_float_weight_below_one(model_class):
    G = half_flow_cycle()
    model = model_class(G, flow_attr="flow", k=1, weight_type=float)
    model.solve()
    assert model.is_solved()
    assert model.get_objective_value() < 1e-6
    solution = model.get_solution()
    assert solution["walks"] == [["s", "a", "b", "a", "b", "t"]]


def test_multiplicity_bounds_by_weight_type():
    G = half_flow_cycle()
    bounds = {(u, v): data["flow"] for u, v, data in G.edges(data=True)}
    # smallest positive flow 0.5: float weights may traverse (a, b) twice
    min_weight = fp.kFlowDecompCycles.get_walk_multiplicity_min_weight(G, "flow", set(), {}, {})
    assert min_weight == 0.5
    assert fp.kFlowDecompCycles.get_walk_multiplicity_bounds(bounds, int, min_weight) == {e: max(1, b) for e, b in bounds.items()}
    assert fp.kFlowDecompCycles.get_walk_multiplicity_bounds(bounds, float, min_weight)[("a", "b")] == 2
    assert fp.kFlowDecompCycles.get_walk_multiplicity_bounds({("a", "b"): 0}, int, 1) == {("a", "b"): 1}
    # integer-valued flows keep their bounds also with float weights
    for u, v in G.edges():
        G[u][v]["flow"] *= 2
    min_weight = fp.kFlowDecompCycles.get_walk_multiplicity_min_weight(G, "flow", set(), {}, {})
    assert min_weight == 1
    bounds = {(u, v): data["flow"] for u, v, data in G.edges(data=True)}
    assert fp.kFlowDecompCycles.get_walk_multiplicity_bounds(bounds, float, min_weight) == bounds
    # the option overrides the default
    assert fp.kFlowDecompCycles.get_walk_multiplicity_min_weight(G, "flow", set(), {"walk_multiplicity_min_weight": 0.1}, {}) == 0.1
    assert fp.kFlowDecompCycles.get_walk_multiplicity_bounds({("a", "b"): 0.3}, float, 0.1) == {("a", "b"): 3}


def test_walk_multiplicity_min_weight_option():
    # The only decomposition into one walk has weight 0.5 and traverses (a, b) twice. Assuming walks of
    # weight at least 1 (the option), no walk may traverse (a, b), of flow 1, twice.
    G = half_flow_cycle()
    model = fp.kFlowDecompCycles(
        G, flow_attr="flow", k=1, weight_type=float, optimization_options={"walk_multiplicity_min_weight": 1}
    )
    model.solve()
    assert not model.is_solved()
    model = fp.kFlowDecompCycles(
        G, flow_attr="flow", k=1, weight_type=float, optimization_options={"walk_multiplicity_min_weight": 0.25}
    )
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    with pytest.raises(ValueError):
        fp.kFlowDecompCycles(G, flow_attr="flow", k=1, optimization_options={"walk_multiplicity_min_weight": 0})


def all_zero_cycle():
    G = nx.DiGraph()
    for u, v in [("s", "a"), ("a", "b"), ("b", "a"), ("b", "t")]:
        G.add_edge(u, v, flow=0)
    return G


@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("model_class", [fp.kFlowDecompCycles, fp.kLeastAbsErrorsCycles, fp.kMinPathErrorCycles])
def test_cyclic_models_all_zero_flows(model_class, weight_type):
    # With multiplicity bounds 0 on the cycle, no walk (not even of weight 0) could go from s to t.
    model = model_class(all_zero_cycle(), flow_attr="flow", k=1, weight_type=weight_type)
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_solution()["weights"] == [0]


def test_min_flow_decomp_cycles_all_zero_flows():
    model = fp.MinFlowDecompCycles(all_zero_cycle(), flow_attr="flow")
    model.solve()
    assert model.is_solved()
    assert all(w == 0 for w in model.get_solution()["weights"])

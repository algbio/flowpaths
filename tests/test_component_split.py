"""
Tests for solving the models on the weakly connected components of their graph separately
(optimization options `optimize_with_component_split` and `optimize_with_component_dp`).

The split must not change the optimal objective value, and must return the same solution format.
"""

import random
import pytest
import networkx as nx
import flowpaths as fp
from flowpaths.utils import solverwrapper as sw
from flowpaths.utils import componentsplit
import os

# fixtures next to this file (independent of the working directory)
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))


SPLIT_ON = {"optimize_with_component_split": True}
SPLIT_OFF = {"optimize_with_component_split": False}


def random_flow_dag(rng, prefix, num_internal_nodes=7, num_paths=4, max_weight=9, num_sources=2, num_sinks=2):
    """A DAG with the flow of `num_paths` random weighted paths from some source to some sink (flow conserved at
    the internal nodes). Returns the graph and the paths (as lists of nodes)."""
    G = nx.DiGraph()
    paths = []
    for _ in range(num_paths):
        length = rng.randint(1, num_internal_nodes)
        internal = sorted(rng.sample(range(num_internal_nodes), length))
        path = [f"{prefix}s{rng.randrange(num_sources)}"] + [f"{prefix}{v}" for v in internal] + [f"{prefix}t{rng.randrange(num_sinks)}"]
        weight = rng.randint(1, max_weight)
        for u, v in zip(path[:-1], path[1:]):
            if G.has_edge(u, v):
                G[u][v]["flow"] += weight
            else:
                G.add_edge(u, v, flow=weight)
        paths.append(path)
    return G, paths


def random_multi_component_dag(seed, num_components=3, **kwargs):
    rng = random.Random(seed)
    G = nx.DiGraph()
    all_paths = []
    for c in range(num_components):
        H, paths = random_flow_dag(rng, prefix=f"c{c}_", **kwargs)
        G = nx.union(G, H)
        all_paths += paths
    G.graph["id"] = f"random_dag_{seed}"
    return G, all_paths


def subpath_constraints_from_paths(rng, paths, num_constraints):
    """Contiguous subpaths (as lists of edges) of the given paths, so that the constraints are satisfiable."""
    constraints = []
    for path in rng.sample(paths, min(num_constraints, len(paths))):
        if len(path) < 3:
            continue
        start = rng.randrange(len(path) - 2)
        end = rng.randrange(start + 2, len(path) + 1)
        nodes = path[start:end]
        constraints.append(list(zip(nodes[:-1], nodes[1:])))
    return constraints


def check_same_format(solution_a, solution_b):
    assert list(solution_a.keys()) == list(solution_b.keys())
    for key in solution_a:
        assert type(solution_a[key]) == type(solution_b[key])
        if isinstance(solution_a[key], list):
            assert len(solution_a[key]) == len(solution_b[key])
            # (int and float weights are equivalent: e.g. the greedy algorithm returns the flow values as weights)
            assert all(type(x) == type(y) or (isinstance(x, (int, float)) and isinstance(y, (int, float)))
                       for x, y in zip(solution_a[key], solution_b[key]))


def solve_mfd(G, options, **kwargs):
    model = fp.MinFlowDecomp(G, flow_attr="flow", optimization_options=options, solver_options={"threads": 1}, **kwargs)
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    solution = model.get_solution()
    assert all(w > 0 for w in solution["weights"])
    return model, solution


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("greedy", [True, False])
def test_mfd_split_same_optimum(seed, weight_type, greedy):
    G, _ = random_multi_component_dag(seed)
    options = {"optimize_with_greedy": greedy}
    model_off, solution_off = solve_mfd(G, {**options, **SPLIT_OFF}, weight_type=weight_type)
    model_on, solution_on = solve_mfd(G, {**options, **SPLIT_ON}, weight_type=weight_type)
    assert len(solution_on["paths"]) == len(solution_off["paths"])
    check_same_format(solution_on, solution_off)
    assert all(type(w) == weight_type for w in solution_on["weights"])
    assert model_on.solve_statistics["component_split_components"] == nx.number_weakly_connected_components(G)
    assert isinstance(model_on.solve_statistics["optimizations_applied"], set)
    # The paths are paths of G
    for path in solution_on["paths"]:
        assert all(G.has_edge(u, v) for u, v in zip(path[:-1], path[1:]))


def test_mfd_split_is_default():
    assert fp.MinFlowDecomp.optimize_with_component_split is True
    assert fp.MinFlowDecompCycles.optimize_with_component_split is True
    G, _ = random_multi_component_dag(0)
    model, _ = solve_mfd(G, {})
    assert model.solve_statistics["component_split_components"] == 3


@pytest.mark.parametrize("seed", range(6))
def test_mfd_split_subpath_constraints_over_components(seed):
    rng = random.Random(100 + seed)
    G, paths = random_multi_component_dag(seed, num_components=3, num_paths=5)
    constraints = subpath_constraints_from_paths(rng, paths, num_constraints=6)
    for coverage in [1.0, 0.5]:
        kwargs = dict(weight_type=int, subpath_constraints=constraints, subpath_constraints_coverage=coverage)
        _, solution_off = solve_mfd(G, {**SPLIT_OFF, "optimize_with_greedy": False}, **kwargs)
        model_on, solution_on = solve_mfd(G, {**SPLIT_ON, "optimize_with_greedy": False}, **kwargs)
        assert len(solution_on["paths"]) == len(solution_off["paths"])
        check_same_format(solution_on, solution_off)
        assert "component_split_components" in model_on.solve_statistics


def test_mfd_split_subpath_constraint_spanning_components_is_not_split():
    G, paths = random_multi_component_dag(3, num_components=2, num_paths=3)
    edge_a = next(iter(e for e in G.edges() if e[0].startswith("c0_")))
    edge_b = next(iter(e for e in G.edges() if e[0].startswith("c1_")))
    # With coverage 0.5, a path covering one of the two edges covers the constraint
    kwargs = dict(weight_type=int, subpath_constraints=[[edge_a, edge_b]], subpath_constraints_coverage=0.5)
    model_on, solution_on = solve_mfd(G, SPLIT_ON, **kwargs)
    _, solution_off = solve_mfd(G, SPLIT_OFF, **kwargs)
    assert "component_split_components" not in model_on.solve_statistics
    assert len(solution_on["paths"]) == len(solution_off["paths"])


@pytest.mark.parametrize("seed", range(6))
def test_mfd_split_ignored_edges(seed):
    rng = random.Random(200 + seed)
    G, _ = random_multi_component_dag(seed, num_components=3, num_paths=5)
    ignored = rng.sample(list(G.edges()), 4)
    # Some ignored edges have no flow value at all
    del G.edges[ignored[0]]["flow"]
    kwargs = dict(weight_type=int, elements_to_ignore=ignored)
    _, solution_off = solve_mfd(G, SPLIT_OFF, **kwargs)
    model_on, solution_on = solve_mfd(G, SPLIT_ON, **kwargs)
    assert len(solution_on["paths"]) == len(solution_off["paths"])
    check_same_format(solution_on, solution_off)
    assert "component_split_components" in model_on.solve_statistics


def test_mfd_split_drops_components_without_flow():
    G, _ = random_multi_component_dag(5, num_components=2)
    # A component with zero flow, and one whose edges are all ignored
    G.add_edge("z1", "z2", flow=0)
    G.add_edge("z2", "z3", flow=0)
    G.add_edge("i1", "i2", flow=5)
    kwargs = dict(weight_type=int, elements_to_ignore=[("i1", "i2")])
    _, solution_off = solve_mfd(G, SPLIT_OFF, **kwargs)
    model_on, solution_on = solve_mfd(G, SPLIT_ON, **kwargs)
    assert len(solution_on["paths"]) == len(solution_off["paths"])
    assert model_on.solve_statistics["component_split_components"] == 4
    assert model_on.solve_statistics["component_split_components_solved"] == 2


def random_node_weighted_dag(seed, num_components=3, num_paths=2, num_internal_nodes=4):
    rng = random.Random(seed)
    G = nx.DiGraph()
    paths = []
    for c in range(num_components):
        for _ in range(num_paths):
            internal = sorted(rng.sample(range(num_internal_nodes), rng.randint(1, num_internal_nodes)))
            path = [f"c{c}_s{rng.randrange(2)}"] + [f"c{c}_{v}" for v in internal] + [f"c{c}_t{rng.randrange(2)}"]
            weight = rng.randint(1, 9)
            for v in path:
                G.add_node(v)
                G.nodes[v]["flow"] = G.nodes[v].get("flow", 0) + weight
            G.add_edges_from(zip(path[:-1], path[1:]))
            paths.append(path)
    G.graph["id"] = f"random_node_dag_{seed}"
    return G, paths


@pytest.mark.parametrize("seed", range(5))
def test_mfd_split_node_weights(seed):
    rng = random.Random(300 + seed)
    G, paths = random_node_weighted_dag(seed)
    constraints = [p[1:3] for p in rng.sample(paths, 2) if len(p) >= 4]
    kwargs = dict(weight_type=int, flow_attr_origin="node", subpath_constraints=constraints,
                  elements_to_ignore=[rng.choice(list(G.nodes()))])
    _, solution_off = solve_mfd(G, SPLIT_OFF, **kwargs)
    model_on, solution_on = solve_mfd(G, SPLIT_ON, **kwargs)
    assert len(solution_on["paths"]) == len(solution_off["paths"])
    check_same_format(solution_on, solution_off)
    assert "_paths_internal" in solution_on
    assert model_on.solve_statistics["component_split_components"] == 3
    for path in solution_on["paths"]:
        assert all(G.has_edge(u, v) for u, v in zip(path[:-1], path[1:]))


@pytest.mark.parametrize("seed", range(4))
def test_mfd_split_node_weights_additional_starts_ends(seed):
    # With additional start/end nodes, NodeExpandedDiGraph adds a global source and sink connecting all components;
    # these must not prevent the split.
    G, paths = random_node_weighted_dag(seed, num_components=3)
    # Paths starting or ending inside the graph
    extra_paths = []
    for c in range(3):
        nodes = sorted(v for v in G.nodes() if v.startswith(f"c{c}_") and "s" not in v[len(f"c{c}_"):] and "t" not in v[len(f"c{c}_"):])
        if len(nodes) >= 2:
            extra_paths.append(nodes[:2])
    for path in extra_paths:
        for v in path:
            G.nodes[v]["flow"] += 3
        G.add_edges_from(zip(path[:-1], path[1:]))
    starts = [p[0] for p in extra_paths]
    ends = [p[-1] for p in extra_paths]
    kwargs = dict(weight_type=int, flow_attr_origin="node", additional_starts=starts, additional_ends=ends)
    _, solution_off = solve_mfd(G, SPLIT_OFF, **kwargs)
    model_on, solution_on = solve_mfd(G, SPLIT_ON, **kwargs)
    assert len(solution_on["paths"]) == len(solution_off["paths"])
    check_same_format(solution_on, solution_off)
    assert model_on.solve_statistics["component_split_components"] == 3


@pytest.mark.parametrize("options", [
    {"use_min_gen_set_lowerbound": True},
    {"use_subgraph_scanning_lowerbound": True},
    {"optimize_with_given_weights": True},
    {"optimize_with_given_weights": True, "use_min_gen_set_lowerbound": True},
    {"optimize_with_safe_paths": True, "optimize_with_safe_sequences": False},
    {"optimize_with_symmetry_breaking_lexicographic_paths": True},
    {"lowerbound_k": 2},
])
def test_mfd_split_with_other_options(options):
    G, _ = random_multi_component_dag(7, num_components=3, num_paths=5)
    _, solution_off = solve_mfd(G, {**options, **SPLIT_OFF, "optimize_with_greedy": False}, weight_type=int)
    _, solution_on = solve_mfd(G, {**options, **SPLIT_ON, "optimize_with_greedy": False}, weight_type=int)
    assert len(solution_on["paths"]) == len(solution_off["paths"])


def test_mfd_split_time_limit_never_non_positive(monkeypatch):
    time_limits = []
    original_init = sw.SolverWrapper.__init__

    def recording_init(self, **kwargs):
        time_limits.append(kwargs.get("time_limit", float("inf")))
        original_init(self, **kwargs)

    monkeypatch.setattr(sw.SolverWrapper, "__init__", recording_init)
    G, _ = random_multi_component_dag(1, num_components=4, num_paths=6)
    for time_limit in [1e-9, 0.05, 30]:
        model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int,
                                 optimization_options={**SPLIT_ON, "optimize_with_greedy": False},
                                 solver_options={"threads": 1, "time_limit": time_limit})
        model.solve()
        if model.is_solved():
            assert model.is_valid_solution()
        else:
            assert time_limit < 30
    assert len(time_limits) > 0
    assert all(t > 0 for t in time_limits)


def cyclic_component(prefix, w1, w2, w3):
    """A graph with cycles, with the flow of three walks: s-a-b-c-t, s-a-b-c-a-b-c-t, and s-a-d-t."""
    G = nx.DiGraph()
    flows = {
        ("s", "a"): w1 + w2 + w3, ("a", "b"): w1 + 2 * w2, ("b", "c"): w1 + 2 * w2,
        ("c", "a"): w2, ("c", "t"): w1 + w2, ("a", "d"): w3, ("d", "t"): w3,
    }
    for (u, v), f in flows.items():
        G.add_edge(prefix + u, prefix + v, flow=f)
    return G


def load_cyclic_union():
    graphs = []
    for name in ["gt5.kmer27.(655000.660000).V18.E27.mincyc4.graph", "gt3.kmer15.(130000.132000).V23.E32.cyc100.graph"]:
        graphs.append(fp.graphutils.read_graphs(f"{TESTS_DIR}/cyclic_graphs/{name}")[0])
    U = nx.DiGraph()
    for i, H in enumerate(graphs):
        U = nx.union(U, nx.relabel_nodes(H, {v: f"g{i}_{v}" for v in H.nodes()}))
    U.graph["id"] = "cyclic_union"
    return U


@pytest.mark.parametrize("graph_builder", [
    lambda: nx.union(nx.union(cyclic_component("x", 2, 3, 4), cyclic_component("y", 5, 1, 7)), cyclic_component("z", 1, 1, 2)),
    load_cyclic_union,
], ids=["toy", "real"])
@pytest.mark.parametrize("weight_type", [int, float])
def test_mfd_cycles_split_same_optimum(graph_builder, weight_type):
    G = graph_builder()
    results = {}
    for split in [False, True]:
        model = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=weight_type,
                                       optimization_options={"optimize_with_component_split": split},
                                       solver_options={"threads": 1})
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        results[split] = model.get_solution()
        assert all(w > 0 for w in results[split]["weights"])
        if split:
            assert model.solve_statistics["component_split_components"] == nx.number_weakly_connected_components(G)
            assert isinstance(model.solve_statistics["optimizations_applied"], set)
    assert len(results[True]["walks"]) == len(results[False]["walks"])
    check_same_format(results[True], results[False])


def test_mfd_cycles_split_subset_constraints_and_ignored_edges():
    G = nx.union(nx.union(cyclic_component("x", 2, 3, 4), cyclic_component("y", 5, 1, 7)), cyclic_component("z", 1, 1, 2))
    constraints = [[("xa", "xb"), ("xc", "xa")], [("ya", "yd")], [("zb", "zc"), ("zc", "zt")]]
    kwargs = dict(weight_type=int, subset_constraints=constraints, elements_to_ignore=[("ys", "ya"), ("zd", "zt")])
    results = {}
    for split in [False, True]:
        model = fp.MinFlowDecompCycles(G, flow_attr="flow", optimization_options={"optimize_with_component_split": split},
                                       solver_options={"threads": 1}, **kwargs)
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        results[split] = model.get_solution()
    assert len(results[True]["walks"]) == len(results[False]["walks"])


def test_mfd_cycles_split_component_without_source():
    # A strongly connected component with positive flow can be reached by no walk: the model is infeasible,
    # and it is not split (same behavior as without the split).
    G = cyclic_component("x", 2, 3, 4)
    G.add_edge("p", "q", flow=0)
    G.add_edge("q", "p", flow=0)
    plan = componentsplit.plan_flow_decomposition_split(G, "flow", [], [], cyclic=True)
    # The zero-flow cycle needs no walks, so it is dropped
    assert plan is not None and len(plan["components"]) == 1
    G["p"]["q"]["flow"] = 1
    G["q"]["p"]["flow"] = 1
    assert componentsplit.plan_flow_decomposition_split(G, "flow", [], [], cyclic=True) is None


def test_component_partition_hubs():
    G = nx.DiGraph()
    G.add_edges_from([("h0", "h1"), ("h1", "a"), ("h1", "x"), ("a", "b"), ("x", "y"), ("b", "k0"), ("y", "k0"), ("k0", "k1")])
    partition = componentsplit.ComponentPartition(G, hub_nodes=["h0", "h1", "k0", "k1"])
    assert partition.components == [["a", "b"], ["x", "y"]]
    assert partition.component_hubs == [{"h0", "h1", "k0", "k1"}, {"h0", "h1", "k0", "k1"}]
    H = partition.component_graph(1)
    assert set(H.edges()) == {("h0", "h1"), ("h1", "x"), ("x", "y"), ("y", "k0"), ("k0", "k1")}
    assert partition.edges_by_component([("h0", "h1"), ("a", "b"), ("y", "k0")]) == [[("h0", "h1"), ("a", "b")], [("h0", "h1"), ("y", "k0")]]
    assert partition.constraints_by_component([[("a", "b")], [("x", "y"), ("y", "k0")]]) == [[[("a", "b")]], [[("x", "y"), ("y", "k0")]]]
    assert partition.constraints_by_component([[("a", "b"), ("x", "y")]]) is None
    assert partition.constraints_by_component([[("a", "y")]]) is None


def test_merge_solve_statistics():
    merged = componentsplit.merge_solve_statistics([
        {"optimizations_applied": {"a"}, "time": 1.5, "size_of_largest_SCC": 3, "avg_x": 2, "status": "kOptimal"},
        {"optimizations_applied": {"b"}, "time": 2, "size_of_largest_SCC": 5, "avg_x": 4, "status": "kOptimal", "extra": True},
    ])
    assert merged == {"optimizations_applied": {"a", "b"}, "time": 3.5, "size_of_largest_SCC": 5, "avg_x": 3.0,
                      "status": "kOptimal", "extra": True}


# ----------------------------------------------------------------------------------------------------------------------
# Models with a fixed number of paths (walks): kMinPathError, kLeastAbsErrors, and their versions with cycles
# ----------------------------------------------------------------------------------------------------------------------

def noisy_multi_component_dag(seed, num_components=3, num_internal_nodes=5, num_paths=3):
    """A DAG with inexact flow values (some zero), with several components."""
    rng = random.Random(seed)
    G, paths = random_multi_component_dag(seed, num_components=num_components, num_internal_nodes=num_internal_nodes,
                                          num_paths=num_paths)
    for u, v in G.edges():
        G[u][v]["flow"] = max(0, G[u][v]["flow"] + rng.randint(-3, 3))
    return G, paths


def width_of(G):
    st = fp.stDAG(G)
    return st.get_width(edges_to_ignore=st.get_zero_flow_edges("flow"))


def solve_fixed_k(model_class, G, k, options, **kwargs):
    model = model_class(G, flow_attr="flow", k=k, optimization_options=options, solver_options={"threads": 1}, **kwargs)
    model.solve()
    return model


def check_fixed_k(model_class, G, k, options_on, options_off=SPLIT_OFF, expect_split=True, expect_valid=True, **kwargs):
    model_off = solve_fixed_k(model_class, G, k, options_off, **kwargs)
    model_on = solve_fixed_k(model_class, G, k, options_on, **kwargs)
    assert model_on.is_solved() == model_off.is_solved()
    assert (model_on._component_split is not None) == expect_split
    if not model_off.is_solved():
        return model_on, model_off
    if expect_valid is None:
        assert model_on.is_valid_solution() == model_off.is_valid_solution()
    else:
        assert model_on.is_valid_solution() == expect_valid
        assert model_off.is_valid_solution() == expect_valid
    assert model_on.get_objective_value() == pytest.approx(model_off.get_objective_value(), abs=1e-6, rel=1e-6)
    for remove_empty in [True, False]:
        if model_class in (fp.kMinPathErrorCycles, fp.kLeastAbsErrorsCycles):
            solution_on, solution_off = model_on.get_solution(remove_empty_walks=remove_empty), model_off.get_solution(remove_empty_walks=remove_empty)
        else:
            solution_on, solution_off = model_on.get_solution(remove_empty_paths=remove_empty), model_off.get_solution(remove_empty_paths=remove_empty)
        assert list(solution_on.keys()) == list(solution_off.keys())
        if not remove_empty:
            key = "walks" if "walks" in solution_on else "paths"
            assert len(solution_on[key]) == len(solution_off[key]) == model_on.k
        if "edge_errors" in solution_on:
            assert set(solution_on["edge_errors"]) == set(solution_off["edge_errors"])
    assert model_on.solver.get_model_status() == "kOptimal"
    return model_on, model_off


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("weight_type", [int, float])
def test_kmpe_split_k_none(seed, weight_type):
    G, _ = noisy_multi_component_dag(seed)
    model_on, model_off = check_fixed_k(fp.kMinPathError, G, None, SPLIT_ON, weight_type=weight_type)
    assert model_on.k == model_off.k
    assert model_on.solve_statistics["component_split_mode"] == "forced"


def test_kmpe_split_is_default_and_forced_only():
    G, _ = noisy_multi_component_dag(1)
    model = solve_fixed_k(fp.kMinPathError, G, None, {})
    assert model._component_split is not None and model.is_solved()
    # With k larger than the sum of the widths, the allocation is not forced; without the DP, the graph is not split
    model = solve_fixed_k(fp.kMinPathError, G, model.k + 1, {})
    assert model._component_split is None and model.is_solved()


@pytest.mark.parametrize("seed", range(4))
def test_kmpe_split_options(seed):
    rng = random.Random(500 + seed)
    G, paths = noisy_multi_component_dag(seed, num_paths=4)
    constraints = subpath_constraints_from_paths(rng, paths, 3)
    # The constraints can have zero-flow edges; they must be covered
    ignored = rng.sample(list(G.edges()), 2)
    scaling = {e: 0.5 for e in rng.sample(list(G.edges()), 3)}
    kwargs = dict(weight_type=int, subpath_constraints=constraints, elements_to_ignore=ignored,
                  path_length_ranges=[[0, 3], [4, 100]], path_length_factors=[1.0, 2.0])
    check_fixed_k(fp.kMinPathError, G, None, SPLIT_ON, **kwargs)
    # kMinPathError.is_valid_solution() does not take error_scaling into account (it can flag an optimal solution
    # as invalid, with and without the split), so we only compare the two models
    model_on, model_off = check_fixed_k(fp.kMinPathError, G, None, SPLIT_ON, expect_valid=None, error_scaling=scaling, **kwargs)


def test_kmpe_split_additional_edges_and_starts():
    G, _ = noisy_multi_component_dag(11, num_components=3)

    def sources(c):
        return sorted(v for v in G.nodes() if v.startswith(f"c{c}_") and G.in_degree(v) == 0)

    def sinks(c):
        return sorted(v for v in G.nodes() if v.startswith(f"c{c}_") and G.out_degree(v) == 0)

    internal0 = sorted(v for v in G.nodes() if v.startswith("c0_") and G.in_degree(v) > 0 and G.out_degree(v) > 0)
    starts, ends = internal0[:1], internal0[-1:]
    # An additional edge from a source to a sink (so the graph stays acyclic) inside component 0 keeps the 3
    # components; one between components 1 and 2 joins them
    additional_inside = [(u, v) for u in sources(0) for v in sinks(0) if not G.has_edge(u, v)][:1]
    assert len(additional_inside) == 1
    for additional_edges, expected in [(additional_inside, 3), ([(sources(1)[0], sinks(2)[0])], 2)]:
        model_on, _ = check_fixed_k(fp.kMinPathError, G, None, SPLIT_ON, weight_type=int, additional_starts=starts,
                                    additional_ends=ends, additional_edges=additional_edges)
        assert model_on.solve_statistics["component_split_components"] == expected


@pytest.mark.parametrize("seed", range(3))
def test_kmpe_split_node_weights(seed):
    G, _ = random_node_weighted_dag(seed, num_components=3, num_paths=3, num_internal_nodes=4)
    rng = random.Random(600 + seed)
    for v in G.nodes():
        G.nodes[v]["flow"] = max(0, G.nodes[v]["flow"] + rng.randint(-2, 2))
    model_on, _ = check_fixed_k(fp.kMinPathError, G, None, SPLIT_ON, weight_type=int, flow_attr_origin="node")
    assert "_paths_internal" in model_on.get_solution()


def brute_force_over_allocations(model_class, G, k, **kwargs):
    """The minimum over all allocations of k paths to the components of the sum of the optimal objectives of the
    components (with 0 paths: the sum of the flow values, for kLeastAbsErrors)."""
    components = [G.subgraph(c).copy() for c in nx.weakly_connected_components(G)]

    def optimum(H, j):
        if j == 0:
            if model_class in (fp.kLeastAbsErrors, fp.kLeastAbsErrorsCycles):
                return sum(d["flow"] for _, _, d in H.edges(data=True))
            positive = any(d["flow"] > 0 for _, _, d in H.edges(data=True))
            return None if positive else 0
        m = model_class(H, flow_attr="flow", k=j, optimization_options=SPLIT_OFF, solver_options={"threads": 1}, **kwargs)
        m.solve()
        return m.get_objective_value() if m.is_solved() else None

    best = None
    def rec(index, remaining, total):
        nonlocal best
        if index == len(components):
            if remaining == 0 and (best is None or total < best):
                best = total
            return
        for j in range(remaining + 1):
            value = optimum(components[index], j)
            if value is not None:
                rec(index + 1, remaining - j, total + value)
    rec(0, k, 0)
    return best


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("model_class", [fp.kLeastAbsErrors, fp.kMinPathError])
def test_dp_against_brute_force(seed, model_class):
    G, _ = noisy_multi_component_dag(seed, num_components=2, num_internal_nodes=4, num_paths=3)
    width = width_of(G)
    ks = [1, 2, 3] if model_class is fp.kLeastAbsErrors else [width, width + 1, width + 2]
    for k in ks:
        brute = brute_force_over_allocations(model_class, G, k, weight_type=int)
        options = {"optimize_with_component_split": True, "optimize_with_component_dp": True}
        model_on, model_off = check_fixed_k(model_class, G, k, options, weight_type=int,
                                            expect_split=(model_class is fp.kLeastAbsErrors or k >= width))
        assert model_off.get_objective_value() == pytest.approx(brute, abs=1e-6)
        assert model_on.get_objective_value() == pytest.approx(brute, abs=1e-6)
        assert sum(model_on._component_split.allocation) == k


def test_dp_klae_component_left_uncovered():
    # Component "b" has tiny flows: with 2 paths, the optimum puts both paths in component "a"
    G = nx.DiGraph()
    G.add_edge("a1", "a2", flow=10)
    G.add_edge("a1", "a3", flow=20)
    G.add_edge("a2", "a4", flow=10)
    G.add_edge("a3", "a4", flow=20)
    G.add_edge("b1", "b2", flow=1)
    options = {"optimize_with_component_dp": True}
    model_on, model_off = check_fixed_k(fp.kLeastAbsErrors, G, 2, options, weight_type=int)
    assert model_on.get_objective_value() == 1
    assert model_on._component_split.allocation == [2, 0]
    solution = model_on.get_solution()
    assert solution["edge_errors"][("b1", "b2")] == 1
    # With k = 1, the path goes to the component with the larger flow
    model_on, _ = check_fixed_k(fp.kLeastAbsErrors, G, 1, options, weight_type=int)
    assert model_on.get_objective_value() == 1 + 20


def test_dp_klae_with_constraints_and_padding():
    G = nx.DiGraph()
    G.add_edge("a1", "a2", flow=10)
    G.add_edge("a2", "a3", flow=10)
    G.add_edge("b1", "b2", flow=1)
    G.add_edge("b2", "b3", flow=1)
    # Component b has a constraint: it needs one path
    constraints = [[("b1", "b2")]]
    options = {"optimize_with_component_dp": True}
    for k in [1, 2, 3, 4]:
        model_on, model_off = check_fixed_k(fp.kLeastAbsErrors, G, k, options, weight_type=int, subpath_constraints=constraints)
        # With one path, component a is not covered (error 20)
        assert model_on.get_objective_value() == (20 if k == 1 else 0)
        assert len(model_on.get_solution(remove_empty_paths=False)["paths"]) == k
    # If component b has zero flow, then its model could not have a path of weight 1 covering the constraint
    # (the models bound the weights by the maximum flow value), so the graph is not split
    G["b1"]["b2"]["flow"] = 0
    G["b2"]["b3"]["flow"] = 0
    for k in [1, 2]:
        model_on, _ = check_fixed_k(fp.kLeastAbsErrors, G, k, options, weight_type=int, subpath_constraints=constraints,
                                    expect_split=False)
        assert model_on.get_objective_value() == (22 if k == 1 else 2)


def test_mfd_split_constraint_in_component_with_ignored_edges_only():
    # The only edges of a component are ignored, but it has a constraint: its model could not have a path of positive
    # weight (the weights are bounded by the maximum flow value of the edges not ignored), so the graph is not split
    G, _ = random_multi_component_dag(4, num_components=2)
    G.add_edge("z1", "z2", flow=3)
    kwargs = dict(weight_type=int, elements_to_ignore=[("z1", "z2")], subpath_constraints=[[("z1", "z2")]])
    model_on, solution_on = solve_mfd(G, SPLIT_ON, **kwargs)
    _, solution_off = solve_mfd(G, SPLIT_OFF, **kwargs)
    assert "component_split_components" not in model_on.solve_statistics
    assert len(solution_on["paths"]) == len(solution_off["paths"])


@pytest.mark.parametrize("model_class", [fp.kMinPathErrorCycles, fp.kLeastAbsErrorsCycles])
def test_split_cycles(model_class):
    G = nx.union(nx.union(cyclic_component("x", 2, 3, 4), cyclic_component("y", 5, 1, 7)), cyclic_component("z", 1, 1, 2))
    rng = random.Random(7)
    for u, v in G.edges():
        G[u][v]["flow"] = max(0, G[u][v]["flow"] + rng.randint(-1, 1))
    st = fp.stDiGraph(G)
    width = st.get_width(edges_to_ignore=st.get_zero_flow_edges("flow"))
    if model_class is fp.kMinPathErrorCycles:
        model_on, _ = check_fixed_k(model_class, G, None, SPLIT_ON, weight_type=int)
        assert model_on.solve_statistics["component_split_mode"] == "forced"
    options = {"optimize_with_component_dp": True}
    # (kLeastAbsErrorsCycles is slow without the split for larger k)
    for k in ([width, width + 1] if model_class is fp.kMinPathErrorCycles else [1, 2]):
        check_fixed_k(model_class, G, k, options, weight_type=int)


def test_split_cycles_subset_constraints():
    G = nx.union(cyclic_component("x", 2, 3, 4), cyclic_component("y", 5, 1, 7))
    constraints = [[("xa", "xb"), ("xc", "xa")], [("ya", "yd")]]
    check_fixed_k(fp.kMinPathErrorCycles, G, None, SPLIT_ON, weight_type=int, subset_constraints=constraints,
                  elements_to_ignore=[("ys", "ya")])
    check_fixed_k(fp.kLeastAbsErrorsCycles, G, 3, {"optimize_with_component_dp": True}, weight_type=int,
                  subset_constraints=constraints)
    # The trusted edges chosen by percentile (of the whole graph) cannot be passed to the components
    check_fixed_k(fp.kMinPathErrorCycles, G, None, SPLIT_ON, weight_type=int, trusted_edges_for_safety_percentile=50,
                  expect_split=False)
    check_fixed_k(fp.kLeastAbsErrorsCycles, G, 3, {"optimize_with_component_dp": True}, weight_type=int,
                  trusted_edges_for_safety_percentile=50)


def test_split_time_limit_never_non_positive(monkeypatch):
    time_limits = []
    original_init = sw.SolverWrapper.__init__
    original_set = sw.SolverWrapper.set_time_limit

    def recording_init(self, **kwargs):
        time_limits.append(kwargs.get("time_limit", float("inf")))
        original_init(self, **kwargs)

    def recording_set(self, time_limit):
        time_limits.append(time_limit)
        original_set(self, time_limit)

    monkeypatch.setattr(sw.SolverWrapper, "__init__", recording_init)
    monkeypatch.setattr(sw.SolverWrapper, "set_time_limit", recording_set)
    G, _ = noisy_multi_component_dag(2, num_components=4)
    for time_limit in [1e-9, 0.02, 30]:
        for options in [SPLIT_ON, {"optimize_with_component_dp": True}]:
            for model_class, k in [(fp.kMinPathError, None), (fp.kLeastAbsErrors, 3)]:
                model = model_class(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options,
                                    solver_options={"threads": 1, "time_limit": time_limit})
                model.solve()
                if model.is_solved():
                    assert model.is_valid_solution()
                else:
                    assert time_limit < 30
                    assert model.solver.get_model_status() == "kTimeLimit"
    assert all(t > 0 for t in time_limits)


def test_split_given_weights_not_split():
    G, _ = noisy_multi_component_dag(3)
    model = solve_fixed_k(fp.kMinPathError, G, 3, SPLIT_ON, weight_type=int, solution_weights_superset=[1, 2, 3, 4, 5])
    assert model._component_split is None


def test_mfd_split_constraint_coverage_by_length():
    rng = random.Random(9)
    G, paths = random_multi_component_dag(9, num_components=3, num_paths=4)
    for u, v in G.edges():
        G[u][v]["length"] = rng.randint(1, 5)
    constraints = subpath_constraints_from_paths(rng, paths, 4)
    kwargs = dict(weight_type=int, subpath_constraints=constraints, subpath_constraints_coverage_length=0.6, length_attr="length")
    model_on, solution_on = solve_mfd(G, SPLIT_ON, **kwargs)
    _, solution_off = solve_mfd(G, SPLIT_OFF, **kwargs)
    assert len(solution_on["paths"]) == len(solution_off["paths"])
    assert "component_split_components" in model_on.solve_statistics


def test_klae_split_cover_every_edge_forced():
    # With cover_every_edge, every component needs at least its width (over all edges) paths: with k equal to the
    # sum of these widths, the allocation is forced
    G, _ = noisy_multi_component_dag(5, num_components=2, num_internal_nodes=4, num_paths=3)
    st = fp.stDAG(G)
    k = st.get_width()
    model_on, _ = check_fixed_k(fp.kLeastAbsErrors, G, k, SPLIT_ON, weight_type=int, cover_every_edge=True)
    assert model_on.solve_statistics["component_split_mode"] == "forced"
    covered = {e for path in model_on.get_solution()["paths"] for e in zip(path[:-1], path[1:])}
    assert set(G.edges()) <= covered

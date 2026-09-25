"""
Tests for the cache of the preprocessing that does not depend on k, shared by the models of the loops over k
(option `optimize_with_cache_across_k`).

With and without the cache, the models, and thus their solutions, must be identical.
"""

import copy
import random
import pytest
import networkx as nx
import flowpaths as fp
from flowpaths.utils import preprocessingcache
from flowpaths.utils import solverwrapper as sw

CACHE_ON = {"optimize_with_cache_across_k": True}
CACHE_OFF = {"optimize_with_cache_across_k": False}
# The component split would solve the components separately, with their own caches
NO_SPLIT = {"optimize_with_component_split": False}


def funnel_dag(seed, num_paths=6, num_internal_nodes=6, max_weight=12):
    """A DAG with the flow of random paths between a few sources and sinks (flow conserved at the internal nodes),
    for which the MFD search over k usually needs several iterations."""
    rng = random.Random(seed)
    G = nx.DiGraph()
    for _ in range(num_paths):
        internal = sorted(rng.sample(range(num_internal_nodes), rng.randint(2, num_internal_nodes)))
        path = [f"s{rng.randrange(3)}"] + [f"v{v}" for v in internal] + [f"t{rng.randrange(3)}"]
        weight = rng.randint(1, max_weight)
        for u, v in zip(path[:-1], path[1:]):
            if G.has_edge(u, v):
                G[u][v]["flow"] += weight
            else:
                G.add_edge(u, v, flow=weight)
    G.graph["id"] = f"funnel_{seed}"
    return G


def mfd_solution(G, options, **kwargs):
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={**NO_SPLIT, **options},
                             solver_options={"threads": 1}, **kwargs)
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    return model


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("options", [
    {"optimize_with_greedy": False},
    {"optimize_with_greedy": False, "optimize_with_safe_paths": True, "optimize_with_safe_sequences": False},
    {"optimize_with_greedy": False, "optimize_with_flow_safe_paths": False, "optimize_with_safety_from_largest_antichain": True},
    {"optimize_with_greedy": False, "optimize_with_safety_as_subpath_constraints": True},
    {},
], ids=["no_greedy", "safe_paths", "largest_antichain", "safety_as_subpath_constraints", "default"])
def test_mfd_cache_identical_solutions(seed, options):
    G = funnel_dag(seed)
    model_on = mfd_solution(G, {**options, **CACHE_ON})
    model_off = mfd_solution(G, {**options, **CACHE_OFF})
    # The same models, so the same solutions (not only the same number of paths)
    assert model_on.get_solution() == model_off.get_solution()
    for key in ["edge_variables=1", "edge_variables=0", "graph_width", "edge_number", "node_number", "optimizations_applied"]:
        assert model_on.solve_statistics.get(key) == model_off.solve_statistics.get(key), key
    assert model_off._preprocessing_cache is None
    assert isinstance(model_on._preprocessing_cache, preprocessingcache.PreprocessingCache)


def test_mfd_cache_is_used():
    # A graph needing several iterations of the search over k
    for seed in range(20):
        G = funnel_dag(seed)
        model = mfd_solution(G, {"optimize_with_greedy": False, **CACHE_ON})
        if len(model.get_solution()["paths"]) > model.get_lowerbound_k():
            break
    else:
        pytest.skip("no graph with several iterations")
    cache = model._preprocessing_cache
    # The stDAG, the flow-safe paths, the safe lists, the paths to fix, the zero edges: computed once, then reused
    assert cache.hits > 0
    assert cache.misses > 0
    assert model.fd_model.G is cache._st_graphs["stdag"]


@pytest.mark.parametrize("seed", range(4))
def test_mfd_cache_identical_with_constraints_and_node_weights(seed):
    rng = random.Random(seed)
    G = funnel_dag(seed, num_paths=5)
    edges = list(G.edges())
    constraints = [[e] for e in rng.sample(edges, 2)]
    ignored = rng.sample(edges, 1)
    kwargs = dict(subpath_constraints=constraints, elements_to_ignore=ignored)
    model_on = mfd_solution(G, CACHE_ON, **kwargs)
    model_off = mfd_solution(G, CACHE_OFF, **kwargs)
    assert model_on.get_solution() == model_off.get_solution()

    # Node-weighted graph: flow on nodes
    H = nx.DiGraph()
    for u, v in G.edges():
        H.add_edge(u, v)
    for v in H.nodes():
        H.nodes[v]["flow"] = sum(G[v][w]["flow"] for w in G.successors(v)) if G.out_degree(v) > 0 else sum(G[u][v]["flow"] for u in G.predecessors(v))
    model_on = mfd_solution(H, CACHE_ON, flow_attr_origin="node")
    model_off = mfd_solution(H, CACHE_OFF, flow_attr_origin="node")
    assert model_on.get_solution() == model_off.get_solution()


def cyclic_graph(seed):
    rng = random.Random(seed)
    G = nx.DiGraph()
    # Walks through a cycle a -> b -> c -> a, entering at a and leaving at c or b
    walks = [["s", "a", "b", "c", "t"], ["s", "a", "b", "c", "a", "b", "c", "t"], ["s", "a", "d", "t"], ["s", "a", "b", "e", "t"],
             ["s", "a", "b", "c", "a", "b", "e", "t"]]
    for walk in walks:
        weight = rng.randint(1, 9)
        for u, v in zip(walk[:-1], walk[1:]):
            if G.has_edge(u, v):
                G[u][v]["flow"] += weight
            else:
                G.add_edge(u, v, flow=weight)
    return G


@pytest.mark.parametrize("seed", range(4))
def test_mfd_cycles_cache_identical_solutions(seed):
    G = cyclic_graph(seed)
    solutions = {}
    for name, options in [("on", CACHE_ON), ("off", CACHE_OFF)]:
        model = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=int, optimization_options={**NO_SPLIT, **options},
                                       solver_options={"threads": 1})
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        solutions[name] = model.get_solution()
    assert solutions["on"] == solutions["off"]


def noisy(G, seed):
    rng = random.Random(seed)
    H = copy.deepcopy(G)
    for u, v in H.edges():
        H[u][v]["flow"] = max(0, H[u][v]["flow"] + rng.randint(-2, 2))
    return H


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("model_type", [fp.kMinPathError, fp.kLeastAbsErrors, fp.kFlowDecomp])
def test_num_paths_optimization_cache_identical(seed, model_type):
    # (kLeastAbsErrors is slow with more paths)
    G = funnel_dag(seed, num_paths=3 if model_type is fp.kLeastAbsErrors else 4, num_internal_nodes=4 if model_type is fp.kLeastAbsErrors else 5)
    if model_type is not fp.kFlowDecomp:
        G = noisy(G, seed)
    width = fp.stDAG(G).get_width()
    results = {}
    for name, options in [("on", CACHE_ON), ("off", CACHE_OFF)]:
        model = fp.NumPathsOptimization(
            model_type=model_type, stop_on_first_feasible=True if model_type is fp.kFlowDecomp else None,
            stop_on_delta_abs=None if model_type is fp.kFlowDecomp else 0.5, max_num_paths=width + 2,
            G=G, flow_attr="flow", weight_type=int,
            optimization_options={**NO_SPLIT, **options, **({"optimize_with_greedy": False} if model_type is fp.kFlowDecomp else {})},
            solver_options={"threads": 1},
        )
        model.solve()
        results[name] = (model.is_solved(), model.get_solution() if model.is_solved() else None)
        if name == "on":
            assert model._preprocessing_cache is not None and model._preprocessing_cache.hits > 0
        else:
            assert model._preprocessing_cache is None
    assert results["on"] == results["off"]


def test_num_paths_optimization_cache_cycles():
    G = noisy(cyclic_graph(1), 1)
    results = {}
    for name, options in [("on", CACHE_ON), ("off", CACHE_OFF)]:
        model = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrorsCycles, stop_on_delta_abs=0.5, max_num_paths=3,
                                        G=G, flow_attr="flow", weight_type=int,
                                        optimization_options={**NO_SPLIT, **options}, solver_options={"threads": 1})
        model.solve()
        results[name] = model.get_solution() if model.is_solved() else None
    assert results["on"] == results["off"]


def test_cache_is_shared_not_copied():
    cache = preprocessingcache.PreprocessingCache()
    options = {"preprocessing_cache": cache, "x": [1]}
    copied = copy.deepcopy(options)
    assert copied["preprocessing_cache"] is cache
    assert copied["x"] is not options["x"]
    assert copy.copy(cache) is cache


def test_cache_anchor_identity():
    cache = preprocessingcache.PreprocessingCache()
    a, b = object(), object()
    assert cache.get("k", lambda: 1, anchor=a) == 1
    assert cache.get("k", lambda: 2, anchor=a) == 1
    assert cache.get("k", lambda: 3, anchor=b) == 3
    assert (cache.hits, cache.misses) == (1, 2)
    st = cache.get_st_graph("stdag", lambda: fp.stDAG(funnel_dag(0)))
    assert cache.holds_st_graph(st)
    assert not cache.holds_st_graph(fp.stDAG(funnel_dag(0)))
    # A model whose stDAG does not come from the cache does not use the cache
    assert preprocessingcache.cache_for_st_graph({"preprocessing_cache": cache}, fp.stDAG(funnel_dag(0))) is None

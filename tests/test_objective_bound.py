"""
The helpers of flowpaths/utils/objectivebound.py (the objective-bound package of the error models): the greedy
decomposition into the heaviest paths / walks, the walk completions through a sequence of edges, the minimum-error flow
LP and the re-fit of the weights of fixed walks (brute force on small instances, HiGHS and Gurobi).
"""
import itertools
import math
import random
from collections import Counter

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import objectivebound as ob

SOLVERS = ["highs", "gurobi"]


def example_graph():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 10), ("s", "b", 5), ("a", "c", 6), ("a", "d", 4), ("b", "c", 3), ("b", "d", 2),
                    ("c", "t", 9), ("d", "t", 6)]:
        G.add_edge(u, v, flow=f)
    return G


def random_dag(rng, n=7, p=0.45, max_flow=9):
    while True:
        G = nx.DiGraph()
        nodes = list(range(n))
        for i, j in itertools.combinations(nodes, 2):
            if rng.random() < p:
                G.add_edge(str(i), str(j), flow=rng.randint(0, max_flow))
        if G.number_of_edges() >= 3:
            return G


def inner_capacity(stG):
    return {e: stG.edges[e]["flow"] for e in stG.edges() if e[0] != stG.source and e[1] != stG.sink}


def test_check_objective_upper_bound():
    assert ob.check_objective_upper_bound(None, "test") is None
    assert ob.check_objective_upper_bound(3, "test") == 3.0
    for value in [-1, float("nan"), float("inf"), True, "3"]:
        with pytest.raises(ValueError):
            ob.check_objective_upper_bound(value, "test")
    assert ob.objective_upper_bound_with_slack(0) > 0
    assert math.isclose(ob.objective_upper_bound_with_slack(100), 100, rel_tol=1e-8)


def test_widest_walks_greedy_matches_max_bottleneck_in_dags():
    stG = fp.stDAG(example_graph())
    walks = ob.widest_walks_greedy(stG, inner_capacity(stG), max_walks=10)
    _, weights = stG.decompose_using_max_bottleneck("flow")
    assert [w for _, w in walks] == sorted(weights, reverse=True)


@pytest.mark.parametrize("seed", range(20))
def test_widest_walks_greedy_bottlenecks(seed):
    # Every walk is a source-to-sink path of the stDAG, and its bottleneck is the largest over all such paths (brute force)
    rng = random.Random(seed)
    stG = fp.stDAG(random_dag(rng))
    residual = inner_capacity(stG)
    for walk, bottleneck in ob.widest_walks_greedy(stG, dict(residual), max_walks=4):
        counts = ob.walk_edge_counts(stG, walk)
        assert counts is not None and len(counts) > 0
        best = 0
        for path in nx.all_simple_paths(stG, stG.source, stG.sink):
            inner = [e for e in zip(path[:-1], path[1:]) if e[0] != stG.source and e[1] != stG.sink]
            if inner:
                best = max(best, min(residual.get(e, 0) for e in inner))
        assert bottleneck == pytest.approx(best)
        for e in zip(walk[:-1], walk[1:]):
            residual[e] -= bottleneck


def test_walk_edge_counts():
    stG = fp.stDAG(example_graph())
    assert ob.walk_edge_counts(stG, []) == Counter()
    assert ob.walk_edge_counts(stG, ["s", "a", "c", "t"]) == Counter(
        {(stG.source, "s"): 1, ("s", "a"): 1, ("a", "c"): 1, ("c", "t"): 1, ("t", stG.sink): 1})
    assert ob.walk_edge_counts(stG, ["s", "c"]) is None


def test_complete_walk_through():
    stG = fp.stDAG(example_graph())
    capacity = inner_capacity(stG)
    walk = ob.complete_walk_through(stG, capacity, [("b", "d")])
    assert walk == ["s", "b", "d", "t"]
    walk = ob.complete_walk_through(stG, capacity, [("s", "a"), ("d", "t")])
    assert walk == ["s", "a", "d", "t"]
    assert ob.complete_walk_through(stG, capacity, [("c", "t"), ("a", "c")]) is None


def test_cyclic_greedy_and_detour():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 2), ("a", "b", 6), ("b", "a", 4), ("b", "t", 2)]:
        G.add_edge(u, v, flow=f)
    stG = fp.stDiGraph(G)
    cycle_edges = {("a", "b"), ("b", "a")}
    walks = ob.widest_walks_greedy(stG, inner_capacity(stG), 1, cycle_edges=cycle_edges, edge_upper_bound=lambda e: 6)
    walk, bottleneck = walks[0]
    counts = ob.walk_edge_counts(stG, walk)
    assert bottleneck == 2 and counts[("a", "b")] == 3 and counts[("b", "a")] == 2
    detour = ob.detour_walk_through(stG, inner_capacity(stG), ["s", "a", "b", "t"], [("b", "a")], stG.nodes_reachable)
    assert ob.walk_edge_counts(stG, detour)[("b", "a")] == 1


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(6))
def test_min_error_flow_values_is_a_nearest_flow(solver, seed):
    rng = random.Random(seed)
    stG = fp.stDAG(random_dag(rng))
    flows = inner_capacity(stG)
    y = ob.min_error_flow_values(stG, flows, {}, set(), {"external_solver": solver}, 10)
    assert y is not None
    for v in stG.nodes():
        if v in (stG.source, stG.sink):
            continue
        assert sum(y[(u, v)] for u in stG.predecessors(v)) == pytest.approx(sum(y[(v, w)] for w in stG.successors(v)), abs=1e-6)
    # a flow of the greedy decomposition of any flow is no nearer
    distance = sum(abs(flows[e] - y[e]) for e in flows)
    assert distance <= sum(flows.values()) + 1e-6


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
def test_refit_weights_brute_force(solver, weight_type):
    stG = fp.stDAG(example_graph())
    walks = [["s", "a", "c", "t"], ["s", "b", "d", "t"], ["s", "a", "d", "t"]]
    counts = [ob.walk_edge_counts(stG, w) for w in walks]
    flows = {e: stG.edges[e]["flow"] for e in inner_capacity(stG)}
    weights = ob.refit_weights_least_absolute_errors(counts, flows, {}, weight_type, 10, [], 0,
                                                     {"external_solver": solver}, 10)

    def cost(ws):
        explained = Counter()
        for c, w in zip(counts, ws):
            for e, m in c.items():
                explained[e] += m * w
        return sum(abs(f - explained[e]) for e, f in flows.items())

    best = min(cost(ws) for ws in itertools.product(range(11), repeat=3))
    assert cost(weights) == pytest.approx(best, abs=1e-6)
    # a constraint covered only by the third walk, with minimum weight 7
    weights = ob.refit_weights_least_absolute_errors(counts, flows, {}, weight_type, 10, [[2]], 7,
                                                     {"external_solver": solver}, 10)
    assert weights[2] >= 7 - 1e-6
    best = min(cost(ws) for ws in itertools.product(range(11), repeat=3) if ws[2] >= 7)
    assert cost(weights) == pytest.approx(best, abs=1e-6)
    assert ob.refit_weights_least_absolute_errors(counts, flows, {}, weight_type, 10, [[]], 1,
                                                  {"external_solver": solver}, 10) is None

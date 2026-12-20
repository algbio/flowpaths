"""
kLeastAbsErrors(Cycles) with integer weights and fractional flow values: the error variables were integer whenever the
weights were, so the error of an edge was rounded up (a wrong optimum: 4 instead of 2 on a diamond) and an edge whose
error bound max(f, k*W - f) is below 1 made the model infeasible (one edge of flow 0.5, k = 1). The error variables are
now integer only with int weights and integral flow values (exact: the errors are then integral), else continuous.
Checked against brute force (all k-tuples of source-to-sink paths, integer weights up to ceil(max flow)).
"""

import itertools
import math
import random

import networkx as nx
import pytest

import flowpaths as fp

from test_contraction import gurobi_available

SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])


def so(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 30}


def brute_force(G, k, flow_attr="flow"):
    sources = [v for v in G.nodes() if G.in_degree(v) == 0]
    sinks = [v for v in G.nodes() if G.out_degree(v) == 0]
    paths = [p for s in sources for t in sinks for p in nx.all_simple_paths(G, s, t)]
    W = math.ceil(max(f for _, _, f in G.edges(data=flow_attr)))
    best = math.inf
    for chosen in itertools.combinations_with_replacement(range(len(paths)), k):
        for weights in itertools.product(range(W + 1), repeat=k):
            explained = {e: 0 for e in G.edges()}
            for i, w in zip(chosen, weights):
                for e in zip(paths[i][:-1], paths[i][1:]):
                    explained[e] += w
            best = min(best, sum(abs(G.edges[e][flow_attr] - explained[e]) for e in G.edges()))
    return best


def diamond():
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=1.5)
    G.add_edge("a", "t", flow=1.5)
    G.add_edge("s", "b", flow=0.5)
    G.add_edge("b", "t", flow=0.5)
    return G


def random_fractional_dag(seed):
    rnd = random.Random(seed)
    n = rnd.randint(4, 6)
    G = nx.DiGraph()
    for i in range(n - 1):
        G.add_edge(f"v{i}", f"v{i + 1}", flow=rnd.choice([0.5, 1, 1.5, 2, 2.25, 3]))
    for _ in range(rnd.randint(1, 3)):
        i, j = sorted(rnd.sample(range(n), 2))
        if j > i + 1 and not G.has_edge(f"v{i}", f"v{j}"):
            G.add_edge(f"v{i}", f"v{j}", flow=rnd.choice([0.5, 1, 1.5, 2.5]))
    return G


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("model_class", [fp.kLeastAbsErrors, fp.kLeastAbsErrorsCycles])
def test_single_edge_of_flow_one_half_is_feasible(model_class, solver):
    G = nx.DiGraph()
    G.add_edge("s", "t", flow=0.5)
    m = model_class(G, "flow", k=1, weight_type=int, solver_options=so(solver))
    m.solve()
    assert m.is_solved()
    assert m.get_objective_value() == pytest.approx(0.5)
    assert m.get_solution()["edge_errors"][("s", "t")] == pytest.approx(0.5)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("tight", [True, False])
@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("model_class", [fp.kLeastAbsErrors, fp.kLeastAbsErrorsCycles])
def test_diamond(model_class, k, tight, solver):
    m = model_class(diamond(), "flow", k=k, weight_type=int, solver_options=so(solver),
                    optimization_options={"optimize_with_tight_weight_bounds": tight})
    m.solve()
    assert m.is_solved()
    assert m.get_objective_value() == pytest.approx(2) == brute_force(diamond(), k)
    assert m.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(12))
def test_random_fractional_dags_match_brute_force(seed, solver):
    G = random_fractional_dag(seed)
    for k in (1, 2):
        expected = brute_force(G, k)
        for model_class in (fp.kLeastAbsErrors, fp.kLeastAbsErrorsCycles):
            m = model_class(G, "flow", k=k, weight_type=int, solver_options=so(solver))
            m.solve()
            assert m.is_solved(), (seed, k, model_class.__name__)
            assert m.get_objective_value() == pytest.approx(expected, abs=1e-5), (seed, k, model_class.__name__)


def test_integral_flows_keep_integer_error_variables():
    G = diamond()
    for e in G.edges():
        G.edges[e]["flow"] = math.ceil(G.edges[e]["flow"])
    for model_class in (fp.kLeastAbsErrors, fp.kLeastAbsErrorsCycles):
        assert model_class(G, "flow", k=1, weight_type=int)._integer_edge_errors()
        assert not model_class(diamond(), "flow", k=1, weight_type=int)._integer_edge_errors()
        assert not model_class(G, "flow", k=1, weight_type=float)._integer_edge_errors()
    # the fractional edge is ignored: integer errors again
    m = fp.kLeastAbsErrors(diamond(), "flow", k=1, weight_type=int,
                           elements_to_ignore=[("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")])
    assert m._integer_edge_errors()

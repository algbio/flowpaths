"""
MinErrorFlow with integer weights and fractional flow values: the error variables were integer whenever the weights were,
so every error was rounded up (4.0 instead of 3.0 on the first graph below), and the bound of the corrected flow of a
one-edge graph of flow 0.6 was 0.6, so that the corrected flow could not be 1. The error variables are now integer only
with int weights and integral flow values. Checked against brute force (all integral corrected flows).
"""
import itertools
import math
import random

import networkx as nx
import pytest

import flowpaths as fp

from test_contraction import gurobi_available

SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])


def solve(G, solver, **kwargs):
    model = fp.MinErrorFlow(G, "flow", weight_type=int, solver_options={"external_solver": solver, "threads": 1}, **kwargs)
    assert model.solve()
    solution = model.get_solution()
    corrected = solution["graph"]
    ignored, scaling = kwargs.get("elements_to_ignore", []), kwargs.get("error_scaling", {})
    errors = {e: abs(corrected.edges[e]["flow"] - G.edges[e]["flow"]) for e in G.edges() if e not in ignored}
    assert all(isinstance(f, int) and f >= 0 for _, _, f in corrected.edges(data="flow"))
    for v in G.nodes():
        if G.in_degree(v) and G.out_degree(v):
            assert corrected.in_degree(v, weight="flow") == corrected.out_degree(v, weight="flow")
    objective = sum(scaling.get(e, 1) * error for e, error in errors.items())
    assert solution["objective_value"] == pytest.approx(objective, abs=1e-5)
    if not scaling:
        assert solution["error"] == pytest.approx(objective, abs=1e-5)
    return objective


def brute_force(G, ignored=(), scaling={}):
    edges = list(G.edges())
    top = math.ceil(max(f for _, _, f in G.edges(data="flow"))) + 1
    best = math.inf
    for values in itertools.product(range(top + 1), repeat=len(edges)):
        balance = dict.fromkeys(G.nodes(), 0)
        for (u, v), x in zip(edges, values):
            balance[u] -= x
            balance[v] += x
        if all(balance[v] == 0 for v in G.nodes() if G.in_degree(v) and G.out_degree(v)):
            best = min(best, sum(scaling.get(e, 1) * abs(G.edges[e]["flow"] - x)
                                 for e, x in zip(edges, values) if e not in ignored))
    return best


@pytest.mark.parametrize("solver", SOLVERS)
def test_errors_are_not_rounded_up(solver):
    G = nx.DiGraph()
    G.add_weighted_edges_from([("a", "b", 2.5), ("b", "c", 4), ("b", "d", 1.5)], weight="flow")
    assert solve(G, solver) == pytest.approx(3)


@pytest.mark.parametrize("solver", SOLVERS)
def test_corrected_flow_above_a_fractional_maximum(solver):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=0.6)
    assert solve(G, solver) == pytest.approx(0.4)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(25))
def test_random_against_brute_force(seed, solver):
    rnd = random.Random(seed)
    nodes = "abcd"
    pairs = list(itertools.permutations(nodes, 2)) if seed % 3 == 0 else list(itertools.combinations(nodes, 2))
    G = nx.DiGraph()
    for u, v in rnd.sample(pairs, rnd.randint(3, 5)):
        G.add_edge(u, v, flow=rnd.choice([0.25, 0.5, 0.6, 1, 1.5, 1.75, 2, 2.5]))
    kwargs = {}
    if rnd.random() < 0.4:
        kwargs["elements_to_ignore"] = [rnd.choice(list(G.edges()))]
    if rnd.random() < 0.4:
        kwargs["error_scaling"] = {rnd.choice(list(G.edges())): 0.5}
    assert solve(G, solver, **kwargs) == pytest.approx(
        brute_force(G, kwargs.get("elements_to_ignore", ()), kwargs.get("error_scaling", {})), abs=1e-5)

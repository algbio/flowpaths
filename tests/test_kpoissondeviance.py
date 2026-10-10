"""Tests for kPoissonDeviance (research/better-model, notes/48).

- Brute force on small DAGs (integer weights): the optimum over all k-tuples of source-to-sink paths and integer weights of
  sum_e c_e D(f_e, phi_e) equals the model's objective when the tangents are at every integer residual (exact model),
  and is sandwiched (pwl objective <= brute force <= true objective of the solution) with the default tangents.
  Both solvers, default and auto optimization options, with and without error scaling.
- Every edge of positive flow is covered; get_lowerbound_k() is the width of these edges; k below it is infeasible.
- Exact flow: objective 0 and the paths explain the flow.
- Node weights with subpath constraints, NumPathsOptimization, and the component split (same pwl objective with and
  without it).
"""
import itertools
import math
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.kpoissondeviance import kPoissonDeviance

HIGHS = {"external_solver": "highs", "threads": 1}
GUROBI = {"external_solver": "gurobi", "threads": 1}


def _gurobi_available():
    try:
        import gurobipy as gp
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        env.dispose()
        return True
    except Exception:
        return False


SOLVERS = [HIGHS] + ([GUROBI] if _gurobi_available() else [])
OPTS = [{"mode": "default"}, {"mode": "auto"}]


def noisy_dag(seed, n=6, npaths=3, wmax=9):
    """A small DAG s -> ... -> t built from random paths with random weights, then Poisson-like noise (+-) on the edges."""
    rng = random.Random(seed)
    G = nx.DiGraph()
    nodes = ["s"] + [f"v{i}" for i in range(n)] + ["t"]
    for _ in range(npaths):
        inner = sorted(rng.sample(range(n), rng.randint(1, min(3, n))))
        path = ["s"] + [f"v{i}" for i in inner] + ["t"]
        w = rng.randint(1, wmax)
        for u, v in zip(path[:-1], path[1:]):
            if G.has_edge(u, v):
                G.edges[u, v]["flow"] += w
            else:
                G.add_edge(u, v, flow=w)
    for e in G.edges():
        f = G.edges[e]["flow"]
        G.edges[e]["flow"] = max(0, f + rng.choice([-2, -1, 0, 0, 1, 2]))
    return G


def all_paths(G):
    sources = [v for v in G.nodes() if G.in_degree(v) == 0]
    sinks = [v for v in G.nodes() if G.out_degree(v) == 0]
    return [p for s in sources for t in sinks for p in nx.all_simple_paths(G, s, t)] + \
        [[s] for s in sources if s in sinks]


def brute_force(G, k, scaling, wmax):
    paths = [p for p in all_paths(G) if len(p) >= 2]
    edges = list(G.edges())
    best = math.inf
    for combo in itertools.combinations_with_replacement(range(len(paths)), k):
        for ws in itertools.product(range(wmax + 1), repeat=k):
            phi = dict.fromkeys(edges, 0)
            for i, w in zip(combo, ws):
                for e in zip(paths[i][:-1], paths[i][1:]):
                    phi[e] += w
            val = sum(scaling.get(e, 1) * kPoissonDeviance.deviance(G.edges[e]["flow"], phi[e]) for e in edges)
            best = min(best, val)
    return best


def exact_breakpoints(G, k):
    wmax = max(G.edges[e]["flow"] for e in G.edges())
    return {e: [float(G.edges[e]["flow"] - phi) for phi in range(0, k * wmax + 1)] for e in G.edges()}


CASES = [(seed, k) for seed in range(6) for k in (1, 2)] + [(seed, 3) for seed in range(6, 8)]


@pytest.mark.parametrize("so", SOLVERS)
@pytest.mark.parametrize("opts", OPTS)
@pytest.mark.parametrize("seed,k", CASES)
def test_brute_force(so, opts, seed, k):
    G = noisy_dag(seed)
    rng = random.Random(seed)
    scaling = {e: rng.choice([1.0, 0.5, 0.25]) for e in G.edges()} if seed % 2 else {}
    wmax = max(G.edges[e]["flow"] for e in G.edges())
    lb_model = kPoissonDeviance(G, "flow", k=k, weight_type=int, error_scaling=scaling, optimization_options=dict(opts),
                                solver_options=dict(so))
    if k < lb_model.get_lowerbound_k():
        lb_model.solve()
        assert not lb_model.is_solved()
        assert brute_force(G, k, scaling, wmax) == math.inf
        return
    best = brute_force(G, k, scaling, wmax)
    # exact (every integer residual is a breakpoint)
    m = kPoissonDeviance(G, "flow", k=k, weight_type=int, error_scaling=scaling, optimization_options=dict(opts),
                         solver_options=dict(so), least_squares_breakpoints=exact_breakpoints(G, k))
    assert m.solve()
    assert m.is_valid_solution()
    assert abs(m.get_objective_value() - best) <= 1e-5 * max(1, best)
    assert abs(m.solve_statistics["pwl_objective_value"] - best) <= 1e-5 * max(1, best)
    # default tangents: pwl <= brute force <= true objective of the returned solution
    m = kPoissonDeviance(G, "flow", k=k, weight_type=int, error_scaling=scaling, optimization_options=dict(opts),
                         solver_options=dict(so))
    assert m.solve()
    assert m.is_valid_solution()
    assert m.solve_statistics["pwl_objective_value"] <= best + 1e-5 * max(1, best)
    assert best <= m.get_objective_value() + 1e-6
    # every edge of positive flow is covered
    sol = m.get_solution()
    covered = {e for p, w in zip(sol["paths"], sol["weights"]) if w > 0 for e in zip(p[:-1], p[1:])}
    assert all(e in covered for e in G.edges() if G.edges[e]["flow"] > 0)


@pytest.mark.parametrize("so", SOLVERS)
def test_lowerbound_k_and_zero_edges(so):
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 5), ("s", "b", 4), ("a", "t", 5), ("b", "t", 4), ("a", "b", 0)]:
        G.add_edge(u, v, flow=f)
    m = kPoissonDeviance(G, "flow", k=2, weight_type=int, solver_options=dict(so))
    assert m.get_lowerbound_k() == 2
    assert m.solve()
    assert m.get_objective_value() == pytest.approx(0.0, abs=1e-9)
    m1 = kPoissonDeviance(G, "flow", k=1, weight_type=int, solver_options=dict(so))
    m1.solve()
    assert not m1.is_solved()


@pytest.mark.parametrize("so", SOLVERS)
@pytest.mark.parametrize("opts", OPTS)
def test_exact_flow(so, opts):
    G = nx.DiGraph()
    paths = [(["s", "a", "b", "t"], 7), (["s", "a", "c", "t"], 3), (["s", "c", "t"], 11)]
    for p, w in paths:
        for u, v in zip(p[:-1], p[1:]):
            G.add_edge(u, v, flow=G.edges[u, v]["flow"] + w if G.has_edge(u, v) else w)
    m = kPoissonDeviance(G, "flow", k=3, weight_type=int, optimization_options=dict(opts), solver_options=dict(so))
    assert m.solve()
    assert m.get_objective_value() == pytest.approx(0.0, abs=1e-9)
    sol = m.get_solution()
    phi = dict.fromkeys(G.edges(), 0)
    for p, w in zip(sol["paths"], sol["weights"]):
        for e in zip(p[:-1], p[1:]):
            phi[e] += w
    assert all(phi[e] == G.edges[e]["flow"] for e in G.edges())


@pytest.mark.parametrize("so", SOLVERS)
def test_float_weights(so):
    G = noisy_dag(3)
    m = kPoissonDeviance(G, "flow", k=3, weight_type=float, solver_options=dict(so))
    assert m.solve()
    assert m.is_valid_solution()
    assert m.solve_statistics["pwl_objective_value"] <= m.get_objective_value() + 1e-6


@pytest.mark.parametrize("so", SOLVERS)
def test_node_weights_subpath_constraints_npo(so):
    G = nx.DiGraph()
    flows = {"a": 20, "b": 9, "c": 12, "d": 7, "e": 21}
    for v, f in flows.items():
        G.add_node(v, flow=f)
    G.add_edges_from([("a", "b"), ("a", "c"), ("b", "e"), ("c", "e"), ("b", "d"), ("d", "e"), ("c", "d")])
    cons = [["a", "c", "d"]]
    m = kPoissonDeviance(G, "flow", k=3, flow_attr_origin="node", weight_type=int, subpath_constraints=cons,
                         optimization_options={"mode": "auto"}, solver_options=dict(so))
    assert m.solve()
    assert m.is_valid_solution()
    sol = m.get_solution()
    assert any(any(p[i:i + 3] == cons[0] for i in range(len(p))) for p in sol["paths"])
    npo = fp.NumPathsOptimization(model_type=kPoissonDeviance, stop_on_delta_rel=0.3, G=G, flow_attr="flow",
                                  flow_attr_origin="node", weight_type=int, subpath_constraints=cons,
                                  solver_options=dict(so))
    assert npo.solve()


@pytest.mark.parametrize("so", SOLVERS)
def test_component_split(so):
    G = nx.disjoint_union(noisy_dag(1), noisy_dag(2))
    G = nx.relabel_nodes(G, {v: str(v) for v in G.nodes()})
    objs = []
    k = kPoissonDeviance(G, "flow", k=1, weight_type=int, solver_options=dict(so)).get_lowerbound_k() + 1
    for opts in ({"mode": "default"}, {"mode": "auto"}, {"optimize_with_component_split": True}):
        m = kPoissonDeviance(G, "flow", k=k, weight_type=int, optimization_options=dict(opts), solver_options=dict(so))
        assert m.solve()
        assert m.is_valid_solution()
        objs.append(m.solve_statistics["pwl_objective_value"])
    assert max(objs) - min(objs) <= 1e-5 * max(1, max(objs))


@pytest.mark.parametrize("so", SOLVERS)
@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kLeastSquares, kPoissonDeviance])
def test_cover_every_edge_lowerbound_k(so, cls):
    """notes/48: with cover_every_edge, get_lowerbound_k() is the width of all the (non-ignored) edges, zero-flow ones
    included, so NumPathsOptimization starts at a feasible k; the solution covers every edge."""
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 6), ("s", "b", 4), ("a", "t", 5), ("b", "t", 5), ("a", "b", 0), ("s", "t", 1)]:
        G.add_edge(u, v, flow=f)
    kw = dict(weight_type=int, cover_every_edge=True, solver_options=dict(so))
    if cls is fp.kLeastSquares:
        kw["exact"] = False
    m = cls(G, "flow", k=4, **kw)
    assert m.get_lowerbound_k() == 4
    assert m.solve()
    sol = m.get_solution(remove_empty_paths=False)
    covered = {e for p in sol["paths"] for e in zip(p[:-1], p[1:])}
    assert covered == set(G.edges())
    m3 = cls(G, "flow", k=3, **kw)
    m3.solve()
    assert not m3.is_solved()
    npo = fp.NumPathsOptimization(model_type=cls, stop_on_delta_rel=0.3, G=G, flow_attr="flow", **kw)
    assert npo.solve()
    assert len(npo.get_solution(remove_empty_paths=False)["paths"]) >= 4

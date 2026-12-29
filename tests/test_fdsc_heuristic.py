"""
The FDSC bridge heuristic of MinFlowDecomp (flowpaths/utils/fdscheuristic.py; optimize_with_fdsc_heuristic): exact
feasibility of flow decomposition with subpath constraints (f(e) >= mu(e)), the bridge reduction, and the upper bound it
gives to MinFlowDecomp with contiguous subpath constraints (same optimum on and off, HiGHS and Gurobi). Brute force:
enumeration of all integer decompositions of small flows.
"""
import random
from collections import Counter
from functools import lru_cache

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import optimizationoptions
from flowpaths.utils import fdscheuristic as fs

@pytest.fixture(autouse=True)
def _extended_mode(monkeypatch):
    """These tests are about optimizations that are only in the mode "extended" with CP-SAT and Gurobi."""
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")


SOLVERS = ["highs", "gurobi"]


# ---------------------------------------------------------------------------------------------- brute force
def st_paths(G, s="s", t="t"):
    return [tuple(zip(p[:-1], p[1:])) for p in nx.all_simple_paths(G, s, t)]


def contains(path, sub):
    L = len(sub)
    return any(tuple(path[i:i + L]) == tuple(sub) for i in range(len(path) - L + 1))


def exists_decomposition(flow, cons, paths, avoid=None):
    if avoid is not None:
        paths = [P for P in paths if not contains(P, avoid)]
    edges = sorted(flow, key=str)
    idx = {e: i for i, e in enumerate(edges)}
    vecs = [tuple(idx[e] for e in P) for P in paths]
    covers = [sum(1 << j for j, c in enumerate(cons) if contains(P, c)) for P in paths]
    full = (1 << len(cons)) - 1

    @lru_cache(maxsize=None)
    def rec(i, rem):
        if all(r == 0 for r in rem):
            return frozenset([0])
        if i == len(paths):
            return frozenset()
        out = set()
        for y in range(min(rem[k] for k in vecs[i]) + 1):
            r2 = list(rem)
            for k in vecs[i]:
                r2[k] -= y
            out |= {m | (covers[i] if y else 0) for m in rec(i + 1, tuple(r2))}
            if full in out:
                break
        return frozenset(out)

    return full in rec(0, tuple(flow[e] for e in edges))


def random_instance(rng):
    while True:
        n = rng.randint(3, 7)
        G = nx.DiGraph()
        nodes = ["s"] + [str(i) for i in range(n)] + ["t"]
        for i, u in enumerate(nodes):
            for v in nodes[i + 1:]:
                if not (u == "s" and v == "t") and rng.random() < 0.45:
                    G.add_edge(u, v)
        if "s" not in G or "t" not in G:
            continue
        paths = st_paths(G)
        if len(paths) < 2 or len(paths) > 30:
            continue
        gen = [rng.choice(paths) for _ in range(rng.randint(2, 5))]
        flow = Counter()
        for P in gen:
            w = rng.randint(1, 2)
            for e in P:
                flow[e] += w
        H = nx.DiGraph()
        H.add_edges_from(flow)
        cons = set()
        for P in gen + [rng.choice(st_paths(H)) for _ in range(rng.randint(0, 3))]:
            L = rng.randint(1, min(4, len(P)))
            i = rng.randint(0, len(P) - L)
            cons.add(tuple(P[i:i + L]))
        return H, dict(flow), sorted(cons)


def brute_mu(items):
    def compat(X, Y):
        return contains(X, Y) or contains(Y, X) or any(
            a[-L:] == b[:L] for a, b in ((X, Y), (Y, X)) for L in range(1, min(len(a), len(b)) + 1))
    mu = {}
    for e in {e for X in items for e in X}:
        js = [X for X in items if e in X]
        H = nx.Graph()
        H.add_nodes_from(range(len(js)))
        H.add_edges_from((i, j) for i in range(len(js)) for j in range(i + 1, len(js)) if not compat(js[i], js[j]))
        mu[e] = nx.max_weight_clique(H, weight=None)[1] if H.number_of_edges() else 1
    return mu


def graph(edges):
    G = nx.DiGraph()
    for u, v, f in edges:
        G.add_edge(u, v, flow=f)
    return G


# ---------------------------------------------------------------------------------------------- Theorem 1
@pytest.mark.parametrize("seed", range(40))
def test_feasibility_and_demands_vs_brute_force(seed):
    rng = random.Random(seed)
    for _ in range(5):
        G, flow, cons = random_instance(rng)
        inst = fs.FDSCInstance(G, flow, cons)
        assert inst.demands() == brute_mu(inst.items)
        assert inst.is_feasible() == exists_decomposition(flow, cons, st_paths(G))


def test_normalize_items():
    a, b, c = ("x", "y"), ("y", "z"), ("z", "w")
    assert fs.normalize_items([[a, b], [b], [a, b], [b, c], []]) == [(a, b), (b, c)]


def test_greedy_merge_longest_overlap():
    # Williams et al., Fig. 2: R3 extends the run of R2 (longer overlap), not that of R1
    e = [("a", "c"), ("b", "c"), ("c", "d"), ("d", "e"), ("e", "f")]
    R1, R2, R3 = (e[0], e[2]), (e[1], e[2], e[3]), (e[2], e[3], e[4])
    rank = {v: i for i, v in enumerate("abcdef")}
    items = [R1, R2, R3]
    runs = fs.greedy_merge(items, rank)
    assert sorted(map(sorted, runs)) == [[0], [1, 2]]


def test_flow_two_edge_with_two_incompatible_constraints():
    # an edge of flow 2 through which two incompatible constraints go: both units carry one each
    G = graph([("s", "p", 1), ("s", "q", 1), ("p", "u", 1), ("q", "u", 1), ("u", "v", 2), ("v", "c", 1),
               ("v", "d", 1), ("c", "t", 1), ("d", "t", 1)])
    cons = [[("p", "u"), ("u", "v")], [("q", "u"), ("u", "v"), ("v", "c")]]
    inst = fs.FDSCInstance(G, "flow", cons)
    assert inst.demands()[("u", "v")] == 2 and inst.is_feasible()
    # three pairwise-incompatible constraints through (u, v) (flow 2), and two through (v, c) (flow 1): infeasible
    inst3 = fs.FDSCInstance(G, "flow", cons + [[("u", "v"), ("v", "d")], [("p", "u"), ("u", "v"), ("v", "c")]])
    assert not inst3.is_feasible() and set(inst3.violations()) == {("u", "v"), ("v", "c")}




# ---------------------------------------------------------------------------------------------- bridge reduction
@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("method", ["greedy", "catfish"])
@pytest.mark.parametrize("reweight", [False, True])
def test_decomposition_is_valid(seed, method, reweight):
    rng = random.Random(100 + seed)
    for _ in range(5):
        G, flow, cons = random_instance(rng)
        inst = fs.FDSCInstance(G, flow, cons)
        if not inst.is_feasible():
            with pytest.raises(ValueError):
                inst.decomposition(method=method, reweight=reweight)
            continue
        dec = inst.decomposition(method=method, reweight=reweight)
        explained = Counter()
        for w, p in dec:
            assert w >= 1
            for e in zip(p[:-1], p[1:]):
                explained[e] += w
        assert dict(explained) == {e: f for e, f in flow.items() if f > 0}
        for R in cons:
            assert any(contains(tuple(zip(p[:-1], p[1:])), R) for _, p in dec)


def test_errors():
    G = graph([("s", "a", 1), ("a", "t", 1), ("s", "b", 1), ("b", "t", 1)])
    with pytest.raises(ValueError):
        fs.FDSCInstance(G, "flow", [[("s", "a"), ("b", "t")]])  # gap
    with pytest.raises(ValueError):
        fs.FDSCInstance(G, "flow", [[("s", "x")]])  # not an edge
    bad = graph([("s", "a", 2), ("a", "t", 1)])
    with pytest.raises(ValueError):
        fs.FDSCInstance(bad, "flow", [])  # not conserved
    zero = graph([("s", "a", 1), ("a", "t", 1), ("s", "b", 0), ("b", "t", 0)])
    assert not fs.FDSCInstance(zero, "flow", [[("s", "b")]]).is_feasible()


# ---------------------------------------------------------------------------------------------- MinFlowDecomp
EXAMPLE = [("s", "u1", 2), ("u1", "a", 1), ("u1", "b", 1), ("a", "u2", 1), ("b", "u2", 1), ("u2", "c", 1),
           ("u2", "d", 1), ("c", "u3", 1), ("d", "u3", 1), ("u3", "t", 2)]
CONS = [[("a", "u2"), ("u2", "c")]]


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("solver", SOLVERS)
def test_minflowdecomp_same_optimum_on_off(seed, solver):
    rng = random.Random(500 + seed)
    G0, flow, cons = random_instance(rng)
    G = nx.DiGraph()
    for e, f in flow.items():
        G.add_edge(*e, flow=f)
    cons = [list(c) for c in cons]
    so = {"threads": 1, "external_solver": solver, "tolerance": 1e-6}
    results = []
    for opts in ({"optimize_with_fdsc_heuristic": False}, {}, {"optimize_with_fdsc_heuristic": True}):
        m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=cons, optimization_options=opts,
                             solver_options=so)
        ok = m.solve()
        if ok:
            assert m.is_valid_solution()
            sol = m.get_solution()
            for R in cons:
                assert any(contains(tuple(zip(p[:-1], p[1:])), tuple(R)) for p in sol["paths"])
            results.append(len(sol["paths"]))
        else:
            results.append(None)
    assert len(set(results)) == 1
    feasible = fs.FDSCInstance(G, "flow", cons).is_feasible()
    assert (results[0] is not None) == feasible


@pytest.mark.parametrize("solver", SOLVERS)
def test_minflowdecomp_heuristic_upper_bound(solver):
    G = graph(EXAMPLE)
    so = {"threads": 1, "external_solver": solver, "tolerance": 1e-6}
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=CONS, solver_options=so)
    assert m.solve() and m.is_valid_solution()
    stats = m.solve_statistics
    assert stats["fdsc_heuristic"] == "on" and stats["fdsc_heuristic_status"] == "ok"
    assert stats["upper_bound_accepted"] == "fdsc_heuristic"
    assert isinstance(m.fd_model, fs.FDSCHeuristicModel)
    assert len(m.get_solution()["paths"]) == 2
    off = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=CONS, solver_options=so,
                           optimization_options={"optimize_with_fdsc_heuristic": False})
    assert off.solve() and len(off.get_solution()["paths"]) == 2
    assert off.solve_statistics["fdsc_heuristic"] == "off: optimize_with_fdsc_heuristic = False"
    assert "upper_bound_accepted" not in off.solve_statistics


def test_heuristic_model_rejects_invalid_decompositions():
    G = graph(EXAMPLE)
    model = fs.FDSCHeuristicModel(G, "flow", CONS)
    assert model.solve() and model.is_valid_solution()
    a, b = ["s", "u1", "a", "u2", "c", "u3", "t"], ["s", "u1", "b", "u2", "d", "u3", "t"]
    assert model._is_valid_decomposition({"paths": [a, b], "weights": [1, 1]})
    # the constraint is not covered
    assert not model._is_valid_decomposition({"paths": [["s", "u1", "a", "u2", "d", "u3", "t"],
                                                         ["s", "u1", "b", "u2", "c", "u3", "t"]], "weights": [1, 1]})
    # the flow is not explained
    assert not model._is_valid_decomposition({"paths": [a, b], "weights": [1, 2]})
    assert not model._is_valid_decomposition({"paths": [a], "weights": [1]})


def test_gates_and_options():
    G = graph(EXAMPLE)

    def decision(**kwargs):
        options = kwargs.pop("optimization_options", {})
        m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=kwargs.pop("weight_type", int),
                             optimization_options=options, solver_options={"external_solver": "highs"}, **kwargs)
        if m.solve():  # (with minimum weight 2 there is no decomposition of this flow)
            assert m.is_valid_solution()
        return m._bounds_statistics["fdsc_heuristic"]
    assert decision(subpath_constraints=CONS) == "on"
    assert decision(subpath_constraints=CONS, optimization_options={"optimize_with_fdsc_heuristic": True}) == "on"
    assert decision() == "off: no subpath constraints"
    assert decision(subpath_constraints=CONS, weight_type=float) == "off: weight_type is not int"
    assert decision(subpath_constraints=CONS, subpath_constraints_coverage=0.5).startswith("off: partial coverage")
    assert decision(subpath_constraints=CONS, subpath_constraints_min_weight=2).startswith("off: partial coverage")
    assert decision(subpath_constraints=CONS, subpath_constraints_coverage_length=1, length_attr="length") == "on"
    G[("u2")][("c")]["length"] = 0
    assert decision(subpath_constraints=CONS, subpath_constraints_coverage_length=1,
                    length_attr="length").startswith("off: partial coverage")
    assert decision(subpath_constraints=CONS, elements_to_ignore=[("s", "u1")]) == "off: ignored edges"
    assert decision(subpath_constraints=[[("a", "u2"), ("c", "u3")]]).startswith("off: the subpath constraint")
    with pytest.raises(ValueError):
        decision(subpath_constraints=CONS, optimization_options={"optimize_with_fdsc_heuristic": "yes"})
    for key in ("optimize_with_fdsc_heuristic", "fdsc_heuristic_time_limit"):
        assert key in optimizationoptions.OPTIMIZATION_OPTIONS


@pytest.fixture(autouse=True)
def _without_affine_decomposition(monkeypatch):
    # These tests inspect the loop over k of MinFlowDecomp, which the route-exchange decomposition (default on for
    # small integer instances, solved before the loop) would bypass; it is tested in test_affine_decomposition.py
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_affine_decomposition", False)

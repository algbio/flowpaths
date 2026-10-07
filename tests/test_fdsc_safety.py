"""
Flow decomposition with subpath constraints (flowpaths/utils/fdscsafety.py, notes/37): exact feasibility (Theorem 1),
the bridge reduction, FDSC-safe paths (avoid-and-test on the product graph, two-finger scan), the model options
`optimize_with_fdsc_safe_paths` (kFlowDecomp / MinFlowDecomp) and `optimize_with_fdsc_heuristic` (MinFlowDecomp), and
the exact multiplicities of `constraintflow`. Brute force: enumeration of all integer decompositions of small flows.
"""
import random
from collections import Counter
from functools import lru_cache

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import constraintflow
from flowpaths.utils import fdscsafety as fs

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
    P = [("p", "u"), ("u", "v"), ("v", "d")]
    assert inst.excess(P) <= 0  # not flow-safe
    assert inst.is_safe(P) is True  # but FDSC-safe
    # three pairwise-incompatible constraints through (u, v) (flow 2), and two through (v, c) (flow 1): infeasible
    inst3 = fs.FDSCInstance(G, "flow", cons + [[("u", "v"), ("v", "d")], [("p", "u"), ("u", "v"), ("v", "c")]])
    assert not inst3.is_feasible() and set(inst3.violations()) == {("u", "v"), ("v", "c")}


def test_two_bubbles_complementary_path():
    # one constraint a -> c makes the complementary path b -> d safe, although no constraint touches it
    G = graph([("s", "u1", 2), ("u1", "a", 1), ("u1", "b", 1), ("a", "u2", 1), ("b", "u2", 1), ("u2", "c", 1),
               ("u2", "d", 1), ("c", "u3", 1), ("d", "u3", 1), ("u3", "t", 2)])
    inst = fs.FDSCInstance(G, "flow", [[("a", "u2"), ("u2", "c")]])
    P = [("u1", "b"), ("b", "u2"), ("u2", "d"), ("d", "u3")]
    assert inst.excess(P) <= 0 and inst.is_safe(P)
    safe = inst.maximal_safe_paths()
    assert sorted(map(len, safe)) == [6, 6]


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


# ---------------------------------------------------------------------------------------------- safety
@pytest.mark.parametrize("seed", range(30))
def test_safety_vs_brute_force(seed):
    rng = random.Random(1000 + seed)
    for _ in range(3):
        G, flow, cons = random_instance(rng)
        paths = st_paths(G)
        inst = fs.FDSCInstance(G, flow, cons)
        if not exists_decomposition(flow, cons, paths):
            assert inst.is_safe(paths[0][:1]) is None
            assert inst.maximal_safe_paths() is None
            continue
        subs = sorted({P[i:j] for P in paths for i in range(len(P)) for j in range(i + 1, len(P) + 1)})
        safe = {P for P in subs if not exists_decomposition(flow, cons, paths, avoid=P)}
        for P in subs:
            for mode in ("exact", "auto", "relaxation"):
                r = inst.is_safe(list(P), mode=mode)
                assert (r == (P in safe)) if mode != "relaxation" else (not r or P in safe)
                if len(P) >= 2 and P[:-1] in safe:
                    r = inst.is_safe(list(P), prefix_safe=True, mode=mode)
                    assert (r == (P in safe)) if mode != "relaxation" else (not r or P in safe)
        maximal = {tuple(P) for P in fs.normalize_items(safe)}
        for mode in ("exact", "auto"):
            assert {tuple(map(tuple, P)) for P in inst.maximal_safe_paths(mode=mode)} == maximal


def test_two_lifts_neither_uniform_choice():
    # P = 0 -> 1 -> t: the unit of 0 -> 1 must leave 1 by 1 -> 2; the two incompatible constraints out of 1 need both
    # units of 1 -> 2, so exactly one of them follows 0 -> 1 (its "on" lift): P is not safe, but neither all-on nor
    # all-off lifts certify it (notes/37, Example 3)
    G = graph([("s", "1", 2), ("1", "t", 1), ("s", "0", 1), ("0", "1", 1), ("1", "2", 2), ("2", "t", 1), ("2", "3", 1),
               ("3", "t", 1)])
    cons = [[("s", "0"), ("0", "1")], [("1", "2"), ("2", "t")], [("1", "2"), ("2", "3")]]
    inst = fs.FDSCInstance(G, "flow", cons)
    P = [("0", "1"), ("1", "t")]
    assert inst.is_safe(P, prefix_safe=True, mode="exact") is False
    assert inst.stats["tests_two_lift_enumerated_unsafe"] == 1
    paths = st_paths(G)
    assert exists_decomposition(inst.flow, [tuple(c) for c in cons], paths, avoid=tuple(P))


def test_two_lifts_relaxation_misses():
    # the suffix relaxation forgets that the two constraints out of 0 diverge (they share 3 -> t): it does not prove
    # safety, the enumeration does (notes/37, Example 4)
    G = graph([("s", "0", 3), ("0", "1", 2), ("1", "2", 1), ("2", "3", 2), ("3", "t", 2), ("0", "2", 1), ("3", "4", 1),
               ("4", "t", 1), ("1", "3", 1)])
    cons = [[("s", "0")], [("0", "1"), ("1", "3"), ("3", "t")], [("0", "2"), ("2", "3"), ("3", "t")]]
    inst = fs.FDSCInstance(G, "flow", cons)
    P = [("s", "0"), ("0", "1"), ("1", "2"), ("2", "3"), ("3", "4")]
    assert inst.is_safe(P[:-1], mode="exact") is True
    assert inst.is_safe(P, prefix_safe=True, mode="relaxation") is False
    assert inst.is_safe(P, prefix_safe=True, mode="exact") is True
    assert inst.is_safe(P, prefix_safe=True, mode="auto") is True
    assert not exists_decomposition(inst.flow, [tuple(c) for c in cons], st_paths(G), avoid=tuple(P))


def test_auto_mode_undecided_is_sound():
    G = graph([("s", "0", 3), ("0", "1", 2), ("1", "2", 1), ("2", "3", 2), ("3", "t", 2), ("0", "2", 1), ("3", "4", 1),
               ("4", "t", 1), ("1", "3", 1)])
    cons = [[("s", "0")], [("0", "1"), ("1", "3"), ("3", "t")], [("0", "2"), ("2", "3"), ("3", "t")]]
    inst = fs.FDSCInstance(G, "flow", cons, max_enumeration=0)
    P = [("s", "0"), ("0", "1"), ("1", "2"), ("2", "3"), ("3", "4")]
    assert inst.is_safe(P, prefix_safe=True, mode="auto") is False  # not proved: reported not safe (sound)
    assert inst.stats["tests_two_lift_undecided"] == 1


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


# ---------------------------------------------------------------------------------------------- models
EXAMPLE = [("s", "u1", 2), ("u1", "a", 1), ("u1", "b", 1), ("a", "u2", 1), ("b", "u2", 1), ("u2", "c", 1),
           ("u2", "d", 1), ("c", "u3", 1), ("d", "u3", 1), ("u3", "t", 2)]


@pytest.mark.parametrize("solver", SOLVERS)
def test_kflowdecomp_option(solver):
    G = graph(EXAMPLE)
    cons = [[("a", "u2"), ("u2", "c")]]
    so = {"threads": 1, "external_solver": solver}
    base = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int, subpath_constraints=cons,
                          optimization_options={"optimize_with_greedy": False}, solver_options=so)
    base.solve()
    m = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int, subpath_constraints=cons,
                       optimization_options={"optimize_with_greedy": False, "optimize_with_fdsc_safe_paths": True},
                       solver_options=so)
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    st = m.solve_statistics
    assert st["fdsc_safe_paths_status"] == "done" and st["fdsc_safe_paths_num"] == 2
    assert "optimize_with_fdsc_safe_paths" in st["optimizations_applied"]
    assert st["edge_variables=1"] > base.solve_statistics["edge_variables=1"]


def test_option_skips():
    G = graph(EXAMPLE)
    cons = [[("a", "u2"), ("u2", "c")]]
    opts = {"optimize_with_greedy": False, "optimize_with_fdsc_safe_paths": True}
    m = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=float, subpath_constraints=cons, optimization_options=opts)
    assert m.solve_statistics["fdsc_safe_paths_status"] == "skipped: not integer weights"
    m = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int, subpath_constraints=cons,
                       subpath_constraints_coverage=0.5, optimization_options=opts)
    assert m.solve_statistics["fdsc_safe_paths_status"] == "skipped: partial coverage of the constraints"
    m = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int, subpath_constraints=[[("a", "u2"), ("c", "u3")]],
                       optimization_options=opts)
    assert m.solve_statistics["fdsc_safe_paths_status"] == "skipped: gapped subpath constraints"
    with pytest.raises(ValueError):
        fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int, subpath_constraints=cons,
                       optimization_options={**opts, "fdsc_safe_paths_mode": "bogus"})


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("solver", SOLVERS)
def test_minflowdecomp_options_same_optimum(seed, solver):
    rng = random.Random(500 + seed)
    G0, flow, cons = random_instance(rng)
    G = nx.DiGraph()
    for e, f in flow.items():
        G.add_edge(*e, flow=f)
    cons = [list(c) for c in cons]
    so = {"threads": 1, "external_solver": solver}
    results = []
    for opts in ({}, {"optimize_with_fdsc_safe_paths": True}, {"optimize_with_fdsc_heuristic": True},
                 {"mode": "auto", "optimize_with_fdsc_safe_paths": True, "optimize_with_fdsc_heuristic": True}):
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


def test_minflowdecomp_heuristic_upper_bound():
    G = graph(EXAMPLE)
    cons = [[("a", "u2"), ("u2", "c")]]
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=cons,
                         optimization_options={"optimize_with_greedy": False, "optimize_with_fdsc_heuristic": True})
    assert m.solve()
    assert m._bounds_statistics["fdsc_heuristic_status"] == "ok"
    assert type(m.fd_model).__name__ == "_GivenDecomposition"
    assert len(m.get_solution()["paths"]) == 2
    with pytest.raises(ValueError):
        fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=cons,
                         optimization_options={"optimize_with_greedy": False, "optimize_with_fdsc_heuristic": True,
                                               "fdsc_heuristic_method": "bogus"}).solve()


# ---------------------------------------------------------------------------------------------- constraintflow
def test_constraintflow_exact_multiplicities_many_constraints():
    # 30 pairwise-incompatible constraints through one edge (30 in-edges x 1): the multiplicity is exact (30), also
    # above the 24 constraints of the exact clique; one compatible chain adds nothing
    G = nx.DiGraph()
    cons = []
    for i in range(30):
        G.add_edge(f"p{i}", "u", flow=1)
        G.add_edge(f"s{i}", f"p{i}", flow=1)
        cons.append([(f"p{i}", "u"), ("u", "v")])
    G.add_edge("u", "v", flow=30)
    G.add_edge("v", "t", flow=30)
    cons.append([("u", "v"), ("v", "t")])
    stats = {}
    mult = constraintflow.edge_multiplicities(G, cons, stats)
    assert mult[("u", "v")] == 30 and stats["constraint_flow_multiplicities"] == "exact (greedy merge)"
    assert not constraintflow.constraint_flow_is_infeasible(G, "flow", [], cons, 1, {})
    G["u"]["v"]["flow"] = 29
    G["v"]["t"]["flow"] = 29
    G["s0"]["p0"]["flow"] = 0
    G["p0"]["u"]["flow"] = 0
    assert constraintflow.constraint_flow_is_infeasible(G, "flow", [], cons, 1, {})


def test_constraintflow_gapped_uses_cliques():
    G = graph([("s", "a", 1), ("a", "b", 1), ("b", "t", 1), ("a", "c", 0), ("c", "b", 0)])
    stats = {}
    constraintflow.edge_multiplicities(G, [[("s", "a"), ("b", "t")]], stats)
    assert stats["constraint_flow_multiplicities"] == "clique"


@pytest.mark.parametrize("seed", range(10))
def test_constraintflow_exact_equals_theorem(seed):
    rng = random.Random(900 + seed)
    for _ in range(5):
        G0, flow, cons = random_instance(rng)
        G = nx.DiGraph()
        for e, f in flow.items():
            G.add_edge(*e, flow=f)
        infeasible = constraintflow.constraint_flow_is_infeasible(G, "flow", [], [list(c) for c in cons], 1, {})
        assert infeasible == (not exists_decomposition(flow, cons, st_paths(G)))


def test_auto_rule_fdsc_heuristic():
    G = graph(EXAMPLE)
    cons = [[("a", "u2"), ("u2", "c")]]

    def rule(model):
        return next(r for r in model.solve_statistics["auto_mode"]["rules"] if r["rule"] == "fdsc_heuristic")
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=cons, optimization_options={"mode": "auto"})
    assert rule(m)["fired"] and m.optimization_options["optimize_with_fdsc_heuristic"] is True
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={"mode": "auto"})
    assert not rule(m)["fired"]
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float, subpath_constraints=cons, optimization_options={"mode": "auto"})
    assert not rule(m)["fired"]
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=[[("a", "u2"), ("c", "u3")]],
                         optimization_options={"mode": "auto"})
    assert not rule(m)["fired"]
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=cons,
                         optimization_options={"mode": "auto", "optimize_with_fdsc_heuristic": False})
    assert rule(m)["reason"].startswith("overridden by the user")

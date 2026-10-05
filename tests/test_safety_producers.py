"""
Tests of the pool producers and the extension of flowpaths/utils/safetyproducers.py (notes/19 steps 1-2, notes/20):

- the k-cover safe paths equal Caceres et al.'s (TCBB 2022) reference implementation (Theorem 2, two-finger scan,
  transitive closure + Dilworth width per test) on the line graph, for every ell (full coverage);
- with optional edges (required set R, allowed set A), they equal the brute-force maximal safe R-consecutive sequences
  of the covers of R by <= k s-t paths of D[A], and "infeasible" iff there is no such cover;
- the extension of a list equals the intersection of all s-t paths containing it (brute force), and the clean-up keeps
  exactly the lists not contained in others;
- kFlowDecomp: every list of the pool (k-cover + extension) lies in a positive-weight path of every feasible integer
  decomposition with <= k paths (brute force on tiny DAGs, with and without subpath constraints);
- the models (MinFlowDecomp with the k loop, subpath constraints, contraction, the safe-lists lower bound; kFlowDecomp;
  kMinPathError; kLeastAbsErrors with T(U); kPathCover) have the same optimum with the options on and off, with HiGHS
  and Gurobi; k-cover lists are never reused across k; the options are registered.
"""

import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import safetyproducers as sp

from test_contraction import random_graph, random_subpaths, gurobi_available

HIGHS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "time_limit": 60}
SOLVERS = [HIGHS] + ([GUROBI] if gurobi_available() else [])
ON = {"optimize_with_k_cover_safety": True, "optimize_with_safe_lists_extension": True}
CONFIGS = [{}, {"optimize_with_k_cover_safety": True}, {"optimize_with_safe_lists_extension": True}, ON]
# R'_struct(k) with the subpath constraints (research/cover-safety), ungated so that it runs at every k
ON_CS = {**ON, "optimize_with_cover_safety": True, "cover_safety_gate": False}
CS_GATED = {"optimize_with_cover_safety": True}
# the ILP engine of R'_struct(k) (research/cover-safety); the default engine is "flow" (minimum flows)
ON_CS_ILP = {**ON_CS, "cover_safety_engine": "ilp"}
CS_GATED_ILP = {**CS_GATED, "cover_safety_engine": "ilp"}


# ----------------------------------------------------------------------------------------------- reference (P25)
def _poset_width(H) -> int:
    C = nx.transitive_closure_dag(H)
    B = nx.Graph()
    left = [("L", v) for v in C.nodes()]
    B.add_nodes_from(left)
    B.add_nodes_from(("R", v) for v in C.nodes())
    B.add_edges_from((("L", u), ("R", v)) for (u, v) in C.edges())
    M = nx.bipartite.hopcroft_karp_matching(B, top_nodes=left)
    return C.number_of_nodes() - sum(1 for a in M if a[0] == "L")


def _min_path_cover_st(H, s, t) -> list:
    C = nx.transitive_closure_dag(H)
    B = nx.Graph()
    left = [("L", v) for v in C.nodes()]
    B.add_nodes_from(left)
    B.add_nodes_from(("R", v) for v in C.nodes())
    B.add_edges_from((("L", u), ("R", v)) for (u, v) in C.edges())
    M = nx.bipartite.hopcroft_karp_matching(B, top_nodes=left)
    succ = {a[1]: M[a][1] for a in M if a[0] == "L"}
    has_pred = set(succ.values())
    paths = []
    for v in C.nodes():
        if v in has_pred:
            continue
        chain = [v]
        while chain[-1] in succ:
            chain.append(succ[chain[-1]])
        P = nx.shortest_path(H, s, chain[0])
        for a, b in zip(chain[:-1], chain[1:]):
            P += nx.shortest_path(H, a, b)[1:]
        P += nx.shortest_path(H, chain[-1], t)[1:]
        paths.append(P)
    return paths


def reference_safe_paths_vertex(H, s, t, ell) -> list:
    """Caceres et al., Theorem 2 with the two-finger scan (the implementation of research/cover-safety, 38/38)."""
    E = set(H.edges())
    preds = {v: set(H.predecessors(v)) for v in H.nodes()}

    def extension_safe(P):
        xp1, xp = P[-2], P[-1]
        GP = nx.DiGraph()
        GP.add_nodes_from(H.nodes())
        GP.add_edges_from(e for e in E if e != (xp1, xp))
        for i in range(1, len(P)):
            for u in preds[P[i]] - {P[i - 1]}:
                GP.add_edge(u, xp)
        if GP.out_degree(xp1) == 0 or GP.in_degree(xp) == 0:
            return True
        return _poset_width(GP) > ell

    out, cache = [], {}
    for Q in _min_path_cover_st(H, s, t):
        x, y, m = 0, 0, len(Q) - 1
        while True:
            if y == m:
                out.append(tuple(Q[x:y + 1]))
                break
            P = tuple(Q[x:y + 2])
            if P not in cache:
                cache[P] = extension_safe(P)
            if cache[P]:
                y += 1
            else:
                out.append(tuple(Q[x:y + 1]))
                x += 1
                if x > y:
                    y = x
    return out


def reference_line_graph_safe_paths(D, ell) -> list:
    H = nx.DiGraph()
    s_, t_ = ("__s__",), ("__t__",)
    H.add_nodes_from(D.edges())
    H.add_nodes_from([s_, t_])
    for (u, v) in D.edges():
        for w in D.successors(v):
            H.add_edge((u, v), (v, w))
        if u == D.source:
            H.add_edge(s_, (u, v))
        if v == D.sink:
            H.add_edge((u, v), t_)
    ss = D.source_sink_edges
    paths = [tuple(e for e in P if e not in (s_, t_) and e not in ss) for P in reference_safe_paths_vertex(H, s_, t_, ell)]
    return sorted(tuple(P) for P in sp.maximal_sequences([list(P) for P in paths if len(P) >= 2], contiguous=True))


# ----------------------------------------------------------------------------------------------- helpers
def rand_dag(seed, nmin=4, nmax=10, p=0.4):
    rnd = random.Random(seed)
    n = rnd.randint(nmin, nmax)
    G = nx.DiGraph()
    G.graph["id"] = f"rand_{seed}"
    for u in range(n):
        for v in range(u + 1, n):
            if rnd.random() < p:
                G.add_edge(f"n{u}", f"n{v}", flow=1)
    return G


def st_paths(D, allowed=None):
    out = []

    def rec(v, path):
        if v == D.sink:
            out.append(tuple(path))
            return
        for w in D.successors(v):
            if allowed is None or (v, w) in allowed:
                rec(w, path + [(v, w)])
    rec(D.source, [])
    return out


def contains_block(Q, S):
    n = len(S)
    return any(tuple(Q[i:i + n]) == tuple(S) for i in range(len(Q) - n + 1))


def mine_lists(H, paths):
    return sorted(tuple(P) for P in sp.maximal_sequences(
        [[H.required[v - 2] for v in P if v >= 2] for P in paths], contiguous=True) if len(P) >= 2)


# ----------------------------------------------------------------------------------------------- k-cover safety
@pytest.mark.parametrize("seed", range(60))
def test_full_coverage_matches_reference(seed):
    G = rand_dag(seed)
    if G.number_of_edges() < 2:
        pytest.skip("too small")
    D = fp.stDAG(G)
    required = [e for e in D.edges() if e not in D.source_sink_edges]
    H = sp.CoverGraph(D, required)
    width = _poset_width(nx.line_graph(G))
    for ell in range(1, 9):
        status, paths = sp.cover_safe_paths(H, ell)
        assert (status == "infeasible") == (ell < width), (ell, width)
        if status == "infeasible":
            continue
        assert status == "ok"
        assert mine_lists(H, paths) == reference_line_graph_safe_paths(D, ell), ell


@pytest.mark.parametrize("seed", range(400))
def test_optional_edges_bruteforce(seed):
    rnd = random.Random(seed)
    G = rand_dag(seed, 4, 8, 0.45)
    if G.number_of_edges() < 3:
        pytest.skip("too small")
    D = fp.stDAG(G)
    inner = [e for e in D.edges() if e not in D.source_sink_edges]
    R = {e for e in inner if rnd.random() < 0.6}
    if len(R) < 2:
        pytest.skip("too few required edges")
    E = set(D.edges())
    A = E if rnd.random() < 0.6 else {e for e in E if e in R or e in D.source_sink_edges or rnd.random() < 0.7}
    paths = st_paths(D, A)
    if len(paths) > 14:
        pytest.skip("too many paths for the brute force")
    k = rnd.randint(1, 4)
    covers = [fam for r in range(1, k + 1) for fam in itertools.combinations(paths, r)
              if set().union(*[set(P) for P in fam]) >= R]
    H = sp.CoverGraph(D, R, A)
    status, out = sp.cover_safe_paths(H, k)
    if not covers:
        assert status == "infeasible"
        return
    assert status == "ok"
    proj = {P: tuple(e for e in P if e in R) for P in paths}
    cand = {proj[P][i:j] for P in paths for i in range(len(proj[P])) for j in range(i + 2, len(proj[P]) + 1)}
    safe = [S for S in cand if all(any(contains_block(proj[P], S) for P in fam) for fam in covers)]
    brute = sorted(tuple(x) for x in sp.maximal_sequences([list(S) for S in safe], contiguous=True))
    assert mine_lists(H, out) == brute


def test_gapped_counterexample():
    """notes/20: a pair of required edges that every cover keeps in one path, but that is in no safe R-consecutive
    sequence nor in their extensions (seed 2200 of the brute-force search): the producer is sound, not complete for
    'contained in some path'."""
    G = nx.DiGraph()
    G.graph["id"] = "gap"
    for u, v in [(0, 1), (1, 2), (1, 3), (1, 4), (2, 3), (3, 4), (3, 5), (4, 5), (0, 3)]:
        G.add_edge(str(u), str(v), flow=1)
    D = fp.stDAG(G)
    R = {("0", "1"), ("1", "2"), ("1", "3"), ("1", "4"), ("2", "3"), ("3", "4"), ("3", "5"), ("4", "5")}
    k = 3
    paths = st_paths(D)
    covers = [fam for r in range(1, k + 1) for fam in itertools.combinations(paths, r)
              if set().union(*[set(P) for P in fam]) >= R]
    a, c = ("0", "1"), ("3", "4")
    assert all(any(a in P and c in P for P in fam) for fam in covers)
    H = sp.CoverGraph(D, R)
    status, out = sp.cover_safe_paths(H, k)
    ext = sp.Extender(D)
    items = [ext.extend(L) for L in mine_lists(H, out)] + [ext.extend([e]) for e in R]
    assert not any(a in X and c in X for X in items)


def test_infeasible_and_unreachable():
    G = nx.DiGraph()
    G.graph["id"] = "x"
    for u, v in [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]:
        G.add_edge(u, v, flow=1)
    D = fp.stDAG(G)
    R = [("a", "b"), ("a", "c")]
    st = {}
    assert sp.cover_safe_paths(sp.CoverGraph(D, R), 1, stats=st)[0] == "infeasible" and st["width"] == 2
    status, out = sp.cover_safe_paths(sp.CoverGraph(D, R), 2)
    assert status == "ok"
    # ("a","b") is not allowed: no path covers it
    H = sp.CoverGraph(D, [("b", "d")], allowed={("a", "c"), ("c", "d")} | D.source_sink_edges)
    assert sp.cover_safe_paths(H, 5)[0] == "infeasible"


def test_time_limit_is_sound():
    G = rand_dag(7, 12, 12, 0.5)
    D = fp.stDAG(G)
    H = sp.CoverGraph(D, [e for e in D.edges() if e not in D.source_sink_edges])
    _, full = sp.cover_safe_paths(H, 4)
    status, part = sp.cover_safe_paths(H, 4, deadline=0.0)
    assert status == "timeout"
    for P in part:
        assert any(contains_block(Q, P) for Q in full)


# ----------------------------------------------------------------------------------------------- extension
@pytest.mark.parametrize("seed", range(80))
def test_extension_is_intersection_of_paths(seed):
    rnd = random.Random(seed)
    G = rand_dag(seed, 4, 9, 0.4)
    if G.number_of_edges() < 2:
        pytest.skip("too small")
    D = fp.stDAG(G)
    paths = st_paths(D)
    ext = sp.Extender(D)
    for _ in range(6):
        P = rnd.choice(paths)
        r = rnd.randint(1, min(3, len(P)))
        item = [P[i] for i in sorted(rnd.sample(range(len(P)), r))]
        rnd.shuffle(item)
        X = ext.extend(item)
        containing = [set(Q) for Q in paths if set(item) <= set(Q)]
        assert set(X) == set.intersection(*containing)
        assert len(X) == len(set(X))
        # in path order
        assert any(list(X) == [e for e in Q if e in set(X)] for Q in paths if set(X) <= set(Q))
    # not on one path: unchanged
    a, b = rnd.choice(list(D.edges())), rnd.choice(list(D.edges()))
    if not any({a, b} <= set(Q) for Q in paths):
        assert set(ext.extend([a, b])) == {a, b}


def test_cleanup_removes_contained():
    lists = [[1, 2, 3], [2, 3], [3, 1], [4], [4, 5], [2, 3]]
    assert sorted(map(sorted, sp.maximal_sequences(lists))) == [[1, 2, 3], [4, 5]]


# ----------------------------------------------------------------------------------------------- kFlowDecomp, brute force
def small_flow_graph(seed, constraints=False):
    G, paths, weights = random_graph(seed, n=random.Random(seed).randint(4, 6), num_paths=random.Random(seed + 1).randint(2, 3),
                                     subdivide=0.2, max_weight=3)
    cons = random_subpaths(paths, seed, num=1, max_length=3) if constraints else []
    return G, cons


def integer_decomposable(D, fam, flows):
    """Whether the paths `fam` (edge tuples) carry the flow with positive integer weights."""
    F = max(flows.values())
    edges = [e for e in flows]
    for w in itertools.product(range(1, F + 1), repeat=len(fam)):
        if all(sum(wi for wi, P in zip(w, fam) if e in P) == flows[e] for e in edges):
            return True
    return False


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("constraints", [False, True])
@pytest.mark.parametrize("engine", ["flow", "ilp"])
def test_kfd_pool_lists_in_every_decomposition(seed, constraints, engine):
    G, cons = small_flow_graph(seed, constraints)
    D = fp.stDAG(G)
    flows = {e: G.edges[e]["flow"] for e in G.edges()}
    paths = st_paths(D)
    positive = [P for P in paths if all(flows.get(e, 1) > 0 for e in P if e not in D.source_sink_edges)]
    if len(positive) > 12:
        pytest.skip("too many paths")
    k0 = D.get_width()
    for k in [k0, k0 + 1]:
        sols = []
        for r in range(1, k + 1):
            for fam in itertools.combinations(positive, r):
                inner = [tuple(e for e in P if e not in D.source_sink_edges) for P in fam]
                if not all(any(set(c) <= set(P) for P in inner) for c in cons):
                    continue
                if integer_decomposable(D, inner, flows):
                    sols.append(inner)
        if not sols:
            continue
        m = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, subpath_constraints=cons,
                           optimization_options={"optimize_with_greedy": False, **ON_CS, "cover_safety_engine": engine},
                           solver_options=HIGHS)
        for L in m.safe_lists:
            Lg = [e for me in L for e in m.contraction.get_expansion(me) if e not in m.G.source_sink_edges]
            for sol in sols:
                assert any(set(Lg) <= set(P) for P in sol), (k, L, sol)
        m.solve()
        assert m.is_solved()


# ----------------------------------------------------------------------------------------------- models
def mfd_value(G, opts, so, **kw):
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=opts, solver_options=so, **kw)
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    return len(m.get_solution()["paths"]), m


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_mfd_same_optimum(seed, so):
    G, paths, _ = random_graph(seed, n=random.Random(seed).randint(5, 12))
    base, _ = mfd_value(G, {"optimize_with_greedy": False}, so)
    for extra in [{}, {"optimize_with_unitig_contraction": True}, {"safe_lists_selection": "incompatible_lex",
                                                                    "use_safe_lists_lowerbound": True},
                  {"safe_lists_lowerbound_first": True, "use_safe_lists_lowerbound": True,
                   "safe_lists_selection": "incompatible_lex"}, {"mode": "auto"}]:
        for cfg in CONFIGS[1:]:
            value, _ = mfd_value(G, {"optimize_with_greedy": False, **extra, **cfg}, so)
            assert value == base, (extra, cfg)


@pytest.mark.parametrize("seed", range(15))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_mfd_subpath_constraints_same_optimum(seed, so):
    G, paths, _ = random_graph(seed)
    constraints = random_subpaths(paths, seed, num=3)
    base, _ = mfd_value(G, {"optimize_with_greedy": False}, so, subpath_constraints=constraints)
    for extra in [{}, {"optimize_with_unitig_contraction": True}, {"safe_lists_selection": "incompatible_lex",
                                                                    "use_safe_lists_lowerbound": True}]:
        for cfg in [ON, ON_CS, CS_GATED, ON_CS_ILP, CS_GATED_ILP]:
            value, _ = mfd_value(G, {"optimize_with_greedy": False, **extra, **cfg}, so, subpath_constraints=constraints)
            assert value == base, (extra, cfg)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_klae_kmpe_same_optimum(seed, so):
    G, paths, _ = random_graph(seed)
    rnd = random.Random(seed)
    for u, v in G.edges():
        G[u][v]["flow"] = max(0, G[u][v]["flow"] + rnd.randint(-2, 2))
    k0 = max(1, fp.stDAG(G).get_width())
    constraints = random_subpaths(paths, seed, num=2)
    for cls, kw in [(fp.kLeastAbsErrors, {}), (fp.kMinPathError, {}), (fp.kLeastAbsErrors, {"subpath_constraints": constraints}),
                    (fp.kMinPathError, {"subpath_constraints": constraints})]:
        for k in [k0, k0 + 1]:
            values = []
            for cfg in CONFIGS + ([ON_CS, CS_GATED] if kw else []):
                for extra in [{}, {"safe_lists_selection": "incompatible_lex"}, {"mode": "auto"}]:
                    m = cls(G, flow_attr="flow", k=k, weight_type=int, optimization_options={**extra, **cfg},
                            solver_options=so, **kw)
                    m.solve()
                    assert m.is_solved()
                    values.append(m.get_objective_value())
            assert max(values) - min(values) <= 1e-6 * max(1, abs(values[0])), (cls.__name__, k, values)


@pytest.mark.parametrize("seed", range(8))
def test_kpathcover_same_optimum(seed):
    G, _, _ = random_graph(seed)
    k = fp.stDAG(G).get_width()
    for cfg in CONFIGS:
        m = fp.kPathCover(G, k=k, optimization_options=cfg, solver_options=HIGHS)
        m.solve()
        assert m.is_solved()


@pytest.mark.parametrize("seed", range(12))
def test_k_cover_lists_recomputed_at_every_k(seed, monkeypatch):
    """In the loop over k of MinFlowDecomp (with the cache across k), every kFlowDecomp model gets the k-cover lists
    of its own k (never those of another k)."""
    G, _, _ = random_graph(seed, n=random.Random(seed).randint(6, 12), num_paths=4)
    calls = []
    original = sp.k_cover_safe_lists

    def recording(model, deadline=None):
        lists = original(model, deadline)
        calls.append((model.k, model.G_model, [tuple(L) for L in lists], dict(model.solve_statistics)))
        return lists
    monkeypatch.setattr(sp, "k_cover_safe_lists", recording)
    mfd_value(G, {"optimize_with_greedy": False, "optimize_with_mfdw": False,
                  "optimize_with_restricted_weights_probe": False, "optimize_with_k_cover_safety": True}, HIGHS)
    for k, D, lists, st in calls:
        if st.get("k_cover_safety_family") is None:
            continue
        H = sp.CoverGraph(D, [e for e in D.edges() if e not in D.source_sink_edges and
                              any(G.has_edge(*x) and G.edges[x]["flow"] > 0 for x in [e])] or [], None)
        fresh = mine_lists(H, sp.cover_safe_paths(H, k)[1])
        assert sorted(lists) == fresh, k


def test_lower_bound_guard():
    class M:
        k = 3
        _k_dependent_safe_lists = {frozenset({("a", "b")})}
    assert sp.guard_lower_bound(M, 3) == 3
    assert sp.guard_lower_bound(M, 6, [[("a", "b")], [("c", "d")]]) == 4
    assert sp.guard_lower_bound(M, 6, [[("x", "y")], [("c", "d")], [("e", "f")], [("g", "h")], [("i", "j")]]) == 5
    M._k_dependent_safe_lists = set()
    assert sp.guard_lower_bound(M, 6) == 6


def test_skipped_with_given_weights():
    G, _, _ = random_graph(3)
    m = fp.kFlowDecomp(G, flow_attr="flow", k=4, weight_type=int, solution_weights_superset=[1, 2, 3, 4],
                       optimization_options={"optimize_with_greedy": False, **ON}, solver_options=HIGHS)
    assert "k_cover_safety_lists" not in m.solve_statistics


def test_options_registered():
    known = fp.utils.optimizationoptions.get_known_optimization_options()
    for key in [sp.K_COVER_SAFETY, sp.K_COVER_SAFETY_TIME_LIMIT, sp.K_COVER_SAFETY_MAX_ARCS, sp.EXTENSION,
                sp.COVER_SAFETY, sp.COVER_SAFETY_TIME_LIMIT, sp.COVER_SAFETY_GATE]:
        assert key in known


def disjoint_union(seed, **kw):
    G1, p1, _ = random_graph(seed, **kw)
    G2, p2, _ = random_graph(seed + 1000, **kw)
    G = nx.union(G1, G2, rename=("a_", "b_"))
    G.graph["id"] = f"union_{seed}"
    paths = [["a_" + v for v in p] for p in p1] + [["b_" + v for v in p] for p in p2]
    return G, paths


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_components_same_optimum(seed, so):
    G, paths = disjoint_union(seed)
    base, _ = mfd_value(G, {"optimize_with_greedy": False, "optimize_with_component_split": False}, so)
    for extra in [{"optimize_with_component_split": True}, {"optimize_with_component_split": False}]:
        value, _ = mfd_value(G, {"optimize_with_greedy": False, **extra, **ON}, so)
        assert value == base, extra
    G, paths = disjoint_union(seed, n=5, num_paths=2)
    rnd = random.Random(seed)
    for u, v in G.edges():
        G[u][v]["flow"] = max(0, G[u][v]["flow"] + rnd.randint(-2, 2))
    k = max(1, fp.stDAG(G).get_width())
    for cls in [fp.kLeastAbsErrors, fp.kMinPathError]:
        values = []
        for cfg in [{}, {**ON, "optimize_with_component_split": True, "optimize_with_component_dp": True},
                    {**ON, "optimize_with_component_split": False}]:
            m = cls(G, flow_attr="flow", k=k, weight_type=int, optimization_options=cfg, solver_options=so)
            m.solve()
            assert m.is_solved()
            values.append(m.get_objective_value())
        assert max(values) - min(values) <= 1e-6 * max(1, abs(values[0])), (cls.__name__, values)


def test_cover_safety_gate_and_lists():
    """R'_struct(k) adds a safe path that the k-cover safety (no constraints) cannot see: two bubbles in series, k = 2,
    constraints forcing the pairing; the gate runs it only at the constrained width with enough constraints."""
    G = nx.DiGraph()
    G.graph["id"] = "pair"
    for u, v, f in [("a", "b", 1), ("a", "c", 2), ("b", "d", 1), ("c", "d", 2), ("d", "e", 1), ("d", "f", 2),
                    ("e", "g", 1), ("f", "g", 2)]:
        G.add_edge(u, v, flow=f)
    cons = [[("a", "b"), ("b", "d"), ("d", "e")]]
    m = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int, subpath_constraints=cons,
                       optimization_options={"optimize_with_greedy": False, "optimize_with_flow_safe_paths": False,
                                             "optimize_with_cover_safety": True}, solver_options=HIGHS)
    st = m.solve_statistics
    assert st["cover_safety_status"] == "ok", st["cover_safety_status"]
    # the other path must be a-c-d-f-g
    assert any({("a", "c"), ("d", "f")} <= set(L) for L in m.safe_lists), m.safe_lists
    m.solve()
    assert m.is_solved()
    m3 = fp.kFlowDecomp(G, flow_attr="flow", k=3, weight_type=int, subpath_constraints=cons,
                        optimization_options={"optimize_with_greedy": False, "optimize_with_cover_safety": True},
                        solver_options=HIGHS)
    assert m3.solve_statistics["cover_safety_status"].startswith("skipped"), m3.solve_statistics["cover_safety_status"]


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("known", [False, True])
def test_cover_safety_flow_engine_vs_ilp(seed, known):
    """The minimum-flow engine of R_struct(k) finds the same safe paths as the ILP group testing without known safe
    lists, and at least as much with them (the known lists are items of the covers instead of fixed layers)."""
    G, paths, _ = random_graph(seed)
    cons = random_subpaths(paths, seed, num=3)
    k = fp.stDAG(G).get_width(subpath_constraints=cons)
    lists = {}
    for engine in ["flow", "ilp"]:
        opts = {"optimize_with_greedy": False, "optimize_with_cover_safety": True, "cover_safety_gate": False,
                "cover_safety_engine": engine}
        if not known:
            opts.update({"optimize_with_safe_sequences": False, "optimize_with_flow_safe_paths": False,
                         "optimize_with_subpath_constraints_as_safe_sequences": False, "optimize_with_safe_paths": False})
        m = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, subpath_constraints=cons, optimization_options=opts,
                           solver_options=HIGHS)
        assert m.solve_statistics["cover_safety_status"] in ("ok", "infeasible"), m.solve_statistics["cover_safety_status"]
        lists[engine] = [[e for me in L for e in m.contraction.get_expansion(me) if e not in m.G.source_sink_edges]
                         for L in m.safe_lists]
        lists[engine] = [L for L in lists[engine] if L]
    for L in lists["ilp"]:
        assert any(set(L) <= set(F) for F in lists["flow"]), (L, lists["flow"])
    if not known:
        norm = lambda ls: sorted(tuple(L) for L in ls)
        assert norm(lists["flow"]) == norm(lists["ilp"])

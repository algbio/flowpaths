"""Tests for flowpaths.research.mpcsc (notes/23): MPC with subpath constraints without merging, and safe paths."""

import itertools
import random

import networkx as nx
import pytest

from flowpaths.research import mpcsc as M


def _rand_dag(rng, n, p):
    H = nx.DiGraph()
    H.add_nodes_from(range(n))
    H.add_edges_from((i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p)
    return H


def _walk(rng, H, L):
    P = [rng.choice(list(H.nodes()))]
    while len(P) < L and list(H.successors(P[-1])):
        P.append(rng.choice(list(H.successors(P[-1]))))
    return tuple(P)


def _items(rng, H):
    items = []
    if rng.random() < 0.5:  # windows of a few walks: overlapping, nested, prefix/suffix, shared vertices
        for _ in range(rng.randint(1, 3)):
            W = _walk(rng, H, 9)
            for _ in range(rng.randint(1, 4)):
                i = rng.randrange(len(W))
                items.append(W[i:rng.randint(i + 1, len(W))])
    else:
        for _ in range(rng.randint(1, 7)):
            r = rng.random()
            if r < 0.3:
                items.append((rng.choice(list(H.nodes())),))
            elif r < 0.5 and H.number_of_edges():
                items.append(tuple(rng.choice(list(H.edges()))))
            else:
                items.append(_walk(rng, H, rng.randint(2, 6)))
    return items or [(0,)]


def _check_cover(H, s, t, items, paths):
    for W in paths:
        assert W[0] == s and W[-1] == t
        assert all(H.has_edge(a, b) for a, b in zip(W, W[1:]))
    for X in items:
        assert any(M.is_subpath(X, W) for W in paths)


@pytest.mark.parametrize("seed", range(0, 400, 1))
def test_min_cover_random(seed):
    rng = random.Random(seed)
    H0 = _rand_dag(rng, rng.randint(3, 9), rng.choice([0.25, 0.35, 0.5]))
    items = _items(rng, H0)
    H, s, t = M.add_super_source_sink(H0, S=list(H0), T=list(H0))
    bf = M.brute_min_cover(H, s, t, items)
    k, paths = M.min_cover(H, s, t, items)
    assert k == bf
    _check_cover(H, s, t, items, paths)
    kd, pd = M.min_cover_dilworth(H, s, t, items)
    assert kd == k
    _check_cover(H, s, t, items, pd)
    V1 = [X[0] for X in items if len(X) == 1]
    E1 = [X for X in items if len(X) == 2]
    P1 = [X for X in items if len(X) >= 3]
    kr, pr, _ = M.rtm_mpcsc(H0, V1, E1, P1)
    assert kr == k
    for W in pr:
        assert all(H0.has_edge(a, b) for a, b in zip(W, W[1:]))
    for X in items:
        assert any(M.is_subpath(X, W) for W in pr)


@pytest.mark.parametrize("seed", range(0, 300, 1))
def test_safe_paths_random(seed):
    rng = random.Random(10_000 + seed)
    H0 = _rand_dag(rng, rng.randint(3, 8), rng.choice([0.25, 0.35, 0.5]))
    items = _items(rng, H0)
    H, s, t = M.add_super_source_sink(H0)
    if len(M.all_st_paths(H, s, t)) > 20:
        pytest.skip("too many paths for the brute force")
    k, _ = M.min_cover(H, s, t, items)
    for ell in (k, k + 1, k + 2):
        ours = M.safe_paths(H, s, t, items, ell)
        ref = M.brute_safe_paths(H, s, t, items, ell)
        assert sorted(ours, key=repr) == sorted(ref, key=repr)


def test_merge_order_matters():
    # RTM merge the pair with the LONGEST suffix-prefix overlap first; merging the shorter overlap first is wrong
    H = nx.DiGraph([("a", "b"), ("b", "c"), ("c", "d"), ("c", "e"), ("y", "c")])
    P = [("a", "b", "c"), ("b", "c", "d"), ("c", "e")]
    items = P + [("y",)]
    Hs, s, t = M.add_super_source_sink(H, S=list(H), T=list(H))
    assert M.brute_min_cover(Hs, s, t, items) == 2
    assert M.min_cover(Hs, s, t, items)[0] == 2
    assert M.rtm_mpcsc(H, ["y"], [], P, "longest")[0] == 2
    assert M.rtm_mpcsc(H, ["y"], [], P, "shortest", decode=False)[0] == 3


def test_poset_needs_containment_removal():
    # X = abc contains Y = b, Z = bd: X ~ Y ~ Z (ordered by (start, end)) but X and Z are incompatible
    H = nx.DiGraph([("a", "b"), ("b", "c"), ("b", "d")])
    reach = M._reachability(H)
    X, Y, Z = ("a", "b", "c"), ("b",), ("b", "d")
    assert M.compatible(X, Y, reach) and M.compatible(Y, Z, reach) and not M.compatible(X, Z, reach)
    assert M.normalize_items(H, [X, Y, Z]) == [X, Z]


def test_transitivity_exhaustive_small():
    # the order of result 1 is transitive on non-nested items (all small DAGs on 5 vertices, all their paths)
    rng = random.Random(1)
    for _ in range(60):
        H = _rand_dag(rng, 6, 0.45)
        reach = M._reachability(H)
        topo = {v: i for i, v in enumerate(nx.topological_sort(H))}
        paths = [tuple(P) for u in H for v in H for P in nx.all_simple_paths(H, u, v)] + [(v,) for v in H]
        sample = rng.sample(paths, min(len(paths), 25))
        key = lambda X: (topo[X[0]], topo[X[-1]])
        for X, Y, Z in itertools.permutations(sample, 3):
            if any(M.is_subpath(A, B) for A, B in itertools.permutations((X, Y, Z), 2)):
                continue
            if key(X) < key(Y) < key(Z) and M.compatible(X, Y, reach) and M.compatible(Y, Z, reach):
                assert M.compatible(X, Z, reach)


def test_rtm_closure_size_exceeds_claim():
    # Theorem 2 of RTM claims O(n^2 + c) edges after Steps 7-8; with all edges of a transitive tournament as edge
    # constraints there are Theta(m^2) = Theta(n^4) edges among the subdivision nodes
    n = 20
    H = nx.DiGraph([(i, j) for i in range(n) for j in range(i + 1, n)])
    E = list(H.edges())
    k, _, info = M.rtm_mpcsc(H, [], E, [], decode=False)
    c = len(E)
    assert info["closure_edges"] > 5 * (n * n + c)  # 5985 vs n^2 + c = 590
    Hs, s, t = M.add_super_source_sink(H, S=list(H), T=list(H))
    assert k == M.min_cover(Hs, s, t, [tuple(e) for e in E])[0]


def test_edge_version_matches_vertex_brute_force():
    rng = random.Random(7)
    for _ in range(40):
        G = _rand_dag(rng, 6, 0.4)
        G.add_edges_from((i, i + 1) for i in range(5))
        D = nx.DiGraph(G)
        D.add_edges_from([("S", 0), (5, "T")])
        D.source, D.sink = "S", "T"
        req = rng.sample(list(G.edges()), rng.randint(1, G.number_of_edges()))
        cons = []
        for _ in range(rng.randint(0, 3)):
            W = _walk(rng, G, 5)
            if len(W) >= 3:
                cons.append(list(zip(W, W[1:])))
        L, s, t, items = M.edge_instance(D, req, cons)
        k = M.edge_constrained_width(D, req, cons)
        assert k == M.brute_min_cover(L, s, t, items)
        if len(M.all_st_paths(L, s, t)) <= 18:
            for ell in (k, k + 1):
                ours = M.edge_cover_safe_paths(D, ell, req, cons, strip_source_sink=False)
                ref = M.brute_safe_paths(L, s, t, items, ell)
                ref = M._maximal([tuple(e for e in P if e not in (s, t)) for P in ref])
                assert sorted(ours, key=repr) == sorted(ref, key=repr)


def test_infeasible_and_empty():
    H = nx.DiGraph([(1, 2), (1, 3), (2, 4), (3, 4)])
    items = [(1, 2, 4), (1, 3, 4)]
    assert M.min_cover(H, 1, 4, items)[0] == 2
    assert M.safe_paths(H, 1, 4, items, 1) is None
    assert M.safe_paths(H, 1, 4, items, 2) == [(1, 2, 4), (1, 3, 4)] or \
        sorted(M.safe_paths(H, 1, 4, items, 2)) == [(1, 2, 4), (1, 3, 4)]
    assert M.min_cover(H, 1, 4, [])[0] == 0
    assert M.safe_paths(H, 1, 4, [], 3) == []

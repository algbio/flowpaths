"""
Tests of the research prototype `flowpaths.research.coversafety` (k-bounded path-cover safety, R_structural(k)).

- brute force on small random DAGs: the output equals the maximal paths contained in some path of every family of
  <= k s-t paths covering the trusted edges and containing every subpath constraint (with and without known safe
  lists as pre-checks and fixings);
- without constraints and with all edges trusted: the output equals the characterization of Caceres et al.
  (TCBB 2022, Theorem 2, implemented independently of the ILP in `caceres_safe_paths`);
- the option `optimize_with_cover_safety` does not change the optima of kFlowDecomp, MinFlowDecomp and
  kLeastAbsErrors (with subpath constraints).
"""

import itertools
import random
from collections import Counter

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.research import CoverSafety, caceres_safe_paths, is_subpath
from flowpaths.research.givenweightssafety import _maximal_paths, nodes_to_edges
from flowpaths.utils import safetypathcovers, safetypathcoverscycles


def random_st_dag(rng, n_inner, p):
    order = ["s"] + [f"v{i}" for i in range(n_inner)] + ["t"]
    G = nx.DiGraph()
    G.add_nodes_from(order)
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            if (i, j) != (0, len(order) - 1) and rng.random() < p:
                G.add_edge(order[i], order[j])
    for i in range(1, len(order) - 1):
        if G.in_degree(order[i]) == 0:
            G.add_edge(order[rng.randrange(0, i)], order[i])
        if G.out_degree(order[i]) == 0:
            G.add_edge(order[i], order[rng.randrange(i + 1, len(order))])
    if G.has_edge("s", "t"):
        G.remove_edge("s", "t")
    keep = nx.descendants(G, "s") & nx.ancestors(G, "t")
    G.remove_nodes_from([v for v in list(G.nodes()) if v not in keep | {"s", "t"}])
    return G


def st_paths(G):
    return [tuple(nodes_to_edges(p)) for p in nx.all_simple_paths(G, "s", "t")]


def random_instance(rng, max_paths=9):
    while True:
        G = random_st_dag(rng, rng.randint(3, 6), rng.choice([0.35, 0.45, 0.55]))
        paths = st_paths(G)
        if 2 <= len(paths) <= max_paths and G.number_of_edges() <= 14:
            return G, paths


def random_constraints(rng, paths, n):
    out = []
    for _ in range(n):
        P = rng.choice(paths)
        i = rng.randrange(len(P))
        j = rng.randint(i + 1, min(len(P), i + 3))
        out.append(list(P[i:j]))
    return out


def brute_force(paths, k, trusted, constraints):
    """(minimum number of paths of a family, maximal safe paths) over all families of <= k paths."""
    covers = []
    min_size = None
    for size in range(1, k + 1):
        for F in itertools.combinations(range(len(paths)), size):  # duplicates never help
            used = {e for i in F for e in paths[i]}
            if any(e not in used for e in trusted):
                continue
            if any(not any(is_subpath(R, paths[i]) for i in F) for R in constraints):
                continue
            covers.append(F)
            if min_size is None:
                min_size = size
    if not covers:
        return None, None
    cands = {P[i:j] for P in paths for i in range(len(P)) for j in range(i + 1, len(P) + 1)}
    safe = [P for P in cands if all(any(is_subpath(P, paths[i]) for i in F) for F in covers)]
    return min_size, set(_maximal_paths(safe))


def known_lists(D, trusted, constraints):
    lists = safetypathcoverscycles.maximal_safe_sequences_via_dominators(G=D, X=set(trusted))
    if constraints:
        lists += safetypathcovers.safe_sequences(G=D, edges_or_subpath_constraints_to_cover=constraints,
                                                 no_duplicates=False, threads=1)
    return lists


@pytest.mark.parametrize("seed", range(40))
def test_cover_safety_matches_bruteforce(seed):
    rng = random.Random(seed)
    G, paths = random_instance(rng)
    D = fp.stDAG(G)
    edges = list(G.edges())
    trusted = edges if rng.random() < 0.4 else rng.sample(edges, rng.randint(1, len(edges)))
    constraints = random_constraints(rng, paths, rng.randint(0, 3))
    lb, _ = brute_force(paths, len(paths), trusted, constraints)
    for k in sorted({max(1, lb - 1), lb, lb + 1, lb + 2}):
        min_size, expected = brute_force(paths, k, trusted, constraints)
        for use_known in (False, True):
            known = known_lists(D, trusted, constraints) if use_known else []
            cs = CoverSafety(D, k, trusted_edges=trusted, subpath_constraints=constraints, known_safe_lists=known,
                             solver_options={"threads": 1})
            got = cs.compute()
            if expected is None:
                assert cs.status == "infeasible", (seed, k)
                continue
            assert cs.status == "ok"
            assert set(got) == expected, (seed, k, use_known, sorted(got), sorted(expected))


@pytest.mark.parametrize("seed", range(25))
def test_cover_safety_matches_caceres(seed):
    rng = random.Random(1000 + seed)
    G, paths = random_instance(rng, max_paths=12)
    D = fp.stDAG(G)
    w = D.get_width()
    for k in sorted({w, w + 1, 2 * w}):
        ref = set(caceres_safe_paths(D, k))
        got = set(CoverSafety(D, k, trusted_edges=list(G.edges()), solver_options={"threads": 1}).compute())
        assert got == ref, (seed, k)
        if len(paths) <= 9:
            _, bf = brute_force(paths, k, list(G.edges()), [])
            assert ref == bf, (seed, k)


def random_bubble_chain(rng, max_bubbles=3, max_branches=3):
    """A chain of bubbles s = j0 -> {b_{0,x}} -> j1 -> ... -> t, with k paths choosing one branch per bubble
    (every branch used), integer weights, and constraints spanning two consecutive bubbles."""
    nb = rng.randint(2, max_bubbles)
    r = [rng.randint(2, max_branches) for _ in range(nb)]
    k = max(r) + rng.randint(0, 1)
    joints = ["s"] + [f"j{i}" for i in range(1, nb)] + ["t"]
    choice = []
    for i in range(nb):
        perm = list(range(r[i]))
        rng.shuffle(perm)
        choice.append([perm[p % r[i]] if p < r[i] else rng.randrange(r[i]) for p in range(k)])
    paths = []
    for p in range(k):
        nodes = []
        for i in range(nb):
            nodes += [joints[i], f"b{i}_{choice[i][p]}"]
        nodes.append("t")
        paths.append(tuple(nodes_to_edges(nodes)))
    flow = Counter()
    for P in paths:
        w = rng.randint(1, 5)
        for e in P:
            flow[e] += w
    G = nx.DiGraph()
    for e, f in flow.items():
        G.add_edge(*e, flow=f)
    cons = []
    for _ in range(rng.randint(1, 2 * nb)):
        P = rng.choice(paths)
        i = rng.randrange(nb - 1)
        cons.append(list(P[2 * i + 1: 2 * i + 4]))  # b_i -> j_{i+1} -> b_{i+1}
    return G, cons


def random_flow_instance(rng):
    G, paths = random_instance(rng)
    flow = Counter()
    used = []
    for _ in range(rng.randint(2, 4)):
        P = rng.choice(paths)
        used.append(P)
        w = rng.randint(1, 6)
        for e in P:
            flow[e] += w
    H = nx.DiGraph()
    for e in G.edges():
        if flow[e] > 0:
            H.add_edge(*e, flow=flow[e])
    cons = random_constraints(rng, used, rng.randint(1, 3))
    return H, cons


def _opts(on):
    # no greedy / MFDW shortcut, so that the ILP (and the safety) is built
    return {"optimize_with_cover_safety": on, "optimize_with_greedy": False, "optimize_with_mfdw": False}


@pytest.mark.parametrize("seed", range(30))
def test_cover_safety_matches_bruteforce_bubbles(seed):
    rng = random.Random(3000 + seed)
    while True:
        G, cons = random_bubble_chain(rng)
        paths = st_paths(G)
        if len(paths) <= 12:
            break
    D = fp.stDAG(G)
    trusted = list(G.edges())
    lb, _ = brute_force(paths, len(paths), trusted, cons)
    for k in sorted({lb, lb + 1}):
        _, expected = brute_force(paths, k, trusted, cons)
        for use_known in (False, True):
            known = known_lists(D, trusted, cons) if use_known else []
            got = CoverSafety(D, k, trusted_edges=trusted, subpath_constraints=cons, known_safe_lists=known,
                              solver_options={"threads": 1}).compute()
            assert set(got) == expected, (seed, k, use_known)


@pytest.mark.parametrize("seed", range(60))
def test_models_unchanged(seed):
    rng = random.Random(2000 + seed)
    G, cons = random_flow_instance(rng) if seed < 30 else random_bubble_chain(rng, max_bubbles=4)
    so = {"threads": 1}
    res = {}
    for on in (False, True):
        mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=cons,
                               optimization_options=_opts(on), solver_options=so)
        mfd.solve()
        assert mfd.is_solved()
        k = len(mfd.get_solution()["paths"])
        kfd = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, subpath_constraints=cons,
                             optimization_options=_opts(on), solver_options=so)
        kfd.solve()
        kfd_small = fp.kFlowDecomp(G, flow_attr="flow", k=max(1, k - 1), weight_type=int, subpath_constraints=cons,
                                   optimization_options=_opts(on), solver_options=so)
        kfd_small.solve()
        w = fp.stDAG(G).get_width()
        lae = {}
        for kk in sorted({w, max(1, w - 1), w + 1}):
            m = fp.kLeastAbsErrors(G, flow_attr="flow", k=kk, weight_type=int, subpath_constraints=cons,
                                   optimization_options=_opts(on), solver_options=so)
            m.solve()
            lae[kk] = round(m.get_objective_value(), 6) if m.is_solved() else None
            if on and m.is_solved():
                paths = [nodes_to_edges(P) for P in m.get_solution()["paths"]]
                for S in m.cover_safety_paths:
                    assert any(is_subpath(S, Q) for Q in paths)
        res[on] = (k, kfd.is_solved(), kfd_small.is_solved() and k > 1, lae)
        if on:
            paths = [nodes_to_edges(P) for P in kfd.get_solution()["paths"]]
            for S in kfd.cover_safety_paths:
                assert any(is_subpath(S, Q) for Q in paths)
    assert res[False] == res[True], (seed, res)

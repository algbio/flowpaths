"""
Soundness tests of the research prototype flowpaths.research.givenweightssafetycycles (R_agg on walks).

Brute force: on tiny random cyclic graphs (SCCs, self-loops, subset constraints), all s-t walks within X's own
multiplicity bounds are enumerated, then all solutions with k walks and integer weights; every returned safe
sequence must lie in a positive-weight walk of *every* optimal solution (for every ordering of the walks' edges),
and X with the safe sequences fixed must have the same optimum as plain X.
All solvers run with 1 thread (HiGHS keeps the thread count of its first run in a process).
"""

import itertools
import random
from collections import Counter, defaultdict

import networkx as nx
import numpy as np
import pytest

import flowpaths as fp
from flowpaths.research.givenweightssafetycycles import (
    GivenWeightsSafetyCycles,
    count_occurrences,
    walk_excess,
    contains_condensation_sequence,
)

SOPT = {"threads": 1}
MAX_WALKS = 5000


# ---------------------------------------------------------------------------------------------- generators
def random_cyclic_graph(seed, n_inner=4, extra=4, max_flow=3):
    rng = random.Random(seed)
    inner = [f"v{i}" for i in range(n_inner)]
    G = nx.DiGraph()
    G.add_edge("a", inner[0])
    for i in range(n_inner - 1):
        G.add_edge(inner[i], inner[i + 1])
    G.add_edge(inner[-1], "z")
    cand = [(u, v) for u in inner for v in inner if (u, v) not in G.edges()]
    cand += [("a", v) for v in inner[1:]] + [(u, "z") for u in inner[:-1]]
    rng.shuffle(cand)
    added = 0
    for (u, v) in cand:
        if added >= extra:
            break
        G.add_edge(u, v)
        added += 1
    if rng.random() < 0.7:  # make sure there is a cycle
        u, v = inner[rng.randrange(1, n_inner)], inner[rng.randrange(0, n_inner - 1)]
        G.add_edge(u, v)
    if rng.random() < 0.5:
        w = inner[rng.randrange(n_inner)]
        G.add_edge(w, w)
    for e in G.edges():
        G.edges[e]["flow"] = rng.randint(0, max_flow)
    G.graph["id"] = f"rnd{seed}"
    return G


# ---------------------------------------------------------------------------------------------- brute force
def enumerate_walks(D, ub):
    """All s-t walks of the stDiGraph D using every edge e at most ub[e] times (lists of edges)."""
    walks = []
    used = Counter()

    def rec(v, path):
        if len(walks) > MAX_WALKS:
            return
        if v == D.sink:
            walks.append(list(path))
            return
        for w in D.successors(v):
            e = (v, w)
            if used[e] < ub[e]:
                used[e] += 1
                path.append(e)
                rec(w, path)
                path.pop()
                used[e] -= 1

    rec(D.source, [])
    return walks


class BruteForce:
    def __init__(self, gws, model="lae", rho_max=0):
        D = gws.D
        self.gws = gws
        self.D = D
        ub = {e: gws.mult_ub(e) for e in D.edges()}
        walks = enumerate_walks(D, ub)
        self.too_many = len(walks) > MAX_WALKS
        if self.too_many:
            return
        groups = defaultdict(list)
        for W in walks:
            groups[frozenset(Counter(W).items())].append(W)
        self.keys = list(groups)
        self.orderings = [groups[k] for k in self.keys]
        edges = gws.counted_edges
        epos = {e: i for i, e in enumerate(edges)}
        V = np.zeros((len(self.keys), len(edges)), dtype=np.int64)
        for gi, key in enumerate(self.keys):
            for e, m in key:
                if e in epos:
                    V[gi, epos[e]] = m
        self.V = V
        self.f = np.array([gws.f[e] for e in edges])
        self.support = [set(e for e, _ in key) for key in self.keys]
        self.cons = [set(c) for c in gws.subset_constraints]
        self.model = model
        self.rho_max = rho_max
        wub = gws.t
        k = gws.k
        # atoms: (group, weight, rho)
        rhos = range(rho_max + 1) if model == "mpe" else [0]
        atoms = [(g, w, r) for g in range(len(self.keys)) for w in range(1, wub + 1) for r in rhos]
        if model == "mpe":
            # zero-weight walks may carry slack in MPE
            atoms += [(g, 0, r) for g in range(len(self.keys)) for r in range(1, rho_max + 1)]
        self.atoms = atoms
        best, sols = None, []
        for size in range(0, k + 1):
            for combo in itertools.combinations_with_replacement(range(len(atoms)), size):
                val = self._value(combo)
                if val is None:
                    continue
                if best is None or val < best - 1e-9:
                    best, sols = val, [combo]
                elif abs(val - best) <= 1e-9:
                    sols.append(combo)
        self.opt = best
        self.opt_solutions = sols

    def _value(self, combo):
        phi = np.zeros(len(self.f))
        sig = np.zeros(len(self.f))
        for a in combo:
            g, w, r = self.atoms[a]
            phi += w * self.V[g]
            sig += r * self.V[g]
        for c in self.cons:
            if not any(self.atoms[a][1] >= 1 and c <= self.support[self.atoms[a][0]] for a in combo):
                return None
        if self.model == "lae":
            return float(np.abs(self.f - phi).sum())
        if (np.abs(self.f - phi) > sig + 1e-9).any():
            return None
        return float(sum(self.atoms[a][2] for a in combo))

    def check_safe(self, P, contains):
        """P lies, for every optimal solution, in a positive-weight walk all of whose orderings contain it."""
        cache = {}
        for combo in self.opt_solutions:
            ok = False
            for a in combo:
                g, w, _ = self.atoms[a]
                if w < 1:
                    continue
                if g not in cache:
                    cache[g] = all(contains(P, W) for W in self.orderings[g])
                if cache[g]:
                    ok = True
                    break
            if not ok:
                return False
        return True


def contains_walk(P, W):
    return count_occurrences(P, W) > 0


def check_all(gws, bf):
    inter = gws.inter_scc_edges
    for view, seqs in gws.safe.items():
        for P in seqs:
            if view == "walk":
                assert bf.check_safe(P, contains_walk), (view, P)
            else:
                assert bf.check_safe(P, lambda Q, W: contains_condensation_sequence(Q, W, inter)), (view, P)


def random_constraints(G, seed, num):
    """Subset constraints: 2 edges of a random s-t walk of G."""
    rng = random.Random(seed)
    D = fp.stDiGraph(G)
    cons = []
    for _ in range(num):
        v, path = D.source, []
        while v != D.sink and len(path) < 12:
            w = rng.choice(list(D.successors(v)))
            path.append((v, w))
            v = w
        if v != D.sink:
            continue
        base = [e for e in path if e[0] != D.source and e[1] != D.sink]
        if len(base) >= 2:
            cons.append(rng.sample(sorted(set(base)), min(2, len(set(base)))))
    return cons


def x_optimum(G, k, cons, model="lae", **kw):
    cls = fp.kLeastAbsErrorsCycles if model == "lae" else fp.kMinPathErrorCycles
    X = cls(G, flow_attr="flow", k=k, weight_type=int, subset_constraints=cons, solver_options=dict(SOPT), **kw)
    X.solve()
    if not X.is_solved():
        assert X.solver.get_model_status() == "kInfeasible"
        return None
    return X.get_objective_value()


# ---------------------------------------------------------------------------------------------- tests
def test_counting_lemma_random_walk_multisets():
    """#contiguous occurrences of P in any multiset of walks and closed walks >= excess(P) (notes/07 §7.2)."""
    rng = random.Random(7)
    checked = 0
    for seed in range(40):
        G = random_cyclic_graph(seed, extra=5)
        D = fp.stDiGraph(G)
        walks = enumerate_walks(D, {e: 2 for e in D.edges()})[:400]
        if not walks:
            continue
        cycles = [nx_cycle_edges(c) for c in itertools.islice(nx.simple_cycles(D), 10)]
        for _ in range(20):
            chosen = [rng.choice(walks) for _ in range(rng.randint(1, 3))]
            closed = [rng.choice(cycles) for _ in range(rng.randint(0, 2))] if cycles else []
            flow = Counter()
            for W in chosen + closed:
                flow.update(W)
            W0 = rng.choice(chosen)
            for _ in range(5):
                l = rng.randrange(len(W0))
                r = rng.randrange(l + 1, len(W0) + 1)
                P = W0[l:r]
                occ = sum(count_occurrences(P, W) for W in chosen) + sum(count_occurrences(P, C, closed=True) for C in closed)
                assert occ >= walk_excess(P, dict(flow))
                checked += 1
    assert checked > 500


def nx_cycle_edges(nodes):
    return [(nodes[i], nodes[(i + 1) % len(nodes)]) for i in range(len(nodes))]


def test_excess_is_not_exact_on_cycles():
    """The converse of the counting lemma fails with cycles: s-a-b-a-t is the only walk of its flow, it contains
    P = (a,b)(b,a)(a,t), and excess(P) = 0."""
    flow = {("s", "a"): 1, ("a", "b"): 1, ("b", "a"): 1, ("a", "t"): 1}
    P = [("a", "b"), ("b", "a"), ("a", "t")]
    assert walk_excess(P, flow) == 0
    assert count_occurrences(P, [("s", "a"), ("a", "b"), ("b", "a"), ("a", "t")]) == 1


CASES = [(seed, k, ncons) for seed in range(20) for k, ncons in ((1, 0), (2, 0), (2, 2))]


@pytest.mark.parametrize("seed,k,ncons", CASES)
def test_lae_brute_force_soundness(seed, k, ncons):
    G = random_cyclic_graph(seed)
    cons = random_constraints(G, seed, ncons)
    gws0 = GivenWeightsSafetyCycles(G, "flow", k=k, subset_constraints=cons, U=10 ** 6, solver_options=SOPT)
    bf = BruteForce(gws0)
    if bf.too_many or bf.opt is None:
        pytest.skip("too many walks / infeasible")
    x_opt = x_optimum(G, k, cons)
    assert x_opt is not None and abs(x_opt - bf.opt) < 1e-6, "brute force and X disagree on the optimum"
    for U, conn, search, cover in ((bf.opt, False, "auto", False), (bf.opt, True, "pool", False),
                                   (bf.opt, False, "topdown", False), (bf.opt, False, "auto", True), (None, False, "auto", False)):
        gws = GivenWeightsSafetyCycles(G, "flow", k=k, subset_constraints=cons, U=U, connectivity=conn, solver_options=SOPT,
                                       search=search, cover_safe_sequences=cover)
        if gws.U is None:
            continue
        assert gws.U >= bf.opt - 1e-6
        gws.compute()
        check_all(gws, bf)
        if U is None or conn or search != "auto" or cover:
            continue
        # plain vs fixed X
        X = gws.get_x_model(solver_options=dict(SOPT))
        X.solve()
        assert X.is_solved() and abs(X.get_objective_value() - bf.opt) < 1e-6


def test_lae_finds_something():
    """The test is not vacuous: on the random toys some safe sequences are found beyond single edges."""
    total = 0
    for seed in range(14):
        G = random_cyclic_graph(seed)
        gws = GivenWeightsSafetyCycles(G, "flow", k=2, solver_options=SOPT)
        if gws.U is None:
            continue
        gws.compute()
        total += sum(len(P) - 1 for P in gws.get_safe_sequences())
    assert total > 0


@pytest.mark.parametrize("seed", range(12))
def test_mpe_brute_force_soundness(seed):
    G = random_cyclic_graph(seed, max_flow=2)
    k = 2
    opt = x_optimum(G, k, [], model="mpe")
    if opt is None:
        pytest.skip("infeasible (MPE must explain every positive edge)")
    gws0 = GivenWeightsSafetyCycles(G, "flow", k=k, model="mpe", U=opt, solver_options=SOPT)
    bf = BruteForce(gws0, model="mpe", rho_max=int(round(opt)))
    if bf.too_many or len(bf.atoms) > 400:
        pytest.skip("too large")
    assert abs(bf.opt - opt) < 1e-6
    for conn in (False, True):
        gws = GivenWeightsSafetyCycles(G, "flow", k=k, model="mpe", U=opt, connectivity=conn, solver_options=SOPT)
        gws.compute()
        check_all(gws, bf)


def test_search_strategies_agree():
    """TopDown and the pool-guided search return the same maximal O-safe sequences (both views)."""
    for seed in range(10):
        G = random_cyclic_graph(seed)
        res = []
        for search in ("topdown", "pool"):
            gws = GivenWeightsSafetyCycles(G, "flow", k=2, solver_options=SOPT, search=search)
            gws.compute()
            res.append({v: sorted(s) for v, s in gws.safe.items()})
        assert res[0] == res[1]


def test_gurobi_equals_highs():
    pytest.importorskip("gurobipy")
    for seed in (1, 3, 5):
        G = random_cyclic_graph(seed)
        res = []
        for so in (SOPT, {"threads": 1, "external_solver": "gurobi"}):
            gws = GivenWeightsSafetyCycles(G, "flow", k=2, solver_options=so, group_test="max")
            gws.compute()
            res.append({v: sorted(s) for v, s in gws.safe.items()})
        assert res[0] == res[1]

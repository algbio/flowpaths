"""
The search strategies of the given-weights safety (`given_weights_safety_strategy`: "topdown", "bottomup",
"bidirectional") return the same maximal safe paths:
- on a synthetic oracle (random down-closed safe families on random core paths, random known-safe seeds, adversarial
  group-test answers), against brute force;
- on the models (kLAE, kMPE, k-least-squares, discordant nodes) on random DAGs, with subpath constraints and unitig
  contraction on and off: identical safe paths, identical optimum.
"""

import random

import networkx as nx
import numpy as np
import pytest

import flowpaths as fp
from flowpaths.utils import givenweightssafety as gws
from flowpaths.research.givenweightssafety import (
    SEARCH_STRATEGIES, _maximal_paths, is_subpath, make_safe_path_search,
)

SO = {"threads": 1, "time_limit": 60}


# --------------------------------------------------------------------------------------------------
# synthetic oracle
# --------------------------------------------------------------------------------------------------

class _FakeSolution:
    def __init__(self, avoided):
        self.avoided = avoided  # R-unsafe paths avoided by this "solution"; it avoids all their superpaths


class _FakeOracle:
    def __init__(self, r_safe_maximal, rng):
        self.r_safe_maximal = r_safe_maximal
        self.rng = rng

    def r_safe(self, P):
        return any(is_subpath(P, S) for S in self.r_safe_maximal)

    def register_core(self, core):
        self.core = core

    def avoided_batch(self, sol, reps):
        out = []
        for (ci, l, r) in reps:
            P = self.core[ci][l:r]
            out.append(any(is_subpath(A, P) for A in sol.avoided))
        return np.array(out, dtype=bool)

    def group_test(self, candidates, time_limit, solution_limit):
        unsafe = [P for P in candidates if not self.r_safe(P)]
        if not unsafe:
            return "infeasible", None, 0.0
        chosen = self.rng.sample(unsafe, self.rng.randint(1, len(unsafe)))
        return "feasible", _FakeSolution(chosen), 0.0


def _random_instance(rng):
    # core paths: random increasing node sequences on 0..N (edges shared between paths are allowed)
    N = rng.randint(6, 25)
    core = []
    for _ in range(rng.randint(1, 4)):
        nodes = sorted(rng.sample(range(N), rng.randint(2, N)))
        core.append(tuple(zip(nodes[:-1], nodes[1:])))
    # R-safe family: random subpaths of the core paths, their subpaths; known-safe blocks: some more subpaths
    def random_subpath(max_len):
        C = rng.choice(core)
        ln = rng.randint(1, min(max_len, len(C)))
        a = rng.randint(0, len(C) - ln)
        return C[a:a + ln]
    max_len = rng.choice([1, 2, 3, 6, 30])
    r_safe = [random_subpath(max_len) for _ in range(rng.randint(0, 12))]
    blocks = [random_subpath(max_len) for _ in range(rng.randint(0, 4))]
    return core, r_safe, blocks


def _brute_force(core, oracle, blocks):
    safe = []
    for C in core:
        for l in range(len(C)):
            for r in range(l + 1, len(C) + 1):
                P = C[l:r]
                if oracle.r_safe(P) or any(is_subpath(P, B) for B in blocks):
                    safe.append(P)
    return set(_maximal_paths(safe))


@pytest.mark.parametrize("seed", range(300))
def test_strategies_fake_oracle(seed):
    rng = random.Random(seed)
    core, r_safe, blocks = _random_instance(rng)
    truth = _brute_force(core, _FakeOracle(r_safe, rng), blocks)
    for strategy in SEARCH_STRATEGIES:
        stats = dict(ilp_calls=0, ilp_time=0.0, infeasible_calls=0, levels=0, candidates_generated=0,
                     candidates_tested=0, resolved_by_precheck=0, resolved_by_pool=0)
        oracle = _FakeOracle(r_safe, random.Random(seed * 7 + len(strategy)))
        engine = make_safe_path_search(strategy, core, oracle, lambda P: any(is_subpath(P, B) for B in blocks),
                                       deadline=float("inf"), solution_limit=1, pool=[], stats=stats)
        found = engine.run()
        assert not engine.timed_out
        assert set(_maximal_paths(list(found))) == truth, strategy


# --------------------------------------------------------------------------------------------------
# the models
# --------------------------------------------------------------------------------------------------

def _random_dag(rng, n_inner, p):
    order = ["s"] + [f"v{i}" for i in range(n_inner)] + ["t"]
    G = nx.DiGraph()
    for i in range(len(order)):
        for j in range(i + 1, min(len(order), i + 4)):
            if (i, j) != (0, len(order) - 1) and rng.random() < p:
                G.add_edge(order[i], order[j])
    for i in range(1, len(order) - 1):
        if not G.has_node(order[i]) or G.in_degree(order[i]) == 0:
            G.add_edge(order[i - 1], order[i])
        if G.out_degree(order[i]) == 0:
            G.add_edge(order[i], order[i + 1])
    return G


def _instance(kind, seed):
    rng = random.Random(1000 + seed)
    G = _random_dag(rng, rng.randint(8, 14), 0.45)
    k = rng.choice([2, 3])
    paths = [list(nx.shortest_path(G, "s", "t"))]
    for _ in range(k - 1):
        v = "s"
        P = [v]
        while v != "t":
            v = rng.choice(list(G.successors(v)))
            P.append(v)
        paths.append(P)
    flow = {e: 0 for e in G.edges()}
    for P in paths:
        w = rng.randint(1, 9)
        for e in zip(P[:-1], P[1:]):
            flow[e] += w
    for e in G.edges():  # noise
        flow[e] = max(0, flow[e] + rng.choice([-2, -1, 0, 0, 1, 2]))
        G.edges[e]["flow"] = flow[e]
    extra = {}
    if rng.random() < 0.5:
        P = paths[1] if len(paths[1]) >= 3 else paths[0]
        i = rng.randrange(len(P) - 2)
        cons = [(P[i], P[i + 1]), (P[i + 1], P[i + 2])]
        if kind == "dn":
            extra["subsequence_constraints"] = [[P[i], P[i + 1], P[i + 2]]]
        else:
            extra["subpath_constraints"] = [cons]
    if kind == "dn":
        H = nx.DiGraph()
        for v in G.nodes():
            fin = sum(flow[(u, v)] for u in G.predecessors(v))
            fout = sum(flow[(v, w)] for w in G.successors(v))
            H.add_node(v, flow=max(fin, fout))
        H.add_edges_from(G.edges())
        G = H
        extra["discordance_tolerance"] = 0.1
        k = fp.stDAG(G).get_width()
    if kind == "mpe":
        k = max(k, fp.stDAG(G).get_width())
    contraction = rng.random() < 0.5
    return G, k, extra, contraction


def _build(kind, G, k, extra, options):
    cls = {"lae": fp.kLeastAbsErrors, "mpe": fp.kMinPathError, "ls": fp.kLeastSquares, "dn": fp.kMinDiscordantNodes}[kind]
    return cls(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options, solver_options=dict(SO), **extra)


@pytest.mark.parametrize("kind,seed", [(kind, seed) for kind in ("lae", "mpe", "ls", "dn") for seed in range(10)])
def test_strategies_identical_on_models(kind, seed):
    G, k, extra, contraction = _instance(kind, seed)
    results = {}
    for strategy in SEARCH_STRATEGIES:
        options = {"optimize_with_given_weights_safety": True, "optimize_with_unitig_contraction": contraction,
                   "given_weights_safety_strategy": strategy}
        m = _build(kind, G, k, extra, options)
        m.solve()
        if not m.is_solved():
            pytest.skip("not solved within the time limit")
        st = m.solve_statistics
        assert "timed out" not in str(st.get("given_weights_safety_status"))
        value = m.get_objective_value() if kind != "ls" else m.solver.get_objective_value()
        results[strategy] = (sorted(tuple(P) for P in m.given_weights_safety_paths), value,
                             st.get("given_weights_safety_upper_bound"))
    ref = results["topdown"]
    for strategy in SEARCH_STRATEGIES:
        assert results[strategy][0] == ref[0], strategy
        assert results[strategy][2] == ref[2], strategy
        assert results[strategy][1] == pytest.approx(ref[1], abs=1e-5, rel=1e-5), strategy

    # the engine directly, with a looser U and without the heuristic (so that it is never certified and the search
    # always runs, on the unit paths of the optimal R_agg solution)
    instance = m._given_weights_safety_instance()
    if isinstance(instance, dict) and ref[2] is not None:
        instance = dict(instance, U=ref[2] + 1, heuristic=None, improve_upper_bound=False, weight_ub=None)
        safe = {}
        for strategy in SEARCH_STRATEGIES:
            engine = gws.ModelGivenWeightsSafety(D=m.G_model, k=m.k, solver_options=dict(SO), time_limit=60,
                                                 strategy=strategy, **instance)
            safe[strategy] = sorted(tuple(P) for P in engine.compute())
            assert engine.certificate is None and not engine.stats["timed_out"]
        assert safe["bottomup"] == safe["topdown"]
        assert safe["bidirectional"] == safe["topdown"]


def test_strategy_option_validated():
    G = _random_dag(random.Random(0), 5, 0.5)
    for e in G.edges():
        G.edges[e]["flow"] = 2
    with pytest.raises(ValueError):
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, weight_type=int, solver_options=dict(SO),
                               optimization_options={"optimize_with_given_weights_safety": True,
                                                     "given_weights_safety_strategy": "sideways"})
        m.solve()

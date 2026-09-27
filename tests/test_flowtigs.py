"""
Tests of the flowtigs of the core (flowpaths/utils/flowtigs.py, option `optimize_with_flowtigs`):

- brute-force soundness: on small random DAGs and graphs with cycles (with strongly connected components), every
  decomposition into unit-weight s-t walks contains (a) every flow-safe walk, (b) for every back-arc flowtig A (t,s) B a
  walk starting with B and ending with A (and containing the safe list of the pair, in order), (c) every recurring
  cycle C^r C';
- the brute-force optimum of MinFlowDecomp / MinFlowDecompCycles (integer weights, also with subpath / subset
  constraints) equals the optimum with the option on and off;
- on DAGs, (a) equals the maximal flow-safe paths of Khan et al. (the previous implementation of kFlowDecomp);
- the back arc is skipped with additional starts / ends and with ignored edges;
- the incompleteness example of the module documentation;
- a tiny model declaring only the hooks gets the flowtigs.
"""

import random
from collections import Counter

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import flowtigs
from flowpaths.utils import safetyflowdecomp as sfd

from test_contraction import random_graph, random_cyclic_graph
from test_safety_cuts import TinyFlowDecomp

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
ON = {"optimize_with_flowtigs": True}
OFF = {"optimize_with_flowtigs": False}


# ------------------------------------------------------------------------------------------ small random instances

def small_graph(seed: int, cyclic: bool):
    """A small union of 1-3 weighted walks (weights 1-2) from S0/S1 to T0/T1; with cycles, detours go back to an
    earlier node of the walk (strongly connected components) or around new nodes, once or twice."""
    rnd = random.Random(seed)
    n = rnd.randint(3, 6)
    nodes = [f"v{i}" for i in range(n)]
    walks, weights = [], []
    counter = 0
    for _ in range(rnd.randint(1, 3)):
        middle = sorted(rnd.sample(range(n), rnd.randint(1, n)))
        walk = [f"S{rnd.randrange(2)}"] + [nodes[i] for i in middle] + [f"T{rnd.randrange(2)}"]
        if cyclic and len(walk) > 3 and rnd.random() < 0.8:
            p = rnd.randint(1, len(walk) - 2)
            reps = rnd.randint(1, 2)
            if p >= 2 and rnd.random() < 0.6:
                # back to an earlier node walk[b], then again along walk[b+1..p]
                b = rnd.randint(1, p - 1)
                walk = walk[:p + 1] + walk[b:p + 1] * reps + walk[p + 1:]
            else:
                cycle = [f"c{counter + j}" for j in range(rnd.randint(1, 2))]
                counter += len(cycle)
                walk = walk[:p + 1] + (cycle + [walk[p]]) * reps + walk[p + 1:]
        walks.append(walk)
        weights.append(rnd.randint(1, 2))
    G = nx.DiGraph()
    G.graph["id"] = f"small_{'cyc' if cyclic else 'dag'}_{seed}"
    for walk, w in zip(walks, weights):
        for u, v in zip(walk[:-1], walk[1:]):
            assert u != v
            if G.has_edge(u, v):
                G[u][v]["flow"] += w
            else:
                G.add_edge(u, v, flow=w)
    return G, walks, weights


def unit_decompositions(G: nx.DiGraph, limit: int = 20000) -> tuple:
    """All multisets of unit-weight source-to-sink walks of G (as tuples of nodes) whose superposition is the flow (at
    most `limit` of them), and whether this is all of them."""
    residual = {e: G.edges[e]["flow"] for e in G.edges()}
    sources = sorted(v for v in G.nodes() if G.in_degree(v) == 0)
    results = []

    def walks():
        out = []

        def dfs(v, walk):
            if G.out_degree(v) == 0:
                out.append(tuple(walk))
                return
            for w in sorted(G.successors(v)):
                if residual[(v, w)] > 0:
                    residual[(v, w)] -= 1
                    walk.append(w)
                    dfs(w, walk)
                    walk.pop()
                    residual[(v, w)] += 1

        for s in sources:
            dfs(s, [s])
        return out

    def rec(chosen, last):
        if len(results) >= limit:
            return
        if all(value == 0 for value in residual.values()):
            results.append(list(chosen))
            return
        for walk in walks():
            if last is not None and walk < last:
                continue
            for e in zip(walk[:-1], walk[1:]):
                residual[e] -= 1
            rec(chosen + [walk], walk)
            for e in zip(walk[:-1], walk[1:]):
                residual[e] += 1

    rec([], None)
    return results, len(results) < limit


def edges_of(walk_nodes) -> tuple:
    return tuple(zip(walk_nodes[:-1], walk_nodes[1:]))


def contains(big: tuple, small: tuple) -> bool:
    return any(big[i:i + len(small)] == small for i in range(len(big) - len(small) + 1))


def is_subsequence(big: tuple, small: list) -> bool:
    it = iter(big)
    return all(any(x == y for y in it) for x in small)


def check_flowtigs_on_decompositions(G, stG, decompositions):
    exact = {e: G.edges[e]["flow"] for e in G.edges()}
    result = flowtigs.maximal_flowtigs(stG, exact, back_arc=True)
    assert result["back_arc"] is None
    is_dag = isinstance(stG, fp.stDAG)
    for decomposition in decompositions:
        full = [edges_of((stG.source,) + walk + (stG.sink,)) for walk in decomposition]
        for walk, excess in result["walks"]:
            assert excess > 0
            assert any(contains(P, walk) for P in full), (walk, decomposition)
        for A, B, excess in result["pairs"]:
            assert excess > 0
            witnesses = [P for P in full if P[:len(B)] == B and P[len(P) - len(A):] == A]
            assert witnesses, (A, B, decomposition)
            safe_list = flowtigs.pair_safe_list(A, B, stG.source, stG.sink, is_dag)
            if safe_list is not None:
                assert any(is_subsequence(P, safe_list) for P in witnesses)
                assert any(all(Counter(P)[e] >= m for e, m in Counter(safe_list).items()) for P in witnesses)
        for cycle, r, p, excess in result["recurring"]:
            assert excess > 0 and r >= 1
            W = tuple(cycle) * r + tuple(cycle[:p])
            assert any(contains(P, W) for P in full), (cycle, r, p, decomposition)
    return result


# ------------------------------------------------------------------------------------------ brute-force soundness

@pytest.mark.parametrize("seed", range(40))
def test_flowtigs_sound_bruteforce_dag(seed):
    G, _, _ = small_graph(seed, cyclic=False)
    decompositions, _ = unit_decompositions(G)
    assert decompositions
    result = check_flowtigs_on_decompositions(G, fp.stDAG(G), decompositions)
    assert result["recurring"] == []


@pytest.mark.parametrize("seed", range(80))
def test_flowtigs_sound_bruteforce_cycles(seed):
    G, _, _ = small_graph(seed, cyclic=True)
    decompositions, _ = unit_decompositions(G)
    assert decompositions
    check_flowtigs_on_decompositions(G, fp.stDiGraph(G), decompositions)


def test_bruteforce_instances_exercise_all_kinds():
    kinds = Counter()
    for seed in range(80):
        G, _, _ = small_graph(seed, cyclic=True)
        stG = fp.stDiGraph(G)
        result = flowtigs.maximal_flowtigs(stG, {e: G.edges[e]["flow"] for e in G.edges()})
        kinds["walks"] += len(result["walks"]) > 0
        kinds["pairs"] += len(result["pairs"]) > 0
        kinds["recurring"] += len(result["recurring"]) > 0
        kinds["scc"] += stG.get_number_of_nontrivial_SCCs() > 0
    assert all(kinds[k] >= 5 for k in ["walks", "pairs", "recurring", "scc"]), kinds


def test_recurring_cycle_arithmetic():
    # s -> a -> b -> a -> ... -> t: the cycle a-b carries 10 more units than the walk entering it
    G = nx.DiGraph()
    G.add_edge("S", "a", flow=1)
    G.add_edge("a", "b", flow=11)
    G.add_edge("b", "a", flow=10)
    G.add_edge("b", "T", flow=1)
    stG = fp.stDiGraph(G)
    result = flowtigs.maximal_flowtigs(stG, {e: G.edges[e]["flow"] for e in G.edges()})
    recurring = {(c, r, p) for c, r, p, _ in result["recurring"]}
    # (a,b)(b,a) repeated: leakage 1 per round (at b), starting from 11
    assert ((("a", "b"), ("b", "a")), 10, 1) in recurring
    decomposition = [("S",) + ("a", "b") * 11 + ("T",)]
    check_flowtigs_on_decompositions(G, stG, [decomposition])


# ------------------------------------------------------------------------------------------ equal optima

def brute_force_min_walks(G, constraints=(), contiguous=False) -> int:
    best = None
    decompositions, complete = unit_decompositions(G, limit=50000)
    if not complete:
        pytest.skip("too many decompositions for the brute force")
    for decomposition in decompositions:
        walks = {edges_of(w) for w in decomposition}
        if contiguous:
            ok = all(any(contains(P, tuple(c)) for P in walks) for c in constraints)
        else:
            ok = all(any(set(c) <= set(P) for P in walks) for c in constraints)
        if ok and (best is None or len(walks) < best):
            best = len(walks)
    return best


def random_constraints(walks, seed, contiguous):
    rnd = random.Random(seed)
    result = []
    for _ in range(rnd.randint(1, 2)):
        edges = list(edges_of(rnd.choice(walks)))
        if contiguous:
            a = rnd.randrange(len(edges))
            b = rnd.randint(a + 1, min(len(edges), a + 3))
            result.append(edges[a:b])
        else:
            result.append(sorted(set(rnd.sample(edges, min(len(edges), rnd.randint(1, 3))))))
    return result


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("with_constraints", [False, True])
def test_mfd_dag_optimum_bruteforce(seed, with_constraints):
    G, walks, _ = small_graph(seed, cyclic=False)
    constraints = random_constraints(walks, seed, contiguous=True) if with_constraints else []
    expected = brute_force_min_walks(G, constraints, contiguous=True)
    for options in [ON, OFF, {**ON, "optimize_with_greedy": False}, {**ON, "optimize_with_unitig_contraction": True}]:
        m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=constraints,
                             optimization_options=dict(options), solver_options=SOLVER_OPTIONS)
        m.solve()
        assert m.is_solved() and m.is_valid_solution()
        assert len(m.get_solution()["paths"]) == expected, options


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("with_constraints", [False, True])
def test_mfd_cycles_optimum_bruteforce(seed, with_constraints):
    G, walks, _ = small_graph(seed, cyclic=True)
    constraints = random_constraints(walks, seed, contiguous=False) if with_constraints else []
    expected = brute_force_min_walks(G, constraints)
    for options in [ON, OFF, {**ON, "optimize_with_unitig_contraction": True},
                    {**ON, "optimize_with_safe_sequences": False}]:
        m = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=int, subset_constraints=constraints,
                                   optimization_options=dict(options), solver_options=SOLVER_OPTIONS)
        m.solve()
        assert m.is_solved() and m.is_valid_solution()
        assert len(m.get_solution()["walks"]) == expected, options


@pytest.mark.parametrize("seed", range(25))
def test_mfd_same_optimum_on_off_larger(seed):
    G, _, _ = random_graph(seed)
    values = []
    for options in [OFF, ON, {**ON, "optimize_with_greedy": False, "optimize_with_symmetry_breaking_weight_order": True}]:
        m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=dict(options), solver_options=SOLVER_OPTIONS)
        m.solve()
        assert m.is_solved() and m.is_valid_solution()
        values.append(len(m.get_solution()["paths"]))
    assert len(set(values)) == 1


@pytest.mark.parametrize("seed", range(25))
def test_mfd_cycles_same_optimum_on_off_larger(seed):
    G, _, _ = random_cyclic_graph(seed)
    values = []
    for options in [OFF, ON, {**ON, "optimize_with_unitig_contraction": True}]:
        m = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=int, optimization_options=dict(options), solver_options=SOLVER_OPTIONS)
        m.solve()
        assert m.is_solved() and m.is_valid_solution()
        values.append(len(m.get_solution()["walks"]))
    assert len(set(values)) == 1


def test_propagation_is_exercised():
    # The unique-layer propagation and the full multiplicities of recurring cycles add bounds on some instances
    added = 0
    for seed in range(40):
        for cyclic in [False, True]:
            G, _, _ = small_graph(seed, cyclic=cyclic)
            cls = fp.MinFlowDecompCycles if cyclic else fp.MinFlowDecomp
            m = cls(G, flow_attr="flow", weight_type=int, optimization_options={**ON, "optimize_with_greedy": False},
                    solver_options=SOLVER_OPTIONS)
            m.solve()
            model = getattr(m, "fd_model", None)
            if model is not None and model.solve_statistics.get("flowtigs_new_bounds", 0) > 0:
                added += 1
                off = cls(G, flow_attr="flow", weight_type=int, optimization_options={**OFF, "optimize_with_greedy": False},
                          solver_options=SOLVER_OPTIONS)
                off.solve()
                assert m.is_valid_solution()
                assert len(m.get_solution()["walks" if cyclic else "paths"]) == len(off.get_solution()["walks" if cyclic else "paths"])
    assert added >= 3


# ------------------------------------------------------------------------------------------ DAGs: equal to Khan et al.

def maximal(paths: set) -> set:
    return {p for p in paths if not any(q != p and contains(q, p) for q in paths)}


def core_flow_safe_paths(G) -> set:
    model = fp.kFlowDecomp(G, flow_attr="flow", k=max(1, fp.stDAG(G).get_width()),
                           optimization_options={"optimize_with_greedy": False}, solver_options=SOLVER_OPTIONS)
    return {tuple(p) for p in model._flowtig_safe_lists()}


@pytest.mark.parametrize("seed", range(40))
def test_dag_flow_safe_paths_equal_khan(seed):
    G, _, _ = random_graph(seed)
    khan = maximal({tuple(p) for p in sfd.compute_flow_decomp_safe_paths(G, "flow") if len(p) >= 2})
    assert core_flow_safe_paths(G) == khan


def test_dag_flow_safe_paths_equal_khan_real_graphs():
    import os
    folder = os.path.join(os.path.dirname(__file__), "acyclic_graphs")
    checked = 0
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".graph") or "zero_flow" in name:
            continue
        for G in fp.graphutils.read_graphs(os.path.join(folder, name))[:20]:
            if G.number_of_edges() == 0 or not fp.graphutils.check_flow_conservation(G, "flow"):
                continue
            khan = maximal({tuple(p) for p in sfd.compute_flow_decomp_safe_paths(G, "flow") if len(p) >= 2})
            assert core_flow_safe_paths(G) == khan
            checked += 1
    assert checked >= 2


def test_dag_default_is_flow_safe_paths_only():
    # Without optimize_with_flowtigs, the DAG pool gets exactly the flow-safe paths (a), no pair lists
    G, _, _ = random_graph(3)
    model = fp.kFlowDecomp(G, flow_attr="flow", k=3, optimization_options={"optimize_with_greedy": False}, solver_options=SOLVER_OPTIONS)
    assert "flowtigs_pairs" not in model.solve_statistics
    assert "optimize_with_flow_safe_paths" in model.solve_statistics["optimizations_applied"]
    model = fp.kFlowDecomp(G, flow_attr="flow", k=3, optimization_options={"optimize_with_greedy": False, "optimize_with_flow_safe_paths": False},
                           solver_options=SOLVER_OPTIONS)
    assert model._flowtig_safe_lists() == []


# ------------------------------------------------------------------------------------------ when the back arc is skipped

def test_back_arc_skipped_with_additional_starts_and_ignored_edges():
    G, walks, _ = small_graph(5, cyclic=True)
    node = sorted(v for v in G.nodes() if v.startswith("v"))[0]
    stG = fp.stDiGraph(G, additional_starts=[node])
    exact = {e: G.edges[e]["flow"] for e in G.edges()}
    assert flowtigs.maximal_flowtigs(stG, exact)["back_arc"] == "additional starts or ends"
    stG = fp.stDiGraph(G)
    exact.pop(sorted(exact)[0])
    assert flowtigs.maximal_flowtigs(stG, exact)["back_arc"] == "some edges are not exact (ignored)"
    # the models still solve, with the same optimum (here with an ignored edge)
    ignored = [sorted(G.edges())[0]]
    values = []
    for options in [OFF, ON]:
        m = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=int, elements_to_ignore=ignored,
                                   optimization_options=dict(options), solver_options=SOLVER_OPTIONS)
        m.solve()
        assert m.is_solved() and m.is_valid_solution()
        values.append(len(m.get_solution()["walks"]))
        if options is ON:
            assert m.fd_model.solve_statistics["flowtigs_back_arc"].startswith("skipped")
    assert values[0] == values[1]


def test_incompleteness_example():
    # s -> a -> b -> a -> t with flow 1: (a,b)(b,a)(a,t) is contained in the only walk, but its excess is 0
    G = nx.DiGraph()
    G.add_edge("S", "a", flow=1)
    G.add_edge("a", "b", flow=1)
    G.add_edge("b", "a", flow=1)
    G.add_edge("a", "T", flow=1)
    stG = fp.stDiGraph(G)
    result = flowtigs.maximal_flowtigs(stG, {e: G.edges[e]["flow"] for e in G.edges()})
    W = (("a", "b"), ("b", "a"), ("a", "T"))
    assert not any(contains(walk, W) for walk, _ in result["walks"])


# ------------------------------------------------------------------------------------------ a model declaring only the hooks

def test_tiny_model_gets_flowtigs():
    G, _, _ = random_graph(7)
    k = fp.stDAG(G).get_width()
    model = TinyFlowDecomp(G, "flow", k, optimization_options=ON)
    assert model.solve_statistics.get("flowtigs_back_arc") == "used"
    assert "optimize_with_flowtigs" in model.solve_statistics["optimizations_applied"] \
        or model.solve_statistics.get("flowtigs_walks", 0) == 0
    model.solve()
    assert model.is_solved()

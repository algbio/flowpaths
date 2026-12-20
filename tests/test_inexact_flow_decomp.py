"""
Tests for kInexactFlowDecomp and MinInexactFlowDecomp (inexact flows: an interval [lb, ub] on every edge).

The answers are compared with a brute-force oracle on tiny random DAGs: all multisets of k source-to-sink paths, with
all integer weights up to a bound (int weights), or an LP over the weights (float weights). Every optimization is
switched off (or on, for those off by default) one at a time, with the heuristics off so that the (M)ILP answers;
both HiGHS and Gurobi.
"""

import itertools
import math
import random

import highspy
import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import inexactflow
from flowpaths.utils import safetyflowdecomp as sfd

INF = float("inf")


def _gurobi_available():
    try:
        import gurobipy  # noqa: F401
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


HIGHS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "time_limit": 60}
SOLVERS = [HIGHS] + ([GUROBI] if _gurobi_available() else [])
SOLVER_IDS = ["highs", "gurobi"][:len(SOLVERS)]

# The heuristic decompositions answer most feasible k; without them, the (M)ILP does
NO_HEURISTICS = {"optimize_with_greedy": False, "optimize_with_catfish": False}
ALL_OFF = {
    **NO_HEURISTICS,
    "optimize_with_interval_tightening": False,
    "optimize_with_zero_edge_pruning": False,
    "optimize_with_exact_flow_delegation": False,
    "optimize_with_flow_safe_paths": False,
    "optimize_with_safe_sequences": False,
    "optimize_with_safe_zero_edges": False,
    "optimize_with_subpath_constraints_as_safe_sequences": False,
    "optimize_with_tight_weight_bounds": False,
    "optimize_with_weight_sum_lowerbound": False,
    "optimize_with_unitig_contraction": False,
    "optimize_with_constraint_gap_filling": False,
    "optimize_with_component_split": False,
    "use_weighted_cut_lowerbound": False,
    "use_flow_width_lowerbound": False,
    "use_safe_lists_lowerbound": False,
}
CONFIGS = {
    "default": {},
    "no_heuristics": NO_HEURISTICS,
    "all_off": ALL_OFF,
    "no_tightening": {**NO_HEURISTICS, "optimize_with_interval_tightening": False},
    "no_pruning": {**NO_HEURISTICS, "optimize_with_zero_edge_pruning": False},
    "no_delegation": {**NO_HEURISTICS, "optimize_with_exact_flow_delegation": False},
    "no_flow_safe_paths": {**NO_HEURISTICS, "optimize_with_flow_safe_paths": False},
    "only_flow_safe_paths": {**NO_HEURISTICS, "optimize_with_safe_sequences": False},
    "no_safety": {**NO_HEURISTICS, "optimize_with_flow_safe_paths": False, "optimize_with_safe_sequences": False,
                  "optimize_with_safe_zero_edges": False, "optimize_with_subpath_constraints_as_safe_sequences": False},
    "safe_paths": {**NO_HEURISTICS, "optimize_with_safe_paths": True, "optimize_with_safe_sequences": False},
    "antichain_selection": {**NO_HEURISTICS, "safe_lists_selection": "antichain"},
    "no_tight_bounds": {**NO_HEURISTICS, "optimize_with_tight_weight_bounds": False},
    "no_weight_sum_lowerbound": {**NO_HEURISTICS, "optimize_with_weight_sum_lowerbound": False},
    "contraction": {**NO_HEURISTICS, "optimize_with_unitig_contraction": True},
    "pfc": {**NO_HEURISTICS, "optimize_with_product_flow_conservation": True},
    "symmetry_breaking": {**NO_HEURISTICS, "optimize_with_symmetry_breaking_lexicographic_paths": True},
    "lp_tightening": {**NO_HEURISTICS, "optimize_with_lp_tightening_constraints": True},
    "no_lower_bounds": {**NO_HEURISTICS, "use_weighted_cut_lowerbound": False, "use_flow_width_lowerbound": False,
                        "use_safe_lists_lowerbound": False},
    "no_component_split": {**NO_HEURISTICS, "optimize_with_component_split": False},
    "greedy_only": {"optimize_with_catfish": False},
}


# ---------------------------------------------------------------------------------------------------- instances
def random_instance(seed: int, int_values: bool = True, allow_inf: bool = True, two_components: bool = False):
    """A random DAG on 4-5 nodes with intervals: planted around 1-3 weighted paths (mostly), or random."""
    rnd = random.Random(seed)
    G = nx.DiGraph()
    G.graph["id"] = f"random_ifd_{seed}"
    offsets = [0, 10] if two_components else [0]
    for offset in offsets:
        n = rnd.randint(4, 5) if not two_components else rnd.randint(3, 4)
        nodes = [str(offset + i) for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if j == i + 1 or rnd.random() < 0.45:
                    G.add_edge(nodes[i], nodes[j])
        flow = {e: 0 for e in G.edges() if e[0] in nodes}
        if rnd.random() < 0.8:
            H = G.subgraph(nodes)
            sources = [v for v in H.nodes() if H.in_degree(v) == 0]
            sinks = [v for v in H.nodes() if H.out_degree(v) == 0]
            paths = [p for s in sources for t in sinks for p in nx.all_simple_paths(H, s, t)]
            num_paths = 3 if seed % 3 == 0 else rnd.choice([1, 2, 2, 3])
            for path in (rnd.sample(paths, min(3, len(paths))) if seed % 3 == 0 else [rnd.choice(paths) for _ in range(num_paths)]):
                w = rnd.randint(1, 5) if int_values else round(rnd.uniform(0.5, 4), 2)
                for e in zip(path[:-1], path[1:]):
                    flow[e] += w
            for e, f in flow.items():
                lo = max(0, f - rnd.choice([0, 0, 1]))
                hi = f + rnd.choice([0, 1, 1, 2])
                if not int_values:
                    lo, hi = max(0.0, round(f - rnd.uniform(0, 1), 2)), round(f + rnd.uniform(0, 1), 2)
                G.edges[e]["lb"], G.edges[e]["ub"] = lo, hi
        else:
            for e in flow:
                lo = rnd.randint(0, 3)
                G.edges[e]["lb"], G.edges[e]["ub"] = lo, lo + rnd.randint(0, 3)
        if allow_inf and rnd.random() < 0.2:
            e = rnd.choice(list(flow))
            G.edges[e]["ub"] = INF
    return G


def random_constraint(G: nx.DiGraph, seed: int):
    """A subpath (two consecutive edges, if possible) of a source-to-sink path of G."""
    rnd = random.Random(seed + 1000)
    path = rnd.choice(st_paths(G))
    start = rnd.randint(0, max(0, len(path) - 3))
    return [list(zip(path[start:start + 3], path[start + 1:start + 3]))]


# ---------------------------------------------------------------------------------------------------- oracle
def st_paths(G: nx.DiGraph) -> list:
    sources = [v for v in G.nodes() if G.in_degree(v) == 0]
    sinks = [v for v in G.nodes() if G.out_degree(v) == 0]
    return [p for s in sources for t in sinks for p in nx.all_simple_paths(G, s, t)]


def _edge_sets(paths):
    return [set(zip(p[:-1], p[1:])) for p in paths]


def oracle_k(G: nx.DiGraph, k: int, weight_type=int, constraints=(), min_weight=1, minimize_total=False):
    """For int weights: the minimum total weight of a decomposition into k paths (if minimize_total), True if one
    exists, or None. For float weights: True / None (an LP per multiset of paths)."""
    paths = st_paths(G)
    sets = _edge_sets(paths)
    edges = [(e, G.edges[e]["lb"], G.edges[e]["ub"]) for e in G.edges()]
    best = None
    if weight_type == int:
        lbs = [math.ceil(lb) for _, lb, _ in edges]
        finite = [ub for _, _, ub in edges if ub != INF]
        cap = max([max(lbs, default=0), min_weight if constraints else 0] + [math.floor(u) for u in finite])
        for combo in itertools.combinations_with_replacement(range(len(paths)), k):
            for weights in itertools.product(range(cap + 1), repeat=k):
                ok = True
                for (e, lb, ub) in edges:
                    f = sum(w for idx, w in zip(combo, weights) if e in sets[idx])
                    if f < lb or f > ub:
                        ok = False
                        break
                if ok and constraints:
                    ok = all(any(w >= min_weight and set(c) <= sets[idx] for idx, w in zip(combo, weights))
                             for c in constraints)
                if ok:
                    if not minimize_total:
                        return True
                    total = sum(weights)
                    best = total if best is None or total < best else best
        return best
    # float weights: an LP over the weights of every multiset of paths
    assert not constraints
    for combo in itertools.combinations_with_replacement(range(len(paths)), k):
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        for _ in range(k):
            h.addVar(0, highspy.kHighsInf)
        for (e, lb, ub) in edges:
            idx = [j for j, p in enumerate(combo) if e in sets[p]]
            h.addRow(lb, highspy.kHighsInf if ub == INF else ub, len(idx), idx, [1.0] * len(idx))
        h.run()
        if h.getModelStatus() == highspy.HighsModelStatus.kOptimal:
            return True
    return None


def oracle_min_k(G: nx.DiGraph, weight_type=int, constraints=(), max_k=3):
    if not constraints and all(G.edges[e]["lb"] == 0 for e in G.edges()):
        return 0
    for k in range(1, max_k + 1):
        if oracle_k(G, k, weight_type, constraints):
            return k
    return None


# ---------------------------------------------------------------------------------------------------- tests
SEEDS = list(range(30))


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("config", list(CONFIGS), ids=list(CONFIGS))
def test_k_and_min_against_brute_force(config, solver):
    for seed in SEEDS:
        G = random_instance(seed)
        expected_min = oracle_min_k(G)
        for k in (1, 2, 3):
            expected = oracle_k(G, k) is not None
            model = fp.kInexactFlowDecomp(G, "lb", "ub", k=k, optimization_options=dict(CONFIGS[config]),
                                          solver_options=solver)
            model.solve()
            assert model.is_solved() == expected, (seed, k)
            if expected:
                assert model.is_valid_solution()
                assert len(model.get_solution()["paths"]) == k
            else:
                assert model.get_model_status() == "kInfeasible"
        model = fp.MinInexactFlowDecomp(G, "lb", "ub", optimization_options=dict(CONFIGS[config]), solver_options=solver)
        solved = model.solve()
        if expected_min is None:
            assert not solved or len(model.get_solution()["paths"]) > 3, seed
        else:
            assert solved, seed
            assert len(model.get_solution()["paths"]) == expected_min, seed
            assert model.is_valid_solution()
            assert all(w > 0 for w in model.get_solution()["weights"])
            assert model.solve_statistics["mifd_k"] == expected_min
            lower = model.get_lowerbound_k()
            assert lower is None or lower <= expected_min


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("config", ["default", "no_heuristics", "all_off", "no_safety", "contraction",
                                    "no_tight_bounds", "only_flow_safe_paths"])
def test_subpath_constraints_against_brute_force(config, solver):
    for seed in SEEDS[:10]:
        G = random_instance(seed, allow_inf=False)
        constraints = random_constraint(G, seed)
        expected_min = oracle_min_k(G, constraints=constraints)
        for k in (1, 2):
            expected = oracle_k(G, k, constraints=constraints) is not None
            model = fp.kInexactFlowDecomp(G, "lb", "ub", k=k, subpath_constraints=constraints,
                                          optimization_options=dict(CONFIGS[config]), solver_options=solver)
            model.solve()
            assert model.is_solved() == expected, (seed, k)
            if expected:
                assert model.is_valid_solution()
        model = fp.MinInexactFlowDecomp(G, "lb", "ub", subpath_constraints=constraints,
                                        optimization_options=dict(CONFIGS[config]), solver_options=solver)
        solved = model.solve()
        if expected_min is None:
            assert not solved or len(model.get_solution()["paths"]) > 3
        else:
            assert solved and len(model.get_solution()["paths"]) == expected_min, seed
            assert model.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("config", ["default", "no_heuristics", "all_off", "no_tightening", "no_flow_safe_paths",
                                    "no_lower_bounds", "pfc"])
def test_float_weights_against_brute_force(config, solver):
    for seed in SEEDS[:10]:
        G = random_instance(seed, int_values=(seed % 2 == 0))
        expected_min = oracle_min_k(G, weight_type=float)
        for k in (1, 2):
            expected = oracle_k(G, k, weight_type=float) is not None
            model = fp.kInexactFlowDecomp(G, "lb", "ub", k=k, weight_type=float,
                                          optimization_options=dict(CONFIGS[config]), solver_options=solver)
            model.solve()
            assert model.is_solved() == expected, (seed, k)
            if expected:
                assert model.is_valid_solution()
        model = fp.MinInexactFlowDecomp(G, "lb", "ub", weight_type=float, optimization_options=dict(CONFIGS[config]),
                                        solver_options=solver)
        solved = model.solve()
        if expected_min is None:
            assert not solved or len(model.get_solution()["paths"]) > 3
        else:
            assert solved and len(model.get_solution()["paths"]) == expected_min, seed
            assert model.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("config", ["default", "all_off", "no_tight_bounds", "no_weight_sum_lowerbound"])
def test_minimize_total_weight(config, solver):
    for seed in SEEDS[:8]:
        G = random_instance(seed, allow_inf=False)
        for k in (2, 3):
            expected = oracle_k(G, k, minimize_total=True)
            model = fp.kInexactFlowDecomp(G, "lb", "ub", k=k, minimize_total_weight=True,
                                          optimization_options=dict(CONFIGS[config]), solver_options=solver)
            model.solve()
            assert model.is_solved() == (expected is not None)
            if expected is not None:
                assert model.is_valid_solution()
                assert sum(model.get_solution()["weights"]) == expected, (seed, k)
                assert model.get_objective_value() == expected
        expected_min = oracle_min_k(G)
        model = fp.MinInexactFlowDecomp(G, "lb", "ub", minimize_total_weight=True,
                                        optimization_options=dict(CONFIGS[config]), solver_options=solver)
        if expected_min not in (None, 0):
            assert model.solve()
            assert len(model.get_solution()["paths"]) == expected_min
            assert sum(model.get_solution()["weights"]) == oracle_k(G, expected_min, minimize_total=True)


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
def test_component_split(solver):
    for seed in SEEDS[:10]:
        G = random_instance(seed, two_components=True)
        results = []
        for config in ("default", "no_component_split", "all_off"):
            model = fp.MinInexactFlowDecomp(G, "lb", "ub", optimization_options=dict(CONFIGS[config]),
                                            solver_options=solver)
            solved = model.solve()
            results.append(len(model.get_solution()["paths"]) if solved else None)
            if solved:
                assert model.is_valid_solution()
        assert results[0] == results[1] == results[2], seed


def test_component_split_is_used():
    G = nx.DiGraph()
    for offset in (0, 10):
        G.add_edge(f"{offset}", f"{offset + 1}", lb=3, ub=4)
        G.add_edge(f"{offset}", f"{offset + 2}", lb=1, ub=1)
        G.add_edge(f"{offset + 1}", f"{offset + 3}", lb=2, ub=5)
        G.add_edge(f"{offset + 2}", f"{offset + 3}", lb=1, ub=2)
    model = fp.MinInexactFlowDecomp(G, "lb", "ub", optimization_options=NO_HEURISTICS)
    assert model.solve()
    assert model.solve_statistics["mifd_method"] == "component_split"
    assert len(model.get_solution()["paths"]) == 4
    assert model.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
def test_exact_flow_delegation(solver):
    # lb = ub everywhere: a flow decomposition
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 6), ("s", "b", 7), ("a", "b", 2), ("a", "c", 4), ("b", "c", 9), ("c", "d", 6),
                    ("c", "t", 7), ("d", "t", 6)]:
        G.add_edge(u, v, lb=f, ub=f, flow=f)
    mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=solver)
    mfd.solve()
    for options in ({}, {"optimize_with_exact_flow_delegation": False}, ALL_OFF):
        model = fp.MinInexactFlowDecomp(G, "lb", "ub", optimization_options=dict(options), solver_options=solver)
        assert model.solve()
        assert len(model.get_solution()["paths"]) == len(mfd.get_solution()["paths"])
        assert model.is_valid_solution()
        delegated = options.get("optimize_with_exact_flow_delegation", True)
        assert (model.solve_statistics["mifd_method"] == "exact_flow_delegation") == delegated
        for k in (2, 3, 4):
            kmodel = fp.kInexactFlowDecomp(G, "lb", "ub", k=k, optimization_options=dict(options), solver_options=solver)
            kmodel.solve()
            assert kmodel.is_solved() == (k >= len(mfd.get_solution()["paths"]))
            if kmodel.is_solved():
                assert kmodel.is_valid_solution()
            assert ("optimize_with_exact_flow_delegation" in kmodel.solve_statistics["optimizations_applied"]) == delegated
    # The intervals become exact by the tightening: [0, 10] at a node whose other edges are exact
    G2 = nx.DiGraph()
    G2.add_edge("s", "a", lb=0, ub=10)
    G2.add_edge("a", "t", lb=3, ub=3)
    G2.add_edge("a", "u", lb=4, ub=4)
    model = fp.MinInexactFlowDecomp(G2, "lb", "ub", solver_options=solver)
    assert model.solve() and model.solve_statistics["mifd_method"] == "exact_flow_delegation"
    assert len(model.get_solution()["paths"]) == 2 and model.is_valid_solution()


def test_infeasible_intervals():
    # flow conservation is violated by every choice in the intervals
    G = nx.DiGraph()
    G.add_edge("s", "a", lb=1, ub=2)
    G.add_edge("a", "t", lb=5, ub=6)
    for options in ({}, ALL_OFF):
        model = fp.MinInexactFlowDecomp(G, "lb", "ub", optimization_options=dict(options))
        assert not model.solve()
        assert model.get_lowerbound_k() is None or options
        kmodel = fp.kInexactFlowDecomp(G, "lb", "ub", k=2, optimization_options=dict(options))
        assert not kmodel.solve()
        assert kmodel.get_model_status() == "kInfeasible"
    # no integer in the interval (int weights), but feasible with float weights
    G = nx.DiGraph()
    G.add_edge("s", "a", lb=1.2, ub=1.8)
    G.add_edge("a", "t", lb=1.0, ub=2.0)
    assert not fp.MinInexactFlowDecomp(G, "lb", "ub").solve()
    model = fp.MinInexactFlowDecomp(G, "lb", "ub", weight_type=float)
    assert model.solve() and len(model.get_solution()["paths"]) == 1 and model.is_valid_solution()
    # malformed intervals raise
    for lb, ub in ((3, 2), (-1, 2), (INF, INF)):
        G = nx.DiGraph()
        G.add_edge("s", "t", lb=lb, ub=ub)
        with pytest.raises(ValueError):
            fp.kInexactFlowDecomp(G, "lb", "ub", k=1)
    G = nx.DiGraph()
    G.add_edge("s", "t", lb=1)
    with pytest.raises(ValueError):
        fp.MinInexactFlowDecomp(G, "lb", "ub")


def test_unbounded_and_ignored_edges():
    G = nx.DiGraph()
    G.add_edge("s", "a", lb=0, ub=INF)
    G.add_edge("a", "b", lb=3, ub=4)
    G.add_edge("a", "c", lb=5, ub=5)
    G.add_edge("b", "t", lb=0, ub=INF)
    G.add_edge("c", "t")
    for options in ({}, ALL_OFF, NO_HEURISTICS):
        model = fp.MinInexactFlowDecomp(G, "lb", "ub", elements_to_ignore=[("c", "t")],
                                        optimization_options=dict(options))
        assert model.solve()
        assert len(model.get_solution()["paths"]) == 2
        assert model.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
def test_node_intervals(solver):
    G = nx.DiGraph()
    for v, lb, ub in [("s", 5, 6), ("a", 2, 3), ("b", 2, 4), ("t", 5, 6)]:
        G.add_node(v, lb=lb, ub=ub)
    G.add_edges_from([("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")])
    for options in ({}, ALL_OFF):
        model = fp.MinInexactFlowDecomp(G, "lb", "ub", flow_attr_origin="node", optimization_options=dict(options),
                                        solver_options=solver)
        assert model.solve()
        solution = model.get_solution()
        assert len(solution["paths"]) == 2 and model.is_valid_solution()
        assert all(p[0] == "s" and p[-1] == "t" for p in solution["paths"])
        kmodel = fp.kInexactFlowDecomp(G, "lb", "ub", k=1, flow_attr_origin="node", optimization_options=dict(options),
                                       solver_options=solver)
        assert not kmodel.solve()


def test_all_lower_bounds_zero():
    G = nx.DiGraph()
    G.add_edge("s", "a", lb=0, ub=3)
    G.add_edge("a", "t", lb=0, ub=0)
    G.add_edge("s", "t", lb=0, ub=1)
    model = fp.MinInexactFlowDecomp(G, "lb", "ub")
    assert model.solve() and model.get_solution()["paths"] == []
    kmodel = fp.kInexactFlowDecomp(G, "lb", "ub", k=2)
    assert kmodel.solve() and kmodel.get_solution()["weights"] == [0, 0] and kmodel.is_valid_solution()


def test_inexact_flow_safe_paths_soundness():
    # The one-edge windows with lower bound 0 were reported as safe; infinite upper bounds gave nan excesses
    G = nx.DiGraph()
    G.add_edge("s", "a", lb=0, ub=5)
    G.add_edge("a", "b", lb=4, ub=5)
    G.add_edge("b", "t", lb=4, ub=INF)
    G.add_edge("b", "u", lb=0, ub=INF)
    G.add_edge("a", "u", lb=0, ub=1)
    paths = sfd.compute_inexact_flow_decomp_safe_paths(G, "lb", "ub", [["s", "a", "b", "t"]])
    assert [("s", "a")] not in paths
    assert all(len(p) > 0 for p in paths)
    # (a, b) is safe, and no safe path extends past b (an unbounded edge leaves it)
    assert any(("a", "b") in p for p in paths)
    assert not any(("a", "b") in p and ("b", "t") in p for p in paths)
    # the exact-flow version is unchanged
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 3), ("a", "b", 3), ("b", "t", 2), ("b", "c", 1), ("c", "t", 1)]:
        G.add_edge(u, v, flow=f)
    assert sorted(map(tuple, sfd.compute_flow_decomp_safe_paths(G, "flow"))) == sorted(
        [(("s", "a"), ("a", "b"), ("b", "t")), (("s", "a"), ("a", "b"), ("b", "c"), ("c", "t"))])


def test_safe_paths_are_in_every_solution():
    # every inexact flow-safe path lies in a path of positive weight of every brute-force solution with <= 3 paths
    for seed in SEEDS:
        G = random_instance(seed)
        instance = inexactflow.prepare_instance(G, "lb", "ub", [], int, [], {}, {})
        if not instance.is_feasible():
            continue
        paths = st_paths(G)
        sets = _edge_sets(paths)
        for safe in instance.safe_paths:
            for k in (1, 2):
                for combo in itertools.combinations_with_replacement(range(len(paths)), k):
                    for weights in itertools.product(range(1, 6), repeat=k):
                        if all(G.edges[e]["lb"] <= sum(w for i, w in zip(combo, weights) if e in sets[i]) <= G.edges[e]["ub"]
                               for e in G.edges()):
                            assert any(set(safe) <= sets[i] for i in combo), (seed, safe)


def test_tightening_and_pruning():
    G = nx.DiGraph()
    G.add_edge("s", "a", lb=0, ub=10)
    G.add_edge("a", "b", lb=4, ub=6)
    G.add_edge("a", "c", lb=0, ub=0)
    G.add_edge("c", "t", lb=0, ub=3)
    G.add_edge("b", "t", lb=0, ub=5)
    G.add_edge("s", "t", lb=0, ub=2)
    instance = inexactflow.prepare_instance(G, "lb", "ub", [], int, [], {}, {})
    W = instance.G_work
    assert ("a", "c") not in W.edges() and ("c", "t") not in W.edges()
    assert (W.edges["s", "a"][inexactflow.LB_ATTR], W.edges["s", "a"][inexactflow.UB_ATTR]) == (4, 5)
    assert (W.edges["b", "t"][inexactflow.LB_ATTR], W.edges["b", "t"][inexactflow.UB_ATTR]) == (4, 5)
    model = fp.MinInexactFlowDecomp(G, "lb", "ub")
    assert model.solve() and len(model.get_solution()["paths"]) == 1
    assert {"optimize_with_interval_tightening", "optimize_with_zero_edge_pruning"} <= model.solve_statistics["optimizations_applied"]


def test_lower_bound_weighted_cut():
    # one edge needs at least 3 paths: lb 9, every path through it has weight at most 3
    G = nx.DiGraph()
    G.add_edge("s", "a", lb=9, ub=9)
    for x in ("b", "c", "d"):
        G.add_edge("a", x, lb=0, ub=3)
        G.add_edge(x, "t", lb=0, ub=3)
    model = fp.MinInexactFlowDecomp(G, "lb", "ub", optimization_options={"optimize_with_interval_tightening": False})
    assert model.get_lowerbound_k() == 3
    model = fp.MinInexactFlowDecomp(G, "lb", "ub", optimization_options={
        "optimize_with_interval_tightening": False, "use_weighted_cut_lowerbound": False})
    assert model.get_lowerbound_k() == 1
    assert model.solve() and len(model.get_solution()["paths"]) == 3


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
def test_options_on_larger_instances(solver):
    # every configuration gives the same minimum on planted instances with 6-8 nodes
    for seed in range(6):
        rnd = random.Random(100 + seed)
        n = rnd.randint(6, 8)
        G = nx.DiGraph()
        flow = {}
        for _ in range(rnd.randint(3, 4)):
            path = [0] + sorted(rnd.sample(range(1, n - 1), rnd.randint(1, n - 2))) + [n - 1]
            w = rnd.randint(1, 9)
            for u, v in zip(path[:-1], path[1:]):
                flow[(str(u), str(v))] = flow.get((str(u), str(v)), 0) + w
        for (u, v), f in flow.items():
            G.add_edge(u, v, lb=max(0, f - rnd.randint(0, 2)), ub=f + rnd.randint(0, 2))
        answers = set()
        for config in CONFIGS:
            model = fp.MinInexactFlowDecomp(G, "lb", "ub", optimization_options=dict(CONFIGS[config]),
                                            solver_options=solver)
            assert model.solve()
            assert model.is_valid_solution()
            answers.add(len(model.get_solution()["paths"]))
        assert len(answers) == 1, (seed, answers)

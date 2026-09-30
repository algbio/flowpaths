"""
Tests of the restricted-weight probe and of the forced weights (flowpaths/utils/restrictedweights.py):

- the forced facts (F1), (F2) against brute force: every decomposition of small random DAGs into at most k paths;
- (L1) and the counting constraints never cut off a solution: the same kFlowDecomp feasibility with the options on and
  off at k = width, width + 1, width + 2, and the same MinFlowDecomp optimum (the loop over k, where all paths have
  positive weight), also with subpath constraints, ignored and zero-flow edges, contraction, component split;
- the probe is exact (same optimum as without it, both engines and encodings, free layers, both solvers), and it is
  complete: with W = the weights of an optimal decomposition, it finds a decomposition at k = OPT (so the safety
  optimizations keep a solution of the restricted problem, by the symmetry of the weight domain);
- the candidate sets W and the registry of the options.
"""

import itertools
import random
from collections import Counter

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import antichains, optimizationoptions
from flowpaths.utils import restrictedweights as rw

from test_contraction import random_graph, random_subpaths
from test_antichain_weights import dense_graph, series_splits, with_zero_edges

HIGHS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "time_limit": 60}
NO_GREEDY = {"optimize_with_greedy": False}
PROBE = {"optimize_with_restricted_weights_probe": True, "restricted_weights_time_fraction": 1.0}
FORCED = {"optimize_with_forced_weights": True}
COUNTS = {"optimize_with_forced_weight_counts": True}


def gurobi_available():
    try:
        import gurobipy
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


# ------------------------------------------------------------------------------------------ brute force

def st_paths(G):
    sources = [v for v in G.nodes() if G.in_degree(v) == 0]
    sinks = [v for v in G.nodes() if G.out_degree(v) == 0]
    result = []
    for s in sources:
        for t in sinks:
            result += [list(zip(p[:-1], p[1:])) for p in nx.all_simple_paths(G, s, t)]
    return result


def positive_decompositions(G, max_paths: int):
    """All decompositions of the flow of G into at most `max_paths` paths of positive integer weight (as multisets)."""
    paths = st_paths(G)
    flow0 = {e: G.edges[e]["flow"] for e in G.edges()}
    found = []

    def rec(start, residual, chosen):
        if all(value == 0 for value in residual.values()):
            found.append(list(chosen))
            return
        if len(chosen) == max_paths:
            return
        for index in range(start, len(paths)):
            bottleneck = min(residual[e] for e in paths[index])
            for w in range(1, bottleneck + 1):
                for e in paths[index]:
                    residual[e] -= w
                chosen.append((index, w))
                rec(index, residual, chosen)
                chosen.pop()
                for e in paths[index]:
                    residual[e] += w

    rec(0, dict(flow0), [])
    return paths, found


def small_graph(seed):
    G, paths, weights = (dense_graph if seed % 2 else random_graph)(seed)
    return G, paths, weights


def brute_force_graph(seed):
    rnd = random.Random(seed)
    G, paths, weights = random_graph(seed, n=rnd.randint(4, 7), num_paths=rnd.randint(3, 5), max_weight=4, subdivide=0.2)
    return G, paths, weights


@pytest.mark.parametrize("seed", range(120))
def test_forced_facts_on_all_decompositions(seed):
    G, truth_paths, truth_weights = brute_force_graph(seed)
    if len(st_paths(G)) > 14 or sum(G.edges[e]["flow"] for e in G.edges() if G.in_degree(e[0]) == 0) > 16:
        pytest.skip("too large for brute force")
    stG = fp.stDAG(G)
    exact = {e: G.edges[e]["flow"] for e in G.edges()}
    structure = antichains.compute_antichain_structure(stG, exact, 0.0, 1e-9)
    width = structure.width
    paths, decompositions = positive_decompositions(G, width + 2)
    assert decompositions, "the ground truth is a decomposition"
    ones = {e for e, value in exact.items() if value == 1}
    # (F1): the largest antichain of edges with flow 1
    big = len(exact) + 1
    result = antichains.max_weight_antichain(stG, exact, {e: (big if e in ones else 1) for e in exact if exact[e] > 0}, 0.0)
    c1 = sum(1 for e in result[1] if e in ones) if ones else 0
    candidate_antichains = [structure.leftmost, structure.rightmost]
    candidate_antichains += [[c for c in cut if c in exact and exact[c] > 0] for cut in stG.get_level_cuts()]
    for decomposition in decompositions:
        j = len(decomposition)
        weights = Counter(w for _, w in decomposition)
        # (F1) an edge of flow 1 is on exactly one path, of weight 1
        for e in ones:
            on = [w for index, w in decomposition if e in paths[index]]
            assert on == [1]
        assert weights[1] >= c1
        # (F2) for every antichain A: sum_m max(0, c_A(m) - n_m) <= j - |A| (<= k - |A| for every k >= j)
        for A in candidate_antichains:
            if not A:
                continue
            c = Counter(exact[e] for e in A)
            assert sum(max(0, c[m] - weights[m]) for m in c) <= j - len(A), (A, decomposition)


# ------------------------------------------------------------------------------------------ on/off: the same results

def cases(seed: int):
    G, paths, weights = small_graph(seed)
    rnd = random.Random(seed)
    result = [("plain", G, {})]
    result.append(("zero_edges", with_zero_edges(G, seed), {}))
    result.append(("subpaths", G, {"subpath_constraints": random_subpaths(paths, seed)}))
    ignored = [e for e in sorted(G.edges()) if rnd.random() < 0.2]
    H = G.copy()
    for e in ignored:
        H.edges[e]["flow"] += rnd.randint(0, 5)  # the flow of an ignored edge is arbitrary
    result.append(("ignored", H, {"elements_to_ignore": ignored}))
    result.append(("splits", series_splits(seed), {}))
    # two components (the component split)
    U = nx.union(G, nx.relabel_nodes(series_splits(seed + 1), lambda v: f"c2_{v}"))
    result.append(("components", U, {}))
    return result


MFD_CONFIGS = [
    ("off", {}),
    ("probe_mfdw", {**PROBE, "restricted_weights_engine": "mfdw"}),
    ("probe_layered_z", {**PROBE, "restricted_weights_engine": "layered"}),
    ("probe_layered_y", {**PROBE, "restricted_weights_engine": "layered", "restricted_weights_encoding": "y"}),
    ("probe_stages", {**PROBE, "restricted_weights_set": "antichain,flows,flows_diffs,mingenset_flows"}),
    ("probe_free", {**PROBE, "restricted_weights_engine": "layered", "restricted_weights_free_layers": 1,
                    "restricted_weights_set": "antichain"}),
    ("probe_counts", {**PROBE, **COUNTS, "restricted_weights_engine": "layered"}),
    ("forced", FORCED),
    ("counts", COUNTS),
    ("forced_counts", {**FORCED, **COUNTS}),
]


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("extra", [{}, {"optimize_with_unitig_contraction": True},
                                   {"optimize_with_antichain_weights": True, "optimize_with_flow_safe_sequences": True,
                                    "safe_lists_selection": "incompatible_lex", "optimize_with_symmetry_breaking_weight_order": True},
                                   {"optimize_with_safe_sequences": False, "optimize_with_flow_safe_paths": False},
                                   {"mode": "auto"}],
                         ids=["base", "unitigs", "safety", "no_safety", "auto"])
def test_min_flow_decomp_same_optimum(seed, extra):
    for name, G, kwargs in cases(seed):
        objectives = {}
        for config, options in MFD_CONFIGS:
            model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={**NO_GREEDY, **extra, **options},
                                     solver_options=HIGHS, **kwargs)
            model.solve()
            assert model.is_solved(), (name, config)
            assert model.is_valid_solution(), (name, config)
            assert all(w > 0 for w in model.get_solution()["weights"])
            objectives[config] = model.get_objective_value()
        assert len(set(objectives.values())) == 1, (name, objectives)


@pytest.mark.skipif(not gurobi_available(), reason="Gurobi is not available")
@pytest.mark.parametrize("seed", range(15))
def test_min_flow_decomp_same_optimum_gurobi(seed):
    for name, G, kwargs in cases(seed):
        objectives = {}
        for config, options in MFD_CONFIGS:
            for solver_options in (HIGHS, GUROBI):
                model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={**NO_GREEDY, **options},
                                         solver_options=solver_options, **kwargs)
                model.solve()
                assert model.is_solved() and model.is_valid_solution(), (name, config)
                objectives[(config, solver_options["external_solver"])] = model.get_objective_value()
        assert len(set(objectives.values())) == 1, (name, objectives)


def test_min_flow_decomp_float_weights():
    for seed in range(12):
        for name, G, kwargs in cases(seed):
            objectives = set()
            for config, options in MFD_CONFIGS:
                model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float, optimization_options={**NO_GREEDY, **options},
                                         solver_options=HIGHS, **kwargs)
                model.solve()
                assert model.is_solved() and model.is_valid_solution(), (name, config)
                objectives.add(model.get_objective_value())
            assert len(objectives) == 1, (seed, name, objectives)


@pytest.mark.parametrize("seed", range(30))
def test_kflowdecomp_same_feasibility(seed):
    # Not in the loop of MinFlowDecomp: the paths may have weight 0, and only the facts valid for every decomposition
    # into k paths are used
    for name, G, kwargs in cases(seed):
        if name == "components":
            continue
        ignored = set(kwargs.get("elements_to_ignore", []))
        stG = fp.stDAG(G)
        exact = {e: G.edges[e]["flow"] for e in G.edges() if e not in ignored}
        width = antichains.compute_antichain_structure(stG, exact, 0.0, 1e-9).width
        for k in [width, width + 1, width + 2]:
            results = dict()
            for config, options in [("off", {}), ("forced", FORCED), ("counts", COUNTS), ("forced_counts", {**FORCED, **COUNTS}),
                                    ("forced_counts_ac", {**FORCED, **COUNTS, "optimize_with_antichain_weights": True,
                                                          "optimize_with_symmetry_breaking_weight_order": True})]:
                model = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, optimization_options={**NO_GREEDY, **options},
                                       solver_options=HIGHS, **kwargs)
                model.solve()
                results[config] = model.is_solved()
                if model.is_solved():
                    assert model.is_valid_solution()
            assert len(set(results.values())) == 1, (name, k, results)


# ------------------------------------------------------------------------------------------ completeness of the probe

PROBE_RAN_AT_OPTIMUM = []

@pytest.mark.parametrize("seed", range(60))
@pytest.mark.parametrize("engine,encoding,antichain", [("layered", "z", False), ("layered", "y", False), ("mfdw", "z", False),
                                                       ("layered", "z", True)])
def test_probe_with_optimal_weights_certifies(seed, engine, encoding, antichain):
    # With W = the weights of an optimal decomposition, the probe at k = OPT is feasible (also with all the layer-based
    # safety optimizations), and certifies the optimum
    G, paths, weights = dense_graph(seed) if seed % 3 else small_graph(seed)
    plain = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=NO_GREEDY, solver_options=HIGHS)
    plain.solve()
    optimum = plain.get_objective_value()
    W = sorted(set(plain.get_solution()["weights"]))
    options = {**NO_GREEDY, **PROBE, "restricted_weights_set": W, "restricted_weights_engine": engine,
               "restricted_weights_encoding": encoding, "optimize_with_antichain_weights": antichain,
               "optimize_with_flow_safe_sequences": True, "safe_lists_selection": "incompatible_lex",
               "optimize_with_symmetry_breaking_weight_order": True, "optimize_with_component_split": False,
               "optimize_with_forced_weights": True}
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=options, solver_options=HIGHS)
    model.solve()
    assert model.is_solved() and model.is_valid_solution() and model.get_objective_value() == optimum
    statuses = model._bounds_statistics.get("restricted_weights_probe_status", [])
    at_optimum = [s for s in statuses if s[0] == optimum]
    for status in at_optimum:
        assert status[3] == "solved", statuses
    if at_optimum:
        assert model._bounds_statistics["restricted_weights_probe_certified"] == optimum
        PROBE_RAN_AT_OPTIMUM.append(seed)
    for status in statuses:
        if status[0] < optimum:
            assert status[3] != "solved"


def test_probe_with_subpath_constraints_uses_the_layered_engine():
    G, paths, weights = random_graph(3)
    constraints = random_subpaths(paths, 3)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=constraints,
                             optimization_options={**NO_GREEDY, **PROBE, "restricted_weights_set": sorted(set(weights))},
                             solver_options=HIGHS)
    model.solve()
    assert model.is_solved() and model.is_valid_solution()
    for status in model._bounds_statistics.get("restricted_weights_probe_status", []):
        assert status[2] == "layered"


# ------------------------------------------------------------------------------------------ the candidate sets

def test_candidate_weights():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 7), ("a", "b", 3), ("a", "c", 4), ("b", "d", 3), ("c", "d", 4), ("d", "t", 7), ("s", "t", 2)]:
        G.add_edge(u, v, flow=f)
    assert rw.candidate_weights(G, "flow", [], int, "flows") == [2, 3, 4, 7]
    assert rw.candidate_weights(G, "flow", [], int, "flows_pow2") == [1, 2, 3, 4, 7]
    # in/out differences at a (7-3, 7-4), and at d
    assert rw.candidate_weights(G, "flow", [], int, "flows_diffs") == [2, 3, 4, 7]
    assert rw.candidate_weights(G, "flow", [("s", "t")], int, "flows") == [3, 4, 7]
    assert set(rw.candidate_weights(G, "flow", [], int, "antichain")) <= {2, 3, 4, 7}
    assert set(rw.candidate_weights(G, "flow", [], int, "greedy_flows")) >= {2, 3, 4, 7}
    generating = rw.candidate_weights(G, "flow", [], int, "mingenset", solver_options=HIGHS)
    assert len(generating) >= 2
    assert rw.candidate_weights(G, "flow", [], int, [5, 1, 5, 0]) == [1, 5]
    with pytest.raises(ValueError):
        rw.candidate_weights(G, "flow", [], int, "nonsense")


def test_options_are_registered():
    known = optimizationoptions.get_known_optimization_options()
    for key in ["optimize_with_restricted_weights_probe", "restricted_weights_set", "restricted_weights_time_fraction",
                "restricted_weights_time_limit", "restricted_weights_encoding", "restricted_weights_free_layers",
                "restricted_weights_engine", "optimize_with_forced_weights", "optimize_with_forced_weight_counts",
                "restricted_weights_domain", "positive_path_weights"]:
        assert key in known


def test_forced_weight_statistics():
    # A safe list through an edge of flow 1: its layer gets weight 1 (L1)
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 5), ("a", "b", 1), ("a", "c", 4), ("b", "d", 1), ("c", "d", 4), ("d", "e", 2), ("d", "g", 3),
                    ("e", "t", 2), ("g", "t", 3), ("s", "t", 1)]:
        G.add_edge(u, v, flow=f)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int,
                             optimization_options={**NO_GREEDY, **FORCED, **COUNTS}, solver_options=HIGHS)
    model.solve()
    assert model.is_solved() and model.is_valid_solution()
    stats = model.solve_statistics
    assert stats.get("forced_weights_layers", 0) >= 1
    assert stats.get("forced_weights_count_rows", 0) >= 1

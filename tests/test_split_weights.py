"""
Tests of the split weights (flowpaths/utils/splitweights.py), the cut-order symmetry breaking
(AbstractPathModelDAG._apply_symmetry_breaking_cut_order) and the path LP / heuristic decompositions
(flowpaths/utils/pathlp.py); notes/28.
"""

import collections
import itertools
import random
from collections import Counter

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import mfdbounds, optimizationoptions, pathlp
from flowpaths.utils import splitweights as spw

from test_restricted_weights import (HIGHS, GUROBI, brute_force_graph, cases, gurobi_available,
                                     positive_decompositions, st_paths)
from test_contraction import random_graph

SPLIT = {"use_split_weights_lowerbound": True, "optimize_with_split_weights": True}
CUT = {"optimize_with_symmetry_breaking_cut_order": True}


# ------------------------------------------------------------------------------------------ multisets
def _all_multisets(total: int, size: int):
    def rec(prefix, start, remaining, left):
        if left == 0:
            if remaining == 0:
                yield tuple(prefix)
            return
        for v in range(start, remaining + 1):
            if v * left > remaining:
                break
            yield from rec(prefix + [v], v, remaining - v, left - 1)
    yield from rec([], 1, total, size)


def _coarsen(rnd, W, t):
    W = list(W)
    while len(W) > t:
        i, j = rnd.sample(range(len(W)), 2)
        merged = W[i] + W[j]
        W = [x for index, x in enumerate(W) if index not in (i, j)] + [merged]
    return Counter(W)


@pytest.mark.parametrize("seed", range(300))
def test_pair_refinements_brute_force(seed):
    rnd = random.Random(seed)
    k = rnd.randint(3, 6)
    W = [rnd.randint(1, 7) for _ in range(k)]
    j1, j2 = rnd.choice([1, 2]), rnd.choice([1, 2])
    if k - j1 < 1 or k - j2 < 1:
        pytest.skip("too small")
    V1, V2 = _coarsen(rnd, W, k - j1), _coarsen(rnd, W, k - j2)
    status, candidates = spw.pair_refinements(V1, j1, V2, j2)
    brute = {M for M in _all_multisets(sum(W), k) if spw.refines(Counter(M), V1, j1) and spw.refines(Counter(M), V2, j2)}
    assert tuple(sorted(W)) in brute
    if status == "finite":
        assert candidates == brute
    if j1 == j2 == 1 and V1 != V2:
        # never free (module documentation, §3)
        assert status == "finite"


@pytest.mark.parametrize("seed", range(200))
def test_refines_brute_force(seed):
    rnd = random.Random(seed)
    k = rnd.randint(2, 6)
    W = Counter(rnd.randint(1, 6) for _ in range(k))
    t = rnd.randint(1, k)
    V = Counter(rnd.randint(1, 8) for _ in range(t))
    # brute force: all assignments of the elements of W to the elements of V
    elements, targets = list(W.elements()), list(V.elements())
    expected = False
    for assignment in itertools.product(range(t), repeat=k):
        sums = [0] * t
        for e, a in zip(elements, assignment):
            sums[a] += e
        if sums == targets and all(a in assignment for a in range(t)):
            expected = True
            break
    assert spw.refines(W, V, k - t) == expected


# ------------------------------------------------------------------------------------------ graphs
def _small(seed):
    G, paths, weights = brute_force_graph(seed)
    if len(st_paths(G)) > 14 or sum(G.edges[e]["flow"] for e in G.edges() if G.in_degree(e[0]) == 0) > 16:
        return None
    return G


def _with_zero_edge(G, seed):
    H = G.copy()
    rnd = random.Random(seed)
    nodes = list(nx.topological_sort(H))
    for _ in range(20):
        a, b = sorted(rnd.sample(range(len(nodes)), 2))
        u, v = nodes[a], nodes[b]
        # (keep the sources and sinks)
        if not H.has_edge(u, v) and H.out_degree(u) > 0 and H.in_degree(v) > 0:
            H.add_edge(u, v, flow=0)
            return H
    return H


def _st_paths_avoiding_zero(stG, flows):
    H = nx.DiGraph()
    H.add_edges_from(e for e in stG.edges() if not (e in flows and flows[e] == 0))
    if stG.source not in H or stG.sink not in H:
        return []
    return [list(zip(p[:-1], p[1:])) for p in nx.all_simple_paths(H, stG.source, stG.sink)]


@pytest.mark.parametrize("seed", range(80))
@pytest.mark.parametrize("zero", [False, True])
def test_cuts_are_one_crossing(seed, zero):
    G, _, _ = random_graph(seed)
    if zero:
        G = _with_zero_edge(G, seed)
    stG = fp.stDAG(G)
    flows = mfdbounds.get_constrained_flows(stG, "flow", [])
    cuts = spw.one_crossing_cuts(stG, flows, with_edges=True)
    assert cuts
    paths = _st_paths_avoiding_zero(stG, flows)
    for name, V, edges in cuts:
        positive = {e for e in edges if flows.get(e, 0) > 0}
        assert Counter(flows[e] for e in positive) == V
        for p in paths:
            if not any(flows.get(e, 0) > 0 for e in p):
                continue
            assert sum(1 for e in p if e in positive) == 1, (name, p)


@pytest.mark.parametrize("seed", range(150))
@pytest.mark.parametrize("zero", [False, True])
def test_candidates_contain_every_decomposition(seed, zero):
    G = _small(seed)
    if G is None:
        pytest.skip("too large for brute force")
    if zero:
        G = _with_zero_edge(G, seed)
    stG = fp.stDAG(G)
    flows = mfdbounds.get_constrained_flows(stG, "flow", [])
    cuts = spw.one_crossing_cuts(stG, flows)
    width = max(spw._size(V) for _, V in cuts)
    paths, decompositions = positive_decompositions(G, width + 3)
    by_size = collections.defaultdict(set)
    for d in decompositions:
        by_size[len(d)].add(tuple(sorted(w for _, w in d)))
    assert min(by_size) >= width
    for k in range(width, width + 4):
        result = spw.split_candidates(cuts, k, max_extra=3)
        if result.status == "complete":
            assert by_size.get(k, set()) <= set(result.candidates)
        if result.status == "infeasible":
            assert not by_size.get(k)
        if result.status == "complete" and by_size.get(k):
            bounds = result.multiplicity_bounds()
            for W in by_size[k]:
                c = Counter(W)
                assert all(lo <= c[v] <= hi for v, (lo, hi) in bounds.items())


@pytest.mark.parametrize("seed", range(120))
@pytest.mark.parametrize("zero", [False, True])
def test_split_model_brute_force(seed, zero):
    G = _small(seed)
    if G is None:
        pytest.skip("too large for brute force")
    if zero:
        G = _with_zero_edge(G, seed)
    stG = fp.stDAG(G)
    flows = mfdbounds.get_constrained_flows(stG, "flow", [])
    cuts = spw.one_crossing_cuts(stG, flows)
    width = max(spw._size(V) for _, V in cuts)
    paths, decompositions = positive_decompositions(G, width + 3)
    sizes = {len(d) for d in decompositions}
    for name, V in cuts:
        if spw._size(V) != width or not name.startswith("antichain"):
            continue
        for k in range(width, width + 4):
            model = spw.SplitMFDWModel(G, "flow", V, k, solver_options=HIGHS)
            model.solve()
            assert model.is_solved() == (k in sizes), (k, sizes)
            if model.is_solved():
                assert model.is_valid_solution()
                assert len(model.get_solution()["paths"]) <= k
        break


@pytest.mark.parametrize("seed", range(30))
def test_split_model_gurobi(seed):
    if not gurobi_available():
        pytest.skip("Gurobi not available")
    G = _small(seed)
    if G is None:
        pytest.skip("too large")
    stG = fp.stDAG(G)
    flows = mfdbounds.get_constrained_flows(stG, "flow", [])
    cuts = spw.one_crossing_cuts(stG, flows)
    width = max(spw._size(V) for _, V in cuts)
    V = next(V for name, V in cuts if spw._size(V) == width)
    _, decompositions = positive_decompositions(G, width + 2)
    sizes = {len(d) for d in decompositions}
    for k in range(width, width + 3):
        model = spw.SplitMFDWModel(G, "flow", V, k, solver_options=GUROBI)
        model.solve()
        assert model.is_solved() == (k in sizes)


# ------------------------------------------------------------------------------------------ MinFlowDecomp on / off
MFD_CONFIGS = [
    ("off", {}),
    ("lowerbound", {"use_split_weights_lowerbound": True}),
    ("split", SPLIT),
    ("split_j3", {**SPLIT, "split_weights_max_extra": 3}),
    ("split_probe", {**SPLIT, "optimize_with_restricted_weights_probe": True}),
    ("cut", CUT),
    ("cut_weight", {**CUT, "optimize_with_symmetry_breaking_weight_order": True}),
    ("cut_lex", {**CUT, "optimize_with_symmetry_breaking_lexicographic_paths": True}),
    ("all", {**SPLIT, **CUT, "optimize_with_symmetry_breaking_weight_order": True}),
    ("path_lp", {"use_path_lp_lowerbound": True}),
    ("path_lp_split", {"use_path_lp_lowerbound": True, **SPLIT}),
    ("heuristics", {"optimize_with_heuristic_weights": True, "optimize_with_mfdw": True}),
    ("heuristics_probe", {"optimize_with_heuristic_weights": True, "optimize_with_restricted_weights_probe": True,
                          "restricted_weights_set": "flows,flows_heuristics,flows_lp"}),
]


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("extra", [{}, {"mode": "auto"}, {"optimize_with_unitig_contraction": True},
                                   {"optimize_with_antichain_weights": True, "optimize_with_flow_safe_sequences": True,
                                    "safe_lists_selection": "incompatible_lex"},
                                   {"optimize_with_safe_sequences": False, "optimize_with_flow_safe_paths": False}],
                         ids=["base", "auto", "unitigs", "safety", "no_safety"])
def test_min_flow_decomp_same_optimum(seed, extra):
    for name, G, kwargs in cases(seed):
        expected = None
        for config, options in MFD_CONFIGS:
            model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={**extra, **options},
                                     solver_options=HIGHS, **kwargs)
            model.solve()
            assert model.is_solved(), (name, config)
            assert model.is_valid_solution(), (name, config)
            k = len(model.get_solution()["paths"])
            if expected is None:
                expected = k
            assert k == expected, (name, config, k, expected)


@pytest.mark.parametrize("seed", range(15))
def test_min_flow_decomp_same_optimum_gurobi(seed):
    if not gurobi_available():
        pytest.skip("Gurobi not available")
    for name, G, kwargs in cases(seed):
        ks = set()
        for options in ({}, SPLIT, {**SPLIT, **CUT, "mode": "auto"}, {**CUT, "optimize_with_symmetry_breaking_weight_order": True}):
            model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=options,
                                     solver_options=GUROBI, **kwargs)
            model.solve()
            assert model.is_valid_solution()
            ks.add(len(model.get_solution()["paths"]))
        assert len(ks) == 1, (name, ks)


@pytest.mark.parametrize("seed", range(60))
def test_min_flow_decomp_brute_force(seed):
    G = _small(seed)
    if G is None:
        pytest.skip("too large for brute force")
    _, decompositions = positive_decompositions(G, 8)
    opt = min(len(d) for d in decompositions)
    for options in (SPLIT, {**SPLIT, "mode": "auto"}, {**SPLIT, "split_weights_max_extra": 3, **CUT},
                    {"use_path_lp_lowerbound": True}):
        model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=options, solver_options=HIGHS)
        model.solve()
        assert len(model.get_solution()["paths"]) == opt


def test_split_weights_float_and_subpaths_are_gated():
    G, paths, weights = random_graph(3)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float, optimization_options=SPLIT, solver_options=HIGHS)
    model.solve()
    assert model.is_valid_solution()
    assert model._bounds_statistics.get("split_weights_skipped") == "weight_type is not int"
    constraints = [list(zip(paths[0][:2], paths[0][1:3]))]
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=SPLIT, solver_options=HIGHS,
                             subpath_constraints=constraints)
    model.solve()
    assert model.is_valid_solution()
    assert "split_weights_decisions" not in model._bounds_statistics


def test_split_weights_decide_k_statistics():
    # two maximum antichains with different values at k = w + 1
    G = nx.DiGraph()
    G.graph["id"] = "split"
    for path, weight in [(["s", "a", "b", "c", "t"], 3), (["s", "a", "d", "c", "t"], 2), (["s", "e", "b", "f", "t"], 4),
                         (["s", "e", "d", "f", "t"], 1), (["s", "e", "f", "t"], 5)]:
        for u, v in zip(path[:-1], path[1:]):
            if G.has_edge(u, v):
                G[u][v]["flow"] += weight
            else:
                G.add_edge(u, v, flow=weight)
    off = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=HIGHS)
    off.solve()
    on = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={**SPLIT, "optimize_with_greedy": False,
                                                                                      "optimize_with_mfdw": False},
                          solver_options=HIGHS)
    on.solve()
    assert len(on.get_solution()["paths"]) == len(off.get_solution()["paths"])
    stats = on.solve_statistics
    assert stats.get("split_weights_cuts", 0) >= 1
    assert "split_weights_lowerbound" in stats


# ------------------------------------------------------------------------------------------ cut order
def _many_free_layers():
    return {"optimize_with_safe_sequences": False, "optimize_with_flow_safe_paths": False, "optimize_with_greedy": False,
            "optimize_with_safe_zero_edges": False}


@pytest.mark.parametrize("seed", range(60))
@pytest.mark.parametrize("combo", ["cut", "cut_weight", "cut_lex", "cut_safety", "cut_antichain"])
def test_cut_order_same_feasibility(seed, combo):
    G = _small(seed)
    if G is None:
        G, _, _ = random_graph(seed)
        brute = None
    else:
        _, decompositions = positive_decompositions(G, 7)
        brute = {len(d) for d in decompositions}
    base = _many_free_layers()
    extra = {"cut": CUT, "cut_weight": {**CUT, "optimize_with_symmetry_breaking_weight_order": True},
             "cut_lex": {**CUT, "optimize_with_symmetry_breaking_lexicographic_paths": True},
             "cut_safety": {**CUT, "optimize_with_safe_sequences": True, "safe_lists_selection": "incompatible_lex",
                            "optimize_with_flow_safe_sequences": True},
             "cut_antichain": {**CUT, "optimize_with_antichain_weights": True,
                               "optimize_with_symmetry_breaking_weight_order": True}}[combo]
    mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=HIGHS)
    mfd.solve()
    opt = len(mfd.get_solution()["paths"])
    applied = 0
    for k in range(max(1, opt - 1), opt + 3):
        results = []
        for options in ({**base}, {**base, **extra}):
            model = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options,
                                   solver_options=HIGHS)
            model.solve()
            results.append(model.is_solved())
            if model.is_solved():
                assert model.is_valid_solution()
            if model.solve_statistics.get("cut_order_status") == "applied":
                applied += 1
        assert results[0] == results[1], (k, opt, results)
        assert results[0] == (k >= opt)
    if combo in ("cut", "cut_weight", "cut_lex"):
        assert applied > 0


@pytest.mark.parametrize("seed", range(20))
def test_cut_order_error_models(seed):
    G, _, _ = random_graph(seed)
    rnd = random.Random(seed)
    for e in G.edges():
        G.edges[e]["flow"] = max(0, G.edges[e]["flow"] + rnd.randint(-2, 2))
    width = fp.stDAG(G).get_width()
    for k in (width, width + 2):
        objectives = []
        for options in ({}, CUT, {**CUT, "optimize_with_symmetry_breaking_weight_order": True}):
            model = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options,
                                       solver_options=HIGHS)
            model.solve()
            assert model.is_solved()
            objectives.append(model.get_objective_value())
        assert max(objectives) - min(objectives) <= 1e-6, objectives


def test_cut_order_skips_assigned_weights():
    G, _, _ = random_graph(7)
    width = fp.stDAG(G).get_width()
    model = fp.kFlowDecomp(G, flow_attr="flow", k=width, weight_type=int, solver_options=HIGHS,
                           optimization_options={**_many_free_layers(), **CUT, "optimize_with_antichain_weights": True})
    model.solve()
    status = model.solve_statistics.get("cut_order_status")
    if model.solve_statistics.get("antichain_weights") in ("given", "given_values"):
        assert status == "skipped: weights assigned to free layers"


def test_cut_order_with_given_weights():
    G, paths, weights = random_graph(11)
    mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=HIGHS)
    mfd.solve()
    sol = mfd.get_solution()
    superset = sorted(set(sol["weights"])) * 2
    for options in ({}, CUT):
        model = fp.kFlowDecomp(G, flow_attr="flow", k=len(superset), weight_type=int, solution_weights_superset=superset,
                               optimization_options=options, solver_options=HIGHS)
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()


# ------------------------------------------------------------------------------------------ path LP, heuristics
@pytest.mark.parametrize("seed", range(40))
def test_path_lp_bounds(seed):
    G, _, _ = random_graph(seed)
    mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=HIGHS)
    mfd.solve()
    opt = len(mfd.get_solution()["paths"])
    width = fp.stDAG(G).get_width(edges_to_ignore=list(fp.stDAG(G).get_zero_flow_edges("flow")))
    lp = pathlp.PathLP(G, "flow")
    optimal = lp.solve()
    assert lp.lower_bound <= opt + 1e-6
    assert lp.lower_bound <= lp.value + 1e-9
    if optimal:
        assert width - 1e-6 <= lp.value <= opt + 1e-6
    explained = Counter()
    for path, lam, b in lp.support:
        for e in path:
            explained[e] += lam
    for e in G.edges():
        assert abs(explained[e] - G.edges[e]["flow"]) <= 1e-6
    rounding = lp.rounding()
    check = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=HIGHS)
    acc = Counter()
    for p, w in zip(rounding["paths"], rounding["weights"]):
        for a, b in zip(p[:-1], p[1:]):
            acc[(a, b)] += w
    assert all(acc[e] == G.edges[e]["flow"] for e in G.edges())
    assert len(rounding["paths"]) >= opt


@pytest.mark.parametrize("seed", range(40))
def test_heuristic_decompositions_are_valid(seed):
    G, _, _ = random_graph(seed)
    mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=HIGHS)
    mfd.solve()
    opt = len(mfd.get_solution()["paths"])
    for name, dec in pathlp.heuristic_decompositions(G, "flow").items():
        acc = Counter()
        for p, w in zip(dec["paths"], dec["weights"]):
            assert w > 0
            for a, b in zip(p[:-1], p[1:]):
                acc[(a, b)] += w
        assert all(acc[e] == G.edges[e]["flow"] for e in G.edges()), name
        assert len(dec["paths"]) >= opt


@pytest.mark.parametrize("seed", range(60))
def test_path_lp_lower_bound_brute_force(seed):
    G = _small(seed)
    if G is None:
        pytest.skip("too large for brute force")
    _, decompositions = positive_decompositions(G, 8)
    opt = min(len(d) for d in decompositions)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=HIGHS,
                             optimization_options={"use_path_lp_lowerbound": True})
    assert model.get_lowerbound_k() <= opt
    assert model._bounds_statistics.get("path_lp_lowerbound", 0) <= opt


def test_options_are_registered():
    for key in ("use_path_lp_lowerbound", "path_lp_time_limit", "optimize_with_heuristic_weights", "optimize_with_split_weights", "use_split_weights_lowerbound", "split_weights_max_extra",
                "split_weights_time_limit", "split_weights_mfdw_time_limit", "split_weights_max_values",
                "optimize_with_symmetry_breaking_cut_order"):
        assert key in optimizationoptions.OPTIMIZATION_OPTIONS

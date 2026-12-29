"""
The split weights of MinFlowDecomp (flowpaths/utils/splitweights.py; use_split_weights_lowerbound,
optimize_with_split_weights):

- the multiset refinements and the candidates of two cuts against brute force;
- the cuts are one-crossing; the candidates contain the weights of every decomposition (brute force);
- the split model is feasible at k iff a decomposition into exactly k positive paths exists (brute force; HiGHS and
  Gurobi), also with large flow values (E49);
- MinFlowDecomp has the same optimum with the options on, off and at their default (zero-flow edges, ignored edges, two
  components; with and without the greedy, MFDW, catfish, the probe), with HiGHS and Gurobi, and the brute-force
  optimum on small graphs;
- the gates, the statistics, MFDW's weight_count_bounds.
"""

import collections
import itertools
import random
from collections import Counter

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import mfdbounds, optimizationoptions
from flowpaths.utils import splitweights as spw

from test_contraction import random_graph, random_subpaths, gurobi_available

@pytest.fixture(autouse=True)
def _extended_mode(monkeypatch):
    """These tests are about optimizations that are only in the mode "extended" with CP-SAT and Gurobi."""
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")


HIGHS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "time_limit": 60}
SOLVERS = [HIGHS] + ([GUROBI] if gurobi_available() else [])
SPLIT = {"use_split_weights_lowerbound": True, "optimize_with_split_weights": True}
# Only the split weights (no upper bound before the loop, no greedy, no probe)
# (the anchored split, tested in test_anchored_split.py, is off in both)
NO_ANCHORED = {"use_mandatory_free_lowerbound": False, "optimize_with_anchored_split": False}
ALONE = {**SPLIT, "optimize_with_greedy": False, "optimize_with_mfdw": False, "optimize_with_catfish": False,
         "optimize_with_restricted_weights_probe": False, **NO_ANCHORED}
OFF = {"use_split_weights_lowerbound": False, "optimize_with_split_weights": False, "optimize_with_greedy": False,
       "optimize_with_mfdw": False, "optimize_with_catfish": False, "optimize_with_restricted_weights_probe": False,
       **NO_ANCHORED}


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
    """All decompositions of the flow of G into at most `max_paths` paths of positive integer weight."""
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


def _small(seed):
    rnd = random.Random(seed)
    G, _, _ = random_graph(seed, n=rnd.randint(4, 7), num_paths=rnd.randint(3, 5), max_weight=4, subdivide=0.2)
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
        if not H.has_edge(u, v) and H.out_degree(u) > 0 and H.in_degree(v) > 0:
            H.add_edge(u, v, flow=0)
            return H
    return H


def cases(seed):
    """A random graph, and variants with a zero-flow edge, ignored edges, and two components."""
    rnd = random.Random(seed)
    G, paths, weights = random_graph(seed, n=rnd.randint(6, 14), num_paths=rnd.randint(3, 7), max_weight=rnd.choice([5, 20]))
    yield "plain", G, {}
    yield "zero_edge", _with_zero_edge(G, seed), {}
    ignored = [e for e in sorted(G.edges()) if rnd.random() < 0.2]
    H = G.copy()
    for e in ignored:
        H.edges[e]["flow"] += rnd.randint(0, 5)
    yield "ignored", H, {"elements_to_ignore": ignored}
    G2, _, _ = random_graph(seed + 7, n=6, num_paths=3, max_weight=9)
    yield "components", nx.union(G, nx.relabel_nodes(G2, {v: f"b{v}" for v in G2.nodes()})), {}


def mfd(G, options, so=HIGHS, weight_type=int, **kwargs):
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=weight_type, optimization_options=options,
                             solver_options=so, **kwargs)
    model.solve()
    assert model.is_solved() and model.is_valid_solution(), options
    assert all(w > 0 for w in model.get_solution()["weights"])
    return model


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


@pytest.mark.parametrize("seed", range(200))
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


@pytest.mark.parametrize("seed", range(150))
def test_refines_brute_force(seed):
    rnd = random.Random(seed)
    k = rnd.randint(2, 6)
    W = Counter(rnd.randint(1, 6) for _ in range(k))
    t = rnd.randint(1, k)
    V = Counter(rnd.randint(1, 8) for _ in range(t))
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


# ------------------------------------------------------------------------------------------ cuts and candidates
def _st_paths_avoiding_zero(stG, flows):
    H = nx.DiGraph()
    H.add_edges_from(e for e in stG.edges() if not (e in flows and flows[e] == 0))
    if stG.source not in H or stG.sink not in H:
        return []
    return [list(zip(p[:-1], p[1:])) for p in nx.all_simple_paths(H, stG.source, stG.sink)]


@pytest.mark.parametrize("seed", range(60))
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


def test_level_cuts():
    G, _, _ = random_graph(4)
    stG = fp.stDAG(G)
    paths = [list(zip(p[:-1], p[1:])) for p in nx.all_simple_paths(stG, stG.source, stG.sink)]
    cuts = spw._level_cuts(stG)
    assert len(cuts) >= 2
    for cut in cuts:
        assert all(sum(1 for e in p if e in set(cut)) == 1 for p in paths)


@pytest.mark.parametrize("seed", range(120))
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
    _, decompositions = positive_decompositions(G, width + 3)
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


@pytest.mark.parametrize("seed", range(100))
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
    _, decompositions = positive_decompositions(G, width + 3)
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


@pytest.mark.skipif(not gurobi_available(), reason="Gurobi not available")
@pytest.mark.parametrize("seed", range(30))
def test_split_model_gurobi(seed):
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


@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
@pytest.mark.parametrize("seed", range(6))
def test_split_model_large_flow_values(seed, so):
    # E49: with flow values in the hundreds of thousands, the split model (path flows + McCormick rows) still finds
    # the planted decomposition at k = its number of paths
    rnd = random.Random(seed)
    G = nx.DiGraph()
    paths = [["s", "a", "b", "t"], ["s", "a", "c", "t"], ["s", "d", "b", "t"], ["s", "d", "c", "t"], ["s", "a", "c", "t"]]
    weights = [rnd.randint(100000, 330000) for _ in paths[:4]] + [rnd.randint(1000, 9000)]
    for p, w in zip(paths, weights):
        for e in zip(p[:-1], p[1:]):
            if G.has_edge(*e):
                G.edges[e]["flow"] += w
            else:
                G.add_edge(*e, flow=w)
    stG = fp.stDAG(G)
    flows = mfdbounds.get_constrained_flows(stG, "flow", [])
    cuts = spw.one_crossing_cuts(stG, flows)
    width = max(spw._size(V) for _, V in cuts)
    V = next(V for name, V in cuts if spw._size(V) == width and name.startswith("antichain"))
    optimum = mfd(G, OFF, so).get_objective_value()
    # at k = OPT + 1 (one free layer at least: a path split in two) the model is feasible
    model = spw.SplitMFDWModel(G, "flow", V, optimum + 1, solver_options=so)
    model.solve()
    assert model.is_solved() and model.is_valid_solution()


# ------------------------------------------------------------------------------------------ MinFlowDecomp
@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_min_flow_decomp_same_optimum(seed, so):
    for name, G, kwargs in cases(seed):
        values = {}
        for config, options in [("off", OFF), ("default", {}), ("alone", ALONE),
                                ("lowerbound", {**OFF, "use_split_weights_lowerbound": True}),
                                ("decide", {**OFF, "optimize_with_split_weights": True}),
                                ("j3", {**ALONE, "split_weights_max_extra": 3}),
                                ("with_probe", {**ALONE, "optimize_with_restricted_weights_probe": True}),
                                ("all_forced", {**SPLIT, "optimize_with_greedy": False, "optimize_with_mfdw": True,
                                                "optimize_with_catfish": True})]:
            values[config] = mfd(G, options, so, **kwargs).get_objective_value()
        assert len(set(values.values())) == 1, (name, values)


@pytest.mark.parametrize("seed", range(50))
def test_min_flow_decomp_brute_force(seed):
    G = _small(seed)
    if G is None:
        pytest.skip("too large for brute force")
    _, decompositions = positive_decompositions(G, 8)
    opt = min(len(d) for d in decompositions)
    for options in (ALONE, {**ALONE, "split_weights_max_extra": 3}, {}):
        assert mfd(G, options).get_objective_value() == opt


def two_antichains_graph():
    G = nx.DiGraph()
    G.graph["id"] = "split"
    for path, weight in [(["s", "a", "b", "c", "t"], 3), (["s", "a", "d", "c", "t"], 2), (["s", "e", "b", "f", "t"], 4),
                         (["s", "e", "d", "f", "t"], 1), (["s", "e", "f", "t"], 5)]:
        for u, v in zip(path[:-1], path[1:]):
            if G.has_edge(u, v):
                G[u][v]["flow"] += weight
            else:
                G.add_edge(u, v, flow=weight)
    return G


def test_statistics_and_decisions():
    G = two_antichains_graph()
    optimum = mfd(G, OFF).get_objective_value()
    on = mfd(G, ALONE)
    assert on.get_objective_value() == optimum
    stats = on.solve_statistics
    assert {key: stats["split_weights"][key] for key in SPLIT} == {"use_split_weights_lowerbound": "on",
                                                                   "optimize_with_split_weights": "on"}
    assert stats["split_weights_cuts"] >= 1
    assert "split_weights_lowerbound" in stats
    # every decision is at k = w .. w + 2, and the loop never decides above the optimum
    for k, status, engine, _ in stats.get("split_weights_decisions", []):
        assert stats["split_weights_width"] <= k <= stats["split_weights_width"] + 2
        assert k <= optimum
        assert status != "solved" or k == optimum


def test_split_lower_bound_raises_the_width():
    # Two bubbles in series: the cuts {3, 3} and {2, 4} have no common refinement with 2 parts, so k = 2 is excluded
    H = nx.DiGraph()
    for u, v, f in [("s", "x1", 3), ("s", "x2", 3), ("x1", "m", 3), ("x2", "m", 3), ("m", "y1", 2), ("m", "y2", 4),
                    ("y1", "t", 2), ("y2", "t", 4)]:
        H.add_edge(u, v, flow=f)
    weak = {"use_flow_width_lowerbound": False, "use_weighted_cut_lowerbound": False, "use_safe_lists_lowerbound": False}
    model = fp.MinFlowDecomp(H, flow_attr="flow", weight_type=int, optimization_options={**ALONE, **weak},
                             solver_options=HIGHS)
    assert model.get_lowerbound_k() == 3
    assert set(model.solve_statistics) == {"weight_type", "weight_type_reason", "external_solver", "external_solver_reason", "optimization_mode"} and model._bounds_statistics["split_weights_lowerbound_before"] == 2
    model = fp.MinFlowDecomp(H, flow_attr="flow", weight_type=int, optimization_options={**OFF, **weak},
                             solver_options=HIGHS)
    assert model.get_lowerbound_k() == 2
    assert mfd(H, {**ALONE, **weak}).get_objective_value() == 3


def test_split_decisions_happen():
    # On random graphs, the split weights decide some k without the kFlowDecomp model
    decided = 0
    for seed in range(40):
        rnd = random.Random(seed)
        G, _, _ = random_graph(seed, n=rnd.randint(6, 14), num_paths=rnd.randint(3, 7), max_weight=20)
        model = mfd(G, ALONE)
        stats = model.solve_statistics
        if any(status in ("solved", "infeasible") for _, status, _, _ in stats.get("split_weights_decisions", [])):
            decided += 1
        assert model.get_objective_value() == mfd(G, OFF).get_objective_value()
    assert decided >= 1


def test_gates():
    G, paths, _ = random_graph(3, n=10, num_paths=5, max_weight=20)
    model = mfd(G, {"optimize_with_greedy": False, **NO_ANCHORED})
    assert {key: model.solve_statistics["split_weights"][key] for key in SPLIT} == {
        "use_split_weights_lowerbound": "on", "optimize_with_split_weights": "on"}
    # float weights: off, even when forced (the candidates are integer multisets)
    for options in ({}, SPLIT):
        model = mfd(G, {**options, "optimize_with_greedy": False}, weight_type=float)
        assert set(model.solve_statistics["split_weights"].values()) == {"off: weight_type is not int"}
        assert "split_weights_cuts" not in model.solve_statistics
    constraints = random_subpaths(paths, 3, num=1)
    model = mfd(G, {**SPLIT, "optimize_with_greedy": False}, subpath_constraints=constraints)
    assert set(model.solve_statistics["split_weights"].values()) == {"off: subpath constraints"}
    assert "split_weights_decisions" not in model.solve_statistics
    model = mfd(G, {"use_split_weights_lowerbound": False, "optimize_with_split_weights": False})
    assert {key: model.solve_statistics["split_weights"][key] for key in SPLIT} == {
        "use_split_weights_lowerbound": "off: use_split_weights_lowerbound = False",
        "optimize_with_split_weights": "off: optimize_with_split_weights = False"}
    P = nx.DiGraph()
    P.add_edge("s", "a", flow=3)
    P.add_edge("a", "t", flow=3)
    model = mfd(P, {})
    assert model.solve_statistics["split_weights"]["optimize_with_split_weights"].startswith("off: the greedy")
    with pytest.raises(ValueError):
        mfd(G, {"optimize_with_split_weights": "yes"})


def test_mfdw_weight_count_bounds():
    G = two_antichains_graph()
    optimum = mfd(G, OFF).get_objective_value()
    free = mfdbounds.MFDWModel(G, "flow", lowerbound=optimum, upperbound=optimum, solver_options=HIGHS)
    assert free.solve()
    counts = Counter(free.get_solution()["weights"])
    # forbidding every weight: infeasible
    weights = free.weights
    none = mfdbounds.MFDWModel(G, "flow", weights=weights, solver_options=HIGHS,
                               weight_count_bounds={w: (0, 0) for w in weights})
    assert not none.solve() and none.solve_statistics["mfdw_status"] == "kInfeasible"
    # the edge of flow 1 needs a path of weight 1
    some = mfdbounds.MFDWModel(G, "flow", weights=[1, 2, 3, 4, 5], solver_options=HIGHS,
                               weight_count_bounds={1: (0, 0)})
    assert not some.solve() and some.solve_statistics["mfdw_status"] == "kInfeasible"
    # only one path can have weight 5 (the edge (e, f) has flow 5)
    two = mfdbounds.MFDWModel(G, "flow", weights=[1, 2, 3, 4, 5], solver_options=HIGHS, weight_count_bounds={5: (2, None)})
    assert not two.solve() and two.solve_statistics["mfdw_status"] == "kInfeasible"
    one = mfdbounds.MFDWModel(G, "flow", weights=[1, 2, 3, 4, 5], solver_options=HIGHS, weight_count_bounds={5: (1, None)})
    assert one.solve() and 5 in one.get_solution()["weights"]
    ok = mfdbounds.MFDWModel(G, "flow", weights=[1, 2, 3, 4, 5], solver_options=HIGHS, weight_count_bounds={1: (1, 1)})
    assert ok.solve() and ok.is_valid_solution()
    assert counts  # (the unconstrained model has a solution)


def test_options_are_registered():
    for key in ["use_split_weights_lowerbound", "optimize_with_split_weights", "split_weights_max_extra",
                "split_weights_time_limit", "split_weights_mfdw_time_limit"]:
        assert key in optimizationoptions.OPTIMIZATION_OPTIONS


@pytest.fixture(autouse=True)
def _without_affine_decomposition(monkeypatch):
    # These tests inspect the loop over k of MinFlowDecomp, which the route-exchange decomposition (default on for
    # small integer instances, solved before the loop) would bypass; it is tested in test_affine_decomposition.py
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_affine_decomposition", False)

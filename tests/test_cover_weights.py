"""
Tests of the cover-then-weights incumbents and certificates (flowpaths/utils/coverweights.py, optimization option
`optimize_with_cover_weights`; notes/29): the fits against brute force and against the optimal paths of the models,
the MinFlowDecomp certificate, and the optima of all models with and without the option (both solvers).
"""

import itertools
import random
from collections import defaultdict

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import coverweights as cw
from flowpaths.utils import optimizationoptions

from test_restricted_weights import HIGHS, GUROBI, cases, gurobi_available
from test_contraction import random_graph

CW = {"optimize_with_cover_weights": True}
START = {"optimize_with_heuristic_mip_start": True}


def _paths_edges(paths):
    return [list(zip(p[:-1], p[1:])) for p in paths]


def _noisy(G, seed, zero=True):
    rnd = random.Random(seed)
    H = G.copy()
    for e in H.edges():
        H.edges[e]["flow"] = max(0, H.edges[e]["flow"] + rnd.randint(-3, 3))
    if zero:
        e = rnd.choice(sorted(H.edges()))
        H.edges[e]["flow"] = 0
    return H


def _subpaths(paths, seed, n=2):
    rnd = random.Random(seed)
    result = []
    for p in rnd.sample(paths, min(n, len(paths))):
        edges = list(zip(p[:-1], p[1:]))
        if len(edges) >= 2:
            s = rnd.randrange(len(edges) - 1)
            result.append(edges[s:s + 2])
    return result


# ------------------------------------------------------------------------------------------ the fits
@pytest.mark.parametrize("seed", range(150))
def test_fit_exact_weights_brute_force(seed):
    rnd = random.Random(seed)
    G, paths, weights = random_graph(seed, n=rnd.randint(4, 7), num_paths=rnd.randint(2, 4), max_weight=4, subdivide=0.2)
    pe = _paths_edges(paths)
    flows = {e: G.edges[e]["flow"] for e in G.edges()}
    if rnd.random() < 0.5:
        e = rnd.choice(sorted(flows))
        flows[e] += rnd.choice([-1, 1])
    max_weight = max(flows.values())
    result = cw.fit_exact_weights(pe, flows, max_weight, HIGHS, 10)
    through = defaultdict(list)
    for i, p in enumerate(pe):
        for e in p:
            through[e].append(i)
    brute = [ws for ws in itertools.product(range(1, max_weight + 1), repeat=len(pe))
             if all(sum(ws[i] for i in through[e]) == f for e, f in flows.items())]
    if brute:
        assert isinstance(result, list)
        assert tuple(result) in brute
    else:
        assert result == "infeasible"


def _kmpe_slack_check(pe, flows, weights, slacks):
    explained, slack = defaultdict(float), defaultdict(float)
    for p, w, r in zip(pe, weights, slacks):
        for e in p:
            explained[e] += w
            slack[e] += r
    return all(abs(f - explained[e]) <= slack[e] + 1e-6 for e, f in flows.items())


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("weight_type", [int, float])
def test_fits_on_the_optimal_paths(seed, weight_type):
    """With the paths of an optimal solution fixed, every fit attains the optimum of the model."""
    G, _, _ = random_graph(seed)
    H = _noisy(G, seed, zero=False)
    k = fp.stDAG(H).get_width()
    flows = {e: H.edges[e]["flow"] for e in H.edges()}
    opts = {"optimize_with_safe_sequences": False, "optimize_with_safe_paths": False}
    for cls in (fp.kMinPathError, fp.kLeastAbsErrors):
        m = cls(H, flow_attr="flow", k=k, weight_type=weight_type, optimization_options=opts, solver_options=HIGHS)
        assert m.solve()
        sol = m.get_solution(remove_empty_paths=False)
        pe = _paths_edges(sol["paths"])
        ub = max(flows.values())
        if cls is fp.kMinPathError:
            weights, slacks, objective = cw.fit_min_path_error(pe, flows, {}, weight_type, ub, k * ub, [], 1, HIGHS, 10)
            assert _kmpe_slack_check(pe, flows, weights, slacks)
            assert objective == pytest.approx(m.get_objective_value(), abs=1e-5, rel=1e-6)
        else:
            from flowpaths.utils.objectivebound import refit_weights_least_absolute_errors
            weights = refit_weights_least_absolute_errors([{e: 1 for e in p} for p in pe], flows, {}, weight_type, ub,
                                                         [], 1, HIGHS, 10)
            explained = defaultdict(float)
            for p, w in zip(pe, weights):
                for e in p:
                    explained[e] += w
            assert sum(abs(f - explained[e]) for e, f in flows.items()) == pytest.approx(
                m.get_objective_value(), abs=1e-5, rel=1e-6)


@pytest.mark.skipif(not gurobi_available(), reason="requires Gurobi")
@pytest.mark.parametrize("seed", range(25))
def test_least_squares_fit_on_the_optimal_paths(seed):
    G, _, _ = random_graph(seed)
    H = _noisy(G, seed, zero=False)
    k = fp.stDAG(H).get_width()
    flows = {e: H.edges[e]["flow"] for e in H.edges()}
    m = fp.kLeastSquares(H, flow_attr="flow", k=k, weight_type=int, solver_options=GUROBI)
    assert m.solve()
    sol = m.get_solution(remove_empty_paths=False)
    pe = _paths_edges(sol["paths"])
    ub = max(flows.values())
    weights = cw.fit_least_squares(pe, flows, {}, int, ub, [], 1, True, None, GUROBI, 10)
    explained = defaultdict(float)
    for p, w in zip(pe, weights):
        for e in p:
            explained[e] += w
    assert sum((f - explained[e]) ** 2 for e, f in flows.items()) == pytest.approx(m.get_objective_value(), abs=1e-4)
    # the piecewise-linear fit (HiGHS) is a feasible solution: its exact objective is >= the optimum
    model = fp.kLeastSquares(H, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS)
    weights = cw.fit_least_squares(pe, flows, {}, int, ub, [], 1, False, cw._least_squares_breakpoints(model), HIGHS, 10)
    explained = defaultdict(float)
    for p, w in zip(pe, weights):
        for e in p:
            explained[e] += w
    assert sum((f - explained[e]) ** 2 for e, f in flows.items()) >= m.get_objective_value() - 1e-6


# ------------------------------------------------------------------------------------------ MinFlowDecomp
def _mfd(G, options, solver_options, kwargs):
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=options,
                         solver_options=solver_options, **kwargs)
    assert m.solve()
    sol = m.get_solution()
    assert m.is_valid_solution()
    return len(sol["paths"]), m


@pytest.mark.parametrize("seed", range(60))
@pytest.mark.parametrize("extra", [{}, {"mode": "auto"}, {"optimize_with_greedy": False}], ids=["base", "auto", "no_greedy"])
def test_min_flow_decomp_same_optimum(seed, extra):
    for name, G, kwargs in cases(seed):
        off, _ = _mfd(G, dict(extra), HIGHS, kwargs)
        on, m = _mfd(G, {**extra, **CW}, HIGHS, kwargs)
        assert on == off, name
        if m.solve_statistics.get("cover_weights_status") == "certified":
            assert m.solve_statistics["cover_weights_cover_size"] == on


@pytest.mark.skipif(not gurobi_available(), reason="requires Gurobi")
@pytest.mark.parametrize("seed", range(25))
def test_min_flow_decomp_same_optimum_gurobi(seed):
    for name, G, kwargs in cases(seed):
        off, _ = _mfd(G, {"mode": "auto"}, GUROBI, kwargs)
        on, _ = _mfd(G, {"mode": "auto", **CW, "optimize_with_greedy": False}, GUROBI, kwargs)
        assert on == off, name


def test_min_flow_decomp_certificate():
    # two disjoint chains joined by a single edge: one cover, exact weights
    G = nx.DiGraph()
    G.graph["id"] = "cover_weights_certificate"
    for u, v, f in [("s", "a", 3), ("s", "b", 5), ("a", "c", 3), ("b", "c", 5), ("c", "d", 8), ("d", "e", 3),
                    ("d", "f", 5), ("e", "t", 3), ("f", "t", 5)]:
        G.add_edge(u, v, flow=f)
    constraints = [[("s", "a"), ("a", "c"), ("c", "d"), ("d", "e")]]
    num, m = _mfd(G, {**CW, "optimize_with_greedy": False}, HIGHS, {"subpath_constraints": constraints})
    assert num == 2
    assert m.solve_statistics["cover_weights_status"] == "certified"
    # the constraint is in a path of the solution
    assert any(p[:5] == ["s", "a", "c", "d", "e"] for p in m.get_solution()["paths"])


def test_min_flow_decomp_cover_fit_infeasible_falls_back():
    # a cover whose paths do not admit exact weights: the loop solves the problem
    G = nx.DiGraph()
    G.graph["id"] = "cover_weights_fallback"
    for u, v, f in [("s", "a", 4), ("s", "b", 6), ("a", "c", 4), ("b", "c", 6), ("c", "d", 1), ("c", "e", 9),
                    ("d", "t", 1), ("e", "t", 9)]:
        G.add_edge(u, v, flow=f)
    off, _ = _mfd(G, {"optimize_with_greedy": False}, HIGHS, {})
    on, m = _mfd(G, {**CW, "optimize_with_greedy": False}, HIGHS, {})
    assert on == off == 3
    assert m.solve_statistics["cover_weights_status"] in ("fit infeasible", "certified", "cover below the lower bound 3")


# ------------------------------------------------------------------------------------------ error models
ERROR_MODELS = [fp.kMinPathError, fp.kLeastAbsErrors, fp.kLeastSquares]


def _solve(cls, H, k, wt, options, solver_options, kwargs):
    m = cls(H, flow_attr="flow", k=k, weight_type=wt, optimization_options=options, solver_options=solver_options, **kwargs)
    assert m.solve()
    assert m.is_valid_solution()
    if isinstance(m, fp.kLeastSquares) and not m.exact:
        # (HiGHS: the optimum of the piecewise-linear approximation is unique, not the least-squares value of its solution)
        return m.solve_statistics["pwl_objective_value"], m
    return m.get_objective_value(), m


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("cls", ERROR_MODELS, ids=["kmpe", "klae", "kls"])
@pytest.mark.parametrize("variant", ["plain", "subpaths", "auto", "auto_subpaths", "k_plus_1"])
def test_error_models_same_optimum(seed, cls, variant):
    G, paths, _ = random_graph(seed)
    H = _noisy(G, seed)
    k = max(1, fp.stDAG(H).get_width()) + (1 if variant == "k_plus_1" else 0)
    kwargs = {"subpath_constraints": _subpaths(paths, seed)} if "subpaths" in variant else {}
    base = {"mode": "auto"} if variant.startswith("auto") else {}
    wt = int if seed % 2 == 0 else float
    if cls is fp.kLeastSquares:
        wt = int
    try:
        off, _ = _solve(cls, H, k, wt, dict(base), HIGHS, kwargs)
    except AssertionError:
        pytest.skip("infeasible instance")
    for options in ({**base, **CW}, {**base, **START}):
        on, m = _solve(cls, H, k, wt, options, HIGHS, kwargs)
        assert on == pytest.approx(off, abs=1e-5, rel=1e-6)
        upper_bound = m.solve_statistics.get("cover_weights_objective")
        if isinstance(upper_bound, (int, float)) and cls is not fp.kLeastSquares:
            assert upper_bound >= off - 1e-6


@pytest.mark.skipif(not gurobi_available(), reason="requires Gurobi")
@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("cls", ERROR_MODELS, ids=["kmpe", "klae", "kls"])
def test_error_models_same_optimum_gurobi(seed, cls):
    G, paths, _ = random_graph(seed)
    H = _noisy(G, seed)
    k = max(1, fp.stDAG(H).get_width())
    kwargs = {"subpath_constraints": _subpaths(paths, seed)} if seed % 2 else {}
    try:
        off, _ = _solve(cls, H, k, int, {"mode": "auto"}, GUROBI, kwargs)
    except AssertionError:
        pytest.skip("infeasible instance")
    on, m = _solve(cls, H, k, int, {"mode": "auto", **CW}, GUROBI, kwargs)
    assert on == pytest.approx(off, abs=1e-4, rel=1e-6)
    upper_bound = m.solve_statistics.get("cover_weights_objective")
    if isinstance(upper_bound, (int, float)):
        assert upper_bound >= off - 1e-4


def test_kmpe_mip_start_is_set():
    G, _, _ = random_graph(3, n=8, num_paths=4)
    H = _noisy(G, 3, zero=False)
    k = fp.stDAG(H).get_width()
    m = fp.kMinPathError(H, flow_attr="flow", k=k, weight_type=int, optimization_options=CW, solver_options=HIGHS)
    assert m.solve()
    assert m.solve_statistics["cover_weights_status"] in ("mip start", "mip start not set (layer fixings)")
    assert m.solve_statistics["cover_weights_objective"] >= m.get_objective_value() - 1e-6


def test_options_are_registered():
    known = optimizationoptions.get_known_optimization_options()
    for key in ("optimize_with_cover_weights", "optimize_with_heuristic_mip_start", "cover_weights_time_limit"):
        assert key in known

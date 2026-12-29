"""Exact one-path loss with mandatory contiguous subpath constraints (flowpaths/utils/onepathconstraints.py, r29 of
optimize_with_smallk_loss_dp): the forced-edge reduction keeps exactly the routes containing every constraint; the loss
equals a complete-route/weight oracle; through the public API of kLeastAbsErrors / kLeastSquares (k = 1) the same
optimum or infeasibility as the (M)ILP and as the oracle, with both solvers; the default gate; the cases left to the
(M)ILP."""
from fractions import Fraction
import math
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import onepathconstraints, smallklossdispatch
from test_smallk_loss_dp import graph, all_paths, model, status, SOLVERS, needs_gurobi, KEY

@pytest.fixture(autouse=True)
def _extended_mode(monkeypatch):
    """These tests are about optimizations that are only in the mode "extended" with CP-SAT and Gurobi."""
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")



def instance(seed):
    g = graph(seed, fractional=seed % 2 == 0)
    paths = all_paths(g)
    rng = random.Random(7000 + seed)
    patterns = []
    for _ in range(1 + seed % 3):
        path = rng.choice(paths)
        lo = rng.randrange(len(path) - 1)
        hi = rng.randrange(lo + 1, len(path))
        patterns.append(list(zip(path[lo:hi], path[lo + 1:hi + 1])))
    if seed % 5 == 0:
        patterns.append(patterns[0][:])
    ignored = [list(g.edges)[-1]] if seed % 4 == 0 else []
    floor = [0, 1, 1.25, 7][seed % 4]
    return g, patterns, ignored, floor


def exact_replay(g, path, weight, squared, ignored, scaling):
    chosen = set(zip(path, path[1:]))
    return sum(Fraction(scaling.get(e, 1)) * abs(Fraction(g.edges[e]["flow"]) - (Fraction(weight) if e in chosen else 0))
               ** (2 if squared else 1) for e in g.edges if e not in ignored)


def route_oracle(g, patterns, ignored, floor, integer, squared, scaling):
    best = math.inf
    for path in all_paths(g):
        edges = list(zip(path, path[1:]))
        if not all(any(edges[i:i + len(p)] == p for i in range(len(edges) - len(p) + 1)) for p in patterns):
            continue
        if integer:
            weights = range(math.ceil(floor), math.ceil(max(floor, max(d["flow"] for _, _, d in g.edges(data=True)))) + 1)
        elif squared:
            obs = [Fraction(g.edges[e]["flow"]) for e in edges if e not in ignored and scaling.get(e, 1)]
            weights = [max(Fraction(floor), sum(obs) / len(obs)) if obs else Fraction(floor)]
        else:
            weights = {Fraction(floor)} | {max(Fraction(floor), Fraction(g.edges[e]["flow"])) for e in edges if e not in ignored}
        for weight in weights:
            best = min(best, exact_replay(g, path, weight, squared, ignored, scaling))
    return best


@pytest.mark.parametrize("seed", range(80))
@pytest.mark.parametrize("integer", [False, True])
@pytest.mark.parametrize("squared", [False, True])
def test_reduction_and_loss_against_complete_routes(seed, integer, squared):
    g, patterns, ignored, floor = instance(seed)
    scaling = {list(g.edges)[0]: 0 if squared else Fraction(1, 2)} if seed % 3 == 0 else {}
    expected = route_oracle(g, patterns, ignored, floor, integer, squared, scaling)
    answer, stats = onepathconstraints.solve(g, patterns, "flow", squared=squared, minimum_weight=floor,
                                             integer_weights=integer, ignored=ignored, scaling=scaling)
    if math.isinf(expected):
        assert answer is None
    else:
        assert answer is not None and answer.objective == expected
        assert exact_replay(g, answer.paths[0], answer.weights[0], squared, ignored, scaling) == expected
        assert answer.weights[0] >= floor
        original_routes = {tuple(path) for path in all_paths(g) if all(set(p) <= set(zip(path, path[1:])) for p in patterns)}
        reduced, _ = onepathconstraints.restricted_routes(g, patterns)
        assert {tuple(path) for path in all_paths(reduced)} == original_routes


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(18))
@pytest.mark.parametrize("integer", [False, True])
@pytest.mark.parametrize("squared", [False, True])
def test_public_api_matches_milp_and_oracle(solver, seed, integer, squared):
    # forced on (every floor), against the (M)ILP; kLeastSquares with HiGHS is the PWL model: left to it
    g, patterns, ignored, floor = instance(seed)
    opts = dict(subpath_constraints=patterns, elements_to_ignore=ignored,
                subpath_constraints_min_weight=floor, weight_type=int if integer else float)
    expected = route_oracle(g, patterns, ignored, floor, integer, squared, {})
    results = []
    for enabled in (False, True):
        m = model(g, solver, squared, enabled, **opts)
        success = m.solve()
        assert success == m.solve()
        dp = enabled and (not squared or solver == "gurobi")
        if dp:
            assert status(m) == ("infeasible" if math.isinf(expected) else "optimal")
        if math.isinf(expected):
            assert not success and not m.is_solved()
            assert m.solver.get_model_status() == "kInfeasible" and not m.solver.has_feasible_solution()
            if dp:
                assert m.solver.get_model_status(raw=True) == (3 if solver == "gurobi" else "kInfeasible")
                assert m.solve_statistics["milp_solver_status_for_num_paths_1"] == "kInfeasible"
            with pytest.raises(Exception, match="not solved"):
                m.get_solution()
        else:
            assert success and m.is_valid_solution()
            value = m.get_objective_value()
            results.append(value)
            if not squared or solver == "gurobi":
                assert value == pytest.approx(float(expected), abs=1e-5)
    if len(results) == 2:
        assert results[0] == pytest.approx(results[1], abs=1e-5)


def _small():
    g = nx.DiGraph()
    g.add_weighted_edges_from([("s", "a", 2), ("a", "t", 7), ("s", "b", 3), ("b", "t", 4)], weight="flow")
    return g


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("infeasible", [False, True])
def test_default_on_matches_milp(solver, squared, infeasible):
    patterns = [[("s", "a")], [("s", "b")]] if infeasible else [[("s", "a")]]
    native = model(_small(), solver, squared, False, subpath_constraints=patterns)
    default = model(_small(), solver, squared, None, subpath_constraints=patterns)
    assert default.solve() == native.solve()
    assert default.solver.get_model_status() == native.solver.get_model_status()
    expected = not squared or solver == "gurobi"
    assert (KEY in default.solve_statistics["optimizations_applied"]) == expected
    assert default.solve_statistics["smallk_loss_dp"]["decision"] == ("default: on" if expected else
        "default: off (kLeastSquares: only k = 1 with the exact objective)")
    if default.is_solved():
        assert default.get_objective_value() == native.get_objective_value() and default.is_valid_solution()
    if expected:
        assert status(default) == ("infeasible" if infeasible else "optimal")


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("kw", [
    {"fractional_flow": True}, {"error_scaling": {("s", "a"): .5}}, {"weight_type": float}, {"k": 3},
    {"subpath_constraints_coverage": .5}, {"subpath_constraints_coverage_length": 1, "length_attr": "length"},
    {"subpath_constraints_min_weight": 2}, {"subpath_constraints_min_weight": 0},
    {"additional_starts": ["a"]}, {"trusted_edges_for_safety": [("s", "b")]},
])
def test_default_off_outside_the_measured_regime(solver, kw):
    kw = dict(kw)
    g = _small()
    if kw.pop("fractional_flow", False):
        g.edges["s", "a"]["flow"] = 2.25
    native = model(g, solver, False, False, subpath_constraints=[[("s", "a")]], **dict(kw))
    default = model(g, solver, False, None, subpath_constraints=[[("s", "a")]], **dict(kw))
    assert KEY not in default.solve_statistics["optimizations_applied"]
    assert default.solve() == native.solve()
    assert default.solver.get_model_status() == native.solver.get_model_status()
    if default.is_solved():
        assert default.get_objective_value() == pytest.approx(native.get_objective_value())


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("extra,reason", [
    ({"subpath_constraints_coverage": .5}, "partial or length-qualified constraints"),
    ({"subpath_constraints_coverage_length": 1, "length_attr": "length"}, "partial or length-qualified constraints"),
    ({"k": 2, "weight_type": float}, "two constrained paths need integer weights"),
    ({"additional_starts": ["a"]}, "additional edges or boundaries"),
    ({"trusted_edges_for_safety": [("s", "b")]}, "trusted edges"),
    ({"solver_options": {"objective_cutoff": 1}}, "objective cutoff"),
])
def test_unsupported_constraint_semantics_stay_native(solver, extra, reason):
    opts = dict(subpath_constraints=[[("s", "a")]], **extra)
    forced = model(_small(), solver, **dict(opts))
    native = model(_small(), solver, enabled=False, **dict(opts))
    assert status(forced) == "ineligible"
    assert forced.solve_statistics["smallk_loss_dp"]["reason"] == reason
    assert forced.solve() == native.solve()
    assert forced.solver.get_model_status() == native.solver.get_model_status()
    if forced.is_solved():
        assert forced.get_objective_value() == pytest.approx(native.get_objective_value())


def test_noncontiguous_constraint_stays_native():
    # (s, a), (b, t) is not a path: no gap to fill (no a-b path), so the (M)ILP decides (infeasible)
    m = model(_small(), "highs", subpath_constraints=[[("s", "a"), ("b", "t")]])
    assert m.solve_statistics["smallk_loss_dp"]["reason"] == "noncontiguous constraints"


@needs_gurobi
def test_original_terminals_off_route_constant_and_floor():
    g = nx.DiGraph()
    g.add_weighted_edges_from([("s", "a", 2), ("a", "t", 7), ("s", "b", 11), ("b", "t", 13), ("x", "y", 17)], weight="flow")
    g.add_node("isolated")
    for squared in (False, True):
        m = model(g, "gurobi", squared, subpath_constraints=[[("a", "t")]], subpath_constraints_min_weight=19)
        assert status(m) == "optimal"
        assert m.solve() and m.is_valid_solution()
        assert m.get_solution()["paths"] == [["s", "a", "t"]] and m.get_solution()["weights"] == [19]
        assert m.get_objective_value() == sum(x ** (2 if squared else 1) for x in [17, 12, 11, 13, 17])


@pytest.mark.parametrize("solver", SOLVERS)
def test_node_expansion(solver):
    g = nx.DiGraph([("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")])
    nx.set_node_attributes(g, {"s": 2, "a": 3, "b": 11, "t": 7}, "flow")
    opts = dict(flow_attr_origin="node", subpath_constraints=[["s", "a", "t"]])
    for enabled in (False, True, None):
        m = model(g, solver, enabled=enabled, **opts)
        assert m.solve() and m.is_valid_solution()
        assert m.get_solution()["paths"] == [["s", "a", "t"]] and m.get_objective_value() == 16
        assert (status(m) == "optimal") == (enabled is not False)


def test_late_infeasibility_falls_back(monkeypatch):
    g = nx.DiGraph()
    g.add_edge("s", "a", flow=2)
    g.add_edge("s", "b", flow=3)
    real = onepathconstraints.solve
    clock = smallklossdispatch.time.perf_counter

    def late(*a, **kw):
        result = real(*a, **kw)
        monkeypatch.setattr(smallklossdispatch.time, "perf_counter", lambda: clock() + 1e6)
        return result
    monkeypatch.setattr(onepathconstraints, "solve", late)
    m = model(g, subpath_constraints=[[("s", "a")], [("s", "b")]])
    assert not getattr(m, "_smallk_loss_infeasible", False)
    assert status(m) == "fallback"
    assert KEY not in m.solve_statistics["optimizations_applied"]


@needs_gurobi
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("weight_type", [int, float])
def test_all_ignored_forced_route_still_needs_witness_floor(squared, weight_type):
    g = nx.DiGraph()
    g.add_edge("s", "t", flow=0)
    m = model(g, "gurobi", squared, weight_type=weight_type, elements_to_ignore=[("s", "t")],
              subpath_constraints=[[("s", "t")]], subpath_constraints_min_weight=2.25)
    assert status(m) == "optimal"
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == 0
    assert m.get_solution()["weights"] == [3 if weight_type is int else 2.25]


@pytest.mark.parametrize("invalid", ["flow", "scaling", "floor"])
def test_numeric_validation_precedes_structural_infeasibility(invalid):
    g = nx.DiGraph()
    g.add_edge("s", "a", flow=2)
    g.add_edge("s", "b", flow=3)
    kw = {}
    if invalid == "flow":
        g.edges["s", "a"]["flow"] = math.nan
    if invalid == "scaling":
        kw["scaling"] = {("s", "a"): math.nan}
    if invalid == "floor":
        kw["minimum_weight"] = math.inf
    with pytest.raises(ValueError):
        onepathconstraints.solve(g, [[("s", "a")], [("s", "b")]], "flow", **kw)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("squared", [False, True])
def test_default_real_witness_floor_is_not_zero(solver, squared):
    g = nx.DiGraph()
    g.add_edge("s", "a", flow=0)
    g.add_edge("a", "t", flow=0)
    for enabled in (False, True):
        m = model(g, solver, squared, enabled, weight_type=float, subpath_constraints=[[("s", "a")]])
        assert m.solve() and m.is_valid_solution()
        weight = m.get_solution()["weights"][0]
        assert weight >= 1e-4 - 1e-6
        if enabled and (not squared or solver == "gurobi"):
            assert weight == pytest.approx(1e-4, abs=1e-12)
            assert m.get_objective_value() == pytest.approx(2 * (1e-4) ** (2 if squared else 1), abs=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
def test_numpathsoptimization_with_constraints(solver):
    # k = 1 infeasible (two incompatible constraints) is decided by the DP; the loop goes on to k = 2
    for enabled in (False, None):
        npo = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, stop_on_first_feasible=True, max_num_paths=4,
                                      G=_small(), flow_attr="flow", weight_type=int,
                                      subpath_constraints=[[("s", "a")], [("s", "b")]],
                                      optimization_options={KEY: enabled},
                                      solver_options={"external_solver": solver, "threads": 1})
        assert npo.solve()
        assert npo.model.get_objective_value() == 6 and npo.model.k == 2

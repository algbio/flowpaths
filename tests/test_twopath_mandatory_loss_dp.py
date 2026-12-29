"""Exact two-path absolute loss with mandatory contiguous subpath constraints, integer weights
(flowpaths/utils/twopathconstraints.py, r30 of optimize_with_smallk_loss_dp): against complete route/weight enumeration;
through the public API of kLeastAbsErrors (k = 2) the same optimum or infeasibility as the (M)ILP and as brute force,
with both solvers; the default gate (bounded domain, zero error excluded by the flow values); the cases left to the
(M)ILP; fallbacks."""
import itertools
import math
import time

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import twopathconstraints
from test_smallk_loss_dp import all_paths, replay, model, status, SOLVERS, KEY
from test_onepath_mandatory_loss_dp import instance

@pytest.fixture(autouse=True)
def _extended_mode(monkeypatch):
    """These tests are about optimizations that are only in the mode "extended" with CP-SAT and Gurobi."""
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")



def witness(paths, weights, patterns, floor):
    edge_lists = [list(zip(p, p[1:])) for p in paths]
    return all(any(weight >= floor and any(edges[j:j + len(pattern)] == pattern for j in range(len(edges)))
                   for weight, edges in zip(weights, edge_lists)) for pattern in patterns)


def oracle(graph, patterns, floor, ignored=(), scaling=None):
    cap = math.ceil(max(floor, max(d["flow"] for _, _, d in graph.edges(data=True))))
    return min((replay(graph, paths, weights, ignored=ignored, scaling=scaling)
                for paths in itertools.combinations_with_replacement(all_paths(graph), 2)
                for weights in itertools.product(range(cap + 1), repeat=2)
                if witness(paths, weights, patterns, floor)), default=math.inf)


@pytest.mark.parametrize("seed", range(100))
def test_complete_route_weight_oracle(seed):
    graph, patterns, ignored, floor = instance(seed)
    scaling = {next(iter(graph.edges)): 0.5}
    if seed % 7 == 0:
        graph.edges[next(iter(graph.edges))]["flow"] = -2
    expected = oracle(graph, patterns, floor, ignored, scaling)
    answer, _ = twopathconstraints.solve(graph, patterns, "flow", integer_weights=True,
                                         minimum_weight=floor, ignored=ignored, scaling=scaling)
    if math.isinf(expected):
        assert answer is None
    else:
        assert answer.objective == expected
        assert witness(answer.paths, answer.weights, patterns, floor)
        assert replay(graph, answer.paths, answer.weights, ignored=ignored, scaling=scaling) == expected


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(24))
def test_public_api_same_optimum_as_milp_and_brute_force(solver, seed):
    graph, patterns, ignored, floor = instance(seed)
    expected = oracle(graph, patterns, floor, ignored)
    for enabled in (False, True, None):
        m = model(graph, solver, enabled=enabled, k=2, subpath_constraints=patterns, elements_to_ignore=ignored,
                  subpath_constraints_min_weight=floor)
        success = m.solve()
        if enabled is True:
            assert status(m) == ("infeasible" if math.isinf(expected) else "optimal")
        if math.isinf(expected):
            assert not success and m.solver.get_model_status() == "kInfeasible"
        else:
            assert success and m.is_valid_solution()
            assert m.get_objective_value() == pytest.approx(float(expected), abs=1e-6)
            sol = m.get_solution(remove_empty_paths=False)
            assert witness(sol["paths"], sol["weights"], patterns, floor)


def diamonds():
    graph = nx.DiGraph()
    for start, end, left, right, left_flow, right_flow in [("s", "m", "a", "b", 2, 7), ("m", "t", "c", "d", 7, 2)]:
        graph.add_weighted_edges_from([(start, left, left_flow), (left, end, left_flow),
                                       (start, right, right_flow), (right, end, right_flow)], weight="flow")
    return graph


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("reverse", [False, True])
def test_public_disconnected_assignments_and_weights(solver, reverse):
    graph = diamonds()
    patterns = [[("s", "a")], [("s", "b")], [("m", "c")], [("m", "d")], [("a", "m")]]
    if reverse:
        patterns.reverse()
    for enabled in (False, True):
        fit = model(graph, solver, k=2, enabled=enabled, subpath_constraints=patterns)
        assert fit.solve() and fit.is_valid_solution()
        assert fit.get_objective_value() == 0
        sol = fit.get_solution()
        assert witness(sol["paths"], sol["weights"], patterns, 1)
        if enabled:
            assert fit.solve_statistics["smallk_loss_dp"]["assignments"] == 2


def test_non_bipartite_and_resource_fallback():
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([("s", str(i), 2) for i in range(3)], weight="flow")
    fit = model(graph, k=2, subpath_constraints=[[e] for e in graph.edges])
    assert not fit.solve() and not fit.has_incumbent_solution()
    assert status(fit) == "infeasible"
    graph = nx.path_graph([str(i) for i in range(10)], create_using=nx.DiGraph)
    nx.set_edge_attributes(graph, 2, "flow")
    fit = model(graph, k=2, subpath_constraints=[[e] for e in graph.edges])
    assert fit.solve() and fit.is_valid_solution()
    assert status(fit) == "fallback"


def small(values=(2, 7, 3, 4)):
    g = nx.DiGraph()
    g.add_weighted_edges_from(zip(["s", "a", "s", "b"], ["a", "t", "b", "t"], values), weight="flow")
    return g


def fit(g, solver, enabled=None, **kw):
    return model(g, solver, enabled=enabled, k=kw.pop("k", 2),
                 subpath_constraints=kw.pop("subpath_constraints", [[("s", "a")], [("s", "b")]]), **kw)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("values,enabled", [((2, 7, 3, 4), True), ((2, 2, 7, 7), False), ((2, 3, 7, 7), True),
                                            ((2, 3, 5, 5), False), ((2, 3, 4, 4), True), ((0, 0, 0, 0), False)])
def test_default_floor_and_zero_value_guard(solver, values, enabled):
    a = fit(small(values), solver)
    b = fit(small(values), solver, False)
    assert a.solve() == b.solve() and a.solver.get_model_status() == b.solver.get_model_status()
    if a.is_solved():
        assert a.is_valid_solution() and a.get_objective_value() == b.get_objective_value()
    assert (status(a) == "optimal") == enabled
    assert a.solve_statistics["smallk_loss_dp"]["decision"].startswith("default: " + ("on" if enabled else "off"))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("kw", [
    {"weight_type": float}, {"subpath_constraints_min_weight": 2}, {"subpath_constraints_coverage": .5},
    {"error_scaling": {("s", "a"): .5}}, {"elements_to_ignore": [("s", "a")]},
    {"subpath_constraints": [[("s", "a"), ("b", "t")]]},
])
def test_default_off_outside_the_measured_regime(solver, kw):
    a = fit(small(), solver, **dict(kw))
    b = fit(small(), solver, False, **dict(kw))
    assert a.solve() == b.solve() and a.solver.get_model_status() == b.solver.get_model_status()
    assert status(a) not in ("optimal", "infeasible")
    if a.is_solved():
        assert a.is_valid_solution() and a.get_objective_value() == pytest.approx(b.get_objective_value())


def test_default_off_outside_the_bounded_domain():
    g = nx.path_graph([str(i) for i in range(140)], create_using=nx.DiGraph)
    for i, e in enumerate(g.edges):
        g.edges[e]["flow"] = 1 + i % 5
    m = model(g, "highs", enabled=None, k=2, subpath_constraints=[[("0", "1")]])
    assert m.solve_statistics["smallk_loss_dp"]["decision"] == "default: off (two constrained paths: outside the bounded domain)"


@pytest.mark.parametrize("solver", SOLVERS)
def test_conserved_positive_and_structural_negative(solver):
    g = nx.DiGraph()
    for i, w in enumerate([2, 3, 4]):
        g.add_edge("s", str(i), flow=w)
        g.add_edge(str(i), "t", flow=w)
    a = fit(g, solver, subpath_constraints=[[("s", "0")]])
    assert a.solve() and a.get_objective_value() > 0 and a.is_valid_solution()
    assert status(a) == "optimal"
    b = fit(g, solver, subpath_constraints=[[("s", str(i))] for i in range(3)])
    assert not b.solve() and not b.has_incumbent_solution()
    assert status(b) == "infeasible"
    assert b.solver.get_model_status() == "kInfeasible"


@pytest.mark.parametrize("solver", SOLVERS)
def test_explicit_optin_and_exhausted_budget(solver):
    a = fit(small((2, 2, 7, 7)), solver, enabled=True)
    assert a.solve() and status(a) == "optimal"
    b = fit(small(), solver, optimization_options={"smallk_loss_dp_time_limit": 0})
    assert b.solve() and b.is_valid_solution()
    assert status(b) == "skipped"


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("extra,reason", [
    ({"weight_type": float}, "two constrained paths need integer weights"),
    ({"subpath_constraints_min_weight": 1 + 1e-12}, "witness floor near an integer bound"),
    ({"k": 3}, "path count"),
])
def test_unsupported_stays_native(solver, extra, reason):
    a = fit(small(), solver, enabled=True, **dict(extra))
    b = fit(small(), solver, enabled=False, **dict(extra))
    assert status(a) == "ineligible" and a.solve_statistics["smallk_loss_dp"]["reason"] == reason
    assert a.solve() == b.solve()
    if a.is_solved():
        assert a.get_objective_value() == pytest.approx(b.get_objective_value())


@pytest.mark.parametrize("solver", SOLVERS)
def test_late_false_infeasibility_must_fall_back(monkeypatch, solver):
    def late(*args, **kwargs):
        time.sleep(.003)
        return None, {}
    monkeypatch.setattr(twopathconstraints, "solve", late)
    a = fit(small(), solver, optimization_options={"smallk_loss_dp_time_limit": .001})
    assert a.solve() and a.is_valid_solution()
    assert status(a) == "fallback"
    assert not getattr(a, "_smallk_loss_infeasible", False)
    assert KEY not in a.solve_statistics["optimizations_applied"]

"""
Tests for the objective-bound trusted edges optimization of kLeastAbsErrors, kLeastSquares and their versions with
cycles (see flowpaths/utils/objectivebound.py; option optimize_with_objective_bound_trusted_edges): with an upper bound U >= OPT, the edges e with c_e * f_e > U are trusted for
safety. The optimization must not change the optimum, U must come from solutions that are feasible for the full model
(in particular, satisfying the subpath / subset constraints), and cover_every_edge makes all edges trusted.
"""

import math

import networkx as nx
import pytest

import random

import flowpaths as fp
from flowpaths.utils import objectivebound
import os

# fixtures next to this file (independent of the working directory)
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
OFF = {"optimize_with_objective_bound_trusted_edges": False, "optimize_with_smallk_loss_dp": False}
# the certificate of the nearest flow (see test_flow_trust.py) would solve some models before the safety optimizations are applied,
# and least-squares models without Gurobi exactly
NO_FLOW_CERTIFICATE = {"optimize_with_nearest_flow_certificate": False}
NO_SAFETY = {
    "optimize_with_safe_paths": False,
    "optimize_with_safe_sequences": False,
    "optimize_with_safe_zero_edges": False,
    "optimize_with_subpath_constraints_as_safe_sequences": False,
}
ERROR_GRAPHS = fp.graphutils.read_graphs(f"{TESTS_DIR}/test_graphs_errors.graph")


def example_graph():
    #         s
    #        / \
    #      10   5
    #      /     \
    #     a       b
    #     |\     /|
    #     6 \   / 2
    #     |  \ /  |
    #     | 4 X 3 |
    #     |  / \  |
    #     |/     \|
    #     c       d
    #      \     /
    #       9   6
    #        \ /
    #         t
    G = nx.DiGraph()
    G.graph["id"] = "objective_bound_example"
    G.add_edge("s", "a", flow=10)
    G.add_edge("s", "b", flow=5)
    G.add_edge("a", "c", flow=6)
    G.add_edge("a", "d", flow=4)
    G.add_edge("b", "c", flow=3)
    G.add_edge("b", "d", flow=2)
    G.add_edge("c", "t", flow=9)
    G.add_edge("d", "t", flow=6)
    return G


def greedy_trap_graph(cycle: bool = False):
    # The heaviest path s-b-c-x-t explains the flow up to an error of 3, but it does not cover the constraints
    # [(a, c)] and [(c, t)], which (with k = 1) force the path s-a-c-t, of error 32 (34 with the cycle x-y-x).
    # Using U = 3 would trust the edges of s-b-c-x-t, which no feasible solution with k = 1 covers.
    G = nx.DiGraph()
    G.graph["id"] = f"greedy_trap_{cycle}"
    for u, v, f in [("s", "b", 8), ("b", "c", 8), ("c", "x", 8), ("x", "t", 8), ("s", "a", 1), ("a", "c", 1), ("c", "t", 1)]:
        G.add_edge(u, v, flow=f)
    if cycle:
        G.add_edge("x", "y", flow=1)
        G.add_edge("y", "x", flow=1)
    return G


def cyclic_graph():
    G = nx.DiGraph()
    G.graph["id"] = "objective_bound_cyclic"
    for u, v, f in [("s", "a", 6), ("a", "b", 9), ("b", "a", 5), ("b", "c", 4), ("c", "t", 4), ("a", "t", 2)]:
        G.add_edge(u, v, flow=f)
    return G


def check_statistics(model, objective):
    """The recorded upper bound is valid, and T(U) is as defined."""
    stats = model.solve_statistics
    U = stats["objective_upper_bound"]
    if U is None:
        assert stats["objective_bound_trusted_edges"] == 0
        return
    assert U >= objective - 1e-6
    assert stats["objective_upper_bound_source"] in stats["objective_upper_bound_candidates"]
    counted = [e for e in model.G.edges() if e not in model.edges_to_ignore and e not in model.additional_edges]
    expected = {e for e in counted if model.edge_error_scaling.get(e, 1) * model.G.edges[e][model.flow_attr] > U}
    # with the flow-trusted edges (see test_flow_trust.py), T(U) is a subset of the trusted edges
    assert model.objective_bound_trusted_edges >= expected
    assert stats["flow_trusted_edges"] is not None or model.objective_bound_trusted_edges == expected
    assert stats["objective_bound_trusted_edges"] == len(model.objective_bound_trusted_edges)
    assert expected <= set(model.trusted_edges_for_safety)


def solve_on_off(cls, G, **kwargs):
    """Solves the model with the option off and on; checks that both are valid, with the same objective value."""
    objectives = []
    models = []
    extra = dict(kwargs.pop("optimization_options", None) or {})
    if cls in (fp.kLeastAbsErrors, fp.kLeastSquares):
        # (on exact flows the zero-error certificate would solve the model before the bound is computed)
        extra = {**NO_CERTIFICATE, **extra}
    for options in [dict(OFF), {}]:
        model = cls(G, flow_attr="flow", optimization_options={**extra, **options}, solver_options=SOLVER_OPTIONS, **kwargs)
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        objectives.append(model.get_objective_value())
        models.append(model)
    assert objectives[0] == pytest.approx(objectives[1], abs=1e-6)
    assert models[0].solve_statistics["objective_upper_bound"] is None
    check_statistics(models[1], objectives[1])
    return models[1], objectives[1]


# ------------------------------------------------------------------------------------------ same optimum, DAGs

@pytest.mark.parametrize("graph", ERROR_GRAPHS, ids=lambda graph: graph.graph["id"][:8])
@pytest.mark.parametrize("weight_type", [int, float])
def test_same_optimum_dag(graph, weight_type):
    width = fp.stDAG(graph).get_width()
    solve_on_off(fp.kLeastAbsErrors, graph, k=width, weight_type=weight_type)


def test_trusted_edges_speed_up_example():
    # The greedy decomposition is optimal (error 0), so every edge with positive flow is trusted, and fixed paths appear
    model, objective = solve_on_off(fp.kLeastAbsErrors, example_graph(), k=4, weight_type=int, optimization_options=NO_FLOW_CERTIFICATE)
    assert objective == 0
    stats = model.solve_statistics
    assert stats["objective_upper_bound"] == 0
    assert stats["objective_bound_trusted_edges"] == 8
    assert stats["edge_variables=1"] > 0
    assert "optimize_with_objective_bound_trusted_edges" in stats["optimizations_applied"]
    assert stats["objective_bound_trust"].startswith("on")


def test_error_scaling_and_ignored_edges():
    G = example_graph()
    error_scaling = {("s", "a"): 0.5, ("a", "c"): 0.1}
    model, objective = solve_on_off(
        fp.kLeastAbsErrors, G, k=2, weight_type=int, error_scaling=error_scaling, elements_to_ignore=[("c", "t")])
    assert ("c", "t") not in model.objective_bound_trusted_edges


def test_additional_edges():
    G = example_graph()
    G.add_edge("s", "x", flow=7)
    G.add_edge("x", "t", flow=7)
    solve_on_off(fp.kLeastAbsErrors, G, k=2, weight_type=int, additional_edges=[("x", "c")], additional_edges_lambda=2)


def test_node_weighted_graph():
    G = nx.DiGraph()
    G.graph["id"] = "objective_bound_nodes"
    for node, flow in [("s", 12), ("a", 7), ("b", 5), ("c", 9), ("t", 12)]:
        G.add_node(node, flow=flow)
    G.add_edges_from([("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("a", "t"), ("c", "t"), ("b", "t")])
    solve_on_off(fp.kLeastAbsErrors, G, k=2, weight_type=int, flow_attr_origin="node")


# ------------------------------------------------------------------------------------------ constraints, DAGs

@pytest.mark.parametrize("weight_type", [int, float])
def test_subpath_constraints_satisfied_by_heuristic(weight_type):
    G = example_graph()
    constraints = [[("a", "d"), ("d", "t")], [("b", "c")]]
    model, objective = solve_on_off(fp.kLeastAbsErrors, G, k=2, weight_type=weight_type, subpath_constraints=constraints)
    assert model.solve_statistics["objective_upper_bound"] is not None
    # Every heuristic solution that was used covers the constraints with positive weight
    solution = model.get_solution()
    for constraint in constraints:
        assert any(set(constraint) <= set(zip(p[:-1], p[1:])) and w > 0 for p, w in zip(solution["paths"], solution["weights"]))


def test_greedy_solution_violating_subpath_constraints_is_not_used():
    G = greedy_trap_graph()
    constraints = [[("a", "c")], [("c", "t")]]
    model, objective = solve_on_off(fp.kLeastAbsErrors, G, k=1, weight_type=int, subpath_constraints=constraints)
    assert objective == 32
    assert model.get_solution()["paths"] == [["s", "a", "c", "t"]]
    # The greedy solution has objective 3, but it violates the constraints, so it is not feasible for the model
    assert model._objective_bound_evaluate([["s", "b", "c", "x", "t"]], [8]) is None
    assert model._objective_bound_evaluate([["s", "a", "c", "t"]], [1]) == 32
    candidates = model.solve_statistics["objective_upper_bound_candidates"]
    assert all(value is None or value >= objective for value in candidates.values())
    # Without constraints, the greedy solution is used
    unconstrained = fp.kLeastAbsErrors(G, flow_attr="flow", k=1, weight_type=int, optimization_options={"optimize_with_smallk_loss_dp": False}, solver_options=SOLVER_OPTIONS)
    assert unconstrained.solve_statistics["objective_upper_bound"] == 3
    assert unconstrained.objective_bound_trusted_edges == {("s", "b"), ("b", "c"), ("c", "x"), ("x", "t")}


def test_subpath_constraint_of_zero_flow_needs_positive_weight():
    # The constraint (a, b) has flow 0, and it must be covered by a path of weight >= 1
    G = nx.DiGraph()
    G.graph["id"] = "objective_bound_zero_flow_constraint"
    for u, v, f in [("s", "a", 1), ("a", "t", 1), ("s", "b", 1), ("b", "t", 1), ("a", "b", 0)]:
        G.add_edge(u, v, flow=f)
    model, objective = solve_on_off(fp.kLeastAbsErrors, G, k=2, weight_type=int, subpath_constraints=[[("a", "b")]])
    # With a weight-0 covering path, the optimum would be 2 (see test_zero_weight_subpaths.py)
    assert objective == 3


def test_external_safe_paths_are_constraints_for_the_upper_bound():
    # The external safe path s-b-t is not in the optimum, but the model enforces it; the greedy solution s-a-t (of
    # objective 0) does not contain it, so it cannot give the upper bound
    G = nx.DiGraph()
    G.graph["id"] = "objective_bound_external_safe_paths"
    for u, v, f in [("s", "a", 5), ("a", "t", 5), ("s", "b", 0), ("b", "t", 0)]:
        G.add_edge(u, v, flow=f)
    model = fp.kLeastAbsErrors(G, flow_attr="flow", k=1, weight_type=int, solver_options=SOLVER_OPTIONS,
                               optimization_options={"external_safe_paths": [[("s", "b"), ("b", "t")]]})
    assert model._objective_bound_evaluate([["s", "a", "t"]], [5]) is None
    model.solve()
    assert model.get_solution()["paths"] == [["s", "b", "t"]]
    assert model.get_objective_value() == 10


# ------------------------------------------------------------------------------------------ cover_every_edge

def test_cover_every_edge_computes_no_bound():
    G = example_graph()
    G.add_edge("a", "b", flow=0)
    objectives = []
    for options in [dict(NO_SAFETY), {}, dict(OFF)]:
        # The width is 4 (the edges a-c, a-d, b-c, b-d form an antichain)
        model = fp.kLeastAbsErrors(G, flow_attr="flow", k=4, weight_type=int, cover_every_edge=True,
                                   optimization_options=options, solver_options=SOLVER_OPTIONS)
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        objectives.append(model.get_objective_value())
        if options == {}:
            # No objective upper bound is computed (main does not trust the covered edges: no fixings asserted)
            assert model.solve_statistics["objective_upper_bound"] is None
    assert objectives[0] == pytest.approx(objectives[1]) == pytest.approx(objectives[2])


# ------------------------------------------------------------------------------------------ user-given upper bound

def test_user_objective_upper_bound():
    G = example_graph()
    reference = fp.kLeastAbsErrors(G, flow_attr="flow", k=1, weight_type=int, optimization_options=OFF, solver_options=SOLVER_OPTIONS)
    reference.solve()
    optimum = reference.get_objective_value()

    model = fp.kLeastAbsErrors(G, flow_attr="flow", k=1, weight_type=int, objective_upper_bound=optimum,
                               optimization_options={"objective_bound_heuristics": []}, solver_options=SOLVER_OPTIONS)
    stats = model.solve_statistics
    assert stats["objective_upper_bound"] == optimum
    assert stats["objective_upper_bound_source"] == "user"
    model.solve()
    assert model.get_objective_value() == optimum
    check_statistics(model, optimum)

    # A user bound larger than the heuristic one is not used
    model = fp.kLeastAbsErrors(G, flow_attr="flow", k=1, weight_type=int, objective_upper_bound=1000, solver_options=SOLVER_OPTIONS,
                               optimization_options={})
    assert model.solve_statistics["objective_upper_bound"] <= 1000
    assert model.solve_statistics["objective_upper_bound_candidates"]["user"] == 1000


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "3"])
def test_invalid_objective_upper_bound(value):
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(example_graph(), flow_attr="flow", k=2, objective_upper_bound=value)
    with pytest.raises(ValueError):
        fp.kLeastAbsErrorsCycles(cyclic_graph(), flow_attr="flow", k=2, objective_upper_bound=value)


@pytest.mark.parametrize("options", [{"objective_bound_heuristics": "greedy"}, {"objective_bound_heuristics": ["foo"]},
                                     {"optimize_with_objective_bound_trusted_edges": 1}])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(example_graph(), flow_attr="flow", k=2, weight_type=float, optimization_options=options)


def test_given_weights_do_not_use_the_optimization():
    # With given weights, no safe list is fixed to a path, so the trusted edges are not used
    G = example_graph()
    model = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, weight_type=int, solution_weights_superset=[6, 3, 4, 5],
                               solver_options=SOLVER_OPTIONS)
    assert model.solve_statistics["objective_upper_bound"] is None
    model.solve()
    assert model.is_solved()
    reference = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, weight_type=int, solution_weights_superset=[6, 3, 4, 5],
                                   optimization_options=OFF, solver_options=SOLVER_OPTIONS)
    reference.solve()
    assert model.get_objective_value() == reference.get_objective_value()


# ------------------------------------------------------------------------------------------ cyclic graphs

@pytest.mark.parametrize("weight_type", [int, float])
def test_same_optimum_cyclic(weight_type):
    model, objective = solve_on_off(fp.kLeastAbsErrorsCycles, cyclic_graph(), k=2, weight_type=weight_type)
    assert model.solve_statistics["objective_upper_bound"] is not None


def test_cyclic_greedy_uses_cycles():
    # The flow goes around the cycle a-b-a: with cycles, the greedy walk s-a-b-a-b-...-t explains it exactly
    G = nx.DiGraph()
    G.graph["id"] = "objective_bound_cycle"
    for u, v, f in [("s", "a", 2), ("a", "b", 6), ("b", "a", 4), ("b", "t", 2)]:
        G.add_edge(u, v, flow=f)
    model, objective = solve_on_off(fp.kLeastAbsErrorsCycles, G, k=1, weight_type=int)
    assert objective == 0
    assert model.solve_statistics["objective_upper_bound"] == 0
    assert model.solve_statistics["objective_bound_trusted_edges"] == 4


def test_greedy_solution_violating_subset_constraints_is_not_used():
    G = greedy_trap_graph(cycle=True)
    constraints = [[("a", "c")], [("c", "t")]]
    model, objective = solve_on_off(fp.kLeastAbsErrorsCycles, G, k=1, weight_type=int, subset_constraints=constraints)
    assert objective == 34
    assert model._objective_bound_evaluate([["s", "b", "c", "x", "t"]], [8]) is None
    candidates = model.solve_statistics["objective_upper_bound_candidates"]
    assert all(value is None or value >= objective for value in candidates.values())


def test_subset_constraints_repaired_with_detours():
    # The heaviest walk s-a-t does not use the edges of the constraint {(a, b), (b, a)}; a detour a-b-a covers it
    G = nx.DiGraph()
    G.graph["id"] = "objective_bound_detour"
    for u, v, f in [("s", "a", 10), ("a", "t", 10), ("a", "b", 1), ("b", "a", 1)]:
        G.add_edge(u, v, flow=f)
    model, objective = solve_on_off(fp.kLeastAbsErrorsCycles, G, k=1, weight_type=int, subset_constraints=[[("a", "b"), ("b", "a")]])
    assert objective == 18
    assert model.solve_statistics["objective_upper_bound"] == 18


@pytest.mark.parametrize("graph_file", [
    "gt3.kmer15.(130000.132000).V23.E32.cyc100.graph",
    "gt6.kmer15.(4208000.4210000).V33.E50.cyc157.graph",
])
def test_same_optimum_cyclic_real(graph_file):
    G = fp.graphutils.read_graphs(f"{TESTS_DIR}/cyclic_graphs/{graph_file}")[0]
    width = fp.stDiGraph(G).get_width()
    model, objective = solve_on_off(fp.kLeastAbsErrorsCycles, G, k=width, weight_type=int)
    # These flows are exactly decomposable into walks, and the greedy decomposition with cycles finds it
    assert objective == 0
    assert model.solve_statistics["objective_upper_bound"] == 0


# ------------------------------------------------------------------------------------------ least squares

def _least_squares_objective(model):
    # The piecewise-linear model (HiGHS) is solved exactly: compare its objective; the exact model (Gurobi): the true one
    return model.solve_statistics["pwl_objective_value"] if not model.exact else model.get_objective_value()


def _gurobi_available():
    try:
        import gurobipy
        gurobipy.Model(env=gurobipy.Env(params={"OutputFlag": 0})).optimize()
        return True
    except Exception:
        return False


LS_SOLVERS = [{"external_solver": "highs"}] + ([{"external_solver": "gurobi"}] if _gurobi_available() else [])


@pytest.mark.parametrize("solver", LS_SOLVERS, ids=lambda s: s["external_solver"])
@pytest.mark.parametrize("cls, G, kwargs", [
    (fp.kLeastSquares, example_graph(), {"k": 2}),
    (fp.kLeastSquares, example_graph(), {"k": 2, "subpath_constraints": [[("a", "d"), ("d", "t")], [("b", "c")]]}),
    (fp.kLeastSquares, greedy_trap_graph(), {"k": 1, "subpath_constraints": [[("a", "c")], [("c", "t")]]}),
    (fp.kLeastSquaresCycles, cyclic_graph(), {"k": 2}),
    (fp.kLeastSquaresCycles, greedy_trap_graph(cycle=True), {"k": 1, "subset_constraints": [[("a", "c")], [("c", "t")]]}),
], ids=["dag", "dag_constraints", "dag_greedy_trap", "cyclic", "cyclic_greedy_trap"])
def test_least_squares_same_optimum(solver, cls, G, kwargs):
    objectives = []
    # (the exact small-k loss DP would answer k = 1 before the bound is computed)
    for options in [dict(OFF), {"optimize_with_smallk_loss_dp": False, **NO_FLOW_CERTIFICATE}]:
        model = cls(G, flow_attr="flow", weight_type=int, optimization_options=options,
                    solver_options={**SOLVER_OPTIONS, **solver}, **kwargs)
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        objectives.append(_least_squares_objective(model))
    assert objectives[0] == pytest.approx(objectives[1], abs=1e-6, rel=1e-6)
    stats = model.solve_statistics
    U = stats["objective_upper_bound"]
    if U is not None:
        # The upper bound is the least-squares objective value of a feasible solution: at least the optimum
        assert U >= model.get_objective_value() - 1e-6
        counted = [e for e in model.G.edges() if e not in model.edges_to_ignore and e not in model.additional_edges]
        expected = {e for e in counted if model.edge_error_scaling.get(e, 1) * model.G.edges[e]["flow"] ** 2 > U}
        assert model.objective_bound_trusted_edges >= expected
    if G.graph["id"].startswith("greedy_trap"):
        # The greedy solution (error 3 in absolute value) violates the constraints
        walk = [["s", "b", "c", "x", "t"]]
        assert model._objective_bound_evaluate(walk, [8]) is None


def test_least_squares_num_paths_optimization():
    G = example_graph()
    results = []
    for options in [dict(OFF), {}]:
        npo = fp.NumPathsOptimization(model_type=fp.kLeastSquares, stop_on_delta_abs=0, G=G, flow_attr="flow", weight_type=int,
                                      optimization_options=options, solver_options=SOLVER_OPTIONS)
        npo.solve()
        assert npo.is_solved()
        results.append(npo.model.solve_statistics["pwl_objective_value"])
    assert results[0] == pytest.approx(results[1], abs=1e-6)


# ------------------------------------------------------------------------------------------ integer error variables

@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_fractional_flows_with_integer_weights(solver):
    # With integer weights and fractional flow values the error variables of kLeastAbsErrors are continuous (they were
    # integer, rounding the errors up); U must be evaluated as the model does (else U < OPT would be possible)
    G = nx.DiGraph()
    G.graph["id"] = "objective_bound_fractional"
    for u, v, f in [("s", "a", 2.5), ("a", "t", 2.5), ("s", "b", 1.5), ("b", "t", 1.5), ("a", "b", 0.5)]:
        G.add_edge(u, v, flow=f)
    objectives = []
    for options in [dict(OFF), {}]:
        # (k = 1 was infeasible with integer error variables: the error variable of (a, b) has upper bound 0.5)
        model = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, weight_type=int, optimization_options=options,
                                   solver_options={**SOLVER_OPTIONS, "external_solver": solver})
        model.solve()
        assert model.is_solved()
        objectives.append(model.solver.get_objective_value())
    assert objectives[0] == pytest.approx(objectives[1], abs=1e-6)
    U = model.solve_statistics["objective_upper_bound"]
    assert U is not None and U >= objectives[1] - 1e-6
    # every error is 0.5 (rounded up to 1 with the former integer error variables: 5)
    assert not model._integer_edge_errors()
    assert model._objective_bound_evaluate([["s", "a", "t"], ["s", "b", "t"]], [2, 1]) == pytest.approx(2.5)


# ------------------------------------------------------------------------------------------ depth gate

def long_path_graph(length, k_paths=2):
    # k parallel paths of `length` edges: the greedy U explains them exactly (U = 0), so T(U) is every edge
    G = nx.DiGraph()
    G.graph["id"] = f"long_{length}"
    for p in range(k_paths):
        nodes = ["s"] + [f"p{p}_{i}" for i in range(length - 1)] + ["t"]
        for u, v in zip(nodes[:-1], nodes[1:]):
            G.add_edge(u, v, flow=3 + p)
    return G


NO_CERTIFICATE = {"optimize_with_exact_flow_certificate": False, "optimize_with_smallk_loss_dp": False}


def test_depth_gate():
    # Deep, but the greedy U trusts edges: the heuristics run
    model = fp.kLeastAbsErrors(long_path_graph(600), flow_attr="flow", k=2, weight_type=int, solver_options=SOLVER_OPTIONS,
                               optimization_options=NO_CERTIFICATE)
    assert model.solve_statistics["objective_bound_depth"] >= objectivebound.OBJECTIVE_BOUND_TRUST_MAX_DEPTH
    assert model.solve_statistics["objective_bound_trust"].startswith("on")
    # Deep, and with k = 1 the greedy U (the second path's flow over 599 edges = 2396) exceeds every edge error: skipped
    model = fp.kLeastAbsErrors(long_path_graph(600), flow_attr="flow", k=1, weight_type=int, solver_options=SOLVER_OPTIONS,
                               optimization_options=NO_CERTIFICATE)
    assert model.solve_statistics["objective_bound_trust"].startswith("off: depth gate")
    assert model.solve_statistics["objective_upper_bound"] is None
    model.solve()
    reference = fp.kLeastAbsErrors(long_path_graph(600), flow_attr="flow", k=1, weight_type=int, solver_options=SOLVER_OPTIONS,
                                   optimization_options={**OFF, **NO_CERTIFICATE})
    reference.solve()
    assert model.get_objective_value() == reference.get_objective_value()
    # Shallow: no gate
    model = fp.kLeastAbsErrors(long_path_graph(50), flow_attr="flow", k=1, weight_type=int, solver_options=SOLVER_OPTIONS,
                               optimization_options=NO_CERTIFICATE)
    assert "objective_bound_depth_gate" not in model.solve_statistics
    # A user-given bound is still used below the gate
    model = fp.kLeastAbsErrors(long_path_graph(600), flow_attr="flow", k=1, weight_type=int, solver_options=SOLVER_OPTIONS,
                               objective_upper_bound=1000)
    assert model.solve_statistics["objective_upper_bound"] == 1000
    # Not for the models with cycles or kLeastSquares
    model = fp.kLeastSquares(long_path_graph(600), flow_attr="flow", k=1, weight_type=int, solver_options=SOLVER_OPTIONS,
                               optimization_options=NO_CERTIFICATE)
    assert "objective_bound_depth" not in model.solve_statistics


# ------------------------------------------------------------------------------------------ exactness, random instances

def random_error_dag(rng, n=7):
    while True:
        G = nx.DiGraph()
        G.graph["id"] = f"rnd_{rng.random()}"
        names = [str(i) for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.4:
                    G.add_edge(names[i], names[j], flow=rng.randint(0, 12))
        if G.number_of_edges() >= 4:
            return G


def random_error_cyclic(rng, n=6):
    # a DAG plus one backward edge, keeping some source and some sink
    while True:
        G = random_error_dag(rng, n)
        edges = list(G.edges())
        u, v = edges[rng.randrange(len(edges))]
        G.add_edge(v, u, flow=rng.randint(0, 6))
        if any(G.in_degree(x) == 0 for x in G.nodes()) and any(G.out_degree(x) == 0 for x in G.nodes()):
            return G


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("seed", range(8))
def test_random_same_optimum(solver, seed):
    rng = random.Random(seed)
    G = random_error_dag(rng)
    width = fp.stDAG(G).get_width()
    edges = list(G.edges())
    constraint = [edges[rng.randrange(len(edges))]]
    for cls, k, kwargs in [(fp.kLeastAbsErrors, max(1, width - 1), {}), (fp.kLeastAbsErrors, width, {"subpath_constraints": [constraint]}),
                           (fp.kLeastSquares, max(1, width - 1), {}), (fp.kLeastSquares, width, {"subpath_constraints": [constraint]})]:
        for weight_type in [int, float]:
            values = []
            for options in [dict(OFF), dict(NO_FLOW_CERTIFICATE)]:
                model = cls(G, flow_attr="flow", k=k, weight_type=weight_type, optimization_options=options,
                            solver_options={**SOLVER_OPTIONS, "external_solver": solver}, **kwargs)
                model.solve()
                assert model.is_solved() and model.is_valid_solution()
                values.append(model.solve_statistics.get("pwl_objective_value", model.solver.get_objective_value())
                              if cls is fp.kLeastSquares else model.get_objective_value())
            assert values[0] == pytest.approx(values[1], abs=1e-5, rel=1e-6), (cls.__name__, weight_type)
            U = model.solve_statistics["objective_upper_bound"]
            if U is not None:
                assert U >= values[1] - 1e-5


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("seed", range(6))
def test_random_same_optimum_cyclic(solver, seed):
    # (seed 2: a cycle unreachable from the source; the trusted edges made the dominators of the safe sequences fail,
    # fixed in safetypathcoverscycles.find_idom)
    rng = random.Random(100 + seed)
    G = random_error_cyclic(rng)
    width = fp.stDiGraph(G).get_width()
    for cls in [fp.kLeastAbsErrorsCycles, fp.kLeastSquaresCycles]:
        for k in sorted({max(1, width - 1), width}):
            values = []
            for options in [dict(OFF), {}]:
                model = cls(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options,
                            solver_options={**SOLVER_OPTIONS, "external_solver": solver})
                model.solve()
                assert model.is_solved()
                values.append(model.solver.get_objective_value())
            assert values[0] == pytest.approx(values[1], abs=1e-5, rel=1e-6), cls.__name__

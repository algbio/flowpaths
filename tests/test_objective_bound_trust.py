"""
Tests for the objective-bound trusted edges optimization of kLeastAbsErrors and kLeastAbsErrorsCycles
(see flowpaths/utils/objectivebound.py): with an upper bound U >= OPT, the edges e with c_e * f_e > U are trusted for
safety. The optimization must not change the optimum, U must come from solutions that are feasible for the full model
(in particular, satisfying the subpath / subset constraints), and cover_every_edge makes all edges trusted.
"""

import math
import time

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import objectivebound
import os

# fixtures next to this file (independent of the working directory)
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
OFF = {"optimize_with_objective_bound_trusted_edges": False}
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
    assert model.objective_bound_trusted_edges == expected
    assert stats["objective_bound_trusted_edges"] == len(expected)
    assert expected <= set(model.trusted_edges_for_safety)


def solve_on_off(cls, G, **kwargs):
    """Solves the model with the option off and on; checks that both are valid, with the same objective value."""
    objectives = []
    models = []
    extra = dict(kwargs.pop("optimization_options", None) or {})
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
    model, objective = solve_on_off(fp.kLeastAbsErrors, example_graph(), k=4, weight_type=int)
    assert objective == 0
    stats = model.solve_statistics
    assert stats["objective_upper_bound"] == 0
    assert stats["objective_bound_trusted_edges"] == 8
    assert stats["edge_variables=1"] > 0
    assert "optimize_with_objective_bound_trusted_edges" in stats["optimizations_applied"]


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
    unconstrained = fp.kLeastAbsErrors(G, flow_attr="flow", k=1, weight_type=int, solver_options=SOLVER_OPTIONS)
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

def test_cover_every_edge_trusts_all_edges():
    G = example_graph()
    G.add_edge("a", "b", flow=0)
    edges = set(G.edges())
    objectives = []
    for options in [dict(NO_SAFETY), {}, dict(OFF)]:
        # The width is 4 (the edges a-c, a-d, b-c, b-d form an antichain)
        model = fp.kLeastAbsErrors(G, flow_attr="flow", k=4, weight_type=int, cover_every_edge=True,
                                   optimization_options=options, solver_options=SOLVER_OPTIONS)
        # Also the edge (a, b) of flow 0 is trusted, since every solution covers it
        assert edges <= set(model.trusted_edges_for_safety)
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        objectives.append(model.get_objective_value())
        if options == {}:
            assert model.solve_statistics["edge_variables=1"] > 0
            # No objective upper bound is needed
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
    model = fp.kLeastAbsErrors(G, flow_attr="flow", k=1, weight_type=int, objective_upper_bound=1000, solver_options=SOLVER_OPTIONS)
    assert model.solve_statistics["objective_upper_bound"] <= 1000
    assert model.solve_statistics["objective_upper_bound_candidates"]["user"] == 1000


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "3"])
def test_invalid_objective_upper_bound(value):
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(example_graph(), flow_attr="flow", k=2, objective_upper_bound=value)
    with pytest.raises(ValueError):
        fp.kLeastAbsErrorsCycles(cyclic_graph(), flow_attr="flow", k=2, objective_upper_bound=value)


@pytest.mark.parametrize("options", [{"objective_bound_incumbent_time": -1}, {"objective_bound_heuristics": "greedy"},
                                     {"objective_bound_heuristics": ["foo"]}])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(example_graph(), flow_attr="flow", k=2, optimization_options=options)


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


# ------------------------------------------------------------------------------------------ incumbent phase

def test_rebuild_with_incumbent_upper_bound():
    G = ERROR_GRAPHS[0]
    width = fp.stDAG(G).get_width()
    reference = fp.kLeastAbsErrors(G, flow_attr="flow", k=width, weight_type=int, optimization_options=OFF, solver_options=SOLVER_OPTIONS)
    reference.solve()
    optimum = reference.get_objective_value()
    incumbent = (reference.get_objective_upper_bound_for_more_paths(), reference.get_solution_paths())
    assert incumbent[0] == pytest.approx(optimum)

    model = fp.kLeastAbsErrors(G, flow_attr="flow", k=width, weight_type=int, solver_options=SOLVER_OPTIONS,
                               optimization_options={"objective_bound_heuristics": [], "objective_bound_incumbent_time": 1})
    assert model.solve_statistics["objective_upper_bound"] is None
    phase = {}
    assert model._objective_bound_rebuild_and_solve(incumbent, time.perf_counter(), 60, phase)
    assert phase["rebuilt"]
    stats = model.solve_statistics
    assert stats["objective_upper_bound_source"] == "incumbent"
    assert stats["objective_upper_bound"] == pytest.approx(optimum)
    assert model.is_valid_solution()
    assert model.get_objective_value() == pytest.approx(optimum)
    check_statistics(model, optimum)


@pytest.mark.parametrize("cls, G, kwargs", [
    (fp.kLeastAbsErrors, ERROR_GRAPHS[1], {}),
    (fp.kLeastAbsErrors, greedy_trap_graph(), {"subpath_constraints": [[("a", "c")], [("c", "t")]]}),
    (fp.kLeastAbsErrorsCycles, cyclic_graph(), {"subset_constraints": [[("b", "c")]]}),
], ids=["dag", "dag_constraints", "cyclic_constraints"])
@pytest.mark.parametrize("incumbent_time", [1e-3, 0.05])
def test_incumbent_phase_same_optimum(cls, G, kwargs, incumbent_time):
    k = 1 if G.graph["id"].startswith("greedy_trap") else (fp.stDAG(G).get_width() if cls is fp.kLeastAbsErrors else 2)
    objectives = []
    for options in [dict(OFF), {"objective_bound_heuristics": [], "objective_bound_incumbent_time": incumbent_time}]:
        model = cls(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options, solver_options=SOLVER_OPTIONS, **kwargs)
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        objectives.append(model.get_objective_value())
        if "objective_bound_incumbent_time" in options:
            assert "objective_bound_incumbent_phase" in model.solve_statistics
            check_statistics(model, objectives[-1])
    assert objectives[0] == pytest.approx(objectives[1])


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


# ------------------------------------------------------------------------------------------ NumPathsOptimization

class RecordingkLeastAbsErrors(fp.kLeastAbsErrors):
    calls = []

    def __init__(self, *args, **kwargs):
        options = kwargs.get("optimization_options") or {}
        RecordingkLeastAbsErrors.calls.append(
            (kwargs.get("k"), kwargs.get("objective_upper_bound"), options.get("objective_upper_bound_source")))
        super().__init__(*args, **kwargs)


def test_num_paths_optimization_passes_previous_optimum():
    G = example_graph()
    RecordingkLeastAbsErrors.calls = []
    results = []
    for model_type in [RecordingkLeastAbsErrors, fp.kLeastAbsErrors]:
        options = {} if model_type is RecordingkLeastAbsErrors else dict(OFF)
        npo = fp.NumPathsOptimization(model_type=model_type, stop_on_delta_abs=0, G=G, flow_attr="flow", weight_type=int,
                                      optimization_options=options, solver_options=SOLVER_OPTIONS)
        npo.solve()
        assert npo.is_solved()
        results.append((npo.get_objective_value(), len(npo.get_solution(remove_empty_paths=True)["paths"])))
    assert results[0] == results[1]

    # The first call is get_lowerbound_k(); then k = 1, 2, ... The model for k >= 2 receives the optimum for k - 1
    calls = RecordingkLeastAbsErrors.calls[1:]
    assert calls[0] == (1, None, None)
    optima = {}
    for k in range(1, len(calls) + 1):
        reference = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, optimization_options=OFF, solver_options=SOLVER_OPTIONS)
        reference.solve()
        optima[k] = reference.get_objective_value()
    for (k, upper_bound, source) in calls[1:]:
        assert source == "previous_k"
        assert upper_bound == pytest.approx(optima[k - 1])


# ------------------------------------------------------------------------------------------ helpers

def test_widest_walks_greedy_matches_max_bottleneck_in_dags():
    G = example_graph()
    stG = fp.stDAG(G)
    capacity = {e: stG.edges[e]["flow"] for e in stG.edges() if e[0] != stG.source and e[1] != stG.sink}
    walks = objectivebound.widest_walks_greedy(stG, capacity, max_walks=10)
    _, weights = stG.decompose_using_max_bottleneck("flow")
    assert [w for _, w in walks] == sorted(weights, reverse=True)
    assert sorted(w for _, w in walks) == sorted(weights)


def test_check_objective_upper_bound():
    assert objectivebound.check_objective_upper_bound(None, "test") is None
    assert objectivebound.check_objective_upper_bound(3, "test") == 3.0
    assert objectivebound.objective_upper_bound_with_slack(0) > 0
    assert math.isclose(objectivebound.objective_upper_bound_with_slack(100), 100, rel_tol=1e-8)


@pytest.mark.parametrize("cls, G", [
    (fp.kLeastAbsErrors, ERROR_GRAPHS[0]),
    (fp.kLeastAbsErrorsCycles, fp.graphutils.read_graphs(f"{TESTS_DIR}/cyclic_graphs/gt5.kmer27.(655000.660000).V18.E27.mincyc4.graph")[0]),
], ids=["dag", "cyclic"])
def test_heuristic_solution_is_the_incumbent_at_the_time_limit(cls, G):
    k = fp.stDAG(G).get_width() if cls is fp.kLeastAbsErrors else fp.stDiGraph(G).get_width()
    model = cls(G, flow_attr="flow", k=k, weight_type=int, solver_options={**SOLVER_OPTIONS, "time_limit": 0})
    model.solve()
    assert not model.is_solved()
    assert model.has_incumbent_solution()
    upper_bound = model.solve_statistics["objective_upper_bound"]
    assert model.get_incumbent_objective_value() <= upper_bound
    walks = model.get_incumbent_solution_paths() if cls is fp.kLeastAbsErrors else model.get_incumbent_solution_walks()
    assert len(walks) == k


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
    for options in [dict(OFF), {}]:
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
        assert model.objective_bound_trusted_edges == expected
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

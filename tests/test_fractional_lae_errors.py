"""kLeastAbsErrors(Cycles) with integer path weights on fractional observations (C5): the absolute errors
|f - sum of weights| are real numbers, so the error variables are continuous (they were integer, i.e. the
objective was the sum of ceilings: 1 instead of .5 on one edge of flow 1.5). The path selection model, R_agg
(given-weights safety), the annotated residual reformulation, objective-bound heuristics and the component split
use the same continuous loss. Expected optima by hand or by enumeration."""
import math

import networkx as nx
import pytest

import flowpaths as fp


def gurobi_available() -> bool:
    try:
        import gurobipy
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])


def options(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 10, "tolerance": 1e-6}


solver_options = options


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("value", [0.5, 1.5, 2.25])
def test_fractional_lae_errors_with_integer_weights(solver, cyclic, value):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=value)
    cls = fp.kLeastAbsErrorsCycles if cyclic else fp.kLeastAbsErrors
    m = cls(G, "flow", k=1, weight_type=int, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(min(value % 1, 1 - value % 1), abs=2e-6)

@pytest.mark.parametrize("solver", SOLVERS)
def test_given_lae_weights_can_overexplain_shared_edge(solver):
    G = nx.DiGraph()
    G.add_edges_from([("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")], flow=1.5)
    m = fp.kLeastAbsErrors(G, "flow", k=2, weight_type=int, solution_weights_superset=[10, 10],
                           subpath_constraints=[[("s", "a")], [("s", "b")]], solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(4 * 8.5 + 18.5)

@pytest.mark.parametrize("solver", SOLVERS)
def test_fractional_lae_ragg_does_not_round_lower_bound(solver):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1.25)
    m = fp.kLeastAbsErrors(G, "flow", k=1, weight_type=int,
                           optimization_options={"optimize_with_given_weights_safety": True,
                                                 "given_weights_safety_deferral_time": 0},
                           solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(.25)
    assert not m._given_weights_safety_instance()["objective_integral"]
    assert m.solve_statistics["given_weights_safety_lower_bound"] <= .25 + 1e-6

@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("values,annotation", [((1.5, 2.5), 0.25), ((0.5, 1.5), 1.25)])
@pytest.mark.parametrize("selection", [False, True])
def test_fractional_annotation_residual_and_selection(solver, values, annotation, selection):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=values[0])
    G.add_edge("b", "c", flow=values[1])
    expected = min(sum(abs(f - annotation - w) for f in values) for w in range(5))
    out = []
    for residual in [False, True]:
        m = fp.kLeastAbsErrors(G, "flow", k=1, weight_type=int,
                               annotated_paths=[["a", "b", "c"]], annotated_paths_weights=[annotation],
                               novel_path_required_subpaths=[[["a", "b", "c"]]],
                               optimization_options={"mode": "auto", "optimize_with_annotated_residual": residual,
                                                     "optimize_with_annotated_path_selection": selection},
                               solver_options=options(solver))
        assert m.solve() and m.is_valid_solution()
        out.append(m.get_objective_value())
    assert out == pytest.approx([expected, expected], abs=2e-6)

@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("kind", ["kLeastAbsErrors", "kLeastAbsErrorsCycles", "kLeastSquares"])
@pytest.mark.parametrize("annotated", [False, True])
def test_component_residuals_are_real_when_weights_are_integer(solver, kind, annotated):
    if annotated and kind != "kLeastAbsErrors":
        pytest.skip("only LAE supports fixed annotation residual reduction")
    graph = nx.DiGraph()
    graph.add_edge('a', 'b', flow=.25)
    graph.add_edge('c', 'd', flow=1)
    extra = {}
    if annotated:
        graph.add_edge('e', 'f', flow=.5)
        extra = dict(annotated_paths=[['e', 'f']], annotated_paths_weights=[.75])
    model = getattr(fp, kind)(graph, "flow", k=1, weight_type=int,
                             optimization_options=dict(optimize_with_component_dp=True),
                             solver_options=solver_options(solver), **extra)
    assert model.solve() and model.is_valid_solution()
    assert model.get_solution()['edge_errors']['a', 'b'] == pytest.approx(.25)
    if annotated:
        assert model.get_solution()['edge_errors']['e', 'f'] == pytest.approx(.25)
    expected = (.25**2 if kind == "kLeastSquares" else .25) + (.25 if annotated else 0)
    assert model.get_objective_value() == pytest.approx(expected)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kLeastAbsErrorsCycles])
@pytest.mark.parametrize("mode", ["default", "auto"])
def test_fractional_lae_rounds_weight_to_nearest(solver, cls, mode):
    """One edge of flow 1.75, integer weights, k = 1: weight 2 (error .25) beats weight 1 (error .75). Needs both
    continuous errors and the weight bound ceil(1.75) = 2 (the old int(1.75) = 1 forced error .75)."""
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1.75)
    m = cls(G, "flow", k=1, weight_type=int, optimization_options={"mode": "auto"} if mode == "auto" else {},
            solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_solution()["weights"] == [2]
    assert m.get_objective_value() == pytest.approx(.25, abs=2e-6)
    assert m.get_solution()["edge_errors"][("a", "b")] == pytest.approx(.25, abs=2e-6)

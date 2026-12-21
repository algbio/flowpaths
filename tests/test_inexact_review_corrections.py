"""
Regression cases for kInexactFlowDecomp and MinInexactFlowDecomp, after the review of the shortcut fixes of the exact
models (the corrections of the inexact models that are analogous to those fixes).
"""
import networkx as nx
import pytest

import flowpaths as fp

INF = float("inf")


def _gurobi_available():
    try:
        import gurobipy  # noqa: F401
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


HIGHS = {"external_solver": "highs", "threads": 1, "tolerance": 1e-6, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "tolerance": 1e-6, "time_limit": 60}
SOLVERS = [HIGHS] + ([GUROBI] if _gurobi_available() else [])
SOLVER_IDS = ["highs", "gurobi"][:len(SOLVERS)]
NO_HEURISTICS = {"optimize_with_greedy": False, "optimize_with_catfish": False}


def graph(*edges):
    g = nx.DiGraph()
    for u, v, lb, ub in edges:
        g.add_edge(u, v, lb=lb, ub=ub)
    return g


# ---------------------------------------------------------------------------------------------- integer intervals
@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("options", [{}, NO_HEURISTICS], ids=["default", "no_heuristics"])
@pytest.mark.parametrize("lb,ub,weight", [
    (600_000_000.6, INF, 600_000_001),
    (1_000_000_001, 1_000_000_001, 1_000_000_001),
    (2_000_000_000, 2_000_000_000.9, 2_000_000_000),
    (3_000_000_000.5, 3_000_000_002, 3_000_000_001),
])
def test_integer_weights_round_the_interval_exactly(solver, options, lb, ub, weight):
    # With integer weights, [lb, ub] is [ceil(lb), floor(ub)]; a relative rounding margin of 1e-9 moved large interval
    # ends by one unit (600000000.6 became 600000000, and every integer lower bound above 1e9 lost one unit).
    g = graph(("s", "t", lb, ub))
    for model in (fp.MinInexactFlowDecomp(g, "lb", "ub", optimization_options=options, solver_options=solver),
                  fp.kInexactFlowDecomp(g, "lb", "ub", k=1, optimization_options=options, solver_options=solver)):
        assert model.solve()
        assert model.get_solution()["weights"] == [weight]
        assert model.is_valid_solution(tolerance=1e-9)


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("lb,ub", [(10_000_000.005, 10_000_000.5), (1_000_000_000.25, 1_000_000_000.75)])
def test_integer_weights_interval_without_integer(solver, lb, ub):
    g = graph(("s", "a", lb, ub), ("a", "t", 0, INF))
    model = fp.kInexactFlowDecomp(g, "lb", "ub", k=1, solver_options=solver)
    assert not model.solve()
    assert model.get_model_status() == "kInfeasible"
    assert not fp.MinInexactFlowDecomp(g, "lb", "ub", solver_options=solver).solve()
    # with float weights the interval is not empty
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", weight_type=float, solver_options=solver)
    assert model.solve()
    assert lb <= model.get_solution()["weights"][0] <= ub


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
def test_integer_weights_large_tightened_intervals(solver):
    # Interval tightening on integer intervals above 1e9 is exact too: the conservation at a implies f(a, t) = 1
    g = graph(("s", "a", 1_000_000_001, 1_000_000_001), ("a", "b", 1_000_000_000, 1_000_000_000), ("b", "t", 0, INF),
              ("a", "t", 0, 5))
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", solver_options=solver)
    assert model.solve()
    assert sorted(model.get_solution()["weights"]) == [1, 1_000_000_000]
    assert model.is_valid_solution(tolerance=1e-9)


# ------------------------------------------------------------------------------- heuristic decompositions as answers
def _residual_graph(unit):
    # The minimum-value flow (and the minimum-total one) is unique: f(a, b) = unit. The greedy decomposition takes
    # s-a-t and s2-b-t with weight B, which leaves `unit` on (s, a), (a, b), (b, t); a relative margin of 1e-9 dropped
    # it (it is at most 1e-9 * B), and the validity check accepted the decomposition, `unit` below two lower bounds.
    B = 1_000_000_000
    return graph(("s", "a", B + unit, B + unit), ("a", "t", B, B + unit), ("a", "b", 0, unit),
                 ("s2", "b", B, B + unit), ("b", "t", B + unit, B + unit))


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("weight_type,unit", [(int, 1), (float, 0.25), (float, 1.0)])
def test_heuristic_decomposition_explains_the_intervals_exactly(solver, weight_type, unit):
    g = _residual_graph(unit)
    tolerance = 1e-9 if weight_type == int else 1e-3
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", weight_type=weight_type, solver_options=solver)
    assert model.solve()
    assert model.is_valid_solution(tolerance=tolerance)
    assert model.get_objective_value() == 2
    for k in (2, 3):
        model = fp.kInexactFlowDecomp(g, "lb", "ub", k=k, weight_type=weight_type, solver_options=solver)
        assert model.solve()
        assert model.is_valid_solution(tolerance=tolerance)


def test_greedy_decomposition_is_exact():
    from flowpaths.utils import inexactflow

    g = _residual_graph(1)
    instance = inexactflow.prepare_instance(g, "lb", "ub", [], int, [], {}, {})
    assert instance.decompositions
    for _, paths, weights in instance.decompositions:
        assert inexactflow.is_valid_decomposition(instance, paths, weights)
        assert sorted(weights) == [1, 1_000_000_000, 1_000_000_000]
    # one unit below a lower bound of 1e9 is not a solution
    assert not inexactflow.is_valid_decomposition(instance, [["s", "a", "t"], ["s2", "b", "t"]],
                                                  [1_000_000_000, 1_000_000_000])

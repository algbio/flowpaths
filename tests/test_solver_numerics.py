"""Numerical problems of the solvers: tiny coefficients (HiGHS), and optimal solutions that contradict the bound (Gurobi)."""
import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils.solverwrapper import SolverWrapper


def _graph(edges):
    G = nx.DiGraph()
    G.add_weighted_edges_from(edges, weight="flow")
    return G


# With interval bounds such as 1.000000052 instead of 1, Gurobi 13.0.3 returned 8 (with the bound 4) for this graph
LEAST_SQUARES = [("0", "1", 52), ("1", "2", 52), ("2", "3", 52), ("3", "4", 52), ("4", "5", 52), ("5", "6", 52), ("6", "7", 50),
                 ("6", "c", 2), ("c", "6", 1)]


def _least_squares():
    return fp.kLeastSquaresCycles(_graph(LEAST_SQUARES), "flow", k=3, weight_type=int, solver_options={"external_solver": "gurobi", "threads": 1})


def test_integer_flow_intervals_are_exact():
    pytest.importorskip("gurobipy")
    model = _least_squares()
    assert len(model.flow_intervals) > 0
    for edge in model.flow_intervals:
        if model.G.edges[edge].get("flow") is not None:
            assert all(float(x).is_integer() for x in model._flow_interval_residual_range(edge, (-100.0, 100.0)))
    model.solve()
    assert model.is_valid_solution() and model.get_objective_value() == 5
    assert model.solver.gurobi_inconsistent_optimum is None


def test_inconsistent_optimum_of_gurobi_is_solved_again(monkeypatch):
    pytest.importorskip("gurobipy")
    model = _least_squares()
    checks = iter([True, False])
    monkeypatch.setattr(SolverWrapper, "_gurobi_optimum_is_inconsistent", lambda self: next(checks))
    model.solve()
    assert model.solver.gurobi_inconsistent_optimum == "solved again"
    assert model.is_valid_solution() and model.get_objective_value() == 5
    assert model.solver.solver.Params.Presolve == -1 and model.solver.solver.Params.TimeLimit > 1e9


def test_inconsistent_optimum_criterion():
    pytest.importorskip("gurobipy")

    class Model:
        Status, IsMIP, NumObj, ObjVal, ObjBound = 2, 1, 1, 8.0, 4.0

        class Params:
            MIPGap, MIPGapAbs = 1e-6, 1e-10
    solver = SolverWrapper(external_solver="gurobi")
    solver.solver = Model()
    assert solver._gurobi_optimum_is_inconsistent()
    for name, value in (("Status", 9), ("IsMIP", 0), ("ObjBound", 8.0), ("ObjBound", 8 - 1e-6)):
        solver.solver = Model()
        setattr(solver.solver, name, value)
        assert not solver._gurobi_optimum_is_inconsistent()
    solver.solver = Model()
    solver.solver.Params.MIPGap = 0.5  # as the user wanted
    assert not solver._gurobi_optimum_is_inconsistent()


def test_tiny_product_bounds_with_highs():
    # HiGHS ignores coefficients below 1e-9, and highspy raised an error for the row
    G = _graph([("0", "4", 3), ("0", "1", 5), ("1", "3", 5), ("3", "4", 5), ("3", "c", 0), ("c", "3", 0)])
    model = fp.kLeastAbsErrorsCycles(G, "flow", k=4, weight_type=float, solver_options={"external_solver": "highs", "threads": 1})
    model.solve()
    assert model.is_solved() and model.is_valid_solution() and model.get_objective_value() == pytest.approx(0, abs=1e-6)

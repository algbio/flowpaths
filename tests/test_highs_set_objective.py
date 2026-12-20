"""Setting the objective with HiGHS must not solve the model, and must replace the previous objective.

flowpaths builds a model completely and solves it only when the user calls solve(). highspy's
Highs.minimize / Highs.maximize solve at once, so SolverWrapper uses HighsCustom.set_objective_without_solving,
which delegates to highspy's public Highs.setObjective. These tests pin the behaviour flowpaths relies on, so that a
change in a future highspy version shows up here instead of silently in the models.
"""

import highspy
import pytest

import flowpaths as fp
from flowpaths.utils.solverwrapper import HighsCustom


def _wrapper():
    solver = fp.utils.solverwrapper.SolverWrapper(external_solver="highs", threads=1)
    x = solver.add_variables([0, 1], name_prefix="x", lb=0, ub=4, var_type="continuous")
    solver.add_constraint(x[0] + x[1] >= 1, name="cover")
    return solver, x


def test_set_objective_does_not_solve():
    solver, x = _wrapper()
    solver.set_objective(2 * x[0] + 3 * x[1], sense="minimize")
    assert solver.solver.getModelStatus() == highspy.HighsModelStatus.kNotset
    solver.optimize()
    assert solver.solver.getModelStatus() == highspy.HighsModelStatus.kOptimal
    assert solver.get_objective_value() == pytest.approx(2.0)


def test_objective_is_replaced_not_added():
    solver, x = _wrapper()
    solver.set_objective(10 * x[0] + 10 * x[1], sense="minimize")
    solver.set_objective(3 * x[1], sense="minimize")  # x[0] must now cost 0
    obj, sense = solver.solver.getObjective()
    assert dict(zip(obj.idxs, obj.vals)) == {x[1].index: 3.0}
    assert sense == highspy.ObjSense.kMinimize
    solver.optimize()
    assert solver.get_objective_value() == pytest.approx(0.0)


def test_duplicates_offset_and_sense():
    solver, x = _wrapper()
    solver.set_objective(x[0] + 2 * x[1] + x[0] + 5, sense="maximize")
    obj, sense = solver.solver.getObjective()
    assert dict(zip(obj.idxs, obj.vals)) == {x[0].index: 2.0, x[1].index: 2.0}
    assert obj.constant == pytest.approx(5.0)
    assert sense == highspy.ObjSense.kMaximize
    solver.optimize()
    assert solver.get_objective_value() == pytest.approx(2 * 4 + 2 * 4 + 5)


def test_single_variable_and_constant_objectives():
    h = HighsCustom()
    h.silent()
    v = h.addVariable(lb=0, ub=3)
    h.set_objective_without_solving(v, sense="max")
    assert h.getModelStatus() == highspy.HighsModelStatus.kNotset
    h.run()
    assert h.getObjectiveValue() == pytest.approx(3.0)
    h.set_objective_without_solving(highspy.highs_linear_expression(7.0), sense="min")
    obj, _ = h.getObjective()
    assert list(obj.idxs) == [] and obj.constant == pytest.approx(7.0)


def test_invalid_sense_changes_nothing():
    solver, x = _wrapper()
    solver.set_objective(2 * x[0], sense="minimize")
    with pytest.raises(ValueError):
        solver.solver.set_objective_without_solving(5 * x[1], sense="upwards")
    obj, sense = solver.solver.getObjective()
    assert dict(zip(obj.idxs, obj.vals)) == {x[0].index: 2.0}
    assert sense == highspy.ObjSense.kMinimize


def test_inequality_objective_is_rejected():
    h = HighsCustom()
    v = h.addVariable(lb=0, ub=1)
    with pytest.raises(Exception):
        h.set_objective_without_solving(v <= 1)


def test_models_do_not_solve_before_solve():
    import networkx as nx

    G = nx.DiGraph()
    G.add_edge("s", "a", flow=2)
    G.add_edge("a", "t", flow=3)  # not a flow, so a real ILP is built
    G.add_edge("s", "b", flow=5)
    G.add_edge("b", "t", flow=4)
    model = fp.kLeastAbsErrors(
        G, flow_attr="flow", k=2,
        optimization_options={"optimize_with_smallk_loss_dp": False, "optimize_with_exact_flow_certificate": False},
        solver_options={"external_solver": "highs", "threads": 1},
    )
    assert model.solver.solver.getModelStatus() == highspy.HighsModelStatus.kNotset
    model.solve()
    assert model.is_solved()

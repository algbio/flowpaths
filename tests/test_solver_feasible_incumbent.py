"""HiGHS primal validity, rather than placeholder vector/objective existence."""
import math
import random
from types import SimpleNamespace

import highspy
import pytest
from flowpaths.utils.solverwrapper import SolverWrapper


def bounded_model(seconds, integer=True):
    # A deterministic nonempty dense independent set. A singleton is a known
    # feasible start; the zero placeholder violates a mandatory row.
    m = SolverWrapper(external_solver='highs',threads=1,time_limit=seconds,tolerance=1e-6)
    x = m.add_variables(list(range(100)),name_prefix='v',lb=0,ub=1,
                        var_type='integer' if integer else 'continuous')
    rnd = random.Random(20261122)
    edges = [(u,v) for u in range(100) for v in range(u+1,100) if rnd.random()<.5]
    for u,v in edges:
        m.add_constraint(x[u]+x[v] <= 1)
    m.add_constraint(m.quicksum(x.values()) >= 1)
    m.set_objective(-m.quicksum(x.values()))
    m.solver.setOptionValue('presolve','off')
    return m, edges


def test_bounded_lp_timeout_without_feasible_primal_rejects_finite_zero_placeholders():
    m, _ = bounded_model(0,integer=False)
    m.optimize()
    assert m.get_model_status() == 'kTimeLimit'
    assert math.isfinite(m.get_objective_value())
    assert len(m.solver.allVariableValues()) == 100
    assert m.solver.getInfo().primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible
    assert not m.has_feasible_solution()


def test_bounded_mip_timeout_without_primal_remains_unavailable():
    m, _ = bounded_model(0)
    m.optimize()
    assert m.get_model_status() == 'kTimeLimit'
    assert not m.solver.getSolution().value_valid
    assert m.solver.getInfo().primal_solution_status == highspy.SolutionStatus.kSolutionStatusNone
    assert not m.has_feasible_solution()


def test_bounded_timeout_keeps_genuine_integer_incumbent():
    m, edges = bounded_model(.02)
    m.solver.setSolution(100,list(range(100)),[1.]+[0.]*99)
    m.optimize()
    assert m.get_model_status() in ('kTimeLimit','kOptimal')
    assert m.has_feasible_solution()
    solution = m.solver.getSolution()
    assert solution.value_valid
    assert m.solver.getInfo().primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible
    values = solution.col_value
    assert all(abs(v-round(v))<=1e-6 for v in values)
    assert all(values[u]+values[v]<=1+1e-6 for u,v in edges)
    assert sum(values) >= 1-1e-6
    assert m.get_objective_value() == pytest.approx(-sum(values),abs=1e-6)


@pytest.mark.parametrize('integer', [False,True])
def test_ordinary_solves_and_custom_timeout_preserve_primal(integer):
    m = SolverWrapper(external_solver='highs',threads=1,time_limit=5,tolerance=1e-6)
    x = m.add_variables([0],name_prefix='x',lb=.5,ub=2,var_type='integer' if integer else 'continuous')
    m.set_objective(m.quicksum([x[0]]))
    m.optimize()
    assert m.get_model_status() == 'kOptimal' and m.has_feasible_solution()
    assert m.get_objective_value() == pytest.approx(1 if integer else .5)
    # The library's custom timeout can override the native status after a
    # primal was installed; LP feasibility must not require integer values.
    m.did_timeout = True
    assert m.get_model_status() == 'kTimeLimit' and m.has_feasible_solution()


@pytest.mark.parametrize('valid,value_valid,primal',[(False,True,2),(True,False,2),(True,True,0),(True,True,1)])
def test_missing_or_infeasible_primal_metadata_is_conservative(valid,value_valid,primal):
    m = SolverWrapper(external_solver='highs',threads=1,time_limit=5)
    m.solver = SimpleNamespace(getInfo=lambda:SimpleNamespace(valid=valid,primal_solution_status=primal),
        getSolution=lambda:SimpleNamespace(value_valid=value_valid,col_value=[0.]),
        getObjectiveValue=lambda:0.,getNumCol=lambda:1,allVariableValues=lambda:[0.])
    m.get_model_status = lambda:'kTimeLimit'
    assert not m.has_feasible_solution()


def test_feasible_fractional_lp_needs_neither_dual_nor_mip_information():
    m=SolverWrapper(external_solver='highs',threads=1,time_limit=5)
    m.solver=SimpleNamespace(
        getInfo=lambda:SimpleNamespace(valid=True,primal_solution_status=2),
        getSolution=lambda:SimpleNamespace(value_valid=True,col_value=[.5]),
        getObjectiveValue=lambda:.5,getNumCol=lambda:1)
    m.get_model_status=lambda:'kTimeLimit'
    assert m.has_feasible_solution()

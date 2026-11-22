"""Normal AUTO entry points, explicit overrides and unsupported-control invariance."""
import os
import networkx as nx
import pytest
import flowpaths as fp
from flowpaths.utils import automode

KEY='optimize_with_smallk_loss_dp'
SOLVERS=os.environ.get('AUDIT_SOLVERS','highs').split(',')


def construct(solver,squared=False,off=False,**kw):
    g=nx.DiGraph();g.add_weighted_edges_from([('s','a',2),('a','t',7),('s','b',3),('b','t',4)],weight='flow')
    if kw.pop('fractional_flow',False):g.edges['s','a']['flow']=2.25
    patterns=kw.pop('subpath_constraints',[[('s','a')]])
    if kw.pop('infeasible',False):patterns=[[('s','a')],[('s','b')]]
    opts={'mode':'auto',**({KEY:False} if off else {}),**kw.pop('optimization_options',{})}
    cls=fp.kLeastSquares if squared else fp.kLeastAbsErrors
    return cls(g,'flow',kw.pop('k',1),weight_type=kw.pop('weight_type',int),subpath_constraints=patterns,
               optimization_options=opts,solver_options={'external_solver':solver,'threads':1,'time_limit':60,'tolerance':1e-6},**kw)


@pytest.mark.parametrize('solver',SOLVERS)
@pytest.mark.parametrize('squared',[False,True])
@pytest.mark.parametrize('infeasible',[False,True])
def test_actual_auto_default_floor_matches_native(solver,squared,infeasible):
    native=construct(solver,squared,True,infeasible=infeasible)
    auto=construct(solver,squared,infeasible=infeasible)
    assert auto.solve()==native.solve()
    assert auto.solver.get_model_status()==native.solver.get_model_status()
    expected=not squared or solver=='gurobi'
    assert (KEY in auto.solve_statistics['optimizations_applied'])==expected
    assert KEY not in native.solve_statistics['optimizations_applied']
    if auto.is_solved():assert auto.get_objective_value()==native.get_objective_value() and auto.is_valid_solution()
    if expected:
        assert auto.solve_statistics['smallk_loss_dp']['status']==('infeasible' if infeasible else 'optimal')
        assert any(r['rule']=='onepath_mandatory_loss_dp' and r['fired'] for r in auto.solve_statistics['auto_mode']['rules'])


@pytest.mark.parametrize('solver',SOLVERS)
@pytest.mark.parametrize('kw',[
    {'fractional_flow':True},{'error_scaling':{('s','a'):.5}},{'weight_type':float},{'k':2},
    {'subpath_constraints_coverage':.5},{'subpath_constraints_used':.5},
    {'subpath_constraints_coverage_length':1,'length_attr':'length'},
    {'subpath_constraints_used_length':1,'length_attr':'length'},
    {'subpath_constraints_min_weight':2},{'subpath_constraints_min_weight':0},
    {'additional_starts':['a']},{'trusted_edges_for_safety':[('s','b')]},
])
def test_unsupported_auto_stays_native(solver,kw):
    native=construct(solver,off=True,**kw);auto=construct(solver,**kw)
    assert KEY not in auto.solve_statistics['optimizations_applied']
    assert auto.solve()==native.solve() and auto.solver.get_model_status()==native.solver.get_model_status()
    if auto.is_solved():assert auto.get_objective_value()==pytest.approx(native.get_objective_value())


def test_gurobi_pwl_is_not_promoted():
    auto=construct('gurobi',squared=True,exact=False)
    native=construct('gurobi',squared=True,off=True,exact=False)
    assert KEY not in auto.solve_statistics['optimizations_applied']
    assert auto.solve() and native.solve()
    assert auto.solve_statistics['pwl_objective_value']==pytest.approx(native.solve_statistics['pwl_objective_value'])


@pytest.mark.parametrize('model,solver,k',[('klae','highs',1),('klae','highs',2),('klae','gurobi',3),('kls','gurobi',1),('kls','highs',1)])
def test_constrained_rule_does_not_overwrite_unconstrained_c2(model,solver,k):
    g=nx.DiGraph();g.add_edge('s','a',flow=2);g.add_edge('a','t',flow=7)
    f=automode.compute_features(g,model=model,flow_attr='flow',weight_type=int,k=k,solver=solver)
    before=automode._decide_smallk_loss_dp(f)[0]
    constrained=automode._decide_onepath_mandatory_loss_dp(f)[0]
    assert not constrained
    resolved,_=automode.resolve_options(model,f,{'mode':'auto'})
    assert resolved[KEY]==before[KEY]

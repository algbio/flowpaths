"""Actual AUTO, input-only zero possibility, and unchanged earlier rules."""
import os
import networkx as nx
import pytest
import flowpaths as fp
from flowpaths.utils import automode

KEY='optimize_with_smallk_loss_dp'
SOLVERS=os.environ.get('AUDIT_SOLVERS','highs').split(',')


def graph(values=(2,7,3,4)):
    g=nx.DiGraph()
    g.add_weighted_edges_from(zip(['s','a','s','b'],['a','t','b','t'],values),weight='flow')
    return g


def fit(g,solver,off=False,**kw):
    opts={'mode':'auto',**({KEY:False} if off else {}),**kw.pop('optimization_options',{})}
    patterns=kw.pop('subpath_constraints',[[('s','a')],[('s','b')]])
    return fp.kLeastAbsErrors(g,'flow',kw.pop('k',2),weight_type=kw.pop('weight_type',int),
        subpath_constraints=patterns,optimization_options=opts,
        solver_options={'external_solver':solver,'threads':1,'time_limit':60,'tolerance':1e-6},**kw)


@pytest.mark.parametrize('solver',SOLVERS)
@pytest.mark.parametrize('values,enabled',[( (2,7,3,4),True),((2,2,7,7),False),
    ((2,3,7,7),True),((2,3,5,5),False),((2,3,4,4),True),((0,0,0,0),False)])
def test_actual_default_floor_and_zero_value_guard(solver,values,enabled):
    g=graph(values);a=fit(g,solver);b=fit(g,solver,True)
    assert a.solve()==b.solve() and a.solver.get_model_status()==b.solver.get_model_status()
    if a.is_solved():assert a.is_valid_solution() and a.get_objective_value()==b.get_objective_value()
    assert (a.solve_statistics.get('smallk_loss_dp',{}).get('status')=='optimal')==enabled


@pytest.mark.parametrize('solver',SOLVERS)
@pytest.mark.parametrize('kw',[
    {'weight_type':float},{'subpath_constraints_min_weight':2},
    {'subpath_constraints_coverage':.5},{'subpath_constraints_used':.5},
    {'error_scaling':{('s','a'):.5}},{'elements_to_ignore':[('s','a')]},
    {'subpath_constraints':[[('s','a'),('b','t')]]},
    {'optimization_options':{KEY:False}},
])
def test_unsupported_controls_preserve_native(solver,kw):
    a=fit(graph(),solver,**kw);b=fit(graph(),solver,True,**kw)
    assert a.solve()==b.solve() and a.solver.get_model_status()==b.solver.get_model_status()
    assert a.solve_statistics.get('smallk_loss_dp',{}).get('status') not in ('optimal','infeasible')
    if a.is_solved():assert a.is_valid_solution() and a.get_objective_value()==pytest.approx(b.get_objective_value())


@pytest.mark.parametrize('solver',SOLVERS)
def test_conserved_positive_and_structural_negative_are_not_skipped(solver):
    g=nx.DiGraph()
    for i,w in enumerate([2,3,4]):g.add_edge('s',str(i),flow=w);g.add_edge(str(i),'t',flow=w)
    a=fit(g,solver,subpath_constraints=[[('s','0')]])
    assert a.solve() and a.get_objective_value()>0 and a.is_valid_solution()
    assert a.solve_statistics['smallk_loss_dp']['status']=='optimal'
    b=fit(g,solver,subpath_constraints=[[('s',str(i))] for i in range(3)])
    assert not b.solve() and not b.has_incumbent_solution()
    assert b.solve_statistics['smallk_loss_dp']['status']=='infeasible'


def test_constrained_k1_and_unconstrained_decisions_unchanged():
    for k,patterns in [(1,[[('s','a')]]),(1,[]),(2,[]),(3,[[('s','a')]])]:
        f=automode.compute_features(graph(),model='klae',flow_attr='flow',weight_type=int,k=k,
            constraints=patterns,smallk_loss_counted_constraints=bool(patterns),solver='highs')
        assert not automode._decide_twopath_mandatory_loss_dp(f)[0]
        expected=automode._decide_smallk_loss_dp(f)[0]
        expected.update(automode._decide_onepath_mandatory_loss_dp(f)[0])
        resolved,_=automode.resolve_options('klae',f,{'mode':'auto'})
        assert resolved[KEY]==expected[KEY]


def test_ignored_and_helper_edges_do_not_enter_the_zero_value_test():
    g=graph();f=automode.compute_features(g,model='klae',flow_attr='flow',weight_type=int,k=2,
        constraints=[[('s','a')]],smallk_loss_counted_constraints=True,edges_to_ignore=[('s','a')])
    assert f['two_path_loss_zero_possible'] is None and not f['two_path_loss_bounded_domain']


@pytest.mark.parametrize('solver',SOLVERS)
def test_explicit_optin_and_exhausted_resource_budget(solver):
    a=fit(graph((2,2,7,7)),solver,optimization_options={KEY:True})
    assert a.solve() and a.solve_statistics['smallk_loss_dp']['status']=='optimal'
    b=fit(graph(),solver,optimization_options={'smallk_loss_dp_time_limit':0})
    assert b.solve() and b.is_valid_solution()
    assert b.solve_statistics['smallk_loss_dp']['status']=='skipped'


@pytest.mark.parametrize('solver',SOLVERS)
@pytest.mark.parametrize('integer',[True,False])
@pytest.mark.parametrize('regime',['two_dp','one_dp','zero_certificate'])
def test_default_solver_dictionary_and_omitted_weight_type(monkeypatch,solver,integer,regime):
    from flowpaths.utils.solverwrapper import SolverWrapper
    monkeypatch.setattr(SolverWrapper,'threads',1)
    monkeypatch.setattr(SolverWrapper,'external_solver',solver)
    kw={'weight_type':int} if integer else {}
    g=graph((2,2,7,7)) if regime=='zero_certificate' else graph()
    a=fp.kLeastAbsErrors(g,'flow',1 if regime=='one_dp' else 2,subpath_constraints=[[('s','a')]],
        optimization_options={'mode':'auto'},**kw)
    assert a.solve() and a.is_valid_solution()
    assert a.solver.external_solver==solver
    assert a.solve_statistics['auto_mode']['features']['solver']==solver
    assert (a.solve_statistics.get('smallk_loss_dp',{}).get('status')=='optimal')==(integer and regime!='zero_certificate')
    if regime=='zero_certificate':assert a.get_objective_value()==0


@pytest.mark.parametrize('solver',SOLVERS)
def test_late_false_infeasibility_must_fall_back(monkeypatch,solver):
    import time
    from flowpaths.utils import twopathconstraints
    def late(*args,**kwargs):
        time.sleep(.003)
        return None,{}
    monkeypatch.setattr(twopathconstraints,'solve',late)
    a=fit(graph(),solver,optimization_options={'smallk_loss_dp_time_limit':.001})
    assert a.solve() and a.is_valid_solution()
    assert a.solve_statistics['smallk_loss_dp']['status']=='fallback'
    assert not getattr(a,'_smallk_loss_infeasible',False)


@pytest.mark.parametrize('default_backend',SOLVERS)
@pytest.mark.parametrize('explicit_backend',[None,'highs','gurobi'])
@pytest.mark.parametrize('exact',[None,True,False])
def test_default_and_explicit_backends_select_the_requested_square_objective(monkeypatch,default_backend,explicit_backend,exact):
    from flowpaths.utils.solverwrapper import SolverWrapper
    monkeypatch.setattr(SolverWrapper,'threads',1)
    monkeypatch.setattr(SolverWrapper,'external_solver',default_backend)
    backend=explicit_backend or default_backend
    options={} if explicit_backend is None else {'external_solver':explicit_backend}
    args=dict(weight_type=int,subpath_constraints=[[('s','a')]],exact=exact,
        solver_options=options,optimization_options={'mode':'auto'})
    if exact is True and backend=='highs':
        with pytest.raises(ValueError,match='requires'):fp.kLeastSquares(graph(),'flow',1,**args)
        return
    a=fp.kLeastSquares(graph(),'flow',1,**args)
    expected_exact=backend=='gurobi' if exact is None else exact
    assert a.exact==expected_exact
    assert a.solve_statistics['auto_mode']['features']['solver']==backend
    assert a.solve() and a.is_valid_solution() and a.solver.external_solver==backend
    if expected_exact:
        assert a.get_objective_value()==38
        assert a.solve_statistics['smallk_loss_dp']['status']=='optimal'
    else:
        assert KEY not in a.solve_statistics['optimizations_applied']
        assert 'pwl_objective_value' in a.solve_statistics

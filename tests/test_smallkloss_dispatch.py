"""Public API preservation, independent path/weight oracles and native fallback."""
import itertools
import json
import math
import os

import networkx as nx
import numpy as np
import pytest
import flowpaths as fp
from flowpaths.utils import smallklossdispatch
from test_nov22_smallkloss import graph, all_paths, replay

SOLVERS = os.environ.get('AUDIT_SOLVERS', 'highs').split(',')
KEY = 'optimize_with_smallk_loss_dp'


def model(g, solver='highs', squared=False, enabled=True, **kw):
    cls = fp.kLeastSquares if squared else fp.kLeastAbsErrors
    opts = {'mode': 'auto', KEY: enabled, **kw.pop('optimization_options', {})}
    solver_options = {'external_solver': solver, 'threads': 1, 'tolerance': 1e-6,
                      'time_limit': kw.pop('time_limit', 60), **kw.pop('solver_options', {})}
    return cls(g, 'flow', kw.pop('k', 1), weight_type=kw.pop('weight_type', int),
               optimization_options=opts, solver_options=solver_options, **kw)


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('seed', range(12))
@pytest.mark.parametrize('k', [1, 2])
def test_public_l1_against_exhaustive_and_native(solver, seed, k):
    g = graph(seed, fractional=True)
    paths = all_paths(g)
    cap = math.ceil(max(d['flow'] for _, _, d in g.edges(data=True)))
    ignored = [list(g.edges)[-1]] if seed % 3 == 0 else []
    scaling = {list(g.edges)[0]: .5} if seed % 4 == 0 else {}
    expected = min(replay(g, ps, ws, ignored=ignored, scaling=scaling)
                   for ps in itertools.combinations_with_replacement(paths, k)
                   for ws in itertools.product(range(cap + 1), repeat=k))
    for enabled in (False, True):
        m = model(g, solver, enabled=enabled, k=k, elements_to_ignore=ignored, error_scaling=scaling)
        assert m.solve() and m.is_valid_solution()
        assert m.get_objective_value() == pytest.approx(expected, abs=1e-6)
        assert m.solver.get_model_status() == 'kOptimal'
        assert (m.solve_statistics.get('smallk_loss_dp', {}).get('status') == 'optimal') == enabled
        assert m.get_solution() == m.get_solution()


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('node_origin', [False, True])
@pytest.mark.parametrize('weight_type', [int, float])
def test_public_origin_and_real_weights(solver, node_origin, weight_type):
    g = nx.DiGraph()
    if node_origin:
        g.add_edge('a', 'b'); g.add_edge('b', 'c')
        nx.set_node_attributes(g, {'a': 2.25, 'b': 5.5, 'c': 3.25}, 'flow')
    else:
        g.add_edge('a', 'b', flow=2.25); g.add_edge('b', 'c', flow=5.5)
        g.add_edge('d', 'e', flow=3.25); g.add_node('isolated')
    for squared in (False, True):
        for k in ((1,) if squared else (1, 2)):
            opts = dict(flow_attr_origin='node' if node_origin else 'edge', weight_type=weight_type, k=k)
            native = model(g, solver, squared, False, **opts)
            dp = model(g, solver, squared, True, **opts)
            assert native.solve() and dp.solve()
            assert native.is_valid_solution() and dp.is_valid_solution()
            json.dumps(dp.solver.get_objective_value())
            assert dp.get_objective_value() == pytest.approx(native.get_objective_value(), abs=1e-5)
            if squared and solver == 'highs':
                assert dp.solve_statistics['smallk_loss_dp']['reason'] == 'piecewise-linear objective'
                assert dp.solve_statistics['pwl_objective_value'] == pytest.approx(native.solve_statistics['pwl_objective_value'])
            else:
                assert dp.solve_statistics['smallk_loss_dp']['status'] == 'optimal'


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('extra,reason', [
    ({'k': 3}, 'path count'),
    ({'subpath_constraints': [[('a', 'b')]], 'k': 2, 'weight_type': float}, 'two constrained paths need integer weights'),
    ({'cover_every_edge': True}, 'coverage constraints'),
    ({'solution_weights_superset': [2, 3]}, 'given weights'),
    ({'additional_starts': ['b']}, 'additional edges or boundaries'),
    ({'additional_ends': ['b']}, 'additional edges or boundaries'),
    ({'additional_edges': [('a', 'c')]}, 'additional edges or boundaries'),
    ({'annotated_paths': []}, 'annotated model'),
    ({'objective_upper_bound': 10}, 'objective upper bound'),
    ({'trusted_edges_for_safety': [('a', 'b')]}, 'trusted edges'),
    ({'optimization_options': {'objective_cutoff': 10}}, 'objective termination threshold'),
])
def test_ineligible_is_native(solver, extra, reason):
    g = nx.DiGraph(); g.add_edge('a', 'b', flow=2); g.add_edge('b', 'c', flow=5)
    dp = model(g, solver, **extra)
    native = model(g, solver, enabled=False, **extra)
    assert dp.solve_statistics['smallk_loss_dp']['status'] == 'ineligible'
    assert dp.solve_statistics['smallk_loss_dp']['reason'] == reason
    assert dp.solve() == native.solve()
    if dp.solver.get_model_status() == 'kOptimal':
        assert dp.get_objective_value() == pytest.approx(native.get_objective_value(), abs=1e-6)


def test_explicit_optout_and_preprocessing_failures(monkeypatch):
    g = graph(8)
    def fail(*args, **kw):
        raise AssertionError('must not enter DP')
    with monkeypatch.context() as patch:
        patch.setattr(smallklossdispatch.smallkloss, 'solve_l1', fail)
        assert model(g, enabled=False).solve()
        zero = model(g, optimization_options={'smallk_loss_dp_time_limit': 0})
        assert zero.solve_statistics['smallk_loss_dp']['status'] == 'skipped'
    expected = model(g, enabled=False); assert expected.solve()
    for error in (TimeoutError('expired'), ValueError('resource limit')):
        def abort(*args, **kwargs):
            raise error
        with monkeypatch.context() as patch:
            patch.setattr(smallklossdispatch.smallkloss, 'solve_l1', abort)
            fallback = model(g)
            assert fallback.solve_statistics['smallk_loss_dp']['status'] == 'fallback'
            assert fallback.solve()
            assert fallback.get_objective_value() == expected.get_objective_value()


def test_late_result_rejected_and_budget_shared(monkeypatch):
    g = graph(8)
    solve = smallklossdispatch.smallkloss.solve_l1
    remaining = []
    def late(*args, **kw):
        remaining.append(kw['deadline'])
        answer = solve(*args, **kw)
        monkeypatch.setattr(smallklossdispatch.timebudget, 'remaining', lambda model: -1)
        return answer
    monkeypatch.setattr(smallklossdispatch.smallkloss, 'solve_l1', late)
    m = model(g)
    assert remaining and m.solve_statistics['smallk_loss_dp']['status'] == 'fallback'
    assert not m.solve()
    assert m.solve_statistics['time_budget_exhausted_before_solve']
    assert KEY not in m.solve_statistics['optimizations_applied']


@pytest.mark.parametrize('cap', [-1, float('inf'), float('nan'), True, '5'])
def test_bad_budget(cap):
    with pytest.raises(ValueError, match='smallk_loss_dp_time_limit'):
        model(graph(1), optimization_options={'smallk_loss_dp_time_limit': cap})


def test_public_squared_large_offset_counterexample():
    g=nx.DiGraph()
    for i,value in enumerate([10**9,10**9,10**9+2]):
        g.add_edge(str(i),str(i+1),flow=value)
    m=model(g,'gurobi',squared=True)
    assert m.solve() and m.is_valid_solution()
    assert m.get_solution()['weights']==[10**9+1]
    assert m.get_objective_value()==3
    assert m.solve_statistics['smallk_loss_dp']['status']=='optimal'


@pytest.mark.parametrize('solver', SOLVERS)
def test_fixed_annotations_preserve_negative_residual_constant(solver):
    g=nx.DiGraph()
    for edge,flow in [(('s','a'),2),(('a','t'),1),(('s','b'),3),(('b','t'),6)]:
        g.add_edge(*edge,flow=flow)
    for enabled in (False,True):
        m=model(g,solver,enabled=enabled,annotated_paths=[['s','a','t']],annotated_paths_weights=[4])
        assert m.solve() and m.is_valid_solution()
        # Direct original-graph residuals: fixed path contributes |2-4|+|1-4|=5;
        # the best free path on the other branch contributes |3-w|+|6-w|=3.
        assert m.get_objective_value()==8
        assert m.get_solution()['annotated']['weights']==[4]


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('squared', [False,True])
@pytest.mark.parametrize('threshold,value', [('objective_cutoff',1),('objective_target',100)])
def test_actual_solver_thresholds_preserved(solver,squared,threshold,value):
    g=nx.DiGraph();g.add_edge('s','a',flow=2);g.add_edge('a','t',flow=7)
    answers=[]
    for enabled in (False,True):
        m=model(g,solver,squared,enabled,solver_options={threshold:value})
        success=m.solve()
        assert KEY not in m.solve_statistics['optimizations_applied']
        answers.append((success,m.solver.get_model_status()))
    assert answers[0]==answers[1]
    if threshold=='objective_cutoff':
        assert not answers[0][0]


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('squared', [False,True])
@pytest.mark.parametrize('invalid', [
    {'tolerance':0}, {'optimization_sense':'invalid'}, {'external_solver':'invalid'},
    {'build_time_limit':0}, {'objective_cutoff':True}, {'objective_target':float('nan')},
])
def test_native_solver_validation_preserved(solver,squared,invalid):
    g=nx.DiGraph();g.add_edge('s','a',flow=2);g.add_edge('a','t',flow=7)
    errors=[]
    for enabled in (False,True):
        try:
            model(g,solver,squared,enabled,solver_options=invalid)
        except Exception as error:
            errors.append(type(error))
        else:
            pytest.fail('native validation should reject this option')
    assert errors[0] is errors[1]


@pytest.mark.parametrize('solver', SOLVERS)
def test_backend_options_not_hidden(solver):
    g=nx.DiGraph();g.add_edge('s','a',flow=2);g.add_edge('a','t',flow=7)
    key='highs_options' if solver=='highs' else 'gurobi_params'
    for enabled in (False,True):
        with pytest.raises((ValueError,TypeError)):
            model(g,solver,enabled=enabled,solver_options={key:[]})


@pytest.mark.parametrize('solver', SOLVERS)
def test_nondefault_sense_uses_native_model(solver):
    g=nx.DiGraph();g.add_edge('s','a',flow=2);g.add_edge('a','t',flow=7)
    m=model(g,solver,solver_options={'optimization_sense':'maximize'})
    assert m.solve_statistics['smallk_loss_dp']['reason']=='solver objective sense'
    assert KEY not in m.solve_statistics['optimizations_applied']


def test_unrepresentable_real_weight_uses_native_fallback(monkeypatch):
    # Exercise constructor dispatch directly before any native solver is built.
    # The exact optimum has weight 2^49+1/3; float conversion loses >1e-6 loss.
    g=nx.DiGraph()
    for i,value in enumerate([2**49,2**49,2**49+1]):
        g.add_edge(str(i),str(i+1),flow=value)
    def assert_fallback(self):
        assert self.solve_statistics['smallk_loss_dp']['status']=='fallback'
        assert self.solve_statistics['smallk_loss_dp']['reason']=='real weight not representable within tolerance'
        raise RuntimeError('native fallback reached')
    monkeypatch.setattr(fp.kLeastSquares,'create_solver_and_paths',assert_fallback)
    with pytest.raises(RuntimeError,match='native fallback reached'):
        model(g,'gurobi',squared=True,weight_type=float,
              optimization_options={'optimize_with_exact_flow_certificate':False,'optimize_with_component_split':False})


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('squared', [False,True])
@pytest.mark.parametrize('k', [1,2,3])
def test_frozen_auto_scope_and_override(solver,squared,k):
    g=nx.DiGraph();g.add_edge('s','a',flow=2);g.add_edge('a','t',flow=7)
    cls=fp.kLeastSquares if squared else fp.kLeastAbsErrors
    expected=(k<=2 if not squared else k==1 and solver=='gurobi')
    m=cls(g,'flow',k,weight_type=int,optimization_options={'mode':'auto'},
          solver_options={'external_solver':solver,'threads':1,'tolerance':1e-6,'time_limit':60})
    assert (m.solve_statistics.get('smallk_loss_dp',{}).get('status')=='optimal')==expected
    off=model(g,solver,squared,False,k=k)
    assert KEY not in off.solve_statistics['optimizations_applied']
    assert m.solve() and off.solve()
    assert m.get_objective_value()==pytest.approx(off.get_objective_value(),abs=1e-5)


@pytest.mark.parametrize('change', ['real_weights','fractional_flow','fractional_scaling'])
def test_auto_does_not_promote_unmeasured_rational_regime(change):
    g=nx.DiGraph();g.add_edge('s','a',flow=2);g.add_edge('a','t',flow=7)
    kw={}
    if change=='fractional_flow':g.edges['s','a']['flow']=2.25
    if change=='fractional_scaling':kw['error_scaling']={('s','a'):.5}
    m=fp.kLeastAbsErrors(g,'flow',1,weight_type=float if change=='real_weights' else int,
                        optimization_options={'mode':'auto'},solver_options={'threads':1,'time_limit':60},**kw)
    assert KEY not in m.solve_statistics['optimizations_applied']


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('squared', [False,True])
def test_nonintegral_k_keeps_native_constructor_error(solver,squared):
    g=nx.DiGraph();g.add_edge('s','a',flow=2);g.add_edge('a','t',flow=7)
    for enabled in (False,True):
        with pytest.raises(TypeError,match='integer'):
            model(g,solver,squared,enabled,k=1.0)


def test_subclass_with_same_name_is_not_the_original_model():
    custom=type('kLeastAbsErrors',(fp.kLeastAbsErrors,),{})
    g=nx.DiGraph();g.add_edge('s','a',flow=2);g.add_edge('a','t',flow=7)
    m=custom(g,'flow',1,weight_type=int,optimization_options={KEY:True},
             solver_options={'threads':1,'time_limit':60})
    assert m.solve_statistics['smallk_loss_dp']['reason']=='subclass'
    assert m.solve() and m.get_objective_value()==5


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('dtype',[np.float32,np.float64,np.int64])
@pytest.mark.parametrize('weight_type',[int,float])
@pytest.mark.parametrize('squared',[False,True])
def test_numpy_scalar_observations_preserve_native_objective(solver,dtype,weight_type,squared):
    g=nx.DiGraph();g.add_edge('s','a',flow=dtype(2));g.add_edge('a','t',flow=dtype(7))
    values=[]
    for enabled in (False,True):
        m=model(g,solver,squared,enabled,weight_type=weight_type)
        assert m.solve() and m.is_valid_solution()
        values.append(m.get_objective_value())
        if enabled and (not squared or solver=='gurobi'):
            assert m.solve_statistics['smallk_loss_dp']['status']=='optimal'
    assert values[0]==pytest.approx(values[1],abs=1e-6)



def test_loss_numeric_normalization_preserves_precision_and_caller_objects():
    from decimal import Decimal
    from fractions import Fraction
    from flowpaths.utils import lossnumbers
    large=2**100+1
    extended=np.longdouble(1)+np.finfo(np.longdouble).eps
    values=[large,Fraction(1,3),Fraction(1,4),Decimal('1.0000000000000000000001'),extended]
    for value in values:
        assert lossnumbers.native_scalar(value) is value
    assert lossnumbers.native_scalar(np.uint64(2**64-1))==2**64-1
    assert type(lossnumbers.native_scalar(np.uint64(2**64-1))) is int
    for dtype in (np.float16,np.float32,np.float64):
        value=dtype(.25)
        converted=lossnumbers.native_scalar(value)
        assert type(converted) is float and converted==value
    g=nx.DiGraph();original=np.float32(2.25);scale=np.float32(.5)
    g.add_edge('s','a',flow=original);g.add_edge('a','t',flow=np.int64(7))
    scaling={('s','a'):scale}
    m=model(g,enabled=True,error_scaling=scaling)
    assert m.solve() and m.is_valid_solution()
    assert g.edges['s','a']['flow'] is original and scaling[('s','a')] is scale
    assert type(g.edges['a','t']['flow']) is np.int64
    assert type(m.G_internal.edges['s','a']['flow']) is float
    assert type(m.G_internal.edges['a','t']['flow']) is int
    assert type(m.edge_error_scaling['s','a']) is float

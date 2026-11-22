"""Public API and unsupported-domain regression checks for the quotient."""
import os
import time

import networkx as nx
import pytest
import flowpaths as fp
from flowpaths.utils.solverwrapper import ModelBuildTimeLimitError

SOLVERS = os.environ.get('QUOTIENT_SOLVERS', 'highs').split(',')
OPTION = 'optimize_with_given_weight_quotient'


def make(solver, network=True, **kwargs):
    G = nx.DiGraph()
    G.add_edge('s', 't', flow=.5)
    opts = {'mode': 'auto', OPTION: True,
            'given_weight_quotient_single_class_lp': network}
    solver_opts = {'external_solver': solver, 'threads': 1,
                   'tolerance': 1e-6, 'time_limit': 5}
    solver_opts.update(kwargs.pop('solver_options', {}))
    opts.update(kwargs.pop('optimization_options', {}))
    return fp.kLeastAbsErrors(G, flow_attr='flow', k=2, weight_type=float,
        solution_weights_superset=[1, 1], optimization_options=opts,
        solver_options=solver_opts, **kwargs)


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('network', [False, True])
@pytest.mark.parametrize('source', ['solver_options', 'optimization_options'])
def test_objective_cutoff_on_both_backends(solver, network, source):
    for cutoff, feasible in [(.25, False), (.5, True), (1, True)]:
        m = make(solver, network, **{source:{'objective_cutoff':cutoff}})
        assert m.solve() == feasible
        if feasible:
            assert m.get_objective_value() == pytest.approx(.5, abs=1e-6)
        else:
            assert m.solver.get_model_status() == 'kInfeasible'
            assert not m.has_incumbent_solution()


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('source', ['solver_options', 'optimization_options'])
def test_target_repeat_and_slot_order(solver, source):
    m = make(solver, **{source:{'objective_target':1}})
    assert m.solve() and m.solve()
    assert m.get_objective_value() == pytest.approx(.5)
    assert m.get_solution(False)['weights'] == [1., 1.]
    assert m.is_valid_solution()
    assert m.solve_statistics['milp_solver_status_for_num_paths_2'] in ('kOptimal',2,'kObjectiveTarget')


@pytest.mark.parametrize('solver', SOLVERS)
def test_deadline_includes_time_since_construction(solver):
    m = make(solver)
    m._solve_deadline = time.perf_counter() - 1
    m.solve()
    assert m.solver.time_limit <= .001001
    assert m.solve_statistics['time_budget_exhausted_before_solve']


@pytest.mark.parametrize('solver', SOLVERS)
def test_build_timeout_is_unknown(solver):
    with pytest.raises(ModelBuildTimeLimitError):
        make(solver, solver_options={'build_time_limit': 1e-12})


@pytest.mark.parametrize('solver', SOLVERS)
def test_repeated_unknown_solve_clears_old_incumbent(solver):
    m = make(solver)
    engine = m._given_weight_quotient
    actual = engine.solver.optimize
    def timeout():
        actual()
        engine.solver.get_model_status = lambda raw=False: 'kTimeLimit'
    engine.solver.optimize = timeout
    assert not m.solve() and m.has_incumbent_solution()
    engine.solver.optimize = lambda: None
    engine.solver.has_feasible_solution = lambda: False
    assert not m.solve() and not m.has_incumbent_solution()
    with pytest.raises(ValueError):
        m.get_incumbent_solution()


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('kind', ['fd','lae'])
def test_labeled_timeout_retains_given_weights(solver, kind):
    G = nx.DiGraph()
    G.add_edge('s', 't', flow=2)
    cls = fp.kFlowDecomp if kind == 'fd' else fp.kLeastAbsErrors
    m = cls(G, flow_attr='flow', k=3, weight_type=float,
        solution_weights_superset=[1.,1.,1.],
        optimization_options={OPTION:False},
        solver_options={'external_solver':solver,'threads':1,'time_limit':5})
    actual = m.solver.optimize
    def timeout():
        actual()
        m.solver.get_model_status = lambda raw=False:'kTimeLimit'
    m.solver.optimize = timeout
    assert not m.solve() and m.has_incumbent_solution()
    full = m.get_incumbent_solution(False)
    assert full['weights'] == [1.,1.,1.]
    sol = m.get_incumbent_solution()
    assert len(sol['paths']) == len(sol['weights']) == 2
    assert sum(sol['weights']) == 2


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('network', [False, True])
def test_additional_terminals_and_error_scaling(solver, network):
    G = nx.DiGraph()
    G.add_edge('s', 'v', flow=0)
    G.add_edge('v', 't', flow=1)
    values = []
    for enabled in [False, True]:
        m = fp.kLeastAbsErrors(G, flow_attr='flow', k=1, weight_type=float,
            solution_weights_superset=[.7, .7], additional_starts=['v'],
            additional_ends=['v'], error_scaling={('v', 't'): .3},
            optimization_options={'mode': 'auto', OPTION: enabled,
                'given_weight_quotient_single_class_lp': network},
            solver_options={'external_solver': solver, 'threads': 1, 'time_limit': 5, 'tolerance': 1e-6})
        assert m.solve() and m.is_valid_solution()
        values.append(m.get_objective_value())
    assert values == pytest.approx([.09, .09], abs=1e-6)


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('domain', ['none', 'node', 'partial', 'gapped', 'zero'])
def test_unsupported_domains_preserve_labeled_api(solver, domain):
    G = nx.DiGraph()
    G.add_edges_from([('s','a'), ('a','b'), ('b','t')], flow=1)
    kw = {'solution_weights_superset': [1, 1]}
    if domain == 'none':
        kw['solution_weights_superset'] = None
    elif domain == 'zero':
        kw['solution_weights_superset'] = [1, 0]
    elif domain == 'node':
        nx.set_node_attributes(G, 1, 'flow')
        kw['flow_attr_origin'] = 'node'
    else:
        kw['subpath_constraints'] = [[('s','a'), ('b','t')]] if domain == 'gapped' else [[('s','a')]]
        if domain == 'partial':
            kw['subpath_constraints_coverage'] = .5
    values = []
    for enabled in [False, True]:
        m = fp.kLeastAbsErrors(G, flow_attr='flow', k=2, weight_type=int,
            optimization_options={'mode': 'auto', OPTION: enabled,
                'given_weight_quotient_single_class_lp': True},
            solver_options={'external_solver': solver, 'threads': 1, 'time_limit': 5}, **kw)
        assert not hasattr(m, '_given_weight_quotient')
        assert m.solve() and m.is_valid_solution()
        values.append(m.get_objective_value())
    assert values[0] == pytest.approx(values[1], abs=1e-6)


@pytest.mark.parametrize('solver', SOLVERS)
def test_paid_additional_edges_use_integral_class_flow(solver):
    G = nx.DiGraph()
    G.add_edges_from([('s','a'),('a','t'),('s','b'),('b','t')],flow=1)
    m = fp.kLeastAbsErrors(G,'flow',k=2,weight_type=int,solution_weights_superset=[1,1],
        additional_edges=[('a','b')], additional_edges_lambda=.5,
        optimization_options={OPTION:True,'given_weight_quotient_single_class_lp':True},
        solver_options={'external_solver':solver,'threads':1,'time_limit':5})
    assert not m.solve_statistics['given_weight_quotient_network_lp']
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(0)


@pytest.mark.parametrize('solver', SOLVERS)
def test_exact_y_to_v_keeps_original_paths(solver):
    G = nx.DiGraph()
    for u,v,f in [('s','a',1),('a','v',1),('s','b',2),('b','v',2),('v','t',3)]:
        G.add_edge(u,v,flow=f)
    values = []
    for enabled in [False,True]:
        m = fp.kFlowDecomp(G,'flow',k=3,weight_type=int,solution_weights_superset=[1,1,2],
            optimization_options={OPTION:enabled,'optimize_with_y_to_v_contraction':True},
            solver_options={'external_solver':solver,'threads':1,'time_limit':5})
        assert m.solve() and m.is_valid_solution()
        assert not m.contraction.is_identity
        values.append(m.solver.get_objective_value())
    assert values == pytest.approx([2,2])


def test_annotations_keep_the_existing_public_argument_restriction():
    for enabled in [False,True]:
        with pytest.raises(ValueError, match='annotated_paths cannot be combined'):
            make('highs', optimization_options={OPTION:enabled}, annotated_paths=[['s','t']])


@pytest.mark.parametrize('solver',SOLVERS)
@pytest.mark.parametrize('network',[False,True])
def test_build_limit_uses_the_documented_float_contract(solver,network):
    for enabled in [False,True]:
        # None is not an unrestricted sentinel in this SolverWrapper version.
        # Both public routes preserve its rejection; omitted/infinity work.
        with pytest.raises(TypeError):
            make(solver,network,optimization_options={OPTION:enabled},
                 solver_options={'build_time_limit':None})
        for solver_options in [{},{'build_time_limit':float('inf')}]:
            m=make(solver,network,optimization_options={OPTION:enabled},solver_options=solver_options)
            assert m.solve() and m.get_objective_value()==pytest.approx(.5)


@pytest.mark.parametrize('solver',SOLVERS)
def test_auto_and_lp_flag_alone_keep_the_backend_off(solver):
    G=nx.DiGraph()
    G.add_edge('s','t',flow=.5)
    for opts in [{'mode':'auto'}, {'mode':'auto','given_weight_quotient_single_class_lp':True}]:
        m=fp.kLeastAbsErrors(G,'flow',k=2,weight_type=float,solution_weights_superset=[1,1],
            optimization_options=opts,
            solver_options={'external_solver':solver,'threads':1,'time_limit':5})
        assert not hasattr(m,'_given_weight_quotient')
        assert m.solve() and m.get_objective_value()==pytest.approx(.5)


@pytest.mark.parametrize('solver',SOLVERS)
@pytest.mark.parametrize('status,offset,solved,incumbent',[
    ('kTimeLimit',1,False,True),
    ('kObjectiveTarget',1,True,False),
    ('kObjectiveTarget',-.5,False,True),
    ('kOptimal',1,False,False)])
def test_feasible_timeout_slack_is_distinct_from_optimality_and_target(solver,status,offset,solved,incumbent):
    m=make(solver,network=False)
    actual=m.solver.optimize
    objective=m.solver.get_objective_value
    def simulated_stop():
        actual()
        m.solver.get_model_status=lambda raw=False:status
        # With f=.5 and the same integral path counts, the residual variable
        # can feasibly be 1.5 although the actual path error is .5. The negative
        # offset instead simulates a target invalidated by numerical decoding.
        m.solver.get_objective_value=lambda:objective()+offset
    m.solver.optimize=simulated_stop
    assert m.solve()==solved
    assert m.has_incumbent_solution()==incumbent
    if solved:
        assert m.is_valid_solution()
        assert m.get_objective_value()==pytest.approx(.5)
    elif incumbent:
        assert m.get_incumbent_objective_value()==pytest.approx(.5)
        assert m.get_incumbent_solution()['weights'] in ([],[1.])


@pytest.mark.parametrize('solver',SOLVERS)
@pytest.mark.parametrize('boundary',[.25,.5,float('-inf'),float('inf')])
@pytest.mark.parametrize('kind',['cutoff','target'])
def test_decoded_objective_controls_cutoff_and_target_boundary(solver,boundary,kind):
    m=make(solver,network=False)
    actual=m.solver.optimize
    def rounded_native_point():
        actual()
        # Simulate a native point whose rounded paths cost .5, while its
        # reported cost is zero. The actual .5 must meet the submitted bound.
        m.solver.get_model_status=lambda raw=False:'kTimeLimit' if kind=='cutoff' else 'kObjectiveTarget'
        m.solver.get_objective_value=lambda:0.
        setattr(m.solver,'objective_'+kind,boundary)
    m.solver.optimize=rounded_native_point
    hit=.5<=boundary
    assert m.solve()==(kind=='target' and hit)
    assert m.has_incumbent_solution()==((kind=='target' and not hit) or (kind=='cutoff' and hit))
    if m.has_incumbent_solution():
        assert m.get_incumbent_objective_value()==pytest.approx(.5)
    elif m.is_solved():
        assert m.is_valid_solution() and m.get_objective_value()==pytest.approx(.5)


@pytest.mark.parametrize('solver',SOLVERS)
@pytest.mark.parametrize('kind',['cutoff','target'])
def test_one_unit_bound_crossing_is_rejected_at_large_objectives(solver,kind):
    G=nx.DiGraph()
    G.add_edge('s','t',flow=2000000.5)
    m=fp.kLeastAbsErrors(G,'flow',k=2,weight_type=float,solution_weights_superset=[1,1],
        optimization_options={OPTION:True},
        solver_options={'external_solver':solver,'threads':1,'time_limit':5})
    actual=m.solver.optimize
    def rounded_native_point():
        actual()
        m.solver.get_model_status=lambda raw=False:'kTimeLimit' if kind=='cutoff' else 'kObjectiveTarget'
        m.solver.get_objective_value=lambda:1999997.5
        setattr(m.solver,'objective_'+kind,1999997.5)
    m.solver.optimize=rounded_native_point
    assert not m.solve()
    assert m.has_incumbent_solution()==(kind=='target')
    if kind=='target':
        assert m.get_incumbent_objective_value()==pytest.approx(1999998.5)


@pytest.mark.parametrize('solver',SOLVERS)
@pytest.mark.parametrize('kind',['fd','lae'])
def test_same_named_subclass_keeps_its_own_constraints(solver,kind):
    base=fp.kFlowDecomp if kind=='fd' else fp.kLeastAbsErrors
    encoder='_encode_flow_decomposition_with_given_weights' if kind=='fd' else \
            '_encode_leastabserrors_decomposition_with_given_weights'
    def encode(self):
        getattr(base,encoder)(self)
        self.solver.add_constraint(self.solver.quicksum(self.edge_vars.values())==0)
    # Same __name__ as the supported model, but an additional semantic rule.
    custom=type(base.__name__,(base,),{encoder:encode})
    G=nx.DiGraph()
    G.add_edge('s','t',flow=1)
    for enabled in [False,True]:
        m=custom(G,'flow',k=1,weight_type=int,solution_weights_superset=[1],
            optimization_options={OPTION:enabled,'given_weight_quotient_single_class_lp':True},
            solver_options={'external_solver':solver,'threads':1,'time_limit':5})
        assert not hasattr(m,'_given_weight_quotient')
        if enabled:
            assert m.solve_statistics['given_weight_quotient_status']=='skipped: unsupported model'
        assert m.solve()==(kind=='lae')
        if kind=='lae':
            assert m.get_objective_value()==pytest.approx(1)

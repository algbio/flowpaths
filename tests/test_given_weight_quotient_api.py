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
def test_objective_cutoff_on_both_backends(solver, network):
    for cutoff, feasible in [(.25, False), (1, True)]:
        m = make(solver, network, solver_options={'objective_cutoff': cutoff})
        assert m.solve() == feasible
        if feasible:
            assert m.get_objective_value() == pytest.approx(.5, abs=1e-6)
        else:
            assert m.solver.get_model_status() == 'kInfeasible'
            assert not m.has_incumbent_solution()


@pytest.mark.parametrize('solver', SOLVERS)
def test_target_repeat_and_slot_order(solver):
    m = make(solver, solver_options={'objective_target': 1})
    assert m.solve() and m.solve()
    assert m.get_objective_value() == pytest.approx(.5)
    assert m.get_solution(False)['weights'] == [1., 1.]
    assert m.is_valid_solution()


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

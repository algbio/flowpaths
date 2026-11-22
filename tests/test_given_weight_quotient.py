"""Exact quotient checks against exhaustive labeled assignments, not its rows."""
import collections
import itertools
import math
import os
import random

import networkx as nx
import pytest
import flowpaths as fp

SOLVERS = os.environ.get('QUOTIENT_SOLVERS', 'highs').split(',')
OPT = 'optimize_with_given_weight_quotient'


def options(quotient=True, contract=False, network=False):
    return {OPT: quotient, 'optimize_with_greedy': False,
            'given_weight_quotient_single_class_lp': network,
            'optimize_with_unitig_contraction': contract,
            'optimize_with_symmetry_breaking_lexicographic_paths': False,
            'optimize_with_symmetry_breaking_weight_order': False,
            'optimize_with_safe_sequences': False, 'optimize_with_flow_safe_paths': False}


def brute(G, weights, cap, exact, integer=False, ignored=(), additional=(), penalty=0, cover=False):
    routes=[[]]+list(nx.all_simple_paths(G, 's', 't'))
    counted=[e for e in G.edges() if e not in ignored and e not in additional]
    best=float('inf')
    for paths in itertools.product(routes, repeat=len(weights)):
        used=[p for p in paths if p]
        if len(used)>cap:
            continue
        flow=collections.Counter()
        traversed=set()
        for p,w in zip(paths,weights):
            for e in zip(p[:-1],p[1:]):
                flow[e]+=w
                traversed.add(e)
        if cover and not set(counted)<=traversed:
            continue
        errors=[abs(flow[e]-G.edges[e]['flow']) for e in counted]
        if exact:
            if any(error>1e-8 for error in errors):
                continue
            value=len(used)
        else:
            value=sum(errors)
            value+=penalty*len(set(additional)&traversed)
        best=min(best,value)
    return best


def check(G,weights,cap,kind,solver,contract=False,network=False,**kwargs):
    integer=all(w==round(w) for w in weights) and kwargs.pop('integer',True)
    typ=int if integer else float
    exact=kind=='fd'
    truth=brute(G,weights,cap,exact,integer=integer)
    values=[]
    for enabled in (False,True):
        cls=fp.kFlowDecomp if exact else fp.kLeastAbsErrors
        model=cls(G,flow_attr='flow',k=cap,weight_type=typ,solution_weights_superset=weights,
                  optimization_options=options(enabled,contract,network),
                  solver_options={'external_solver':solver,'threads':1,'time_limit':5,'tolerance':1e-6},**kwargs)
        model.solve()
        assert model.is_solved()==math.isfinite(truth),(kind,solver,truth,model.solve_statistics)
        if not model.is_solved():
            assert model.solver.get_model_status()=='kInfeasible'
            continue
        model.get_solution()
        assert model.is_valid_solution()
        actual=model.solver.get_objective_value() if exact else model.get_objective_value()
        assert actual==pytest.approx(truth,abs=1e-6)
        values.append(actual)
        solution=model.get_solution(True)
        assert not (collections.Counter(solution['weights'])-collections.Counter(weights))
        assert len(solution['paths'])<=cap
        if enabled:
            assert model.solve_statistics['given_weight_quotient_classes']==len(set(weights))
    return values


@pytest.mark.parametrize('solver',SOLVERS)
@pytest.mark.parametrize('kind',['fd','lae'])
def test_random_exhaustive_assignments(solver,kind):
    rnd=random.Random(20261122)
    for trial in range(20):
        G=nx.DiGraph()
        G.add_edges_from([('s','a'),('a','b'),('b','t')])
        G.add_edges_from(e for e in [('s','b'),('a','t'),('s','t')] if rnd.random()<.4)
        weights=rnd.choice([[1,1,2],[1,1,1],[.5,.5,1.25],[1,2,3]])
        cap=rnd.choice([1,2,3])
        if kind=='fd':
            for e in G.edges():G.edges[e]['flow']=0
            routes=list(nx.all_simple_paths(G,'s','t'))
            for w in weights[:cap]:
                p=rnd.choice(routes)
                for e in zip(p[:-1],p[1:]):G.edges[e]['flow']+=w
            if trial%4==0:
                for e in zip(routes[0][:-1],routes[0][1:]):G.edges[e]['flow']+=.2
        else:
            nx.set_edge_attributes(G,{e:rnd.randrange(4)+(0.2 if trial%3==0 else 0) for e in G.edges()},'flow')
        check(G,weights,cap,kind,solver,contract=bool(trial%2))


@pytest.mark.parametrize('solver',SOLVERS)
def test_repeated_identical_paths_remain_separate(solver):
    G=nx.DiGraph()
    G.add_edge('s','t',flow=1.4)
    m=fp.kLeastAbsErrors(G,flow_attr='flow',k=3,weight_type=float,solution_weights_superset=[.7,.7,.7],
          optimization_options=options(),solver_options={'external_solver':solver,'threads':1,'time_limit':5})
    m.solve()
    assert m.is_solved() and m.get_objective_value()==pytest.approx(0)
    sol=m.get_solution()
    assert sol['paths']==[['s','t'],['s','t']]
    assert sol['weights']==[.7,.7]
    assert m.get_solution(False)['weights']==[.7,.7,.7]


@pytest.mark.parametrize('solver',SOLVERS)
def test_caps_and_continuous_weights_do_not_relax_path_counts(solver):
    G=nx.DiGraph()
    G.add_edge('s','t',flow=2)
    check(G,[1,1,1],1,'fd',solver)
    check(G,[1,1,1],1,'lae',solver)
    G.edges['s','t']['flow']=.5
    # Continuous y would attain zero, but counts of fixed unit-weight paths
    # must remain integral even when the supplied weights use float arithmetic.
    check(G,[1,1],2,'lae',solver,integer=False)


@pytest.mark.parametrize('solver',SOLVERS)
def test_ignored_additional_and_edge_coverage(solver):
    G=nx.DiGraph()
    for u,v,f in [('s','a',2),('a','t',1),('s','b',1),('b','t',3)]:G.add_edge(u,v,flow=f)
    augmented=G.copy()
    augmented.add_edge('a','b')
    kwargs={'elements_to_ignore':[('s','b')],'additional_edges':[('a','b')],
            'additional_edges_lambda':.5,'cover_every_edge':True}
    truth=brute(augmented,[1,1,2],2,False,True,ignored=kwargs['elements_to_ignore'],
                additional=kwargs['additional_edges'],penalty=.5,cover=True)
    for enabled in (False,True):
        m=fp.kLeastAbsErrors(G,flow_attr='flow',k=2,weight_type=int,solution_weights_superset=[1,1,2],
              optimization_options=options(enabled,True),
              solver_options={'external_solver':solver,'threads':1,'time_limit':5},**kwargs)
        m.solve()
        assert m.is_solved() and m.get_objective_value()==pytest.approx(truth)
        assert m.is_valid_solution()


@pytest.mark.parametrize('solver',SOLVERS)
def test_timeout_incumbent_preserves_public_replay(solver):
    G=nx.DiGraph()
    G.add_edge('s','t',flow=2)
    m=fp.kLeastAbsErrors(G,flow_attr='flow',k=3,weight_type=int,solution_weights_superset=[1,1,1],
          optimization_options=options(),solver_options={'external_solver':solver,'threads':1,'time_limit':5})
    engine=m._given_weight_quotient
    actual=engine.solver.optimize
    def simulate_timeout():
        actual()
        engine.solver.get_model_status=lambda raw=False:'kTimeLimit'
    engine.solver.optimize=simulate_timeout
    m.solve()
    assert not m.is_solved() and m.has_incumbent_solution()
    assert m.get_incumbent_objective_value()==pytest.approx(0)
    assert m.get_incumbent_solution()['weights']==[1,1]
    assert len(m.get_incumbent_solution_paths())==3


@pytest.mark.parametrize('solver',SOLVERS)
def test_subpaths_skip_and_have_same_objective(solver):
    G=nx.DiGraph()
    for e in [('s','a'),('a','t'),('s','b'),('b','t')]:G.add_edge(*e,flow=1)
    q=[[('s','a'),('a','t')]]
    m=fp.kLeastAbsErrors(G,flow_attr='flow',k=2,weight_type=int,solution_weights_superset=[1,1],
        subpath_constraints=q,optimization_options=options(),solver_options={'external_solver':solver,'threads':1,'time_limit':5})
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    assert m.solve_statistics['given_weight_quotient_status']=='skipped: path-dependent constraints'


def test_class_edge_marginals_do_not_encode_joint_read_routing():
    # Four read pairings through one articulation; two unit paths can realize
    # any individual pairing, but cannot simultaneously realize all four.
    paths=[['s',a,'v',b,'t'] for a in ('a','b') for b in ('c','d')]
    constraints=[[(p[1],'v'),('v',p[3])] for p in paths]
    for q in constraints:
        assert any(set(q)<=set(zip(p[:-1],p[1:])) for p in paths)
    assert not any(all(any(set(q)<=set(zip(p[:-1],p[1:])) for p in chosen) for q in constraints)
                   for chosen in itertools.combinations_with_replacement(paths,2))


@pytest.mark.parametrize('solver',SOLVERS)
def test_articulation_blocks_must_share_weight_class_counts(solver):
    G=nx.DiGraph()
    G.add_edge('s','v',flow=1)
    G.add_edge('v','t',flow=2)
    # Independently choosing weight 1 before v and weight 2 after v incorrectly
    # gives zero. Paths retain their weights across v; the true optimum is one.
    assert check(G,[1,2],1,'lae',solver)==pytest.approx([1,1])


def test_natural_lp_projection_is_identical_without_label_cuts():
    import highspy
    rnd=random.Random(2811)
    for trial in range(10):
        G=nx.DiGraph()
        G.add_edges_from([('s','a'),('a','t'),('s','b'),('b','t'),('a','b')])
        nx.set_edge_attributes(G,{e:rnd.randrange(5)+.2 for e in G.edges()},'flow')
        values=[]
        for enabled in (False,True):
            m=fp.kLeastAbsErrors(G,flow_attr='flow',k=2,weight_type=float,solution_weights_superset=[.7,.7,1.2],
                optimization_options=options(enabled),solver_options={'threads':1,'time_limit':5})
            lp=highspy.Highs()
            for key,value in [('output_flag',False),('threads',1),('solve_relaxation',True)]:lp.setOptionValue(key,value)
            lp.passModel(m.solver.solver.getLp())
            lp.run()
            assert lp.getModelStatus()==highspy.HighsModelStatus.kOptimal
            values.append(lp.getObjectiveValue())
        assert values[0]==pytest.approx(values[1],abs=1e-6)


@pytest.mark.parametrize('solver',SOLVERS)
def test_single_class_convex_network_lp_against_enumeration(solver):
    rnd=random.Random(221122)
    for trial in range(20):
        G=nx.DiGraph()
        G.add_edges_from([('s','a'),('a','t'),('s','b'),('b','t')])
        if trial%2:G.add_edge('a','b')
        nx.set_edge_attributes(G,{e:rnd.randrange(5)+rnd.choice([0,.2,.5]) for e in G.edges()},'flow')
        w=rnd.choice([1,.7,2.5])
        check(G,[w,w,w],rnd.choice([1,2,3]),'lae',solver,contract=bool(trial%2),network=True)


@pytest.mark.parametrize('solver',SOLVERS)
def test_network_lp_keeps_integer_costs_at_fractional_observations(solver):
    G=nx.DiGraph()
    G.add_edge('s','t',flow=.5)
    m=fp.kLeastAbsErrors(G,flow_attr='flow',k=2,weight_type=float,solution_weights_superset=[1,1],
        optimization_options=options(network=True),solver_options={'external_solver':solver,'threads':1,'time_limit':5})
    m.solve()
    assert m.is_solved() and m.get_objective_value()==pytest.approx(.5)
    assert m.solve_statistics['given_weight_quotient_network_lp']
    assert m.is_valid_solution()
    if solver=='highs':
        import highspy
        assert all(t==highspy.HighsVarType.kContinuous for t in m.solver.solver.getLp().integrality_)
    else:
        assert m.solver.solver.IsMIP==0


@pytest.mark.parametrize('solver',SOLVERS)
def test_network_lp_selects_integral_point_if_solver_returns_optimal_face_interior(solver):
    G=nx.DiGraph()
    G.add_edge('s','t',flow=.5)
    m=fp.kLeastAbsErrors(G,flow_attr='flow',k=2,weight_type=float,solution_weights_superset=[1,1],
        optimization_options=options(network=True),solver_options={'external_solver':solver,'threads':1,'time_limit':5})
    engine=m._given_weight_quotient
    original=engine._flow_values
    # 0.5 on every arc is an actual optimal point of the interpolated-cost
    # network LP, though not a valid unit-path count. Simulate this LP output.
    engine._flow_values=lambda: {(*e,0):.5 for e in m.G_model.edges()} if engine.flow is None else original()
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    assert m.get_objective_value()==pytest.approx(.5)
    assert m.solve_statistics['given_weight_quotient_integral_fallback']


@pytest.mark.parametrize('solver',SOLVERS)
def test_single_class_lp_preserves_edge_cover_with_contraction(solver):
    G=nx.DiGraph()
    for u,v,f in [('s','a',1.1),('a','t',.3),('s','b',2.4),('b','t',.5)]:G.add_edge(u,v,flow=f)
    truth=brute(G,[.7,.7,.7],2,False,cover=True)
    m=fp.kLeastAbsErrors(G,flow_attr='flow',k=2,weight_type=float,solution_weights_superset=[.7,.7,.7],
        cover_every_edge=True,optimization_options=options(contract=True,network=True),
        solver_options={'external_solver':solver,'threads':1,'time_limit':5})
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    assert m.get_objective_value()==pytest.approx(truth)

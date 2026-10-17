"""Independent enumeration/avoidance checks of reusable LP-dual certificates."""
import itertools
import math
import os
import random
import networkx as nx
import pytest
import flowpaths as fp
from flowpaths.utils.dualpathsafety import DualPathOracle, FullDualPathOracle, root_prices, shortest_avoiding
SOLVERS=os.environ.get('DUAL_SOLVERS','highs').split(',')


@pytest.mark.parametrize('cost',[-1,float('nan'),float('inf')])
def test_non_l1_costs_skip_without_solver_or_fixings(cost):
    from types import SimpleNamespace
    model=SimpleNamespace(_edge_error_groups_of_model_edge={('s','t'):[(('s','t'),1,cost,('s','t'))]})
    data,reason=root_prices(model,1)
    assert data is None and reason=='unsupported L1 coefficients or observations'


def contains(path,q):
    return any(tuple(path[i:i+len(q)])==tuple(q) for i in range(len(path)-len(q)+1))


def test_avoid_distance_matches_all_paths():
    rnd=random.Random(20261017)
    for _ in range(100):
        G=nx.DiGraph()
        G.add_edges_from((str(i),str(i+1)) for i in range(5))
        G.add_edges_from((str(i),str(j)) for i in range(5) for j in range(i+2,6) if rnd.random()<.4)
        H=fp.stDAG(G)
        allpaths=[tuple(zip(p[:-1],p[1:])) for p in nx.all_simple_paths(H,H.source,H.sink)]
        path=rnd.choice(allpaths)
        left=rnd.randrange(len(path))
        q=path[left:rnd.randrange(left+1,len(path)+1)]
        allowed={e for e in H.edges() if rnd.random()<.8}
        costs={e:rnd.uniform(-2,2) for e in H.edges()}
        feasible=[p for p in allpaths if set(p)<=allowed and not contains(p,q)]
        truth=min((sum(costs[e] for e in p) for p in feasible),default=float('inf'))
        actual=shortest_avoiding(H,allowed,costs,q)
        assert actual==pytest.approx(truth)


def toy_options(q):
    return {'optimize_with_reusable_dual_safety':True,'dual_safety_time_limit':2,
            'dual_safety_candidates':[q],'optimize_with_product_flow_conservation':True,
            'optimize_with_unitig_contraction':False,'objective_bound_heuristics':[],
            'optimize_with_exact_flow_certificate':False}


@pytest.mark.parametrize('solver',SOLVERS)
def test_float_given_weight_positive_certificate_and_original_optimum(solver):
    G=nx.DiGraph()
    for u,v,f in [('s','a',2),('a','t',2),('s','b',0),('b','t',0)]:
        G.add_edge(u,v,flow=f)
    q=[('s','a'),('a','t')]
    m=fp.kLeastAbsErrors(G,flow_attr='flow',k=1,weight_type=float,solution_weights_superset=[.7],
                         objective_upper_bound=2.6,optimization_options=toy_options(q),
                         solver_options={'external_solver':solver,'threads':1,'time_limit':5,'tolerance':1e-6})
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    assert m.get_objective_value()==pytest.approx(2.6)
    assert m.solve_statistics['dual_safety_certified']==1
    assert m.solve_statistics['objective_bound_trusted_edges']==0
    assert m._reusable_dual_queries[0]['bound']>2.6+1e-6


@pytest.mark.parametrize('solver',SOLVERS)
def test_zero_padding_does_not_create_positive_safety(solver):
    G=nx.DiGraph()
    G.add_edges_from([('s','a'),('a','t'),('s','b'),('b','t')])
    nx.set_edge_attributes(G,0,'flow')
    q=[('s','a'),('a','t')]
    m=fp.kLeastAbsErrors(G,flow_attr='flow',k=2,weight_type=float,solution_weights_superset=[0,0],
                         objective_upper_bound=0,optimization_options=toy_options(q),
                         solver_options={'external_solver':solver,'threads':1,'time_limit':5,'tolerance':1e-6})
    m.solve()
    assert m.is_solved() and m.get_objective_value()==pytest.approx(0)
    assert m.solve_statistics.get('dual_safety_certified',0)==0


@pytest.mark.parametrize('solver',SOLVERS)
def test_single_root_dual_can_miss_safety_even_without_integer_gap(solver):
    G=nx.DiGraph()
    for u,v,f in [('s','a',2),('a','t',2),('s','b',0),('b','t',0)]:
        G.add_edge(u,v,flow=f)
    q=[('s','a'),('a','t')]
    options={**toy_options(q),'optimize_with_tight_weight_bounds':False,
             'optimize_with_safe_sequences':False}
    m=fp.kLeastAbsErrors(G,flow_attr='flow',k=2,weight_type=float,objective_upper_bound=2.6,
                         optimization_options=options,
                         solver_options={'external_solver':solver,'threads':1,'time_limit':5,'tolerance':1e-6})
    m.solve()
    assert m.get_objective_value()==pytest.approx(0)
    assert m.solve_statistics['dual_safety_error_price_blocked']
    assert m.solve_statistics['dual_safety_certified']==0
    # Avoiding Q in every positive path leaves both observed a edges unexplained,
    # so exact avoidance costs at least 4 > U. The root price ceiling is 0.
    assert m.solve_statistics['dual_safety_ceiling']==pytest.approx(0,abs=1e-6)


@pytest.mark.parametrize('weight_type',[int,float])
@pytest.mark.parametrize('solver',SOLVERS)
def test_root_price_bounds_against_exact_avoidance(weight_type,solver):
    rnd=random.Random(1921)
    for trial in range(12):
        G=nx.DiGraph()
        G.add_edges_from((str(i),str(i+1)) for i in range(4))
        G.add_edges_from((str(i),str(j)) for i in range(4) for j in range(i+2,5) if rnd.random()<.4)
        nx.set_edge_attributes(G,{e:rnd.randrange(4)+(0.2 if weight_type is float else 0) for e in G.edges()},'flow')
        options={'optimize_with_product_flow_conservation':True,'optimize_with_unitig_contraction':trial%2==0,
                 'optimize_with_objective_bound_trusted_edges':False,'optimize_with_safe_sequences':False,
                 'optimize_with_subpath_constraints_as_safe_sequences':False,'objective_bound_heuristics':[],
                 'optimize_with_exact_flow_certificate':False}
        model=fp.kLeastAbsErrors(G,flow_attr='flow',k=2,weight_type=weight_type,optimization_options=options,
                                solver_options={'external_solver':solver,'threads':1,'time_limit':5,'tolerance':1e-6})
        model._finalize_product_flow_conservation()
        data,reason=root_prices(model,2)
        assert reason is None,reason
        oracle=DualPathOracle(model,data)
        paths=list(nx.all_simple_paths(model.G_model,model.G_model.source,model.G_model.sink))
        q=tuple(zip(paths[0][:-1],paths[0][1:]))
        q=q[1:-1] or q
        bound=oracle.bound(q)
        full_oracle=FullDualPathOracle(model,data)
        full_bound=full_oracle.bound(q)
        assert full_bound<=full_oracle.ceiling()+1e-5
        # This independent avoidance formulation exactly forbids a positive
        # layer containing all target edges; zero weights remain allowed.
        for i in range(model.k):
            model.solver.add_constraint(model.path_weights_vars[i] <= model.path_weights_ub*(len(q)-model.solver.quicksum(model.edge_vars[u,v,i] for u,v in q)))
        model.solve()
        if model.is_solved():
            assert bound <= model.get_objective_value()+1e-5,(bound,model.get_objective_value())
            assert full_bound <= model.get_objective_value()+1e-5,(full_bound,model.get_objective_value())


@pytest.mark.parametrize('solver',SOLVERS)
def test_prices_respect_additional_ignored_and_constraint_edges(solver):
    G=nx.DiGraph()
    for u,v,f in [('s','a',2),('a','b',1),('b','t',3),('s','c',1),('c','t',2)]:
        G.add_edge(u,v,flow=f)
    q=[('a','b'),('b','t')]
    opts={'optimize_with_product_flow_conservation':True,'optimize_with_unitig_contraction':False,
          'optimize_with_objective_bound_trusted_edges':False,'optimize_with_safe_sequences':False,
          'optimize_with_subpath_constraints_as_safe_sequences':False,'objective_bound_heuristics':[]}
    model=fp.kLeastAbsErrors(G,flow_attr='flow',k=2,weight_type=float,subpath_constraints=[[('s','a')]],
          additional_edges=[('a','t')],additional_edges_lambda=.5,elements_to_ignore=[('c','t')],
          additional_starts=['b'],additional_ends=['a'],optimization_options=opts,
          solver_options={'external_solver':solver,'threads':1,'time_limit':5,'tolerance':1e-6})
    model._finalize_product_flow_conservation()
    data,reason=root_prices(model,2)
    assert reason is None
    bound=DualPathOracle(model,data).bound(q)
    full_bound=FullDualPathOracle(model,data).bound(q)
    for i in range(model.k):
        model.solver.add_constraint(model.path_weights_vars[i] <= model.path_weights_ub*(len(q)-model.solver.quicksum(model.edge_vars[u,v,i] for u,v in q)))
    model.solve()
    assert model.is_solved() and bound<=model.get_objective_value()+1e-5
    assert full_bound<=model.get_objective_value()+1e-5

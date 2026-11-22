"""Exact exchange certificates and incumbent refinement through the public MFD API."""
from collections import Counter
from itertools import product
import random
import time

import networkx as nx
import pytest

from flowpaths import MinFlowDecomp
from flowpaths.utils import affinemfd, junctionrefinement


def graph_of(weighted):
    g = nx.DiGraph()
    for p,w in weighted:
        for u,v in zip(p,p[1:]):
            g.add_edge(u,v,flow=g.get_edge_data(u,v,{}).get('flow',0)+w)
    return g


def replay(g, sol):
    explained = Counter()
    for p,w in zip(sol['paths'],sol['weights']):
        assert w > 0 and int(w)==w and not g.in_degree(p[0]) and not g.out_degree(p[-1])
        for edge in zip(p,p[1:]):
            explained[edge] += w
    assert explained == Counter({e:g.edges[e]['flow'] for e in g.edges})


def optimize(g, **kwargs):
    opts=dict(optimize_with_affine_decomposition=True,optimize_with_component_split=False)
    opts.update(kwargs.pop('opts',{}))
    return MinFlowDecomp(g,'flow',weight_type=int,optimization_options=opts,solver_options={'time_limit':10,'threads':1},**kwargs)


@pytest.mark.parametrize('nleft,nright',[(2,2),(2,3),(3,3)])
@pytest.mark.parametrize('seed',range(8))
def test_affine_full_routes_and_required_rows(nleft,nright,seed):
    rng = random.Random(seed)
    routes=[('s',f'a{i}','hub',f'b{j}','t') for i,j in product(range(nleft),range(nright))]
    chosen=[(p,1) for p in rng.sample(routes,max(nleft,nright))]+[(rng.choice(routes),rng.randint(1,2))]
    g=graph_of(chosen)
    required=[list(zip(chosen[0][0],chosen[0][0][1:]))]
    paths=[p for p in routes if all(e in g.edges for e in zip(p,p[1:]))]
    def search(i, residual, covered):
        if i==len(paths):
            return 0 if covered and not any(residual.values()) else 1000
        edges=list(zip(paths[i],paths[i][1:]))
        best=search(i+1,residual,covered)
        for w in range(1,1+min(residual[e] for e in edges)):
            new=residual.copy()
            for e in edges:new[e]-=w
            best=min(best,1+search(i+1,new,covered or edges==required[0]))
        return best
    objective=search(0,{e:g.edges[e]['flow'] for e in g.edges},False)
    model=optimize(g,opts={'affine_use_ilp':True},subpath_constraints=required)
    assert model.solve() and model.is_valid_solution()
    assert model.solve_statistics['affine_status']=='certified'
    assert model.get_objective_value()==objective
    replay(g,model.get_solution())


def test_zero_edges_and_multiple_terminals():
    g=graph_of([(('a','hub','t'),2),(('b','hub','u'),3)])
    g.add_edge('a','z',flow=0)
    g.add_edge('z','t',flow=0)
    model=optimize(g)
    assert model.solve() and model.solve_statistics['affine_status']=='certified'
    assert model.get_objective_value()==2
    replay(g,model.get_solution())


def test_unsupported_or_undecided_falls_back():
    g=graph_of([(('one','two','three'),2)])
    for opts,extra in [({'affine_time_limit':0},{}),({'affine_max_paths':0},{}),
                       ({},{'subpath_constraints':[[('one','two')]],'subpath_constraints_min_weight':0})]:
        model=optimize(g,opts=opts,**extra)
        assert model.solve() and model.get_objective_value()==1
        assert model.solve_statistics.get('affine_status')!='certified'
    too_few=optimize(g,opts={'exact_flow_max_k':0})
    assert not too_few.solve() and too_few.get_lowerbound_k()==1


def test_two_junctions_escape_one_junction_local_optimum():
    weighted=[(('s',a,'u',b,'v',c,'t'),1) for a,b,c in
              [(0,2,4),(0,3,5),(1,2,5),(1,3,4)]]
    g=graph_of(weighted)
    initial={'paths':[p for p,w in weighted],'weights':[w for p,w in weighted]}
    result=junctionrefinement.refine(g,initial,2,time.perf_counter()+1)
    assert len(result['paths'])==2
    replay(g,result)


def test_budget_returns_original_without_partial_moves():
    weighted=[((0,1,3,4),2),((0,2,3,5),4)]
    g=graph_of(weighted)
    sol={'paths':[list(p) for p,w in weighted],'weights':[w for _,w in weighted]}
    assert junctionrefinement.refine(g,sol,1,time.perf_counter()-1)==sol
    assert affinemfd.decompose(g,'flow',[],100,False,{},time.perf_counter()-1,{}) is None

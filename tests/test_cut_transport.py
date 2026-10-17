"""Necessary transport bounds checked against an independent exhaustive optimum."""
import pytest
import networkx as nx
from flowpaths.stdag import stDAG
from flowpaths.utils.splitweights import one_crossing_cuts
from flowpaths.utils.cuttransport import transport_bound
from test_cut_anchored_split import graph,oracle

@pytest.mark.parametrize('solver',['highs','gurobi'])
@pytest.mark.parametrize('seed',range(32))
def test_transport_never_excludes_true_decomposition(seed,solver):
    G=graph(seed);opt=oracle(G);H=stDAG(G)
    f={e:G.edges[e]['flow'] for e in G.edges()}
    cuts=one_crossing_cuts(H,f,with_edges=True)
    cs=[[e for e in C if f.get(e,0)>0] for _,_,C in cuts]
    pairs=[(cs[0],C) for C in cs[1:4]]
    for k in sorted({max(1,opt-1),opt,opt+1}):
        for cutpairs in ([],pairs):
            result=transport_bound(G,k,cuts=cutpairs,solver_options={'external_solver':solver,'threads':1,'tolerance':1e-6,'time_limit':3})
            assert result['status'] in ('kOptimal','kInfeasible'),result
            if k>=opt:assert result['status']=='kOptimal',(seed,solver,k,opt,result)

@pytest.mark.parametrize('solver',['highs','gurobi'])
def test_transport_arithmetic_excludes_width(solver):
    G=nx.DiGraph()
    for e,f in [(('s','a'),2),(('s','b'),3),(('a','m'),2),(('b','m'),3),
                (('m','c'),1),(('m','d'),4),(('c','t'),1),(('d','t'),4)]:G.add_edge(*e,flow=f)
    so={'external_solver':solver,'threads':1,'tolerance':1e-6,'time_limit':5}
    assert transport_bound(G,2,solver_options=so)['status']=='kInfeasible'
    assert transport_bound(G,3,solver_options=so)['status']=='kOptimal'

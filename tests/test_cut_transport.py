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

@pytest.mark.parametrize('solver',['highs','gurobi'])
def test_transport_feasibility_is_not_a_primal_certificate(solver):
    # Three serial cuts 2+8, 3+7, 4+6 need four paths, e.g.1,2,3,4.
    # With three paths and global individual-weight cap6, the2 and3 cut
    # values must be singleton weights, leaving5; these cannot realize4.
    # Pairwise transports can still rematch hidden weights, even with all
    # global widest-path caps retained.
    G=nx.DiGraph()
    for s,(a,b) in zip((0,3,6),((2,8),(3,7),(4,6))):
        for v,w in ((s+1,a),(s+2,b)):
            G.add_edge(str(s),str(v),flow=w);G.add_edge(str(v),str(s+3),flow=w)
    assert oracle(G)==4
    cuts=[[(str(s),str(s+1)),(str(s),str(s+2))] for s in (0,3,6)]
    pairs=[(cuts[i],cuts[j]) for i in range(3) for j in range(i+1,3)]
    result=transport_bound(G,3,cuts=pairs,solver_options={'external_solver':solver,'threads':1,'tolerance':1e-6,'time_limit':5})
    assert result['status']=='kOptimal'  # Deliberately NOT an MFD certificate.

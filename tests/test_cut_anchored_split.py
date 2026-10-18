"""Independent exhaustive residual oracle for the cut-anchored split model."""
from collections import Counter
from functools import lru_cache
import random

import networkx as nx
import pytest

from flowpaths.stdag import stDAG
from flowpaths.utils.splitweights import SplitMFDWModel, one_crossing_cuts


def oracle(G):
    edges = list(G.edges())
    paths = list(nx.all_simple_paths(G, "0", max(G.nodes())))
    incidences = [tuple(edges.index(e) for e in zip(p, p[1:])) for p in paths]
    initial = tuple(G.edges[e]['flow'] for e in edges)

    @lru_cache(None)
    def visit(residual):
        if not any(residual):
            return 0
        positive = [e for e, f in enumerate(residual) if f]
        choices = {e: [p for p in incidences if e in p and all(residual[a] for a in p)] for e in positive}
        edge = min(positive, key=lambda e: len(choices[e]))
        answer = 10**6
        for path in choices[edge]:
            for weight in range(1, min(residual[e] for e in path) + 1):
                nxt = list(residual)
                for e in path:
                    nxt[e] -= weight
                answer = min(answer, 1 + visit(tuple(nxt)))
        return answer
    return visit(initial)


def graph(seed):
    rng = random.Random(seed)
    G = nx.DiGraph()
    for _ in range(rng.randint(2, 5)):
        path = [0] + [v for v in range(1, 4) if rng.random() < .5] + [4]
        w = rng.randint(1, 2)
        for e in zip(path, path[1:]):
            if not G.has_edge(*e):
                G.add_edge(*e, flow=0)
            G.edges[e]['flow'] += w
    # Also exercise zero edges and disconnected positive branches.
    if seed % 3 == 0 and not G.has_edge(1, 3) and 1 in G and 3 in G:
        G.add_edge(1, 3, flow=0)
    return nx.relabel_nodes(G, str)


@pytest.mark.parametrize('solver', ['highs', 'gurobi'])
@pytest.mark.parametrize('seed', range(24))
def test_anchored_matches_exhaustive_oracle(seed, solver):
    G = graph(seed)
    opt = oracle(G)
    H = stDAG(G)
    flows = {e: G.edges[e]['flow'] for e in G.edges()}
    cuts = one_crossing_cuts(H, flows, with_edges=True)
    _, V, cut = cuts[0]
    cut = [e for e in cut if flows.get(e, 0) > 0]
    width = sum(V.values())
    total = sum(G.edges[e]['flow'] for e in G.out_edges("0"))
    for k in sorted({width, max(width, opt - 1), opt, min(total, width + 3)}):
        for anchored in (False, True):
            model = SplitMFDWModel(G, 'flow', V, k, stG=H,
                anchor_cut=cut if anchored else None, decision_only=True,
                solver_options={'external_solver': solver, 'threads': 1, 'tolerance': 1e-6, 'time_limit': 5})
            solved = model.solve()
            status = model.solve_statistics['split_model_status']
            assert status in ('kOptimal', 'kInfeasible'), (seed, solver, k, anchored, status)
            assert solved == (opt <= k <= total), (seed, solver, k, anchored, opt)
            if solved:
                assert model.is_valid_solution()
                assert len(model.get_solution()['paths']) <= k


@pytest.mark.parametrize('solver', ['highs', 'gurobi'])
def test_repeated_weight_classes_and_large_deficit(solver):
    G = nx.DiGraph()
    G.add_edge(0, 1, flow=7); G.add_edge(1, 3, flow=7)
    G.add_edge(0, 2, flow=7); G.add_edge(2, 3, flow=7)
    G = nx.relabel_nodes(G, str)
    for k in (2, 5, 6, 7):
        m = SplitMFDWModel(G, 'flow', Counter({7: 2}), k,
            anchor_cut=[("0", "1"), ("0", "2")],
            solver_options={'external_solver': solver, 'threads': 1, 'tolerance': 1e-6, 'time_limit': 5})
        assert m.solve()
        assert m.is_valid_solution()


def test_reject_non_cut_with_matching_values():
    G = nx.DiGraph()
    G.add_edge(0, 1, flow=2); G.add_edge(1, 3, flow=2)
    G.add_edge(0, 2, flow=2); G.add_edge(2, 3, flow=2)
    G = nx.relabel_nodes(G, str)
    with pytest.raises(ValueError, match='exactly once'):
        SplitMFDWModel(G, 'flow', Counter({2: 2}), 3, anchor_cut=[("0", "1"), ("1", "3")])

@pytest.mark.parametrize('solver', ['highs', 'gurobi'])
def test_disconnected_sources_and_ignored_internal_edges(solver):
    G = nx.DiGraph()
    for prefix in ('a', 'b'):
        G.add_edge(prefix+'0', prefix+'1', flow=3)
        G.add_edge(prefix+'1', prefix+'2', flow=999)
    ignored=[('a1','a2'),('b1','b2')]
    for k in (2, 3, 4):
        m=SplitMFDWModel(G,'flow',Counter({3:2}),k,
            anchor_cut=[('a0','a1'),('b0','b1')],edges_to_ignore=ignored,
            solver_options={'external_solver':solver,'threads':1,'tolerance':1e-6,'time_limit':5})
        assert m.solve()
        assert m.is_valid_solution()

@pytest.mark.parametrize('solver', ['highs', 'gurobi'])
@pytest.mark.parametrize('seed', range(24))
def test_count_strengthening_matches_oracle(seed, solver):
    G=graph(seed);opt=oracle(G);H=stDAG(G)
    flows={e:G.edges[e]['flow'] for e in G.edges()}
    _,V,cut=one_crossing_cuts(H,flows,with_edges=True)[0]
    cut=[e for e in cut if flows.get(e,0)>0]
    width=sum(V.values());total=sum(G.edges[e]['flow'] for e in G.out_edges('0'))
    for k in sorted({width,max(width,opt-1),opt,min(total,width+3)}):
        m=SplitMFDWModel(G,'flow',V,k,stG=H,anchor_cut=cut,decision_only=True,path_count_bounds=True,
            solver_options={'external_solver':solver,'threads':1,'tolerance':1e-6,'time_limit':5})
        assert m.solve()==(opt<=k<=total),(seed,solver,k,opt,m.solve_statistics)
        assert m.solve_statistics['split_model_status'] in ('kOptimal','kInfeasible')
        if m.is_solved():assert m.is_valid_solution()

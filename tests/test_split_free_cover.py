"""Independent residual oracle and both-solvers checks of split-free cover."""
import time

import networkx as nx
import pytest

from flowpaths.stdag import stDAG
from flowpaths.utils.splitfreecover import mandatory_free_cover_bound
from flowpaths.utils.splitweights import SplitMFDWModel, one_crossing_cuts
from test_cut_anchored_split import graph, oracle


@pytest.mark.parametrize('seed', range(300))
def test_free_cover_against_independent_residual_oracle(seed):
    G = graph(seed)
    opt = oracle(G)
    total = sum(d['flow'] for u, v, d in G.edges(data=True) if not G.in_degree(u))
    for k in range(total + 1):
        result = mandatory_free_cover_bound(G, k)
        if result['status'] == 'infeasible':
            assert k < opt, (seed, k, opt, result)
            cert = result['certificate']
            if cert['kind'] == 'mandatory_free':
                assert len(cert['antichain']) > 2 * (k - len(cert['anchor']))
                live = G.copy()
                live.remove_edges_from(e for e in G.edges() if not G.edges[e]['flow'])
                for i, e in enumerate(cert['antichain']):
                    for a in cert['antichain'][i + 1:]:
                        assert not nx.has_path(live, e[1], a[0])
                        assert not nx.has_path(live, a[1], e[0])


@pytest.mark.parametrize('solver', ['highs', 'gurobi'])
def test_nontrivial_exclusions_with_each_native_solver(solver):
    checked = 0
    for seed in range(300):
        G = graph(seed)
        H = stDAG(G)
        flows = {e: G.edges[e]['flow'] for e in G.edges()}
        _, V, C = one_crossing_cuts(H, flows, with_edges=True)[0]
        total = sum(d['flow'] for u, v, d in G.edges(data=True) if not G.in_degree(u))
        for k in range(sum(V.values()), total):
            result = mandatory_free_cover_bound(G, k)
            if result['status'] != 'infeasible':
                continue
            # Native exact model does not receive the proposed bound or rows.
            model = SplitMFDWModel(G, 'flow', V, k, stG=H, decision_only=True,
                solver_options={'external_solver': solver, 'threads': 1,
                                'tolerance': 1e-6, 'time_limit': 5})
            assert not model.solve()
            assert model.solve_statistics['split_model_status'] == 'kInfeasible'
            checked += 1
    assert checked >= 20


def test_limits_only_omit_deductions_and_scope_rejection():
    G = graph(2)
    assert mandatory_free_cover_bound(G, 0, deadline=time.perf_counter() - 1)['status'] == 'unknown'
    assert mandatory_free_cover_bound(G, 100, max_bitset_sum=0)['status'] == 'unknown'
    bad = nx.DiGraph(); bad.add_edge(0, 1, flow=2); bad.add_edge(1, 2, flow=3)
    with pytest.raises(ValueError, match='conserved'):
        mandatory_free_cover_bound(bad, 1)
    bad = nx.DiGraph(); bad.add_edge(0, 1, flow=1); bad.add_edge(1, 0, flow=1)
    with pytest.raises(ValueError, match='acyclic'):
        mandatory_free_cover_bound(bad, 1)


@pytest.mark.parametrize('solver', ['highs', 'gurobi'])
@pytest.mark.parametrize('seed', range(24))
@pytest.mark.parametrize('labeled', [False, True])
def test_subset_cover_rows_match_independent_oracle(seed, solver, labeled):
    G = graph(seed)
    opt = oracle(G)
    H = stDAG(G)
    flows = {e: G.edges[e]['flow'] for e in G.edges()}
    _, V, C = one_crossing_cuts(H, flows, with_edges=True)[0]
    C = [e for e in C if flows.get(e, 0) > 0]
    total = sum(d['flow'] for u, v, d in G.edges(data=True) if not G.in_degree(u))
    for k in sorted({sum(V.values()), max(sum(V.values()), opt-1), opt, total}):
        model = SplitMFDWModel(G, 'flow', V, k, stG=H, anchor_cut=C,
            singleton_subset_covers=True, label_mandatory_free=labeled, decision_only=True,
            solver_options={'external_solver': solver, 'threads': 1,
                            'tolerance': 1e-6, 'time_limit': 5})
        solved = model.solve()
        assert model.solve_statistics['split_model_status'] in ('kOptimal', 'kInfeasible')
        assert solved == (opt <= k <= total), (seed, solver, k, opt)
        if solved:
            assert model.is_valid_solution()


@pytest.mark.parametrize('solver', ['highs', 'gurobi'])
def test_subset_cover_rows_disconnected_and_ignored(solver):
    G = nx.DiGraph()
    for prefix in ('a', 'b'):
        G.add_edge(prefix+'0', prefix+'1', flow=3)
        G.add_edge(prefix+'1', prefix+'2', flow=999)
    from collections import Counter
    for k in (2, 3, 4):
        model = SplitMFDWModel(G, 'flow', Counter({3: 2}), k,
            edges_to_ignore=[('a1', 'a2'), ('b1', 'b2')],
            anchor_cut=[('a0', 'a1'), ('b0', 'b1')], singleton_subset_covers=True,
            decision_only=True,
            solver_options={'external_solver': solver, 'threads': 1,
                            'tolerance': 1e-6, 'time_limit': 5})
        assert model.solve()
        assert model.is_valid_solution()


def test_free_cover_rows_preserve_known_canonical_decompositions():
    import random
    from flowpaths.utils.splitfreecover import _anchor_free_cover
    for seed in range(200):
        rng = random.Random(9173 + seed)
        G = nx.DiGraph()
        paths = []
        for _ in range(rng.randint(1, 7)):
            p = ['0'] + [str(v) for v in range(1, 5) if rng.random() < .5] + ['5']
            w = rng.randint(1, 4)
            edges = set(zip(p, p[1:]))
            paths.append(edges)
            for e in edges:
                if not G.has_edge(*e):
                    G.add_edge(*e, flow=0)
                G.edges[e]['flow'] += w
        if not G.has_edge('0', '5'):
            G.add_edge('0', '5', flow=0)
        H = stDAG(G)
        flows = {e: G.edges[e]['flow'] for e in G.edges()}
        for _, _, C in one_crossing_cuts(H, flows, with_edges=True):
            C = [e for e in C if flows.get(e, 0) > 0]
            groups = {e: [i for i, p in enumerate(paths) if e in p] for e in C}
            assert sum(len(g) for g in groups.values()) == len(paths)
            free = {i for group in groups.values() if len(group) >= 2 for i in group}
            mandatory, width, antichain = _anchor_free_cover(H, flows, C, with_antichain=True)
            assert width <= len(free)
            assert len(antichain) == width
            choices = [{i for i in free if e in paths[i]} for e in antichain]
            assert all(choices)
            assert sum(len(c) for c in choices) == len(set().union(*choices))
            assert all(any(e in paths[i] for i in free) for e in mandatory)


@pytest.mark.parametrize('solver', ['highs', 'gurobi'])
@pytest.mark.parametrize('labeled', [False, True])
def test_nontrivial_subset_cover_across_ignored_edge(solver, labeled):
    from collections import Counter
    G = nx.DiGraph()
    for u, v, f in [('s','a',5),('s','b',6),('a','m',5),('b','m',6),
                    ('m','n',999),('n','c',3),('n','d',8),('c','t',3),('d','t',8)]:
        G.add_edge(u, v, flow=f)
    for k in (2, 3, 4):
        model = SplitMFDWModel(G, 'flow', Counter({5:1,6:1}), k,
            edges_to_ignore=[('m','n')], anchor_cut=[('s','a'),('s','b')],
            singleton_subset_covers=True, label_mandatory_free=labeled, decision_only=True,
            solver_options={'external_solver': solver, 'threads': 1,
                            'tolerance': 1e-6, 'time_limit': 5})
        assert model.solve() == (k >= 3)
        assert model.solve_statistics['split_model_required_free_width'] == 2
        if k >= 3:
            assert model.is_valid_solution()


@pytest.mark.parametrize('solver', ['highs', 'gurobi'])
def test_explicit_positive_deficit_certificate(solver):
    # Two serial three-way cuts: no outgoing value is a subset sum of
    # {5, 7, 11}. Three incomparable edges therefore require three free
    # paths, exceeding 2j=2 at k=4, although the graph's width is only 3.
    G = nx.DiGraph()
    for i, weight in enumerate((5, 7, 11)):
        G.add_edge('0', str(i + 1), flow=weight)
        G.add_edge(str(i + 1), '4', flow=weight)
    for i, weight in enumerate((6, 8, 9)):
        G.add_edge('4', str(i + 5), flow=weight)
        G.add_edge(str(i + 5), '8', flow=weight)
    assert oracle(G) == 5
    result = mandatory_free_cover_bound(G, 4)
    assert result['status'] == 'infeasible'
    assert result['certificate']['required_free'] == 3
    assert result['certificate']['free_capacity'] == 2
    assert mandatory_free_cover_bound(G, 5)['status'] == 'unknown'
    H = stDAG(G)
    flows = {e: G.edges[e]['flow'] for e in G.edges()}
    _, V, _ = one_crossing_cuts(H, flows, with_edges=True)[0]
    for k in (4, 5):
        # Independent native check: no proposed cover or label rows.
        model = SplitMFDWModel(G, 'flow', V, k, stG=H, decision_only=True,
            solver_options={'external_solver': solver, 'threads': 1,
                            'tolerance': 1e-6, 'time_limit': 5})
        assert model.solve() == (k == 5)
        assert model.solve_statistics['split_model_status'] == (
            'kOptimal' if k == 5 else 'kInfeasible')
        if k == 5:
            assert model.is_valid_solution()

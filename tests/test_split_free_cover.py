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

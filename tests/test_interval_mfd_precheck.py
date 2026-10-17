"""Opt-in integration checks with independent small decomposition oracles."""
import copy
from functools import lru_cache
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import safetypropagation as sp


def real_witness():
    # Frozen small SEA instance: no native solver is needed to check dispatch.
    rows = [(0,9,12458),(0,2,13999),(0,6,16),(0,5,363),(0,1,12),(0,7,776),(0,8,20),
            (9,10,12458),(2,12,13),(2,14,13997),(2,15,1),(6,7,379),(5,6,363),(1,2,12),
            (7,8,1155),(8,11,1175),(12,13,16),(12,14,13266),(12,15,1),(14,15,27641),
            (15,17,15190),(15,16,20),(15,22,12434),(11,14,362),(11,15,1),(11,12,13270),
            (10,11,12458),(13,14,16),(17,18,15210),(16,17,20),(18,19,816),(18,22,14394),
            (19,20,800),(19,22,16),(20,22,800)]
    graph = nx.DiGraph()
    for u,v,f in rows:
        graph.add_edge(str(u),str(v),flow=f)
    constraints = [[(0,9),(9,10),(10,11),(11,12),(12,14),(14,15)],
                   [(0,2),(2,14),(14,15),(15,17),(17,18)],
                   [(0,2),(2,15),(15,17),(17,18)]]
    return graph, [[tuple(map(str,e)) for e in p] for p in constraints]


def test_opt_in_new_infeasibility_does_not_pad_pool_anchors():
    graph,constraints = real_witness()
    model = fp.MinFlowDecomp(graph,'flow',weight_type=int,subpath_constraints=constraints,
        optimization_options=dict(mode='auto',optimize_with_greedy=False,optimize_with_component_split=False,
                                  optimize_with_coverage_propagation=True,optimize_with_private_edge_bounds=True),
        solver_options=dict(threads=1,tolerance=1e-6))
    assert not sp.mfd_k_is_infeasible(model,10)
    pool = model._propagation_pool_model
    anchors = copy.deepcopy(pool.paths_to_fix)
    model.optimization_options['optimize_with_interval_precheck'] = True
    assert sp.mfd_k_is_infeasible(model,10)
    assert not sp.mfd_k_is_infeasible(model,11)
    assert pool.paths_to_fix == anchors and all(anchors)
    assert model._bounds_statistics['interval_skipped_k'] == [10]


def exact_count_oracle(graph, required):
    edges = list(graph.edges)
    paths = [tuple(edges.index(e) for e in zip(p,p[1:])) for p in nx.all_simple_paths(graph,'0','4')]
    required = set(edges.index(e) for e in required)
    @lru_cache(None)
    def minimum(residual, covered):
        if not any(residual):
            return 0 if covered else 10**6
        pivot = next(e for e,f in enumerate(residual) if f)
        result = 10**6
        for path in paths:
            if pivot not in path or not all(residual[e] for e in path):
                continue
            for weight in range(1,min(residual[e] for e in path)+1):
                nxt = list(residual)
                for e in path:
                    nxt[e] -= weight
                result = min(result,1+minimum(tuple(nxt),covered or required.issubset(path)))
        return result
    return minimum(tuple(graph.edges[e]['flow'] for e in edges),False)


@pytest.mark.parametrize('solver',['highs','gurobi'])
def test_mfd_opt_in_preserves_independently_enumerated_optima(solver):
    rng = random.Random(2026101712)
    for _ in range(12):
        graph = nx.DiGraph()
        samples = []
        for j in range(3):
            path = ['0']+[str(v) for v in range(1,4) if rng.random()<.55]+['4']
            weight = rng.randint(1,2)
            samples.append(list(zip(path,path[1:])))
            for e in samples[-1]:
                if not graph.has_edge(*e):graph.add_edge(*e,flow=0)
                graph.edges[e]['flow'] += weight
        expected = exact_count_oracle(graph,samples[0])
        model = fp.MinFlowDecomp(graph,'flow',weight_type=int,subpath_constraints=[samples[0]],
            optimization_options=dict(optimize_with_interval_precheck=True,optimize_with_coverage_propagation=True,
                optimize_with_private_edge_bounds=True,optimize_with_greedy=False,optimize_with_mfdw=False),
            solver_options=dict(external_solver=solver,threads=1,tolerance=1e-6,time_limit=10))
        assert model.solve() and model.is_valid_solution()
        assert model.get_objective_value() == expected


@pytest.mark.parametrize('weight_type,observation',[(float,2),(int,1.5)])
def test_unsupported_numeric_contract_is_not_rounded_into_a_certificate(weight_type,observation):
    graph = nx.DiGraph()
    graph.add_edge('s','t',flow=observation)
    model = fp.MinFlowDecomp(graph,'flow',weight_type=weight_type,
        optimization_options=dict(optimize_with_interval_precheck=True,optimize_with_greedy=False),
        solver_options=dict(threads=1,tolerance=1e-6))
    assert not sp.mfd_k_is_infeasible(model,1)
    assert model._bounds_statistics['interval_precheck'][0]['status'] == 'unsupported'

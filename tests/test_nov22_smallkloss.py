"""Path-enumeration oracles independent of the small-k state/weight DP."""
from collections import Counter
import itertools
import math
import os
import random
import time

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils.smallkloss import solve_l1, solve_one_squared


def graph(seed, fractional=False):
    rng = random.Random(seed)
    g = nx.DiGraph()
    for u in range(5):
        for v in range(u + 1, 5):
            if rng.random() < .5:
                g.add_edge(str(u), str(v), flow=rng.randrange(6) + (rng.choice([0, .25, .5]) if fractional else 0))
    if not g.number_of_edges():
        g.add_edge('0', '4', flow=2)
    return g


def all_paths(g):
    sources = [v for v in g if not g.in_degree(v) and g.out_degree(v)]
    sinks = [v for v in g if not g.out_degree(v) and g.in_degree(v)]
    return [p for s in sources for t in sinks for p in nx.all_simple_paths(g, s, t)]


def replay(g, paths, weights, squared=False, ignored=(), scaling=None):
    scaling = scaling or {}
    explained = Counter()
    for path, weight in zip(paths, weights):
        assert weight >= 0 and len(path) > 1
        assert not g.in_degree(path[0]) and not g.out_degree(path[-1])
        for e in zip(path, path[1:]):
            assert g.has_edge(*e)
            explained[e] += weight
    return sum(scaling.get(e, 1) * abs(g.edges[e]['flow'] - explained[e]) ** (2 if squared else 1)
               for e in g.edges if e not in ignored)


@pytest.mark.parametrize('seed', range(80))
@pytest.mark.parametrize('fractional', [False, True])
def test_integer_paths_and_weights_exhaustive(seed, fractional):
    g = graph(seed, fractional)
    paths = all_paths(g)
    weights = range(math.ceil(max(d['flow'] for _, _, d in g.edges(data=True))) + 1)
    ignored = [list(g.edges)[-1]] if seed % 4 == 0 else []
    scaling = {list(g.edges)[0]: .5} if seed % 3 == 0 else {}
    for k in (1, 2):
        expected = min(replay(g, ps, ws, ignored=ignored, scaling=scaling)
                       for ps in itertools.combinations_with_replacement(paths, k)
                       for ws in itertools.product(weights, repeat=k))
        actual = solve_l1(g, k, ignored=ignored, scaling=scaling, batch_size=7)
        assert actual.objective == pytest.approx(expected, abs=1e-8)
        assert replay(g, actual.paths, actual.weights, ignored=ignored, scaling=scaling) == pytest.approx(expected, abs=1e-8)
    expected = min(replay(g, [p], [w], squared=True, ignored=ignored) for p in paths for w in weights)
    actual = solve_one_squared(g, ignored=ignored)
    assert actual.objective == pytest.approx(expected, abs=1e-8)
    assert replay(g, actual.paths, actual.weights, squared=True, ignored=ignored) == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize('seed', range(40))
def test_real_squared_path_enumeration(seed):
    g = graph(seed, True)
    expected = math.inf
    for path in all_paths(g):
        mean = sum(g.edges[e]['flow'] for e in zip(path, path[1:])) / (len(path) - 1)
        expected = min(expected, replay(g, [path], [mean], squared=True))
    actual = solve_one_squared(g, integer_weights=False)
    assert actual.objective == pytest.approx(expected, abs=1e-8)
    assert replay(g, actual.paths, actual.weights, squared=True) == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize('solver', os.environ.get('AUDIT_SOLVERS', 'highs').split(','))
@pytest.mark.parametrize('seed', range(16))
@pytest.mark.parametrize('integer', [False, True])
def test_native_l1(seed, solver, integer):
    g = graph(1000 + seed, True)
    for k in (1, 2):
        answer = solve_l1(g, k, integer_weights=integer)
        native = fp.kLeastAbsErrors(g, 'flow', k=k, weight_type=int if integer else float,
                    solver_options=dict(external_solver=solver, tolerance=1e-6, threads=1, time_limit=20),
                    optimization_options={'mode': 'auto'})
        assert native.solve() and native.is_valid_solution()
        assert answer.objective == pytest.approx(native.get_objective_value(), abs=1e-5)
        assert replay(g, answer.paths, answer.weights) == pytest.approx(answer.objective, abs=1e-8)


@pytest.mark.parametrize('solver', os.environ.get('AUDIT_SOLVERS', 'highs').split(','))
@pytest.mark.parametrize('seed', range(12))
def test_native_squared_integer_lattice(seed, solver):
    g = graph(2000 + seed)
    answer = solve_one_squared(g)
    upper = math.ceil(max(d['flow'] for _, _, d in g.edges(data=True)))
    # On integral residuals, tangents at every integer attain the exact square.
    # This makes the HiGHS MILP comparison exact, unlike the default coarse grid.
    native = fp.kLeastSquares(g, 'flow', k=1, weight_type=int,
                least_squares_breakpoints=list(range(-upper, upper + 1)),
                solver_options=dict(external_solver=solver, tolerance=1e-6, threads=1, time_limit=20),
                optimization_options={'mode': 'auto'})
    assert native.solve() and native.is_valid_solution()
    assert answer.objective == pytest.approx(native.get_objective_value(), abs=1e-5)


def test_scope_and_deadlines():
    g = graph(12)
    for solve in (solve_l1, solve_one_squared):
        with pytest.raises(TimeoutError):
            solve(g, deadline=time.perf_counter() - 1)
        cyclic = nx.DiGraph([('a', 'b'), ('b', 'a')])
        nx.set_edge_attributes(cyclic, 1, 'flow')
        with pytest.raises(ValueError):
            solve(cyclic)
    with pytest.raises(ValueError):
        solve_one_squared(g, scaling={next(iter(g.edges)): .5})
    with pytest.raises(ValueError):
        solve_l1(g, 3)


def test_overlap_and_zero_weight_padding():
    g = nx.DiGraph()
    for u, v, f in [('s', 'a', 4), ('s', 'b', 7), ('a', 'c', 4), ('b', 'c', 7), ('c', 't', 11)]:
        g.add_edge(u, v, flow=f)
    answer = solve_l1(g, 2)
    assert answer.objective == 0
    assert sorted(answer.weights) == [4, 7]
    assert replay(g, answer.paths, answer.weights) == 0
    chain = nx.DiGraph()
    chain.add_edge('s', 't', flow=5)
    answer = solve_l1(chain, 2)
    assert answer.objective == 0 and sum(answer.weights) == 5


@pytest.mark.parametrize('seed', range(40))
def test_negative_residuals_and_convex_bound(seed):
    g = graph(3000 + seed)
    for _, _, data in g.edges(data=True):
        data['flow'] -= 3
    upper = max(0, math.ceil(max(d['flow'] for _, _, d in g.edges(data=True))))
    expected = min(replay(g, paths, weights)
                   for paths in itertools.combinations_with_replacement(all_paths(g), 2)
                   for weights in itertools.product(range(upper + 1), repeat=2))
    for prune in (True, False):
        answer = solve_l1(g, 2, prune_weight_pairs=prune)
        assert answer.objective == expected
        assert replay(g, answer.paths, answer.weights) == expected


def test_mandatory_overlap_bound_can_avoid_product_graph():
    g = nx.DiGraph()
    for i, f in enumerate([7, 11, 17]):
        g.add_edge(str(i), str(i + 1), flow=f)
    answer = solve_l1(g, 2)
    assert answer.objective == 10
    assert answer.statistics['mandatory_overlap_edges'] == 3
    assert answer.statistics['evaluated_candidates'] == 0
    assert replay(g, answer.paths, answer.weights) == 10


def test_ignored_iterator_survives_component_factorization():
    g = nx.DiGraph()
    for u, v, f in [('a', 'b', 10), ('c', 'd', 3), ('e', 'f', 2)]:
        g.add_edge(u, v, flow=f)
    # Two routes exactly fit the only counted observations, 3 and 2.
    answer = solve_l1(g, 2, ignored=iter([('a', 'b')]))
    assert answer.objective == 0
    assert replay(g, answer.paths, answer.weights, ignored=[('a', 'b')]) == 0


@pytest.mark.parametrize('offset', [10**9, 10**18])
@pytest.mark.parametrize('fraction', [0, .25])
def test_squared_comparisons_do_not_cancel(offset, fraction):
    from fractions import Fraction
    g = nx.DiGraph()
    values = [Fraction(offset) + Fraction(fraction), Fraction(offset), Fraction(offset + 2)]
    for i, value in enumerate(values):
        g.add_edge(str(i), str(i+1), flow=value)
    for integer in (False, True):
        answer = solve_one_squared(g, integer_weights=integer)
        if integer:
            # Independent direct residual summation around the mean, not C+Lw²-2Bw.
            expected = min((sum((f-w)**2 for f in values), w) for w in range(offset-1, offset+4))
            assert answer.objective == expected[0]
            assert answer.weights == [expected[1]]
        else:
            mean = sum(values)/len(values)
            assert answer.objective == sum((f-mean)**2 for f in values)


def test_l1_large_signed_and_fractional_observations_exact():
    from fractions import Fraction as F
    g=nx.DiGraph()
    # A huge negative observation contributes a constant. The exact residual
    # oracle must retain the sub-unit difference deciding the positive route.
    g.add_edge('x','y',flow=-10**18)
    g.add_edge('s','a',flow=F(5,4))
    g.add_edge('s','b',flow=F(7,4))
    for integer in (False, True):
        answer=solve_l1(g,1,integer_weights=integer)
        weights=range(4) if integer else [F(0),F(5,4),F(7,4)]
        expected=min(sum(abs(data['flow']-(w if edge in list(zip(path,path[1:])) else 0))
                         for *edge_list,data in g.edges(data=True) for edge in [tuple(edge_list)])
                     for path in all_paths(g) for w in weights)
        assert answer.objective==expected


@pytest.mark.parametrize('seed', range(12))
def test_rational_signed_l1_grid_oracle(seed):
    from fractions import Fraction as F
    rng=random.Random(seed)
    g=nx.DiGraph()
    for edge in [('s','a'),('a','t'),('s','b'),('b','t')]:
        g.add_edge(*edge,flow=F(rng.randrange(-4,9),4))
    g.add_edge('negative','constant',flow=-10**18)
    scaling={edge:F(rng.randrange(1,4),3) for edge in g.edges}
    paths=all_paths(g)
    weights=[F(i,4) for i in range(9)]
    expected=min(sum(scaling[e]*abs(g.edges[e]['flow']-sum(w for p,w in zip(ps,ws) if e in list(zip(p,p[1:]))))
                     for e in g.edges)
                 for ps in itertools.combinations_with_replacement(paths,2)
                 for ws in itertools.product(weights,repeat=2))
    for split in [False,True]:
        actual=solve_l1(g,2,integer_weights=False,scaling=scaling,split_components=split)
        assert actual.objective==expected


def test_huge_zero_cost_coefficient_never_casts_to_int64():
    g=nx.DiGraph();g.add_edge('s','t',flow=0)
    answer=solve_l1(g,2,scaling={('s','t'):10**30})
    assert answer.objective==0 and answer.weights==[0,0]



def test_batch_memory_bound_includes_edge_costs_and_lower_bound_pass(monkeypatch):
    from flowpaths.utils import smallkloss as module
    g=graph(1,fractional=True)
    reference=module.solve_l1(g,2)
    calls=[];original=module._fixed_l1
    def checked(nodes,outgoing,f,c,weights,k,**kwargs):
        states=len(kwargs['product'][0]) if kwargs.get('product') else len(nodes)
        calls.append(max(states,len(f))*len(weights))
        return original(nodes,outgoing,f,c,weights,k,**kwargs)
    monkeypatch.setattr(module,'MAX_BATCH_CELLS',50)
    monkeypatch.setattr(module,'_fixed_l1',checked)
    actual=module.solve_l1(g,2,batch_size=100000,prune_weight_pairs=True)
    assert calls and max(calls)<=50
    assert actual.objective==reference.objective

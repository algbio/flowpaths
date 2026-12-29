"""
Tests of the route-exchange decomposition of MinFlowDecomp (`optimize_with_affine_decomposition`,
flowpaths/utils/affinemfd.py): certified decompositions against brute force, the gate, the fallbacks (never a wrong
answer), and the same optimum with the option on, off and by default, with HiGHS and Gurobi.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
import random
import time

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import affinemfd

from test_contraction import random_graph, random_subpaths, gurobi_available

@pytest.fixture(autouse=True)
def _extended_mode(monkeypatch):
    """These tests are about optimizations that are only in the mode "extended" with CP-SAT and Gurobi."""
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")


SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])


def graph_of(weighted):
    g = nx.DiGraph()
    for p, w in weighted:
        for u, v in zip(p, p[1:]):
            g.add_edge(u, v, flow=g.get_edge_data(u, v, {}).get('flow', 0) + w)
    return g


def replay(g, sol, constraints=()):
    explained = Counter()
    for p, w in zip(sol['paths'], sol['weights']):
        assert w > 0 and int(w) == w and not g.in_degree(p[0]) and not g.out_degree(p[-1])
        for edge in zip(p, p[1:]):
            explained[edge] += w
    assert explained == Counter({e: g.edges[e]['flow'] for e in g.edges if g.edges[e]['flow'] > 0})
    for c in constraints:
        assert any(set(c) <= set(zip(p, p[1:])) for p in sol['paths'])


def brute_force(g, constraints=()):
    """The minimum number of paths of an integer decomposition of g (each constraint inside some path), by search."""
    edges = list(g.edges)
    sources = [v for v in g if not g.in_degree(v)]
    sinks = [v for v in g if not g.out_degree(v)]
    paths = [tuple(edges.index(e) for e in zip(p, p[1:])) for s in sources for t in sinks
             for p in nx.all_simple_paths(g, s, t)]
    required = [frozenset(edges.index(tuple(e)) for e in c) for c in constraints]

    @lru_cache(None)
    def visit(residual, covered):
        if not any(residual):
            return 0 if all(covered) else 10 ** 6
        positive = [e for e, f in enumerate(residual) if f]
        choices = {e: [p for p in paths if e in p and all(residual[a] for a in p)] for e in positive}
        pivot = min(positive, key=lambda e: len(choices[e]))
        answer = 10 ** 6
        for p in choices[pivot]:
            new_covered = tuple(c or r <= set(p) for c, r in zip(covered, required))
            for w in range(1, min(residual[e] for e in p) + 1):
                new = list(residual)
                for e in p:
                    new[e] -= w
                answer = min(answer, 1 + visit(tuple(new), new_covered))
        return answer
    return visit(tuple(g.edges[e]['flow'] for e in edges), tuple(False for _ in required))


def mfd(g, solver="highs", option=True, constraints=(), **opts):
    options = {"optimize_with_affine_decomposition": option, "optimize_with_component_split": False}
    options.update(opts)
    return fp.MinFlowDecomp(g, 'flow', weight_type=int, subpath_constraints=list(constraints),
                            optimization_options=options,
                            solver_options={'external_solver': solver, 'time_limit': 30, 'threads': 1})


@pytest.mark.parametrize('nleft,nright', [(2, 2), (2, 3), (3, 3)])
@pytest.mark.parametrize('seed', range(8))
def test_hub_routes_against_brute_force(nleft, nright, seed):
    rng = random.Random(seed)
    routes = [('s', f'a{i}', 'hub', f'b{j}', 't') for i, j in product(range(nleft), range(nright))]
    chosen = [(p, 1) for p in rng.sample(routes, max(nleft, nright))] + [(rng.choice(routes), rng.randint(1, 2))]
    g = graph_of(chosen)
    required = [list(zip(chosen[0][0], chosen[0][0][1:]))]
    for constraints in ([], required):
        model = mfd(g, constraints=constraints)
        assert model.solve() and model.is_valid_solution()
        assert model.get_objective_value() == brute_force(g, constraints)
        replay(g, model.get_solution(), constraints)
        status = model.solve_statistics.get('affine_status')
        if (nleft, nright) == (2, 2):
            # dimension 1: always solved arithmetically
            assert status == 'certified'
        if status == 'certified':
            assert model.solve_statistics.get('upper_bound_accepted') is None


def test_certified_count_on_hub_routes():
    certified = 0
    for seed in range(8):
        rng = random.Random(seed)
        routes = [('s', f'a{i}', 'hub', f'b{j}', 't') for i, j in product(range(2), range(3))]
        g = graph_of([(p, rng.randint(1, 3)) for p in rng.sample(routes, 4)])
        model = mfd(g)
        assert model.solve()
        certified += model.solve_statistics.get('affine_status') == 'certified'
    assert certified >= 6


def test_zero_edges_and_multiple_terminals():
    g = graph_of([(('a', 'hub', 't'), 2), (('b', 'hub', 'u'), 3)])
    g.add_edge('a', 'z', flow=0)
    g.add_edge('z', 't', flow=0)
    model = mfd(g)
    assert model.solve() and model.solve_statistics['affine_status'] == 'certified'
    assert model.get_objective_value() == 2
    replay(g, model.get_solution())


def test_unsupported_or_undecided_falls_back():
    g = graph_of([(('one', 'two', 'three'), 2)])
    for opts, extra in [({'affine_time_limit': 0}, {}), ({'affine_max_paths': 0}, {})]:
        model = mfd(g, **opts)
        assert model.solve() and model.get_objective_value() == 1
        assert model.solve_statistics.get('affine_status') != 'certified'
    # minimum weight 0: out of the gate
    model = fp.MinFlowDecomp(g, 'flow', weight_type=int, subpath_constraints=[[('one', 'two')]],
                             subpath_constraints_min_weight=0,
                             optimization_options={'optimize_with_affine_decomposition': True})
    assert model.solve() and model.get_objective_value() == 1
    assert model.solve_statistics['affine_decomposition'].startswith('off')


def test_expired_deadline_returns_none():
    g = graph_of([((0, 1, 3, 4), 2), ((0, 2, 3, 5), 4)])
    stats = {}
    assert affinemfd.decompose(g, 'flow', [], 100, time.perf_counter() - 1, stats) is None
    assert stats['affine_status'] == 'time limit'
    assert affinemfd.decompose(g, 'flow', [], 100, time.perf_counter() + 10, stats) is not None


def test_unconserved_or_fractional_flow_is_out_of_scope():
    g = graph_of([(('s', 'a', 't'), 2)])
    g.edges['a', 't']['flow'] = 3
    assert affinemfd.decompose(g, 'flow', [], 100, time.perf_counter() + 10, {}) is None
    g.edges['a', 't']['flow'] = 2.5
    assert affinemfd.decompose(g, 'flow', [], 100, time.perf_counter() + 10, {}) is None


def test_ten_independent_exchanges_explicit():
    # Ten disjoint two-by-two junctions between common terminals: dimension 10 (above the default gate of 8), each
    # block of dimension 1
    paths = [(("s", f"a{i}.{j}", f"v{i}", f"b{i}.{j}", "t"), 2) for i in range(10) for j in range(2)]
    graph = graph_of(paths)
    default = mfd(graph, option=None)
    assert default.solve() and default.get_objective_value() == 20
    assert default.solve_statistics["affine_decomposition"] == "off: too many routes or exchanges"
    model = mfd(graph)
    assert model.solve() and model.get_objective_value() == 20
    assert model.solve_statistics["affine_dimension"] == 10
    assert model.solve_statistics["affine_status"] == "certified"
    replay(graph, model.get_solution())


def test_default_keeps_separate_small_exchange_blocks():
    graph = graph_of([(("s", f"a{i}.{j}", f"v{i}", f"b{i}.{j}", "t"), 2) for i in range(4) for j in range(2)])
    model = mfd(graph, option=None)
    assert model.solve() and model.get_objective_value() == 8
    assert model.solve_statistics["affine_decomposition"] == "on"
    assert model.solve_statistics["affine_dimension"] == 4
    assert model.solve_statistics["affine_largest_local_dimension"] == 1
    assert model.solve_statistics["affine_status"] == "certified"
    replay(graph, model.get_solution())


@pytest.mark.parametrize("option", [None, True])
def test_local_exchange_block_is_skipped(monkeypatch, option):
    # three prefixes and three suffixes at v: local dimension (3 - 1)(3 - 1) = 4 > 2, one block beyond the arithmetic
    graph = graph_of([(("s", f"a{i}", "v", f"b{i}", "t"), 2) for i in range(3)])
    required = [[("a0", "v"), ("v", "b2")]]
    monkeypatch.setattr(affinemfd, "decompose", lambda *args: pytest.fail("unresolvable arithmetic attempt"))
    model = mfd(graph, option=option, constraints=required)
    assert model.solve() and model.get_objective_value() == 3
    assert model.solve_statistics["affine_decomposition"] == "off: a local exchange block of dimension > 2"
    assert model.solve_statistics["affine_largest_local_dimension"] == 4
    replay(graph, model.get_solution(), required)


def test_gates():
    g = graph_of([(('s', 'a', 'v', 'c', 't'), 3), (('s', 'b', 'v', 'd', 't'), 5), (('s', 'a', 'v', 'd', 't'), 2)])

    def decision(**kwargs):
        options = kwargs.pop("options", {})
        # (with CP-SAT, the option is off by default)
        model = fp.MinFlowDecomp(g, 'flow', optimization_options=options, solver_options={'external_solver': 'highs'}, **kwargs)
        model.solve()
        return model.solve_statistics.get("affine_decomposition")
    assert decision(weight_type=int) == "on"
    assert decision(weight_type=float) == "off: weight_type is not int"
    assert decision(weight_type=int, elements_to_ignore=[('s', 'a')]) == "off: ignored edges"
    assert decision(weight_type=int, options={"optimize_with_affine_decomposition": False}).endswith("= False")
    assert decision(weight_type=int, subpath_constraints=[[('s', 'a'), ('v', 'c')]]) == \
        "off: non-contiguous subpath constraints"
    assert decision(weight_type=int, subpath_constraints=[[('s', 'a')]], subpath_constraints_coverage=0.5) == \
        "off: partial coverage or minimum weight > 1"
    assert decision(weight_type=int, subpath_constraints=[[('s', 'a')]], subpath_constraints_min_weight=2) == \
        "off: partial coverage or minimum weight > 1"
    assert decision(weight_type=int, options={"affine_max_edges": 5}) == "off: too many edges"
    assert decision(weight_type=int, options={"affine_max_edges": 5, "optimize_with_affine_decomposition": True}) == "on"
    assert decision(weight_type=int, options={"affine_max_dimension": 0}) == "off: too many routes or exchanges"
    # node flows
    H = nx.DiGraph()
    H.add_node("x", flow=3)
    H.add_node("y", flow=3)
    H.add_edge("x", "y")
    model = fp.MinFlowDecomp(H, 'flow', flow_attr_origin="node", weight_type=int, solver_options={'external_solver': 'highs'})
    assert model.solve() and model.solve_statistics["affine_decomposition"] == "off: node flows"
    with pytest.raises(ValueError):
        fp.MinFlowDecomp(g, 'flow', weight_type=int,
                         optimization_options={"optimize_with_affine_decomposition": "yes"}).solve()


def test_certificate_check():
    g = graph_of([(('s', 'a', 't'), 2), (('s', 'b', 't'), 3)])
    good = {"paths": [['s', 'a', 't'], ['s', 'b', 't']], "weights": [2, 3]}
    assert affinemfd.AffineDecomposition(g, 'flow', good).is_solved()
    assert affinemfd.AffineDecomposition(g, 'flow', good, [[('s', 'b'), ('b', 't')]]).is_solved()
    assert not affinemfd.AffineDecomposition(g, 'flow', good, [[('s', 'b'), ('a', 't')]]).is_solved()
    assert not affinemfd.AffineDecomposition(g, 'flow', {"paths": good["paths"], "weights": [2, 2]}).is_solved()
    assert not affinemfd.AffineDecomposition(g, 'flow', {"paths": [['a', 't']], "weights": [2]}).is_solved()


def instances():
    for seed in range(30):
        G, paths, weights = random_graph(seed, max_weight=6)
        yield seed, G, []
        yield seed, G, random_subpaths(paths, seed, num=2)


@pytest.mark.parametrize("solver", SOLVERS)
def test_same_optimum_on_off_default(solver):
    certified = 0
    for seed, G, constraints in instances():
        objectives = []
        for option in (None, True, False):
            model = fp.MinFlowDecomp(G, 'flow', weight_type=int, subpath_constraints=constraints,
                                     optimization_options={"optimize_with_affine_decomposition": option},
                                     solver_options={'external_solver': solver, 'time_limit': 30, 'threads': 1})
            assert model.solve() and model.is_valid_solution()
            replay(G, model.get_solution(), constraints)
            objectives.append(model.get_objective_value())
            if option is not False:
                certified += model.solve_statistics.get("affine_status") == "certified"
        assert len(set(objectives)) == 1, (seed, constraints, objectives)
    assert certified >= 30


def test_small_instances_against_brute_force():
    tested = 0
    for seed in range(12):
        G, paths, weights = random_graph(seed, num_paths=3, max_weight=3)
        if G.number_of_edges() > 14:
            continue
        for constraints in ([], random_subpaths(paths, seed, num=1)):
            model = mfd(G, option=None, constraints=constraints)
            assert model.solve()
            assert model.get_objective_value() == brute_force(G, constraints), (seed, constraints)
            tested += 1
    assert tested >= 8


def test_option_values_by_identity():
    g = graph_of([(('s', 'a', 't'), 2)])
    with pytest.raises(ValueError):
        fp.MinFlowDecomp(g, 'flow', weight_type=int, optimization_options={"optimize_with_affine_decomposition": 1}).solve()

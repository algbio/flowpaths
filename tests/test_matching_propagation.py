"""Exact matching supports, realizable DAG propagation and full-model checks."""
import itertools
import random
import networkx as nx
import pytest
import flowpaths as fp
from flowpaths.utils.matchingpropagation import matching_support
from flowpaths.utils.safetypropagation import Reach, propagate


def test_matching_support_against_exhaustive_assignments():
    rnd = random.Random(20261017)
    for _ in range(500):
        n = rnd.randrange(1, 7)
        k = rnd.randrange(max(1, n - 1), n + 3)
        domains = [set(rnd.sample(range(k), rnd.randrange(min(k, 4) + 1))) for _ in range(n)]
        assignments = [a for a in itertools.product(*domains) if len(set(a)) == n]
        expected = [{a[i] for a in assignments} for i in range(n)] if assignments else None
        assert matching_support(domains) == expected


def hall_graph():
    G = nx.DiGraph()
    anchors = [(f'a{i}', f'b{i}') for i in range(3)]
    items = [(f'c{i}', f'd{i}') for i in range(3)]
    G.add_edges_from(anchors + items)
    for i, qs in enumerate([{0, 1}, {0, 1, 2}, {2}]):
        G.add_edges_from((f'b{i}', f'c{q}') for q in qs)
    return G, anchors, items


def test_hall_forces_realizable_item_beyond_singletons():
    G, anchors, items = hall_graph()
    reach = Reach(G)
    args = reach, [reach.mask([e]) for e in anchors], [reach.mask([e]) for e in items], 3
    before = propagate(*args)
    after = propagate(*args, matching=True)
    assert before.rule2 == 0 and after.rule2 == 1
    assert after.req[2] & reach.mask([items[2]])
    assert after.matching_deleted == 1 and after.matching_cliques <= 20
    paths = [[set(zip(p[:-1], p[1:])) for t in ('d0', 'd1', 'd2')
              for p in nx.all_simple_paths(G, f'a{i}', t)] for i in range(3)]
    covers = [x for x in itertools.product(*paths) if all(any(e in p for p in x) for e in items)]
    assert len(covers) == 2 and all(items[2] in x[2] for x in covers)


def test_free_layers_are_gated_and_no_edge_is_deleted_by_witness_alone():
    G, anchors, items = hall_graph()
    reach = Reach(G)
    args = reach, [reach.mask([e]) for e in anchors], [reach.mask([e]) for e in items], 4
    before, after = propagate(*args), propagate(*args, matching=True)
    assert after.matching_cliques == 0
    assert before.req == after.req and before.allowed == after.allowed


@pytest.mark.parametrize('weight_type', [int, float])
def test_full_models_same_objective(weight_type):
    rnd = random.Random(903)
    for _ in range(20):
        G = nx.DiGraph()
        G.add_edges_from((str(i), str(i + 1)) for i in range(5))
        G.add_edges_from((str(i), str(j)) for i in range(5) for j in range(i + 2, 6) if rnd.random() < .35)
        nx.set_edge_attributes(G, {e: rnd.randrange(1, 10) + (0.3 if weight_type is float else 0) for e in G.edges()}, 'flow')
        values = []
        for matching in (False, True):
            m = fp.kLeastAbsErrors(G, flow_attr='flow', k=max(1, fp.stDAG(G).get_width()), weight_type=weight_type,
                                  optimization_options={'mode': 'auto', 'optimize_with_component_split': False,
                                                        'optimize_with_coverage_propagation': True,
                                                        'optimize_with_matching_propagation': matching},
                                  solver_options={'threads': 1, 'time_limit': 5, 'tolerance': 1e-6})
            m.solve()
            assert m.is_solved() and m.is_valid_solution()
            values.append(m.get_objective_value())
        assert values[0] == pytest.approx(values[1], abs=1e-5)

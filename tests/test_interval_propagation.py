"""Independent exhaustive feasible-tuple oracle for integer propagation."""
import itertools
import random

import networkx as nx

from flowpaths.utils.intervalpropagation import propagate_intervals
from flowpaths.utils.safetypropagation import Reach


def compositions(total, count):
    if count == 1:
        yield (total,)
    else:
        for value in range(total + 1):
            for suffix in compositions(total - value, count - 1):
                yield (value,) + suffix


def test_every_feasible_labeled_decomposition_is_preserved():
    rng = random.Random(2026101709)
    feasible_tuples = 0
    infeasible_cases = 0
    for case in range(180):
        graph = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 4)])
        graph.add_edges_from((u, v) for u in range(4) for v in range(u + 2, 5)
                             if rng.random() < .22)
        reach = Reach(graph)
        paths = [reach.mask(zip(p, p[1:])) for p in nx.all_simple_paths(graph, 0, 4)]
        k = rng.randrange(1, 4)
        sample = rng.choices(paths, k=k)
        weights = [rng.randrange(3) for _ in range(k)]
        total = sum(weights)
        exact = {e: sum(w for p, w in zip(sample, weights) if p >> e & 1)
                 for e in range(reach.m)}
        if case % 4 == 0:
            edge = rng.randrange(reach.m)
            exact[edge] += 1
        required = [p & rng.getrandbits(reach.m) if rng.random() < .6 else 0 for p in sample]
        allowed = [reach.comparable(p) for p in required]
        lower, upper = [0] * k, [total] * k
        # Random sound domain restrictions, including asymmetric free labels.
        for j in range(k):
            if case % 3 == 0:
                upper[j] = weights[j]
            if case % 5 == 0:
                lower[j] = weights[j]
        result = propagate_intervals(reach, required, allowed, exact, lower, upper, total)
        count = 0
        domains = [[p for p in paths if p & req == req and p & ~a == 0]
                   for req, a in zip(required, allowed)]
        for ps in itertools.product(*domains):
            for ws in compositions(total, k):
                if any(not lower[j] <= ws[j] <= upper[j] for j in range(k)):
                    continue
                if any(sum(ws[j] for j in range(k) if ps[j] >> e & 1) != f
                       for e, f in exact.items()):
                    continue
                count += 1
                assert not result.infeasible, (case, ps, ws, result)
                for j in range(k):
                    assert ps[j] & result.required[j] == result.required[j]
                    assert ps[j] & ~result.allowed[j] == 0
                    assert result.lower[j] <= ws[j] <= result.upper[j]
        feasible_tuples += count
        infeasible_cases += count == 0
    assert feasible_tuples > 100 and infeasible_cases > 20


def test_residual_capacity_forces_an_incidence_without_a_private_edge():
    graph = nx.DiGraph([(0, 1), (1, 3), (0, 2), (2, 3)])
    reach = Reach(graph)
    edge = reach.edge_index[0, 1]
    # All three layers may cover e. The other two together can supply only 4.
    result = propagate_intervals(reach, [0] * 3, [reach.full] * 3,
                                 {edge: 5}, [0] * 3, [4, 2, 2])
    assert not result.infeasible
    assert result.required[0] & (1 << edge)
    assert result.lower[0] >= 1


def test_zero_weight_structural_paths_are_not_forbidden():
    graph = nx.DiGraph([(0, 1), (1, 2)])
    reach = Reach(graph)
    result = propagate_intervals(reach, [reach.full], [reach.full], {0: 0, 1: 0}, [0], [5], 0)
    assert not result.infeasible and result.lower == result.upper == [0]

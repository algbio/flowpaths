"""Independent exhaustive path-cover and domain checks for the prior Hall code."""
import itertools
import random

import networkx as nx

from flowpaths.utils.matchingpropagation import matching_support
from flowpaths.utils.safetypropagation import Reach, propagate


def test_exhaustive_domains_four_values_up_to_three_items():
    subsets = [{j for j in range(4) if bits >> j & 1} for bits in range(16)]
    for n in range(1, 4):
        for domains in itertools.product(subsets, repeat=n):
            valid = [xs for xs in itertools.permutations(range(4), n)
                     if all(x in d for x, d in zip(xs, domains))]
            expected = [{xs[i] for xs in valid} for i in range(n)] if valid else None
            assert matching_support(domains) == expected


def test_all_realizable_path_covers_preserved():
    rng = random.Random(2026101710)
    feasible_count = 0
    for _ in range(240):
        graph = nx.DiGraph()
        graph.add_nodes_from(range(7))
        graph.add_edges_from((u, v) for u in range(6) for v in range(u + 1, 7)
                             if rng.random() < .34)
        if not nx.has_path(graph, 0, 6):
            continue
        reach = Reach(graph)
        paths = [reach.mask(zip(p, p[1:])) for p in nx.all_simple_paths(graph, 0, 6)]
        covered = 0
        for p in paths:
            covered |= p
        edges = [1 << e for e in range(reach.m) if covered >> e & 1]
        rng.shuffle(edges)
        anchors = []
        for edge in edges:
            if all(edge & ~reach.comparable(a) for a in anchors):
                anchors.append(edge)
                if len(anchors) == 3:
                    break
        items = [p & rng.getrandbits(reach.m) for p in rng.choices(paths, k=5)]
        items = [p for p in items if p]
        result = propagate(reach, anchors, items, len(anchors), matching=True)
        domains = [[p for p in paths if p & anchor == anchor] for anchor in anchors]
        for cover in itertools.product(*domains):
            if not all(any(p & item == item for p in cover) for item in items):
                continue
            feasible_count += 1
            assert not result.infeasible
            assert all(p & req == req and p & ~allowed == 0
                       for p, req, allowed in zip(cover, result.req, result.allowed))
    assert feasible_count > 10

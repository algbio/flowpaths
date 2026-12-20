"""Exact integer two-path absolute loss with mandatory contiguous subpaths."""
import itertools
import math

import networkx as nx
import numpy as np

from flowpaths.utils import onepathconstraints, smallkloss
from flowpaths.utils.safeselection import ListCompatibility


def _color_components(graph, patterns, deadline):
    """A color class can share one route iff its union of edges forms a chain."""
    relation = ListCompatibility(graph, patterns)
    conflicts = nx.Graph()
    conflicts.add_nodes_from(range(len(patterns)))
    for j in range(len(patterns)):
        smallkloss._expired(deadline)
        conflicts.add_edges_from((i, j) for i in range(j) if not relation.compatible(i, j))
    try:
        colors = nx.bipartite.color(conflicts)
    except nx.NetworkXError:
        return None
    components = []
    for component in nx.connected_components(conflicts):
        sides = ([], [])
        for i in sorted(component):
            sides[colors[i]].append(patterns[i])
        components.append(sides)
    return components


def _allowed_arcs(graph, patterns, nodes, outgoing, deadline):
    if not patterns:
        return outgoing
    reduced, _ = onepathconstraints.restricted_routes(graph, patterns, deadline)
    if reduced is None:
        raise ValueError("compatible group has no route")
    sink = len(nodes) - 1

    def retained(u, v):
        if u == 0:
            return nodes[v] in reduced
        if v == sink:
            return nodes[u] in reduced
        return reduced.has_edge(nodes[u], nodes[v])

    return [[(v, edge) for v, edge in arcs if retained(u, v)] for u, arcs in enumerate(outgoing)]


def solve(graph, patterns, flow_attr, *, minimum_weight, integer_weights, ignored=(),
          scaling=None, deadline=None):
    if not integer_weights:
        raise ValueError("integer weights required")
    smallkloss._expired(deadline)
    if graph.number_of_edges() > 2000 or len(patterns) > 128:
        raise ValueError("constrained graph exceeds the preprocessing limit")
    nodes, outgoing, f, c, _ = smallkloss._prepare(graph, flow_attr, ignored, scaling or {})
    if not patterns or any(not p or any(e not in graph.edges for e in p)
                           or any(a[1] != b[0] for a, b in zip(p, p[1:])) for p in patterns):
        raise ValueError("full contiguous original subpaths required")
    floor = smallkloss._weight_floor(minimum_weight, True)
    components = _color_components(graph, patterns, deadline)
    stats = dict(algorithm="two_path_colored_l1_dp", requirements=len(patterns))
    if components is None:
        smallkloss._expired(deadline)
        return None, dict(stats, bipartite=False)
    if len(components) > 7:
        raise ValueError("more than 64 witness assignments")
    # Coordinate bounds include the witness floor, even on an all-zero route.
    candidates = smallkloss.l1_weight_candidates(f + [floor], c + [1], True, 2)
    if len(candidates) > 200000:
        raise ValueError("weight arrangement exceeds the candidate resource limit")
    best, solution = math.inf, None
    stats.update(bipartite=True, assignments=2 ** (len(components) - 1), evaluated_candidates=0)
    for tail in itertools.product((0, 1), repeat=len(components) - 1):
        smallkloss._expired(deadline)
        groups = ([], [])
        for sides, flip in zip(components, (0,) + tail):
            for i in (0, 1):
                groups[i].extend(sides[i ^ flip])
        left, right = (_allowed_arcs(graph, group, nodes, outgoing, deadline) for group in groups)
        product = smallkloss._product_graph(left, deadline, second_outgoing=right)
        batch_size = min(256, max(1, smallkloss.MAX_BATCH_CELLS // max(len(product[0]), len(f))))
        # Fixing the first coloring breaks the path-label symmetry. Keep both
        # weight orders, including a smaller weight on the constrained route.
        pairs = (ordered for x, y in candidates
                 for ordered in (((x, y),) if x == y else ((x, y), (y, x)))
                 if all(not group or w >= floor for group, w in zip(groups, ordered)))
        while batch := list(itertools.islice(pairs, batch_size)):
            costs, _, _ = smallkloss._fixed_l1(nodes, outgoing, f, c, batch, 2,
                                               product=product, deadline=deadline)
            idx = int(np.argmin(costs))
            stats["evaluated_candidates"] += len(batch)
            if costs[idx] < best:
                best, selected = smallkloss._scalar(costs[idx]), batch[idx]
                solution = selected, product
    selected, product = solution
    _, choices, _ = smallkloss._fixed_l1(nodes, outgoing, f, c, [selected], 2,
                                         product=product, parents=True, deadline=deadline)
    paths = smallkloss._reconstruct_pair(nodes, choices)
    baseline = sum(abs(obs) * coefficient for obs, coefficient in zip(f, c))
    smallkloss._expired(deadline)
    return smallkloss.LossSolution(baseline + best, paths, list(selected), stats), stats

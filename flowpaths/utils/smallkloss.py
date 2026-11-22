"""Opt-in research algorithms for one/two unconstrained DAG loss paths.

No production model dispatch uses these functions. Paths are source-to-sink,
weights are nonnegative, duplicate routes and zero weights are allowed. There
are no hard path constraints, given weights, or extra-edge penalties here.
"""
import math
import time
from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass
class LossSolution:
    objective: float
    paths: list
    weights: list
    statistics: dict


def _prepare(graph, flow_attr, ignored, scaling):
    if graph.is_multigraph() or not nx.is_directed_acyclic_graph(graph):
        raise ValueError("a simple DAG is required")
    if not graph.number_of_edges():
        raise ValueError("at least one edge is required")
    ignored = set(ignored)
    if not ignored <= set(graph.edges):
        raise ValueError("ignored edges must belong to the input graph")
    live = graph.copy()
    live.remove_nodes_from(list(nx.isolates(live)))
    vertices = [None] + list(nx.topological_sort(live)) + [None]
    index = {v: i for i, v in enumerate(vertices[1:-1], 1)}
    outgoing = [[] for _ in vertices]
    observations, coefficients, endpoints = [], [], []

    def arc(u, v, observation, coefficient):
        eid = len(observations)
        outgoing[u].append((v, eid))
        observations.append(observation)
        coefficients.append(coefficient)
        endpoints.append((u, v))

    for u, v, data in live.edges(data=True):
        f = data[flow_attr]
        c = 0 if (u, v) in ignored else scaling.get((u, v), 1)
        if not math.isfinite(f) or not math.isfinite(c) or c < 0:
            raise ValueError("finite observations and nonnegative finite coefficients required")
        arc(index[u], index[v], f, c)
    for v in live:
        if not live.in_degree(v):
            arc(0, index[v], 0, 0)
        if not live.out_degree(v):
            arc(index[v], len(vertices) - 1, 0, 0)
    return vertices, outgoing, observations, coefficients, endpoints


def _expired(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise TimeoutError("small-k loss deadline exceeded; no optimum claimed")


def solve_one_squared(graph, flow_attr="flow", *, integer_weights=True,
                      ignored=(), scaling=None, deadline=None):
    """Exact quadratic loss for one path with unit/zero loss coefficients.

    For a path with L counted edges and observation sum B, its gain over the
    all-zero explanation is 2Bw-Lw². At fixed L the best B dominates every
    other path for all w>=0, so a longest-sum DP indexed by L suffices.
    """
    start = time.perf_counter()
    nodes, outgoing, f, c, _ = _prepare(graph, flow_attr, ignored, scaling or {})
    if any(value not in (0, 1) for value in c):
        raise ValueError("the length-indexed quadratic DP requires coefficients in {0,1}")
    baseline = math.fsum(value * value * coefficient for value, coefficient in zip(f, c))
    best = [dict() for _ in nodes]
    best[0][0] = 0
    parent = {}
    for u in range(len(nodes)):
        _expired(deadline)
        for length, total in best[u].items():
            for v, edge in outgoing[u]:
                new_length = length + c[edge]
                new_total = total + c[edge] * f[edge]
                if new_total > best[v].get(new_length, -math.inf):
                    best[v][new_length] = new_total
                    parent[v, new_length] = (u, length)
    sink = len(nodes) - 1
    candidates = []
    for length, total in best[sink].items():
        mean = max(0, total / length) if length else 0
        weights = {math.floor(mean), math.ceil(mean)} if integer_weights else {mean}
        for weight in weights:
            candidates.append((baseline + length * weight * weight - 2 * total * weight, weight, length))
    objective, weight, length = min(candidates)
    path, vertex = [], sink
    while vertex:
        if vertex != sink:
            path.append(nodes[vertex])
        vertex, length = parent[vertex, length]
    _expired(deadline)
    return LossSolution(objective, [list(reversed(path))], [weight],
                        dict(seconds=time.perf_counter() - start,
                             states=sum(len(state) for state in best), algorithm="one_squared_length_dp"))


def l1_weight_candidates(observations, coefficients, integer_weights, k, max_candidates=200000):
    """Arrangement vertices; integer lattice kinks are floor/ceil(f)."""
    positive = [f for f, c in zip(observations, coefficients) if c and f > 0]
    cap = max(positive, default=0)
    cap = math.ceil(cap) if integer_weights else cap
    knots = {0, cap}
    for value in positive:
        knots.update((math.floor(value), math.ceil(value)) if integer_weights else (value,))
    if k == 1:
        return [(w,) for w in sorted(knots)]
    if len(knots) * (len(knots) + 1) // 2 > max_candidates:
        raise ValueError("weight arrangement exceeds the candidate resource limit")
    pairs = {(min(a, b), max(a, b)) for a in knots for b in knots}
    for a in knots:
        for b in knots:
            if b >= a:
                pairs.add((min(a, b - a), max(a, b - a)))
    return sorted(pairs)


def _product_graph(outgoing, deadline=None):
    """Only synchronized states reachable from the source pair can be useful."""
    sink = len(outgoing) - 1
    pending, transitions = [(0, 0)], {}
    seen = {(0, 0)}
    while pending:
        _expired(deadline)
        u, v = state = pending.pop()
        if u == v == sink:
            arcs = []
        elif u < v:
            arcs = [(a, v, e, None) for a, e in outgoing[u]]
        elif v < u:
            arcs = [(u, b, None, e) for b, e in outgoing[v]]
        else:
            arcs = [(a, b, e, h) for a, e in outgoing[u] for b, h in outgoing[v]]
        transitions[state] = arcs
        for a, b, _, _ in arcs:
            target = a, b
            if target not in seen:
                seen.add(target)
                pending.append(target)
                if len(seen) > 2000000:
                    raise ValueError("product graph exceeds the state resource limit")
    states = sorted(seen, key=lambda pair: sum(pair), reverse=True)
    index = {state: i for i, state in enumerate(states)}
    rows = [[(index[a, b], e, h) for a, b, e, h in transitions[state]] for state in states]
    return states, rows, index[0, 0]


def _fixed_l1(nodes, outgoing, f, c, weight_pairs, k, *, product=None, parents=False, deadline=None):
    """Vectorized product-DAG DP over a bounded batch of weight choices."""
    integral = all(float(x).is_integer() for x in f + c) and all(
        float(x).is_integer() for weights in weight_pairs for x in weights)
    magnitude = sum(abs(v) * factor for v, factor in zip(f, c)) + \
        2 * max((max(w) for w in weight_pairs), default=0) * sum(c)
    exact_int = integral and magnitude < 2 ** 60
    dtype = np.int64 if exact_int else np.float64
    infinity = 2 ** 62 if exact_int else math.inf
    observed = np.asarray(f, dtype=dtype)[:, None]
    factor = np.asarray(c, dtype=dtype)[:, None]
    weights = np.asarray(weight_pairs, dtype=dtype)
    zero = np.abs(observed)
    first = factor * (np.abs(observed - weights[:, 0]) - zero)
    count, n = len(weight_pairs), len(nodes)
    choices = {} if parents else None
    if k == 1:
        dist = np.full((n, count), infinity, dtype=dtype)
        dist[-1] = 0
        for u in range(n - 2, -1, -1):
            _expired(deadline)
            for v, edge in outgoing[u]:
                values = first[edge] + dist[v]
                if parents and values[0] < dist[u, 0]:
                    choices[u] = v
                dist[u] = np.minimum(dist[u], values)
        return dist[0], choices, exact_int
    second = factor * (np.abs(observed - weights[:, 1]) - zero)
    both = factor * (np.abs(observed - weights.sum(axis=1)) - zero)
    states, rows, source = product
    dist = np.full((len(states), count), infinity, dtype=dtype)
    for position, (state, arcs) in enumerate(zip(states, rows)):
        _expired(deadline)
        if not arcs:
            assert state == (n - 1, n - 1)
            dist[position] = 0
        for target, e, h in arcs:
            if e is None:
                cost = second[h]
            elif h is None:
                cost = first[e]
            else:
                cost = both[e] if e == h else first[e] + second[h]
            values = cost + dist[target]
            if parents and values[0] < dist[position, 0]:
                choices[state] = states[target]
            dist[position] = np.minimum(dist[position], values)
    return dist[source], choices, exact_int


def solve_l1(graph, k=1, flow_attr="flow", *, integer_weights=True, ignored=(), scaling=None,
             batch_size=256, max_candidates=200000, deadline=None):
    """Exact one/two-path L1 optimization on a DAG; no native solver needed.

    For integral costs fitting int64, DP comparisons are exact integer arithmetic.
    Otherwise normal floating arithmetic is used. k=2 memory is O(batch*n²).
    Deadlines/resource omissions raise, and never produce an optimal verdict.
    """
    if k not in (1, 2) or batch_size < 1:
        raise ValueError("k must be 1 or 2 and batch_size positive")
    start = time.perf_counter()
    nodes, outgoing, f, c, _ = _prepare(graph, flow_attr, ignored, scaling or {})
    candidates = l1_weight_candidates(f, c, integer_weights, k, max_candidates)
    if len(candidates) > max_candidates:
        raise ValueError("weight arrangement exceeds the candidate resource limit")
    product = _product_graph(outgoing, deadline) if k == 2 else None
    state_count = len(product[0]) if product else len(nodes)
    if state_count > 2000000:
        raise ValueError("product graph exceeds the state resource limit")
    batch_size = min(batch_size, max(1, 2000000 // state_count))
    baseline = math.fsum(abs(value) * coefficient for value, coefficient in zip(f, c))
    optimum, selected, integer_arithmetic = math.inf, None, True
    for offset in range(0, len(candidates), batch_size):
        _expired(deadline)
        batch = candidates[offset:offset + batch_size]
        costs, _, exact_int = _fixed_l1(nodes, outgoing, f, c, batch, k, product=product, deadline=deadline)
        integer_arithmetic &= exact_int
        chosen = int(np.argmin(costs))
        if costs[chosen] < optimum:
            optimum, selected = costs[chosen].item(), batch[chosen]
    _, choices, _ = _fixed_l1(nodes, outgoing, f, c, [selected], k, product=product, parents=True, deadline=deadline)
    if k == 1:
        path, u = [], 0
        while u != len(nodes) - 1:
            u = choices[u]
            if u != len(nodes) - 1:
                path.append(nodes[u])
        paths = [path]
    else:
        paths, state = [[], []], (0, 0)
        while state != (len(nodes) - 1,) * 2:
            new = choices[state]
            for i in range(2):
                if new[i] != state[i] and new[i] != len(nodes) - 1:
                    paths[i].append(nodes[new[i]])
            state = new
    _expired(deadline)
    if integer_arithmetic:
        baseline = sum(abs(int(value)) * int(coefficient) for value, coefficient in zip(f, c))
    return LossSolution(baseline + optimum, paths, list(selected),
                        dict(seconds=time.perf_counter() - start, candidates=len(candidates),
                             product_states=state_count, dense_product_states=len(nodes) ** k,
                             integer_dp=integer_arithmetic,
                             algorithm=f"{k}_path_l1_arrangement_dp"))

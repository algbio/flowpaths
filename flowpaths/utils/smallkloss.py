"""Exact algorithms for one/two unconstrained DAG loss paths.

The public loss models use guarded dispatch in ``smallklossdispatch``. Paths are source-to-sink,
weights are nonnegative, duplicate routes and zero weights are allowed. There
are no hard path constraints, given weights, or extra-edge penalties here.
"""
import math
import time
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

import networkx as nx
import numpy as np

# Bound each dominant batch array, including edge costs as well as DP states.
MAX_BATCH_CELLS = 2000000


@dataclass
class LossSolution:
    objective: float
    paths: list
    weights: list
    statistics: dict


def _rational(value):
    """Exact value of a Python/NumPy integer or finite binary floating input."""
    if isinstance(value, Integral):
        return int(value)
    try:
        ratio = Fraction(value)
    except TypeError:
        # NumPy float32/longdouble expose an exact ratio but are not accepted
        # directly by Fraction on all supported Python versions.
        try:
            numerator, denominator = value.as_integer_ratio()
            ratio = Fraction(int(numerator), int(denominator))
        except (AttributeError, TypeError) as error:
            raise ValueError("unsupported exact observation type") from error
    return ratio.numerator if ratio.denominator == 1 else ratio


def _scalar(value):
    return value.item() if hasattr(value, "item") else value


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
        arc(index[u], index[v], _rational(f) if c else 0, _rational(c))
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
                      ignored=(), scaling=None, deadline=None, minimum_weight=0):
    """Exact quadratic loss for one path with unit/zero loss coefficients.

    For a path with L counted edges and observation sum B, its gain over the
    all-zero explanation is 2Bw-Lw². At fixed L the best B dominates every
    other path for all w>=0, so a longest-sum DP indexed by L suffices.
    """
    start = time.perf_counter()
    minimum_weight = _weight_floor(minimum_weight, integer_weights)
    nodes, outgoing, f, c, _ = _prepare(graph, flow_attr, ignored, scaling or {})
    if any(value not in (0, 1) for value in c):
        raise ValueError("the length-indexed quadratic DP requires coefficients in {0,1}")
    baseline = sum(value * value * coefficient for value, coefficient in zip(f, c))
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
        mean = max(minimum_weight, Fraction(total, length)) if length else minimum_weight
        if integer_weights:
            for weight in {math.floor(mean), math.ceil(mean)}:
                candidates.append((baseline + length * weight * weight - 2 * total * weight, weight, length))
        else:
            # Compare exact gains; subtracting nearly equal floating squares can
            # erase even a large absolute gap and choose the wrong path/weight.
            candidates.append((baseline + length * mean * mean - 2 * total * mean, mean, length))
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
    positive = [_rational(f) for f, c in zip(observations, coefficients) if c and f > 0]
    cap = max(positive, default=0)
    cap = math.ceil(cap) if integer_weights else cap
    knots = {0, cap}
    for value in positive:
        knots.update((math.floor(value), math.ceil(value)) if integer_weights else (value,))
    knots = {_rational(value) for value in knots}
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


def _product_graph(outgoing, deadline=None, *, second_outgoing=None):
    """Only synchronized states reachable from the source pair can be useful."""
    right = outgoing if second_outgoing is None else second_outgoing
    sink = len(outgoing) - 1
    pending, transitions = [(0, 0)], {}
    seen = {(0, 0)}
    arc_count = 0
    while pending:
        _expired(deadline)
        u, v = state = pending.pop()
        if u == v == sink:
            arcs = []
        elif u < v:
            arcs = [(a, v, e, None) for a, e in outgoing[u]]
        elif v < u:
            arcs = [(u, b, None, e) for b, e in right[v]]
        else:
            if second_outgoing is not None and arc_count + len(outgoing[u]) * len(right[v]) > 200000:
                raise ValueError("constrained product exceeds the transition limit")
            arcs = [(a, b, e, h) for a, e in outgoing[u] for b, h in right[v]]
        if second_outgoing is not None:
            arc_count += len(arcs)
            if arc_count > 200000:
                raise ValueError("constrained product exceeds the transition limit")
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
    integral = all(isinstance(x, int) for x in f + c) and all(
        isinstance(x, int) for weights in weight_pairs for x in weights)
    magnitude = sum(abs(v) * factor for v, factor in zip(f, c)) + \
        2 * max((max(w) for w in weight_pairs), default=0) * sum(c)
    exact_int = integral and magnitude < 2 ** 60 and all(abs(x) < 2 ** 60 for x in f + c)
    dtype = np.int64 if exact_int else object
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


def _weight_floor(value, integer_weights):
    if not math.isfinite(value) or value < 0:
        raise ValueError("minimum path weight must be finite and nonnegative")
    value = _rational(value)
    return math.ceil(value) if integer_weights else value


def solve_l1(graph, k=1, flow_attr="flow", *, integer_weights=True, ignored=(), scaling=None,
             batch_size=256, max_candidates=200000, prune_weight_pairs=True,
             split_components=True, deadline=None, minimum_weight=0):
    """Exact one/two-path L1 optimization on a DAG; no native solver needed.

    Integral costs fitting int64 use vectorized integer arithmetic. Other finite
    inputs use exact Python integers/rationals, with a slower object-array DP.
    k=2 memory is O(batch*n²).
    Deadlines/resource omissions raise, and never produce an optimal verdict.
    """
    if k not in (1, 2) or batch_size < 1:
        raise ValueError("k must be 1 or 2 and batch_size positive")
    minimum_weight = _weight_floor(minimum_weight, integer_weights)
    if k != 1 and minimum_weight:
        raise ValueError("a positive minimum weight is supported only for one path")
    start = time.perf_counter()
    # Reuse the same domain in preprocessing and every component, including
    # when the caller supplies a one-shot iterator of ignored edges.
    ignored = set(ignored)
    nodes, outgoing, f, c, _ = _prepare(graph, flow_attr, ignored, scaling or {})
    batch_size = min(batch_size, max(1, MAX_BATCH_CELLS // max(len(nodes), len(f))))
    if k == 2 and split_components:
        components = [graph.subgraph(vertices).copy() for vertices in nx.weakly_connected_components(graph)
                      if graph.subgraph(vertices).number_of_edges()]
        if len(components) > 1:
            return _solve_components(components, flow_attr, integer_weights, ignored, scaling or {},
                                     batch_size, max_candidates, prune_weight_pairs, deadline, start)
    candidates = l1_weight_candidates(f, c, integer_weights, k, max_candidates)
    if minimum_weight:
        candidates = sorted({(max(w, minimum_weight),) for w, in candidates})
    if len(candidates) > max_candidates:
        raise ValueError("weight arrangement exceeds the candidate resource limit")
    bound_stats = {}
    optimum, selected, integer_arithmetic = math.inf, None, True
    if k == 2 and prune_weight_pairs:
        # Convexity gives g(x+y)+g(0)>=g(x)+g(y). Independent shortest
        # routes therefore give a lower bound on the two-route objective.
        # On edges present in EVERY source-sink route, restore the exact
        # unavoidable overlap penalty. Pruning is used only with integer
        # arithmetic; floating instances retain complete enumeration.
        unique = sorted({w for pair in candidates for w in pair})
        single = {}
        exact_bounds = True
        for offset in range(0, len(unique), batch_size):
            batch = unique[offset:offset + batch_size]
            values, _, exact = _fixed_l1(nodes, outgoing, f, c, [(w,) for w in batch], 1, deadline=deadline)
            exact_bounds &= exact
            single.update((w, _scalar(value)) for w, value in zip(batch, values))
        if exact_bounds:
            prefix, suffix = [0] * len(nodes), [0] * len(nodes)
            prefix[0] = suffix[-1] = 1
            for u, arcs in enumerate(outgoing):
                for v, _ in arcs:
                    prefix[v] += prefix[u]
            for u in range(len(nodes) - 2, -1, -1):
                suffix[u] = sum(suffix[v] for v, _ in outgoing[u])
            mandatory = [e for u, arcs in enumerate(outgoing) for v, e in arcs
                         if c[e] and prefix[u] * suffix[v] == prefix[-1]]
            solo_weight = min(unique, key=single.get)
            optimum, selected = single[solo_weight], (0, solo_weight)
            scored = []
            for pair in candidates:
                x, y = map(int, pair)
                correction = sum(int(c[e]) * (abs(int(f[e]) - x - y) + abs(int(f[e]))
                                 - abs(int(f[e]) - x) - abs(int(f[e]) - y)) for e in mandatory)
                scored.append((single[x] + single[y] + correction, pair))
            scored.sort()
            bound_stats = dict(single_path_bound=True, mandatory_overlap_edges=len(mandatory),
                               initial_candidates=len(candidates))
            candidates = [pair for lower, pair in scored if lower < optimum]
            lower_bounds = {pair: lower for lower, pair in scored}
    product = _product_graph(outgoing, deadline) if k == 2 and candidates else None
    state_count = len(product[0]) if product else len(nodes)
    if state_count > 2000000:
        raise ValueError("product graph exceeds the state resource limit")
    batch_size = min(batch_size, max(1, MAX_BATCH_CELLS // max(state_count, len(f))))
    baseline = sum(abs(value) * coefficient for value, coefficient in zip(f, c))
    evaluated = 0
    for offset in range(0, len(candidates), batch_size):
        _expired(deadline)
        batch = candidates[offset:offset + batch_size]
        if bound_stats:
            batch = [pair for pair in batch if lower_bounds[pair] < optimum]
        if not batch:
            continue
        evaluated += len(batch)
        costs, _, exact_int = _fixed_l1(nodes, outgoing, f, c, batch, k, product=product, deadline=deadline)
        integer_arithmetic &= exact_int
        chosen = int(np.argmin(costs))
        if costs[chosen] < optimum:
            optimum, selected = _scalar(costs[chosen]), batch[chosen]
    reconstruct_k = k if product else 1
    reconstruct_weights = selected if k == 1 or product else (selected[1],)
    _, choices, _ = _fixed_l1(nodes, outgoing, f, c, [reconstruct_weights], reconstruct_k,
                             product=product, parents=True, deadline=deadline)
    if reconstruct_k == 1:
        path, u = [], 0
        while u != len(nodes) - 1:
            u = choices[u]
            if u != len(nodes) - 1:
                path.append(nodes[u])
        paths = [path]
        if k == 2:
            paths = [path, path[:]]
    else:
        paths = _reconstruct_pair(nodes, choices)
    _expired(deadline)
    if integer_arithmetic:
        baseline = sum(abs(int(value)) * int(coefficient) for value, coefficient in zip(f, c))
    return LossSolution(baseline + optimum, paths, list(selected),
                        dict(seconds=time.perf_counter() - start,
                             candidates=bound_stats.get('initial_candidates', len(candidates)),
                             evaluated_candidates=evaluated,
                             pruned_candidates=bound_stats.get('initial_candidates', len(candidates)) - evaluated,
                             **bound_stats,
                             product_states=state_count, dense_product_states=len(nodes) ** k,
                             integer_dp=integer_arithmetic,
                             algorithm=f"{k}_path_l1_arrangement_dp"))


def _reconstruct_pair(nodes, choices):
    paths, state = [[], []], (0, 0)
    while state != (len(nodes) - 1,) * 2:
        new = choices[state]
        for i in range(2):
            if new[i] != state[i] and new[i] != len(nodes) - 1:
                paths[i].append(nodes[new[i]])
        state = new
    return paths


def _solve_components(components, flow_attr, integer_weights, ignored, scaling,
                      batch_size, max_candidates, prune_weight_pairs, deadline, start):
    """Two paths either share one weak component or occupy two distinct ones."""
    items, baselines = [], []
    ignored = set(ignored)
    common = dict(integer_weights=integer_weights, scaling=scaling, batch_size=batch_size,
                  max_candidates=max_candidates, prune_weight_pairs=prune_weight_pairs,
                  split_components=False, deadline=deadline)
    for component in components:
        omitted = ignored & set(component.edges)
        answer = solve_l1(component, 1, flow_attr, ignored=omitted, **common)
        baseline = sum(abs(_rational(component.edges[e][flow_attr])) * _rational(scaling.get(e, 1))
                       for e in component.edges if e not in omitted)
        if answer.statistics['integer_dp']:
            baseline = sum(abs(int(component.edges[e][flow_attr])) * int(scaling.get(e, 1))
                           for e in component.edges if e not in omitted)
        items.append((answer.objective - baseline, answer, omitted))
        baselines.append(baseline)
    order = sorted(range(len(items)), key=lambda i: items[i][0])
    first, second = (items[i] for i in order[:2])
    optimum = first[0] + second[0]
    paths = first[1].paths + second[1].paths
    weights = first[1].weights + second[1].weights
    tested, skipped, states, candidates, evaluated = 0, 0, 0, 0, 0
    for i in order:
        gain, single, omitted = items[i]
        if prune_weight_pairs and single.statistics['integer_dp'] and 2 * gain >= optimum:
            skipped += 1
            continue
        answer = solve_l1(components[i], 2, flow_attr, ignored=omitted, **common)
        tested += 1
        states += answer.statistics['product_states']
        candidates += answer.statistics['candidates']
        evaluated += answer.statistics['evaluated_candidates']
        if answer.objective - baselines[i] < optimum:
            optimum = answer.objective - baselines[i]
            paths, weights = answer.paths, answer.weights
    _expired(deadline)
    return LossSolution(sum(baselines) + optimum, paths, weights,
                        dict(seconds=time.perf_counter() - start, algorithm='component_two_path_l1_dp',
                             components=len(components), components_tested=tested, components_pruned=skipped,
                             candidates=candidates, evaluated_candidates=evaluated,
                             pruned_candidates=candidates - evaluated, product_states=states,
                             integer_dp=all(item[1].statistics['integer_dp'] for item in items)))

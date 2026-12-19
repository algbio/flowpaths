"""
**Route-exchange decomposition** of MinFlowDecomp (`optimize_with_affine_decomposition`): an exact minimum flow
decomposition, without an ILP, when the positive support of an integer flow has few routes and few independent
ambiguities.

Attach a super-source and super-sink to the original terminals of the positive support (zero-flow edges removed),
with $n$ vertices, $m$ edges and $q$ complete source-to-sink routes, and let $r = m - n + 2$, $d = q - r$. With integer
weights, a decomposition is a vector of non-negative integer route weights explaining the flow (equal paths merged),
and its number of paths is the number of positive route weights.

- The complete-route incidence matrix has rank $r$ and an integral basis of routes (the default route and, for each
  non-default arc $e = (u, v)$, the canonical prefix to $u$, $e$, and the default suffix from $v$); every route is an
  integer combination of them, so the basis coefficients of one route-weight vector explaining the flow are read off
  the flow itself (`_exchange_rows`, the row constants).
- The integer kernel has a basis of $d$ *exchanges*, each changing four routes by $\\pm 1$ (a rectangle of two prefixes
  and two suffixes), unit-triangular on the non-basis routes. So every route-weight vector explaining the flow is the
  constant vector plus an integer combination $x \\in \\mathbb{Z}^d$ of the exchanges, and MFD is: minimize the number
  of positive rows $c_i + a_i x$ subject to $0 \\le c_i + a_i x \\le$ the bottleneck of route $i$.
- The variables split into independent blocks (connected by common rows). A block of one or two variables is solved
  arithmetically (`_arithmetic`): a positive row can become zero only on the boundary of its feasible strip, so in one
  dimension the minimum is at an endpoint of the feasible interval, and in two dimensions on the integer points of a
  zero line of some row, again at an endpoint of the feasible segment of that line. A block with more variables, or
  without an integer point on a zero line, is *unresolved*: no decomposition is returned, and the loop over k of
  MinFlowDecomp runs as usual (never an infeasibility, never a lower bound).
- Contiguous subpath constraints of full coverage (integer weights, minimum weight at most 1) add the row "the routes
  containing the constraint have total weight at least 1".

All exchanges leaving one vertex share the row of its canonical route, so they lie in one block: the local exchange
dimension $(p(u) - 1)(b(u) - 1)$ ($p(u)$ the positive prefixes ending at $u$, $b(u)$ its positive out-degree) above 2
is a block that the arithmetic cannot solve (`route_dimensions`). (Research branch, November 2026: proofs in its
notes/nov22_affine_and_junction.md; on 929 standard benchmark graphs with at most 256 edges, 128 routes and dimension at
most 8, 7.39 s -> 4.18 s in total with the same optima.)
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import gcd
from time import perf_counter

import networkx as nx


@dataclass
class _Row:
    constant: int
    coefficients: dict
    upper: int
    counts_path: bool


def route_dimensions(stG, flows: dict, max_routes: int = 128, max_dimension: int = 8):
    """
    The gate of the default `optimize_with_affine_decomposition`: `(dimension, largest_local)`, where `dimension` is the
    total exchange dimension of the positive support of `flows` (a dict edge -> flow of the inner edges of the stDAG
    `stG`) and `largest_local` the largest contribution of one vertex; `dimension` is `None` if the positive support
    has no route, more than `max_routes` routes or prefixes at a vertex, or dimension above `max_dimension`.
    """
    prefixes = {u: 1 for u in stG.successors(stG.source) if any(flows.get((u, v), 0) > 0 for v in stG[u])}
    dimension = routes = largest_local = 0
    for u in stG.topological_order:
        if u not in prefixes:
            continue
        count = prefixes[u]
        if count > max_routes:
            return None, largest_local
        outgoing = 0
        for v in stG[u]:
            if v == stG.sink:
                routes += count
            elif flows.get((u, v), 0) > 0:
                outgoing += 1
                prefixes[v] = prefixes.get(v, 0) + count
        local = (count - 1) * max(0, outgoing - 1)
        largest_local = max(largest_local, local)
        dimension += local
        if dimension > max_dimension or routes > max_routes:
            return None, largest_local
    return (dimension if routes else None), largest_local


def _check_time(deadline):
    if perf_counter() >= deadline:
        raise TimeoutError


def _positive_support(G, attr, deadline):
    """The positive support with a super-source and super-sink attached to the original terminals, or None (a
    non-integer or negative flow value, a flow not conserved at an inner vertex, or no positive flow)."""
    support = nx.DiGraph()
    balance = Counter()
    for u, v, data in G.edges(data=True):
        _check_time(deadline)
        f = data.get(attr)
        if f is None or isinstance(f, bool) or not (0 <= f < float("inf") and f == int(f)):
            return None
        if f:
            f = int(f)
            support.add_edge(u, v, flow=f)
            balance[u] += f
            balance[v] -= f
    if not support:
        return None
    source, sink = object(), object()
    for v, excess in balance.items():
        if not excess:
            continue
        if excess > 0 and G.in_degree(v) == 0:
            support.add_edge(source, v, flow=excess)
        elif excess < 0 and G.out_degree(v) == 0:
            support.add_edge(v, sink, flow=-excess)
        else:
            return None
    return support, source, sink


def _exchange_rows(graph, source, sink, order, deadline):
    """One row per route (constant: the basis coefficients of the flow; one four-entry exchange column per non-basis
    route)."""
    previous = {v: next(iter(graph.predecessors(v))) for v in order[1:]}
    following = {v: next(iter(graph[v])) for v in order[:-1]}

    def chain(v, pointers):
        nodes = [v]
        while v in pointers:
            v = pointers[v]
            nodes.append(v)
        return tuple(nodes)
    index = {chain(source, following): 0}
    constant = Counter({0: sum(data['flow'] for _, _, data in graph.out_edges(source, data=True))})
    departures = {}
    for u in order[:-1]:
        _check_time(deadline)
        if len(graph[u]) == 1:
            continue
        prefix = chain(u, previous)[::-1]
        default = index[prefix + chain(following[u], following)]
        for v, data in graph[u].items():
            if v == following[u]:
                continue
            i = len(index)
            index[prefix + chain(v, following)] = i
            departures[u, v] = (i, default)
            constant[i] += data['flow']
            constant[default] -= data['flow']
    rank = len(index)
    for path in nx.all_simple_paths(graph, source, sink):
        _check_time(deadline)
        path = tuple(path)
        if path not in index:
            index[path] = len(index)
    paths = list(index)
    coefficients = [{} for _ in paths]
    for j, path in enumerate(paths[rank:]):
        last = next(i for i in reversed(range(len(path)-1)) if (path[i], path[i+1]) in departures)
        u, v = path[last:last+2]
        alternate, default = departures[u, v]
        parent = path[:last] + chain(u, following)
        for i, sign in ((rank+j, 1), (default, 1), (alternate, -1), (index[parent], -1)):
            coefficients[i][j] = sign
    edge_sets = [set(zip(path, path[1:])) for path in paths]
    rows = [_Row(constant[i], coefficients[i], min(graph.edges[e]['flow'] for e in edges), True)
            for i, edges in enumerate(edge_sets)]
    return paths, rows, edge_sets


def _interval(inequalities):
    """The integer interval of x with 0 <= c + a x <= upper for all (c, a, upper), or None if empty."""
    lo = hi = None
    for c, a, upper in inequalities:
        if a == 0:
            if not 0 <= c <= upper:
                return None
            continue
        if a < 0:
            c, a = upper-c, -a
        lower, higher = -(c//a), (upper-c)//a
        lo = lower if lo is None else max(lo, lower)
        hi = higher if hi is None else min(hi, higher)
    return (lo, hi) if lo is not None and lo <= hi else None


def _arithmetic(rows, variables, deadline):
    """The values of a block of one or two variables minimizing its positive route rows (at an integer interval
    endpoint, or on a route's zero line), or None (more variables, or no integer point found)."""
    if len(variables) > 2:
        return None
    first = variables[0]
    second = variables[1] if len(variables) == 2 else None
    terms = [(r.constant, r.coefficients.get(first, 0), r.coefficients.get(second, 0),
              r.upper, r.counts_path) for r in rows]

    def score(point):
        x, y = point
        return sum(1 for c, a, b, _, cost in terms if cost and c+a*x+b*y > 0)
    if second is None:
        bounds = _interval((c, a, upper) for c, a, _, upper, _ in terms)
        return None if bounds is None else [min(bounds, key=lambda x: score((x, 0)))]
    best_score, best = len(terms)+1, None
    for c, a, b, _, cost in terms:
        _check_time(deadline)
        if not cost or not (a or b):
            continue
        g = gcd(a, b)
        if c % g:
            continue
        # a*x + b*y = -c: one integer solution (modular inverse), then the line through it
        if b == 0:
            x, y = -c//a, 0
        else:
            modulus = abs(b//g)
            x = ((-c//g)*pow(a//g, -1, modulus)) % modulus if modulus > 1 else 0
            y = (-c-a*x)//b
        dx, dy = b//g, -a//g
        bounds = _interval((v+h*x+k*y, h*dx+k*dy, upper) for v, h, k, upper, _ in terms)
        for t in bounds or ():
            point = (x+dx*t, y+dy*t)
            value = score(point)
            if value < best_score:
                best_score, best = value, point
    return best


def decompose(G, flow_attr, constraints, max_paths, deadline, stats):
    """
    A minimum decomposition `{"paths", "weights"}` of the integer flow `flow_attr` of the DAG `G` (every route weight
    positive, the contiguous edge lists of `constraints` each contained in a path), or None (out of scope, more than
    `max_paths` routes, an unresolved block, or the absolute `perf_counter()` `deadline` reached): then nothing is
    concluded. Statistics go to `stats` (`affine_status`, `affine_routes`, `affine_dimension`).
    """
    if max_paths < 1 or G.is_multigraph():
        return None
    try:
        prepared = _positive_support(G, flow_attr, deadline)
        if prepared is None:
            stats['affine_status'] = 'out of scope'
            return None
        graph, source, sink = prepared
        order = list(nx.topological_sort(graph))
        counts = {source: 1}
        for v in order[1:]:
            _check_time(deadline)
            counts[v] = sum(counts[u] for u in graph.predecessors(v))
            if counts[v] > max_paths:
                stats['affine_status'] = 'route limit'
                return None
        dimension = counts[sink] - (graph.number_of_edges()-len(graph)+2)
        stats.update(affine_routes=counts[sink], affine_dimension=dimension)
        paths, rows, edge_sets = _exchange_rows(graph, source, sink, order, deadline)
        total = sum(d['flow'] for _, _, d in graph.out_edges(source, data=True))
        route_rows = list(rows)
        for requirement in constraints:
            _check_time(deadline)
            edges = set(map(tuple, requirement))
            compatible = [row for row, path in zip(route_rows, edge_sets) if edges <= path]
            coefficients = Counter()
            for row in compatible:
                coefficients.update(row.coefficients)
            rows.append(_Row(sum(row.constant for row in compatible)-1,
                             {j: a for j, a in coefficients.items() if a}, total-1, False))
        groups = nx.utils.UnionFind(range(dimension))
        for row in rows:
            if row.coefficients:
                groups.union(*row.coefficients)
            elif not 0 <= row.constant <= row.upper:
                stats['affine_status'] = 'infeasible row'
                return None
        blocks = defaultdict(list)
        for row in rows:
            if row.coefficients:
                blocks[groups[next(iter(row.coefficients))]].append(row)
        solution = {}
        for group in groups.to_sets():
            _check_time(deadline)
            variables = sorted(group)
            values = _arithmetic(blocks[groups[variables[0]]], variables, deadline)
            if values is None:
                stats['affine_status'] = 'unresolved block'
                return None
            solution.update(zip(variables, values))
        weights = [r.constant + sum(a*solution[j] for j, a in r.coefficients.items()) for r in rows]
        if any(not 0 <= w <= r.upper for w, r in zip(weights, rows)):
            stats['affine_status'] = 'unresolved block'
            return None
        _check_time(deadline)
        replay = Counter()
        for edges, weight in zip(edge_sets, weights):
            if weight:
                for edge in edges:
                    replay[edge] += weight
        if any(replay[e] != graph.edges[e]['flow'] for e in graph.edges):
            stats['affine_status'] = 'invalid replay'
            return None
        stats['affine_status'] = 'certified'
        return {'paths': [list(p[1:-1]) for p, w in zip(paths, weights) if w],
                'weights': [w for w in weights[:len(paths)] if w]}
    except TimeoutError:
        stats['affine_status'] = 'time limit'
        return None


class AffineDecomposition:
    """
    A decomposition returned by `decompose`, with the interface used by MinFlowDecomp (`is_solved`, `get_solution`,
    `is_valid_solution`, `solve_statistics`); it is solved only if, checked independently, its positive integer weights
    explain every flow value of `G` exactly, its paths go from a source to a sink of `G`, and every constraint is a
    contiguous part of one of its paths.
    """

    def __init__(self, G, flow_attr: str, solution: dict, constraints: list = ()):
        self.solve_statistics = {}
        self._solution = {"paths": [list(p) for p in solution["paths"]], "weights": list(solution["weights"])}
        explained = {e: 0 for e in G.edges()}
        ok = len(self._solution["paths"]) == len(self._solution["weights"])
        path_edges = []
        for path, weight in zip(self._solution["paths"], self._solution["weights"]):
            if (isinstance(weight, bool) or weight != int(weight) or weight <= 0 or len(path) == 0
                    or G.in_degree(path[0]) > 0 or G.out_degree(path[-1]) > 0):
                ok = False
                break
            edges = list(zip(path[:-1], path[1:]))
            for e in edges:
                if e not in explained:
                    ok = False
                    break
                explained[e] += weight
            path_edges.append(set(edges))
        ok = ok and all(explained[e] == G.edges[e].get(flow_attr, 0) for e in explained)
        ok = ok and all(any(set(map(tuple, c)) <= edges for edges in path_edges) for c in constraints)
        self._is_solved = ok

    def is_solved(self) -> bool:
        return self._is_solved

    def get_solution(self, remove_empty_paths: bool = True) -> dict:
        return {"paths": [list(p) for p in self._solution["paths"]], "weights": list(self._solution["weights"])}

    def is_valid_solution(self, tolerance: float = 0) -> bool:
        return self._is_solved

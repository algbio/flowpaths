"""Exact integer MFD in the lattice kernel of the complete-route incidence matrix."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import gcd, isfinite
from numbers import Integral, Real
from time import perf_counter

import networkx as nx

from flowpaths.utils import solverwrapper as sw


@dataclass
class _Row:
    constant: int
    coefficients: dict
    upper: int
    counts_path: bool


def validate_options(options):
    """Check public route-exchange and junction option values before optimizing."""
    for name in ("optimize_with_affine_decomposition", "affine_use_ilp", "optimize_with_junction_refinement"):
        if name in options and not isinstance(options[name], bool):
            raise ValueError(f"{name} must be a boolean")
    if "affine_max_paths" in options:
        cap = options["affine_max_paths"]
        if isinstance(cap, bool) or not isinstance(cap, Integral) or cap < 0:
            raise ValueError("affine_max_paths must be a nonnegative integer")
    for name in ("affine_time_limit", "junction_refinement_time_limit"):
        if name in options:
            limit = options[name]
            if isinstance(limit, bool) or not isinstance(limit, Real) or not isfinite(limit) or limit < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")


def _check_time(deadline):
    if perf_counter() >= deadline:
        raise TimeoutError


def _positive_support(G, attr, deadline):
    """Preserve the original terminals when removing zero-flow arcs."""
    support = nx.DiGraph()
    balance = Counter()
    for u, v, data in G.edges(data=True):
        _check_time(deadline)
        f = data[attr]
        if not (0 <= f and f < float("inf") and f == int(f)):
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
    """Give each noncanonical route one four-entry integral exchange column."""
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
    lo = hi = None
    for c, a, upper in inequalities:  # 0 <= c+a*x <= upper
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
    """The minimum support is attained at an integer interval endpoint or on a route's zero face."""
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
        # Solve a*x+b*y=-c modulo |b/g|. Python's pow returns the modular inverse.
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


def _native(rows, variables, total, options, deadline):
    """Solve one unresolved integer block with the caller's backend, under the same deadline."""
    remaining = deadline-perf_counter()
    if remaining <= 0 or total > 2**40:
        return None
    build_limit = options.get("build_time_limit")
    opts = dict(options, time_limit=remaining, build_time_limit=remaining if build_limit is None
                else min(remaining, build_limit))
    solver = sw.SolverWrapper(**opts)
    weights = solver.add_variables(variables, 'exchange_', lb=0, ub=total)
    support = solver.add_variables([i for i, r in enumerate(rows) if r.counts_path], 'used_', var_type='binary')
    for i, row in enumerate(rows):
        _check_time(deadline)
        value = row.constant + solver.quicksum(a*weights[j] for j, a in row.coefficients.items())
        solver.add_constraint(value >= 0)
        solver.add_constraint(value <= (row.upper * support[i] if row.counts_path else row.upper))
    solver.set_objective(solver.quicksum(support[i] for i, r in enumerate(rows) if r.counts_path))
    _check_time(deadline)
    solver.set_time_limit(max(0., deadline-perf_counter()))
    solver.optimize()
    if solver.get_model_status() != 'kOptimal':
        return None
    estimated = solver.get_values(weights)
    values = {j: round(estimated[j]) for j in variables}
    active = 0
    for row in rows:
        value = row.constant + sum(a*values[j] for j, a in row.coefficients.items())
        if not 0 <= value <= row.upper:
            return None
        active += row.counts_path and value > 0
    # A native 'optimal' status can allow configured MIP gaps. Require an integer optimum certificate.
    if solver.external_solver == 'highs':
        bound = solver.solver.getInfo().mip_dual_bound
    else:
        bound = solver.solver.ObjBound
    if not (active-1+1e-6 < bound <= active+1e-6):
        return None
    return [values[j] for j in variables]


def decompose(G, flow_attr, constraints, max_paths, allow_ilp, solver_options, deadline, stats):
    """Return a certified minimum decomposition, or None to fall back without advancing the lower bound."""
    if max_paths < 1 or G.is_multigraph():
        return None
    try:
        prepared = _positive_support(G, flow_attr, deadline)
        if prepared is None:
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
        if dimension > 8 and not allow_ilp:
            stats["affine_status"] = "dimension limit"
            return None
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
                return None
        blocks = defaultdict(list)
        for row in rows:
            if row.coefficients:
                blocks[groups[next(iter(row.coefficients))]].append(row)
        solution = {}
        for group in groups.to_sets():
            _check_time(deadline)
            variables = sorted(group)
            block = blocks[groups[variables[0]]]
            values = _arithmetic(block, variables, deadline)
            if values is None and allow_ilp:
                stats["affine_native_blocks"] = stats.get("affine_native_blocks", 0) + 1
                values = _native(block, variables, total, solver_options, deadline)
            if values is None:
                stats['affine_status'] = 'unresolved block'
                return None
            solution.update(zip(variables, values))
        weights = [r.constant + sum(a*solution[j] for j, a in r.coefficients.items()) for r in rows]
        if any(not 0 <= w <= r.upper for w, r in zip(weights, rows)):
            return None
        _check_time(deadline)
        replay = Counter()
        for edges, weight in zip(edge_sets, weights):
            if weight:
                for edge in edges:
                    replay[edge] += weight
        if any(replay[e] != graph.edges[e]['flow'] for e in graph.edges):
            return None
        stats['affine_status'] = 'certified'
        return {'paths': [list(p[1:-1]) for p, w in zip(paths, weights) if w],
                'weights': [w for w in weights[:len(paths)] if w]}
    except (TimeoutError, sw.ModelBuildTimeLimitError):
        stats['affine_status'] = 'budget'
        return None

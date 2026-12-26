"""
Bounds on the number of solution paths through every edge: the option `optimize_with_path_count_bounds` of `kMinPathError`.

In every feasible solution of `kMinPathError`, every edge with a positive flow value that is not ignored is on some path: otherwise
its error is its flow value, and there is no path whose slack could pay for it. These are the trusted edges of the model. So the
number n(e) of the k paths through the edge e is an integer source-to-sink flow of value k, with n(e) >= 1 on the trusted edges.
Let l(e) and u(e) be the minimum and the maximum of n(e) over all these flows. Then l(e) <= sum_i x[e, i] <= u(e) holds in every
feasible solution, and these rows are added to the (M)ILP.

The bounds are computed by augmenting paths in the residual graph, starting from a flow of value k: n(e) can be increased iff there is a
residual path from the head to the tail of e that does not use e, and decreased iff there is one from its tail to its head.
"""
import time
from collections import deque

from .logging import logger

OPTION = "optimize_with_path_count_bounds"


def count_bounds(edges: list, source, sink, trusted: set, k: int, time_limit: float = float("inf")) -> dict:
    """`{edge: (min, max)}` of n(e); `None` if there is no such flow; without the edges not computed within the time limit."""
    deadline = time.perf_counter() + time_limit
    out, inn, lower = {}, {}, {e: int(e in trusted) for e in edges}
    for e in edges:
        out.setdefault(e[0], []).append(e)
        inn.setdefault(e[1], []).append(e)

    def push(flow, start, end, banned=None) -> bool:
        """One unit along a path from `start` to `end` in the residual graph."""
        previous, queue = {start: None}, deque([start])
        while queue:
            x = queue.popleft()
            if x == end:
                while previous[x] is not None:
                    e, step = previous[x]
                    flow[e] += step
                    x = e[0] if step == 1 else e[1]
                return True
            for e in out.get(x, ()):
                if e != banned and e[1] not in previous:
                    previous[e[1]] = (e, 1)
                    queue.append(e[1])
            for e in inn.get(x, ()):
                if e != banned and e[0] not in previous and flow[e] > lower[e]:
                    previous[e[0]] = (e, -1)
                    queue.append(e[0])
        return False

    n, value = dict.fromkeys(edges, 0), 0

    def add_path(e):
        n[e] += 1
        x = e[0]
        while x != source:
            n[inn[x][0]] += 1
            x = inn[x][0][0]
        x = e[1]
        while x != sink:
            n[out[x][0]] += 1
            x = out[x][0][1]

    for e in edges:
        if n[e] < lower[e]:
            add_path(e)
            value += 1
    while value > 0 and push(n, sink, source):
        value -= 1
    if value > k:
        return None
    while value < k:
        add_path(out[source][0])
        value += 1
    result = {}
    for e in edges:
        if time.perf_counter() > deadline:
            break
        flow, high = dict(n), n[e]
        while high < k and push(flow, e[1], e[0], banned=e):
            high += 1
        flow, low = dict(n), n[e]
        while low > lower[e] and push(flow, e[0], e[1], banned=e):
            low -= 1
        result[e] = (low, high)
    return result


def apply(model):
    """Adds the rows to `model` (a `kMinPathError` whose edge variables exist), if its options say so."""
    option = model.optimization_options.get("optimize_with_path_count_bounds", None)
    if not (option is None or option is True or option is False):
        logger.error(f"{__name__}: {OPTION} must be None, True or False, not {option!r}")
        raise ValueError(f"{OPTION} must be None, True or False, not {option!r}")
    if option is None:
        option = model.solver.external_solver in type(model).path_count_bounds_default_solvers
    # (with given weights and with empty paths, a layer need not be a source-to-sink path)
    if not option or model.allow_empty_paths or model.given_weights is not None:
        return
    start = time.perf_counter()
    G, k, x = model.G_model, model.k, model._model_edge_vars
    bounds = count_bounds(
        list(G.edges()), G.source, G.sink, set(model._trusted_edges_for_safety_model or []), k, model.path_count_bounds_time_limit)
    rows = 0
    # (None: there are not enough paths to cover the trusted edges, so the model is infeasible)
    for e, (low, high) in (bounds or {}).items():
        layers = [(*e, i) for i in range(k)]
        fixed = sum(layer in model.edges_set_to_one for layer in layers)
        free = [layer for layer in layers if layer not in model.edges_set_to_one and layer not in model.edges_set_to_zero]
        if len(free) == 0:
            continue
        if low > fixed:
            model.solver.add_constraint(model.solver.quicksum(x[layer] for layer in free) >= low - fixed, name=f"path_count_lb_{rows}")
            rows += 1
        if high < fixed + len(free):
            model.solver.add_constraint(model.solver.quicksum(x[layer] for layer in free) <= high - fixed, name=f"path_count_ub_{rows}")
            rows += 1
    model.solve_statistics["path_count_bounds_rows"] = rows
    model.solve_statistics["path_count_bounds_time"] = time.perf_counter() - start
    if rows > 0:
        model.solve_statistics["optimizations_applied"].add(OPTION)

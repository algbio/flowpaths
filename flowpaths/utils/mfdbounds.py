"""
Bounds on the number of paths (or walks) of a minimum flow decomposition (MFD), used by
[`MinFlowDecomp`](minimum-flow-decomposition.md) and [`MinFlowDecompCycles`](minimum-flow-decomposition-cycles.md).

# Lower bounds as minimum flows

Let `stG` be the graph with the global source `s` and the global sink `t` added by `stDAG` / `stDiGraph`.
An edge is *constrained* if the paths must explain its flow value: it has the flow attribute, it is not ignored,
and it does not leave `s` or enter `t`. The other edges (ignored edges, the edges from `s` and into `t`, which
include those to the additional start nodes and from the additional end nodes) can be used by any number of paths.

Take a minimum flow decomposition, with k paths (walks). All its weights are positive, since paths of weight 0 can
be removed. Let `g(e)` be the number of times its paths traverse the edge `e` (once or never for a path, possibly
several times for a walk). Every path (walk) goes from `s` to `t`, so it is a unit `s`-`t` flow, and `g` is an
`s`-`t` flow of value k. For every constrained edge `e`, with `f(e) = sum_i w_i x_{e,i}` (where `x_{e,i}` is the number
of times the path of weight `w_i` traverses `e`):

1. `g(e) = 0` if `f(e) = 0`, since the weights are positive;
2. `g(e) <= f(e)` if the weights are integers, since each traversal contributes a weight of at least 1 to `f(e)`;
3. `g(e) >= ceil(f(e) / alpha(e))`, where `alpha(e)` is the largest bottleneck (the smallest flow value of a
   constrained edge) of an `s`-`t` path through `e`. Indeed, a path (walk) of weight `w` that traverses `e` satisfies
   `w <= f(e')` for all its constrained edges `e'`, so `w <= alpha(e)`, and then `f(e) <= alpha(e) * g(e)`.
   In particular, `g(e) >= 1` if `f(e) > 0`.

Hence the smallest value of an `s`-`t` flow satisfying some of these constraints is a lower bound on k. We compute it
as one minimum-cost flow (cost 1 on the edges leaving `s`), for the following choices:

- **Flow-width** (Grigorjew et al., [arXiv 2409.20278](https://arxiv.org/abs/2409.20278), Definition 11 and Lemma 14),
  only for integer weights: `1 <= g(e) <= f(e)` if `f(e) > 0`, and `g(e) = 0` if `f(e) = 0`. It is at least the
  edge width of the constrained edges with positive flow.
- **Weighted cut** (Vatinlen et al., EJOR 2008, Proposition 14), for integer and for real weights:
  `g(e) >= ceil(f(e) / alpha(e))`, and `g(e) = 0` if `f(e) = 0`. Since there are no other upper bounds, by min-flow /
  max-cut duality its value is the maximum over all directed `s`-`t` cuts `H` (no edge enters the side of `s`) of
  `sum_{h in H} ceil(f(h) / alpha(h))`, that is, Proposition 14 for the best cut (in a DAG, the maximum weight of an
  edge antichain). Proposition 14 uses `alpha(h) = min(widest s-u path, widest v-t path)` for `h = (u, v)`; also
  taking `f(h)` in the minimum does not change `ceil(f(h) / alpha(h))`, which is 1 whenever `f(h)` is the minimum.
  With real weights, the ratios are rounded up only when they exceed an integer by more than the (relative) solver
  tolerance, so that rounding errors cannot make the bound invalid.
- **Weighted flow-width** (both, integer weights): `ceil(f(e) / alpha(e)) <= g(e) <= f(e)`. It is at least both.

These arguments only use that the solution paths (walks) are `s`-`t` paths (walks) of positive weight, so they hold
for DAGs and for graphs with cycles, with ignored edges, zero-flow edges, additional start and end nodes, node-weighted
graphs (on the node-expanded graph), and with subpath or subset constraints (which only remove solutions).

On graphs with cycles, the minimum flow can contain circulations, which satisfy the lower bounds on the edges of a
strongly connected component (SCC) without increasing its value. We then also compute the bound on the DAG obtained
by condensing every SCC into one edge (the *condensation with parallel edges* of `stDiGraph`): a walk visits the SCCs
in topological order, so it traverses every edge between two SCCs at most once, and its image in this DAG is an
`s`-`t` path. The images of the walks form a flow of value k, which satisfies the constraints above on the edges
between SCCs, and which is at least 1 on the edge of every SCC containing a constrained edge with positive flow.
"""

import heapq
import itertools
import math
import time

import networkx as nx

import flowpaths.utils as utils
import flowpaths.utils.solverwrapper as sw

INF = float("inf")

# Values closer than this to an integer are considered integers.
INTEGRALITY_TOLERANCE = 1e-9


def is_integral(value, tolerance: float = INTEGRALITY_TOLERANCE) -> bool:
    return abs(value - round(value)) <= tolerance * max(1.0, abs(value))


def get_constrained_flows(stG, flow_attr: str, edges_to_ignore=None) -> dict:
    """
    Returns a dict mapping every constrained edge of `stG` (see the module documentation) to its flow value:
    the edges with attribute `flow_attr`, not in `edges_to_ignore`, and not leaving the global source or entering the
    global sink of `stG`.
    """
    edges_to_ignore = set(edges_to_ignore or [])
    flows = dict()
    for u, v, data in stG.edges(data=True):
        if u == stG.source or v == stG.sink or (u, v) in edges_to_ignore or flow_attr not in data:
            continue
        flows[(u, v)] = data[flow_attr]
    return flows


def _widest_bottlenecks_from(stG, start, capacity: dict, reverse: bool = False) -> dict:
    # Max-min variant of Dijkstra's algorithm: for every node v reachable from `start` via edges of positive capacity
    # (towards `start` if `reverse`), the largest bottleneck (minimum capacity) of a path between `start` and v.
    best = {start: INF}
    counter = itertools.count()
    heap = [(-INF, next(counter), start)]
    done = set()
    while heap:
        neg_bottleneck, _, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        bottleneck = -neg_bottleneck
        neighbors = stG.predecessors(u) if reverse else stG.successors(u)
        for v in neighbors:
            edge_capacity = capacity.get((v, u) if reverse else (u, v), INF)
            if edge_capacity <= 0:
                continue
            new_bottleneck = min(bottleneck, edge_capacity)
            if new_bottleneck > best.get(v, 0):
                best[v] = new_bottleneck
                heapq.heappush(heap, (-new_bottleneck, next(counter), v))
    return best


def get_widest_path_bottlenecks(stG, flows: dict) -> dict:
    """
    Returns a dict mapping every edge `e = (u, v)` in `flows` with positive flow to `alpha(e)`, the largest
    bottleneck of an `s`-`t` path (or walk) through `e`, where the bottleneck of a path is the smallest flow value of
    its edges in `flows` (the other edges have infinite capacity). This is `min(widest s-u path, f(e), widest v-t path)`.
    It is 0 if no `s`-`t` path through `e` avoids the edges of flow 0 (then no decomposition exists).
    """
    capacity = {e: f for e, f in flows.items()}
    from_source = _widest_bottlenecks_from(stG, stG.source, capacity)
    to_sink = _widest_bottlenecks_from(stG, stG.sink, capacity, reverse=True)
    return {
        (u, v): min(from_source.get(u, 0), f, to_sink.get(v, 0))
        for (u, v), f in flows.items() if f > 0
    }


def min_flow_value(stG, lower: dict = None, upper: dict = None):
    """
    Returns the minimum value of an `s`-`t` flow `g` in `stG` (from its global source to its global sink) such that
    `lower[e] <= g(e) <= upper[e]` for every edge `e` (0 and infinity for the edges missing in `lower` and `upper`),
    or `None` if there is no such flow. The bounds must be non-negative integers (or infinity for `upper`).

    It solves one minimum-cost flow problem with `networkx.network_simplex`, after the standard transformation removing
    the lower bounds, and with a zero-cost bypass edge from `s` to `t` absorbing the unused supply of `s`.
    """
    lower = lower or dict()
    upper = upper or dict()
    source, sink = stG.source, stG.sink

    network = nx.DiGraph()
    network.add_nodes_from(stG.nodes(), demand=0)
    total_lower = 0
    source_lower = 0
    for u, v in stG.edges():
        edge_lower = lower.get((u, v), 0)
        edge_upper = upper.get((u, v), INF)
        if edge_upper < edge_lower:
            return None
        attributes = {"weight": 1 if u == source else 0}
        if edge_upper != INF:
            attributes["capacity"] = edge_upper - edge_lower
        network.add_edge(u, v, **attributes)
        if edge_lower > 0:
            # g = g' + edge_lower: u sends (and v receives) edge_lower units in addition to g'
            network.nodes[u]["demand"] += edge_lower
            network.nodes[v]["demand"] -= edge_lower
            total_lower += edge_lower
            if u == source:
                source_lower += edge_lower

    # By min-flow / max-cut duality, the minimum value is at most the sum of the lower bounds.
    supply = total_lower + 1
    network.nodes[source]["demand"] -= supply
    network.nodes[sink]["demand"] += supply
    bypass = f"bypass_{id(network)}"
    network.add_edge(source, bypass, weight=0)
    network.add_edge(bypass, sink, weight=0)

    try:
        cost, _ = nx.network_simplex(network)
    except nx.NetworkXUnfeasible:
        return None

    return int(round(cost)) + source_lower


def _ceil_ratio(numerator, denominator, exact: bool, relative_tolerance: float) -> int:
    if exact:
        return -((-int(round(numerator))) // int(round(denominator)))
    ratio = numerator / denominator
    return max(1, math.ceil(ratio - relative_tolerance * max(1.0, ratio)))


def get_min_flow_bounds(
    flows: dict,
    weight_type: type,
    use_flow_width: bool,
    use_weighted_cut: bool,
    alpha: dict = None,
    tolerance: float = sw.SolverWrapper.tolerance,
):
    """
    Returns `(name, lower, upper)`: the name of the bound and the bounds on `g(e)` of the constrained edges defining it
    (see the module documentation), or `None` if no bound applies:

    - `"weighted_flow_width"` if `weight_type` is `int`, both `use_flow_width` and `use_weighted_cut` are `True`;
    - `"flow_width"` if `weight_type` is `int` and only `use_flow_width` is `True`;
    - `"weighted_cut"` if `use_weighted_cut` is `True` (and not the above).

    With integer weights, the bounds are computed only if all flow values are integers (otherwise there is no
    decomposition with integer weights), and `alpha` must be given for the weighted bounds (see
    `get_widest_path_bottlenecks`). Returns `None` also if some edge with positive flow has `alpha` 0 (then there is no
    decomposition).
    """
    integer_weights = weight_type == int
    if integer_weights:
        if not all(is_integral(f) for f in flows.values()):
            return None
        flows = {e: int(round(f)) for e, f in flows.items()}
    use_flow_width = use_flow_width and integer_weights
    if not use_flow_width and not use_weighted_cut:
        return None

    if use_weighted_cut:
        if alpha is None:
            raise ValueError("alpha is required for the weighted-cut bound")
        if any(alpha.get(e, 0) <= 0 for e, f in flows.items() if f > 0):
            return None

    lower = dict()
    upper = dict()
    relative_tolerance = max(tolerance, INTEGRALITY_TOLERANCE)
    for e, f in flows.items():
        if f <= 0:
            upper[e] = 0
            continue
        if use_weighted_cut:
            exact = integer_weights and is_integral(alpha[e])
            lower[e] = max(1, _ceil_ratio(f, alpha[e], exact, relative_tolerance))
        else:
            lower[e] = 1
        if use_flow_width:
            upper[e] = f

    if use_flow_width and use_weighted_cut:
        name = "weighted_flow_width"
    elif use_flow_width:
        name = "flow_width"
    else:
        name = "weighted_cut"
    return name, lower, upper


def _condensation_bounds(stDiG, lower: dict, upper: dict, flows: dict):
    # Maps the bounds of the edges of stDiG to its condensation with parallel edges (see the module documentation).
    condensation = stDiG._condensation_with_parallel_edges
    condensation_lower = dict()
    condensation_upper = dict()
    for e, f in flows.items():
        condensation_edge = stDiG._edge_to_parallel_first_edge[e]
        if stDiG.is_scc_edge(*e):
            # every walk traversing an edge of the SCC traverses the edge of the SCC in the condensation once
            if f > 0:
                condensation_lower[condensation_edge] = 1
        else:
            # every walk traverses an edge between two SCCs at most once, and this edge is the only original edge
            # mapped to condensation_edge (parallel edges between two SCCs are subdivided)
            if e in lower:
                condensation_lower[condensation_edge] = lower[e]
            if e in upper:
                condensation_upper[condensation_edge] = upper[e]
    return condensation, condensation_lower, condensation_upper


def compute_min_flow_lowerbound(
    stG,
    flow_attr: str,
    edges_to_ignore=None,
    weight_type: type = float,
    use_flow_width: bool = True,
    use_weighted_cut: bool = True,
    tolerance: float = sw.SolverWrapper.tolerance,
    statistics: dict = None,
):
    """
    Computes the lower bound on the number of paths (walks) of a flow decomposition of `stG` selected by
    `weight_type`, `use_flow_width` and `use_weighted_cut` (see `get_min_flow_bounds` and the module documentation).

    `stG` is an `stDAG` or an `stDiGraph` (then the maximum of the bounds on the graph and on its condensation is
    returned). Returns the bound, or `None` if none applies or it could not be computed (for example, if there is no
    decomposition). If `statistics` is a dict, it stores there the name of the bound, its value and its time.
    """
    start_time = time.perf_counter()
    flows = get_constrained_flows(stG, flow_attr, edges_to_ignore)
    if len(flows) == 0 or any(f < 0 for f in flows.values()):
        return None

    alpha = get_widest_path_bottlenecks(stG, flows) if use_weighted_cut else None
    bounds = get_min_flow_bounds(
        flows=flows,
        weight_type=weight_type,
        use_flow_width=use_flow_width,
        use_weighted_cut=use_weighted_cut,
        alpha=alpha,
        tolerance=tolerance,
    )
    if bounds is None:
        return None
    name, lower, upper = bounds

    value = min_flow_value(stG, lower, upper)
    if hasattr(stG, "_condensation_with_parallel_edges"):
        condensation, condensation_lower, condensation_upper = _condensation_bounds(stG, lower, upper, flows)
        condensation_value = min_flow_value(condensation, condensation_lower, condensation_upper)
        if condensation_value is not None:
            value = condensation_value if value is None else max(value, condensation_value)

    if statistics is not None:
        statistics[f"{name}_lowerbound"] = value
        statistics[f"{name}_lowerbound_time"] = time.perf_counter() - start_time
    utils.logger.debug(f"{__name__}: {name} lower bound = {value}")
    return value


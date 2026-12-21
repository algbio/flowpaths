"""
Preprocessing, bounds and heuristics for the inexact flow decomposition models
([`kInexactFlowDecomp`](k-inexact-flow-decomposition.md) and
[`MinInexactFlowDecomp`](minimum-inexact-flow-decomposition.md)).

An *inexact flow* gives every edge `e` an interval `[lb(e), ub(e)]` (`ub(e)` may be infinite). A solution is a set of
source-to-sink paths with weights `w_i >= 0` whose sum on every edge lies in its interval (Williams, Reynolds and
Mumey, BIBM 2019). Only the paths of positive weight matter: they carry an `s`-`t` flow `f(e) = sum_{i: e in P_i} w_i`
with `lb <= f <= ub`, and every such flow is decomposable. All the reductions below use only this.

`prepare_instance()` builds an `InexactFlowInstance`, applying in order (each one records its decision in
`statistics`):

1. **Intervals.** Every edge gets the interval `[lb, ub]` in the attributes `LB_ATTR`, `UB_ATTR` of a copy `G_work` of
   the graph; an ignored edge gets `[0, inf)`. With integer weights, `f(e)` is an integer, so the interval becomes
   `[ceil(lb), floor(ub)]` (exact).
2. **Interval tightening** (`optimize_with_interval_tightening`, default True; exact). At a node `v` that is neither a
   source nor a sink, `f` is conserved, so for an in-edge `e` of `v`:
   `sum_{out} lb - sum_{in - e} ub <= f(e) <= sum_{out} ub - sum_{in - e} lb`, and symmetrically for the out-edges.
   These bounds are propagated to a fixpoint (at most `interval_tightening_max_passes` passes). Every solution satisfies
   them, so the solutions do not change; they only make more edges mandatory (`lb > 0`), unusable (`ub = 0`) or exact.
3. **Feasibility.** A solution exists iff a flow within the intervals exists (Lemma 4 of the paper; Hoffman). We compute
   a minimum-value one (`networkx.network_simplex` for integral data, an LP otherwise); none means infeasible.
4. **Zero-edge pruning** (`optimize_with_zero_edge_pruning`, default True; exact). An edge with `ub = 0` carries no
   path of positive weight; after removing these, nor does an edge not on a path from a source to a sink of the input
   graph. They are removed (their `lb` is then 0, since a feasible flow exists). The remaining graph has the same
   sources and sinks as the input (a node kept has a kept path from an input source and to an input sink), so its
   source-to-sink paths are exactly the possible paths of positive weight; paths of weight 0 can be any path. Skipped
   if a subpath constraint uses a removed edge (then left to the ILP).
5. **Exact flows.** If every interval is a single value (`lb = ub` everywhere, after tightening), the problem is a
   flow decomposition (`degenerate`), if these values are conserved exactly (tightened float intervals are float
   differences, which need not be; the exact models reject a flow that is not conserved).
6. **Heuristic decompositions** (`optimize_with_greedy`, `optimize_with_catfish`): two feasible flows (minimum value,
   minimum total flow) are decomposed by the greedy (maximum bottleneck) and, for
   integral flows, by Catfish. Every such decomposition is a solution (an upper bound on the minimum number of paths).
   By default (`optimize_with_catfish` not given, or `None`), Catfish runs only when it can plausibly give the answer:
   see `catfish_default()`.
7. **Inexact flow-safe paths** (`optimize_with_flow_safe_paths`, default True): the paths whose *inexact excess* is
   positive, forwards (`lb(e_1)` minus the upper bounds of the edges leaving the internal nodes outside the path) or
   backwards (`lb(e_m)` minus those entering them); see `safetyflowdecomp.compute_inexact_flow_decomp_safe_paths`
   (Khan et al., RECOMB 2022). Some path of positive weight of every solution contains them. Computed from the paths
   of a decomposition of a feasible flow, which contain all of them.

`lower_bound()` gives a lower bound on the number of paths of positive weight (see its documentation).
"""

import math
import time

import networkx as nx

import flowpaths.stdag as stdag
import flowpaths.utils as utils
import flowpaths.utils.graphutils as gu
import flowpaths.utils.safetyflowdecomp as sfd
import flowpaths.utils.solverwrapper as sw
from flowpaths.utils import mfdbounds

INF = float("inf")
LB_ATTR = "_ifd_lb"
UB_ATTR = "_ifd_ub"
FLOW_ATTR = "_ifd_flow"

FEASIBLE = "feasible"
INFEASIBLE = "infeasible"
# the feasibility LP reached its time limit: nothing is known
TIME_LIMIT = "time_limit"

interval_tightening_max_passes = 50


def _relative_eps(value) -> float:
    return 1e-9 * max(1.0, abs(value))


# An interval end this close to an integer (in units in the last place, ulps) is that integer: float noise such as
# 7.000000000000001 must not move an integer interval end by one unit. A relative margin (e.g. 1e-9) cannot be used: at
# 1e9 it is one whole unit.
integer_rounding_ulps = 4


def _snap_to_integer(value):
    """The integer `value` is within `integer_rounding_ulps` ulps of (taken at max(1, |value|)), else None."""
    nearest = round(value)
    if abs(value - nearest) <= integer_rounding_ulps * math.ulp(max(1.0, abs(float(value)))):
        return nearest
    return None


def _ceil_integer(value):
    snapped = _snap_to_integer(value)
    return math.ceil(value) if snapped is None else snapped


def _floor_integer(value):
    snapped = _snap_to_integer(value)
    return math.floor(value) if snapped is None else snapped


def _integer_interval(lb, ub) -> tuple:
    """`[ceil(lb), floor(ub)]` for integer weights, up to float noise of a few ulps at the interval ends."""
    return _ceil_integer(lb), (ub if ub == INF else _floor_integer(ub))


class InexactFlowInstance:
    """
    The result of `prepare_instance()`. Attributes:

    - `G_internal`: the input graph (node-expanded for node intervals);
    - `G_work`: the graph of the model (a pruned copy of `G_internal`), with the intervals in `LB_ATTR`, `UB_ATTR`;
    - `status`: `FEASIBLE`, `INFEASIBLE` (with `infeasible_reason`) or `TIME_LIMIT` (the feasibility LP reached the
      time limit);
    - `weight_type`, `integral` (all finite interval ends are integers), `degenerate` (`lb = ub` on every edge, and
      `lb` is conserved exactly);
    - `min_flow_value`: the minimum value of a flow within the intervals;
    - `feasible_flow`: such a flow, as a dict over the edges of `G_work`;
    - `decompositions`: list of `(method, paths, weights)` of the heuristics (paths as lists of nodes of `G_work`);
    - `safe_paths`: the inexact flow-safe paths, as lists of edges of `G_work`;
    - `statistics`: the decision of every step and its statistics.
    """

    def __init__(self):
        self.G_internal = None
        self.G_work = None
        self.status = FEASIBLE
        self.infeasible_reason = None
        self.weight_type = int
        self.integral = True
        self.degenerate = False
        self.min_flow_value = None
        self.feasible_flow = None
        self.decompositions = []
        self.decompositions_computed = False
        self.safe_paths = []
        self.has_subpath_constraints = False
        self.statistics = {}
        self.pruned_edges = set()
        self._lower_bound = None

    def is_feasible(self) -> bool:
        return self.status == FEASIBLE

    def all_lower_bounds_zero(self) -> bool:
        return all(data[LB_ATTR] == 0 for _, _, data in self.G_work.edges(data=True))

    def mandatory_edges(self) -> set:
        """The edges of `G_work` with `lb > 0` (every solution covers them with a path of positive weight)."""
        return {(u, v) for u, v, data in self.G_work.edges(data=True) if data[LB_ATTR] > 0}


def _decision(value, default) -> tuple:
    # The value of an option (None: not given) and whether it is the default or given
    if value is None:
        return default, "default"
    return value, "given"


def prepare_instance(
    G_internal: nx.DiGraph,
    lowerbound_attr: str,
    upperbound_attr: str,
    edges_to_ignore,
    weight_type: type,
    subpath_constraints: list,
    optimization_options: dict,
    solver_options: dict,
    length_attr: str = None,
    compute_decompositions: bool = True,
    compute_safe_paths: bool = True,
    k: int = None,
) -> InexactFlowInstance:
    """
    Builds the `InexactFlowInstance` of the input (see the module documentation).

    Raises `ValueError` if an edge that is not ignored lacks one of the attributes, or has a negative, non-numeric or
    empty (`lb > ub`) interval, or an infinite lower bound.
    """
    optimization_options = optimization_options or {}
    options = optimization_options
    solver_options = solver_options or {}
    tolerance = solver_options.get("tolerance", sw.SolverWrapper.tolerance)
    instance = InexactFlowInstance()
    instance.G_internal = G_internal
    instance.weight_type = weight_type
    instance.has_subpath_constraints = len(subpath_constraints or []) > 0
    stats = instance.statistics
    edges_to_ignore = set(edges_to_ignore or [])

    # 1. The intervals
    G_work = nx.DiGraph()
    G_work.add_nodes_from(G_internal.nodes())
    if "id" in G_internal.graph:
        G_work.graph["id"] = G_internal.graph["id"]
    for u, v, data in G_internal.edges(data=True):
        if (u, v) in edges_to_ignore:
            lb, ub = 0, INF
        else:
            if lowerbound_attr not in data or upperbound_attr not in data:
                utils.logger.error(f"{__name__}: edge ({u},{v}) lacks the attribute '{lowerbound_attr}' or '{upperbound_attr}'")
                raise ValueError(f"Edge ({u},{v}) lacks the attribute '{lowerbound_attr}' or '{upperbound_attr}' "
                                 f"(ignore it with elements_to_ignore, or give it the interval [0, float('inf')]).")
            lb, ub = data[lowerbound_attr], data[upperbound_attr]
            for value in (lb, ub):
                if isinstance(value, bool) or not isinstance(value, (int, float)) and not hasattr(value, "__float__"):
                    raise ValueError(f"Edge ({u},{v}): the interval ends must be numbers, not {value!r}")
            lb = lb if isinstance(lb, (int, float)) else float(lb)
            ub = ub if isinstance(ub, (int, float)) else float(ub)
            if lb != lb or ub != ub or lb < 0 or lb == INF:
                utils.logger.error(f"{__name__}: edge ({u},{v}) has an invalid interval [{lb}, {ub}]")
                raise ValueError(f"Edge ({u},{v}) has an invalid interval [{lb}, {ub}]: the lower bound must be finite and non-negative.")
            if lb > ub:
                utils.logger.error(f"{__name__}: edge ({u},{v}) has an empty interval [{lb}, {ub}]")
                raise ValueError(f"Edge ({u},{v}) has an empty interval [{lb}, {ub}] (lower bound larger than upper bound).")
        if weight_type == int:
            # (exactly: a relative rounding margin moves large interval ends, e.g. 1e-9 * 1e9 = 1 unit)
            lb, ub = _integer_interval(lb, ub)
        G_work.add_edge(u, v, **{LB_ATTR: lb, UB_ATTR: ub})
        if length_attr is not None and length_attr in data:
            G_work.edges[u, v][length_attr] = data[length_attr]
    instance.G_work = G_work
    if weight_type == int and any(d[LB_ATTR] > d[UB_ATTR] for _, _, d in G_work.edges(data=True)):
        return _infeasible(instance, "an interval contains no integer")

    sources = {v for v in G_internal.nodes() if G_internal.in_degree(v) == 0}
    sinks = {v for v in G_internal.nodes() if G_internal.out_degree(v) == 0}

    # 2. Interval tightening
    on, prefix = _decision(optimization_options.get("optimize_with_interval_tightening"), True)
    if on:
        start = time.perf_counter()
        tightened, passes, ok = _tighten_intervals(G_work, sources, sinks, weight_type)
        stats["interval_tightening"] = {"decision": f"{prefix}: on", "edges_tightened": tightened, "passes": passes,
                                        "time": time.perf_counter() - start}
        if not ok:
            return _infeasible(instance, "interval tightening found an empty interval")
    else:
        stats["interval_tightening"] = {"decision": f"{prefix}: off"}

    instance.integral = all(
        mfdbounds.is_integral(d[LB_ATTR]) and (d[UB_ATTR] == INF or mfdbounds.is_integral(d[UB_ATTR]))
        for _, _, d in G_work.edges(data=True))

    # 3. Feasibility: a minimum-value flow within the intervals
    start = time.perf_counter()
    stG = stdag.stDAG(G_work)
    min_flow = interval_flow(stG, instance.integral, cost="value",
                             time_limit=solver_options.get("time_limit", sw.SolverWrapper.time_limit))
    stats["feasibility_time"] = time.perf_counter() - start
    if min_flow is TIME_LIMIT:
        instance.status = TIME_LIMIT
        stats["solve_status"] = TIME_LIMIT
        utils.logger.info(f"{__name__}: the feasibility LP reached the time limit")
        return instance
    if min_flow is None:
        return _infeasible(instance, "no flow within the intervals")
    # (the flow on the edges of G_work; the pruned edges below have flow 0)
    instance.min_flow_value = min_flow[0]
    instance.feasible_flow = {e: x for e, x in min_flow[1].items() if G_work.has_edge(*e)}

    # 4. Zero-edge pruning
    on, prefix = _decision(optimization_options.get("optimize_with_zero_edge_pruning"), True)
    if on:
        removable = _unusable_edges(G_work, sources, sinks)
        constraint_edges = {e for constraint in (subpath_constraints or []) for e in constraint}
        if len(removable) == 0:
            stats["zero_edge_pruning"] = {"decision": f"{prefix}: off (no edge to prune)"}
        elif removable & constraint_edges:
            stats["zero_edge_pruning"] = {"decision": f"{prefix}: off (a subpath constraint uses an unusable edge)"}
        elif len(removable) == G_work.number_of_edges():
            stats["zero_edge_pruning"] = {"decision": f"{prefix}: off (every edge is unusable)"}
        else:
            G_work.remove_edges_from(removable)
            G_work.remove_nodes_from([v for v in list(G_work.nodes()) if G_work.degree(v) == 0])
            instance.pruned_edges = removable
            stats["zero_edge_pruning"] = {"decision": f"{prefix}: on", "edges_pruned": len(removable)}
            stG = stdag.stDAG(G_work)
    else:
        stats["zero_edge_pruning"] = {"decision": f"{prefix}: off"}

    # (the flow is then lb; tightened float intervals are float differences, whose sums need not conserve it exactly,
    # and kFlowDecomp / MinFlowDecomp reject a flow that is not conserved: such an instance stays an interval one)
    instance.degenerate = all(d[LB_ATTR] == d[UB_ATTR] for _, _, d in G_work.edges(data=True)) \
        and gu.check_flow_conservation(G_work, LB_ATTR)

    # 6. Heuristic decompositions
    if compute_decompositions:
        compute_heuristic_decompositions(instance, options, solver_options.get("time_limit", sw.SolverWrapper.time_limit),
                                         tolerance=tolerance, k=k)

    # 7. Inexact flow-safe paths
    on, prefix = _decision(optimization_options.get("optimize_with_flow_safe_paths"), True)
    if compute_safe_paths and on:
        start = time.perf_counter()
        instance.safe_paths = inexact_flow_safe_paths(instance, stG)
        stats["inexact_flow_safe_paths"] = {"decision": f"{prefix}: on", "num_paths": len(instance.safe_paths),
                                            "time": time.perf_counter() - start}
    else:
        stats["inexact_flow_safe_paths"] = {"decision": f"{prefix}: off"}

    return instance


def _infeasible(instance: InexactFlowInstance, reason: str) -> InexactFlowInstance:
    instance.status = INFEASIBLE
    instance.infeasible_reason = reason
    instance.statistics["infeasible_reason"] = reason
    utils.logger.info(f"{__name__}: infeasible inexact flow ({reason})")
    return instance


def _tighten_intervals(G: nx.DiGraph, sources: set, sinks: set, weight_type: type) -> tuple:
    """
    Propagates flow conservation at the nodes that are neither sources nor sinks of the input graph (see the module
    documentation). Returns `(number of edges tightened, passes, ok)`, where `ok` is False if an interval became empty.
    """

    def sums(edges, attr):
        finite, infinite = 0, 0
        for e in edges:
            value = G.edges[e][attr]
            if value == INF:
                infinite += 1
            else:
                finite += value
        return finite, infinite

    def others(total, value):
        finite, infinite = total
        if value == INF:
            infinite -= 1
        else:
            finite -= value
        return INF if infinite > 0 else finite

    # With integer weights the intervals are integers and their sums exact: no rounding margin (a relative margin of
    # 1e-9 is one unit at 1e9)
    eps = (lambda value: 0) if weight_type == int else _relative_eps
    # With fractional float bounds, the new bounds are float sums: they are moved outwards by their rounding, so that
    # the tightened interval contains the exact one (a bound rounded inwards can exclude solutions, e.g. through the
    # exact excess of the inexact flow-safe paths). Integral bounds whose sums are below 2^53 are added exactly.
    finite = [abs(d[attr]) for _, _, d in G.edges(data=True) for attr in (LB_ATTR, UB_ATTR) if d[attr] != INF]
    exact = weight_type == int or (all(mfdbounds.is_integral(value) for value in finite) and sum(finite) < 2 ** 53)
    tightened = set()
    internal = [v for v in G.nodes() if v not in sources and v not in sinks]
    passes = 0
    changed = True
    while changed and passes < interval_tightening_max_passes:
        changed = False
        passes += 1
        for v in internal:
            in_edges, out_edges = list(G.in_edges(v)), list(G.out_edges(v))
            for side, opposite in ((in_edges, out_edges), (out_edges, in_edges)):
                opposite_lb = sums(opposite, LB_ATTR)[0]
                opposite_ub = sums(opposite, UB_ATTR)
                opposite_ub = INF if opposite_ub[1] > 0 else opposite_ub[0]
                side_lb, side_ub = sums(side, LB_ATTR), sums(side, UB_ATTR)
                for e in side:
                    lb, ub = G.edges[e][LB_ATTR], G.edges[e][UB_ATTR]
                    rest_ub = others(side_ub, ub)
                    rest_lb = others(side_lb, lb)
                    new_lb = lb if rest_ub == INF else opposite_lb - rest_ub
                    new_ub = ub if opposite_ub == INF else opposite_ub - rest_lb
                    if not exact:
                        # (at most len(side) + len(opposite) + 2 roundings, each of at most half a unit in the last
                        # place of the largest partial sum)
                        scale = max(abs(x) for x in (opposite_lb, opposite_ub, side_lb[0], side_ub[0], new_lb, new_ub)
                                    if x != INF)
                        roundoff = (len(side) + len(opposite) + 2) * math.ulp(scale)
                        new_lb = new_lb if rest_ub == INF else new_lb - roundoff
                        new_ub = new_ub if opposite_ub == INF else new_ub + roundoff
                    new_lb, new_ub = max(lb, new_lb), min(ub, new_ub)
                    if weight_type == int:
                        new_lb, new_ub = _integer_interval(new_lb, new_ub)
                    update = False
                    if new_lb > lb + eps(lb):
                        G.edges[e][LB_ATTR] = new_lb
                        update = True
                    if new_ub < ub - (0 if ub == INF else eps(ub)):
                        G.edges[e][UB_ATTR] = new_ub
                        update = True
                    if update:
                        tightened.add(e)
                        changed = True
                        if G.edges[e][LB_ATTR] > G.edges[e][UB_ATTR] + eps(G.edges[e][UB_ATTR]):
                            return len(tightened), passes, False
                        if G.edges[e][LB_ATTR] > G.edges[e][UB_ATTR]:
                            # (floating-point noise: the two ends are equal)
                            G.edges[e][LB_ATTR] = G.edges[e][UB_ATTR]
                        side_lb, side_ub = sums(side, LB_ATTR), sums(side, UB_ATTR)
    return len(tightened), passes, True


def _unusable_edges(G: nx.DiGraph, sources: set, sinks: set) -> set:
    """The edges with `ub = 0`, and those on no source-to-sink path (of the input graph) avoiding them."""
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes())
    H.add_edges_from((u, v) for u, v, d in G.edges(data=True) if d[UB_ATTR] > 0)
    from_sources = set()
    for s in sources:
        if s in H and s not in from_sources:
            from_sources |= {s} | nx.descendants(H, s)
    to_sinks = set()
    for t in sinks:
        if t in H and t not in to_sinks:
            to_sinks |= {t} | nx.ancestors(H, t)
    usable = {(u, v) for u, v in H.edges() if u in from_sources and v in to_sinks}
    return set(G.edges()) - usable


def interval_flow(stG, integral: bool, cost: str = "value", time_limit: float = INF):
    """
    A flow from the global source to the global sink of `stG` within the intervals (`LB_ATTR`, `UB_ATTR`; the source
    and sink edges have `[0, inf)`), minimizing `cost`: `"value"` (the flow value), `"total"` (the sum over the edges of
    the input graph) or `"optional"` (the sum over the edges with `lb = 0`). Returns `(cost value, flow dict over the
    edges of stG)`, or `None` if there is no such flow. Integral data: `networkx.network_simplex` (exact, integral
    flow); otherwise an LP solved with HiGHS within `time_limit` seconds (`TIME_LIMIT` if it is reached: then nothing
    is known, in particular not that the intervals are infeasible).
    """
    source, sink = stG.source, stG.sink

    def edge_cost(u, v, data):
        if cost == "value":
            return 1 if u == source else 0
        if u == source or v == sink:
            return 0
        if cost == "total":
            return 1
        return 1 if data.get(LB_ATTR, 0) == 0 else 0

    lower = {(u, v): d.get(LB_ATTR, 0) for u, v, d in stG.edges(data=True)}
    upper = {(u, v): d.get(UB_ATTR, INF) for u, v, d in stG.edges(data=True)}
    costs = {(u, v): edge_cost(u, v, d) for u, v, d in stG.edges(data=True)}

    if integral:
        network = nx.DiGraph()
        network.add_nodes_from(stG.nodes(), demand=0)
        total_lower = 0
        for (u, v) in stG.edges():
            edge_lower, edge_upper = int(round(lower[(u, v)])), upper[(u, v)]
            attributes = {"weight": costs[(u, v)]}
            if edge_upper != INF:
                attributes["capacity"] = int(round(edge_upper)) - edge_lower
            network.add_edge(u, v, **attributes)
            if edge_lower > 0:
                network.nodes[u]["demand"] += edge_lower
                network.nodes[v]["demand"] -= edge_lower
                total_lower += edge_lower
        # A minimum flow has value at most the sum of the lower bounds (min-flow / max-cut duality)
        supply = total_lower + 1
        network.nodes[source]["demand"] -= supply
        network.nodes[sink]["demand"] += supply
        bypass = f"bypass_{id(network)}"
        network.add_edge(source, bypass, weight=0)
        network.add_edge(bypass, sink, weight=0)
        try:
            _, flow_dict = nx.network_simplex(network)
        except (nx.NetworkXUnfeasible, nx.NetworkXUnbounded):
            return None
        flow = {(u, v): flow_dict[u][v] + int(round(lower[(u, v)])) for (u, v) in stG.edges()}
    else:
        if time_limit <= 0:
            return TIME_LIMIT
        solver = sw.SolverWrapper(external_solver="highs", threads=1, time_limit=time_limit, log_to_console="false")
        edges = list(stG.edges())
        index = {e: j for j, e in enumerate(edges)}
        x = solver.add_variables(list(range(len(edges))), name_prefix="f", lb=0, ub=INF, var_type="continuous")
        for e in edges:
            if lower[e] > 0:
                solver.add_constraint(x[index[e]] >= lower[e], name=f"lb_{index[e]}")
            if upper[e] != INF:
                solver.add_constraint(x[index[e]] <= upper[e], name=f"ub_{index[e]}")
        for v in stG.nodes():
            if v == source or v == sink:
                continue
            solver.add_constraint(
                solver.quicksum(x[index[(u, v)]] for u in stG.predecessors(v))
                - solver.quicksum(x[index[(v, w)]] for w in stG.successors(v)) == 0, name=f"c_{v}")
        solver.set_objective(solver.quicksum(costs[e] * x[index[e]] for e in edges), sense="minimize")
        solver.optimize()
        status = solver.get_model_status()
        if status != "kOptimal":
            if status == sw.SolverWrapper.infeasible_status:
                return None
            if status == "kTimeLimit":
                return TIME_LIMIT
            utils.logger.warning(f"{__name__}: the interval flow LP ended with status {status}")
            return None
        values = solver.get_values(x)
        flow = {e: max(0.0, float(values[index[e]])) for e in edges}
    value = sum(costs[e] * flow[e] for e in stG.edges())
    return value, flow


# The LP of the second feasible flow of the heuristics (fractional data) runs at most this long
heuristic_lp_time_limit = 10.0
# Catfish runs within at most this fraction of the time limit (and catfish_time_limit seconds)
catfish_time_fraction = 0.1
# The default rule of optimize_with_catfish (see catfish_default): Catfish runs only if the best greedy decomposition
# has at most this many paths more than the lower bound
catfish_max_gap = 3


def catfish_default(instance: InexactFlowInstance, greedy_num_paths, lowerbound, k: int = None) -> tuple:
    """
    The default rule of `optimize_with_catfish` (the option not given, or `None`), as `(on, reason)`. `greedy_num_paths`
    is the number of paths of the best valid greedy decomposition (`None`: no greedy decomposition), `lowerbound` a
    function returning `lower_bound()` of the instance (called only when needed), `k` the number of paths of a
    `kInexactFlowDecomp` model built on its own (`None` for `MinInexactFlowDecomp`).

    A heuristic decomposition is used only as a solution: by `kInexactFlowDecomp` if it has at most `k` paths, by
    `MinInexactFlowDecomp` when the search over the number of paths reaches its number of paths. Catfish costs much
    more than the greedy decomposition (it is the larger part of the time before the first (M)ILP), so by default it
    runs only when it can plausibly give a solution that the greedy one does not:

    - integral data and integer weights (as before; with float weights or fractional data: off);
    - not if the greedy decomposition already answers: it has at most `k` paths (`kInexactFlowDecomp`), or as many
      paths as the lower bound (then it is a minimum decomposition; with subpath constraints the greedy decomposition
      may not satisfy them, so this case stays on);
    - not if the greedy decomposition has more than `catfish_max_gap` (3) paths above the lower bound: the minimum is
      then found by the (M)ILPs well before the search reaches a Catfish decomposition. On the 1,821 screened benchmark
      instances outside the held-out graphs (notes of the benchmark: docs/solver-options-optimizations.md, Section
      2.2c), Catfish gave the answer 29 times, always with a gap of at most 3, and never on the 316 instances with a
      gap of at least 4, which spend most of the heuristic time.

    Without a greedy decomposition (`optimize_with_greedy` False), Catfish is on.
    """
    if not instance.integral:
        return False, "off (fractional data)"
    if instance.weight_type != int:
        return False, "off (weight_type is not int)"
    if greedy_num_paths is None:
        return True, "on (no greedy decomposition)"
    if k is not None and greedy_num_paths <= k and not instance.has_subpath_constraints:
        return False, f"off (the greedy decomposition has {greedy_num_paths} <= k = {k} paths)"
    bound = lowerbound()
    gap = greedy_num_paths - bound
    if gap <= 0 and not instance.has_subpath_constraints:
        return False, f"off (the greedy decomposition, {greedy_num_paths} paths, meets the lower bound {bound})"
    if gap > catfish_max_gap:
        return False, (f"off (the greedy decomposition has {greedy_num_paths} paths, more than {catfish_max_gap} "
                       f"above the lower bound {bound})")
    return True, f"on (the greedy decomposition has {greedy_num_paths} paths, the lower bound is {bound})"


def compute_heuristic_decompositions(instance: InexactFlowInstance, options: dict, time_limit: float = INF,
                                     tolerance: float = None, k: int = None):
    """
    The heuristic decompositions of a few feasible flows (see the module documentation, step 6), stored in
    `instance.decompositions` (sorted by number of paths). Catfish runs within `catfish_time_limit` seconds (default 5)
    and `catfish_time_fraction` of `time_limit`; whether it runs by default is decided by `catfish_default()`
    (`tolerance`: that of `lower_bound()`; `k`: of a `kInexactFlowDecomp` model built on its own).
    """
    if instance.decompositions_computed or not instance.is_feasible():
        return
    start = time.perf_counter()
    stG = stdag.stDAG(instance.G_work)
    _compute_decompositions(instance, stG, options, time_limit,
                            sw.SolverWrapper.tolerance if tolerance is None else tolerance, k)
    instance.decompositions_computed = True
    instance.statistics["heuristic_time"] = time.perf_counter() - start


def _compute_decompositions(instance: InexactFlowInstance, stG, options: dict, time_limit: float, tolerance: float,
                            k: int = None):
    stats = instance.statistics
    use_greedy, prefix = _decision(options.get("optimize_with_greedy"), True)
    catfish_option = options.get("optimize_with_catfish", None)
    if catfish_option not in (None, True, False):
        utils.logger.error(f"{__name__}: optimize_with_catfish must be None, True or False, not {catfish_option!r}")
        raise ValueError(f"optimize_with_catfish must be None, True or False, not {catfish_option!r}")
    stats["greedy"] = {"decision": f"{prefix}: {'on' if use_greedy else 'off'}"}
    if catfish_option is False:
        stats["catfish"] = {"decision": "given: off"}
    if not use_greedy:
        # Nothing to compute if Catfish is off too (given, or by the part of its default rule that needs no greedy)
        if catfish_option is None and not catfish_default(instance, None, None)[0]:
            stats["catfish"] = {"decision": "default: " + catfish_default(instance, None, None)[1]}
            return
        if catfish_option is False:
            return
    flows = [("min_value", instance.feasible_flow)]
    # (the flow minimizing the flow on the optional edges, as Heuristic 1 of the paper, was rarely better)
    # (the LP of a fractional flow: within the time limit, and at most heuristic_lp_time_limit seconds)
    lp_time_limit = min(heuristic_lp_time_limit, time_limit)
    for cost in ("total",):
        result = interval_flow(stG, instance.integral, cost=cost, time_limit=lp_time_limit)
        if result is not None and result is not TIME_LIMIT:
            flows.append((cost, {e: x for e, x in result[1].items()}))
    seen = set()
    graphs = []
    for name, flow in flows:
        flow = {e: x for e, x in flow.items() if instance.G_work.has_edge(*e)}
        key = tuple(sorted((str(e), round(x, 9)) for e, x in flow.items()))
        if key in seen:
            continue
        seen.add(key)
        H = nx.DiGraph()
        H.add_nodes_from(instance.G_work.nodes())
        for (u, v), x in flow.items():
            H.add_edge(u, v, **{FLOW_ATTR: x})
        graphs.append((name, H))
    # The greedy decompositions (only those that are valid solutions of the intervals)
    if use_greedy:
        for name, H in graphs:
            paths, weights = _greedy_decomposition(H, stG)
            if paths is not None and is_valid_decomposition(instance, paths, weights):
                instance.decompositions.append((f"greedy_{name}", paths, weights))
    # Catfish: given, or the default rule
    if catfish_option is None:
        greedy_num_paths = min((len(d[1]) for d in instance.decompositions), default=None)
        use_catfish, reason = catfish_default(
            instance, greedy_num_paths, lambda: lower_bound(instance, options, tolerance), k)
        stats["catfish"] = {"decision": f"default: {reason}"}
    elif catfish_option:
        use_catfish = instance.integral
        stats["catfish"] = {"decision": f"given: {'on' if use_catfish else 'off (fractional data)'}"}
    else:
        use_catfish = False
    if use_catfish:
        from flowpaths.utils import catfishheuristic
        catfish_time_limit = options.get("catfish_time_limit", 5)
        if time_limit != INF:
            catfish_time_limit = min(catfish_time_limit, catfish_time_fraction * time_limit)
        catfish_deadline = time.perf_counter() + catfish_time_limit
        for name, H in graphs:
            if H.number_of_edges() == 0:
                continue
            try:
                remaining = catfish_deadline - time.perf_counter()
                if remaining <= 0:
                    continue
                model = catfishheuristic.CatfishModel(H, FLOW_ATTR, time_limit=remaining)
                if model.solve():
                    solution = model.get_solution()
                    if is_valid_decomposition(instance, solution["paths"], solution["weights"]):
                        instance.decompositions.append((f"catfish_{name}", solution["paths"], solution["weights"]))
            except ValueError as error:
                utils.logger.debug(f"{__name__}: catfish not applicable: {error}")
    # (stable: among decompositions with the same number of paths, the greedy ones first, then by flow)
    instance.decompositions.sort(key=lambda d: len(d[1]))
    stats["heuristic_num_paths"] = {d[0]: len(d[1]) for d in instance.decompositions}


def _greedy_decomposition(H: nx.DiGraph, stG) -> tuple:
    # The maximum-bottleneck decomposition of the flow FLOW_ATTR of H (paths from a source to a sink of the input graph)
    sources = {v for v in stG.successors(stG.source)}
    sinks = {v for v in stG.predecessors(stG.sink)}
    G = nx.DiGraph()
    G.add_nodes_from(H.nodes())
    G.add_edges_from((u, v, dict(d)) for u, v, d in H.edges(data=True) if d[FLOW_ATTR] > 0)
    # A residual is dropped only if it is the rounding of the subtractions (none for integer flows): a relative margin
    # dropped one unit at 1e9, and the decomposition then explained less than the flow
    exact = all(isinstance(d[FLOW_ATTR], int) for _, _, d in G.edges(data=True))
    largest = max((d[FLOW_ATTR] for _, _, d in G.edges(data=True)), default=0)
    paths, weights = [], []
    for _ in range(H.number_of_edges() + 1):
        # The widest path from a source to a sink
        best, path = _max_bottleneck_st_path(G, sources, sinks)
        if path is None or best <= 0:
            break
        roundoff = 0 if exact else (len(paths) + 1) * math.ulp(largest)
        for e in zip(path[:-1], path[1:]):
            G.edges[e][FLOW_ATTR] -= best
            if G.edges[e][FLOW_ATTR] <= roundoff:
                G.remove_edge(*e)
        paths.append(path)
        weights.append(best)
    return paths, weights


def _max_bottleneck_st_path(G: nx.DiGraph, sources: set, sinks: set) -> tuple:
    # Max-min DP in topological order, from all sources to any sink
    best = {}
    parent = {}
    for v in nx.topological_sort(G):
        if v in sources:
            best[v] = INF
            parent[v] = None
        for u in G.predecessors(v):
            if u in best:
                value = min(best[u], G.edges[u, v][FLOW_ATTR])
                if value > best.get(v, 0):
                    best[v] = value
                    parent[v] = u
    end = None
    for t in sinks:
        if t in best and best[t] != INF and (end is None or best[t] > best[end]):
            end = t
    if end is None:
        return 0, None
    path = [end]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return best[end], list(reversed(path))


def is_valid_decomposition(instance: InexactFlowInstance, paths: list, weights: list) -> bool:
    """
    Whether `paths` (lists of nodes of `G_work`, from a source to a sink of the input graph) with `weights` explain
    every interval of `G_work`. Such a decomposition is returned without an (M)ILP, so the intervals must hold exactly:
    with integer weights, exactly; with float weights, up to the rounding of the float sums, `2 (n - 1)` units in the
    last place of the largest value for `n` paths (as the zero-loss certificate of `flowpaths/utils/exactflow.py`). A
    relative margin of `1e-9` accepted a decomposition one unit below a lower bound of `1e9`.
    """
    G = instance.G_work
    if instance.weight_type == int and any(w != int(w) for w in weights):
        return False
    explained = {e: 0 for e in G.edges()}
    for path, weight in zip(paths, weights):
        if len(path) < 2 or weight < 0:
            return False
        if instance.G_internal.in_degree(path[0]) != 0 or instance.G_internal.out_degree(path[-1]) != 0:
            return False
        for e in zip(path[:-1], path[1:]):
            if e not in explained:
                return False
            explained[e] += weight
    roundoff = 0
    if instance.weight_type != int and len(paths) > 1:
        largest = max([abs(value) for value in explained.values()]
                      + [abs(d[LB_ATTR]) for _, _, d in G.edges(data=True)]
                      + [abs(d[UB_ATTR]) for _, _, d in G.edges(data=True) if d[UB_ATTR] != INF], default=0)
        roundoff = 2 * (len(paths) - 1) * math.ulp(largest)
    for (u, v), value in explained.items():
        lb, ub = G.edges[u, v][LB_ATTR], G.edges[u, v][UB_ATTR]
        if value < lb - roundoff or value > ub + roundoff:
            return False
    return True


def inexact_flow_safe_paths(instance: InexactFlowInstance, stG) -> list:
    """
    The inexact flow-safe paths (forwards and backwards; see the module documentation, step 7), as lists of edges of
    `G_work`, maximal and without duplicates.
    """
    G = instance.G_work
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes())
    for (u, v), x in instance.feasible_flow.items():
        if x > 0:
            H.add_edge(u, v, **{FLOW_ATTR: x})
    paths, _ = _greedy_decomposition(H, stG)
    if not paths:
        return []
    forward = sfd.compute_inexact_flow_decomp_safe_paths(G, LB_ATTR, UB_ATTR, paths, no_duplicates=True)
    R = G.reverse(copy=True)
    backward = sfd.compute_inexact_flow_decomp_safe_paths(R, LB_ATTR, UB_ATTR, [list(reversed(p)) for p in paths],
                                                          no_duplicates=True)
    backward = [[(v, u) for (u, v) in reversed(path)] for path in backward]
    # Remove duplicates and the paths contained (contiguously) in another one
    unique = sorted({tuple(p) for p in forward + backward}, key=len, reverse=True)
    maximal = []
    for p in unique:
        if not any(len(q) > len(p) and any(q[j:j + len(p)] == p for j in range(len(q) - len(p) + 1)) for q in maximal):
            maximal.append(p)
    return [list(p) for p in maximal]


def covers_subpath_constraints(paths: list, weights: list, subpath_constraints: list, coverage: float,
                               coverage_length: float, length_attr: str, G: nx.DiGraph, min_weight: float) -> bool:
    """Whether every subpath constraint is covered (with the required coverage) by a path of weight at least
    `min_weight` (as `kFlowDecomp` checks its greedy decomposition)."""
    covering = [p for p, w in zip(paths, weights) if w >= min_weight]
    for constraint in subpath_constraints:
        if coverage_length is None:
            length, fraction, lengths = len(constraint), coverage, {}
        else:
            lengths = {(u, v): G[u][v].get(length_attr, 1) for (u, v) in constraint}
            length, fraction = sum(lengths.values()), coverage_length
        if gu.max_occurrence(constraint, covering, edge_lengths=lengths) < length * fraction:
            return False
    return True


def lower_bound(instance: InexactFlowInstance, options: dict, tolerance: float) -> int:
    """
    A lower bound on the number of paths of positive weight of every solution (the minimum number of paths), the
    maximum of:

    - the width of the mandatory edges (`lb > 0`): every one is on a path of positive weight;
    - (`use_weighted_cut_lowerbound`, `use_flow_width_lowerbound`, default True) the minimum value of an integer
      `s`-`t` flow `g` with `g(e) >= ceil(lb(e) / alpha(e))`, and, with integer weights and the flow-width,
      `g(e) <= floor(ub(e))`. Here `g(e)` is the number of paths of positive weight through `e`, which is an `s`-`t`
      flow of value k; `alpha(e)` is the largest bottleneck of upper bounds of an `s`-`t` path through `e`, which
      bounds the weight of every path through `e`, so `lb(e) <= f(e) <= g(e) alpha(e)`; with integer weights, every
      path through `e` adds at least 1 to `f(e) <= ub(e)`. This is the weighted-cut bound and the flow-width of
      `flowpaths.utils.mfdbounds`, with intervals.

    The statistics are in `instance.statistics["lowerbound"]`.
    """
    if instance._lower_bound is not None:
        return instance._lower_bound
    start = time.perf_counter()
    G = instance.G_work
    stG = stdag.stDAG(G)
    mandatory = instance.mandatory_edges()
    stats = {}
    zero = {e for e in stG.edges() if e not in mandatory}
    width = stG.get_width(edges_to_ignore=zero) if mandatory else 0
    stats["width"] = width
    bound = width
    use_cut = options.get("use_weighted_cut_lowerbound", None)
    use_cut = True if use_cut is None else use_cut
    use_fw = options.get("use_flow_width_lowerbound", None)
    use_fw = (instance.weight_type == int) if use_fw is None else (use_fw and instance.weight_type == int)
    if (use_cut or use_fw) and mandatory:
        capacity = {(u, v): d[UB_ATTR] for u, v, d in G.edges(data=True) if d[UB_ATTR] != INF}
        from_source = mfdbounds._widest_bottlenecks_from(stG, stG.source, capacity)
        to_sink = mfdbounds._widest_bottlenecks_from(stG, stG.sink, capacity, reverse=True)
        g_lower, g_upper = {}, {}
        for u, v, d in G.edges(data=True):
            lb, ub = d[LB_ATTR], d[UB_ATTR]
            if lb > 0:
                if use_cut:
                    alpha = min(from_source.get(u, 0), ub, to_sink.get(v, 0))
                    if alpha <= 0:
                        g_lower[(u, v)] = 1
                    elif alpha == INF:
                        g_lower[(u, v)] = 1
                    else:
                        exact = mfdbounds.is_integral(lb) and mfdbounds.is_integral(alpha)
                        g_lower[(u, v)] = mfdbounds._ceil_ratio(lb, alpha, exact, tolerance)
                else:
                    g_lower[(u, v)] = 1
            if use_fw and ub != INF:
                g_upper[(u, v)] = int(_floor_integer(ub))
        result = mfdbounds.min_flow(stG, g_lower, g_upper)
        if result is not None:
            stats["min_flow"] = result[0]
            bound = max(bound, result[0])
    stats["value"] = bound
    stats["decision"] = (f"weighted_cut: {'on' if use_cut else 'off'}, flow_width: {'on' if use_fw else 'off'}")
    stats["time"] = time.perf_counter() - start
    instance.statistics["lowerbound"] = stats
    instance._lower_bound = bound
    return bound

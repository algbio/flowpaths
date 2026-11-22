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

# Upper bound: MFDW

`MFDWModel` implements the MFD with given weights model (MFDW; Grigorjew et al., SEA 2024, Section 5, and Kloster et
al., ALENEX 2018, Section 6): given a set W of weights, find the fewest paths decomposing the flow whose weights are
all in W, where every weight can be used by any number of paths. It has one integer flow `x_{., w}` per weight
`w in W`, with `f(e) = sum_w w * x_{e, w}` on the constrained edges, and minimizes the total value of these flows.
It has no products of variables and no symmetries between paths. Every solution gives a flow decomposition (decompose
each flow `x_{., w}` into paths of weight `w`), so its number of paths is an upper bound on the MFD; if W contains the
weights of some minimum flow decomposition, it is optimal (SEA 2024, Lemma 8). As in SEA 2024, W is by default the
powers of two up to the largest flow value, plus the flow values of the constrained edges.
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
    result = min_flow(stG, lower, upper)
    return None if result is None else result[0]


def min_flow(stG, lower: dict = None, upper: dict = None):
    """
    As `min_flow_value()`, but returns the pair `(value, g)`, where `g` is a minimum flow as a dict `{edge: value}` over
    the edges of `stG`, or `None` if there is no such flow. (Used by `flowpaths/utils/antichains.py`, which reads the
    maximum antichains off the residual graph of `g`.)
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
        cost, flow_dict = nx.network_simplex(network)
    except nx.NetworkXUnfeasible:
        return None

    flow = {(u, v): flow_dict[u][v] + lower.get((u, v), 0) for u, v in stG.edges()}
    return int(round(cost)) + source_lower, flow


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


def get_mfdw_default_weights(flows: dict) -> list:
    """
    Returns the default weights of MFDW (SEA 2024, Section 6): the powers of two up to the largest flow value,
    and the positive flow values of the constrained edges (`flows`, which must be integers). Sorted increasingly.
    """
    positive_flows = {int(round(f)) for f in flows.values() if f > 0}
    if len(positive_flows) == 0:
        return []
    max_flow = max(positive_flows)
    powers_of_two = {1 << i for i in range(max_flow.bit_length()) if (1 << i) <= max_flow}
    return sorted(powers_of_two | positive_flows)


class MFDWModel:
    """
    Minimum flow decomposition with given weights (MFDW) of a DAG, as an upper bound for `MinFlowDecomp`
    (see the module documentation).

    The model is solved by the (M)ILP solver given by `solver_options`. If it is solved, or a feasible solution is
    found within the time limit, `get_solution()` returns its decomposition, in which identical paths are merged into
    one path (whose weight is the sum of their weights), and paths using no constrained edge are removed. Its weights
    are integers, so it is a valid decomposition for both integer and float weights.

    Parameters
    ----------
    - `G: nx.DiGraph`: the DAG (edge-weighted; for node-weighted graphs, pass the node-expanded graph and its
      ignored edges).
    - `flow_attr: str`: the flow attribute of the edges.
    - `edges_to_ignore: list`: the edges whose flow values need not be explained.
    - `weights: list`: the weights W; by default `get_mfdw_default_weights`.
    - `lowerbound: int`: a lower bound on the number of paths, added as a constraint (so that the solver stops as
      soon as it finds a solution with this number of paths).
    - `upperbound: int`: if given, only solutions with at most this number of paths are searched (for example, one
      less than the size of a known decomposition); the model is infeasible if there is none.
    - `solver_options: dict`: the solver options.
    - `deadline: float`: optional absolute perf_counter deadline, also covering constructor preprocessing.
    - `weight_count_bounds: dict`: optional `{weight: (lo, hi)}`: the number of paths of that weight is between `lo`
      and `hi` (valid rows when every decomposition searched for has these multiplicities, e.g. the complete candidate
      multisets of the split weights, `flowpaths/utils/splitweights.py`).

    Raises `ValueError` if the flow values of the constrained edges are not non-negative integers.
    """

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        edges_to_ignore: list = None,
        weights: list = None,
        lowerbound: int = 1,
        upperbound: int = None,
        solver_options: dict = None,
        weight_count_bounds: dict = None,
        deadline: float = None,
    ):
        self._budget_started = time.perf_counter()
        self._budget_limit = (solver_options or {}).get("time_limit", float("inf"))
        if deadline is not None:
            self._budget_limit = min(self._budget_limit, deadline - self._budget_started)
        import flowpaths.stdag as stdag

        self.stG = stdag.stDAG(G)
        self.flow_attr = flow_attr
        self.edges_to_ignore = set(edges_to_ignore or [])
        self.flows = get_constrained_flows(self.stG, flow_attr, self.edges_to_ignore)
        if not all(f >= 0 and is_integral(f) for f in self.flows.values()):
            utils.logger.error(f"{__name__}: MFDW needs non-negative integer flow values.")
            raise ValueError("MFDW needs non-negative integer flow values.")
        self.flows = {e: int(round(f)) for e, f in self.flows.items()}
        self.weights = sorted({int(w) for w in weights}) if weights is not None else get_mfdw_default_weights(self.flows)
        if any(w <= 0 for w in self.weights):
            utils.logger.error(f"{__name__}: MFDW weights must be positive integers.")
            raise ValueError("MFDW weights must be positive integers.")
        self.lowerbound = lowerbound
        self.upperbound = upperbound
        self.solver_options = dict(solver_options or {})
        self.weight_count_bounds = dict(weight_count_bounds or {})
        self.solve_statistics = {}
        self.solver = None
        self._solution = None
        self._is_solved = False

    def solve(self) -> bool:
        """Build and solve within the same supplied budget; a build timeout is not infeasibility."""
        if self._is_solved:
            return True
        try:
            return self._solve_within_budget()
        except sw.ModelBuildTimeLimitError:
            self.solve_statistics["mfdw_status"] = "kTimeLimit"
            self.solve_statistics["mfdw_build_timeout"] = True
            return False
        finally:
            total = time.perf_counter() - self._budget_started
            self.solve_statistics["mfdw_total_time"] = total
            self.solve_statistics.setdefault("mfdw_build_time", total)

    def _remaining_time(self) -> float:
        remaining = self._budget_limit - (time.perf_counter() - self._budget_started)
        if remaining <= 0:
            raise sw.ModelBuildTimeLimitError("MFDW time budget exhausted while building")
        return remaining

    def _solve_within_budget(self) -> bool:
        start_time = time.perf_counter()
        self._remaining_time()
        stG = self.stG
        weights = self.weights
        if len(weights) == 0:
            # all flow values are 0: leave this case to the models searching over k
            return False

        # x[(u, v, i)] = number of paths of weight weights[i] through (u, v); at most f(e) // weights[i] on a
        # constrained edge (no variable if 0), unbounded on the other edges
        indexes = []
        upper_bounds = []
        for edge_index, (u, v) in enumerate(stG.edges()):
            if edge_index % 256 == 0:
                self._remaining_time()
            f = self.flows.get((u, v))
            for i, w in enumerate(weights):
                if f is None:
                    indexes.append((u, v, i))
                    upper_bounds.append(INF)
                elif f >= w:
                    indexes.append((u, v, i))
                    upper_bounds.append(f // w)

        solver_options = dict(self.solver_options)
        remaining = self._remaining_time()
        solver_options["time_limit"] = remaining
        solver_options["build_time_limit"] = min(remaining, solver_options.get("build_time_limit", float("inf")))
        self.solver = sw.SolverWrapper(**solver_options)
        x = self.solver.add_variables(indexes, name_prefix="mfdw_x", lb=0, ub=upper_bounds, var_type="integer")
        index_set = set(indexes)

        # every x[., i] is an s-t flow
        for v in stG.nodes():
            if v == stG.source or v == stG.sink:
                continue
            for i in range(len(weights)):
                in_vars = [x[(u, v, i)] for u in stG.predecessors(v) if (u, v, i) in index_set]
                out_vars = [x[(v, w, i)] for w in stG.successors(v) if (v, w, i) in index_set]
                if len(in_vars) + len(out_vars) == 0:
                    continue
                self.solver.add_constraint(
                    self.solver.quicksum(in_vars) - self.solver.quicksum(out_vars) == 0,
                    name=f"mfdw_conservation_v={v}_i={i}",
                )

        # the paths explain the flow values of the constrained edges
        for (u, v), f in self.flows.items():
            terms = [weights[i] * x[(u, v, i)] for i in range(len(weights)) if (u, v, i) in index_set]
            if len(terms) == 0:
                if f != 0:
                    # f is positive and smaller than all weights: no solution
                    self.solve_statistics["mfdw_status"] = "kInfeasible"
                    return False
                continue
            self.solver.add_constraint(self.solver.quicksum(terms) == f, name=f"mfdw_flow_u={u}_v={v}")

        source_vars = [x[(stG.source, v, i)] for v in stG.successors(stG.source) for i in range(len(weights))]
        if self.lowerbound is not None and self.lowerbound > 1:
            # valid, since every solution is a flow decomposition; the solver can then stop at a solution of this size
            self.solver.add_constraint(self.solver.quicksum(source_vars) >= self.lowerbound, name="mfdw_lowerbound")
        if self.upperbound is not None:
            self.solver.add_constraint(self.solver.quicksum(source_vars) <= self.upperbound, name="mfdw_upperbound")
        # the multiplicities of the weights (weight_count_bounds)
        for i, w in enumerate(weights):
            if w not in self.weight_count_bounds:
                continue
            lo, hi = self.weight_count_bounds[w]
            terms = [x[(stG.source, v, i)] for v in stG.successors(stG.source) if (stG.source, v, i) in index_set]
            if lo > 0:
                if not terms:
                    self.solve_statistics["mfdw_status"] = "kInfeasible"
                    return False
                self.solver.add_constraint(self.solver.quicksum(terms) >= lo, name=f"mfdw_count_lo_i={i}")
            if hi is not None and terms:
                self.solver.add_constraint(self.solver.quicksum(terms) <= hi, name=f"mfdw_count_hi_i={i}")
        self.solver.set_objective(self.solver.quicksum(source_vars), sense="minimize")

        self.solve_statistics["mfdw_num_weights"] = len(weights)
        self.solve_statistics["mfdw_num_variables"] = len(indexes)
        self.solver.set_time_limit(self._remaining_time())
        self.solve_statistics["mfdw_build_time"] = time.perf_counter() - self._budget_started
        optimize_start = time.perf_counter()
        self.solver.optimize()
        self.solve_statistics["mfdw_solver_time"] = time.perf_counter() - optimize_start
        status = self.solver.get_model_status()
        self.solve_statistics["mfdw_status"] = status

        if status == "kOptimal" or (status == "kTimeLimit" and self.solver.has_feasible_solution()):
            values = self.solver.get_values(x)
            self._solution = self._decompose(values)
            if self._solution is not None:
                self._is_solved = True
                self.solve_statistics["mfdw_num_paths"] = len(self._solution["paths"])
                self.solve_statistics["mfdw_optimal"] = status == "kOptimal"

        self.solve_statistics["mfdw_solve_time"] = time.perf_counter() - start_time
        return self._is_solved

    def _decompose(self, values: dict):
        # Decomposes every flow x[., i] into paths of weight weights[i] (a path with bottleneck b in x[., i] gives one
        # path of weight b * weights[i]), then merges identical paths.
        stG = self.stG
        flow_of_weight = {i: dict() for i in range(len(self.weights))}
        for (u, v, i), value in values.items():
            if value > 0.5:
                flow_of_weight[i][(u, v)] = int(round(value))
        path_weights = dict()
        for i, w in enumerate(self.weights):
            flow = flow_of_weight[i]
            successors = {u: [] for u in stG.nodes()}
            for (u, v) in flow:
                successors[u].append(v)
            while any(flow.get((stG.source, v), 0) > 0 for v in successors[stG.source]):
                path = [stG.source]
                while path[-1] != stG.sink:
                    u = path[-1]
                    next_node = next((v for v in successors[u] if flow.get((u, v), 0) > 0), None)
                    if next_node is None:
                        utils.logger.warning(f"{__name__}: the MFDW flow of weight {w} is not an s-t flow")
                        return None
                    path.append(next_node)
                bottleneck = min(flow[(path[j], path[j + 1])] for j in range(len(path) - 1))
                for j in range(len(path) - 1):
                    flow[(path[j], path[j + 1])] -= bottleneck
                internal_path = tuple(path[1:-1])
                path_weights[internal_path] = path_weights.get(internal_path, 0) + bottleneck * w

        paths = []
        weights = []
        for path, weight in path_weights.items():
            # a path using no constrained edge explains no flow value, so we remove it
            if any((path[j], path[j + 1]) in self.flows for j in range(len(path) - 1)):
                paths.append(list(path))
                weights.append(weight)

        solution = {"paths": paths, "weights": weights}
        if not self._is_valid_decomposition(solution, tolerance=0):
            utils.logger.warning(f"{__name__}: the MFDW solution is not a valid flow decomposition")
            return None
        return solution

    def _is_valid_decomposition(self, solution: dict, tolerance: float) -> bool:
        explained = {e: 0 for e in self.flows}
        for path, weight in zip(solution["paths"], solution["weights"]):
            if weight <= 0:
                return False
            for j in range(len(path) - 1):
                e = (path[j], path[j + 1])
                if not self.stG.has_edge(*e):
                    return False
                if e in explained:
                    explained[e] += weight
            # every path is a source-to-sink path of stG
            if len(path) == 0 or not self.stG.has_edge(self.stG.source, path[0]) or not self.stG.has_edge(path[-1], self.stG.sink):
                return False
        return all(abs(explained[e] - f) <= tolerance for e, f in self.flows.items())

    def is_solved(self) -> bool:
        return self._is_solved

    def get_solution(self, remove_empty_paths: bool = True) -> dict:
        if not self._is_solved:
            utils.logger.error(f"{__name__}: MFDW model not solved.")
            raise Exception("MFDW model not solved.")
        return {"paths": [list(p) for p in self._solution["paths"]], "weights": list(self._solution["weights"])}

    def is_valid_solution(self, tolerance: float = 0.001) -> bool:
        return self._is_solved and self._is_valid_decomposition(self._solution, tolerance)

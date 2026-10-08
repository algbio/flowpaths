"""
Objective-bound trusted edges: an exact safety optimization for [k-Least Absolute Errors](k-least-absolute-errors.md)
and [its version with cycles](k-least-absolute-errors-cycles.md).

**Claim.** Let $U \\geq OPT$ be an upper bound on the optimum of the model, for example the objective value of any
feasible solution. In every optimal solution, every edge $e$ whose error counts in the objective (that is, not ignored,
not an additional edge, and with error scaling $c_e > 0$) and such that $c_e \\cdot f_e > U$ is used by a path (walk)
of positive weight.

**Proof.** If no path (walk) of positive weight used $e$, then the flow explained on $e$ would be 0, and the error of $e$
alone would contribute $c_e \\cdot |f_e - 0| = c_e \\cdot f_e > U \\geq OPT$ to the objective. All other terms of the
objective are non-negative, so the solution would not be optimal. Subpath (subset) constraints, `cover_every_edge` and
additional edges only restrict the solutions, or add non-negative terms, so the argument holds with them as well. $\\square$

Therefore $T(U) = \\{e : c_e f_e > U\\}$ can be added to the trusted edges for safety: every optimal solution is made up
of $k$ source-to-sink paths (walks) covering $T(U)$, which is exactly what the safety optimizations (safe sequences,
fixing them to paths, fixing edges to 0) require.

The upper bound $U$ must be the objective value of a solution that is feasible for the **full** model: exactly $k$ paths
(walks), satisfying the subpath (subset) constraints with paths (walks) of at least the minimum weight, `cover_every_edge`,
the bounds of the weights, and including the penalty of the used additional edges. This module contains the heuristics
computing such solutions, and the mixin class `ObjectiveBoundTrustedEdgesMixin` implementing the optimization in the models.
"""

import heapq
import math
import numbers
import time
from collections import Counter, defaultdict, deque

from .logging import logger
from . import solverwrapper as sw

# Relative slack added to an upper bound U before comparing c_e * f_e > U, to be robust to floating point rounding
OBJECTIVE_UPPER_BOUND_RELATIVE_SLACK = 1e-9

# Tolerance used when checking the coverage of subpath (subset) constraints (a count or a length against a fraction of it)
COVERAGE_TOLERANCE = 1e-9

# Walks of the greedy decomposition with a smaller bottleneck are not extracted
GREEDY_MIN_BOTTLENECK = 1e-9

# Names of the heuristics computing the upper bound (see ObjectiveBoundTrustedEdgesMixin)
HEURISTIC_GREEDY = "greedy"
HEURISTIC_MIN_ERROR_FLOW_GREEDY = "min_error_flow_greedy"
HEURISTICS = (HEURISTIC_GREEDY, HEURISTIC_MIN_ERROR_FLOW_GREEDY)


def check_objective_upper_bound(objective_upper_bound, caller: str):
    """
    Validates `objective_upper_bound` (`None`, or a finite non-negative number) and returns it as a float (or `None`).
    """
    if objective_upper_bound is None:
        return None
    if isinstance(objective_upper_bound, bool) or not isinstance(objective_upper_bound, numbers.Real) \
            or not math.isfinite(objective_upper_bound) or objective_upper_bound < 0:
        logger.error(f"{caller}: objective_upper_bound must be a finite non-negative number, not {objective_upper_bound!r}")
        raise ValueError(f"objective_upper_bound must be a finite non-negative number, not {objective_upper_bound!r}")
    return float(objective_upper_bound)


def objective_upper_bound_with_slack(upper_bound: float) -> float:
    """Returns the upper bound enlarged by a tiny relative slack, to be robust to floating point rounding."""
    return upper_bound + OBJECTIVE_UPPER_BOUND_RELATIVE_SLACK * max(1.0, abs(upper_bound))


def walk_edge_counts(G, walk: list):
    """
    Returns the multiset (a `Counter`) of the edges of the source-to-sink walk of `G` (an stDAG or stDiGraph) going
    through the nodes `walk` (a list of nodes, without `G.source` and `G.sink`, as returned by the models).
    The empty walk `[]` gives an empty `Counter`. Returns `None` if some edge is not in `G`.
    """
    if len(walk) == 0:
        return Counter()
    nodes = [G.source] + list(walk) + [G.sink]
    counts = Counter(zip(nodes[:-1], nodes[1:]))
    if not all(G.has_edge(u, v) for (u, v) in counts):
        return None
    return counts


def _shortest_cycle_through(G, v, allowed) -> list:
    """
    Returns the nodes `[v, ..., v]` of a shortest cycle through `v` using only edges `(a, b)` with `allowed(a, b)`,
    or `None` if there is no such cycle.
    """
    parent = {}
    queue = deque()
    for w in G.successors(v):
        if not allowed(v, w):
            continue
        if w == v:
            return [v, v]
        if w not in parent:
            parent[w] = v
            queue.append(w)
    while queue:
        a = queue.popleft()
        for b in G.successors(a):
            if not allowed(a, b):
                continue
            if b == v:
                cycle = [v]
                node = a
                while node != v:
                    cycle.append(node)
                    node = parent[node]
                cycle.append(v)
                cycle.reverse()
                return cycle
            if b not in parent:
                parent[b] = a
                queue.append(b)
    return None


def _extend_walk_with_cycles(G, walk: list, weight: float, residual: dict, cycle_edges: set, edge_upper_bound,
                             max_insertions: int) -> list:
    """
    Repeatedly inserts into `walk` (a list of nodes) a cycle through one of its nodes, whose edges all have residual
    capacity larger than `weight / 2` (so that traversing it once more with weight `weight` decreases the absolute error
    of each of its edges), and subtracts `weight` from the residual capacity of its edges. Only the edges in `cycle_edges`
    (the edges inside strongly connected components) are used, and every edge is used at most `edge_upper_bound(edge)`
    times by the walk. Returns the extended walk.
    """
    multiplicity = Counter(zip(walk[:-1], walk[1:]))
    cycle_nodes = {u for (u, _) in cycle_edges}
    threshold = weight / 2

    def allowed(a, b):
        return (a, b) in cycle_edges and residual.get((a, b), 0) > threshold \
            and multiplicity[(a, b)] + 1 <= edge_upper_bound((a, b))

    for _ in range(max_insertions):
        cycle = None
        for position, v in enumerate(walk):
            if v in cycle_nodes:
                cycle = _shortest_cycle_through(G, v, allowed)
                if cycle is not None:
                    break
        if cycle is None:
            break
        walk = walk[:position] + cycle[:-1] + walk[position:]
        for edge in zip(cycle[:-1], cycle[1:]):
            residual[edge] = residual.get(edge, 0) - weight
            multiplicity[edge] += 1
    return walk


def widest_walks_greedy(
    G,
    capacity: dict,
    max_walks: int,
    min_bottleneck: float = GREEDY_MIN_BOTTLENECK,
    cycle_edges: set = None,
    edge_upper_bound=None,
    max_cycle_insertions: int = None,
) -> list:
    """
    Greedy decomposition into heaviest walks: at most `max_walks` times, finds a source-to-sink walk of `G` (an stDAG or
    stDiGraph) maximizing the minimum residual capacity of its edges (its *bottleneck*), and subtracts the bottleneck from
    the residual capacity of its edges. In a DAG, this is the usual maximum-bottleneck greedy decomposition.

    - `capacity` maps the edges of `G` not incident to `G.source` or `G.sink` to their (initial) capacity; missing edges
      have capacity 0, and edges of capacity 0 are never used. The edges incident to `G.source` or `G.sink` have infinite
      capacity, but every walk uses at least one other edge.
    - The walks are found with Dijkstra's algorithm for widest paths, so they are paths, except that in a graph with
      cycles a walk can end in its first node.
    - If `cycle_edges` (the edges inside strongly connected components) is given, then every walk is extended with cycles
      through its nodes, while this decreases the absolute errors (see `_extend_walk_with_cycles`), with at most
      `max_cycle_insertions` cycles in total (default: the number of edges), and at most `edge_upper_bound(edge)`
      traversals of every edge by a walk.

    Returns a list of pairs `(walk, bottleneck)`, where `walk` is a list of nodes without `G.source` and `G.sink`,
    in non-increasing order of bottleneck. It stops earlier if the largest bottleneck is at most `min_bottleneck`.
    """
    if max_cycle_insertions is None:
        max_cycle_insertions = G.number_of_edges()
    if edge_upper_bound is None:
        edge_upper_bound = lambda edge: 1
    residual = dict(capacity)
    starts = set(G.successors(G.source))
    ends = [v for v in G.predecessors(G.sink)]
    walks = []

    for _ in range(max_walks):
        # best[v] = largest bottleneck of a walk with at least one edge, from a start node to v
        best = {}
        pred = {}
        heap = []
        for u in starts:
            for w in G.successors(u):
                if w == G.sink:
                    continue
                c = residual.get((u, w), 0)
                if c > best.get(w, 0):
                    best[w] = c
                    pred[w] = u
                    heapq.heappush(heap, (-c, w))
        done = set()
        while heap:
            negative_value, v = heapq.heappop(heap)
            if v in done or -negative_value < best[v]:
                continue
            done.add(v)
            # The walks through a start node can also start there, with infinite bottleneck: they were relaxed above
            if v in starts:
                continue
            for w in G.successors(v):
                if w == G.sink or w in done:
                    continue
                c = min(best[v], residual.get((v, w), 0))
                if c > best.get(w, 0):
                    best[w] = c
                    pred[w] = v
                    heapq.heappush(heap, (-c, w))

        end = None
        bottleneck = min_bottleneck
        for v in ends:
            if best.get(v, 0) > bottleneck:
                end = v
                bottleneck = best[v]
        if end is None:
            break

        walk = [end]
        node = end
        for _ in range(G.number_of_nodes() + 1):
            node = pred[node]
            walk.append(node)
            if node in starts:
                break
        else:
            logger.error(f"{__name__}: could not reconstruct a walk of the greedy decomposition")
            raise Exception("Could not reconstruct a walk of the greedy decomposition.")
        walk.reverse()

        for edge in zip(walk[:-1], walk[1:]):
            residual[edge] = residual.get(edge, 0) - bottleneck
        if cycle_edges and max_cycle_insertions > 0:
            length = len(walk)
            walk = _extend_walk_with_cycles(G, walk, bottleneck, residual, cycle_edges, edge_upper_bound, max_cycle_insertions)
            # Every inserted cycle has at least one node
            max_cycle_insertions -= len(walk) - length
        walks.append((walk, bottleneck))

    return walks


def _widest_paths_from(G, sources: set, capacity: dict):
    """
    Dijkstra's algorithm for widest paths from the nodes in `sources` (of infinite bottleneck), over the edges of `G` not
    entering `G.sink`, where the capacity of an edge is `max(0, capacity[edge])` (missing edges have capacity 0). Returns
    the dictionaries `best` (node -> largest bottleneck of a path from a source; unreachable nodes are missing) and `pred`
    (node -> previous node on such a path; missing for the sources).
    """
    best = {v: float("inf") for v in sources}
    pred = {}
    heap = [(-best[v], v) for v in sources]
    done = set()
    while heap:
        negative_value, v = heapq.heappop(heap)
        if v in done or -negative_value < best[v]:
            continue
        done.add(v)
        for w in G.successors(v):
            if w == G.sink or w in done:
                continue
            c = min(best[v], max(0, capacity.get((v, w), 0)))
            if w not in best or c > best[w]:
                best[w] = c
                pred[w] = v
                heapq.heappush(heap, (-c, w))
    return best, pred


def _path_to(pred: dict, target) -> list:
    """The nodes of the path to `target` in the tree `pred` of `_widest_paths_from`, starting at a source."""
    path = [target]
    while path[-1] in pred:
        path.append(pred[path[-1]])
    path.reverse()
    return path


def complete_walk_through(G, capacity: dict, sequence: list) -> list:
    """
    Returns the nodes (without `G.source` and `G.sink`) of a source-to-sink walk of `G` traversing the edges of
    `sequence` in this order, where the part before the first edge, the gaps between consecutive edges, and the part
    after the last edge are widest paths w.r.t. `capacity`. Returns `None` if there is no such walk.
    An edge of `sequence` leaving `G.source` (entering `G.sink`) must be its first (last) edge.
    """
    starts = set(G.successors(G.source))
    ends = set(G.predecessors(G.sink))
    sequence = list(sequence)
    must_start = must_end = None
    if len(sequence) > 0 and sequence[0][0] == G.source:
        must_start = sequence.pop(0)[1]
    if len(sequence) > 0 and sequence[-1][1] == G.sink:
        must_end = sequence.pop()[0]
    if any(u == G.source or v == G.sink for (u, v) in sequence):
        return None

    if must_start is not None:
        walk = [must_start]
    elif len(sequence) == 0:
        walk = [must_end] if must_end in starts else None
        if walk is None:
            best, pred = _widest_paths_from(G, starts, capacity)
            if must_end not in best:
                return None
            walk = _path_to(pred, must_end)
        return walk
    elif sequence[0][0] in starts:
        walk = [sequence[0][0]]
    else:
        best, pred = _widest_paths_from(G, starts, capacity)
        if sequence[0][0] not in best:
            return None
        walk = _path_to(pred, sequence[0][0])

    targets = [u for (u, _) in sequence] + ([must_end] if must_end is not None else [])
    heads = [v for (_, v) in sequence] + [None]
    for target, head in zip(targets, heads):
        if walk[-1] != target:
            best, pred = _widest_paths_from(G, {walk[-1]}, capacity)
            if target not in best:
                return None
            walk += _path_to(pred, target)[1:]
        if head is not None:
            walk.append(head)

    if must_end is None and walk[-1] not in ends:
        best, pred = _widest_paths_from(G, {walk[-1]}, capacity)
        reachable_ends = [v for v in ends if v in best and v != walk[-1]]
        if len(reachable_ends) == 0:
            return None
        walk += _path_to(pred, max(reachable_ends, key=lambda v: best[v]))[1:]
    return walk


def detour_walk_through(G, capacity: dict, walk: list, sequence: list, reachable) -> list:
    """
    Returns the walk obtained from `walk` (a list of nodes) by inserting, at its first node `v` from which the edges of
    `sequence` can be traversed in this order and `v` can be reached again, a closed walk from `v` traversing them and
    returning to `v`, whose connecting parts are widest paths w.r.t. `capacity`. The new walk uses all edges of `walk`.
    `reachable(u)` is the set of nodes reachable from `u`. Returns `None` if there is no such node (e.g. in a DAG).
    """
    if len(sequence) == 0 or any(u == G.source or v == G.sink for (u, v) in sequence):
        return None
    first, last = sequence[0][0], sequence[-1][1]
    for position, v in enumerate(walk):
        if first not in reachable(v) or v not in reachable(last):
            continue
        detour = [v]
        feasible = True
        for target, head in zip([u for (u, _) in sequence] + [v], [w for (_, w) in sequence] + [None]):
            if detour[-1] != target or (head is None and len(detour) == 1):
                best, pred = _widest_paths_from(G, {detour[-1]}, capacity)
                if target not in best or (target == detour[-1] and target not in pred):
                    feasible = False
                    break
                detour += _path_to(pred, target)[1:]
            if head is not None:
                detour.append(head)
        if feasible and len(detour) > 1 and detour[-1] == v:
            return walk[:position] + detour + walk[position + 1:]
    return None


def any_source_sink_walk(G, avoid_edges: set = frozenset()) -> list:
    """
    Returns the nodes (without `G.source` and `G.sink`) of a shortest source-to-sink walk of `G` using at least one
    node, preferably not using the edges in `avoid_edges`. Returns `None` if there is no such walk.
    """
    for forbidden in (avoid_edges, frozenset()):
        parent = {G.source: None}
        queue = deque([G.source])
        while queue:
            u = queue.popleft()
            for v in G.successors(u):
                if v in parent or (u, v) in forbidden:
                    continue
                if v == G.sink:
                    if u == G.source:
                        continue
                    walk = [u]
                    while parent[walk[-1]] != G.source:
                        walk.append(parent[walk[-1]])
                    return list(reversed(walk))
                parent[v] = u
                queue.append(v)
    return None


def min_error_flow_values(
    G,
    flows: dict,
    error_scaling: dict,
    zero_edges: set,
    solver_options: dict,
    time_limit: float,
):
    """
    Solves the linear program of the flow $y$ on the edges of `G` (an stDAG or stDiGraph; flow conservation at every node
    except `G.source` and `G.sink`) minimizing $\\sum_e c_e |f_e - y_e|$ over the edges $e$ in `flows`, with $y_e = 0$ for
    the edges in `zero_edges`. Returns the dictionary `edge -> y_e`, or `None` if the LP was not solved to optimality.
    """
    if len(flows) == 0:
        return None
    solver = sw.SolverWrapper(**{**solver_options, "time_limit": time_limit, "log_to_console": "false"})
    edges = list(G.edges())
    upper_bound = float(sum(flows.values())) + 1.0
    y = solver.add_variables(
        edges, name_prefix="obmef_y", lb=0,
        ub={e: 0.0 if e in zero_edges else upper_bound for e in edges}, var_type="continuous",
    )
    counted_edges = list(flows)
    err = solver.add_variables(counted_edges, name_prefix="obmef_err", lb=0, ub=upper_bound, var_type="continuous")
    for v in G.nodes():
        if v == G.source or v == G.sink:
            continue
        solver.add_constraint(
            solver.quicksum(y[(u, v)] for u in G.predecessors(v)) - solver.quicksum(y[(v, w)] for w in G.successors(v)) == 0,
            name=f"obmef_cons_v={v}",
        )
    for e in counted_edges:
        solver.add_constraint(err[e] + y[e] >= flows[e], name=f"obmef_a_{e}")
        solver.add_constraint(err[e] - y[e] >= -flows[e], name=f"obmef_b_{e}")
    solver.set_objective(solver.quicksum(error_scaling.get(e, 1) * err[e] for e in counted_edges), sense="minimize")
    solver.optimize()
    if solver.get_model_status() not in ("kOptimal", 2):
        return None
    values = solver.get_values(y)
    return {e: max(0.0, float(values[e])) for e in edges}


def refit_weights_least_absolute_errors(
    walks_edge_counts: list,
    flows: dict,
    error_scaling: dict,
    weight_type: type,
    max_weight: float,
    covering_walks: list,
    min_weight: float,
    solver_options: dict,
    time_limit: float,
):
    """
    Given fixed walks (as edge multisets, see `walk_edge_counts`), finds their weights $w_i \\in [0, \\text{max_weight}]$
    (integer if `weight_type` is `int`) minimizing $\\sum_e c_e |f_e - \\sum_i w_i \\cdot \\text{count}_i(e)|$ over the
    edges $e$ in `flows`, such that every constraint $j$ is covered by some walk in `covering_walks[j]` of weight at least
    `min_weight`. This is a small (M)ILP (an LP for float weights without constraints).

    Returns the list of weights, or `None` if no solution was found (e.g. some constraint has no covering walk).
    """
    n = len(walks_edge_counts)
    if n == 0 or any(len(walks) == 0 for walks in covering_walks) or min_weight > max_weight:
        return None

    through = defaultdict(list)
    for i, counts in enumerate(walks_edge_counts):
        for e, multiplicity in counts.items():
            if e in flows:
                through[e].append((i, multiplicity))
    covered_edges = [e for e in flows if len(through[e]) > 0]
    if len(covered_edges) == 0:
        # The weights do not change the objective: we just cover the constraints
        weights = [0] * n
        for walks in covering_walks:
            weights[walks[0]] = int(math.ceil(min_weight)) if weight_type == int else float(min_weight)
        return weights

    solver = sw.SolverWrapper(**{**solver_options, "time_limit": time_limit, "log_to_console": "false"})
    var_type = "integer" if weight_type == int else "continuous"
    w = solver.add_variables(list(range(n)), name_prefix="obrw_w", lb=0, ub=max_weight, var_type=var_type)
    max_multiplicity = max(max(counts.values(), default=1) for counts in walks_edge_counts)
    err_upper_bound = max(flows.values()) + n * max_multiplicity * max_weight + 1
    err = solver.add_variables(covered_edges, name_prefix="obrw_err", lb=0, ub=err_upper_bound, var_type="continuous")
    for e in covered_edges:
        explained = solver.quicksum(multiplicity * w[i] for (i, multiplicity) in through[e])
        solver.add_constraint(err[e] + explained >= flows[e], name=f"obrw_a_{e}")
        solver.add_constraint(err[e] - explained >= -flows[e], name=f"obrw_b_{e}")

    if len(covering_walks) > 0 and min_weight > 0:
        positive = solver.add_variables(list(range(n)), name_prefix="obrw_pos", lb=0, ub=1, var_type="binary")
        for i in range(n):
            solver.add_constraint(w[i] - min_weight * positive[i] >= 0, name=f"obrw_pos_{i}")
        for j, walks in enumerate(covering_walks):
            solver.add_constraint(solver.quicksum(positive[i] for i in walks) >= 1, name=f"obrw_cov_{j}")

    solver.set_objective(solver.quicksum(error_scaling.get(e, 1) * err[e] for e in covered_edges), sense="minimize")
    solver.optimize()
    status = solver.get_model_status()
    if status not in ("kOptimal", 2) and not (status == "kTimeLimit" and solver.has_feasible_solution()):
        return None
    values = solver.get_values(w)
    if weight_type == int:
        return [int(min(max_weight, max(0, round(values[i])))) for i in range(n)]
    return [float(min(max_weight, max(0.0, values[i]))) for i in range(n)]


def covering_walks_of_subpath_constraints(model, walks_edge_counts: list) -> list:
    """
    For every subpath constraint given as input to the DAG model `model`, the indices of the walks (edge multisets) covering
    it, with the same coverage condition as in `AbstractPathModelDAG._encode_subpath_constraints()`.
    """
    covering_walks = []
    for constraint in model.subpath_constraints[:model.num_input_subpath_constraints]:
        if model.subpath_constraints_coverage_length is None:
            lengths = [1] * len(constraint)
            coverage_fraction = model.subpath_constraints_coverage
        else:
            lengths = [model.G[u][v].get(model.length_attr, 1) for (u, v) in constraint]
            coverage_fraction = model.subpath_constraints_coverage_length
        required_length = sum(lengths) * coverage_fraction - COVERAGE_TOLERANCE
        covering_walks.append([
            i for i, counts in enumerate(walks_edge_counts)
            if sum(length for edge, length in zip(constraint, lengths) if counts.get(edge, 0) > 0) >= required_length
        ])
    return covering_walks


def coverings_to_keep(model, coverings: list) -> list:
    """The covering walks (as returned by `covering_walks_of_subpath_constraints`) that a re-fit of the weights keeps
    covered with a walk of the minimum weight: all of them, or, with partially used constraints (flowpaths/utils/
    subpathused.py), only the covered ones (an uncovered soft constraint is left out; the evaluation of the solution
    checks the requirement)."""
    hook = getattr(model, "_objective_bound_constraints_requirement", None)
    if hook is None or hook() is None:
        return coverings
    return [c for c in coverings if len(c) > 0]


def covering_walks_of_subset_constraints(model, walks_edge_counts: list) -> list:
    """
    For every subset constraint given as input to the model `model` (on a graph with cycles), the indices of the walks
    covering it, with the same coverage condition as in `AbstractWalkModelDiGraph._encode_subset_constraints()`.
    """
    covering_walks = []
    for constraint in model.subset_constraints[:model.num_input_subset_constraints]:
        constraint_as_set = set(constraint)
        required_edges = len(constraint_as_set) * model.subset_constraints_coverage - COVERAGE_TOLERANCE
        covering_walks.append([
            i for i, counts in enumerate(walks_edge_counts)
            if sum(1 for edge in constraint_as_set if counts.get(edge, 0) > 0) >= required_edges
        ])
    return covering_walks


def subset_constraint_sequences(model) -> list:
    """The subset constraints of `model` given as input, every edge once, in the order of its first occurrence."""
    return [list(dict.fromkeys(constraint)) for constraint in model.subset_constraints[:model.num_input_subset_constraints]]


class ObjectiveBoundTrustedEdgesMixin:
    """
    Implements the *objective-bound trusted edges* optimization (see the module documentation) for the models
    minimizing the sum of the (scaled) absolute errors of the edges, plus the penalty of the used additional edges:
    [`kLeastAbsErrors`](k-least-absolute-errors.md) and [`kLeastAbsErrorsCycles`](k-least-absolute-errors-cycles.md).

    Given an upper bound $U$ on the optimum, the edges in $T(U) = \\{e : c_e f_e > U\\}$ are added to the trusted edges
    for safety. $U$ is the smallest of:

    - the parameter `objective_upper_bound` of the model (given by the user, or by
      [NumPathsOptimization](numpathsoptimization.md): the optimum with one path fewer);
    - the objective values of heuristic solutions that are feasible for the model (greedy decompositions into the
      $k$ heaviest paths or walks, of the flow or of a minimum-error flow, whose weights are then re-fitted by a
      small (M)ILP); a heuristic solution that does not satisfy all constraints of the model is not used;
    - if `objective_bound_incumbent_time` > 0, the objective value of the best solution found by the solver within
      this time: if it trusts new edges, then the model is rebuilt with them and solved within the remaining time.

    The model classes call `_init_objective_bound()` at the beginning of their constructor,
    `_apply_objective_bound_trusted_edges()` after the constructor of their parent class (so that the trusted edges are
    known before the safety optimizations are applied), and implement the `_objective_bound_*` hooks below.
    """

    # Defaults of the optimization options
    optimize_with_objective_bound_trusted_edges = True
    objective_bound_incumbent_time = 0
    objective_bound_heuristics = HEURISTICS
    # Time limit of each (M)ILP solved by the heuristics
    objective_bound_heuristics_time_limit = 10
    # The U-trusted sequences (see flowpaths/utils/trustedsequences.py; kLeastAbsErrors on DAGs)
    optimize_with_objective_bound_trusted_sequences = False
    objective_bound_trusted_sequences_seeds = "all"
    objective_bound_trusted_sequences_time_limit = 10.0

    # ------------------------------------------------------------------ hooks implemented by the models
    def _objective_bound_is_supported(self) -> bool:
        """Whether the optimization is implemented for this instance of the model."""
        return True

    def _objective_bound_trusted_edges_are_used(self) -> bool:
        """Whether the safety optimizations enabled in the model use the trusted edges."""
        raise NotImplementedError

    def _objective_bound_trusted_sequences_supported(self) -> bool:
        """Whether the U-trusted sequences apply: an objective that is a sum of scaled absolute errors, on a DAG."""
        return False

    def _objective_bound_cover_every_edge(self) -> bool:
        """Whether every edge that is not ignored, and not an additional edge, must be covered."""
        return False

    def _objective_bound_allow_empty_walks(self) -> bool:
        raise NotImplementedError

    def _objective_bound_edge_upper_bound(self, edge) -> int:
        """Maximum number of times a path (walk) can use `edge`."""
        return 1

    def _objective_bound_cycle_edges(self) -> set:
        """The edges inside strongly connected components (none in a DAG), which the greedy heuristic can use repeatedly."""
        return set()

    def _objective_bound_weight_ub(self) -> float:
        """The upper bound on the path (walk) weights in the model."""
        return self.w_max

    def _objective_bound_product_ub(self, edge) -> float:
        """The upper bound on the flow explained by one path (walk) on `edge` (a product variable of the model)."""
        return self.w_max

    def _objective_bound_error_ub(self, edge) -> float:
        """The upper bound on the error variable of `edge` in the model."""
        return self.w_max

    def _objective_bound_reachable(self, node) -> set:
        """The set of nodes reachable from `node`, if walks can contain cycles (`None` otherwise)."""
        return None

    def _objective_bound_min_weight(self) -> float:
        """Minimum weight of a path (walk) covering a subpath (subset) constraint."""
        raise NotImplementedError

    def _objective_bound_covering_walks(self, walks_edge_counts: list) -> list:
        """For every subpath (subset) constraint given as input, the list of indices of the walks covering it."""
        raise NotImplementedError

    def _objective_bound_constraint_sequences(self) -> list:
        """The subpath (subset) constraints given as input, as lists of edges."""
        raise NotImplementedError

    def _objective_bound_constraints_requirement(self):
        """`None` if every constraint given as input must be covered; with partially used constraints (see
        flowpaths/utils/subpathused.py), `(weights, required, soft)`: the constraints with `soft[j]` False must be covered,
        and the covered soft ones must reach `required`."""
        return None

    def _objective_bound_required_sequences(self) -> list:
        """
        Lists of edges that the model enforces to appear in some path (walk) of any weight, besides the subpath (subset)
        constraints, for example the external safe paths.
        """
        return []

    def _objective_bound_solution_walks_and_weights(self):
        """The paths (walks) and weights of the solution of the model."""
        raise NotImplementedError

    def _objective_bound_incumbent_walks_and_weights(self):
        """The paths (walks) and weights of the incumbent solution stored by the solver at the time limit."""
        raise NotImplementedError

    # ------------------------------------------------------------------ errors of the objective
    def _objective_bound_edge_cost(self, edge, flow_value: float, explained_flow: float) -> float:
        """The contribution of `edge` to the objective, when the paths (walks) explain `explained_flow` on it."""
        error = abs(flow_value - explained_flow)
        if self.weight_type == int:
            # The error variables are integer, so they take the ceiling of the absolute difference
            error = math.ceil(error)
        return self.edge_error_scaling.get(edge, 1) * error

    def _objective_bound_uncovered_edge_cost(self, edge, flow_value: float) -> float:
        """A lower bound on the contribution of `edge` to the objective, when no path (walk) of positive weight uses it."""
        return self.edge_error_scaling.get(edge, 1) * flow_value

    # ------------------------------------------------------------------ initialization
    def _init_objective_bound(self, objective_upper_bound, init_kwargs: dict):
        """Called at the beginning of the constructor of the model."""
        self.objective_upper_bound = check_objective_upper_bound(objective_upper_bound, type(self).__name__)
        # The arguments of the constructor, to rebuild the model after the incumbent phase
        self._objective_bound_init_kwargs = {
            name: value for name, value in init_kwargs.items() if name not in ("self", "__class__")
        }
        self.objective_bound_trusted_edges = set()
        # The best heuristic solution (objective value, walks), used as incumbent if the solver finds no better one
        self._objective_bound_heuristic_solution = None
        self._objective_bound_heuristic_weights = None
        # The walks of an incumbent stored by this class (instead of the edge values of the solver)
        self._objective_bound_incumbent_walks = None

    def _objective_bound_counted_edges(self) -> list:
        """The edges whose error counts in the objective."""
        return [e for e in self.G.edges() if e not in self.edges_to_ignore and e not in self.additional_edges]

    def _objective_bound_trusted_edges_for(self, upper_bound: float) -> set:
        """The set T(U) of the edges that every optimal solution covers with a path (walk) of positive weight."""
        threshold = objective_upper_bound_with_slack(upper_bound)
        return {
            e for e in self._objective_bound_counted_edges()
            if self._objective_bound_uncovered_edge_cost(e, self.G.edges[e][self.flow_attr]) > threshold
        }

    def _apply_objective_bound_trusted_edges(self):
        """
        Computes the upper bound U and adds T(U) to the trusted edges for safety. It must be called after the constructor
        of the parent class, and before the safety optimizations are applied.
        """
        self.optimize_with_objective_bound_trusted_edges = self.optimization_options.get(
            "optimize_with_objective_bound_trusted_edges", ObjectiveBoundTrustedEdgesMixin.optimize_with_objective_bound_trusted_edges)
        self.objective_bound_incumbent_time = self.optimization_options.get(
            "objective_bound_incumbent_time", ObjectiveBoundTrustedEdgesMixin.objective_bound_incumbent_time)
        self.objective_bound_heuristics = self.optimization_options.get(
            "objective_bound_heuristics", ObjectiveBoundTrustedEdgesMixin.objective_bound_heuristics)
        # Set by NumPathsOptimization, or when the model is rebuilt after the incumbent phase
        self._objective_upper_bound_source = self.optimization_options.get("objective_upper_bound_source", "user")
        self._init_objective_bound_trusted_sequences_options()

        if isinstance(self.objective_bound_incumbent_time, bool) or not isinstance(self.objective_bound_incumbent_time, numbers.Real) \
                or self.objective_bound_incumbent_time < 0:
            logger.error(f"{__name__}: objective_bound_incumbent_time must be a non-negative number, not {self.objective_bound_incumbent_time!r}")
            raise ValueError(f"objective_bound_incumbent_time must be a non-negative number, not {self.objective_bound_incumbent_time!r}")
        if isinstance(self.objective_bound_heuristics, str) or not all(h in HEURISTICS for h in self.objective_bound_heuristics):
            logger.error(f"{__name__}: objective_bound_heuristics must be a list with elements in {HEURISTICS}, not {self.objective_bound_heuristics!r}")
            raise ValueError(f"objective_bound_heuristics must be a list with elements in {HEURISTICS}, not {self.objective_bound_heuristics!r}")

        stats = self.solve_statistics
        stats["objective_upper_bound"] = None
        stats["objective_upper_bound_source"] = None
        stats["objective_bound_trusted_edges"] = 0

        if self.trusted_edges_for_safety is None:
            self.trusted_edges_for_safety = set()

        if not self.optimize_with_objective_bound_trusted_edges or not self._objective_bound_is_supported():
            return
        if not self._objective_bound_trusted_edges_are_used():
            logger.debug(f"{__name__}: the enabled safety optimizations do not use trusted edges, so no objective upper bound is computed")
            return
        if self._objective_bound_cover_every_edge():
            # Every edge is covered in every solution, so all edges are already trusted
            logger.debug(f"{__name__}: cover_every_edge is set, so all edges are already trusted")
            return

        start_time = time.perf_counter()
        candidates = {}
        if self.objective_upper_bound is not None:
            candidates[self._objective_upper_bound_source] = self.objective_upper_bound
        if len(self.objective_bound_heuristics) > 0:
            candidates.update(self._objective_bound_heuristic_upper_bounds())
            # Cover then weights (see flowpaths/utils/coverweights.py): one minimum cover of T(U), with the best U so far
            from flowpaths.utils import coverweights
            if coverweights.is_enabled(self):
                values = [value for value in candidates.values() if value is not None]
                upper_bound = min(values) if len(values) > 0 else None
                solution = coverweights.objective_bound_heuristic(self, upper_bound)
                value = None if solution is None else self._objective_bound_evaluate(*solution)
                self._objective_bound_record_heuristic_solution(value, None if solution is None else solution[0])
                candidates[coverweights.HEURISTIC_MIN_COVER] = value
                stats["cover_weights_objective"] = value
                stats["cover_weights_previous_upper_bound"] = upper_bound
        stats["objective_bound_time"] = time.perf_counter() - start_time
        stats["objective_upper_bound_candidates"] = dict(candidates)

        feasible = {source: value for source, value in candidates.items() if value is not None}
        if len(feasible) == 0:
            logger.info(f"{__name__}: no objective upper bound available")
            return
        source = min(feasible, key=lambda name: feasible[name])
        self._objective_bound_set_upper_bound(feasible[source], source)

    def _objective_bound_set_upper_bound(self, upper_bound: float, source: str):
        """Adds T(upper_bound) to the trusted edges, and records the statistics."""
        trusted_edges = self._objective_bound_trusted_edges_for(upper_bound)
        new_edges = trusted_edges - self.trusted_edges_for_safety
        self.trusted_edges_for_safety |= trusted_edges
        self.objective_bound_trusted_edges = trusted_edges

        stats = self.solve_statistics
        stats["objective_upper_bound"] = upper_bound
        stats["objective_upper_bound_source"] = source
        stats["objective_bound_trusted_edges"] = len(trusted_edges)
        stats["objective_bound_new_trusted_edges"] = len(new_edges)
        if len(trusted_edges) > 0:
            stats["optimizations_applied"].add("optimize_with_objective_bound_trusted_edges")
        logger.info(
            f"{__name__}: objective upper bound U = {upper_bound} (source: {source}) trusts {len(trusted_edges)} edges "
            f"({len(new_edges)} new ones)"
        )
        self._objective_bound_prepare_trusted_sequences(upper_bound, source)

    # ------------------------------------------------------------------ feasibility and objective of a solution
    def _objective_bound_evaluate(self, walks: list, weights: list):
        """
        Returns the objective value of the solution made up of the `walks` (lists of nodes of the internal graph,
        without its global source and sink) with the `weights`, if this solution is feasible for the model, and `None`
        otherwise. The weights are first rounded (for integer weights) and clipped to their bounds. If a subpath (subset)
        constraint is covered only by walks of weight smaller than the minimum weight, the largest of these weights is
        raised to the minimum weight (this repairs the tolerances of the solvers).

        The objective value is computed from the flow values, the walks and the weights, not from the solver variables.
        """
        if len(walks) != self.k or len(weights) != self.k:
            return None
        walks_edge_counts = []
        for walk in walks:
            counts = walk_edge_counts(self.G, walk)
            if counts is None:
                return None
            if len(counts) == 0 and not self._objective_bound_allow_empty_walks():
                return None
            if any(multiplicity > self._objective_bound_edge_upper_bound(e) for e, multiplicity in counts.items()):
                return None
            walks_edge_counts.append(counts)

        weight_ub = self._objective_bound_weight_ub()
        if self.weight_type == int:
            weights = [int(min(math.floor(weight_ub + 1e-9), max(0, round(w)))) for w in weights]
        else:
            weights = [float(min(weight_ub, max(0.0, w))) for w in weights]

        for sequence in self._objective_bound_required_sequences():
            if not any(all(counts.get(e, 0) > 0 for e in sequence) for counts in walks_edge_counts):
                return None

        min_weight = self._objective_bound_min_weight()
        coverings = self._objective_bound_covering_walks(walks_edge_counts)
        requirement = self._objective_bound_constraints_requirement()
        if requirement is None:
            for covering in coverings:
                if any(weights[i] >= min_weight for i in covering):
                    continue
                if len(covering) == 0 or min_weight > weight_ub:
                    return None
                heaviest = max(covering, key=lambda i: weights[i])
                weights[heaviest] = int(math.ceil(min_weight)) if self.weight_type == int else float(min_weight)
        else:
            # Partially used constraints (flowpaths/utils/subpathused.py): the constraints covered by a walk of the
            # minimum weight must meet the requirement; if they do not, the other covered constraints are repaired as
            # above (the heaviest of their walks raised to the minimum weight), the heaviest constraints first
            from flowpaths.utils import subpathused
            constraint_weights, required, soft = requirement
            used = [any(weights[i] >= min_weight for i in covering) for covering in coverings]
            # the hard constraints (forced, see AbstractPathModelDAG._apply_forced_used_constraints) as above
            for j, covering in enumerate(coverings):
                if soft[j] or used[j]:
                    continue
                if len(covering) == 0 or min_weight > weight_ub:
                    return None
                heaviest = max(covering, key=lambda i: weights[i])
                weights[heaviest] = int(math.ceil(min_weight)) if self.weight_type == int else float(min_weight)
            used = [any(weights[i] >= min_weight for i in covering) for covering in coverings]
            constraint_weights = [w if s else 0.0 for w, s in zip(constraint_weights, soft)]
            order = sorted(range(len(coverings)), key=lambda j: -constraint_weights[j])
            for j in order:
                if subpathused.meets_requirement(used, constraint_weights, required):
                    break
                if used[j] or len(coverings[j]) == 0 or min_weight > weight_ub:
                    continue
                heaviest = max(coverings[j], key=lambda i: weights[i])
                weights[heaviest] = int(math.ceil(min_weight)) if self.weight_type == int else float(min_weight)
                used = [any(weights[i] >= min_weight for i in covering) for covering in coverings]
            if not subpathused.meets_requirement(used, constraint_weights, required):
                return None

        used_edges = set()
        for counts in walks_edge_counts:
            used_edges.update(counts)
        counted_edges = self._objective_bound_counted_edges()
        if self._objective_bound_cover_every_edge():
            if any(e not in used_edges for e in counted_edges):
                return None

        # The flow explained by a walk on an edge (a product variable of the model), and the error of an edge,
        # are bounded in the model
        def exceeds(value, bound):
            return value > bound * (1 + COVERAGE_TOLERANCE) + COVERAGE_TOLERANCE

        counted = set(counted_edges)
        explained_flow = defaultdict(float)
        for counts, weight in zip(walks_edge_counts, weights):
            if weight == 0:
                continue
            for e, multiplicity in counts.items():
                if e in counted and exceeds(multiplicity * weight, self._objective_bound_product_ub(e)):
                    return None
                explained_flow[e] += multiplicity * weight
        objective = 0
        for e in counted_edges:
            flow_value = self.G.edges[e][self.flow_attr]
            explained = explained_flow.get(e, 0)
            error = abs(flow_value - explained)
            if exceeds(math.ceil(error) if self.weight_type == int else error, self._objective_bound_error_ub(e)):
                return None
            objective += self._objective_bound_edge_cost(e, flow_value, explained)
        if len(self.additional_edges) > 0:
            objective += self.additional_edges_lambda * sum(1 for e in self.additional_edges if e in used_edges)
        # The weights of the evaluated solution (after rounding, clipping and repairs), for _objective_bound_record_heuristic_solution
        self._objective_bound_last_evaluated_weights = list(weights)
        return objective

    def get_objective_upper_bound_for_more_paths(self):
        """
        Returns the objective value of the solution of the model, computed from its paths (walks) and weights. Adding
        paths (walks) of weight 0 to the solution (copies of its paths) gives a feasible solution with the same objective
        value, so this is an upper bound on the optimum of the same model with **more** paths (walks), which can be passed
        as its `objective_upper_bound`. [NumPathsOptimization](numpathsoptimization.md) does this automatically.

        Returns `None` if the model is not solved, or if the optimization is not supported for this model.
        """
        if not self.is_solved() or not self._objective_bound_is_supported():
            return None
        if getattr(self, "_component_split", None) is not None:
            # Solved on the weakly connected components (see utils/componentsplit.py): the merged solution
            solution = self.get_solution(**{self._objective_bound_remove_empty_keyword(): False})
            walks = solution.get("_paths_internal", solution.get("_walks_internal", solution.get("paths", solution.get("walks"))))
            weights = list(solution["weights"])
        else:
            walks, weights = self._objective_bound_solution_walks_and_weights()
        walks, weights = list(walks), list(weights)
        # Copies of weight 0 of a walk keep the solution feasible, with the same objective value
        nonempty = [walk for walk in walks if len(walk) > 0]
        if len(nonempty) > 0 and len(walks) < self.k:
            walks += [nonempty[0]] * (self.k - len(walks))
            weights += [0] * (self.k - len(weights))
        return self._objective_bound_evaluate(walks, weights)

    def get_objective_lowerbound_for_any_k(self):
        """
        A lower bound on the optimum of this model for **every** number of paths (walks): the distance
        $\\min_g \\sum_e c_e |f_e - g_e|$ from the flow values to the nearest flow $g$ of the graph (non-negative, conserved at
        every node except the global source and sink; the ignored and additional edges free, without cost). The flow explained by any
        solution is such a flow, and its objective is at least this distance (the penalties of the additional edges,
        the integrality of the weights and the constraints only add to it). One linear program, computed once and cached.
        Used by [NumPathsOptimization](numpathsoptimization.md) to decide its delta stopping rule without solving the next
        model. Returns `None` if the LP was not solved.
        """
        cached = getattr(self, "_objective_lowerbound_for_any_k", "unset")
        if cached != "unset":
            return cached
        value = None
        try:
            counted = self._objective_bound_counted_edges()
            flows = {e: float(self.G.edges[e][self.flow_attr]) for e in counted}
            scaling = getattr(self, "edge_error_scaling", {}) or {}
            options = {key: v for key, v in (self.solver_options or {}).items()
                       if key not in ("objective_cutoff", "objective_target", "build_time_limit")}
            time_limit = min(10.0, float(options.get("time_limit", sw.SolverWrapper.time_limit)))
            corrected = min_error_flow_values(self.G, flows, scaling, set(), options, time_limit)
            if corrected is not None:
                value = sum(scaling.get(e, 1) * abs(flows[e] - corrected[e]) for e in flows)
                # the LP is solved with the solver tolerance: a slightly smaller value stays a lower bound
                tolerance = float(options.get("tolerance", sw.SolverWrapper.tolerance))
                value = max(0.0, value - tolerance * (1.0 + abs(value)) - tolerance * len(flows))
        except Exception as e:  # a bound only
            logger.debug(f"{__name__}: the lower bound for any k failed: {e}")
            value = None
        self._objective_lowerbound_for_any_k = value
        return value

    def _objective_bound_remove_empty_keyword(self) -> str:
        """The keyword argument of `get_solution()` removing the empty paths (walks)."""
        return "remove_empty_paths"

    # ------------------------------------------------------------------ heuristic upper bounds
    def _objective_bound_uncovered_sequences(self, walks: list) -> list:
        """The constraints (and required sequences) not covered by any of the `walks` (weights are not considered)."""
        counts = [walk_edge_counts(self.G, walk) for walk in walks]
        constraints = self._objective_bound_constraint_sequences()
        uncovered = [constraints[j] for j, covering in enumerate(self._objective_bound_covering_walks(counts)) if len(covering) == 0]
        for sequence in self._objective_bound_required_sequences():
            if not any(all(c.get(e, 0) > 0 for e in sequence) for c in counts):
                uncovered.append(sequence)
        return uncovered

    def _objective_bound_repair_coverage(self, walks: list, bottlenecks: list, capacity: dict):
        """
        Makes the heuristic walks cover all constraints: while some constraint is not covered, adds a walk through its edges
        (the longest such constraint first, see `complete_walk_through`), and removes walks of the greedy decomposition to
        keep at most k walks: the lightest one whose constraints are covered also by the other walks, if any, and otherwise
        the lightest one. Returns the new walks and their initial weights (the walks through the constraints get their
        bottleneck w.r.t. `capacity`), or `None` if this needs more than k walks.
        """
        if len(self._objective_bound_constraint_sequences()) == 0 and len(self._objective_bound_required_sequences()) == 0:
            return walks, bottlenecks
        added = []
        # The walks of the greedy decomposition, in non-increasing order of bottleneck
        kept = list(zip(walks, bottlenecks))
        num_constraints = len(self._objective_bound_constraint_sequences()) + len(self._objective_bound_required_sequences())
        detours_allowed = len(self._objective_bound_cycle_edges()) > 0
        # Partially used constraints (flowpaths/utils/subpathused.py): only the hard ones and enough soft ones are needed;
        # a soft one that no walk can be added through is skipped
        requirement = self._objective_bound_constraints_requirement()
        skipped = set()
        for _ in range(self.k + num_constraints + 1):
            current = [w for w, _ in added] + [w for w, _ in kept]
            soft_sequence = None
            if requirement is None:
                uncovered = self._objective_bound_uncovered_sequences(current)
            else:
                from flowpaths.utils import subpathused
                weights_c, required, soft = requirement
                counts = [walk_edge_counts(self.G, w) for w in current]
                covered = [len(c) > 0 for c in self._objective_bound_covering_walks(counts)]
                constraints = self._objective_bound_constraint_sequences()
                uncovered = [constraints[j] for j in range(len(constraints)) if not covered[j] and not soft[j]]
                uncovered += [q for q in self._objective_bound_required_sequences()
                              if not any(all(c.get(e, 0) > 0 for e in q) for c in counts)]
                soft_weights = [w if s else 0.0 for w, s in zip(weights_c, soft)]
                if len(uncovered) == 0 and not subpathused.meets_requirement(covered, soft_weights, required):
                    candidates = sorted((j for j in range(len(constraints)) if soft[j] and not covered[j] and j not in skipped),
                                        key=lambda j: (-weights_c[j], -len(constraints[j]), j))
                    if len(candidates) == 0:
                        return None
                    soft_sequence = candidates[0]
                    uncovered = [constraints[soft_sequence]]
            if len(uncovered) == 0:
                result = added + kept
                return [w for w, _ in result], [b for _, b in result]
            sequence = max(uncovered, key=len)
            if detours_allowed and self._objective_bound_try_detour(added, kept, sequence, capacity):
                continue
            if len(added) == self.k:
                return None
            walk = complete_walk_through(self.G, capacity, sequence)
            if walk is None:
                if soft_sequence is not None:
                    skipped.add(soft_sequence)
                    continue
                return None
            walk_edges = [e for e in zip(walk[:-1], walk[1:])]
            added.append((walk, max(0, min((capacity.get(e, 0) for e in walk_edges), default=0))))
            while len(added) + len(kept) > self.k:
                current = [w for w, _ in added] + [w for w, _ in kept]
                num_uncovered = len(self._objective_bound_uncovered_sequences(current))
                removable = len(kept) - 1
                for position in range(len(kept) - 1, -1, -1):
                    others = [w for w, _ in added] + [w for j, (w, _) in enumerate(kept) if j != position]
                    if len(self._objective_bound_uncovered_sequences(others)) <= num_uncovered:
                        removable = position
                        break
                kept.pop(removable)
        return None

    def _objective_bound_try_detour(self, added: list, kept: list, sequence: list, capacity: dict) -> bool:
        """
        Tries to cover the (subset) constraint `sequence` with a detour of one of the walks in `added` or `kept` (lists of
        pairs (walk, weight)), which then replaces that walk. The detour traverses the edges of `sequence` that the walk
        does not use (see `detour_walk_through`). Among the possible detours, it chooses a shortest one, and then one of a
        walk whose weight is closest to the smallest capacity of an edge of `sequence`. Returns whether a detour was found.
        """
        target_weight = min((max(0, capacity.get(e, 0)) for e in sequence), default=0)
        best = None
        for walks in (added, kept):
            for position, (walk, weight) in enumerate(walks):
                used = walk_edge_counts(self.G, walk)
                missing = [e for e in sequence if used.get(e, 0) == 0]
                new_walk = detour_walk_through(self.G, capacity, walk, missing, self._objective_bound_reachable)
                if new_walk is None:
                    continue
                counts = walk_edge_counts(self.G, new_walk)
                if counts is None or any(m > self._objective_bound_edge_upper_bound(e) for e, m in counts.items()):
                    continue
                score = (len(new_walk) - len(walk), abs(weight - target_weight))
                if best is None or score < best[0]:
                    best = (score, walks, position, new_walk)
        if best is None:
            return False
        _, walks, position, new_walk = best
        walks[position] = (new_walk, walks[position][1])
        return True

    def _objective_bound_heuristic_upper_bounds(self) -> dict:
        """
        Returns a dictionary `heuristic name -> objective value` (or `None` if the heuristic solution is not feasible)
        of heuristic solutions: the greedy decomposition into the k heaviest walks (of the flow, or of a minimum-error
        flow), padded with copies of weight 0, with their bottlenecks as weights, or with re-fitted weights (`+refit`).
        """
        counted_edges = self._objective_bound_counted_edges()
        flows = {e: self.G.edges[e][self.flow_attr] for e in counted_edges}
        if len(flows) == 0:
            return {}
        max_flow_value = max(flows.values())
        solver_options = dict(self.solver_options or {})
        time_limit = min(
            ObjectiveBoundTrustedEdgesMixin.objective_bound_heuristics_time_limit,
            float(solver_options.get("time_limit", sw.SolverWrapper.time_limit)),
        )

        inner_edges = [
            e for e in self.G.edges() if e[0] != self.G.source and e[1] != self.G.sink
        ]
        results = {}
        for heuristic in self.objective_bound_heuristics:
            if heuristic == HEURISTIC_GREEDY:
                capacity = {e: 0 if e in self.additional_edges else flows.get(e, max_flow_value) for e in inner_edges}
            elif heuristic == HEURISTIC_MIN_ERROR_FLOW_GREEDY:
                try:
                    corrected_flow = min_error_flow_values(
                        self.G, flows, self.edge_error_scaling, set(self.additional_edges), solver_options, time_limit)
                except Exception as exception:  # a heuristic only
                    logger.warning(f"{__name__}: the minimum-error flow heuristic failed: {exception}")
                    corrected_flow = None
                if corrected_flow is None:
                    results[heuristic] = None
                    continue
                capacity = {e: corrected_flow[e] for e in inner_edges}
            else:
                logger.error(f"{__name__}: unknown heuristic {heuristic}")
                raise ValueError(f"Unknown heuristic {heuristic}")

            greedy = widest_walks_greedy(
                self.G, capacity, self.k,
                cycle_edges=self._objective_bound_cycle_edges(),
                edge_upper_bound=self._objective_bound_edge_upper_bound,
            )
            walks = [walk for walk, _ in greedy]
            bottlenecks = [bottleneck for _, bottleneck in greedy]
            repaired = self._objective_bound_repair_coverage(walks, bottlenecks, capacity)
            if repaired is None:
                results[heuristic] = None
                results[heuristic + "+refit"] = None
                continue
            walks, bottlenecks = repaired
            if len(walks) == 0:
                walk = any_source_sink_walk(self.G, avoid_edges=set(self.additional_edges))
                if walk is None:
                    results[heuristic] = None
                    continue
                walks, bottlenecks = [walk], [0]
            num_greedy_walks = len(walks)
            # Padding with copies of weight 0 (they use no new additional edge)
            padded_walks = walks + [walks[0]] * (self.k - num_greedy_walks)

            weights = [min(self._objective_bound_weight_ub(), b) for b in bottlenecks] + [0] * (self.k - num_greedy_walks)
            results[heuristic] = self._objective_bound_evaluate(padded_walks, weights)
            self._objective_bound_record_heuristic_solution(results[heuristic], padded_walks)

            walks_edge_counts = [walk_edge_counts(self.G, walk) for walk in walks]
            covering = coverings_to_keep(self, self._objective_bound_covering_walks(walks_edge_counts))
            try:
                refitted = refit_weights_least_absolute_errors(
                    walks_edge_counts, flows, self.edge_error_scaling, self.weight_type,
                    math.floor(self._objective_bound_weight_ub() + 1e-9) if self.weight_type == int else self._objective_bound_weight_ub(),
                    covering, self._objective_bound_min_weight(), solver_options, time_limit,
                )
            except Exception as exception:  # a heuristic only
                logger.warning(f"{__name__}: re-fitting the weights of the heuristic solution failed: {exception}")
                refitted = None
            if refitted is not None:
                results[heuristic + "+refit"] = self._objective_bound_evaluate(
                    padded_walks, refitted + [0] * (self.k - num_greedy_walks))
                self._objective_bound_record_heuristic_solution(results[heuristic + "+refit"], padded_walks)
            else:
                results[heuristic + "+refit"] = None

        logger.debug(f"{__name__}: heuristic objective upper bounds: {results}")
        return results

    def _objective_bound_record_heuristic_solution(self, value, walks):
        if value is None:
            return
        if self._objective_bound_heuristic_solution is None or value < self._objective_bound_heuristic_solution[0]:
            self._objective_bound_heuristic_solution = (value, list(walks))
            # Their weights, as evaluated by _objective_bound_evaluate (used by the given-weights safety)
            self._objective_bound_heuristic_weights = list(getattr(self, "_objective_bound_last_evaluated_weights", []))

    def _objective_bound_keep_heuristic_incumbent(self):
        """At the time limit, if the best heuristic solution is better than the incumbent of the solver, it becomes the incumbent."""
        if self._objective_bound_heuristic_solution is None or self.is_solved():
            return
        if self.solver.get_model_status() != "kTimeLimit":
            return
        self._objective_bound_keep_better_incumbent(self._objective_bound_heuristic_solution)

    # ------------------------------------------------------------------ incumbent phase
    def _objective_bound_incumbent_phase_applies(self) -> bool:
        return (
            self.optimize_with_objective_bound_trusted_edges
            and self.objective_bound_incumbent_time > 0
            and self._objective_bound_is_supported()
            and self._objective_bound_trusted_edges_are_used()
            and not self._objective_bound_cover_every_edge()
            and self.solve_statistics.get("objective_upper_bound") != 0
        )

    def solve(self) -> bool:
        """
        Solves the model. If `objective_bound_incumbent_time` > 0, the solver first runs for at most this time.
        If it does not find an optimal solution, but finds a solution whose objective value U trusts new edges
        (see [Solver options and optimizations](solver-options-optimizations.md)), then the model is rebuilt with these
        trusted edges and solved within the remaining time; otherwise, the solver continues within the remaining time.
        The time limit (solver option `"time_limit"`) applies to the whole process.

        If the solver reaches the time limit, and a heuristic solution computed for the upper bound is better than the
        incumbent of the solver (or the solver has none), then the heuristic solution becomes the incumbent
        (see `get_incumbent_objective_value()`).

        Returns `True` if the model was solved to optimality, `False` otherwise.
        """
        # Solved by a zero-error certificate at construction, without an (M)ILP (see flowpaths/utils/exactflow.py)
        if getattr(self, "_exact_flow_certificate", None) is not None:
            return super().solve()
        self._objective_bound_incumbent_walks = None
        # R_agg deferred to after a first solve without it (optimization option given_weights_safety_deferral_time)
        if getattr(self, "_given_weights_safety_deferred", False):
            return self._solve_given_weights_safety_deferred()
        # The iterated safety restarts of the core (see flowpaths/utils/safetyrestarts.py) generalize the incumbent phase
        if self._safety_restarts_apply():
            return super().solve()
        if not self._objective_bound_incumbent_phase_applies():
            solved = super().solve()
            self._objective_bound_keep_heuristic_incumbent()
            return solved

        start_time = time.perf_counter()
        time_limit = float(self.solver_options.get("time_limit", sw.SolverWrapper.time_limit))
        phase = {"time_limit": min(float(self.objective_bound_incumbent_time), time_limit), "rebuilt": False}
        self.solve_statistics["objective_bound_incumbent_phase"] = phase
        # Later calls to solve() solve the model directly
        self.objective_bound_incumbent_time = 0

        self.solver.set_time_limit(phase["time_limit"])
        solved = super().solve()
        self.solver.set_time_limit(time_limit)
        phase["time"] = time.perf_counter() - start_time
        phase["status"] = self.solver.get_model_status()
        if solved or phase["status"] != "kTimeLimit":
            return solved
        heuristic_solution = self._objective_bound_heuristic_solution

        incumbent = None
        if self.has_incumbent_solution():
            walks, weights = self._objective_bound_incumbent_walks_and_weights()
            value = self._objective_bound_evaluate(walks, weights)
            phase["incumbent_objective"] = value
            if value is not None:
                incumbent = (value, walks)

        if time_limit - (time.perf_counter() - start_time) <= 0:
            self._objective_bound_keep_heuristic_incumbent()
            if incumbent is not None:
                self._objective_bound_keep_better_incumbent(incumbent)
            return False

        current_upper_bound = self.solve_statistics.get("objective_upper_bound")
        if incumbent is not None and (current_upper_bound is None or incumbent[0] < current_upper_bound):
            if not self._objective_bound_trusted_edges_for(incumbent[0]) <= self.trusted_edges_for_safety:
                solved = self._objective_bound_rebuild_and_solve(incumbent, start_time, time_limit, phase)
                phase["total_time"] = time.perf_counter() - start_time
                if not solved and heuristic_solution is not None:
                    self._objective_bound_keep_better_incumbent(heuristic_solution)
                return solved

        # Continue solving the same model within the remaining time
        self.solver.set_time_limit(max(time_limit - (time.perf_counter() - start_time), 1e-3))
        solved = super().solve()
        self.solver.set_time_limit(time_limit)
        if not solved and incumbent is not None:
            self._objective_bound_keep_better_incumbent(incumbent)
        self._objective_bound_keep_heuristic_incumbent()
        phase["total_time"] = time.perf_counter() - start_time
        return solved

    # ------------------------------------------------------------------ hooks of the safety restarts of the core
    # (see flowpaths/utils/safetyrestarts.py)
    def _safety_restarts_supported(self) -> bool:
        return (
            self.optimize_with_objective_bound_trusted_edges
            and self._objective_bound_is_supported()
            and self._objective_bound_trusted_edges_are_used()
            and not self._objective_bound_cover_every_edge()
            and self.solve_statistics.get("objective_upper_bound") != 0
        )

    def _safety_restarts_upper_bound(self):
        return self.solve_statistics.get("objective_upper_bound")

    def _safety_restarts_incumbent(self):
        if not self.has_incumbent_solution():
            return None
        walks, weights = self._objective_bound_incumbent_walks_and_weights()
        # The objective value of the incumbent, if it is feasible for the full model
        value = self._objective_bound_evaluate(walks, weights)
        if value is None:
            return None
        return (value, walks, weights)

    def _safety_restarts_improves_safety(self, value) -> bool:
        return not self._objective_bound_trusted_edges_for(value) <= self.trusted_edges_for_safety

    def _safety_restarts_rebuild(self, value, incumbent=None):
        # The paths and weights of the solution of objective value U' (the candidates of the U'-trusted sequences)
        solution = None if incumbent is None else (incumbent[1], incumbent[2])
        return self._objective_bound_rebuilt_model(value, solution)

    def _safety_restarts_best_known(self):
        if self._objective_bound_heuristic_solution is None:
            return None
        value, walks = self._objective_bound_heuristic_solution
        return (value, walks, None)

    def _safety_restarts_keep_incumbent(self, incumbent):
        self._objective_bound_keep_better_incumbent((incumbent[0], incumbent[1]))

    def _objective_bound_rebuilt_model(self, upper_bound: float, solution=None):
        """
        The model rebuilt with `objective_upper_bound` = `upper_bound` (the objective value of a feasible solution).
        `solution` = (walks, weights or `None`) is that solution, if known (used by the U-trusted sequences).
        """
        kwargs = dict(self._objective_bound_init_kwargs)
        # Do not compute the width again
        if kwargs.get("k") is None:
            kwargs["k"] = self.k
        options = dict(kwargs.get("optimization_options") or {})
        options["objective_bound_incumbent_time"] = 0
        options["objective_upper_bound_source"] = "incumbent"
        options.pop("objective_upper_bound_solution", None)
        if solution is not None:
            options["objective_upper_bound_solution"] = (
                [list(walk) for walk in solution[0]], None if solution[1] is None else list(solution[1]))
        # The heuristics give larger upper bounds than the current one
        options["objective_bound_heuristics"] = []
        kwargs["optimization_options"] = options
        kwargs["solver_options"] = dict(kwargs.get("solver_options") or {})
        kwargs["objective_upper_bound"] = upper_bound
        return type(self)(**kwargs)

    def _solve_given_weights_safety_deferred(self) -> bool:
        """
        The deferral of the given-weights safety R_agg (optimization option `given_weights_safety_deferral_time` > 0,
        notes/38): the model was built without R_agg; it is solved for at most `given_weights_safety_deferral_time`
        seconds (and at most 10% of its time limit). If that proves optimality (or infeasibility), the result is
        returned. Otherwise the model is rebuilt with R_agg, within the remaining time budget, with the objective value
        of the solver's incumbent as the upper bound U if it is smaller than the current one (a feasible solution, so
        U >= OPT, as in the incumbent phase) and the incumbent as a MIP start, and the rebuilt model is solved; this
        model becomes the rebuilt one. Exact: both models have the same optimum. R_agg pays off only on models the plain
        ILP does not solve quickly, and costs up to a quarter of the time limit (many small ILPs) on the others.
        """
        from flowpaths.utils import timebudget
        self._given_weights_safety_deferred = False
        start_time = time.perf_counter()
        time_limit = float(getattr(self.solver, "time_limit", sw.SolverWrapper.time_limit))
        left = timebudget.remaining(self)
        if left != float("inf"):
            time_limit = min(time_limit, left)
        first = float(self.given_weights_safety_deferral_time)
        if time_limit != float("inf"):
            first = min(first, 0.1 * time_limit)
        phase = {"time_limit": first}
        self.solve_statistics["given_weights_safety_deferral"] = phase
        self.solver.set_time_limit(max(first, timebudget.MIN_TIME_LIMIT))
        solved = self.solve()
        status = self.solver.get_model_status()
        phase.update(time=time.perf_counter() - start_time, status=status)
        if solved or status != "kTimeLimit":
            self.solver.set_time_limit(time_limit)
            phase["rebuilt"] = False
            return solved
        remaining = time_limit - (time.perf_counter() - start_time)
        if remaining <= timebudget.MIN_TIME_LIMIT:
            phase["rebuilt"] = False
            return False
        incumbent = None
        if self.has_incumbent_solution():
            try:
                walks, weights = self._objective_bound_incumbent_walks_and_weights()
                value = self._objective_bound_evaluate(walks, weights)
                if value is not None:
                    incumbent = (value, walks, weights)
                    phase["incumbent_objective"] = value
            except Exception as e:  # the incumbent is only a start
                logger.debug(f"{__name__}: could not read the incumbent of the deferral phase: {e}")
        rebuild_start = time.perf_counter()
        kwargs = dict(self._objective_bound_init_kwargs)
        if kwargs.get("k") is None:
            kwargs["k"] = self.k
        options = dict(kwargs.get("optimization_options") or {})
        options["given_weights_safety_deferral_time"] = 0
        current_upper_bound = self.solve_statistics.get("objective_upper_bound")
        if incumbent is not None and (current_upper_bound is None or incumbent[0] < current_upper_bound):
            kwargs["objective_upper_bound"] = incumbent[0]
            options["objective_upper_bound_source"] = "incumbent"
            options["objective_upper_bound_solution"] = ([list(walk) for walk in incumbent[1]], list(incumbent[2]))
            options["objective_bound_heuristics"] = []
        kwargs["optimization_options"] = options
        kwargs["solver_options"] = dict(kwargs.get("solver_options") or {})
        kwargs["solver_options"]["time_limit"] = max(remaining, timebudget.MIN_TIME_LIMIT)
        rebuilt = type(self)(**kwargs)
        phase["rebuilt"] = True
        phase["rebuild_time"] = time.perf_counter() - rebuild_start
        if incumbent is not None:
            phase["start_set"] = rebuilt._safety_restarts_set_start(incumbent)
        solved = rebuilt.solve()
        if not solved and incumbent is not None:
            rebuilt._objective_bound_keep_better_incumbent((incumbent[0], incumbent[1]))
        phase["total_time"] = time.perf_counter() - start_time
        rebuilt.solve_statistics["given_weights_safety_deferral"] = phase
        # This model becomes the rebuilt one
        self.__dict__.clear()
        self.__dict__.update(rebuilt.__dict__)
        return solved

    def _objective_bound_rebuild_and_solve(self, incumbent, start_time: float, time_limit: float, phase: dict) -> bool:
        """Rebuilds the model with `objective_upper_bound` = the objective value of the incumbent, and solves it."""
        rebuild_start_time = time.perf_counter()
        kwargs = dict(self._objective_bound_init_kwargs)
        kwargs["objective_upper_bound"] = incumbent[0]
        # Do not compute the width again
        if kwargs.get("k") is None:
            kwargs["k"] = self.k
        options = dict(kwargs.get("optimization_options") or {})
        options["objective_bound_incumbent_time"] = 0
        options["objective_upper_bound_source"] = "incumbent"
        options["objective_upper_bound_solution"] = ([list(walk) for walk in incumbent[1]], None)
        # The heuristics give larger upper bounds than the current one
        options["objective_bound_heuristics"] = []
        kwargs["optimization_options"] = options
        kwargs["solver_options"] = dict(kwargs.get("solver_options") or {})
        rebuilt = type(self)(**kwargs)
        phase["rebuilt"] = True
        phase["rebuild_time"] = time.perf_counter() - rebuild_start_time

        remaining_time = time_limit - (time.perf_counter() - start_time)
        if remaining_time <= 0:
            return False
        rebuilt.solver.set_time_limit(remaining_time)
        solved = rebuilt.solve()
        rebuilt.solver.set_time_limit(time_limit)
        if not solved:
            rebuilt._objective_bound_keep_better_incumbent(incumbent)
        rebuilt.solve_statistics["objective_bound_incumbent_phase"] = phase

        # This model becomes the rebuilt one
        self.__dict__.clear()
        self.__dict__.update(rebuilt.__dict__)
        return solved

    def _objective_bound_keep_better_incumbent(self, incumbent):
        """If the solver has no incumbent better than `incumbent` = (objective value, walks), stores `incumbent`."""
        value, walks = incumbent
        if self.has_incumbent_solution() and self._incumbent_objective_value is not None \
                and self._incumbent_objective_value <= value:
            return
        # The walks are stored as they are (lists of nodes of self.G), since the edge values of the solver refer to the
        # model graph, which can be contracted; see get_stored_incumbent_walks()
        self._objective_bound_incumbent_walks = [list(walk) for walk in walks]
        self._incumbent_edge_vars_sol = None
        self._incumbent_objective_value = value
        self._has_incumbent_solution = True

    def _objective_bound_stored_incumbent_walks(self):
        """The walks of the incumbent stored by `_objective_bound_keep_better_incumbent()`, or `None`."""
        if not self.has_incumbent_solution():
            return None
        return self._objective_bound_incumbent_walks

    # ------------------------------------------------------------------ U-trusted sequences
    def _init_objective_bound_trusted_sequences_options(self):
        cls = ObjectiveBoundTrustedEdgesMixin
        self.optimize_with_objective_bound_trusted_sequences = bool(self.optimization_options.get(
            "optimize_with_objective_bound_trusted_sequences", cls.optimize_with_objective_bound_trusted_sequences))
        self.objective_bound_trusted_sequences_seeds = self.optimization_options.get(
            "objective_bound_trusted_sequences_seeds", cls.objective_bound_trusted_sequences_seeds)
        self.objective_bound_trusted_sequences_time_limit = self.optimization_options.get(
            "objective_bound_trusted_sequences_time_limit", cls.objective_bound_trusted_sequences_time_limit)
        if self.objective_bound_trusted_sequences_seeds not in ("antichain", "all"):
            logger.error(f"{__name__}: objective_bound_trusted_sequences_seeds must be 'antichain' or 'all', not {self.objective_bound_trusted_sequences_seeds!r}")
            raise ValueError(f"objective_bound_trusted_sequences_seeds must be 'antichain' or 'all', not {self.objective_bound_trusted_sequences_seeds!r}")
        limit = self.objective_bound_trusted_sequences_time_limit
        if isinstance(limit, bool) or not isinstance(limit, numbers.Real) or not limit > 0:
            logger.error(f"{__name__}: objective_bound_trusted_sequences_time_limit must be a positive number, not {limit!r}")
            raise ValueError(f"objective_bound_trusted_sequences_time_limit must be a positive number, not {limit!r}")
        # The key of the U-trusted sequences in the cache of the safe lists (see AbstractPathModelDAG._safety_cache_key)
        self._objective_bound_sequences_key = None
        # The solution (list of (edges, weight)) of cost <= U along which the sequences are extended, or None
        self._objective_bound_sequences_solution = None

    def _objective_bound_solution_paths(self, walks, weights) -> list:
        """The walks (lists of nodes of self.G, without its source and sink) as `(edges, weight)`, dropping those of
        weight 0 (all are kept if the weights are unknown)."""
        from .trustedsequences import path_edges
        result = []
        for position, walk in enumerate(walks):
            weight = None if weights is None or position >= len(weights) else weights[position]
            if weight is not None and not weight > 0:
                continue
            edges = path_edges(self.G, walk)
            if len(edges) == 0 or not all(self.G.has_edge(*e) for e in edges):
                continue
            result.append((edges, float("inf") if weight is None else float(weight)))
        return result

    def _objective_bound_prepare_trusted_sequences(self, upper_bound: float, source: str):
        """Records the solution of cost <= U along which the U-trusted sequences are extended, and their cache key."""
        if not getattr(self, "optimize_with_objective_bound_trusted_sequences", False) \
                or not self._objective_bound_trusted_sequences_supported():
            return
        solution = None
        given = self.optimization_options.get("objective_upper_bound_solution")
        threshold = objective_upper_bound_with_slack(upper_bound)
        if source == "incumbent" and given is not None:
            solution = self._objective_bound_solution_paths(given[0], given[1])
        elif self._objective_bound_heuristic_solution is not None and self._objective_bound_heuristic_solution[0] <= threshold:
            solution = self._objective_bound_solution_paths(
                self._objective_bound_heuristic_solution[1], self._objective_bound_heuristic_weights or None)
        self._objective_bound_sequences_solution = solution or None
        self._objective_bound_sequences_key = (
            "trusted_sequences", upper_bound, self.objective_bound_trusted_sequences_seeds,
            self.objective_bound_trusted_sequences_time_limit,
            None if solution is None else hash(tuple((tuple(p), w) for p, w in solution)))

    def _objective_bound_trusted_sequence_lists(self, pool: list, upper_bound: float = None, solution: list = None,
                                                stats_prefix: str = "objective_bound_trusted_sequences_") -> list:
        """
        The U-trusted sequences (see `flowpaths/utils/trustedsequences.py`), as lists of edges of the model graph, that
        extend the seeds: the lists of the `pool` (lists of edges of the model graph; with the option
        `objective_bound_trusted_sequences_seeds` = "antichain", only those selected by the antichain of the pool) and
        the edges of T(U) not in any list of the pool. Only the lists that grew are returned.

        `upper_bound` is U (default: the objective upper bound of the model), and `solution` (a list of `(edges of
        self.G, weight)`) a solution of cost at most U, whose paths containing a seed are the candidates of its
        extension (default: the recorded one); without it, the candidates are the widest path (by flow value) through
        the seed, then the other edges of its corridor. The statistics are recorded with the keys `stats_prefix*`.
        """
        from . import trustedsequences as ts
        from flowpaths.research.flowsafesequences import _strip_implied_helper_edges
        stats = self.solve_statistics
        start = time.perf_counter()
        status_key = stats_prefix + "status"

        def skip(reason):
            stats[status_key] = "skipped: " + reason
            stats[stats_prefix + "time"] = time.perf_counter() - start
            return []

        if not getattr(self, "optimize_with_objective_bound_trusted_sequences", False):
            return []
        if not self._objective_bound_trusted_sequences_supported():
            return skip("not supported by this model")
        if upper_bound is None:
            upper_bound = stats.get("objective_upper_bound")
            solution = self._objective_bound_sequences_solution
        if upper_bound is None:
            return skip("no objective upper bound")
        if self._objective_bound_cover_every_edge():
            return skip("cover_every_edge (all edges are trusted)")

        scaling = self.edge_error_scaling
        observed = [e for e in self._objective_bound_counted_edges() if scaling.get(e, 1) > 0]
        if len(observed) == 0:
            return skip("no observed edges")
        flows = {e: self.G.edges[e][self.flow_attr] for e in observed}
        c_min = min(min(scaling.get(e, 1) for e in observed), 1)
        threshold = objective_upper_bound_with_slack(upper_bound) / c_min
        bs = ts.BudgetedSequences(self.G, flows, threshold)
        contraction = self.contraction
        source, sink = self.G.source, self.G.sink

        seed_model_lists = self._select_safe_lists_by_antichain(pool) \
            if self.objective_bound_trusted_sequences_seeds == "antichain" else list(pool)
        seeds = [[e for me in model_list for e in contraction.get_expansion(me)] for model_list in seed_model_lists]
        in_pool = {e for model_list in pool for me in model_list for e in contraction.get_expansion(me)}
        trusted_edges = self._objective_bound_trusted_edges_for(upper_bound)
        seeds += [[e] for e in sorted(trusted_edges, key=bs.topological_key) if e not in in_pool]

        deadline = start + float(self.objective_bound_trusted_sequences_time_limit)
        known = {tuple(model_list) for model_list in pool}
        result, num_trusted, num_grown, added, missing = [], 0, 0, 0, 0
        stats[status_key] = None
        for seed in seeds:
            if time.perf_counter() > deadline:
                stats[status_key] = "time limit"
                break
            if not bs.is_trusted(seed):
                continue
            num_trusted += 1
            if solution is not None:
                candidates = ts.candidates_from_solution(bs, seed, solution)
                if candidates is None:
                    # Impossible if the solution has cost <= U (up to rounding): fall back to the corridor
                    missing += 1
            if solution is None or candidates is None:
                capacity = {e: flows.get(e, 0) for e in self.G.edges() if e[0] != source and e[1] != sink}
                walk = complete_walk_through(self.G, capacity, seed)
                first = ts.path_edges(self.G, walk) if walk is not None else []
                in_first = set(first)
                candidates = first + sorted((e for e in bs.corridor(seed) if e not in in_first), key=bs.topological_key)
            extended, _ = bs.extend(seed, candidates, deadline=deadline)
            if extended is None or len(extended) <= len(seed):
                continue
            extended = _strip_implied_helper_edges(extended, source, sink)
            model_seq = list(contraction.map_edge_sequence(extended))
            key = tuple(model_seq)
            if len(model_seq) <= len(contraction.map_edge_sequence(seed)) or key in known:
                continue
            known.add(key)
            num_grown += 1
            added += len(extended) - len(seed)
            result.append(model_seq)
        if stats[status_key] is None:
            stats[status_key] = "done"
        stats[stats_prefix + "seeds"] = len(seeds)
        stats[stats_prefix + "trusted_seeds"] = num_trusted
        stats[stats_prefix + "extended"] = num_grown
        stats[stats_prefix + "added_edges"] = added
        stats[stats_prefix + "max_flows"] = bs.num_max_flows
        stats[stats_prefix + "along_solution"] = solution is not None
        stats[stats_prefix + "seeds_not_in_solution"] = missing
        stats[stats_prefix + "time"] = time.perf_counter() - start
        if len(result) > 0:
            stats["optimizations_applied"].add("optimize_with_objective_bound_trusted_sequences")
        logger.info(f"{__name__}: U-trusted sequences (U = {upper_bound}): {num_grown} lists grown from {num_trusted} "
                    f"trusted seeds, {added} edges added")
        return result


class LeastSquaresObjectiveBoundTrustedEdgesMixin(ObjectiveBoundTrustedEdgesMixin):
    """
    The objective-bound trusted edges for the least-squares models ([`kLeastSquares`](k-least-squares.md) and
    [`kLeastSquaresCycles`](k-least-squares-cycles.md)), whose objective is $\\sum_e c_e (f_e - \\phi_e)^2$ plus the penalty of
    the used additional edges. If $U \\geq OPT$, every edge with $c_e f_e^2 > U$ is covered by a path (walk) of positive
    weight in every optimal solution. The heuristic and incumbent solutions are evaluated with the exact least-squares
    objective. This is also an upper bound for the piecewise-linear outer approximation solved with HiGHS, whose objective is
    at most the least-squares one, and equal to it for an uncovered edge (the residual $f_e$ is a breakpoint).
    For the exact model, the chosen bound also becomes the model's `objective_upper_bound`, which bounds the residuals by
    $\\sqrt{U / c_e}$. This is not done for the piecewise-linear approximation, whose breakpoints depend on these bounds:
    so that the approximation, and thus its optimum, is the same with and without this optimization.
    """

    def get_objective_lowerbound_for_any_k(self):
        # The L1 distance to the nearest flow is not a lower bound of the least-squares objective
        return None

    def _objective_bound_edge_cost(self, edge, flow_value: float, explained_flow: float) -> float:
        return self.edge_error_scaling.get(edge, 1) * (flow_value - explained_flow) ** 2

    def _objective_bound_uncovered_edge_cost(self, edge, flow_value: float) -> float:
        return self.edge_error_scaling.get(edge, 1) * flow_value * flow_value

    def _objective_bound_trusted_sequences_supported(self) -> bool:
        # The budget argument bounds a sum of absolute errors; with squared errors it would need |D| * U (not done)
        return False

    def _objective_bound_error_ub(self, edge) -> float:
        # The residual ranges of the model are implied by the bounds on the weights and the products, except the radius
        # sqrt(U / c_e) of a given upper bound U, which every solution of objective value at most U satisfies
        return float("inf")

    def _apply_least_squares_objective_bound(self):
        """Computes the upper bound (see `_apply_objective_bound_trusted_edges`), which becomes `objective_upper_bound`."""
        self._apply_objective_bound_trusted_edges()
        upper_bound = self.solve_statistics.get("objective_upper_bound")
        if not self.exact:
            return
        if upper_bound is not None and (self.objective_upper_bound is None or upper_bound < self.objective_upper_bound):
            self.objective_upper_bound = upper_bound
            self.edges_forced_by_objective_upper_bound = set(self.objective_bound_trusted_edges)
            self.solve_statistics["objective_upper_bound_trusted_edges"] = len(self.edges_forced_by_objective_upper_bound)


class ObjectiveBoundPathsMixin(ObjectiveBoundTrustedEdgesMixin):
    """
    The hooks of the objective-bound trusted edges shared by the models on DAGs (`kLeastAbsErrors`, `kLeastSquares`),
    which derive from [`AbstractPathModelDAG`](abstract-path-model.md) and have the attributes `solution_weights_superset`
    and `cover_every_edge`. The models list it before their abstract class, e.g.
    `class kLeastAbsErrors(ObjectiveBoundPathsMixin, AbstractPathModelDAG)`; `kLeastSquares` lists
    `LeastSquaresObjectiveBoundTrustedEdgesMixin` first. They implement only the hooks that depend on their objective.
    """

    def _objective_bound_is_supported(self) -> bool:
        # With given weights (solution_weights_superset), the paths are not interchangeable
        return self.solution_weights_superset is None

    def _objective_bound_trusted_edges_are_used(self) -> bool:
        # The safe paths/sequences, and the given-weights safety, use the trusted edges (not with given weights)
        return self.given_weights is None and (
            self.optimize_with_safe_sequences or self.optimize_with_safe_paths or self.optimize_with_given_weights_safety)

    def _objective_bound_cover_every_edge(self) -> bool:
        return self.cover_every_edge

    def _objective_bound_trusted_sequences_supported(self) -> bool:
        # On DAGs, with the objective of kLeastAbsErrors (kLeastSquares overrides this in its mixin); not with given
        # weights (the safe lists are not fixed to layers)
        return self._objective_bound_is_supported() and self.given_weights is None

    def _objective_bound_allow_empty_walks(self) -> bool:
        return self.allow_empty_paths

    def _objective_bound_min_weight(self) -> float:
        # The minimum weight of a path covering a subpath constraint (see AbstractPathModelDAG)
        return self._get_subpath_constraints_min_weight(self.weight_type)

    def _objective_bound_covering_walks(self, walks_edge_counts: list) -> list:
        return covering_walks_of_subpath_constraints(self, walks_edge_counts)

    def _objective_bound_constraint_sequences(self) -> list:
        return self.subpath_constraints[:self.num_input_subpath_constraints]

    def _objective_bound_constraints_requirement(self):
        from flowpaths.utils import subpathused
        if not subpathused.is_relaxed(self):
            return None
        n = self.num_input_subpath_constraints
        return (list(self._subpath_constraints_used_weights), self._subpath_constraints_used_required,
                [self._subpath_constraint_is_soft(j) for j in range(n)])

    def _used_constraints_positive_edges(self):
        # Partially used constraints (flowpaths/utils/subpathused.py): the edges e of T_m(U), whose cost when no path of
        # weight at least m (the minimum weight of a path covering a constraint) uses them exceeds U >= OPT: then at most
        # k paths of weight below m explain at most k m' on e (m' = m for float weights, ceil(m) - 1 for integer ones),
        # so the cost of e alone is at least that of the flow value f_e - k m' (when positive)
        upper_bound = self.solve_statistics.get("objective_upper_bound")
        if upper_bound is None or not self._objective_bound_is_supported():
            return None
        m = self._get_subpath_constraints_min_weight(self.weight_type)
        m_below = max(0, math.ceil(m - 1e-9) - 1) if self.weight_type == int else m
        threshold = objective_upper_bound_with_slack(upper_bound)
        result = set()
        for e in self._objective_bound_counted_edges():
            residual = self.G.edges[e][self.flow_attr] - self.k * m_below
            if residual > 0 and self._objective_bound_uncovered_edge_cost(e, residual) > threshold:
                result.add(e)
        return result

    def _objective_bound_required_sequences(self) -> list:
        # The external safe paths are fixed to paths (of any weight)
        return list(self.external_safe_paths or [])


class ObjectiveBoundWalksMixin(ObjectiveBoundTrustedEdgesMixin):
    """
    The hooks of the objective-bound trusted edges shared by the models on graphs with cycles (`kLeastAbsErrorsCycles`,
    `kLeastSquaresCycles`), which derive from [`AbstractWalkModelDiGraph`](abstract-walk-model.md) and have the
    attributes `edge_upper_bounds` and `additional_edges`. See `ObjectiveBoundPathsMixin`.
    """

    def _objective_bound_trusted_edges_are_used(self) -> bool:
        # The safety optimizations of the walk models that use the trusted edges
        return (
            self.optimize_with_safe_sequences
            or self.optimize_with_safety_as_subset_constraints
            or self.optimize_with_max_safe_antichain_as_subset_constraints
        )

    def _objective_bound_allow_empty_walks(self) -> bool:
        return self.allow_empty_walks

    def _objective_bound_edge_upper_bound(self, edge) -> int:
        # The upper bound on the number of times a walk uses the edge
        return self.edge_upper_bounds[edge]

    def _objective_bound_cycle_edges(self) -> set:
        # The edges inside strongly connected components, which the greedy heuristic can use repeatedly
        return {
            (u, v) for (u, v) in self.G.edges()
            if u != self.G.source and v != self.G.sink and self.G.is_scc_edge(u, v) and (u, v) not in self.additional_edges
        }

    def _objective_bound_min_weight(self) -> float:
        # The minimum weight of a walk covering a subset constraint (see AbstractWalkModelDiGraph)
        return self._get_subset_constraints_min_weight(self.weight_type)

    def _objective_bound_covering_walks(self, walks_edge_counts: list) -> list:
        return covering_walks_of_subset_constraints(self, walks_edge_counts)

    def _objective_bound_remove_empty_keyword(self) -> str:
        return "remove_empty_walks"

    def _objective_bound_reachable(self, node) -> set:
        return self.G.nodes_reachable(node)

    def _objective_bound_constraint_sequences(self) -> list:
        return subset_constraint_sequences(self)

"""
Objective-bound trusted edges: an exact safety optimization for the error models
[k-Least Absolute Errors](k-least-absolute-errors.md), [k-Least Squares](k-least-squares.md) and their versions with
cycles (option `optimize_with_objective_bound_trusted_edges`).

**Claim.** Let $U \\geq OPT$ be an upper bound on the optimum of the model, for example the objective value of any
feasible solution. In every optimal solution, every edge $e$ whose error counts in the objective (that is, not ignored,
not an additional edge, and with error scaling $c_e > 0$) and such that $c_e \\cdot f_e > U$ (kLeastSquares:
$c_e f_e^2 > U$) is used by a path (walk) of positive weight.

**Proof.** If no path (walk) of positive weight used $e$, then the flow explained on $e$ would be 0, and the error of $e$
alone would contribute $c_e \\cdot |f_e - 0| = c_e \\cdot f_e > U \\geq OPT$ to the objective. All other terms of the
objective are non-negative, so the solution would not be optimal. Subpath (subset) constraints, `cover_every_edge` and
additional edges only restrict the solutions, or add non-negative terms, so the argument holds with them as well. $\\square$

Therefore $T(U) = \\{e : c_e f_e > U\\}$ can be added to the trusted edges for safety: every optimal solution is made up
of $k$ source-to-sink paths (walks) covering $T(U)$, which is exactly what the safety optimizations (safe sequences,
fixing them to paths, fixing edges to 0) require.

The upper bound $U$ must be the objective value **of the model** of a solution that is feasible for the **full** model:
exactly $k$ paths (walks), satisfying the subpath (subset) constraints with paths (walks) of at least the minimum weight,
`cover_every_edge`, the bounds of the variables, and including the penalty of the used additional edges. This module
contains the heuristics computing such solutions (the greedy decomposition into the $k$ heaviest paths or walks, of the
flow values or of a minimum-error flow, repaired to cover the constraints, with their bottlenecks or re-fitted weights),
and the mixin classes implementing the optimization in the models. It also gives the lower bound
`get_objective_lowerbound_for_any_k()` (the distance to the nearest flow) used by
[NumPathsOptimization](numpathsoptimization.md).
"""

import copy
import heapq
import math
import numbers
import time
from collections import Counter, defaultdict, deque
from fractions import Fraction

import networkx as nx

from .logging import logger
from . import flowtrust
from . import losslocalsearch
from . import walklocalsearch
from . import cpsatbackend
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


def any_source_sink_walk_without(G, deleted_edges: set) -> bool:
    """Whether `G` has a source-to-sink walk, using at least one node, without the `deleted_edges`."""
    walk = any_source_sink_walk(G, avoid_edges=deleted_edges)
    return walk is not None and not any(e in deleted_edges for e in walk_edge_counts(G, walk))


def min_error_flow_values(
    G,
    flows: dict,
    error_scaling: dict,
    zero_edges: set,
    solver_options: dict,
    time_limit: float,
    statistics: dict = None,
):
    """
    Solves the linear program of the flow $y$ on the edges of `G` (an stDAG or stDiGraph; flow conservation at every node
    except `G.source` and `G.sink`) minimizing $\\sum_e c_e |f_e - y_e|$ over the edges $e$ in `flows`, with $y_e = 0$ for
    the edges in `zero_edges`. Returns the dictionary `edge -> y_e`, or `None` if the LP was not solved to optimality.
    With CP-SAT, HiGHS solves this LP (recorded in `statistics`, see `cpsatbackend.helper_solver_options`).
    """
    if len(flows) == 0:
        return None
    solver_options = cpsatbackend.helper_solver_options(solver_options, statistics, "min_error_flow_lp")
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
    statistics: dict = None,
):
    """
    Given fixed walks (as edge multisets, see `walk_edge_counts`), finds their weights $w_i \\in [0, \\text{max_weight}]$
    (integer if `weight_type` is `int`) minimizing $\\sum_e c_e |f_e - \\sum_i w_i \\cdot \\text{count}_i(e)|$ over the
    edges $e$ in `flows`, such that every constraint $j$ is covered by some walk in `covering_walks[j]` of weight at least
    `min_weight`. This is a small (M)ILP (an LP for float weights without constraints).

    Returns the list of weights, or `None` if no solution was found (e.g. some constraint has no covering walk). With
    CP-SAT and fractional flow values, the errors are fractional, and HiGHS solves the model (recorded in `statistics`).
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

    # With integer weights and flow values, some optimal solution has integer errors err[e] = |f(e) - explained flow|
    integer_errors = weight_type == int and all(flows[e] == round(flows[e]) for e in covered_edges)
    if not integer_errors:
        solver_options = cpsatbackend.helper_solver_options(solver_options, statistics, "refit_weights")
    solver = sw.SolverWrapper(**{**solver_options, "time_limit": time_limit, "log_to_console": "false"})
    var_type = "integer" if weight_type == int else "continuous"
    w = solver.add_variables(list(range(n)), name_prefix="obrw_w", lb=0, ub=max_weight, var_type=var_type)
    max_multiplicity = max(max(counts.values(), default=1) for counts in walks_edge_counts)
    err_upper_bound = max(flows.values()) + n * max_multiplicity * max_weight + 1
    err = solver.add_variables(covered_edges, name_prefix="obrw_err", lb=0, ub=err_upper_bound, var_type="continuous",
                               implied_integer=integer_errors)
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




# kLeastAbsErrors on deep DAGs (the depth gate of the optimization): the heuristics are skipped when the longest path has
# at least this many edges and the plain greedy U trusts no edge (U, a sum of errors along long paths, then exceeds every
# single-edge error, and the heuristics would only cost time)
OBJECTIVE_BOUND_TRUST_MAX_DEPTH = 500


class ObjectiveBoundTrustedEdgesMixin:
    """
    Implements the *objective-bound trusted edges* optimization (see the module documentation) for the models
    minimizing the sum of the (scaled) errors of the edges, plus the penalty of the used additional edges.

    Given an upper bound $U$ on the optimum, the edges in $T(U) = \\{e : c_e f_e > U\\}$ are added to the trusted edges
    for safety. $U$ is the smallest of:

    - the parameter `objective_upper_bound` of the model (given by the user, or by
      [NumPathsOptimization](numpathsoptimization.md): the optimum with one path fewer);
    - the objective values of heuristic solutions that are feasible for the model (greedy decompositions into the
      $k$ heaviest paths or walks, of the flow or of a minimum-error flow, whose weights are then re-fitted by a
      small (M)ILP); a heuristic solution that does not satisfy all constraints of the model is not used.

    The model classes call `_init_objective_bound()` at the beginning of their constructor,
    `_apply_objective_bound_trusted_edges()` after the constructor of their parent class (so that the trusted edges are
    known before the safety optimizations are applied), and implement the `_objective_bound_*` hooks below.

    The best heuristic solution is kept in `_objective_bound_heuristic_solution` (objective value, walks) and its
    weights in `_objective_bound_heuristic_weights` (used by the heuristic MIP start of kLeastAbsErrors, and available to
    other safety optimizations needing a solution of cost at most U).
    """

    # Defaults of the optimization options
    optimize_with_objective_bound_trusted_edges = True
    objective_bound_heuristics = HEURISTICS
    # Time limit of each (M)ILP solved by the heuristics
    objective_bound_heuristics_time_limit = 10
    # Flow trust (see utils/flowtrust.py). None: on, except with the solvers in flow_trust_off_with_solvers (the models override
    # it where the held-out benchmark showed no gain)
    optimize_with_flow_trusted_edges = None
    optimize_with_flow_intervals = None
    flow_trust_off_with_solvers = ()
    optimize_with_flow_trusted_paths = True
    # None: as optimize_with_exact_flow_certificate, the special case of distance 0 (the caller wants the (M)ILP if that is False)
    optimize_with_nearest_flow_certificate = None
    # Time limit of each of its steps (at most 5% of the time limit of the model)
    flow_trust_time_limit = 2.0

    # ------------------------------------------------------------------ hooks implemented by the models
    def _objective_bound_is_supported(self) -> bool:
        """Whether the optimization is implemented for this instance of the model."""
        return True

    def _objective_bound_trusted_edges_are_used(self) -> bool:
        """Whether the safety optimizations enabled in the model use the trusted edges."""
        raise NotImplementedError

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

    def _objective_bound_required_sequences(self) -> list:
        """
        Lists of edges that the model enforces to appear in some path (walk) of any weight, besides the subpath (subset)
        constraints, for example the external safe paths.
        """
        return []

    def _objective_bound_solution_walks_and_weights(self):
        """The paths (walks) and weights of the solution of the model."""
        raise NotImplementedError

    def _objective_bound_depth_gate_applies(self) -> bool:
        """Whether the depth gate (see `OBJECTIVE_BOUND_TRUST_MAX_DEPTH`) is checked for this model."""
        return False

    def _objective_bound_extra_upper_bounds(self) -> dict:
        """
        More upper bounds of the model, computed after the heuristics: a dictionary `name -> objective value` of solutions
        that are feasible for the model (evaluated with `_objective_bound_evaluate`), which the model records with
        `_objective_bound_record_heuristic_solution`. None by default.
        """
        return {}

    # ------------------------------------------------------------------ errors of the objective
    def _objective_bound_edge_error(self, edge, flow_value: float, explained_flow: float) -> float:
        """The value of the error variable of `edge` in the model, when the paths (walks) explain `explained_flow` on it."""
        return abs(flow_value - explained_flow)

    def _objective_bound_edge_cost(self, edge, flow_value: float, explained_flow: float) -> float:
        """The contribution of `edge` to the objective of the model, when the paths (walks) explain `explained_flow` on it."""
        return self.edge_error_scaling.get(edge, 1) * self._objective_bound_edge_error(edge, flow_value, explained_flow)

    def _objective_bound_uncovered_edge_cost(self, edge, flow_value: float) -> float:
        """A lower bound on the contribution of `edge` to the objective, when no path (walk) of positive weight uses it."""
        return self.edge_error_scaling.get(edge, 1) * flow_value

    # ------------------------------------------------------------------ initialization
    def _init_objective_bound(self, objective_upper_bound):
        """Called at the beginning of the constructor of the model."""
        self.objective_upper_bound = check_objective_upper_bound(objective_upper_bound, type(self).__name__)
        self.objective_bound_trusted_edges = set()
        # Flow trust (see utils/flowtrust.py): the analysis (`None`: not computed yet, `False`: not available), and the intervals of
        # the explained flow of the edges of self.G
        self._flow_trust_analysis = None
        self._flow_trusted_edges = set()
        self.flow_trusted_paths = []
        self.flow_intervals = {}
        # The best heuristic solution (objective value, walks) and its weights
        self._objective_bound_heuristic_solution = None
        self._objective_bound_heuristic_weights = None
        # The walks of every heuristic (name -> list of walks, before the padding), for the models that re-use them
        self._objective_bound_heuristic_walk_sets = {}

    def _objective_bound_counted_edges(self) -> list:
        """The edges whose error counts in the objective."""
        return [e for e in self.G.edges() if e not in self.edges_to_ignore and e not in self.additional_edges]

    def _objective_bound_trusted_edges_for(self, upper_bound: float) -> set:
        """The set T(U) of the edges that every optimal solution covers with a path (walk) of positive weight."""
        threshold = objective_upper_bound_with_slack(upper_bound + self._real_grid_loss())
        return {
            e for e in self._objective_bound_counted_edges()
            if self._objective_bound_uncovered_edge_cost(e, self.G.edges[e][self.flow_attr]) > threshold
        }

    def _objective_bound_plain_greedy_upper_bound(self):
        """
        The plain greedy U: the objective of the k heaviest paths (walks) with their bottlenecks as weights, not checked
        against the constraints (as the gates of the development version). Not an upper bound in general: used only by
        time-saving decisions (the depth gate, the default of the given-weights safety). `None` without counted edges.
        """
        counted = self._objective_bound_counted_edges()
        flows = {e: self.G.edges[e][self.flow_attr] for e in counted}
        if len(flows) == 0:
            return None
        max_flow_value = max(flows.values())
        capacity = {e: 0 if e in self.additional_edges else flows.get(e, max_flow_value)
                    for e in self.G.edges() if e[0] != self.G.source and e[1] != self.G.sink}
        explained = defaultdict(float)
        for walk, bottleneck in widest_walks_greedy(self.G, capacity, self.k):
            for e in zip(walk[:-1], walk[1:]):
                explained[e] += bottleneck
        return sum(self._objective_bound_edge_cost(e, f, explained.get(e, 0)) for e, f in flows.items())

    def _objective_bound_greedy_trusts_none(self) -> bool:
        """
        The depth gate: whether the plain greedy U (see `_objective_bound_plain_greedy_upper_bound`) trusts no edge.
        Only a time-saving decision: skipping the optimization is always exact.
        """
        upper_bound = self._objective_bound_plain_greedy_upper_bound()
        return upper_bound is None or len(self._objective_bound_trusted_edges_for(upper_bound)) == 0

    def _apply_objective_bound_trusted_edges(self):
        """
        Computes the upper bound U and adds T(U) to the trusted edges for safety. It must be called after the constructor
        of the parent class, and before the safety optimizations are applied. The decision is recorded in
        `solve_statistics["objective_bound_trust"]`.
        """
        self.optimize_with_objective_bound_trusted_edges = self.optimization_options.get(
            "optimize_with_objective_bound_trusted_edges", ObjectiveBoundTrustedEdgesMixin.optimize_with_objective_bound_trusted_edges)
        self.objective_bound_heuristics = self.optimization_options.get(
            "objective_bound_heuristics", ObjectiveBoundTrustedEdgesMixin.objective_bound_heuristics)
        # Set by NumPathsOptimization (the optimum with one path fewer)
        self._objective_upper_bound_source = self.optimization_options.get("objective_upper_bound_source", "user")
        if not isinstance(self.optimize_with_objective_bound_trusted_edges, bool):
            logger.error(f"{__name__}: optimize_with_objective_bound_trusted_edges must be True or False, not {self.optimize_with_objective_bound_trusted_edges!r}")
            raise ValueError(f"optimize_with_objective_bound_trusted_edges must be True or False, not {self.optimize_with_objective_bound_trusted_edges!r}")
        if isinstance(self.objective_bound_heuristics, str) or not all(h in HEURISTICS for h in self.objective_bound_heuristics):
            logger.error(f"{__name__}: objective_bound_heuristics must be a list with elements in {HEURISTICS}, not {self.objective_bound_heuristics!r}")
            raise ValueError(f"objective_bound_heuristics must be a list with elements in {HEURISTICS}, not {self.objective_bound_heuristics!r}")
        self._init_flow_trust_options()

        stats = self.solve_statistics
        stats["objective_upper_bound"] = None
        stats["objective_upper_bound_source"] = None
        stats["objective_bound_trusted_edges"] = 0

        if not isinstance(self.trusted_edges_for_safety, set):
            self.trusted_edges_for_safety = set(self.trusted_edges_for_safety or [])

        def decide(reason):
            stats["objective_bound_trust"] = reason
            logger.debug(f"{__name__}: objective-bound trusted edges: {reason}")

        if not self.optimize_with_objective_bound_trusted_edges:
            return decide("off: optimize_with_objective_bound_trusted_edges = False")
        if not self._objective_bound_is_supported():
            return decide("off: not supported (given weights)")
        if not self._objective_bound_trusted_edges_are_used():
            return decide("off: the enabled safety optimizations do not use trusted edges")
        if self._objective_bound_cover_every_edge():
            return decide("off: cover_every_edge (every edge is covered anyway)")

        start_time = time.perf_counter()
        heuristics = list(self.objective_bound_heuristics)
        if len(heuristics) > 0 and self._objective_bound_depth_gate_applies():
            # the edges of a longest path of the stDAG, without its global source and sink edges
            depth = max(0, nx.dag_longest_path_length(self.G) - 2)
            stats["objective_bound_depth"] = depth
            if depth >= OBJECTIVE_BOUND_TRUST_MAX_DEPTH and self._objective_bound_greedy_trusts_none():
                heuristics = []
                stats["objective_bound_depth_gate"] = True
                if self.objective_upper_bound is None:
                    stats["objective_bound_time"] = time.perf_counter() - start_time
                    return decide(f"off: depth gate (longest path {depth} >= {OBJECTIVE_BOUND_TRUST_MAX_DEPTH} edges and "
                                  f"the greedy U trusts no edge)")

        candidates = {}
        if self.objective_upper_bound is not None:
            candidates[self._objective_upper_bound_source] = self.objective_upper_bound
        if len(heuristics) > 0:
            candidates.update(self._objective_bound_heuristic_upper_bounds(heuristics))
        candidates.update(self._objective_bound_extra_upper_bounds())
        # Internal: a solution of the model (walks, weights) given by the caller, e.g. the incumbent of a first solve
        # (see the deferral of the given-weights safety in kLeastAbsErrors); it becomes a heuristic solution
        given_solution = self.optimization_options.get("objective_upper_bound_solution", None)
        if given_solution is not None:
            walks, weights = given_solution
            value = self._objective_bound_evaluate([list(walk) for walk in walks], list(weights))
            candidates["given_solution"] = value
            self._objective_bound_record_heuristic_solution(value, [list(walk) for walk in walks])
        stats["objective_bound_time"] = time.perf_counter() - start_time
        stats["objective_upper_bound_candidates"] = dict(candidates)

        feasible = {source: value for source, value in candidates.items() if value is not None}
        if len(feasible) == 0:
            return decide("on: no objective upper bound available")
        source = min(feasible, key=lambda name: feasible[name])
        self._objective_bound_set_upper_bound(feasible[source], source)
        decide(f"on: U = {feasible[source]} ({source}) trusts {stats['objective_bound_trusted_edges']} edges")

    def _objective_bound_set_upper_bound(self, upper_bound: float, source: str):
        """Adds T(upper_bound) to the trusted edges, and records the statistics."""
        given_edges = set(self.trusted_edges_for_safety)
        trusted_edges = self._objective_bound_all_trusted_edges_for(upper_bound)
        new_edges = trusted_edges - given_edges
        self.trusted_edges_for_safety |= trusted_edges
        self.objective_bound_trusted_edges = trusted_edges

        stats = self.solve_statistics
        stats["objective_upper_bound"] = upper_bound
        stats["objective_upper_bound_source"] = source
        stats["objective_bound_trusted_edges"] = len(trusted_edges)
        stats["objective_bound_new_trusted_edges"] = len(new_edges)
        if len(new_edges) > 0:
            stats["optimizations_applied"].add("optimize_with_objective_bound_trusted_edges")
        self._apply_flow_intervals(upper_bound)
        # (the walk models apply it after their own limits, see utils/walkmultiplicity.py)
        self._flow_intervals_bound_multiplicities = (
            self.weight_type == int and bool(self.flow_intervals) and not self._weight_0_walks_matter(given_edges))
        logger.info(
            f"{__name__}: objective upper bound U = {upper_bound} (source: {source}) trusts {len(trusted_edges)} edges "
            f"({len(new_edges)} new ones)"
        )

    # ------------------------------------------------------------------ flow trust (see utils/flowtrust.py)
    def _init_flow_trust_options(self):
        cls = ObjectiveBoundTrustedEdgesMixin
        on = self._flow_trust_default()
        self.optimize_with_flow_trusted_edges = self.optimization_options.get(
            "optimize_with_flow_trusted_edges", cls.optimize_with_flow_trusted_edges)
        if self.optimize_with_flow_trusted_edges is None:
            self.optimize_with_flow_trusted_edges = on
        self.optimize_with_flow_trusted_paths = self.optimization_options.get(
            "optimize_with_flow_trusted_paths", cls.optimize_with_flow_trusted_paths)
        self.optimize_with_flow_intervals = self.optimization_options.get(
            "optimize_with_flow_intervals", cls.optimize_with_flow_intervals)
        if self.optimize_with_flow_intervals is None:
            self.optimize_with_flow_intervals = on
        self.optimize_with_nearest_flow_certificate = self.optimization_options.get(
            "optimize_with_nearest_flow_certificate", cls.optimize_with_nearest_flow_certificate)
        if self.optimize_with_nearest_flow_certificate is None:
            self.optimize_with_nearest_flow_certificate = bool(getattr(self, "optimize_with_exact_flow_certificate", True))
        for name in ("optimize_with_flow_trusted_edges", "optimize_with_flow_intervals", "optimize_with_flow_trusted_paths",
                     "optimize_with_nearest_flow_certificate"):
            value = getattr(self, name)
            if not isinstance(value, bool):
                logger.error(f"{__name__}: {name} must be True or False, not {value!r}")
                raise ValueError(f"{name} must be True or False, not {value!r}")
        value = self.optimization_options.get("flow_trust_time_limit", cls.flow_trust_time_limit)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
            logger.error(f"{__name__}: flow_trust_time_limit must be a non-negative number, not {value!r}")
            raise ValueError(f"flow_trust_time_limit must be a non-negative number, not {value!r}")
        self.flow_trust_time_limit = min(
            float(value), 0.05 * float((self.solver_options or {}).get("time_limit", sw.SolverWrapper.time_limit)))

    def _flow_trust_default(self) -> bool:
        """The meaning of the value `None` of `optimize_with_flow_trusted_edges` and `optimize_with_flow_intervals`."""
        off = type(self).flow_trust_off_with_solvers
        return len(off) == 0 or (self.solver_options or {}).get("external_solver", sw.SolverWrapper.external_solver) not in off

    def _flow_trust_is_on(self) -> bool:
        """Whether the options of the models on DAGs turn the flow-trusted edges on (also before `_init_flow_trust_options()`)."""
        cls = ObjectiveBoundTrustedEdgesMixin
        option = self.optimization_options.get("optimize_with_flow_trusted_edges", cls.optimize_with_flow_trusted_edges)
        return bool((option is None or option)
                    and self.optimization_options.get("optimize_with_objective_bound_trusted_edges",
                                                      cls.optimize_with_objective_bound_trusted_edges))

    def _flow_trust_new_analysis(self, flows: dict, factors: dict):
        """The `flowtrust.FlowTrust` of the model: the cost functions of its edges are the terms of its objective."""
        # (integer error variables ignore the rounding noise of integral flow values, see `_integer_edge_errors()`)
        rounded = self._integer_edge_errors()
        costs = {e: flowtrust.absolute_error(round(f) if rounded else f, factors.get(e, 1)) for e, f in flows.items()}
        return flowtrust.FlowTrust(self.G.edges, self.G.source, self.G.sink, costs, self.weight_type == int, self.flow_trust_time_limit)

    def _flow_trust_limit(self, upper_bound: float) -> float:
        """The largest cost of the flows to consider, given an upper bound on the optimum."""
        return objective_upper_bound_with_slack(upper_bound + self._real_grid_loss())

    def _real_grid_loss(self) -> float:
        """
        0, except with CP-SAT and real weights, which are then multiples of 1/D (`cpsat_real_step`): some solution on this grid
        has at most this larger objective value than an optimal solution of real weights. So all that is derived from an upper
        bound U must hold for the solutions of value at most U plus this loss; otherwise the grid can have no solution left.

        Proof. Round every weight of an optimal solution to a multiple of 1/D, up if it would fall below the minimum weight of
        the constraints: it changes by at most 1/D, and the explained flow of an edge by at most 1/D for every path. The
        error variables are rounded up, by less than 1/D. The scaling factors are at most 1. The k paths have together at most
        k * (edges of a longest path) edges.
        """
        step = cpsatbackend.real_step(self.solver_options)
        if step == 0:
            return 0.0
        if getattr(self, "_real_grid_loss_value", None) is None:
            # (only the models on DAGs support real weights with CP-SAT)
            longest = nx.dag_longest_path_length(self.G, weight=None, default_weight=1)
            self._real_grid_loss_value = step * (self.k * longest + self.G.number_of_edges())
        return self._real_grid_loss_value

    def _get_flow_trust_analysis(self):
        """The analysis of the flows of the graph (computed at the first call), or `None` if it is not available."""
        if self._flow_trust_analysis is None:
            stats = self.solve_statistics
            start_time = time.perf_counter()
            self._flow_trust_analysis = False
            flows = {e: self.G.edges[e][self.flow_attr] for e in self._objective_bound_counted_edges()}
            try:
                if len(flows) > 0:
                    self._flow_trust_analysis = self._flow_trust_new_analysis(flows, self.edge_error_scaling)
                    stats["nearest_flow_objective"] = float(self._flow_trust_analysis.network.lower_bound())
            except flowtrust.OutOfTime:
                logger.debug(f"{__name__}: the nearest flow was not found within {self.flow_trust_time_limit} s")
            stats["nearest_flow_time"] = time.perf_counter() - start_time
        return self._flow_trust_analysis or None

    def _nearest_flow_certificate_bound(self):
        """A lower bound on the true objective of every solution (see `flowtrust`), exactly, or `None`."""
        analysis = self._get_flow_trust_analysis()
        return None if analysis is None else analysis.network.lower_bound()

    def _objective_bound_all_trusted_edges_for(self, upper_bound: float) -> set:
        """T(upper_bound) and, with `optimize_with_flow_trusted_edges`, the edges used by every flow of cost at most `upper_bound`."""
        trusted_edges = self._objective_bound_trusted_edges_for(upper_bound)
        stats = self.solve_statistics
        stats["flow_trusted_edges"] = None
        if not self.optimize_with_flow_trusted_edges:
            return trusted_edges
        analysis = self._get_flow_trust_analysis()
        if analysis is None:
            return trusted_edges
        start_time = time.perf_counter()
        # (the ignored and the additional edges have no cost, but can be trusted too, if every such flow uses them)
        self._flow_trusted_edges = analysis.trusted_edges(self._flow_trust_limit(upper_bound), self.flow_trust_time_limit)
        flow_trusted = {
            e for e in self._flow_trusted_edges
            if e[0] != self.G.source and e[1] != self.G.sink and e not in self.additional_edges}
        stats["flow_trusted_edges"] = len(flow_trusted)
        stats["flow_trusted_edges_complete"] = analysis.complete
        stats["flow_trust_time"] = stats.get("flow_trust_time", 0.0) + time.perf_counter() - start_time
        if len(flow_trusted - trusted_edges) > 0:
            stats["optimizations_applied"].add("optimize_with_flow_trusted_edges")
        return trusted_edges | flow_trusted

    def _find_flow_trusted_paths(self, upper_bound: float) -> list:
        """
        The option `optimize_with_flow_trusted_paths` (DAGs): the maximal paths with positive excess in every flow of cost at most
        `upper_bound`, as lists of edges of `self.G`. They are in a path of positive weight of every optimal solution. The edges trusted
        by the flows must have been computed for the same bound. They are also kept in `self.flow_trusted_paths`.
        """
        if not (self.optimize_with_flow_trusted_edges and self.optimize_with_flow_trusted_paths) \
                or len(self._objective_bound_cycle_edges()) > 0:
            return []
        analysis = self._get_flow_trust_analysis()
        if analysis is None:
            return []
        stats = self.solve_statistics
        start_time = time.perf_counter()
        self.flow_trusted_paths = analysis.safe_paths(
            self._flow_trust_limit(upper_bound), self._flow_trusted_edges, self.flow_trust_time_limit)
        stats["flow_trusted_paths"] = len(self.flow_trusted_paths)
        stats["flow_trusted_paths_complete"] = analysis.complete
        stats["flow_trusted_paths_time"] = stats.get("flow_trusted_paths_time", 0.0) + time.perf_counter() - start_time
        if len(self.flow_trusted_paths) > 0:
            stats["optimizations_applied"].add("optimize_with_flow_trusted_paths")
        return self.flow_trusted_paths

    def _apply_flow_intervals(self, upper_bound: float):
        """
        The option `optimize_with_flow_intervals`: the intervals of the explained flow of the edges in all optimal solutions, which
        the models use as bounds of the products (weight times edge variable), of the errors and of the residuals.
        """
        if not self.optimize_with_flow_intervals:
            return
        analysis = self._get_flow_trust_analysis()
        if analysis is None:
            return
        stats = self.solve_statistics
        start_time = time.perf_counter()
        intervals = analysis.intervals(self._flow_trust_limit(upper_bound), self.flow_trust_time_limit)
        stats["flow_trust_time"] = stats.get("flow_trust_time", 0.0) + time.perf_counter() - start_time
        if len(intervals) > 0:
            self.flow_intervals = intervals
            stats["flow_intervals_complete"] = analysis.complete
            stats["optimizations_applied"].add("optimize_with_flow_intervals")

    def _weight_0_walks_matter(self, given_edges: set) -> str:
        """
        Why some optimal solution can need its walks of weight 0, or `""`. Otherwise every walk of weight 0 can be replaced by a copy of
        a walk of positive weight: this does not change the objective, and all constraints are covered by walks of positive weight.
        """
        if len(self._objective_bound_required_sequences()) > 0:
            return "external safe paths"
        if len(self._objective_bound_constraint_sequences()) > 0 and not self._objective_bound_min_weight() > 0:
            return "constraints without minimum weight"
        constrained = {e for sequence in self._objective_bound_constraint_sequences() for e in sequence}
        if any(e not in constrained and e not in self.objective_bound_trusted_edges for e in given_edges):
            return "trusted edges given by the user"
        return ""

    # ------------------------------------------------------------------ the bounds from the intervals of the flow trust
    def _flow_interval_product_ub(self, model_edge, default: float):
        """An upper bound on the flow of one path on `model_edge` smaller than `default`, or `None`."""
        interval = self.flow_intervals.get(self.contraction.get_expansion(model_edge)[0]) if self.flow_intervals else None
        if interval is None or interval[1] is None or interval[1] >= default:
            return None
        return int(interval[1]) if self.weight_type == int else float(interval[1]) * (1 + 1e-9) + 1e-9

    def _flow_interval_bound(self, model_edge, default: float) -> float:
        bound = self._flow_interval_product_ub(model_edge, default)
        return default if bound is None else bound

    def _flow_interval_residual_range(self, edge, residual_range: tuple) -> tuple:
        """The range of flow value - explained flow on `edge`, cut with the interval of the explained flow."""
        interval = self.flow_intervals.get(edge) if self.flow_intervals else None
        if interval is None:
            return residual_range
        flow_value, (low, high) = self.G.edges[edge][self.flow_attr], residual_range
        # (integers need no margin; and with bounds such as 1 + 5e-8, Gurobi 13.0.3 returned a wrong optimum)
        exact = self.weight_type == int and all(x is None or x == int(x) for x in (flow_value, *interval))
        margin = 0.0 if exact else 1e-9 * max(1.0, flow_value)
        high = min(high, float(flow_value - interval[0]) + margin)
        if interval[1] is not None:
            low = max(low, float(flow_value - interval[1]) - margin)
        return low, high

    def _flow_interval_error_ub(self, edge, flow_value, default: float) -> float:
        low, high = self._flow_interval_residual_range(edge, (-default, flow_value))
        return min(default, max(abs(low), abs(high)))

    # ------------------------------------------------------------------ feasibility and objective of a solution
    def _objective_bound_evaluate(self, walks: list, weights: list):
        """
        Returns the objective value (of the model) of the solution made up of the `walks` (lists of nodes of `self.G`,
        without its global source and sink) with the `weights`, if this solution is feasible for the model, and `None`
        otherwise. The weights are first rounded (for integer weights) and clipped to their bounds. If a subpath (subset)
        constraint is covered only by walks of weight smaller than the minimum weight, the largest of these weights is
        raised to the minimum weight.

        The objective value is computed from the flow values, the walks and the weights, not from solver variables.
        The weights after rounding, clipping and repairs are kept in `_objective_bound_last_evaluated_weights`.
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
        for covering in self._objective_bound_covering_walks(walks_edge_counts):
            if any(weights[i] >= min_weight for i in covering):
                continue
            if len(covering) == 0 or min_weight > weight_ub:
                return None
            heaviest = max(covering, key=lambda i: weights[i])
            weights[heaviest] = int(math.ceil(min_weight)) if self.weight_type == int else float(min_weight)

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
            if exceeds(self._objective_bound_edge_error(e, flow_value, explained), self._objective_bound_error_ub(e)):
                return None
            objective += self._objective_bound_edge_cost(e, flow_value, explained)
        if len(self.additional_edges) > 0:
            objective += self.additional_edges_lambda * sum(1 for e in self.additional_edges if e in used_edges)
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
        walks, weights = self._objective_bound_solution_walks_and_weights()
        walks, weights = list(walks), list(weights)
        nonempty = [walk for walk in walks if len(walk) > 0]
        if len(nonempty) > 0 and len(walks) < self.k:
            walks += [nonempty[0]] * (self.k - len(walks))
            weights += [0] * (self.k - len(weights))
        return self._objective_bound_evaluate(walks, weights)

    def get_objective_lowerbound_for_any_k(self):
        """
        A lower bound on the optimum of this model for **every** number of paths (walks): the distance
        $\\min_g \\sum_e c_e |f_e - g_e|$ from the flow values to the nearest flow $g$ of the graph (non-negative, conserved at
        every node except the global source and sink; the ignored and additional edges free, without cost). The flow
        explained by any solution is such a flow, and its objective is at least this distance (the penalties of the
        additional edges, the integrality of the weights and errors, and the constraints only add to it). One linear
        program, computed once and cached. Used by [NumPathsOptimization](numpathsoptimization.md) to decide its delta
        stopping rule without solving the next model. Returns `None` if the LP was not solved.
        """
        cached = getattr(self, "_objective_lowerbound_for_any_k", "unset")
        if cached != "unset":
            return cached
        value = None
        try:
            counted = self._objective_bound_counted_edges()
            flows = {e: float(self.G.edges[e][self.flow_attr]) for e in counted}
            scaling = getattr(self, "edge_error_scaling", {}) or {}
            options = {key: v for key, v in (self.solver_options or {}).items() if key != "objective_cutoff"}
            time_limit = min(10.0, float(options.get("time_limit", sw.SolverWrapper.time_limit)))
            corrected = min_error_flow_values(self.G, flows, scaling, set(), options, time_limit,
                                              statistics=getattr(self, "solve_statistics", None))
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
        for _ in range(self.k + num_constraints + 1):
            current = [w for w, _ in added] + [w for w, _ in kept]
            uncovered = self._objective_bound_uncovered_sequences(current)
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

    def _objective_bound_heuristic_upper_bounds(self, heuristics) -> dict:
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
        solver_options = {key: v for key, v in (self.solver_options or {}).items() if key != "objective_cutoff"}
        time_limit = min(
            ObjectiveBoundTrustedEdgesMixin.objective_bound_heuristics_time_limit,
            float(solver_options.get("time_limit", sw.SolverWrapper.time_limit)),
        )

        inner_edges = [
            e for e in self.G.edges() if e[0] != self.G.source and e[1] != self.G.sink
        ]
        results = {}
        for heuristic in heuristics:
            if heuristic == HEURISTIC_GREEDY:
                capacity = {e: 0 if e in self.additional_edges else flows.get(e, max_flow_value) for e in inner_edges}
            elif heuristic == HEURISTIC_MIN_ERROR_FLOW_GREEDY:
                try:
                    corrected_flow = min_error_flow_values(
                        self.G, flows, self.edge_error_scaling, set(self.additional_edges), solver_options, time_limit,
                        statistics=self.solve_statistics)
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
            self._objective_bound_heuristic_walk_sets[heuristic] = [list(walk) for walk in walks]
            # Padding with copies of weight 0 (they use no new additional edge)
            padded_walks = walks + [walks[0]] * (self.k - num_greedy_walks)

            weights = [min(self._objective_bound_weight_ub(), b) for b in bottlenecks] + [0] * (self.k - num_greedy_walks)
            results[heuristic] = self._objective_bound_evaluate(padded_walks, weights)
            self._objective_bound_record_heuristic_solution(results[heuristic], padded_walks)

            walks_edge_counts = [walk_edge_counts(self.G, walk) for walk in walks]
            covering = self._objective_bound_covering_walks(walks_edge_counts)
            try:
                refitted = refit_weights_least_absolute_errors(
                    walks_edge_counts, flows, self.edge_error_scaling, self.weight_type,
                    math.floor(self._objective_bound_weight_ub() + 1e-9) if self.weight_type == int else self._objective_bound_weight_ub(),
                    covering, self._objective_bound_min_weight(), solver_options, time_limit,
                    statistics=self.solve_statistics,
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
            self._objective_bound_heuristic_weights = list(getattr(self, "_objective_bound_last_evaluated_weights", []))


class LeastSquaresObjectiveBoundTrustedEdgesMixin(ObjectiveBoundTrustedEdgesMixin):
    """
    The objective-bound trusted edges for the least-squares models ([`kLeastSquares`](k-least-squares.md) and
    [`kLeastSquaresCycles`](k-least-squares-cycles.md)), whose objective is $\\sum_e c_e (f_e - \\phi_e)^2$ plus the penalty of
    the used additional edges. If $U \\geq OPT$, every edge with $c_e f_e^2 > U$ is covered by a path (walk) of positive
    weight in every optimal solution. The heuristic solutions are evaluated with the exact least-squares objective. This is
    also an upper bound for the piecewise-linear outer approximation solved with HiGHS, whose objective is at most the
    least-squares one, and equal to it for an uncovered edge (the residual $f_e$ is a breakpoint).
    For the exact model, the chosen bound also becomes the model's `objective_upper_bound`, which bounds the residuals by
    $\\sqrt{U / c_e}$. This is not done for the piecewise-linear approximation, whose breakpoints depend on these bounds:
    so that the approximation, and thus its optimum, is the same with and without this optimization.
    """

    # Whether the breakpoints of the tangents are known when the flow trust is computed
    flow_trust_tangents_are_final = True

    def get_objective_lowerbound_for_any_k(self):
        # The L1 distance to the nearest flow is not a lower bound of the least-squares objective
        return None

    def _objective_bound_edge_cost(self, edge, flow_value: float, explained_flow: float) -> float:
        return self.edge_error_scaling.get(edge, 1) * (flow_value - explained_flow) ** 2

    def _objective_bound_uncovered_edge_cost(self, edge, flow_value: float) -> float:
        return self.edge_error_scaling.get(edge, 1) * flow_value * flow_value

    def _flow_trust_new_analysis(self, flows: dict, factors: dict):
        # The model that is solved without Gurobi minimizes the tangents, whose optimal solutions need not be (near-)optimal for the
        # squares: the flows are then compared by the cost of the tangents. U is valid for both: the cost of a solution with the
        # tangents is at most the cost with the squares.
        edges, source, sink, integer = self.G.edges, self.G.source, self.G.sink, self.weight_type == int
        if self.exact:
            return flowtrust.square_analysis(edges, source, sink, flows, factors, integer, self.flow_trust_time_limit)
        costs = {e: flowtrust.tangent_model_of_square(f, factors.get(e, 1), self._get_residual_breakpoints(*e, self._get_residual_range(*e)))
                 for e, f in flows.items()}
        self._flow_trust_tangent_costs = costs
        return flowtrust.FlowTrust(edges, source, sink, costs, integer, self.flow_trust_time_limit)

    def _flow_trust_limit(self, upper_bound: float) -> float:
        # The cost of the best heuristic solution with the tangents can be smaller than with the squares, and is an upper bound on the
        # optimum of the model with the tangents, if the solution is feasible: a bound given by the user also bounds the residuals of the
        # model, which hold for the solutions of (true) objective at most this bound
        costs = getattr(self, "_flow_trust_tangent_costs", None) \
            if self.flow_trust_tangents_are_final and self._get_flow_trust_analysis() is not None else None
        solution, weights = self._objective_bound_heuristic_solution, self._objective_bound_heuristic_weights
        if costs is not None and solution is not None and weights and len(weights) == len(solution[1]) \
                and (self.objective_upper_bound is None or solution[0] <= self.objective_upper_bound):
            explained, used = defaultdict(int), set()
            for walk, weight in zip(solution[1], weights):
                for e, multiplicity in walk_edge_counts(self.G, walk).items():
                    explained[e] += Fraction(weight) * multiplicity
                    used.add(e)
            value = sum(flowtrust.evaluate(cost, explained[e]) for e, cost in costs.items())
            if len(self.additional_edges) > 0:
                value += Fraction(self.additional_edges_lambda) * len(used & set(self.additional_edges))
            upper_bound = min(upper_bound, float(value))
            self.solve_statistics["flow_trust_tangent_upper_bound"] = upper_bound
        return objective_upper_bound_with_slack(upper_bound)

    def _nearest_flow_certificate_bound(self):
        # The least-squares distance to the nearest flow, also for the approximation: a solution of this cost is optimal for the squares
        if self.exact:
            return super()._nearest_flow_certificate_bound()
        flows = {e: self.G.edges[e][self.flow_attr] for e in self._objective_bound_counted_edges()}
        try:
            return flowtrust.square_analysis(self.G.edges, self.G.source, self.G.sink, flows, self.edge_error_scaling,
                                             self.weight_type == int, self.flow_trust_time_limit).network.lower_bound()
        except flowtrust.OutOfTime:
            return None

    def _objective_bound_error_ub(self, edge) -> float:
        # The residual ranges of the model are implied by the bounds on the weights and the products
        return float("inf")

    def _apply_least_squares_objective_bound(self):
        """Computes the upper bound (see `_apply_objective_bound_trusted_edges`); for the exact model it becomes
        `objective_upper_bound`, and the edges it forces are recorded."""
        self._apply_objective_bound_trusted_edges()
        upper_bound = self.solve_statistics.get("objective_upper_bound")
        if not self.exact:
            return
        if upper_bound is not None and (self.objective_upper_bound is None or upper_bound < self.objective_upper_bound):
            self.objective_upper_bound = upper_bound
            self.edges_forced_by_objective_upper_bound = set(self.objective_bound_trusted_edges)
            self.solve_statistics["objective_upper_bound_trusted_edges"] = len(self.edges_forced_by_objective_upper_bound)


class LossLocalSearchMixin:
    """
    The option `optimize_with_loss_local_search` of `kLeastAbsErrors`, `kLeastSquares` and of the same models on graphs with cycles: a first short solve, a
    search for a better solution, and a second solve that uses it (see `flowpaths/utils/losslocalsearch.py` and `walklocalsearch.py`). Part of
    `ObjectiveBoundPathsMixin` and `ObjectiveBoundWalksMixin`, which have the hooks for paths and walks; also the deferral of the given-weights safety uses it.
    """

    def _freeze_init_kwargs(self):
        """Copies the inputs of a model that may be rebuilt later (once), preserving the identity of the nodes across the graph and constraints."""
        if getattr(self, "_init_kwargs_are_frozen", False):
            return
        graph = self._init_kwargs["G"]
        memo = {id(node): node for node in graph}
        memo[id(graph)] = graph.copy()
        self._init_kwargs = copy.deepcopy(self._init_kwargs, memo)
        self._init_kwargs_are_frozen = True

    def _solve_briefly_and_rebuild(self, name: str, first: float, improve=None) -> bool:
        """
        The model is first solved for at most `first` seconds (and at most 10% of its time limit). If that proves
        optimality (or infeasibility), the result is returned. Otherwise the model is rebuilt within the
        remaining time (the solver of the rebuilt model gets the time limit minus all the time since this method was
        called, including the rebuilding), with the incumbent of the solver (if it improves U) as the upper bound U, as
        the heuristic solution of R_agg and as a MIP start, and the rebuilt model is solved; this model then becomes the
        rebuilt one. Exact: both models have the same optimum. The incumbent is evaluated with the model's own objective
        on its paths and weights (for the piecewise-linear approximation of kLeastSquares: the least-squares objective,
        which is at least the piecewise-linear one, so it is still an upper bound of the model that is solved). The
        outcome is in `solve_statistics[name]`.

        `improve(incumbent, remaining, phase)`, if given, is called before the rebuilding with the incumbent `(value, walks,
        weights)` or `None`, and returns a solution of the same form, at least as good (or `None`).
        """
        self._given_weights_safety_deferred = False
        self._loss_local_search_deferred = False
        start_time = time.perf_counter()
        current_limit = self.solver.time_limit
        # The time limit of the whole solve (that of the solver, if the model reduced it)
        time_limit = min(float(self.solver_options.get("time_limit", sw.SolverWrapper.time_limit)), float(current_limit))
        if time_limit != float("inf"):
            first = min(first, 0.1 * time_limit)
        first = max(first, 1e-3)  # (the solvers need a positive time limit)
        phase = {"time_limit": first}
        self.solve_statistics[name] = phase
        self.solver.set_time_limit(first)
        solved = self.solve()
        status = self.solver.get_model_status()
        phase.update(time=time.perf_counter() - start_time, status=status)
        if solved or status != "kTimeLimit":
            self.solver.set_time_limit(current_limit)
            phase["rebuilt"] = False
            return solved
        remaining = (time_limit - (time.perf_counter() - start_time)) if time_limit != float("inf") else time_limit
        if remaining <= 0.1:
            self.solver.set_time_limit(current_limit)
            phase["rebuilt"] = False
            return False
        incumbent = None
        if self.has_incumbent_solution():
            try:
                walks_weights = self._incumbent_walks_and_weights()
                if walks_weights is not None:
                    value = self._objective_bound_evaluate(*walks_weights)
                    if value is not None:
                        incumbent = (value, walks_weights[0], list(self._objective_bound_last_evaluated_weights))
                        phase["incumbent_objective"] = value
            except Exception as e:  # the incumbent is only a start
                logger.debug(f"{__name__}: could not read the incumbent of the deferral phase: {e}")
        if improve is not None:
            incumbent = improve(incumbent, remaining, phase)
        kwargs = dict(self._init_kwargs)
        kwargs["k"] = self.k
        options = dict(kwargs.get("optimization_options") or {})
        if hasattr(self, "given_weights_safety_deferral_time"):
            options["given_weights_safety_deferral_time"] = 0
        if improve is not None:
            options["optimize_with_loss_local_search"] = False
            if getattr(self, "optimize_with_given_weights_safety", True) is None:
                options["optimize_with_given_weights_safety"] = False
        # The sparse upper bound of this model (kLeastSquares, see utils/sparseupperbound.py), if computed, is not
        # computed again by the rebuilt model (the same instance)
        if getattr(self, "_sparse_upper_bound_result", None) is not None:
            options["sparse_upper_bound_solution"] = self._sparse_upper_bound_result
        upper_bound = self.solve_statistics.get("objective_upper_bound")
        if incumbent is not None and (upper_bound is None or incumbent[0] < upper_bound or (improve is not None and incumbent[0] <= upper_bound)):
            # (the heuristics give no smaller upper bounds)
            options["objective_bound_heuristics"] = []
            options["objective_upper_bound_solution"] = ([list(walk) for walk in incumbent[1]], list(incumbent[2]))
        kwargs["optimization_options"] = options
        kwargs["solver_options"] = {**(kwargs.get("solver_options") or {}), "time_limit": remaining}
        known = None
        if improve is not None and self._refutation_applies(incumbent):
            # Only the solutions better than the known one are of interest, of value at most U - 1: if there are none, the known one is optimal
            better, bound = incumbent[0] - 1, self._nearest_flow_certificate_bound()
            if better < 0 or (bound is not None and better < bound - 1e-6 * max(1, bound)):
                phase["rebuilt"] = False
                return self._install_known_solution(incumbent, phase, start_time)
            refutation = {**kwargs, "objective_upper_bound": better,
                          "optimization_options": {**options, "objective_bound_heuristics": []},
                          "solver_options": {**kwargs["solver_options"], "objective_cutoff": better + 0.5}}
            refutation["optimization_options"].pop("objective_upper_bound_solution", None)
            try:
                rebuilt = type(self)(**refutation)
                known, incumbent = incumbent, None
            except ValueError as e:  # (a model may reject a bound below the optimum)
                logger.debug(f"{__name__}: no refutation of the value {better}: {e}")
        phase["refutation"] = known is not None
        if known is None:
            rebuilt = type(self)(**kwargs)
        phase["rebuilt"] = True
        phase["rebuild_time"] = time.perf_counter() - start_time - phase["time"]
        if incumbent is not None:
            try:
                phase["start_set"] = rebuilt._set_start_solution(incumbent[1], incumbent[2])
                rebuilt._heuristic_mip_start_done = True
            except Exception as e:  # a start only
                logger.debug(f"{__name__}: the MIP start of the incumbent failed: {e}")
        # Include construction and MIP start submission in the caller's wall-clock budget.
        if time_limit != float("inf"):
            elapsed = time.perf_counter() - start_time
            if elapsed >= time_limit:
                phase.update(total_time=elapsed, rebuilt_time_limit=0)
                if known is not None:
                    return self._install_known_solution(known, phase, start_time, "kTimeLimit")
                self.solver.set_time_limit(current_limit)
                return False
            if isinstance(getattr(rebuilt, "solver", None), sw.SolverWrapper):
                rebuilt.solver.set_time_limit(min(rebuilt.solver.time_limit, time_limit - elapsed))
                phase["rebuilt_time_limit"] = rebuilt.solver.time_limit
        solved = rebuilt.solve()
        phase["total_time"] = time.perf_counter() - start_time
        if known is not None and not solved:
            status = rebuilt.solver.get_model_status()
            if status == "kInfeasible" or not rebuilt.has_incumbent_solution():
                return self._install_known_solution(known, phase, start_time, None if status == "kInfeasible" else status)
        rebuilt.solve_statistics[name] = phase
        if improve is not None:
            rebuilt.solve_statistics["loss_local_search_decision"] = self.solve_statistics["loss_local_search_decision"]
            rebuilt.solve_statistics["optimizations_applied"].add("optimize_with_loss_local_search")
        # Keep the entire winning model: solver variables and contracted edges are phase-specific.
        if not solved and self.has_incumbent_solution():
            previous = self.get_incumbent_objective_value()
            current = rebuilt.get_incumbent_objective_value() if rebuilt.has_incumbent_solution() else None
            if current is None or (previous is not None and previous <= current):
                phase["retained_first_incumbent"] = True
                self.solver.set_time_limit(current_limit)
                return False
        # This model becomes the rebuilt one
        self.__dict__.clear()
        self.__dict__.update(rebuilt.__dict__)
        return solved

    def _refutation_applies(self, known) -> bool:
        """
        The option `loss_local_search_refutation`: after the local search, the rebuilt model has only the solutions of value at most U - 1, where U
        is the value of the `known` one. Only if every solution has an integer value.
        """
        on = self.loss_local_search_refutation
        solver = self.solver_options.get("external_solver", sw.SolverWrapper.external_solver)
        if on is None:
            on = solver in type(self).loss_local_search_refutation_solvers
        if not on or known is None or self.weight_type != int or not float(known[0]).is_integer():
            return False
        if self.loss_local_search_squared and (solver == "highs" or not self.exact):
            return False  # (an approximation of the squares)
        if self.solver_options.get("objective_cutoff") is not None or self.optimization_options.get("objective_cutoff") is not None:
            return False
        return all(float(x).is_integer() for e in self._objective_bound_counted_edges()
                   for x in (self.G.edges[e][self.flow_attr], self.edge_error_scaling.get(e, 1)))

    def _install_known_solution(self, known, phase: dict, start_time: float, status: str = None) -> bool:
        """
        The solution `known = (value, walks, weights)` becomes the solution of this model, if it was proven optimal (`status` is `None`), or its
        incumbent, if the solver stopped with the given `status`. Returns whether the model is solved.
        """
        _, walks, weights = known
        some_walk = next(list(walk) for walk in walks if len(walk) > 0)
        pairs = [(list(walk), weight) for walk, weight in zip(walks, weights) if len(walk) > 0]
        pairs += [(some_walk, 0)] * (self.k - len(pairs))
        walks, weights = [walk for walk, _ in pairs], [weight for _, weight in pairs]
        explained = defaultdict(int)
        for walk, weight in pairs:
            for e, multiplicity in walk_edge_counts(self.G, walk).items():
                explained[e] += multiplicity * weight
        errors = {e: self._objective_bound_edge_error(e, self.G.edges[e][self.flow_attr], explained.get(e, 0))
                  for e in self._objective_bound_counted_edges()}
        self._install_solution(walks, weights, errors, status)
        phase["known_solution_proven_optimal"] = status is None
        if self.loss_local_search_squared:
            self.solve_statistics["true_objective_value" if status is None else "incumbent_true_objective_value"] = known[0]
        phase["total_time"] = time.perf_counter() - start_time
        self.solve_statistics["optimizations_applied"].add("optimize_with_loss_local_search")
        self.solve_statistics[f"milp_solver_status_for_num_paths_{self.k}"] = "kOptimal" if status is None else status
        return self._is_solved

    # ------------------------------------------------------------------ hooks for paths and walks
    def _set_start_solution(self, walks: list, weights: list) -> bool:
        """Passes a solution (lists of nodes of `self.G`, without source and sink) to the solver as a start."""
        raise NotImplementedError

    def _install_solution(self, walks: list, weights: list, errors: dict, status: str):
        """The given k paths (walks) become the solution of the model (`status` is `None`), or its incumbent."""
        raise NotImplementedError

    def _loss_local_search_obstacle(self) -> str:
        """The reason why the local search does not apply to this instance, or `None`."""
        return None

    def _new_loss_local_search(self, terms: dict):
        """The local search for the edge errors `terms` (`{edge: (flow value, factor)}`)."""
        raise NotImplementedError

    # ------------------------------------------------------------------ local search for the upper bound U
    # The model supports `optimize_with_loss_local_search` (see flowpaths/utils/losslocalsearch.py)
    supports_loss_local_search = False
    loss_local_search_squared = False
    optimize_with_loss_local_search = False
    # The search starts after a first solve of at most this many seconds, and takes at most this many seconds (each at
    # most 10% of the time limit)
    loss_local_search_start_time = 1.0
    loss_local_search_start_time_by_solver = {}  # (other values for some solvers)
    loss_local_search_solvers = None  # (the solvers with which it is on by default; None: all)
    loss_local_search_time_limit = 2.0
    # None: with the solvers of `loss_local_search_refutation_solvers`
    loss_local_search_refutation = None
    loss_local_search_refutation_solvers = ()

    def _init_loss_local_search(self):
        """
        Reads the options of the local search (see `flowpaths/utils/losslocalsearch.py`) and decides whether it applies; the decision is in
        `solve_statistics["loss_local_search_decision"]`. Must be called after `_apply_objective_bound_trusted_edges()` and before the (M)ILP
        is built, because the given-weights safety is off by default if the local search applies.
        """
        self._loss_local_search_deferred = False
        on = self.optimization_options.get("optimize_with_loss_local_search", None)
        not_faster = on is None and type(self).loss_local_search_solvers is not None and \
            self.solver_options.get("external_solver", sw.SolverWrapper.external_solver) not in type(self).loss_local_search_solvers
        on = type(self).optimize_with_loss_local_search and not not_faster if on is None else on
        if not isinstance(on, bool):
            logger.error(f"{__name__}: optimize_with_loss_local_search must be None, True or False, not {on!r}")
            raise ValueError(f"optimize_with_loss_local_search must be None, True or False, not {on!r}")
        solver = self.solver_options.get("external_solver", sw.SolverWrapper.external_solver)
        self.loss_local_search_start_time = self.optimization_options.get(
            "loss_local_search_start_time", type(self).loss_local_search_start_time_by_solver.get(solver, type(self).loss_local_search_start_time))
        self.loss_local_search_time_limit = self.optimization_options.get("loss_local_search_time_limit", type(self).loss_local_search_time_limit)
        for key in ("loss_local_search_start_time", "loss_local_search_time_limit"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
                logger.error(f"{__name__}: {key} must be a non-negative number, not {value!r}")
                raise ValueError(f"{key} must be a non-negative number, not {value!r}")
        self.loss_local_search_refutation = self.optimization_options.get("loss_local_search_refutation", None)
        if self.loss_local_search_refutation not in (None, True, False) or isinstance(self.loss_local_search_refutation, (int, float)) \
                and not isinstance(self.loss_local_search_refutation, bool):
            logger.error(f"{__name__}: loss_local_search_refutation must be None, True or False, not {self.loss_local_search_refutation!r}")
            raise ValueError(f"loss_local_search_refutation must be None, True or False, not {self.loss_local_search_refutation!r}")
        self.optimize_with_loss_local_search = on
        if not on:
            reason = "off: not faster with this solver" if not_faster else "off: optimize_with_loss_local_search = False"
        elif not self.supports_loss_local_search:
            reason = "off: not supported by this model"
        elif not str(self.solve_statistics.get("objective_bound_trust", "")).startswith("on"):
            reason = "off: no use of an upper bound on the objective"
        elif len(self.additional_edges) > 0 or getattr(self, "external_safe_paths", None):
            reason = "off: additional edges or external safe paths"
        elif self._loss_local_search_obstacle() is not None:
            reason = "off: " + self._loss_local_search_obstacle()
        else:
            reason = "on"
            self._loss_local_search_deferred = True
            self._freeze_init_kwargs()
        self.solve_statistics["loss_local_search_decision"] = reason

    def _solve_loss_local_search_deferred(self) -> bool:
        """
        The option `optimize_with_loss_local_search`: the model is first solved for at most `loss_local_search_start_time` seconds. If that
        does not finish, a local search improves the best known solution, and the model is rebuilt with it (see
        `_solve_briefly_and_rebuild`). The outcome is in `solve_statistics["loss_local_search"]`.
        """
        return self._solve_briefly_and_rebuild("loss_local_search", float(self.loss_local_search_start_time), self._run_loss_local_search)

    def _run_loss_local_search(self, incumbent, remaining: float, phase: dict):
        start_time = time.perf_counter()
        best = incumbent
        if self._objective_bound_heuristic_solution is not None and self._objective_bound_heuristic_weights:
            value, walks = self._objective_bound_heuristic_solution
            if best is None or value < best[0]:
                best = (value, walks, self._objective_bound_heuristic_weights)
        phase["search_start_objective"] = None if best is None else best[0]
        time_limit = min(self.loss_local_search_time_limit, 0.1 * remaining)
        lower_bound = self.solve_statistics.get("nearest_flow_objective")
        try:
            source, sink = self.G.source, self.G.sink
            start = None if best is None else ([[source, *walk, sink] for walk in best[1]], best[2])
            terms = {e: (self.G.edges[e][self.flow_attr], self.edge_error_scaling.get(e, 1)) for e in self._objective_bound_counted_edges()}
            search = self._new_loss_local_search(terms)
            found = search.run(self.k, time_limit, start, target=0 if lower_bound is None else lower_bound)
            if found is None:
                phase["search_status"] = "no start that satisfies the constraints"
                return best
            _, paths, weights = found
            phase["search_kicks"] = search.kicks
            walks = [path[1:-1] for path in paths]
            value = self._objective_bound_evaluate(walks, weights)
            if value is not None and (best is None or value < best[0]):
                best = (value, walks, list(self._objective_bound_last_evaluated_weights))
        except Exception as e:  # a heuristic only
            logger.warning(f"{__name__}: the local search failed: {e}")
            phase["search_error"] = f"{type(e).__name__}: {e}"
        phase["search_objective"] = None if best is None else best[0]
        phase["search_time"] = time.perf_counter() - start_time
        return best


class ObjectiveBoundPathsMixin(LossLocalSearchMixin, ObjectiveBoundTrustedEdgesMixin):
    """
    The hooks of the objective-bound trusted edges shared by the models on DAGs (`kLeastAbsErrors`, `kLeastSquares`),
    which derive from [`AbstractPathModelDAG`](abstract-path-model.md) and have the attributes `solution_weights_superset`
    and `cover_every_edge`. The models list it before their abstract class.
    """

    def _objective_bound_is_supported(self) -> bool:
        # With given weights (solution_weights_superset), the paths are not interchangeable
        return self.solution_weights_superset is None

    def _objective_bound_trusted_edges_are_used(self) -> bool:
        # The safe paths/sequences use the trusted edges (not with given weights); the given-weights safety (R_agg) uses
        # U (its default None may turn it on, with integer weights)
        return self.given_weights is None and bool(
            self.optimize_with_safe_sequences or self.optimize_with_safe_paths
            or (getattr(self, "optimize_with_given_weights_safety", False) is not False and self.weight_type == int))

    def _given_weights_safety_default(self) -> tuple:
        """
        The rule of `optimize_with_given_weights_safety = None`: on iff the plain greedy U (see
        `_objective_bound_plain_greedy_upper_bound`) is positive (a gap to the lower bound 0). Without the flow-trusted edges, also
        the edges trusted by this U must be at most half of the edges (otherwise the safe sequences of T(U) fix most of it). With
        them, no such rule was better than a longer first solve without R_agg (see `_given_weights_safety_deferral_default()`).
        """
        from flowpaths.utils import givenweightssafety as gws
        upper_bound = self._objective_bound_plain_greedy_upper_bound()
        if upper_bound is None or not upper_bound > 0:
            return False, f"plain greedy U = {upper_bound} (no gap)"
        if self.solve_statistics.get("flow_trusted_edges") is not None:
            return True, f"plain greedy U = {upper_bound} > 0, with the flow-trusted edges"
        m = sum(1 for e in self.G.edges() if e[0] != self.G.source and e[1] != self.G.sink)
        fraction = len(self._objective_bound_trusted_edges_for(upper_bound)) / max(1, m)
        if fraction > gws.MAX_TRUSTED_FRACTION:
            return False, f"|T(U)|/m = {fraction:.3g} > {gws.MAX_TRUSTED_FRACTION} (plain greedy U = {upper_bound})"
        return True, f"plain greedy U = {upper_bound} > 0, |T(U)|/m = {fraction:.3g} <= {gws.MAX_TRUSTED_FRACTION}"

    # With the flow trust, R_agg is deferred to after a first solve of at most this many seconds without it: most
    # instances are then solved, and for the others the incumbent gives a better upper bound U also to the flow trust
    given_weights_safety_deferral_time_flow_trust = 5.0

    def _given_weights_safety_deferral_default(self) -> float:
        if self._flow_trust_is_on():
            return ObjectiveBoundPathsMixin.given_weights_safety_deferral_time_flow_trust
        return super()._given_weights_safety_deferral_default()

    def _objective_bound_cover_every_edge(self) -> bool:
        return self.cover_every_edge

    def _objective_bound_allow_empty_walks(self) -> bool:
        return self.allow_empty_paths

    def _objective_bound_min_weight(self) -> float:
        # The minimum weight of a path covering a subpath constraint (see AbstractPathModelDAG)
        return self._get_subpath_constraints_min_weight(self.weight_type)

    def _objective_bound_covering_walks(self, walks_edge_counts: list) -> list:
        return covering_walks_of_subpath_constraints(self, walks_edge_counts)

    def _objective_bound_constraint_sequences(self) -> list:
        return self.subpath_constraints[:self.num_input_subpath_constraints]

    def _objective_bound_required_sequences(self) -> list:
        # The external safe paths are fixed to paths (of any weight)
        return list(self.external_safe_paths or [])


    # ------------------------------------------------------------------ hooks of LossLocalSearchMixin
    def _set_start_solution(self, walks: list, weights: list) -> bool:
        from flowpaths.utils import warmstart
        return warmstart.set_mip_start_from_smaller_solution(self, walks, weights)

    def _install_solution(self, walks: list, weights: list, errors: dict, status: str):
        from flowpaths.utils import exactflow, warmstart
        edges_of_paths = warmstart._start_paths_edges(self, walks)
        self._solution = None
        self._install_exact_flow_certificate(walks, weights, errors)
        self._is_solved = status is None
        if status is not None:
            self.external_solution_paths = None
            self.solver = exactflow.StoppedSolver(self.solver, status)
            self._model_edge_vars = {(u, v, i): 0 for (u, v) in self.G_model.edges() for i in range(self.k)}
            for i, edges in enumerate(edges_of_paths):
                self._model_edge_vars.update({(u, v, i): 1 for (u, v) in edges})
            self._store_incumbent_solution()

    def _loss_local_search_obstacle(self) -> str:
        if self._init_kwargs.get("trusted_edges_for_safety"):
            return "trusted edges given by the user"  # (a better solution without them would not be one of the model)
        if self.num_input_subpath_constraints > 0 and self.G.number_of_edges() > losslocalsearch.MAX_EDGES_WITH_CONSTRAINTS:
            return "subpath constraints and a large graph"
        return None

    def _new_loss_local_search(self, terms: dict):
        return losslocalsearch.LossLocalSearch(
            self.G, self.G.source, self.G.sink, terms, max_weight=self._objective_bound_weight_ub(), integer=self.weight_type == int,
            squared=self.loss_local_search_squared, constraints=losslocalsearch.constraints_of_model(self),
            min_weight=self._objective_bound_min_weight())

    # ------------------------------------------------------------------ the certificate of the nearest flow
    def _try_nearest_flow_certificate(self) -> bool:
        """
        The option `optimize_with_nearest_flow_certificate`: if the best heuristic solution costs as much as the nearest flow, which
        is a lower bound for every number of paths, it is optimal, and becomes the solution of the model, without an (M)ILP.
        The outcome is in `solve_statistics["nearest_flow_certificate"]`.
        """
        from flowpaths.utils import exactflow
        stats = self.solve_statistics
        stats["nearest_flow_certificate"] = False
        solution, weights = self._objective_bound_heuristic_solution, self._objective_bound_heuristic_weights
        if not getattr(self, "optimize_with_nearest_flow_certificate", False) or solution is None or not weights:
            return False
        if exactflow.certificate_applies(self) or self._objective_bound_cover_every_edge():
            return False
        value, walks = solution
        for options in (self.solver_options, self.optimization_options):
            cutoff = (options or {}).get("objective_cutoff", None)
            if cutoff is not None and value > cutoff:
                return False
        if len(walks) != self.k or len(weights) != self.k or any(len(walk) == 0 for walk in walks):
            return False
        bound = self._nearest_flow_certificate_bound()
        if bound is None or value > bound + Fraction(OBJECTIVE_UPPER_BOUND_RELATIVE_SLACK) * max(1, bound):
            return False
        explained = defaultdict(int)
        for walk, weight in zip(walks, weights):
            for e in walk_edge_counts(self.G, walk):
                explained[e] += weight
        # The trusted edges given by the user, or of the constraints, are in every solution of the model
        given = self.optimization_options.get("trusted_edges_for_safety") or ()
        if any(e in explained for e in self.additional_edges) or any(e not in explained for e in given):
            return False
        errors = {e: self._objective_bound_edge_error(e, self.G.edges[e][self.flow_attr], explained.get(e, 0))
                  for e in self._objective_bound_counted_edges()}
        self._install_exact_flow_certificate([list(walk) for walk in walks], list(weights), errors)
        self._is_solved = True
        stats["nearest_flow_certificate"] = True
        stats["optimizations_applied"].add("optimize_with_nearest_flow_certificate")
        stats[f"milp_solve_time_for_num_paths_{self.k}"] = 0.0
        stats[f"milp_solver_status_for_num_paths_{self.k}"] = "kOptimal"
        stats["edge_number"] = self.G.number_of_edges()
        stats["node_number"] = self.G.number_of_nodes()
        logger.info(f"{__name__}: the heuristic solution costs as much as the nearest flow ({value}): optimal, no (M)ILP")
        return True

    # ------------------------------------------------------------------ deferral of the given-weights safety
    def _incumbent_walks_and_weights(self):
        """The paths (lists of nodes of self.G, without source and sink) and the weights of the incumbent of the solver."""
        edge_vars = self._incumbent_edge_vars_sol
        weights = self.solver.get_values(self.path_weights_vars)
        D = self.G_model
        walks = []
        for i in range(self.k):
            nodes = [D.source]
            while nodes[-1] != D.sink:
                successors = [v for v in D.successors(nodes[-1]) if edge_vars.get((nodes[-1], v, i), 0) > 0.5]
                if len(successors) != 1:
                    return None
                nodes.append(successors[0])
            nodes = self.contraction.expand_path(nodes)
            walks.append(nodes[1:-1])
        return walks, [weights[i] for i in range(self.k)]

    def _solve_given_weights_safety_deferred(self) -> bool:
        """
        The deferral of the given-weights safety (`given_weights_safety_deferral_time` > 0; by default 2 s for
        kLeastSquares, and for kLeastAbsErrors with Gurobi): the model was built without R_agg, and is first solved for
        at most `given_weights_safety_deferral_time` seconds; if that does not finish, it is rebuilt with R_agg (see
        `_solve_briefly_and_rebuild`). The outcome is in `solve_statistics["given_weights_safety_deferral"]`.
        """
        return self._solve_briefly_and_rebuild("given_weights_safety_deferral", float(self.given_weights_safety_deferral_time))

class ObjectiveBoundWalksMixin(LossLocalSearchMixin, ObjectiveBoundTrustedEdgesMixin):
    """
    The hooks of the objective-bound trusted edges shared by the models on graphs with cycles (`kLeastAbsErrorsCycles`,
    `kLeastSquaresCycles`), which derive from [`AbstractWalkModelDiGraph`](abstract-walk-model.md) and have the
    attributes `edge_upper_bounds` and `additional_edges`. See `ObjectiveBoundPathsMixin`.
    """

    # The local search stops after this time (seconds) plus the time until its last improvement
    loss_local_search_patience = 0.3

    def _objective_bound_trusted_edges_are_used(self) -> bool:
        # The safety optimizations of the walk models that use the trusted edges
        return bool(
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

    def _apply_flow_interval_multiplicities(self):
        if getattr(self, "_flow_intervals_bound_multiplicities", False):
            self._bound_multiplicities_with_flow_intervals()

    def _bound_multiplicities_with_flow_intervals(self):
        # With integer weights, a walk of positive weight uses an edge at most as often as the flow of the edge, and the walks of
        # weight 0 can be replaced by copies of the others (see `_weight_0_walks_matter()`)
        bounds = {e: min(bound, int(self.flow_intervals[e][1])) for e, bound in self.edge_upper_bounds.items()
                  if e in self.flow_intervals and self.flow_intervals[e][1] is not None}
        deleted = {e for e, bound in bounds.items() if bound == 0}
        if len(deleted) == 0 or any_source_sink_walk_without(self.G, deleted):
            self.solve_statistics["flow_interval_multiplicities"] = sum(
                bound < self.edge_upper_bounds[e] for e, bound in bounds.items())
            self.edge_upper_bounds.update(bounds)

    def _objective_bound_reachable(self, node) -> set:
        return self.G.nodes_reachable(node)

    def _objective_bound_constraint_sequences(self) -> list:
        return subset_constraint_sequences(self)

    # ------------------------------------------------------------------ hooks of LossLocalSearchMixin
    def _incumbent_walks_and_weights(self):
        """The walks (lists of nodes of self.G, without source and sink) and the weights of the incumbent of the solver."""
        weights = self.solver.get_values(self.path_weights_vars)
        return self.get_incumbent_solution_walks(), [weights[i] for i in range(self.k)]

    def _set_start_solution(self, walks: list, weights: list) -> bool:
        from flowpaths.utils import warmstart
        return warmstart.set_mip_start_from_walks(self, walks, weights)

    def _loss_local_search_obstacle(self) -> str:
        if self._has_user_trusted_edges:
            return "trusted edges given by the user"  # (a better solution without them would not be one of the model)
        if self.optimization_options.get("allow_empty_walks"):
            return "empty walks are allowed"
        return None

    def _new_loss_local_search(self, terms: dict):
        return walklocalsearch.WalkLocalSearch(
            self.G, self.G.source, self.G.sink, terms, self.edge_upper_bounds, max_weight=self._objective_bound_weight_ub(),
            integer=self.weight_type == int, squared=self.loss_local_search_squared, constraints=walklocalsearch.constraints_of_model(self),
            min_weight=self._objective_bound_min_weight(), patience=self.loss_local_search_patience)

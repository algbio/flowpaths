"""
Sparse least-squares upper bound for [k-Least Squares](k-least-squares.md) on DAGs (optimization option
`optimize_with_sparse_upper_bound`).

[Sparse Least-Squares Error](sparse-least-squares.md) (`SparseFlowDecomp`, a Frank-Wolfe / BPCG method) returns a
sparse set of weighted source-to-sink paths of small squared error, without an (M)ILP. This module turns its output into
a **feasible solution of a `kLeastSquares` instance**, whose objective value $U$ is then an upper bound on the optimum:

1. *Pool.* `SparseFlowDecomp` is run on the graph of the model (its stDAG, without the additional edges), with the
   squared error of every edge scaled by its error scaling factor, and with no error on the ignored edges (the edges
   from the global source and to the global sink included, so the additional starts and ends are honoured). Its active
   set is the pool of candidate paths.
2. *Selection of at most k paths* (several variants, the best one is kept). From the pool of SparseFlowDecomp alone:
   its k heaviest paths (`sparse:top_k`); a forward selection (`sparse:forward`: the path reducing the squared error
   most, weights re-fitted after every step); a backward elimination (`sparse:backward`: the lightest path removed,
   weights re-fitted after every step). If the model has other heuristic solutions (the greedy ones of
   `utils/objectivebound.py`), also: their own paths with the re-fit below (`refit:<name>`), and the forward and
   backward selections on the union of all these paths with the pool (`union:forward`, `union:backward`).
3. *Re-fit of the weights* of the selected paths to the least-squares objective, within the weight bounds of the model:
   a bounded least-squares fit by coordinate descent, and for integer weights a rounding followed by an integer local
   search (single-weight steps and exchanges of one unit between two paths).
4. *Feasibility.* If the model has subpath constraints, the paths are repaired to cover them (as the heuristics of
   `utils/objectivebound.py`), and a path covering each constraint gets at least the minimum weight. The solution is
   padded to exactly k paths with copies of weight 0, and evaluated by the model (`_objective_bound_evaluate`: all
   constraints of the model, the bounds of its variables, and its true least-squares objective, computed from the paths
   and weights, never from the value reported by `SparseFlowDecomp`). The value is recomputed a second time with the
   objective function used for the returned solutions of the model, and the bound is dropped if the two differ.

If any step fails (features that the pool cannot honour: given weights, `cover_every_edge` not satisfied by the paths,
constraints that cannot be covered with k paths, no path avoiding the additional edges, all counted flows zero), **no
bound** is returned, never an invalid one.

$U$ is the true sum of the (scaled) squared errors of a feasible solution. For the exact (MIQP) model, $U \\geq OPT$. For
the piecewise-linear outer approximation solved with HiGHS, whose objective under-estimates the squares, the same
solution has piecewise-linear objective at most $U$, so $U$ is also an upper bound on the optimum of the model that is
solved; see `kLeastSquares` for the uses that are valid for each model.
"""

import math
import time
from collections import defaultdict

import numpy as np
import networkx as nx

from .logging import logger

# Names of the selection variants (see the module documentation)
VARIANT_TOP_K = "top_k"
VARIANT_FORWARD = "forward"
VARIANT_BACKWARD = "backward"
SELECTIONS = (VARIANT_TOP_K, VARIANT_FORWARD, VARIANT_BACKWARD)
VARIANTS = ("sparse:top_k", "sparse:forward", "sparse:backward", "refit", "union:forward", "union:backward")

# Budget of SparseFlowDecomp: iterations, and seconds (also at most this fraction of the time limit of the model)
MAX_ITERATIONS = 2000
TIME_LIMIT = 2.0
TIME_LIMIT_FRACTION = 0.02
# The backward elimination is skipped for larger pools (it re-fits the weights once per removed path)
BACKWARD_MAX_POOL = 200
# Coordinate descent: maximum number of sweeps, and relative change of a weight at which it stops
_CD_MAX_SWEEPS = 20
_CD_TOLERANCE = 1e-7
# Relative difference allowed between the two evaluations of the objective of the solution
_RECOMPUTE_TOLERANCE = 1e-9

_FLOW_ATTR = "_sparse_upper_bound_flow"
_scaled_class = None


def _scaled_sparse_flow_decomp_class():
    """
    `SparseFlowDecomp` with the squared error of edge e scaled by c_e >= 0: the same algorithm in the coordinates
    sqrt(c_e) x_e (the incidence vectors of the paths and the flow are scaled), so that its loss is
    sum_e c_e (f_e - phi_e)^2 up to the scaling of the method. Created at the first use (the models import this module).
    """
    global _scaled_class
    if _scaled_class is not None:
        return _scaled_class
    from flowpaths.sparseflowdecomp import SparseFlowDecomp

    class ScaledSparseFlowDecomp(SparseFlowDecomp):
        def __init__(self, G, flow_attr, scale: dict, solver_options: dict):
            super().__init__(G, flow_attr, weight_type=float, optimization_options={}, solver_options=solver_options)
            self._scale = np.array([float(scale[e]) for e in self._edges])
            self._r = self._r * self._scale
            self._r_norm2 = self._r @ self._r
            if self._r_norm2 == 0:
                raise ValueError("All scaled flow values are zero.")

        def _lmo(self, direction):
            # A shortest path for the lengths `direction` of the scaled coordinates, among the paths with at least one
            # edge of positive scale, and its scaled incidence vector. A path of edges of scale 0 only has the incidence
            # vector 0, at which the scale-invariant loss of the method is degenerate (in the plain method every path
            # has a non-zero vector). State 0: no edge of positive scale used yet; state 1: at least one.
            stG = self._stG
            lengths = direction * self._scale
            dist = {(stG.source, 0): 0.0}
            pred = {}
            for u in stG.topological_order:
                for state in (0, 1):
                    if (u, state) not in dist:
                        continue
                    for v in stG.successors(u):
                        idx = self._edge_index.get((u, v))
                        positive = idx is not None and self._scale[idx] > 0
                        key = (v, 1 if positive else state)
                        d = dist[(u, state)] + (lengths[idx] if idx is not None else 0.0)
                        if key not in dist or d < dist[key]:
                            dist[key], pred[key] = d, (u, state)
            if (stG.sink, 1) not in dist:
                raise ValueError("No source-to-sink path has an edge with an error term.")
            path = []
            node = pred[(stG.sink, 1)]
            while node[0] != stG.source:
                path.append(node[0])
                node = pred[node]
            path.reverse()
            vec = np.zeros(len(self._edges))
            for e in zip(path[:-1], path[1:]):
                vec[self._edge_index[e]] = self._scale[self._edge_index[e]]
            return tuple(path), vec

    _scaled_class = ScaledSparseFlowDecomp
    return _scaled_class


# ----------------------------------------------------------------------------------------------------------------------
# Re-fit of the weights
# ----------------------------------------------------------------------------------------------------------------------
class _Fit:
    """
    The least-squares objective restricted to a pool of paths: for weights w of the paths,
    objective(w) = constant - 2 b.w + w.Q.w, where Q is the Gram matrix of the scaled incidence vectors of the paths
    (over the edges with an error term), and b their products with the scaled flow.
    """

    def __init__(self, incidence: np.ndarray, scaled_flow: np.ndarray):
        self.Q = incidence @ incidence.T
        self.b = incidence @ scaled_flow
        self.constant = float(scaled_flow @ scaled_flow)
        self.diagonal = np.diag(self.Q).copy()
        self._ridge = 1e-10 * max(1.0, float(self.diagonal.max(initial=0.0)))

    def value(self, w: np.ndarray) -> float:
        return float(self.constant - 2 * (self.b @ w) + w @ self.Q @ w)

    def continuous(self, support, w: np.ndarray, lb: np.ndarray, ub: np.ndarray, sweeps: int = _CD_MAX_SWEEPS) -> np.ndarray:
        """
        Bounded least squares over the paths in `support` (the other weights are 0; `w` is a start for the weights of the
        support): the least-squares solution over the free weights, in which the weights beyond a bound are fixed to it,
        repeated until none is, and then at most `sweeps` sweeps of coordinate descent (which stop at once at an optimum).
        """
        x = np.zeros(len(w))
        support = [i for i in support if self.diagonal[i] > 0]
        if len(support) == 0:
            return x
        x[support] = np.minimum(ub[support], np.maximum(lb[support], w[support]))
        free = list(support)
        for _ in range(len(support)):
            fixed = [i for i in support if i not in set(free)]
            rhs = self.b[free] - (self.Q[np.ix_(free, fixed)] @ x[fixed] if fixed else 0.0)
            # (a tiny ridge: paths with the same edges with an error term make Q singular)
            matrix = self.Q[np.ix_(free, free)] + self._ridge * np.eye(len(free))
            try:
                solution = np.linalg.solve(matrix, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(solution)):
                break
            below, above = solution < lb[free], solution > ub[free]
            x[free] = np.minimum(ub[free], np.maximum(lb[free], solution))
            if not below.any() and not above.any():
                break
            free = [i for i, out in zip(free, below | above) if not out]
            if len(free) == 0:
                break
        gradient = self.Q @ x - self.b
        for _ in range(sweeps):
            largest = 0.0
            for i in support:
                new = min(ub[i], max(lb[i], x[i] - gradient[i] / self.diagonal[i]))
                step = new - x[i]
                if step != 0.0:
                    gradient += step * self.Q[i]
                    x[i] = new
                    largest = max(largest, abs(step) / max(1.0, abs(new)))
            if largest <= _CD_TOLERANCE:
                break
        return x

    def integer(self, support, w: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
        """
        Integer weights for the paths in `support`, from the continuous weights `w`: rounding, then a local search with
        single-weight steps (the best integer value of one weight, the others fixed) and exchanges of one unit between
        two weights, while the objective decreases. `lb` and `ub` are integers.
        """
        support = [i for i in support if self.diagonal[i] > 0]
        w = np.minimum(ub, np.maximum(lb, np.round(w)))
        if len(support) == 0:
            return w
        S = np.array(support)
        Q = self.Q[np.ix_(S, S)]
        diagonal = self.diagonal[S]
        x, lo, hi = w[S].copy(), lb[S], ub[S]
        gradient = Q @ x - self.b[S]
        for _ in range(50 * len(S) + 100):
            # the best integer value of every single weight
            target = np.minimum(hi, np.maximum(lo, np.round(x - gradient / diagonal)))
            step = target - x
            gain = -(2 * gradient * step + diagonal * step * step)
            i = int(np.argmax(gain))
            if gain[i] > 1e-9 * max(1.0, self.constant):
                gradient += step[i] * Q[i]
                x[i] = target[i]
                continue
            # one unit from path j to path i: change 2 (g_i - g_j) + Q_ii + Q_jj - 2 Q_ij
            change = 2 * (gradient[:, None] - gradient[None, :]) + diagonal[:, None] + diagonal[None, :] - 2 * Q
            change[x + 1 > hi, :] = np.inf
            change[:, x - 1 < lo] = np.inf
            np.fill_diagonal(change, np.inf)
            i, j = np.unravel_index(int(np.argmin(change)), change.shape)
            if change[i, j] < -1e-9 * max(1.0, self.constant):
                gradient += Q[i] - Q[j]
                x[i] += 1
                x[j] -= 1
                continue
            break
        w[S] = x
        return w


def _select(fit: _Fit, pool_weights: np.ndarray, k: int, lb: np.ndarray, ub: np.ndarray, variant: str):
    """The paths (indices of the pool, at most k) selected by `variant`, with their continuous re-fitted weights."""
    m = len(pool_weights)
    zeros = np.zeros(m)
    if variant == VARIANT_TOP_K:
        support = sorted(range(m), key=lambda i: -pool_weights[i])[:k]
        return support, fit.continuous(support, pool_weights, lb, ub)
    if variant == VARIANT_FORWARD:
        support, w = [], zeros
        for _ in range(min(k, m)):
            gradient = fit.Q @ w - fit.b
            with np.errstate(divide="ignore", invalid="ignore"):
                gain = np.where(fit.diagonal > 0, np.minimum(gradient, 0) ** 2 / fit.diagonal, 0.0)
            gain[support] = 0.0
            best = int(np.argmax(gain))
            if not gain[best] > 0:
                break
            support.append(best)
            w = fit.continuous(support, w, lb, ub, sweeps=2)
        return support, fit.continuous(support, w, lb, ub)
    if variant == VARIANT_BACKWARD:
        if m > BACKWARD_MAX_POOL:
            return None, None
        support = list(range(m))
        w = fit.continuous(support, pool_weights, lb, ub)
        while len(support) > k:
            support.remove(min(support, key=lambda i: w[i]))
            w = fit.continuous(support, w, lb, ub, sweeps=2)
        return support, fit.continuous(support, w, lb, ub)
    raise ValueError(f"Unknown variant {variant}")


# ----------------------------------------------------------------------------------------------------------------------
# The bound
# ----------------------------------------------------------------------------------------------------------------------
def _pool_graph(model):
    """
    The graph on which SparseFlowDecomp runs: the nodes and edges of `model.G` (its stDAG, with the global source and
    sink) without the additional edges, restricted to the edges on a path from the global source to the global sink, with
    the flow values of the edges with an error term (0 on the others), and the scale sqrt(c_e) of these edges (0 on the
    others). Returns `(H, scale, counted)`, or `None` if no source-to-sink path avoids the additional edges.
    """
    G = model.G
    additional = set(model.additional_edges or [])
    counted = [e for e in model._objective_bound_counted_edges()]
    counted_set = set(counted)
    H = nx.DiGraph()
    H.add_edges_from(e for e in G.edges() if e not in additional)
    if G.source not in H or G.sink not in H:
        return None
    keep = (nx.descendants(H, G.source) | {G.source}) & (nx.ancestors(H, G.sink) | {G.sink})
    if G.source not in keep or G.sink not in keep:
        return None
    H = H.subgraph(keep).copy()
    scale = {}
    for u, v in H.edges():
        if (u, v) in counted_set:
            H[u][v][_FLOW_ATTR] = float(G[u][v][model.flow_attr])
            scale[(u, v)] = math.sqrt(model.edge_error_scaling.get((u, v), 1))
        else:
            H[u][v][_FLOW_ATTR] = 0.0
            scale[(u, v)] = 0.0
    return H, scale, counted


def sparse_flow_decomp_pool(model, max_iterations: int = MAX_ITERATIONS, time_limit: float = None):
    """
    Runs SparseFlowDecomp (see the module documentation) for `model` (a `kLeastSquares`), and returns
    `(walks, weights, statistics)`: the paths of its active set, as lists of nodes of `model.G` without its global source
    and sink, in non-increasing order of their (continuous) weights. Returns `None` if it cannot be run.
    """
    prepared = _pool_graph(model)
    if prepared is None:
        return None
    H, scale, _ = prepared
    if time_limit is None:
        model_time_limit = float((model.solver_options or {}).get("time_limit", float("inf")))
        time_limit = min(TIME_LIMIT, TIME_LIMIT_FRACTION * model_time_limit)
    try:
        solver = _scaled_sparse_flow_decomp_class()(
            H, _FLOW_ATTR, scale, solver_options={"max_iterations": max_iterations, "time_limit": time_limit})
        solver.solve()
        solution = solver.get_solution()
    except ValueError as e:  # e.g. all flow values are zero
        logger.debug(f"{__name__}: SparseFlowDecomp could not be run: {e}")
        return None
    G = model.G
    pairs = []
    for path, weight in zip(solution["paths"], solution["weights"]):
        if len(path) < 3 or path[0] != G.source or path[-1] != G.sink:
            return None
        pairs.append((list(path[1:-1]), float(weight)))
    pairs.sort(key=lambda pair: -pair[1])
    statistics = dict(solver.solve_statistics)
    statistics["pool_size"] = len(pairs)
    return [walk for walk, _ in pairs], [weight for _, weight in pairs], statistics


def _fit_of(model, walks: list, counted: list) -> _Fit:
    index = {e: i for i, e in enumerate(counted)}
    root = np.array([math.sqrt(model.edge_error_scaling.get(e, 1)) for e in counted])
    flow = np.array([float(model.G.edges[e][model.flow_attr]) for e in counted])
    incidence = np.zeros((len(walks), len(counted)))
    for i, walk in enumerate(walks):
        for e in zip(walk[:-1], walk[1:]):
            j = index.get(e)
            if j is not None:
                incidence[i, j] = root[j]
    return _Fit(incidence, root * flow)


def _weight_bounds(model, walks: list, weights: np.ndarray):
    """Lower and upper bounds of the weights of the walks: the weight bound of the model, and the minimum weight of a
    walk covering a subpath constraint for one covering walk (the heaviest) of every constraint."""
    from . import objectivebound
    integer = model.weight_type == int
    upper = model._objective_bound_weight_ub()
    upper = math.floor(upper + 1e-9) if integer else float(upper)
    lb, ub = np.zeros(len(walks)), np.full(len(walks), float(upper))
    if len(model._objective_bound_constraint_sequences()) > 0:
        minimum = model._objective_bound_min_weight()
        minimum = math.ceil(minimum - 1e-9) if integer else float(minimum)
        counts = [objectivebound.walk_edge_counts(model.G, walk) for walk in walks]
        for covering in model._objective_bound_covering_walks(counts):
            if len(covering) == 0 or minimum > upper:
                return None
            if not any(lb[i] >= minimum for i in covering):
                lb[max(covering, key=lambda i: weights[i])] = minimum
    return lb, ub


def _finish(model, walks: list, weights: list, counted: list):
    """
    Makes a feasible solution of `model` from the selected walks (at most k, with their continuous weights): repairs the
    coverage of the constraints, re-fits the weights within their bounds (integers for integer weights), pads to k walks,
    and evaluates the solution with the model. Returns `(value, walks, weights)` or `None`.
    """
    k = model.k
    order = sorted(range(len(walks)), key=lambda i: -weights[i])
    walks, weights = [walks[i] for i in order], [weights[i] for i in order]
    if len(model._objective_bound_constraint_sequences()) + len(model._objective_bound_required_sequences()) > 0:
        additional = set(model.additional_edges or [])
        flows = {e: model.G.edges[e][model.flow_attr] for e in counted}
        largest = max(flows.values(), default=0)
        capacity = {e: 0 if e in additional else flows.get(e, largest)
                    for e in model.G.edges() if e[0] != model.G.source and e[1] != model.G.sink}
        repaired = model._objective_bound_repair_coverage(walks, weights, capacity)
        if repaired is None:
            return None
        walks, weights = [list(walk) for walk in repaired[0]], [float(w) for w in repaired[1]]
    if len(walks) == 0 or len(walks) > k:
        return None
    fit = _fit_of(model, walks, counted)
    start = np.array(weights, dtype=float)
    bounds = _weight_bounds(model, walks, start)
    if bounds is None:
        return None
    lb, ub = bounds
    support = list(range(len(walks)))
    w = fit.continuous(support, np.minimum(ub, np.maximum(lb, start)), lb, ub)
    if model.weight_type == int:
        w = fit.integer(support, w, lb, ub)
    order = sorted(support, key=lambda i: -w[i])
    walks = [walks[i] for i in order]
    weights = [int(round(w[i])) if model.weight_type == int else float(w[i]) for i in order]
    # Padding with copies of weight 0 (they use no new edge)
    walks = walks + [walks[0]] * (k - len(walks))
    weights = weights + [0] * (k - len(weights))
    value = model._objective_bound_evaluate(walks, weights)
    if value is None:
        return None
    weights = list(model._objective_bound_last_evaluated_weights)
    # Second evaluation, with the objective function of the solutions of the model
    recomputed = model._get_least_squares_objective(walks, weights)
    if not math.isfinite(value) or abs(recomputed - value) > _RECOMPUTE_TOLERANCE * max(1.0, abs(value)):
        logger.warning(f"{__name__}: the two evaluations of the sparse solution differ ({value} and {recomputed}); no bound")
        return None
    return float(value), walks, weights


def refit_solution(model, walks: list, weights: list):
    """
    Re-fits by least squares the weights of the paths `walks` of a feasible solution of `model` (lists of nodes of
    `model.G` without its global source and sink; `weights` is the starting point), as for the sparse solution: within
    the weight bounds, integers for integer weights, the coverage of the constraints kept. Returns
    `(value, walks, weights)`, evaluated with the model, or `None` (given weights, or not feasible).
    """
    if getattr(model, "solution_weights_superset", None) is not None:
        return None
    counted = model._objective_bound_counted_edges()
    if len(counted) == 0 or len(walks) == 0:
        return None
    return _finish(model, [list(walk) for walk in walks], [float(w) for w in weights], counted)


def sparse_least_squares_upper_bound(model, variants=VARIANTS, other_solutions: dict = None,
                                     max_iterations: int = MAX_ITERATIONS, time_limit: float = None):
    """
    Returns a feasible solution of `model` (a `kLeastSquares` on a DAG) built from the output of SparseFlowDecomp (see
    the module documentation), as a dictionary with keys

    - `"value"`: its objective value U in the model (the true least-squares objective, plus the penalties of the used
      additional edges, of which there are none), an upper bound on the optimum;
    - `"walks"`: its k paths, as lists of nodes of `model.G` without its global source and sink (copies of the first
      path, of weight 0, if fewer than k paths have a positive weight);
    - `"weights"`: their weights (of the weight type of the model);
    - `"variant"`: the variant that gave it, and `"candidates"`: the value of every variant (`None` if not feasible);
    - `"time"`, `"pool_time"`, `"pool_size"`, `"pool_status"`, `"pool_iterations"`: statistics.

    `other_solutions` maps names to lists of paths of other heuristic solutions (as `"walks"`): they are re-fitted
    (variant `refit:<name>`) and join the pool of the variants `union:*`.

    Returns `None` if no feasible solution is obtained (see the module documentation); the reason is logged.
    """
    start_time = time.perf_counter()
    if getattr(model, "solution_weights_superset", None) is not None:
        logger.debug(f"{__name__}: no sparse upper bound with given weights")
        return None
    counted = model._objective_bound_counted_edges()
    if len(counted) == 0:
        return None
    pool = sparse_flow_decomp_pool(model, max_iterations=max_iterations, time_limit=time_limit)
    if pool is None or len(pool[0]) == 0:
        logger.debug(f"{__name__}: no pool of paths from SparseFlowDecomp")
        return None
    pool_walks, pool_weights, pool_statistics = pool
    pool_time = time.perf_counter() - start_time
    num_sparse = len(pool_walks)

    # The paths of the other heuristic solutions join the pool (after those of SparseFlowDecomp, with weight 0)
    position = {tuple(walk): i for i, walk in enumerate(pool_walks)}
    other_supports = {}
    for name, walks in (other_solutions or {}).items():
        support = []
        for walk in walks:
            key = tuple(walk)
            if len(key) == 0:
                continue
            if key not in position:
                position[key] = len(pool_walks)
                pool_walks.append(list(walk))
                pool_weights.append(0.0)
            if position[key] not in support:
                support.append(position[key])
        if 0 < len(support) <= model.k:
            other_supports[name] = support

    fit = _fit_of(model, pool_walks, counted)
    upper = float(model._objective_bound_weight_ub())
    pool_weights = np.minimum(np.array(pool_weights), upper)
    lb, ub = np.zeros(len(pool_walks)), np.full(len(pool_walks), upper)
    sparse_only = _Fit.__new__(_Fit)
    sparse_only.Q, sparse_only.b = fit.Q[:num_sparse, :num_sparse], fit.b[:num_sparse]
    sparse_only.constant, sparse_only.diagonal, sparse_only._ridge = fit.constant, fit.diagonal[:num_sparse], fit._ridge

    selections = []
    for variant in variants:
        if variant == "refit":
            for name, support in other_supports.items():
                selections.append((f"refit:{name}", support, fit.continuous(support, pool_weights, lb, ub)))
            continue
        scope, selection = variant.split(":")
        if scope == "union" and len(pool_walks) == num_sparse:
            continue
        if scope == "sparse":
            support, w = _select(sparse_only, pool_weights[:num_sparse], model.k, lb[:num_sparse], ub[:num_sparse], selection)
        else:
            support, w = _select(fit, pool_weights, model.k, lb, ub, selection)
        if support is not None and len(support) > 0:
            selections.append((variant, support, w))

    best, candidates, seen = None, {}, {}
    for variant, support, w in selections:
        key = frozenset(support)
        if key not in seen:
            try:
                seen[key] = _finish(model, [pool_walks[i] for i in support], [float(w[i]) for i in support], counted)
            except Exception as e:  # a heuristic only: no bound rather than a failure of the model
                logger.warning(f"{__name__}: the sparse upper bound ({variant}) failed: {type(e).__name__}: {e}")
                seen[key] = None
        result = seen[key]
        candidates[variant] = None if result is None else result[0]
        if result is not None and (best is None or result[0] < best[0][0]):
            best = (result, variant)
    if best is None:
        logger.debug(f"{__name__}: no feasible sparse solution (candidates: {candidates})")
        return None
    (value, walks, weights), variant = best
    return dict(
        value=value, walks=walks, weights=weights, variant=variant, candidates=candidates,
        time=time.perf_counter() - start_time, pool_time=pool_time, pool_size=num_sparse,
        pool_status=pool_statistics.get("status"), pool_iterations=pool_statistics.get("iterations"),
    )

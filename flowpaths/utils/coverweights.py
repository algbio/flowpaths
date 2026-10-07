"""
**Cover then weights** (`optimize_with_cover_weights`; notes/29 of the flowpaths paper): one minimum path cover, then
the best weights for these fixed paths, as a certificate (MinFlowDecomp) or as an incumbent (the error models).

The cover is one minimum flow (`flowpaths/utils/constrainedcovers.py`, no solver): a minimum set of source-sink paths
of the stDAG that contains every *required* edge, and every *constraint* as a contiguous subpath; the other edges are
*optional* (allowed). The weights of these fixed paths are then fitted by a small model (t weight variables, no path
variables):

- **MinFlowDecomp** (integer weights): required = the edges with positive flow, allowed = the same edges, constraints
  = the subpath constraints (contiguous, full coverage). The size t of the cover is the *constrained width*, a lower
  bound on the number of paths, so integer weights w >= 1 with f(e) = sum of the weights of the paths through e
  (a tiny ILP) give an optimal decomposition: **a certificate**, and the loop over k is not run. If no such weights
  exist, nothing is concluded (another cover may admit weights).
- **kMinPathError**: required = the trusted edges (the edges with positive flow), constraints = the subpath
  constraints and the contiguous blocks of the safe lists fixed to the layers (`paths_to_fix`); fit = the LP (MILP for
  integer weights) min sum of the path slacks. The result is a **MIP start**.
- **kLeastAbsErrors / kLeastSquares**: an objective-bound heuristic (`flowpaths/utils/objectivebound.py`), run after the
  greedy ones with their best value U: required = T(U) and the trusted edges given as input (or, with
  `cover_weights_required = "positive"`, every edge with positive flow and an error term), constraints = the subpath
  constraints, the external safe paths and the contiguous blocks of the safe sequences of T(U) (dominator sequences);
  fit = the least-absolute-errors re-fit (kLAE), or the least-squares fit (exact MIQP with Gurobi, the piecewise-linear
  model with HiGHS, as the model itself). Its objective value is a candidate for the **upper bound U** of the trusted
  edges (a better U enlarges T(U)), and the best heuristic solution is passed as a **MIP start**.

The optional edges of the error models are the edges with positive flow (and the edges without an error term); if no
cover exists with them, all edges except the additional edges. Gapped lists are split into their contiguous blocks
(the minimum cover with gapped constraints is NP-hard): the solution can then miss a gapped list, and the start is
rejected (the solver ignores an infeasible start). With fewer than k paths (t < k), copies of weight 0 are added.

Statistics: `solve_statistics["cover_weights_*"]` (status, cover size, fit status and objective, times).
"""

import math
import time
from collections import defaultdict

import flowpaths.utils.solverwrapper as sw
from flowpaths.utils import constrainedcovers
from flowpaths.utils.logging import logger

# Defaults of the optimization options
optimize_with_cover_weights = False
# The MIP start of the best heuristic solution of the objective-bound heuristics (kLAE, kLS); implied by
# optimize_with_cover_weights
optimize_with_heuristic_mip_start = False
# kLAE: without an objective-bound heuristic solution (e.g. the depth gate of the objective-bound trust), the MIP start
# of the anchored-paths heuristic (anchored_paths_heuristic; research/long-narrow, notes/36)
optimize_with_anchored_heuristic_start = False
# kLAE / kLS: the required edges of the cover: "trusted" (T(U) and the trusted edges given as input; the cover can have
# far fewer than k paths) or "positive" (every edge with positive flow and an error term, as kMinPathError)
cover_weights_required = "trusted"
# Time limit of the fit (each small (M)ILP / MIQP), capped by the remaining time
cover_weights_time_limit = 10.0

HEURISTIC_MIN_COVER = "min_cover+fit"
OPTIMAL_STATUSES = ("kOptimal", 2)


def is_enabled(model) -> bool:
    if not isinstance(getattr(model, "optimization_options", None), dict):
        return False
    return bool(model.optimization_options.get("optimize_with_cover_weights", optimize_with_cover_weights))


def heuristic_mip_start_enabled(model) -> bool:
    if not isinstance(getattr(model, "optimization_options", None), dict):
        return False
    return is_enabled(model) or bool(model.optimization_options.get("optimize_with_heuristic_mip_start",
                                                                    optimize_with_heuristic_mip_start))


def _time_limit(model, solver_options: dict, start_time: float = None) -> float:
    limit = float(model.optimization_options.get("cover_weights_time_limit", cover_weights_time_limit))
    total = float(solver_options.get("time_limit", sw.SolverWrapper.time_limit))
    if start_time is not None and total != float("inf"):
        total -= time.perf_counter() - start_time
    return max(1e-3, min(limit, total))


def _new_solver(solver_options: dict, time_limit: float):
    options = {key: value for key, value in (solver_options or {}).items() if key != "build_time_limit"}
    return sw.SolverWrapper(**{**options, "time_limit": time_limit, "log_to_console": "false"})


def _is_optimal(solver) -> bool:
    return solver.get_model_status() in OPTIMAL_STATUSES


# ================================================================================================== the cover
def path_edges_to_nodes(D, path_edges: list) -> list:
    """A source-sink path of D (list of edges) as the list of its nodes without D.source and D.sink."""
    nodes = [u for (u, _) in path_edges[1:]]
    return [v for v in nodes if v != D.source and v != D.sink]


def min_cover(D, required_edges, constraints=(), allowed_edges=None):
    """
    One minimum cover (see the module documentation): `(paths, blocks)`, where `paths` are lists of edges of D from
    D.source to D.sink and `blocks` the contiguous constraints used, or `(None, blocks)` if there is no cover. The
    constraints (lists of edges) are split into their contiguous blocks of allowed edges; the required edges are allowed.
    """
    allowed = None
    if allowed_edges is not None:
        allowed = set(map(tuple, allowed_edges)) | set(map(tuple, required_edges))
    blocks, seen = [], set()
    for R in constraints:
        for block in constrainedcovers.contiguous_blocks(R, allowed):
            key = tuple(block)
            if key not in seen:
                seen.add(key)
                blocks.append(list(block))
    try:
        size, paths = constrainedcovers.edge_min_cover(
            D, required_edges=list(required_edges), constraints=blocks,
            allowed_edges=None if allowed is None else sorted(allowed, key=str))
    except ValueError as e:  # a constraint not on a path of the graph
        logger.debug(f"{__name__}: no cover: {e}")
        return None, blocks
    if size is None:
        return None, blocks
    return paths, blocks


def _through(paths_edges: list, edges) -> dict:
    """For every edge in `edges`, the indices of the paths (lists of edges) containing it."""
    edges = set(edges)
    through = defaultdict(list)
    for i, path in enumerate(paths_edges):
        for e in path:
            if e in edges:
                through[e].append(i)
    return through


# ================================================================================================== the fits
def fit_exact_weights(paths_edges: list, flows: dict, max_weight: int, solver_options: dict, time_limit: float):
    """
    Integer weights w_i in [1, max_weight] of the fixed paths with sum_{i: e in P_i} w_i = f(e) for every edge e in
    `flows` (a tiny ILP). Returns the list of weights, `"infeasible"`, or `None` (not decided within the time limit).
    The weights are checked exactly (integers) before they are returned.
    """
    n = len(paths_edges)
    if n == 0:
        return "infeasible"
    through = _through(paths_edges, flows)
    if any(len(through.get(e, [])) == 0 and f != 0 for e, f in flows.items()):
        return "infeasible"
    if any(f != int(f) for f in flows.values()) or max_weight < 1:
        return "infeasible"
    solver = _new_solver(solver_options, time_limit)
    w = solver.add_variables(list(range(n)), name_prefix="cw_w", lb=1, ub=int(max_weight), var_type="integer")
    for j, (e, f) in enumerate(flows.items()):
        indices = through.get(e, [])
        if len(indices) == 0:
            continue
        solver.add_constraint(solver.quicksum(w[i] for i in indices) == int(f), name=f"cw_flow_{j}")
    solver.set_objective(solver.quicksum(w[i] for i in range(n)), sense="minimize")
    solver.optimize()
    status = solver.get_model_status()
    if status == sw.SolverWrapper.infeasible_status:
        return "infeasible"
    if status not in OPTIMAL_STATUSES:
        return None
    values = solver.get_values(w)
    weights = [int(round(values[i])) for i in range(n)]
    if any(x < 1 for x in weights):
        return None
    explained = defaultdict(int)
    for i, path in enumerate(paths_edges):
        for e in path:
            explained[e] += weights[i]
    if any(explained.get(e, 0) != int(f) for e, f in flows.items()):
        # (a tolerance artefact of the solver: not certified)
        return None
    return weights


def _encode_min_weight_coverage(solver, w, n: int, covering: list, min_weight: float, prefix: str):
    """Every constraint j is covered by some path in covering[j] of weight >= min_weight (binaries, as the re-fit of
    `objectivebound.refit_weights_least_absolute_errors`)."""
    if len(covering) == 0 or not min_weight > 0:
        return
    positive = solver.add_variables(list(range(n)), name_prefix=f"{prefix}_pos", lb=0, ub=1, var_type="binary")
    for i in range(n):
        solver.add_constraint(w[i] - min_weight * positive[i] >= 0, name=f"{prefix}_pos_{i}")
    for j, paths in enumerate(covering):
        solver.add_constraint(solver.quicksum(positive[i] for i in paths) >= 1, name=f"{prefix}_cov_{j}")


def fit_min_path_error(paths_edges: list, flows: dict, scaling: dict, weight_type: type, weight_ub: float,
                       slack_ub: float, covering: list, min_weight: float, solver_options: dict, time_limit: float):
    """
    The kMinPathError fit of the fixed paths: weights w_i in [0, weight_ub] and slacks rho_i in [0, slack_ub] (integer
    if `weight_type` is int) minimizing sum_i rho_i, such that c_e |f(e) - sum_{i: e in P_i} w_i| <= sum_{i: e in P_i}
    rho_i for every edge e in `flows`, and every constraint j is covered by a path in covering[j] of weight >=
    `min_weight`. Returns `(weights, slacks, objective)` or `None`.
    """
    n = len(paths_edges)
    if n == 0 or any(len(c) == 0 for c in covering):
        return None
    through = _through(paths_edges, flows)
    for e, f in flows.items():
        if len(through.get(e, [])) == 0 and scaling.get(e, 1) * f > 0:
            return None
    var_type = "integer" if weight_type == int else "continuous"
    solver = _new_solver(solver_options, time_limit)
    w = solver.add_variables(list(range(n)), name_prefix="cw_w", lb=0, ub=weight_ub, var_type=var_type)
    rho = solver.add_variables(list(range(n)), name_prefix="cw_rho", lb=0, ub=slack_ub, var_type=var_type)
    for j, (e, f) in enumerate(flows.items()):
        c = scaling.get(e, 1)
        indices = through.get(e, [])
        if len(indices) == 0 or c == 0:
            continue
        explained = solver.quicksum(w[i] for i in indices)
        slack = solver.quicksum(rho[i] for i in indices)
        solver.add_constraint(c * (f - explained) <= slack, name=f"cw_a_{j}")
        solver.add_constraint(c * (explained - f) <= slack, name=f"cw_b_{j}")
    _encode_min_weight_coverage(solver, w, n, covering, min_weight, "cw")
    solver.set_objective(solver.quicksum(rho[i] for i in range(n)), sense="minimize")
    solver.optimize()
    status = solver.get_model_status()
    if status not in OPTIMAL_STATUSES and not (status == "kTimeLimit" and solver.has_feasible_solution()):
        return None
    wv, rv = solver.get_values(w), solver.get_values(rho)
    if weight_type == int:
        weights = [int(min(weight_ub, max(0, round(wv[i])))) for i in range(n)]
        slacks = [int(min(slack_ub, max(0, round(rv[i])))) for i in range(n)]
    else:
        weights = [float(min(weight_ub, max(0.0, wv[i]))) for i in range(n)]
        slacks = [float(min(slack_ub, max(0.0, rv[i]))) for i in range(n)]
    return weights, slacks, float(solver.get_objective_value())


def fit_least_squares(paths_edges: list, flows: dict, scaling: dict, weight_type: type, weight_ub: float,
                      covering: list, min_weight: float, exact: bool, breakpoints, solver_options: dict,
                      time_limit: float):
    """
    The least-squares fit of the fixed paths: weights w_i in [0, weight_ub] (integer if `weight_type` is int)
    minimizing sum_e c_e (f(e) - sum_{i: e in P_i} w_i)^2 over the edges e in `flows`, with the constraints covered as in
    `fit_min_path_error`. With `exact` (Gurobi), the quadratic objective (MIQP); otherwise the piecewise-linear outer
    approximation with the tangents at `breakpoints(e, lo, hi)` (as kLeastSquares with HiGHS). Returns the weights or
    `None`; the caller evaluates their exact objective.
    """
    n = len(paths_edges)
    if n == 0 or any(len(c) == 0 for c in covering):
        return None
    through = _through(paths_edges, flows)
    var_type = "integer" if weight_type == int else "continuous"
    solver = _new_solver(solver_options, time_limit)
    w = solver.add_variables(list(range(n)), name_prefix="cw_w", lb=0, ub=weight_ub, var_type=var_type)
    terms = []
    covered = [e for e in flows if len(through.get(e, [])) > 0 and scaling.get(e, 1) > 0]
    if len(covered) > 0:
        ranges = {e: (flows[e] - len(through[e]) * weight_ub, flows[e]) for e in covered}
        r = solver.add_variables(covered, name_prefix="cw_r", lb={e: ranges[e][0] for e in covered},
                                 ub={e: ranges[e][1] for e in covered}, var_type="continuous")
        for j, e in enumerate(covered):
            solver.add_constraint(r[e] + solver.quicksum(w[i] for i in through[e]) == flows[e], name=f"cw_res_{j}")
        if exact:
            terms = [scaling.get(e, 1) * r[e] * r[e] for e in covered]
        else:
            t = solver.add_variables(covered, name_prefix="cw_t", lb=0,
                                     ub={e: max(ranges[e][0] ** 2, ranges[e][1] ** 2) for e in covered},
                                     var_type="continuous")
            for j, e in enumerate(covered):
                solver.add_square_outer_approximation_constraints(
                    x=r[e], t=t[e], breakpoints=breakpoints(e, ranges[e][0], ranges[e][1]), name_prefix=f"cw_pwl_{j}")
            terms = [scaling.get(e, 1) * t[e] for e in covered]
    _encode_min_weight_coverage(solver, w, n, covering, min_weight, "cw")
    if len(terms) == 0:
        terms = [0 * w[0]]
    solver.set_objective(solver.quicksum(terms), sense="minimize")
    solver.optimize()
    status = solver.get_model_status()
    if status not in OPTIMAL_STATUSES and not (status == "kTimeLimit" and solver.has_feasible_solution()):
        return None
    wv = solver.get_values(w)
    if weight_type == int:
        return [int(min(weight_ub, max(0, round(wv[i])))) for i in range(n)]
    return [float(min(weight_ub, max(0.0, wv[i]))) for i in range(n)]


# ================================================================================================== MinFlowDecomp
def mfd_certificate(mfd):
    """
    MinFlowDecomp: the decomposition of one minimum cover of the edges with positive flow containing the subpath
    constraints (contiguous, full coverage), with integer weights fitted exactly (see the module documentation), or
    `None`. Its number of paths is the constrained width, a lower bound, so it is optimal. Statistics in
    `mfd._bounds_statistics["cover_weights_*"]`.
    """
    stats = mfd._bounds_statistics
    start_time = time.perf_counter()

    def done(status, result=None):
        stats["cover_weights_status"] = status
        stats["cover_weights_time"] = time.perf_counter() - start_time
        return result

    if mfd.weight_type != int:
        return done("skipped: requires integer weights")
    if len(mfd.edges_to_ignore) > 0:
        return done("skipped: ignored edges")
    stG = mfd._st_graph()
    if len(mfd.subpath_constraints) > 0:
        items = mfd._constrained_width_items(stG)
        if items is None:
            return done("skipped: gapped subpath constraints or partial coverage")
        required, constraints = items
    else:
        zero = stG.get_zero_flow_edges(mfd.flow_attr)
        required = [(u, v) for (u, v) in stG.edges() if u != stG.source and v != stG.sink and (u, v) not in zero]
        constraints = []
    flows = {e: stG.edges[e][mfd.flow_attr] for e in required}
    if any(f != int(f) for f in flows.values()):
        return done("skipped: non-integer flow values")
    lowerbound = mfd.get_lowerbound_k()
    allowed = set(required) | set(stG.source_sink_edges)
    paths, _ = min_cover(stG, required, constraints, allowed)
    stats["cover_weights_cover_time"] = time.perf_counter() - start_time
    if paths is None:
        return done("no cover")
    stats["cover_weights_cover_size"] = len(paths)
    if len(paths) < lowerbound:
        # (impossible if the lower bound is valid; kept as a guard)
        stats["cover_weights_lowerbound"] = lowerbound
        return done("cover below the lower bound")
    # (t = the constrained width is itself a lower bound, also when it is above `lowerbound`)
    max_weight = max([int(f) for f in flows.values()] + [1])
    fit_start = time.perf_counter()
    weights = fit_exact_weights(paths, flows, max_weight, mfd.solver_options,
                                _time_limit(mfd, mfd.solver_options, mfd.solve_time_start))
    stats["cover_weights_fit_time"] = time.perf_counter() - fit_start
    if weights == "infeasible":
        return done("fit infeasible")
    if weights is None:
        return done("fit not decided")
    node_paths = [path_edges_to_nodes(stG, p) for p in paths]
    from flowpaths.minflowdecomp import _GivenDecomposition
    decomposition = _GivenDecomposition(mfd, {"paths": node_paths, "weights": weights}, weights)
    if not decomposition.is_solved():
        return done("fit not valid")
    return done("certified", decomposition)


# ================================================================================================== error models
def _allowed_edges(model, required) -> set:
    """The optional edges of the cover of an error model: the edges with positive flow, or without an error term."""
    G = model.G
    ignored, additional = set(model.edges_to_ignore), set(model.additional_edges)
    allowed = set()
    for e in G.edges():
        if e in additional:
            continue
        if e in ignored or G.edges[e].get(model.flow_attr, 0) > 0:
            allowed.add(e)
    return allowed | set(required)


def _cover_with_fallback(model, required, constraints):
    paths, blocks = min_cover(model.G, required, constraints, _allowed_edges(model, required))
    if paths is None:
        additional = set(model.additional_edges)
        paths, blocks = min_cover(model.G, required, constraints,
                                  [e for e in model.G.edges() if e not in additional])
    return paths


def _counted_flows(model) -> dict:
    ignored, additional = set(model.edges_to_ignore), set(model.additional_edges)
    return {e: model.G.edges[e][model.flow_attr] for e in model.G.edges() if e not in ignored and e not in additional}


def _pad(paths: list, k: int):
    """The node paths padded with copies of the first one up to k (their weight is 0)."""
    return list(paths) + [paths[0]] * (k - len(paths))


def objective_bound_heuristic(model, upper_bound):
    """
    The objective-bound heuristic of kLeastAbsErrors / kLeastSquares (called by
    `ObjectiveBoundTrustedEdgesMixin._objective_bound_heuristic_upper_bounds` after the greedy heuristics, whose best value
    is `upper_bound`, or `None`): the cover of T(U) (see the module documentation) with fitted weights. Returns
    `(walks, weights)` (k walks, padded with copies of weight 0) or `None`; the caller evaluates the solution.
    """
    from flowpaths.utils import objectivebound, safetypathcoverscycles
    stats = model.solve_statistics
    start_time = time.perf_counter()

    def done(status, result=None):
        stats["cover_weights_status"] = status
        stats["cover_weights_time"] = time.perf_counter() - start_time
        return result

    import flowpaths.abstractpathmodeldag as pathmodel
    if not isinstance(model, pathmodel.AbstractPathModelDAG):
        return done("skipped: not a model on a DAG")
    if not model._objective_bound_is_supported() or getattr(model, "given_weights", None) is not None:
        return done("skipped: given weights")
    G = model.G
    flows = _counted_flows(model)
    mode = model.optimization_options.get("cover_weights_required", cover_weights_required)
    if mode not in ("trusted", "positive"):
        raise ValueError(f"cover_weights_required must be 'trusted' or 'positive', not {mode!r}")
    trusted_by_u = set(model._objective_bound_trusted_edges_for(upper_bound)) if upper_bound is not None else None
    if mode == "trusted" and trusted_by_u is not None:
        required = set(trusted_by_u)
    else:
        required = {e for e, f in flows.items() if f > 0}
    required |= set(model.trusted_edges_for_safety or set())
    required = {e for e in required if e not in set(model.additional_edges)}
    if len(required) == 0:
        return done("skipped: no required edges")
    constraints = [list(R) for R in model._objective_bound_constraint_sequences()]
    constraints += [list(R) for R in model._objective_bound_required_sequences()]
    try:
        # (the safe sequences of T(U) are in every solution of objective <= U; with "positive", in the cover anyway)
        constraints += [list(S) for S in safetypathcoverscycles.maximal_safe_sequences_via_dominators(
            G=G, X=trusted_by_u if mode == "positive" and trusted_by_u is not None else required)]
    except Exception as e:  # a heuristic only
        logger.debug(f"{__name__}: no dominator sequences: {e}")
    paths = _cover_with_fallback(model, sorted(required, key=str), constraints)
    stats["cover_weights_cover_time"] = time.perf_counter() - start_time
    stats["cover_weights_required_edges"] = len(required)
    if paths is None:
        return done("no cover")
    stats["cover_weights_cover_size"] = len(paths)
    if len(paths) == 0:
        return done("empty cover")
    if len(paths) > model.k:
        return done(f"cover size {len(paths)} > k = {model.k}")
    walks_edge_counts = [{e: 1 for e in p} for p in paths]
    covering = objectivebound.coverings_to_keep(model, model._objective_bound_covering_walks(
        [objectivebound.walk_edge_counts(G, path_edges_to_nodes(G, p)) or {} for p in paths]))
    solver_options = dict(model.solver_options or {})
    time_limit = _time_limit(model, solver_options)
    weight_type = model.weight_type
    weight_ub = model._objective_bound_weight_ub()
    if weight_type == int:
        weight_ub = math.floor(weight_ub + 1e-9)
    fit_start = time.perf_counter()
    try:
        if getattr(model, "exact", None) is None:
            weights = objectivebound.refit_weights_least_absolute_errors(
                walks_edge_counts, flows, model.edge_error_scaling, weight_type, weight_ub, covering,
                model._objective_bound_min_weight(), solver_options, time_limit)
        else:
            weights = fit_least_squares(
                paths, flows, model.edge_error_scaling, weight_type, weight_ub, covering,
                model._objective_bound_min_weight(), bool(model.exact), _least_squares_breakpoints(model),
                solver_options, time_limit)
    except Exception as e:  # a heuristic only
        logger.warning(f"{__name__}: the weight fit of the cover failed: {e}")
        weights = None
    stats["cover_weights_fit_time"] = time.perf_counter() - fit_start
    if weights is None:
        return done("fit failed")
    node_paths = [path_edges_to_nodes(G, p) for p in paths]
    return done("fitted", (_pad(node_paths, model.k), list(weights) + [0] * (model.k - len(paths))))


def _least_squares_breakpoints(model):
    from flowpaths.utils import leastsquares as lsutils
    spec = getattr(model, "least_squares_breakpoints", None)
    max_flow = float(getattr(model, "max_flow_value", 0) or 0)
    min_step = lsutils.geometric_min_step(model.weight_type, max_flow)

    def breakpoints(e, lo, hi):
        edge_spec = spec.get(e, None) if isinstance(spec, dict) else spec
        return lsutils.residual_breakpoints(flow=model.G.edges[e][model.flow_attr], lo=lo, hi=hi, spec=edge_spec,
                                            min_step=min_step, integer_lattice=model.weight_type == int,
                                            caller=__name__)
    return breakpoints


# ================================================================================================== MIP starts
def _anchored_lists(model) -> list:
    """The safe lists fixed to the layers, as lists of edges of model.G."""
    lists = []
    for path in (getattr(model, "paths_to_fix", None) or [])[:model.k]:
        lists.append([e for me in path for e in model.contraction.get_expansion(me)])
    return lists


def _set_start(model, paths, weights, slacks=None) -> bool:
    from flowpaths.utils import warmstart
    order = list(range(len(paths)))
    if getattr(model, "optimize_with_symmetry_breaking_weight_order", False):
        # the free layers are ordered by weight
        order.sort(key=lambda i: weights[i])
    return warmstart.set_mip_start_from_smaller_solution(
        model, [paths[i] for i in order], [weights[i] for i in order],
        None if slacks is None else [slacks[i] for i in order])


def _kmpe_start(model) -> None:
    stats = model.solve_statistics
    start_time = time.perf_counter()

    def done(status):
        stats["cover_weights_status"] = status
        stats["cover_weights_time"] = time.perf_counter() - start_time

    if getattr(model, "solution_weights_superset", None) is not None or len(getattr(model, "path_length_factors", []) or []) > 0:
        return done("skipped: given weights or path length factors")
    required = set(model.trusted_edges_for_safety or set())
    if len(required) == 0:
        return done("skipped: no required edges")
    num_input = getattr(model, "num_input_subpath_constraints", len(model.subpath_constraints))
    constraints = [list(R) for R in model.subpath_constraints[:num_input]] + _anchored_lists(model)
    paths = _cover_with_fallback(model, sorted(required, key=str), constraints)
    stats["cover_weights_cover_time"] = time.perf_counter() - start_time
    if paths is None:
        return done("no cover")
    stats["cover_weights_cover_size"] = len(paths)
    if len(paths) == 0 or len(paths) > model.k:
        return done(f"cover size {len(paths)} not in 1..k = {model.k}")
    from flowpaths.utils import objectivebound
    G = model.G
    node_paths = [path_edges_to_nodes(G, p) for p in paths]
    counts = [objectivebound.walk_edge_counts(G, p) or {} for p in node_paths]
    covering = objectivebound.covering_walks_of_subpath_constraints(model, counts)
    weight_ub = model.path_weights_ub if model.weight_type != int else math.floor(model.path_weights_ub + 1e-9)
    fit_start = time.perf_counter()
    result = fit_min_path_error(paths, _counted_flows(model), model.edge_error_scaling, model.weight_type, weight_ub,
                                model.w_max, covering, model._get_subpath_constraints_min_weight(model.weight_type),
                                dict(model.solver_options or {}), _time_limit(model, dict(model.solver_options or {})))
    stats["cover_weights_fit_time"] = time.perf_counter() - fit_start
    if result is None:
        return done("fit failed")
    weights, slacks, objective = result
    stats["cover_weights_objective"] = objective
    ok = _set_start(model, node_paths, weights, slacks)
    stats["cover_weights_mip_start"] = bool(ok)
    done("mip start" if ok else "mip start not set (layer fixings)")


def _widest_completion(G, capacity: dict, x, y, pos: dict, avoid: set):
    """The edges of a widest (maximum-bottleneck) x-y path of the DAG G, among the nodes between x and y in the
    topological order `pos`, avoiding the edges in `avoid`; ties by fewer edges. None if there is none."""
    if x == y:
        return []
    if pos[x] > pos[y]:
        return None
    best = {x: (float("inf"), 0)}
    parent = {}
    for u in sorted((v for v in G.nodes() if pos[x] <= pos[v] <= pos[y]), key=pos.__getitem__):
        if u not in best:
            continue
        bw, bl = best[u]
        for v in G.successors(u):
            if pos[v] > pos[y] or (u, v) in avoid:
                continue
            cand = (min(bw, capacity.get((u, v), 0.0)), bl + 1)
            if v not in best or cand[0] > best[v][0] or (cand[0] == best[v][0] and cand[1] < best[v][1]):
                best[v] = cand
                parent[v] = u
    if y not in best:
        return None
    path, v = [], y
    while v != x:
        path.append((parent[v], v))
        v = parent[v]
    return list(reversed(path))


def _route_items(G, items: list, pos: dict, capacity: dict, max_paths: int):
    """One minimum cover of the `items` (lists of edges of the DAG G, contiguous blocks), every cover path re-routed
    between the items it contains along widest paths. Returns `(paths as lists of edges, item indices per path)` or
    None if the cover needs more than `max_paths` paths."""
    cover, blocks = min_cover(G, required_edges=(), constraints=items)
    if cover is None or len(cover) > max_paths:
        return None
    block_edges = [set(b) for b in blocks]
    keep_sets = []
    for path in cover:
        on_path = set(path)
        keep = set()
        for b in block_edges:
            if b <= on_path:
                keep |= b
        keep_sets.append(keep)

    def route(keep):
        new_path, cur = [], G.source
        for e in sorted(keep, key=lambda e: (pos[e[0]], pos[e[1]])):
            if e[0] != cur:
                bridge = _widest_completion(G, capacity, cur, e[0], pos, set())
                if bridge is None:
                    return None
                new_path += bridge
            new_path.append(e)
            cur = e[1]
        if cur != G.sink:
            bridge = _widest_completion(G, capacity, cur, G.sink, pos, set())
            if bridge is None:
                return None
            new_path += bridge
        return new_path

    # an item whose blocks lie on different cover paths is added whole to the path with most of its edges, if that path
    # can still be routed through all its items
    for R in items:
        edges = set(map(tuple, R))
        if any(edges <= keep for keep in keep_sets):
            continue
        for j in sorted(range(len(keep_sets)), key=lambda j: -len(edges & keep_sets[j])):
            if route(keep_sets[j] | edges) is not None:
                keep_sets[j] = keep_sets[j] | edges
                break
    paths = []
    for keep in keep_sets:
        new_path = route(keep)
        if new_path is None:
            return None
        paths.append(new_path)
    members = [[r for r, R in enumerate(items) if set(map(tuple, R)) <= set(p)] for p in paths]
    return paths, members


def _fit_paths(model, paths: list, flows: dict, label: str, values: dict):
    """Weights for the paths (lists of edges of model.G; padded with copies of weight 0 up to k): the median of the flow
    values of the edges private to each path, and the least-absolute-errors re-fit; returns the best
    `(value, walks, weights, name)` or None, and records the values in `values`."""
    import statistics
    from flowpaths.utils import objectivebound
    G = model.G
    walks = [path_edges_to_nodes(G, p) for p in paths]
    counts = [objectivebound.walk_edge_counts(G, w) or {} for w in walks]
    users = defaultdict(int)
    for c in counts:
        for e in c:
            users[e] += 1
    medians = []
    for c in counts:
        private = [flows[e] for e in c if e in flows and users[e] == 1]
        medians.append(statistics.median(private) if private else statistics.median([flows[e] for e in c if e in flows] or [0.0]))
    while len(walks) < model.k:
        walks.append(list(walks[0]))
        counts.append(dict(counts[0]))
        medians.append(0.0)
    covering = objectivebound.coverings_to_keep(model, objectivebound.covering_walks_of_subpath_constraints(model, counts))
    weight_ub = model._objective_bound_weight_ub()
    if model.weight_type == int:
        weight_ub = math.floor(weight_ub + 1e-9)
    candidates = [(label + "median", medians)]
    options = {key: v for key, v in (model.solver_options or {}).items()
               if key not in ("objective_cutoff", "objective_target", "build_time_limit")}
    refit = objectivebound.refit_weights_least_absolute_errors(
        counts, flows, model.edge_error_scaling, model.weight_type, weight_ub, covering,
        model._objective_bound_min_weight(), options, _time_limit(model, options))
    if refit is not None:
        candidates.append((label + "refit", refit))
    best = None
    for name, weights in candidates:
        value = model._objective_bound_evaluate(walks, list(weights))
        values[name] = value
        if value is not None and (best is None or value < best[0]):
            best = (value, walks, list(getattr(model, "_objective_bound_last_evaluated_weights", weights)), name)
    return best


def anchored_paths_heuristic(model):
    """
    A heuristic solution of kLeastAbsErrors on a DAG with subpath constraints, from covers and cuts instead of the greedy
    decomposition (research/long-narrow, notes/36; the objective-bound heuristics fail to cover the constraints on the
    long, narrow contig graphs):
    (A) one minimum cover of the subpath constraints and of the safe lists fixed to the layers (`paths_to_fix`, e.g. the
        pairwise-incompatible contigs chosen by incompatible_lex), one minimum flow (at most k paths, since a solution has
        k paths containing all of them); every cover path keeps the items it contains and is re-routed between them along
        widest paths (capacities: the flow values; the ignored edges get the largest flow value), so that it follows the
        flow; a gap of a constraint without a unique bridge is filled by its widest bridge first;
    (B) when k exceeds the width w of the graph (some constraints force extra paths, e.g. erroneous contigs): the cover of
        the constraints alone, from which the constraints private to the cover path with the fewest private constraints are
        removed while the cover has more than w paths (at most k - w times); the reduced cover is routed as in (A), and
        every group of removed constraints gets its own path ("the extra paths first");
    the weights of (A) and (B): the median of the flow values of the edges private to each path (on no other path; on
    long, narrow graphs, the edges of the maximum antichains that it crosses alone), then the least-absolute-errors re-fit
    (the best weights for these paths). Returns the best `(value, walks, weights, name)` or None.
    """
    G = model.G
    pos = {v: i for i, v in enumerate(nx_topological_order(G))}
    flows = _counted_flows(model)
    max_flow = max(flows.values(), default=0.0)
    capacity = {e: (flows[e] if e in flows else max_flow) for e in G.edges()}
    num_input = getattr(model, "num_input_subpath_constraints", len(model.subpath_constraints))
    constraints = []
    for R in model.subpath_constraints[:num_input]:
        # a gap without a unique bridge (e.g. a contig node removed by a coverage filter): the widest bridge, so that the
        # cover keeps the constraint on one path (a heuristic choice)
        filled = [R[0]] if len(R) > 0 else []
        for a, b in zip(R, R[1:]):
            if a[1] != b[0]:
                bridge = _widest_completion(G, capacity, a[1], b[0], pos, set())
                if bridge is None:
                    return None
                filled += bridge
            filled.append(b)
        if filled:
            constraints.append(filled)
    values, best = {}, None
    start_time = time.perf_counter()
    anchors = _anchored_lists(model)
    routed = _route_items(G, constraints + anchors, pos, capacity, model.k)
    if routed is None:
        # the widest bridge of a gap can conflict with an anchored list (which may contain another bridge): the
        # constraints with their gaps (their blocks are covered, then each constraint is put whole on one path)
        raw = [list(R) for R in model.subpath_constraints[:num_input] if len(R) > 0]
        routed = _route_items(G, raw + anchors, pos, capacity, model.k)
    if routed is not None:
        best = _fit_paths(model, routed[0], flows, "", values)
    # (B) the extra paths first: a constraint is critical if the cover without it needs fewer paths; such a constraint is
    # in every maximum set of pairwise-incompatible items, so the candidates are the constraints inside the lists
    # anchored to the layers (pairwise incompatible); each removal of a critical constraint is tried (at most 3 per
    # round, k - w rounds), the best fit is kept
    report = getattr(model, "_auto_mode_report", None) or {}
    width = (report.get("features") or {}).get("width")
    anchors = [set(L) for L in anchors]
    # (B) gets at most 5 s, and at most 10% of the time limit (a heuristic: stopping early only loses candidates)
    budget = min(5.0, 0.1 * float((model.solver_options or {}).get("time_limit", sw.SolverWrapper.time_limit)))
    if width is not None and model.k > width and len(constraints) > 0 and anchors:
        def size_without(removed):
            if time.perf_counter() - start_time > budget:
                return None
            cover, _ = min_cover(G, required_edges=(), constraints=[c for r, c in enumerate(constraints) if r not in removed])
            return None if cover is None else len(cover)
        removed_sets = [frozenset()]
        current = size_without(frozenset())
        for _ in range(model.k - width):
            if current is None or current <= width:
                break
            nxt = []
            for removed in removed_sets:
                candidates = [r for r, c in enumerate(constraints) if r not in removed
                              and any(set(map(tuple, c)) <= A for A in anchors)]
                for r in candidates:
                    if size_without(removed | {r}) == current - 1:
                        nxt.append(removed | {r})
                        if len(nxt) >= 3:
                            break
                if len(nxt) >= 3:
                    break
            if not nxt:
                break
            removed_sets, current = nxt, current - 1
        for index, removed in enumerate(removed_sets):
            if not removed:
                continue
            if index > 0 and time.perf_counter() - start_time > budget:
                break
            routed_b = _route_items(G, [c for r, c in enumerate(constraints) if r not in removed], pos, capacity,
                                    model.k - len(removed))
            extra = [_route_items(G, [constraints[r]], pos, capacity, 1) for r in sorted(removed)]
            if routed_b is None or any(x is None for x in extra):
                continue
            found = _fit_paths(model, routed_b[0] + [x[0][0] for x in extra], flows,
                               f"extra_first_{'_'.join(map(str, sorted(removed)))}_", values)
            if found is not None and (best is None or found[0] < best[0]):
                best = found
    model.solve_statistics["anchored_heuristic_values"] = values
    return best


def nx_topological_order(G):
    import networkx as nx
    return list(nx.topological_sort(G))


def _heuristic_start(model) -> None:
    solution = getattr(model, "_objective_bound_heuristic_solution", None)
    weights = getattr(model, "_objective_bound_heuristic_weights", None)
    stats = model.solve_statistics
    if (solution is None or not weights) and model.optimization_options.get(
            "optimize_with_anchored_heuristic_start", optimize_with_anchored_heuristic_start) \
            and type(model).__name__ == "kLeastAbsErrors":
        start_time = time.perf_counter()
        heuristic = anchored_paths_heuristic(model)
        stats["anchored_heuristic_time"] = time.perf_counter() - start_time
        if heuristic is not None:
            value, walks, weights, name = heuristic
            ok = _set_start(model, [list(w) for w in walks], list(weights))
            stats["heuristic_mip_start"] = ("set" if ok else "not set (layer fixings)") + f" (anchored paths, {name})"
            stats["heuristic_mip_start_objective"] = value
            return
    if solution is None or not weights:
        stats["heuristic_mip_start"] = "no heuristic solution"
        return
    value, walks = solution
    ok = _set_start(model, [list(w) for w in walks], list(weights))
    stats["heuristic_mip_start"] = "set" if ok else "not set (layer fixings)"
    stats["heuristic_mip_start_objective"] = value


def before_solve(model) -> None:
    """Called by `AbstractSourceSinkModel.solve()` before the first solve: the MIP starts of the models on DAGs."""
    import flowpaths.abstractpathmodeldag as pathmodel
    if not isinstance(model, pathmodel.AbstractPathModelDAG) or getattr(model, "_cover_weights_done", False):
        return
    model._cover_weights_done = True
    if model.is_solved() or getattr(model, "solver", None) is None:
        return
    name = type(model).__name__
    try:
        if name == "kMinPathError" and is_enabled(model):
            _kmpe_start(model)
        elif hasattr(model, "_objective_bound_heuristic_solution") and heuristic_mip_start_enabled(model):
            _heuristic_start(model)
    except Exception as e:  # a heuristic only
        logger.warning(f"{__name__}: the cover-weights MIP start failed: {e}")
        model.solve_statistics["cover_weights_status"] = f"error: {e}"

"""
Exact small-k loss dynamic programs in place of the (M)ILP of `kLeastAbsErrors` and `kLeastSquares` on DAGs.

Option `optimize_with_smallk_loss_dp` (default `None`; `True` / `False` force it on / off) and
`smallk_loss_dp_time_limit` (seconds, default 5; at most 10% of the time limit of the solver). Called by the
constructors of `kLeastAbsErrors` and `kLeastSquares` after the constructor of `AbstractPathModelDAG` and before the
zero-error certificate (`utils/exactflow.py`) and before any (M)ILP is built. If it applies, one of the exact
algorithms of `utils/smallkloss.py` computes an optimal solution, which is installed as the solution of the model (as
the zero-error certificate does): the model is then solved, with the same interface as a model solved by the solver
(`solve()`, `get_solution()`, `get_objective_value()`, `is_valid_solution()`, `solve_statistics`,
`solver.get_model_status() == "kOptimal"`). The statistics are in `solve_statistics["smallk_loss_dp"]` (`decision`,
`status` in {"optimal", "infeasible", "ineligible", "fallback", "skipped"}, `reason`, `algorithm`, `seconds`, ...).

Scope (otherwise the usual model is built):

- `kLeastAbsErrors` with k = 1 or 2, `kLeastSquares` with k = 1 and the exact (MIQP, Gurobi) objective; no subpath
  constraints (r28);
- the same models with k = 1 and subpath constraints that are contiguous paths of edges (after the gap filling) of full
  coverage by count (`subpath_constraints_coverage` 1, no coverage by length), with any minimum weight: the DAG is
  reduced to the edges on some source-to-sink path through every constraint edge (`utils/onepathconstraints.py`), and
  the one-path dynamic program runs there with the minimum weight as lower bound of the weight; if no path contains
  every constraint, the model is proven infeasible (`solve()` returns `False`, status `"kInfeasible"`) (r29);
- `kLeastAbsErrors` with k = 2, integer weights and such constraints (`utils/twopathconstraints.py`): the constraints
  that cannot lie on one path form a conflict graph; if it is not bipartite the model is infeasible; otherwise, for
  each of the (at most 64) assignments of the constraints to the two paths given by its 2-colorings, each path is
  restricted to the DAG reduced by its constraints, and the two-path product DP runs with the minimum weight as lower
  bound of the weights of the constrained paths (r30);
- not with: given weights, additional edges / starts / ends, `cover_every_edge`, trusted edges other than the edges of
  the subpath constraints, `objective_upper_bound`, an objective cutoff (option or solver option), an explicitly
  requested heuristic MIP start, solver options other than the common valid ones, error scaling factors other than 0
  and 1 for `kLeastSquares`, subclasses of the two models, multigraphs, flow values above 2^50.

The default (`None`) applies it only in the measured regime of the development version: integer weights, integral
flow values and error scaling factors in {0, 1} on the edges that are not ignored, no subpath constraints, no given
weights, and `kLeastAbsErrors` with k in {1, 2} or `kLeastSquares` with k = 1 (exact objective, i.e. Gurobi); with
subpath constraints only contiguous constraints of full coverage by count and the default minimum weight (1), with
k = 1, or with k = 2 for `kLeastAbsErrors` when there are no ignored edges, the error scaling factors are 1, the graph
has at most 128 edges and 128 nodes, at most 16 constraints and 32 distinct positive flow values, and these values rule
out an explanation with zero error (more than 3 values, or 3 values none the sum of the other two; otherwise the
zero-error certificate is fast).

Timeouts and resource limits of the dynamic programs mean "build the usual model", never infeasibility or optimality.

When the model is solved by the dynamic program, no (M)ILP exists: the dictionaries of variables keyed by edges
(`edge_vars`, `pi_vars`, ...) are empty (see `exactflow.install_solver`); use `get_solution()`.
"""
import math
import time

import networkx as nx

from flowpaths.utils import nativenumbers, smallkloss, exactflow, onepathconstraints, twopathconstraints
from flowpaths.utils.logging import logger

KEY = "optimize_with_smallk_loss_dp"
TIME_LIMIT_KEY = "smallk_loss_dp_time_limit"
DEFAULT_TIME_LIMIT = 5.0
# The dynamic program uses at most this share of the time limit of the solver
MAX_TIME_SHARE = 0.1
# Flow values above this are not decoded exactly by the public float accessors
MAX_OBSERVATION = 2 ** 50


class InfeasibleSolver(exactflow.CertifiedSolver):
    """Stands in for the solver of a model proven infeasible by a dynamic program: no solution, native status."""

    def get_model_status(self, raw=False):
        if raw and self.external_solver == "gurobi":
            return 3
        if raw and self.external_solver == "cpsat":
            return "INFEASIBLE"
        return "kInfeasible"

    def has_feasible_solution(self):
        return False


def _options(model):
    optimization_options = model.optimization_options or {}
    enabled = optimization_options.get("optimize_with_smallk_loss_dp", None)
    if enabled is not None and not isinstance(enabled, bool):
        logger.error(f"{__name__}: {KEY} must be None, True or False, not {enabled!r}")
        raise ValueError(f"{KEY} must be None, True or False, not {enabled!r}")
    cap = optimization_options.get("smallk_loss_dp_time_limit", DEFAULT_TIME_LIMIT)
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap < 0:
        logger.error(f"{__name__}: {TIME_LIMIT_KEY} must be a finite non-negative number, not {cap!r}")
        raise ValueError(f"{TIME_LIMIT_KEY} must be a finite non-negative number, not {cap!r}")
    return enabled, cap


def _counted_edges(model):
    return [e for e in model.G_internal.edges() if e not in model.edges_to_ignore]


def _integral_costs(model) -> bool:
    """Integral flow values and error scaling factors in {0, 1} on the edges that are not ignored."""
    for e in _counted_edges(model):
        value = model.G_internal.edges[e].get(model.flow_attr, 0)
        if not math.isfinite(value) or value != int(value):
            return False
        if model.edge_error_scaling.get(e, 1) not in (0, 1):
            return False
    return True


def _counted_constraints(model) -> bool:
    """Full coverage by count, with the default minimum weight of the covering paths (1 with integer weights)."""
    floor = model.subpath_constraints_min_weight
    return (model.subpath_constraints_coverage == 1 and model.subpath_constraints_coverage_length is None
            and (floor is None or (isinstance(floor, (int, float)) and not isinstance(floor, bool) and floor == 1)))


def _contiguous_constraints(model) -> bool:
    return all(len(path) > 0 and all(a[1] == b[0] for a, b in zip(path, path[1:])) for path in model.subpath_constraints)


# The bounded domain of the default of two constrained paths (counted edges, nodes, constraints, distinct positive flow
# values)
TWO_PATH_MAX_EDGES = 128
TWO_PATH_MAX_NODES = 128
TWO_PATH_MAX_CONSTRAINTS = 16
TWO_PATH_MAX_VALUES = 32


def _two_path_default_gate(model) -> str:
    """
    kLeastAbsErrors, k = 2, with constraints: no ignored edges, error scaling 1, a bounded domain, and flow values
    that exclude an explanation with zero error (otherwise the zero-error certificate answers fast).
    """
    G = model.G_internal
    if any(e in model.edges_to_ignore for e in G.edges()) or any(model.edge_error_scaling.get(e, 1) != 1 for e in G.edges()):
        return "two constrained paths: ignored edges or error scaling"
    positive = sorted({int(G.edges[e].get(model.flow_attr, 0)) for e in G.edges() if G.edges[e].get(model.flow_attr, 0) > 0})
    if (G.number_of_edges() > TWO_PATH_MAX_EDGES or G.number_of_nodes() > TWO_PATH_MAX_NODES
            or len(model.subpath_constraints) > TWO_PATH_MAX_CONSTRAINTS or len(positive) > TWO_PATH_MAX_VALUES):
        return "two constrained paths: outside the bounded domain"
    # Two paths of weights x, y explain the positive flow values among x, y, x + y
    if len(positive) <= 2 or (len(positive) == 3 and positive[0] + positive[1] == positive[2]):
        return "two constrained paths: a zero-error explanation is possible"
    return ""


def default_gate(model, squared: bool) -> str:
    """
    The default of the option (the measured regime of the development version): `""` if the dynamic program is
    turned on by default, otherwise why not.
    """
    if model.weight_type is not int:
        return "weight type not int"
    if model.solution_weights_superset is not None:
        return "given weights"
    if not _integral_costs(model):
        return "non-integral flow values or error scaling factors"
    k = model.k
    if model.subpath_constraints:
        if not _counted_constraints(model):
            return "subpath constraints not of full coverage by count with the default minimum weight"
        if not _contiguous_constraints(model):
            return "non-contiguous subpath constraints"
        if k == 2 and not squared:
            return _two_path_default_gate(model)
        if k != 1:
            return "subpath constraints with k != 1"
    if squared:
        if k != 1 or not model.exact:
            return "kLeastSquares: only k = 1 with the exact objective"
    elif k not in (1, 2):
        return "kLeastAbsErrors: only k = 1, 2"
    return ""


def try_solve(model, squared: bool = False, boundary_changes: bool = False) -> bool:
    """
    Options `optimize_with_smallk_loss_dp` and `smallk_loss_dp_time_limit` (see the module documentation). Returns
    `True` if the model is decided (solved, or proven infeasible) by a dynamic program: the constructor then returns
    without building the (M)ILP.
    """
    enabled, cap = _options(model)
    stats = model.solve_statistics.setdefault("smallk_loss_dp", {})
    if enabled is None:
        why_not = default_gate(model, squared)
        enabled = why_not == ""
        stats["decision"] = "default: on" if enabled else f"default: off ({why_not})"
    else:
        stats["decision"] = f"given: {enabled}"
    model.optimize_with_smallk_loss_dp = enabled
    if not enabled:
        return False
    reason = _ineligible(model, squared, boundary_changes)
    if reason:
        stats.update(status="ineligible", reason=reason)
        return False
    limit = (model.solver_options or {}).get("time_limit", float("inf"))
    budget = min(cap, MAX_TIME_SHARE * limit)
    if budget <= 0:
        stats.update(status="skipped", reason="no time budget")
        return False
    start = time.perf_counter()
    deadline = start + budget
    graph = nx.DiGraph(model.G_internal)
    ignored = model.edges_to_ignore.intersection(graph.edges)
    # The ignored edges (e.g. the edges between nodes of a node-expanded graph) have no flow value to explain
    for edge in ignored:
        graph.edges[edge].setdefault(model.flow_attr, 0)
    arguments = dict(integer_weights=model.weight_type is int, ignored=ignored,
                     scaling=model.edge_error_scaling, deadline=deadline)
    reduction = None
    try:
        if model.subpath_constraints and model.k == 2:
            result, reduction = twopathconstraints.solve(
                graph, model.subpath_constraints, model.flow_attr,
                minimum_weight=model._get_subpath_constraints_min_weight(model.weight_type), **arguments)
            stats["constraint_reduction"] = reduction
        elif model.subpath_constraints:
            result, reduction = onepathconstraints.solve(
                graph, model.subpath_constraints, model.flow_attr, squared=squared,
                minimum_weight=model._get_subpath_constraints_min_weight(model.weight_type), **arguments)
            stats["constraint_reduction"] = reduction
        else:
            result = (smallkloss.solve_one_squared(graph, model.flow_attr, **arguments) if squared
                      else smallkloss.solve_l1(graph, model.k, model.flow_attr, **arguments))
    except (TimeoutError, ValueError) as error:
        stats.update(status="fallback", reason=str(error), seconds=time.perf_counter() - start)
        return False
    # A late result is not an optimality claim within the budget
    if time.perf_counter() >= deadline:
        stats.update(status="fallback", reason="late result", seconds=time.perf_counter() - start)
        return False
    if result is None:
        _install_infeasible(model, stats, start, budget, reduction)
        return True
    paths = [list(path) for path in result.paths]
    weights = [int(w) if model.weight_type is int else float(w) for w in result.weights]
    if model.weight_type is float:
        # The public accessors return float weights: the conversion must not lose more than the solver tolerance
        exact_load = {edge: 0 for edge in graph.edges if edge not in ignored}
        for path, weight in zip(paths, weights):
            for edge in zip(path, path[1:]):
                if edge in exact_load:
                    exact_load[edge] += smallkloss._rational(weight)
        represented = sum(smallkloss._rational(model.edge_error_scaling.get(edge, 1)) *
                          abs(smallkloss._rational(graph.edges[edge][model.flow_attr]) - value) ** (2 if squared else 1)
                          for edge, value in exact_load.items())
        gap = represented - result.objective
        if gap > smallkloss._rational(1e-6):
            stats.update(status="fallback", reason="real weight not representable within tolerance",
                         seconds=time.perf_counter() - start)
            return False
        stats["real_weight_rounding_gap"] = float(gap)
    explained = {edge: 0 for edge in graph.edges if edge not in ignored}
    for path, weight in zip(paths, weights):
        for edge in zip(path, path[1:]):
            if edge in explained:
                explained[edge] += weight
    errors = {edge: abs(nativenumbers.native_scalar(graph.edges[edge][model.flow_attr]) - value)
              for edge, value in explained.items()}
    model._install_exact_flow_certificate(paths, weights, errors)
    model._is_solved = True
    stats.update(status="optimal", seconds=time.perf_counter() - start, budget=budget,
                 **{key: value for key, value in result.statistics.items() if key != "seconds"})
    model.solve_statistics["optimizations_applied"].add(KEY)
    model.solve_statistics[f"milp_solve_time_for_num_paths_{model.k}"] = 0.0
    model.solve_statistics[f"milp_solver_status_for_num_paths_{model.k}"] = "kOptimal"
    model.solve_statistics["edge_number"] = model.G.number_of_edges()
    model.solve_statistics["node_number"] = model.G.number_of_nodes()
    if squared:
        model.solve_statistics["least_squares_method"] = "one_path_length_dp"
    logger.info(f"{__name__}: solved by {stats.get('algorithm')} in {stats['seconds']:.3f} s, k = {model.k}: no (M)ILP")
    return True


def _install_infeasible(model, stats, start, budget, reduction):
    from flowpaths.utils.solverwrapper import SolverWrapper
    options = model.solver_options or {}
    exactflow.install_solver(model, math.inf)
    model.solver = InfeasibleSolver(math.inf, options.get("external_solver", SolverWrapper.external_solver),
                                    options.get("time_limit", float("inf")))
    model._smallk_loss_infeasible = True
    stats.update(status="infeasible", seconds=time.perf_counter() - start, budget=budget,
                 constraint_reduction=reduction)
    model.solve_statistics["optimizations_applied"].add(KEY)
    model.solve_statistics[f"milp_solver_status_for_num_paths_{model.k}"] = "kInfeasible"
    model.solve_statistics[f"milp_solve_time_for_num_paths_{model.k}"] = 0.0


def _constraint_reason(model) -> str:
    if model.k == 2 and model.weight_type is not int:
        return "two constrained paths need integer weights"
    if model.subpath_constraints_coverage != 1 or model.subpath_constraints_coverage_length is not None:
        return "partial or length-qualified constraints"
    if len(model.subpath_constraints) != model.num_input_subpath_constraints:
        return "differently qualified constraint witnesses"
    if not _contiguous_constraints(model):
        return "noncontiguous constraints"
    floor = model._get_subpath_constraints_min_weight(model.weight_type)
    if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not math.isfinite(floor) \
            or not 0 <= floor <= MAX_OBSERVATION:
        return "unsupported constraint witness weight"
    if model.k == 2 and 0 < floor - math.floor(floor) <= 1e-9:
        return "witness floor near an integer bound"
    return ""


def _ineligible(model, squared, boundary_changes) -> str:
    from flowpaths.kleastabserrors import kLeastAbsErrors
    from flowpaths.kleastsquares import kLeastSquares
    if type(model) is not (kLeastSquares if squared else kLeastAbsErrors):
        return "subclass"
    if model.max_flow_value > MAX_OBSERVATION:
        return "flow values above 2^50"
    if model.G_internal.is_multigraph():
        return "multigraph"
    if type(model.k) is not int or model.k not in ((1,) if squared else (1, 2)):
        return "path count"
    if squared and not model.exact:
        return "piecewise-linear objective"
    if model.cover_every_edge:
        return "coverage constraints"
    # An explicitly requested heuristic MIP start keeps the native model and its statistics
    if (model.optimization_options or {}).get("optimize_with_heuristic_mip_start", None) is True:
        return "heuristic MIP start requested"
    if model.subpath_constraints:
        reason = _constraint_reason(model)
        if reason:
            return reason
    if model.solution_weights_superset is not None:
        return "given weights"
    if model.additional_edges or boundary_changes:
        return "additional edges or boundaries"
    if getattr(model, "external_solution_paths", None) is not None or getattr(model, "external_safe_paths", None) is not None:
        return "external paths"
    forced = {edge for path in model.subpath_constraints for edge in path}
    if set(model.trusted_edges_for_safety or ()) - forced:
        return "trusted edges"
    if model.objective_upper_bound is not None:
        return "objective upper bound"
    if any((options or {}).get("objective_cutoff") is not None
           for options in (model.optimization_options, model.solver_options)):
        return "objective cutoff"
    solver_reason = exactflow._solver_options_reason(model)
    if solver_reason:
        return solver_reason
    if squared and any(value not in (0, 1) for value in model.edge_error_scaling.values()):
        return "non-unit squared-loss coefficients"
    return ""

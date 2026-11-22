"""Guarded exact small-k loss dispatch for the public DAG models.

Timeouts/resource limits mean "use the normal model", never infeasibility. The
preprocessing attempt consumes the constructor's existing wall-time budget.
"""
import math
import time

import networkx as nx

from flowpaths.utils import smallkloss, timebudget, solverwrapper, onepathconstraints, twopathconstraints, exactflow

KEY = "optimize_with_smallk_loss_dp"
DEFAULT_TIME_LIMIT = 5.0
MAX_TIME_SHARE = 0.1


def try_solve(model, *, squared=False, boundary_changes=False):
    optimization_options = model.optimization_options
    enabled = optimization_options.get("optimize_with_smallk_loss_dp", False)
    model.optimize_with_smallk_loss_dp = bool(enabled)
    if not enabled:
        return False
    cap = optimization_options.get("smallk_loss_dp_time_limit", DEFAULT_TIME_LIMIT)
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap < 0:
        raise ValueError("smallk_loss_dp_time_limit must be a finite nonnegative number")
    stats = model.solve_statistics.setdefault("smallk_loss_dp", {})
    reason = _ineligible(model, squared, boundary_changes)
    if reason:
        stats.update(status="ineligible", reason=reason)
        return False
    left = timebudget.remaining(model)
    budget = min(cap, MAX_TIME_SHARE * left)
    if budget <= 0:
        stats.update(status="skipped", reason="no preprocessing budget")
        return False
    start = time.perf_counter()
    deadline = start + budget
    graph = nx.DiGraph(model.G_internal)
    ignored = model.edges_to_ignore.intersection(graph.edges)
    # Node-expanded adjacency edges have zero loss and need no observation.
    for edge in ignored:
        graph.edges[edge].setdefault(model.flow_attr, 0)
    arguments = dict(integer_weights=model.weight_type is int, ignored=ignored,
                     scaling=model.edge_error_scaling, deadline=deadline)
    try:
        if model.subpath_constraints and model.k == 2:
            result, reduction = twopathconstraints.solve(
                graph, model.subpath_constraints, model.flow_attr,
                minimum_weight=model._get_subpath_constraints_min_weight(model.weight_type), **arguments)
        elif model.subpath_constraints:
            result, reduction = onepathconstraints.solve(
                graph, model.subpath_constraints, model.flow_attr, squared=squared,
                minimum_weight=model._get_subpath_constraints_min_weight(model.weight_type), **arguments)
        else:
            result = (smallkloss.solve_one_squared(graph, model.flow_attr, **arguments) if squared
                      else smallkloss.solve_l1(graph, model.k, model.flow_attr, **arguments))
    except (TimeoutError, ValueError) as error:
        stats.update(status="fallback", reason=str(error), seconds=time.perf_counter() - start)
        return False
    # A late result is not an optimality claim within the allocated budget.
    if time.perf_counter() >= deadline or timebudget.remaining(model) <= 0:
        stats.update(status="fallback", reason="late result", seconds=time.perf_counter() - start)
        return False
    if result is None:
        model.solver = InfeasibleSolver(
            math.inf, external_solver=model.solver_options.get("external_solver", solverwrapper.SolverWrapper.external_solver),
            time_limit=timebudget.remaining(model))
        model._smallk_loss_infeasible = True
        stats.update(status="infeasible", seconds=time.perf_counter() - start, budget=budget,
                     constraint_reduction=reduction)
        model.solve_statistics["optimizations_applied"].add(KEY)
        model.solve_statistics[f"milp_solver_status_for_num_paths_{model.k}"] = "kInfeasible"
        model.solve_statistics[f"milp_solve_time_for_num_paths_{model.k}"] = 0.0
        return True
    paths = [list(path) for path in result.paths]
    weights = [int(w) if model.weight_type is int else float(w) for w in result.weights]
    if model.weight_type is float:
        # Public real-weight accessors return floats. Certify that conversion
        # does not lose more than the normal solver objective tolerance.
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
    for path, weight in zip(result.paths, weights):
        for edge in zip(path, path[1:]):
            if edge in explained:
                explained[edge] += weight
    errors = {edge: abs(graph.edges[edge][model.flow_attr] - value)
              for edge, value in explained.items()}
    if time.perf_counter() >= deadline or timebudget.remaining(model) <= 0:
        stats.update(status="fallback", reason="late reconstruction", seconds=time.perf_counter() - start)
        return False
    model._install_loss_solution(paths, weights, errors)
    if timebudget.remaining(model) <= 0:
        model.external_solution_paths = None
        stats.update(status="fallback", reason="late installation", seconds=time.perf_counter() - start)
        return False
    model._is_solved = True
    stats.update(status="optimal", seconds=time.perf_counter() - start,
                 budget=budget, **{key: value for key, value in result.statistics.items() if key != "seconds"})
    model.solve_statistics["optimizations_applied"].add(KEY)
    model.solve_statistics[f"milp_solve_time_for_num_paths_{model.k}"] = 0.0
    model.solve_statistics[f"milp_solver_status_for_num_paths_{model.k}"] = "kOptimal"
    model.solve_statistics["edge_number"] = model.G.number_of_edges()
    model.solve_statistics["node_number"] = model.G.number_of_nodes()
    if squared:
        model.solve_statistics["least_squares_method"] = "one_path_length_dp"
    return True


def _ineligible(model, squared, boundary_changes):
    from flowpaths.kleastabserrors import kLeastAbsErrors
    from flowpaths.kleastsquares import kLeastSquares
    from flowpaths.utils import coverweights
    if type(model) is not (kLeastSquares if squared else kLeastAbsErrors):
        return "subclass"
    # Public accessors/native solvers use floats for explained flows. Beyond
    # this range even small integer residuals may be lost during decoding.
    if model.max_flow_value > 2 ** 50:
        return "observation range for public float decoding"
    if model.G_internal.is_multigraph():
        return "multigraph"
    if type(model.k) is not int or model.k not in ((1,) if squared else (1, 2)):
        return "path count"
    if squared and not model.exact:
        return "piecewise-linear objective"
    if getattr(model, "annotated_mode", False):
        return "annotated model"
    if model.cover_every_edge:
        return "coverage constraints"
    # A requested anchored MIP start needs the native model and its start statistics.
    if (not squared and model.optimization_options.get("optimize_with_anchored_heuristic_start",
                                                       coverweights.optimize_with_anchored_heuristic_start)
            and coverweights.heuristic_mip_start_enabled(model)):
        return "anchored heuristic MIP start"
    if model.subpath_constraints:
        reason = _constraint_reason(model)
        if reason:
            return reason
    if model.solution_weights_superset is not None:
        return "given weights"
    if model.additional_edges or boundary_changes:
        return "additional edges or boundaries"
    if model.external_solution_paths is not None or model.external_safe_paths:
        return "external paths"
    forced = {edge for path in model.subpath_constraints for edge in path}
    if set(model.trusted_edges_for_safety or ()) - forced:
        return "trusted edges"
    if model.objective_upper_bound is not None:
        return "objective upper bound"
    if any(options.get(key) is not None
           for options in (model.optimization_options, model.solver_options)
           for key in ("objective_cutoff", "objective_target")):
        return "objective termination threshold"
    solver_reason = _solver_options_reason(model.solver_options)
    if solver_reason:
        return solver_reason
    if squared and any(value not in (0, 1) for value in model.edge_error_scaling.values()):
        return "non-unit squared-loss coefficients"
    return None


def _constraint_reason(model):
    if model.k == 2 and model.weight_type is not int:
        return "two constrained paths need integer weights"
    if (model.subpath_constraints_coverage != 1 or model.subpath_constraints_coverage_length is not None
            or model.subpath_constraints_used != 1 or model.subpath_constraints_used_length is not None):
        return "partial or length-qualified constraints"
    if len(model.subpath_constraints) != model.num_input_subpath_constraints:
        return "differently qualified constraint witnesses"
    if any(not p or any(a[1] != b[0] for a, b in zip(p, p[1:])) for p in model.subpath_constraints):
        return "noncontiguous constraints"
    floor = model._get_subpath_constraints_min_weight(model.weight_type)
    if not isinstance(floor, (int, float)) or not math.isfinite(floor) or not 0 <= floor <= 2 ** 50:
        return "unsupported constraint witness weight"
    if model.k == 2 and 0 < floor - math.floor(floor) <= 1e-9:
        return "witness floor near an integer bound"
    return None


class InfeasibleSolver(exactflow.CertifiedSolver):
    """A structural certificate has no incumbent and preserves native status."""

    def get_model_status(self, raw=False):
        if raw and self.external_solver == "gurobi":
            return 3
        return "kInfeasible"

    def has_feasible_solution(self):
        return False


def _solver_options_reason(options):
    """Keep native validation/semantics for every nonstandard solver request.

    SolverWrapper accepts backend-specific parameters and build deadlines. A
    solver-free optimum must not bypass their errors, cutoffs, sense or limits.
    The shortcut accepts only the common, known-valid interface configuration;
    other requests retain the native constructor and its validation unchanged.
    """
    if "build_time_limit" in options:
        return "guarded solver build"
    ordinary = {"external_solver", "time_limit", "threads", "tolerance", "log_to_console",
                "optimization_sense", "objective_cutoff", "objective_target"}
    if set(options) - ordinary:
        return "custom solver options"
    defaults = solverwrapper.SolverWrapper
    if options.get("external_solver", defaults.external_solver) not in ("highs", "gurobi"):
        return "unsupported solver"
    if options.get("optimization_sense", defaults.optimization_sense) != "minimize":
        return "solver objective sense"
    # Backend tolerances have different ranges; nondefault requests keep their
    # native validation instead of duplicating either backend's parameter table.
    if options.get("tolerance", defaults.tolerance) != 1e-6:
        return "nondefault solver tolerance"
    threads = options.get("threads", defaults.threads)
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 64:
        return "nonstandard solver threads"
    limit = options.get("time_limit", defaults.time_limit)
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not limit > 0:
        return "invalid solver time limit"
    if options.get("log_to_console", defaults.log_to_console) not in ("true", "false"):
        return "nonstandard solver logging"
    return None

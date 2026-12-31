"""
A heuristic for a good solution of `kMinPathError` and `kMinPathErrorCycles` (option `optimize_with_slack_local_search`), and its use: with the value U of the best known
solution, the solver only has to look for better ones.

**Heuristic.** For fixed paths, the best weights and slacks are the optimum of a small linear program: minimise $\\sum_i \\rho_i$ such that
$c_e |f_e - \\sum_{i: e \\in P_i} w_i| \\leq \\sum_{i: e \\in P_i} \\rho_i$ for every edge $e$. It only needs paths that cover all edges of positive flow. Good
paths come from the local search for the sum of the absolute errors $\\sum_e a_e |f_e - \\sum_{i: e \\in P_i} w_i|$ (`flowpaths/utils/losslocalsearch.py`), with
changing factors $a_e$: after every few milliseconds of this search,

- if some edges of positive flow are on no path, their factors are multiplied by 3;
- otherwise the linear program is solved, and the factors of the edges that determine the slacks (those where the inequality is tight, with an
  error) are multiplied by 1.5.

So the search is led to paths with small errors on the edges that matter. For integer weights, the program is solved in integers when it may give a
new best solution.

For **walks** (`kMinPathErrorCycles`), the linear program has the number $x_{e,i}$ of traversals of $e$ by walk $i$ as coefficients of $w_i$ and $\\rho_i$, and the
walks come from `flowpaths/utils/walklocalsearch.py`, in the same way.

**Use.** The model is first solved for a short time. If this does not finish, the heuristic improves the best known solution, of value U. Then

- *integer weights* (the slacks are integers, too): the model is solved with only the solutions of value at most U - 1. If there are none, the known one is optimal.
- *real weights*, and the models on graphs with cycles: the model is solved with only the solutions of value at most U (plus a tolerance), with the known one as a start.
"""

import time

import networkx as nx
import numpy as np

import flowpaths.utils as utils
import flowpaths.utils.losslocalsearch as losslocalsearch
import flowpaths.utils.solverwrapper as solverwrapper
import flowpaths.utils.walklocalsearch as walklocalsearch

# The seconds of the search for absolute errors between two changes of the factors
STEP = 0.005
STEP_WALKS = 0.05
# The search for walks stops after this many changes of the factors without a better solution
STAGNATION_ROUNDS = 5
FACTOR_UNCOVERED = 3
FACTOR_TIGHT = 1.5


def best_weights_and_slacks(paths: np.ndarray, flow: np.ndarray, scaling: np.ndarray, integer: bool, max_weight: float = float("inf"), time_limit: float = 10,
                             min_weights=None):
    """
    The best `(sum of the slacks, weights, slacks)` for the given paths, or `None` if some edge of positive flow is on no path. `paths[e, i]`: whether
    path `i` contains edge `e`, or how many times walk `i` does (only the edges that have an error). `min_weights`: lower bounds of the weights.
    """
    import highspy
    k = paths.shape[1]
    if (~paths.any(axis=1) & (flow * scaling > 0)).any():
        return None
    # Among the edges on the same paths with the same scaling, only the smallest and the largest flow matter
    ranges = {}
    for on, f, c in zip(paths, flow.tolist(), scaling.tolist()):
        if on.any():
            low, high = ranges.get((on.tobytes(), c), (f, f))
            ranges[on.tobytes(), c] = (min(low, f), max(high, f))
    infinity = highspy.kHighsInf
    index, value, start, lower, upper = [], [], [0], [], []
    for (on, c), (low, high) in ranges.items():
        times = np.frombuffer(on, dtype=paths.dtype)
        on = np.flatnonzero(times)
        times = times[on].astype(np.float64)
        for sign, row_lower, row_upper in ((1.0, c * high, infinity), (-1.0, -infinity, c * low)):  # c W + S >= c high, c W - S <= c low
            index += [*on, *(on + k)]
            value += [*(c * times), *(sign * times)]
            start.append(len(index))
            lower.append(row_lower)
            upper.append(row_upper)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = 2 * k, len(lower)
    lp.col_cost_ = np.r_[np.zeros(k), np.ones(k)]
    lp.col_lower_ = np.r_[np.zeros(k) if min_weights is None else np.asarray(min_weights, dtype=float), np.zeros(k)]
    lp.col_upper_ = np.r_[np.full(k, min(max_weight, infinity)), np.full(k, infinity)]
    lp.row_lower_, lp.row_upper_ = np.array(lower), np.array(upper)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = np.array(start), np.array(index), np.array(value, dtype=float)
    if integer:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * (2 * k)
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    solver.setOptionValue("threads", 1)
    solver.setOptionValue("time_limit", max(0.01, time_limit))
    solver.passModel(lp)
    solver.run()
    if solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        return None
    solution = np.maximum(0, np.array(solver.getSolution().col_value))
    if integer:
        solution = np.rint(solution)
    weights, slacks = solution[:k], solution[k:]
    excess = scaling * np.abs(flow - paths @ weights) - paths @ slacks
    if (excess > (1e-9 if integer else 1e-6) * np.maximum(1, flow)).any():
        return None
    return slacks.sum().item(), weights, slacks


def search(model, time_limit: float, start: list) -> tuple:
    """
    The heuristic, for `time_limit` seconds. `start`: at most k paths (lists of nodes of `model.G` without its source and sink) that cover all edges of
    positive flow. Returns `(value, paths, weights, slacks)` with k paths, or `None`.
    """
    end = time.perf_counter() + time_limit
    G, k, integer = model.G, model.k, model.weight_type == int
    terms = {e: (G.edges[e][model.flow_attr], 1) for e in G.edges if e not in model.edges_to_ignore}
    max_weight = model.path_weights_ub
    min_weight = model._get_subpath_constraints_min_weight(model.weight_type)
    ls = losslocalsearch.LossLocalSearch(G, G.source, G.sink, terms, max_weight=max_weight, integer=integer,
                                         constraints=losslocalsearch.constraints_of_model(model), min_weight=min_weight)
    ls.flow, ls.factor = ls.flow.astype(np.float64), ls.factor.astype(np.float64)
    counted = np.array([e in terms for e in ls.edges])
    scaling = np.array([model.edge_error_scaling.get(e, 1) if e in terms else 0 for e in ls.edges], dtype=np.float64)
    must, flow = counted & (ls.flow * scaling > 0), ls.flow[counted]
    ls.factor = scaling.copy()
    best, best_start, rounds = None, None, 0

    def lower_bounds(paths, weights):
        """The path of largest weight covering a constraint gets at least the minimum weight. `None` if some constraint is not covered."""
        if not ls.constraints:
            return None
        result = np.zeros(len(paths))
        covers = np.array([ls._covers([ls.position[e] for e in zip(path, path[1:])]) for path in paths])
        for j in range(len(ls.constraints)):
            covering = np.flatnonzero(covers[:, j])
            if not (result[covering] > 0).any():
                result[max(covering, key=lambda i: weights[i])] = ls.min_weight
        return result

    def evaluate(paths, weights):
        """The slacks of the linear program for the paths (lists of nodes with source and sink); a better solution is stored."""
        nonlocal best
        on = np.zeros((len(ls.edges), len(paths)), dtype=bool)
        for i, path in enumerate(paths):
            on[[ls.position[e] for e in zip(path, path[1:])], i] = True
        uncovered = must & ~on.any(axis=1)
        if uncovered.any():
            return uncovered, None
        bounds = lower_bounds(paths, weights)
        # (a time limit for the integer program only; at least a little time, so that the start is always evaluated)
        result = best_weights_and_slacks(on[counted], flow, scaling[counted], False, max_weight, min_weights=bounds)
        if result is None:
            return uncovered, None
        slack = on @ result[2]
        tight = counted & (slack > 1e-6) & (scaling * np.abs(ls.flow - on @ result[1]) > slack - 1e-6)
        if best is None or (np.ceil(result[0] - 1e-6) if integer else result[0]) < best[0] - 1e-9 * max(1, best[0]):
            if integer:
                result = best_weights_and_slacks(on[counted], flow, scaling[counted], True, max_weight, max(0.1, end - time.perf_counter()), bounds)
            if result is not None and (best is None or result[0] < best[0]):
                best = (result[0], [path[1:-1] for path in paths], *(x.tolist() for x in result[1:]))
        return uncovered, tight

    paths = [[G.source, *path, G.sink] for path in start]
    paths += [paths[0]] * (k - len(paths))
    evaluate(paths, [0] * k)
    current = None
    if ls.constraints:  # (the search needs a start that satisfies them)
        if best is None:
            return None
        current = (paths, best[2])
    while time.perf_counter() < end:
        _, paths, weights = ls.run(k, min(STEP, max(1e-3, end - time.perf_counter())), current)
        current, rounds = (paths, weights), rounds + 1
        uncovered, tight = evaluate(paths, weights)
        if tight is None:
            ls.factor[uncovered] *= FACTOR_UNCOVERED
        elif tight.any():
            ls.factor[tight] *= FACTOR_TIGHT
        ls.factor /= max(1e-300, ls.factor[counted].mean())
        if best is not None and best[0] <= 1e-9:
            break
    if best is None:
        return None
    number = int if integer else float
    model.solve_statistics["slack_local_search"]["rounds"] = rounds
    return number(best[0]), best[1], [number(w) for w in best[2]], [number(s) for s in best[3]]


def search_walks(model, time_limit: float, start: list = None) -> tuple:
    """
    `search` for the walks of `kMinPathErrorCycles`. Without a `start` (at most k walks), it begins with a cover of the edges, or, if none is found, with walks that may leave edges uncovered. Returns `(value, walks,
    weights, slacks)` with k walks, or `None`.
    """
    end = time.perf_counter() + time_limit
    G, k, integer = model.G, model.k, model.weight_type == int
    scaling = {e: model.edge_error_scaling.get(e, 1) for e in G.edges if e not in model.edges_to_ignore}
    ls = walklocalsearch.WalkLocalSearch(
        G, G.source, G.sink, {e: (G.edges[e][model.flow_attr], c) for e, c in scaling.items()}, model.edge_upper_bounds, max_weight=model.path_weights_ub,
        integer=integer, constraints=walklocalsearch.constraints_of_model(model), min_weight=model._get_subset_constraints_min_weight(model.weight_type))
    if any(G.edges[e][model.flow_attr] > 0 for e in scaling if e not in ls.position):
        return None
    flow, scaling = ls.flow, ls.factor.copy()
    must = flow * scaling > 0
    needed = np.zeros(ls.number, dtype=bool)
    needed[ls.chain_of[must]] = True
    best = None

    def lower_bounds(X, weights):
        """The walk of largest weight covering a constraint gets at least the minimum weight."""
        result = np.zeros(k)
        if ls.constraints:
            covers = ls._covers(X, np.full(k, np.inf))
            for j in range(len(ls.constraints)):
                covering = np.flatnonzero(covers[j])
                if not (result[covering] > 0).any():
                    result[max(covering, key=lambda i: weights[i])] = ls.min_weight
        return result

    def evaluate(X, weights):
        """As in `search`: the uncovered edges, and those that determine the slacks."""
        nonlocal best
        times = ls._explained(X)
        uncovered = must & ~times.any(axis=1)
        if uncovered.any():
            return uncovered, None
        bounds = lower_bounds(X, weights)
        result = best_weights_and_slacks(times, flow, scaling, False, model.path_weights_ub, min_weights=bounds)
        if result is None:
            return uncovered, None
        slack = times @ result[2]
        tight = (slack > 1e-6) & (scaling * np.abs(flow - times @ result[1]) > slack - 1e-6)
        if best is None or (np.ceil(result[0] - 1e-6) if integer else result[0]) < best[0] - 1e-9 * max(1, best[0]):
            if integer:
                result = best_weights_and_slacks(times, flow, scaling, True, model.path_weights_ub, max(0.1, end - time.perf_counter()), bounds)
            if result is not None and (best is None or result[0] < best[0]):
                best = (result[0], X.copy(), *result[1:])
        return uncovered, tight

    if start:
        X = np.stack([ls.multiplicities([G.source, *walk, G.sink]) for walk in start + [start[0]] * (k - len(start))], axis=1)
        if (X > ls.limit[:, None]).any() or not ls._satisfied(X, np.full(k, np.inf)):
            return None
        evaluate(X, np.zeros(k))
        weights = np.zeros(k) if best is None else best[2].copy()
    else:
        X, weights = None if ls.constraints else ls.cover(k, needed, end), np.zeros(k)
        if X is None:
            first = ls._first_solution(k, end)
            if first is None:
                return None
            X, weights = first
        evaluate(X, weights)
    if not ls._satisfied(X, weights):
        weights = np.maximum(weights, lower_bounds(X, weights))
    rounds, last, last_improvement = 0, best, 0
    if best is not None:  # (from now on, every positive flow stays covered)
        ls.must = needed
    while time.perf_counter() < end and (best is None or best[0] > 1e-9):
        rounds += 1
        step_end = min(end, time.perf_counter() + STEP_WALKS)
        residual = flow - ls._explained(X) @ weights
        cost = ls.cost(residual)
        new_cost = ls._descend(X, weights, residual, cost, step_end)
        if new_cost >= cost - ls._tolerance(cost):  # (a local optimum also for the new factors)
            Y, new_weights, new_residual = X.copy(), weights.copy(), residual.copy()
            if ls._kick(Y, new_weights, new_residual, step_end) and ls._descend(Y, new_weights, new_residual, ls.cost(new_residual), step_end) <= cost:
                X, weights = Y, new_weights
        uncovered, tight = evaluate(X, weights)
        if tight is None:
            ls.factor[uncovered] *= FACTOR_UNCOVERED
        else:
            ls.must = needed
            ls.factor[tight] *= FACTOR_TIGHT
        ls.factor /= max(1e-300, ls.factor.mean())
        if best is not last:
            last, last_improvement = best, rounds
        elif best is not None and rounds - last_improvement >= STAGNATION_ROUNDS:
            break
    if best is None:
        return None
    number = int if integer else float
    model.solve_statistics["slack_local_search"]["rounds"] = rounds
    return number(best[0]), [ls.walk(x)[1:-1] for x in best[1].T], [number(w) for w in best[2]], [number(s) for s in best[3]]


def init_options(model):
    """Reads the options and decides whether the search applies (`solve_statistics["slack_local_search_decision"]`)."""
    from flowpaths.utils import optimizationmode
    optimization_options = model.optimization_options
    on = optimization_options.get("optimize_with_slack_local_search", None)
    if on is not None and not isinstance(on, bool):
        utils.logger.error(f"{__name__}: optimize_with_slack_local_search must be None, True or False, not {on!r}")
        raise ValueError(f"optimize_with_slack_local_search must be None, True or False, not {on!r}")
    times = {"slack_local_search_start_time": optimization_options.get("slack_local_search_start_time", model.slack_local_search_start_time),
             "slack_local_search_time_limit": optimization_options.get("slack_local_search_time_limit", model.slack_local_search_time_limit)}
    for key, value in times.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
            utils.logger.error(f"{__name__}: {key} must be a non-negative number, not {value!r}")
            raise ValueError(f"{key} must be a non-negative number, not {value!r}")
        setattr(model, key, value)
    if on is None:
        solver = model.solver_options.get("external_solver", solverwrapper.SolverWrapper.external_solver)
        # (mode "auto": only with one thread, because with 4 threads it was not faster, and not on graphs with cycles)
        on = (solver, model.weight_type) in type(model).slack_local_search_default and (
            model.solver_options.get("threads", solverwrapper.SolverWrapper.threads) == 1 and not model.slack_local_search_on_walks
            or optimizationmode.effective_mode(optimization_options, model.solver_options) == "extended")
    if not on:
        reason = "off"
    elif not model.slack_local_search_on_walks and (model.solution_weights_superset is not None or model.external_safe_paths):
        reason = "off: given weights or external safe paths"
    elif not model.slack_local_search_on_walks and model.num_input_subpath_constraints > 0 and model.G.number_of_edges() > losslocalsearch.MAX_EDGES_WITH_CONSTRAINTS:
        reason = "off: subpath constraints and a large graph"
    elif len(model.additional_edges) > 0 or len(getattr(model, "path_length_factors", ())) > 0:
        reason = "off: additional edges or path length factors"
    elif model.slack_local_search_on_walks and _has_other_trusted_edges(model):
        reason = "off: trusted edges without flow"
    elif optimization_options.get("objective_cutoff") is not None or model.solver_options.get("objective_cutoff") is not None:
        reason = "off: an objective cutoff is given"
    else:
        reason = "on"
    model.solve_statistics["slack_local_search_decision"] = reason
    model._slack_local_search_is_on = reason == "on"


def _has_other_trusted_edges(model) -> bool:
    """Whether some trusted edge is not in every solution (by its flow or a constraint)."""
    covered = {e for e in model.trusted_edges_for_safety if model.G.edges[e][model.flow_attr] > 0 and e not in model.edges_to_ignore}
    if model.subset_constraints_coverage == 1:
        covered.update(e for constraint in model.subset_constraints for e in constraint)
    return not covered.issuperset(model.optimization_options.get("trusted_edges_for_safety") or ())


def _cover(model, time_limit: float) -> list:
    """Paths of `model.G` that cover all edges of positive flow and all subpath constraints, as few as possible, or `None`."""
    ignored = model.edges_to_ignore | model.G.get_zero_flow_edges(model.flow_attr)
    constraints = [constraint for constraint in model.subpath_constraints[:model.num_input_subpath_constraints] if len(constraint) > 0]
    if len(constraints) == 0:
        return model.G.get_min_edge_cover_paths(edges_to_ignore=list(ignored))
    from flowpaths.minpathcover import MinPathCover
    source, sink = model.G.source, model.G.sink
    G = nx.DiGraph()
    G.add_edges_from((u, v, data) for u, v, data in model.G.edges(data=True) if u != source and v != sink)
    cover = MinPathCover(
        G, elements_to_ignore=[e for e in ignored if e in G.edges], subpath_constraints=constraints,
        additional_starts=[v for v in model.G.successors(source) if G.in_degree(v) > 0],
        additional_ends=[v for v in model.G.predecessors(sink) if G.out_degree(v) > 0],
        subpath_constraints_coverage=model.subpath_constraints_coverage, subpath_constraints_coverage_length=model.subpath_constraints_coverage_length,
        length_attr=model.length_attr, solver_options={**model.solver_options, "threads": 1, "time_limit": max(0.05, time_limit)})
    return cover.get_solution()["paths"] if cover.solve() else None


def solve(model, solve_model) -> bool:
    """Solves `model` with the search, see the module documentation. `solve_model()` solves it with its solver."""
    from flowpaths.utils import cpsatbackend, warmstart
    model._slack_local_search_is_on = False  # (once)
    start_time = time.perf_counter()
    time_limit = float(model.solver.time_limit)
    phase = model.solve_statistics["slack_local_search"] = {}
    walks, use = model.slack_local_search_on_walks, model.slack_local_search_use
    solved, first_solve = False, model.slack_local_search_start_time > 0 or not walks
    if first_solve:
        model.solver.set_time_limit(max(1e-3, min(model.slack_local_search_start_time, 0.1 * time_limit)))
        solved = solve_model()
    phase["first_solve_time"] = time.perf_counter() - start_time
    remaining = time_limit - phase["first_solve_time"]
    if solved or (first_solve and model.solver.get_model_status() != "kTimeLimit") or remaining <= 0.1:
        model.solver.set_time_limit(time_limit)
        return solved if first_solve else solve_model()
    known = None
    try:
        phase["incumbent_objective"] = model.get_incumbent_objective_value() if model.has_incumbent_solution() else None
        if model.has_incumbent_solution():
            start = model.get_incumbent_solution_walks() if walks else model.get_incumbent_solution_paths()
            start = [path for path in start if len(path) > 0]
        elif walks:
            start = []
        else:
            start = _cover(model, min(model.slack_local_search_time_limit, 0.1 * remaining)) or []
        if walks or 0 < len(start) <= model.k:
            known = (search_walks if walks else search)(model, min(model.slack_local_search_time_limit, 0.1 * remaining), start)
    except Exception as e:  # a heuristic only
        utils.logger.warning(f"{__name__}: the search failed: {e}")
        phase["error"] = f"{type(e).__name__}: {e}"
    phase["search_time"] = time.perf_counter() - start_time - phase["first_solve_time"]
    phase["search_objective"] = None if known is None else known[0]
    refute = known is not None and model.weight_type == int and use == "refutation"
    if known is not None:
        if model.weight_type == int and known[0] == 0:
            return _install(model, known, None)
        if refute:
            cutoff = known[0] - 0.5
        else:  # (a solution on the grid of CP-SAT may be slightly worse, see objective_error_limit)
            cutoff = known[0] + 1e-5 * max(1, known[0]) + 2 * cpsatbackend.real_step(model.solver_options) * model.k
        if use != "start":
            if model.solver.external_solver == "gurobi":
                model.solver.solver.reset()  # (its incumbent may be worse than the cutoff)
            model.solver.set_objective_cutoff(cutoff)
        if walks and not refute:
            phase["start_set"] = warmstart.set_mip_start_from_walks(model, known[1], known[2], known[3])
        elif not refute:
            phase["start_set"] = warmstart.set_mip_start_from_smaller_solution(model, known[1], known[2])
    phase["refutation"] = refute
    model.solver.set_time_limit(max(1e-3, time_limit - (time.perf_counter() - start_time)))
    solved = solve_model()
    model.solve_statistics["optimizations_applied"].add("optimize_with_slack_local_search")
    if known is not None and not solved:
        status = model.solver.get_model_status()
        if refute and status == "kInfeasible":
            solved = _install(model, known, None)
        elif status != "kInfeasible" and (not model.has_incumbent_solution() or model.get_incumbent_objective_value() > known[0] + 1e-6 * max(1, known[0])):
            _install(model, known, status)
    phase["total_time"] = time.perf_counter() - start_time
    return solved


def _install(model, known: tuple, status: str) -> bool:
    """`known` becomes the solution of the model, if it is optimal (`status` is `None`), or its incumbent, if the solver stopped with `status`."""
    from flowpaths.utils import exactflow, warmstart
    value, paths, weights, slacks = known
    if model.slack_local_search_on_walks:
        model.path_slacks_vars = dict(enumerate(slacks))
        model._install_walks(paths, weights, value, status)
        model.solve_statistics["slack_local_search"]["known_solution_proven_optimal"] = status is None
        model.solve_statistics["model_status"] = "kOptimal" if status is None else status
        return model._is_solved
    edges_of_paths = warmstart._start_paths_edges(model, paths)
    model._solution = None
    model._install_exact_flow_certificate(paths, weights, {})
    model.path_slacks_vars = dict(enumerate(slacks))
    exactflow.install_solver(model, value)
    model._is_solved = status is None
    if status is not None:
        model.external_solution_paths = None
        model.solver = exactflow.StoppedSolver(model.solver, status)
        model._model_edge_vars = {(u, v, i): 0 for (u, v) in model.G_model.edges() for i in range(model.k)}
        for i, edges in enumerate(edges_of_paths):
            model._model_edge_vars.update({(u, v, i): 1 for (u, v) in edges})
        model._store_incumbent_solution()
    model.solve_statistics["slack_local_search"]["known_solution_proven_optimal"] = status is None
    model.solve_statistics[f"milp_solver_status_for_num_paths_{model.k}"] = "kOptimal" if status is None else status
    return model._is_solved

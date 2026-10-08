"""
MIP starts for a model with k paths from a solution with fewer paths (used by `NumPathsOptimization`).

A solution with k' < k paths of `kMinPathError` or `kLeastAbsErrors` (and of the other models on DAGs whose
objective does not change when adding a path of weight 0) gives a feasible solution with k paths, with the same
objective value: add k - k' copies of one of its paths, with weight 0 (and slack 0). Passing it to the solver as a
MIP start gives the solver an incumbent from the beginning.

The safety optimizations fix some paths of the (M)ILP (layers) to contain a safe path or sequence, and fix to 0 the
edges that such paths cannot use. The fixed layers are the same for k' and k (the safe sequences and their antichain do
not depend on k), but to be safe, the paths of the start are assigned to layers satisfying these fixings: every fixed
layer gets a path containing all edges fixed to 1 and no edge fixed to 0 in this layer. If this is not possible, no
start is given.
"""

import flowpaths.utils as utils


def _start_paths_edges(model, paths: list) -> list:
    # The edges of the source-to-sink paths of the model graph (on which the variables are defined: model.G, or its
    # contraction model.G_model) for the given paths (lists of nodes of model.G, without source and sink)
    G = model.G
    G_model = getattr(model, "G_model", G)
    result = []
    for path in paths:
        if len(path) == 0:
            return None
        nodes = [G.source] + list(path) + [G.sink]
        edges = list(zip(nodes[:-1], nodes[1:]))
        if not all(G.has_edge(u, v) for u, v in edges):
            return None
        if G_model is not G:
            nodes = model.contraction.contract_path(nodes)
            edges = list(zip(nodes[:-1], nodes[1:]))
            if len(edges) == 0 or not all(G_model.has_edge(u, v) for u, v in edges):
                return None
        result.append(edges)
    return result


def set_mip_start_from_smaller_solution(model, paths: list, weights: list, slacks: list = None) -> bool:
    """
    Passes to the solver of `model` (a model on a DAG, see `AbstractPathModelDAG`, with `model.k >= len(paths)`) a MIP
    start made of the given paths (lists of nodes of `model.G`, without its global source and sink), with the given
    weights (and slacks, for `kMinPathError`), plus copies of the first path with weight 0 (and slack 0). The values of
    the other variables are completed by the solver.

    Returns `True` if a start was set.
    """
    import flowpaths.abstractpathmodeldag as pathmodel
    import flowpaths.utils.solverwrapper as sw

    if not isinstance(model, pathmodel.AbstractPathModelDAG):
        return False
    solver = getattr(model, "solver", None)
    if not isinstance(solver, sw.SolverWrapper) or model.is_solved():
        return False
    # With given weights, the layers are not interchangeable
    if getattr(model, "given_weights", None) is not None:
        return False
    if len(paths) == 0 or len(paths) > model.k or len(weights) != len(paths):
        return False
    if slacks is not None and len(slacks) != len(paths):
        return False

    paths_edges = _start_paths_edges(model, paths)
    if paths_edges is None:
        return False
    zero = 0
    candidates = [(set(edges), weights[i], slacks[i] if slacks is not None else zero) for i, edges in enumerate(paths_edges)]
    candidates += [(set(paths_edges[0]), zero, zero) for _ in range(model.k - len(paths))]

    # The fixings of every layer
    ones = [set() for _ in range(model.k)]
    zeros = [set() for _ in range(model.k)]
    for (u, v, i) in getattr(model, "edges_set_to_one", {}):
        ones[i].add((u, v))
    for (u, v, i) in getattr(model, "edges_set_to_zero", {}):
        zeros[i].add((u, v))

    # Assign the candidates to the layers: first the fixed layers, then the free ones
    assignment = [None] * model.k
    used = [False] * len(candidates)
    fixed_layers = [i for i in range(model.k) if ones[i] or zeros[i]]
    free_layers = [i for i in range(model.k) if not (ones[i] or zeros[i])]
    for i in fixed_layers:
        for c, (edges, _, _) in enumerate(candidates):
            if not used[c] and ones[i] <= edges and not (zeros[i] & edges):
                assignment[i] = c
                used[c] = True
                break
        if assignment[i] is None:
            utils.logger.debug(f"{__name__}: no path of the start satisfies the fixings of layer {i}; no MIP start")
            return False
    remaining = [c for c in range(len(candidates)) if not used[c]]
    for i, c in zip(free_layers, remaining):
        assignment[i] = c

    start_values = dict()
    edges_of_graph = list(getattr(model, "G_model", model.G).edges())
    has_pi = len(getattr(model, "pi_vars", {}) or {}) > 0
    has_gamma = len(getattr(model, "gamma_vars", {}) or {}) > 0 and len(getattr(model, "path_length_factors", []) or []) == 0
    has_weights = len(getattr(model, "path_weights_vars", {}) or {}) > 0
    has_slacks = slacks is not None and len(getattr(model, "path_slacks_vars", {}) or {}) > 0
    for i in range(model.k):
        edges, weight, slack = candidates[assignment[i]]
        for (u, v) in edges_of_graph:
            x = 1 if (u, v) in edges else 0
            start_values[model.edge_vars[(u, v, i)]] = x
            if has_pi and (u, v, i) in model.pi_vars:
                start_values[model.pi_vars[(u, v, i)]] = weight * x
            if has_gamma and has_slacks and (u, v, i) in model.gamma_vars:
                start_values[model.gamma_vars[(u, v, i)]] = slack * x
        if has_weights:
            start_values[model.path_weights_vars[i]] = weight
        if getattr(model, "coverage_decay_vars", None):
            # the decayed products w_i g_i(e) x(e, i) of kMinPathError(coverage_decay=...) (see utils/coveragedecay.py)
            from flowpaths.utils import coveragedecay
            start_values.update(coveragedecay.start_values(model, i, edges, weight))
        if has_slacks:
            start_values[model.path_slacks_vars[i]] = slack

    solver.set_start_values(start_values)
    model.solve_statistics["optimizations_applied"].add("optimize_with_mip_start_from_previous_k")
    utils.logger.debug(f"{__name__}: set a MIP start with {len(paths)} paths (+ {model.k - len(paths)} of weight 0) for k = {model.k}")
    return True


def set_mip_start_from_previous_model(previous_model, model) -> bool:
    """Passes to `model` (with k paths) the solution of `previous_model` (the same model with fewer paths, solved) as
    a MIP start (see `set_mip_start_from_smaller_solution`). Returns `True` if a start was set."""
    if previous_model is None or not previous_model.is_solved():
        return False
    try:
        solution = previous_model.get_solution(remove_empty_paths=False)
    except TypeError:
        return False
    if not isinstance(solution, dict) or "paths" not in solution or "weights" not in solution:
        return False
    paths = solution.get("_paths_internal", solution["paths"])
    return set_mip_start_from_smaller_solution(model, paths, solution["weights"], solution.get("slacks", None))

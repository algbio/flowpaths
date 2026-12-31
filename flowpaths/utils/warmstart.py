"""
MIP starts for a model with k paths from a solution with at most k paths.

A solution with k' <= k paths of `kLeastAbsErrors` (and of the other models on DAGs whose objective does not change when
adding a path of weight 0) gives a feasible solution with k paths with the same objective value: add k - k' copies of
one of its paths, with weight 0. Passing it to the solver as a MIP start gives the solver an incumbent from the
beginning (it does not change the optimum).

The safety optimizations fix some paths of the (M)ILP (layers) to contain a safe path or sequence, and fix to 0 the
edges that such paths cannot use. The paths of the start are assigned to layers satisfying these fixings: every fixed
layer gets a path containing all edges fixed to 1 and no edge fixed to 0 in this layer. If this is not possible, no
start is given.
"""

import flowpaths.utils as utils
from flowpaths.utils import conditionalanchors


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


def set_mip_start_from_smaller_solution(model, paths: list, weights: list) -> bool:
    """
    Passes to the solver of `model` (a model on a DAG with path weights, see `AbstractPathModelDAG`, with
    `model.k >= len(paths)`) a MIP start made of the given paths (lists of nodes of `model.G`, without its global source
    and sink), with the given weights, plus copies of the first path with weight 0. The values of the other variables
    are completed by the solver.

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

    paths_edges = _start_paths_edges(model, paths)
    if paths_edges is None:
        return False
    candidates = [(set(edges), weights[i]) for i, edges in enumerate(paths_edges)]
    candidates += [(set(paths_edges[0]), 0) for _ in range(model.k - len(paths))]

    # The fixings of every layer
    ones = [set() for _ in range(model.k)]
    zeros = [set() for _ in range(model.k)]
    for (u, v, i) in getattr(model, "edges_set_to_one", {}):
        ones[i].add((u, v))
    for (u, v, i) in getattr(model, "edges_set_to_zero", {}):
        zeros[i].add((u, v))

    # With the order rules on the weights (flowpaths/utils/weightorder.py), a fixed layer gets the heaviest path containing
    # its safe list, and the free layers the other paths by non-increasing weight
    if getattr(model, "_weight_order_rules_applied", False):
        candidates.sort(key=lambda candidate: -candidate[1])

    # Assign the candidates to the layers: first the fixed layers, then the free ones
    assignment = [None] * model.k
    used = [False] * len(candidates)
    fixed_layers = [i for i in range(model.k) if ones[i] or zeros[i]]
    free_layers = [i for i in range(model.k) if not (ones[i] or zeros[i])]
    for i in fixed_layers:
        for c, (edges, _) in enumerate(candidates):
            if not used[c] and ones[i] <= edges and not (zeros[i] & edges):
                assignment[i] = c
                used[c] = True
                break
        if assignment[i] is None:
            utils.logger.debug(f"{__name__}: no path of the start satisfies the fixings of layer {i}; no MIP start")
            return False
    # (the layer of a conditional anchor gets a path that uses its edge, if there is one, see flowpaths/utils/conditionalanchors.py)
    for i, e in conditionalanchors.required_edges(model, [edges for edges, _ in candidates]).items():
        assignment[i] = next((c for c, (edges, _) in enumerate(candidates) if not used[c] and e in edges), None)
        if assignment[i] is not None:
            used[assignment[i]] = True
    remaining = [c for c in range(len(candidates)) if not used[c]]
    for i, c in zip([i for i in free_layers if assignment[i] is None], remaining):
        assignment[i] = c

    start_values = dict()
    edges_of_graph = list(getattr(model, "G_model", model.G).edges())
    pi_vars = getattr(model, "_model_pi_vars", {}) or {}
    has_weights = len(getattr(model, "path_weights_vars", {}) or {}) > 0
    for i in range(model.k):
        edges, weight = candidates[assignment[i]]
        for (u, v) in edges_of_graph:
            x = 1 if (u, v) in edges else 0
            start_values[model._model_edge_vars[(u, v, i)]] = x
            if (u, v, i) in pi_vars:
                start_values[pi_vars[(u, v, i)]] = weight * x
        if has_weights:
            start_values[model.path_weights_vars[i]] = weight

    solver.set_start_values(start_values)
    utils.logger.debug(f"{__name__}: set a MIP start with {len(paths)} paths (+ {model.k - len(paths)} of weight 0) for k = {model.k}")
    return True


def _assign_to_layers(k: int, candidates: list, fits) -> list:
    """
    An assignment of the `k` layers to different elements of `candidates` (at least `k`), as a list of positions, such that `fits(layer,
    candidate)` holds for every layer (a bipartite matching, by augmenting paths), or `None`.
    """
    layer_of = {}

    def augment(layer, visited):
        for c, candidate in enumerate(candidates):
            if c not in visited and fits(layer, candidate):
                visited.add(c)
                if c not in layer_of or augment(layer_of[c], visited):
                    layer_of[c] = layer
                    return True
        return False

    if not all(augment(layer, set()) for layer in range(k)):
        return None
    result = [None] * k
    for c, layer in layer_of.items():
        result[layer] = c
    return result


def walks_edge_counts(model, walks: list) -> list:
    """
    For every walk (a list of nodes of `model.G`, without its global source and sink), how many times it uses the edges of `model.G_model`, as a `Counter`; or
    `None` if some walk is empty or is not a walk of the graph.
    """
    from collections import Counter
    result = []
    for walk in walks:
        nodes = [model.G.source, *walk, model.G.sink]
        counts = Counter(zip(nodes, nodes[1:]))
        if len(walk) == 0 or not all(model.G.has_edge(*e) for e in counts):
            return None
        # (a walk uses all edges of an expansion equally often; `contract_path()` would lose the repetitions of a loop of the contracted graph)
        result.append(Counter({e: counts[first] for e in model.G_model.edges() if (first := model.contraction.get_expansion(e)[0]) in counts}))
    return result


def set_mip_start_from_walks(model, walks: list, weights: list, slacks: list = None) -> bool:
    """
    The same for a model on graphs with cycles (see `AbstractWalkModelDiGraph`) with walk weights (and `slacks`, in `kMinPathErrorCycles`): passes
    to the solver the given walks (at most `model.k` lists of nodes of `model.G`, without its global source and sink) with their weights,
    plus copies of the first walk of weight 0. Returns `True` if a start was set.
    """
    from collections import Counter, deque
    import flowpaths.utils.solverwrapper as sw

    k = model.k
    if not isinstance(getattr(model, "solver", None), sw.SolverWrapper) or model.is_solved():
        return False
    if not 0 < len(walks) <= k or len(weights) != len(walks):
        return False
    walks_counts = walks_edge_counts(model, walks)
    if walks_counts is None:
        return False
    slacks = [0] * len(walks) if slacks is None else slacks
    candidates = [(counts, weight, slack) for counts, weight, slack in zip(walks_counts, weights, slacks)]
    candidates += [(candidates[0][0], 0, 0)] * (k - len(candidates))

    # The fixings of the layers by the safety optimizations (see `_apply_safety_optimizations()` of the model)
    fixed = [Counter() for _ in range(k)]
    if model.optimize_with_safe_sequences and not (
            model.optimize_with_safety_as_subset_constraints or model.optimize_with_max_safe_antichain_as_subset_constraints):
        for i, walk in enumerate((getattr(model, "walks_to_fix", None) or [])[:k]):
            fixed[i] = Counter(walk)
    zeros = [set() for _ in range(k)]
    for (u, v, i) in getattr(model, "edges_set_to_zero", {}):
        zeros[i].add((u, v))
    required = conditionalanchors.required_edges(model, [candidate[0] for candidate in candidates])
    assignment = _assign_to_layers(k, candidates, lambda i, candidate: (i not in required or required[i] in candidate[0]) and all(
        candidate[0][e] >= m for e, m in fixed[i].items()) and not any(e in candidate[0] for e in zeros[i]))
    if assignment is None:
        utils.logger.debug(f"{__name__}: the walks of the start do not satisfy the fixings of the layers; no MIP start")
        return False

    G = model.G_model
    start = {}
    products = [(getattr(model, "_model_pi_vars", None) or {}, 1), (getattr(model, "_model_gamma_vars", None) or {}, 2)]
    for i in range(k):
        candidate = candidates[assignment[i]]
        counts = candidate[0]
        # The tree of the selected edges, which certifies that the walk is connected
        distance, selected, queue = {G.source: 1}, set(), deque([G.source])
        while queue:
            u = queue.popleft()
            for v in G.successors(u):
                if counts[(u, v)] > 0 and v not in distance:
                    distance[v] = distance[u] + 1
                    selected.add((u, v))
                    queue.append(v)
        for v in G.nodes():
            start[model.distance_vars[(v, i)]] = distance.get(v, 0)
        for (u, v) in G.edges():
            multiplicity = counts[(u, v)]
            start[model._model_edge_vars[(u, v, i)]] = multiplicity
            start[model._model_edge_selected_vars[(u, v, i)]] = int((u, v) in selected)
            for variables, position in products:
                if (u, v, i) in variables:
                    start[variables[(u, v, i)]] = candidate[position] * multiplicity
        start[model.path_weights_vars[i]] = candidate[1]
        if getattr(model, "path_slacks_vars", None):
            start[model.path_slacks_vars[i]] = candidate[2]
        if len(model.subset_vars) > 0:
            for (u, v) in G.edges():
                start[model._model_edge_used_vars[(u, v, i)]] = min(1, counts[(u, v)])
            for j in range(len(model.subset_constraints)):
                terms, required = model._get_subset_constraint_terms(j)
                covered = sum(coefficient for e, coefficient in terms if counts[e] > 0) >= required - 1e-9
                if covered and j < model.num_input_subset_constraints:
                    covered = candidate[1] >= model._get_subset_constraints_min_weight(model.weight_type)
                start[model.subset_vars[(i, j)]] = int(covered)
    model.solver.set_start_values(start)
    return True

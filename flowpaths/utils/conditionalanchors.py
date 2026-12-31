r"""
Conditional anchors, the option `optimize_with_conditional_anchors` of `kLeastAbsErrors`, `kLeastSquares`, `kLeastAbsErrorsCycles` and `kLeastSquaresCycles`.

The safety optimizations fix pairwise-incompatible safe lists $L_0, \dots, L_{p-1}$ to the layers $0, \dots, p-1$; for this, every
solution must use the trusted edges behind them. The other layers (the *free* ones) are interchangeable. An edge that is not trusted
can still break this symmetry: *if* some path uses it, this path can be the one of a chosen layer.

**Rule.** Let $e_1, \dots, e_r$ be edges of the graph, $r \leq k - p$, such that no source-to-sink path contains two of them, or one of them and one of
the lists $L_i$. For all $j$, and all free layers $l \neq p + j - 1$, add $x_{e_j, l} \leq x_{e_j, p + j - 1}$.

**It keeps every solution, up to the order of the free paths.** Take a solution that satisfies the fixing. The paths of the layers $0, \dots, p-1$
contain the lists $L_i$, so they use no $e_j$. For every $e_j$ that is used, choose a path that uses it. These paths are different, since
no path contains two of the edges, and they are free. Give them the layers $p + j - 1$, and the other free paths the other free layers, in
any order. If $e_j$ is used, the right side is 1; otherwise the left side is 0. ∎

**Walks (graphs with cycles).** The same proof holds with "walk" for "path", where a walk uses $e$ if it traverses it at least once. If $e_j$ is in a strongly
connected component, $x_{e_j, l}$ is an integer in $\{0, \dots, u\}$, and the row is $x_{e_j, l} \leq u \, x_{e_j, p + j - 1}$.

No bound on the objective and no trusted edge is needed. All other constraints must be symmetric in the free layers.

*Choice of the edges:* an antichain of the edges that are in no corridor of the lists $L_i$, with the most edges, where an edge counts more if the nearest
flow (see `flowtrust.py`) uses it, and then by the number of edges that all paths through it contain.

A start for the solver must have its free paths in an order that satisfies the rows, see `required_edges()` and `warmstart.py`.
"""

from .logging import logger
from . import solverwrapper as sw

OPTION = "optimize_with_conditional_anchors"


def is_on(model) -> bool:
    value = model.optimization_options.get("optimize_with_conditional_anchors", None)
    if value is None:
        return model.solver_options.get("external_solver", sw.SolverWrapper.external_solver) in type(model).conditional_anchors_default_solvers
    if not isinstance(value, bool):
        logger.error(f"{__name__}: {OPTION} must be None, True or False, not {value!r}")
        raise ValueError(f"{OPTION} must be None, True or False, not {value!r}")
    return value


def _on_paths(model) -> bool:
    from flowpaths import abstractpathmodeldag
    return isinstance(model, abstractpathmodeldag.AbstractPathModelDAG)


def _fixed_lists(model):
    """The safe lists fixed to the first layers, or `None` if the rows cannot be added to this model."""
    if _on_paths(model):
        if model.given_weights is not None or model.allow_empty_paths or not model.optimize_with_safe_zero_edges \
                or model.optimize_with_safety_as_subpath_constraints or model.optimize_with_symmetry_breaking_lexicographic_paths:
            return None
        return getattr(model, "paths_to_fix", None) or []
    if model.optimization_options.get("allow_empty_walks") or not model.optimize_with_safe_sequences_fix_zero_edges or not model.optimize_with_safe_sequences \
            or model.optimize_with_safety_as_subset_constraints or model.optimize_with_max_safe_antichain_as_subset_constraints:
        return None
    return getattr(model, "walks_to_fix", None) or []


def choose(model, lists: list) -> list:
    """The edges $e_1, \\dots, e_r$ (edges of the model graph), for the layers after those of the fixed `lists`."""
    from .weightorder import _Anchors
    G, p = model.G_model, len(lists)
    edges = [e for e in G.edges() if all((*e, i) in model.edges_set_to_zero for i in range(p))] if p < model.k else []
    if len(edges) == 0:
        return []
    analysis = getattr(model, "_flow_trust_analysis", None) or None

    def is_used(e):
        if analysis is None:
            return True
        return analysis.network.flow[analysis.network.arc_of_edge[model.contraction.get_expansion(e)[0]]] > 0

    anchors = _Anchors(G, [])
    through = dict(zip(anchors.edges, anchors.through))
    big = G.number_of_edges() + 1
    weights = {e: through[e].bit_count() + big * (1 + big * is_used(e)) for e in edges}
    if _on_paths(model):
        _, antichain = G.compute_max_edge_antichain(get_antichain=True, weight_function=weights)
        antichain = [e for e in antichain if e in weights]
    else:
        # (pairwise incomparable in the condensation, so at most one edge of every strongly connected component)
        antichain = [e for (e,) in G.get_longest_incompatible_sequences_with_parallel_edges([[e] for e in edges], sequence_lengths=[weights[e] for e in edges])]
    return sorted(antichain, key=lambda e: -weights[e])[:model.k - p]


def apply(model):
    """Adds the rows, after the safety optimizations. The model must have no other rows that order the free layers."""
    model.conditional_anchors = {}  # {layer: edge}
    if not is_on(model):
        return
    lists = _fixed_lists(model)
    if lists is None:
        return
    k, p, x = model.k, len(lists), model._model_edge_vars
    upper_bounds = {} if _on_paths(model) else model.edge_upper_bounds_model
    model.conditional_anchors = dict(enumerate(choose(model, lists), p))
    for j, e in model.conditional_anchors.items():
        upper_bound = upper_bounds.get(e, 1)
        for l in range(p, k):
            if l != j:
                model.solver.add_constraint(x[(*e, l)] <= (x[(*e, j)] if upper_bound == 1 else upper_bound * x[(*e, j)]), name=f"conditional_anchor_{j}_{l}")
    model.solve_statistics["conditional_anchors"] = len(model.conditional_anchors)
    if len(model.conditional_anchors) > 0:
        model.solve_statistics["optimizations_applied"].add(OPTION)


def required_edges(model, candidates: list) -> dict:
    """For a start of the solver: `{layer: edge}`, the layers that must get one of the `candidates` (sets of edges) with this edge, since some of them use it."""
    return {layer: e for layer, e in getattr(model, "conditional_anchors", {}).items() if any(e in edges for edges in candidates)}

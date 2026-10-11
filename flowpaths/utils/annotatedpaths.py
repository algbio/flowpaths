"""
Annotation-aware decomposition (research option; flowpaths-paper notes/51).

Given a set A of *annotated paths* (for example, the annotated transcripts of a gene mapped onto its intron graph), each
with its own weight variable w_a >= 0 (one continuous variable each, no path variables), and k *free* (novel) paths as
usual, the explained flow of an edge e is

    f^(e) = sum_{a in A, e in a} w_a + sum_{i < k} w_i x_{e,i},

and the model's usual error is taken on f - f^ (kLeastAbsErrors: sum_e |f(e) - f^(e)|; kMinPathError: each annotated
path also has its own slack rho_a >= 0, and |f(e) - f^(e)| <= sum_{i: e in P_i} rho_i + sum_{a: e in a} rho_a).
Novelty costs, on the free paths only:

- `novel_path_penalty` (lambda): every free path of positive weight adds lambda to the objective (a binary "used"
  variable per free path: w_i <= W used_i);
- `novel_path_min_relative_weight` (rho): a used free path has weight >= rho * F, where F is the total flow (the sum of
  the flow values out of the sources of the graph);
- the number k of free paths may be 0; `NumPathsOptimization` iterates over it (`min_num_paths=0`).

The subpath constraints that are contained in some annotated path are considered explained by the annotation and are
dropped (with `annotated_paths_cover_constraints=True`, the default); the others must be covered by the free paths.
With `annotated_paths_cover_constraints="weight"`, a dropped constraint must moreover be explained by the annotated paths
containing it: their total weight is at least `annotated_constraints_min_weight` (linear; like the assignment of a
read to the annotated transcripts compatible with it).

This changes the problem by design (opt-in). Many optimizations of the library assume that the k paths alone explain the
flow (safety of every kind, flow-based lower bounds, objective-bound trusted edges, the exact-flow certificate, the
component split, R_agg, the greedy and other heuristic starts, ...). With annotated paths, only the optimizations of
`SOUND_OPTIONS` (audited in notes/51) keep their value; every other optimization option is switched off.
"""

import flowpaths.utils as utils

# The optimizations that stay sound with the annotated term (audit in flowpaths-paper notes/51, section 2):
# - weight-order symmetry breaking: the free paths stay interchangeable (with their weights, "used" variables);
# - unitig contraction: an annotated path is a source-sink path, so it uses either a whole chain or none of it, and the
#   annotated term is the same on every edge attached to a model edge (checked in `model_edge_terms`);
# - gap filling of subpath constraints with a unique bridge: a property of the graph and of the constraints only.
SOUND_OPTIONS = {
    "optimize_with_symmetry_breaking_weight_order",
    "optimize_with_unitig_contraction",
    "optimize_with_constraint_gap_filling",
    # notes/52: the safety of the free paths. The trusted edges in annotated mode are (i) the edges of the remaining
    # subpath constraints (not contained in an annotated path; with full coverage every one lies in a free path) and
    # (ii) T(U) restricted to the free paths (apply_objective_bound_trusted_edges). In every optimal solution the
    # free paths cover them, so the safe paths / sequences of covers of the trusted edges lie in free paths, and a set
    # of pairwise-incompatible ones can be fixed to distinct free paths: the free paths are interchangeable (the same
    # weight bounds, "used" binaries, minimum relative weight, rules and constraint rows for every free path). All of
    # these are structural (reachability, dominators, incompatibility) once the trusted edges are given.
    "optimize_with_safe_paths",
    "optimize_with_safe_sequences",
    "optimize_with_subpath_constraints_as_safe_sequences",
    "optimize_with_safe_zero_edges",
    "optimize_with_safe_sequences_fix_zero_edges",
    "optimize_with_safety_from_largest_antichain",
    "optimize_with_safe_lists_extension",
    "optimize_with_safe_sequences_fix_via_bounds",
    "optimize_with_objective_bound_trusted_edges",
    # the cut-order symmetry breaking: valid when the free paths are interchangeable (see above)
    "optimize_with_symmetry_breaking_cut_order",
}

# Every option that switches on an optimization (from a grep of the package at 4ba2e12); in annotated mode the ones not
# in SOUND_OPTIONS are set to False.
OPTIMIZATION_SWITCHES = [
    "check_constraint_flow_feasibility", "optimize_with_anchored_heuristic_start", "optimize_with_antichain_weights",
    "optimize_with_cache_across_k", "optimize_with_catfish", "optimize_with_component_dp",
    "optimize_with_component_split", "optimize_with_constrained_cover_skip", "optimize_with_constraint_clique_cuts",
    "optimize_with_constraint_closure", "optimize_with_constraint_gap_filling", "optimize_with_coverage_propagation",
    "optimize_with_cover_safety", "optimize_with_cover_weights", "optimize_with_delta_bounds",
    "optimize_with_disaggregated_subpath_constraints", "optimize_with_discordance_heuristic_start",
    "optimize_with_exact_cut_weights", "optimize_with_exact_flow_certificate", "optimize_with_fdsc_heuristic",
    "optimize_with_fdsc_safe_paths", "optimize_with_flow_safe_paths", "optimize_with_flow_safe_sequences",
    "optimize_with_flowtigs", "optimize_with_forced_used_constraints", "optimize_with_forced_weight_counts",
    "optimize_with_forced_weights", "optimize_with_given_weights", "optimize_with_given_weights_num_free_walks",
    "optimize_with_given_weights_safety", "optimize_with_greedy", "optimize_with_guessed_weights",
    "optimize_with_heuristic_mip_start", "optimize_with_heuristic_weights", "optimize_with_inexact_flow_safe_paths",
    "optimize_with_integer_weights_for_integral_flows", "optimize_with_k_cover_safety",
    "optimize_with_lp_tightening_constraints", "optimize_with_max_safe_antichain_as_subset_constraints",
    "optimize_with_mfdw", "optimize_with_min_flow_cover", "optimize_with_mip_start_from_previous_k",
    "optimize_with_objective_bound_trusted_edges", "optimize_with_objective_bound_trusted_sequences",
    "optimize_with_partial_coverage_mandatory_edges", "optimize_with_path_cover_mip_start",
    "optimize_with_private_edge_bounds", "optimize_with_product_flow_conservation",
    "optimize_with_restricted_weights_probe", "optimize_with_safe_lists", "optimize_with_safe_lists_extension",
    "optimize_with_safe_paths", "optimize_with_safe_sequences", "optimize_with_safe_sequences_allow_geq_constraints",
    "optimize_with_safe_sequences_fix_via_bounds", "optimize_with_safe_sequences_fix_zero_edges",
    "optimize_with_safety_as_subpath_constraints", "optimize_with_safety_as_subset_constraints",
    "optimize_with_safety_excess_cuts", "optimize_with_safety_from_largest_antichain",
    "optimize_with_safety_items_as_witnesses", "optimize_with_safety_restarts", "optimize_with_safe_zero_edges",
    "optimize_with_split_weights", "optimize_with_subpath_constraints_as_safe_sequences",
    "optimize_with_subpath_witness_pruning", "optimize_with_symmetry_breaking",
    "optimize_with_symmetry_breaking_cut_order", "optimize_with_symmetry_breaking_lexicographic_paths",
    "optimize_with_symmetry_breaking_weight_order", "optimize_with_tight_weight_bounds",
    "optimize_with_unitig_contraction", "optimize_with_used_constraints_cover_bound",
    "optimize_with_weight_sum_lowerbound", "optimize_with_witness_order_symmetry_breaking",
    "optimize_with_y_to_v_contraction", "use_constrained_width_lowerbound", "use_flow_width_lowerbound",
    "use_min_gen_set_lowerbound", "use_path_lp_lowerbound", "use_safe_lists_lowerbound",
    "use_split_weights_lowerbound", "use_subgraph_scanning_lowerbound", "use_weighted_cut_lowerbound",
]


COMPONENT_SPLIT_OPTIONS = {"optimize_with_component_split", "optimize_with_component_dp"}


def restrict_options(options: dict, keep_component_split: bool = False) -> dict:
    """Switches off (in place) every optimization not in `SOUND_OPTIONS`; returns `options`. The sound ones keep the
    value chosen by the user or by the auto mode (the class default if unset). With `keep_component_split` (no annotated
    paths, see `can_split`), the component split options are kept too."""
    keep = SOUND_OPTIONS | (COMPONENT_SPLIT_OPTIONS if keep_component_split else set())
    for key in OPTIMIZATION_SWITCHES:
        if key not in keep:
            options[key] = False
    options.pop("external_safe_paths", None)
    options.pop("external_solution_paths", None)
    options["trusted_edges_for_safety"] = set()
    # the exact-flow machinery (utils/exactflow.py) runs a minimum flow decomposition of f alone: off
    options["exact_flow_mfd_time_limit"] = 0
    options["exact_flow_pfc_gate"] = False
    options["annotated_paths"] = True
    # the objective-bound heuristics and incumbent phase evaluate solutions without the annotated term: off (T(U) is
    # computed from the given upper bound only, see apply_objective_bound_trusted_edges)
    options["objective_bound_heuristics"] = []
    options["objective_bound_incumbent_time"] = 0
    return options


def check_parameters(name, annotated_paths, novel_path_penalty, novel_path_min_relative_weight, k):
    if not isinstance(annotated_paths, (list, tuple)):
        utils.logger.error(f"{name}: annotated_paths must be a list of paths")
        raise ValueError("annotated_paths must be a list of paths")
    for value, label in ((novel_path_penalty, "novel_path_penalty"),
                         (novel_path_min_relative_weight, "novel_path_min_relative_weight")):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            utils.logger.error(f"{name}: {label} must be a non-negative number, not {value!r}")
            raise ValueError(f"{label} must be a non-negative number, not {value!r}")
    if novel_path_min_relative_weight > 1:
        raise ValueError("novel_path_min_relative_weight must be at most 1")
    if k is None or isinstance(k, bool) or not isinstance(k, int) or k < 0:
        utils.logger.error(f"{name}: with annotated_paths, k (the number of free paths) must be an integer >= 0, not {k!r}")
        raise ValueError(f"with annotated_paths, k (the number of free paths) must be an integer >= 0, not {k!r}")


def expand_paths(model, G, annotated_paths: list, flow_attr_origin: str) -> list:
    """The annotated paths as lists of edges of the internal graph (`model.G_internal`, before the s-t wrapping).
    Node-weighted graphs: a path is a list of nodes of `G`; edge-weighted: a list of nodes of `G` (consecutive pairs
    are its edges). Raises ValueError if a path is not a path of the internal graph (with the additional edges)."""
    out = []
    for p in annotated_paths:
        p = list(p)
        if len(p) == 0:
            raise ValueError("an annotated path is empty")
        if flow_attr_origin == "node":
            edges = []
            for idx, v in enumerate(p):
                if v not in G.nodes():
                    raise ValueError(f"annotated path {p}: node {v} is not in the graph")
                if idx > 0:
                    edges.append(model.G_internal.get_expanded_edge((p[idx - 1], v), check_in_graph=False))
                edges.append(model.G_internal.get_expanded_edge(v))
        else:
            if len(p) < 2:
                raise ValueError(f"annotated path {p} has fewer than two nodes")
            edges = [(p[idx], p[idx + 1]) for idx in range(len(p) - 1)]
        for e in edges:
            if not model.G_internal.has_edge(*e):
                raise ValueError(f"annotated path {p}: the edge {e} is not in the graph (nor an additional edge)")
        out.append(edges)
    return out


def check_source_sink(model, expanded: list):
    """Every annotated path must be a source-to-sink path of the s-t graph `model.G` (it starts at a node with an edge
    from the global source, and ends at one with an edge to the global sink)."""
    for edges in expanded:
        first, last = edges[0][0], edges[-1][1]
        if not model.G.has_edge(model.G.source, first) or not model.G.has_edge(last, model.G.sink):
            raise ValueError(f"annotated path {edges} is not a source-to-sink path of the graph")


def drop_covered_constraints(constraints: list, expanded: list) -> tuple:
    """The subpath constraints (lists of internal edges) not contained in any annotated path, the number dropped, and
    for every distinct dropped constraint the sorted tuple of the annotated paths containing it. Containment is by edge
    set: an annotated path is a path of a DAG, so it contains the edges in the order of the constraint (with or without
    gaps)."""
    sets = [set(a) for a in expanded]
    kept, covering = [], set()
    for c in constraints:
        containing = tuple(a for a, s in enumerate(sets) if set(c) <= s)
        if containing:
            covering.add(containing)
        else:
            kept.append(c)
    return kept, len(constraints) - len(kept), sorted(covering)


def check_cover_mode(mode, min_weight):
    if mode not in (True, False, "weight"):
        raise ValueError(f"annotated_paths_cover_constraints must be True, False or 'weight', not {mode!r}")
    if isinstance(min_weight, bool) or not isinstance(min_weight, (int, float)) or min_weight < 0:
        raise ValueError(f"annotated_constraints_min_weight must be a non-negative number, not {min_weight!r}")


def encode_constraint_cover(model):
    """With annotated_paths_cover_constraints="weight": every dropped constraint is explained by the annotated paths
    containing it, with total weight at least `annotated_constraints_min_weight` (sum_{a contains c} w_a >= m)."""
    if model.annotated_cover_mode != "weight" or model.annotated_constraints_min_weight <= 0:
        return
    for idx, group in enumerate(model.annotated_constraint_groups):
        model.solver.add_constraint(
            model.solver.quicksum(model.annotated_weights_vars[a] for a in group) >= model.annotated_constraints_min_weight,
            name=f"annotated_cover_c={idx}")


def check_constraint_cover(model, weights: list, tolerance: float) -> bool:
    if model.annotated_cover_mode != "weight":
        return True
    return all(sum(weights[a] for a in group) >= model.annotated_constraints_min_weight - tolerance
               for group in model.annotated_constraint_groups)


def total_flow(model) -> float:
    """F: the sum of the flow values of the edges out of the sources of the graph (for node-weighted graphs: the sum of the
    weights of the source nodes). The reference of `novel_path_min_relative_weight`."""
    G = model.G_internal
    total = 0.0
    for u in G.nodes():
        if G.in_degree(u) == 0:
            for _, v, data in G.out_edges(u, data=True):
                total += float(data.get(model.flow_attr, 0) or 0)
    return total


def setup(model, expanded: list):
    """Stores the annotated paths on the model and the per-edge membership (edges of `model.G`)."""
    model.annotated_paths_internal = expanded
    model.num_annotated_paths = len(expanded)
    model.annotated_of_edge = {}
    for a, edges in enumerate(expanded):
        for e in edges:
            model.annotated_of_edge.setdefault(e, []).append(a)
    # A sound upper bound on w_a: the largest flow value of an edge of a with an error term (an optimal solution never
    # exceeds it: a larger w_a over-explains every counted edge of a; lowering it lowers every error of a and changes
    # nothing else)
    model.annotated_weight_ub = []
    for edges in expanded:
        counted = [model.G.edges[e][model.flow_attr] for e in edges
                   if e not in model.edges_to_ignore and e not in model.additional_edges and model.flow_attr in model.G.edges[e]]
        model.annotated_weight_ub.append(float(max(counted)) if counted else 0.0)
    # With annotated_paths_cover_constraints="weight", an annotated path containing a dropped constraint may need weight
    # up to annotated_constraints_min_weight (lowering w_a to max(max f, m) keeps every cover row satisfied)
    if getattr(model, "annotated_cover_mode", True) == "weight":
        for group in model.annotated_constraint_groups:
            for a in group:
                model.annotated_weight_ub[a] = max(model.annotated_weight_ub[a], model.annotated_constraints_min_weight)
    apply_given_weights(model)


def model_edge_terms(model, model_edge) -> list:
    """The indices of the annotated paths through the edges of `model.G` attached to `model_edge` (the same for all of them;
    checked, see SOUND_OPTIONS)."""
    terms = model.contraction.get_terms(model_edge) if model.contraction is not None else [model_edge]
    sets = {tuple(model.annotated_of_edge.get(e, ())) for e in terms
            if e not in model.edges_to_ignore and e not in model.additional_edges}
    if len(sets) > 1:
        raise AssertionError(f"annotated paths differ on the edges attached to the model edge {model_edge}: {sets}")
    return list(sets.pop()) if sets else []


def encode_variables(model):
    """The weight variables of the annotated paths (continuous, 0 <= w_a <= ub_a)."""
    model.annotated_weights_vars = model.solver.add_variables(
        list(range(model.num_annotated_paths)), name_prefix="annw",
        lb={a: model.annotated_weight_lb[a] for a in range(model.num_annotated_paths)},
        ub={a: model.annotated_weight_ub[a] for a in range(model.num_annotated_paths)}, var_type="continuous")
    encode_constraint_cover(model)


def free_weight_ub(model) -> float:
    """A sound upper bound on the weight of a free path: max(max flow value, rho * F). With a larger weight w_i > max f,
    every counted edge of the path is over-explained (f^ >= w_i > f); lowering w_i to max(max f, rho F) keeps it feasible
    (also for the minimum relative weight and for the subpath constraints) and lowers every error of the path."""
    ub = max(float(model.max_flow_value), model.novel_path_min_relative_weight * model.annotated_total_flow)
    return model.weight_type(ub) if model.weight_type == int and ub == int(ub) else (int(ub) + 1 if model.weight_type == int else ub)


def encode_novelty(model, path_weights_vars: dict, weight_ub: float):
    """The "used" binaries of the free paths (if lambda > 0 or rho > 0), w_i <= W used_i, w_i >= rho F used_i; with k = 0
    (internally one path), w_0 = 0."""
    model.novel_used_vars = {}
    if model.annotated_k_zero:
        for i in range(model.k):
            model.solver.add_constraint(path_weights_vars[i] <= 0, name=f"annotated_k0_i={i}")
        return
    if model.novel_path_penalty > 0 or model.novel_path_min_relative_weight > 0 or getattr(model, "has_novel_rules", False):
        model.novel_used_vars = model.solver.add_variables(
            list(range(model.k)), name_prefix="novel_used", lb=0, ub=1, var_type="binary")
        min_w = model.novel_path_min_relative_weight * model.annotated_total_flow
        for i in range(model.k):
            model.solver.add_constraint(path_weights_vars[i] <= weight_ub * model.novel_used_vars[i],
                                        name=f"novel_used_ub_i={i}")
            if min_w > 0:
                model.solver.add_constraint(path_weights_vars[i] >= min_w * model.novel_used_vars[i],
                                            name=f"novel_used_lb_i={i}")
        encode_rules(model)


def novelty_objective(model):
    if model.novel_path_penalty > 0 and len(model.novel_used_vars) > 0:
        return model.novel_path_penalty * model.solver.quicksum(model.novel_used_vars[i] for i in range(model.k))
    return 0


def annotated_sum(model, indices: list):
    if len(indices) == 0:
        return 0
    return model.solver.quicksum(model.annotated_weights_vars[a] for a in indices)


def solution_annotated(model, input_paths: list) -> dict:
    """The annotated part of the solution: the input paths and their weights (aligned)."""
    values = model.solver.get_values(model.annotated_weights_vars) if model.num_annotated_paths > 0 else {}
    return {"paths": [list(p) for p in input_paths],
            "weights": [float(values[a]) for a in range(model.num_annotated_paths)]}


def annotated_flow_of_edges(model, weights: list) -> dict:
    flow = {}
    for a, edges in enumerate(model.annotated_paths_internal):
        for e in edges:
            flow[e] = flow.get(e, 0.0) + weights[a]
    return flow


def novelty_cost(model, free_weights: list, tolerance: float = 1e-6) -> float:
    if model.novel_path_penalty <= 0 or model.annotated_k_zero:
        return 0.0
    return model.novel_path_penalty * sum(1 for w in free_weights if w > tolerance)


LOWERBOUND_TIME_LIMIT = 2.0  # seconds, for the incompatible-constraints lower bound (stopping early is sound)


def lowerbound_free_paths(model) -> int:
    """A lower bound on the number of free paths: 0 without (remaining) subpath constraints; otherwise the minimum number
    of source-sink paths containing all of them (only the free paths cover them), as in kLeastAbsErrors.get_lowerbound_k."""
    constraints = [list(c) for c in (model.subpath_constraints or [])[:getattr(model, "num_input_subpath_constraints", None)]
                   if len(c) > 0]
    if len(constraints) == 0:
        return 0
    from flowpaths.utils import subpathused
    if not subpathused.constraints_hold_entirely(model):
        return 0
    bound = 1
    try:
        from flowpaths.utils import constrainedcovers
        blocks = [block for c in constraints for block in constrainedcovers.contiguous_blocks(c)]
        size, _ = constrainedcovers.edge_min_cover(model.G, required_edges=(), constraints=blocks)
        if size is not None:
            bound = max(bound, int(size))
    except Exception as e:  # a lower bound only
        utils.logger.debug(f"{__name__}: the constraint cover lower bound failed: {e}")
    # notes/52: a set of pairwise-incompatible remaining constraints (no source-sink path contains two of them) needs as
    # many free paths; with gaps it can exceed the cover of the contiguous blocks above (a relaxation)
    try:
        from flowpaths.utils import safeselection
        cp = safeselection.ListCompatibility(model.G, constraints)
        bound = max(bound, safeselection.incompatible_count_lower_bound(cp, [], time_limit=LOWERBOUND_TIME_LIMIT))
    except Exception as e:  # a lower bound only
        utils.logger.debug(f"{__name__}: the incompatible-constraints lower bound failed: {e}")
    return bound


def encode_slack_variables(model):
    """kMinPathError: the slack variables of the annotated paths (continuous, 0 <= rho_a <= E, the slack bound of
    mpe_slack_ub, stored as model.w_max: a slack never needs to exceed the largest possible error of a counted edge)."""
    big = float(model.w_max)
    model.annotated_slacks_vars = model.solver.add_variables(
        list(range(model.num_annotated_paths)), name_prefix="anns", lb=0, ub=big, var_type="continuous")


def annotated_slack_sum(model, indices: list):
    if len(indices) == 0:
        return 0
    return model.solver.quicksum(model.annotated_slacks_vars[a] for a in indices)


def solution_annotated_slacks(model) -> list:
    values = model.solver.get_values(model.annotated_slacks_vars) if model.num_annotated_paths > 0 else {}
    return [float(values[a]) for a in range(model.num_annotated_paths)]


def lowerbound_free_paths_mpe(model) -> int:
    """kMinPathError: a lower bound on the number of free paths: the width of the edges of positive flow that are on no
    annotated path (an edge with positive flow needs a path through it, for its error to be covered by a slack), with
    the remaining subpath constraints; 0 if there is nothing to cover."""
    on_annotated = set(model.annotated_of_edge.keys())
    must = [e for e in model.G.get_non_zero_flow_edges(flow_attr=model.flow_attr, edges_to_ignore=model.edges_to_ignore)
            if e not in model.edges_to_ignore and e not in model.additional_edges and e not in on_annotated]
    constraints = [c for c in (model.subpath_constraints or []) if len(c) > 0]
    if len(must) == 0 and len(constraints) == 0:
        return 0
    ignore = set(model.G.edges()) - set(must)
    try:
        width = model.G.get_width(
            edges_to_ignore=list(ignore),
            subpath_constraints=constraints if len(constraints) > 0 else None,
            subpath_constraints_coverage=model.subpath_constraints_coverage,
            subpath_constraints_coverage_length=model.subpath_constraints_coverage_length,
            subpath_constraints_used=model.subpath_constraints_used,
            subpath_constraints_used_length=model.subpath_constraints_used_length,
            length_attr=model.length_attr,
            solver_options=getattr(model, "solver_options", None),
            on_timeout="lower_bound",
        )
        bound = max(1, int(width))
        stats = getattr(model.G, "constrained_width_statistics", None) or {}
        exact = len(constraints) == 0 or stats.get("constrained_width_status", "optimal") == "optimal"
    except Exception as e:  # a lower bound only
        utils.logger.debug(f"{__name__}: the free-path width lower bound failed: {e}")
        bound, exact = 1, False
    # notes/52 §13: if the constrained width did not finish (or failed), also the number of pairwise-incompatible
    # remaining constraints (no source-sink path contains two of them; each needs its own free path), as in
    # lowerbound_free_paths; with an exact constrained width it is never larger
    if len(constraints) > 1 and not exact:
        try:
            from flowpaths.utils import subpathused, safeselection
            if subpathused.constraints_hold_entirely(model):
                cp = safeselection.ListCompatibility(model.G, [list(c) for c in constraints])
                bound = max(bound, safeselection.incompatible_count_lower_bound(cp, [], time_limit=LOWERBOUND_TIME_LIMIT))
        except Exception as e:  # a lower bound only
            utils.logger.debug(f"{__name__}: the incompatible-constraints lower bound failed: {e}")
    return bound


# ------------------------------------------------------------------------------------------------------------------------
# Given annotated weights and evidence rules for the free paths (flowpaths-paper notes/52, the IsoQuant hybrid)
# ------------------------------------------------------------------------------------------------------------------------
#
# - `annotated_paths_weights`: per annotated path, None (free, 0 <= w_a <= ub_a as above), a number c (w_a = c), or a
#   pair (lb, ub) (lb <= w_a <= ub). Given values replace the bounds of `setup` (they define the feasible set).
# - Rules on every *used* free path (used_i = 1; w_i <= W used_i, so a path of positive weight is used; an unused path
#   has weight 0 and is unrestricted, so it may still cover subpath constraints of minimum weight 0):
#   - `novel_path_required_subpaths`: a list of groups of subpaths; a used free path contains at least one subpath of
#     every group (contiguously; e.g. the reads that support a novel transcript, or its polyA end);
#   - `novel_path_forbidden_nodes`: no used free path goes through these nodes (e.g. non-canonical introns);
#   - `novel_path_exclusive_node_sets`: a used free path goes through nodes of at most one of these sets (e.g. the
#     introns of the two strands).
#   All are linear: with x_{m,i} the model-edge variables of path i,
#     z_{i,g,p} <= x_{m,i} for every model edge m of subpath p,  sum_{p in g} z_{i,g,p} >= used_i;
#     x_{m,i} <= 1 - used_i for every model edge m of a forbidden node;
#     x_{m,i} <= y_{i,s} + 1 - used_i for every model edge m of a node of set s,  sum_s y_{i,s} <= 1.
#   A node of a node-weighted graph is its expanded edge; a node of an edge-weighted graph is the set of its out-edges
#   in the s-t graph (a path through a node leaves it exactly once). The rules only remove solutions, so the lower bounds
#   on the number of free paths stay valid; the weight bounds stay sound (lowering a weight above max(max f, rho F)
#   keeps every rule). The optimizations of the annotated mode are not affected: the rules restrict the free paths only.


def check_weights_and_rules(annotated_paths, weights, required, forbidden, exclusive):
    if weights is not None:
        if not isinstance(weights, (list, tuple)) or len(weights) != len(annotated_paths):
            raise ValueError("annotated_paths_weights must be a list aligned with annotated_paths")
        for w in weights:
            if w is None:
                continue
            pair = (w, w) if isinstance(w, (int, float)) and not isinstance(w, bool) else w
            if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                    or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in pair)
                    or pair[0] < 0 or pair[1] < pair[0]):
                raise ValueError(f"annotated_paths_weights: {w!r} is not None, a number >= 0, or a pair 0 <= lb <= ub")
    if required is not None:
        if not isinstance(required, (list, tuple)) or any(not isinstance(g, (list, tuple)) for g in required):
            raise ValueError("novel_path_required_subpaths must be a list of groups (lists) of subpaths")
    if exclusive is not None and not isinstance(exclusive, (list, tuple)):
        raise ValueError("novel_path_exclusive_node_sets must be a list of node sets")


def weight_bounds(weights, a):
    """(lb, ub) given for the annotated path a, or None."""
    if weights is None or weights[a] is None:
        return None
    w = weights[a]
    return (float(w), float(w)) if isinstance(w, (int, float)) else (float(w[0]), float(w[1]))


def apply_given_weights(model):
    """Called at the end of `setup`: the given weights replace the bounds of the annotated weights."""
    weights = getattr(model, "annotated_paths_weights_input", None)
    model.annotated_weight_lb = [0.0] * model.num_annotated_paths
    for a in range(model.num_annotated_paths):
        b = weight_bounds(weights, a)
        if b is not None:
            model.annotated_weight_lb[a], model.annotated_weight_ub[a] = b


def _node_edges(model, G, v, flow_attr_origin):
    """The edges of `model.G` (the s-t graph) that a path through node v of the input graph uses exactly once."""
    if v not in G.nodes():
        return None
    if flow_attr_origin == "node":
        return [model.G_internal.get_expanded_edge(v)]
    return [(v, w) for w in model.G.successors(v)]


def _subpath_edges(model, G, p, flow_attr_origin):
    """A subpath (list of nodes of the input graph) as edges of `model.G`, or None if it is not a path of the graph."""
    p = list(p)
    if len(p) == 0 or any(v not in G.nodes() for v in p):
        return None
    if flow_attr_origin == "node":
        edges = []
        for idx, v in enumerate(p):
            if idx > 0:
                edges.append(model.G_internal.get_expanded_edge((p[idx - 1], v), check_in_graph=False))
            edges.append(model.G_internal.get_expanded_edge(v))
    else:
        if len(p) < 2:
            return None
        edges = [(p[idx], p[idx + 1]) for idx in range(len(p) - 1)]
    if any(not model.G.has_edge(*e) for e in edges):
        return None
    return edges


def setup_rules(model, G, required, forbidden, exclusive, flow_attr_origin):
    """The rules on the used free paths, as edges of `model.G`. Subpaths that are not paths of the graph are skipped
    (a group left empty forbids every used free path); unknown nodes are skipped."""
    model.rule_groups = []
    for g in (required or []):
        members = [e for e in (_subpath_edges(model, G, p, flow_attr_origin) for p in g) if e is not None]
        model.rule_groups.append(members)
    model.rule_forbidden = set()
    for v in (forbidden or []):
        model.rule_forbidden.update(_node_edges(model, G, v, flow_attr_origin) or [])
    model.rule_exclusive = []
    for s in (exclusive or []):
        edges = set()
        for v in s:
            edges.update(_node_edges(model, G, v, flow_attr_origin) or [])
        model.rule_exclusive.append(edges)
    model.has_novel_rules = bool(model.rule_groups or model.rule_forbidden or model.rule_exclusive)


def _model_edges(model, edges) -> set:
    out = set()
    for e in edges:
        m = model.contraction.get_model_edge(e) if model.contraction is not None else e
        if m is None:
            raise ValueError(f"the edge {e} has no unique model edge")
        out.add(m)
    return out


def encode_rules(model):
    """The rule rows (see above), on the "used" binaries of the free paths."""
    if not getattr(model, "has_novel_rules", False) or model.annotated_k_zero:
        return
    used, x, k = model.novel_used_vars, model.edge_vars, model.k
    groups = [[_model_edges(model, p) for p in g] for g in model.rule_groups]
    forbidden = _model_edges(model, model.rule_forbidden)
    exclusive = [_model_edges(model, s) for s in model.rule_exclusive]
    for i in range(k):
        for gi, g in enumerate(groups):
            if len(g) == 0:
                model.solver.add_constraint(used[i] <= 0, name=f"novel_rule_g{gi}_empty_i={i}")
                continue
            z = model.solver.add_variables(list(range(len(g))), name_prefix=f"novel_rz_g{gi}_i{i}_", lb=0, ub=1,
                                           var_type="binary")
            for pi, medges in enumerate(g):
                for mi, m in enumerate(sorted(medges, key=str)):
                    model.solver.add_constraint(z[pi] <= x[(m[0], m[1], i)], name=f"novel_rz_g{gi}_p{pi}_i={i}_m{mi}")
            model.solver.add_constraint(model.solver.quicksum(z[pi] for pi in range(len(g))) >= used[i],
                                        name=f"novel_rule_g{gi}_i={i}")
        for mi, m in enumerate(sorted(forbidden, key=str)):
            model.solver.add_constraint(x[(m[0], m[1], i)] + used[i] <= 1, name=f"novel_forbid_i={i}_m{mi}")
        if exclusive:
            y = model.solver.add_variables(list(range(len(exclusive))), name_prefix=f"novel_ry_i{i}_", lb=0, ub=1,
                                           var_type="binary")
            model.solver.add_constraint(model.solver.quicksum(y[s] for s in range(len(exclusive))) <= 1,
                                        name=f"novel_excl_i={i}")
            for s, medges in enumerate(exclusive):
                for mi, m in enumerate(sorted(medges, key=str)):
                    model.solver.add_constraint(x[(m[0], m[1], i)] - y[s] + used[i] <= 1,
                                                name=f"novel_excl_s{s}_i={i}_m{mi}")


def check_rules(model, paths_edges: list, weights: list, tolerance: float) -> bool:
    """Solution check: every free path of positive weight (edges of `model.G`) satisfies the rules."""
    if not getattr(model, "has_novel_rules", False):
        return True
    for edges, w in zip(paths_edges, weights):
        if w <= tolerance:
            continue
        es = set(edges)
        if any(not any(set(p) <= es for p in g) for g in model.rule_groups):
            return False
        if es & model.rule_forbidden:
            return False
        if sum(1 for s in model.rule_exclusive if es & s) > 1:
            return False
    return True


def apply_objective_bound_trusted_edges(model):
    """
    T(U) for the free paths (kLeastAbsErrors with annotated paths; notes/52). Given an upper bound U on the optimum
    (`objective_upper_bound`, e.g. the optimum with one free path fewer, passed by NumPathsOptimization), every counted
    edge e with  lambda_e (f(e) - sum_{a contains e} ub_a) > U  lies in a free path of positive weight in every optimal
    solution: otherwise the flow explained on e is the annotated one, at most sum_a ub_a (the bounds of the annotated
    weights in the model), so the error of e alone exceeds U >= OPT (the other terms of the objective are >= 0). With
    fixed annotated weights (ub_a = w_a) this is the residual f - sum_a w_a; with free ones, mostly the edges on no
    annotated path. These edges are added to the trusted edges of the free paths' safety. The heuristic upper bounds of
    the mixin are not used (they evaluate solutions without the annotated term).
    """
    U = getattr(model, "annotated_objective_upper_bound", None)
    stats = model.solve_statistics
    stats["objective_upper_bound"] = U
    stats["objective_bound_trusted_edges"] = 0
    if model.trusted_edges_for_safety is None:
        model.trusted_edges_for_safety = set()
    if U is None or not model.optimization_options.get("optimize_with_objective_bound_trusted_edges", True):
        return
    from flowpaths.utils import objectivebound
    threshold = objectivebound.objective_upper_bound_with_slack(U)
    trusted = set()
    for e in model._objective_bound_counted_edges():
        data = model.G.edges[e]
        if model.flow_attr not in data:
            continue
        cap = sum(model.annotated_weight_ub[a] for a in model.annotated_of_edge.get(e, ()))
        if model.edge_error_scaling.get(e, 1) * (data[model.flow_attr] - cap) > threshold:
            trusted.add(e)
    model.trusted_edges_for_safety = set(model.trusted_edges_for_safety) | trusted
    stats["objective_bound_trusted_edges"] = len(trusted)
    if trusted:
        stats["optimizations_applied"].add("optimize_with_objective_bound_trusted_edges")


# ---------------------------------------------------------------------------------------------------------------------
# Residual reformulation with fixed annotated weights, and the component split without annotated paths (notes/52 §9)
# ---------------------------------------------------------------------------------------------------------------------
#
# With every annotated weight fixed (w_a = lb_a = ub_a), the annotated flow c(e) = sum_{a contains e} w_a is a constant,
# and the error of a counted edge e is lambda_e |r(e) - y(e)|, with r = f - c and y(e) >= 0 the flow of the free paths
# on e. For r < 0 <= y, |r - y| = y + |r| = |0 - y| + |r|; so |r - y| = |r+ - y| + r-, with r+ = max(r, 0) and
# r- = max(-r, 0). Hence the objective equals that of the free paths alone on the graph with flow values r+, plus the
# constant C = sum_e lambda_e r-(e), for every choice of free paths and weights; the other terms (additional edges,
# novelty costs) and every constraint (subpath constraints not contained in an annotated path, minimum relative weight,
# rules) concern the free paths only, and the rows of annotated_paths_cover_constraints="weight" are constants (checked).
# So the free paths solve kLeastAbsErrors on (G, r+) with the remaining constraints, with the same optimal solutions,
# and the optimum is OPT(r+) + C. `setup_residual` builds that model on the internal graph (as the component split
# does for its components) and solves it instead of the annotated model:
#
# - without novelty costs and rules (lambda = rho = 0, no rules), it is an ordinary kLeastAbsErrors: every optimization
#   of the library applies with its existing proof (safety, objective-bound trusted edges with U - C, heuristics, the
#   exact-flow certificate, the component split, ...);
# - otherwise it is the annotated model without annotated paths (the novelty costs and rules on the free paths, rho
#   with the F of the input graph), with the optimizations of SOUND_OPTIONS and the component split (`can_split`).
#
# The component split without annotated paths: every free path lies in one weakly connected component, the novelty cost
# is per path, rho F is a constant, the rules restrict single paths (restricted to the nodes of the component: a group
# with no subpath in the component forbids every used free path there), and a free path of weight 0 is unused (no cost,
# no rule), so the objective is the sum over the components of their optima with k_c paths, non-increasing in k_c, and
# a component without paths costs the sum of its scaled flow values: the conditions of utils/componentsplit.py.

RESIDUAL_OPTION = "optimize_with_annotated_residual"


def has_novelty_terms(model) -> bool:
    return model.novel_path_penalty > 0 or model.novel_path_min_relative_weight > 0 or getattr(model, "has_novel_rules", False)


def can_split(model) -> bool:
    """The component split applies in annotated mode when there are no annotated paths (and k >= 1)."""
    return model.num_annotated_paths == 0 and not model.annotated_k_zero


def rules_as_nodes(model, nodes=None) -> dict:
    """The rules of `model` (edges of `model.G`) as the rule arguments of a model on the edge-weighted internal graph
    (whose nodes are those of `model.G_internal`): a required subpath (consecutive edges) becomes its node list; a
    forbidden or exclusive edge (u, v) becomes the node u (in an edge-weighted model a node stands for all its out-edges,
    and the edges of a rule node are all the out-edges of its tail: (v_in, v_out) for node-weighted graphs, all the out-
    edges of v for edge-weighted ones). With `nodes`, only the parts inside this node set (a component)."""
    def inside(p):
        return nodes is None or all(v in nodes for v in p)
    groups = []
    for g in model.rule_groups:
        members = [[edges[0][0]] + [e[1] for e in edges] for edges in g]
        groups.append([p for p in members if inside(p)])
    forbidden = sorted({u for (u, _) in model.rule_forbidden if inside([u])}, key=str)
    exclusive = [sorted({u for (u, _) in s if inside([u])}, key=str) for s in model.rule_exclusive]
    return dict(novel_path_required_subpaths=groups, novel_path_forbidden_nodes=forbidden,
                novel_path_exclusive_node_sets=[s for s in exclusive if s])


def novelty_kwargs(model, nodes=None) -> dict:
    """The arguments of the novelty terms for a model on (a part of) the internal graph: no annotated paths."""
    kwargs = dict(annotated_paths=[], novel_path_penalty=model.novel_path_penalty,
                  novel_path_min_relative_weight=model.novel_path_min_relative_weight,
                  novel_path_reference_flow=model.annotated_total_flow)
    if getattr(model, "has_novel_rules", False):
        kwargs.update(rules_as_nodes(model, nodes))
    return kwargs


def _residual_inner_options(model) -> dict:
    from flowpaths.utils import componentsplit, preprocessingcache
    options = {key: value for key, value in model._annotated_user_optimization_options.items()
               if key not in componentsplit.KEYS_NOT_PASSED_TO_COMPONENTS and key != RESIDUAL_OPTION}
    # In a loop over k (NumPathsOptimization), the residual graph is the same for every k: its preprocessing is shared
    cache = preprocessingcache.cache_for_st_graph(model.optimization_options, model.G)
    if cache is not None:
        options["preprocessing_cache"] = cache.get("annotated_residual_cache", preprocessingcache.PreprocessingCache,
                                                   anchor=model.G)
    return options


def setup_residual(model) -> bool:
    """Called by the constructor of kLeastAbsErrors in annotated mode, before the component split. If every annotated
    weight is fixed (and k >= 1, and the cover rows hold), builds the model of the free paths on the residual (see
    above), installs it as `model._component_split` (the hook through which the model is solved), and returns True."""
    stats = model.solve_statistics
    if not model._annotated_user_optimization_options.get("optimize_with_annotated_residual", True):   # RESIDUAL_OPTION
        stats["annotated_residual"] = "off"
        return False
    if model.annotated_k_zero or model.num_annotated_paths == 0:
        return False
    if any(lb != ub for lb, ub in zip(model.annotated_weight_lb, model.annotated_weight_ub)):
        return False
    weights = list(model.annotated_weight_lb)
    if not check_constraint_cover(model, weights, 1e-9):
        return False   # infeasible: the annotated model reports it
    import networkx as nx
    from flowpaths.kleastabserrors import kLeastAbsErrors

    flow_attr = model.flow_attr
    annotated_flow = annotated_flow_of_edges(model, weights)
    if model.weight_type == int and any(
            not float(data[flow_attr] - annotated_flow[(u, v)]).is_integer()
            for u, v, data in model.G_internal.edges(data=True)
            if flow_attr in data and (u, v) in annotated_flow and (u, v) not in model.edges_to_ignore):
        # Integer weights and a non-integer residual (e.g. fractional fixed weights): the errors are integer variables,
        # so an error is the ceiling of |r - y|, and ceil|r - y| = ceil|r+ - y| + r- fails for a fractional r. The
        # annotated model is solved as is.
        stats["annotated_residual"] = "off"
        return False
    additional = set(model.additional_edges)
    H = nx.DiGraph()
    H.add_nodes_from(model.G_internal.nodes(data=True))
    H.add_edges_from((u, v, dict(d)) for u, v, d in model.G_internal.edges(data=True) if (u, v) not in additional)
    negative, constant = {}, 0.0
    for u, v, data in H.edges(data=True):
        if flow_attr not in data or (u, v) in model.edges_to_ignore or (u, v) not in annotated_flow:
            continue
        r = data[flow_attr] - annotated_flow[(u, v)]
        if r < 0:
            negative[(u, v)] = -r
            constant += model.edge_error_scaling.get((u, v), 1) * (-r)
        r = max(r, 0)
        data[flow_attr] = int(r) if float(r).is_integer() else float(r)

    solver_options = dict(model.solver_options)
    from flowpaths.utils import timebudget
    left = timebudget.remaining(model)
    if left != float("inf"):
        solver_options["time_limit"] = max(timebudget.MIN_TIME_LIMIT, left)
    U = getattr(model, "annotated_objective_upper_bound", None)
    kwargs = dict(
        G=H, flow_attr=flow_attr, k=model.k, flow_attr_origin="edge", weight_type=model.weight_type,
        subpath_constraints=[list(c) for c in model.subpath_constraints],
        subpath_constraints_coverage=model.subpath_constraints_coverage,
        subpath_constraints_coverage_length=model.subpath_constraints_coverage_length,
        subpath_constraints_min_weight=model.subpath_constraints_min_weight,
        subpath_constraints_used=model.subpath_constraints_used,
        subpath_constraints_used_length=model.subpath_constraints_used_length,
        length_attr=model.length_attr,
        elements_to_ignore=[e for e in model.edges_to_ignore if H.has_edge(*e)],
        error_scaling={e: f for e, f in model.edge_error_scaling.items()
                       if isinstance(e, tuple) and len(e) == 2 and H.has_edge(*e)},
        additional_starts=list(model.G.additional_starts), additional_ends=list(model.G.additional_ends),
        additional_edges=list(model.additional_edges), additional_edges_lambda=model.additional_edges_lambda,
        optimization_options=_residual_inner_options(model), solver_options=solver_options,
        objective_upper_bound=None if U is None else max(0.0, float(U) - constant),
    )
    extras = has_novelty_terms(model)
    if extras:
        kwargs.update(novelty_kwargs(model))
    inner = kLeastAbsErrors(**kwargs)
    model._component_split = ResidualModel(model, inner, weights, negative, constant, "novelty" if extras else "plain")
    model.solver = _ResidualSolverStatus(model._component_split)
    stats["annotated_residual"] = model._component_split.mode
    stats["annotated_residual_constant"] = constant
    utils.logger.info(f"{__name__}: graph id = {utils.fpid(model.G)}: fixed annotated weights, the free paths decompose "
                      f"the residual ({model._component_split.mode} model, constant {constant})")
    return True


class ResidualModel:
    """The model of the free paths on the residual (see `setup_residual`), installed as `model._component_split`: the
    model calls its `solve()`, `get_objective_value()` and `is_valid_solution()`."""

    def __init__(self, model, inner, weights, negative, constant, mode):
        self.model, self.inner, self.weights = model, inner, weights
        self.negative, self.constant, self.mode = negative, constant, mode

    def solve(self) -> bool:
        model, inner = self.model, self.inner
        ok = inner.solve()
        stats = dict(model.solve_statistics)
        stats.update(inner.solve_statistics or {})
        stats["annotated_residual"] = self.mode
        stats["annotated_residual_constant"] = self.constant
        model.solve_statistics = stats
        if not ok or not inner.is_solved():
            model._is_solved = False
            return False
        sol = inner.get_solution(remove_empty_paths=False)
        paths = [list(p) for p in sol["paths"]]
        to_type = (lambda x: round(x)) if model.weight_type == int else float
        # (an edge of a component without flow left is not in the solution of the component split: error 0 there)
        inner_errors = sol["edge_errors"]
        errors = {(u, v): to_type(inner_errors.get((u, v), 0) + self.negative.get((u, v), 0))
                  for u, v, data in model.G.edges(data=True)
                  if model.flow_attr in data and (u, v) not in model.edges_to_ignore and (u, v) not in model.additional_edges}
        solution = {}
        if model.flow_attr_origin == "node":
            solution["_paths_internal"] = paths
            solution["paths"] = model.G_internal.get_condensed_paths(paths)
        else:
            solution["paths"] = paths
        solution["weights"] = list(sol["weights"])
        solution["edge_errors"] = errors
        solution["annotated"] = {"paths": [list(p) for p in model.annotated_paths_input],
                                 "weights": [float(w) for w in self.weights]}
        model._solution = solution
        model._is_solved = True
        return True

    def get_objective_value(self):
        self.model.check_is_solved()
        return self.inner.get_objective_value() + self.constant

    def is_valid_solution(self, tolerance: float = 0.001) -> bool:
        """The model of the residual is valid, and, on the graph of the model: every counted edge is explained up to
        its error by the annotated and free paths, the used free paths satisfy the minimum weight and the rules."""
        model = self.model
        if not model.is_solved() or not self.inner.is_valid_solution():
            return False
        sol = model._solution
        paths = sol.get("_paths_internal", sol["paths"])
        s, t = model.G.source, model.G.sink
        paths_edges = [[(s, p[0])] + [(p[i], p[i + 1]) for i in range(len(p) - 1)] + [(p[-1], t)] if p else []
                       for p in paths]
        explained = annotated_flow_of_edges(model, self.weights)
        count = {}
        for edges, w in zip(paths_edges, sol["weights"]):
            for e in edges:
                explained[e] = explained.get(e, 0) + w
                count[e] = count.get(e, 0) + 1
        for u, v, data in model.G.edges(data=True):
            if model.flow_attr in data and (u, v) not in model.edges_to_ignore and (u, v) not in model.additional_edges:
                slack = tolerance * (1 + count.get((u, v), 0) + len(model.annotated_of_edge.get((u, v), ())))
                if abs(data[model.flow_attr] - explained.get((u, v), 0)) > sol["edge_errors"][(u, v)] + slack:
                    return False
        min_w = model.novel_path_min_relative_weight * model.annotated_total_flow
        if any(tolerance < w < min_w - tolerance for w in sol["weights"]):
            return False
        return check_rules(model, paths_edges, sol["weights"], tolerance) and check_constraint_cover(model, self.weights, tolerance)


class _ResidualSolverStatus:
    """Stands in for `model.solver` (as for the component split): the status and objective of the residual model."""

    def __init__(self, residual: ResidualModel):
        self._residual = residual
        self.external_solver = residual.model.solver_options.get("external_solver", "highs")

    def get_model_status(self, raw=False):
        return self._residual.inner.solver.get_model_status()

    def get_objective_value(self):
        return self._residual.inner.solver.get_objective_value() + self._residual.constant

    def has_feasible_solution(self) -> bool:
        has = getattr(self._residual.inner.solver, "has_feasible_solution", None)
        return bool(has()) if callable(has) else False


# ---------------------------------------------------------------------------------------------------------------------
# kMinPathError in annotated mode: safety of the free paths, T(U), weight and slack bounds (flowpaths-paper notes/52 §13)
# ---------------------------------------------------------------------------------------------------------------------
#
# The model: for every counted edge e (flow value, not ignored, not additional; error scaling s_e),
#     s_e |f(e) - y(e) - c(e)| <= sum_{i: e in P_i} rho_i + sum_{a: e in a} rho_a,
# with y(e) the flow of the free paths on e and c(e) = sum_{a contains e} w_a, lb_a <= w_a <= ub_a; the objective is
# sum_i rho_i + sum_a rho_a + the novelty and additional-edge costs (all >= 0).
#
# - Trusted edges (in every optimal solution, some free path goes through them), besides the edges of the remaining
#   subpath constraints:
#   (a) a counted edge with s_e > 0 and f(e) > 0 on no annotated path: with no free path through it, the right-hand side
#       is 0 and the left-hand side s_e f(e) > 0 (infeasible);
#   (b) T(U), given an upper bound U on the optimum (NumPathsOptimization passes the optimum with one free path fewer):
#       a counted edge e on annotated paths with s_e (f(e) - sum_{a contains e} ub_a) > U. With no free path through e,
#       y(e) = 0 and the right-hand side is sum_{a contains e} rho_a <= sum_a rho_a <= OPT <= U, while the left-hand side
#       is >= s_e (f(e) - sum ub_a) > U. (The other side, s_e (sum lb_a - f(e)) > U, would be sound too but never
#       applies: every solution has error >= sum lb_a - f(e) on e, covered by slacks that count in the objective, so
#       OPT >= s_e (sum lb_a - f(e)).)
#   As in kLeastAbsErrors, the free paths are interchangeable (the same bounds, slacks, "used" binaries, rules and
#   constraint rows), so the structural safety of covers of the trusted edges is fixed to free paths (SOUND_OPTIONS).
# - Free weights: some optimal solution has w_i <= M = max(max_e (f(e) - sum_{a contains e} lb_a)+, rho F, m), with m the
#   minimum weight of a path covering a remaining constraint (0 without them). Replacing every w_i by min(w_i, M): an
#   edge whose y(e) decreases still has y'(e) >= M >= f(e) - c(e), so its error |f - c - y| = y - (f - c) does not
#   increase; the minimum relative weight, the constraint rows, the rules and the weight order stay satisfied. With
#   fixed annotated weights this is the residual r+ = (f - c)+.
# - Slacks: a slack never needs to exceed the largest possible error of a counted edge (lowering it keeps every row in
#   which it appears), E = max_e s_e max((f(e) - sum lb_a)+, k W + sum ub_a - f(e)), with W the bound of the free
#   weights.
#
# Why no residual reformulation as in kLeastAbsErrors: with fixed annotated weights the rows become
# s_e |r(e) - y(e)| <= gamma(e) + sum_{a contains e} rho_a with r = f - c, i.e. the same model with w_a = 0 on the flow r
# (an affine shift; the solver's presolve already removes the fixed w_a). The annotated slacks rho_a stay: they act as k
# extra paths of weight 0 pinned to the annotated routes. The free paths solve an ordinary kMinPathError on a fixed flow
# for all flow values exactly when no annotated path contains a counted edge (then rho_a = 0 and r = f on the counted
# edges); otherwise there are flows on which the optima differ (notes/52 §13: k = 0, a residual r(e) != 0 on a counted
# edge of an annotated path: the annotated model is feasible with rho_a, an ordinary kMinPathError with 0 paths is not;
# k >= 1: one annotated slack can cover the errors of several free paths crossing the annotated path, at the cost of the
# largest one instead of their sum). A negative residual is a further difference: s_e (y + r-) <= ..., so r- cannot be
# moved to a constant as with |r - y| = |r+ - y| + r- in the objective of kLeastAbsErrors.

def counted_edges(model):
    """The edges of `model.G` with an error term: a flow value, not ignored, not additional."""
    for u, v, data in model.G.edges(data=True):
        if model.flow_attr in data and (u, v) not in model.edges_to_ignore and (u, v) not in model.additional_edges:
            yield (u, v), float(data[model.flow_attr])


def _annotated_range(model, e):
    anns = model.annotated_of_edge.get(e, ())
    return sum(model.annotated_weight_lb[a] for a in anns), sum(model.annotated_weight_ub[a] for a in anns)


def mpe_free_weight_ub(model) -> float:
    """kMinPathError: the bound M of the free weights (see above)."""
    ub = 0.0
    for e, f in counted_edges(model):
        ub = max(ub, f - _annotated_range(model, e)[0])
    ub = max(ub, model.novel_path_min_relative_weight * model.annotated_total_flow)
    if any(len(c) > 0 for c in (model.subpath_constraints or [])):
        ub = max(ub, float(model._get_subpath_constraints_min_weight(model.weight_type)))
    if model.weight_type == int:
        import math
        return int(math.ceil(ub - 1e-9))
    return ub


def mpe_slack_ub(model, weight_ub: float) -> float:
    """kMinPathError: the bound E of the slacks (see above)."""
    bound = 0.0
    for e, f in counted_edges(model):
        lo, hi = _annotated_range(model, e)
        bound = max(bound, model.edge_error_scaling.get(e, 1) * max(f - lo, model.k * weight_ub + hi - f, 0.0))
    if model.weight_type == int:
        import math
        return int(math.ceil(bound - 1e-9))
    return bound


def mpe_trusted_edges(model) -> set:
    """kMinPathError: the trusted edges (a) and (b) above (with k = 0 there are no free paths: none). Records the
    statistics `annotated_trusted_edges_free` (a) and `objective_bound_trusted_edges` (b). Called by the constructor
    before AbstractPathModelDAG.__init__ (the trusted edges are an optimization option)."""
    stats = model.solve_statistics
    U = getattr(model, "annotated_objective_upper_bound", None)
    stats["objective_upper_bound"] = U
    trusted_free, trusted_bound = set(), set()
    if model.annotated_k_zero:
        return set()
    use_bound = U is not None and model.optimization_options.get("optimize_with_objective_bound_trusted_edges", True)
    if use_bound:
        from flowpaths.utils import objectivebound
        # (U is the objective of a solution of the solver, whose slacks may be below the errors by its tolerance)
        threshold = objectivebound.objective_upper_bound_with_slack(U) \
            + 1e-6 * max(1.0, abs(U)) * (model.k + model.num_annotated_paths + 1)
    for e, f in counted_edges(model):
        s = model.edge_error_scaling.get(e, 1)
        if s <= 0:
            continue
        if e not in model.annotated_of_edge:
            if f > 0:
                trusted_free.add(e)
        elif use_bound:
            if s * (f - _annotated_range(model, e)[1]) > threshold:
                trusted_bound.add(e)
    stats["annotated_trusted_edges_free"] = len(trusted_free)
    stats["objective_bound_trusted_edges"] = len(trusted_bound)
    return trusted_free | trusted_bound

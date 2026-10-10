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


def restrict_options(options: dict) -> dict:
    """Switches off (in place) every optimization not in `SOUND_OPTIONS`; returns `options`. The sound ones keep the
    value chosen by the user or by the auto mode (the class default if unset)."""
    for key in OPTIMIZATION_SWITCHES:
        if key not in SOUND_OPTIONS:
            options[key] = False
    options.pop("external_safe_paths", None)
    options.pop("external_solution_paths", None)
    options["trusted_edges_for_safety"] = set()
    # the exact-flow machinery (utils/exactflow.py) runs a minimum flow decomposition of f alone: off
    options["exact_flow_mfd_time_limit"] = 0
    options["exact_flow_pfc_gate"] = False
    options["annotated_paths"] = True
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
        list(range(model.num_annotated_paths)), name_prefix="annw", lb=0,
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
    if model.novel_path_penalty > 0 or model.novel_path_min_relative_weight > 0:
        model.novel_used_vars = model.solver.add_variables(
            list(range(model.k)), name_prefix="novel_used", lb=0, ub=1, var_type="binary")
        min_w = model.novel_path_min_relative_weight * model.annotated_total_flow
        for i in range(model.k):
            model.solver.add_constraint(path_weights_vars[i] <= weight_ub * model.novel_used_vars[i],
                                        name=f"novel_used_ub_i={i}")
            if min_w > 0:
                model.solver.add_constraint(path_weights_vars[i] >= min_w * model.novel_used_vars[i],
                                            name=f"novel_used_lb_i={i}")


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
    try:
        from flowpaths.utils import constrainedcovers
        blocks = [block for c in constraints for block in constrainedcovers.contiguous_blocks(c)]
        size, _ = constrainedcovers.edge_min_cover(model.G, required_edges=(), constraints=blocks)
        if size is not None:
            return max(1, int(size))
    except Exception as e:  # a lower bound only
        utils.logger.debug(f"{__name__}: the constraint cover lower bound failed: {e}")
    return 1


def encode_slack_variables(model):
    """kMinPathError: the slack variables of the annotated paths (continuous, >= 0)."""
    big = float(model.max_flow_value) * (model.k + model.num_annotated_paths + 1)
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
        return max(1, int(width))
    except Exception as e:  # a lower bound only
        utils.logger.debug(f"{__name__}: the free-path width lower bound failed: {e}")
        return 1

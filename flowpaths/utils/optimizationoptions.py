"""
Registry of the keys recognized in the `optimization_options` dictionary of the models.

Unknown keys are ignored by the models, so a misspelled key silently leaves the corresponding optimization at its
default value. To catch this, the model constructors pass `optimization_options` through
`process_optimization_options()`, which replaces alternative key names by their canonical name, and logs a warning
for every key that is not in this registry.

To add a new optimization option, add its key to `OPTIMIZATION_OPTIONS` (and document it in
`docs/solver-options-optimizations.md`). Keys that the models only set internally, to pass information to their parent
classes or to the models they create, go in `INTERNAL_OPTIMIZATION_OPTIONS`. If you implement your own model and read
your own keys from `optimization_options`, register them with `register_optimization_options()`.
"""

import difflib
from flowpaths.utils.logging import logger

# Options that users can set. Their default values are class attributes of the models reading them.
OPTIMIZATION_OPTIONS = {
    # "default" (the static defaults below) or "auto" (the feature-based choice, see flowpaths/utils/automode.py)
    "mode",
    # Exact small-k loss DP (DAG kLAE: k <= 2; exact kLS: k = 1), including
    # full mandatory contiguous constraints at k=1 or integer-weight kLAE at k=2.
    "optimize_with_smallk_loss_dp",
    "smallk_loss_dp_time_limit",
    # kLeastAbsErrors with fixed annotated weights: the residual reformulation (flowpaths/utils/annotatedpaths.py)
    "optimize_with_annotated_residual",
    # kLeastAbsErrors in annotated mode: the path-selection reformulation when the required subpaths are source-to-sink
    # paths (flowpaths/utils/pathselection.py; opt-in)
    "optimize_with_annotated_path_selection",
    # kMinDiscordantNodes / MinPathsMinDiscordantNodes (notes/43)
    "discordance_gurobi_indicators",
    "optimize_with_constraint_closure",
    "optimize_with_discordance_heuristic_start",
    "discordance_k_search",
    # AbstractPathModelDAG (all models on DAGs)
    "optimize_with_safe_paths",
    "optimize_with_safe_sequences",
    "optimize_with_safe_zero_edges",
    "optimize_with_subpath_constraints_as_safe_sequences",
    "optimize_with_safety_as_subpath_constraints",
    "optimize_with_safety_from_largest_antichain",
    # AbstractPathModelDAG and AbstractWalkModelDiGraph: the choice of the safe lists fixed to distinct layers
    # (see flowpaths/utils/safeselection.py; "largest_antichain" = optimize_with_safety_from_largest_antichain)
    "safe_lists_selection",
    "safe_lists_selection_time_limit",
    "optimize_with_symmetry_breaking_lexicographic_paths",
    "optimize_with_symmetry_breaking_weight_order",
    "optimize_with_symmetry_breaking_cut_order",
    "optimize_with_lp_tightening_constraints",
    # AbstractPathModelDAG, with partially used subpath constraints (flowpaths/utils/subpathused.py): binary u_j, the
    # constraints used by every considered solution made hard, and (MinPathCover) the greedy cover as an upper bound
    "subpath_constraints_used_binary",
    "optimize_with_forced_used_constraints",
    "optimize_with_used_constraints_cover_bound",
    # AbstractPathModelDAG: clique cuts of pairwise-incompatible subpath constraints (any constraints)
    "optimize_with_constraint_clique_cuts",
    # AbstractPathModelDAG (the models supporting contraction, see flowpaths/utils/contraction.py)
    "optimize_with_unitig_contraction",
    "optimize_with_y_to_v_contraction",
    # AbstractPathModelDAG and AbstractWalkModelDiGraph (the models with path/walk weights)
    "optimize_with_tight_weight_bounds",
    # AbstractPathModelDAG and AbstractWalkModelDiGraph (all models): re-fit the weights of a numerically invalid solution
    # (see AbstractSourceSinkModel._polish_invalid_solution())
    "path_polishing",
    "path_polishing_resolve",
    # AbstractPathModelDAG and AbstractWalkModelDiGraph, for the models declaring the hooks of flowpaths/utils/safetycuts.py
    # (exact flow edges, path weights: kFlowDecomp, kFlowDecompCycles, thus MinFlowDecomp and MinFlowDecompCycles)
    "optimize_with_safety_excess_cuts",
    "safety_excess_cuts_mode",
    "safety_excess_cuts_max_paths",
    # AbstractPathModelDAG and AbstractWalkModelDiGraph, for the models declaring the exact flow edges of
    # flowpaths/utils/safetycuts.py (see flowpaths/utils/flowtigs.py; on DAGs, "optimize_with_flow_safe_paths" below is also
    # read by the core)
    "optimize_with_flowtigs",
    "flowtigs_max_walks",
    # AbstractPathModelDAG (as above, on DAGs only)
    "optimize_with_exact_cut_weights",
    "exact_cut_weights_max_cuts",
    # AbstractPathModelDAG (as above, on DAGs only; see flowpaths/utils/antichains.py), and the lower bound of MinFlowDecomp
    "optimize_with_antichain_weights",
    "antichain_weights_pairing",
    # AbstractPathModelDAG and AbstractWalkModelDiGraph, for the models declaring the hooks of flowpaths/utils/safetyrestarts.py
    # (the models with objective-bound trusted edges: kLeastAbsErrors, kLeastSquares and their versions with cycles)
    "optimize_with_safety_restarts",
    "safety_restarts_phase_time",
    "safety_restarts_max_rounds",
    # kLeastAbsErrors, kLeastAbsErrorsCycles (see flowpaths/utils/objectivebound.py)
    "optimize_with_objective_bound_trusted_edges",
    "objective_bound_incumbent_time",
    "objective_bound_heuristics",
    # kLeastAbsErrors (on DAGs): the U-trusted sequences (see flowpaths/utils/trustedsequences.py)
    "optimize_with_objective_bound_trusted_sequences",
    "objective_bound_trusted_sequences_seeds",
    "objective_bound_trusted_sequences_time_limit",
    # kFlowDecomp (and thus MinFlowDecomp); "optimize_with_flow_safe_paths" is read by AbstractPathModelDAG, for the
    # models declaring exact flow edges
    "optimize_with_greedy",
    "optimize_with_flow_safe_paths",
    # AbstractPathModelDAG, research prototype (flowpaths/research/flowsafesequences.py)
    "optimize_with_flow_safe_sequences",
    # AbstractPathModelDAG, for the models declaring exact flow edges, with subpath constraints: the FDSC-safe paths
    # (flowpaths/utils/fdscsafety.py)
    "optimize_with_fdsc_safe_paths",
    "fdsc_safe_paths_time_limit",
    "fdsc_safe_paths_mode",
    # AbstractPathModelDAG: the safety propagation after the anchors (see flowpaths/utils/safetypropagation.py); the last
    # last one is read by MinFlowDecomp
    "optimize_with_coverage_propagation",
    "optimize_with_private_edge_bounds",
    "optimize_with_disaggregated_subpath_constraints",
    "optimize_with_subpath_witness_pruning",
    "optimize_with_partial_coverage_mandatory_edges",
    "optimize_with_witness_order_symmetry_breaking",
    "optimize_with_safety_items_as_witnesses",
    "private_edge_bounds_warm_start",
    "propagation_skip_infeasible_k",
    "flow_safe_sequences_seeds",
    "flow_safe_sequences_time_limit",
    # AbstractPathModelDAG: pool producers and extension (flowpaths/utils/safetyproducers.py): the k-cover safe lists
    # (Caceres et al., TCBB 2022, on the cover graph of the trusted edges) and the extension of every safe list
    "optimize_with_k_cover_safety",
    "k_cover_safety_time_limit",
    "k_cover_safety_max_arcs",
    "optimize_with_safe_lists_extension",
    # ... and the safe paths of R'_struct(k) with the subpath constraints, gated; engine "flow" (minimum flows,
    # flowpaths/utils/constrainedcovers.py, the default) or "ilp" (the ILP group testing of flowpaths/research/coversafety.py)
    "optimize_with_cover_safety",
    "cover_safety_time_limit",
    "cover_safety_gate",
    "cover_safety_engine",
    # MinFlowDecomp, MinFlowDecompCycles
    "optimize_with_given_weights",
    "use_min_gen_set_lowerbound",
    "use_flow_width_lowerbound",
    "use_weighted_cut_lowerbound",
    # MinFlowDecomp, MinPathCover: pairwise-incompatible safe lists as a lower bound on k (see flowpaths/utils/safeselection.py)
    "use_safe_lists_lowerbound",
    # MinFlowDecomp: with use_safe_lists_lowerbound, compute it from the pool alone, before MFDW and the loop over k
    "safe_lists_lowerbound_first",
    # MinFlowDecomp, MinFlowDecompCycles, kMinPathError, kLeastAbsErrors (and their versions with cycles)
    "optimize_with_component_split",
    # kMinPathError, kLeastAbsErrors (and their versions with cycles)
    "optimize_with_component_dp",
    # MinFlowDecomp, MinFlowDecompCycles, NumPathsOptimization (the loops over the number k of paths)
    "optimize_with_cache_across_k",
    # NumPathsOptimization
    "optimize_with_mip_start_from_previous_k",
    # MinFlowDecomp
    "optimize_with_mfdw",
    "optimize_with_given_weight_quotient",
    "given_weight_quotient_single_class_lp",
    "mfdw_time_limit",
    # MinFlowDecomp: the catfish heuristic as an upper bound and as a source of MFDW weights (see flowpaths/utils/catfishheuristic.py)
    "optimize_with_catfish",
    "catfish_time_limit",
    "optimize_with_affine_decomposition",
    "affine_max_paths",
    "affine_time_limit",
    "affine_use_ilp",
    "optimize_with_junction_refinement",
    "junction_refinement_time_limit",
    "optimize_with_junction_mfdw_rescue",
    "junction_mfdw_rescue_time_limit",
    "catfish_mfdw_weights",
    # MinFlowDecomp with contiguous subpath constraints: the bridge reduction of Williams et al. as an upper bound (see
    # flowpaths/utils/fdscsafety.py)
    "optimize_with_fdsc_heuristic",
    "fdsc_heuristic_method",
    "fdsc_heuristic_time_limit",
    # MinFlowDecomp: cheap greedy variants as an upper bound and as a source of MFDW weights (see flowpaths/utils/pathlp.py)
    "optimize_with_heuristic_weights",
    # MinFlowDecomp: the constrained width as a lower bound (alias: optimize_with_constrained_cover_skip)
    "use_constrained_width_lowerbound",
    # MinFlowDecomp: the k-independent feasibility check of the subpath constraints (see flowpaths/utils/constraintflow.py)
    "check_constraint_flow_feasibility",
    # MinPathCover, kPathCover: one minimum flow instead of the ILP (contiguous subpath constraints with full coverage;
    # see flowpaths/utils/constrainedcovers.py)
    "optimize_with_min_flow_cover",
    # AbstractPathModelDAG (all models on DAGs), kPathCover, MinPathCover: fill the gaps of the subpath constraints that
    # have a unique bridge (exact; see flowpaths/utils/constraintgaps.py)
    "optimize_with_constraint_gap_filling",
    # MinFlowDecomp: the split weights at k = w + j (see flowpaths/utils/splitweights.py)
    "optimize_with_split_weights",
    "use_split_weights_lowerbound",
    "split_weights_max_extra",
    "split_weights_time_limit",
    "split_weights_mfdw_time_limit",
    "split_weights_max_values",
    # MinFlowDecomp: the mandatory-free antichain bound and the cut-anchored decision (see flowpaths/utils/splitfreecover.py)
    "use_mandatory_free_lowerbound",
    "mandatory_free_time_limit",
    "optimize_with_anchored_split",
    "anchored_split_min_extra",
    "anchored_split_max_extra",
    "anchored_split_time_limit",
    "anchored_split_static_pair_time_limit",
    # Optional non-widest cut scan and complete saturated residual-weight classes.
    "use_split_cut_scan_lowerbound",
    "optimize_with_split_weight_classes",
    "split_cut_scan_time_limit",
    "split_cut_scan_max_extra",
    "split_weight_classes_time_limit",
    "split_weight_classes_max_values",
    "split_weight_classes_max_columns",
    # MinFlowDecomp: the path LP (column generation) as a lower bound (see flowpaths/utils/pathlp.py)
    "use_path_lp_lowerbound",
    "path_lp_time_limit",
    # MinFlowDecomp: the restricted-weight probe before the kFlowDecomp ILP at every k (see flowpaths/utils/restrictedweights.py)
    "optimize_with_restricted_weights_probe",
    "restricted_weights_set",
    "restricted_weights_time_fraction",
    "restricted_weights_time_limit",
    "restricted_weights_encoding",
    "restricted_weights_free_layers",
    "restricted_weights_engine",
    # kFlowDecomp (and thus MinFlowDecomp): forced path weights (see flowpaths/utils/restrictedweights.py)
    "optimize_with_forced_weights",
    "optimize_with_forced_weight_counts",
    "use_min_gen_set_lowerbound_partition_constraints",
    "use_min_gen_set_lowerbound_partition_constraints_min_constraint_len",
    "use_min_gen_set_lowerbound_partition_constraints_limit_num_constraints",
    "min_gen_set_remove_sums_of_two",
    "use_subgraph_scanning_lowerbound",
    "use_subgraph_scanning_weights_in_given_weights_optimization",
    # MinFlowDecompCycles
    "optimize_with_given_weights_num_free_walks",
    "add_min_gen_set_to_given_weights",
    # AbstractWalkModelDiGraph (all models on graphs with cycles); it also reads
    # "optimize_with_safe_sequences" and "optimize_with_safety_from_largest_antichain"
    "optimize_with_safe_sequences_allow_geq_constraints",
    "optimize_with_safe_sequences_fix_via_bounds",
    "optimize_with_safe_sequences_fix_zero_edges",
    "optimize_with_safety_as_subset_constraints",
    "optimize_with_max_safe_antichain_as_subset_constraints",
    # the smallest walk weight assumed by the multiplicity bounds with float weights (not an optimization)
    "walk_multiplicity_min_weight",
    "walk_multiplicity_cap",
    "walk_positive_weight_floor",
    # AbstractPathModelDAG (kLeastAbsErrors, kMinPathError, kLeastSquares, kMinDiscordantNodes; see
    # flowpaths/utils/givenweightssafety.py)
    "optimize_with_given_weights_safety",
    "given_weights_safety_time_limit",
    "given_weights_safety_min_size",
    "given_weights_safety_deferral_time",
    # flowpaths.research.GivenWeightsSafety (research prototype)
    "compute_lower_bound",
    "heuristics",
    "refit_heuristic_weights",
    "use_prechecks",
    "use_solution_pool",
    # AbstractPathModelDAG and AbstractWalkModelDiGraph (all models with path/walk products, see
    # flowpaths/utils/productflowconservation.py), and kInexactFlowDecomp
    "optimize_with_product_flow_conservation",
    "product_flow_conservation_families",
    # MinFlowDecomp (a certificate), kMinPathError, kLeastAbsErrors, kLeastSquares (an incumbent: MIP start, and the
    # upper bound U of the objective-bound trusted edges): one minimum path cover, then the best weights of its paths
    # (see flowpaths/utils/coverweights.py); the MIP start of the best objective-bound heuristic solution (kLAE, kLS)
    "optimize_with_cover_weights",
    "optimize_with_heuristic_mip_start",
    "cover_weights_time_limit",
    "cover_weights_required",
    "optimize_with_anchored_heuristic_start",
    # kInexactFlowDecomp (research/robust-fd)
    "optimize_with_inexact_flow_safe_paths",
    "optimize_with_weight_sum_lowerbound",
    # NumPathsOptimization (read from the optimization options of its models): decide the delta stopping rule with
    # bounds (a lower bound valid for every k, then the threshold as objective cutoff), see numpathsoptimization.py
    "optimize_with_delta_bounds",
    # MinFlowDecomp: integer weights when the weights are float but every flow value is integral (see utils/automode.py)
    "optimize_with_integer_weights_for_integral_flows",
    # kLeastAbsErrors, kLeastSquares, kMinPathError (on DAGs): error models on exact flows (see utils/exactflow.py):
    # the zero-error certificate, the MFD step within a time limit, and the product flow conservation gate
    "optimize_with_exact_flow_certificate",
    "exact_flow_mfd_time_limit",
    "exact_flow_mfd_method",
    "exact_flow_pfc_gate",
}

# Keys set by the models themselves (to pass data to their parent classes or to the models they create internally).
# They are legitimate, but users of the concrete models normally do not set them.
INTERNAL_OPTIMIZATION_OPTIONS = {
    "trusted_edges_for_safety",
    "external_safe_paths",
    "external_solution_paths",
    "allow_empty_paths",
    "allow_empty_walks",
    "given_weights",
    "lowerbound_k",
    "path_cover_mip_start_paths",
    "preprocessing_cache",
    # kFlowDecomp: only the pool of safe lists and its selection, no ILP (MinFlowDecomp, safe_lists_lowerbound_first)
    "safe_lists_pool_only",
    "objective_upper_bound_source",
    # the paths and weights of the solution whose objective value is the objective upper bound (safety restarts)
    "objective_upper_bound_solution",
    # the weight domain of the restricted-weight probe, and "every path has positive weight" (the kFlowDecomp models of
    # the loop over k of MinFlowDecomp), see flowpaths/utils/restrictedweights.py
    "restricted_weights_domain",
    "positive_path_weights",
    # the minimum cover computed by the first kPathCover model of MinPathCover (optimize_with_min_flow_cover)
    "min_flow_cover",
    # the objective cutoff of the main (M)ILP (NumPathsOptimization with optimize_with_delta_bounds)
    "objective_cutoff",
    # the objective target of the main (M)ILP (stop at a solution within it; MinPathsMinDiscordantNodes, the lower
    # bound on the number of discordant nodes over all k)
    "objective_target",
    # kMinDiscordantNodes: margins inside the concordance intervals of some nodes (MinPathsMinDiscordantNodes, notes/43)
    "discordance_margins",
    # MinFlowDecomp: stop the loop over k above this value (the MFD step of flowpaths/utils/exactflow.py)
    "exact_flow_max_k",
}

# Alternative key names, mapped to the canonical key that the models read.
OPTIMIZATION_OPTION_ALIASES = {
    "optimize_with_symmetry_breaking": "optimize_with_symmetry_breaking_lexicographic_paths",
    "optimize_with_guessed_weights": "optimize_with_given_weights",
    # (research/mfd-loop: the kPathCover ILP per k became one minimum flow, a lower bound)
    "optimize_with_constrained_cover_skip": "use_constrained_width_lowerbound",
}

# Aliases that are deprecated: using them logs a warning.
DEPRECATED_OPTIMIZATION_OPTION_ALIASES = {
    "optimize_with_guessed_weights",
}


def register_optimization_options(*keys: str):
    """
    Registers additional keys of `optimization_options` (for example, keys read by your own model), so that
    they do not trigger the warning for unknown keys.
    """
    OPTIMIZATION_OPTIONS.update(keys)


def get_known_optimization_options() -> set:
    """
    Returns the set of all recognized keys of `optimization_options`, including internal keys and aliases.
    """
    return OPTIMIZATION_OPTIONS | INTERNAL_OPTIMIZATION_OPTIONS | set(OPTIMIZATION_OPTION_ALIASES)


def process_optimization_options(optimization_options: dict, caller: str = "flowpaths") -> dict:
    """
    Returns a (shallow) copy of `optimization_options`, in which every alternative key name is replaced by its
    canonical name. It does not raise errors; instead, it logs a warning for:

    - every deprecated key name;
    - every alternative key name given together with its canonical name (the canonical one is used);
    - every unknown key (it is kept in the returned dictionary, but no model reads it).

    Parameters
    ----------
    - `optimization_options: dict`

        The dictionary of optimization options passed to a model. `None` is treated as an empty dictionary.

    - `caller: str`, optional

        Name of the model, used in the log messages.
    """
    if optimization_options is None:
        return {}

    processed_options = dict(optimization_options)
    known_options = get_known_optimization_options()

    for key in optimization_options:
        if key in OPTIMIZATION_OPTION_ALIASES:
            canonical_key = OPTIMIZATION_OPTION_ALIASES[key]
            value = processed_options.pop(key)
            if canonical_key in optimization_options:
                logger.warning(
                    f"{caller}: both optimization options '{key}' and '{canonical_key}' are set; using '{canonical_key}'."
                )
                continue
            if key in DEPRECATED_OPTIMIZATION_OPTION_ALIASES:
                logger.warning(
                    f"{caller}: optimization option '{key}' is deprecated; use '{canonical_key}' instead."
                )
            processed_options[canonical_key] = value
        elif key not in known_options:
            suggestion = difflib.get_close_matches(str(key), sorted(known_options), n=1)
            hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
            logger.warning(
                f"{caller}: unknown optimization option '{key}' is ignored.{hint} "
                f"See the documentation page 'Solver options and optimizations' for the recognized options."
            )

    return processed_options

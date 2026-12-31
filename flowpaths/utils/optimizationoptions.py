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
from flowpaths.utils import optimizationmode
from flowpaths.utils.logging import logger

# Options that users can set. Their default values are class attributes of the models reading them.
OPTIMIZATION_OPTIONS = {
    # All models (flowpaths/utils/optimizationmode.py)
    "mode",
    # AbstractPathModelDAG (all models on DAGs)
    "optimize_with_safe_paths",
    "optimize_with_safe_sequences",
    "optimize_with_safe_zero_edges",
    "optimize_with_subpath_constraints_as_safe_sequences",
    "optimize_with_safety_as_subpath_constraints",
    "optimize_with_safety_from_largest_antichain",
    # AbstractPathModelDAG and AbstractWalkModelDiGraph (flowpaths/utils/safeselection.py)
    "safe_lists_selection",
    "safe_lists_selection_time_limit",
    "optimize_with_symmetry_breaking_lexicographic_paths",
    "optimize_with_lp_tightening_constraints",
    "optimize_with_constraint_gap_filling",
    # AbstractPathModelDAG and AbstractWalkModelDiGraph (the models with path/walk weights)
    "optimize_with_tight_weight_bounds",
    # AbstractPathModelDAG and AbstractWalkModelDiGraph (flowpaths/utils/productflowconservation.py)
    "optimize_with_product_flow_conservation",
    "product_flow_conservation_families",
    # AbstractPathModelDAG and AbstractWalkModelDiGraph, for the models supporting it (flowpaths/utils/contraction.py)
    "optimize_with_unitig_contraction",
    # kPathCover (and thus MinPathCover)
    "optimize_with_min_flow_cover",
    # kFlowDecomp (and thus MinFlowDecomp)
    "optimize_with_greedy",
    "optimize_with_flow_safe_paths",
    # kFlowDecomp, kInexactFlowDecomp (and thus MinFlowDecomp, MinInexactFlowDecomp; flowpaths/utils/weightorder.py)
    "optimize_with_weight_order_rules",
    "weight_order_rules",
    # kMinPathError (flowpaths/utils/pathcounts.py)
    "optimize_with_path_count_bounds",
    # MinFlowDecomp
    "optimize_with_component_split",
    "use_flow_width_lowerbound",
    "use_weighted_cut_lowerbound",
    "use_safe_lists_lowerbound",
    "optimize_with_mfdw",
    "optimize_with_equal_flow_splits",
    "equal_flow_splits_start_time",
    "equal_flow_splits_rules",
    "mfdw_time_limit",
    "optimize_with_catfish",
    "catfish_time_limit",
    "optimize_with_fdsc_heuristic",
    "fdsc_heuristic_time_limit",
    "optimize_with_restricted_weights_probe",
    "restricted_weights_set",
    "restricted_weights_time_fraction",
    "restricted_weights_time_limit",
    "use_split_weights_lowerbound",
    "optimize_with_split_weights",
    "split_weights_max_extra",
    "split_weights_time_limit",
    "split_weights_mfdw_time_limit",
    "use_mandatory_free_lowerbound",
    "optimize_with_anchored_split",
    "optimize_with_affine_decomposition",
    "affine_max_paths",
    "affine_time_limit",
    "affine_max_edges",
    "affine_max_dimension",
    "use_split_cut_scan_lowerbound",
    "optimize_with_split_weight_classes",
    "split_cut_scan_time_limit",
    "split_cut_scan_max_extra",
    "split_weight_classes_time_limit",
    "split_weight_classes_max_values",
    "split_weight_classes_max_columns",
    "hard_mfd_min_width",
    "hard_mfd_min_gap",
    "hard_mfd_max_edges",
    "optimize_with_junction_refinement",
    "junction_refinement_time_limit",
    "optimize_with_junction_mfdw_rescue",
    "junction_mfdw_rescue_time_limit",
    # MinFlowDecomp, MinFlowDecompCycles
    "optimize_with_given_weights",
    "use_min_gen_set_lowerbound",
    # MinFlowDecomp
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
    # kLeastAbsErrors, kLeastSquares and their versions with cycles (flowpaths/utils/objectivebound.py)
    "optimize_with_objective_bound_trusted_edges",
    "objective_bound_heuristics",
    # the same models: what all flows of cost at most the upper bound have in common (flowpaths/utils/flowtrust.py)
    "optimize_with_flow_trusted_edges",
    "optimize_with_flow_trusted_paths",
    "optimize_with_flow_intervals",
    "optimize_with_nearest_flow_certificate",
    # kLeastAbsErrors, kLeastSquares and their models on graphs with cycles (flowpaths/utils/conditionalanchors.py)
    "optimize_with_conditional_anchors",
    "flow_trust_time_limit",
    # kLeastAbsErrors, kLeastSquares, kMinPathError on DAGs: zero-error certificate on exact flows (utils/exactflow.py)
    "optimize_with_exact_flow_certificate",
    "exact_flow_mfd_time_limit",
    # kLeastAbsErrors, kLeastSquares on DAGs: exact small-k loss dynamic programs (utils/smallklossdispatch.py)
    "optimize_with_smallk_loss_dp",
    "smallk_loss_dp_time_limit",
    # kLeastAbsErrors, kLeastSquares on DAGs: product flow conservation off on exact flows (utils/exactflow.py)
    "exact_flow_pfc_gate",
    # NumPathsOptimization (read from the optimization options of the models): the delta rule decided with bounds
    "optimize_with_delta_bounds",
    # kLeastAbsErrors: MIP start of the best objective-bound heuristic solution (default: with subpath constraints)
    "optimize_with_heuristic_mip_start",
    # kLeastAbsErrors, kLeastSquares on DAGs with integer weights: given-weights safety R_agg
    # (flowpaths/utils/givenweightssafety.py); its time budget, size gate and deferral (kLeastAbsErrors)
    "optimize_with_given_weights_safety",
    "given_weights_safety_time_limit",
    "given_weights_safety_min_size",
    "given_weights_safety_deferral_time",
    # kLeastAbsErrors, kLeastSquares and their models on graphs with cycles: upper bound from a local search
    # (flowpaths/utils/losslocalsearch.py, walklocalsearch.py)
    "optimize_with_loss_local_search",
    "loss_local_search_start_time",
    "loss_local_search_time_limit",
    "loss_local_search_refutation",
    # kMinPathError, kMinPathErrorCycles: upper bound from a local search (flowpaths/utils/slacksearch.py)
    "optimize_with_slack_local_search",
    "slack_local_search_start_time",
    "slack_local_search_time_limit",
    # kLeastSquares on DAGs: upper bound from SparseFlowDecomp (flowpaths/utils/sparseupperbound.py)
    "optimize_with_sparse_upper_bound",
    # MinPathsMinDiscordantNodes (flowpaths/utils/constraintclosure.py)
    "optimize_with_constraint_closure",
    # SparseFlowDecomp
    "early_stopping",
    # kInexactFlowDecomp and MinInexactFlowDecomp (flowpaths/utils/inexactflow.py); they also read "optimize_with_greedy",
    # "optimize_with_flow_safe_paths", "optimize_with_catfish", "catfish_time_limit", "optimize_with_component_split",
    # "use_weighted_cut_lowerbound", "use_flow_width_lowerbound" and "use_safe_lists_lowerbound"
    "optimize_with_interval_tightening",
    "optimize_with_zero_edge_pruning",
    "optimize_with_exact_flow_delegation",
    "optimize_with_weight_sum_lowerbound",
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
    # the minimum flow cover computed by MinPathCover, passed to its kPathCover model (see optimize_with_min_flow_cover)
    "min_flow_cover",
    # the source of `objective_upper_bound` (set by NumPathsOptimization, see flowpaths/utils/objectivebound.py)
    "objective_upper_bound_source",
    # the objective cutoff of the model for k + 1 (set by NumPathsOptimization, see its optimize_with_delta_bounds)
    "objective_cutoff",
    # a solution (walks, weights) installed as heuristic solution of the objective bound (set by the deferral of the
    # given-weights safety of kLeastAbsErrors: the incumbent of its first solve; or by its local search)
    "objective_upper_bound_solution",
    # the sparse upper bound already computed for the same instance (set by the deferral of the given-weights safety
    # of kLeastSquares for the model that it rebuilds, see flowpaths/utils/sparseupperbound.py)
    "sparse_upper_bound_solution",
    # the preprocessed instance of MinInexactFlowDecomp, passed to its kInexactFlowDecomp models
    "inexact_flow_instance",
    # set by the loops over k of MinFlowDecomp and MinInexactFlowDecomp for their models with k paths: no solution with
    # fewer paths exists (see flowpaths/utils/weightorder.py)
    "no_solution_with_fewer_paths",
}

# Alternative key names, mapped to the canonical key that the models read.
OPTIMIZATION_OPTION_ALIASES = {
    "optimize_with_symmetry_breaking": "optimize_with_symmetry_breaking_lexicographic_paths",
    "optimize_with_guessed_weights": "optimize_with_given_weights",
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
    canonical name. It raises a `ValueError` for an unknown `"mode"`, and logs a warning for:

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

    optimizationmode.check_mode(processed_options)
    return processed_options

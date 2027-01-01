# Solver options and optimizations

Flowpaths solves most problems with (Mixed) Integer Linear Programming ((M)ILP) solvers. You can pass options for these solvers with the dictionary `solver_options`, and you can change the optimizations of the models with the dictionary `optimization_options`. A typical user does not need to change any of them.

## 1. Solver options

The dictionary `solver_options` can have the following keys:

- `"external_solver"` (str): The solver: `"highs"`, `"cpsat"`, `"gurobi"` (requires `gurobipy` and a license), or `"auto"`. Defaults to `"auto"`, see [below](#11-the-cp-sat-solver-and-the-automatic-choice-of-the-solver).
- `"threads"` (int): Number of threads to use. Defaults to 4.
- `"time_limit"` (int): Time limit for solving, in seconds. Defaults to infinity.
- `"tolerance"` (float): Tolerance for the MIP gap, integrality and feasibility. Defaults to `1e-6`, and must be at least `1e-9`. CP-SAT is exact and ignores it.
- `"presolve"` (str): Presolve option of HiGHS. Defaults to `"choose"`.
- `"log_to_console"` (str): Whether the solver prints its log. Defaults to `"false"`.
- `"gurobi_params"` (dict): Further parameters of Gurobi.
- `"cpsat_params"` (dict): Further [parameters of CP-SAT](https://github.com/google/or-tools/blob/stable/ortools/sat/sat_parameters.proto), for example `{"random_seed": 1}`.
- `"cpsat_real_step"` (float): The step of real weights with CP-SAT, see [below](#11-the-cp-sat-solver-and-the-automatic-choice-of-the-solver). Defaults to `0.01`.
- `"highs_run_rens"` (bool): Whether HiGHS runs its heuristic RENS. Defaults to `False`, because it can ignore the time limit.
- `"highs_presolve_aggregator"` (bool): Whether HiGHS uses the presolve rule *aggregator*. Defaults to `False`, because with this rule HiGHS sometimes reports that a feasible model is infeasible.

Example:

``` python
solver_options = {
    "threads": 8,
    "time_limit": 3600,
}

your_model = fp.kMinPathError(
    G=graph,
    k=5,
    flow_attr="flow",
    solver_options=solver_options,
)
```

!!! warning "Time limit"
    If the time limit is reached, `your_model.is_solved()` is `False`. For the models with a fixed number of paths, `your_model.solver.get_model_status()` is then `"kTimeLimit"`. In this case, pass a larger `"time_limit"`.

!!! warning "Tolerance and very large flow values"
    HiGHS and Gurobi compute with floating-point numbers. We do not recommend a `"tolerance"` below `1e-6`, since HiGHS then sometimes returned solutions that were not optimal. Flow values of about 10<sup>9</sup> or more can also lead to wrong answers. Divide such values by a common factor, or round them, before solving the model.

### 1.1. The CP-SAT solver, and the automatic choice of the solver

[CP-SAT](https://developers.google.com/optimization/cp/cp_solver) is the open-source solver of Google's OR-Tools. It is installed together with flowpaths on all platforms for which OR-Tools has a package.

With `"external_solver": "auto"`, flowpaths uses **CP-SAT for integer weights, and HiGHS for real weights**, with these exceptions:

- `kMinPathError` uses CP-SAT also for real weights.
- `kLeastAbsErrors`, `kLeastSquares` and their versions with cycles use CP-SAT only if the flow values are also integers.
- `MinErrorFlow` uses CP-SAT only for integer weights and flow values, and if `few_flow_values_epsilon` is given.
- `MinPathCoverCycles` uses CP-SAT.
- `kPathCover`, `MinPathCover`, `kPathCoverCycles`, `MinSetCover`, and your own models use HiGHS.

HiGHS is also used if OR-Tools is not installed, if you pass an option of HiGHS, or if the numbers are too large for CP-SAT. After solving, `solve_statistics["external_solver"]` and `solve_statistics["external_solver_reason"]` tell which solver was used, and why. To choose the solver yourself, pass for example:

``` python
model = fp.MinFlowDecomp(graph, flow_attr="flow", solver_options={"external_solver": "highs"})
```

CP-SAT has only integer variables, and it is exact. If you choose it for a model that it cannot solve, the model raises a `ValueError`. It supports:

- **Integer weights** in all models. The error models above and `MinErrorFlow` also need integer flow values, and `kMinPathError` needs integer `path_length_factors`.
- **Real weights** in `kMinPathError` and `kLeastAbsErrors`. The weights are first restricted to multiples of `"cpsat_real_step"`, and then the best real weights for the resulting paths are computed. The objective value can thus be slightly larger than the optimum. In `kMinPathError`, the difference is at most `solve_statistics["objective_error_limit"]`. A smaller step is more accurate.

## 2. Optimizations

Flowpaths implements several optimizations that reduce the search space of the (M)ILPs, based on the structure of the graph. They are exact: the optimal objective value is the same with and without them. See the [References](references.md) for the papers introducing them. Example:

``` python
optimization_options = {
    "optimize_with_safe_sequences": False,
    "optimize_with_greedy": False,
}

your_model = fp.MinFlowDecomp(
    G=graph,
    flow_attr="flow",
    optimization_options=optimization_options,
)
```

Options that a model does not use have no effect. Keys that are not on this page are ignored, with a warning in the [log](utils.md#logging). Many optimizations write their outcome in the dictionary `solve_statistics` of the model. If a model is solved without an (M)ILP, its dictionaries of variables (such as `edge_vars`) are empty; use `get_solution()`.

Two keys have a second name: `"optimize_with_symmetry_breaking"` for `"optimize_with_symmetry_breaking_lexicographic_paths"`, and `"optimize_with_guessed_weights"` (deprecated) for `"optimize_with_given_weights"`.

A default `None` means that the model decides, depending on the solver and the graph.

<a id="20-the-modes-auto-and-extended"></a>

### 2.1 The modes `"auto"` and `"extended"`

``` python
optimization_options = {"mode": "extended"}
```

- `"auto"` (default): a small set of optimizations.
- `"extended"` (experimental): also the optimizations marked with *extended* below. They can help on some hard graphs, and can change between versions.

Both modes give the same optimal objective value. An option that you pass yourself has priority over the mode. With HiGHS, the two modes are the same.

### 2.2 All models

**Safety.** A path, or a sequence of edges, is *safe* if it appears in some path of every solution. Safe sequences that cannot appear in the same path are fixed to different paths of the (M)ILP. To compute them, a model needs edges that are in every solution, which we call *trusted*:

- all edges with non-zero flow, in the flow decomposition models and in `kMinPathError`;
- all edges, in the path covers and in `kMinDiscordantNodes` and `MinPathsMinDiscordantNodes`;
- in `kLeastAbsErrors` and `kLeastSquares`, the edges that the model proves to be in every optimal solution (see [Section 2.4](#24-k-least-absolute-errors-and-k-least-squares)), those passed with `trusted_edges_for_safety`, and those of the constraints that must be covered entirely.

The same holds for the versions with cycles. Ignored edges are not trusted.

| Key | Default | What it does |
|---|---|---|
| `"optimize_with_safe_sequences"` | `True` | Uses the maximal safe sequences. |
| `"safe_lists_selection"` | depends on the model | How to choose the safe sequences to fix: `"antichain"`, `"largest_antichain"`, `"incompatible_count"`, `"incompatible_weight"` or `"incompatible_lex"`. The first two choose them from an antichain of edges. The others find a best set of sequences that cannot appear in the same path, and maximize the number of sequences, the number of fixed variables, or first one and then the other. |
| `"safe_lists_selection_time_limit"` | `5.0` | Time limit for this choice, in seconds. |
| `"optimize_with_safety_from_largest_antichain"` | `False` | The same as `"safe_lists_selection": "largest_antichain"`. |
| `"optimize_with_tight_weight_bounds"` | `True` | Bounds the weight of every path by the largest flow value. |
| `"optimize_with_product_flow_conservation"` | `None` | For every path, the weight times the edge variables is a flow. Adds this as constraints. |
| `"product_flow_conservation_families"` | `None` (all) | The variables to which this applies: a list with `"weights"` and / or `"slacks"`. |
| `"optimize_with_unitig_contraction"` | `None` | Replaces every chain of nodes with one in-neighbor and one out-neighbor by a single edge. |

For models on **DAGs**:

| Key | Default | What it does |
|---|---|---|
| `"optimize_with_safe_paths"` | `False` | Uses safe paths, which are contiguous, also together with safe sequences. |
| `"optimize_with_safe_zero_edges"` | `True` | If a safe sequence is fixed to a path, sets to 0 the edges that this path cannot use. |
| `"optimize_with_subpath_constraints_as_safe_sequences"` | `True` | Uses the subpath constraints as safe sequences, if they must be covered entirely. |
| `"optimize_with_constraint_gap_filling"` | `True` | If there is only one path between two consecutive edges of a subpath constraint, adds its edges to the constraint. |
| `"optimize_with_safety_as_subpath_constraints"` | `False` | Does not fix the safe sequences to paths. |
| `"optimize_with_symmetry_breaking_lexicographic_paths"` | `False` | Orders the paths that are not fixed lexicographically. Do not use it with given path weights. |
| `"optimize_with_lp_tightening_constraints"` | `False` | Adds the constraints that every path visits every node at most once. |

For models on **graphs with cycles**:

| Key | Default | What it does |
|---|---|---|
| `"optimize_with_safe_sequences_fix_zero_edges"` | `True` | If a safe sequence is fixed to a walk, sets to 0 the edges that this walk cannot use. |
| `"optimize_with_safe_sequences_allow_geq_constraints"` | `True` | Fixes also the edges inside strongly connected components, with "at least" constraints. |
| `"optimize_with_safe_sequences_fix_via_bounds"` | `False` | Fixes the variables with their bounds instead of with constraints. |
| `"optimize_with_safety_as_subset_constraints"` | `False` | Adds all safe sequences as subset constraints, instead of fixing them to walks. |
| `"optimize_with_max_safe_antichain_as_subset_constraints"` | `False` | The same, only for the safe sequences of the antichain. |
| `"walk_multiplicity_min_weight"` | `None` | See [Section 3](#3-the-number-of-traversals-of-an-edge-by-a-walk-graphs-with-cycles). |

<a id="21b-order-rules-on-the-path-weights-flow-decomposition-models-integer-weights"></a>
<a id="22-minimum-flow-decomposition-on-dags"></a>

### 2.3 Flow decomposition

These options are for `kFlowDecomp` and `MinFlowDecomp`. 

`MinFlowDecomp` solves `kFlowDecomp` for increasing values of *k*, and stops at the first value with a solution. It starts from a lower bound on the number of paths, namely the maximum of:

- the width of the graph, which is the minimum number of paths covering all edges;
- log<sub>2</sub> *D*, rounded up, where *D* is the number of distinct flow values. Indeed, the sums of *k* weights have at most 2<sup>*k*</sup> distinct values.

Both bounds are from [Vatinlen et al., 2008](references.md). If the greedy decomposition has as many paths as the lower bound, it is optimal, and no (M)ILP is solved.

| Key | Default | What it does |
|---|---|---|
| `"optimize_with_greedy"` | `True` | Returns the greedy decomposition into heaviest paths, if it has few enough paths. |
| `"optimize_with_flow_safe_paths"` | `True` | Uses the paths that are in every flow decomposition as safe paths. Set it to `False` with given path weights. |
| `"optimize_with_weight_order_rules"` | `None` | Orders the paths by their weights, to remove symmetric solutions. Used with integer weights. |
| `"weight_order_rules"` | `None` (all) | The list of rules to use: `"anchor_heaviest"`, `"free_sorted"`, `"anchor_lowerbound"`, `"positive_weights"`. |
| `"optimize_with_component_split"` | `True` | Solves every connected component on its own. |

After solving, `solve_statistics` of `MinFlowDecomp` contains:

- `"mfd_k"`: the number of paths.
- `"mfd_lowerbound_k"` and `"mfd_upperbound_k"`: the best known bounds on the minimum number of paths, also if the time limit was reached.
- `"mfd_method"`: how the solution was found, for example `"kFlowDecomp"`.
- `"mfd_solve_time"`: the running time, in seconds.

!!! warning "Your own constraints"
    If you add constraints that treat the paths differently, such as "path 1 does not contain edge *e*", set `"optimize_with_weight_order_rules": False`.

The following options of `MinFlowDecomp` are only on in the mode *extended*:

| Key | What it does |
|---|---|
| `"use_flow_width_lowerbound"`, `"use_weighted_cut_lowerbound"`, `"use_safe_lists_lowerbound"` | Better lower bounds on the number of paths, from minimum flows and from the safe sequences. |
| `"optimize_with_mfdw"`, `"optimize_with_catfish"`, `"optimize_with_fdsc_heuristic"`, `"optimize_with_junction_refinement"`, `"optimize_with_junction_mfdw_rescue"` | Upper bounds from heuristic decompositions. |
| `"optimize_with_restricted_weights_probe"` | For every *k*, first searches a solution whose weights are in a given set (`"restricted_weights_set"`). |
| `"optimize_with_equal_flow_splits"` | If a *k* takes long, first tries to split the nodes where some incoming and outgoing edges have the same total flow. |
| `"use_split_weights_lowerbound"`, `"optimize_with_split_weights"`, `"use_mandatory_free_lowerbound"`, `"optimize_with_anchored_split"`, `"use_split_cut_scan_lowerbound"`, `"optimize_with_split_weight_classes"` | If *k* is close to the width, decide whether there is a solution from the ways to split the flow values of a cut into *k* weights. |
| `"optimize_with_affine_decomposition"` | For graphs with few source-to-sink paths, searches over all decompositions directly. |

??? info "Limits of these options"
    These keys limit the time (in seconds) or the size of the steps above:

    - `"mfdw_time_limit"` (`10`), `"catfish_time_limit"` (`5`), `"fdsc_heuristic_time_limit"` (`5`), `"junction_refinement_time_limit"` (`0.4`), `"junction_mfdw_rescue_time_limit"` (`10`)
    - `"restricted_weights_time_limit"` (`10`), `"restricted_weights_time_fraction"` (`0.25`), `"restricted_weights_set"` (`"flows,flows_diffs"`)
    - `"equal_flow_splits_start_time"` (`1.0`), `"equal_flow_splits_rules"` (`("blocks", "pairs")`)
    - `"split_weights_time_limit"` (`2`), `"split_weights_mfdw_time_limit"` (`10`), `"split_weights_max_extra"` (`2`)
    - `"split_cut_scan_time_limit"`, `"split_cut_scan_max_extra"` (`5`), `"split_weight_classes_time_limit"` (`10`), `"split_weight_classes_max_values"` (`512`), `"split_weight_classes_max_columns"` (`20000`)
    - `"affine_time_limit"` (`2`), `"affine_max_paths"` (`128`), `"affine_max_edges"` (`256`), `"affine_max_dimension"` (`8`)
    - `"hard_mfd_min_width"` (`10`), `"hard_mfd_min_gap"` (`2`), `"hard_mfd_max_edges"` (`1200`): some of these steps are only used on graphs with at least this width and this gap between the bounds, and at most this many edges.

The following options are off by default. Those marked with * are also for `MinFlowDecompCycles`.

| Key | Default | What it does |
|---|---|---|
| `"use_min_gen_set_lowerbound"`* | `False` | Lower bound from a [minimum generating set](minimum-generating-set.md) of the flow values. |
| `"use_min_gen_set_lowerbound_partition_constraints"` | `False` | Improves this bound with the levels of the graph. At most `"use_min_gen_set_lowerbound_partition_constraints_limit_num_constraints"` (`3`) levels are used, each with at least `"use_min_gen_set_lowerbound_partition_constraints_min_constraint_len"` (`2`) edges. |
| `"min_gen_set_remove_sums_of_two"` | `True` | Currently without effect. |
| `"use_subgraph_scanning_lowerbound"` | `False` | Lower bound from the decompositions of small subgraphs. |
| `"optimize_with_given_weights"`* | `False` | First searches a solution whose weights are flow values. |
| `"use_subgraph_scanning_weights_in_given_weights_optimization"` | `True` | Also allows the weights from the small subgraphs. |
| `"optimize_with_given_weights_num_free_walks"`* | `0` | Only with cycles: the number of walks that can have other weights. |
| `"add_min_gen_set_to_given_weights"`* | `False` | Only with cycles: also allows the weights of the generating set. |

On graphs with cycles, `kFlowDecompCycles` and `MinFlowDecompCycles` also read `"optimize_with_weight_order_rules"` (*extended*, with Gurobi).

<a id="22c-inexact-flow-decomposition-on-dags"></a>

**Inexact flows.** [`kInexactFlowDecomp`](k-inexact-flow-decomposition.md) and [`MinInexactFlowDecomp`](minimum-inexact-flow-decomposition.md) read the first table of this section, the three lower bounds and `"optimize_with_catfish"`, and the following:

| Key | Default | What it does |
|---|---|---|
| `"optimize_with_interval_tightening"` | `True` | Tightens the intervals by flow conservation. |
| `"optimize_with_zero_edge_pruning"` | `True` | Removes the edges that no path of positive weight can use. |
| `"optimize_with_exact_flow_delegation"` | `True` | If every interval is a single value, solves the problem as a flow decomposition. |
| `"optimize_with_weight_sum_lowerbound"` | `True` | Bounds the sum of the path weights from below by the minimum value of a flow. |

<a id="25k-local-search-for-the-upper-bound-kleastabserrors-kleastsquares"></a>
<a id="25m-conditional-anchors-kleastabserrors-kleastsquares-also-on-graphs-with-cycles"></a>

### 2.4 *k*-Least Absolute Errors and *k*-Least Squares

These models first compute a heuristic solution. Let *U* be its objective value. Every optimal solution has an objective value of at most *U*. From this, the model derives edges and paths that are in every optimal solution, which are then used as safe paths, and bounds on its variables. You can pass your own value *U* with the parameter `objective_upper_bound`.

The options are for the models on DAGs and with cycles, unless stated otherwise.

| Key | Default | What it does |
|---|---|---|
| `"optimize_with_objective_bound_trusted_edges"` | `True` | Trusts every edge whose error would be larger than *U* if no path used it. |
| `"objective_bound_heuristics"` | `["greedy", "min_error_flow_greedy"]` | The heuristics for *U*: greedy paths in the given graph, and in the closest flow. |
| `"optimize_with_flow_trusted_edges"` | `None` (on) | Trusts every edge that is used in all flows with error at most *U*. |
| `"optimize_with_flow_trusted_paths"` | `True` | The same for paths (only DAGs). |
| `"optimize_with_flow_intervals"` | `None` (on) | Bounds the variables by the values of these flows. |
| `"optimize_with_nearest_flow_certificate"` | `None` (on) | If the heuristic solution is as good as the closest flow, returns it without solving the (M)ILP (only DAGs). |
| `"flow_trust_time_limit"` | `2` | Time limit for each of these steps, in seconds. |
| `"optimize_with_exact_flow_certificate"` | `True` | If the weights are a flow, first tries to decompose it into *k* paths. Also in `kMinPathError` (only DAGs). |
| `"exact_flow_mfd_time_limit"` | `2` | Time limit for this step, in seconds. |
| `"exact_flow_pfc_gate"` | `True` | If the weights are a flow, turns `"optimize_with_product_flow_conservation"` off (only DAGs). |
| `"optimize_with_given_weights_safety"` | `None` | Finds further safe paths for integer weights with small ILPs (only DAGs; in `kLeastSquares` only *extended*). Limited by `"given_weights_safety_time_limit"` (`30`), `"given_weights_safety_min_size"` and `"given_weights_safety_deferral_time"`. |
| `"optimize_with_heuristic_mip_start"` | *extended* | Passes the heuristic solution to the solver (`kLeastAbsErrors`). |
| `"optimize_with_sparse_upper_bound"` | `None` | Computes *U* also with [SparseFlowDecomp](sparse-least-squares.md) (`kLeastSquares`). `True`, `False`, or a list of uses: `"objective_bound"`, `"given_weights_safety"`, `"mip_start"`, `"cutoff"`, `"final_solution"`. |
| `"optimize_with_smallk_loss_dp"` | *extended* | For one or two paths, solves the problem by dynamic programming (only DAGs), within `"smallk_loss_dp_time_limit"` (`5`) seconds. |
| `"optimize_with_loss_local_search"` | *extended* | If the model is not solved quickly, improves the heuristic solution by a local search. |
| `"loss_local_search_start_time"` | `1.0` to `5.0` | When this search starts, in seconds. |
| `"loss_local_search_time_limit"` | `2.0` | Time limit for this search, in seconds. |
| `"loss_local_search_refutation"` | `None` | After this search, the solver only looks for better solutions. |
| `"optimize_with_conditional_anchors"` | *extended* | Removes symmetric solutions among the paths without a safe sequence. |

With [NumPathsOptimization](numpathsoptimization.md), `"optimize_with_delta_bounds"` (default `True`) uses lower bounds to decide whether to stop, if `stop_on_delta_abs` or `stop_on_delta_rel` is given.

<a id="22b-path-covers-on-dags"></a>
<a id="25b-constraint-closure-minimum-paths-minimum-discordant-nodes-on-dags"></a>
<a id="25l-local-search-for-the-upper-bound-kminpatherror"></a>

### 2.5 Other models

| Key | Default | Model | What it does |
|---|---|---|---|
| `"optimize_with_path_count_bounds"` | `None` | `kMinPathError` | Bounds the number of paths through every edge. |
| `"optimize_with_slack_local_search"` | *extended* | `kMinPathError`, `kMinPathErrorCycles` | Searches a good solution with a local search, and passes it to the solver. |
| `"slack_local_search_start_time"` | `1.0` | the same | When this search starts, in seconds. |
| `"slack_local_search_time_limit"` | `0.5` | the same | Time limit for this search, in seconds. |
| `"optimize_with_min_flow_cover"` | `True` | `kPathCover`, `MinPathCover` | Solves the problem with a minimum flow instead of an ILP, if the subpath constraints are contiguous and must be covered entirely, or if there are none. |
| `"optimize_with_constraint_closure"` | `"close"` | `MinPathsMinDiscordantNodes` | Extends the subpath constraints by the nodes that every path through them contains, and removes those implied by others. With `"reduce"`, only removes constraints. |
| `"early_stopping"` | `True` | `SparseFlowDecomp` | See [Sparse Least-Squares Error](sparse-least-squares.md). |

### 2.6 For developers

The algorithms and their proofs are described in the modules of `flowpaths/utils`. If your own model reads additional keys from `optimization_options`, register them with `fp.utils.register_optimization_options("your_key")`, so that they do not trigger a warning. The keys that the models use internally are listed in `flowpaths/utils/optimizationoptions.py`. See also [AbstractPathModelDAG](abstract-path-model.md) and [AbstractWalkModelDiGraph](abstract-walk-model.md).

## 3. The number of traversals of an edge by a walk (graphs with cycles)

The models for graphs with cycles need an upper bound on the number of times a walk traverses each edge.

**Integer weights.** The bounds are such that some optimal solution satisfies them. Thus, the models are exact. The only exception is `kMinPathErrorCycles` with an error scaling factor strictly between 0 and 1.

**Real weights.** A walk of small weight can traverse an edge many times. The bounds assume that every walk has a weight of at least the minimum between 1 and the smallest positive flow value. If you expect walks of smaller weight, set this value with the optimization option `"walk_multiplicity_min_weight"`. Smaller values give larger models.

In `kMinPathErrorCycles` with real weights, more traversals can always give a smaller objective value. There, the bounds are part of the definition of the problem.

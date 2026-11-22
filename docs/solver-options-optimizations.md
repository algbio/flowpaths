# Solver options and optimizations

All models can receive options for the Mixed Integer Linear Programming solvers that they use to solve the problems (dictionary `solver_options`), and options that switch on or off their optimizations (dictionary `optimization_options`).

## 1. MILP solver options

Set this options by passing a dictionary `solver_options`, with the following possible keys, and values:

- `"threads"` (int): Number of threads to use. Defaults to 4.
- `"time_limit"` (int): Time limit for solving in seconds. Defaults to Infinity. For `kLeastAbsErrors`, `kMinPathError` and `kLeastSquares` (on DAGs), it is the budget of the whole model, from its construction: the preprocessing of the constructor (e.g. the constrained width of `k=None`, or of the components of the component split) uses part of it, and the solver gets the time left (E56, `flowpaths/utils/timebudget.py`). A model created long before it is solved therefore has less time.
- `"presolve"` (str): Presolve option. Defaults to `"choose"`.
- `"log_to_console"` (str): Log to console option. Defaults to `"false"`.
- `"external_solver"` (str): External solver to use. Defaults to `"highs"`.
- `"tolerance"` (float): Unified solver tolerance used for MIP gap, integrality tolerance, and feasibility tolerance. Defaults to `1e-6`, and it must be at least `1e-9`.
- `"gurobi_params"` (dict): Extra Gurobi parameters passed to `gurobipy.Env.setParam(...)` when `"external_solver"` is `"gurobi"`.
- `"highs_options"` (dict): Extra [HiGHS options](https://ergo-code.github.io/HiGHS/stable/options/definitions/) (name &rarr; value), set with `Highs.setOptionValue` after the options above, so they override them, in every HiGHS model that the flowpaths model builds (also the internal ones: heuristics, bounds, the models for every k). An unknown name or an invalid value raises `ValueError`; overriding a tolerance or a gap set from `"tolerance"` is logged as a warning. Ignored with Gurobi. Example: `{"mip_heuristic_effort": 0.2}`. HiGHS' RENS heuristic is off by default (see the note below); `{"mip_heuristic_run_rens": True}` turns it back on. See the note on HiGHS options below for what we measured.
- `"gurobi_share_env"` (bool): With Gurobi, the models share one started environment per process (and per `"log_to_console"` value), and the parameters above are set on each model. Starting an environment costs about 18 ms (the license check), which dominated the running time of easy instances with many small models (components, heuristics, the given-weights safety). With `"gurobi_params"` (they may have to be set before the environment starts) or `False`, every model starts its own environment. Defaults to `True`. The shared environment is not meant for solving models concurrently in several threads.
- `"objective_cutoff"` (float): For minimization models with integer variables, discard the solutions of objective value larger than this value (with HiGHS, the constraint objective (HiGHS option `objective_bound`, Gurobi parameter `Cutoff`); if there is nonele; cutoff is added to the model, for linear objectives: the HiGHS option `objective_bound` is not reliable for this; with Gurobi, the parameter `Cutoff`); if there is none, the model status is `"kInfeasible"`. Defaults to `None` (no cutoff). Used by [Sparsest Least Squares](sparsest-least-squares.md).
- `"build_time_limit"` (float): Time budget in seconds for *building* a model (from its creation until the solve starts); if it is exceeded, the build stops with `ModelBuildTimeLimitError`. Defaults to Infinity. You rarely need it: the loops over k of `MinFlowDecomp` and `MinFlowDecompCycles` set it to their remaining time, so that building a large model for one k cannot overrun the time limit.
- `"use_also_custom_timeout"` (bool): Also stop the solver with a timer of the operating system (POSIX signals) at `"time_limit"`, in case the solver does not stop by itself. Defaults to `False`.
- `"objective_target"` (float): For minimization models with integer variables, stop as soon as a solution of objective value at most this value is found (HiGHS option `objective_target`, Gurobi parameter `BestObjStop`). The model status is then `"kObjectiveTarget"`, and the model counts as solved (with a feasible, not necessarily optimal, solution). Defaults to `None`.

!!! warning "Time limit"
    Large or complex graphs may take a long time to solve. If you set a `"time_limit"` and it is reached, then `your_model.is_solved()` will be `False`. For the models with a fixed number of paths, you can also check the model status with `your_model.solver.get_model_status()`. If it equals `"kTimeLimit"`, then you should pass a larger `"time_limit"`.

    If the solver found a feasible (not necessarily optimal) solution before the time limit, `your_model.has_incumbent_solution()` is `True`, and the models on DAGs give it with `your_model.get_incumbent_solution()`, in the format of `get_solution()` (the models with cycles: `get_incumbent_solution_walks()`, walks of the model's internal graph; [NumPathsOptimization](numpathsoptimization.md): `get_incumbent_solution()`). Its objective value is `get_incumbent_objective_value()`.

!!! warning "Tolerance"
    We do not recommend a `"tolerance"` smaller than the default `1e-6`. With smaller tolerances, we observed HiGHS reporting as optimal some solutions that were not optimal.

!!! note "Other HiGHS options"
    flowpaths keeps the HiGHS defaults apart from the tolerances, gaps, threads and time limit, and the RENS heuristic (HiGHS option `mip_heuristic_run_rens`), which is **off** by default: in HiGHS 1.15.1 it can run forever, ignoring the time limit, after a MIP start (bug E63). We screened 17 other settings with `"highs_options"` in the auto mode (HiGHS 1.15.1, 1 thread, 60 s; 154 instances of all DAG and cyclic models that take 1&ndash;60 s or time out, then 5 settings on 499 more and 111 more kMinPathError instances): no presolve, presolve only at the root, no restarts, no symmetry detection, heuristic effort 0 / 0.2 / 0.5, no feasibility jump, the ZI round and shifting heuristics, no cuts at the nodes, LP row age 5 / 30, cut pool age 10, pseudo-cost reliability 0, the IPM (IPX) for the MIP's LPs, the primal simplex, and simulated concurrency. None was faster overall by more than 4%, or for one model by more than the run-to-run variability of HiGHS (random seeds 1 and 2: 0.87&ndash;1.17&times; per model); no presolve was 1.4&times; slower. The primal simplex and simulated concurrency did not change the runs at all (1 thread); the HiPO IPM and PDLP are not available for the LPs of the MIP solver in highspy 1.15.1. No setting changed an optimal objective; none avoids the known invalid solutions on graphs with flows in the millions, which appear and disappear with the search path (also with the random seed).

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

## 2. Optimizations

Flowpaths implements several optimizations that reduce the search space of the (M)ILPs, based on the structure of the graph. Unless stated otherwise below, they are **exact**, that is, they preserve global optimality: the optimal objective value is the same with and without them. See the [References](references.md) for the papers introducing them. A typical user does not need to change them. You can change them by passing a dictionary `optimization_options` to any model, with the keys listed below.

Example:

``` python
optimization_options = {
    "optimize_with_safe_sequences": False,
    "optimize_with_symmetry_breaking_lexicographic_paths": False,
}

your_model = fp.kMinPathError(
    G=graph,
    k=5,
    flow_attr="flow",
    optimization_options=optimization_options,
)
```

!!! warning "Unknown keys"
    Keys that are not listed on this page are ignored, and a warning is logged (use [`fp.utils.configure_logging`](utils.md#logging) to see the log). The following alternative names are also accepted:

    - `"optimize_with_symmetry_breaking"` for `"optimize_with_symmetry_breaking_lexicographic_paths"`;
    - `"optimize_with_guessed_weights"` (deprecated) for `"optimize_with_given_weights"`.

    If you implement your own model and read additional keys from `optimization_options`, register them with `fp.utils.register_optimization_options("your_key")`, so that they do not trigger the warning.

!!! info "Safety optimizations and trusted edges"
    The *safety* optimizations find paths or sequences of edges that appear in some solution path of **every** solution, and fix the corresponding variables of the (M)ILP. This is exact only when every solution consists of source-to-sink paths (or walks) covering a known set of *trusted* edges. Every model chooses its trusted edges:

    - all edges with non-zero flow (except the ignored ones) in `kFlowDecomp`, `MinFlowDecomp` and `kMinPathError` (and their versions with cycles; `kMinPathErrorCycles` can restrict them with its parameter `trusted_edges_for_safety_percentile`);
    - all edges (except the ignored ones) in `kMinDiscordantNodes`, `MinPathsMinDiscordantNodes`, `kPathCover` and `MinPathCover` (and their versions with cycles);
    - in `kLeastAbsErrors` and `kLeastAbsErrorsCycles`, the edges whose (scaled) flow value is larger than an upper bound on the optimum (see Section 2.6), and the edges passed with their parameter `trusted_edges_for_safety` (`kLeastAbsErrorsCycles` can also use `trusted_edges_for_safety_percentile`); with `cover_every_edge=True`, all edges (except the ignored ones, and the additional ones) in `kLeastAbsErrors`.

    In `kLeastAbsErrors`, `kLeastAbsErrorsCycles` and `kMinPathErrorCycles`, the edges of the subpath (or subset) constraints that must be covered entirely are also trusted.

    If a model has no trusted edges, the safety optimizations have no effect.

### 2.1 Models on directed acyclic graphs

These options are read by [AbstractPathModelDAG](abstract-path-model.md), so they apply to all models on DAGs: `kFlowDecomp`, `MinFlowDecomp`, `kLeastAbsErrors`, `kMinPathError`, `kMinDiscordantNodes`, `MinPathsMinDiscordantNodes`, `kPathCover` and `MinPathCover`.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_safe_sequences"` | `True` | Computes the maximal safe sequences of the trusted edges via dominators (Sena et al., ESA 2025). A set of them that must appear in different solution paths (a maximum-weight antichain; Grigorjew et al., SEA 2024) is fixed to distinct paths of the (M)ILP. | yes |
| `"optimize_with_safe_paths"` | `False` | Like the above, but with safe *paths* (contiguous): every trusted edge is extended backwards while the current node has in-degree 1, and forwards while it has out-degree 1. Can be combined with safe sequences. | yes |
| `"optimize_with_subpath_constraints_as_safe_sequences"` | `True` | Extends every subpath constraint to a safe sequence, and uses these like the safe sequences above. Applied only when the constraints must be covered entirely (coverage 1). | yes |
| `"optimize_with_constraint_gap_filling"` | `False` | Fills the *gaps* of the subpath constraints: when two consecutive edges (a, x) and (y, b) of a constraint do not share a node and the DAG has exactly one x-y path, every path containing the constraint uses it, so its edges are added to the constraint (exact). For example, `NodeExpandedDiGraph.get_expanded_subpath_constraints` maps a node path (a contig) to the node edges (v.0, v.1) only, leaving a gap at every connecting edge; once filled, such constraints are contiguous, which avoids one scan of the graph per gap in the safe zero-edge fixing and in the walk completions of the objective-bound heuristics, and lets `MinPathCover` use one minimum flow (`"optimize_with_min_flow_cover"`). The bridge is searched only among the nodes between x and y in a topological order (`flowpaths/utils/constraintgaps.py`). Only with full coverage of the constraints. All models on DAGs, `kPathCover` and `MinPathCover`. On in the auto mode when the constraints have gaps. | yes |
| `"optimize_with_safe_zero_edges"` | `True` | For every path to which a safe path or sequence was fixed, fixes to 0 the edges that no source-to-sink path through that safe path or sequence can use (reachability). Has effect only if some safety optimization above fixed some paths. | yes |
| `"optimize_with_safety_from_largest_antichain"` | `False` | When choosing which safe paths or sequences to fix, first maximizes their number, and only then their total length. | yes |
| `"safe_lists_selection"` | `"antichain"` | How the safe paths or sequences fixed to distinct paths are chosen (`flowpaths/utils/safeselection.py`). `"antichain"`: the longest safe list through each edge of a maximum-weight edge antichain; `"largest_antichain"`: the same as `"optimize_with_safety_from_largest_antichain"`; `"incompatible_count"`, `"incompatible_weight"`, `"incompatible_lex"`: a set of pairwise-incompatible safe lists (no s-t path contains two of them) that is optimal for their number, for the number of fixed variables (to 1 and to 0), or for their number and then the fixed variables. Found by a branch and bound and then a HiGHS MIP within `"safe_lists_selection_time_limit"` (default 5 s), starting from the antichain selection, so never worse than it. For `MinFlowDecomp`, `"incompatible_lex"` was 2&ndash;3&times; faster in our pilot runs (research/safe-selection). In the auto mode (2.7): `"incompatible_lex"` for `MinFlowDecomp`, `kFlowDecomp`, `kLeastAbsErrors` and `kMinPathError` (on DAGs). | yes |
| `"safe_lists_selection_time_limit"` | `5.0` | The time limit (seconds) of the exact selections above. | yes |
| `"optimize_with_safety_as_subpath_constraints"` | `False` | Instead of fixing the safe paths or sequences to specific paths of the (M)ILP, adds them as subpath constraints. Note: in the models on DAGs, they are currently added after the subpath constraints have been encoded, so this option only disables the fixing. | yes |
| `"optimize_with_symmetry_breaking_lexicographic_paths"` | `False` | Breaks the symmetry between the paths that were not fixed by the safety optimizations, by requiring their edge vectors to be in lexicographic order (2&middot;m binary variables and 6&middot;m constraints per pair of consecutive paths, where m is the number of edges). Valid only when the paths are interchangeable: set it to `False` when using given path weights (`solution_weights_superset`). Off by default, because in our experiments it did not speed up the solvers, and often slowed them down. | yes, if the paths are interchangeable |
| `"optimize_with_symmetry_breaking_weight_order"` | `False` | In `kFlowDecomp`, `kLeastAbsErrors`, `kMinPathError` and `kMinDiscordantNodes`, breaks the symmetry between the paths that were not fixed by the safety optimizations, by requiring their weights to be non-decreasing (Grigorjew et al., SEA 2024): k - 1 constraints, instead of the 2&middot;m binary variables and 6&middot;m constraints per pair of paths of the lexicographic order. These paths are interchangeable, so some optimal solution has them sorted by weight. Not applied with given path weights (`solution_weights_superset`). It cannot be combined with `"optimize_with_symmetry_breaking_lexicographic_paths"` (the lexicographically smaller of two paths may be the heavier one in every optimal solution): if both are set, only the weight order is applied. Off by default: in our pilot experiments (IsoQuant graphs of width at least 5, 60 s), it helped `MinFlowDecomp` with HiGHS a bit (47 instead of 45 of 48 graphs solved, 1.15&times; geometric-mean speed-up), it was neutral for `kMinPathError`, and it slowed down `kLeastAbsErrors` (0.2&times; with both HiGHS and Gurobi). | yes, if the paths are interchangeable |
| `"optimize_with_symmetry_breaking_cut_order"` | `False` | Breaks the symmetry between the paths that were not fixed by the safety optimizations with a *level cut* C of the model graph, which every source-to-sink path crosses exactly once: with ranks 1..\|C\| of its edges, the rank of the cut edge used by a free path must not decrease from one free path to the next (\|C\| non-zeros per pair of consecutive paths; `flowpaths/abstractpathmodeldag.py`, `_apply_symmetry_breaking_cut_order`). With `"optimize_with_symmetry_breaking_weight_order"`, the free paths are sorted by (rank, weight); with the lexicographic order, its edge order starts with the cut edges so that both orders agree. Skipped when weights are assigned to free paths (antichain weights "given"); with given weights, only paths with equal weights are ordered. Off by default (`notes/28` §2, §5). | yes |
| `"optimize_with_lp_tightening_constraints"` | `False` | Adds, for every path of the (M)ILP, the constraints that it enters and exits every node at most once, and that it leaves the source as many times as it enters the sink. They hold for every integer solution. Off by default, because in a DAG they are implied by the linear relaxation of the model, so they cannot improve its bound. | yes |
| `"optimize_with_unitig_contraction"` | `False` | Builds the (M)ILP on the graph where every *unitig* (a maximal path whose internal nodes have in-degree and out-degree 1, counting the edges from the global source and to the global sink) is contracted into one edge. See [Graph contraction](#graph-contraction) below. Supported by `kFlowDecomp`, `MinFlowDecomp`, `kLeastAbsErrors`, `kLeastSquares`, `kMinPathError`, `kMinDiscordantNodes`, `MinPathsMinDiscordantNodes`, `kPathCover` and `MinPathCover`. | yes |
| `"optimize_with_tight_weight_bounds"` | `True` | In the models with path weights, bounds the path weights, and the products of an edge variable and a path weight (the big-M constants of their linearization), by the maximum flow value F of an edge that is not ignored (rounded up for int weights, and at least the minimum weight of a path covering a subpath constraint), instead of k&middot;F (`kLeastAbsErrors`, `kMinPathError`) or (1 + `discordance_tolerance`)&middot;F (`kMinDiscordantNodes`, which adds (\|E\| + 1)&middot;10<sup>-6</sup> for float weights, see below). A path of weight larger than F over-explains every edge it uses, and lowering its weight to F keeps them over-explained: in `kLeastAbsErrors` this strictly decreases their errors, so every optimal solution satisfies the bound; in `kMinPathError` it keeps the slacks feasible, and in `kMinDiscordantNodes` it does not make any node discordant, so some optimal solution satisfies the bound. The paths do not change, so this is compatible with the safety optimizations and the symmetry breaking. The slack and error variables keep their bounds (for `kLeastAbsErrors`, the error of an edge e is bounded by max(f(e), k&middot;F - f(e))). In `kFlowDecomp` (whose path weights are already at most F), it bounds the product of path i and edge e by f(e)&middot;x(e, i), since the weights of the paths through e sum up to f(e); this is stronger in the linear relaxation than F&middot;x(e, i). No effect with given path weights (`solution_weights_superset`). In `kMinDiscordantNodes` with float weights, the encoding forbids explained flows in (u, u + 10<sup>-6</sup>), where u is the upper end of the interval of a node, so the bound is F + (\|E\| + 1)&middot;10<sup>-6</sup> (among these values there is one that puts no node in such a gap). | yes |
| `"path_polishing"` | `True` | Read by the core of all models (DAGs and graphs with cycles). If a solution reported optimal by the solver fails `is_valid_solution()` (an integrality violation within the solver tolerance on a path variable can be amplified by the big-M constants of the weight products), a copy of the model is solved with the paths (walks) of the solver fixed, which re-fits only the weights and the error or slack variables (a small LP or ILP); if the re-fit is valid, it becomes the solution, otherwise the original solution is kept unchanged (as without polishing). The model itself is never changed. The outcome is `solve_statistics["path_polishing"]` (`"refit"`, `"resolved_tolerance"` or `"invalid_kept"`), with `"path_polishing_time"`. Nothing is done for valid solutions. | yes |
| `"path_polishing_resolve"` | `False` | With path polishing, if the re-fit is not valid, also solves a copy of the model at tolerance 10<sup>-9</sup> within the remaining time budget, and uses its solution if it is optimal and valid (`"resolved_tolerance"`); otherwise the original is kept. Off by default: it can take as long as the first solve, and HiGHS can wrongly report infeasibility at 10<sup>-9</sup> (E1). | yes |

The following options are read by `kFlowDecomp` (and thus also apply to `MinFlowDecomp`, which solves `kFlowDecomp` models).

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_greedy"` | `True` | Decomposes the flow greedily into heaviest paths (maximum bottleneck); if this uses at most k paths, it is returned without solving the (M)ILP. Applied only when there are no ignored edges and the flow is conserved. | yes (in `MinFlowDecomp`, the greedy solution is accepted only for the smallest feasible number of paths) |
| `"optimize_with_flow_safe_paths"` | `True` | Computes the paths that appear in some path of every flow decomposition, with the excess-flow criterion (Khan et al., RECOMB 2022), and uses them like the safe paths above. Computed by the core from the exact edges only (those not ignored), so it is sound also with ignored edges; it is the part (a) of the flowtigs (Section 2.10), for every model on DAGs declaring exact flow edges. Not used with given path weights (`solution_weights_superset`). | yes |
| `"optimize_with_y_to_v_contraction"` | `False` | Builds the (M)ILP on the graph where every node with in-degree 1 is merged into its predecessor, and every node with out-degree 1 into its successor (the *Y-to-V contraction* of Kloster et al., ALENEX 2018, used by Grigorjew et al., SEA 2024). Applied only when there are no subpath constraints and no ignored edges (so that the flow is conserved); otherwise, the unitig contraction is applied if `"optimize_with_unitig_contraction"` is set. Also with given path weights. See [Graph contraction](#graph-contraction) below. | yes |

#### Graph contraction

With `"optimize_with_unitig_contraction"` (all models on DAGs listed above, and the models on graphs with cycles listed in [2.3](#23-models-on-graphs-with-cycles)) or `"optimize_with_y_to_v_contraction"` (`kFlowDecomp` and `MinFlowDecomp`), the (M)ILP is built on a smaller graph, the *model graph* (attribute `G_model` of the model; the input graph, augmented with the global source and sink, is the attribute `G`). Every edge of the model graph stands for a path of `G`, and every source-to-sink path of the model graph corresponds to exactly one source-to-sink path of `G`. The contraction is computed after adding the global source and sink, the additional start and end nodes, and the additional edges, and after expanding the nodes of node-weighted graphs into edges (where it saves the most, since every node `v` becomes an edge `v.0 -> v.1`).

- **Unitig contraction.** Every path uses either all edges of a unitig or none of them. So the variables of a unitig live on one edge of the model graph, which keeps the *terms* of all the edges of the unitig: the flow equalities of `kFlowDecomp` (if the flow values of a unitig differ, there is no solution, as without contraction); one error variable per distinct flow value in `kLeastAbsErrors`, whose objective coefficient is the sum of their error scaling factors; in `kLeastSquares`, one residual (and one set of tangents of the piecewise-linear approximation) per distinct triple (flow value, error scaling factor, breakpoints), whose objective coefficient is the sum of their error scaling factors, so that the approximation is the same as without contraction; in `kMinPathError`, the rows `error scaling * |flow value - explained flow| <= slacks` that are not dominated (with scaling 1, only those of the largest and of the smallest flow value); the discordance indicators of every edge in `kMinDiscordantNodes`; the coverage constraints of the path covers; and the usage penalty of the additional edges, times their number. If contracting a unitig would create an edge parallel to an existing one (as for the alternative exons of a bubble), the unitig is contracted into two edges, keeping its first internal node.
- **Y-to-V contraction.** Every edge of the model graph keeps the flow equality of one edge of `G`, and the equalities of the removed edges are implied by flow conservation. A node is not merged if this would create a parallel edge.
- **Constraints, lengths and safety.** Subpath constraints are mapped to the edges of the model graph, with coefficients equal to the number (or the total length, with `subpath_constraints_coverage_length`) of the edges of the constraint that they contain. The length of an edge of the model graph is the sum of the lengths of the edges for which it stands (for the path lengths of `kMinPathError` with `path_length_ranges`). The trusted edges are mapped to the edges of the model graph that contain them, and the safe paths and sequences are computed on the model graph (which is faster).
- **Solutions.** They are expanded back to `G`: the solution paths, weights, slacks, edge errors and discordant nodes are given exactly as without contraction. Only the variables of the (M)ILP (such as `edge_vars`) are indexed by the edges of the model graph.

The contraction statistics (numbers of edges and nodes before and after, time) are stored in `solve_statistics`.

#### k-cover safety and the extension of the safe lists (experimental)

Both options are read by [AbstractPathModelDAG](abstract-path-model.md) (all models on DAGs) and act on the pool of safe
lists after all other producers (safe sequences, subpath constraints, flow-safe paths and sequences, R_agg, U-trusted
sequences) and before the choice of the lists fixed to distinct paths (`safe_lists_selection`). See
`flowpaths/utils/safetyproducers.py`.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_k_cover_safety"` | `False` | Adds the safe paths for the covers of the trusted edges R by at most k source-to-sink paths (Cáceres et al., TCBB 2022, "constrained path covers" with ℓ = k), computed on the *cover graph* of R: its vertices are the trusted edges, with an arc a &rarr; b when b can follow a on a path using only untrusted edges in between (the line graph when every edge is trusted). Every solution of the model is such a cover (its k paths; in `kFlowDecomp`, its paths of positive weight, which avoid the exact edges with flow 0), so every such list lies in some path of every solution; with untrusted edges between two of its edges, a list is a sequence (gapped). The lists depend on k: they are recomputed for every k of a loop over k, and a safe-lists lower bound above k obtained with them only proves that k is infeasible. Skipped with given path weights. | yes |
| `"k_cover_safety_time_limit"` | `10` | Time limit in seconds of the k-cover safety (stopping early is sound: the lists found so far are kept). | yes |
| `"k_cover_safety_max_arcs"` | `300000` | The k-cover safety is skipped if the cover graph has more arcs. | yes |
| `"optimize_with_cover_safety"` | `False` | With subpath constraints that must be covered entirely: adds the safe paths of R_struct(k), the covers of the trusted edges by at most k source-to-sink paths that contain every subpath constraint and every known safe list. With `"cover_safety_engine": "flow"` (default) they are computed in polynomial time, by minimum flows on the line graph without merging the constraints (`flowpaths/utils/constrainedcovers.py`: a two-finger scan of a minimum cover, each extension tested by one minimum flow on the product with the automaton "the path does not contain P"); the gapped lists (safe sequences) and gapped constraints are split into their contiguous blocks, which is sound (with gapped constraints the problem is NP-hard). With `"ilp"`, by the research prototype `flowpaths.research.CoverSafety` (group tests on a 0/1 k-layer path-cover ILP, the known lists fixed to distinct layers); the "flow" engine finds the same safe paths without known lists, and at least as many with them. k-dependent, like the k-cover safe lists. With `"cover_safety_gate"` (default `True`), only when (number of constraints)/k &ge; 0.3 and k is the constrained width (k &minus; 1 such paths do not exist; one minimum flow, cached across k). Within `"cover_safety_time_limit"` (default 10 s; at most a quarter of the model's time limit, which is reduced by the time it takes; stopping early is sound). On 140 btad640 / SEA24 graphs with subpath constraints (on top of the auto mode, 60 s): gated, "flow" 0.88&times; / 0.77&times; (HiGHS / Gurobi) and "ilp" 0.74&times; / 0.69&times;, ungated "flow" 0.68&times; / 0.54&times;, with the same number of solved graphs (&plusmn;2): the new safe paths rarely change the anchored layers, so it is off. | yes |
| `"cover_safety_time_limit"` | `10` | See above (stopping early is sound). | yes |
| `"cover_safety_gate"` | `True` | See above. | yes |
| `"cover_safety_engine"` | `"flow"` | `"flow"` (minimum flows, polynomial) or `"ilp"` (the research ILP group testing). | yes |
| `"optimize_with_safe_lists_extension"` | `False` | Extends every safe list by the edges that every source-to-sink path containing it contains (the edge dominators of its first node, the edge post-dominators of its last node, and the edges on all paths across each of its gaps; `networkx.immediate_dominators` on the node-split graph), then removes the lists contained in other lists. Sound for every model. For a list fixed to a path, the added fixings are implied by the linear relaxation (the path variables form a unit flow), and a path contains a list iff it contains its extension, so the pairwise incompatibilities and the number of fixed paths do not change; the extension matters only where a list is imposed fractionally (e.g. as a subpath constraint). | yes |

### 2.2 Minimum Flow Decomposition on DAGs

`MinFlowDecomp` solves `kFlowDecomp` models for k = L, L+1, ..., where L is a lower bound on the number of paths, and stops at the first k with a solution; so all options of Section 2.1 apply. L is always at least the maximum of the edge width of the graph (the minimum number of paths covering all edges that are not ignored and have non-zero flow) and &lceil;log<sub>2</sub>(D+1)&rceil;, where D is the number of distinct non-zero flow values of these edges (k paths can generate at most 2<sup>k</sup> - 1 distinct non-empty sums; Vatinlen et al., EJOR 2008, Proposition 16). The following options add lower bounds, or upper bound heuristics. They are all exact: the lower bounds are valid bounds on the optimum, and a heuristic solution is used only when its number of paths equals the smallest k for which a solution exists.

The *flow-width* and *weighted-cut* bounds below are computed together, as one minimum flow (one min-cost flow computation, about as fast as the width). Take a minimum flow decomposition and let g(e) be the number of its paths through the edge e: g is a flow whose value is the number of paths, and on every edge e that is not ignored (1) g(e) = 0 if f(e) = 0, (2) g(e) &le; f(e) if the weights are integers, and (3) g(e) &ge; &lceil;f(e) / &alpha;(e)&rceil;, where &alpha;(e) is the largest bottleneck of a path through e (a path of weight w through e uses only edges with flow at least w). So the smallest value of such a flow is a lower bound. The argument needs only that the solution paths have positive weights, so the bounds are valid also with ignored edges, zero-flow edges, node-weighted graphs, additional start and end nodes, and subpath constraints. See `flowpaths/utils/mfdbounds.py` for details.

| Key | Default | What it does |
|---|---|---|
| `"optimize_with_integer_weights_for_integral_flows"` | `False` (also in the auto mode) | With `weight_type=float` and every flow value integral (within 10<sup>&minus;9</sup>), the model uses integer weights, so the optimizations that need them (MFDW, catfish, restricted-weight probe, split weights, the integer lower bounds) can apply. A decomposition with integer weights is one with real weights, so the minimum with integer weights is at least the one with real weights; it can be strictly larger (Vatinlen et al., EJOR 2008, give an integral flow whose unique minimum decomposition has fractional weights), although the two were equal on every instance we tried (about 8,600 random small DAGs, and every Huizenga-thesis perfect graph), so this is off unless set explicitly. Independently of this option, every model logs a warning (once per process) when `weight_type=float` is used but all flow values are integers, suggesting `weight_type=int`. |
| `"use_min_gen_set_lowerbound"` | `False` | Increases L to the size of a minimum *generating set* of the flow values: a smallest set of numbers summing to the flow out of the sources, such that every flow value is the sum of a subset of them (the path weights of any decomposition are such a set). Solved with the [MinGenSet](minimum-generating-set.md) (M)ILP. |
| `"use_min_gen_set_lowerbound_partition_constraints"` | `False` | Strengthens the generating set (M)ILP with *partition constraints*: for every topological level of the graph whose edges carry the whole flow, the flow values of these edges must be obtained by using every element of the generating set exactly once. |
| `"use_min_gen_set_lowerbound_partition_constraints_min_constraint_len"` | `2` | Minimum number of edges of a level to use it as a partition constraint. |
| `"use_min_gen_set_lowerbound_partition_constraints_limit_num_constraints"` | `3` | Maximum number of partition constraints. |
| `"min_gen_set_remove_sums_of_two"` | `True` | Passed to `MinGenSet` as `remove_sums_of_two`; this reduction is currently disabled in `MinGenSet`, so the option has no effect. |
| `"use_subgraph_scanning_lowerbound"` | `False` | Increases L to the maximum, over windows of 20 consecutive nodes in topological order (shifted by 18 nodes, and including the edges entering and exiting the window), of the minimum flow decomposition of the window. This is a lower bound because every path of the graph meets a window in at most one subpath. With subpath constraints, the decomposition of a window must satisfy the constraints whose edges are all in the window and, if the constraints must be covered entirely, the part in the window of every other constraint. |
| `"optimize_with_given_weights"` | `False` | Before the search over k, solves one `kFlowDecomp` model with given path weights (`solution_weights_superset`): the distinct flow values, plus the weights of the generating set and of the window decompositions (if computed by the options above), each weight used by at most one path, minimizing the number of used paths. This model is linear (no products of variables). |
| `"use_subgraph_scanning_weights_in_given_weights_optimization"` | `True` | Adds the path weights of the window decompositions (computed with `"use_subgraph_scanning_lowerbound"`) to the given weights. |
| `"use_flow_width_lowerbound"` | `True` | Only with `weight_type=int`: increases L to the *flow-width* (Grigorjew et al., [arXiv 2409.20278](https://arxiv.org/abs/2409.20278), Definition 11 and Lemma 14): the minimum number of paths covering every edge with non-zero flow, such that every edge e is used by at most f(e) paths (constraints (1) and (2) above, and g(e) &ge; 1 if f(e) > 0). It is at least the width. It is not valid with float weights (a path of weight smaller than 1 can use an edge of flow 1 together with other paths). |
| `"use_weighted_cut_lowerbound"` | `True` | Increases L to the *weighted-cut* bound (Vatinlen et al., EJOR 2008, Proposition 14): the largest sum of &lceil;f(e) / &alpha;(e)&rceil; over a set of edges no two of which are on a common path (such as a directed cut, or an edge antichain), computed exactly as the minimum flow with the constraints (1) and (3) above. It is at least the width, and valid for integer and float weights (with float weights, a ratio is rounded up only if it exceeds an integer by more than the relative solver tolerance). If both this option and the previous one are on and the weights are integers, the minimum flow with all three constraints is used, which is at least both bounds. |
| `"use_safe_lists_lowerbound"` | `False` | Increases L to the size of a set of pairwise-incompatible safe lists (no s-t path contains two of them) of the first `kFlowDecomp` model of the loop: every list of its pool (flow-safe paths and sequences, safe sequences of the edges with positive flow, subpath constraints) lies in some path of every decomposition, so every decomposition has at least that many paths. This can exceed the width and the bounds above (flow-safe lists, subpath constraints; see `flowpaths/utils/safeselection.py`). With `"safe_lists_selection": "incompatible_lex"` (or `"incompatible_count"`) it is the number of fixed lists, at no extra cost. On in the auto mode (2.7). Also read by `MinPathCover` (off by default), whose pool (the safe sequences of the edges to cover and the subpath constraints with full coverage) lies in the paths of every cover: there it can exceed the width only through the subpath constraints. |
| `"safe_lists_lowerbound_first"` | `False` | With `"use_safe_lists_lowerbound"`: the bound is computed before MFDW and the loop over k, from the pool of safe lists alone (a kFlowDecomp model that builds no ILP; its pool and selection are reused by the loop through the cache). If the greedy decomposition meets it, the greedy is returned without MFDW and without any ILP; otherwise MFDW gets it as its lower-bound constraint and the loop starts at it (no model built and discarded). `"keep_mfdw_bound"`: the same, but MFDW keeps the lower bound of the options above as its constraint (with Gurobi, the stronger constraint made MFDW slower). Not computed when the greedy meets the other lower bounds. |
| `"optimize_with_mfdw"` | `False` | Before the search over k, solves the *MFDW* model of Grigorjew et al. (SEA 2024, Section 5): the weights of the paths must belong to a given set W (the powers of two up to the largest flow value, and the flow values of the edges), and every weight can be used by any number of paths. It has one integer flow per weight (and no products of variables, nor symmetries), and minimizes the total number of paths. Its number of paths U is an upper bound on the optimum (equal to it if W contains the weights of some minimum flow decomposition): the search over k then stops at k = U at the latest, and if U equals L, its solution is returned without any `kFlowDecomp` model. Applied only when the flow values are integers (for both weight types), and not with subpath constraints (its paths need not satisfy them). If the greedy decomposition applies (no ignored edges, conserved flow), MFDW is skipped when the greedy meets L (the greedy is then accepted at k = L), and otherwise it searches only for decompositions with fewer paths than the greedy (the only ones that shorten the search). |
| `"use_constrained_width_lowerbound"` | `False` | Only with subpath constraints (alias `"optimize_with_constrained_cover_skip"`): increases L to the *constrained width*, the minimum number of s-t paths that cover the edges with non-zero flow (not ignored) and contain every subpath constraint (the positive-weight paths of a decomposition are such a cover). It is one minimum flow (milliseconds; `flowpaths/utils/constrainedcovers.py`, no merging of overlapping constraints), when the constraints are contiguous and must be covered entirely; otherwise (gapped constraints, partial coverage) every k of the loop is checked with the 0/1 model [`kPathCover`](minimum-path-cover.md) before `kFlowDecomp` (k is skipped if no k such paths exist; not skipped if the check reaches the time limit). The skipped values of k are in `solve_statistics["constrained_cover_skipped_k"]`, the bound in `"constrained_width_lowerbound"`. On 140 btad640 / SEA24 graphs with subpath constraints (on top of the auto mode, 60 s) it raised L on 21 graphs but was neutral (0.99&times; / 0.98&times;, HiGHS / Gurobi; on all of them the safe-lists lower bound of the auto mode was already at least as high): off. |
| `"check_constraint_flow_feasibility"` | `True` | Only with subpath constraints covered entirely: before anything else, a necessary condition for a decomposition satisfying the constraints to exist, for any k (`flowpaths/utils/constraintflow.py`). Constraints through an edge that pairwise lie on no common path need different paths through it, each of weight at least the minimum weight of a covering path; an LP checks that a flow conserved at the internal nodes, equal to the flow values on the edges that are not ignored, meets these lower bounds. For contiguous constraints (after the gap filling) with integer weights the condition is exact (notes/37, Theorem 1): the number of pairwise-incompatible constraints is computed for all edges at once by the greedy merge of Williams et al., and a decomposition satisfying the constraints exists iff the check passes. If not, `solve()` returns `False` at once (`solve_statistics["constraint_flow_check"]` starts with `"infeasible"`), instead of proving every k infeasible until the time limit. Milliseconds. The same lower bounds are used by `MinErrorFlow(subpath_constraints=...)`. |
| `"mfdw_time_limit"` | `10` | Time limit in seconds of the MFDW model (at most the remaining time limit); `None` for no limit other than the remaining time. If it is reached, the best solution found (if any) is used as the upper bound. |
| `"optimize_with_catfish"` | `False` | Before MFDW, runs a simplified Python version of the *Catfish* heuristic (Shao and Kingsford, IEEE/ACM TCBB 2019; `flowpaths/utils/catfishheuristic.py`, BSD-3 notice there): contraction of trivial vertices, resolution of equations between edge weights (equal weights, subset sums) by merging, then greedy maximum-bottleneck paths; the better of its two variants. Its decomposition is an upper bound: the search over k returns it when k reaches its number of paths, and MFDW (if on) searches only below it, or is skipped if it meets L. Its path weights are added to the weights of MFDW (`"catfish_mfdw_weights"`). Applied only without subpath constraints and ignored edges, with integer and conserved flow values, and when the greedy decomposition does not already meet L. |
| `"catfish_time_limit"` | `5` | Time limit in seconds of the catfish heuristic (at most the remaining time); if reached, it gives nothing. |
| `"catfish_mfdw_weights"` | `"union"` | `"union"`: one MFDW with W = the default weights and the weights of catfish's paths; `"second_run"`: the default MFDW, then a second MFDW with W = catfish's weights and the flow values, below the best decomposition found. |
| `"optimize_with_junction_mfdw_rescue"` | `False` | AUTO uses this bounded retry for hard integer MFD under the conditions below. After original MFDW and validated junction refinement: one primal-only retry if the best incumbent strictly improved, its gap is exactly one, and the refined union domain contains a new weight absent from the complete original MFDW domain. Requires union weight policy, no subpath constraints or ignored edges. Restricted infeasibility never raises a lower bound. Explicit `False` disables it. See [scope and proof](junction-mfdw-rescue.md). |
| `"junction_mfdw_rescue_time_limit"` | `10.0` | Nonnegative finite seconds, also capped at 10 seconds and 20% of the remaining original solve time. Includes domain preparation, native construction, solving and witness validation. Zero disables the retry. The ordinary `mfdw_time_limit` also applies. |
| `"optimize_with_fdsc_heuristic"` | `False` | Only with contiguous subpath constraints covered entirely, integer weights, no ignored edges: a decomposition satisfying the constraints by the bridge reduction of Williams et al. (IEEE/ACM TCBB 2023; `flowpaths/utils/fdscsafety.py`): the constraints are merged by the greedy of their Algorithm 1, each merged run becomes a bridge edge (flow 1, subtracted from its edges), bridge reweighting, then greedy maximum-bottleneck paths and/or the catfish heuristic on the reduced graph, mapped back. Its number of paths is an upper bound: the search over k returns it when k reaches it. Skipped when the greedy decomposition meets L. Statistics `fdsc_heuristic_*`. |
| `"fdsc_heuristic_method"` | `"best"` | `"greedy"`, `"catfish"`, or `"best"` (both, the one with fewer paths). |
| `"fdsc_heuristic_time_limit"` | `5` | Time limit in seconds of the catfish run of the heuristic. |
| `"use_split_weights_lowerbound"` | `False` | Only with `weight_type=int`: the *split weights* (`flowpaths/utils/splitweights.py`, `notes/28` §1). Every s-t path crosses a *one-crossing cut* (a level cut, or a maximum antichain of a closed set of a minimum flow) exactly once, so the weights of a decomposition into k positive paths *refine* the flow values of every such cut with t positive edges, with exactly k &minus; t extra parts. If no multiset of k positive integers refines all cuts, no decomposition into k paths exists: for k = w, w + 1, w + 2 (w = the width, the largest cut), L is raised past every such k (combinatorial, milliseconds; also with subpath constraints and ignored edges). | yes |
| `"optimize_with_split_weights"` | `False` | Integer weights, no subpath constraints: at every k = w .. w + `"split_weights_max_extra"` of the search, before the `kFlowDecomp` model, decides k exactly when possible: no candidate &rArr; k infeasible (no ILP); all candidate multisets enumerated &rArr; MFDW with exactly k paths over their values (with the multiplicity bounds); otherwise the exact *split model* (MFDW over the values of a maximum antichain for the paths whose weight is a value of the cut, and 2j free path layers for the parts of the split values). A solution is optimal (the search reached k), a proof of infeasibility proves k infeasible; on a time-out the `kFlowDecomp` model is solved as usual. Not run (nor the anchored decision below) once a known decomposition has at most k paths: the `kFlowDecomp` model at k accepts the greedy decomposition without an ILP (statistic `split_decision_skipped_k`). | yes |
| `"split_weights_max_extra"` | `2` | The largest j = k &minus; w for which the split weights are used. |
| `"split_weights_time_limit"` | `2.0` | Seconds for the enumeration of the candidates (at each k). |
| `"split_weights_mfdw_time_limit"` | `10` | Seconds for the exact model at each k (at most half of the remaining time). |
| `"split_weights_max_values"` | `400` | No MFDW over the complete candidate values when they are more than this (the split model is used). |
| `"use_mandatory_free_lowerbound"` | `False` | Integer weights, no subpath constraints, no ignored edges, conserved integer flow on a DAG: the *mandatory-free antichain bound* (`flowpaths/utils/splitfreecover.py`, `notes/58`). Take a one-crossing cut with t positive edges (the widest ones of the split weights). In a decomposition into k = t + j positive paths, grouped by the cut edge they cross, a group of one path has the weight of its cut edge and at most 2j paths are in larger groups. An edge e whose flow is not a sum of distinct cut values comparable with e (on a common path) needs a path of a larger group, and W such edges, pairwise on no common path, need W distinct ones: k &ge; t + &lceil;W/2&rceil;, without an ILP. The cut scan takes at most `"mandatory_free_time_limit"` seconds (and 2% of the remaining time); it is skipped when the greedy decomposition meets the lower bound. |
| `"mandatory_free_time_limit"` | `1.0` | Seconds for the cut scan of the mandatory-free bound. |
| `"optimize_with_anchored_split"` | `False` | Same scope: at k = t + j with `"anchored_split_min_extra"` &le; j &le; `"anchored_split_max_extra"`, when W = 2j (the mandatory-free edges fill all free paths) and a decomposition with k + 1 paths is known, decides k exactly with the *cut-anchored* split model before the `kFlowDecomp` model: the split model of the split weights where each cut edge carries either one singleton path of its own weight or 2..j + 1 free paths, every mandatory-free edge is covered by a free path, the free paths through an antichain of them are labelled, and guarded pairing rows (`flowpaths/utils/splitpair.py`) are added within `"anchored_split_static_pair_time_limit"` seconds (at most 1 s and 5% of the stage). It gets the remaining time (or `"anchored_split_time_limit"`); on a time-out k is unknown, never excluded. |
| `"anchored_split_min_extra"`, `"anchored_split_max_extra"` | `3`, `5` | The range of j = k &minus; t of the anchored decision (below 3 the split weights decide k). |
| `"anchored_split_time_limit"` | `None` | Seconds of the anchored decision (`None`: the remaining time). |
| `"anchored_split_static_pair_time_limit"` | `1.0` | Seconds of the guarded pairing rows (0: none). |
| `"use_split_cut_scan_lowerbound"` | `False` | AUTO enables the cut scan for unconstrained integer MFD with no ignored edges, width at least 10, initial greedy gap at least 2 and at most 1,200 edges. Explicit activation applies on a simple DAG with conserved nonnegative integral flow under the same constraint and weight assumptions. It scans the existing generated one-crossing cuts, including narrower level cuts. Records the mandatory-antichain bound t + &lceil;W/2&rceil; and, at W = 2j, tests exact empty-guard pairing. A complete pairing conflict raises the lower bound past k = t + j. Physical equal-weight anchors remain distinct. The scan is skipped when an incumbent already meets the lower bound. Statistics: `split_cut_scan_*`, including replayable cut/antichain and pairing certificates. |
| `"split_cut_scan_time_limit"` | `1.0` | Nonnegative finite seconds for cut discovery, validation and pairing, also capped at 5% of remaining time. A zero cap disables discovery. The same cap bounds domain selection at each class stage. Deadlines are cooperative during Python graph operations; time already spent is deducted before any native solve or fallback. |
| `"split_cut_scan_max_extra"` | `5` | Largest positive j = k &minus; t for pairing and class stages. Other cuts can still give the antichain lower bound. Positive integer. |
| `"optimize_with_split_weight_classes"` | `False` | Exact saturated class model (`flowpaths/utils/splitclasses.py`). AUTO uses the same hard integer MFD gate as the cut scan; before ordinary split/layered models at k, select a cut with W = 2j and a small complete residual domain. Every free path crosses exactly one mandatory antichain edge; its weight is that edge's flow minus compatible physical singleton weights. Integer commodity flows over these complete domains, with exact edge mass, one free carrier per mandatory edge and zero-or-two per anchor, decide k exactly. No historical bounds, supplied paths or incumbent-gap requirement. Infeasibility excludes k; unknown/resource caps leave the ordinary fallback its remaining budget. Enable the scan lower bound separately to use those proofs before the loop. |
| `"split_weight_classes_time_limit"` | `10.0` | Nonnegative finite seconds for one class stage, capped at 25% of remaining time. Includes discovery if uncached, complete-domain preparation, support pruning, selection, construction, native solving and primal replay. Zero disables the stage. |
| `"split_weight_classes_max_values"` | `512` | Positive integer cap on complete free-weight classes after sound pair-support pruning. Exceeding a cap skips that candidate; it never truncates a domain or proves infeasibility. |
| `"split_weight_classes_max_columns"` | `20000` | Positive integer cap on estimated and actual free-class columns. Singleton columns are separate. Subset-sum bitsets are additionally capped at 2,000,000 and individual unpruned residual domains at 20,000 values. |
| `"use_path_lp_lowerbound"` | `False` | Increases L to &lceil;LP&rceil;, the *path LP*: min &Sigma;<sub>P</sub> &lambda;<sub>P</sub> / b(P) over the source-to-sink paths P (b = bottleneck) subject to &Sigma;<sub>P &ni; e</sub> &lambda;<sub>P</sub> = f(e), solved by column generation (pricing: longest paths by the duals, one per flow threshold; HiGHS LP; `flowpaths/utils/pathlp.py`). A decomposition into k paths is a feasible point of cost &le; k, so the LP is a relaxation; when the column generation does not finish, a Lagrangian bound is used. | yes |
| `"path_lp_time_limit"` | `5.0` | Seconds for the column generation of the path LP. |
| `"optimize_with_heuristic_weights"` | `False` | As the catfish heuristic: greedy variants (maximum bottleneck with ties by the most / fewest edges, the widest path through the heaviest residual edge; `flowpaths/utils/pathlp.py`); the best one is an upper bound of the search (returned when k reaches it), and their weights are added to the weights of MFDW. | yes |
| `"optimize_with_restricted_weights_probe"` | `False` | Before the `kFlowDecomp` model at every k of the search, solves a *probe*: the same problem with every path weight restricted to a small set W (`"restricted_weights_set"`). When the search reaches k, no decomposition into fewer paths exists (every smaller k was proved infeasible, or skipped by a proven bound), so any solution of the probe is optimal and is returned; if the probe is infeasible or reaches its time budget, the full model is solved with the remaining time. Without subpath constraints (and with integer flow values) the probe is MFDW with exactly k paths (a compact model, one integer flow per weight); with subpath constraints it is the `kFlowDecomp` model at k with a weight domain (all its safe lists, fixings and subpath constraints; the domain is the same for all paths, so the fixings stay valid). If the MFDW model before the search was solved to optimality (or proved that no decomposition with fewer paths than the greedy exists) over a superset of W, the probe is skipped. Statistics: `restricted_weights_*`. On in the auto mode (2.7) without subpath constraints. See `flowpaths/utils/restrictedweights.py`. |
| `"restricted_weights_set"` | `"flows,flows_diffs"` | The candidate weights: `"flows"` (the distinct flow values of the edges that are not ignored), `"flows_heuristics"` (and the weights of the heuristic decompositions of `flowpaths/utils/pathlp.py`: greedy variants and both catfish variants), `"flows_lp"` (and the weights of the path LP), `"flows_pow2"` (and the powers of two, as MFDW), `"flows_diffs"` (and the differences between the flow of an edge entering and of an edge leaving the same node), `"antichain"` (the flow values of the edges in some maximum antichain), `"mingenset"` / `"mingenset_flows"` (a minimum generating set of the flow values, alone or with them; one `MinGenSet` ILP), `"greedy_flows"` (the flow values and the greedy weights), a list of numbers, or several of them separated by commas (or a list of names), tried in this order at every k within one time budget. |
| `"restricted_weights_time_fraction"` | `0.25` | The time budget of the probe at every k, as a fraction of the remaining time. |
| `"restricted_weights_time_limit"` | `10` | An upper bound in seconds on the budget of the probe at every k (also when there is no time limit). |
| `"restricted_weights_engine"` | `"auto"` | `"mfdw"` (the MFDW model with k paths; integer flow values and no subpath constraints only), `"layered"` (the `kFlowDecomp` model at k with the weight domain), or `"auto"` (MFDW when possible). |
| `"restricted_weights_encoding"` | `"z"` | Layered engine only: `"z"` (binaries z<sub>i,w</sub>, one weight per path, w<sub>i</sub> = &Sigma;<sub>w</sub> w z<sub>i,w</sub>; the products keep their encoding) or `"y"` (also the exact linearization of the products, &pi;<sub>e,i</sub> = &Sigma;<sub>w</sub> w y<sub>e,i,w</sub>, &Sigma;<sub>w</sub> y<sub>e,i,w</sub> = x<sub>e,i</sub>, y<sub>e,i,w</sub> &le; z<sub>i,w</sub>). |
| `"restricted_weights_free_layers"` | `0` | Layered engine only: at most this many paths may have a weight outside W. |
| `"optimize_with_forced_weights"` | `False` | `kFlowDecomp` (and so `MinFlowDecomp`), integer weights: path weights forced by the structure. A safe list fixed to a path that contains an edge with flow 1 gives that path weight 1 (it is the only path of positive weight through the edge), so its products become linear; in the search over k of `MinFlowDecomp` (where every path has positive weight) also the other paths cannot use that edge, every weight is at least 1, and &pi;<sub>e,i</sub> &ge; x<sub>e,i</sub> on the edges with flow smaller than k (at most f(e) paths use e). |
| `"optimize_with_forced_weight_counts"` | `False` | `kFlowDecomp` (and so `MinFlowDecomp`): counting constraints on the number n<sub>m</sub> of paths of weight m, valid for every decomposition and invariant under permutations of the paths (so they combine with all the fixings): n<sub>1</sub> &ge; the largest antichain of edges with flow 1 (integer weights), and, for an antichain A of positive edges (the leftmost and rightmost maximum antichains, level cuts), &Sigma;<sub>m</sub> max(0, c<sub>A</sub>(m) &minus; n<sub>m</sub>) &le; k &minus; &#124;A&#124; (at most k &minus; &#124;A&#124; of its edges are on two or more paths; the others are on one path, whose weight is their flow value). Encoded with binaries z<sub>i,m</sub> per path and forced value m, and a "free" option. |
| `"optimize_with_component_split"` | `True` | Solves the problem on every weakly connected component of the graph separately (with all the other options, lower bounds and heuristics applied to the component), and returns the union of the solutions: a minimum flow decomposition is the union of minimum flow decompositions of the components. See [Section 2.5](#25-weakly-connected-components-and-loops-over-k). |
| `"optimize_with_cache_across_k"` | `True` | The `kFlowDecomp` models for the different k share the preprocessing that does not depend on k. See [Section 2.5](#25-weakly-connected-components-and-loops-over-k). |

#### Flow-safe sequences (models with exact flows on DAGs)

For the models whose flow values are exact (`kFlowDecomp`, thus `MinFlowDecomp`), a sequence $S = (e_1, \dots, e_k)$
of edges is *flow-safe* if every decomposition of the flow has a path containing $e_1, \dots, e_k$ in this order (not
necessarily contiguously). This holds iff the *sequence excess* $\sum_i f(e_i) - \sum_j \kappa(v_j, u_{j+1})$ is
positive, where $\kappa(v, u)$ is the minimum flow leaving a set of nodes between the head $v$ of $e_j$ and the tail $u$
of $e_{j+1}$ (a local max flow); for contiguous sequences this is the excess of the flow-safe paths. See
`flowpaths/research/flowsafesequences.py` and `notes/14_flow_safe_sequences.md`.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_flow_safe_sequences"` | `False` | Extends the safe lists (flow-safe paths, dominator sequences, ...) to maximal flow-safe sequences, which join the safe lists before the antichain selection and the fixings. Skipped without exact flow edges, with ignored edges or with additional start/end nodes (unknown helper flows), and with given weights. | yes |
| `"flow_safe_sequences_seeds"` | `"all"` | `"all"`: extend every safe list (longer lists are more often pairwise incompatible, so more layers get fixed); `"antichain"`: only the lists selected by the maximum-weight antichain of the safe lists. | yes |
| `"flow_safe_sequences_time_limit"` | `30` | Time limit in seconds of the extension (stopping early is sound). | yes |

With subpath constraints (contiguous, covered entirely, integer weights, a constraint covered by a path of weight at
least 1), a path is *FDSC-safe* if every flow decomposition satisfying the constraints (any number of paths) has a path
containing it; it contains the flow-safe paths and the constraints, and is often longer (constraints can make a path
safe that no constraint touches). It is tested on the product of the graph with the automaton "the path avoids P"
(`flowpaths/utils/fdscsafety.py`, `notes/37_fdsc_safety.md`); all maximal ones by a two-finger scan along one
decomposition satisfying the constraints.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_fdsc_safe_paths"` | `False` | Adds the maximal FDSC-safe paths to the safe lists (before the flow-safe sequences, the antichain selection and the fixings), for every k. Skipped with float weights, a minimum covering weight above 1, partial coverage, gapped constraints, given weights, ignored edges other than the source/sink edges, or unknown helper flows. Statistics `fdsc_safe_paths_*`. | yes |
| `"fdsc_safe_paths_time_limit"` | `10` | Time limit in seconds of the scan (stopping early is sound). | yes |
| `"fdsc_safe_paths_mode"` | `"auto"` | `"auto"`: exact when at most 8 constraints have two lifts in a test (the enumeration of their lifts), otherwise the polynomial suffix relaxation (sound: a path is reported safe only when proved); `"exact"`: always enumerate; `"relaxation"`: the relaxation only. | yes |

### 2.3 Models on graphs with cycles

These options are read by [AbstractWalkModelDiGraph](abstract-walk-model.md), so they apply to all models on graphs with cycles: `kFlowDecompCycles`, `MinFlowDecompCycles`, `kLeastAbsErrorsCycles`, `kMinPathErrorCycles`, `kMinDiscordantNodesCycles`, `MinPathsMinDiscordantNodesCycles`, `kPathCoverCycles` and `MinPathCoverCycles`. Independently of these options, an edge not inside a strongly connected component can be used at most once by a walk.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_safe_sequences"` | `True` | Computes the maximal safe sequences of the trusted edges via dominators, on the graph where the strongly connected components are condensed (Sena and Tomescu, arXiv 2025). A set of them that must appear in different walks (an antichain) is fixed to distinct walks of the (M)ILP: an edge of a safe sequence that is not in a strongly connected component is fixed to be used once, and an edge in a strongly connected component to be used at least as many times as it appears in the safe sequence. | yes |
| `"optimize_with_safe_sequences_allow_geq_constraints"` | `True` | Adds the "used at least as many times" constraints for the edges inside strongly connected components. If `False`, these edges are not fixed. | yes |
| `"optimize_with_safe_sequences_fix_via_bounds"` | `False` | Fixes the variables via their bounds, instead of adding constraints. | yes |
| `"optimize_with_safe_sequences_fix_zero_edges"` | `True` | For every walk to which a safe sequence was fixed, fixes to 0 the edges that no walk through that safe sequence can use (reachability). | yes |
| `"optimize_with_safety_from_largest_antichain"` | `False` | When choosing which safe sequences to fix, first maximizes their number, and only then their total length. | yes |
| `"safe_lists_selection"`, `"safe_lists_selection_time_limit"` | `"antichain"`, `5.0` | As for the models on DAGs, with compatibility on the condensation (two edges in one strongly connected component are compatible). | yes |
| `"optimize_with_safety_as_subset_constraints"` | `False` | Instead of fixing the safe sequences to specific walks, adds all of them as subset constraints. | yes |
| `"optimize_with_max_safe_antichain_as_subset_constraints"` | `False` | Adds as subset constraints only the safe sequences of the antichain (instead of fixing them to specific walks). This is valid also when the walks are not interchangeable, for example with given walk weights. | yes |
| `"optimize_with_unitig_contraction"` | `False` | Builds the (M)ILP on the graph where every unitig is contracted into one edge, as for the models on DAGs (see [Graph contraction](#graph-contraction)). Every walk uses all edges of a unitig the same number of times; the upper bound on the multiplicity of a contracted edge is the smallest one of the edges of its unitig, and subset constraints get coefficients equal to the number of their edges in each contracted edge. Supported by `kFlowDecompCycles`, `MinFlowDecompCycles`, `kLeastAbsErrorsCycles`, `kMinPathErrorCycles`, `kMinDiscordantNodesCycles`, `MinPathsMinDiscordantNodesCycles`, `kPathCoverCycles` and `MinPathCoverCycles`. | yes |
| `"optimize_with_tight_weight_bounds"` | `True` | As for the models on DAGs (Section 2.1): bounds the walk weights by the maximum flow value F of an edge that is not ignored (at least the minimum weight of a walk covering a subset constraint, and the largest given weight), instead of k&middot;F (`kFlowDecompCycles`, `kLeastAbsErrorsCycles`, `kMinPathErrorCycles`) or (1 + `discordance_tolerance`)&middot;F (`kMinDiscordantNodesCycles`). A walk of weight w that uses an edge x times explains x&middot;w &ge; w of its flow, so the same arguments apply. The product of a walk weight and the number of times the walk uses an edge is bounded by F times the multiplicity bound of the edge. In `kFlowDecompCycles`, the product of walk i and edge e is also bounded by f(e) (the products of an edge sum up to its flow value) and by f(e)&middot;x(e, i). | yes |

### 2.4 Minimum Flow Decomposition on graphs with cycles

`MinFlowDecompCycles` solves `kFlowDecompCycles` models for k = L, L+1, ..., where L is at least the edge width of the graph; so all options of Section 2.3 apply. The following options are exact, in the same sense as in Section 2.2.

| Key | Default | What it does |
|---|---|---|
| `"use_min_gen_set_lowerbound"` | `False` | Increases L to the size of a minimum generating set of the flow values, in which every element can be used several times (a walk can use an edge several times). |
| `"optimize_with_given_weights"` | `False` | Before the search over k, solves one `kFlowDecompCycles` model in which the weights of the first walks are fixed to the distinct flow values (walks may be empty), and the safe sequences of the antichain are added as subset constraints (instead of being fixed to walks). Its solution is used when its number of walks equals the smallest k for which a solution exists. |
| `"optimize_with_given_weights_num_free_walks"` | `0` | Number of additional walks, with free weights, in the model with given weights. |
| `"add_min_gen_set_to_given_weights"` | `False` | Adds the elements of the generating set (computed with `"use_min_gen_set_lowerbound"`) to the given weights. |
| `"use_flow_width_lowerbound"` | `True` | As in Section 2.2, only with `weight_type=int`: the walks form an s-t flow g (counting every traversal of an edge) with g(e) &le; f(e). Computed on the graph and on its condensation, as below. |
| `"use_weighted_cut_lowerbound"` | `True` | As in Section 2.2 (&alpha;(e) is the largest bottleneck of a walk through e). On graphs with cycles, the minimum flow is computed both on the graph and on the graph whose strongly connected components are condensed (where every walk crosses each edge between two components at most once, and the circulations inside a component do not help), and the maximum is used. |
| `"optimize_with_component_split"` | `True` | Solves the problem on every weakly connected component separately, as in Section 2.2. |
| `"optimize_with_cache_across_k"` | `True` | The `kFlowDecompCycles` models for the different k share the preprocessing that does not depend on k, as in Section 2.2. |

### 2.5 Weakly connected components and loops over k

Every source-to-sink path (or walk) lies in one weakly connected component of the graph. The components are computed
on the graph of the model: after the node expansion for node-weighted graphs (where the global source and sink added
for additional start or end nodes do not connect components, since a path uses them only at its ends), and with the
additional edges (`additional_edges`), which can connect components. Every subpath (subset) constraint, ignored element
and error scaling factor belongs to the component of its edges. The following options are exact.

| Key | Default | Models | What it does |
|---|---|---|---|
| `"optimize_with_component_split"` | `True` | `MinFlowDecomp`, `MinFlowDecompCycles` | Solves the problem on every component separately (within the remaining time budget; a non-positive time limit is never passed to a solver), and merges the solutions (paths or walks, weights, statistics) into a solution of the same format. The components needing no path (no edge with non-zero flow that is not ignored, and no constraint) are dropped. The graph is not split if a constraint has edges in several components, or in the rare cases in which the model of a component would be infeasible, or would raise an error, while the model of the whole graph would not (a component without ignored edges not satisfying flow conservation; a component of a graph with cycles that no walk can reach; a component with constraints whose maximum flow value is smaller than the minimum weight of a path covering them). `MinFlowDecompCycles` with additional start or end nodes is not split. |
| `"optimize_with_component_split"` | `True` | `kMinPathError`, `kLeastAbsErrors`, `kLeastSquares`, `kMinPathErrorCycles`, `kLeastAbsErrorsCycles` | These models couple the components only through k: if component c receives k<sub>c</sub> paths, the objective is the sum of the optimal objectives of the components. Every component needs a minimum number L<sub>c</sub> of paths (for `kMinPathError`, all edges with positive flow must be covered, so L<sub>c</sub> is the width of the component, under its constraints; for `kLeastAbsErrors` and `kLeastSquares`, L<sub>c</sub> is 0, unless the component has constraints, or `cover_every_edge` is set). If k equals the sum of the L<sub>c</sub> (for `kMinPathError`, in particular with `k=None`), then the only possible allocation is k<sub>c</sub> = L<sub>c</sub>, and every component is solved with its number of paths. Not applied with `solution_weights_superset`, with `trusted_edges_for_safety_percentile` in `kMinPathErrorCycles`, or, for the piecewise-linear approximation of `kLeastSquares`, with `objective_upper_bound` (its residual bounds change the breakpoints). The models of the components of `kLeastSquares` receive the breakpoints of the whole graph, so that the approximation is the same as without the split. |
| `"optimize_with_component_dp"` | `False` | `kMinPathError`, `kLeastAbsErrors`, `kLeastSquares`, `kMinPathErrorCycles`, `kLeastAbsErrorsCycles` | For any k: computes the optimal objective OPT<sub>c</sub>(j) of every component c with j paths, for every j from L<sub>c</sub> to k minus the sum of the L of the other components (for `kLeastAbsErrors`, j = 0 means no path in the component, with error the sum of its scaled flow values; for `kLeastSquares`, of its scaled squared flow values, and the DP minimizes the piecewise-linear objective when the model is approximate), and chooses the k<sub>c</sub> summing to k with minimum total objective by a min-sum knapsack dynamic program. Since a path of weight 0 can always be added, OPT<sub>c</sub> is non-increasing in j; once OPT<sub>c</sub>(j) = 0, larger j are not solved, and the solution of the component is padded with paths of weight 0. The solution has exactly k paths. This can need many solves, but each on a smaller graph; in `NumPathsOptimization`, the values OPT<sub>c</sub>(j) are reused across k. |
| `"optimize_with_cache_across_k"` | `True` | `MinFlowDecomp`, `MinFlowDecompCycles`, `NumPathsOptimization` | The models that these classes build for the different k share the preprocessing that does not depend on k: the st-graph (`stDAG` / `stDiGraph`) and its width, the flow conservation check, the greedy decomposition and the flow-safe paths (`kFlowDecomp`), the maximal safe sequences via dominators, the antichain choosing the safe sequences fixed to distinct paths (a min-cost flow), and the edges fixed to 0 in every path. The models, and thus their solutions, are identical with and without this cache. |
| `"optimize_with_mip_start_from_previous_k"` | `False` | `NumPathsOptimization` (with models on DAGs) | Passes the solution for k-1, plus a copy of one of its paths with weight 0 (and slack 0), to the model for k as a MIP start (HiGHS: `Highs.setSolution`; Gurobi: the `Start` attribute); its paths are assigned to the paths of the (M)ILP so that the safety fixings are respected. The solver completes the values of the other variables. |

| `"optimize_with_delta_bounds"` | `False` (`True` in the auto mode) | `NumPathsOptimization` with `stop_on_delta_abs` / `stop_on_delta_rel`, models whose optimum does not increase with k (`kLeastAbsErrors`, `kLeastAbsErrorsCycles`: those with `get_objective_upper_bound_for_more_paths()`) | The rule at k + 1 only asks whether OPT(k + 1) &ge; &tau; (&tau; = OPT(k) &minus; delta, or (1 &minus; delta) OPT(k)). If a lower bound valid for every k (`get_objective_lowerbound_for_any_k()`: the distance from the flow values to the nearest flow, one LP) is &ge; &tau;, the rule holds without building the model for k + 1; otherwise the model for k + 1 is solved with the objective cutoff &tau; (internal key `"objective_cutoff"`: Gurobi `Cutoff`, HiGHS the row objective &le; &tau;): no solution within the cutoff means the rule holds, the solver stopping as soon as its bound proves it; otherwise its optimum is exact and the rule is applied as before. The chosen k and the solution are those of the exact rule (ties within the relative tolerance 10<sup>&minus;6</sup> of the objective values count as satisfying the rule, with and without this option). `kLeastAbsErrors.get_lowerbound_k()` is also the minimum number of paths containing all subpath constraints of full coverage (one minimum flow), so the loop starts there. |

For `NumPathsOptimization`, pass the last three keys in the `optimization_options` of the model (they are read by `NumPathsOptimization`).

!!! tip "Stopping threshold of NumPathsOptimization"

    `NumPathsOptimization` has no default stopping threshold. With `kLeastAbsErrors` and `kLeastSquares` we recommend
    `stop_on_delta_rel=0.3`: on clean data it gave the same paths as 0.1 and is much faster (the lower bound valid for
    every k stops the loop early), on noisy data it solved more graphs with higher precision, at a small recall cost on
    wide graphs without constraints. See [choosing the stopping threshold](numpathsoptimization.md#choosing-the-stopping-threshold).

When a model is solved on its components, its `solve_statistics` merge those of the models of the components (times and counts are added, sets are united), with the additional keys `"component_split_components"` (the number of components), `"component_split_components_solved"`, and, for the models with a fixed number of paths, `"component_split_mode"` (`"forced"` or `"dp"`). For these models, `model.solver.get_model_status()` and `model.solver.get_objective_value()` still work, but the other methods of the solver are not available.

### 2.6 k-Least Absolute Errors: objective-bound trusted edges

These options are read by `kLeastAbsErrors`, `kLeastAbsErrorsCycles`, `kLeastSquares` and `kLeastSquaresCycles` (for the least-squares models, the condition below is $\lambda_e f(e)^2 > U$). If $U$ is an upper bound on the optimum, then every edge $e$ that is not ignored, with error scaling factor $\lambda_e$ and flow value $f(e)$ such that $\lambda_e f(e) > U$, belongs to a path (walk) of positive weight in every optimal solution: otherwise its error alone would be $\lambda_e f(e) > U \geq OPT$. These edges are therefore trusted for the safety optimizations above. See [k-Least Absolute Errors](k-least-absolute-errors.md#3-objective-bound-trusted-edges) for the proof and the details. The upper bound can also be passed with the parameter `objective_upper_bound` of the models; [NumPathsOptimization](numpathsoptimization.md) passes the optimum for $k-1$ paths automatically.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_objective_bound_trusted_edges"` | `True` | Trusts the edges $e$ with $\lambda_e f(e) > U$, where $U$ is the smallest of `objective_upper_bound` and of the objective values of the heuristic solutions (below) that are feasible for the model, including its constraints. It has no effect if no such $U$ is available, with `cover_every_edge=True` (then all edges are already trusted), or with given path weights. | yes |
| `"objective_bound_heuristics"` | `["greedy", "min_error_flow_greedy"]` | The heuristic solutions giving $U$: the greedy decomposition into the $k$ heaviest paths (walks, extended with cycles) of the flow values, or of a minimum-error flow, repaired to cover the subpath (subset) constraints, with their bottlenecks as weights, or with re-fitted weights (a small (M)ILP). Every heuristic solution is used only if it is feasible for the model. Pass `[]` to use only `objective_upper_bound`. | yes |
| `"objective_bound_incumbent_time"` | `0` | If positive, the solver first runs for at most this number of seconds. If it does not find an optimal solution, and the objective value of its best solution trusts new edges, then the model is rebuilt with them, and solved within the remaining time limit. | yes |
| `"optimize_with_objective_bound_trusted_sequences"` | `False` | `kLeastAbsErrors` only (on DAGs; not the least-squares models): extends the safe lists and the edges of $T(U)$ to *$U$-trusted sequences*. For a sequence $S$ of edges, a pivot edge $e_p$ of $S$ and every gap between consecutive edges of $S$, the *leakage* of the gap is a minimum cut (flow values as capacities, unobserved edges of infinite capacity) that the paths through $e_p$ must cross to avoid the next (previous) edge of $S$. If $f(e_p)$ minus the leakages exceeds $U / \min_e \lambda_e$, then every solution of objective at most $U$ has a path of positive weight containing $S$ (the error of the edges crossed is at most $U$). The candidates of the extension are the paths of the heuristic solution of value $U$ that contain the seed (every $U$-trusted sequence lies in one of them). Every $U$-trusted sequence contains an edge of $T(U)$, so the option has no effect when $T(U)$ is empty. See `flowpaths/utils/trustedsequences.py`. | yes |
| `"objective_bound_trusted_sequences_seeds"` | `"all"` | The seeds of the $U$-trusted sequences: `"all"` (every safe list, and the edges of $T(U)$ in none of them) or `"antichain"` (the lists selected by the maximum-weight antichain). | yes |
| `"objective_bound_trusted_sequences_time_limit"` | `10` | Time limit in seconds of the extension (stopping early is sound). | yes |

### 2.7 Auto mode: optimizations chosen from features of the input

With `optimization_options={"mode": "auto"}`, the models `MinFlowDecomp`, `kFlowDecomp`, `kLeastAbsErrors`,
`kMinPathError`, `kLeastSquares`, their versions with cycles, and `MinPathCover` (three rules: safe-lists lower bound, min-flow path cover, constraint gap filling) choose the optimizations below from cheap features of the input
(milliseconds; one min-flow, one greedy decomposition, one unitig pass). The principle is: *an optimization is applied
when a feature says that its mechanism has something to work on*. All these optimizations are exact, so the auto
mode changes the running time, never the optimal objective value.

- **Explicit options always win.** A key that you set in `optimization_options` is never changed by a rule (the
  rule is reported as `"overridden by the user"`). For example, `{"mode": "auto", "optimize_with_unitig_contraction": False}`.
- **Report.** `solve_statistics["auto_mode"]` holds the features, and for every rule whether it fired, the values it
  set, and why (with the feature values).
- **Default.** `"mode"` defaults to `"default"` (the static defaults of the tables above), so that existing code and
  results are unchanged. The other models accept `"mode": "auto"` and use their static defaults.

| Rule | Keys set | Feature test | Mechanism |
|---|---|---|---|
| component split | `optimize_with_component_split` | components &ge; 2 (on otherwise too: a no-op) | a path lies in one weakly connected component, so several small models replace one large one |
| component DP | `optimize_with_component_dp` | error model, components &ge; 2, and the allocation of k is not forced (`kLeastAbsErrors`, or k > width); not `kLeastSquares`, where the DP lost graphs (the component rules do not apply to it: its static defaults split only when the allocation is forced) | a min-sum DP over small per-component models replaces the model of the whole graph |
| unitig contraction | `optimize_with_unitig_contraction` | fraction of edges kept by the contraction &le; 0.99 (`kLeastSquares`: &le; 0.6, where it gains; not `kLeastSquaresCycles`, which has no contraction) | a path uses all edges of a unitig or none, so one variable per unitig replaces one per edge |
| MFDW | `optimize_with_mfdw` | `MinFlowDecomp`, integer weights, no subpath constraints, and greedy &minus; lower bound &ge; 1 | the MFDW upper bound U stops the search over k at U; if the greedy meets the lower bound, it is already optimal |
| catfish heuristic | `optimize_with_catfish` | as MFDW: `MinFlowDecomp`, integer weights, no subpath constraints, and greedy &minus; lower bound &ge; 1 | Catfish's equations between edge weights (Shao and Kingsford) give a decomposition, an upper bound that stops the search over k, and path weights that, added to the weights of MFDW, let MFDW find better upper bounds (370 hard MFD graphs: HiGHS 156 &rarr; 167, Gurobi 169 &rarr; 172 solved, 1.32&times; / 1.23&times;; catfish median 0.12 s) |
| FDSC bridge heuristic | `optimize_with_fdsc_heuristic` | `MinFlowDecomp` with contiguous subpath constraints of full coverage, integer weights, no ignored edges (skipped inside when the greedy decomposition satisfies the constraints and meets the lower bound) | the constraints merged by the greedy of Williams et al., each run a bridge edge, bridge reweighting, then greedy and catfish on the reduced graph: a decomposition satisfying the constraints, an upper bound returned by the search over k when k reaches it (140 btad640 / SEA24 dev graphs: HiGHS 105 &rarr; 106 solved, 1.37&times;, Gurobi 108 &rarr; 108, 1.22&times;; 1,125 provisional graphs: HiGHS 1062 &rarr; 1064, 1.10&times;, Gurobi 1064 &rarr; 1063 (noise near 60 s), 1.05&times;; heuristic median 0.01 s; `notes/37`) |
| restricted-weight probe | `optimize_with_restricted_weights_probe` | as MFDW: `MinFlowDecomp`, integer weights, no subpath constraints, and greedy &minus; lower bound &ge; 1; also with subpath constraints (any weight type) on long, narrow DAGs: longest path &ge; 50 &times; the width (Huizenga-thesis perfect graphs h = 7&ndash;9: 19 &rarr; 30 / 20 &rarr; 29 of 32 solved, Gurobi / HiGHS, `notes/36`) | when the search reaches k no decomposition into fewer paths exists, so a decomposition into k paths with weights among the edge flows (then also their node differences) is optimal; MFDW with exactly k paths finds it, or proves there is none, usually in well under a second (catfish-LP simulated time-outs, 300 s: HiGHS 14 &rarr; 17, Gurobi 4 &rarr; 6 of 57 solved); with subpath constraints the probe (a kFlowDecomp model with a weight domain) lost time, so the rule does not fire there |
| split weights | `use_split_weights_lowerbound`, `optimize_with_split_weights` | as MFDW: `MinFlowDecomp`, integer weights, no subpath constraints, and greedy &minus; lower bound &ge; 1 | at k = width + j the path weights refine the flow values of every one-crossing cut with exactly k &minus; t extra parts: k is excluded without an ILP when no multiset does (lower bound), and at k &le; width + 2 the search decides k by MFDW over the candidate weights or by the split model. 370 hard MFD DAGs, 60 s: HiGHS 164 &rarr; 172 solved (1.22&times;), Gurobi 169 &rarr; 181 (1.40&times;); with subpath constraints the bound was 0.90&ndash;0.96&times; (`notes/28`) |
| anchored split | `use_mandatory_free_lowerbound`, `optimize_with_anchored_split` | as the split weights: `MinFlowDecomp`, integer weights, no subpath constraints, and greedy &minus; lower bound &ge; 1 (no ignored edges, conserved integer flow, checked inside) | with k = t + j paths, at most 2j lie in the non-singleton groups of a one-crossing cut of t edges, so W pairwise incomparable edges whose flow is no sum of comparable cut values give k &ge; t + &lceil;W/2&rceil; (no ILP); at W = 2j (3 &le; j &le; 5) and a known decomposition with k + 1 paths, the cut-anchored split model decides k |
| antichain weights | `optimize_with_antichain_weights` | `MinFlowDecomp` or `kFlowDecomp` on a DAG, and k = the width of the positive, non-ignored edges (k of `kFlowDecomp`; for MFD the lower bound, the first k tried) | every path contains exactly one edge of a maximum antichain, so the path weights are its flow values, and the model becomes the linear given-weights model; for MFD, maximum antichains with different values raise the lower bound (see [2.9](#29-safety-beyond-fixing-excess-flow-cuts-weight-determining-cuts-restarts)); this replaces the former trigger "a level cut with k positive edges" of `optimize_with_exact_cut_weights` |
| flow-safe sequences | `optimize_with_flow_safe_sequences` | always (`MinFlowDecomp`, `kFlowDecomp` on DAGs) | a sequence with positive sequence excess lies in a path of every decomposition; the safe lists extended to maximal such sequences are longer and more often pairwise incompatible, so more layers are fixed (see [Flow-safe sequences](#flow-safe-sequences-models-with-exact-flows-on-dags)) |
| safe-list selection | `safe_lists_selection` (overridden also by `optimize_with_safety_from_largest_antichain`) | always `"incompatible_lex"` (`MinFlowDecomp`, `kFlowDecomp`, `kLeastAbsErrors`, `kMinPathError` on DAGs, `MinFlowDecompCycles`, and the discordant-nodes models `kMinDiscordantNodes` / `MinPathsMinDiscordantNodes`; the other walk models and `kLeastSquares` keep `"antichain"`) | pairwise-incompatible safe lists lie in different paths of every solution; the largest such set (then the one fixing the most variables) fixes more layers than the lists through a maximum-weight edge antichain (milliseconds, never fewer lists) |
| constraint closure | `optimize_with_constraint_closure` | the discordant-nodes models with subsequence constraints and without additional starts or ends: `"close"` | every path containing a constraint contains its closure (the dominators of its first node, the nodes on every path between consecutive nodes, the post-dominators of its last node), so a constraint whose closure lies in another's is implied and removed, and the others become their (longer) closures (MultiTrans read-pair constraints: 82% implied; HiGHS 95 &rarr; 98 of 104 solved, 1.26&times;; `notes/43`) |
| safe-lists lower bound | `use_safe_lists_lowerbound` | always (MFD); `MinPathCover` with subpath constraints of full coverage | c pairwise-incompatible lists of the kFlowDecomp (kPathCover) pool prove k &ge; c, which can exceed the width; with `"incompatible_lex"` c is the number of fixed lists (free) |
| min-flow path cover | `optimize_with_min_flow_cover` | `MinPathCover` without subpath constraints, or with contiguous ones of full coverage | after removing the constraints contained in others, "lie on a common path and start earlier" is a partial order, so a minimum path cover with subpath constraints is one minimum flow, without any ILP (400 btad640 / SEA24 graphs: all solved by both, 4.8&times; / 6.7&times; faster with HiGHS / Gurobi) |
| constraint gap filling | `optimize_with_constraint_gap_filling` | the subpath constraints have gaps (consecutive edges not sharing a node), with full coverage; `MinFlowDecomp`, `kFlowDecomp`, `kLeastAbsErrors`, `kMinPathError`, `kLeastSquares` on DAGs, `MinPathCover` (whose minimum flow cover then also applies when the filled constraints are contiguous) | a gap with a unique bridge is crossed by that bridge in every solution, so filling it is exact; contiguous constraints avoid one scan of the graph per gap (safety fixings, objective-bound walk completions) and allow the minimum flow cover (contig variation graphs of the Huizenga thesis, notes/33: kLAE 1.7&ndash;1.8&times; geo-mean and +2 solved, `MinPathCover` 3.6&ndash;3.8&times;, with both solvers) |
| NumPathsOptimization delta bounds | `optimize_with_delta_bounds` | always (`kLeastAbsErrors`, also with cycles; read by `NumPathsOptimization` with `stop_on_delta_abs` / `stop_on_delta_rel`) | the rule at k + 1 only asks whether OPT(k + 1) &ge; &tau;: a lower bound valid for every k (the distance to the nearest flow) or the solver's bound under the objective cutoff &tau; decides it with the outcome of the exact rule (see [2.5](#25-weakly-connected-components-and-loops-over-k); Huizenga-thesis graphs 4 &rarr; 11 / 0 &rarr; 10 of 46 solved, SIRV 1.7&ndash;2.1&times;, TCBB24 1.3&times;, `notes/36`) |
| integer weights for integral flows | `optimize_with_integer_weights_for_integral_flows` | never fires (`MinFlowDecomp`; reported as not applied): not exact: with integer weights the minimum can need more paths (Vatinlen et al. 2008), although they were equal on every instance we tried (see [2.2](#22-minimum-flow-decomposition-on-dags)) | with `weight_type=float` and integral flow values, the integer-only optimizations above could apply; pass `weight_type=int` yourself if integer weights fit your data |
| weighted-cut bound | `use_weighted_cut_lowerbound` | always (MFD) | a higher lower bound skips values of k and certifies the greedy decomposition |
| objective-bound trust | `optimize_with_objective_bound_trusted_edges` | always (except `kLeastAbsErrors` on DAGs whose longest path has &ge; 500 edges when the greedy U of the features trusts no edge: there U, a sum of errors along long paths, exceeds every single-edge error; `kLeastAbsErrors`, `kLeastSquares`, also with cycles; for the least-squares models T(U) = {e : &lambda;<sub>e</sub> f(e)<sup>2</sup> &gt; U}) | an edge whose error alone exceeds U is covered in every optimal solution |
| heuristic MIP start | `optimize_with_heuristic_mip_start` | `kLeastAbsErrors` with subpath constraints | with subpath constraints the solver finds a first feasible solution late; the best objective-bound heuristic solution (the greedy decomposition, repaired to cover the constraints, with re-fitted weights) is passed as a MIP start (so not where the objective-bound trust is skipped, i.e. on deep graphs, notes/33). 140 btad640/SEA24 graphs, two runs: HiGHS 31 &rarr; 33 solved, 1.38&ndash;1.42&times;; Gurobi 47 &rarr; 52&ndash;53, 1.04&ndash;1.11&times;; 146 noisy graphs with simulated constraints: HiGHS +2/+3 net, 1.06&ndash;1.10&times;, Gurobi +1/&minus;1, 1.00&ndash;1.02&times;; without constraints and for `kLeastSquares` it was neutral to negative (`notes/29`) |
| tight weight bounds | `optimize_with_tight_weight_bounds` | always (not the least-squares models, which do not read it: `kLeastSquares` always bounds the weights by F) | big-M constants F instead of k&middot;F |
| product flow conservation | `optimize_with_product_flow_conservation` | always (`kLeastAbsErrors`, `kLeastSquares`, also with cycles); `kMinPathError` on DAGs when k &gt; width; not MFD | the products w_i·x(e, i) of a path are a flow of value w_i, so the explained flow of the LP relaxation is a flow, and the LP bound is at least the distance from f to the nearest flow (see [2.11](#211-product-flow-conservation)) |
| exact-flow certificate | `optimize_with_exact_flow_certificate`, `exact_flow_mfd_time_limit` (2 s) | always (`kLeastAbsErrors`, `kLeastSquares`, `kMinPathError` on DAGs; not with given weights or with `kMinPathError(coverage_decay=...)`); acts only when the flow values are a flow | if the flow values are a flow, the optimum is 0 iff a decomposition into at most k paths satisfies the model; a heuristic decomposition, or one `kFlowDecomp` with k paths within 2 s, certifies it and the model is solved without an (M)ILP (see [2.15](#215-error-models-on-exact-flows); Huizenga perfect graphs, Bedaux's CVGs, TCBB24 exact flows: 1.2&ndash;33&times;, e.g. kLS HiGHS 32 &rarr; 48 and 80 &rarr; 115 solved; 0 objective mismatches; `notes/39`) |
| exact-flow pfc gate | `exact_flow_pfc_gate` | `kLeastAbsErrors`, `kLeastSquares` on DAGs without subpath constraints | on a flow the LP bound of the product flow conservation (the distance to the nearest flow) is 0, so its rows are dropped (Bedaux's CVGs, k below the number of haplotypes: kLAE HiGHS 50 &rarr; 75 of 84 solved; with constraints the gate was mixed, and on the cyclic models it did not help: RECOMB26 perfect graphs, kLAE-cycles HiGHS 131 &rarr; 124 of 180, `notes/39`) |
| given-weights safety (R_agg) | `optimize_with_given_weights_safety` | `kLeastAbsErrors`, `kLeastSquares` (DAGs), UB &minus; LB &gt; 0 and &#124;T(U)&#124;/m &le; 0.5 | the class-flow relaxation of the solutions of objective &le; U proves more safe paths |
| R_agg size gate | `given_weights_safety_min_size` | always 100 (`kLeastAbsErrors`) | R_agg is skipped on the models with (model-graph edges) &times; k &lt; 100 (small graphs, the component models of the DP), which the plain ILP solves in milliseconds |
| R_agg deferral | `given_weights_safety_deferral_time` | 2 s with Gurobi (`kLeastAbsErrors`; acts only when R_agg is on; off with HiGHS, where one TCBB24 graph was lost) | R_agg runs many small ILPs (up to a quarter of the time limit), which pay off only on models the plain ILP does not solve quickly: the model is first solved without R_agg for min(2 s, 10% of the time limit), and rebuilt with R_agg (the incumbent as U and as a MIP start) only if that does not prove optimality (Gurobi: Bedaux's artificial CVGs without contigs 8.5&times;, klae2 1.18&times;, TCBB24 NumPathsOptimization 2.08&times;, same solved; notes/38) |

The thresholds were derived on half of a development set of 380 instances (MFD, kLAE, kMPE, MFD and kMPE with cycles;
HiGHS, 1 thread, 60 s) and validated on the other half; the rules of the least-squares models on 348 DAGs (IsoQuant raw,
TCBB24 noisy) and 180 cyclic graphs (RECOMB26 imperfect), with HiGHS and Gurobi (`results/feeling/auto_kls`). The later
rules (product flow conservation, flow-safe sequences, safe-list selection, safe-lists lower bound, restricted-weight probe, catfish heuristic, min-flow path cover, split weights) were each kept only
if, on top of the auto mode, they solved no fewer instances and were at least 1.1&times; faster (geometric mean) or
solved clearly more, with both HiGHS and Gurobi (1 thread, 60 s). Further rules can be added with
`flowpaths.utils.automode.register_auto_rule()`.

``` mermaid
flowchart TD
    IN(["model + graph + options"]) --> MODE{"optimization_options<br/>mode = 'auto'?"}
    MODE -- "no: static defaults" --> OUT
    MODE -- "yes: features in ms" --> DN{"discordant nodes?<br/>(kMinDiscordantNodes,<br/>MinPathsMinDiscordantNodes)"}
    DN -- "yes" --> DNR["subsequence constraints (no extra<br/>starts/ends) → constraint closure:<br/>implied ones removed, the others<br/>closed (dominators, post-dominators);<br/>always: safe-list selection incompatible_lex"]
    DNR --> OUT
    DN -- "no" --> C{"components ≥ 2?<br/>(not kLS)"}
    C -- "yes: a path lies in one component,<br/>so several small models replace one" --> SPLIT["component split"]
    C -- "no: nothing to split" --> U
    SPLIT --> D{"error model and allocation<br/>not forced? (kLAE, or k > width)"}
    D -- "yes: min-sum DP over<br/>per-component models" --> DP["component DP"]
    D -- "no: every component needs<br/>its width (kMPE, k = width)" --> U
    DP --> U
    U{"unitig kept-edge<br/>fraction ≤ 0.99?<br/>(kLS: ≤ 0.6)"} -- "yes: a path uses a whole unitig,<br/>one variable per unitig" --> CON["unitig contraction"]
    U -- "no: nothing to contract<br/>(most cyclic graphs)" --> M
    CON --> M
    M{"MFD on a DAG, int weights,<br/>no subpath constraints?"} -- "no" --> XC
    M -- "yes" --> G{"gap = greedy − LB ≥ 1?"}
    G -- "no: greedy meets the LB,<br/>certified optimal without an ILP" --> XC
    G -- "yes: the bounds U of catfish and MFDW<br/>stop the k-loop at U" --> MFDW["catfish heuristic (its decomposition is<br/>an UB, its path weights join MFDW's W),<br/>then MFDW before the k-loop"]
    MFDW --> XC
    XC{"MFD or kFD on a DAG:<br/>k = width of the positive edges?<br/>(k = the lower bound for MFD)"} -- "yes: every path contains one edge<br/>of a maximum antichain, so the weights<br/>are its flow values" --> XCW["antichain weights<br/>(linear, given-weights model;<br/>MFD: LB + 1 if two maximum<br/>antichains have different values)"]
    XC -- "no" --> ALW
    XCW --> ALW
    ALW["always on: weighted-cut LB (MFD: a higher LB skips k);<br/>tight weight bounds (big-M = F, not k·F; not kLS);<br/>objective-bound trust (kLAE: λf(e) > U,<br/>kLS: λf(e)² > U ⇒ e trusted);<br/>product flow conservation (kLAE, kLS, DAG and cycles;<br/>kMPE if k > width: the LP explains f by a flow);<br/>flow-safe sequences (MFD, kFD on DAGs: safe lists<br/>extended by sequence excess, more fixed layers);<br/>safe-list selection (MFD, kFD, kLAE, kMPE on DAGs;<br/>MFD with cycles: the most pairwise-incompatible<br/>safe lists, incompatible_lex);<br/>safe-lists LB (MFD; MinPathCover with subpath<br/>constraints: k ≥ their number);<br/>MinPathCover: one min flow, no ILP (no or<br/>contiguous constraints, full coverage)"]
    ALW -- "kLAE, kLS (DAGs), UB > LB, |T(U)|/m ≤ 0.5:<br/>class-flow relaxation proves more safe paths" --> RAGG["R_agg given-weights safety<br/>(kLAE: skipped on the models<br/>with edges × k < 100)"]
    ALW --> OUT(["solve; rules and reasons in<br/>solve_statistics['auto_mode']"])
    RAGG --> OUT
```

### 2.7b Discordant nodes: the lexicographic loop and its options

`MinPathsMinDiscordantNodes` minimizes the number of discordant nodes over all numbers of paths k, and then k
(`lexicographic=True`, the default; MultiTrans' objective). A lower bound D over all k (the minimum number of
discordant nodes of a nonnegative flow, one MILP with one binary per node, `flowpaths/utils/discordancebound.py`,
certified by a witness solution) stops the loop over k at the first k whose optimum is D; the model for k + 1 gets the
objective cutoff OPT(k) &minus; 1, the objective target D and the solution for k as MIP start. The values are
evaluated from the paths and weights (relative tolerance 1e-6) after a weight polish LP, and a k is solved again with
margins inside the intervals of the nodes counted as concordant only within the solver tolerances. Statistics:
`solve_statistics["lexicographic"]` (`lower`, `upper`, `certified`, `best_value`, `best_k`, `certified_optimal`,
`numerical_discrepancies`, `margin_retries`). `lexicographic=False` keeps the former rule (stop at the first k where
the optimum does not improve).

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_constraint_closure"` | `False` (auto: `"close"`) | `"reduce"`: removes the subsequence constraints implied by another (closure inclusion); `"close"`: also replaces the others by their closures (`flowpaths/utils/constraintclosure.py`). Not with additional starts or ends. | yes |
| `"optimize_with_discordance_heuristic_start"` | `False` | MIP start at the first k from the minimum path cover with weights fitted by a small MILP; at later k, the solution for k &minus; 1 plus a path of the witness of D, refitted. Not in the auto mode (0.96&ndash;1.06&times;). | yes |
| `"discordance_k_search"` | `"linear"` | `"decision"`: when D is certified, every k gets the cutoff D (only "is OPT(k) = D?"); no intermediate solutions. Not in the auto mode (1.00&ndash;1.12&times;, within the noise). | yes |
| `"discordance_gurobi_indicators"` | `True` | `kMinDiscordantNodes` with Gurobi: indicator constraints for the discordance (else the big-M rows, as with HiGHS; 1.01&times;). | yes |

### 2.8 Given-weights safety (experimental)

These options are read by `kLeastAbsErrors`, `kMinPathError`, `kLeastSquares` and `kMinDiscordantNodes` on DAGs, with integer weights (`weight_type=int`) and without given path weights. With an upper bound $U \geq OPT$, the models build the relaxation $R_{agg}(U)$: one integer flow per power-of-two weight class (the number of paths with that bit of their weight using each edge), with the objective turned into the budget $\leq U$ (kMinPathError: the path slacks form a flow whose value is the objective; kLeastSquares: a convex quadratic budget with Gurobi, and the tangent rows of the model's own piecewise-linear approximation with HiGHS; kMinDiscordantNodes: a budget on the number of discordant nodes). The paths that lie in a unit path of every decomposition of every solution of $R_{agg}(U)$ lie in a positive-weight path of every optimal solution; they are found with btad640's group testing, and added to the other safe lists before the antichain selection and the fixings. This runs on every component (see 2.5) and on the contracted graph (see Graph contraction). $U$ is the one of the objective-bound heuristics (2.6) for kLeastAbsErrors and kLeastSquares, and that of a small restricted-master ILP over candidate paths for kMinPathError and kMinDiscordantNodes. The optimum of $R_{agg}(U)$ is a lower bound on the optimum: if it reaches $U$, the heuristic solution is optimal, and its paths are fixed to the $k$ layers (the solver then only finds the weights). See `flowpaths/utils/givenweightssafety.py` for the soundness argument.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_given_weights_safety"` | `False` | Computes the $R_{agg}$ safe paths and the lower bound, as above. It is skipped (see `"given_weights_safety_status"`) with float weights, given path weights, `optimize_with_safety_as_subpath_constraints`, if no upper bound is available, and, for kMinPathError, with `path_length_factors`. Subpath constraints with partial coverage are dropped from the relaxation. | yes |
| `"given_weights_safety_time_limit"` | `30` | Time limit (seconds) of the computation, per model (component). Candidates not proven safe within it are dropped. | yes |
| `"given_weights_safety_min_size"` | `0` | The computation is skipped (status `"skipped: small model"`) on the models whose number of edges of the model graph (after contraction) times k is below this value, e.g. the small models of the components in the component DP, which the plain ILP solves in milliseconds. | yes |
| `"given_weights_safety_deferral_time"` | `0` | If &gt; 0 (models with an objective upper bound: `kLeastAbsErrors`, `kLeastSquares`), the computation is deferred (status `"deferred"`): the model is first built and solved without it for at most this many seconds (and at most 10% of its time limit); if that does not prove optimality or infeasibility, the model is rebuilt with it, within the remaining time, with the incumbent's objective value as U (if smaller) and the incumbent as a MIP start. `solve_statistics["given_weights_safety_deferral"]` records the first phase and whether the model was rebuilt. | yes |

The statistics are in `solve_statistics`: `"given_weights_safety_status"` (`"applied"`, `"certified optimal"`, `"timed out"`, or `"skipped: <reason>"`), `"given_weights_safety_time"`, `"given_weights_safety_ilp_calls"`, `"given_weights_safety_ilp_time"`, `"given_weights_safety_upper_bound"`, `"given_weights_safety_lower_bound"`, `"given_weights_safety_num_safe_paths"`, `"given_weights_safety_safe_paths_total_length"` (in edges of the input graph) and `"given_weights_safety_certified"` (1 if $U$ = the lower bound). The safe paths (lists of edges of the model's internal graph) are in `model.given_weights_safety_paths`.

### 2.8a Fixed path-weight multisets (opt-in)

These options apply to `kFlowDecomp` and `kLeastAbsErrors` on edge-weighted
DAGs with a supplied `solution_weights_superset` of positive finite weights,
without subpath constraints. They preserve its multiplicities and original
path-count cap. They are off in both default and auto modes; an unknown-weight
problem is not converted into a fixed-weight problem.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_given_weight_quotient"` | `False` | One integral class flow per distinct supplied weight replaces the labeled path layers. Supports ignored edges, contraction and LAE edge coverage/additional-edge penalties. The decoder preserves duplicate routes as separate supplied-weight slots. Unsupported inputs retain the original backend/API. | yes |
| `"given_weight_quotient_single_class_lp"` | `False` | With the preceding option, LAE with a single weight class and no paid additional edges uses a discrete convex-cost network LP with integral capacities. Supports fractional observations and supplied weights. Selects an integral optimal point if the LP returns a fractional point on a degenerate optimal face. | yes |

See [Fixed-multiset path quotient](given-weight-quotient.md) for the public API,
proof, guards, cutoff/deadline behavior and the measured reason for retaining
opt-in status. This transfers the SEA24 MFDW class-flow formulation and the
standard discrete convex-cost network construction; it is separate from
given-weights safety above.

### 2.9 Safety beyond fixing: excess-flow cuts, weight-determining cuts, restarts

These optimizations are implemented once in the core ([`AbstractPathModelDAG`](abstract-path-model.md) and
[`AbstractWalkModelDiGraph`](abstract-walk-model.md), modules `flowpaths/utils/safetycuts.py` and
`flowpaths/utils/safetyrestarts.py`, where the proofs are). A model gets them by declaring a few hooks: the edges whose
explained flow is exact (`_exact_flow_edges()`), its path weights (`_path_weight_terms()`), optionally its products
weight × edge variable (`_edge_weight_product_vars()`), and, for the restarts, its objective upper bound and how to
rebuild itself with a smaller one. Today, the cuts are declared by `kFlowDecomp` and `kFlowDecompCycles` (thus
`MinFlowDecomp` and `MinFlowDecompCycles`), and the restarts by the models with objective-bound trusted edges (§2.6).
All are off by default (experimental).

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_safety_excess_cuts"` | `False` | For every maximal path (walk) $P$ with positive excess flow $\mathrm{excess}(P)$ (Khan et al.; computed from the exact edges only, so it holds with ignored edges), adds the valid inequality $\sum_j w_j\,[\text{path } j \supseteq P] \geq \mathrm{excess}(P)$, linearized with the product variables. Layers that cannot contain $P$ (fixed to 0 by safety) are dropped; if all remaining layers contain $P$ (fixed by safety), the cut is linear, e.g. $w_i \geq \mathrm{excess}(P)$. DAGs and graphs with cycles (sound for $s$-$t$ walks). | yes |
| `"safety_excess_cuts_mode"` | `"general"` | `"linear"`: only the cuts without new variables. | yes |
| `"safety_excess_cuts_max_paths"` | `20000` | Maximum number of paths (walks) $P$ enumerated. | yes |
| `"optimize_with_exact_cut_weights"` | `False` | DAGs only. Uses the level cuts of the graph (crossed exactly once by every $s$-$t$ path; the helper `stDAG.get_level_cuts()` is shared with MinGenSet's partition constraints). If a level cut has exactly $k$ edges with positive exact flow, the path weights are determined: they are these flow values; the weights are fixed (and the products become linear) when the fixed layers each match one cut edge, otherwise linear constraints $w_j = \sum_c f(c) x_{c,j}$ are added. Otherwise, it adds the partition constraints $w_j \leq \sum_{c} f(c) x_{c,j}$ of the cuts with the most positive edges. | yes |
| `"exact_cut_weights_max_cuts"` | `5` | Maximum number of level cuts giving partition constraints. | yes |
| `"optimize_with_antichain_weights"` | `False` | DAGs only (module `flowpaths/utils/antichains.py`). Generalizes the level cuts to **maximum antichains** of the positive exact edges: if $k$ equals their width $w$ (the minimum number of paths covering them), every path contains exactly one edge $a$ of a maximum antichain, of weight $f(a)$, so the weights are known (Picard–Queyranne closures of the residual graph of a minimum flow give the leftmost, rightmost and all maximum antichains). The weights are fixed (products become linear) as for the level cuts, using the antichain that best matches the fixed safe lists. In `MinFlowDecomp`, it also raises the lower bound to $w$, and to $w + 1$ when two maximum antichains have different multisets of values (an exact linear-time test on the strongly connected components of the residual graph), without an ILP. | yes |
| `"antichain_weights_pairing"` | `False` | With `optimize_with_antichain_weights` at $k = w$: every edge lying in some maximum antichain is on exactly one path, of weight $f(e)$ ("equal weight implies same path"): $x_{e,j} = 0$ for the layers of another weight, $x_{e,j} = 1$ if one layer has weight $f(e)$ (then reachability fixing), $\sum_{j: w_j = f(e)} x_{e,j} = 1$ otherwise. | yes |
| `"optimize_with_safety_restarts"` | `False` | Solves for at most `safety_restarts_phase_time` seconds; if not optimal, and the incumbent (feasible for the full model) has objective value $U' < U$ trusting new edges, rebuilds the model with $U'$ (more safety), passes the incumbent as a MIP start (DAGs), and repeats; otherwise continues with the current model. The time limit applies to the whole process. It replaces `objective_bound_incumbent_time` when both are set. | yes |
| `"safety_restarts_phase_time"` | `10` | Time limit (seconds) of every phase before a restart. | yes |
| `"safety_restarts_max_rounds"` | `5` | Maximum number of rebuilds. | yes |

### 2.10 Flowtigs: flow-safe walks via the back arc

Implemented once in the core ([`AbstractPathModelDAG`](abstract-path-model.md) and
[`AbstractWalkModelDiGraph`](abstract-walk-model.md), module `flowpaths/utils/flowtigs.py`, where the proof is), for the
models declaring the edges whose explained flow is exact (`_exact_flow_edges()`: `kFlowDecomp`, `kFlowDecompCycles`, thus
`MinFlowDecomp` and `MinFlowDecompCycles`). Following Sena et al. (*Flowtigs*, bioRxiv 2023.11.17.567499), the back arc
$t \to s$ with the total flow turns the flow into a circulation, whose walks of positive excess (*flowtigs*) are safe for
the $s$-$t$ walks of every solution (the sound direction of the flowtigs theorem; it is not complete with cycles). The
back arc is skipped with additional starts or ends, ignored edges, or without flow conservation (then only (a) is
computed, from the exact edges). The flowtigs give:

- (a) the maximal flowtigs avoiding the back arc: safe walks (on DAGs, the flow-safe paths of Khan et al.);
- (b) the flowtigs $A \cdot (t, s) \cdot B$: some walk starts with $B$ and ends with $A$, so both are fixed to the same walk;
- (c) the recurring cycles $C^r C'$: some walk traverses the edges of $C$ at least $r$ times (lower bounds on the
  multiplicity variables of its layer).

They join the pool of safe lists (dominator sequences, subpath / subset constraints extended to safe sequences) before
the antichain selection and the fixing to zero. Then, when every layer is fixed, a flowtig that only one layer can contain
(all others have one of its edges fixed to 0) is fixed to that layer, and so on (*unique-layer propagation*).

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_flowtigs"` | `False` | (a), (b), (c) and the unique-layer propagation, on DAGs and on graphs with cycles. The statistics are `"flowtigs_walks"`, `"flowtigs_pairs"`, `"flowtigs_recurring"`, `"flowtigs_back_arc"` (`"used"` or `"skipped: <reason>"`), `"flowtigs_propagated"`, `"flowtigs_new_bounds"`, `"flowtigs_time"`. | yes |
| `"flowtigs_max_walks"` | `20000` | Maximum number of walks of each enumeration (stopping early is sound). | yes |

### 2.11 Product flow conservation

Implemented once in the core ([`AbstractPathModelDAG`](abstract-path-model.md) and
[`AbstractWalkModelDiGraph`](abstract-walk-model.md), module `flowpaths/utils/productflowconservation.py`, where the
argument is). A *product family* is a set of products $\pi(e, i) = c_i \cdot x(e, i)$ of the edge variables $x(e, i)$
of path (walk) $i$ with a per-layer value $c_i$: the path weights $w_i$ (all models with weights), the path slacks
$\rho_i$ of `kMinPathError` and `kMinPathErrorCycles`, the weights $w_s(i)$ of every scenario of the interval model
`kInexactFlowDecomp`. In every integer solution, $\pi(\cdot, i)$ is a flow of value $c_i$ along layer $i$ (for walks,
since the in-multiplicity equals the out-multiplicity at every node other than $s, t$), but not in the linear
relaxation, where a fractional path split over a bubble can count its value twice. The option adds, for every family
and layer, the rows $\sum_{(u,v)} \pi(u,v,i) = \sum_{(v,w)} \pi(v,w,i)$ at every internal node $v$ of the model graph
and $\sum_{(s,v)} \pi(s,v,i) = c_i$ ($\leq c_i$ if empty paths/walks are allowed), with auxiliary products on the edges
without one. With it, the explained flow $\sum_i w_i x(\cdot, i)$ of the LP relaxation is a flow, so, e.g., the LP bound of
`kLeastAbsErrors` is at least the distance from $f$ to the nearest flow.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_product_flow_conservation"` | `False` | Adds the rows above for every declared product family. `solve_statistics["product_flow_conservation_families"]` lists the families. | yes |
| `"product_flow_conservation_families"` | `None` (all) | The kinds of families to conserve, e.g. `["weights"]` or `["weights", "slacks"]`. | yes |

It is off by default, and on in the auto mode for `kLeastAbsErrors` and `kLeastAbsErrorsCycles` (§2.7). On
development sets (60 s, 1 thread) it solved many more instances of kLAE (DAGs: 22 → 37 with HiGHS, 31 → 43 with
Gurobi; with cycles: 7 → 33 and 23 → 58) and of kLeastSquares (21 → 37, 26 → 38); on kMinPathError(Cycles) and
MinFlowDecompCycles it was neutral or slower.

A new model declares a family by passing `product_family="<kind>"` to `_encode_weight_product()` (the weights are
declared automatically), see [How to add a new model](adding-a-model.md).

### 2.12 Safety propagation after the anchors (research, off by default)

Module `flowpaths/utils/safetypropagation.py`, read by the core of the models on DAGs. The safety optimizations fix
pairwise-incompatible safe lists (the *anchors*) to the paths 0, ..., p-1. The options below go further, after the
anchors are known and before the model is encoded. They are exact: they keep at least one optimal solution (every
solution, up to relabelling the paths, for `kFlowDecomp` and `kMinPathError`; every solution covering the trusted
edges, for `kLeastAbsErrors` and `kLeastSquares`). Notes: `notes/21_safety_propagation.md`.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_coverage_propagation"` | `False` | Anchor-and-propagate. *Items* are edge sets lying on one path of every solution: the safe lists that are not anchors, the trusted edges, the subpath constraints with full coverage (and the mandatory edges of the partial ones, below). An item compatible with no anchored path becomes a new anchor if some path is free, and proves k infeasible otherwise; when all k paths are anchored, an item compatible with exactly one of them is added to it. At the fixpoint, every anchored path gets its required edges fixed to 1, and the edges it cannot use fixed to 0. In `MinFlowDecomp`, the values of k that it proves infeasible are skipped before building their model (`solve_statistics["propagation_skipped_k"]`). With the exact selection (`"incompatible_lex"`) new anchors appear only after the infeasibility of k is proven; so in practice it acts only when k equals the number of anchors. | yes |
| `"optimize_with_private_edge_bounds"` | `False` | With all k paths anchored: an edge that must be covered and that only path j can use is *private* to j. `kFlowDecomp`/`MinFlowDecomp`: the weight of j is fixed to its flow (two private edges with different flows prove k infeasible), path j cannot use edges with smaller flow, and a shared edge whose candidate paths all have fixed weights must have a subset of them summing to its flow (else k is infeasible; a path in every such subset uses it, a path in none does not). `kLeastAbsErrors`, `kMinPathError`, `kLeastSquares`: a lower bound on the objective from the private edges alone (weighted median, minimax midpoint, weighted mean), `solve_statistics["propagation_lower_bound"]` (the LP bound already contains it, since the private edges are fixed). | yes |
| `"private_edge_bounds_warm_start"` | `False` | With the above, in the error models: the weights minimizing the error of the private edges as a (partial) MIP start. | yes |
| `"optimize_with_disaggregated_subpath_constraints"` | `False` | For the subpath constraints that must be covered entirely: x(e, i) ≥ r(i, j) for every edge e of constraint j (instead of one row), and Σ_i r(i, j) = 1. Same integer solutions, tighter LP. | yes |
| `"optimize_with_subpath_witness_pruning"` | `False` | r(i, j) = 0 when path i cannot cover constraint j (its edges not fixed to 0 cover less than the required part); r(i, j) = 1 when only path i can. | yes |
| `"optimize_with_partial_coverage_mandatory_edges"` | `False` | For coverage < 1 (edges or length): an edge of the constraint that every sufficiently covering source-to-sink path uses is mandatory, x(e, i) ≥ r(i, j); the mandatory edges are also an item of the propagation. | yes |
| `"optimize_with_safety_items_as_witnesses"` | `False` | The items not added to any anchored path are imposed like subpath constraints on the paths that can still contain them (a witness per item, as above). | yes |
| `"optimize_with_witness_order_symmetry_breaking"` | `False` | Orders the free paths by the first item they witness (bin-packing symmetry breaking on the witness variables). Not applied with the lexicographic or the weight order, with given weights, or when weights were assigned to free paths (antichain weights). | yes |
| `"propagation_skip_infeasible_k"` | `True` | `MinFlowDecomp`, with the propagation on: run it on the pool of safe lists before building the model of each k. | yes |

In our measurements (`MinFlowDecomp` on 248 hard DAGs, with and without subpath constraints; `kMinPathError`,
`kLeastAbsErrors` and `kLeastSquares` on 149–163 graphs at k = width; HiGHS and Gurobi, 1 thread, 60 s) the
propagation and the private edges were neutral (0.99–1.07×, ±2 solved): the values of k they prove infeasible (30% of
the infeasible k of the loop) are refuted by the solvers in presolve anyway, at k = width the antichain weights already
fix the weights, and in the error models they find nothing new to fix. The witnesses and
`"optimize_with_safety_as_subpath_constraints"` were slower (0.12–0.98×). None of them is in the auto mode.

### 2.13 Cover then weights (research, off by default)

Module `flowpaths/utils/coverweights.py`. One minimum path cover (one minimum flow, `flowpaths/utils/constrainedcovers.py`,
no solver), then the best weights for these fixed paths (a small model with one weight variable per path and no path
variables). The cover contains every *required* edge, and every *constraint* as a contiguous subpath; gapped lists are
split into their contiguous blocks (the minimum cover with gapped constraints is NP-hard). Notes:
`notes/29_cover_then_weights.md`.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_cover_weights"` | `False` | `MinFlowDecomp` (integer weights, no ignored edges, contiguous subpath constraints with full coverage, or none): the cover of the edges with positive flow containing the subpath constraints has t paths, t = the *constrained width*, a lower bound; if integer weights &ge; 1 of its paths explain the flow exactly (a tiny ILP), the decomposition is optimal and the search over k is not run (a *certificate*); otherwise nothing is concluded. Skipped when the greedy decomposition meets the lower bound. `kMinPathError`: the cover of the edges with positive flow containing the subpath constraints and the safe lists fixed to the paths, with the weights and slacks minimizing the sum of the slacks (an LP; a MILP for integer weights), is passed to the solver as a MIP start. `kLeastAbsErrors`, `kLeastSquares`: an objective-bound heuristic after the greedy ones (best value U): the cover of T(U) (or of the positive edges, below) containing the subpath constraints, the external safe paths and the safe sequences of T(U), with the re-fitted weights (kLAE) or the least-squares weights (the exact MIQP with Gurobi, the piecewise-linear model with HiGHS); its objective value is a candidate for U (a smaller U trusts more edges); with fewer than k paths, copies of weight 0 are added; and the MIP start of the best heuristic solution, as below. | yes |
| `"optimize_with_heuristic_mip_start"` | `False` | `kLeastAbsErrors`, `kLeastSquares`: the best solution of the objective-bound heuristics (the solution giving U) is passed to the solver as a MIP start (implied by `"optimize_with_cover_weights"`). | yes |
| `"optimize_with_anchored_heuristic_start"` | `False` | `kLeastAbsErrors` on DAGs with subpath constraints, with `"optimize_with_heuristic_mip_start"`: when the objective-bound heuristics give no solution (they are skipped by the depth gate of the objective-bound trust, or their greedy paths cannot be repaired to cover the constraints, as on the contig graphs of `notes/36`), the MIP start comes from the *anchored-cover heuristic* (`coverweights.anchored_paths_heuristic`): one minimum cover of the subpath constraints and of the safe lists fixed to the layers (a gap without a unique bridge is filled by its widest bridge), every path re-routed between its items along widest paths, and, when k exceeds the width, the *extra paths first*: the constraints whose removal lowers the cover size (critical constraints, e.g. an erroneous contig; found among the constraints inside the anchored lists, at most 5 s) get their own paths, the others are covered by k minus that many paths; the weights are the median of the flow values of the edges private to each path, or the least-absolute-errors re-fit, the better. | yes |
| `"cover_weights_required"` | `"trusted"` | `kLeastAbsErrors`, `kLeastSquares`: the required edges of the cover: `"trusted"` = T(U) and the trusted edges given as input; `"positive"` = every edge with positive flow and an error term (k paths at k = width). | yes |
| `"cover_weights_time_limit"` | `10` | Seconds for each fit (at most the remaining time). | yes |

The statistics are in `solve_statistics["cover_weights_*"]` (status, cover size, objective of the fit, times) and
`solve_statistics["heuristic_mip_start"]`.

In our measurements (`notes/29`; HiGHS and Gurobi, 1 thread, 60 s) the cover itself did not pay. `MinFlowDecomp`: on
510 hard DAGs with and without subpath constraints the fit certified 11, all of them already certified by the greedy
decomposition (end to end 0.99&ndash;1.00&times;). `kMinPathError` (k = width): the fit attains the optimum on about a
fifth of the graphs (median 2&ndash;5&times; the optimum), 0.84&ndash;1.04&times;. `kLeastAbsErrors`/`kLeastSquares`:
T(U) needs only 0.3&ndash;0.65 k paths and the fit is 4&ndash;15&times; the greedy's U (median); it never improved U for
`kLeastAbsErrors`. The MIP start of the existing heuristic solution helps `kLeastAbsErrors` with subpath constraints,
and is in the auto mode there (rule "heuristic MIP start", &sect;2.7).

### 2.14 Partially used subpath constraints

With `subpath_constraints_used` < 1 or `subpath_constraints_used_length` < 1 (see
[subpath constraints](subpath-constraints.md#4-using-only-a-fraction-of-the-constraints)), a solution may leave some
constraints out. The optimizations that use the constraints as facts are then skipped automatically (the constraints as
safe sequences, their edges as trusted edges, the lower bounds and minimum-flow covers with the constraints, the
component split, the constraint-flow check of `MinFlowDecomp`, ...), and the following keys apply. All are exact.

| Key | Default | What it does |
|---|---|---|
| `"optimize_with_forced_used_constraints"` | `True` | A constraint lying on every path through an edge that every (optimal) solution uses with a path of at least the minimum weight is used anyway: it becomes hard and counts towards the requirement; if the forced constraints meet the requirement, the others are dropped. The edges: those to cover (`kPathCover`), those with flow above k times the largest weight below the minimum weight (`kFlowDecomp`), those whose error alone exceeds the objective upper bound (`kLeastAbsErrors`, `kLeastSquares`). |
| `"optimize_with_used_constraints_cover_bound"` | `True` | `MinPathCover`: the critical constraints (those whose removal lowers the minimum path cover, found by minimum flows) are dropped greedily while the requirement allows; the cover with the kept ones is an upper bound, and the ILPs are solved only for the smaller values of k. |
| `"optimize_with_constraint_clique_cuts"` | `False` | For greedy cliques of pairwise-incompatible constraints (no path contains two of them), every path covers at most one: $\sum_{j \in A} r_{i,j} \le 1$. |
| `"subpath_constraints_used_binary"` | `False` | The variables $u_j$ ("constraint j is used") binary instead of continuous in [0, 1] (the same integer solutions). |

When some constraint may be left out, two exact options of other sections get a different default (an explicit value
wins): `"optimize_with_disaggregated_subpath_constraints"` (§2.12, C1: $x_{e,i} \ge r_{i,j}$) and
`"optimize_with_symmetry_breaking_weight_order"` (the free paths ordered by weight) are on. Together they were 1.76×
faster with Gurobi and solved 3 more of 21 graphs with HiGHS on contig graphs (notes/40 §3).

### 2.15 Internal keys


The models also pass the following keys to their parent classes, or to the models they solve internally: `"trusted_edges_for_safety"`, `"external_safe_paths"`, `"external_solution_paths"`, `"allow_empty_paths"`, `"allow_empty_walks"`, `"given_weights"`, `"lowerbound_k"`, `"path_cover_mip_start_paths"`, `"preprocessing_cache"` (the cache of `"optimize_with_cache_across_k"`), `"min_flow_cover"` (the minimum cover computed by the first `kPathCover` model of `MinPathCover`), `"restricted_weights_domain"` (the weight domain of the restricted-weight probe), `"positive_path_weights"` (set by the search over k of `MinFlowDecomp`: every solution of its `kFlowDecomp` models has only paths of positive weight), `"objective_upper_bound_source"` and `"objective_upper_bound_solution"` (the paths and weights of the solution giving `objective_upper_bound`, passed to a model rebuilt by the safety restarts), `"exact_flow_max_k"` (`MinFlowDecomp` stops its search over k above this value; the MFD step of [2.15](#215-error-models-on-exact-flows)). You need them only when implementing your own models on top of [AbstractPathModelDAG](abstract-path-model.md) or [AbstractWalkModelDiGraph](abstract-walk-model.md); see their documentation.

### 2.15 Error models on exact flows

Module `flowpaths/utils/exactflow.py`; `kLeastAbsErrors`, `kLeastSquares`, `kMinPathError` on DAGs (the gate also for
`kLeastAbsErrorsCycles` and `kLeastSquaresCycles`). If the flow values $f$ of the edges that are not ignored are a flow
(conserved at every node, the ignored edges carrying any non-negative flow, the additional edges none), then the
optimum of these models is 0 iff some decomposition of $f$ into at most $k$ paths satisfies all requirements of the
model (the subpath constraints and their coverage, covered by paths of weight at least the minimum weight; no
additional edge; the weight type; `cover_every_edge`), padded with paths of weight 0; otherwise ($k$ below the minimum
number of paths) it is positive, and the product flow conservation cannot raise the LP bound (its bound, the distance
to the nearest flow, is 0). Whether $f$ is a flow is decided in $O(m)$ when there are no ignored edges, otherwise by the
greedy decomposition or one minimum flow (LP for float values).

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_exact_flow_certificate"` | `False` (on in the auto mode) | If $f$ is a flow, tries heuristic decompositions (greedy-width; with integer values catfish, and with contiguous subpath constraints the bridge heuristic of Williams et al. on a completion carrying the constraint multiplicities); one with at most $k$ paths that satisfies the model (checked exactly) is returned as the optimal solution, without building the (M)ILP: `is_solved()`, `get_solution()`, `get_objective_value()`, `is_valid_solution()` work as usual and `solver.get_model_status()` is `"kOptimal"`. Not with `solution_weights_superset` or `path_length_factors`. | yes Not applied with `kMinPathError(coverage_decay=...)`, whose explained flow is not the plain sum of the path weights. |
| `"exact_flow_mfd_time_limit"` | `0` (2 in the auto mode) | If positive, and no heuristic certifies the optimum: a flow decomposition with the model's constraints and at most $k$ paths (see the next key), within this many seconds (at most a quarter of the model's remaining time); a decomposition with at most $k$ paths is a certificate. Its lower bounds (width, weighted cut, antichains, constraint multiplicities) often prove $k <$ MFD at once. The result is shared by the models of a loop over $k$. | yes |
| `"exact_flow_mfd_method"` | `"kfd"` | `"kfd"`: one `kFlowDecomp` with exactly $k$ paths (weight 0 allowed: feasible iff a decomposition into at most $k$ paths exists); `"mfd"`: the `MinFlowDecomp` loop up to $k$ (slower on every set measured, `notes/39`). | yes |
| `"exact_flow_pfc_gate"` | `False` (on in the auto mode for `kLeastAbsErrors`, `kLeastSquares` without subpath constraints; not for the cyclic models, where it did not help, `notes/39`) | If the product flow conservation is on and $f$ is a flow, turns it off. | yes |

`solve_statistics["exact_flow"]` reports whether $f$ is a flow (and how this was decided), the certificate (its
source: `greedy`, `catfish`, `fdsc_greedy`, `fdsc_catfish`, `mfd`, `kfd`), the case (`zero`, `positive`, `undecided`,
`not a flow`), the MFD step and the gate. On noisy flow values nothing is done after the $O(m)$ check.

## 3. Walks in graphs with cycles: traversal bounds

The models for graphs with cycles need an upper bound on the number of times a walk traverses each edge. By default, these bounds come from the flow values. With integer weights, a walk traverses an edge at most as many times as the flow value of the edge (for the error models, as the largest flow value reachable from and to the edge). With float weights (the default), a walk of weight `w` traverses an edge at most (flow value) / `w` times, so these bounds are divided by an assumed smallest walk weight: by default, the minimum between 1 and the smallest positive flow value of an edge that is not ignored. On integer-valued flows this gives the same bounds as integer weights, and on fractional flows the bounds do not depend on the scale of the flow values. If you expect walks of smaller weight to traverse cycles many times, set this value with the optimization option `"walk_multiplicity_min_weight"` (float > 0); smaller values give larger models. Edges in `elements_to_ignore` have no flow value: inside cycles, they get a larger bound (the number of observed traversals, plus the number of ignored edges, plus 2), which keeps every solution.

These default bounds are exact for integer weights on exact flows (`kFlowDecompCycles`, `MinFlowDecompCycles`). In the other cases they are an assumption, not a property of the solutions: a walk of weight below the assumed smallest weight, or a walk of an error model explaining more than the observed flow of an edge, may need more traversals. The result is then optimal among the walks within the bounds, and `solve_statistics["walk_domain_completeness_certified"]` is `False` (`solve_statistics["walk_multiplicity_domain"]` is `"legacy_flow_derived_bounds_unverified"`). To declare the walks to consider explicitly, use:

- `"walk_multiplicity_cap"`: the maximum number of times a walk may traverse an edge, as an integer >= 0 for all edges, or as a dictionary from edges to integers >= 0 containing every edge inside a cycle (strongly connected component; the other edges get 1, and 0 forbids an edge). For node-weighted graphs, the keys are the edges of the node-expanded graph.
- `"walk_positive_weight_floor"`: a number `eta` > 0; every walk then has weight 0 or at least `eta` (a constraint of the model). For `kFlowDecompCycles` this alone gives exact bounds (flow value / `eta`); the error models need `"walk_multiplicity_cap"` as well.

With these options, `walk_domain_completeness_certified` is `True`: the model is solved exactly over the declared walks (up to the solver tolerance).

### Route exchanges for exact integer flow decomposition

`MinFlowDecomp` supports two additional optimizations on DAGs.

- `optimize_with_affine_decomposition` tries to solve a small complete-route system using integer arithmetic. It applies to exact integer edge flows, with no ignored edges. Contiguous subpaths are supported when they all require full coverage by a positive-weight path and a weight of one suffices. The method counts routes before enumerating them. AUTO checks at most 256 original edges, 128 positive-support routes and eight total exchange coordinates, and rejects a local obstruction to a two-coordinate arithmetic block. Each independent block with at most two exchange coordinates can be solved by arithmetic, including when the total dimension across blocks is larger. The explicit option uses the route count and time caps. `affine_max_paths` defaults to 128 and `affine_time_limit` to 2 seconds within the parent's remaining budget. With `affine_use_ilp=True`, a larger unresolved block can use the configured external solver within the same limit. An unresolved block falls back to the usual exact MFD search.
- `optimize_with_junction_refinement` tries to reduce the number of paths in the Catfish decomposition. It reassigns complete segments at one or two shared junctions, preserving integer flow and retaining a witness only after validation. Refinement runs after the ordinary MFDW stage, preserving its original Catfish upper bound and weight domain; it is skipped if an incumbent already meets the lower bound. The improved witness supplies an upper bound to the subsequent search over k. The option enables Catfish if the caller leaves its setting unspecified. Explicitly turning Catfish off disables the refinement. `junction_refinement_time_limit` defaults to 0.4 seconds within the remaining solve budget. Catfish's existing checks for subpath constraints, ignored edges and conserved integer flow apply.

### Exact small-k loss dynamic programs

`optimize_with_smallk_loss_dp=True` solves unconstrained DAG `kLeastAbsErrors` with one or two paths, and exact
`kLeastSquares` with one path, using dynamic programming before constructing a solver model. It supports integer
and real weights, ignored elements, and node or edge observations. The squared-loss program requires zero or unit
error scaling and an exact objective: HiGHS's default piecewise-linear objective keeps its existing solver path.

Annotations, hard edge coverage, given weights, additional edges or boundaries, external paths, extra trusted edges,
and objective bounds or termination thresholds use the existing formulation. An explicit `False` disables dispatch.
`smallk_loss_dp_time_limit` (default 5 seconds) caps the attempt, which also receives at most 10% of the remaining
model budget. Resource limits or expiry trigger the existing formulation with the remaining overall budget; they
do not imply infeasibility. `solve_statistics["smallk_loss_dp"]` records applicability, fallback, or an exact optimum.

The shortcut keeps nonstandard native solver requests on the native path: this includes cutoffs and targets in either
options dictionary, guarded build deadlines, backend parameter dictionaries, a different objective sense, and
nondefault tolerance settings. Their validation and termination semantics are preserved. Internal loss comparisons
use exact integer/rational arithmetic; public real weights are floats, and dispatch falls back if that conversion
would lose more than 1e-6 in objective. Observations above 2^50 also retain native decoding.

In AUTO mode, the rule is restricted to the measured regime: integer path weights, integral observations, zero/unit
loss scaling, and the path counts above (exact kLS with Gurobi). Other supported cases remain available through an
explicit True option. The static default mode is unchanged.


The frozen natural-k validation used 472 noisy DAGs from eight sources, including ineligible larger-k controls.
On the untouched seven-source half B, eligible calls were 5.35x faster with HiGHS and 4.51x with Gurobi; all eligible
calls solved in both arms. Full-panel solved counts were unchanged (381/400 and 388/400), and full-panel runtime
ratios were only 1.0008x and 1.0050x because the expensive controls are outside the rule's scope. These are cold
constructor-plus-solve measurements, including first native environment creation. Explicitly requested real-weight
or fractional-cost cases are supported but were not promoted automatically from those measurements.


The separate constrained two-path AUTO rule applies to integer `kLeastAbsErrors(k=2)`, full contiguous
mandatory reads and the default integer witness floor, integral observed values, unit coefficients and no original
ignored edges. Its measured scope has at most 128 vertices, 128 edges, 16 requirements and 32 distinct positive
observations; the dispatcher still checks all other unsupported options and the shared deadline. The rule enables
DP only when the observed positive values cannot be contained in `{x, y, x+y}` for two nonnegative weights.
When zero loss remains possible, AUTO retains its existing validated zero-error certificate and native pipeline.
Conserved observations alone do not prove a zero-error fit into two paths. The one-path and unconstrained AUTO
rules are unchanged; explicit True/False still overrides AUTO. On 80 previously unused original RNA/read records,
both backends preserved all outcomes and the complete pipeline was 1.83x/1.70x faster (HiGHS/Gurobi), including
native controls. Richer read controls and resource fallbacks are reported in `notes/nov22_two_constrained_auto.md`.

With explicit `optimize_with_smallk_loss_dp=True`, one-path models also support mandatory full contiguous subpath
constraints by edge count (`subpath_constraints_coverage=1`, `subpath_constraints_used=1`, no length quotas).
The route must contain every required edge and its weight must meet the ordinary `subpath_constraints_min_weight`
floor, including the default real-weight floor. Pruning preserves original terminals and the zero-load cost of every
removed edge. A structural infeasibility certificate returns `False` from `solve()` and status `kInfeasible`, with
no incumbent. Partial/length-qualified constraints and differently qualified witnesses keep the native formulation.
AUTO also enables a separate constrained rule for integer weights, integral observations, zero/unit coefficients and
the default integer witness floor, with full mandatory contiguous counted-edge constraints. It leaves the established
unconstrained C2 decision unchanged. In the prospective normal-API validation, 100 new original RNA graph/constraint
records gave identical outcomes in both arms (48 positive optima, 52 infeasible), with feasible-fit aggregate speedups
of 10.36x for HiGHS L1, 7.51x for Gurobi L1 and 26.50x for exact Gurobi L2. All 64 unconstrained and 60 unsupported
or opt-out controls preserved outcomes and passed the frozen no-harm gates. Timings include cold construction,
solution and independent validation. The record is `notes/nov22_constrained_loss_auto.md`.

For two integer-weight paths with the same full contiguous requirement semantics, the explicit option also
supports absolute loss. A conflict between two requirements means they cannot share one route. An odd cycle
in the conflict graph proves infeasibility. Otherwise the algorithm assigns compatible groups of requirements
to each path and minimizes loss in the product of the two resulting DAGs. The common witness floor applies to
each path assigned a requirement. The shortcut tries at most 64 assignments within the ordinary preprocessing
budget. A larger search falls back to the native model. Benchmark details are in `notes/nov22_two_constrained.md`.

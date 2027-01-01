# Solver options and optimizations

All models can receive options for the Mixed Integer Linear Programming solvers that they use to solve the problems (dictionary `solver_options`), and options that switch on or off their optimizations (dictionary `optimization_options`).

## 1. MILP solver options

Set this options by passing a dictionary `solver_options`, with the following possible keys, and values:

- `"threads"` (int): Number of threads to use. Defaults to 4.
- `"time_limit"` (int): Time limit for solving in seconds. Defaults to Infinity.
- `"presolve"` (str): Presolve option. Defaults to `"choose"`.
- `"highs_run_rens"` (bool): Whether HiGHS runs its RENS primal heuristic. Defaults to `False`, because with HiGHS 1.15.1 this heuristic can run forever on some models, ignoring `"time_limit"`.
- `"log_to_console"` (str): Log to console option. Defaults to `"false"`.
- `"external_solver"` (str): External solver to use: `"highs"`, `"gurobi"` (requires `gurobipy` and a license) `"cpsat"`, or `"auto"` (see [below](#11-the-cp-sat-solver-and-the-automatic-choice-of-the-solver)). Defaults to `"auto"`: CP-SAT or HiGHS, depending on the model and the data.
- `"tolerance"` (float): Unified solver tolerance used for MIP gap, integrality tolerance, and feasibility tolerance. Defaults to `1e-6`, and it must be at least `1e-9`. It has no meaning for CP-SAT, which is exact.
- `"gurobi_params"` (dict): Extra Gurobi parameters passed to `gurobipy.Env.setParam(...)` when `"external_solver"` is `"gurobi"`.
- `"highs_presolve_aggregator"` (bool): With HiGHS, whether its presolve uses the rule *aggregator* (HiGHS option `presolve_rule_off`, bit 12). Defaults to `False`: with this rule, HiGHS 1.15.1 and 1.16.1 sometimes report that a model has no solution although it has one, and then for example `MinFlowDecomp` returned one path too many. On one such model this happened with 14 of 40 random seeds, and with none of 40 without the rule. No effect with Gurobi.
- `"cpsat_real_step"` (float): With CP-SAT and real weights, the step of the weights (see [below](#11-the-cp-sat-solver-and-the-automatic-choice-of-the-solver)). Defaults to `0.01`.
- `"cpsat_params"` (dict): Extra CP-SAT parameters ([fields of `SatParameters`](https://github.com/google/or-tools/blob/stable/ortools/sat/sat_parameters.proto)) when `"external_solver"` is `"cpsat"`, for example `{"random_seed": 1}`.

!!! warning "Very large flow values"
    HiGHS and Gurobi compute with floating-point numbers and tolerances (`"tolerance"`, `1e-6` by default), so with flow values of about 10<sup>9</sup> or more they can return wrong answers without a warning. In our tests with such values, `MinFlowDecomp` with Gurobi returned 21 paths instead of 18 on one graph. Divide such values by a common factor, or round them to fewer digits, before you solve the model.

!!! warning "Time limit"
    Large or complex graphs may take a long time to solve. If you set a `"time_limit"` and it is reached, then `your_model.is_solved()` will be `False`. For the models with a fixed number of paths, you can also check the model status with `your_model.solver.get_model_status()`. If it equals `"kTimeLimit"`, then you should pass a larger `"time_limit"`.

!!! warning "Tolerance"
    We do not recommend a `"tolerance"` smaller than the default `1e-6`. With smaller tolerances, we observed HiGHS reporting as optimal some solutions that were not optimal.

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

### 1.1. The CP-SAT solver, and the automatic choice of the solver

[CP-SAT](https://developers.google.com/optimization/cp/cp_solver) is the open-source solver of Google's OR-Tools, based on clause learning and linear programming. It is installed together with flowpaths, except where OR-Tools has no package (Python 3.15 at the time of writing, 32-bit systems, Windows on ARM). There, flowpaths works with the other solvers.

**The automatic choice** (`"external_solver": "auto"`, the default). flowpaths uses CP-SAT where it was at least as good as HiGHS in our experiments, and HiGHS otherwise:

| Model | Integer weights | Real weights |
|---|---|---|
| `kFlowDecomp`, `MinFlowDecomp`, `MinFlowDecompSafePaths`, `kFlowDecompCycles`, `MinFlowDecompCycles` | CP-SAT | HiGHS |
| `kLeastAbsErrors`, `kLeastAbsErrorsCycles` | CP-SAT, if the flow values are integers | HiGHS |
| `kMinPathError` | CP-SAT | CP-SAT, in steps of 0.01 (see below) |
| `kMinPathErrorCycles` | CP-SAT | HiGHS |
| `kLeastSquares`, `kLeastSquaresCycles` | CP-SAT (exact), if the flow values are integers; HiGHS (approximation) with `exact=False` or `least_squares_breakpoints` | HiGHS (approximation) |
| `kInexactFlowDecomp`, `MinInexactFlowDecomp` | CP-SAT | HiGHS |
| `kMinDiscordantNodes`, `MinPathsMinDiscordantNodes`, and their versions with cycles | CP-SAT | HiGHS |
| `MinErrorFlow` | CP-SAT with `few_flow_values_epsilon` and integer flow values, otherwise HiGHS | HiGHS |
| `MinGenSet` | CP-SAT | HiGHS |
| `MinPathCoverCycles` (no weights) | CP-SAT | |
| `kPathCover`, `MinPathCover`, `kPathCoverCycles`, `MinSetCover`, `SparseFlowDecomp`, and your own models | HiGHS | HiGHS |

HiGHS is also used if OR-Tools is not installed, if an option of HiGHS is given (such as `"presolve"`), or if CP-SAT cannot represent the numbers. A solver that you give is never changed. `solve_statistics["external_solver"]` and `solve_statistics["external_solver_reason"]` tell which solver was used, and why. To get the solver of the earlier versions, pass `{"external_solver": "highs"}`.

With 4 threads (the default) and 60 s, on 644 hard graphs with integer weights, CP-SAT solved 586 and HiGHS 516 (two graphs were solved by HiGHS only), and CP-SAT was 2.8&times; faster on average. On graphs that we had not used before, most of them easy, CP-SAT was 1.06&ndash;1.55&times; faster on average with 1 thread (in `kLeastAbsErrors` within the noise), and 1.1&ndash;3.6&times; with 4 threads in the models of the last rows with CP-SAT: for example, `MinPathsMinDiscordantNodesCycles` solved 181 of 206 graphs instead of 148.

``` python
model = fp.MinFlowDecomp(graph, flow_attr="flow", solver_options={"external_solver": "cpsat"})
```

**What CP-SAT can solve.** CP-SAT is **exact**, without tolerances, and it has **only integer variables**. If you choose it, and the model has no integer formulation, this is a `ValueError` when the model is created.

- Integer weights (`weight_type=int`, or `"auto"` with integer input values) in all models. `kLeastAbsErrors`, `kLeastSquares`, their versions with cycles, and `MinErrorFlow` also need integer flow values, since otherwise the errors are fractional. `path_length_factors` of `kMinPathError` must be integers.
- **Real weights** only in `kMinPathError` and `kLeastAbsErrors`: the weights, slacks and errors are multiples of `"cpsat_real_step"` (default `0.01`; it must be 1/D for an integer D). Then the best real values for the paths found are computed with a linear program. So the paths are optimal for weights in these steps, and the objective value can be slightly larger than the optimum. In `kMinPathError` it is larger by at most 2 &middot; k &middot; step, which is in `solve_statistics["objective_error_limit"]`. In our experiments with integer flow values, 650 of 651 optima were equal to those of HiGHS, and the other one was 0.125 larger. A smaller step is more accurate. With `{"external_solver": "highs"}` there are no steps.
- **Least squares** with integer weights: the squares are computed exactly, as with Gurobi (HiGHS minimizes an approximation). CP-SAT is slow in graphs with cycles and large flow values.
- All options of the models are supported (subpath and subset constraints with their coverage, ignored elements, additional starts and ends, given weights, ...). Fractional *coefficients* are allowed, and are scaled to integers exactly: coverage fractions, lengths, `error_scaling`, `additional_edges_lambda`. A decimal number is read as it is written, so `0.1` is exactly 1/10.
- The numbers of a constraint, or of the objective, must fit in 62 bits (a sum of the coefficients times the bounds of the variables, after the scaling); otherwise a `ValueError` is raised.

**Details.**

- `"threads"` is the number of workers of CP-SAT. With 1 worker the search is deterministic; with several, CP-SAT runs a portfolio of different strategies in parallel, and gains much more from them than HiGHS.
- Some heuristics of flowpaths solve a small *linear program* to find an upper bound on the optimum. HiGHS solves these, and `solve_statistics["helper_solvers"]` names them. The answers of the models do not depend on them.
- With CP-SAT, the order rules on the path weights (Section 2.1b) are on by default for the models on DAGs, as with HiGHS and Gurobi, but not for graphs with cycles.
- Some defaults of the optimizations (Section 2) are different with CP-SAT. An option that you give always wins.
    - The mode `"auto"` is a small set of optimizations (see [Section 2.0](#20-the-modes-auto-and-extended)).
    - `kMinPathError` always adds the product flow conservation rows (`"optimize_with_product_flow_conservation"`).
    - The given-weights safety of `kLeastAbsErrors` uses CP-SAT's parameter `linearization_level=2`.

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
    - in `kLeastAbsErrors` and `kLeastAbsErrorsCycles`, only the edges passed with their parameter `trusted_edges_for_safety` (none by default; `kLeastAbsErrorsCycles` can also use `trusted_edges_for_safety_percentile`);
    - in `kLeastSquares` and `kLeastSquaresCycles`, the edges passed with their parameter `trusted_edges_for_safety`, and, with their parameter `objective_upper_bound` $U$, every non-ignored edge $e$ with $c_e f(e)^2 > U$ (see [k-Least Squares](k-least-squares.md); `kLeastSquaresCycles` can also use `trusted_edges_for_safety_percentile`).

    These four models also find trusted edges themselves (Sections 2.5d and 2.5j).

    In `kLeastAbsErrors`, `kLeastAbsErrorsCycles`, `kLeastSquares`, `kLeastSquaresCycles` and `kMinPathErrorCycles`, the edges of the subpath (or subset) constraints that must be covered entirely are also trusted.

    If a model has no trusted edges, the safety optimizations have no effect.

### 2.0 The modes `"auto"` and `"extended"`

``` python
optimization_options = {"mode": "extended"}
```

- **`"auto"`** (default). With CP-SAT and Gurobi, the same small set of optimizations. With CP-SAT, it gives almost all of the speed-up. With HiGHS, the same as `"extended"`, because HiGHS solves clearly fewer hard minimum flow decompositions without the additional ones.
- **`"extended"`** (experimental): all optimizations that can help. Which ones it contains can change between versions. Each one is still applied only where its own default says so, and those that made a solver slower stay off for it.

Both modes are exact and give the same optimal objective value. An option that you give yourself always wins over the mode, for example `{"optimize_with_split_weights": True}`. `solve_statistics["optimization_mode"]` tells which set was used, in `MinFlowDecomp`, `kLeastAbsErrors`, `kLeastSquares` and the last two on graphs with cycles. The models that are not in this table have the same optimizations in both modes, except that `kMinPathError` with Gurobi uses the product flow conservation rows always in the mode `"auto"`, and only if k is larger than the width in the mode `"extended"`.

| Model | Only in the mode `"extended"` (with CP-SAT and Gurobi) |
|---|---|
| `MinFlowDecomp` | the equal-flow splits: `"optimize_with_equal_flow_splits"`; the heuristics for an upper bound: `"optimize_with_mfdw"`, `"optimize_with_catfish"`, `"optimize_with_junction_refinement"`, `"optimize_with_junction_mfdw_rescue"`, `"optimize_with_fdsc_heuristic"`, `"optimize_with_restricted_weights_probe"`; the split weights: `"use_split_weights_lowerbound"`, `"optimize_with_split_weights"`, `"use_mandatory_free_lowerbound"`, `"optimize_with_anchored_split"`, `"use_split_cut_scan_lowerbound"`, `"optimize_with_split_weight_classes"`; the route exchanges: `"optimize_with_affine_decomposition"`; the additional lower bounds: `"use_flow_width_lowerbound"`, `"use_weighted_cut_lowerbound"`, `"use_safe_lists_lowerbound"` |
| `kLeastAbsErrors` | the local search `"optimize_with_loss_local_search"`, `"optimize_with_conditional_anchors"`, `"optimize_with_smallk_loss_dp"`, `"optimize_with_heuristic_mip_start"` |
| `kLeastSquares` | the local search `"optimize_with_loss_local_search"`, `"optimize_with_conditional_anchors"` (CP-SAT), `"optimize_with_smallk_loss_dp"`, `"optimize_with_given_weights_safety"` (but the local search turns it off) |
| `kMinPathError` | the local search `"optimize_with_slack_local_search"` (CP-SAT) |
| `kMinPathErrorCycles` | the local search `"optimize_with_slack_local_search"` (CP-SAT with integer weights) |
| `kLeastAbsErrorsCycles` | the local search `"optimize_with_loss_local_search"` (CP-SAT) |
| `kLeastSquaresCycles` | the local search `"optimize_with_loss_local_search"`, `"optimize_with_conditional_anchors"` |
| `kFlowDecompCycles`, `MinFlowDecompCycles` | `"optimize_with_weight_order_rules"` |
| `kMinDiscordantNodes`, `MinPathsMinDiscordantNodes` | the MIP start from a path cover (Gurobi) |

With CP-SAT and 4 threads, `MinFlowDecomp` solved about as many graphs in both modes: 143 (`"auto"`) and 144 (`"extended"`) of 158 hard graphs within 60 s, where `"extended"` was 1.2&times; faster.

!!! tip "Gurobi: use the mode `"extended"` for `MinFlowDecomp`"
    Gurobi needs the additional optimizations more than CP-SAT: with 1 thread and 60 s, it solved 83 of 108 hard graphs in the mode `"extended"`, and 59 in the mode `"auto"` (CP-SAT: 89 and 87). For the other models, the two modes were about equally fast in our tests.

### 2.1 Models on directed acyclic graphs

These options are read by [AbstractPathModelDAG](abstract-path-model.md), so they apply to all models on DAGs: `kFlowDecomp`, `MinFlowDecomp`, `kLeastAbsErrors`, `kLeastSquares`, `kMinPathError`, `kMinDiscordantNodes`, `MinPathsMinDiscordantNodes`, `kPathCover` and `MinPathCover`.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_safe_sequences"` | `True` | Computes the maximal safe sequences of the trusted edges via dominators (Sena et al., ESA 2025). A set of them that must appear in different solution paths (a maximum-weight antichain; Grigorjew et al., SEA 2024) is fixed to distinct paths of the (M)ILP. | yes |
| `"optimize_with_safe_paths"` | `False` | Like the above, but with safe *paths* (contiguous): every trusted edge is extended backwards while the current node has in-degree 1, and forwards while it has out-degree 1. Can be combined with safe sequences. | yes |
| `"optimize_with_subpath_constraints_as_safe_sequences"` | `True` | Extends every subpath constraint to a safe sequence, and uses these like the safe sequences above. Applied only when the constraints must be covered entirely (coverage 1). | yes |
| `"optimize_with_safe_zero_edges"` | `True` | For every path to which a safe path or sequence was fixed, fixes to 0 the edges that no source-to-sink path through that safe path or sequence can use (reachability). Has effect only if some safety optimization above fixed some paths. | yes |
| `"optimize_with_safety_from_largest_antichain"` | `False` | When choosing which safe paths or sequences to fix, first maximizes their number, and only then their total length. The same as `"safe_lists_selection": "largest_antichain"` (used when `safe_lists_selection` is not given). | yes |
| `"safe_lists_selection"` | `"incompatible_lex"` in `kFlowDecomp` (and thus `MinFlowDecomp`), `kLeastAbsErrors`, `kMinPathError`, `kMinDiscordantNodes` (and thus `MinPathsMinDiscordantNodes`); `"antichain"` in the other models | How the safe paths or sequences fixed to distinct paths are chosen. Two safe lists are *incompatible* if no source-to-sink path contains both; pairwise-incompatible safe lists lie in different paths of every solution, so each of them can be fixed to its own path. `"antichain"`: the longest safe list through each edge of a maximum-weight edge antichain, every edge weighing the length of the longest safe list through it (Grigorjew et al., SEA 2024). `"largest_antichain"`: the same, maximizing first the number of antichain edges. `"incompatible_count"`, `"incompatible_weight"`, `"incompatible_lex"`: a set of pairwise-incompatible safe lists that is optimal for, respectively, the number of lists, the number of variables fixed (to 1, and to 0 by `optimize_with_safe_zero_edges`), and the number of lists and then the number of fixed variables. If all lists are contiguous paths, compatibility is a partial order (SEA 2024, Appendix B) and the selection is one minimum flow; otherwise (safe sequences, subpath constraints) it is a maximum-weight clique of the incompatibility graph, by a branch and bound with a coloring bound and, if that does not finish in 30% of the time limit, a HiGHS MIP. The exact search starts from the antichain selection, so it never fixes fewer lists (or, for `"incompatible_weight"`, fewer variables), also when stopped by the time limit. See `flowpaths/utils/safeselection.py`. The decision is in `solve_statistics["safe_lists_selection"]` (`"given: ..."` / `"default of <model>: ..."`), the search in `safe_lists_selection_status`, `_count`, `_initial_count` (the antichain), `_algorithm`, `_time`. Default reason: in a research version of the library (1 thread, 60 s, compared with the antichain selection), `"incompatible_lex"` raised the solved instances of `MinFlowDecomp` on 208 hard DAGs from 103 to 116 (HiGHS, 1.46&times; geometric-mean speed-up) and 121 to 132 (Gurobi, 1.35&times;), with subpath constraints (40 instances) 26 &rarr; 29 and 28 &rarr; 30; `kMinPathError` (k = width, 149 graphs) 76 &rarr; 91 and 131 &rarr; 133; `kLeastAbsErrors` (163 graphs) 70 &rarr; 74 and 95 &rarr; 103; `MinPathsMinDiscordantNodes` (104 instances, HiGHS) 97 &rarr; 99; the selection itself took a median 0.01 s, at most 1.6 s. Not enabled for `kLeastSquares` (mixed: HiGHS 56 &rarr; 57 solved but 4 instances lost) nor for the path covers (not evaluated). | yes |
| `"safe_lists_selection_time_limit"` | `5.0` | Time limit (seconds) of the exact selections; on a time-out, the best set found is used. It is spent when the model is built (before the solver runs). | yes |
| `"optimize_with_safety_as_subpath_constraints"` | `False` | Instead of fixing the safe paths or sequences to specific paths of the (M)ILP, adds them as subpath constraints. Note: in the models on DAGs, they are currently added after the subpath constraints have been encoded, so this option only disables the fixing. | yes |
| `"optimize_with_symmetry_breaking_lexicographic_paths"` | `False` | Breaks the symmetry between the paths that were not fixed by the safety optimizations, by requiring their edge vectors to be in lexicographic order (2&middot;m binary variables and 6&middot;m constraints per pair of consecutive paths, where m is the number of edges). Valid only when the paths are interchangeable: set it to `False` when using given path weights (`solution_weights_superset`). Off by default, because in our experiments it did not speed up the solvers, and often slowed them down. | yes, if the paths are interchangeable |
| `"optimize_with_lp_tightening_constraints"` | `False` | Adds, for every path of the (M)ILP, the constraints that it enters and exits every node at most once, and that it leaves the source as many times as it enters the sink. They hold for every integer solution. Off by default, because in a DAG they are implied by the linear relaxation of the model, so they cannot improve its bound. | yes |
| `"optimize_with_tight_weight_bounds"` | `True` | In the models with path weights, bounds the path weights, and the products of an edge variable and a path weight (the big-M constants of their linearization), by the maximum flow value F of an edge that is not ignored (rounded up for int weights, and at least the minimum weight of a path covering a subpath constraint), instead of k&middot;F (`kLeastAbsErrors`, `kMinPathError`) or (1 + `discordance_tolerance`)&middot;F (`kMinDiscordantNodes`, which adds (\|E\| + 1)&middot;10<sup>-6</sup> for float weights, see below). `kLeastSquares` does not read this option: it always bounds the path weights by F (at least the constraint minimum weight and the largest given weight), so that its piecewise-linear breakpoints do not depend on the option. A path of weight larger than F over-explains every edge it uses, and lowering its weight to F keeps them over-explained: in `kLeastAbsErrors` this strictly decreases their errors, so every optimal solution satisfies the bound; in `kMinPathError` it keeps the slacks feasible, and in `kMinDiscordantNodes` it does not make any node discordant, so some optimal solution satisfies the bound. The paths do not change, so this is compatible with the safety optimizations and the symmetry breaking. The slack and error variables keep their bounds (for `kLeastAbsErrors`, the error of an edge e is bounded by max(f(e), k&middot;F - f(e))). In `kFlowDecomp` (whose path weights are already at most F), it bounds the product of path i and edge e by f(e)&middot;x(e, i), since the weights of the paths through e sum up to f(e); this is stronger in the linear relaxation than F&middot;x(e, i). No effect with given path weights (`solution_weights_superset`). In `kMinDiscordantNodes` with float weights, the encoding forbids explained flows in (u, u + 10<sup>-6</sup>), where u is the upper end of the interval of a node, so the bound is F + (\|E\| + 1)&middot;10<sup>-6</sup> (among these values there is one that puts no node in such a gap). | yes |
| `"optimize_with_constraint_gap_filling"` | `True` | Fills the *gaps* of the subpath constraints: if two consecutive edges (a, x), (y, b) of a constraint do not share a node (x &ne; y) and the DAG has exactly one x-y path, every path containing the constraint uses it, so its edges are added to the constraint (`flowpaths/utils/constraintgaps.py`; the search for the bridge visits only the nodes between x and y in a topological order, at most 10,000 per gap). Gapped constraints arise e.g. from the node-path constraints of node-weighted graphs (`flow_attr_origin="node"`, a gap at every connecting edge); filled, they are contiguous, which avoids one scan of the graph per gap in the safe zero-edge fixing. Applied only when the constraints must be covered entirely (coverage 1, or coverage by length 1 with every constraint edge of positive length), some constraint has a gap, and no external solution is given. The decision and the statistics (gaps, gaps filled, contiguous constraints, time) are in `solve_statistics["constraint_gap_filling"]`. In a research version of the library (where it also shortens other per-gap computations), on the contig variation graphs of a Huizenga-thesis dataset (86 DAGs, 60 s), the filling raised the solved `kLeastAbsErrors` instances from 35 to 37 (Gurobi) and 34 to 36 (HiGHS), 1.8&times; / 1.7&times; faster; elsewhere 0.94&ndash;1.10&times;. | yes |

The following option is read by `kMinPathError`.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_path_count_bounds"` | `None` (on with HiGHS) | In every solution, every edge with positive flow that is not ignored is on some path. So the number of the k paths through every edge is a flow of value k that is at least 1 on these edges. The minimum and the maximum of this number over all such flows are added as rows of the (M)ILP (`flowpaths/utils/pathcounts.py`). With k = width, HiGHS was 1.31&times; faster on 200 hard instances (130 &rarr; 141 solved within 60 s) and 1.11&times; on 509 held-out ones, most of them easy (497 &rarr; 502). With Gurobi it was 1.12&times; and 1.00&times; faster, so it is off there. | yes |

The following options are read by `kFlowDecomp` (and thus also apply to `MinFlowDecomp`, which solves `kFlowDecomp` models).

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_greedy"` | `True` | Decomposes the flow greedily into heaviest paths (maximum bottleneck); if this uses at most k paths, it is returned without solving the (M)ILP. Applied only when there are no ignored edges and the flow is conserved. | yes (in `MinFlowDecomp`, the greedy solution is accepted only for the smallest feasible number of paths) |
| `"optimize_with_flow_safe_paths"` | `True` | Computes the paths that appear in some path of every flow decomposition, with the excess-flow criterion (Khan et al., RECOMB 2022), and uses them like the safe paths above. Applied only when the flow is conserved. Set it to `False` when using given path weights (`solution_weights_superset`). | yes |
| `"optimize_with_weight_order_rules"` | `None` (on with integer weights) | *Order rules on the path weights* (`flowpaths/utils/weightorder.py`, with the proofs). After p pairwise-incompatible safe lists are fixed to the first p paths of the (M)ILP, the other k &minus; p *free* paths can still be permuted, and a free path that also contains a fixed list can be swapped with the path that has it. These symmetries are removed by the weights; see Section 2.1b. `True`: also with float weights (without the rounding, and without the rule `"positive_weights"`); `False`: never. Always off with given path weights, with empty paths allowed, and if two fixed lists fit on one path. The decision, and the number of constraints of every rule, are in `solve_statistics["weight_order_rules"]`. | yes, see Section 2.1b |
| `"weight_order_rules"` | `None` (all) | The list of the order rules to apply: `"anchor_heaviest"`, `"free_sorted"`, `"anchor_lowerbound"`, `"positive_weights"`. | yes |

### 2.1b Order rules on the path weights (flow decomposition models, integer weights)

`"optimize_with_weight_order_rules"` adds a few constraints on the path weights w<sub>1</sub>, ..., w<sub>k</sub>, once the safe lists L<sub>1</sub>, ..., L<sub>p</sub> are fixed to the paths 1, ..., p of the (M)ILP. It is read by `kFlowDecomp`, `kInexactFlowDecomp` and `kFlowDecompCycles` (where the paths are walks), and by `MinFlowDecomp`, `MinInexactFlowDecomp` and `MinFlowDecompCycles`, which solve these models.

| Rule | Constraint | Not applied |
|---|---|---|
| `"anchor_heaviest"` | path i &le; p is the heaviest path containing L<sub>i</sub>: if a free path l contains L<sub>i</sub>, then w<sub>l</sub> &le; w<sub>i</sub> | for the lists that no non-ignored edge implies; with cycles, this must be an edge outside the strongly connected components |
| `"free_sorted"` | w<sub>p+1</sub> &ge; w<sub>p+2</sub> &ge; ... &ge; w<sub>k</sub> | with `"optimize_with_symmetry_breaking_lexicographic_paths"`, which orders the same paths |
| `"anchor_lowerbound"` | w<sub>i</sub> &ge; &lceil;E<sub>i</sub> / (1 + k &minus; p)&rceil; for i &le; p, where E<sub>i</sub> is a lower bound on the total weight of the paths containing L<sub>i</sub>: the flow (the lower bound of the interval) of an edge whose paths all contain L<sub>i</sub>, or the excess flow of L<sub>i</sub> | with fractional flow values and integer weights |
| `"positive_weights"` | w<sub>i</sub> &ge; 1 for all paths | outside the searches for the minimum k (a model with a given k can use paths of weight 0), with a given `"lowerbound_k"`, with a minimum weight of the subpath (subset) constraints below 1, and if no edge has a positive flow value to explain |

**Why they are exact.** The paths of a decomposition can be renumbered. The lists are safe and pairwise incompatible, so the sets of the paths containing L<sub>1</sub>, ..., L<sub>p</sub> are non-empty and disjoint: number as i a heaviest path containing L<sub>i</sub>, and sort the others. The third rule holds because at most 1 + k &minus; p paths contain L<sub>i</sub>. The fourth one holds because the search reaches k only when no decomposition with k &minus; 1 paths exists, and deleting a path of weight 0 would give one. So the first three rules keep **every** decomposition, up to the order of its paths, and the fourth one keeps every decomposition when k is minimum. The proofs, also for walks, are in `flowpaths/utils/weightorder.py`.

!!! warning "Models with additional constraints"

    The rules fix which path of the (M)ILP is which. If you add your own constraints to one of these models, they must be the same for all paths (e.g. "no path contains the edge e"). If they treat the paths differently (e.g. "path 1 does not contain the edge e"), set `"optimize_with_weight_order_rules": False`.

**Default.** `None` applies the rules with integer weights, for the solvers for which they paid off in our experiments (1 thread, 60 s, two seeds): with HiGHS, Gurobi and CP-SAT for the models on DAGs, and only with Gurobi for `kFlowDecompCycles` and `MinFlowDecompCycles`.

| Instances | Solver | Solved (seed 0, seed 1), without &rarr; with the rules | Speed-up |
|---|---|---|---|
| 108 hard graphs, `MinFlowDecomp` | HiGHS | 74, 73 &rarr; 79, 79 | 1.10&times; |
| | Gurobi | 75, 72 &rarr; 82, 77 | 1.12&times; |
| | CP-SAT | 84, 84 &rarr; 90, 90 | 1.12&times; |
| 50 hard graphs with subpath constraints | HiGHS | 39, 41 &rarr; 43, 40 | 1.54&times; |
| | Gurobi | 37, 37 &rarr; 43, 44 | 2.35&times; |
| | CP-SAT | 44, 44 &rarr; 45, 45 | 1.23&times; |
| 162 inexact flows, `MinInexactFlowDecomp` (two repetitions) | HiGHS | 154, 154 &rarr; 156, 156 | 1.20&times; |
| | Gurobi | 156, 155 &rarr; 157, 159 | 1.33&times; |
| | CP-SAT | 156, 158 &rarr; 160, 160 | 1.11&times; |
| held out: 1,331 graphs, 525 of them with subpath constraints | HiGHS | 1296, 1296 &rarr; 1301, 1300 | 1.03&times; |
| | Gurobi | 1296, 1296 &rarr; 1304, 1303 | 1.10&times; |
| held out: 276 graphs with cycles, `MinFlowDecompCycles` | HiGHS | 265, 265 &rarr; 265, 265 | 1.01&times; |
| | Gurobi | 264, 264 &rarr; 266, 266 | 1.04&times; |

(Speed-up: ratio of the shifted geometric means of the times, shift 1 s, an unsolved instance counts as 60 s. Most held-out instances take well below 1 s.)

### 2.2 Minimum Flow Decomposition on DAGs

`MinFlowDecomp` solves `kFlowDecomp` models for k = L, L+1, ..., where L is a lower bound on the number of paths, and stops at the first k with a solution; so all options of Section 2.1 apply. By default, L is the maximum of the edge width of the graph (the minimum number of paths covering all edges that are not ignored) and &lceil;log<sub>2</sub>D&rceil;, where D is the number of distinct flow values (k paths can generate at most 2<sup>k</sup> distinct sums; Vatinlen et al., EJOR 2008, Proposition 16). The following options add lower bounds, or upper bounds (decompositions found before the search). They are all exact: the lower bounds are valid bounds on the optimum, and a decomposition found before the search is used only when k reaches its number of paths, that is, when no decomposition with fewer paths exists.

| Key | Default | What it does |
|---|---|---|
| `"optimize_with_component_split"` | `True` | If the graph (after node expansion, for node-weighted graphs) has several weakly connected components, solves one `MinFlowDecomp` per component that has an edge to explain (not ignored, non-zero flow value), within the remaining time limit, and returns the union of their decompositions: every path lies in one component, so this is a minimum flow decomposition, and the models are smaller. The lower bounds and options of this section apply per component. Not applied with subpath constraints, to node-weighted graphs with additional start or end nodes, with the keys `external_solution_paths`, `external_safe_paths`, `trusted_edges_for_safety` or `lowerbound_k`, or if a component without ignored edges does not satisfy flow conservation. `solve_statistics["component_split_num_components"]` is the number of components solved. |
| `"use_flow_width_lowerbound"` | `True` (only in the mode `"extended"`) | Increases L to the *flow-width* (integer weights only; Grigorjew et al., [arXiv 2409.20278](https://arxiv.org/abs/2409.20278), Lemma 14): the minimum number of source-to-sink paths covering every edge of positive flow (not ignored), each edge used at most its flow value times. One minimum flow; it is at least the width. See `flowpaths/utils/mfdbounds.py`. |
| `"use_weighted_cut_lowerbound"` | `True` (only in the mode `"extended"`) | Increases L to the *weighted-cut* bound (Vatinlen et al., EJOR 2008, Proposition 14; integer and float weights): every path through an edge e has weight at most &alpha;(e), the largest bottleneck of a source-to-sink path through e, so e needs at least &lceil;f(e) / &alpha;(e)&rceil; paths; the bound is the minimum flow with these lower bounds (the best cut). With `use_flow_width_lowerbound` and integer weights, both are combined in one minimum flow. Float ratios are rounded up only beyond the solver tolerance. See `flowpaths/utils/mfdbounds.py`. |
| `"use_safe_lists_lowerbound"` | `True` (only in the mode `"extended"`) | The safe lists that a `kFlowDecomp` model fixes to distinct paths are pairwise incompatible, and every safe list of its pool (safe paths and sequences of the edges with positive flow, flow-safe paths, subpath constraints that must be covered entirely) lies in some path of every decomposition, so their number c proves k &ge; c. When the model built for k fixes c > k lists, it is not solved, and the values of k below c are skipped. With the default selection `"incompatible_lex"` (Section 2.1), c is the largest number of pairwise-incompatible safe lists found, which can exceed the width (with safe sequences, flow-safe paths or subpath constraints). No extra computation. Statistics `safe_lists_lowerbound`, `safe_lists_lowerbound_improved`. |
| `"optimize_with_mfdw"` | `None` (automatic, only in the mode `"extended"`) | *Upper bound* U from the MFD with given weights model (MFDW; Grigorjew et al., SEA 2024, Section 5; Kloster et al., ALENEX 2018): one linear ILP, one integer flow per weight of a set W (the powers of two up to the largest flow value and the flow values), with no products of variables and no symmetries between paths. Its solution is a decomposition with U paths; since no decomposition with fewer than k paths exists when the search reaches k, it is accepted (as optimal) at k = U, and the search stops there at the latest. The search also accepts the greedy decomposition at its number of paths, so MFDW is solved only if the greedy does not meet L, and then only for decompositions with fewer paths than the greedy (with L as a constraint, so the solver stops when it reaches L). `None`: applied with integer weights, no subpath constraints and integer flow values; `True`: also with float weights (integer flow values, since W has integers); `False`: never. Within `"mfdw_time_limit"` (default 10 s) and the remaining time limit; a solution that is not proven optimal is still an upper bound. Statistics: the decision in `mfdw`, `mfdw_status`, `mfdw_num_paths`, `mfdw_*_time`, `greedy_num_paths`, and `upper_bound_accepted = "mfdw"` when its decomposition is returned. See `flowpaths/utils/mfdbounds.py`. |
| `"mfdw_time_limit"` | `10` | Time limit (seconds) of the MFDW model of `"optimize_with_mfdw"` (also covering its construction), within the remaining time limit. |
| `"optimize_with_catfish"` | `None` (automatic, only in the mode `"extended"`) | *Upper bound* from the catfish heuristic (Shao and Kingsford, IEEE/ACM TCBB 2019; a simplified Python reimplementation, `flowpaths/utils/catfishheuristic.py`: contraction of trivial nodes, merging of edges by equations between their flow values, then greedy maximum-bottleneck paths; the better of two variants). Run before MFDW: its decomposition is accepted when the search reaches its number of paths (as MFDW's), MFDW then searches only below it, and its path weights are added to the weights W of MFDW. `None`: applied with integer weights, no subpath constraints, no ignored edges, and if the greedy decomposition does not meet L (as MFDW); `True`: also with float weights (integer flow values); `False`: never. Within `"catfish_time_limit"` (default 5 s) and the remaining time limit. Statistics: the decision in `catfish`, `catfish_status`, `catfish_num_paths`, `catfish_time`, and `upper_bound_accepted = "catfish"` when its decomposition is returned. |
| `"catfish_time_limit"` | `5` | Time limit (seconds) of the catfish heuristic of `"optimize_with_catfish"`, within the remaining time limit. |
| `"optimize_with_fdsc_heuristic"` | `None` (automatic, only in the mode `"extended"`) | *Upper bound with subpath constraints* (`flowpaths/utils/fdscheuristic.py`): the bridge reduction of Williams, Tomescu and Mumey (TCBB 2023) merges the contiguous subpath constraints into runs (exact feasibility: a decomposition satisfying them exists iff every edge's flow is at least the number of runs through it), replaces each run by a bridge edge (with bridge reweighting), decomposes the reduced flow by the greedy and by the catfish heuristic, and expands the bridges. The decomposition with fewer paths satisfies the constraints and is returned as soon as k reaches its number of paths. `None` and `True`: applied with subpath constraints (contiguous), integer weights, full coverage (`subpath_constraints_coverage` 1, or `subpath_constraints_coverage_length` 1 with positive lengths), `subpath_constraints_min_weight` `None` or at most 1, and no ignored edges; `False`: never. Within `"fdsc_heuristic_time_limit"` (default 5 s). Statistics: the decision in `fdsc_heuristic`, `fdsc_heuristic_status`, `fdsc_heuristic_num_paths`, `fdsc_heuristic_num_paths_greedy`, `fdsc_heuristic_num_paths_catfish`, `upper_bound_accepted`. |
| `"fdsc_heuristic_time_limit"` | `5` | Time limit (seconds) of `"optimize_with_fdsc_heuristic"` (within the time limit of the model). |
| `"optimize_with_restricted_weights_probe"` | `None` (automatic, only in the mode `"extended"`) | *Restricted-weight probe* (`flowpaths/utils/restrictedweights.py`): when the search reaches k, no decomposition with fewer paths exists, so any decomposition into k paths is optimal. Before the kFlowDecomp model at k, MFDW (see `"optimize_with_mfdw"`) with exactly k paths is solved for the weight sets of `"restricted_weights_set"`, in order; a solution is returned (optimal), otherwise the kFlowDecomp model is solved with the remaining time. Skipped at k when MFDW before the search was solved to optimality, or proved infeasible for k paths, over a superset of the set. `None`: applied with integer weights, no subpath constraints, integer flow values, and if the greedy decomposition does not meet L (as MFDW); `True`: also with float weights (integer flow values); `False`: never. Statistics: the decision in `restricted_weights_probe`, `restricted_weights_probe_status` ([k, set, status, seconds]), `restricted_weights_probe_skipped`, `restricted_weights_probe_certified` (the k at which it returned a decomposition). |
| `"restricted_weights_set"` | `"flows,flows_diffs"` | The weight sets of the probe, tried in order (comma-separated, or a list): `"flows"` (the positive flow values), `"flows_diffs"` (also the differences of the flow values of an edge entering and an edge leaving the same node), `"flows_pow2"` (also the powers of two, the MFDW default), or a list of numbers. |
| `"restricted_weights_time_fraction"` | `0.25` | Fraction of the remaining time that the probe may use at each k (all its sets together). |
| `"restricted_weights_time_limit"` | `10` | Time limit (seconds) of the probe at each k (all its sets together). |
| `"use_split_weights_lowerbound"` | `None` (automatic, only in the mode `"extended"`) | *Lower bound* from the split weights (`flowpaths/utils/splitweights.py`): every source-to-sink path crosses a *one-crossing cut* (a level cut, or a maximum antichain of the edges with positive flow when nothing is ignored) exactly once, so with k paths the k weights can be grouped by the cut edge they cross, the groups summing to its flow values (with k - t extra parts for a cut of t edges). If no multiset of k positive integers refines every cut, there is no decomposition into k paths; this is checked combinatorially (no ILP) for k = w, ..., w + `"split_weights_max_extra"` (w the width), and the lower bound is raised past the excluded values. Integer weights only. `None`: applied with integer weights, no subpath constraints, and if the greedy decomposition does not meet L; `True`: also if it does (integer weights); `False`: never. Within `"split_weights_time_limit"` (default 2 s). Statistics: the decision in `split_weights["use_split_weights_lowerbound"]`, `split_weights_lowerbound`, `split_weights_lowerbound_before`, `split_weights_cuts`, `split_weights_width`. |
| `"optimize_with_split_weights"` | `None` (automatic, only in the mode `"extended"`) | *Exact decision* of k = w, ..., w + `"split_weights_max_extra"` in the search, before the kFlowDecomp model: no candidate weight multiset excludes k; if all candidates are enumerated, MFDW with exactly k paths over their values (and bounds on their multiplicities) decides k; otherwise the *split model* (an integer flow per value of a maximum antichain, for the paths that cross it alone, and at most 2j free path layers for the parts of the split values) decides k. A solution is optimal (no decomposition with fewer paths exists when the search reaches k), an infeasibility proof excludes k, a time-out leaves k to the kFlowDecomp model. Same gate as `"use_split_weights_lowerbound"`; not run at a k where the greedy or an upper bound is accepted. Within `"split_weights_mfdw_time_limit"` (default 10 s) and half of the remaining time, per k. Statistics: the decision in `split_weights["optimize_with_split_weights"]`, `split_weights_decisions` ([k, status, engine, seconds]), `split_weights_certified`. |
| `"split_weights_max_extra"` | `2` | The largest j = k - w for which the split weights are used. |
| `"split_weights_time_limit"` | `2.0` | Time limit (seconds) of the enumeration of the candidate weight multisets (per k). |
| `"split_weights_mfdw_time_limit"` | `10.0` | Time limit (seconds) of the exact models of `"optimize_with_split_weights"` (per k). |
| `"use_mandatory_free_lowerbound"` | `None` (automatic, only in the mode `"extended"`) | *Mandatory-free antichain lower bound* (`flowpaths/utils/splitfreecover.py`): for a maximum antichain of t edges, a path crossing it at an edge whose flow value is not a sum of distinct other parts must be accompanied by a further path at that edge; if W edges of an antichain of the flow graph (no source, sink or ignored edges) need such *free* paths, then k >= t + ceil(W/2). Computed within 1 s. Same gate as `"use_split_weights_lowerbound"`. Statistics: the decision in `split_weights["use_mandatory_free_lowerbound"]`, `mandatory_free_lowerbound`, `mandatory_free_antichain`, `mandatory_free_scope`. |
| `"optimize_with_anchored_split"` | `None` (automatic, only in the mode `"extended"`) | *Cut-anchored exact decision* of k = t + j (3 <= j <= 5) when the free antichain of `"use_mandatory_free_lowerbound"` has W = 2j edges and the incumbent upper bound is k + 1: the split model anchored at that antichain, with rows that cover each free edge by a free path (and static guarded pairs, `flowpaths/utils/splitpair.py`), decides k before the kFlowDecomp model. A solution is optimal, an infeasibility proof excludes k, a time-out leaves k to the next stages (never an infeasibility). Same gate as `"use_split_weights_lowerbound"`. Within the remaining time. Statistics: the decision in `split_weights["optimize_with_anchored_split"]`, `anchored_split_decisions`. |
| `"optimize_with_affine_decomposition"` | `None` (automatic, only in the mode `"extended"`) | *Route-exchange decomposition* (`flowpaths/utils/affinemfd.py`), before the search over k (and before the component split): with integer weights, every decomposition is a vector of integer weights of the source-to-sink routes of the positive support, equal to the route weights read off the flow plus an integer combination of d *exchanges* (each changes four routes by ±1; d = routes − edges + vertices − 2 of the support with a super-source and super-sink). The exchanges split into independent blocks; a block of one or two exchanges is solved arithmetically (the fewest positive routes are attained at an endpoint of an integer interval, or of a zero line of a route), giving a minimum flow decomposition without an ILP (checked independently against the flow and the constraints); a larger block, the time limit or the route limit leave the search over k as usual (nothing is concluded). Contiguous subpath constraints of full coverage add the row "the routes containing it have weight ≥ 1". `None`: applied with integer weights, edge flows, no ignored edges, at most `"affine_max_edges"` edges, and a positive support with at most `"affine_max_paths"` routes and dimension d at most `"affine_max_dimension"` (no subpath constraints, or contiguous ones with `subpath_constraints_coverage` 1, no `subpath_constraints_coverage_length`, `subpath_constraints_min_weight` `None` or ≤ 1); `True`: also above these sizes; `False`: never. Skipped when the exchanges at one vertex form a block of dimension > 2. Within `"affine_time_limit"` seconds and half of the remaining time. Statistics: the decision in `affine_decomposition`, `affine_status` (`"certified"` when it gave the solution), `affine_routes`, `affine_dimension`, `affine_largest_local_dimension`, `affine_time`. |
| `"affine_max_paths"` | `128` | Largest number of routes of the positive support for `"optimize_with_affine_decomposition"`. |
| `"affine_max_edges"`, `"affine_max_dimension"` | `256`, `8` | Size gate of the default (`None`) `"optimize_with_affine_decomposition"`. |
| `"affine_time_limit"` | `2.0` | Time limit (seconds) of `"optimize_with_affine_decomposition"`, within half of the remaining time. |
| `"optimize_with_equal_flow_splits"` | `None` (automatic, only in the mode `"extended"`) | *Equal-flow splits* (`flowpaths/utils/equalflowsplits.py`), for hard instances with integer weights. If a set of edges entering a node and a set of edges leaving it have the same total flow, then the paths through the first set very probably continue through the second (the equations of Shao and Kingsford 2019; Scallop 2017). If the model at k is not solved after `"equal_flow_splits_start_time"` seconds, the nodes are split accordingly, and the model is solved on this smaller graph, for at most half of the remaining time per rule of `"equal_flow_splits_rules"`; then the original graph gets the rest of the time. *Exact*: a decomposition of the split graph into k paths is one of the original graph, and k &minus; 1 paths were excluded on the original graph; if the split graph has no solution, nothing is concluded. Applied only without subpath constraints and ignored edges, to a conserved flow with integer values. On 241 hard graphs (CP-SAT, 1 thread, 120 s), added to the mode `"auto"`, it solved 178 instead of 162 (1.5&times; faster); easier graphs can get slower. |
| `"equal_flow_splits_start_time"` | `1.0` | Time (seconds) that the model on the original graph gets first. |
| `"equal_flow_splits_rules"` | `("blocks", "pairs")` | The split graphs, in this order. `"blocks"`: all splits; `"pairs"`: only one entering and one leaving edge with the same flow value (fewer splits, but rarely wrong). |
| `"use_split_cut_scan_lowerbound"` | `None` (automatic, only in the mode `"extended"`) | *Cut scan lower bound* (`flowpaths/utils/splitcutscan.py`, no ILP): the bound of `"use_mandatory_free_lowerbound"` at every one-crossing cut (also the narrower level cuts), not only a widest one; when a cut is saturated at the current bound (W = 2j, j ≤ `"split_cut_scan_max_extra"`, default 5), the empty-guard pairing test (`flowpaths/utils/splitpair.py`) may exclude it, raising the bound by one. `None`: applied on *hard* instances: integer weights, no subpath constraints, no ignored edges, width of the positive edges ≥ `"hard_mfd_min_width"` (10), greedy decomposition ≥ `"hard_mfd_min_gap"` (2) paths above L, at most `"hard_mfd_max_edges"` (1200) edges (on standard instances these stages cost about 3% of the time without gains); `True`: always (within its scope); `False`: never. Within `"split_cut_scan_time_limit"` (1 s) and 5% of the remaining time. Statistics: the decision in `hard_mfd["use_split_cut_scan_lowerbound"]`, `split_cut_scan_lowerbound`, `split_cut_scan_certificates`, `split_cut_scan_pair_exclusions`, `split_cut_scan_scope`, `split_cut_scan_seconds`. |
| `"optimize_with_split_weight_classes"` | `None` (automatic, only in the mode `"extended"`) | *Saturated weight classes* (`flowpaths/utils/splitclasses.py`): at k = t + j with a saturated one-crossing cut (W = 2j), before the other split stages and the kFlowDecomp model, an integer multicommodity model over the complete finite domains of the free path weights decides k exactly: a solution is a decomposition into k paths, an infeasibility excludes k; a time-out (or an infeasibility under an objective cutoff of the solver options) leaves k to the next stages. Same gate as `"use_split_cut_scan_lowerbound"`. Within `"split_weight_classes_time_limit"` (10 s) and 25% of the remaining time per k; caps `"split_weight_classes_max_values"` (512) and `"split_weight_classes_max_columns"` (20000). Statistics: the decision in `hard_mfd["optimize_with_split_weight_classes"]`, `split_weight_class_decisions`. |
| `"optimize_with_junction_refinement"` | `None` (automatic, only in the mode `"extended"`) | *Junction refinement* (`flowpaths/utils/junctionrefinement.py`) of the catfish decomposition (see `"optimize_with_catfish"`), after MFDW (which keeps catfish's original decomposition as its bound and weights): the path segments at one or two junctions are re-coupled by a sparse integer transportation (equal weights and small equal-sum groups first), keeping the edge sums; a valid decomposition with fewer paths replaces catfish's (an upper bound only). Skipped when a known decomposition meets L. `None`: on hard instances (as `"use_split_cut_scan_lowerbound"`); `True`: whenever catfish found a decomposition; `False`: never. Within `"junction_refinement_time_limit"` (0.4 s) and 10% of the remaining time. Statistics: the decision in `hard_mfd["optimize_with_junction_refinement"]`, `junction_status`, `junction_initial_paths`, `junction_final_paths`, `junction_time`. |
| `"optimize_with_junction_mfdw_rescue"` | `None` (automatic, only in the mode `"extended"`) | *MFDW retry after the junction refinement*: once, if `"optimize_with_junction_refinement"` strictly improved the best known decomposition to exactly L + 1 paths and the weights of the refined decomposition add a new weight to those of the first MFDW, MFDW over the enlarged weights (default weights and catfish's) searches a decomposition with L paths; a valid one is returned as soon as the search reaches L (an upper bound only: its infeasibility proves nothing, the weights being restricted). `None`: on hard instances (as `"use_split_cut_scan_lowerbound"`); `True`: whenever these conditions hold; `False`: never. Within `"junction_mfdw_rescue_time_limit"` (10 s) and 20% of the remaining time. Statistics: the decision in `hard_mfd["optimize_with_junction_mfdw_rescue"]`, `junction_rescue_status`, `junction_rescue_new_weights`, `junction_rescue_mfdw_*`, `upper_bound_accepted = "junction_mfdw_rescue"`. |
| `"hard_mfd_min_width"`, `"hard_mfd_min_gap"`, `"hard_mfd_max_edges"` | `10`, `2`, `1200` | The gate of the stages for hard integer MFD instances (`None` value of `"use_split_cut_scan_lowerbound"`, `"optimize_with_split_weight_classes"`, `"optimize_with_junction_refinement"`, `"optimize_with_junction_mfdw_rescue"`). |
| `"use_min_gen_set_lowerbound"` | `False` | Increases L to the size of a minimum *generating set* of the flow values: a smallest set of numbers summing to the flow out of the sources, such that every flow value is the sum of a subset of them (the path weights of any decomposition are such a set). Solved with the [MinGenSet](minimum-generating-set.md) (M)ILP. |
| `"use_min_gen_set_lowerbound_partition_constraints"` | `False` | Strengthens the generating set (M)ILP with *partition constraints*: for every topological level of the graph whose edges carry the whole flow, the flow values of these edges must be obtained by using every element of the generating set exactly once. |
| `"use_min_gen_set_lowerbound_partition_constraints_min_constraint_len"` | `2` | Minimum number of edges of a level to use it as a partition constraint. |
| `"use_min_gen_set_lowerbound_partition_constraints_limit_num_constraints"` | `3` | Maximum number of partition constraints. |
| `"min_gen_set_remove_sums_of_two"` | `True` | Passed to `MinGenSet` as `remove_sums_of_two`; this reduction is currently disabled in `MinGenSet`, so the option has no effect. |
| `"use_subgraph_scanning_lowerbound"` | `False` | Increases L to the maximum, over windows of 20 consecutive nodes in topological order (shifted by 18 nodes, and including the edges entering and exiting the window), of the minimum flow decomposition of the window. This is a lower bound because every path of the graph meets a window in at most one subpath. |
| `"optimize_with_given_weights"` | `False` | Before the search over k, solves one `kFlowDecomp` model with given path weights (`solution_weights_superset`): the distinct flow values, plus the weights of the generating set and of the window decompositions (if computed by the options above), each weight used by at most one path, minimizing the number of used paths. This model is linear (no products of variables). |
| `"use_subgraph_scanning_weights_in_given_weights_optimization"` | `True` | Adds the path weights of the window decompositions (computed with `"use_subgraph_scanning_lowerbound"`) to the given weights. |

### 2.2b Path covers on DAGs

`MinPathCover` solves `kPathCover` models for k = width, width + 1, ...; so the options of Section 2.1 apply.

| Key | Default | What it does |
|---|---|---|
| `"optimize_with_min_flow_cover"` | `True` | In `kPathCover` and `MinPathCover`: computes a minimum set of paths covering the edges (or nodes) that are not ignored by one minimum flow, without an ILP. Without subpath constraints, it is the minimum flow with lower bound 1 on these edges, split into paths (`stDAG.get_min_edge_cover_paths`); it has width many paths. With subpath constraints, it applies when they must be covered entirely (coverage 1, or coverage length 1 with all constraint edges of positive length) and are contiguous, possibly after the gap filling of `"optimize_with_constraint_gap_filling"` (e.g. node constraints with `cover_type="node"` whose consecutive nodes are joined only by their edge): after removing the constraints contained in others, "lie on a common path and start earlier" is a partial order on the constraints and the edges to cover, so the minimum is the largest number of pairwise-incompatible items, and one minimum flow on the line graph, with one gadget per constraint and an arc per suffix-prefix overlap of two constraints, finds a minimum cover (no merging of overlapping constraints; `flowpaths/utils/constrainedcovers.py`). With gapped constraints the problem is NP-hard in general, and the ILP is used. If the cover has at most k paths, these paths (padded to k by repeating one of them) are the solution, and no ILP is built or solved; otherwise the ILP is used. `MinPathCover` computes the cover once and starts its loop at its size (one `kPathCover` model). The decision is in `solve_statistics["min_flow_cover"]`, the size in `"min_flow_cover_size"` when used. |

### 2.2c Inexact flow decomposition on DAGs

[`kInexactFlowDecomp`](k-inexact-flow-decomposition.md) and [`MinInexactFlowDecomp`](minimum-inexact-flow-decomposition.md) accept the options of Section 2.1 (the edges with a positive lower bound are the trusted edges of the safety optimizations), the lower and upper bounds of Section 2.2 adapted to intervals (`use_weighted_cut_lowerbound`, `use_flow_width_lowerbound`, `use_safe_lists_lowerbound`, `optimize_with_catfish`, `catfish_time_limit`, `optimize_with_component_split`), and the following. All are exact; the argument for each is on the [model page](k-inexact-flow-decomposition.md#3-optimizations). The decision of each is recorded in `solve_statistics["inexact_preprocessing"]`.

| Key | Default | What it does |
|---|---|---|
| `"optimize_with_interval_tightening"` | `True` | Tightens the intervals by flow conservation at the internal nodes, to a fixpoint. |
| `"optimize_with_zero_edge_pruning"` | `True` | Removes the edges that no path of positive weight can use (upper bound 0, or on no source-to-sink path avoiding such edges). |
| `"optimize_with_exact_flow_delegation"` | `True` | If every interval is a single value (after tightening), solves `kFlowDecomp` / `MinFlowDecomp` instead. |
| `"optimize_with_greedy"` | `True` | Decomposes feasible flows (minimum value, minimum total) greedily (and by catfish, `"optimize_with_catfish"`): `kInexactFlowDecomp` returns such a decomposition if it has at most k paths (not with `minimize_total_weight`), `MinInexactFlowDecomp` uses the fewest paths as upper bound. |
| `"optimize_with_flow_safe_paths"` | `True` | Fixes the inexact flow-safe paths (Khan et al., RECOMB 2022) as safe lists. |
| `"optimize_with_weight_sum_lowerbound"` | `True` | Adds the valid inequality: the sum of the path weights is at least the minimum value of a flow within the intervals. |
| `"optimize_with_weight_order_rules"`, `"weight_order_rules"` | `None` (on with integer weights) | As for `kFlowDecomp` (Sections 2.1 and 2.1b). |

*Default rules.* Two options are decided per instance when they are not given (or are `None`); `True` / `False` always override the rule, and the decision is recorded in `solve_statistics`. All the other options are on (product flow conservation aside, they were measured to help or to be neutral), with fixed defaults.

| Option | Rule when not given | Recorded in |
|---|---|---|
| `"optimize_with_catfish"` | Catfish runs only with integral data and integer weights, and only if the best greedy decomposition has 1 to 3 paths more than the lower bound (`flowpaths.utils.inexactflow.catfish_default`, `catfish_max_gap = 3`). If the greedy decomposition meets the lower bound it is already a minimum decomposition (with subpath constraints, which the greedy decomposition may violate, Catfish still runs); if it is more than 3 paths above, the (M)ILPs find the minimum before the search reaches a heuristic decomposition. `kInexactFlowDecomp` built on its own also skips Catfish when the greedy decomposition has at most k paths. | `solve_statistics["inexact_preprocessing"]["catfish"]["decision"]` |
| `"optimize_with_product_flow_conservation"` (Section 2.5) | On iff at least 2 of the k paths of the `kInexactFlowDecomp` model are *free*, that is, have no safe list fixed to them (`kInexactFlowDecomp.product_flow_conservation_min_free_paths = 2`). A path with a fixed safe list has most of its edge variables fixed, and the rows only cost there. | `solve_statistics["product_flow_conservation"]` of the `kInexactFlowDecomp` model |

The rules were derived on the development half of a benchmark of 320 inexact instances (80 graphs of the inexact dataset of Grigorjew et al., SEA 2024, and intervals of several kinds around the exact flows of IsoQuant, Catfish, RefSim and StringTie graphs, some with subpath constraints or node intervals; split by graph), `MinInexactFlowDecomp` with integer weights, 60 s, 1 thread, HiGHS and Gurobi, by switching every option off (or on) in turn, and validated on the other half. On the development half (162 instances; shifted geometric mean of the time with shift 1 s; first HiGHS, then Gurobi):

- everything off is 13.3 and 7.9 times slower than the defaults (69 and 109 instances solved instead of 153 and 154);
- switching off one option costs: the exact safe-list selection `"incompatible_lex"` 1.63 and 1.57, the inexact flow-safe paths 1.22 and 1.33, the interval tightening 1.12 and 1.16, the safe zero edges 1.15 and 1.09, the unitig contraction 1.14 and 1.05, the subpath constraints as safe sequences 1.07 and 1.05, the component split 1.05 and 1.03; the others (the lower bounds, the tight weight bounds, the weight-sum inequality, the greedy decomposition, the zero-edge pruning, the gap filling) are within 2% of the defaults, as are the symmetry breaking, the LP tightening constraints and safe paths instead of safe sequences, which stay off (a second run of the defaults is within 1%);
- Catfish everywhere costs 2% and 8% (it is most of the time before the first (M)ILP), and gave the answer on 3 instances; on 1,821 screened instances it gave the answer 29 times, always with the greedy decomposition at most 3 paths above the lower bound (never on the 316 instances with a larger gap);
- the product flow conservation rows change the time by 0.99&ndash;1.02 and 1.05&ndash;1.07 on the 85 instances without a free path, by 0.95&ndash;1.04 and 1.04&ndash;1.06 with one free path, 0.99&ndash;1.04 and 0.89&ndash;0.93 with two, and 0.91&ndash;0.99 and 0.68&ndash;0.71 with three or more (two runs each). Their effect on a given instance is reproducible for one solver, but not correlated between the two solvers; solving first without them and adding them after a few seconds was slower than either choice;
- the delegation of exact flows stays on: on 55 exact flows (lower bound = upper bound) `MinFlowDecomp` solved one more instance with Gurobi and was faster on the hard ones, although its lower and upper bounds cost about 1 s more than the search of `MinInexactFlowDecomp` on the instances of medium size (time ratio without the delegation 0.78 and 0.92). Returning at once a heuristic decomposition that meets the lower bound, before the delegation, was tried and rejected (it only fired where both ways take a few milliseconds).

On the other half (158 instances, run once after the rules were fixed; rules vs. no rules, that is Catfish always and no product flow conservation rows; first HiGHS, then Gurobi): 145 and 146 instances solved with the rules, 143 and 146 without them, 72 and 111 with everything off; the time with the rules is 0.96 and 0.86 of the time without them, and everything off is 12.3 and 5.8 times slower. The gain is small and uneven: with HiGHS it comes from the five instances of one graph (1.00 without that graph), with Gurobi it is 0.93 without that graph. The product flow conservation rows, where the rule adds them (30 and 31 instances), give 0.85 and 0.75, with 8 and 7 instances faster by more than 25% and 4 and 4 slower (with Gurobi two instances of one graph are no longer solved within 60 s, and two others are); skipping Catfish saves its running time (the heuristics take a third of the time they took) and loses no answer. If the rows hurt on your instances, pass `"optimize_with_product_flow_conservation": False`.

### 2.3 Models on graphs with cycles

These options are read by [AbstractWalkModelDiGraph](abstract-walk-model.md), so they apply to all models on graphs with cycles: `kFlowDecompCycles`, `MinFlowDecompCycles`, `kLeastAbsErrorsCycles`, `kLeastSquaresCycles`, `kMinPathErrorCycles`, `kMinDiscordantNodesCycles`, `MinPathsMinDiscordantNodesCycles`, `kPathCoverCycles` and `MinPathCoverCycles`. Independently of these options, an edge not inside a strongly connected component can be used at most once by a walk.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_safe_sequences"` | `True` | Computes the maximal safe sequences of the trusted edges via dominators, on the graph where the strongly connected components are condensed (Sena and Tomescu, arXiv 2025). A set of them that must appear in different walks (an antichain) is fixed to distinct walks of the (M)ILP: an edge of a safe sequence that is not in a strongly connected component is fixed to be used once, and an edge in a strongly connected component to be used at least as many times as it appears in the safe sequence. | yes |
| `"optimize_with_safe_sequences_allow_geq_constraints"` | `True` | Adds the "used at least as many times" constraints for the edges inside strongly connected components. If `False`, these edges are not fixed. | yes |
| `"optimize_with_safe_sequences_fix_via_bounds"` | `False` | Fixes the variables via their bounds, instead of adding constraints. | yes |
| `"optimize_with_safe_sequences_fix_zero_edges"` | `True` | For every walk to which a safe sequence was fixed, fixes to 0 the edges that no walk through that safe sequence can use (reachability). | yes |
| `"optimize_with_safety_from_largest_antichain"` | `False` | When choosing which safe sequences to fix, first maximizes their number, and only then their total length. The same as `"safe_lists_selection": "largest_antichain"`. | yes |
| `"safe_lists_selection"`, `"safe_lists_selection_time_limit"` | `"antichain"`, `5.0`; `MinFlowDecompCycles` passes `"incompatible_lex"` to its `kFlowDecompCycles` models unless a selection is given | As for the models on DAGs (Section 2.1). Compatibility is tested on the condensation of the strongly connected components: two edges that no walk can contain in this order or the other are incomparable there, so the incompatibility is sound (two "compatible" safe sequences might still not fit in one walk, which only makes the selection weaker). In a research version of the library, `"incompatible_lex"` raised the solved `MinFlowDecompCycles` instances (87 graphs where the selection differs) from 80 to 83 (HiGHS) and 81 to 83 (Gurobi), no graph lost; it was not enabled for the other models on graphs with cycles (`kMinPathErrorCycles`: 53 &rarr; 52 with HiGHS). | yes |
| `"optimize_with_safety_as_subset_constraints"` | `False` | Instead of fixing the safe sequences to specific walks, adds all of them as subset constraints. | yes |
| `"optimize_with_max_safe_antichain_as_subset_constraints"` | `False` | Adds as subset constraints only the safe sequences of the antichain (instead of fixing them to specific walks). This is valid also when the walks are not interchangeable, for example with given walk weights. | yes |
| `"optimize_with_tight_weight_bounds"` | `True` | As for the models on DAGs (Section 2.1): bounds the walk weights by the maximum flow value F of an edge that is not ignored (at least the minimum weight of a walk covering a subset constraint, and the largest given weight), instead of k&middot;F (`kFlowDecompCycles`, `kLeastAbsErrorsCycles`, `kMinPathErrorCycles`) or (1 + `discordance_tolerance`)&middot;F (`kMinDiscordantNodesCycles`). `kLeastSquaresCycles` does not read this option: it always bounds the walk weights by F (at least the constraint minimum weight), and the products by F times the multiplicity bound of the edge. A walk of weight w that uses an edge x times explains x&middot;w &ge; w of its flow, so the same arguments apply. The product of a walk weight and the number of times the walk uses an edge is bounded by F times the multiplicity bound of the edge. In `kFlowDecompCycles`, the product of walk i and edge e is also bounded by f(e) (the products of an edge sum up to its flow value) and by f(e)&middot;x(e, i). | yes |
| `"optimize_with_weight_order_rules"`, `"weight_order_rules"` | `None` (on with integer weights and Gurobi, only in the mode `"extended"`) | `kFlowDecompCycles` (and thus `MinFlowDecompCycles`): the order rules on the walk weights, see Section 2.1b. | yes |

### 2.4 Minimum Flow Decomposition on graphs with cycles

`MinFlowDecompCycles` solves `kFlowDecompCycles` models for k = L, L+1, ..., where L is by default the edge width of the graph; so all options of Section 2.3 apply. The following options are exact, in the same sense as in Section 2.2.

| Key | Default | What it does |
|---|---|---|
| `"use_min_gen_set_lowerbound"` | `False` | Increases L to the size of a minimum generating set of the flow values, in which every element can be used several times (a walk can use an edge several times). |
| `"optimize_with_given_weights"` | `False` | Before the search over k, solves one `kFlowDecompCycles` model in which the weights of the first walks are fixed to the distinct flow values (walks may be empty), and the safe sequences of the antichain are added as subset constraints (instead of being fixed to walks). Its solution is used when its number of walks equals the smallest k for which a solution exists. |
| `"optimize_with_given_weights_num_free_walks"` | `0` | Number of additional walks, with free weights, in the model with given weights. |
| `"add_min_gen_set_to_given_weights"` | `False` | Adds the elements of the generating set (computed with `"use_min_gen_set_lowerbound"`) to the given weights. |

### 2.5 Product flow conservation (DAGs and graphs with cycles)

Read by [AbstractPathModelDAG](abstract-path-model.md) and [AbstractWalkModelDiGraph](abstract-walk-model.md), so it
applies to all models with path (walk) weights; implemented once in `flowpaths/utils/productflowconservation.py`, where
the argument is.

A *product family* is a set of products $\pi(e, i) = c_i \cdot x(e, i)$ of the edge variables $x(e, i)$ of path (walk)
$i$ with a per-layer value $c_i \geq 0$: the path weights $w_i$ (all models with weights; family `"weights"`), and the
path slacks $\rho_i$ of `kMinPathError` and `kMinPathErrorCycles` (family `"slacks"`). For every family and layer $i$,
the option adds the rows

$$\sum_{(u,v) \in E} \pi(u,v,i) = \sum_{(v,w) \in E} \pi(v,w,i) \quad \text{for every node } v \neq s, t, \qquad \sum_{(s,v) \in E} \pi(s,v,i) = c_i$$

($\leq c_i$ if empty paths/walks are allowed), that is, $k \cdot (|V| - 1)$ rows per family; on the edges without a
product in the family (the edges from the global source and to the global sink, the ignored edges, the edges without
error terms) it first adds an auxiliary product $c_i \cdot x(e, i)$ (bounded, for walks, by the bound of $c_i$ times the
multiplicity bound of the edge).

*Why they are valid.* In every integer solution, $\pi(\cdot, i) = c_i \cdot x(\cdot, i)$ is a flow of value $c_i$ along
path (walk) $i$: the edges of path $i$ (counted with their multiplicities, for walks) enter every node $v \neq s, t$ as
many times as they leave it, so the products entering $v$ sum to $c_i$ times the in-multiplicity, which equals $c_i$
times the out-multiplicity; and the path leaves the source exactly once (the source cannot be re-entered). So the rows
hold in every feasible solution, and the optimum does not change. They are not implied by the linear relaxation: the
McCormick (or bit-wise McCormick) products of a fractional path need not be conserved, so a fractional path split over
a bubble can count its value twice. With the rows, the explained flow $\sum_i w_i x(\cdot, i)$ of the LP relaxation is a
flow; e.g. the LP bound of `kLeastAbsErrors` is at least the distance from $f$ to the nearest flow.

| Key | Default | What it does | Exact |
|---|---|---|---|
| `"optimize_with_product_flow_conservation"` | `None`: the default rule of the model (below) | `True` adds the rows above for every declared product family, `False` does not. `solve_statistics["product_flow_conservation"]` records the decision (`"given: on"`, or `"default: <reason>"`), and `solve_statistics["product_flow_conservation_families"]` the families. | yes |
| `"product_flow_conservation_families"` | `None` (all) | The kinds of families to conserve, e.g. `["weights"]` or `["weights", "slacks"]`. | yes |

*The default rule* (when the option is not given, or is `None`; a given `True` / `False` always overrides it):

- **on** for `kLeastAbsErrors`, `kLeastAbsErrorsCycles`, `kLeastSquares` and `kLeastSquaresCycles` (the class attribute
  `product_flow_conservation_default = True`);
- for `kMinPathError`: with CP-SAT, and with Gurobi in the mode `"auto"`, on; otherwise **on only if k > width**, where the width is that of the edges that the paths must cover (not
  ignored, with non-zero flow; without the subpath constraints). With k = width the paths are nearly forced, and the
  rows did not pay off; with more paths than the width, they tighten the LP relaxation of the weights and the slacks;
- for `kInexactFlowDecomp` (and thus `MinInexactFlowDecomp`): **on only if at least 2 of the k paths have no safe
  list fixed to them** (Section 2.2c);
- **off** for the other models (`kFlowDecomp`, `MinFlowDecomp`, `kFlowDecompCycles`, `MinFlowDecompCycles`,
  `kMinPathErrorCycles`, `kMinDiscordantNodes(Cycles)`, `MinPathsMinDiscordantNodes(Cycles)`), where it was neutral or
  slower in our experiments; the path covers have no weights.

On development sets (IsoQuant, TCBB24 and RECOMB26 graphs; 60 s, 1 thread; measured on the development branch, together with other optimizations not in this release; first HiGHS, then Gurobi) it solved many more instances of `kLeastAbsErrors` (DAGs: 22 &rarr;
37 and 31 &rarr; 43 solved; with cycles: 7 &rarr; 33 and 23 &rarr; 58), of `kLeastSquares` (DAGs: 200 &rarr; 238 and
214 &rarr; 244; with cycles: 10 &rarr; 28 and 16 &rarr; 32), and of `kMinPathError` with k = width + 1 (67 &rarr; 86 and
113 &rarr; 117) or width + 2 (55 &rarr; 90 and 100 &rarr; 114).

A new model with path weights gets the family `"weights"` by encoding its products with
`self._encode_weight_product(...)` (see [AbstractPathModelDAG](abstract-path-model.md)); another product
$c_i \cdot x(e, i)$ is declared by passing `product_family="<kind>"` to it. Declare only products that are exactly
$c_i \cdot x(e, i)$ in every feasible solution, with the same $c_i$ on all edges of the layer. A model sets its default
with the class attribute `product_flow_conservation_default`, or by overriding `_product_flow_conservation_default()`.

### 2.5b Constraint closure (Minimum-Paths Minimum Discordant Nodes on DAGs)

`MinPathsMinDiscordantNodes` reads the key `"optimize_with_constraint_closure"` (default `"close"`; also `"reduce"`,
`True` = `"close"`, `False`). Every source-to-sink path containing a subsequence constraint $C = (c_1, \dots, c_r)$ also
contains its *closure*: the dominators of $c_1$ (the nodes on every path from a source to $c_1$), for every $i$ the nodes
on every $c_i$-$c_{i+1}$ path, and the post-dominators of $c_r$. A constraint whose closure is contained in the closure
of another constraint is *implied* (the path covering the other one, with its weight, covers it), and is removed. With
`"close"` the remaining constraints are replaced by their closures (longer subsequences, so more variables are fixed);
with `"reduce"` they are kept as given. Both are exact: they change no feasible solution. The closure is applied only
when there are subsequence constraints and no additional starts or ends (it assumes the sources and sinks of the graph
as the only terminals). The decision and its statistics (constraints before and after, closure nodes added, time) are
in `solve_statistics["constraint_closure"]`.

Read-pair constraints (pairs of nodes) are often implied. On splicing graphs of MultiTrans (TransLiG assemblies,
104 instances; HiGHS, 2 threads, 300 s; measured on the development branch) 82% of the 6,081 pair constraints were
implied, and the closure solved 98 instead of 95 instances, 1.26&times; faster (geometric mean), with at most 0.11 s of
preprocessing.

### 2.5c Unitig contraction (DAGs and graphs with cycles)

Read by [AbstractPathModelDAG](abstract-path-model.md) and [AbstractWalkModelDiGraph](abstract-walk-model.md), for the
models that support it: `kFlowDecomp` (and thus `MinFlowDecomp`), `kLeastAbsErrors`, `kMinPathError`, `kLeastSquares`,
`kFlowDecompCycles` (and thus `MinFlowDecompCycles`), `kLeastAbsErrorsCycles` and `kMinPathErrorCycles`. The other
models ignore it.

The key `"optimize_with_unitig_contraction"` (default `None`; also `True`, `False`) builds the (M)ILP on the *contracted*
graph, in which every maximal chain of nodes with in-degree and out-degree 1 (a unitig) becomes a single edge: one
variable per unitig and path (walk) instead of one per edge (`flowpaths/utils/contraction.py`). Every path (walk) of the
original graph uses either all the edges of a unitig or none, so the contraction is **exact**: the terms of the edges of
a unitig are kept on its model edge (one flow equality per distinct flow value; error variables shared by the edges with
the same flow value and scaling, with the summed scaling factor; for `kMinPathError` only the undominated error lines),
and the subpath (subset) constraints, the trusted edges, the safe paths and the edge lengths are mapped to the model
edges. A chain parallel to another edge (or from the global source to the global sink) keeps its first internal node,
so that no parallel edge is created. The solution paths (walks) are expanded back to the original graph.

With `None` the contraction is applied only if it removes some edge and keeps at most 99% of the edges (60% for
`kLeastSquares`); `True` applies it
whenever it removes some edge; `False` never. The decision, the kept fraction, the numbers of nodes and edges before
and after, and the time are in `solve_statistics["unitig_contraction"]`. The attributes of the (M)ILP variables
and solution values keyed by edges (`edge_vars`, `edge_vars_sol`, `edge_position_vars`, `pi_vars`, `gamma_vars`,
`edge_errors_vars`, `residual_vars`, `squared_residual_vars`, `additional_edges_used_vars`, and `edge_selected_vars`,
`edge_used_vars` of the walk models) stay keyed by the edges of `G`, as without contraction: with the contraction on,
they are read-only views mapping every edge of `G` to the variable (value) of the model edge of its chain (many edges
to one variable; a key with an edge of `G_model` out of its global source or into its global sink is also accepted).
The dictionaries keyed by the edges of `G_model` are in the attributes `_model_<name>` (for example
`_model_edge_vars`), which the models use internally.

### 2.5d Objective-bound trusted edges (error models)

Read by `kLeastAbsErrors`, `kLeastSquares`, `kLeastAbsErrorsCycles` and `kLeastSquaresCycles`
(`flowpaths/utils/objectivebound.py`). If U is at least the optimum (the objective of any feasible solution), then
every edge e whose error alone would exceed U if no path used it (c<sub>e</sub>&middot;f(e) &gt; U, and
c<sub>e</sub>&middot;f(e)<sup>2</sup> &gt; U in the least-squares models, c<sub>e</sub> being the edge scaling) is
used by every optimal solution, so it is added to the trusted edges of the safety optimizations. This is exact.

- `"optimize_with_objective_bound_trusted_edges"` (default `True`): computes U as the smallest objective (evaluated
  exactly as the model does, e.g. with the integer error variables of int weights) of a few heuristic solutions
  (greedy widest paths or walks, completed to cover the subpath / subset constraints, with weights refitted to the
  model objective), and of the bound passed by the user with the constructor parameter `objective_upper_bound`.
- `"objective_bound_heuristics"` (default `["greedy", "min_error_flow_greedy"]`): the heuristics run (at most 10 s in
  total): greedy widest paths (walks) on the input flow, and on the nearest flow (a linear program).

- `"optimize_with_heuristic_mip_start"` (`kLeastAbsErrors`; default: `True` with subpath constraints, `False` without):
  the best heuristic solution (completed to cover the constraints, weights refitted) is passed to the solver as a MIP
  start (padded with paths of weight 0; HiGHS gets it with `setSolution`). It does not change the optimum. Outcome in
  `solve_statistics["heuristic_mip_start"]`. In a research version (140 graphs with subpath constraints, 60 s, k =
  width), HiGHS solved 33 instead of 31 (1.4&times;), Gurobi 52&ndash;53 instead of 47; without constraints HiGHS lost
  2 instances, hence the default.

Applied only without given weights, when some safety optimization uses the trusted edges, and not with
`cover_every_edge` (every edge is then covered anyway). In `kLeastAbsErrors` on a DAG whose longest path has at least
500 edges, the heuristics are skipped if the plain greedy solution trusts no edge (the user bound is still used). In
`kLeastSquares` the bound is also passed to the exact (Gurobi) model as an objective upper bound; with the
piecewise-linear model only the edges are trusted. The decision, U, its source, the number of new trusted edges and
the time are in `solve_statistics["objective_bound_trust"]`, `"objective_upper_bound"`, `"objective_upper_bound_source"`,
`"objective_bound_trusted_edges"` and `"objective_bound_time"`.

### 2.5e Zero-error certificate on exact flows (error models on DAGs)

Read by `kLeastAbsErrors`, `kLeastSquares` and `kMinPathError` (`flowpaths/utils/exactflow.py`). If the flow values of
the edges that are not ignored are already a flow (conserved at every node; the ignored edges are free), the optimum is
0 if and only if some decomposition of them into at most k paths satisfies every requirement of the model (subpath
constraints with their coverage and minimum weight, no additional edge, the weight type and bounds, `cover_every_edge`,
the trusted edges). Such a decomposition, padded with paths of weight 0, is an optimal solution, so it is returned
without building the (M)ILP. This is exact: the decomposition is checked exactly, otherwise the model is the usual one.

- `"optimize_with_exact_flow_certificate"` (default `True`): checks whether the flow values are a flow (in O(m) time;
  with inner ignored edges by a greedy decomposition or one minimum flow / LP), then tries heuristic decompositions
  (greedy widest paths; with integer flow values also the catfish heuristic, and with contiguous subpath constraints
  of full coverage the bridge heuristic of Williams et al.).
- `"exact_flow_mfd_time_limit"` (default `2`, seconds; `0` = off): if no heuristic decomposition fits, one
  `kFlowDecomp` with exactly k paths, within this time (at most a quarter of the solver time limit).

- `"exact_flow_pfc_gate"` (default `True`; `kLeastAbsErrors`, `kLeastSquares`): when
  `"optimize_with_product_flow_conservation"` is not given (these models turn it on by default, Section 2.5), it is
  turned off if there are no subpath constraints, no given weights, and the flow values are a flow: the LP bound of
  these rows is the distance to the nearest flow, 0 here. The decision is in `solve_statistics["exact_flow"]["pfc_gate"]`
  and `solve_statistics["product_flow_conservation"]`. In a research version (Bedaux's artificial graphs without
  contigs, k below the number of haplotypes), `kLeastAbsErrors` with HiGHS solved 75 instead of 50 of 84 instances
  (1.37&times;), with Gurobi 1.12&times; faster; with subpath constraints the effect was mixed, so it is not applied there.

The certificate is not applied with given weights, `path_length_factors`, an external solution or external safe paths. A certified model
has the interface of a solved model (`solver.get_model_status()` is `"kOptimal"`; no (M)ILP exists, so the dictionaries
of variables keyed by edges, `edge_vars`, `pi_vars`, ..., are empty dicts: use `get_solution()`). The flow check, the heuristic and
`kFlowDecomp` times, and the certificate (`"greedy"`, `"catfish"`, `"fdsc_greedy"`, `"fdsc_catfish"`, `"kfd"`, or
`None`) are in `solve_statistics["exact_flow"]`. In a research version of the library (1 thread, 60 s), on exact-flow
instances, this raised e.g. the `kLeastSquares` instances solved by HiGHS from 32 to 48 (Huizenga perfect haplotype
graphs) and the `kMinPathError` ones from 47 to 55, with no loss beyond noise on noisy sets.

### 2.5f NumPathsOptimization: the delta rule decided with bounds

[NumPathsOptimization](numpathsoptimization.md) passes the objective value of its solution for k paths (walks) as
`objective_upper_bound` to the model for k + 1 (when the model has this parameter; it is used by Section 2.5d).
Approximate least squares skips this step to preserve the tangent grid at each k. With
`stop_on_delta_abs` / `stop_on_delta_rel` and the models with an objective cutoff (`kLeastAbsErrors`,
`kLeastAbsErrorsCycles`), the key `"optimize_with_delta_bounds"` (default `True`) of their optimization options decides
the rule at k + 1, which only asks whether OPT(k + 1) &ge; &tau; (e.g. &tau; = (1 &minus; `stop_on_delta_rel`) OPT(k)),
with bounds: if the distance from the flow values to the nearest flow (one LP, a lower bound for every k) is at least
&tau;, the solution for k is returned without building the model for k + 1; otherwise that model is solved with the
objective cutoff &tau; (infeasible: the rule holds; otherwise its optimum, and the rule as usual). Only the final
comparison of float losses (float weights) allows for roundoff, capped at 10<sup>−9</sup> in objective units, and it
does so whether the rule is decided with bounds or not. The decisions are in
`solve_statistics["delta_bounds"]`. In a research version (kLeastAbsErrors, 60 s), this raised the solved instances
of the Huizenga-thesis graphs (46) from 4 to 11 (Gurobi) and 0 to 10 (HiGHS), and was 1.7&ndash;2.1&times; faster on
SIRV intron graphs.

### 2.5g Given-weights safety R_agg (kLeastAbsErrors, kLeastSquares on DAGs, integer weights)

Read by `kLeastAbsErrors` and `kLeastSquares` with `weight_type=int` (`flowpaths/utils/givenweightssafety.py`). With the
upper bound U of Section 2.5d, every solution of objective at most U (so every optimal solution), with its weights
lowered to the largest flow value (which does not increase the objective), maps to a solution of a small relaxation
R<sub>agg</sub>(U): one integer flow of value at most k for every bit of the weights (path i puts one unit into class j
for every 1-bit j of its weight), whose explained flows &phi;<sub>e</sub> = &sum;<sub>j</sub> 2<sup>j</sup>
y<sub>e,j</sub> have the objective of the model at most U (absolute errors; squares, or the tangents of the
piecewise-linear approximation solved with HiGHS; the penalties of the additional edges; the subpath constraints that
must be covered entirely). A path P lies in a positive-weight path of every such solution if no solution of
R<sub>agg</sub>(U) has a class flow with a decomposition avoiding P (the excess of P in every class is at most 0);
group tests (small ILPs) and the TopDown search of Dias et al. (Bioinformatics 2023) find the maximal such paths
among the subpaths of a heuristic solution, and they join the safe lists (fixed to distinct paths by the selection of
Section 2.1). If the minimum objective of R<sub>agg</sub>(U) (a lower bound) reaches U, the heuristic solution of value
U is optimal, and its k paths are fixed to the k paths of the model. A small restricted-master ILP over candidate paths
may improve U; its solutions are used only if the model itself evaluates them as feasible (all constraints, e.g. with
partial coverage, which R<sub>agg</sub> drops), and the trusted edges of the improved U give more safe sequences. Exact.

- `"optimize_with_given_weights_safety"` (default `None`: on iff the plain greedy decomposition into the k heaviest
  paths has a positive objective, and, without the flow trust of Section 2.5j, the edges it trusts as in Section 2.5d are
  at most half of the edges; `True` / `False` force it). It needs U (Section 2.5d), no given weights, and not `"optimize_with_safety_as_subpath_constraints"`.
- `"given_weights_safety_time_limit"` (default `30`, seconds): its budget, at most a quarter of the solver time limit;
  its time is subtracted from the time limit of the solver.
- `"given_weights_safety_min_size"` (default `100` for `kLeastAbsErrors`, `0` otherwise): skipped when the model graph
  has fewer than this many edges times k (such models are solved in milliseconds).
- `"given_weights_safety_deferral_time"` (default `5` seconds with the flow trust of Section 2.5j; without it, `2` seconds for
  `kLeastSquares`, and for `kLeastAbsErrors` with Gurobi, and `0` = off for `kLeastAbsErrors` with HiGHS): the model is first solved without
  R<sub>agg</sub> for at most this time (and at most 10% of the time limit); only if that does not solve it, it is rebuilt
  with R<sub>agg</sub> within the remaining time (the time limit minus the first solve and the rebuilding), with the
  incumbent as U (if smaller), as heuristic solution and as MIP start. The incumbent is evaluated with the objective of
  the model on its paths and weights (for the piecewise-linear approximation of kLeastSquares with HiGHS: the
  least-squares objective, which is at least the piecewise-linear one, so still an upper bound). The outcome is in
  `solve_statistics["given_weights_safety_deferral"]`.

The decision is in `solve_statistics["given_weights_safety"]`, the outcome in `"given_weights_safety_status"`,
`"given_weights_safety_num_safe_paths"`, `"given_weights_safety_certified"`, `"given_weights_safety_upper_bound"`,
`"given_weights_safety_lower_bound"` and `"given_weights_safety_time"`; the safe paths (edges of the input graph) in the
attribute `given_weights_safety_paths` of the model. In a research version (1 thread, 60 s), kLeastAbsErrors on 40 DAGs
solved 29 instead of 21 instances with HiGHS (1.20&times;) and 36 instead of 32 with Gurobi; kLeastSquares 238 instead
of 229 (HiGHS) and 244 instead of 238 (Gurobi) of 348 DAGs, at a geometric-mean cost of 0.78&times; on easy graphs. The
size gate gave 1.34&times; / 1.17&times; on 146 kLeastAbsErrors graphs, and the deferral 8.5&times; with Gurobi on
graphs solved in 0.1 s by the plain ILP (with HiGHS it lost an instance, hence off there for kLeastAbsErrors). On 89
kLeastSquares instances (HiGHS, 60 s), R<sub>agg</sub> up front solved 4 more instances but made the easy and medium
ones 5&ndash;12 s slower (geometric mean 0.85&times;), hence the deferral there with every solver. It is not applied to
kMinPathError (2.5&ndash;3.6&times; slower there).

### 2.5h Exact small-k loss dynamic programs (kLeastAbsErrors, kLeastSquares on DAGs)

Read by `kLeastAbsErrors` and `kLeastSquares` (`flowpaths/utils/smallkloss.py`, `flowpaths/utils/smallklossdispatch.py`),
before the zero-error certificate (Section 2.5e) and before any (M)ILP is built. For one or two paths, the optimum is
computed by exact dynamic programs on the DAG instead of the (M)ILP:

- `kLeastAbsErrors`, k = 1 or 2: an optimal weight lies among the breakpoints of the absolute errors (for k = 2, the
  pairs of them and their differences); for each candidate (pair of) weight(s), a shortest path (a shortest path in the
  synchronized product of the DAG with itself, for two paths) gives the best path(s). Candidate pairs are pruned with a
  lower bound from single paths (convexity) and the edges on every source-to-sink path; the weakly connected components
  are split for k = 2.
- `kLeastSquares`, k = 1, exact objective (Gurobi): for each number L of counted edges, a longest path by the sum B of
  the flow values; the best weight of such a path is the rounded mean B / L. Only with error scaling factors 0 or 1.
- k = 1 with subpath constraints that are contiguous paths of edges (after the gap filling, Section 2.1) of full
  coverage by count: the DAG is reduced to the edges lying on some source-to-sink path through every constraint edge
  (two longest-path passes counting constraint edges); the one-path programs above run on it, with
  `subpath_constraints_min_weight` as lower bound of the weight. If no path contains every constraint, the model is
  proven infeasible (`solve()` returns `False`, `solver.get_model_status()` is `"kInfeasible"`).
- `kLeastAbsErrors`, k = 2, integer weights, with such constraints: two constraints that cannot lie on one path must lie
  on different paths, so their conflict graph must be bipartite (otherwise the model is infeasible). For each of its
  2-colorings up to swapping the paths (at most 64; more: the usual model), each path is restricted to the reduced DAG
  of its constraints and the two-path program runs on the product of the two restricted DAGs, with the minimum weight
  as lower bound of the weights of the constrained paths.

Exact arithmetic (integers or fractions) throughout. The solution is installed as the optimal solution of the model:
`solve()`, `get_solution()`, `get_objective_value()`, `is_valid_solution()` and `solver.get_model_status()` (`"kOptimal"`)
work as usual. No (M)ILP exists, so the dictionaries of variables keyed by edges (`edge_vars`, `pi_vars`, ...) are empty
dicts (as with the zero-error certificate); use `get_solution()`.

- `"optimize_with_smallk_loss_dp"` (default `None`): `None` applies it in the measured regime: integer weights,
  integral flow values and error scaling factors in {0, 1} on the edges that are not ignored, no given weights, and
  `kLeastAbsErrors` with k &le; 2 or `kLeastSquares` with k = 1 and the exact objective; with subpath constraints only
  contiguous constraints of full coverage by count with the default minimum weight, and k = 1, or k = 2
  (`kLeastAbsErrors`) with no ignored edges, error scaling 1, at most 128 edges / nodes, 16 constraints and 32
  distinct positive flow values, which rule out a zero-error explanation (the zero-error certificate, Section 2.5e, is
  fast on those). `True`
  applies it whenever it is supported (also float weights, fractional flow values, other error scaling factors for
  `kLeastAbsErrors`, any minimum weight); `False` never.
- `"smallk_loss_dp_time_limit"` (default `5`, seconds; at most 10% of the solver time limit): if the dynamic program
  does not finish in time, or exceeds its memory limits, the usual model is built.

It is not applied (the usual model is built) with additional edges / starts / ends, `cover_every_edge`, trusted edges
(other than the edges of the subpath constraints), `objective_upper_bound` (e.g. from
[NumPathsOptimization](numpathsoptimization.md) for k &ge; 2), an objective cutoff, an explicitly requested
`optimize_with_heuristic_mip_start`, solver options other than the common valid ones, or subclasses of the two models.
The decision, the outcome (`"optimal"`, `"ineligible"`, `"fallback"`, `"skipped"`), the algorithm and its statistics are
in `solve_statistics["smallk_loss_dp"]`; `kLeastSquares` also sets `solve_statistics["least_squares_method"]` to
`"one_path_length_dp"`. In a research version (1 thread, natural k = width, held-out RNA graphs), the eligible instances
took 3.48 &rarr; 0.65 s with HiGHS (5.35&times;) and 4.50 &rarr; 1.00 s with Gurobi (4.51&times;), all with the same optimum;
with one constrained path (100 RNA graphs with reads, 48 feasible, 52 infeasible, same outcomes), the feasible ones
were 10.4&times; (HiGHS), 7.5&times; (Gurobi, kLeastAbsErrors) and 26.5&times; (Gurobi, kLeastSquares) faster; with two
constrained paths (80 RNA graphs with reads, same outcomes), 14.3 &rarr; 7.8 s (HiGHS, 1.83&times;) and 11.0 &rarr;
6.5 s (Gurobi, 1.70&times;).

### 2.5i Sparse upper bound (kLeastSquares on DAGs)

`kLeastSquares` can build a feasible solution from the output of [SparseFlowDecomp](sparse-least-squares.md) before the
(M)ILP is solved (`flowpaths/utils/sparseupperbound.py`): SparseFlowDecomp is run on the graph of the model (with the
error scaling, and without the ignored edges), k of its paths are selected (three selection rules), the paths of the
greedy heuristics of Section 2.5d are added as further candidates, and the weights are re-fitted by least squares
within the weight bounds (integers for integer weights). The coverage of the subpath constraints is repaired, and the
solution is evaluated by the model itself; if no feasible solution is obtained (or with given weights), nothing is
used. Its least-squares objective U is an upper bound on the optimum.

- `"optimize_with_sparse_upper_bound"` (`kLeastSquares`; default `None`: all the uses below with HiGHS, and only
  `"objective_bound"` with Gurobi, if the flow trust of Section 2.5j is on): `True` for all the uses below, a list of
  them, or `False`. With HiGHS it made the held-out kLS instances 1.7&times; faster and never worse in the true objective.
  With Gurobi it was 1.1&times; faster on average without the flow trust, but slower on many single instances; with the
  flow trust, the smaller U trusts many more edges.
    - `"objective_bound"`: U joins the upper bounds of the objective-bound trusted edges (Section 2.5d), and through
      them the bound of R<sub>agg</sub> (Section 2.5g).
    - `"given_weights_safety"`: the solution is the heuristic solution of R<sub>agg</sub> when it is the better one.
    - `"mip_start"`: the solution (or a better heuristic one) is the MIP start of the first solve.
    - `"cutoff"`: objective cutoff U of the solver (a row on the piecewise-linear objective with HiGHS, the parameter
      `Cutoff` with Gurobi). If the solver then reports the model infeasible, which a valid bound never causes, the
      model is solved again without the option (`solve_statistics["sparse_upper_bound_cutoff_fallback"]`).
    - `"final_solution"` (piecewise-linear approximation only): the solver minimizes the approximation, so the solution
      it returns need not be the best known one in the least-squares objective. The model returns the best of: that
      solution, its paths with the weights re-fitted by least squares, and the best heuristic solution
      (`solve_statistics["sparse_upper_bound_final_solution"]` is then `"solver_refit"` or `"heuristic"`, and
      `"solver_solution_true_objective_value"` is the objective of the solver's solution).

The exact MIQP (Gurobi) keeps its optimum. With the piecewise-linear approximation (HiGHS), U is a true squared error
and the approximation is a lower bound of it, so every use above is valid, and the optimum of the approximation
(`"pwl_objective_value"`) is unchanged; the breakpoints of the approximation are never derived from U. The returned
solution can differ, as with any option that changes the search of the solver; with `"final_solution"` its
least-squares objective is at most U. Statistics: `"sparse_upper_bound"` (U), `"sparse_upper_bound_time"`,
`"sparse_upper_bound_variant"`, `"sparse_upper_bound_uses"`, `"sparse_upper_bound_mip_start"`.

On 45 held-out kLeastSquares instances (RNA graphs, k = width, 1 thread, 60 s), U took 0.03 s (median; at most
0.13 s) and was 1.004&times; the optimum (median; at worst 1.37&times;; equal on 15 of 39), against 1.24&times; (median, on
the development half) for the heuristics of Section 2.5d. With HiGHS, 38 instead of 37 instances were solved, in a
shifted geometric mean of 4.47 s instead of 7.49 s (1.68&times;); the returned solution was never worse in the
least-squares objective, better on 29 of 37, and equal to the exact optimum on 31 of 36 instead of 8 of 35. With Gurobi,
40 instead of 39 were solved, with the same optimum on all 39, in 4.11 s instead of 4.62 s (1.12&times;). On the
development half the MIP start alone gave 1.62&times;, the cutoff alone 1.18&times;, the objective bound alone 1.13&times; and
the bound of R<sub>agg</sub> alone 1.06&times; (HiGHS).

### 2.5j Flow trust (error models)

Read by `kLeastAbsErrors`, `kLeastSquares`, `kLeastAbsErrorsCycles` and `kLeastSquaresCycles`
(`flowpaths/utils/flowtrust.py`). The flow explained by k weighted paths (walks) is a flow of the graph, integral if the
weights are integers. So every optimal solution explains a flow whose error is at most U, the upper bound of Section 2.5d,
and what all these flows have in common holds in every optimal solution, for every k:

- an edge e is **trusted** if every flow without e has error more than U (that is, the nearest flow without e is farther
  than U). This contains the edges of Section 2.5d, for which already the error of e alone exceeds U;
- the flow explained on e is in the **interval** of the values of e in the flows of error at most U;
- if the best heuristic solution has the same error as the nearest flow, it is optimal (**certificate**).

The nearest flow is a convex minimum-cost flow. It is computed once, and then for every edge the cheapest flow with less
(more) flow on the edge is found by shortest paths in the residual network, stopping as soon as U is exceeded (a few
milliseconds for the graph of a gene). All computations are on exact integers, without a solver, so no edge is trusted
because of rounding. In `kLeastSquares` with HiGHS the flows are compared with the tangents that the model minimizes, not
with the squares, so that the optimum of the piecewise-linear approximation is unchanged.

- `"optimize_with_flow_trusted_edges"` (default `None`: on): the trusted edges are added to those of the safety
  optimizations.
- `"optimize_with_flow_trusted_paths"` (default `True`; DAGs, with the previous option): the maximal paths P such that in every flow
  of error at most U more flow enters P by its first edge than leaves it before its last edge. P is then in a path of
  every optimal solution, and joins the safe lists. (For exact flows, these are the flow-safe paths of `kFlowDecomp`.)
- `"optimize_with_flow_intervals"` (default `None`, as the first option): the intervals bound the products of weights and edge variables, the
  errors and the residuals, and, in graphs with cycles and with integer weights, the number of times that a walk can use
  an edge (not with trusted edges given by the user, which a walk of weight 0 can cover).
- `"optimize_with_nearest_flow_certificate"` (DAGs; default `None`: on, unless `"optimize_with_exact_flow_certificate"`,
  Section 2.5e, is `False`): the certificate; no (M)ILP is then built. In
  `kLeastSquares` with HiGHS it is about the squares, so the solution is then optimal for the squares, and
  `solve_statistics["approximate"]` is `False`.
- `"flow_trust_time_limit"` (default `2`, seconds, but at most 5% of the solver time limit): the time limit of each of
  the steps (nearest flow, trusted edges, intervals). What was proven in time is used.

They need an upper bound U, so they are off when Section 2.5d is (given weights, `cover_every_edge`, or no feasible
heuristic solution and no `objective_upper_bound`). Ignored edges, additional starts, ends and edges are flow without a cost; subpath
(subset) constraints, error scaling, node weights, float weights and the unitig contraction are supported.
Statistics: `"nearest_flow_objective"` (a lower bound on the objective for every k), `"nearest_flow_time"`, `"flow_trusted_edges"`,
`"flow_trust_time"`, `"nearest_flow_certificate"`. The intervals are in the attribute `flow_intervals` of the model.

Held-out benchmark (instances never used in the development; 1 thread, 60 s, tolerance 1e-6, HiGHS 1.16.1 and Gurobi 13.0.3;
solved instances without &rarr; with the flow trust, and speed-up of the shifted geometric mean of the times, on all
instances and on those that take at least 1 s with one of the two versions):

| model | n | HiGHS solved | speed-up | Gurobi solved | speed-up |
|---|---:|---:|---:|---:|---:|
| `kLeastAbsErrors` | 509 | 495 &rarr; 504 | 2.95&times; (5.60&times;) | 505 &rarr; 506 | 2.59&times; (5.11&times;) |
| `kLeastSquares` | 509 | 484 &rarr; 498 | 2.21&times; (4.80&times;) | 489 &rarr; 500 | 2.94&times; (6.21&times;) |
| `kLeastAbsErrorsCycles` | 206 | 184 &rarr; 185 | 1.16&times; (1.19&times;) | 189 &rarr; 188 | 1.02&times; (1.01&times;) |
| `kLeastSquaresCycles` | 206 | 93 &rarr; 101 | 1.26&times; (1.28&times;) | 71 &rarr; 80 | 1.25&times; (1.30&times;) |

All optimal objective values agree. In graphs with cycles the heuristic bound U is often far above the optimum, and the gain
is smaller; in `kLeastAbsErrorsCycles` with Gurobi it is within the noise.

### 2.5k Local search for the upper bound (kLeastAbsErrors, kLeastSquares)

Read by `kLeastAbsErrors` and `kLeastSquares` (`flowpaths/utils/losslocalsearch.py`), and by `kLeastAbsErrorsCycles` and `kLeastSquaresCycles` (see the end of this section). The closer the upper bound U of Section 2.5d is to the optimum, the more edges
and paths the flow trust (Section 2.5j) proves to be in every optimal solution. The model is first solved for a short time. If this
does not finish, a local search improves the best known solution, and the model is rebuilt with it, as U and as a start for the solver.

One move of the search takes one path out, and puts in the best path with the best weight for the flow that the other paths do not explain.
For a given weight the best path is a shortest path in the graph, and for `kLeastAbsErrors` the best weight is one of the values of this
remaining flow, so this pair is found exactly (if there are at most 256 such values; otherwise 256 of them are tried). (For `kLeastSquares`, the best weight for a path is a weighted mean of these values. So the weight is replaced by
this mean, and the path by the best one for the new weight, as long as this is better.) If no single path can be improved, two paths exchange the segments between two common nodes, or
one gives weight to the other. If this does not help either, two or three paths are taken out, and put back one by one, first with random weights.
The search stops when it finds nothing better for a while. The model evaluates the solution itself, so the search cannot change the
optimum.

With subpath constraints (also with a coverage below 1, or by length), every solution of the search satisfies them. If a path is the only one that covers some constraints, the path that replaces it must
cover them, too: it is a shortest path among those that contain the edges needed for this. With a coverage below 1, these edges are a random choice that suffices.

- `"optimize_with_loss_local_search"` (default `None`: on in the mode `"extended"`, thus always with HiGHS, and off in the mode `"auto"` with CP-SAT and Gurobi, see Section 2.0). It is not used with additional edges, `cover_every_edge`, external safe
  paths, given weights or `trusted_edges_for_safety` given by the user, nor with subpath constraints if the graph has more than 4000 edges. With it, the given-weights safety R<sub>agg</sub> (Section 2.5g) is off unless it is `True`.
- `"loss_local_search_start_time"` (default `1.0` in `kLeastAbsErrors`; in `kLeastSquares` `2.0`, and `5.0` with HiGHS; seconds): the time of the first solve.
- `"loss_local_search_time_limit"` (default `2.0`, seconds): the longest time of the search.
- `"loss_local_search_refutation"` (default `None`: on with CP-SAT, and with Gurobi in `kLeastSquares`; only with integer weights, flow values and
  scaling factors, and not in `kLeastSquares` with HiGHS): the rebuilt model only has the solutions of value at most U &minus; 1, where U is the value of the best
  known solution. If it has none, the known solution is optimal. Otherwise the solver finds the best one. If the solver stops at its time limit without a
  solution, the known one is the incumbent. This idea is known as destructive improvement (Klein and Scholl, 1999).

Both times are at most 10% of the solver time limit. The decision is in `solve_statistics["loss_local_search_decision"]`, the outcome in
`solve_statistics["loss_local_search"]`: among others, the objective values before and after the search (`"search_start_objective"`,
`"search_objective"`) and its time.

Held-out benchmark of `kLeastAbsErrors` (the mode `"auto"` &rarr; with the local search added, CP-SAT, 1 thread; all optimal objective values agree): on 60 hard splice graphs (300 s) it
solved 42 instead of 38, 2.9&times; faster; on 509 mostly easy instances (60 s) 502 instead of 501, 1.05&times; faster (1.25&times; on those that take
at least 1 s). With 4 threads, 502 in both cases (1.02&times;). With Gurobi (89 instances, 60 s) 86 in both cases, 1.2&times; faster; with
HiGHS 84 instead of 79.

Held-out benchmark of the refutation (the mode `"extended"` without &rarr; with it, 1 thread, integer weights; all optimal objective values agree): on 60 other
hard splice graphs (300 s), `kLeastAbsErrors` with CP-SAT solved 50 instead of 47 (1.4&times; faster), `kLeastSquares` with CP-SAT 47 instead of 45 (1.4&times;) and with
Gurobi 47 instead of 43 (1.55&times;). On 509 mostly easy instances (60 s): 505 instead of 503 (1.10&times;), 503 instead of 501 (1.02&times;) and 503 instead of 501 (1.07&times;).

Held-out benchmark of `kLeastSquares` (the mode `"extended"` without &rarr; with the local search, 1 thread, integer weights): on 60 hard splice graphs
(300 s), CP-SAT (`exact=True`) solved 40 instead of 24 (2.3&times; faster), Gurobi 37 instead of 32 (1.6&times;), and HiGHS 38 instead of 30 (1.7&times;). On 509 mostly easy
instances (60 s), CP-SAT and Gurobi solved 501 instead of 498 (1.07&times; and 1.06&times;), and HiGHS 497 in both cases (1.02&times;); HiGHS with real weights 495
instead of 493 (1.02&times;). The optimal values agree.

Held-out benchmark with subpath constraints (the mode `"extended"` without &rarr; with the local search, 1 thread, integer weights; one constraint of 4 consecutive edges from every true path; 60 hard
splice graphs, 300 s):

| Model | Solver | Solved | Faster |
|---|---|---|---|
| `kLeastAbsErrors` | CP-SAT | 46 &rarr; 54 | 3.5&times; |
| `kLeastAbsErrors` | Gurobi | 50 &rarr; 53 | 1.5&times; |
| `kLeastAbsErrors` | HiGHS | 40 &rarr; 46 | 2.0&times; |
| `kLeastSquares` | CP-SAT | 32 &rarr; 46 | 4.6&times; |
| `kLeastSquares` | Gurobi | 40 &rarr; 49 | 2.0&times; |
| `kLeastSquares` | HiGHS | 39 &rarr; 44 | 2.0&times; |

With coverage 0.75 and CP-SAT, `kLeastAbsErrors` solved 50 instead of 33 (3.9&times;) and `kLeastSquares` 44 instead of 21 (3.5&times;). The optimal values agree (for `kLeastSquares` with HiGHS, up to
its piecewise-linear approximation).

Held-out benchmark of the mode `"auto"` (without &rarr; with the local search added; 1 thread, integer weights; all optimal objective values agree): on 56 other hard splice graphs (300 s),
`kLeastAbsErrors` with CP-SAT solved 41 instead of 35 (3.5&times; faster) and with Gurobi 41 instead of 37 (1.5&times;), `kLeastSquares` with CP-SAT 39 instead of 26 (3.7&times;) and with Gurobi 39 instead
of 25 (2.2&times;). On 509 mostly easy instances (60 s), in the same order: 506 instead of 503 (1.20&times;), 506 in both cases (1.02&times;), 503 instead of 498 (1.12&times;) and 503 instead of 497 (1.17&times;).

`kLeastSquares` with integer weights, HiGHS (the default solver before) &rarr; CP-SAT with the local search, 509 mostly easy instances (60 s): 503 instead of 499 with 1 thread (1.5&times; faster), 503 instead of 500 with 4 threads
(1.4&times;); `kLeastSquaresCycles`, without a local search for CP-SAT, 206 instances: 101 instead of 95 (1.2&times;) and 108 instead of 90 (1.4&times;), but some instances were solved only with HiGHS (12 and 9). The solutions of HiGHS, which minimizes an
approximation, were not optimal on 17 of 499 and on 48 of 83 instances (at most 6.6% above the optimum).

**Graphs with cycles.** `kLeastAbsErrorsCycles` and `kLeastSquaresCycles` have the same options, with a search on walks (`flowpaths/utils/walklocalsearch.py`). A walk is stored as
the numbers of its traversals of the edges. The search changes them only by cycles in which every arc is one traversal more or one less of an edge, so the result is again a walk, if its edges
are connected. For a fixed weight, the cost is convex in these numbers, so a walk is the best one if there is no such cycle of negative cost; the search finds these cycles with
the algorithm of Bellman and Ford. The moves are:

- a cycle for one walk, or for two walks together (one gets what the other one loses, or both change in the same way);
- another weight for a walk, or weight that goes from one walk to another;
- a walk is taken out, and the best walk found for one of several weights is put in;
- if nothing helps, two or three walks are taken out, and put back one by one.

If the edges of a walk are not connected after a move, the separate parts are left out, or connected by a detour. Every walk respects the upper bounds of Section 3 on the number of traversals, and the
walks together satisfy the subset constraints. The search also stops if it found nothing better for some time. It is not used with trusted edges given by the user or additional edges.

By default, the search is only on in the mode `"extended"` (Section 2.0), and in `kLeastAbsErrorsCycles` only with CP-SAT, because there was no clear gain otherwise. The refutation is
on with CP-SAT, and with Gurobi in `kLeastSquaresCycles`. Without the search the refutation does not help, because the known solutions are too far from the optimum.

Held-out benchmark on 206 graphs with cycles (the mode `"auto"` without &rarr; with the local search added, 1 thread, 60 s, integer weights; all optimal objective values agree): `kLeastSquaresCycles` with CP-SAT solved 169 instead of 108
(3.0&times; faster), and with Gurobi 144 instead of 82 (2.6&times;). `kLeastAbsErrorsCycles` with CP-SAT solved 187 in both cases (1.00&times;).

### 2.5l Local search for the upper bound (kMinPathError)

Read by `kMinPathError` (`flowpaths/utils/slacksearch.py`), and by `kMinPathErrorCycles` (see the end of this section). The model is first solved for a short time. If this does not finish, a local search improves the best
known solution, of value U, and then the solver only looks for better ones:

- With integer weights, only for the solutions of value at most U &minus; 1 (the slacks are integers, too). If there are none, the known solution is optimal.
- With real weights, only for the solutions of value at most U (plus a tolerance), and the known one is the start of the solver.

For fixed paths, the best weights and slacks are the optimum of a small linear program. The paths come from the local search of `kLeastAbsErrors` (Section 2.5k), where every
edge has a factor that changes during the search: it is multiplied by 3 if the edge has flow but is on no path, and by 1.5 if the edge determines the slacks (its inequality is tight in the
linear program). Subpath constraints are handled as there. The search does not change the optimum.

- `"optimize_with_slack_local_search"` (default `None`: on in the mode `"extended"`, Section 2.0, with CP-SAT, and with HiGHS for real weights). With 4 threads
  it was not faster. Gurobi
  finds good solutions quickly by itself; with it, the search was not faster. It is not used with additional edges, path length factors, external safe paths, given
  weights, or an objective cutoff, nor with subpath constraints if the graph has more than 4000 edges.
- `"slack_local_search_start_time"` (default `1.0`, seconds): the time of the first solve.
- `"slack_local_search_time_limit"` (default `0.5`, seconds): the time of the search.

Both times are at most 10% of the solver time limit. The decision is in `solve_statistics["slack_local_search_decision"]`, the outcome in `solve_statistics["slack_local_search"]`.

Held-out benchmark (the mode `"extended"` without &rarr; with the search, 1 thread; all optimal objective values agree): on 60 hard splice graphs (300 s), CP-SAT with integer weights solved 57 in
both cases, 1.5&times; faster (2.1&times; on those that take at least 10 s), CP-SAT with real weights 59 instead of 58, 1.6&times; faster (2.6&times;), and HiGHS with real weights 54 instead
of 53, 1.4&times; faster (1.7&times;). On 509 mostly easy instances (60 s) there is little change: 1.02&times;, 1.04&times; and 0.97&times;.

Added to the mode `"auto"`, with CP-SAT and 1 thread, on 56 other hard splice graphs (300 s): 52 in both cases, 1.3&times; faster (integer weights), and 53 instead of 51, 1.45&times; faster (real weights); on the 509
instances 0.99&times; and 1.00&times;. With 4 threads, on 120 hard graphs (60 s), 106 instead of 107, 0.97&times;.

With subpath constraints (one constraint of 4 consecutive edges from every true path; 60 hard splice graphs, 300 s) the gain is smaller: CP-SAT with integer weights 58 in both cases, 1.18&times; faster
(1.26&times; with coverage 0.75), with real weights 58 in both cases, 1.22&times; faster, and HiGHS with real weights 56 instead of 54, 1.16&times; faster.

**Graphs with cycles.** `kMinPathErrorCycles` has the same options, with the walks from the search of Section 2.5k. The linear program then counts how many times a walk traverses an edge.
There are three differences. The search starts at once (`"slack_local_search_start_time"` is `0`), from a cover of the edges by k walks, which is a minimum flow in the graph of the strongly connected
components. It stops when it finds nothing better for a while (`"slack_local_search_time_limit"` is `1.0`). And the solver gets the known solution only as a start, also with integer weights: this was
faster than to look only for better solutions.

By default, the search is only on with CP-SAT and integer weights in the mode `"extended"`, because it was not clearly faster on graphs that were not used during its development: on 206 graphs (without &rarr; with the search, 1 thread,
60 s; all optimal objective values agree), CP-SAT with integer weights solved 195 instead of 194 (0.95&times;, but 1.4&times; on those that take 1 to 5 s), and HiGHS with real weights 194 instead of 192 (1.01&times;; 1.3&times; from 5 s).

### 2.5m Conditional anchors (kLeastAbsErrors, kLeastSquares, also on graphs with cycles)

Read by `kLeastAbsErrors`, `kLeastSquares`, `kLeastAbsErrorsCycles` and `kLeastSquaresCycles` (`flowpaths/utils/conditionalanchors.py`). The safety optimizations fix safe sequences that no path can combine to different paths of the model, which removes most
of the symmetry between the k paths. This needs edges that are proven to be in every optimal solution. The remaining paths can still be exchanged. For an edge that is not proven, but shares no path with the fixed sequences, one of these paths is
chosen: *if* some path uses the edge, then so does the chosen one. This holds for several edges at once, with different chosen paths, if no path can combine two of these edges. Every solution satisfies these inequalities after its paths are
reordered, so the optimum does not change. The proof is in the module; it is the same for walks.

- `"optimize_with_conditional_anchors"` (default `None`: in the mode `"extended"`, Section 2.0, on in `kLeastAbsErrors` and `kLeastSquaresCycles` with CP-SAT and Gurobi, and in `kLeastSquares` with CP-SAT; `True` or `False`). It is not used with given weights,
  empty paths, or the lexicographic order of the paths. `solve_statistics["conditional_anchors"]` is the number of these edges.

Held-out benchmark (without &rarr; with the anchors, both with the local search, 1 thread, 60 s, integer weights; all optimal objective values agree):

| Model | Solver | Graphs | Solved | Faster |
|---|---|---|---|---|
| `kLeastAbsErrors` | CP-SAT | 120 hard splice graphs | 105 &rarr; 114 | 1.21&times; |
| `kLeastAbsErrors` | Gurobi | the same | 107 &rarr; 107 | 1.10&times; |
| `kLeastSquares` | CP-SAT | the same | 99 &rarr; 110 | 1.17&times; |
| `kLeastSquaresCycles` | CP-SAT | 206 graphs with cycles | 169 &rarr; 177 | 1.17&times; |
| `kLeastSquaresCycles` | Gurobi | the same | 144 &rarr; 154 | 1.34&times; |

### 2.6 Internal keys

The models also pass the following keys to their parent classes, or to the models they solve internally: `"trusted_edges_for_safety"`, `"external_safe_paths"`, `"external_solution_paths"`, `"allow_empty_paths"`, `"allow_empty_walks"`, `"given_weights"`, `"lowerbound_k"`, `"path_cover_mip_start_paths"`, `"no_solution_with_fewer_paths"` (set by the searches over k of `MinFlowDecomp`, `MinInexactFlowDecomp` and `MinFlowDecompCycles`, see Section 2.1b), `"objective_upper_bound_source"`, `"objective_cutoff"` (set by NumPathsOptimization; passed to the solver of the models with `supports_objective_cutoff`) `"objective_upper_bound_solution"` (the incumbent passed by the deferral of Section 2.5g) and `"sparse_upper_bound_solution"` (the solution of Section 2.5i, passed to the model rebuilt by that deferral). You need them only when implementing your own models on top of [AbstractPathModelDAG](abstract-path-model.md) or [AbstractWalkModelDiGraph](abstract-walk-model.md); see their documentation.

## 3. The number of traversals of an edge by a walk (graphs with cycles)

The models for graphs with cycles need an upper bound on the number of times a walk traverses each edge.

**Integer weights.** In an exact decomposition, a walk traverses an edge at most as many times as the flow value of the
edge. In the models that minimize an error, a walk can need more traversals than any flow value: if several cycles share
an edge, the traversals needed by each of them add up. The bounds are sums over the strongly connected component of the
edge, and some optimal solution satisfies them (proofs in `flowpaths/utils/walkmultiplicity.py`), so the models are exact.
(In versions up to 0.4.0 the bound was the largest flow value reachable from and to the edge, which could exclude all the
optimal solutions.) The exception is `kMinPathErrorCycles` with an error scaling factor strictly between 0 and 1: there a
walk whose slack is only a little larger than its scaled weight can need arbitrarily many traversals, and such solutions
are found only within the bounds.

**Float weights (`weight_type=float`, or `"auto"` with fractional input values).** A walk of weight `w` traverses an edge at most (flow value) / `w` times, so these bounds are divided by the smallest walk weight considered: by default, the minimum between 1 and the smallest positive flow value of an edge that is not ignored. On integer-valued flows this gives bounds at least as large as with integer weights, and on fractional flows the bounds do not depend on the scale of the flow values. If you expect walks of smaller weight to traverse cycles many times, set this value with the optimization option `"walk_multiplicity_min_weight"` (float > 0); smaller values give larger models.

In `kMinPathErrorCycles` with float weights (its default) the slacks can also be arbitrarily small, so that more traversals can always
give a smaller objective value. There the bounds are part of the definition of the problem: they are the largest flow
value reachable from and to the edge, divided by the smallest walk weight considered.

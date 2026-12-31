# Changelog

## Unreleased

- The local searches of `kLeastAbsErrors` and `kLeastSquares` are now also on in the mode `"auto"` (the default) with CP-SAT and Gurobi, and that of `kMinPathError` with CP-SAT and one thread.
  On hard graphs, `kLeastAbsErrors` and `kLeastSquares` are 1.5&times; to 3.7&times; faster, and `kMinPathError` 1.3&times; to 1.45&times;. The optimal values are the same.
- **`kLeastSquares` and `kLeastSquaresCycles`: with integer flow values, the weights are now integers by default** (`weight_type="auto"`), as in most other models. The minimum error is slightly larger than with
  real weights (0.05% in the median of 495 graphs). **For the previous behaviour, pass `weight_type=float`.** See [Weight type](docs/weight-type.md).
- `kLeastSquares` and `kLeastSquaresCycles` with integer weights and integer flow values: the default solver is now CP-SAT, which is exact, instead of HiGHS, which minimizes an approximation.
  `exact=False`, `least_squares_breakpoints`, or `solver_options={"external_solver": "highs"}` give the approximation.
- `kLeastAbsErrors` (CP-SAT) and `kLeastSquares` (CP-SAT, Gurobi) with integer weights: after the local search, the solver only looks for better solutions than the known one
  (`"loss_local_search_refutation"`). About 1.4&times; to 1.55&times; faster on hard graphs. See
  [the documentation](docs/solver-options-optimizations.md#25k-local-search-for-the-upper-bound-kleastabserrors-kleastsquares).
- `kMinPathError` (CP-SAT, and HiGHS with real weights): a local search for a good solution, and then the solver only looks for better ones
  (`"optimize_with_slack_local_search"`). About 1.4&times; to 1.6&times; faster on hard graphs. See
  [the documentation](docs/solver-options-optimizations.md#25l-local-search-for-the-upper-bound-kminpatherror).
- The local searches of `kLeastAbsErrors`, `kLeastSquares` and `kMinPathError` are now also used with subpath constraints, with full or partial coverage. On hard graphs with constraints,
  `kLeastAbsErrors` and `kLeastSquares` are about 1.5&times; to 4.6&times; faster, and `kMinPathError` about 1.2&times;.
- Graphs with cycles: a local search on walks in `kLeastSquaresCycles`, whose solution the solver then only has to improve or prove optimal. On 206 graphs (60 s) 3.0&times; faster with CP-SAT and 2.6&times; with Gurobi. See
  [the documentation](docs/solver-options-optimizations.md#25k-local-search-for-the-upper-bound-kleastabserrors-kleastsquares). In the mode `"extended"`, similar searches also in `kLeastAbsErrorsCycles` (CP-SAT) and `kMinPathErrorCycles`.
- **Conditional anchors** (`"optimize_with_conditional_anchors"`): inequalities that remove symmetries between the paths in `kLeastAbsErrors`, `kLeastSquares` and `kLeastSquaresCycles`; 1.1&times; to 1.3&times; faster on hard graphs. See
  [the documentation](docs/solver-options-optimizations.md#25m-conditional-anchors-kleastabserrors-kleastsquares-also-on-graphs-with-cycles).

### Fixed
- `kLeastAbsErrors` and `kLeastSquares` with `trusted_edges_for_safety`: the local search (0.6.1: with HiGHS, or in the mode `"extended"`) could return a solution that does not use these edges, or none,
  if no optimal solution uses them. It is now off if trusted edges are given.
- `kMinPathError` with a `length_attr` reported that there is no solution, or a solution that is not optimal, if the lengths of the edges are not integers. This also affected models without
  `path_length_factors`. With `path_length_factors`, such lengths need HiGHS (chosen automatically) or Gurobi.

## 0.6.1 (2026-12-30)

Replaces 0.6.0 (2026-12-29), which had everything below except the local search and the equal-flow splits.

### Changes in behaviour
- **The solver is chosen automatically (`"external_solver": "auto"`, the new default): CP-SAT (OR-Tools) for integer weights in
  almost all models, and for real weights in `kMinPathError`; HiGHS otherwise.** The table is in the page below. Another
  optimal solution can be returned. The choice and its reason are in `solve_statistics` (`external_solver`, `external_solver_reason`).
  Pass `solver_options={"external_solver": "highs"}` for the solver of the earlier versions. OR-Tools is a new dependency, installed where it
  has a package (not yet for Python 3.15; flowpaths then uses HiGHS).
- `kMinPathError` with real weights (its default) finds the paths with weights in steps of 0.01, and then the best real weights for these paths. The
  objective value can be larger than the optimum by at most `solve_statistics["objective_error_limit"]`; on 651 graphs it was equal, except on one.
  There are no steps with HiGHS or Gurobi.
- **The optimizations have two modes: `optimization_options={"mode": "auto"}` (the default) and `"extended"`.** With CP-SAT and Gurobi, `"auto"` is a
  small set of optimizations, and `"extended"` adds the others. This concerns mainly `MinFlowDecomp`; with HiGHS both modes are
  the same. **With Gurobi, pass `{"mode": "extended"}` for the optimizations of version 0.5.0; this is much faster for hard
  instances of `MinFlowDecomp`.** The optimal values are the same. See
  [the modes](docs/solver-options-optimizations.md#20-the-modes-auto-and-extended).

### New features
- CP-SAT as a further solver: `solver_options={"external_solver": "cpsat"}`. It is exact (no tolerances), and is used with integer weights; real
  weights in steps (`cpsat_real_step`) in `kMinPathError` and `kLeastAbsErrors`. See
  [The CP-SAT solver](docs/solver-options-optimizations.md#11-the-cp-sat-solver-and-the-automatic-choice-of-the-solver).
- `kLeastSquares` and `kLeastSquaresCycles` with `exact=True` do not need Gurobi any more if the weights and the flow values are integers: CP-SAT
  computes the squares exactly.
- `SolverWrapper.get_objective_bound()`: the bound on the optimum proven by the last solve, for every solver.

### New optimizations
- In the mode `"extended"` (thus on by default with HiGHS), for hard instances; both are exact:
  - `kLeastAbsErrors` and `kLeastSquares`: a local search finds a better solution if the model is not solved within a few seconds, and the model is rebuilt with it
    (`optimize_with_loss_local_search`). With it, the given-weights safety is off unless it is asked for. See
    [the local search](docs/solver-options-optimizations.md#25k-local-search-for-the-upper-bound-kleastabserrors-kleastsquares).
  - `MinFlowDecomp`: equal-flow splits (`optimize_with_equal_flow_splits`), for hard instances with integer weights: nodes whose entering and leaving
    edges have equal flow values are split, and the smaller graph is tried first. See
    [the options](docs/solver-options-optimizations.md#22-minimum-flow-decomposition-on-dags).
- The order rules on the path weights (`optimize_with_weight_order_rules`) are also on by default with CP-SAT, for the models on DAGs: 1.1x
  faster on 108 hard minimum flow decompositions, 1.2x on 50 with subpath constraints.

### Fixes
- `MinPathsMinDiscordantNodesCycles` raised "Model not solved" when it was created if the path cover for its lower bound reached the time limit.
  It now uses the lower bound 1, and the time of the path cover counts for `time_limit`.

## 0.5.0 (2026-12-27)

### Changes in behaviour
- **`weight_type="auto"` is the new default: integer weights for integer input values, real weights otherwise.** Before,
  the default was `float` in most models. The rule, the exceptions and its effects are in
  [Weight type](docs/weight-type.md). **To get the previous behaviour, pass `weight_type=float`.** In short:
  - The weights of the solutions are `int` instead of `float` if all flow values (that are not ignored), given weights
    and constraint minimum weights are integers. `5.0` and NumPy integers count as integers; the test is exact.
  - **Not in `kMinPathError(Cycles)` and `kLeastSquares(Cycles)`: there `"auto"` always means `float`, as before**, since
    integer weights are slower and give a larger error (measurements in the page above).
  - **The optimum can be worse than before**: the error of `kLeastAbsErrors(Cycles)` is sometimes larger, mainly with
    constraints or cycles, and `kMinDiscordantNodes(Cycles)` can have more discordant nodes.
  - **A flow decomposition with subpath constraints can become infeasible**: a path covering a constraint has weight at
    least 1 instead of 0.0001. The error message then suggests `weight_type=float`.
  - `MinPathsMinDiscordantNodes(Cycles)`: with the default `round_flow_values_to_int=True`, the weights are always
    integers; with a `flow_values_divisor` different from 1, `"auto"` always means `float`, as before.
  - `kInexactFlowDecomp`, `MinInexactFlowDecomp` and `MinFlowDecompCycles` (default `int` before): real weights if some
    value is fractional. For the inexact models this can give fewer paths, but can be slower; pass `weight_type=int` for the
    previous behaviour.
  - `MinErrorFlow`: the corrected flow is integral for integer values (the minimum error does not change).
    `MinGenSet`: an integer generating set for integer numbers, which can be larger.
  - `SparseFlowDecomp`: `"auto"` always means `float`, as before.
  - The class attribute `auto_weight_type_on_integer_data` of every model says what `"auto"` means for integer data.
- `solve_statistics` has the new keys `weight_type` (`"int"` or `"float"`, the type used) and `weight_type_reason`, from
  the construction of the model on. `model.weight_type` is always `int` or `float`.
- `optimize_with_given_weights_safety = None`: with the flow trust, this optimization runs only if a first solve of at most
  5 s without it does not finish (`given_weights_safety_deferral_time`), whatever the share of trusted edges.
- `optimize_with_sparse_upper_bound = None` in `kLeastSquares` with Gurobi: the bound is now computed, and used for the
  trusted edges only.
- `kLeastSquares` with HiGHS: if the certificate applies, the solution is optimal for the squares (not only for their
  piecewise-linear approximation), and `solve_statistics["approximate"]` is `False`.

### New features
- New class `MinFlowDecompSafePaths`: all maximal *safe paths* of the minimum flow decompositions of a DAG, i.e. the paths
  contained in some path of every decomposition into the minimum number of paths (or into at most a given `k` paths), as
  defined by Dias et al. (Bioinformatics 2023), with int or float weights, subpath constraints, flow values on nodes and
  ignored edges. On a time limit it returns only the paths proven to be safe. See
  [its page](docs/minimum-flow-decomposition-safe-paths.md).

### New optimizations
- Flow trust (`kLeastAbsErrors`, `kLeastSquares`, `kLeastAbsErrorsCycles`, `kLeastSquaresCycles`; exact, on by default):
  the flow explained by an optimal solution is at most as far from the flow values as the best known solution (U). What all these
  flows have in common holds in every optimal solution: edges that they all use (`optimize_with_flow_trusted_edges`),
  paths of positive excess in all of them (`optimize_with_flow_trusted_paths`, DAGs), and bounds on the flow of every edge
  (`optimize_with_flow_intervals`). If U is the distance to the nearest flow, the heuristic solution is returned as
  optimal, without an (M)ILP (`optimize_with_nearest_flow_certificate`, DAGs). It takes milliseconds, with exact
  arithmetic. On held-out instances (60 s) 2.2–3.0× faster on DAGs, 1.0–1.3× in graphs with cycles, with 35 (DAGs) and
  17 (cycles) more solved; no clear gain only in `kLeastAbsErrorsCycles` with Gurobi (1.02×). See [Solver options and optimizations](docs/solver-options-optimizations.md), Section 2.5j.
- Order rules on the path (walk) weights (`optimize_with_weight_order_rules`) in `kFlowDecomp`, `kInexactFlowDecomp`,
  `kFlowDecompCycles`, and the models minimizing the number of paths with them: the path of the (M)ILP that is fixed
  to contain a safe list is the heaviest one containing it, the paths without a fixed list are sorted by weight, and
  lower bounds on the weights follow. On by default with integer weights, with HiGHS and Gurobi (for graphs with
  cycles only with Gurobi). On 50 hard graphs with subpath constraints, `MinFlowDecomp` is 1.5x (HiGHS) and 2.4x
  (Gurobi) faster, on 108 without them 1.1x, with more instances solved; on 1,331 held-out instances, most of them
  easy, 1.03x and 1.10x. The optima do not change, but another optimal decomposition can be returned, with its paths
  in another order. Set the option to `False` if you add constraints to these models that treat their paths
  differently. The rules can be chosen with `weight_order_rules`. See [Section
  2.1b](docs/solver-options-optimizations.md#21b-order-rules-on-the-path-weights-flow-decomposition-models-integer-weights).
- `kMinPathError`: bounds on the number of solution paths through every edge (`optimize_with_path_count_bounds`, exact, on by
  default with HiGHS). With HiGHS and k = width, 1.31x faster on 200 hard instances (130 -> 141 solved within 60 s), and 1.11x on
  509 held-out ones, most of them easy (497 -> 502).

### Fixes
- With HiGHS, `MinFlowDecomp` could return one path too many, because HiGHS (1.15.1 and 1.16.1) reported a model with a solution as
  infeasible. The cause is one rule of its presolve, the aggregator, which is now off (`highs_presolve_aggregator` in
  `solver_options`). On hard graphs, minimum flow decomposition with subpath constraints is 1.5x faster without it, and without
  constraints 0.9x; the other models are about as fast as before.
- The weights returned by `get_solution()` always have the type of the weights: `kFlowDecomp` and `MinFlowDecomp` returned
  the greedy weights in the type of the flow values (e.g. `5.0` with `weight_type=int`),
  `MinInexactFlowDecomp` could return integers with `weight_type=float`, and
  `MinPathsMinDiscordantNodes(Cycles)` returned integer weights as floats.
- With Gurobi, an optimal solution that contradicts Gurobi's own bound is not returned any more: the model is solved again
  without presolve (`gurobi_inconsistent_optimum` in the solver wrapper). Gurobi 13.0.3 can return such a solution, with only
  a warning in its log.
- With HiGHS, `kLeastAbsErrorsCycles` with float weights raised an error on some flows without errors.
- `MinGenSet` accepts NumPy numbers (with HiGHS they raised an error).

## 0.4.1 (2026-12-26)

### Changes in behaviour
- `stDAG.get_width()` and `stDiGraph.get_width()` are now the minimum number of paths (walks) covering the edges of the
  graph, as documented. They also counted the edges of the global source and sink, unless these were passed in
  `edges_to_ignore`. The value can be smaller than before with additional starts / ends, and for a graph with nodes
  without edges; it is the same in all other cases. This applies also to `solve_statistics["graph_width"]`, to
  `G.graph["w"]` of the graphs read from files, and, with edge weights, to the default `additional_edges_lambda`. If
  there is nothing to cover the width is 0 (`stDAG.get_width()` with all the edges ignored was the width of the whole
  graph); then `MinPathCover` returns 1 path, and the default `k` (`k=None`) of the models without cycles is 1. In all
  other cases the default `k` and the lower bounds are unchanged. If you compute `k` with `get_width()` for a model with
  **node** weights, note that nodes without edges are not counted any more: use `k=None`, or add their number.

### Fixes
- **With weights on the nodes, `get_solution()` silently left out the paths (walks) consisting of a single node**, e.g. a
  transcript with a single exon, as if they were empty. The objective value was right, and `is_valid_solution()` was
  `True`. Affected: `kLeastAbsErrors`, `kLeastSquares`, `kMinPathError`, `kMinDiscordantNodes` and their versions with
  cycles, `kFlowDecompCycles`, `MinPathsMinDiscordantNodes(Cycles)`, `NumPathsOptimization` with these models, and
  `kFlowDecomp` with `remove_empty_paths=True`; not `MinFlowDecomp(Cycles)`. Such paths can appear for nodes without
  edges, and for nodes that are an additional start and end. Paths without nodes are still removed.
- `kLeastAbsErrorsCycles`, `kLeastSquaresCycles`, `kMinPathErrorCycles` and `kMinDiscordantNodesCycles` (and
  `MinPathsMinDiscordantNodesCycles`, and `NumPathsOptimization` with these models): **the objective value could be larger
  than the optimum**, with all solvers and in all earlier versions, on graphs in which cycles share nodes or edges. The
  number of times that a walk traverses an edge was limited to the largest flow value reachable from and to the edge, but
  the traversals needed by several cycles add up. `kMinDiscordantNodesCycles`, and the other models with subset
  constraints, could also be reported as infeasible. The new limits are sums over the strongly connected component, and
  some optimal solution with integer weights is proven to satisfy them (`flowpaths/utils/walkmultiplicity.py`); for
  `kMinPathErrorCycles` this holds for error scaling factors 0 and 1. With float weights the limits are never smaller than
  before, so the objective value cannot increase; walks of weight smaller than `walk_multiplicity_min_weight` remain
  restricted, as documented. `kMinPathErrorCycles` with float weights (its default) is **unchanged**: there more
  traversals can always give smaller slacks, so the limit is part of the definition of the problem. The bounds on the flow explained by a walk are now linear in the flow values (except in
  `kMinPathErrorCycles` where a walk can be needed for its slack). `kFlowDecompCycles` and `MinFlowDecompCycles` are not
  affected.
- `kMinDiscordantNodesCycles` (and `MinPathsMinDiscordantNodesCycles`) at flow values of the order of 1000 or more: with
  Gurobi the answer could have too many discordant nodes although it was reported as optimal (e.g. 2 or 3 instead of
  1; one in six small random graphs with such flow values, 1 of 80 bacterial graphs), and with HiGHS a node could be reported
  as concordant although its explained flow is outside of its interval (then `is_valid_solution()` is `False`).
  The cause was a very loose bound on the flow explained by a walk, quadratic in the flow values, which made the model
  numerically unreliable. The new bound is linear in them. The models without cycles are not affected.
- `MinErrorFlow` with `weight_type=int` and fractional flow values: the errors were rounded up to integers, so the
  corrected flow and the reported error could be wrong (error 4 returned, 3 optimal), in every earlier version. The
  error variables are now integer only if the flow values are integral. In addition, the corrected flow of a graph with
  one edge could not exceed a fractional flow value (0.6 was corrected to 0, not to 1).
- `MinGenSet` with `weight_type=int` truncated the values returned by the solver (2.9999999 became 2), so the generating
  set could have a wrong sum and not generate the numbers; its size was correct. The values are now rounded.
  `MinSetCover` could leave a chosen subset out of the cover for the same reason (0.9999999 was not equal to 1).
  `MinPathsMinDiscordantNodes` with `weight_type=int` and `round_flow_values_to_int=False` truncated the fractional flow
  value of an isolated node, and could report this node as discordant.
- `MinGenSet` with `max_multiplicity > 1`: the default `remove_complement_values=True` removed numbers that must still be
  generated, so the generating set could be too small. Complements are now removed only if `max_multiplicity` is 1.
  `MinFlowDecompCycles` uses `max_multiplicity > 1` for its lower bound (`use_min_gen_set_lowerbound=True`, off by
  default); with fewer numbers this bound was weaker, but valid. With `weight_type=float`, however, the bound could exceed
  the minimum number of walks, so that a decomposition with too many walks could be returned, and a maximum flow value
  below 1 raised a `ValueError`. `MinFlowDecomp` was not affected.
- `MinPathsMinDiscordantNodes` with `additional_starts` / `additional_ends` could return more paths than needed (3
  instead of 2, with the same number of discordant nodes): the lower bound on the number of paths counted the edges of
  the global source and sink. `MinPathCoverCycles` had the same mistake, with ignored edges also without additional starts
  or ends (2 walks instead of 1); it also raised a `ValueError` if walks can start (end) only in additional starts (ends),
  and did not try more walks than edges, which many incompatible subset constraints can need. The width of a
  graph with cycles and subset constraints (and so the default `k` of the models with `k=None`) uses `MinPathCoverCycles`.
- `MinSetCover.is_solved()` and `check_is_solved()` raised an `AttributeError` after an infeasible or stopped `solve()`;
  `MinPathsMinDiscordantNodes.is_solved()` did before `solve()` if a subsequence constraint cannot be on a path.
- The (M)ILP of the exact selection of the safe lists (`safe_lists_selection`), which uses HiGHS with 1 thread, returned
  without solving after a HiGHS run with another number of threads in the same process (the default is 4). Then a possibly
  smaller selection was used: only speed was lost.
- `MinSetCover` without `subset_weights` raised a `TypeError`. Now every subset has weight 1, as documented.
- `MinPathsMinDiscordantNodes` and `MinPathsMinDiscordantNodesCycles` with `flow_values_divisor` different from 1, on a
  graph with several weakly connected components, divided (and rounded) the flow values of the components twice. The
  weights could be wrong, with too many discordant nodes (e.g. 6 instead of 0) or a wrong number of paths. Graphs with
  one component were not affected.
- `kMinPathError.is_valid_solution()` and `kMinPathErrorCycles.is_valid_solution()` raised a `ValueError` if a path of the
  solution is a single node (with edge weights: an additional start that is also an additional end, or a node without
  edges). Such a path covers no edge and is allowed. The solutions were right.

## 0.4.0 (2026-12-21)

### Changes in behaviour
- Many exact optimizations are now on by default (see "New optimizations" below and
  [Solver options and optimizations](docs/solver-options-optimizations.md)). Optimal objective values are unchanged,
  but a model can return a different optimal solution, answer without building an (M)ILP, and report other
  `solve_statistics`. Pass the options as `False` to turn them off.
- `MinFlowDecomp.fd_model` is the model whose solution was accepted, and it is `None` when the answer was found without
  a `kFlowDecomp` model (e.g. after the component split or by a heuristic meeting the lower bound).
- When a model answers without an (M)ILP (the small-k dynamic programs, the exact-flow certificate), its per-edge
  variable dicts (`edge_vars`, `pi_vars`, `edge_errors_vars`, ...) are empty.
- `NumPathsOptimization`: `stop_on_delta_abs` / `stop_on_delta_rel` also stop when the objective for k + 1 does not
  decrease (before, an increase larger than the delta did not stop the search).

### New models
- `kLeastSquares` (DAGs) and `kLeastSquaresCycles` (graphs with cycles): k weighted paths / walks minimizing the sum of
  squared differences between the edge (node) weights and the weight of the paths through them. With Gurobi the model
  is solved exactly (MIQP); with HiGHS, which cannot solve MIQPs, it minimizes a piecewise-linear outer approximation of
  the squares (documented in the model page).
- `kInexactFlowDecomp` and `MinInexactFlowDecomp`: decomposition of an *inexact flow* (an interval [lb, ub] on every
  edge or node, ub possibly infinite) into k / a minimum number of weighted paths (Williams, Reynolds and Mumey, BIBM
  2019), with int (default) or float weights, subpath constraints, ignored edges, and the option
  `minimize_total_weight` (the paper's tie-breaking objective). Infeasible intervals are detected by one minimum-cost
  flow, before any (M)ILP. They replace the subclassing stub of `examples/inexact_flow_solver.py` (the subclassing
  example is now `examples/custom_path_model.py`).

### Fixes
- HiGHS objective: `HighsCustom.set_objective_without_solving` now delegates to highspy's public
  `Highs.setObjective(obj, sense)` (set or replace the objective without solving) instead of copying highspy's internal
  steps, so it does not depend on highspy internals; it also accepts a single variable or a constant, and an invalid
  sense no longer changes the model. Tests pin the no-solve and replace behaviour (`tests/test_highs_set_objective.py`).
- `compute_inexact_flow_decomp_safe_paths` (`flowpaths/utils/safetyflowdecomp.py`): one-edge paths with lower bound 0
  were reported safe, an infinite upper bound gave `nan` excesses, and with float bounds the excess was a float running
  sum (an `AssertionError`, and paths of excess 0 reported safe); the excess of float bounds is now exact.
- HiGHS MIP starts now take effect: `SolverWrapper.set_start_values` passes the start to HiGHS (`setSolution`) before
  optimizing; before, it was a no-op with HiGHS (Gurobi was not affected).
- `kLeastAbsErrors` with `optimize_with_tight_weight_bounds=False`: the edge errors are bounded by max(f, k&middot;W - f)
  (the cap k&middot;F made instances infeasible whose path weights must exceed F, e.g. a constraint minimum weight).
- Subpath constraints with `subpath_constraints_coverage_length=1` and a zero-length edge: that edge is no longer
  forced by the default safety options (subpath constraints as safe sequences, constraint edges as trusted edges).
- `kLeastAbsErrors(Cycles)` with integer weights and fractional flow values: continuous error variables (they were
  integer, which rounded the errors up and could make the model infeasible).
- NumPy scalar flow values (`np.int64`, `np.float32`, ...): a NumPy variable bound (e.g. the path weight bound =
  maximum flow) silently became 1 in `SolverWrapper.add_variables`, giving wrong optima (e.g. `kLeastAbsErrors` 7
  instead of 5), and HiGHS rejected NumPy numbers in constraints / error scaling. The models now convert NumPy numbers
  of their internal graph and error scaling to Python numbers (the input graph is not modified); non-numeric bounds
  raise `TypeError`.

### New optimizations (see [Solver options and optimizations](docs/solver-options-optimizations.md); all exact unless stated)
- Inexact flow decomposition (`kInexactFlowDecomp`, `MinInexactFlowDecomp`): `optimize_with_interval_tightening`,
  `optimize_with_zero_edge_pruning`, `optimize_with_exact_flow_delegation` (to `kFlowDecomp` / `MinFlowDecomp` when
  lb = ub everywhere), `optimize_with_weight_sum_lowerbound`, inexact flow-safe paths (`optimize_with_flow_safe_paths`),
  greedy / catfish upper bounds, weighted-cut / flow-width / safe-lists lower bounds and the component split, adapted
  to intervals (all default on). Two options have a default rule when not given (Section 2.2c of the documentation;
  `True` / `False` force them, the decisions are in `solve_statistics`): `optimize_with_catfish` (only if the greedy
  decomposition is 1 to 3 paths above the lower bound) and `optimize_with_product_flow_conservation` (on iff at least
  2 of the k paths have no safe list fixed to them).
- `optimize_with_constraint_closure` (`MinPathsMinDiscordantNodes`): implied subsequence constraints are removed, the
  others replaced by their closures (dominator-based).
- `optimize_with_constraint_gap_filling` (all models on DAGs): gaps of subpath constraints with a unique bridge are
  filled.
- `safe_lists_selection` (default `"incompatible_lex"` for `kFlowDecomp`/`MinFlowDecomp`, `kLeastAbsErrors`,
  `kMinPathError`, `kMinDiscordantNodes`, `MinFlowDecompCycles`): pairwise-incompatible safe lists fixed to distinct
  paths; `use_safe_lists_lowerbound` (`MinFlowDecomp`).
- `optimize_with_min_flow_cover` (`kPathCover`, `MinPathCover`) now also with subpath constraints: contiguous ones of
  full coverage (after the gap filling) give a minimum path cover by one minimum flow, without ILPs.
- `optimize_with_unitig_contraction` (kFD/MFD, kLAE, kMPE, kLS and kFD/MFD, kLAE, kMPE with cycles): the (M)ILP is built
  on the unitig contraction of the graph; the per-edge attributes (`edge_vars`, `pi_vars`, `edge_errors_vars`, ...)
  stay keyed by the edges of the input graph.
- `MinFlowDecomp` upper bounds before / inside the loop over k: `optimize_with_mfdw` (MFD with given weights),
  `optimize_with_catfish`, `optimize_with_restricted_weights_probe`, `optimize_with_fdsc_heuristic` (with subpath
  constraints), `optimize_with_junction_refinement`, `optimize_with_junction_mfdw_rescue`.
- `MinFlowDecomp` lower bounds and exact decisions of k: `use_split_weights_lowerbound` / `optimize_with_split_weights`,
  `use_mandatory_free_lowerbound` / `optimize_with_anchored_split`, `use_split_cut_scan_lowerbound` /
  `optimize_with_split_weight_classes`.
- `optimize_with_affine_decomposition` (`MinFlowDecomp`): a minimum decomposition found without an ILP on instances with
  few routes.
- `MinFlowDecomp.solve_statistics` always has the keys `MinFlowDecomp.MFD_STATISTICS_KEYS` (which method answered, k,
  bounds, `optimizations_applied`, time), whatever model answered (`fd_model`).
- `optimize_with_objective_bound_trusted_edges` (kLAE, kLS and their cycle versions): edges whose error alone would exceed
  a heuristic upper bound U are trusted for the safety optimizations; new parameter `objective_upper_bound`.
- `optimize_with_exact_flow_certificate` (kLAE, kLS, kMPE): a zero-error decomposition on exact flows is certified
  without the ILP; `exact_flow_pfc_gate` (kLAE, kLS).
- `NumPathsOptimization`: the optimum at the previous k as upper bound, and `optimize_with_delta_bounds` (the stopping
  rule decided with lower bounds and an objective cutoff).
- `optimize_with_heuristic_mip_start` (kLAE with subpath constraints): the best heuristic solution as MIP start.
- `optimize_with_smallk_loss_dp` (kLAE with k = 1, 2; kLS with k = 1, exact objective): the optimum by exact dynamic
  programs, without the (M)ILP; with k = 1 also with contiguous subpath constraints of full coverage (forced-edge
  reduction, infeasibility proven without the (M)ILP), and for kLAE with k = 2, integer weights and such constraints
  (bounded two-path DP over the 2-colorings of the constraint conflicts).
- `optimize_with_sparse_upper_bound` (kLS on DAGs; on by default with HiGHS, off with Gurobi): a feasible solution built from the output of
  `SparseFlowDecomp` (least-squares refit of the weights) as objective bound, bound of R<sub>agg</sub>, MIP start,
  objective cutoff, and, with HiGHS, as a candidate for the returned solution (with the refit of the solver's paths).
  The optimum is unchanged (also that of the piecewise-linear approximation, whose breakpoints do not depend on it).
- `optimize_with_given_weights_safety` (kLAE, kLS with int weights): safe paths of all solutions within the bound U
  (R_agg), with a size gate (`given_weights_safety_min_size`) and deferral behind a short plain solve
  (`given_weights_safety_deferral_time`; kLS with every solver, kLAE with Gurobi).

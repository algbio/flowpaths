# An Optimization Routine for the Number of Paths

Models implemented with the class `AbstractPathModelDAG` assume a fixed number $k$ of paths. This class provides an automatic method of iterating in an increasing manner over values of $k$ to find the best one (i.e., when a stopping criterion has been met).

For example, our custom class for the [Minimum Flow Decomposition problem](minimum-flow-decomposition.md) could be emulated like in the code below. However, `MinFlowDecomp` implements also many other optimizations that make it much faster than this generic routine.

``` python
mfd_model = fp.NumPathsOptimization(
        model_type = fp.kFlowDecomp,
        stop_on_first_feasible=True,
        G=graph, 
        flow_attr="flow",
        )
```

If you want to pass additional parameters to the model, you can just add append them, for example:

``` python
mfd_model = fp.NumPathsOptimization(
        model_type = fp.kFlowDecomp,
        stop_on_first_feasible=True,
        G=graph, 
        flow_attr="flow",
        subpath_constraints=[[("a", "c"),("c", "t")]], 
        subpath_constraints_coverage=0.5, 
        optimization_options={"optimize_with_greedy": False}
        )
```

## Choosing the stopping threshold

The library has no default threshold: you must pass `stop_on_first_feasible`, `stop_on_delta_abs` or `stop_on_delta_rel`.
For [k-Least Absolute Errors](k-least-absolute-errors.md) and [k-Least Squares](k-least-squares.md) we recommend
`stop_on_delta_rel=0.3` (stop when one more path improves the objective by less than 30%):

``` python
model = fp.NumPathsOptimization(
        model_type=fp.kLeastAbsErrors,
        stop_on_delta_rel=0.3,
        G=graph,
        flow_attr="flow",
        optimization_options={"mode": "auto"},
        )
```

In our measurements (1 thread, 60 s for the whole loop) it gave the same number of paths and the same paths as 0.1
where the data are clean (viral contig variation graphs with the true number of haplotypes: 36–37 of 46 graphs solved
instead of 10–11, since the lower bound valid for every k already stops the loop; SIRV intron graphs: the same results,
1.05–1.26× faster), and solved more graphs with higher precision on noisy simulated transcript graphs (kLeastAbsErrors
+17 / +18 of 105, kLeastSquares +22; path precision 0.68–0.71 → 0.82–0.86 where both solve). The cost: on wide noisy
graphs without constraints the loop stops earlier and can miss true minor paths (path F1 −0.027 over 105 graphs with
Gurobi); if recall matters more than precision there, use 0.1.

The [presets by data type](presets.md) set this threshold (and the other options) for long-read intron graphs, viral
contig graphs and noisy RNA-seq flows: e.g. `fp.NumPathsOptimization(model_type=p.model_class, G=graph,
flow_attr="flow", **p.npo_kwargs, **p.model_kwargs)` with `p = fp.presets.get("noisy_rnaseq_flows")`.

## Lower bound, time limit and objective bounds

The loop starts at the larger of `min_num_paths` and the lower bound `get_lowerbound_k()` of the model (for
[k-Min Path Error](k-min-path-error.md) with subpath constraints, the constrained width, computed with
[MinPathCover](minimum-path-cover.md)). With a finite `time_limit`, this lower bound gets at most a quarter of it
(`NumPathsOptimization.lowerbound_time_fraction`); if MinPathCover does not finish, a weaker lower bound is used (the larger
of the width without the constraints and the last k that MinPathCover proved infeasible) instead of an error (E57).

If the time limit is reached during the loop, the solution of the last model solved is returned; if no model was solved, a
model stopped at the time limit with a feasible solution gives `get_incumbent_solution()`, whose paths are in the vertex names
of the input graph (also with `flow_attr_origin="node"`) and come with their weights (E58).

For [k-Least Absolute Errors](k-least-absolute-errors.md) and [its version with cycles](k-least-absolute-errors-cycles.md), the optimum for $k$ paths is passed as `objective_upper_bound` to the model for $k + 1$ paths: adding a copy of weight 0 of a path gives a solution with $k + 1$ paths of the same objective value, so this is an upper bound, which makes the model trust more edges for safety (see [objective-bound trusted edges](k-least-absolute-errors.md#3-objective-bound-trusted-edges)). This happens for every model with a parameter `objective_upper_bound` and a method `get_objective_upper_bound_for_more_paths()`.

This routine is also used by specialized wrappers that optimize $k$ automatically for the Minimum Discordant Nodes objective:

- [Minimum-Paths Minimum Discordant Nodes](min-paths-min-discordant-nodes.md)
- [Minimum-Paths Minimum Discordant Nodes in General Graphs](min-paths-min-discordant-nodes-cycles.md)

After `solve()`, `solve_statistics["k_history"]` lists every $k$ tried, with the model status, whether it was solved, and the time (construction and solve). See also [Sparsest Least Squares](sparsest-least-squares.md), a loop over $k$ with a budget on the least-squares objective.

::: flowpaths.numpathsoptimization

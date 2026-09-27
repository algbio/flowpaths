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

For [k-Least Absolute Errors](k-least-absolute-errors.md) and [its version with cycles](k-least-absolute-errors-cycles.md), the optimum for $k$ paths is passed as `objective_upper_bound` to the model for $k + 1$ paths: adding a copy of weight 0 of a path gives a solution with $k + 1$ paths of the same objective value, so this is an upper bound, which makes the model trust more edges for safety (see [objective-bound trusted edges](k-least-absolute-errors.md#3-objective-bound-trusted-edges)). This happens for every model with a parameter `objective_upper_bound` and a method `get_objective_upper_bound_for_more_paths()`.

This routine is also used by specialized wrappers that optimize $k$ automatically for the Minimum Discordant Nodes objective:

- [Minimum-Paths Minimum Discordant Nodes](min-paths-min-discordant-nodes.md)
- [Minimum-Paths Minimum Discordant Nodes in General Graphs](min-paths-min-discordant-nodes-cycles.md)

After `solve()`, `solve_statistics["k_history"]` lists every $k$ tried, with the model status, whether it was solved, and the time (construction and solve). See also [Sparsest Least Squares](sparsest-least-squares.md), a loop over $k$ with a budget on the least-squares objective.

::: flowpaths.numpathsoptimization

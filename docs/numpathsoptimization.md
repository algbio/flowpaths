# An Optimization Routine for the Number of Paths

Models implemented with the classes [`AbstractPathModelDAG`](abstract-path-model.md) and [`AbstractWalkModelDiGraph`](abstract-walk-model.md) assume a fixed number $k$ of paths or walks. This class provides an automatic method of iterating in an increasing manner over values of $k$ to find the best one (i.e., when a stopping criterion has been met).

For example, our custom class for the [Minimum Flow Decomposition problem](minimum-flow-decomposition.md) could be emulated like in the code below. However, `MinFlowDecomp` implements also many other optimizations that make it much faster than this generic routine.

``` python
mfd_model = fp.NumPathsOptimization(
        model_type = fp.kFlowDecomp,
        stop_on_first_feasible=True,
        G=graph, 
        flow_attr="flow",
        )
```

If you want to pass additional parameters to the model, you can just append them, for example:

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

This routine is also used by specialized wrappers that optimize $k$ automatically for the Minimum Discordant Nodes objective:

- [Minimum-Paths Minimum Discordant Nodes](min-paths-min-discordant-nodes.md)
- [Minimum-Paths Minimum Discordant Nodes in General Graphs](min-paths-min-discordant-nodes-cycles.md)

::: flowpaths.numpathsoptimization
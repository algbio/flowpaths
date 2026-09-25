# Solver options and optimizations

The [AbstractPathModelDAG](abstract-path-model.md) class can receive several options for the Mixed Integer Linear Programming solvers that is uses to solve the problems. 

## 1. MILP solver options

Set this options by passing a dictionary `solver_options`, with the following possible keys, and values:

- `"threads"` (int): Number of threads to use. Defaults to 4.
- `"time_limit"` (int): Time limit for solving in seconds. Defaults to Infinity.
- `"presolve"` (str): Presolve option. Defaults to `"choose"`.
- `"log_to_console"` (str): Log to console option. Defaults to `"false"`.
- `"external_solver"` (str): External solver to use. Defaults to `"highs"`.
- `"tolerance"` (float): Unified solver tolerance used for MIP gap, integrality tolerance, and feasibility tolerance. Defaults to `1e-9`.
- `"gurobi_params"` (dict): Extra Gurobi parameters passed to `gurobipy.Env.setParam(...)` when `"external_solver"` is `"gurobi"`.

!!! warning "Time limit"
    Large or complex graphs may take more than the default 300 seconds to run. In this case, `your_model.is_solved()` will be `False`. You can also check the model status with `your_model.get_model_status()`. If it equals `"kTimeLimit"`, then you should pass a larger `"time_limit"`.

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

Flowpaths implements several optimizations that reduce the search space for the solution paths, based on the structure of the graph, while guaranteeing exact solutions. A typical user does not need to worry about these. However, they can be changed by passing a dictionary `optimization_options`, with the following possible keys, and values:

- `"optimize_with_safe_paths"` (bool): Whether to optimize with safe paths. Defaults to `True`.
- `"optimize_with_flow_safe_paths"` (bool): Whether to optimize with flow-safe paths. This applied only to the Minimum Flow Decomposition problem and defaults to `True`. This overrides `"optimize_with_safe_paths"`.
- `"optimize_with_safe_sequences"` (bool): Whether to optimize with safe sequences. Defaults to `False`. At the moment, you cannot set both `"optimize_with_safe_paths"` and `"optimize_with_safe_sequences"`.
- `"optimize_with_safe_zero_edges"` (bool): Whether to optimize with safe zero edges. Defaults to `False`. You cannot set this without setting one of the above.
- `"optimize_with_symmetry_breaking"` (bool): Whether to break symmetries by adding relevant constraints to the model. Defaults to `True`.

Example:

``` python
optimization_options = {
    "optimize_with_safe_paths": False,
    "optimize_with_safe_sequences": True
}

your_model = fp.kMinPathError(
    G=graph,
    k=5,
    flow_attr="flow",
    optimization_options=optimization_options,
)
```



## 3. Walks with float weights (graphs with cycles)

The models for graphs with cycles need an upper bound on the number of times a walk traverses each edge. With integer weights, a walk traverses an edge at most as many times as the flow value of the edge (for the error models, as the largest flow value reachable from and to the edge). With float weights (the default), a walk of weight `w` traverses an edge at most (flow value) / `w` times, so these bounds are divided by the smallest walk weight considered: by default, the minimum between 1 and the smallest positive flow value of an edge that is not ignored. On integer-valued flows this gives the same bounds as integer weights, and on fractional flows the bounds do not depend on the scale of the flow values. If you expect walks of smaller weight to traverse cycles many times, set this value with the optimization option `"walk_multiplicity_min_weight"` (float > 0); smaller values give larger models.

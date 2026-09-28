# Sparsest Least Squares

This class finds the fewest weighted paths whose [k-Least Squares](k-least-squares.md) objective is within a budget of the
best possible fit. It is the principled model behind the sparse Frank-Wolfe decompositions of Besançon (ECAI 2025), which
are sparse "by the algorithm" (a small active set), without a bound on the number of paths.

## 1. Definition

- **INPUT**: A directed acyclic graph $G = (V,E)$ with a weight $w(u,v)$ on every edge, and a budget $B$.
- **OUTPUT**: The smallest $k$ such that there are $k$ source-to-sink paths $P_1, \dots, P_k$ with weights $w_1, \dots, w_k$ with
$$
\sum_{(u,v) \in E} c_{(u,v)} \Big(w(u,v) - \sum_{i : (u,v) \in P_i} w_i\Big)^2 \leq B,
$$
and, for this $k$, such paths and weights minimizing the left-hand side.

The budget is $B = (1 + \delta) L^* + \varepsilon$, where $L^*$ is the least squared error of **any** flow, i.e. the
value of the convex QP [MinErrorFlow](minimum-error-flow.md) with `error_norm="l2"`. Since every weighted set of paths is a
flow, $L^*$ is a lower bound for k-Least Squares at every $k$ (also with subpath constraints), so $B$ is a budget relative
to a certified lower bound. Parameters: $\delta$ = `epsilon_rel` (default $0$), $\varepsilon$ = `epsilon_abs`, or the
budget itself, `objective_budget`.

!!! info "The default $\varepsilon$ for integer weights"
    With `weight_type=int`, the explained flow is an integer flow, so the least squared error of an integer flow,
    $L^*_{int}$ (`MinErrorFlow` with `error_norm="l2"` and `weight_type=int`), is also a lower bound at every $k$. The default
    is $\varepsilon = L^*_{int} - L^*$, the integrality gap (the analogue of the rounding of the FW-C variant of
    Besançon), so that with $\delta = 0$ the budget is $L^*_{int}$: the sparsest among the integer decompositions of
    optimal fit. It is attainable without subpath constraints, since every integer flow of a DAG is the sum of at most
    $|E| - |V| + 2$ integer-weighted paths. With float weights, the default is $\varepsilon = 0$.

## 2. Solving

`SparsestLeastSquares` is a [NumPathsOptimization](numpathsoptimization.md) over [k-Least Squares](k-least-squares.md), for
$k$ = `min_num_paths`, `min_num_paths` + 1, ..., stopping at the first $k$ within the budget. Every k-Least Squares model
gets:

- the solver option `objective_cutoff` $= B$ (a constraint on the objective with HiGHS, the parameter `Cutoff` with Gurobi): the model is infeasible if its
  optimum is larger than $B$;
- `objective_upper_bound` $= B$, which enables its exact reductions (the edges with $c_e w(e)^2 > B$ must be covered by a
  path, and every residual is at most $\sqrt{B / c_e}$ in absolute value); they keep all solutions of objective at most $B$.

With `optimize_fit=False`, the solver option `objective_target` $= B$ is also set, so the model for a $k$ stops at its
first solution within the budget (the smallest $k$ is the same, but the fit at this $k$ is not optimized).

The first $k$ tried is at least the minimum number of paths covering the edges with $c_e w(e)^2 > B$. The loop records every
$k$ tried in `solve_statistics["k_history"]`.

!!! warning "HiGHS"
    With HiGHS, k-Least Squares minimizes a piecewise-linear under-estimate of the squares, so the budget applies to the
    under-estimate, and the returned decomposition can exceed $B$ (see `solve_statistics["budget_satisfied"]`). With
    Gurobi, the model is the exact MIQP. With integer weights, `least_squares_breakpoints="integer"` makes HiGHS exact.

``` python
import flowpaths as fp

model = fp.SparsestLeastSquares(graph, flow_attr="flow", weight_type=int,
                                epsilon_rel=0.01,  # within 1% of L*, plus the integrality gap
                                subpath_constraints=[[("a", "c"), ("c", "t")]],
                                solver_options={"external_solver": "gurobi"})
model.solve()
if model.is_solved():
    solution = model.get_solution(remove_empty_paths=True)
    print(model.solve_statistics["num_paths"], model.solve_statistics["L_star"], model.get_objective_value())
```

All the other parameters of [k-Least Squares](k-least-squares.md) are supported (subpath constraints, ignored edges, error
scaling, additional start/end nodes, additional edges, node weights, optimization and solver options).

::: flowpaths.sparsestleastsquares

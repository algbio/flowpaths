!!! info inline end "See also"

    - [k-Least Squares in General Graphs](k-least-squares-cycles.md)
    - [k-Least Absolute Errors](k-least-absolute-errors.md)
    - [An Optimization Routine for the Number k of Paths](numpathsoptimization.md)
    - [Handling graphs with flows / weights on nodes](node-expanded-digraph.md)

# k-Least Squares

Least squares is a popular objective in RNA transcript assembly, used for example by IsoLasso (Li et al., J Comput Biol 2011), SLIDE (Li et al., PNAS 2011), iReckon (Mezlini et al., Genome Res 2013), Traph (Tomescu et al., BMC Bioinformatics 2013), CIDANE (Canzar et al., Genome Biol 2016) and Ryūtō (Gatter and Stadler, BMC Bioinformatics 2019). See also [Dias and Tomescu, IEEE/ACM TCBB 2024](https://doi.org/10.1109/TCBB.2024.3433523) and [Sena, Rizzi and Tomescu, ESA 2025](https://doi.org/10.4230/LIPIcs.ESA.2025.55).

## 1. Definition

The k-Least Squares problem on a directed **acyclic** graph (*DAG*) is defined as follows:

- **INPUT**: 

    - A directed graph $G = (V,E)$, and a *weight function* on $G$, namely weights $f(u,v)$ for every edge $(u,v)$ of $G$. The weights are arbitrary non-negative numbers and do not need to satisfy flow conservation.
    - $k \in \mathbb{Z}_+$

- **OUTPUT**: A list of $k$ source-to-sink paths, $P_1,\dots,P_k$, with a weight $w_i$ associated to each $P_i$, that minimize the objective function:
$$
\sum_{(u,v) \in E} \left(f(u,v) - \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }w_i\right)^2.
$$

For example, the weights of the graph below are not a flow: weight 3 enters node $a$, but weight $3 + 4 = 7$ exits it. The three paths, of weights 2, 2 and 8, are an optimal solution for $k=3$. The errors of the edges are in red, and the sum of their squares is $1^2 + 1^2 + 1^2 + 2^2 + 1^2 = 8$. See [Choosing a model](choosing-a-model.md#2-the-weights-have-errors) for a comparison with other models on this graph.

![Three paths, with errors of 1, 1, 1, 2 and 1 on five edges](figures/kls-light.svg#only-light){ width="500" }![Three paths, with errors of 1, 1, 1, 2 and 1 on five edges](figures/kls-dark.svg#only-dark){ width="500" }

!!! success "Note"
    - This class also supports graphs with **flow values on nodes**. Set the parameter `flow_attr_origin = "node"`. For details on how these are handled internally, see [Handling graphs with flows / weights on nodes](node-expanded-digraph.md).
    - The graph may have more than one source or sink nodes, in which case the solution paths are just required to start in any source node, and end in any sink node.
    - You can pass `k=None` to automatically set `k` to the graph width. If `subpath_constraints` are provided, width is computed under those constraints.

!!! note "Solvers"
    The objective is quadratic, so the solvers differ:

    - CP-SAT solves the model exactly if the weights and the flow values are integers. It is the default in this case.
    - [Gurobi](https://www.gurobi.com/solutions/gurobi-optimizer/) solves the model exactly for all weights.
    - [HiGHS](https://highs.dev), the default for real weights, minimizes an approximation of the squares, see [Section 3](#3-solving-with-highs-piecewise-linear-outer-approximation).

    In all cases, `get_objective_value()` returns the exact sum of squared errors of the solution.

!!! note "Integer weights by default"
    If all flow values are integers, the weights are integers by default, otherwise real numbers (see [Weight type](weight-type.md)). Pass `weight_type=float` for real weights, which can give a smaller error.

## 2. Generalizations

This class implements a more general version, as follows:

1. This class supports adding subpath constraints, that is, lists of edges that must appear in some solution path. See [Subpath constraints](subpath-constraints.md) for details.
2. The paths can start/end not only in source/sink nodes, but also in given sets of start/end nodes (set parameters `additional_starts` and `additional_ends`). See also [Additional start/end nodes](additional-start-end-nodes.md).
3. The above summation can happen only over a given subset $E' \subseteq E$ of the edges (set parameter `elements_to_ignore` to be $E \setminus E'$), 
4. The squared error of every edge can contribute differently to the objective function, according to a scale factor $\in [0,1]$. Set these via a dictionary that you pass to `error_scaling`, which stores the scale factor $\lambda_{(u,v)} \in [0,1]$ of each edge $(u,v)$ in the dictionary. Setting $\lambda_{(u,v)} = 0$ is equivalent to adding the edge $(u,v)$ to `elements_to_ignore`; the latter option is more efficient, as it results in a smaller model.
5. You can optionally add extra candidate edges not present in the original graph via `additional_edges` $E_{\mathrm{add}}$. Their usage can be penalized in the objective via `additional_edges_lambda` $\lambda_{\mathrm{add}}$, where each additional edge is counted at most once, even if multiple paths use it. See also [additional edges and usage penalty documentation](additional-edges-penalty.md).
6. You can restrict the path weights to a given list via `solution_weights_superset`, where every weight of the list can be used by at most one path, and at most $k$ paths are used.

!!! note "Choosing `additional_edges_lambda`"
    - If you pass `additional_edges_lambda=None`, the model sets it automatically to:
        $$
        \max\left(1.0,\ 0.1 \cdot \frac{Q_{0.9}(\text{flow values})}{\text{graph width}}\right).
        $$
    - You can still pass any explicit non-negative constant to override this behavior.

!!! info "Generalized objective function"
    Formally, with 3.-5. above, the minimized objective function is:
    $$
    \sum_{(u,v) \in E'} \lambda_{(u,v)} \cdot \left(f(u,v) - \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }w_i\right)^2
    + \lambda_{\mathrm{add}} \cdot \sum_{e \in E_{\mathrm{add}}} \mathbf{1}[e\ \text{is used by at least one path}].
    $$

!!! note "About additional edges"
    - Additional edges must not already exist in the original graph.
    - Both endpoints of each additional edge must be present in the graph.
    - Additional edges are not included in the edge-error term; they only contribute through the penalty term above.

## 3. Solving with HiGHS: piecewise-linear outer approximation

HiGHS cannot minimize a quadratic function over integer variables. Let $d_e$ be the error of the edge $e$. We replace its square $d_e^2$ by a new variable $t_e$, which is above the tangents of the square at some *breakpoints* $a \in A_e$:
$$
t_e \geq 2 a\, d_e - a^2, \quad \forall a \in A_e.
$$

The tangents are below the square, and touch it at the breakpoints. Therefore, the optimal value of this model is a **lower bound** on the minimum sum of squared errors, and the returned solution gives an **upper bound**. 

You can set the breakpoints with the parameter `least_squares_breakpoints`. More breakpoints give a better approximation, but a larger model.

| `least_squares_breakpoints` | Breakpoints |
|---|---|
| `None` or `"geometric"` (default) | $0, \pm\delta, \pm 2\delta, \pm 4\delta, \dots$, and $f(e)$, where $\delta = 1$ for integer weights |
| a number $r > 1$ | The same, with ratio $r$ instead of $2$ |
| `"integer"` | All integer errors. This is exact for integer weights and flow values. |
| a list of numbers | These numbers, $0$, and $f(e)$ |
| a dictionary | For every edge (or node), one of the above |

With the parameter `exact`, you can choose between the exact model (`True`, not with HiGHS) and the approximation (`False`, with any solver). By default (`None`), the model is exact if the solver allows it. If you set `least_squares_breakpoints` without choosing a solver, HiGHS is used.

After solving, `solve_statistics` contains:

- `"approximate"`: whether the approximation was used.
- `"true_objective_value"`: the sum of squared errors of the solution.
- `"pwl_objective_value"`: the objective value of the approximation, which is a lower bound on the optimum if the model was solved to optimality.
- `"pwl_relative_gap"`: the relative difference between these two values. The solution is at most this far from the optimum.
- `"pwl_tangents"`: the number of tangents.
- `"incumbent_true_objective_value"`: the sum of squared errors of the best solution found, if the time limit was reached.

## 4. Exact reductions from an upper bound on the optimum

If you know a solution, you can pass its objective value $U$ as `objective_upper_bound`. If a solution does not use an edge $e$, its objective value is at least $\lambda_e f(e)^2$. Thus, every edge with $\lambda_e f(e)^2 > U$ is in every optimal solution, and the model can use it for the [safety optimizations](solver-options-optimizations.md#2-optimizations). Moreover, the error of every edge is at most $\sqrt{U / \lambda_e}$.

The number of such edges is in `solve_statistics["objective_upper_bound_trusted_edges"]`. If $U$ is smaller than the optimum, the model can be infeasible, or return a solution that is not optimal.

## 5. Example

``` python
import flowpaths as fp
import networkx as nx

graph = nx.DiGraph()
graph.add_edge("s", "a", flow=6)
graph.add_edge("s", "b", flow=7)
graph.add_edge("a", "b", flow=2)
graph.add_edge("a", "c", flow=5)
graph.add_edge("b", "c", flow=9)
graph.add_edge("c", "d", flow=6)
graph.add_edge("c", "t", flow=7)
graph.add_edge("d", "t", flow=5)

# Integer flow values: CP-SAT, exact
model = fp.kLeastSquares(graph, flow_attr="flow", k=2)
model.solve()
if model.is_solved():
    print(model.get_solution())
    print(model.get_objective_value())                    # 9
    print(model.solve_statistics["approximate"])          # False

# HiGHS: piecewise-linear approximation
model = fp.kLeastSquares(graph, flow_attr="flow", k=2,
                         solver_options={"external_solver": "highs"})
model.solve()
if model.is_solved():
    print(model.get_objective_value())                    # 9, the exact sum of squared errors
    print(model.solve_statistics["approximate"])          # True
    print(model.solve_statistics["pwl_objective_value"])  # 9.0, a lower bound on the optimum
```

::: flowpaths.kleastsquares
    options:
      filters: 
        - "!^_"

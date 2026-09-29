!!! info inline end "See also"

    - [k-Least Squares in General Graphs](k-least-squares-cycles.md)
    - [k-Least Absolute Errors](k-least-absolute-errors.md)
    - [An Optimization Routine for the Number k of Paths](numpathsoptimization.md)
    - [Handling graphs with flows / weights on nodes](node-expanded-digraph.md)

# k-Least Squares

Least squares is the most popular objective for explaining observed coverages with weighted paths in RNA transcript assembly, used for example by IsoLasso (Li et al., J Comput Biol 2011), SLIDE (Li et al., PNAS 2011), iReckon (Mezlini et al., Genome Res 2013), Traph (Tomescu et al., BMC Bioinformatics 2013), CIDANE (Canzar et al., Genome Biol 2016) and Ryūtō (Gatter and Stadler, BMC Bioinformatics 2019). The k-Least Squares problem also appears in [Dias and Tomescu, IEEE/ACM TCBB 2024](https://doi.org/10.1109/TCBB.2024.3433523) and [Sena, Rizzi and Tomescu, ESA 2025](https://doi.org/10.4230/LIPIcs.ESA.2025.55).

## 1. Definition

The k-Least Squares problem on a directed **acyclic** graph (*DAG*) is defined as follows:

- **INPUT**: 

    - A directed graph $G = (V,E)$, and a *weight function* on $G$, namely weights $f(u,v)$ for every edge $(u,v)$ of $G$. The weights are arbitrary non-negative numbers and do not need to satisfy flow conservation.
    - $k \in \mathbb{Z}$

- **OUTPUT**: A list of $k$ of source-to-sink paths, $P_1,\dots,P_k$, with a weight $w_i$ associated to each $P_i$, that minimize the objective function:
$$
\sum_{(u,v) \in E} \left(f(u,v) - \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }w_i\right)^2.
$$

!!! success "Note"
    - This class support also graphs with **flow values on nodes**. Set the parameter `flow_attr_origin = "node"`. For details on how these are handled internally, see [Handling graphs with flows / weights on nodes](node-expanded-digraph.md).
    - The graph may have more than one source or sink nodes, in which case the solution paths are just required to start in any source node, and end in any sink node.
    - You can pass `k=None` to automatically set `k` to the graph width. If `subpath_constraints` are provided, width is computed under those constraints.

!!! warning "Solvers"
    The objective is quadratic. 

    - With [Gurobi](https://www.gurobi.com/solutions/gurobi-optimizer/) (`solver_options={"external_solver": "gurobi"}`), the model is solved **exactly**, as a mixed-integer quadratic program (MIQP).
    - The default solver [HiGHS](https://highs.dev) cannot solve MIQPs. With HiGHS, the model minimizes a **piecewise-linear outer approximation** of the squares, see [Section 3](#3-solving-with-highs-piecewise-linear-outer-approximation). The returned solution is feasible, and `get_objective_value()` returns its true least-squares objective value, computed exactly.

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

For every edge $e \in E'$, the model has a *residual* variable $d_e = f(e) - \phi_e$, where $\phi_e = \sum_{i : e \in P_i} w_i$ is the flow explained by the paths. With Gurobi, the model minimizes $\sum_{e \in E'} \lambda_e d_e^2$ (plus the additional edges term) exactly.

HiGHS cannot solve mixed-integer quadratic programs: with highspy 1.15.1, a model with integer variables and a quadratic objective makes `run()` return `HighsStatus.kError` (log: *"Cannot solve MIQP problems with HiGHS"*), and the highspy modelling layer rejects products of variables (*"Only linear expressions are allowed."*). Therefore, with HiGHS, every square $d_e^2$ is replaced by a variable $t_e$ which is at least the tangent line of $d_e^2$ at every *breakpoint* $a \in A_e$:
$$
t_e \geq 2 a\, d_e - a^2, \quad \forall a \in A_e,
$$
and the model minimizes $\sum_{e \in E'} \lambda_e t_e$ (plus the additional edges term). This is a convex *outer* approximation (the epigraph of $d_e^2$ is contained in the feasible region), with these properties:

- At an optimum, $t_e = \max_{a \in A_e}(2 a d_e - a^2) \leq d_e^2$, with equality when $d_e \in A_e$ (**exact at the breakpoints**). Between two consecutive breakpoints $a < b$, the under-estimation is at most $(b-a)^2/4$; for breakpoints in geometric progression with ratio $r$, it is at most a fraction $((r-1)/(r+1))^2$ of $d_e^2$ (e.g. $1/9$ for $r = 2$, and $1/81$ for $r = 1.25$).
- Since the approximation under-estimates every square, the optimal value of the piecewise-linear model is a **lower bound** on the optimal least-squares value, and the returned solution, being feasible, gives an **upper bound**. Both are reported, see below.
- With **integer weights**, the residuals are integers (for integer flow values), so placing a breakpoint at every integer value of the reachable range makes the approximation exact. This is large, so it is not the default.

The breakpoints are set with the parameter `least_squares_breakpoints` (used only when the model is not exact):

| `least_squares_breakpoints` | Breakpoints $A_e$ (values of the residual $d_e$) |
|---|---|
| `None` or `"geometric"` (default) | An adaptive grid around $f(e)$ (i.e. around $d_e = 0$) with geometric spacing: $0$, $f(e)$ (the edge is not covered), the smallest reachable residual, and $\pm\delta, \pm 2\delta, \pm 4\delta, \dots$ within the reachable range, where $\delta = 1$ for integer weights, and $\delta = \min(1, 2^{-10} \max_e f(e))$ for float weights. With integer weights, the breakpoints are moved to the nearest reachable residuals. |
| a number $r > 1$ | The same grid, with ratio $r$ instead of $2$. |
| `"integer"` | Every residual $f(e) - j$ for integers $j$ from $0$ to the maximum explained flow: exact for integer weights. |
| a list of numbers | These residuals, plus $0$ and $f(e)$, for every edge. |
| a dict `{edge: spec}` (or `{node: spec}` if `flow_attr_origin="node"`) | Per edge (node) any of the above; the other edges get the default. |

!!! tip "Choosing the breakpoints"
    Finer grids give solutions closer to the optimum, but larger models. In a small experiment on 25 transcript graphs 
    (IsoQuant, mouse PacBio reads, widths 4-8, integer weights, $k$ = width), comparing with the exact optimum computed by Gurobi, 
    the default grid (ratio 2) returned solutions within 5% of the optimum (median 1%, certified gap at most 10%), while ratio `1.25` 
    returned solutions within 0.07% of the optimum (certified gap at most 0.5%), with running times a median 1.75 times larger (up to 6.5 times).

After solving, `solve_statistics` contains:

- `"approximate"`: `True` for the piecewise-linear approximation, `False` for the exact MIQP.
- `"true_objective_value"`: the least-squares objective value of the returned solution, computed exactly (also returned by `get_objective_value()`).
- `"pwl_objective_value"`: the objective value of the piecewise-linear model (if solved to optimality, a lower bound on the optimal least-squares value).
- `"pwl_relative_gap"`: $(\text{true} - \text{pwl}) / \text{true}$. If the model was solved to optimality, then $\text{pwl} \leq OPT$, so this *certifies* the quality of the returned solution: $(\text{true} - OPT) / \text{true} \leq$ `pwl_relative_gap`, without solving the exact model.
- `"pwl_tangents"`: the number of tangent constraints.
- `"incumbent_true_objective_value"`: if the solver stopped at the time limit with an incumbent, its least-squares objective value (computed exactly from its paths and weights).

You can control the choice of the model with the parameter `exact`:

- `exact=None` (default): exact MIQP with Gurobi, piecewise-linear approximation with HiGHS.
- `exact=True`: exact MIQP; this raises a `ValueError` with HiGHS.
- `exact=False`: piecewise-linear approximation, also with Gurobi.

## 4. Exact reductions from an upper bound on the optimum

As in [k-Least Absolute Errors](k-least-absolute-errors.md), the safety optimizations use by default only the edges in `trusted_edges_for_safety` and the edges of the subpath constraints (when these must be fully covered). In addition, if you know an upper bound $U \geq OPT$ on the optimal objective value, pass it as `objective_upper_bound`. Good choices of $U$ are the objective value of any feasible solution, for example the one returned by the piecewise-linear approximation with HiGHS, or the least-squares objective of a k-Least Absolute Errors solution with the same $k$.

!!! success "Every edge $e$ with $\lambda_e f(e)^2 > U$ is covered by every optimal solution"
    If a solution does not cover the edge $e \in E'$, then $\phi_e = 0$, and its objective value is at least $\lambda_e (f(e) - 0)^2 > U \geq OPT$ (all terms of the objective are non-negative), so the solution is not optimal.

Therefore, these edges are added to the trusted edges for the safety optimizations, which remain exact. Moreover, in every optimal solution $\lambda_e d_e^2 \leq OPT \leq U$, so the model also bounds $|d_e| \leq \sqrt{U / \lambda_e}$ (this also makes the above edges covered by every feasible solution of the piecewise-linear model). The number of edges added to the trusted edges is stored in `solve_statistics["objective_upper_bound_trusted_edges"]`. If $U < OPT$, the model can become infeasible, or return a non-optimal solution.

Even without `objective_upper_bound`, the model computes an upper bound by default (optimization option `optimize_with_objective_bound_trusted_edges`), exactly as [k-Least Absolute Errors](k-least-absolute-errors.md#3-objective-bound-trusted-edges) does: the least-squares objective value of heuristic solutions that are feasible for the model (greedy decompositions into the $k$ heaviest paths, repaired to cover the subpath constraints, with re-fitted weights), optionally of the incumbent after `objective_bound_incumbent_time` seconds, and, with [NumPathsOptimization](numpathsoptimization.md), the optimum for $k-1$ paths. The smallest one gives the trusted edges above (recorded as in k-Least Absolute Errors, in `solve_statistics["objective_upper_bound"]`, `["objective_upper_bound_source"]` and `["objective_bound_trusted_edges"]`). With the exact model (Gurobi), it also bounds the residuals. With the piecewise-linear approximation (HiGHS), it does not, since the breakpoints depend on the residual bounds: so the approximation is the same with and without this optimization. This is still exact for the approximation, since its objective is at most the least-squares objective, and equal to it for an uncovered edge (the residual $f(e)$ is a breakpoint).

## 5. Contraction, components and the auto mode

- **Unitig contraction** (`optimization_options={"optimize_with_unitig_contraction": True}`, `kLeastSquares` only). The path variables and the products $w_i \cdot x(e, i)$ live on the graph where every unitig is contracted into one edge; every edge of the unitig keeps its residual (the edges of a unitig with the same flow value, error scaling factor and breakpoints share one residual, whose objective coefficient is the sum of their factors). The piecewise-linear approximation is thus the same as without contraction. See [Graph contraction](solver-options-optimizations.md#graph-contraction).
- **Components** (`optimize_with_component_split`, on by default, and `optimize_with_component_dp`, off; `kLeastSquares` only). The objective is the sum over the weakly connected components, so the model can be solved on every component, with a min-sum DP choosing how many paths every component gets (see [Section 2.5](solver-options-optimizations.md#25-weakly-connected-components-and-loops-over-k)). With the piecewise-linear approximation, the models of the components receive the breakpoints of the whole graph, and the DP minimizes the piecewise-linear objective, so the split has the optimum of the approximation of the whole graph. Not applied with `solution_weights_superset`, nor, for the approximation, with `objective_upper_bound`. Without the DP, the graph is split only when every component needs a number of paths that adds up to $k$ (e.g. `cover_every_edge=True` with $k$ = width).
- **Auto mode** (`optimization_options={"mode": "auto"}`, both models). The rules of [Section 2.7](solver-options-optimizations.md#27-auto-mode-optimizations-chosen-from-features-of-the-input) that apply to the least-squares models choose, from the features of the graph: product flow conservation (always), the objective-bound trusted edges $T(U) = \{e : \lambda_e f(e)^2 > U\}$ (always), and, for `kLeastSquares`, the unitig contraction when it keeps at most 60% of the edges, and the given-weights safety $R_{agg}$ (as for k-Least Absolute Errors). The component DP (which lost graphs) and the tight weight bounds (not read: `kLeastSquares` always bounds the weights by the largest flow value) are not chosen for them.

## 6. Example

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

# HiGHS (default solver): piecewise-linear outer approximation
model = fp.kLeastSquares(graph, flow_attr="flow", k=2, weight_type=int)
model.solve()
if model.is_solved():
    print(model.get_solution())
    # {'paths': [['s', 'b', 'c', 't'], ['s', 'a', 'c', 'd', 't']], 'weights': [8, 6], 
    #  'edge_errors': {('s', 'a'): 0, ('s', 'b'): 1, ('a', 'b'): 2, ('a', 'c'): 1, ('b', 'c'): 1, ('c', 'd'): 0, ('c', 't'): 1, ('d', 't'): 1}}
    print(model.get_objective_value())                    # 9, the true least-squares objective
    print(model.solve_statistics["approximate"])          # True
    print(model.solve_statistics["pwl_objective_value"])  # 9.0, a lower bound on the optimum

# Gurobi: exact mixed-integer quadratic program
exact_model = fp.kLeastSquares(graph, flow_attr="flow", k=2, weight_type=int,
                               solver_options={"external_solver": "gurobi"})
exact_model.solve()
print(exact_model.get_objective_value())                  # 9
print(exact_model.solve_statistics["approximate"])        # False

# The objective value of any solution is an upper bound U >= OPT
bounded_model = fp.kLeastSquares(graph, flow_attr="flow", k=2, weight_type=int,
                                 objective_upper_bound=model.get_objective_value(),
                                 solver_options={"external_solver": "gurobi"})
bounded_model.solve()
print(bounded_model.solve_statistics["objective_upper_bound_trusted_edges"]) # 7 (all edges with flow >= 4)
```

::: flowpaths.kleastsquares
    options:
      filters: 
        - "!^_"

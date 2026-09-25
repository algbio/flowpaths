!!! info inline end "See also"

    - [An Optimization Routine for the Number k of Paths](numpathsoptimization.md)
    - [Handling graphs with flows / weights on nodes](node-expanded-digraph.md)

# k-Least Absolute Errors

## 1. Definition

The k-Least Absolute Errors problem on a directed **acyclic** graph (*DAG*) is defined as follows:

- **INPUT**: 

    - A directed graph $G = (V,E)$, and a *weight function* on $G$, namely weights $f(u,v)$ for every edge $(u,v)$ of $G$. The weights are arbitrary non-negative numbers and do not need to satisfy flow conservation.
    - $k \in \mathbb{Z}$

- **OUTPUT**: A list of $k$ of source-to-sink paths, $P_1,\dots,P_k$, with a weight $w_i$ associated to each $P_i$, that minimize the objective function:
$$
\sum_{(u,v) \in E} \left|f(u,v) - \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }w_i\right|.
$$

!!! success "Note"
    - This class support also graphs with **flow values on nodes**. Set the parameter `flow_attr_origin = "node"`. For details on how these are handled internally, see [Handling graphs with flows / weights on nodes](node-expanded-digraph.md).
    - The graph may have more than one source or sink nodes, in which case the solution paths are just required to start in any source node, and end in any sink node.
    - You can pass `k=None` to automatically set `k` to the graph width. If `subpath_constraints` are provided, width is computed under those constraints.

## 2. Generalizations

This class implements a more general version, as follows:

1. This class supports adding subpath constraints, that is, lists of edges that must appear in some solution path. See [Subpath constraints](subpath-constraints.md) for details.
2. The paths can start/end not only in source/sink nodes, but also in given sets of start/end nodes (set parameters `additional_starts` and `additional_ends`). See also [Additional start/end nodes](additional-start-end-nodes.md).
3. The above summation can happen only over a given subset $E' \subseteq E$ of the edges (set parameter `elements_to_ignore` to be $E \setminus E'$), 
4. The error (i.e. the above absolute of the difference) of every edge can contribute differently to the objective function, according to a scale factor $\in [0,1]$. Set these via a dictionary that you pass to `error_scaling`, which stores the scale factor $\lambda_{(u,v)} \in [0,1]$ of each edge $(u,v)$ in the dictionary. Setting $\lambda_{(u,v)} = 0$ is equivalent to adding the edge $(u,v)$ to `elements_to_ignore`; the latter option is more efficient, as it results in a smaller model.
5. You can optionally add extra candidate edges not present in the original graph via `additional_edges` $E_{\mathrm{add}}$. Their usage can be penalized in the objective via `additional_edges_lambda` $\lambda_{\mathrm{add}}$, where each additional edge is counted at most once, even if multiple paths use it. See also [additional edges and usage penalty documentation](additional-edges-penalty.md).

!!! note "Choosing `additional_edges_lambda`"
        - If you pass `additional_edges_lambda=None`, the model sets it automatically to:
            $$
            \max\left(1.0,\ 0.1 \cdot \frac{Q_{0.9}(\text{flow values})}{\text{graph width}}\right).
            $$
        - You can still pass any explicit non-negative constant to override this behavior.

!!! info "Generalized objective function"
    Formally, with 3.-5. above, the minimized objective function is:
    $$
    \sum_{(u,v) \in E'} \lambda_{(u,v)} \cdot \left|f(u,v) - \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }w_i\right|
    + \lambda_{\mathrm{add}} \cdot \sum_{e \in E_{\mathrm{add}}} \mathbf{1}[e\ \text{is used by at least one path}].
    $$

!!! note "About additional edges"
    - Additional edges must not already exist in the original graph.
    - Both endpoints of each additional edge must be present in the graph.
    - Additional edges are not included in the edge-error term; they only contribute through the penalty term above.

## 3. Objective-bound trusted edges

In this problem, no edge needs to be covered by a solution path, so the safety optimizations (see [Solver options and optimizations](solver-options-optimizations.md#2-optimizations)), which need a set of *trusted* edges appearing in every optimal solution, have nothing to work with by default. However, an upper bound on the optimum gives such edges.

!!! success "Claim"
    Let $U \geq OPT$, for example the objective value of any feasible solution. Let $e$ be an edge whose error counts in the objective (not in `elements_to_ignore`, not an additional edge), with error scaling factor $\lambda_e > 0$ (1 by default) and flow value $f(e)$, such that $\lambda_e \cdot f(e) > U$. Then in **every** optimal solution, $e$ belongs to some path of positive weight.

    *Proof.* Suppose that no path of positive weight contains $e$ in an optimal solution. Then the flow explained on $e$ is 0, and the error of $e$ alone contributes $\lambda_e \cdot |f(e) - 0| = \lambda_e f(e) > U \geq OPT$ to the objective value. All other terms of the objective function (the errors of the other edges, and the penalty of the additional edges) are non-negative, so the objective value of this solution is larger than $OPT$, a contradiction. $\square$

    Subpath constraints, `cover_every_edge` and additional edges only restrict the set of solutions or add non-negative terms, so the claim holds with them, as long as $U$ is an upper bound on the optimum of the model *with* them.

Thus, the edges $T(U) = \\{e : \lambda_e f(e) > U\\}$ can be added to the trusted edges: every optimal solution is made up of $k$ source-to-sink paths covering them, so the safe sequences of $T(U)$, their assignment to distinct paths, and the fixing of the edges that these paths cannot use are exact. This is done by default (optimization option `optimize_with_objective_bound_trusted_edges`), with $U$ the smallest of:

1. the parameter `objective_upper_bound`, if you know a bound (for example, the objective value of a solution that you found before);
2. the objective values of the following heuristic solutions (optimization option `objective_bound_heuristics`):
    - the greedy decomposition into the $k$ heaviest paths (of maximum bottleneck), of the flow values (`"greedy"`), or of a flow minimizing the sum of the (scaled) absolute differences to the flow values, computed with a linear program (`"min_error_flow_greedy"`); if there are fewer than $k$ such paths, copies of weight 0 are added;
    - the same paths, with weights re-fitted by a small (M)ILP minimizing the objective with the paths fixed (`"+refit"`);
    - if some subpath constraint is not covered by these paths, then a path through its edges is added (the other parts of this path are paths of maximum bottleneck), and the lightest paths are removed (preferring those whose constraints are covered by other paths);
3. if the optimization option `objective_bound_incumbent_time` is set to a positive number of seconds (default `0`, i.e. off), the objective value of the best solution found by the solver within this time: if the solver did not find an optimal solution, and the new bound trusts new edges, then the model is rebuilt with them, and solved within the remaining time limit (the solver option `"time_limit"` bounds the whole process);
4. with [NumPathsOptimization](numpathsoptimization.md), the optimum for $k - 1$ paths (adding a copy of weight 0 of any path gives a solution with $k$ paths of the same objective value). This is passed automatically as `objective_upper_bound`.

!!! warning "Only feasible solutions give upper bounds"
    An upper bound must be the objective value of a solution that is feasible for the full model: exactly $k$ paths, every subpath constraint covered by a path of weight at least `subpath_constraints_min_weight`, every edge covered if `cover_every_edge` is set, the external safe paths (optimization option `"external_safe_paths"`) contained in some paths, the bounds of the variables of the model, and the penalty of the used additional edges. The model checks this for every heuristic and incumbent solution, and recomputes its objective value from its paths and weights; a solution that is not feasible is not used. For example, if the heaviest paths do not cover a subpath constraint, then their (small) error is **not** an upper bound on the optimum of the model with the constraint, and trusting the edges that it gives could make the model infeasible.

With `cover_every_edge=True`, every edge (except the ignored and the additional ones) belongs to every solution, so all these edges are trusted, and no upper bound is needed. With given path weights (`solution_weights_superset`), the trusted edges are not used, since no safe path is fixed to a path with a given weight.

The model records in `solve_statistics` the upper bound (`"objective_upper_bound"`), its source (`"objective_upper_bound_source"`: `"user"`, `"previous_k"`, `"incumbent"`, or the name of a heuristic), the number of edges of $T(U)$ (`"objective_bound_trusted_edges"`), the objective values of all candidates (`"objective_upper_bound_candidates"`), the time spent computing them (`"objective_bound_time"`), and the details of the incumbent phase (`"objective_bound_incumbent_phase"`).

!!! tip "When does this help?"
    The edges in $T(U)$ are those whose flow value exceeds the total error of a (near-)optimal solution. So the optimization helps most when the total error is small compared to the large flow values, as in noisy but mostly consistent graphs. The heuristic bounds are often equal to the optimum. If the total error is larger than most flow values, then few edges are trusted.

::: flowpaths.kleastabserrors
    options:
      filters: 
        - "!^_"
!!! info inline end "See also"

    - [An Optimization Routine for the Number k of Paths](numpathsoptimization.md)
    - [Handling graphs with flows / weights on nodes](node-expanded-digraph.md)

# k-Least Absolute Errors in General Graphs

## 1. Definition

The k-Least Absolute Errors problem on a directed **acyclic** graph (*DAG*) is defined as follows. For a walk $W$ and an edge $(u,v)$, we denote by $W(u,v)$ the number of times that the walk goes through the edge $(u,v)$. If $W(u,v)$ does not contain $(u,v)$ , then $W(u,v) = 0$.

- **INPUT**: 

    - A directed graph $G = (V,E)$, and a *weight function* on $G$, namely weights $f(u,v)$ for every edge $(u,v)$ of $G$. The weights are arbitrary non-negative numbers and do not need to satisfy flow conservation.
    - $k \in \mathbb{Z}$

- **OUTPUT**: A number $k$ of walks $W_1,\dots,W_k$, starting in some node in $S$ and ending in some node in $T$, with a weight $w_i$ associated to each $P_i$, that minimize the objective function:
$$
\sum_{(u,v) \in E} \left|f(u,v) - \sum_{i \in \\{1,\dots,k\\}}w_i \cdot W_i(u,v)\right|.
$$

!!! success "Note"
    - This class support also graphs with **flow values on nodes**. Set the parameter `flow_attr_origin = "node"`. For details on how these are handled internally, see [Handling graphs with flows / weights on nodes](node-expanded-digraph.md).
    - The graph may have more than one source or sink nodes, in which case the solution paths are just required to start in any source node, and end in any sink node.
    - You can pass `k=None` to automatically set `k` to the graph width. If `subset_constraints` are provided, width is computed under those constraints.

## 2. Generalizations

This class implements a more general version, as follows:

1. This class supports adding subset constraints, that is, lists of edges that must appear in some solution path. See [Subset constraints](subset-constraints.md) for details.
2. The paths can start/end not only in source/sink nodes, but also in given sets of start/end nodes (set parameters `additional_starts` and `additional_ends`). See also [Additional start/end nodes](additional-start-end-nodes.md).
3. The above summation can happen only over a given subset $E' \subseteq E$ of the edges (set parameter `elements_to_ignore` to be $E \setminus E'$), 
4. The error (i.e. the above absolute of the difference) of every edge can contribute differently to the objective function, according to a scale factor $\in [0,1]$. Set these via a dictionary that you pass to `error_scaling`, which stores the scale factor $\lambda_{(u,v)} \in [0,1]$ of each edge $(u,v)$ in the dictionary. Setting $\lambda_{(u,v)} = 0$ is equivalent to adding the edge $(u,v)$ to `elements_to_ignore`; the latter option is more efficient, as it results in a smaller model.
5. You can optionally add extra candidate edges not present in the original graph via `additional_edges` $E_{\mathrm{add}}$. Their usage can be penalized in the objective via `additional_edges_lambda` $\lambda_{\mathrm{add}}$, where each additional edge is counted at most once, even if multiple walks use it. See also [additional edges and usage penalty documentation](additional-edges-penalty.md).

!!! note "Choosing `additional_edges_lambda`"
        - If you pass `additional_edges_lambda=None`, the model sets it automatically to:
            $$
            \max\left(1.0,\ 0.1 \cdot \frac{Q_{0.9}(\text{flow values})}{\text{graph width}}\right).
            $$
        - You can still pass any explicit non-negative constant to override this behavior.

!!! info "Generalized objective function"
    Formally, with 3.-5. above, the minimized objective function is:
    $$
    \sum_{(u,v) \in E'} \lambda_{(u,v)} \cdot \left|f(u,v) - \sum_{i \in \\{1,\dots,k\\}} w_i \cdot W_i(u,v)\right|
    + \lambda_{\mathrm{add}} \cdot \sum_{e \in E_{\mathrm{add}}} \mathbf{1}[e\ \text{is used by at least one walk}].
    $$

!!! note "About additional edges"
    - Additional edges must not already exist in the original graph.
    - Both endpoints of each additional edge must be present in the graph.
    - Additional edges are not included in the edge-error term; they only contribute through the penalty term above.

## 3. Objective-bound trusted edges

As in [k-Least Absolute Errors on DAGs](k-least-absolute-errors.md#3-objective-bound-trusted-edges), if $U$ is an upper bound on the optimum, then every edge $e$ whose error counts in the objective, with $\lambda_e \cdot f(e) > U$, belongs to a walk of positive weight in every optimal solution (otherwise its error alone would be $\lambda_e f(e) > U \geq OPT$). These edges are added to the trusted edges for the safe sequences (by default; optimization option `optimize_with_objective_bound_trusted_edges`). The upper bound $U$ is the smallest of the parameter `objective_upper_bound`, the objective values of heuristic solutions, the incumbent after `objective_bound_incumbent_time` seconds (if set), and, with [NumPathsOptimization](numpathsoptimization.md), the optimum for $k - 1$ walks. See the [DAG version](k-least-absolute-errors.md#3-objective-bound-trusted-edges) for the proof, the details, and the statistics recorded in `solve_statistics`.

In graphs with cycles, the greedy heuristic finds walks of maximum bottleneck, and extends every walk with cycles through its nodes as long as this decreases the absolute errors (at most as many times as the model allows every edge to be traversed). If a subset constraint is not covered by the walks, then a walk is extended with a closed detour through the edges of the constraint that it does not use, if possible, and otherwise a walk through the constraint replaces the lightest walks. Every heuristic or incumbent solution is used only if it is feasible for the full model (exactly $k$ walks, the subset constraints covered by walks of weight at least `subset_constraints_min_weight`, the bounds of the variables of the model, and the penalty of the used additional edges).

::: flowpaths.kleastabserrorscycles
    options:
      filters: 
        - "!^_"
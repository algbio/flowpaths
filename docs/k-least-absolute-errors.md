!!! info inline end "See also"

    - [k-Least Absolute Errors in General Graphs](k-least-absolute-errors-cycles.md)
    - [An Optimization Routine for the Number k of Paths](numpathsoptimization.md)
    - [Handling graphs with flows / weights on nodes](node-expanded-digraph.md)

# k-Least Absolute Errors

## 1. Definition

The k-Least Absolute Errors problem on a directed **acyclic** graph (*DAG*) is defined as follows:

- **INPUT**: 

    - A directed graph $G = (V,E)$, and a *weight function* on $G$, namely weights $f(u,v)$ for every edge $(u,v)$ of $G$. The weights are arbitrary non-negative numbers and do not need to satisfy flow conservation.
    - $k \in \mathbb{Z}_+$

- **OUTPUT**: A list of $k$ source-to-sink paths, $P_1,\dots,P_k$, with a weight $w_i$ associated to each $P_i$, that minimize the objective function:
$$
\sum_{(u,v) \in E} \left|f(u,v) - \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }w_i\right|.
$$

For example, the weights of the graph below are not a flow: weight 3 enters node $a$, but weight $3 + 4 = 7$ exits it. The three paths, of weights 1, 3 and 7, are an optimal solution for $k=3$. The errors of the edges are in red, and their sum is $1 + 3 + 1 = 5$. See [Choosing a model](choosing-a-model.md#2-the-weights-have-errors) for a comparison with other models on this graph.

![Three paths, with errors of 1, 3 and 1 on three edges](figures/klae-light.svg#only-light){ width="500" }![Three paths, with errors of 1, 3 and 1 on three edges](figures/klae-dark.svg#only-dark){ width="500" }

!!! success "Note"
    - This class also supports graphs with **flow values on nodes**. Set the parameter `flow_attr_origin = "node"`. For details on how these are handled internally, see [Handling graphs with flows / weights on nodes](node-expanded-digraph.md).
    - The graph may have more than one source or sink nodes, in which case the solution paths are just required to start in any source node, and end in any sink node.
    - You can pass `k=None` to automatically set `k` to the graph width. If `subpath_constraints` are provided, width is computed under those constraints.

!!! note "Integer weights by default"
    If all flow values are integers, the weights are integers by default, otherwise real numbers (see [Weight type](weight-type.md)). Pass `weight_type=float` for real weights, which can give a smaller error.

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


::: flowpaths.kleastabserrors
    options:
      filters: 
        - "!^_"
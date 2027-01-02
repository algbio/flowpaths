!!! info inline end "See also"

    - [k-Least Absolute Errors in DAGs](k-least-absolute-errors.md)
    - [An Optimization Routine for the Number k of Paths](numpathsoptimization.md)
    - [Handling graphs with flows / weights on nodes](node-expanded-digraph.md)

# k-Least Absolute Errors in General Graphs

## 1. Definition

The k-Least Absolute Errors problem on a directed graph, possibly with cycles, is defined as follows. For a walk $W$ and an edge $(u,v)$, we denote by $W(u,v)$ the number of times that the walk goes through the edge $(u,v)$. If $W$ does not contain $(u,v)$, then $W(u,v) = 0$.

- **INPUT**: 

    - A directed graph $G = (V,E)$.
    - Node subsets $S \subseteq V$ and $T \subseteq V$, where the walks are allowed to start and allowed to end, respectively.
    - A *weight function* on $G$, namely weights $f(u,v)$ for every edge $(u,v)$ of $G$. The weights are arbitrary non-negative numbers and do not need to satisfy flow conservation.
    - $k \in \mathbb{Z}_+$

- **OUTPUT**: A number $k$ of walks $W_1,\dots,W_k$, starting in some node in $S$ and ending in some node in $T$, with a weight $w_i$ associated to each $W_i$, that minimize the objective function:
$$
\sum_{(u,v) \in E} \left|f(u,v) - \sum_{i \in \\{1,\dots,k\\}}w_i \cdot W_i(u,v)\right|.
$$

For example, the weights of the graph below are not a flow: weight $9 + 3 = 12$ enters node $a$, but weight 10 exits it. The walks $s,a,b,a,b,c,t$ and $s,a,b,t$, of weights 3 and 4, are an optimal solution for $k=2$. The errors of the edges are in red, and their sum is $2 + 1 = 3$.

![Two walks, with errors of 2 and 1 on two edges](figures/cycle-klae-light.svg#only-light){ width="500" }![Two walks, with errors of 2 and 1 on two edges](figures/cycle-klae-dark.svg#only-dark){ width="500" }

!!! success "Note"
    - This class also supports graphs with **flow values on nodes**. Set the parameter `flow_attr_origin = "node"`. For details on how these are handled internally, see [Handling graphs with flows / weights on nodes](node-expanded-digraph.md).
    - The graph may have more than one source or sink nodes, in which case the solution walks are just required to start in any source node, and end in any sink node.
    - You can pass `k=None` to automatically set `k` to the graph width. If `subset_constraints` are provided, width is computed under those constraints.

!!! note "Integer weights by default"
    If all flow values are integers, the weights are integers by default, otherwise real numbers (see [Weight type](weight-type.md)). Pass `weight_type=float` for real weights, which can give a smaller error.

## 2. Generalizations

This class implements a more general version, as follows:

1. This class supports adding subset constraints, that is, sets of edges that must appear together in some solution walk. See [Subset constraints](subset-constraints.md) for details.
2. The walks can start/end not only in source/sink nodes, but also in given sets of start/end nodes (set parameters `additional_starts` and `additional_ends`). See also [Additional start/end nodes](additional-start-end-nodes.md).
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


::: flowpaths.kleastabserrorscycles
    options:
      filters: 
        - "!^_"
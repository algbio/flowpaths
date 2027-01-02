# k-Minimum Path Error in General Graphs

!!! info inline end "See also"

    - [k-Minimum Path Error in DAGs](k-min-path-error.md)
    - [An Optimization Routine for the Number k of Paths](numpathsoptimization.md)
    - [Handling graphs with flows / weights on nodes](node-expanded-digraph.md)

The k-Minimum Path Error problem tries to model cases where the weight along a walk is not constant. As such, edges that appear in more solution walks will be allowed to have a higher error (i.e. difference between their input weight/flow value and the sum of the weights of the walks that use them). More formally, walks now receive also a *slack*, which intuitively models how much the weight along a walk can vary. Ideally, we can decompose the weighted graphs with $k$ walks that overall have small slack values.

## 1. Definition

The k-Minimum Path Error problem on a directed graph, possibly with cycles, is defined as follows. For a walk $W$ and an edge $(u,v)$, we denote by $W(u,v)$ the number of times that the walk goes through the edge $(u,v)$. If $W$ does not contain $(u,v)$, then $W(u,v) = 0$.

- **INPUT**: 

    - A directed graph $G = (V,E)$.
    - Node subsets $S \subseteq V$ and $T \subseteq V$, where the walks are allowed to start and allowed to end, respectively.
    - A *weight function* on $G$, namely weights $f(u,v)$ for every edge $(u,v)$ of $G$. The weights are arbitrary non-negative numbers and do not need to satisfy flow conservation.
    - $k \in \mathbb{Z}_+$.

- **OUTPUT**: A list of $k$ walks $W_1,\dots,W_k$, starting in some node in $S$ and ending in some node in $T$, with a weight $w_i$, and a slack $\rho_i$ associated to each $W_i$, that satisfy the constraint
$$
\left|f(u,v) - \sum_{i \in \\{1,\dots,k\\}} w_i \cdot W_i(u,v)\right| \leq \sum_{i \in \\{1,\dots,k\\}}\rho_i\cdot W_i(u,v), ~\forall (u,v) \in E,
$$
and minimize the objective function
$$
\rho_1 + \cdots + \rho_k.
$$

For example, the weights of the graph below are not a flow: weight $9 + 3 = 12$ enters node $a$, but weight 10 exits it. The walks $s,a,b,a,b,c,t$ and $s,a,b,t$, of weights 4 and 4, and slacks 1 and 0, are an optimal solution for $k=2$ and integer weights. For example, the first walk goes twice through the edge $(a,b)$, so the error of this edge can be at most $2 \cdot 1 = 2$.

![Two walks, one of them with a width that varies along the walk](figures/cycle-kmpe-light.svg#only-light){ width="500" }![Two walks, one of them with a width that varies along the walk](figures/cycle-kmpe-dark.svg#only-dark){ width="500" }

!!! success "Note"
    - This class also supports graphs with **flow values on nodes**. Set the parameter `flow_attr_origin = "node"`. For details on how these are handled internally, see [Handling graphs with flows / weights on nodes](node-expanded-digraph.md).
    - The graph may have more than one source or sink nodes, in which case the solution walks are just required to start in any source node, and end in any sink node.

!!! note "Real weights by default"
    The weights and slacks are real numbers by default, also if all flow values are integers (see [Weight type](weight-type.md)). Pass `weight_type=int` for integer weights and slacks.

## 2. Generalizations

This class implements a more general version, as follows:

1. The walks can start/end not only in source/sink nodes, but also in given sets of start/end nodes (set parameters `additional_starts` and `additional_ends`). See also [Additional start/end nodes](additional-start-end-nodes.md).
2. This class supports adding subset constraints, that is, sets of edges that must appear together in some solution walk. See [Subset constraints](subset-constraints.md) for details.
3. The above constraint can happen only over a given subset $E' \subseteq E$ of the edges (set parameter `elements_to_ignore` to be $E \setminus E'$). See also [ignoring edges documentation](ignoring-edges.md).
4. The error (i.e. the above absolute of the difference) of every edge can contribute differently to the objective function, according to a scale factor $\in [0,1]$. Set these via a dictionary that you pass to `error_scaling`, which stores the scale factor $\lambda_{(u,v)} \in [0,1]$ of each edge $(u,v)$ in the dictionary. Setting $\lambda_{(u,v)} = 0$ will add the edge $(u,v)$ to `elements_to_ignore`, because the constraint for $(u,v)$ becomes always true. See also [ignoring edges documentation](ignoring-edges.md).
5. You can optionally add extra candidate edges not present in the original graph via `additional_edges` $E_{\mathrm{add}}$. Their usage can be penalized in the objective via `additional_edges_lambda` $\lambda_{\mathrm{add}}$, where each additional edge is counted at most once, even if it is used multiple times across one or more walks. See also [additional edges and usage penalty documentation](additional-edges-penalty.md).

!!! note "Choosing `additional_edges_lambda`"
    - If you pass `additional_edges_lambda=None`, the model sets it automatically to:
        $$
        \max\left(1.0,\ 0.1 \cdot \frac{Q_{0.9}(\text{flow values})}{\text{graph width}}\right).
        $$
    - You can still pass any explicit non-negative constant to override this behavior.

!!! info "Generalized constraint"
    Formally, the constraint generalized as in 3. and 4. above is:
    $$
    \lambda_{(u,v)} \cdot \left|f(u,v) - \sum_{i \in \\{1,\dots,k\\}}w_i \cdot W_i(u,v)\right| \leq \sum_{i \in \\{1,\dots,k\\}}\rho_i \cdot W_i(u,v), ~\forall (u,v) \in E'.
    $$

!!! info "Generalized objective function"
    With additional edges enabled, the minimized objective becomes:
    $$
    \rho_1 + \cdots + \rho_k
    + \lambda_{\mathrm{add}} \cdot \sum_{e \in E_{\mathrm{add}}} \mathbf{1}[e\ \text{is used by at least one walk}].
    $$

!!! note "About additional edges"
    - Additional edges must not already exist in the original graph.
    - Both endpoints of each additional edge must be present in the graph.
    - Additional edges are not included in the edge-error constraints; they only contribute through the penalty term above.
    - In node-weighted mode, additional edges are interpreted in the original graph and then expanded internally in the node-expanded graph.

!!! warning "A lowerbound on $k$"
    The value of $k$ must be at least the edge width of the graph, meaning the minimum number of walks to cover all the edges in $E'$, except those edges $(u,v)$ for which $\lambda_{u,v} = 0$. This value always gives a feasible model. 
    
    If you do not know this lower bound, you can pass `k = None` and the model will automatically set `k` to this lowerbound value.
    If subset constraints are provided, this width is computed under those constraints.

## 3. References

1. Fernando H. C. Dias, Alexandru I. Tomescu
[**Accurate Flow Decomposition via Robust Integer Linear Programming**](https://doi.org/10.1109/TCBB.2024.3433523)
IEEE/ACM Transactions on Computational Biology and Bioinformatics 21(6), 1955-1964, 2024 [(preprint)](https://researchportal.helsinki.fi/files/325850154/TCBB3433523.pdf)

2. Francisco Sena, Alexandru I. Tomescu
[**Fast and Flexible Flow Decompositions in General Graphs via Dominators**](https://arxiv.org/abs/2511.19153), arXiv, 2025

::: flowpaths.kminpatherrorcycles
    options:
      filters: 
        - "!^_"
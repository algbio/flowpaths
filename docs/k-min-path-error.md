# k-Minimum Path Error

!!! info inline end "See also"

    - [k-Minimum Path Error in General Graphs](k-min-path-error-cycles.md)
    - [An Optimization Routine for the Number k of Paths](numpathsoptimization.md)
    - [Handling graphs with flows / weights on nodes](node-expanded-digraph.md)

The k-Minimum Path Error problem tries to model cases where the weight along a path is not constant. As such, edges that appear in more solution paths will be allowed to have a higher error (i.e. difference between their input weight/flow value and the sum of the weights of the paths that use them). More formally, paths now receive also a *slack*, which intuitively models how much the weight along a path can vary. Ideally, we can decompose the weighted graphs with $k$ paths that overall have small slack values.

## 1. Definition

The k-Minimum Path Error problem on a directed **acyclic** graph (*DAG*) is defined as follows:

- **INPUT**: 

    - A directed graph $G = (V,E)$, and a *weight function* on $G$, namely weights $f(u,v)$ for every edge $(u,v)$ of $G$. The weights are arbitrary non-negative numbers and do not need to satisfy flow conservation.
    - $k \in \mathbb{Z}_+$

- **OUTPUT**: A list of $k$ source-to-sink paths, $P_1,\dots,P_k$, with a weight $w_i$, and a slack $\rho_i$ associated to each $P_i$, that satisfy the constraint
$$
\left|f(u,v) - \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }w_i\right| \leq \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }\rho_i, ~\forall (u,v) \in E,
$$
and minimize the objective function
$$
\rho_1 + \cdots + \rho_k.
$$

For example, the weights of the graph below are not a flow: weight 3 enters node $a$, but weight $3 + 4 = 7$ exits it. The three paths, of weights 3, 2 and 7, and slacks 1, 1 and 0, are an optimal solution for $k=3$ and integer weights. In the picture, the width of a path varies along the path, by at most its slack. See [Choosing a model](choosing-a-model.md#2-the-weights-have-errors) for a comparison with other models on this graph.

![Three paths, two of them with a width that varies along the path](figures/kmpe-light.svg#only-light){ width="500" }![Three paths, two of them with a width that varies along the path](figures/kmpe-dark.svg#only-dark){ width="500" }

!!! success "Note"
    - This class also supports graphs with **flow values on nodes**. Set the parameter `flow_attr_origin = "node"`. For details on how these are handled internally, see [Handling graphs with flows / weights on nodes](node-expanded-digraph.md).
    - The graph may have more than one source or sink nodes, in which case the solution paths are just required to start in any source node, and end in any sink node.

!!! note "Real weights by default"
    The weights and slacks are real numbers by default, also if all flow values are integers (see [Weight type](weight-type.md)). Pass `weight_type=int` for integer weights and slacks.

    With the default solver, CP-SAT, the paths are found with weights and slacks in steps of 0.01, and then the best real weights and slacks for these paths are computed. The objective value is thus larger than the optimum by at most `solve_statistics["objective_error_limit"]`. See [Solver options](solver-options-optimizations.md#11-the-cp-sat-solver-and-the-automatic-choice-of-the-solver) to change the step or the solver.

## 2. Generalizations

This class implements a more general version, as follows:

1. The paths can start/end not only in source/sink nodes, but also in given sets of start/end nodes (set parameters `additional_starts` and `additional_ends`). See also [Additional start/end nodes](additional-start-end-nodes.md).
2. This class supports adding subpath constraints, that is, lists of edges that must appear in some solution path. See [Subpath constraints](subpath-constraints.md) for details.
3. The above constraint can happen only over a given subset $E' \subseteq E$ of the edges (set parameter `elements_to_ignore` to be $E \setminus E'$). See also [ignoring edges documentation](ignoring-edges.md).
4. The error (i.e. the above absolute of the difference) of every edge can contribute differently to the objective function, according to a scale factor $\in [0,1]$. Set these via a dictionary that you pass to `error_scaling`, which stores the scale factor $\lambda_{(u,v)} \in [0,1]$ of each edge $(u,v)$ in the dictionary. Setting $\lambda_{(u,v)} = 0$ will add the edge $(u,v)$ to `elements_to_ignore`, because the constraint for $(u,v)$ becomes always true. See also [ignoring edges documentation](ignoring-edges.md).
5. Another way to relax the constraint is to allow also some looseness in the slack value, based on the length of the solution path. Intuitively, suppose that longer paths have even higher variance in their weight across the edges of the path, while shorter paths less. Formally, suppose that we have a function $\alpha : \mathbb{N} \rightarrow \mathbb{R}^+$ that for every solution path length $\ell$, it returns a multiplicative factor $\alpha(\ell)$. Then, we can multiply each path slack $\rho_i$ by $\alpha(|P_i|)$ in the constraint of the problem (where $|P_i|$ denotes the length of solution path $P_i$). In the above example, we could set $\alpha(\ell) > 1$ for "large" lengths $\ell$. Note that in this model we keep the same objective function (i.e. sum of slacks), and thus this multiplier has no effect on the objective value. You can pass the function $\alpha$ to the class as a piecewise encoding, via parameters `path_length_ranges` and `path_length_factors`, see [kMinPathError()](k-min-path-error.md#flowpaths.kminpatherror.kMinPathError). This needs `weight_type=int`.
6. You can optionally add extra candidate edges not present in the original graph via `additional_edges` $E_{\mathrm{add}}$. Their usage can be penalized in the objective via `additional_edges_lambda` $\lambda_{\mathrm{add}}$, where each additional edge is counted at most once, even if multiple paths use it. See also [additional edges and usage penalty documentation](additional-edges-penalty.md).

!!! note "Choosing `additional_edges_lambda`"
    - If you pass `additional_edges_lambda=None`, the model sets it automatically to:
        $$
        \max\left(1.0,\ 0.1 \cdot \frac{Q_{0.9}(\text{flow values})}{\text{graph width}}\right).
        $$
    - You can still pass any explicit non-negative constant to override this behavior.

!!! info "Generalized constraint"
    Formally, the constraint generalized as in 3., 4. and 5. above is:
    $$
    \lambda_{(u,v)} \cdot \left|f(u,v) - \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }w_i\right| \leq \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }\rho_i \cdot \alpha(|P_i|), ~\forall (u,v) \in E'.
    $$

!!! info "Generalized objective function"
    With additional edges enabled, the minimized objective becomes:
    $$
    \rho_1 + \cdots + \rho_k
    + \lambda_{\mathrm{add}} \cdot \sum_{e \in E_{\mathrm{add}}} \mathbf{1}[e\ \text{is used by at least one path}].
    $$

!!! note "About additional edges"
    - Additional edges must not already exist in the original graph.
    - Both endpoints of each additional edge must be present in the graph.
    - Additional edges are not included in the edge-error constraints; they only contribute through the penalty term above.
    - In node-weighted mode, additional edges are interpreted in the original graph and then expanded internally in the node-expanded graph.

!!! warning "A lowerbound on $k$"
    The value of $k$ must be at least the edge width of the graph, meaning the minimum number of paths to cover all the edges in $E'$, except those edges $(u,v)$ for which $\lambda_{u,v} = 0$. This value always gives a feasible model. 
    
    If you do not know this lower bound, you can pass `k = None` and the model will automatically set `k` to this lowerbound value.
    If subpath constraints are provided, this width is computed under those constraints.

## 3. References

1. Fernando H. C. Dias, Alexandru I. Tomescu
[**Accurate Flow Decomposition via Robust Integer Linear Programming**](https://doi.org/10.1109/TCBB.2024.3433523)
IEEE/ACM Transactions on Computational Biology and Bioinformatics 21(6), 1955-1964, 2024 [(preprint)](https://researchportal.helsinki.fi/files/325850154/TCBB3433523.pdf)

::: flowpaths.kminpatherror
    options:
      filters: 
        - "!^_"
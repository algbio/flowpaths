!!! info inline end "See also"

    - [k-Least Squares in DAGs](k-least-squares.md)
    - [An Optimization Routine for the Number k of Paths](numpathsoptimization.md)
    - [Handling graphs with flows / weights on nodes](node-expanded-digraph.md)

# k-Least Squares in General Graphs

## 1. Definition

The k-Least Squares problem on a general directed graph, possibly with cycles, is defined as follows. For a walk $W$ and an edge $(u,v)$, we denote by $W(u,v)$ the number of times that the walk goes through the edge $(u,v)$. If $W$ does not contain $(u,v)$, then $W(u,v) = 0$.

- **INPUT**: 

    - A directed graph $G = (V,E)$, and a *weight function* on $G$, namely weights $f(u,v)$ for every edge $(u,v)$ of $G$. The weights are arbitrary non-negative numbers and do not need to satisfy flow conservation.
    - $k \in \mathbb{Z}$

- **OUTPUT**: A number $k$ of walks $W_1,\dots,W_k$, starting in some node in $S$ and ending in some node in $T$, with a weight $w_i$ associated to each $W_i$, that minimize the objective function:
$$
\sum_{(u,v) \in E} \left(f(u,v) - \sum_{i \in \\{1,\dots,k\\}}w_i \cdot W_i(u,v)\right)^2.
$$

!!! success "Note"
    - This class support also graphs with **flow values on nodes**. Set the parameter `flow_attr_origin = "node"`. For details on how these are handled internally, see [Handling graphs with flows / weights on nodes](node-expanded-digraph.md).
    - The graph may have more than one source or sink nodes, in which case the solution walks are just required to start in any source node, and end in any sink node.
    - You can pass `k=None` to automatically set `k` to the graph width. If `subset_constraints` are provided, width is computed under those constraints.

!!! warning "Solvers"
    As for [k-Least Squares in DAGs](k-least-squares.md), with Gurobi, and with CP-SAT for integer weights and integer flow values, the model is solved exactly, while with HiGHS (which cannot solve mixed-integer quadratic programs) the model minimizes a piecewise-linear outer approximation of the squares, controlled by the parameters `exact` and `least_squares_breakpoints`. See [Section 3 of k-Least Squares](k-least-squares.md#3-solving-with-highs-piecewise-linear-outer-approximation). In both cases, `get_objective_value()` returns the least-squares objective value of the returned solution, computed exactly.

!!! note "Integer weights by default, if the flow values are integers"
    By default (`weight_type="auto"`), the weights are integers if all flow values are integers, as in most other models. The minimum error is then slightly larger than with real weights (see [Weight type](weight-type.md#3-when-integer-weights-change-the-answer)). Pass `weight_type=float` for real weights.

## 2. Generalizations

This class implements a more general version, as follows:

1. This class supports adding subset constraints, that is, lists of edges that must appear in some solution walk. See [Subset constraints](subset-constraints.md) for details.
2. The walks can start/end not only in source/sink nodes, but also in given sets of start/end nodes (set parameters `additional_starts` and `additional_ends`). See also [Additional start/end nodes](additional-start-end-nodes.md).
3. The above summation can happen only over a given subset $E' \subseteq E$ of the edges (set parameter `elements_to_ignore` to be $E \setminus E'$), 
4. The squared error of every edge can contribute differently to the objective function, according to a scale factor $\in [0,1]$. Set these via a dictionary that you pass to `error_scaling`, which stores the scale factor $\lambda_{(u,v)} \in [0,1]$ of each edge $(u,v)$ in the dictionary. Setting $\lambda_{(u,v)} = 0$ is equivalent to adding the edge $(u,v)$ to `elements_to_ignore`; the latter option is more efficient, as it results in a smaller model.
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
    \sum_{(u,v) \in E'} \lambda_{(u,v)} \cdot \left(f(u,v) - \sum_{i \in \\{1,\dots,k\\}} w_i \cdot W_i(u,v)\right)^2
    + \lambda_{\mathrm{add}} \cdot \sum_{e \in E_{\mathrm{add}}} \mathbf{1}[e\ \text{is used by at least one walk}].
    $$

!!! note "About additional edges"
    - Additional edges must not already exist in the original graph.
    - Both endpoints of each additional edge must be present in the graph.
    - Additional edges are not included in the edge-error term; they only contribute through the penalty term above.

!!! success "Exact reductions from an upper bound on the optimum"
    If you pass an upper bound $U \geq OPT$ as `objective_upper_bound` (e.g. the objective value of any feasible solution), then every edge $e \in E'$ with $\lambda_e f(e)^2 > U$ is added to the trusted edges for safety, because a solution not covering $e$ has objective value at least $\lambda_e f(e)^2 > U \geq OPT$. See [Section 4 of k-Least Squares](k-least-squares.md#4-exact-reductions-from-an-upper-bound-on-the-optimum).

::: flowpaths.kleastsquarescycles
    options:
      filters: 
        - "!^_"

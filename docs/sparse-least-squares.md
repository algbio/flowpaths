!!! info inline end "See also"

    - [k-Least Absolute Errors](k-least-absolute-errors.md)
    - [Minimum Flow Decomposition](minimum-flow-decomposition.md)
    - [k-Minimum Path Error](k-min-path-error.md)

# Sparse Least-Squares Error

## 1. Definition

The Sparse Least-Squares Error problem (also called Sparse Flow Decomposition) on a directed **acyclic** graph (*DAG*) is defined as follows:

- **INPUT**: A directed graph $G = (V,E)$, and a *weight function* on $G$, namely weights $f(u,v)$ for every edge $(u,v)$ of $G$. The weights are arbitrary non-negative numbers and do not need to satisfy flow conservation.

- **OUTPUT**: A *small* number $k$ of source-to-sink paths, $P_1,\dots,P_k$, with a weight $w_i \geq 0$ associated to each $P_i$, that minimize the sum of the squared errors:
$$
\sum_{(u,v) \in E} \left(f(u,v) - \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }w_i\right)^2.
$$

If $f$ satisfies flow conservation, any flow decomposition of $f$ is an optimal solution, with objective value zero. The problem thus covers both exact and inexact flow decompositions.

!!! success "Note"
    - Unlike $k$-Least Absolute Errors, the number $k$ of paths is **not** an input of the model. Sparsity is not enforced as a constraint, but obtained from the algorithm used to solve the problem, see [Section 2](#2-solution-method). As a consequence, the solution is not guaranteed to have the minimum number of paths.
    - The graph may have more than one source or sink nodes, in which case the solution paths are just required to start in any source node, and end in any sink node.

## 2. Solution method

The model implements the method of [Besançon, 2025](references.md), based on the Frank-Wolfe algorithm.

### 2.1 Formulation over the path polytope

For every edge $e \in E$, let $r_e = f(e)$, so that $r \in \mathbb{R}^{|E|}$ is the vector of input weights. Every source-to-sink path $P$ of $G$ is identified with its incidence vector $v_P \in \{0,1\}^{|E|}$, and $\mathcal{X}$ denotes the set of these incidence vectors. Path weights $w_1,\dots,w_k$ then give the reconstructed weights $x = \sum_{i=1}^{k} w_i v_{P_i}$, which lie in the *conic hull* of $\mathcal{X}$.

To optimize over the *convex hull* $\mathrm{conv}(\mathcal{X})$ instead, the input weights are scaled by a factor $\tau \geq 0$, and the problem becomes $\min_{x \in \mathrm{conv}(\mathcal{X}),\, \tau \geq 0} \frac{1}{2} \lVert x - \tau r \rVert^2$. The optimal scaling is $\tau = \langle x, r \rangle / \lVert r \rVert^2$, which gives the problem solved by the model:
$$
\min_{x \in \mathrm{conv}(\mathcal{X})} ~ \frac{1}{2|E|} \left\lVert x - \frac{\langle x, r \rangle}{\lVert r \rVert^2} \, r \right\rVert^2.
$$

This is a smooth convex problem. Its *linear minimization oracle*, $\min_{v \in \mathcal{X}} \langle c, v \rangle$ for edge costs $c$, is a shortest source-to-sink path in the DAG (with possibly negative edge costs), computed by dynamic programming in topological order in $O(|V| + |E|)$ time.

### 2.2 Blended Pairwise Conditional Gradient

The problem is solved with the Blended Pairwise Conditional Gradient (BPCG) algorithm. Every iterate $x_t$ is kept as a convex combination $x_t = \sum_{v \in \mathcal{S}_t} \lambda_v v$ of the paths in an *active set* $\mathcal{S}_t \subseteq \mathcal{X}$. At each iteration, the algorithm either:

- adds the shortest path for the current gradient $\nabla f(x_t)$ to the active set (a *Frank-Wolfe step*), or
- moves weight from the worst active path to the best active path (a *pairwise step*), which removes the worst path when all of its weight is moved.

The step size is computed exactly with a closed-form line search. The active set stays small in practice, and it gives the solution paths. The algorithm stops when the Frank-Wolfe gap $\langle \nabla f(x_t), x_t - v_t \rangle$, where $v_t$ is the shortest path for the current gradient, is at most a tolerance $\varepsilon$ (status `"optimal"`), or when an iteration or time limit is reached.

### 2.3 Recovering the path weights

Given the final iterate $x = \sum_{v \in \mathcal{S}} \lambda_v v$, the solution weights are rescaled back to the magnitude of the input with
$$
\alpha = \frac{\langle x, r \rangle}{\lVert x \rVert^2}, \qquad w_v = \alpha \lambda_v ~~ \forall v \in \mathcal{S},
$$
where $\alpha$ minimizes $\lVert \alpha x - r \rVert^2$. With `weight_type=int`, the weights $w_v$ are rounded to the nearest integer, and paths with weight zero are removed.

!!! note "Early stopping"
    With the optimization option `"early_stopping": True` (the default), the solver checks at every iteration whether the rounded weights $\mathrm{round}(\alpha \lambda_v)$ reconstruct the input weights exactly. If they do, it stops with status `"early_stopping"` and returns these integer-valued weights, with zero loss. This often reduces the number of iterations substantially when the input is an exact flow with integer values.

!!! warning "Rounding"
    Rounding the weights with `weight_type=int` happens after the optimization. When the solver stops for another reason than early stopping, the reported loss of an integer solution can thus be positive, even when the input weights satisfy flow conservation.

## 3. Solving the problem

We create the graph as a [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html), with an attribute `flow` for every edge storing its weight. The graph below satisfies flow conservation.

``` mermaid
flowchart LR
    s((s))
    a((a))
    b((b))
    c((c))
    d((d))
    t((t))
    s -->|6| a
    a -->|2| b
    s -->|7| b
    a -->|4| c
    b -->|9| c
    c -->|6| d
    d -->|6| t
    c -->|7| t
```

``` python
import flowpaths as fp
import networkx as nx

graph = nx.DiGraph()
graph.add_edge("s", "a", flow=6)
graph.add_edge("s", "b", flow=7)
graph.add_edge("a", "b", flow=2)
graph.add_edge("a", "c", flow=4)
graph.add_edge("b", "c", flow=9)
graph.add_edge("c", "d", flow=6)
graph.add_edge("c", "t", flow=7)
graph.add_edge("d", "t", flow=6)

sfd_model = fp.SparseFlowDecomp(graph, flow_attr="flow", weight_type=int)
sfd_model.solve()

if sfd_model.is_solved():
    print(sfd_model.get_solution())
    print(sfd_model.solve_statistics)
```

The solution is a dictionary with keys `"paths"` (each path a list of nodes), `"weights"`, and `"loss"` (the sum of squared errors from [Section 1](#1-definition)):

``` python
{'paths': [['s', 'a', 'c', 't'], ['s', 'b', 'c', 'd', 't'], ['s', 'a', 'b', 'c', 't'], ['s', 'b', 'c', 't']],
 'weights': [4, 6, 2, 1],
 'loss': 0.0}
```

This decomposition into 4 paths, in red, orange, blue and green, reconstructs the flow exactly. Here, the solver stops after 4 iterations with status `"early_stopping"`. A [Minimum Flow Decomposition](minimum-flow-decomposition.md) of the same graph has 3 paths: the model finds a sparse decomposition, but not necessarily one with the minimum number of paths.

``` mermaid
flowchart LR
    s((s))
    a((a))
    b((b))
    c((c))
    d((d))
    t((t))
    s -->|4| a
    a -->|4| c
    c -->|4| t
    linkStyle 0,1,2 stroke:red,stroke-width:3;
    s -->|6| b
    b -->|6| c
    c -->|6| d
    d -->|6| t
    linkStyle 3,4,5,6 stroke:orange,stroke-width:3;
    s -->|2| a
    a -->|2| b
    b -->|2| c
    c -->|2| t
    linkStyle 7,8,9,10 stroke:blue,stroke-width:3;
    s -->|1| b
    b -->|1| c
    c -->|1| t
    linkStyle 11,12,13 stroke:green,stroke-width:3;
```

The statistics in `sfd_model.solve_statistics` contain the solve time, the number of iterations, the status (`"optimal"`, `"early_stopping"`, `"max_iterations"` or `"time_limit"`), the final value of the objective of [Section 2.1](#21-formulation-over-the-path-polytope), and the final Frank-Wolfe gap.

See also the full example in [examples/sparse_flow_decomp.py](https://github.com/algbio/flowpaths/blob/main/examples/sparse_flow_decomp.py), which also handles an inexact flow.

## 4. Options

| Parameter | Key | Default | Description |
|---|---|---|---|
| `optimization_options` | `"early_stopping"` | `True` | Stop as soon as the rounded weights reconstruct the input weights exactly, see [Section 2.3](#23-recovering-the-path-weights). |
| `solver_options` | `"max_iterations"` | `10000` | Maximum number of BPCG iterations. |
| `solver_options` | `"epsilon"` | `1e-7` | Tolerance on the Frank-Wolfe gap to certify optimality. |
| `solver_options` | `"time_limit"` | `inf` | Time limit, in seconds. |

!!! note "Unsupported features"
    The generalizations of the (M)ILP-based models, such as subpath constraints, ignoring edges, error scaling, additional start/end nodes, flows on nodes, or graphs with cycles, are not supported by this model.

::: flowpaths.sparseflowdecomp
    options:
      filters: 
        - "!^_"

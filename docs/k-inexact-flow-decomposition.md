# k-Inexact Flow Decomposition

!!! info inline end "See also"

    - [Minimum Inexact Flow Decomposition](minimum-inexact-flow-decomposition.md)
    - [k-Flow Decomposition](k-flow-decomposition.md)
    - [Subpath constraints](subpath-constraints.md)
    - [Handling graphs with flows / weights on nodes](node-expanded-digraph.md)

## 1. Definition

The *$k$-Inexact Flow Decomposition* problem (Williams, Reynolds and Mumey, BIBM 2019) generalizes [$k$-Flow Decomposition](k-flow-decomposition.md) to graphs where the flow value of every edge is known only up to an interval:

- **INPUT**: A directed **acyclic** graph $G = (V,E)$, an interval $[\ell(u,v), u(u,v)]$ for every edge, with $0 \leq \ell(u,v) \leq u(u,v)$ ($u(u,v)$ can be $\infty$), and a number $k$ of paths.

- **OUTPUT**: $k$ source-to-sink paths $P_1,\dots,P_k$, with a weight $w_i \geq 0$ associated to each $P_i$, such that for every edge the sum of the weights of the paths through it lies in its interval:
$$
\ell(u,v) \leq \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }w_i \leq u(u,v), ~~\forall (u,v) \in E.
$$

By default, the weights are integers if all interval ends are integers or infinite, and real numbers otherwise (see [Weight type](weight-type.md)). A path can have weight 0, so there is a solution for every $k$ that is large enough. To find the smallest such $k$, see [Minimum Inexact Flow Decomposition](minimum-inexact-flow-decomposition.md).

By default, any solution is returned. With `minimize_total_weight=True`, the sum of the path weights is also minimized.

!!! success "Note"
    - Intervals on **nodes** are supported with `flow_attr_origin = "node"` (see [Handling graphs with flows / weights on nodes](node-expanded-digraph.md)).
    - The graph may have more than one source or sink node.
    - [Subpath constraints](subpath-constraints.md) are supported, as in [$k$-Flow Decomposition](k-flow-decomposition.md).
    - Edges in `elements_to_ignore` get the interval $[0, \infty)$.
    - Additional start / end nodes are not supported.

For example, in the graph below every edge has an interval $[\ell, u]$, shown by a black bar:

![A graph with an interval on every edge](figures/intervals-light.svg#only-light){ width="500" }![A graph with an interval on every edge](figures/intervals-dark.svg#only-dark){ width="500" }

There is no solution with 2 paths, and a solution with 3 paths is `s,b,c,t` (weight 7), `s,a,c,d,t` (weight 3) and `s,a,b,c,d,t` (weight 1): for example, edge `(b,c)` gets $7 + 1 = 8 \in [5,9]$. In the picture, the paths through every edge end inside its bar.

![Three paths that end inside the interval of every edge](figures/intervals-mfd-light.svg#only-light){ width="500" }![Three paths that end inside the interval of every edge](figures/intervals-mfd-dark.svg#only-dark){ width="500" }

## 2. Solving the problem

``` python
import flowpaths as fp
import networkx as nx

graph = nx.DiGraph()
graph.add_edge("s", "a", lb=2, ub=6)
graph.add_edge("s", "b", lb=7, ub=7)
graph.add_edge("a", "b", lb=1, ub=2)
graph.add_edge("a", "c", lb=3, ub=5)
graph.add_edge("b", "c", lb=5, ub=9)
graph.add_edge("c", "d", lb=3, ub=6)
graph.add_edge("c", "t", lb=4, ub=7)
graph.add_edge("d", "t", lb=2, ub=6)

kifd_model = fp.kInexactFlowDecomp(graph, lowerbound_attr="lb", upperbound_attr="ub", k=3)
kifd_model.solve()
if kifd_model.is_solved():
    print(kifd_model.get_solution())
    # {'paths': [['s', 'b', 'c', 't'], ['s', 'a', 'c', 'd', 't'], ['s', 'a', 'b', 'c', 'd', 't']],
    #  'weights': [7, 3, 1]}
```

If there is no flow inside the intervals, `solve()` returns `False`, and `get_model_status()` returns `"kInfeasible"`.

## 3. Optimizations

The optimizations of [k-Flow Decomposition](k-flow-decomposition.md) are also used here, adapted to intervals. For example, every edge with a positive lower bound is in every solution, so it can be used for the safety optimizations. In addition, the model:

- tightens the intervals by flow conservation;
- removes the edges that no path of positive weight can use;
- decomposes some flow inside the intervals with a fast heuristic, and returns the result if it has at most $k$ paths;
- solves a [k-Flow Decomposition](k-flow-decomposition.md) problem if every interval is a single value.

All of them are exact. See [Solver options and optimizations](solver-options-optimizations.md#22c-inexact-flow-decomposition-on-dags) for how to switch them on or off.

## 4. References

1. Williams, Lucia, Alexandru I. Tomescu, and Brendan Mumey. [**Flow decomposition with subpath constraints**](https://ieeexplore.ieee.org/abstract/document/9831878) IEEE/ACM Transactions on Computational Biology and Bioinformatics 20.1 (2022): 360-370.
2. Williams, Lucia, Gillian Reynolds, and Brendan Mumey. [**RNA Transcript Assembly Using Inexact Flows**](https://doi.org/10.1109/BIBM47256.2019.8983180). 2019 IEEE International Conference on Bioinformatics and Biomedicine (BIBM).
3. Khan, Shahbaz, et al. [**Safety and completeness in flow decompositions for RNA assembly**](https://doi.org/10.1007/978-3-031-04749-7_11). RECOMB 2022.
4. See also flowpaths [References](references.md).

::: flowpaths.kinexactflowdecomp
    options:
      filters:
        - "!^_"

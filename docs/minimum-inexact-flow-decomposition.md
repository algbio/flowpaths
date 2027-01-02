# Minimum Inexact Flow Decomposition

!!! info inline end "See also"

    - [k-Inexact Flow Decomposition](k-inexact-flow-decomposition.md)
    - [Minimum Flow Decomposition](minimum-flow-decomposition.md)

## 1. Definition

The *Inexact Flow Decomposition* problem (Williams, Reynolds and Mumey, BIBM 2019) is defined as follows:

- **INPUT**: A directed **acyclic** graph $G = (V,E)$ and an interval $[\ell(u,v), u(u,v)]$ for every edge, with $0 \leq \ell(u,v) \leq u(u,v)$ ($u(u,v)$ can be $\infty$).

- **OUTPUT**: A minimum number $k$ of source-to-sink paths $P_1,\dots,P_k$, with a positive weight $w_i$ associated to each $P_i$, such that for every edge the sum of the weights of the paths through it lies in its interval:
$$
\ell(u,v) \leq \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }w_i \leq u(u,v), ~~\forall (u,v) \in E.
$$

For example, every edge of the graph below has an interval, shown by a black bar. Three paths are needed, and through every edge they end inside its bar.

![Three paths that end inside the interval of every edge](figures/intervals-mfd-light.svg#only-light){ width="500" }![Three paths that end inside the interval of every edge](figures/intervals-mfd-dark.svg#only-dark){ width="500" }

If every interval is a single value, this is [Minimum Flow Decomposition](minimum-flow-decomposition.md). By default, the weights are integers if all interval ends are integers or infinite, and real numbers otherwise (see [Weight type](weight-type.md)).

With `minimize_total_weight=True`, among the solutions with the minimum number of paths, one with the minimum sum of weights is returned. Subpath constraints, ignored edges, and intervals on nodes are supported as in [$k$-Inexact Flow Decomposition](k-inexact-flow-decomposition.md).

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

mifd_model = fp.MinInexactFlowDecomp(graph, lowerbound_attr="lb", upperbound_attr="ub")
mifd_model.solve()
if mifd_model.is_solved():
    print(mifd_model.get_solution())
    # {'paths': [['s', 'b', 'c', 't'], ['s', 'a', 'c', 'd', 't'], ['s', 'a', 'b', 'c', 'd', 't']],
    #  'weights': [7, 3, 1]}
```

The class solves [$k$-Inexact Flow Decomposition](k-inexact-flow-decomposition.md) for increasing values of $k$, starting from a lower bound, and returns the first solution. If there is no flow inside the intervals, `solve()` returns `False`. See [Solver options and optimizations](solver-options-optimizations.md#22c-inexact-flow-decomposition-on-dags) for the optimizations that it uses.

## 3. References

1. Williams, Lucia, Gillian Reynolds, and Brendan Mumey. [**RNA Transcript Assembly Using Inexact Flows**](https://doi.org/10.1109/BIBM47256.2019.8983180). 2019 IEEE International Conference on Bioinformatics and Biomedicine (BIBM).
2. Vatinlen, Benedicte, et al. [**Simple bounds and greedy algorithms for decomposing a flow into a minimal set of paths**](https://fc.isima.fr/~mahey/ejor_2008.pdf). European Journal of Operational Research 185.3 (2008): 1390-1401.
3. Shao, Mingfu, and Carl Kingsford. [**Theory and a heuristic for the minimum path flow decomposition problem**](https://ieeexplore.ieee.org/iel7/8857/4359833/08126870.pdf). IEEE/ACM Transactions on Computational Biology and Bioinformatics 16.2 (2017): 658-670.
4. See also flowpaths [References](references.md).

::: flowpaths.MinInexactFlowDecomp
    options:
      filters:
        - "!^_"
        - "!solve_time_elapsed"

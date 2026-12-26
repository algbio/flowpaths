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

If every interval is a single value, this is [Minimum Flow Decomposition](minimum-flow-decomposition.md). The weights are integers (`weight_type=int`, as in the paper) or real numbers (`weight_type=float`). By default (`weight_type="auto"`), they are integers if all interval ends are integers or infinite, and real numbers otherwise (see [Weight type](weight-type.md)). **Up to version 0.4.0 they were integers by default also for fractional intervals.** With `minimize_total_weight=True`, among the solutions with the minimum number of paths, one of minimum total weight $\sum_i w_i$ is returned (the full objective of the paper). The inputs (node intervals, subpath constraints, ignored edges) are those of [$k$-Inexact Flow Decomposition](k-inexact-flow-decomposition.md).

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

`MinInexactFlowDecomp` solves [$k$-Inexact Flow Decomposition](k-inexact-flow-decomposition.md) for $k = L, L+1, \dots$, and returns the first solution, without its paths of weight 0 (except, with `subpath_constraints_min_weight=0`, a path of weight 0 that is the only witness of a subpath constraint). If no flow within the intervals exists, `solve()` returns `False` (`solve_statistics["solve_status"]` is `"infeasible"`). All the optimizations of [$k$-Inexact Flow Decomposition](k-inexact-flow-decomposition.md#3-optimizations) apply, and in addition (all exact):

| Optimization (option) | Default | Why it is exact for intervals |
|---|---|---|
| Lower bound L (`use_weighted_cut_lowerbound`, `use_flow_width_lowerbound`) | `True`; flow-width with integer weights | L is the maximum of the width of the edges with $\ell > 0$ (each is on a path of positive weight), and of the minimum value of an integer flow $g$ with $g(e) \geq \lceil \ell(e) / \alpha(e) \rceil$, where $\alpha(e)$ is the largest bottleneck of upper bounds of a path through $e$ (bounding every path weight through $e$), and, with integer weights, $g(e) \leq \lfloor u(e) \rfloor$ ($g(e)$ = number of paths of positive weight through $e$). These are the weighted-cut bound (Vatinlen et al., EJOR 2008) and the flow-width (Grigorjew et al.) of [Minimum Flow Decomposition](minimum-flow-decomposition.md), generalized to intervals. |
| `use_safe_lists_lowerbound` | `True` | The safe lists fixed to distinct paths by the model at $k$ (safe paths of the edges with $\ell > 0$, inexact flow-safe paths) are pairwise incompatible and each is in a path of positive weight of every solution, so their number is a lower bound; the values of $k$ below it are skipped. |
| Upper bound (`optimize_with_greedy`, `optimize_with_catfish`) | `True`; Catfish `None`: a [default rule](solver-options-optimizations.md#22c-inexact-flow-decomposition-on-dags) (integer data and weights, and the greedy decomposition 1 to 3 paths above L) | The heuristic decompositions of feasible flows are solutions; the fewest paths U is returned when the search reaches $k = U$ (unless `minimize_total_weight`), and $k$ never exceeds U. |
| `optimize_with_component_split` | `True` | Every path lies in one weakly connected component, and the intervals of different components are independent, so a minimum decomposition is the union of minimum decompositions of the components (also with `minimize_total_weight`: the total weight is separable). Not applied if a subpath constraint spans several components. |
| `optimize_with_exact_flow_delegation` | `True` | If $\ell = u$ on every edge (possibly after interval tightening), [MinFlowDecomp](minimum-flow-decomposition.md) is solved instead, with all its lower and upper bounds. |

After `solve()`, `solve_statistics` always has the keys `MinInexactFlowDecomp.MIFD_STATISTICS_KEYS`: `"mifd_method"` (which method answered: `"kInexactFlowDecomp"`, a heuristic such as `"greedy_min_value"`, `"component_split"`, `"exact_flow_delegation"` or `"all_lower_bounds_zero"`; `None` if not solved), `"mifd_k"`, `"mifd_lowerbound_k"`, `"mifd_upperbound_k"`, `"optimizations_applied"`, `"mifd_solve_time"` and `"inexact_preprocessing"` (the decision and statistics of every optimization).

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

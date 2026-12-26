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

The weights are integers (`weight_type=int`, as in the paper) or real numbers (`weight_type=float`). By default (`weight_type="auto"`), they are integers if all interval ends are integers or infinite, and real numbers otherwise (see [Weight type](weight-type.md)). **Up to version 0.4.0 they were integers by default also for fractional intervals.** Paths may get weight 0, so a solution exists for every $k$ at least the minimum number of paths, which is found by [Minimum Inexact Flow Decomposition](minimum-inexact-flow-decomposition.md). With `minimize_total_weight=True`, a solution of minimum total weight $\sum_i w_i$ is returned (the paper's tie-breaking objective, see Section 4); by default, any solution is returned (a feasibility problem).

!!! success "Note"
    - Intervals on **nodes** are supported with `flow_attr_origin = "node"` (see [Handling graphs with flows / weights on nodes](node-expanded-digraph.md)).
    - The graph may have more than one source or sink node.
    - [Subpath constraints](subpath-constraints.md) are supported, as in [$k$-Flow Decomposition](k-flow-decomposition.md).
    - Edges in `elements_to_ignore` get the interval $[0, \infty)$.
    - Additional start / end nodes are not supported.

For example, in the graph below every edge has an interval $[\ell, u]$:

``` mermaid
flowchart LR
    s((s))
    a((a))
    b((b))
    c((c))
    d((d))
    t((t))
    s -->|"[2,6]"| a
    s -->|"[7,7]"| b
    a -->|"[1,2]"| b
    a -->|"[3,5]"| c
    b -->|"[5,9]"| c
    c -->|"[3,6]"| d
    c -->|"[4,7]"| t
    d -->|"[2,6]"| t
```

There is no solution with 2 paths, and a solution with 3 paths is `s,b,c,t` (weight 7), `s,a,c,d,t` (weight 3) and `s,a,b,c,d,t` (weight 1): for example, edge `(b,c)` gets $7 + 1 = 8 \in [5,9]$.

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

If no flow within the intervals exists, `solve()` returns `False` and `get_model_status()` returns `"kInfeasible"` (`solve_statistics["infeasible_reason"]` says why), without building an (M)ILP. With fractional intervals and `weight_type=float` this check is an LP, which runs within the time limit of `solver_options`; if it reaches it, `solve()` returns `False` and `get_model_status()` returns `"kTimeLimit"`. `solve_statistics["kifd_method"]` says which method gave the solution: `"kInexactFlowDecomp"` (the (M)ILP), a heuristic decomposition with at most $k$ paths (`"greedy_min_value"`, `"catfish_total"`, ...), `"kFlowDecomp"` (exact-flow delegation), or `"all_lower_bounds_zero"`. `solve_statistics["inexact_preprocessing"]` records the decision of every optimization of Section 3.

## 3. Optimizations

The model first builds a copy of the graph with the intervals (`flowpaths/utils/inexactflow.py`), then applies the following optimizations. All of them are *exact*: they do not change the set of $k$ for which a solution exists, and with `minimize_total_weight=True` they keep at least one solution of minimum total weight. Each can be switched off in `optimization_options`.

| Optimization (option) | Default | Why it is exact for intervals |
|---|---|---|
| Integer rounding (always, `weight_type=int`) | on | $f(e)$ is a sum of integers, so $[\ell, u]$ = $[\lceil \ell \rceil, \lfloor u \rfloor]$. |
| Feasibility check (always) | on | A solution exists for some $k$ iff a flow within the intervals exists (Lemma 4 of the paper; Hoffman), checked by one minimum-cost flow (an LP for fractional data). |
| `optimize_with_interval_tightening` | `True` | At an internal node $v$, flow conservation gives $f(e) \geq \sum_{out}\ell - \sum_{in \setminus e} u$ and $f(e) \leq \sum_{out} u - \sum_{in \setminus e}\ell$ (symmetrically for out-edges). Every solution satisfies these, so they can replace the intervals (propagated to a fixpoint). |
| `optimize_with_zero_edge_pruning` | `True` | An edge with $u = 0$, or on no source-to-sink path avoiding such edges, is on no path of positive weight; it is removed (paths of weight 0 can be any paths). Skipped if a subpath constraint uses such an edge. |
| `optimize_with_exact_flow_delegation` | `True` | If $\ell = u$ on every edge (possibly after tightening), the problem is a flow decomposition: [kFlowDecomp](k-flow-decomposition.md) is solved instead, with all its optimizations. |
| `optimize_with_greedy`, `optimize_with_catfish` | `True`; Catfish `None`: a [default rule](solver-options-optimizations.md#22c-inexact-flow-decomposition-on-dags) (integer data and weights, and the greedy decomposition above k and 1 to 3 paths above the lower bound) | Feasible flows (of minimum value, and of minimum total $\sum_e f(e)$) are decomposed by the greedy-width heuristic and by Catfish; a decomposition into at most $k$ paths (padded with paths of weight 0) is a solution. Not used with `minimize_total_weight=True`. |
| Trusted edges (always, `optimize_with_safe_paths` / `optimize_with_safe_sequences` / `optimize_with_safe_zero_edges` / `optimize_with_safety_as_subpath_constraints`, as in kFlowDecomp) | as in kFlowDecomp | An edge with $\ell > 0$ is on some path of positive weight of every solution, so the safety optimizations of [kFlowDecomp](solver-options-optimizations.md) apply with these edges as trusted edges. |
| `optimize_with_flow_safe_paths` | `True` | The *inexact flow-safe paths* (Khan et al., RECOMB 2022): a path whose first edge has $\ell$ larger than the sum of $u$ of the edges leaving its internal nodes outside of it (or symmetrically backwards) is contained in some path of positive weight of every solution. They are fixed to distinct paths together with the safe lists above. |
| Unitig contraction (`optimize_with_unitig_contraction`, as in kFlowDecomp) | as in kFlowDecomp | The edges of a chain are used by the same paths, so the chain is one edge with interval $[\max \ell, \min u]$. |
| Path weight bounds (`optimize_with_tight_weight_bounds`, as in kFlowDecomp) | as in kFlowDecomp | A path of weight $w_i > W = \max_e \ell(e)$ (or the minimum weight of a path covering a subpath constraint, if larger) can be lowered to $W$: every edge on it keeps $f(e) \geq W \geq \ell(e)$, and no sum increases. The paths do not change, and the total weight decreases (with `minimize_total_weight`, every optimum has $w_i \leq W$; Lemma 1 of the paper). So $w_i \leq W$, the product variables of edge $e$ are bounded by $\min(u(e), W)$, and they are created only for edges with $\ell > 0$ or $u < kW$ (the other intervals cannot be violated). |
| `optimize_with_weight_sum_lowerbound` | `True` | Every solution carries a flow within the intervals, of value $\sum_i w_i$ at the sources, so $\sum_i w_i \geq$ the minimum value of such a flow (a valid inequality). |
| Order rules on the path weights ([`optimize_with_weight_order_rules`](solver-options-optimizations.md#21b-order-rules-on-the-path-weights-flow-decomposition-models-integer-weights)) | `None`: on with integer weights, and HiGHS or Gurobi | The paths of a solution can be renumbered: the path fixed to contain a safe list $L_i$ is a heaviest path containing $L_i$, and the paths without a fixed list are sorted by weight. The paths containing $L_i$ carry at least $\ell(e)$ if every path through $e$ contains $L_i$ (or $\ell$ of the first edge of $L_i$ minus the $u$ of the edges leaving $L_i$), which bounds the weight of the heaviest one from below. In the search over $k$ of `MinInexactFlowDecomp`, a path of weight 0 could be deleted, so all weights are at least 1. |
| Product flow conservation (`optimize_with_product_flow_conservation`) | `None`: a [default rule](solver-options-optimizations.md#22c-inexact-flow-decomposition-on-dags) | Valid inequalities (conservation of the weight of each path), as in kFlowDecomp. By default on iff at least 2 of the $k$ paths have no safe list fixed to them: the rows pay off on such free paths (with Gurobi, 7&ndash;11% faster with two of them and about 30% with three or more; neutral with HiGHS), and only cost when every path has a safe list fixed (as on most graphs of the inexact dataset of Grigorjew et al., SEA 2024). |

The optimizations of [kFlowDecomp](k-flow-decomposition.md) that use the flow values themselves (for example the given-weights, split-weights or affine methods of [Minimum Flow Decomposition](minimum-flow-decomposition.md)) are not used, since with intervals the path weights are not determined by sums of flow values.

## 4. References

1. Williams, Lucia, Alexandru I. Tomescu, and Brendan Mumey. [**Flow decomposition with subpath constraints**](https://ieeexplore.ieee.org/abstract/document/9831878) IEEE/ACM Transactions on Computational Biology and Bioinformatics 20.1 (2022): 360-370.
2. Williams, Lucia, Gillian Reynolds, and Brendan Mumey. [**RNA Transcript Assembly Using Inexact Flows**](https://doi.org/10.1109/BIBM47256.2019.8983180). 2019 IEEE International Conference on Bioinformatics and Biomedicine (BIBM).
3. Khan, Shahbaz, et al. [**Safety and completeness in flow decompositions for RNA assembly**](https://doi.org/10.1007/978-3-031-04749-7_11). RECOMB 2022.
4. See also flowpaths [References](references.md).

::: flowpaths.kinexactflowdecomp
    options:
      filters:
        - "!^_"

!!! info inline end "See also"

    - [k-Flow Decomposition](k-flow-decomposition.md)
    - [How to add a new model](adding-a-model.md) (the example `inexact_flow_solver.py` builds a simpler version of this model)

# k-Inexact Flow Decomposition (research prototype)

## 1. Definition

When the abundances are known only up to an interval (e.g. a confidence interval from read counts), every edge $e$
of a DAG carries an interval $[\ell(e), u(e)]$ instead of a single flow value (an *inexact flow*).

- **INPUT**: a DAG $G = (V,E)$, an interval $[\ell(e), u(e)]$ on every edge, and $k \in \mathbb{Z}$.
- **OUTPUT**: $k$ source-to-sink paths $P_1,\dots,P_k$ with weights $w_1,\dots,w_k \ge 0$ such that, for every edge $e$,
$$
\ell(e) \leq \sum_{i : e \in P_i} w_i \leq u(e),
$$
and, by default (`objective="weight_sum"`), the total weight $\sum_i w_i$ is minimized (`objective="none"`: any such paths).

With several *scenarios* (e.g. samples), given as `scenarios=[("lb1", "ub1"), ("lb2", "ub2"), ...]`, the $k$ paths are
shared and every scenario has its own weights: shared transcripts, sample-specific abundances. The objective is then the
largest total weight of a scenario.

Weights are integers by default (`weight_type=int`). Paths may get weight 0, so the optimum does not increase with $k$.
The *inexact flow-safe paths* (paths contained in a path of every solution) are fixed in the ILP (option
`optimize_with_inexact_flow_safe_paths`, default `True`), and the total weight of every scenario is bounded below by
the smallest flow within its intervals (`optimize_with_weight_sum_lowerbound`, default `True`). Both are exact; the other
[optimizations of the models on DAGs](solver-options-optimizations.md#21-models-on-directed-acyclic-graphs) apply as well.

## 2. Example

``` python
import flowpaths as fp
import networkx as nx

graph = nx.DiGraph()
graph.add_edge("s", "a", lb=4, ub=6)
graph.add_edge("s", "b", lb=2, ub=3)
graph.add_edge("a", "t", lb=3, ub=6)
graph.add_edge("b", "t", lb=3, ub=4)

model = fp.kInexactFlowDecomp(graph, k=2, lowerbound_attr="lb", upperbound_attr="ub")
model.solve()
if model.is_solved():
    print(model.get_solution())  # {'paths': [...], 'weights': [...], 'scenario_weights': [[...]]}
```

## 3. References

- Williams, Reynolds, Mumey: *RNA transcript assembly using inexact flows*, BIBM 2019.
- Dias, Williams, Mumey, Tomescu: *Fast, flexible, and exact minimum flow decompositions via ILP*, RECOMB 2022 (the inexact flow model; see [References](references.md)).
- Stinzendörfer, Schiewe, Oliveira: *A robust optimization approach to flow decomposition*, Operations Research Forum, 2026 (several scenarios).

::: flowpaths.kinexactflowdecomp

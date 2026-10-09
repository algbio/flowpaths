# Minimum Correction of Weights to a Flow

Often, the edge weights of a graph are not a flow (i.e. do not satisfy flow conservation for non- source/sink nodes). While the models [k-Minimum Path Error](k-min-path-error.md) or [k-Least Absolute Errors](k-least-absolute-errors.md) can decompose such graphs, as a less principled approach, one can first minimally correct the graph weights to become a flow, and then optimally decompose the resulting flow using the [Minimum Flow Decomposition](minimum-flow-decomposition.md) model. 

This is faster in practice, because the Minimum Flow Decomposition solver is faster than the ones decomposing graphs without flow conservation. We are thus delegating error correction to a pre-processing step, and then avoiding the error-handling difficulty when decomposing the resulting graph.

## 1. Definition

This class solves the following problem.

- **INPUT**: A directed graph $G = (V,E)$ and a weight $w(u,v)$ for every edge $(u,v)$ of $G$. Weights do not necessarily satisfy flow conservation. 

- **OUTPUT**: A flow value $f(u,v)$ for every edge $(u,v) \in E$, satisfying the flow conservation property for all non-source and non-sink nodes $v$:
$$
\sum_{(u,v) \in E} f(u,v) = \sum_{(v,u) \in E} f(v,u),
$$
minimizing the sum of absolute errors:
$$
\sum_{(u,v) \in E}\Big|f(u,v) - w(u,v)\Big|.
$$

!!! success "Note"
    - This class support also graphs with **flow values on nodes**. Set the parameter `flow_attr_origin = "node"`. For details on how these are handled internally, see [Handling graphs with flows / weights on nodes](node-expanded-digraph.md).

## 2. Examples

Let's consider the following weighted graph, whose weights do not satisfy flow conservation, because the edges shown in brown are erroneous.

``` mermaid
flowchart LR
    s((s))
    a((a))
    b((b))
    c((c))
    d((d))
    t((t))
    s -->|7| a
    a -->|2| b
    s -->|7| b
    a -->|4| c
    b -->|9| c
    c -->|7| d
    d -->|6| t
    c -->|7| t

    linkStyle 0,5 stroke:brown,stroke-width:3;
```

Let's then minimally correct its weights with default settings.

```python hl_lines="15 16"
import flowpaths as fp
import networkx as nx

graph = nx.DiGraph()
graph.add_edge("s", "a", flow=7)
graph.add_edge("s", "b", flow=7)
graph.add_edge("a", "b", flow=2)
graph.add_edge("a", "c", flow=4)
graph.add_edge("b", "c", flow=9)
graph.add_edge("c", "d", flow=7)
graph.add_edge("c", "t", flow=7)
graph.add_edge("d", "t", flow=6)

# We create a the Minimum Error Flow solver with default settings
correction_model = fp.MinErrorFlow(graph, flow_attr="flow")
correction_model.solve()
```

The resulting graph is below. The edges whose weights have been corrected are in green.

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

    linkStyle 0,5 stroke:green,stroke-width:3;
```

Once we have corrected the weights, we can get the corrected graph and e.g. apply the minimum flow decomposition model on it.

```python hl_lines="2 3"
if correction_model.is_solved():
    corrected_graph = correction_model.get_corrected_graph()
    # This is equivalent to: corrected_graph = correction_model.get_solution()["graph"]
    mfd_model = fp.MinFlowDecomp(corrected_graph, flow_attr="flow")
    mfd_model.solve()
    if mfd_model.is_solved():
        print(mfd_model.get_solution())
        # {'paths': [
        #   ['s', 'b', 'c', 't'], 
        #   ['s', 'a', 'c', 'd', 't'], 
        #   ['s', 'a', 'b', 'c', 'd', 't']], 
        # 'weights': [7.0, 4.0, 2.0]}
```

This gives the following paths.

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
    c -->|4| d
    d -->|4| t
    linkStyle 0,1,2,3 stroke:red,stroke-width:3;
    s -->|2| a
    a -->|2| b
    b -->|2| c
    c -->|2| d
    d -->|2| t
    linkStyle 4,5,6,7,8 stroke:orange,stroke-width:3;
    s -->|7| b
    b -->|7| c
    c -->|7| t
    linkStyle 9,10,11 stroke:blue,stroke-width:3;
```

## 3. Generalizations

This class implements a more general version, as follows:

1. For acyclic graphs, the corrected flow can start/end not only in source/sink nodes, but also in given sets of start/end nodes (set parameters `additional_starts` and `additional_ends`). See also [Additional start/end nodes](additional-start-end-nodes.md).
2. The error can count only for a given subset $E' \subseteq E$ of the edges (set parameter `elements_to_ignore` to be $E \setminus E'$). See also [ignoring edges documentation](ignoring-edges.md).
3. The error (i.e. the above absolute of the difference) of every edge can contribute differently to the objective function, according to a scale factor $\in [0,1]$. Set these via a dictionary that you pass to `error_scaling`, which stores the scale factor $\lambda_{(u,v)} \in [0,1]$ of each edge $(u,v)$ in the dictionary. Setting $\lambda_{(u,v)} = 0$ will add the edge $(u,v)$ to `elements_to_ignore`, because the constraint for $(u,v)$ becomes always true. See also [ignoring edges documentation](ignoring-edges.md).
4. For acyclic graphs, one can also ensure some "sparsity" in the solution, meaning the total corrected flow exiting the source node is counts also in the minimization function, with a given multiplier $\lambda$ (see ref. [2]). If $\lambda = 0$, this has no effect.

!!! info "Generalized objective function"
    Formally, the objective function generalized as in 2., 3. and 4. above is:
    $$
    \sum_{(u,v) \in E'}\lambda_{(u,v)} \cdot \Big|f(u,v) - w(u,v)\Big| + \lambda \sum_{(s,v) \in E} f(s,v).
    $$

5. The correction can also **add edges absent from the input graph** (e.g. missed splice junctions), given as candidate edges
   (parameter `candidate_edges`), each with a cost per unit of flow and a fixed cost. See [Candidate edges](#candidate-edges) below.
6. With **subpath constraints** (`subpath_constraints`, e.g. the read paths that a later `MinFlowDecomp(..., subpath_constraints=...)` must satisfy), every constrained node or edge keeps a corrected flow of at least `subpath_constraints_min_flow` (default 1, one read), so the correction cannot remove it and make the constrained decomposition infeasible. On DAGs, an edge shared by $p$ constraints that no path can contain together keeps at least $p$ times this value. Default `None` (no such requirement).

### Candidate edges

Pass a set $C$ of pairs of nodes that are **not** edges of $G$ as `candidate_edges`: the corrected flow may then use them. Every
$e \in C$ has a flow $y_e \geq 0$, which takes part in the flow conservation constraints, a cost $c_e \geq 0$ per unit of flow and a
fixed cost $F_e \geq 0$, paid if the edge is used (a binary $z_e$ with $y_e \leq M_e z_e$). The objective becomes
$$
\sum_{(u,v) \in E'}\lambda_{(u,v)} \cdot \Big|f(u,v) - w(u,v)\Big| + \lambda \sum_{(s,v)} f(s,v) + \sum_{e \in C} \big(c_e\, y_e + F_e\, z_e\big).
$$

- `candidate_edges` is a list of pairs `(u, v)`, or a dict `{(u, v): {"unit_cost": c, "fixed_cost": F}}`; the missing costs are
  `candidate_edge_unit_cost` (default `1`: with the L1 error and no fixed cost, an absent edge then costs exactly as an edge observed
  with weight 0) and `candidate_edge_fixed_cost` (default `0`, and then no binary variables are created).
- The sources and sinks (where flow may start and end) are those of $G$ (plus `additional_starts` / `additional_ends`): a candidate edge
  entering a source does not turn it into a node where flow may end, and a candidate edge leaving a sink does not turn it into a node
  where flow may start.
- The sparsity term $\lambda \sum_{(s,v)} f(s,v)$ is the flow value, i.e. the total weight of any decomposition into source-to-sink paths:
  it already counts the flow on the candidate edges (once). To penalize the number of added edges, use the fixed costs.
- If $G$ is acyclic but $G$ plus the candidate edges is not, a `ValueError` is raised, unless `allow_candidate_cycles=True` (the
  model is then solved as for graphs with cycles: `sparsity_lambda` must be 0, and the corrected flow may contain a circulation).
- With flows on nodes (`flow_attr_origin="node"`), a candidate edge joins two nodes and has no weight of its own: its flow counts in the corrected
  values of its two endpoints.
- The candidate edges with positive corrected flow are added to the corrected graph, and are listed (with their flow) in
  `get_solution()["added_edges"]` (and in `get_corrected_graph().graph["added_edges"]`).
- With `error_norm="l2"`, the costs of the candidate edges stay linear; positive fixed costs make the model a mixed-integer QP, which
  requires Gurobi. Candidate edges are not supported with `error_norm="l2_normalized"`.

For example, in the graph below the junction $(a, c)$ was missed: $a$ receives 10 but sends 5, and $c$ sends 5 but receives 0.
Without candidate edges, the minimum error is 10; with the candidate $(a, c)$ it is 0, at a cost of $5 \cdot 1 + 2 = 7$.

```python
graph = nx.DiGraph()
graph.add_edge("s", "a", flow=10)
graph.add_edge("a", "b", flow=5)
graph.add_edge("b", "t", flow=5)
graph.add_edge("s", "c", flow=0)
graph.add_edge("c", "t", flow=5)

correction_model = fp.MinErrorFlow(
    graph,
    flow_attr="flow",
    candidate_edges={("a", "c"): {"unit_cost": 1, "fixed_cost": 2}, ("b", "c"): {}},
)
correction_model.solve()
solution = correction_model.get_solution()
print(solution["added_edges"])     # {('a', 'c'): 5.0}
print(solution["objective_value"]) # 7.0 (error 0, plus the cost of the added edge)
corrected_graph = solution["graph"]  # includes the edge (a, c), with flow 5.0
```

See also the example [min_error_flow_candidate_edges.py](https://github.com/algbio/flowpaths/blob/main/examples/min_error_flow_candidate_edges.py).

## 4. Squared errors (L2)

With `error_norm="l2"`, the objective is the sum of the (scaled) squared errors
$$
\sum_{(u,v) \in E'}\lambda_{(u,v)} \cdot \Big(f(u,v) - w(u,v)\Big)^2 + \lambda \sum_{(s,v) \in E} f(s,v),
$$
i.e. the corrected flow is the (weighted) Euclidean projection of the weights onto the cone of flows. With
`weight_type=float` this is a convex QP, solved by HiGHS or Gurobi, and its optimum is unique on the edges with an
error term. Its value $L^*$ is a lower bound for [k-Least Squares](k-least-squares.md) at every $k$, which
[Sparsest Least Squares](sparsest-least-squares.md) uses. With `weight_type=int`, both solvers solve an exact piecewise-linear MILP: the flow values are restricted to a window
$[f^*(e) - W, f^*(e) + W]$ around the continuous optimum $f^*$, with a tangent of the square at every integer value (a convex
piecewise-linear cost flow, whose linear relaxation has an integral optimum). The window starts at $W = 2$ and grows (times 4)
while the optimum touches its ends; at most, $W = m$, the number of edges with an error term (exact by the proximity theorem of Hochbaum and Shanthikumar, J. ACM 1990, for totally unimodular constraints).

!!! note "HiGHS and the continuous QP (E54, E55)"
    HiGHS' active-set QP solver can cycle on this QP when the weights are large (on an IsoQuant SIRV intron graph with
    weights up to $1.5 \cdot 10^4$: millions of iterations without progress, while Gurobi needs 0.01 s). With HiGHS, the
    first attempt has an iteration limit (100 times the number of rows and columns, at least 10,000); if it is reached,
    the QP is solved again with the objective scaled by $2^{-4}$ and then $2^{-8}$ (HiGHS option `user_objective_scale`),
    which breaks the cycling (97 iterations on that graph). The QP and the windows share the `time_limit` of
    `solver_options`. If the QP is not solved (time limit), `solve()` returns `False`, and
    `solve_statistics["l2_continuous_status"]` gives the status.

``` python
correction_model = fp.MinErrorFlow(graph, flow_attr="flow", error_norm="l2")
correction_model.solve()
corrected_graph = correction_model.get_corrected_graph()
```

!!! info "Frank-Wolfe (Besançon, ECAI 2025)"
    The Frank-Wolfe methods of ref. [3] optimize a different relaxation: $\min \|x - \tau w\|^2$ over the flows $x$ of
    value 1 (the convex hull of the source-to-sink paths) and $\tau \geq 0$, followed by the best rescaling
    $\alpha x$. Equivalently, it minimizes $\|y - w\|^2 / |y|^2$ over the flows $y$, where $|y|$ is the flow value.
    This is available as `error_norm="l2_normalized"` (acyclic graphs, `weight_type=float`, `sparsity_lambda=0`): on
    the TCBB 2024 inexact instances, its optimum coincides with the point to which his code converges (relative
    distance about $10^{-6}$), while it differs from the projection `"l2"` (median relative distance $2 \cdot 10^{-3}$,
    and squared error larger by $0.2\%$ in the median, up to $8\%$).

## 5. Grid correction

An exact minimum flow decomposition of a corrected *noisy* flow often needs many more paths than the truth: the
correction removes the conservation errors, but the corrected values still carry the noise, and decomposing them exactly
needs extra low-weight "absorber" paths. With `grid_unit=q`, every corrected value must be a multiple of the grid unit:
$$
f(u,v) = q \cdot y(u,v), \qquad y(u,v) \in \mathbb{Z}_{\geq 0},
$$
and the objective is the same (`"l1"` or `"l2"`). In $y$, this is the same correction problem for the weights
$w(u,v) / q$ with integer flow values (a network flow problem, whose linear relaxation has an integral optimum: the
absolute and squared errors of an integer value are convex piecewise-linear functions with integer breakpoints), so it is
as fast as the plain correction. Any flow decomposition of $y$ gives one of $f = q \cdot y$ with the same paths and the
weights multiplied by $q$, with small integers. The price is an error of up to about $q/2$ per element, and true paths of
weight below about $q/2$ can be lost.

``` python
correction_model = fp.MinErrorFlow(graph, flow_attr="flow", grid_unit=5)
correction_model.solve()
solution = correction_model.get_solution()
corrected_graph = solution["graph"]   # values 5 * y
grid_graph = solution["grid_graph"]   # values y (integers)
```

With `grid_unit="auto"`, $q$ is chosen from the data, without a ground truth. Let $\bar e$ be the mean absolute error per
weighted element of the plain `"l1"` correction (a measure of the noise level). For $q_\tau = \tau \bar e$ (rounded to an integer $\geq 1$ for integer
weights), with $\tau$ in `grid_auto_options["taus"]` = (1, 2, 4, 8) in increasing order, the grid
correction is decomposed with `MinFlowDecomp`; the chosen $q$ is the smallest $q_\tau$ after which the number of
paths stops dropping. The idea is that of an elbow: while $q$ is below the noise level, a larger $q$ removes absorber paths
and the number of paths drops; once the noise is absorbed by the grid, it stays the same until $q$ is large enough
to merge or remove true paths. The factors double, so that "the same number of paths" after a step is a real plateau
(with steps of 1.5, it happens too early by chance). If the count never stops dropping, the largest $q_\tau$ with a
solved decomposition (and a nonzero corrected flow) is chosen. The values tried are in `solve_statistics["grid_auto_scan"]`. The scan shares the
`time_limit` of `solver_options`. By default (`grid_auto_options["scan"] = "bounds"`) each comparison of two consecutive
counts is first decided by the lower bound of `MinFlowDecomp` and the greedy decomposition (an upper bound), and only if
they do not suffice by one decomposition of the larger $q$ and one capped at the number of paths that decides (it stops above it);
the choice is that of one decomposition per $q$ (`"scan": "full"`) whenever these are solved, at a fraction of the time on
wide graphs.

### Correct, then decompose

`CorrectedMinFlowDecomp` runs both stages: `MinErrorFlow` (by default `error_norm="l1"`, `grid_unit="auto"`), then
`MinFlowDecomp` (auto mode) on the corrected values $y$ without their zero-flow elements, and maps the weights back by
$q$. The `time_limit` of `solver_options` is that of the whole pipeline. It is also the `CorrectedMinFlowDecomp` variant
of the preset [`noisy_rnaseq_flows`](presets.md#noisy-rna-seq-flows).

``` python
model = fp.CorrectedMinFlowDecomp(graph, flow_attr="flow", solver_options={"threads": 1, "time_limit": 60})
model.solve()
solution = model.get_solution()
print(solution["paths"], solution["weights"], solution["grid_unit"])
print(model.solve_statistics["correction_time"], model.solve_statistics["decomposition_time"])
```

## 6. References

1. Alexandru I. Tomescu, Anna Kuosmanen, Romeo Rizzi, Veli Mäkinen
[**A novel min-cost flow method for estimating transcript expression with RNA-Seq**](http://www.biomedcentral.com/1471-2105/14/S5/S15) BMC Bioinformatics 14(S-5), S15, 2013 [(preprint)](http://cs.helsinki.fi/u/tomescu/papers/RECOMB-Seq-2013.pdf)
2. Elsa Bernard, Laurent Jacob, Julien Mairal, Jean-Philippe Vert
[**Efficient RNA isoform identification and quantification from RNA-Seq data with network flows**](https://doi.org/10.1093/bioinformatics/btu317), Bioinformatics, Volume 30, Issue 17, September 2014, Pages 2447–2455
3. Mathieu Besançon
[**Efficient Sparse Flow Decomposition Methods for RNA Multi-Assembly**](https://arxiv.org/abs/2501.14662), ECAI 2025

::: flowpaths.minerrorflow

::: flowpaths.correctedminflowdecomp

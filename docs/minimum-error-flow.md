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

## 5. References

1. Alexandru I. Tomescu, Anna Kuosmanen, Romeo Rizzi, Veli Mäkinen
[**A novel min-cost flow method for estimating transcript expression with RNA-Seq**](http://www.biomedcentral.com/1471-2105/14/S5/S15) BMC Bioinformatics 14(S-5), S15, 2013 [(preprint)](http://cs.helsinki.fi/u/tomescu/papers/RECOMB-Seq-2013.pdf)
2. Elsa Bernard, Laurent Jacob, Julien Mairal, Jean-Philippe Vert
[**Efficient RNA isoform identification and quantification from RNA-Seq data with network flows**](https://doi.org/10.1093/bioinformatics/btu317), Bioinformatics, Volume 30, Issue 17, September 2014, Pages 2447–2455
3. Mathieu Besançon
[**Efficient Sparse Flow Decomposition Methods for RNA Multi-Assembly**](https://arxiv.org/abs/2501.14662), ECAI 2025

::: flowpaths.minerrorflow

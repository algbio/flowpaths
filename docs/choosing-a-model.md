# Choosing a model

All models take a weighted directed graph, and return weighted paths (or walks, if the graph has cycles). They differ in what they assume about the weights, and in the error that they minimize. This page shows the main models on small graphs.

In the pictures, every path is a coloured tube, and the width of the tube is the weight of the path. The grey numbers are the weights of the edges, and the bold numbers are the weights of the paths. You can [draw your own graphs and solutions](utils.md#weighted-tube-maps) in the same way.

!!! info "What is multiassembly?"

    The sequencing reads come from several unknown sequences at once, such as the RNA transcripts of a gene or the strains of a virus. The task is to find every sequence and its abundance. From the reads, one builds a graph: a node is a piece of sequence (such as an exon), an edge connects two pieces that are consecutive in some read, and the weights count the reads. Every unknown sequence is a path of this graph, and the weight of the path is the abundance of the sequence.

## 1. The weights are a flow

Suppose that, at every node except the sources and the sinks, the total weight entering the node equals the total weight exiting it. Then the weights are a *flow*, and there are weighted paths that explain the weight of every edge exactly. We look for the fewest such paths.

<div class="grid cards" markdown>

-   ![A graph with a flow](figures/graph-light.svg#only-light)![A graph with a flow](figures/graph-dark.svg#only-dark)

    **A graph with a flow**

    The width of an edge is its weight. For example, weight 6 enters node $a$, and weight $4 + 2 = 6$ exits it.

-   ![Three paths with weights 4, 2 and 7](figures/mfd-light.svg#only-light)![Three paths with weights 4, 2 and 7](figures/mfd-dark.svg#only-dark)

    [**Minimum Flow Decomposition**](minimum-flow-decomposition.md)

    Find the fewest paths that explain every edge exactly. Here, **3** paths.

-   ![Four paths, one of them containing the edges a-c and c-t](figures/mfd-constraint-light.svg#only-light)![Four paths, one of them containing the edges a-c and c-t](figures/mfd-constraint-dark.svg#only-dark)

    [**... with subpath constraints**](subpath-constraints.md)

    We know that the edges $(a,c)$ and $(c,t)$ are in the same path (outlined), for example from a long read. Now **4** paths are needed.

-   ![A graph with a flow and a cycle](figures/cycle-light.svg#only-light)![A graph with a flow and a cycle](figures/cycle-dark.svg#only-dark)

    **A flow in a graph with cycles**

    The edge $(b,a)$ goes back to node $a$.

-   ![Two walks, one of them using the cycle](figures/cycle-mfd-light.svg#only-light)![Two walks, one of them using the cycle](figures/cycle-mfd-dark.svg#only-dark)

    [**Minimum Flow Decomposition in graphs with cycles**](minimum-flow-decomposition-cycles.md)

    Walks can repeat nodes and edges. The blue walk is $s,a,b,a,b,c,t$. Here, **2** walks.

-   ![Three walks, one of them containing the edges b-a and b-t](figures/cycle-constraint-light.svg#only-light)![Three walks, one of them containing the edges b-a and b-t](figures/cycle-constraint-dark.svg#only-dark)

    [**... with subset constraints**](subset-constraints.md)

    We know that the edges $(b,a)$ and $(b,t)$ are in the same walk (outlined), in any order. Now **3** walks are needed.

</div>

## 2. The weights have errors

The weights of real graphs are almost never a flow. In the graph below, weight 3 enters node $a$, but weight $3 + 4 = 7$ exits it. So we fix the number $k$ of paths (here, $k=3$), and we minimize an error. In the first two pictures, the red areas are the errors of the edges: they are hatched if the paths have more weight than the edge, and empty if they have less.

<div class="grid cards" markdown>

-   ![Three paths, with errors of 1, 3 and 1 on three edges](figures/klae-light.svg#only-light)![Three paths, with errors of 1, 3 and 1 on three edges](figures/klae-dark.svg#only-dark)

    [**k-Least Absolute Errors**](k-least-absolute-errors.md)

    Minimize the sum of the errors of the edges. Here, $1 + 3 + 1 = 5$.

-   ![Three paths, with errors of 1, 1, 1, 2 and 1 on five edges](figures/kls-light.svg#only-light)![Three paths, with errors of 1, 1, 1, 2 and 1 on five edges](figures/kls-dark.svg#only-dark)

    [**k-Least Squares**](k-least-squares.md)

    Minimize the sum of the squared errors of the edges. Here, $1^2 + 1^2 + 1^2 + 2^2 + 1^2 = 8$.

-   ![Three paths, whose widths vary along the path](figures/kmpe-light.svg#only-light)![Three paths, whose widths vary along the path](figures/kmpe-dark.svg#only-dark)

    [**k-Minimum Path Error**](k-min-path-error.md)

    The weight of a path can vary along the path, by at most its *slack*. Minimize the sum of the slacks. Here, $1 + 1 + 0 = 2$.

</div>

The three models return different paths, and each of them is the best for its own error:

| Solution of | Sum of the errors | Sum of the squared errors | Sum of the slacks |
|---|:-:|:-:|:-:|
| k-Least Absolute Errors | **5** | 11 | 4 |
| k-Least Squares | 6 | **8** | 4 |
| k-Minimum Path Error | 7 | 9 | **2** |

- k-Least Absolute Errors accepts a large error on one edge, if the other errors are small.
- k-Least Squares prefers several small errors to a large one.
- k-Minimum Path Error allows larger errors on the edges that are in more paths.

??? example "The code of this example"

    ```python
    import flowpaths as fp
    import networkx as nx

    graph = nx.DiGraph()
    graph.add_edge("s", "a", weight=3)
    graph.add_edge("s", "b", weight=7)
    graph.add_edge("a", "b", weight=3)
    graph.add_edge("a", "c", weight=4)
    graph.add_edge("b", "c", weight=10)
    graph.add_edge("c", "d", weight=4)
    graph.add_edge("c", "t", weight=8)
    graph.add_edge("d", "t", weight=3)

    for model_class in [fp.kLeastAbsErrors, fp.kLeastSquares, fp.kMinPathError]:
        model = model_class(graph, flow_attr="weight", k=3, weight_type=int)
        model.solve()
        solution = model.get_solution()
        print(model_class.__name__, model.get_objective_value())
        print(solution["paths"], solution["weights"])
    ```

## 3. Other inputs

<div class="grid cards" markdown>

-   ![Three paths that end inside the interval of every edge](figures/intervals-mfd-light.svg#only-light)![Three paths that end inside the interval of every edge](figures/intervals-mfd-dark.svg#only-dark)

    [**Minimum Inexact Flow Decomposition**](minimum-inexact-flow-decomposition.md)

    Every edge has an interval of allowed values (the black bars). Find the fewest paths that respect all of them. Here, **3** paths.

-   ![Two paths; the weight of node c is not explained](figures/discordant-light.svg#only-light)![Two paths; the weight of node c is not explained](figures/discordant-dark.svg#only-dark)

    [**k-Minimum Discordant Nodes**](k-min-discordant-nodes.md)

    The weights are on the nodes, with a tolerance (here, 10%). Minimize the number of nodes outside the tolerance. Here, **1** node.

-   ![Three paths covering all edges](figures/cover-light.svg#only-light)![Three paths covering all edges](figures/cover-dark.svg#only-dark)

    [**Minimum Path Cover**](minimum-path-cover.md)

    The graph has no weights. Find the fewest paths such that every edge is in at least one path. Here, **3** paths.

</div>

## 4. Summary

| Your data | Use |
|---|---|
| The weights are a flow | [Minimum Flow Decomposition](minimum-flow-decomposition.md), or [k-Flow Decomposition](k-flow-decomposition.md) if you know the number of paths |
| The weights have errors | [k-Least Absolute Errors](k-least-absolute-errors.md), [k-Least Squares](k-least-squares.md), or [k-Minimum Path Error](k-min-path-error.md) |
| ... and you do not know the number of paths | [Optimize $k$](numpathsoptimization.md) for any of these models, or [Sparse Least-Squares Error](sparse-least-squares.md) |
| ... and you want a faster method | [Correct the weights to a flow](minimum-error-flow.md), and then use Minimum Flow Decomposition |
| Every edge has an interval of allowed values | [Minimum Inexact Flow Decomposition](minimum-inexact-flow-decomposition.md) |
| The weights are on the nodes | [Most models above](node-expanded-digraph.md), with `flow_attr_origin="node"`, or [k-Minimum Discordant Nodes](k-min-discordant-nodes.md) |
| There are no weights | [Minimum Path Cover](minimum-path-cover.md) |
| You know that some edges are in the same path | Add [subpath constraints](subpath-constraints.md), or [subset constraints](subset-constraints.md) in graphs with cycles |

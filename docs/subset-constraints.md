# Subset constraints in general graphs

!!! info inline end "See also"

    - [Subpath constraints in DAGs](subpath-constraints.md)

## 1. Definition

To any of the models on directed graphs (possibly with cycles) that are based on (or inherit from) the [AbstractWalkModelDiGraph](abstract-walk-model.md) class you can add *subset constraints*. As opposed to the [subpath constraints](subpath-constraints.md) that you can add for directed **acyclic** graphs, here they mean the following.

Say that you have prior knowledge of some **set of edges** that *must* appear together in at least one solution walk of your model. These *constrain* the space of possible solution walks.

Let's consider the [Minimum Flow Decomposition](minimum-flow-decomposition-cycles.md) problem in graphs with cycles. Let's assume that you want the set `[(a,c),(d,c),(d,y)]` (which we draw in brown) to appear in at least one solution walk.

``` mermaid
flowchart LR
    a((a))
    b((b))
    c((c))
    d((d))
    x((x))
    y((y))

    a -->|3| c
    b -->|2| c
    c -->|7| d
    d -->|2| c
    d -->|3| x
    d -->|2| y
    linkStyle 0,3,5 stroke:brown,stroke-width:3;
```

The only minimum flow decomposition has two walks: `a, c, d, x` of weight 3 (in red), and `b, c, d, c, d, y` of weight 2 (in blue). None of them contains all three edges.

``` mermaid
flowchart LR
    a((a))
    b((b))
    c((c))
    d((d))
    x((x))
    y((y))

    a -->|3| c
    c -->|3| d
    d -->|3| x
    b -->|2| c
    c -->|2| d
    d -->|2| c
    c -->|2| d
    d -->|2| y
    linkStyle 0,1,2 stroke:red,stroke-width:3;
    linkStyle 3,4,5,6,7 stroke:blue,stroke-width:3;
```

With the constraint, we need three walks. Now, the orange walk `a, c, d, c, d, y` contains all three edges.

``` mermaid
flowchart LR
    a((a))
    b((b))
    c((c))
    d((d))
    x((x))
    y((y))

    a -->|1| c
    c -->|1| d
    d -->|1| x
    b -->|2| c
    c -->|2| d
    d -->|2| x
    a -->|2| c
    c -->|2| d
    d -->|2| c
    c -->|2| d
    d -->|2| y
    linkStyle 0,1,2 stroke:red,stroke-width:3;
    linkStyle 3,4,5 stroke:blue,stroke-width:3;
    linkStyle 6,7,8,9,10 stroke:orange,stroke-width:3;
```

!!! tip "Note 1"
    Any existing decomposition model based on [AbstractWalkModelDiGraph](abstract-walk-model.md) supports subset constraints. In the [Minimum Discordant Nodes](k-min-discordant-nodes-cycles.md) models, the constraints are sets of nodes, and the parameter is `subsequence_constraints`.

!!! tip "Note 2" 
    
    - The subset constraints can be any set of edges that don't necessarily share endpoints. 
    - The model does not guarantee that the edges in a subset constraint appear in a solution walk in any given order. It is only guaranteed that at least one solution walk contains all of them.

## 2. Example: Adding subset constraints to Minimum Flow Decomposition

We pass the constraints with the parameter `subset_constraints`, a list of lists of edges.

``` python
import flowpaths as fp
import networkx as nx

graph = nx.DiGraph()
graph.add_edge("a", "c", flow=3)
graph.add_edge("b", "c", flow=2)
graph.add_edge("c", "d", flow=7)
graph.add_edge("d", "c", flow=2)
graph.add_edge("d", "x", flow=3)
graph.add_edge("d", "y", flow=2)

mfd_model = fp.MinFlowDecompCycles(
        graph, 
        flow_attr="flow", 
        subset_constraints=[[("a", "c"),("d", "c"),("d", "y")]])

mfd_model.solve()
if mfd_model.is_solved():
    print(mfd_model.get_solution())
    # {'walks': [
    #   ['a', 'c', 'd', 'x'], 
    #   ['b', 'c', 'd', 'x'], 
    #   ['a', 'c', 'd', 'c', 'd', 'y']], 
    # 'weights': [1, 2, 2]}
```

If only a fraction of the edges of every constraint must appear in a solution walk, pass it as `subset_constraints_coverage` $\in (0,1]$.

!!! warning "Constraints and integer weights"
    A walk covering a constraint must have a positive weight. If the weights are integers (the default for integer flow values, see [Weight type](weight-type.md)), a flow decomposition satisfying the constraints may not exist. In this case, pass `weight_type=float`. The minimum weight of these walks can be set with `subset_constraints_min_weight`.

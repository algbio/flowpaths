# Additional start/end nodes

By default, solution paths/walks must start in a source node of the graph (i.e. a node with no in-coming edges) and end in a sink node of the graph (i.e. a node with no out-going edges). However, in some use cases, solution paths/walks can start/end "in the middle" of other solution paths/walks, which means that they start in a non-source node/end in a non-sink node. 

## 1. Implementation

To allow for such scenarios, you can pass to most models also:

- `additional_starts`: a list of nodes where paths/walks are allowed to start; paths/walks are still allowed to start in source nodes;
- `additional_ends`: a list of nodes where paths/walks are allowed to end; paths/walks are still allowed to end in sink nodes.

These parameters are available in the models for weights that are not a flow ([k-Least Absolute Errors](k-least-absolute-errors.md#2-generalizations), [k-Least Squares](k-least-squares.md#2-generalizations), [k-Minimum Path Error](k-min-path-error.md#2-generalizations), and [k-Minimum Discordant Nodes](k-min-discordant-nodes.md)), in [Minimum Path Cover](minimum-path-cover.md), and, for acyclic graphs, when [correcting weights to a flow](minimum-error-flow.md#3-generalizations).

!!! note "Minimum Flow Decomposition"
    A path that starts or ends in the middle of the graph breaks flow conservation. Therefore, `MinFlowDecomp` and `MinFlowDecompCycles` accept these parameters only if the flow values are on the nodes (`flow_attr_origin="node"`).

## 2. Example

Suppose we have the example graph from [Minimum Flow Decomposition](minimum-flow-decomposition.md), where on the edges shown in brown we have added a path of weight 20; that is, if we were to remove the path `('a', 'b', 'c', 'd')` with weight 20, the graph would satisfy flow conservation.

``` mermaid
flowchart LR
    s((s))
    a((a))
    b((b))
    c((c))
    d((d))
    t((t))
    s -->|6| a
    a -->|22| b
    s -->|7| b
    a -->|4| c
    b -->|29| c
    c -->|26| d
    d -->|6| t
    c -->|7| t

    linkStyle 1,4,5 stroke:brown,stroke-width:3;
```

If we solve the k-Minimum Path Error model on it for $k=4$ paths, by default, paths must start in a source (`'s'` is the unique source) and end in a sink (`'t'` is the unique sink). We thus get total solution slack 10.

``` python
import flowpaths as fp
import networkx as nx

graph = nx.DiGraph()
graph.add_edge("s", "a", flow=6)
graph.add_edge("a", "b", flow=22) #
graph.add_edge("s", "b", flow=7)
graph.add_edge("a", "c", flow=4)
graph.add_edge("b", "c", flow=29) #
graph.add_edge("c", "d", flow=26) #
graph.add_edge("d", "t", flow=6)
graph.add_edge("c", "t", flow=7)

mpe_model = fp.kMinPathError(graph, flow_attr="flow", k=4, weight_type=int)
mpe_model.solve()
if mpe_model.is_solved():
    print(mpe_model.get_objective_value())  # 10
```

If we set `additional_starts=['a']`, and `additional_ends=['d']`, then the total solution slack is 0.

``` python
mpe_model_2 = fp.kMinPathError(
    graph, 
    flow_attr="flow", 
    k=4, 
    weight_type=int,
    additional_starts=['a'],
    additional_ends=['d'])
mpe_model_2.solve()
if mpe_model_2.is_solved():
    print(mpe_model_2.get_solution())
    # {'paths': [
    #   ['s', 'b', 'c', 't'], 
    #   ['s', 'a', 'b', 'c', 'd', 't'], 
    #   ['a', 'b', 'c', 'd'], 
    #   ['a', 'c', 'd']], 
    # 'weights': [7, 6, 16, 4], 
    # 'slacks': [0, 0, 0, 0]}
```

## 3. Pitfalls

Notice that the above solution is not the one that we had in mind: it has two paths from `'a'` to `'d'`, of weights 16 and 4. The following paths also have total slack 0. They are the ones in [Minimum Flow Decomposition](minimum-flow-decomposition.md) plus the brown path of weight 20.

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
    a -->|20| b
    b -->|20| c
    c -->|20| d
    linkStyle 12,13,14 stroke:brown,stroke-width:3;
```

Allowing additional starts and ends naturally makes the solution less constrained, and thus there can be several optimal solutions. One needs to make sure that this is intended behavior, or otherwise further constrain the problem. For example, if we know that some path goes through the edges `('s', 'a')` and `('a', 'c')`, we can add a [subpath constraint](subpath-constraints.md), and we obtain the paths above.

``` python
mpe_model_3 = fp.kMinPathError(
    graph, 
    flow_attr="flow", 
    k=4, 
    weight_type=int,
    additional_starts=['a'],
    additional_ends=['d'],
    subpath_constraints=[[("s", "a"),("a", "c")]])
mpe_model_3.solve()
if mpe_model_3.is_solved():
    print(mpe_model_3.get_solution())
    # {'paths': [
    #   ['a', 'b', 'c', 'd'], 
    #   ['s', 'b', 'c', 't'], 
    #   ['s', 'a', 'c', 'd', 't'], 
    #   ['s', 'a', 'b', 'c', 'd', 't']], 
    # 'weights': [20, 7, 4, 2], 
    # 'slacks': [0, 0, 0, 0]}
```

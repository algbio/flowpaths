!!! info inline end "See also"

    - [k-Minimum Discordant Nodes in General Graphs](k-min-discordant-nodes-cycles.md)
    - [Minimum-Paths Minimum Discordant Nodes](min-paths-min-discordant-nodes.md)
    - [An Optimization Routine for the Number k of Paths](numpathsoptimization.md)
    - [Handling graphs with flows / weights on nodes](node-expanded-digraph.md)

# k-Minimum Discordant Nodes

The k-Minimum Discordant Nodes model is inspired by the transcript-assembly formulation introduced by Zhao et al. (MultiTrans, 2022). Given node flow values and a tolerance parameter, it finds $k$ weighted source-to-sink paths whose induced node flow explanations minimize the number of nodes that are discordant.

## 1. Definition

The k-Minimum Discordant Nodes problem on a directed **acyclic** graph (*DAG*) is defined as follows.

- **INPUT**:

    - A directed graph $G = (V,E)$ with non-negative observed flow values $f(v)$ on nodes.
    - A tolerance value $\tau \geq 0$.
    - $k \in \mathbb{Z}_+$.

- **OUTPUT**: A list of $k$ source-to-sink paths $P_1,\dots,P_k$ with associated non-negative weights $w_1,\dots,w_k$, such that every edge and every node is in at least one path, minimizing the number of discordant nodes.

For each node $v$, define the explained flow
$$
\widehat{f}(v) = \sum_{i : v \in P_i} w_i.
$$
Node $v$ is discordant if
$$
\widehat{f}(v) \notin \left[(1-\tau)f(v),\ (1+\tau)f(v)\right].
$$
The objective is to minimize the number of discordant nodes.

!!! success "Note"
    - Every edge and every node must be in at least one of the paths. Thus, $k$ must be at least the edge width of the graph, meaning the minimum number of paths to cover all the edges. Some of the paths can have weight 0.
    - This model takes node flow values as input (`flow_attr` on nodes) and uses the node-expanded graph construction internally.
    - The graph may have multiple sources and sinks.

For example, the nodes of the graph below are labeled with their flow values. The black bars show the allowed values, for the tolerance $\tau = 0.1$.

![A graph with flow values on its nodes](figures/nodes-light.svg#only-light){ width="500" }![A graph with flow values on its nodes](figures/nodes-dark.svg#only-dark){ width="500" }

Two paths are needed to cover the graph: `s, a, c, t` and `s, b, c, t`. With weights 5 and 3, only node `c` is discordant, because its explained flow is 8 instead of 12.

![Two paths of weights 5 and 3; node c is red](figures/discordant-light.svg#only-light){ width="500" }![Two paths of weights 5 and 3; node c is red](figures/discordant-dark.svg#only-dark){ width="500" }

!!! note "Integer weights by default"
    If all flow values are integers, the weights are integers by default, otherwise real numbers (see [Weight type](weight-type.md)). Pass `weight_type=float` for real weights, which can give fewer discordant nodes.

## 2. Solving the problem

``` python
import flowpaths as fp
import networkx as nx

G = nx.DiGraph()
G.add_node("s", flow=8)
G.add_node("a", flow=5)
G.add_node("b", flow=3)
G.add_node("c", flow=12)
G.add_node("t", flow=8)
G.add_edge("s", "a")
G.add_edge("s", "b")
G.add_edge("a", "c")
G.add_edge("b", "c")
G.add_edge("c", "t")

model = fp.kMinDiscordantNodes(
    G=G,
    flow_attr="flow",
    k=2,
    discordance_tolerance=0.1,
)
model.solve()

if model.is_solved():
    sol = model.get_solution()
    print(sol["paths"])             # [['s', 'a', 'c', 't'], ['s', 'b', 'c', 't']]
    print(sol["weights"])           # [5, 3]
    print(sol["discordant_nodes"])  # {'s': 0, 'a': 0, 'b': 0, 'c': 1, 't': 0}
```

## 3. References

1. Jin Zhao, Haodi Feng, Daming Zhu, Yu Lin,
[**MultiTrans: An Algorithm for Path Extraction Through Mixed Integer Linear Programming for Transcriptome Assembly**](https://doi.org/10.1109/TCBB.2021.3083277),
IEEE/ACM Transactions on Computational Biology and Bioinformatics 19(1), 48-56, 2022.

2. See also flowpaths [References](references.md).

::: flowpaths.kmindiscordantnodes
    options:
      filters:
        - "!^_"
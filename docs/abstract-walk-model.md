# Abstract Walk Model in General Graphs

!!! info inline end "See also"

    - [Abstract Path Model in DAGs](abstract-path-model.md)

If the graph can have cycles, we decompose it into *walks*, which can repeat nodes and edges. The approach is the same as [for paths](abstract-path-model.md):

1. Fix $k$, the number of walks. 
2. Formulate in ILP the $k$ walks; that is adding a set of $k$ variables and suitable constraints such that the $i$-th set of variables encodes the $i$-th walk.
3. Add additional variables, constraints, or set the objective function, that these walks must satisfy.
4. Iterate the above process for different values of $k$, until the "best" one is found ("best" depends on the problem). See [our implementation of a basic routine for this step](numpathsoptimization.md).

For step 2. above we provide the abstract class `AbstractWalkModelDiGraph` which models a given number $k$ of walks in a given directed graph $G = (V,E)$. For simplicity, $G$ must have a single source $s$ and a single sink $t$, see our class [stDiGraph](stdigraph.md). (The `stDiGraph` class adds these automatically for any NetworkX DiGraph, and keeps track of their incident edges.) This approach appeared in [this paper](https://arxiv.org/abs/2209.00042).

More in detail, for every edge $(u,v) \in E$, and for every walk index $i \in \{0,\dots,k-1\}$, we add a non-negative **integer** variable $x_{u,v,i}$, which is the number of times that walk $i$ goes through the edge $(u,v)$.

For example, the values below (for say $i = 3$) are those of the walk $s, a, b, a, b, t$, which goes twice through the edge $(a,b)$.

``` mermaid
%%{init: {'themeVariables': { 'edgeLabelBackground': 'white'}}}%%
flowchart LR
    s((s))
    a((a))
    b((b))
    t((t))
    s -->|"$$x_{s,a,3} = 1$$"| a
    a -->|"$$x_{a,b,3} = 2$$"| b
    b -->|"$$x_{b,a,3} = 1$$"| a
    b -->|"$$x_{b,t,3} = 1$$"| t
    s -->|"$$x_{s,b,3} = 0$$"| b

    linkStyle 0,1,2,3 stroke:brown,stroke-width:3;
```

For every $i$, we add the following constraints:

- The walk exits $s$ exactly once.
- The walk enters every node different from $s$ and $t$ as many times as it exits it.
- The edges of the walk are connected. Indeed, the two constraints above also allow an $s$-$t$ path together with a cycle that it does not touch. To forbid this, for every node of the walk we *select* one of the edges through which the walk enters it, and every node has a *distance*, which must increase along the selected edges. Then, every node of the walk can be reached from $s$.

Finally, the order of the edges in the walk is found after solving the ILP, with an algorithm for Eulerian walks. Use the method `get_solution_walks()` to get the walks.

!!! example "Example: Modelling $k$-Flow Decomposition"

    Consider the problem of decomposing a network flow $f : E \rightarrow \mathbb{N}$ over a graph $G = (V,E)$ into a given number $k$ of $s$-$t$ walks ([k-Flow Decomposition](k-flow-decomposition-cycles.md)). Assume we created the $x_{u,v,i}$ variables as above. Thus, we just need to implement **point 3.** above.
    
    - We introduce a variable $w_i$ (integer or continuous) modeling the weight of walk $i$, for every $i \in \{0,\dots,k-1\}$.
    - We need to enforce the "flow explanation" constraint:
    $$
    f(u,v) = \sum_{i=0}^{k-1} x_{u,v,i} \cdot w_i, ~~\forall (u,v) \in E.
    $$
    Since $x_{u,v,i}$ can be larger than 1, its product with $w_i$ is encoded with the method [`add_integer_continuous_product_constraint()`](solver-wrapper.md#flowpaths.utils.solverwrapper.SolverWrapper.add_integer_continuous_product_constraint) of our `SolverWrapper` class.
    Inside a child class, you can encode this product with `self._encode_weight_product(u, v, i, product_var, weight_var, weight_ub, name)`. Then the optimization `optimize_with_product_flow_conservation` also applies to your model.

!!! info "The variables"
    - The $x_{u,v,i}$ variables are implemented as `edge_vars[(u, v, i)]`, see the class documentation below.
    - By default, a walk can go through every edge at most once. Pass larger bounds with `max_edge_repetition`, or for every edge with `max_edge_repetition_dict`. Smaller bounds give smaller models.

!!! info "Unitig contraction"
    With the optimization `optimize_with_unitig_contraction`, every chain of edges of `self.G` becomes one edge of `self.G_model`, and the variables are defined for the edges of `self.G_model`. Without it, the two graphs are the same. To support it in a child class, set `supports_contraction = True`, and see `flowpaths/utils/contraction.py`.

::: flowpaths.abstractwalkmodeldigraph
    options:
      filters: 
        - "!^_"

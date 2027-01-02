!!! info inline end "See also"

    - [Minimum Flow Decomposition](minimum-flow-decomposition.md)
    - [Subpath constraints](subpath-constraints.md)

# Safe Paths of Minimum Flow Decompositions

## 1. Definition

A flow can have several minimum decompositions, and a solver returns an arbitrary one of them. A path is *safe* if it is in all of them. We thus define the problem:

- **INPUT**: A directed **acyclic** graph with a flow, as for [Minimum Flow Decomposition](minimum-flow-decomposition.md), and optionally a number $k$ of paths (by default, the minimum number of paths of a decomposition).

- **OUTPUT**: All *maximal safe paths*: the paths that are contained, as contiguous subpaths, in some path of **every** decomposition of the flow into $k$ weighted paths, and that are not contained in a longer such path.

For example, the graph below has two minimum decompositions, both with $k = 3$ paths. The path `s, b, t` of weight 3 is in both, so it is safe.

![One decomposition, where d is after a, and e is after c](figures/safe-1-light.svg#only-light){ width="45%" }![One decomposition, where d is after a, and e is after c](figures/safe-1-dark.svg#only-dark){ width="45%" }![The other decomposition, where e is after a, and d is after c](figures/safe-2-light.svg#only-light){ width="45%" }![The other decomposition, where e is after a, and d is after c](figures/safe-2-dark.svg#only-dark){ width="45%" }

``` python
import flowpaths as fp
import networkx as nx

graph = nx.DiGraph()
for u, v, flow in [("s", "a", 2), ("a", "b", 2), ("s", "c", 2), ("c", "b", 2), ("s", "b", 3),
                   ("b", "d", 2), ("d", "t", 2), ("b", "e", 2), ("e", "t", 2), ("b", "t", 3)]:
    graph.add_edge(u, v, flow=flow)

model = fp.MinFlowDecompSafePaths(graph, flow_attr="flow")
model.solve()
print(model.is_solved())        # True: all maximal safe paths were found
print(model.get_safe_paths())
# [['b', 'd', 't'], ['b', 'e', 't'], ['s', 'a', 'b'], ['s', 'b', 't'], ['s', 'c', 'b']]
print(model.get_solution())     # also k (3), and one decomposition
```

!!! success "Note"
    - The inputs are those of [Minimum Flow Decomposition](minimum-flow-decomposition.md), including flow values on nodes, [subpath constraints](subpath-constraints.md) and [ignored edges or nodes](ignoring-edges.md). With subpath constraints, a path is safe if it is in every decomposition *satisfying the constraints*.
    - Graphs with cycles are not supported.

## 2. Integer and real weights, and larger $k$

- With `weight_type=int`, only the decompositions with integer weights are considered, and with `weight_type=float` those with real weights. The safe paths can thus be different. By default, the weights are integers if all input values are integers (see [Weight type](weight-type.md)).
- If you pass a `k` larger than the minimum, all decompositions into **at most** `k` paths are considered. Then there are fewer or shorter safe paths, but you do not need to assume that the true decomposition is a minimum one. If there is no decomposition into `k` paths, `solve()` returns `False`.

## 3. Time limit

If the time limit is reached, `solve()` returns `False`. In this case:

- `get_safe_paths()` returns only paths that are proven to be safe. They may not be maximal, and some may be missing.
- `get_unproven_paths()` returns the other candidates. Every safe path is contained in a path of one of these two lists.
- `solve_statistics["status"]` is `"time_limit"`. Its other values are `"infeasible"`, `"unverified"` and `"solver_error"`.

## 4. Solution method

The safe paths are found with *group tests* ([Dias et al., 2023](https://doi.org/10.1093/bioinformatics/btad640)). We keep a set of paths that could be safe, starting with the paths of one decomposition. Then we solve an (M)ILP to find a decomposition that avoids at least one of them. If there is one, we replace the paths by their common subpaths with this decomposition, and repeat. Otherwise, all paths in the set are safe. This is analogous to computing the *backbone* of a propositional formula ([Janota et al., 2015](https://doi.org/10.3233/AIC-140640)).

With `scheme="top-down"`, the algorithm of Dias et al. is used instead. It gives the same result with more tests.

Every decomposition returned by the solver is checked. You can also check the last answer of the solver, namely that all paths are safe, with a second solver:

``` python
model = fp.MinFlowDecompSafePaths(
    graph, flow_attr="flow",
    solver_options={"external_solver": "highs"},
    confirm_solver_options={"external_solver": "gurobi"})
```

## 5. References

1. Fernando H. C. Dias, Manuel Cáceres, Lucia Williams, Brendan Mumey, Alexandru I. Tomescu. [**A safety framework for flow decomposition problems via integer linear programming**](https://doi.org/10.1093/bioinformatics/btad640). Bioinformatics 39(11), btad640, 2023.
2. Shahbaz Khan, Milla Kortelainen, Manuel Cáceres, Lucia Williams, Alexandru I. Tomescu. [**Safety and Completeness in Flow Decompositions for RNA Assembly**](https://doi.org/10.1007/978-3-031-04749-7_11). RECOMB 2022.
3. Mikoláš Janota, Inês Lynce, João Marques-Silva. [**Algorithms for computing backbones of propositional formulae**](https://doi.org/10.3233/AIC-140640). AI Communications 28(2), 161-177, 2015.
4. Charlie Shucheng Zhu, Georg Weissenbacher, Divjyot Sethi, Sharad Malik. **SAT-based techniques for determining backbones for post-silicon fault localisation**. IEEE HLDVT 2011.

::: flowpaths.MinFlowDecompSafePaths
    options:
      filters:
        - "!^_"

!!! info inline end "See also"

    - [Minimum Flow Decomposition](minimum-flow-decomposition.md)
    - [Subpath constraints](subpath-constraints.md)

# Safe Paths of Minimum Flow Decompositions

## 1. Definition

A flow can have several minimum decompositions, and a solver returns an arbitrary one of them. A path is *safe* if it can be trusted whichever of them is the true one:

- **INPUT**: A directed **acyclic** graph with a flow, as for [Minimum Flow Decomposition](minimum-flow-decomposition.md), and optionally a number $k$ of paths (by default, the minimum number of paths of a decomposition).

- **OUTPUT**: All *maximal safe paths*: the paths that are contained, as contiguous subpaths, in some path of **every** decomposition of the flow into $k$ weighted paths, and that are not contained in a longer such path.

For example, in the graph below there are two minimum decompositions, both with $k = 3$ paths: the paths of weight 2 through `a` and `c` can be continued through `d` and `e`, or through `e` and `d`. The path `s, b, t` of weight 3 is in both, so it is safe. It is not in every decomposition into more paths: `s, a, b, t` and `s, b, d, t` can be used instead.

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
    - The inputs are those of [Minimum Flow Decomposition](minimum-flow-decomposition.md): **flow values on nodes** (`flow_attr_origin = "node"`), with additional start and end nodes, [subpath constraints](subpath-constraints.md) (with full or partial coverage), [ignored edges or nodes](ignoring-edges.md), several sources and sinks, and edges of flow 0 are supported. With subpath constraints, a path must be contained in every decomposition *that satisfies the constraints*, so there are in general more, or longer, safe paths. A path of weight 0 is not a path of a decomposition, so `subpath_constraints_min_weight` must be positive.
    - Graphs with cycles are not supported.

## 2. Integer and float weights, and larger $k$

- With `weight_type=int`, the decompositions are those with positive **integer** weights; with `weight_type=float`, those with positive real weights. The default `"auto"` means `int` if all input values are integers, and `float` otherwise (see [Weight type](weight-type.md)). These are different sets of decompositions, and also the minimum number of paths can be different, so the safe paths can be different. With float weights, a path covering a subpath constraint has weight at least `subpath_constraints_min_weight` (default 1e-4), and decompositions that differ from the flow by less than the tolerance of the solver are handled as explained in [Section 4](#4-correctness).
- If `k` is given and it is larger than the minimum, the decompositions are those with **at most** `k` paths. There are more of them, so the safe paths are fewer or shorter, but they do not rely on the assumption that the true decomposition has the minimum number of paths. If there is no decomposition into `k` paths, `solve()` returns `False` with the status `"infeasible"`.

## 3. Time limit

`solver_options={"time_limit": 60}` limits the time of the entire `solve()`. If `solve()` returns `False`, then `is_solved()` is `False`, `get_solution()["complete"]` is `False`, and

- `get_safe_paths()` returns only paths that were **proven** to be safe. These are at least the maximal paths safe for *all* flow decompositions, of any number of paths (the paths of positive *excess flow*, computed without a solver), and, with the top-down scheme, also the windows proven safe by the tests that were completed. They may not be maximal, and others may be missing.
- `get_unproven_paths()` returns the remaining candidates: every safe path is contained in one of these paths or in a path of `get_safe_paths()`, but these paths themselves are not known to be safe.
- `solve_statistics["status"]` is the reason: `"time_limit"`, `"infeasible"`, `"unverified"` or `"solver_error"`.

## 4. Correctness

The safe paths are found with *group tests* ([Dias et al., 2023](https://doi.org/10.1093/bioinformatics/btad640)): an (M)ILP whose solutions are all decompositions into (at most) $k$ paths, and which asks for one avoiding some path of a given set of paths. If there is none, all the paths in the set are safe.

**Scheme `"pool"`** (default). It keeps a set $W$ of paths: at first, the paths of one minimum decomposition; then, after every new decomposition, the maximal common subpaths of the paths in $W$ and of its paths. Every test asks for a decomposition avoiding at least one path of $W$. A safe path is contained in some path of every decomposition, and thus always in some path of $W$; when there is no decomposition avoiding a path of $W$, all paths of $W$ are safe, so they are exactly the maximal safe paths. There is only one test with the answer "no", the last one. This is a known algorithm for the *backbone* of a propositional formula, i.e. the literals true in all models (Zhu et al., 2011; Algorithm 4 of [Janota et al., 2015](https://doi.org/10.3233/AIC-140640)), applied to paths instead of literals.

**Scheme `"top-down"`**: the algorithm AllMaxSafe-TopDown of Dias et al., which shortens the unsafe paths of one decomposition by one node at a time. It gives the same result with more tests, and is included for comparison.

With `group_test="any"` (default) a test looks for a decomposition avoiding at least one path; with `"max"`, for one avoiding as many as possible. Paths of positive excess flow are never tested.

Not every optimization of the models is allowed in the group tests, because the model must keep *all* decompositions. The [safety optimizations](solver-options-optimizations.md) do keep them, up to the order of the paths (they fix, to distinct paths of the solution, subpaths that are in every decomposition), and so do the unitig contraction, the bounds on the weights, the filling of the constraint gaps and the product flow conservation. The greedy decomposition, the heuristics, and paths passed by the user as safe are not used in the tests. They can be used to find the first decomposition.

A wrong answer of a solver could make this class return a path that is not safe, so:

- every decomposition returned by a solver is checked exactly, in integer or rational arithmetic (the weights are recomputed from the paths, if needed). If it is not a decomposition, then it is excluded and the test is repeated (`solve_statistics["num_rejected_decompositions"]`), or the status is `"unverified"`. Only if the flow values are fractional floats that are not exactly conserved, the check has a tolerance;
- the model of a test always has a solution, also when all the paths are safe (it maximizes the number of avoided paths, which can be 0). Therefore, an answer "infeasible" of the solver is known to be wrong, and never makes a path safe. This does happen: HiGHS 1.15.1 and 1.16.1 have an error in the presolve of MIPs. HiGHS is then run again without presolve (`solve_statistics["num_false_infeasible"]`); otherwise the status is `"solver_error"`;
- the answer "at most 0 paths can be avoided" is trusted, as for any other optimum computed by a solver. To check it with a second solver, use `confirm_solver_options`, for example:

``` python
model = fp.MinFlowDecompSafePaths(
    graph, flow_attr="flow",
    solver_options={"external_solver": "highs"},
    confirm_solver_options={"external_solver": "gurobi"})
```

The minimality of $k$ is also an answer of the solver (that there is no decomposition into $k-1$ paths). If it were wrong, the paths returned would still be contained in every minimum decomposition, because the test considers all decompositions into *at most* $k$ paths, but they might not be maximal.

## 5. References

1. Fernando H. C. Dias, Manuel Cáceres, Lucia Williams, Brendan Mumey, Alexandru I. Tomescu. [**A safety framework for flow decomposition problems via integer linear programming**](https://doi.org/10.1093/bioinformatics/btad640). Bioinformatics 39(11), btad640, 2023.
2. Shahbaz Khan, Milla Kortelainen, Manuel Cáceres, Lucia Williams, Alexandru I. Tomescu. [**Safety and Completeness in Flow Decompositions for RNA Assembly**](https://doi.org/10.1007/978-3-031-04749-7_11). RECOMB 2022.
3. Mikoláš Janota, Inês Lynce, João Marques-Silva. [**Algorithms for computing backbones of propositional formulae**](https://doi.org/10.3233/AIC-140640). AI Communications 28(2), 161-177, 2015.
4. Charlie Shucheng Zhu, Georg Weissenbacher, Divjyot Sethi, Sharad Malik. **SAT-based techniques for determining backbones for post-silicon fault localisation**. IEEE HLDVT 2011.

::: flowpaths.MinFlowDecompSafePaths
    options:
      filters:
        - "!^_"

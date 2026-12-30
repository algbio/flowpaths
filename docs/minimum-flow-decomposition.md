!!! info inline end "See also"

    - [k-Flow Decomposition](k-flow-decomposition.md)
    - [Safe Paths of Minimum Flow Decompositions](minimum-flow-decomposition-safe-paths.md)
    - [Minimum Flow Decomposition with Cycles](minimum-flow-decomposition-cycles.md)

# Minimum Flow Decomposition

## 1. Definition

The Minimum Flow Decomposition problem on a directed **acyclic** graph (*DAG*) is defined as follows:

- **INPUT**: A directed graph $G = (V,E)$, and a *flow* on $G$, namely weights $f(u,v)$ for every edge $(u,v)$ of $G$, such that for every node $v$ that is not a source or sink of $G$, it holds that the sum of the flow values entering $v$ equals the sum of the flow values exiting $v$. This property is called *flow conservation*. 

- **OUTPUT**: A minimum number $k$ of source-to-sink paths, $P_1,\dots,P_k$, with a weight $w_i$ associated to each $P_i$, such that for every edge it holds that its flow value equals the sum of the weights of the paths going through the edge. Formally, 
$$
f(u,v) = \sum_{i \in \\{1,\dots,k\\} : (u,v) \in P_i }w_i, ~~\forall (u,v) \in E.
$$

!!! success "Note"
    - This class support also graphs with **flow values on nodes**. Set the parameter `flow_attr_origin = "node"`. For details on how these are handled internally, see [Handling graphs with flows / weights on nodes](node-expanded-digraph.md).
    - The graph may have more than one source or sink nodes, in which case the solution paths are just required to start in any source node, and end in any sink node.

For example, the directed graph below satisfies the flow conservation property:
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
```

A decomposition into 3 paths, in red, orange and blue, of weights 4, 2 and 7, respectively is shown below. There is no decomposition into a smaller number of paths, and thus this decomposition is also a minimum flow decomposition.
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

!!! warning "Integer weights by default"
    If all flow values are integers, the weights are integers, otherwise real numbers (`weight_type="auto"`, see [Weight type](weight-type.md)). Up to version 0.4.1 the default was `weight_type=float`: pass it to allow fractional weights for integer flow values, for example if a decomposition with [subpath constraints](subpath-constraints.md) is infeasible with integer weights.

## 2. Solving the problem

We create the graph as a [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html). In real project, you will likely have a method that transforms your graph to a DiGraph. We also give an attribute `flow` for every edge storing its flow value.

``` python
import flowpaths as fp
import networkx as nx

graph = nx.DiGraph()
graph.add_edge("s", "a", flow=6)
graph.add_edge("s", "b", flow=7)
graph.add_edge("a", "b", flow=2)
graph.add_edge("a", "c", flow=4)
graph.add_edge("b", "c", flow=9)
graph.add_edge("c", "d", flow=6)
graph.add_edge("c", "t", flow=7)
graph.add_edge("d", "t", flow=6)
```
We now create a Minimum Flow Decomposition solver with default settings, by specifying that the flow value of each edge is in the attribute `flow` of the edges. Note that `MinFlowDecomp` just creates the model. You need to call `solve()` to solve it.

``` python
mfd_model = fp.MinFlowDecomp(graph, flow_attr="flow")
mfd_model.solve()
```

The model might not be solved because the MILP solver couldn't do it in the time it had allocated, or other problems. Thus, you need to check if it was solved, and then get its solution. The solution of `MinFlowDecomp` is a dictionary, with an key `'paths'`, and a key `'weights'`:

``` python
if mfd_model.is_solved():
    solution = mfd_model.get_solution()
    print(solution)
    # {'paths': [
    #   ['s', 'b', 'c', 't'], 
    #   ['s', 'a', 'c', 'd', 't'], 
    #   ['s', 'a', 'b', 'c', 'd', 't']], 
    # 'weights': [7, 4, 2]} 
```

!!! info "Lower bounds on the number of paths"
    `MinFlowDecomp` solves the [k-Flow Decomposition](k-flow-decomposition.md) problem for $k = L, L+1, \dots$, and returns the first solution found. The lower bound $L$ is the maximum of the edge width of the graph (the minimum number of paths covering all edges; Vatinlen et al. 2008, Proposition 12) and $\lceil \log_2 D \rceil$, where $D$ is the number of distinct flow values, since $k$ paths can generate at most $2^k$ distinct sums of weights (Vatinlen et al. 2008, Proposition 16). Further lower bounds can be enabled with the [optimization options](solver-options-optimizations.md). With integer weights, a decomposition found before the search by the linear MFD-with-given-weights model (MFDW; Grigorjew et al., SEA 2024) is an upper bound: it is returned as soon as $k$ reaches its number of paths (option `"optimize_with_mfdw"`), and so is the decomposition of the catfish heuristic (Shao and Kingsford, TCBB 2019; option `"optimize_with_catfish"`), whose path weights are also given to MFDW. At every $k$, before the kFlowDecomp model, MFDW with exactly $k$ paths and weights among the flow values (and their differences at a node) may already find a decomposition, which is then optimal (option `"optimize_with_restricted_weights_probe"`). With integer weights, $k$ paths must split the flow values of every one-crossing cut (e.g. a maximum antichain) into $k$ parts: for $k$ up to the width plus 2, this excludes $k$ combinatorially or decides it with a compact exact model (options `"use_split_weights_lowerbound"`, `"optimize_with_split_weights"`). An antichain whose edges need extra *free* paths (their flow value is not a sum of other parts) raises the lower bound and, when the gap to the best known decomposition is one path, anchors an exact decision at that antichain (options `"use_mandatory_free_lowerbound"`, `"optimize_with_anchored_split"`). With contiguous subpath constraints of full coverage and integer weights, the bridge reduction of Williams, Tomescu and Mumey (TCBB 2023) gives a decomposition satisfying the constraints, likewise an upper bound (option `"optimize_with_fdsc_heuristic"`). With integer weights and few source-to-sink routes, a minimum decomposition is often found before the search, without an ILP, by optimizing over the integer exchanges between routes (option `"optimize_with_affine_decomposition"`). On hard integer instances (width at least 10 and a greedy decomposition at least 2 paths above the lower bound), the antichain bound is also checked at every one-crossing cut, with exact pairing exclusions, and k is decided at a saturated cut by routing the complete finite domains of the free path weights (options `"use_split_cut_scan_lowerbound"`, `"optimize_with_split_weight_classes"`). On these instances, the catfish decomposition is also improved by re-coupling path segments at one or two junctions (option `"optimize_with_junction_refinement"`), and, when this leaves a gap of one path and brings a new path weight, MFDW is retried once with it (option `"optimize_with_junction_mfdw_rescue"`).

!!! info "Which method answered: `solve_statistics` and `fd_model`"
    Because of these methods, the answer of `MinFlowDecomp` may come from different models. After `solve()`,
    `solve_statistics` always has the following keys (`MinFlowDecomp.MFD_STATISTICS_KEYS`), whatever answered:

    - `"mfd_method"`: which method answered: `"kFlowDecomp"` (the [k-Flow Decomposition](k-flow-decomposition.md) model
      at $k$), `"affine_decomposition"`, `"component_split"`, `"given_weights"`, a decomposition known before the search
      and accepted at $k$ (`"mfdw"`, `"catfish"` (possibly improved by the junction refinement), `"fdsc_heuristic"`,
      `"junction_mfdw_rescue"`), `"restricted_weights_probe"`, `"split_weight_classes"`, `"anchored_split"`,
      `"split_weights"` or `"equal_flow_splits"` (the `kFlowDecomp` model on a graph with split nodes); `None` if not solved;
    - `"mfd_model"`: the class name of `fd_model`;
    - `"mfd_k"`: the number of paths of the solution;
    - `"mfd_lowerbound_k"` and `"mfd_upperbound_k"`: lower and upper bounds on the minimum number of paths (both equal
      to `"mfd_k"` when solved; otherwise every $k$ below the lower bound was proven infeasible, and the upper bound
      is the fewest paths of a known decomposition, or `None`);
    - `"optimizations_applied"`: the set of optimizations applied by the answering model (if it records them, as
      `kFlowDecomp` does; with the component split, those of the component models), plus the option of the method
      that answered (e.g. `"optimize_with_mfdw"`);
    - `"mfd_solve_time"`: the time of `solve()`, in seconds.

    The other keys depend on the method. The attribute `fd_model` is the model whose solution was accepted: a
    `kFlowDecomp`, or one of the models of the methods above (`MFDWModel`, `CatfishModel`, `FDSCHeuristicModel`,
    `AffineDecomposition`, `SplitMFDWModel`, or a plain validated solution for the weight classes); with the component split it is `None` (the solution is the union of
    those of the components). Only `fd_model.get_solution(remove_empty_paths=True)`, `fd_model.is_solved()`,
    `fd_model.is_valid_solution()` and `fd_model.solve_statistics` are guaranteed: attributes of `kFlowDecomp` such
    as `solver`, `edge_vars` or `path_weights_vars` exist only when `"mfd_method"` is `"kFlowDecomp"` or
    `"given_weights"`. To always get a `kFlowDecomp` model, switch the other methods off (see
    [optimization options](solver-options-optimizations.md)).

## 3. References

There are several works on this problem, for example.

1. Vatinlen, Benedicte, et al. [**Simple bounds and greedy algorithms for decomposing a flow into a minimal set of paths**](https://fc.isima.fr/~mahey/ejor_2008.pdf). European Journal of Operational Research 185.3 (2008): 1390-1401.

2. Shao, Mingfu, and Carl Kingsford. [**Theory and a heuristic for the minimum path flow decomposition problem**](https://ieeexplore.ieee.org/iel7/8857/4359833/08126870.pdf). IEEE/ACM Transactions on Computational Biology and Bioinformatics 16.2 (2017): 658-670.

3. Kloster, Kyle, et al. [**A practical fpt algorithm for flow decomposition and transcript assembly**](https://epubs.siam.org/doi/pdf/10.1137/1.9781611975055.7) 2018 Proceedings of the Twentieth Workshop on Algorithm Engineering and Experiments (ALENEX). Society for Industrial and Applied Mathematics, 2018.

4. Shao, Mingfu, and Carl Kingsford. **Accurate assembly of transcripts through phase-preserving graph decomposition** (Scallop). Nature Biotechnology 35 (2017): 1167-1169.

5. See also flowpaths [References](references.md), and the other papers cited by these works.

::: flowpaths.MinFlowDecomp
    options:
      filters: 
        - "!^_"
        - "!solve_time_elapsed"
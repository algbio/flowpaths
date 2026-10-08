# Subpath constraints in DAGs

!!! info inline end "See also"

    - [Subset constraints in general graphs](subset-constraints.md)

## 1. Definition

To any of the models on directed acyclic graphs that are based on (or inherit from) the [AbstractPathModelDAG](abstract-path-model.md) class you can add *subpath constraints*. This means the following. Say that you have prior knowledge of some (shorter) paths that *must* appear in at least one solution path of you model. These *constrain* the space of possible solution paths.

Let's consider the [Minimum Flow Decomposition](minimum-flow-decomposition.md) problem, and let's take the example graph from there. Let's assume that you want the subpath `[a,c,t]` (which we draw in brown) to appear in at last one solution path. 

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
    linkStyle 3,7 stroke:brown,stroke-width:3;
```

For example, the following flow decomposition doesn't contain `[a,c,t]`, in the sense that neither red, orange, or blue paths contain it.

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

A valid decomposition that contains it, and has the minimum number of paths is the following. Note that `[a,c,t]` now appears in the orange path.

``` mermaid
flowchart LR
    s((s))
    a((a))
    b((b))
    c((c))
    d((d))
    t((t))
    c -->|6| d
    d -->|6| t
    s -->|2| a
    a -->|2| b
    b -->|2| c
    c -->|2| t
    linkStyle 2,3,4,5 stroke:red,stroke-width:3;
    s -->|4| a
    a -->|4| c
    c -->|4| t
    linkStyle 6,7,8 stroke:orange,stroke-width:3;
    s -->|1| b
    b -->|1| c
    c -->|1| t
    linkStyle 9,10,11 stroke:blue,stroke-width:3;
    s -->|6| b
    b -->|6| c
    linkStyle 0,1,12,13 stroke:green,stroke-width:3;
```

## 2. Example: Adding subpath constraints to Minimum Flow Decomposition

!!! tip "Note 1"
    Any existing decomposition model based on [AbstractPathModelDAG](abstract-path-model.md) supports subpath constraints.

!!! tip "Note 2" 
    The models support adding non-contiguous subpath constraints. In mathematical terms, they can be sequences of edges that don't necessarily share endpoints. Then, at least one solution path is required to contain this sequence of edges. Since the graph is a DAG, then the edges also appear in the order they are in the sequence.


We create the graph as a [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html).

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

We now create a solver by specifying that the flow value of each edge is in the attribute `flow` of the edges, and setting `subpath_constraints` as a list, containing the single constraint `[("a", "c"),("c", "t")]`. Note that we pass the constraint as a list of edges, because of Note 2 above.

``` python
mfd_model = fp.MinFlowDecomp(
        graph, 
        flow_attr="flow", 
        subpath_constraints=[[("a", "c"),("c", "t")]])
        
mfd_model.solve() # We solve it
if mfd_model.is_solved():
    print(mfd_model.get_solution())
    # {'paths': [['s', 'a', 'b', 'c', 't'], ['s', 'a', 'c', 't'], ['s', 'b', 'c', 't'], ['s', 'b', 'c', 'd', 't']], 'weights': [2.0, 4.0, 1.0, 6.0]}
```

## 3. Relaxing the constraint coverage

### 3.1 Edge coverage fraction

Suppose that you have have a subpath constraint, but you're not sure the subpath must appear entirely in a solution path. In this case, you can require that a give fraction of its edges appear in a solution path. For example, say you have the constraint `['s','a','c','t']`. Then, if you require that 50% of its edges appear in a solution path, the red path in the first flow decomposition on top (with 3 paths) contains `['s','a','c']`, thus 66% of its edges appea in the red path, and thus the decomposition satisfies this constraint. You can set this percentage via the parameter `subpath_constraints_coverage` $\in [0,1]$.

``` python
mfd_model = fp.MinFlowDecomp(
        graph, 
        flow_attr="flow", 
        subpath_constraints=[[("s", "a"),("a", "c"),("c","t")]], 
        subpath_constraints_coverage=0.75)
```

### 3.2 Edge length coverage fraction

If for every edge you also have an associated length, then you can specify the coverage constraint as a fraction of the total edge length of the contraint.

For example, suppose we have a graph, where the attribute `length` stores the edge lengths.

``` python
graph2 = nx.DiGraph()
graph2.add_edge("s", "a", flow=6, length=1) #
graph2.add_edge("s", "b", flow=7, length=2)
graph2.add_edge("a", "b", flow=2, length=9)
graph2.add_edge("a", "c", flow=4, length=20) #
graph2.add_edge("b", "c", flow=9, length=9)
graph2.add_edge("c", "d", flow=6, length=29)
graph2.add_edge("c", "t", flow=7, length=15) #
graph2.add_edge("d", "t", flow=6, length=1)
```

When initializing the solver, we pass `length_attr="length"` so that the solver knows from which edge attribute to get the lengths, and set the parameter `subpath_constraints_coverage_length` to say 0.6. The constraint has total length 1+20+15 = 36, and the length coverage fraction requires that 0.6 * 36 = 6 of the subpath length be covered by some solution path. This means that covering the edge `("s", "a")` alone is not enough to satisfy the constraint, as it could cover only length 1.

``` python
mfd_model = fp.MinFlowDecomp(
    graph2, 
    flow_attr="flow", 
    length_attr="length", 
    subpath_constraints=[[("s", "a"),("a", "c"),("c","t")]], 
    subpath_constraints_coverage_length=0.6
    )
```
## 4. Using only a fraction of the constraints

When some constraints may be wrong (for example, misassembled contigs of a viral contig variation graph), you can ask
that only a fraction $p$ of them be *used* (Bedaux 2026, "p-used"): a constraint is used if some solution path of weight
at least `subpath_constraints_min_weight` contains it (with the required coverage, see Section 3), and the used constraints
must make up at least a fraction $p$ of

- their number: `subpath_constraints_used = p` (at least $\lceil p\,|S| \rceil$ of the $|S|$ constraints), or
- their total length: `subpath_constraints_used_length = p` (the length of a constraint is the sum of the lengths
  `length_attr` of its edges, or of its nodes for node-weighted graphs; missing lengths are 1).

The solver chooses which constraints to leave out. This is available in `kLeastAbsErrors`, `kMinPathError`,
`kLeastSquares`, `kFlowDecomp`, `MinFlowDecomp`, `kPathCover`, `MinPathCover`, and through
[NumPathsOptimization](numpathsoptimization.md). The default 1 (and every value with which no constraint can be left out,
e.g. $p = 0.95$ with 10 constraints) gives the usual model.

``` python
mpc = fp.MinPathCover(G, cover_type="node", subpath_constraints=contigs, subpath_constraints_used=0.9)
mpc.solve()
k = len(mpc.get_solution()["paths"])
model = fp.kLeastAbsErrors(G, flow_attr="flow", flow_attr_origin="node", k=k, subpath_constraints=contigs,
                           subpath_constraints_used=0.9)
model.solve()
```

**Formulation.** On top of the variables $r_{i,j}$ ("path $i$ covers constraint $j$", with $w_i \ge m\,r_{i,j}$), a
variable $u_j \in [0, 1]$ per constraint, $u_j \le \sum_i r_{i,j}$ instead of $\sum_i r_{i,j} \ge 1$, and
$\sum_j \omega_j u_j \ge R$ ($\omega_j = 1$ and $R = \lceil p|S| \rceil$, or $\omega_j$ = the length of constraint $j$
and $R = p \sum_j \omega_j$). The $u_j$ can be continuous: in an integer solution $\sum_i r_{i,j}$ is an integer
(optimization option `subpath_constraints_used_binary` makes them binary).

**What changes.** A constraint that may be left out is no longer a subpath of every solution, so the optimizations that
use the constraints as facts are not applied (the constraints as safe sequences, their edges as trusted edges, the lower
bounds and the minimum-flow covers with the constraints, the split into weakly connected components, the constraint-flow
check of `MinFlowDecomp`, ...). Two exact optimizations of their own (on by default):

- `optimize_with_forced_used_constraints`: a constraint lying on every path through an edge that every (optimal)
  solution uses with a path of at least the minimum weight (every edge to cover in `kPathCover`; the edges with flow
  above $k$ times the largest weight below the minimum weight in `kFlowDecomp`; the edges whose cost alone exceeds an
  upper bound on the optimum in `kLeastAbsErrors` / `kLeastSquares`) is used anyway, so it becomes a hard constraint and
  its weight counts towards $R$; if these meet $R$, the other constraints are dropped.
- `optimize_with_used_constraints_cover_bound` (`MinPathCover`): a cover meeting the requirement, found by dropping the
  constraints that force an extra path greedily (minimum flows, as in the next section), is an upper bound; the ILPs are
  solved only for the smaller values of k (often none, when the cover meets the width).

!!! warning "Not a substitute for a good k"

    With `MinPathCover` under the same fraction, k is the minimum number of paths for *some* choice of constraints: on
    graphs where the cover with all constraints already underestimates the number of true paths (e.g. haplotypes that
    differ only by a few SNPs), leaving constraints out lowers k further.

## Dropping the constraints that alone force an extra path (erroneous constraints)

When the constraints come from an upstream assembler (e.g. the contigs of a viral contig variation graph), a
misassembled (chimeric) contig is incompatible with the true paths and forces one extra path; the number of paths taken
from `MinPathCover` with the constraints then exceeds the true one, and the models become much harder to solve. With
`subpath_constraints_drop_critical=True` (`MinPathCover`, `kLeastAbsErrors`, `kMinPathError`, also through
`NumPathsOptimization`), the constraints whose removal lowers the minimum path cover with the constraints are dropped
before the model is built, round by round (minimum flows, no ILP; see `flowpaths.utils.critical_subpath_constraints`).
A dict `{"max_support": x}` drops a critical constraint only if the smallest flow value of its elements is below x times
the largest flow value. This option is **not exact** (it changes the input: a critical constraint may also be a true one)
and is off by default (it is not part of the auto mode: no feature of the graph tells a misassembled constraint from a
true one).

!!! tip "Recommended for contig-based viral data"

    When the constraints are contigs of a (viral) contig variation graph, use `subpath_constraints_drop_critical=True` in
    `MinPathCover` and in the model: on the contig graphs of the Huizenga MSc thesis it made 9 of 20 held-out graphs whose
    cover with all contigs exceeds the number of haplotypes solvable in 60 s with the true haplotypes (path F1 +0.06 to
    +0.18), and it changed nothing on the graphs whose cover already equals it. A useful diagnostic is to compare
    `MinPathCover` with and without the contigs: if the contigs raise the number of paths, some of them likely force
    extra paths.

    **When not to use it:** when the contigs are correct but the path cover with all of them already *underestimates*
    the number of paths (e.g. haplotypes differing by a few SNPs, where one path can contain the contigs of two
    haplotypes): then every critical contig is a true one. On Bedaux's noise-free artificial graphs it lowered the path
    F1 from 0.662 to 0.606. Partially used constraints (Section 4) are the exact (but slower) alternative.

    The preset [`viral_contig_graphs`](presets.md#viral-contig-graphs) sets this option together with the other
    settings recommended for these graphs.

!!! tip "Read paths of long reads as constraints"

    When the constraints are the read paths of long reads (e.g. IsoQuant intron graphs), a read path seen a few times
    in a gene sequenced at a high depth still forces a path of its own. Keeping only the read paths with at least 0.1%
    of the gene's reads (`fp.utils.filter_subpath_constraints_by_support`), and removing the intron vertices with less
    than 1% of the weight of an adjacent intron (`fp.utils.junction_ratio_filter`), raised the intron-chain F1 by 0.2
    on simulated Mouse ONT data and by 0.4–0.55 on full-depth SIRV ONT data (held out); see the preset
    [`long_read_intron_graphs`](presets.md#long-read-intron-graphs).

``` python
mpc = fp.MinPathCover(G, cover_type="node", subpath_constraints=contigs, subpath_constraints_drop_critical=True)
mpc.solve()
k = len(mpc.get_solution()["paths"])
model = fp.kLeastAbsErrors(G, flow_attr="flow", flow_attr_origin="node", k=k, subpath_constraints=contigs,
                           subpath_constraints_drop_critical=True)
model.solve()
print(model.solve_statistics["subpath_constraints_dropped"])
```

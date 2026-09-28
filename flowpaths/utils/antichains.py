"""
**Antichain-determined path weights** for exact flow decomposition on DAGs (`optimize_with_antichain_weights`, see
[`safetycuts.py`](safety-cuts.md) §2 and `notes/11_beyond_fixing_safety.md` §2), and the structure of all maximum
antichains used by it.

Let $F$ be the exact edges of the model graph (the edges whose explained flow, the sum of the weights of the paths through
them, equals their value $f$ in every feasible solution; for `kFlowDecomp`, all edges that are not ignored), and let
$D = \\{e \\in F : f(e) > 0\\}$ and $Z = \\{e \\in F : f(e) = 0\\}$. A path of positive weight never uses an edge of $Z$.
Two edges are *comparable* if some source-to-sink path of the graph without $Z$ contains both; an *antichain* is a set
of pairwise incomparable edges of $D$.

## 1. The claim

**Claim.** Consider any feasible solution with $k$ paths, and an antichain $A \\subseteq D$ with $|A| = k$. Then every
path contains exactly one edge of $A$, every edge $a \\in A$ is on exactly one path, and the weight of that path is
$f(a)$. In particular, the multiset of the path weights is $\\{f(a) : a \\in A\\}$.

**Proof.** Every $a \\in A$ has explained flow $f(a) > 0$, so some path of positive weight contains it. A path of
positive weight avoids $Z$, so it contains at most one edge of $A$. Hence the $k$ edges of $A$ lie on $k$ distinct paths
of positive weight, which are all the paths, each containing exactly one edge of $A$; so $a$ is on exactly one path,
whose weight is the explained flow $f(a)$. $\\square$

The proof does not need every path to cross $A$ a priori, nor flow conservation: it holds with ignored edges (they are not
in $F$), with zero-flow edges, with additional start and end nodes, and with subpath constraints (which only remove
solutions). On the contracted model graph (`flowpaths/utils/contraction.py`), a model edge is exact with the value of any
exact original edge that it contains, and every solution path is a path of the model graph, so the claim applies to it.
A maximum antichain has size equal to the *width* $w$ (the minimum number of paths covering $D$, Dilworth's theorem for
edges); a solution has at least $w$ paths, and **at $k = w$ its weights are known**. The level cuts of
`stDAG.get_level_cuts()` with $k$ positive exact edges (`optimize_with_exact_cut_weights`) are a special case: the positive
exact edges of a level cut are an antichain.

## 2. All maximum antichains: minimum flow and residual graph

Let $g$ be a minimum $s$-$t$ flow with $g(e) \\ge 1$ on $D$, $g(e) = 0$ on $Z$, and no other bounds (one min-cost flow,
`mfdbounds.min_flow`); its value is $w$. Let $R$ be its residual graph for decreasing the flow: an arc $u \\to v$ for every
edge $(u, v)$ with $g(u, v) > \\ell(u, v)$ (the lower bound), and an arc $v \\to u$ for every edge $(u, v)$ with
$g(u, v) <$ its upper bound (all edges except those of $Z$). Since $g$ is minimum, $t$ is not reachable from $s$ in $R$.
Call a node set $S$ *closed* if $s \\in S$, $t \\notin S$, and no arc of $R$ leaves $S$. For such an $S$, no edge outside
$Z$ enters $S$, the edges leaving $S$ carry $g = \\ell$, and $A(S) = \\{(u, v) \\in D : u \\in S, v \\notin S\\}$ is an antichain
of size $\\sum_{e \\text{ leaving } S} g(e) = w$, i.e. a **maximum antichain**. Conversely, every maximum antichain $A$ is some
$A(S)$: decompose $g$ into $w$ paths (they avoid $Z$); each contains at most one edge of $A$ and each edge of $A$ is on
one of them, so each contains exactly one, and $g = 1$ on $A$. Let $T$ be $t$ and the nodes reachable (without $Z$) from the
head of an edge of $A$, and $S = V \\setminus T$. A backward arc cannot leave $S$ ($T$ is closed under successors); a
forward arc $u \\to v$ with $u \\in S$, $v \\in T$ would be on an edge of positive flow $\\notin A$, on a flow path whose
$A$-edge is either before it (then $u \\in T$) or after it (then two edges of $A$ are comparable, or there is a cycle). So
$S$ is closed, and $A \\subseteq A(S)$ (the tail of an edge of $A$ is not in $T$, since $A$ is an antichain): $A = A(S)$. This is the lower-bound version of the theorem of **Picard and
Queyranne (1980)**: the minimum cuts correspond to the closed sets of the residual graph of an optimal flow, i.e. to the
ideals of the DAG $R/\\!\\equiv$ obtained by contracting the strongly connected components (SCCs) of $R$. Hence the maximum
antichains form a distributive lattice (**Dilworth 1960** for the maximum antichains of a poset). The smallest closed set,
$S_{\\min}$ = the nodes reachable from $s$ in $R$, gives the **leftmost** maximum antichain (the minimum cut closest to $s$);
the largest, $S_{\\max}$ = the nodes that cannot reach $t$ in $R$, gives the **rightmost** one (closest to $t$).
Listing all of them is output-polynomial (Provan and Shier 1996 for minimum cuts), but their number can be exponential;
the tests below only use the SCCs of $R$ (linear time).

## 3. The certificate: do all maximum antichains have the same values?

By the claim, if two maximum antichains have different multisets of values, **no solution with $k = w$ paths exists**,
and the lower bound of MinFlowDecomp becomes $w + 1$ without solving an ILP. It is enough to compare the leftmost and the
rightmost antichain and the level cuts with $w$ positive edges, but there is an exact test, linear after computing the SCCs:

**Lemma.** All maximum antichains have the same multiset of values if and only if, for every SCC $C$ of $R$ with
$C \\cap S_{\\min} = \\emptyset$ and $C \\subseteq S_{\\max}$ (a *middle* SCC), the values of the edges of $D$ entering $C$ and
of those leaving $C$ are the same multiset.

**Proof.** Let $S$ and $S \\cup C$ be closed, with $C$ an SCC disjoint from $S$. An edge $(y, c) \\notin Z$ with $c \\in C$,
$y \\notin S \\cup C$ would give the arc $c \\to y$ leaving $S \\cup C$; an edge $(c, x) \\notin Z$ with $x \\in S$ would give the arc
$x \\to c$ leaving $S$. So the edges of $D$ entering $C$ come from $S$ (they are in $A(S)$), those leaving $C$ go outside
$S \\cup C$, and $A(S \\cup C) = A(S) - \\mathrm{in}_D(C) + \\mathrm{out}_D(C)$: the change depends only on $C$. Every closed set
is reached from $S_{\\min}$ by adding middle SCCs one at a time (in a topological order of $R/\\!\\equiv$), which proves "if".
Every closed set contains $S_{\\min}$ and is contained in $S_{\\max}$; the middle SCCs of a closed set $S$ can be added to
$S_{\\min}$ one at a time in a reverse topological order of $R/\\!\\equiv$, and every intermediate set is closed. This proves
"if". Conversely, for a middle SCC $C$, the set $S_2 = S_{\\min} \\cup \\mathrm{Reach}_R(C)$ is closed ($t$ is not reachable
from $C \\subseteq S_{\\max}$), and so is $S_1 = S_2 \\setminus C$ (a node reachable from $C$ that reaches $C$ is in $C$):
their antichains differ exactly by $\\mathrm{in}_D(C)$ and $\\mathrm{out}_D(C)$. $\\square$

A second necessary condition is checked: an edge $e = (u, v) \\in D$ lies in some maximum antichain if and only if $v$ is not
reachable from $u$ in $R$ (then $\\mathrm{Reach}_R(u)$ is a closed set containing $u$ and not $v$; $s$ is in it because
$u$ reaches $s$ backwards along edges of positive flow). By the claim, at $k = w$ such an edge is on exactly one path,
whose weight is $f(e)$; if $f(e)$ occurs once in the multiset of the weights, all these edges with value $f(e)$ are on the
same path, so they must be pairwise comparable (a chain).

## 4. Pairing: "equal weight implies same path"

Let $E_A$ be the edges of $D$ lying in some maximum antichain. At $k = w$, when the weights are assigned to the layers
(path $j$ has the known weight $c_j$, see `SafetyCutsMixin._apply_determined_weights`), every $e \\in E_A$ gives, for
every layer $j$:

- $x_{e,j} = 0$ if $f(e) \\neq c_j$ (the path through $e$ has weight $f(e)$);
- $x_{e,j} = 1$ if $j$ is the only layer with $c_j = f(e)$ (equal weight implies same path), and then the edges
  incompatible with all edges fixed to 1 in layer $j$ are fixed to 0;
- $\\sum_{j : c_j = f(e)} x_{e,j} = 1$ otherwise.

When the weights are only determined (not assigned: $w_j = \\sum_{a \\in A} f(a) x_{a,j}$), every $e \\in E_A$ gives
$\\sum_j x_{e,j} = 1$ and $x_{e,j} \\le \\sum_{a \\in A,\\, f(a) = f(e)} x_{a,j}$. All of these follow from the claim for an
antichain $A(S) \\ni e$ (option `antichain_weights_pairing`, off by default: it did not help in the feeling run,
`results/feeling/antichain_weights/summary.md`).

References: J.-C. Picard and M. Queyranne, "On the structure of all minimum cuts in a network and applications",
Mathematical Programming Study 13 (1980) 8-16; R. P. Dilworth, "Some combinatorial problems on partially ordered sets",
Proc. Symposia in Applied Mathematics 10, AMS (1960) 85-90 (the maximum antichains of a finite poset form a
distributive lattice); J. S. Provan and D. R. Shier, "A paradigm for listing (s,t)-cuts in graphs", Algorithmica 15
(1996) 351-372 (listing the minimum cuts); M. Cáceres, M. Cairo, B. Mumey, R. Rizzi and A. I. Tomescu, "Sparsifying,
shrinking and splicing for minimum path cover in parameterized linear time", SODA 2022, arXiv:2107.05717 (maximum
antichains of a DAG as the minimum-flow cuts of its flow reduction).
"""

import time

import networkx as nx

from . import mfdbounds

INF = float("inf")


class AntichainStructure:
    """
    The maximum antichains of the positive exact edges of an s-t DAG (see the module documentation), as computed by
    `compute_antichain_structure()`:

    - `width`: the size $w$ of a maximum antichain;
    - `leftmost`, `rightmost`: the leftmost and rightmost maximum antichains (lists of edges);
    - `values`: the sorted values of `leftmost`;
    - `antichain_edges`: the set $E_A$ of the edges lying in some maximum antichain;
    - `consistent_multisets`: all maximum antichains have the same multiset of values (the lemma of §3);
    - `left_right_differ`: the leftmost and the rightmost antichains have different multisets;
    - `unique_values_on_chains`: for every value occurring once in `values`, the edges of $E_A$ with this value are pairwise
      comparable (§3);
    - `consistent`: both conditions hold (otherwise no decomposition into $w$ paths exists);
    - `num_components`, `num_middle_components`, `num_inconsistent_components`: SCCs of the residual graph;
    - `time`: the computation time (seconds).
    """

    def __init__(self):
        self.width = 0
        self.leftmost = []
        self.rightmost = []
        self.values = []
        self.antichain_edges = set()
        self.consistent_multisets = True
        self.left_right_differ = False
        self.unique_values_on_chains = True
        self.num_components = 0
        self.num_middle_components = 0
        self.num_inconsistent_components = 0
        self.time = 0.0

    @property
    def consistent(self) -> bool:
        return self.consistent_multisets and self.unique_values_on_chains

    def value_classes(self, value: float, value_tolerance: float) -> list:
        """The indices of `values` equal to `value` (within `value_tolerance`)."""
        return [i for i, x in enumerate(self.values) if abs(x - value) <= value_tolerance]


def same_multiset(a: list, b: list, value_tolerance: float) -> bool:
    """Whether the lists of numbers `a` and `b` are equal as multisets, comparing the sorted lists within the tolerance."""
    if len(a) != len(b):
        return False
    return all(abs(x - y) <= value_tolerance for x, y in zip(sorted(a), sorted(b)))


def _residual_graph(G, flow: dict, lower: dict, upper: dict) -> nx.DiGraph:
    R = nx.DiGraph()
    R.add_nodes_from(G.nodes())
    for e in G.edges():
        g = flow[e]
        if g > lower.get(e, 0):
            R.add_edge(e[0], e[1])
        if g < upper.get(e, INF):
            R.add_edge(e[1], e[0])
    return R


def _split_exact(exact: dict, tolerance: float):
    demand = {e for e, value in exact.items() if value > tolerance}
    zero = {e for e, value in exact.items() if abs(value) <= tolerance}
    return demand, zero


def max_weight_antichain(G, exact: dict, weights: dict, tolerance: float = 0.0):
    """
    A maximum-weight antichain of the positive exact edges of the s-t DAG `G` (`exact`: {edge: value}), where the zero
    exact edges are removed (see the module documentation), and `weights` gives a positive integer weight to every
    positive exact edge (missing ones get weight 1). Returns `(weight, antichain)`, or `None` if there is no flow
    covering the positive exact edges (then no path decomposition exists either).

    The antichain is the leftmost minimum cut of the minimum flow with the lower bounds `weights`.
    """
    demand, zero = _split_exact(exact, tolerance)
    demand = {e for e in demand if G.has_edge(*e)}
    lower = {e: int(weights.get(e, 1)) for e in demand}
    upper = {e: 0 for e in zero if G.has_edge(*e)}
    result = mfdbounds.min_flow(G, lower, upper)
    if result is None:
        return None
    value, flow = result
    R = _residual_graph(G, flow, lower, upper)
    S = nx.descendants(R, G.source) | {G.source}
    antichain = [e for e in G.edges() if e in demand and e[0] in S and e[1] not in S]
    return value, antichain


def compute_antichain_structure(G, exact: dict, tolerance: float = 0.0, value_tolerance: float = 1e-9):
    """
    Computes the `AntichainStructure` of the s-t DAG `G` (an `stDAG`, e.g. the model graph), for the exact edges `exact`
    ({edge: value}; values at most `tolerance` are zero), comparing values within `value_tolerance`. Returns `None` if
    there are no positive exact edges, or no flow covering them.
    """
    start_time = time.perf_counter()
    demand, zero = _split_exact(exact, tolerance)
    demand = {e for e in demand if G.has_edge(*e)}
    if not demand:
        return None
    lower = {e: 1 for e in demand}
    upper = {e: 0 for e in zero if G.has_edge(*e)}
    result = mfdbounds.min_flow(G, lower, upper)
    if result is None:
        return None
    width, flow = result
    structure = AntichainStructure()
    structure.width = width

    R = _residual_graph(G, flow, lower, upper)
    C = nx.condensation(R)
    comp = C.graph["mapping"]
    order = list(nx.topological_sort(C))
    structure.num_components = C.number_of_nodes()
    # reach[c]: the bitset of the components reachable from c in R
    reach = [0] * C.number_of_nodes()
    for c in reversed(order):
        bits = 1 << c
        for d in C.successors(c):
            bits |= reach[d]
        reach[c] = bits
    cs, ct = comp[G.source], comp[G.sink]
    left = reach[cs]
    if (left >> ct) & 1:
        # The flow is not minimum (cannot happen)
        raise RuntimeError("antichains: the sink is reachable from the source in the residual graph")
    right = {ct} | nx.ancestors(C, ct)  # the components that reach t: outside S_max

    def in_left(c):
        return (left >> c) & 1

    structure.leftmost = [e for e in G.edges() if e in demand and in_left(comp[e[0]]) and not in_left(comp[e[1]])]
    structure.rightmost = [e for e in G.edges() if e in demand and comp[e[0]] not in right and comp[e[1]] in right]
    structure.values = sorted(exact[e] for e in structure.leftmost)
    structure.left_right_differ = not same_multiset([exact[e] for e in structure.leftmost],
                                                    [exact[e] for e in structure.rightmost], value_tolerance)

    # The lemma of §3: the in- and out-values of the middle components
    in_values, out_values = dict(), dict()
    for e in demand:
        cu, cv = comp[e[0]], comp[e[1]]
        if cu == cv:
            continue
        out_values.setdefault(cu, []).append(exact[e])
        in_values.setdefault(cv, []).append(exact[e])
        # e is in some maximum antichain iff its head is not reachable from its tail in R
        if not (reach[cu] >> cv) & 1:
            structure.antichain_edges.add(e)
    middle = [c for c in range(C.number_of_nodes()) if not in_left(c) and c not in right]
    structure.num_middle_components = len(middle)
    structure.num_inconsistent_components = sum(
        1 for c in middle if not same_multiset(in_values.get(c, []), out_values.get(c, []), value_tolerance))
    structure.consistent_multisets = structure.num_inconsistent_components == 0

    # Values occurring once: their edges in some maximum antichain are on one path
    if structure.consistent_multisets:
        topo = {node: i for i, node in enumerate(G.topological_order)}
        groups = dict()
        for e in structure.antichain_edges:
            classes = structure.value_classes(exact[e], value_tolerance)
            if len(classes) == 1:
                groups.setdefault(classes[0], []).append(e)
        reachable = G.reachable_nodes_from
        for edges in groups.values():
            edges.sort(key=lambda e: (topo[e[0]], topo[e[1]]))
            for (a, b), (c, d) in zip(edges[:-1], edges[1:]):
                if not (b == c or c in reachable[b]):
                    structure.unique_values_on_chains = False
                    break
            if not structure.unique_values_on_chains:
                break
    structure.time = time.perf_counter() - start_time
    return structure


def is_chain(G, edges: list) -> bool:
    """Whether the edges (sorted along a path, see `sort_along_path()`) of the s-t DAG `G` lie on one path."""
    reachable = G.reachable_nodes_from
    return all(b == c or c in reachable[b] for (a, b), (c, d) in zip(edges[:-1], edges[1:]))


def sort_along_path(G, edges) -> list:
    """The distinct edges sorted by the topological order of their tails (their order along a path, if they are on one)."""
    topo = {node: i for i, node in enumerate(G.topological_order)}
    return sorted(set(edges), key=lambda e: (topo[e[0]], topo[e[1]]))

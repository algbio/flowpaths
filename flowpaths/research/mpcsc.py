"""
**Experimental research prototype: Minimum Path Cover with Subpath Constraints (MPC-SC) without merging, and the
maximal safe paths of the covers with at most ell paths that satisfy subpath constraints** (notes/23).

Setting (vertex version). `H` is a DAG with a unique source `s` and a unique sink `t`; an *item* is a path of `H`
(a tuple of vertices; a single vertex is a vertex to cover, a longer tuple a subpath constraint). A *cover* is a set
of s-t paths of `H` such that every item is a (contiguous) subpath of some path of the cover. This contains:

- MPC-SC of Rizzi, Tomescu, Maekinen (BMC Bioinformatics 2014; "RTM" below) with V' = the single-vertex items,
  E' = the one-edge items, P_in = the longer items (their paths may start/end anywhere: add a super source/sink, see
  `add_super_source_sink`);
- the constrained path covers of Caceres et al. (TCBB 2022) (all vertices are items, S/T via a super source/sink);
- the edge version on an stDAG (required edges and edge-path constraints) through the line graph
  (`edge_instance`, `edge_constrained_width`, `edge_cover_safe_paths`): this is R_structural(k) of
  research/cover-safety (`CoverSafety`, no known lists) without ILP.

Main results used here (proofs in notes/23):

1. After removing the items contained in another item, "X and Y lie on a common path, and X starts before Y" is a
   strict partial order on the items (transitive). Hence the minimum size of a cover is the minimum number of chains
   (Dilworth), i.e. the maximum number of pairwise-incompatible items. No merging of overlapping constraints is needed.
2. Sparse network: vertex-split H, one lower-bound-1 arc per item, and an *overlap arc* out(X) -> in(Y) for every pair
   such that a suffix of X is a prefix of Y. A minimum flow is a minimum cover (`min_cover`).
3. Safety: if x_1..x_{p-1} is safe, then P = x_1..x_p is safe iff the network N^P built on the product of H with the
   automaton "the path does not contain P", with the lifts of the items (two lifts with the same last copy are merged
   into one gadget) and the extra item x_1..x_{p-1} on its "on" copies, has no flow of value <= ell. With a two-finger
   scan over a minimum cover this gives all maximal safe paths in polynomial time (`safe_paths`).

Also: a faithful implementation of RTM's reduction (Steps 1-10, merging of overlapping constraints in decreasing
order of overlap, transitive closure, Fulkerson's matching) in `rtm_mpcsc`, and brute-force references
(`brute_min_cover`, `brute_safe_paths`) for the tests.

The library part (the networks, the minimum covers, the safe paths and the edge version) is in
`flowpaths.utils.constrainedcovers` since research/mfd-loop; it is re-exported here, so that this module keeps its
interface. What remains here are the references: the item poset with Fulkerson's matching (`min_cover_dilworth`), RTM's
reduction (`rtm_mpcsc`) and brute force (`brute_min_cover`, `brute_safe_paths`).
"""

import itertools
from collections import defaultdict, deque

import networkx as nx

from flowpaths.utils.constrainedcovers import (  # noqa: F401  (re-exported)
    TheoryError, CoverInstance, is_subpath, normalize_items, add_super_source_sink, min_cover, safe_paths,
    edge_instance, edge_min_cover, edge_constrained_width, edge_cover_safe_paths, contiguous_blocks,
    is_contiguous_edge_path, _check_path, _occurrences, _overlap_pairs, _Net, _bfs_trees, _route_through,
    _complete_flow, _reduce_flow, _decompose, _Avoid, _maximal,
)


# ================================================================================================== compatibility
def compatible(X, Y, reach) -> bool:
    """Whether the paths X and Y lie on a common path of the DAG (`reach[u]` = set of vertices reachable from u)."""
    if set(X) & set(Y):
        return is_subpath(X, Y) or is_subpath(Y, X) or _suffix_prefix(X, Y) or _suffix_prefix(Y, X)
    return Y[0] in reach[X[-1]] or X[0] in reach[Y[-1]]


def _suffix_prefix(X, Y) -> bool:
    if Y[0] not in X:
        return False
    i = X.index(Y[0])
    L = len(X) - i
    return L <= len(Y) and tuple(X[i:]) == tuple(Y[:L])


def _reachability(H):
    order = list(nx.topological_sort(H))
    reach = {}
    for v in reversed(order):
        r = {v}
        for w in H.successors(v):
            r |= reach[w]
        reach[v] = r
    return reach



# ================================================================================================== posets (reference)
def item_poset(H, items):
    """
    The strict order of result 1 on the (normalized) items: i < j iff compatible(i, j) and (start, end) of i precede
    those of j in a topological order. Returns (items, set of pairs). Quadratic; used as a reference.
    """
    items = normalize_items(H, items)
    reach = _reachability(H)
    topo = {v: i for i, v in enumerate(nx.topological_sort(H))}
    key = [(topo[X[0]], topo[X[-1]]) for X in items]
    rel = set()
    for i, j in itertools.permutations(range(len(items)), 2):
        if key[i] < key[j] and compatible(items[i], items[j], reach):
            rel.add((i, j))
    return items, rel


def min_chain_partition(n, rel):
    """Minimum chain partition of a strict partial order on range(n) given by its (transitive) relation: Fulkerson."""
    B = nx.Graph()
    left = [("L", i) for i in range(n)]
    B.add_nodes_from(left)
    B.add_nodes_from(("R", i) for i in range(n))
    B.add_edges_from((("L", i), ("R", j)) for (i, j) in rel)
    M = nx.bipartite.hopcroft_karp_matching(B, top_nodes=left)
    nxt = {a[1]: M[a][1] for a in M if a[0] == "L"}
    has_prev = set(nxt.values())
    chains = []
    for i in range(n):
        if i in has_prev:
            continue
        c = [i]
        while c[-1] in nxt:
            c.append(nxt[c[-1]])
        chains.append(c)
    return chains


def realize_chain(H, s, t, chain_items):
    """An s-t path containing the items of a chain (given in chain order): splice consecutive items."""
    W = list(nx.shortest_path(H, s, chain_items[0][0]))
    for X in chain_items:
        if X[0] in W:  # overlaps the current end (suffix of W = prefix of X)
            i = len(W) - 1 - W[::-1].index(X[0])
            L = len(W) - i
            if tuple(W[i:]) != tuple(X[:L]):
                raise TheoryError("chain items do not splice")
            W += list(X[L:])
        else:
            W += list(nx.shortest_path(H, W[-1], X[0]))[1:] + list(X[1:])
    W += list(nx.shortest_path(H, W[-1], t))[1:]
    return tuple(W)


def min_cover_dilworth(H, s, t, items):
    """Minimum cover via the item poset (result 1) and Fulkerson's matching. Returns (size, paths)."""
    items, rel = item_poset(H, items)
    chains = min_chain_partition(len(items), rel)
    return len(chains), [realize_chain(H, s, t, [items[i] for i in c]) for c in chains]



# ================================================================================================== RTM 2014 (reference)
def rtm_mpcsc(H, Vreq=(), Ereq=(), Pin=(), merge_order="longest", decode=True):
    """
    Faithful implementation of the reduction of Rizzi, Tomescu, Maekinen (BMC Bioinformatics 2014), Steps 1-10, for
    MPC-SC (paths may start and end anywhere). Inputs: H a DAG, Vreq = V', Ereq = E', Pin = subpath constraints
    (vertex tuples). `merge_order`: "longest" (the paper), "shortest" or "first" (variants, to show that the order
    matters). Single-vertex constraints are moved to V' (Step 5 would create a self-loop).

    Returns (k, paths, info): the size of the MPC computed at Step 9 and, with `decode`, the paths of H obtained at
    Step 10 (verified by the caller).
    """
    V1 = set(Vreq)
    E1 = [tuple(e) for e in Ereq]
    P = [tuple(X) for X in Pin if len(X) >= 1]
    info = {"single_vertex_constraints": 0, "merges": 0}
    for X in [X for X in P if len(X) == 1]:
        V1.add(X[0])
        info["single_vertex_constraints"] += 1
    P = [X for X in P if len(X) >= 2]
    # Step 1
    E1set = set(E1)
    for (u, v) in E1set:
        V1.discard(u)
        V1.discard(v)
    # Step 2
    for X in P:
        for (u, v) in zip(X, X[1:]):
            V1.discard(u)
            V1.discard(v)
            E1set.discard((u, v))
    # Step 3 (remove duplicates and contained constraints)
    P = normalize_items(H, P) if P else []
    P = [X for X in P if len(X) >= 2]
    # Step 4: merge suffix/prefix overlaps
    while True:
        best = None
        for i, X in enumerate(P):
            for j, Y in enumerate(P):
                if i == j or Y[0] not in X:
                    continue
                q = X.index(Y[0])
                L = len(X) - q
                if L < len(Y) and X[q:] == Y[:L]:
                    if best is None or (merge_order == "longest" and L > best[0]) or \
                            (merge_order == "shortest" and L < best[0]):
                        best = (L, i, j)
                    if merge_order == "first":
                        break
            if merge_order == "first" and best is not None:
                break
        if best is None:
            break
        L, i, j = best
        X, Y = P[i], P[j]
        new = X + Y[L:]
        P = [Z for k2, Z in enumerate(P) if k2 not in (i, j)] + [new]
        info["merges"] += 1
        if merge_order != "longest":
            # the variants re-normalize (a merged constraint may now contain another one)
            P = [Z for Z in normalize_items(H, P) if len(Z) >= 2]
    # Step 5 and 6: constraints -> edge constraints -> subdivision nodes; E' edges -> subdivision nodes
    G = nx.MultiDiGraph()
    G.add_nodes_from(H.nodes())
    G.add_edges_from(H.edges())
    meaning = {}
    for idx, X in enumerate(P):
        z = ("__P__", idx)
        G.add_edge(X[0], z)
        G.add_edge(z, X[-1])
        V1.add(z)
        meaning[z] = ("path", X)
    for idx, (u, v) in enumerate(sorted(E1set, key=repr)):
        z = ("__E__", idx)
        # subdivide the original edge: the original arc is replaced by u -> z -> v
        G.remove_edge(u, v)
        G.add_edge(u, z)
        G.add_edge(z, v)
        V1.add(z)
        meaning[z] = ("edge", (u, v))
    # Step 7 and 8: transitive closure restricted to V'
    Gs = nx.DiGraph(G)
    order = list(nx.topological_sort(Gs))
    reach = {}
    for v in reversed(order):
        r = {v}
        for w in Gs.successors(v):
            r |= reach[w]
        reach[v] = r
    Vl = sorted(V1, key=repr)
    rel = {(a, b) for a in Vl for b in Vl if a != b and b in reach[a]}
    idx = {v: i for i, v in enumerate(Vl)}
    chains = min_chain_partition(len(Vl), {(idx[a], idx[b]) for (a, b) in rel})
    k = len(chains)
    info["closure_nodes"] = len(Vl)
    info["closure_edges"] = len(rel)
    info["merged_constraints"] = len(P)
    if not decode:
        return k, None, info
    # Step 10: expand every chain into a path of H
    paths = []
    for c in chains:
        seq = [Vl[i] for i in c]
        W = []
        for a, b in zip([None] + seq[:-1], seq):
            if a is None:
                segment = [b]
            else:
                segment = list(nx.shortest_path(Gs, a, b))[1:]
            W += segment
        Wh = []
        for x in W:
            if x in meaning:
                kind, val = meaning[x]
                if kind == "path":
                    if Wh and Wh[-1] == val[0]:
                        Wh += list(val[1:])
                    else:
                        Wh += list(val)
                else:  # u -> z -> v
                    u, v = val
                    if not Wh or Wh[-1] != u:
                        Wh.append(u)
                    Wh.append(v)
            else:
                if not Wh or Wh[-1] != x:
                    Wh.append(x)
        # a shortcut node z is preceded by X[0] and followed by X[-1]; remove the duplicate X[-1]
        Wd = []
        for x in Wh:
            if not Wd or Wd[-1] != x:
                Wd.append(x)
        paths.append(tuple(Wd))
    return k, paths, info


# ================================================================================================== brute force
def all_st_paths(H, s, t, limit=200000):
    out = []
    for P in nx.all_simple_paths(H, s, t):
        out.append(tuple(P))
        if len(out) > limit:
            raise ValueError("too many paths")
    if s == t:
        out = [(s,)]
    return out


def brute_min_cover(H, s, t, items):
    """Exact minimum cover by enumerating the s-t paths and a BFS over the covered-item bitmasks."""
    items = [tuple(X) for X in items]
    paths = all_st_paths(H, s, t)
    full = (1 << len(items)) - 1
    masks = sorted({sum(1 << i for i, X in enumerate(items) if is_subpath(X, W)) for W in paths}, reverse=True)
    if full == 0:
        return 0
    dist = {0: 0}
    dq = deque([0])
    while dq:
        m = dq.popleft()
        for pm in masks:
            m2 = m | pm
            if m2 not in dist:
                dist[m2] = dist[m] + 1
                if m2 == full:
                    return dist[m2]
                dq.append(m2)
    return None


def brute_safe_paths(H, s, t, items, ell):
    """Maximal safe paths by enumerating all covers with at most ell distinct s-t paths (None if there is none)."""
    items = [tuple(X) for X in items]
    paths = all_st_paths(H, s, t)
    cover_sets = []
    imask = [sum(1 << i for i, X in enumerate(items) if is_subpath(X, W)) for W in paths]
    full = (1 << len(items)) - 1
    for r in range(0, ell + 1):  # r = 0: the empty cover (no items)
        for comb in itertools.combinations(range(len(paths)), r):
            m = 0
            for c in comb:
                m |= imask[c]
            if m == full:
                cover_sets.append([paths[c] for c in comb])
    if not cover_sets:
        return None
    cands = set()
    for W in paths:
        for i in range(len(W)):
            for j in range(i + 1, len(W) + 1):
                cands.add(W[i:j])
    safe = [P for P in cands if all(any(is_subpath(P, W) for W in cov) for cov in cover_sets)]
    return _maximal(safe)

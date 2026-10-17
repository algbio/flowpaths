"""Exact mandatory-free-path antichain lower bound for positive integer MFD.

For a one-crossing anchor cut C of size t and k=t+j positive paths, at most
2j paths belong to nonsingleton groups at C. Every remaining path corresponds
to a distinct anchor edge a and has weight f(a). If f(e) is not a bounded
subset sum of the compatible anchor-edge values, edge e requires a free path.
An antichain of more than 2j such edges certifies infeasibility.
For k below the total source flow, any at-most-k positive integer decomposition
can be split into exactly k counted paths (duplicate routes allowed). Thus an
exact-k exclusion also proves OPT>k, independently of any historical bound.

This is a necessary condition, not a primal solver. It supports conserved
nonnegative integer exact-flow DAGs without ignored edges or subpath constraints.
Optional resource limits only omit deductions and cannot create an exclusion.
No production default uses this research bound.
"""
import time

import networkx as nx

from flowpaths.stdag import stDAG
from .splitweights import one_crossing_cuts


def mandatory_free_cover_bound(G, k, flow_attr="flow", *, deadline=None,
                               max_bitset_sum=2_000_000):
    """Return ``infeasible`` certifying OPT>k, or ``unknown`` without a decision.

    The certificate contains a positive one-crossing anchor, a pairwise
    incomparable set of mandatory-free edges, and the count-bound cut used for
    each edge (or None for the trivial bound k). No MIP solver is required.
    ``deadline`` is an absolute perf_counter deadline; callers requiring a hard
    process deadline should retain their outer watchdog.
    """
    start = time.perf_counter()
    if not isinstance(k, int) or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if G.is_multigraph() or not nx.is_directed_acyclic_graph(G):
        raise ValueError("a simple directed acyclic graph is required")
    flows = {}
    for u, v, data in G.edges(data=True):
        f = data[flow_attr]
        if f < 0 or int(f) != f:
            raise ValueError("nonnegative integral exact flows are required")
        flows[u, v] = int(f)
    for v in G:
        if G.in_degree(v) and G.out_degree(v):
            if sum(flows[e] for e in G.in_edges(v)) != sum(flows[e] for e in G.out_edges(v)):
                raise ValueError("flows must be conserved at internal vertices")
    total = sum(f for (u, _), f in flows.items() if G.in_degree(u) == 0)
    stats = {"cuts_tested": 0, "subset_tests": 0, "skipped_large_edges": 0,
             "source_flow": total}

    def finish(status="unknown", certificate=None):
        return dict(stats, status=status, certificate=certificate,
                    elapsed=time.perf_counter() - start)

    def expired():
        return deadline is not None and time.perf_counter() >= deadline

    # Integer unit-flow decomposition supplies an at-most-k solution in this case.
    if k >= total or expired():
        return finish()
    H = stDAG(G)
    cuts = one_crossing_cuts(H, flows, with_edges=True)
    if not cuts:
        return finish()
    width = max(sum(V.values()) for _, V, _ in cuts)
    stats["width"] = width
    if width > k:
        _, _, cut = cuts[0]
        return finish("infeasible", {"kind": "cut_width", "anchor": [e for e in cut if flows.get(e, 0) > 0]})
    live = nx.DiGraph(H)
    live.remove_edges_from(e for e, f in flows.items() if not f)
    reach = {u: nx.descendants(live, u) | {u} for u in live}

    def compatible(e, a):
        return e == a or a[0] in reach[e[1]] or e[0] in reach[a[1]]

    count_upper = {e: k for e, f in flows.items() if f > 0}
    count_cuts = {e: None for e in count_upper}
    for _, V, C in cuts:
        upper = k - sum(V.values()) + 1
        for e in C:
            if e in count_upper and upper < count_upper[e]:
                count_upper[e] = upper
                count_cuts[e] = [a for a in C if flows.get(a, 0) > 0]
    for name, V, C in cuts:
        if sum(V.values()) < width:
            continue
        if expired():
            return finish()
        anchor = [e for e in C if flows.get(e, 0) > 0]
        forced = []
        for e, f in flows.items():
            if not f:
                continue
            if expired():
                return finish()
            if max_bitset_sum is not None and f > max_bitset_sum:
                stats["skipped_large_edges"] += 1
                continue
            values = [flows[a] for a in anchor if flows[a] <= f and compatible(e, a)]
            # Each anchor edge is available once; repeated weights remain distinct
            # copies. Descending cardinality updates prevent reuse of an edge.
            sums = [1] + [0] * min(count_upper[e], len(values))
            mask = (1 << (f + 1)) - 1
            for value in values:
                for q in range(len(sums) - 1, 0, -1):
                    sums[q] |= (sums[q - 1] << value) & mask
            stats["subset_tests"] += 1
            if not any((bits >> f) & 1 for bits in sums):
                forced.append(e)
        B = nx.Graph()
        left = [("L", e) for e in forced]
        B.add_nodes_from(left, bipartite=0)
        B.add_nodes_from([("R", e) for e in forced], bipartite=1)
        B.add_edges_from((("L", e), ("R", a)) for e in forced for a in forced
                         if a[0] in reach[e[1]])
        matching = nx.algorithms.bipartite.maximum_matching(B, top_nodes=left)
        width_free = len(forced) - len(matching) // 2
        stats["cuts_tested"] += 1
        stats["max_required_free"] = max(stats.get("max_required_free", 0), width_free)
        if width_free > 2 * (k - width):
            cover = nx.algorithms.bipartite.to_vertex_cover(B, matching, top_nodes=left)
            antichain = [e for e in forced if ("L", e) not in cover and ("R", e) not in cover]
            assert len(antichain) == width_free
            assert all(not compatible(e, a) for i, e in enumerate(antichain) for a in antichain[i + 1:])
            return finish("infeasible", {"kind": "mandatory_free", "cut": name,
                          "anchor": anchor, "antichain": antichain,
                          "qcuts": [count_cuts[e] for e in antichain],
                          "required_free": width_free, "free_capacity": 2 * (k - width)})
    return finish()


def _anchor_free_cover(stG, flows, anchor_cut, *, deadline=None,
                       max_bitset_sum=2_000_000, with_antichain=False):
    """Mandatory free edges for an already validated canonical anchor.

    Used only by the optional compact-model strengthening. The caller verifies
    integer flow scope and the positive one-crossing anchor. No cardinality caps
    are needed: unrestricted compatible-anchor subset sums suffice. If resource
    limits omit edges, the returned partial cover remains a valid lower bound.
    """
    live = nx.DiGraph(stG)
    live.remove_edges_from(e for e, f in flows.items() if f == 0)
    reach = {u: nx.descendants(live, u) | {u} for u in live}
    forced = []
    for e, f in flows.items():
        if deadline is not None and time.perf_counter() >= deadline:
            break
        if not f or (max_bitset_sum is not None and f > max_bitset_sum):
            continue
        bits = 1
        mask = (1 << (f + 1)) - 1
        for a in anchor_cut:
            if flows[a] <= f and (e == a or a[0] in reach[e[1]] or e[0] in reach[a[1]]):
                bits |= (bits << flows[a]) & mask
        if not (bits >> f) & 1:
            forced.append(e)
    B = nx.Graph()
    left = [("L", e) for e in forced]
    B.add_nodes_from(left, bipartite=0)
    B.add_nodes_from([("R", e) for e in forced], bipartite=1)
    B.add_edges_from((("L", e), ("R", a)) for e in forced for a in forced
                     if a[0] in reach[e[1]])
    matching = nx.algorithms.bipartite.maximum_matching(B, top_nodes=left)
    width = len(forced) - len(matching) // 2
    antichain = []
    if with_antichain:
        cover = nx.algorithms.bipartite.to_vertex_cover(B, matching, top_nodes=left)
        antichain = [e for e in forced if ("L", e) not in cover and ("R", e) not in cover]
        assert len(antichain) == width
    return forced, width, antichain

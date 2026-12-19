"""
**Anchored split** of MinFlowDecomp (`use_mandatory_free_lowerbound`, `optimize_with_anchored_split`): the
mandatory-free antichain lower bound and the cut-anchored exact decision. Integer weights, conserved non-negative integer
flows on a simple DAG, no ignored edges, no subpath constraints. (Codex/Astra, independently re-proved and checked in
notes/58 of the research workspace.)

**The bound.** Let $C$ be a positive one-crossing cut of $t$ edges (see `flowpaths/utils/splitweights.py`, §1: every
path of positive weight crosses exactly one of its edges) and consider a decomposition into $k = t + j$ positive paths.
Grouping the paths by the edge of $C$ they cross, every group is non-empty and sums to the flow value of its edge; at
most $2j$ paths lie in groups of two or more paths (a group of $s \\ge 2$ paths contributes $s - 1$ to $j$). Every other
path is alone in its group, so its weight is the flow value $f(a)$ of its edge $a \\in C$ (a *singleton* path), and
distinct singleton paths have distinct anchor edges. An edge $e$ whose flow value is not a sum of the values of a set of
anchor edges *compatible* with $e$ (on a common path with $e$, each used at most once) is therefore on some non-singleton
(*free*) path. If $W$ such *mandatory-free* edges are pairwise incomparable (no path contains two of them), they are on
$W$ distinct free paths, so $W \\le 2j$, that is $k \\ge t + \\lceil W/2 \\rceil$ (`mfd_lower_bound`). It holds for every
decomposition into positive paths, so it is a lower bound on the minimum.

**The decision.** When $W = 2j$, all $2j$ free paths are forced, each through one of the $W$ edges: the split model of
`splitweights.SplitMFDWModel` with the anchor cut (singleton flows cross only anchor edges of their own value, the other
anchor edges carry 2 to $j + 1$ free paths), the mandatory-free edges covered by free layers (the first $W$ active),
labels of the antichain edges on the first $W$ layers, and static guarded pairing rows (`flowpaths/utils/splitpair.py`)
is exact for $k$ (`mfd_decide_k`): a solution is a decomposition into $k$ paths, an infeasibility proof excludes $k$.
It runs at $k = t + j$, $3 \\le j \\le 5$, only when the best known decomposition has $k + 1$ paths (saturation).
"""
import time

import networkx as nx

from .splitweights import one_crossing_cuts

# Constants of the stages (dev/all's options of the same names)
MANDATORY_FREE_TIME_LIMIT = 1.0        # seconds (and at most 2% of the remaining time) for the bound's cut scan
ANCHORED_SPLIT_MIN_EXTRA = 3           # the anchored decision only at k = t + j with min_extra <= j <= max_extra
ANCHORED_SPLIT_MAX_EXTRA = 5
ANCHORED_SPLIT_STATIC_PAIR_TIME_LIMIT = 1.0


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


def _mfd_anchor(mfd):
    """Computed once per model (cached on `mfd`): over the widest one-crossing cuts of the positive edges, the cut whose
    mandatory-free edges have the widest antichain W (first cut on ties), as a dict (anchor edges, value multiset V,
    t, W), or None (out of scope, already certified, or no cut within the time budget). Scope: integer weights,
    conserved integer flows on a simple DAG, no ignored edges, no subpath constraints. Statistics: mandatory_free_*."""
    if getattr(mfd, "_mandatory_free_prepared", False):
        return mfd._mandatory_free_data
    mfd._mandatory_free_prepared = True
    mfd._mandatory_free_data = None
    stats = mfd._bounds_statistics
    G = mfd.G
    if (mfd.weight_type is not int or len(mfd.subpath_constraints) > 0 or len(mfd.edges_to_ignore) > 0
            or G.is_multigraph() or not nx.is_directed_acyclic_graph(G)):
        stats["mandatory_free_scope"] = "out of scope"
        return None
    flows = {}
    for u, v, data in G.edges(data=True):
        f = data.get(mfd.flow_attr)
        if f is None or f < 0 or int(f) != f:
            stats["mandatory_free_scope"] = "non-integer flow"
            return None
        flows[u, v] = int(f)
    if any(G.in_degree(v) and G.out_degree(v)
           and sum(flows[e] for e in G.in_edges(v)) != sum(flows[e] for e in G.out_edges(v)) for v in G):
        stats["mandatory_free_scope"] = "flow not conserved"
        return None
    start = time.perf_counter()
    remaining = mfd.time_limit - mfd.solve_time_elapsed
    budget = min(MANDATORY_FREE_TIME_LIMIT, 0.02 * remaining)
    if not budget > 0:
        stats["mandatory_free_scope"] = "no time"
        return None
    deadline = start + budget
    stG = mfd._st_graph()
    cuts = one_crossing_cuts(stG, flows, with_edges=True)
    width = max((sum(V.values()) for _, V, _ in cuts), default=0)
    best = None
    for name, V, cut in cuts:
        if time.perf_counter() >= deadline:
            break
        if sum(V.values()) != width:
            continue
        anchor = [e for e in cut if flows.get(e, 0) > 0]
        forced, required, _ = _anchor_free_cover(stG, flows, anchor, deadline=deadline)
        if best is None or required > best["W"]:
            best = dict(name=name, V=V, anchor=anchor, t=width, W=required, mandatory=len(forced), stG=stG)
    stats["mandatory_free_time"] = time.perf_counter() - start
    stats["mandatory_free_scope"] = "prepared" if best else "no cut within the time budget"
    if best:
        stats.update(mandatory_free_anchor=best["name"], mandatory_free_cut_width=width,
                     mandatory_free_antichain=best["W"], mandatory_free_edges=best["mandatory"])
    mfd._mandatory_free_data = best
    return best


def mfd_lower_bound(mfd, lowerbound: int) -> int:
    """`use_mandatory_free_lowerbound` (in `MinFlowDecomp.get_lowerbound_k`, when its gate holds): max(lowerbound,
    t + ceil(W/2)), with t the
    width of a one-crossing cut and W the width of the edges that need a path of a non-singleton cut group (module
    documentation). Skipped when the greedy / incumbent already meets `lowerbound`. Statistic:
    `mandatory_free_lowerbound`."""
    upper = mfd._incumbent_upper_bound()
    if upper is not None and upper <= lowerbound:
        mfd._bounds_statistics["mandatory_free_lowerbound_skipped"] = "already certified"
        return lowerbound
    data = _mfd_anchor(mfd)
    if not data:
        return lowerbound
    bound = data["t"] + (data["W"] + 1) // 2
    mfd._bounds_statistics["mandatory_free_lowerbound"] = bound
    return max(lowerbound, bound)


def mfd_decide_k(mfd, k: int):
    """`optimize_with_anchored_split` (in the loop over k of `MinFlowDecomp`, when its gate holds, before the split
    weights): at k = t + j with `ANCHORED_SPLIT_MIN_EXTRA` <= j <= `ANCHORED_SPLIT_MAX_EXTRA`, when the W mandatory-free edges of the
    anchor fill all 2j free layers (W = 2j) and the best decomposition known has k + 1 paths, decides k exactly by the
    cut-anchored `SplitMFDWModel` (covers, antichain labels, static guarded pairs within
    min(`ANCHORED_SPLIT_STATIC_PAIR_TIME_LIMIT`, 1 s, 5% of the stage)), within the remaining time. A solution is a decomposition into k paths (optimal by the loop invariant); a proof of
    infeasibility excludes k. Returns ("infeasible", None), ("solved", model), (None, None) when not applicable, or
    ("unknown", None) after a time-out. Statistics: `anchored_split_decisions` ([k, j, status, seconds])."""
    if mfd._incumbent_upper_bound() != k + 1:
        return None, None
    data = _mfd_anchor(mfd)
    if not data:
        return None, None
    j = k - data["t"]
    if not (ANCHORED_SPLIT_MIN_EXTRA <= j <= ANCHORED_SPLIT_MAX_EXTRA and data["W"] == 2 * j):
        return None, None
    from .splitweights import SplitMFDWModel
    start = time.perf_counter()
    budget = mfd.time_limit - mfd.solve_time_elapsed
    if not budget > 0.01:
        return None, None
    deadline = start + budget
    so = dict(mfd.solver_options)
    so["time_limit"] = budget
    pair = ANCHORED_SPLIT_STATIC_PAIR_TIME_LIMIT
    pair = min(pair, 1.0, 0.05 * budget) if pair else 0.0
    status = "kTimeLimit"
    model = None
    try:
        model = SplitMFDWModel(mfd.G, mfd.flow_attr, data["V"], k, stG=data["stG"], anchor_cut=data["anchor"],
                               solver_options=so, decision_only=True, singleton_subset_covers=True,
                               label_mandatory_free=True, static_pair_time_limit=pair)
        left = deadline - time.perf_counter()
        if left > 0.01:
            # (the time limit covers the static pairs, the construction and the solve)
            model.solver_options["time_limit"] = left
            model.solve()
            status = model.solve_statistics.get("split_model_status", status)
    except ValueError as error:  # (defensive: the scope was checked by _mfd_anchor)
        status = f"error: {error}"
    decisions = mfd._bounds_statistics.setdefault("anchored_split_decisions", [])
    decisions.append([k, j, str(status), round(time.perf_counter() - start, 4)])
    if model is not None and model.is_solved() and model.is_valid_solution():
        return "solved", model
    if status == "kInfeasible":
        return "infeasible", None
    return "unknown", None

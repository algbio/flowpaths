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


# ================================================================================================ MinFlowDecomp stages
# Defaults of the optimization options read below (all off outside the auto mode; auto rule "anchored_split").
use_mandatory_free_lowerbound = False
optimize_with_anchored_split = False
mandatory_free_time_limit = 1.0          # seconds (and at most 2% of the remaining time) for the bound's cut scan
anchored_split_min_extra = 3             # the anchored decision only at k = t + j with min_extra <= j <= max_extra
anchored_split_max_extra = 5
anchored_split_time_limit = None         # None: the remaining time of the search
anchored_split_static_pair_time_limit = 1.0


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
    cap = mfd.optimization_options.get("mandatory_free_time_limit", mandatory_free_time_limit)
    budget = min(cap, 0.02 * remaining)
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
    """`use_mandatory_free_lowerbound` (in `MinFlowDecomp.get_lowerbound_k`): max(lowerbound, t + ceil(W/2)), with t the
    width of a one-crossing cut and W the width of the edges that need a path of a non-singleton cut group (module
    documentation). Skipped when the greedy / incumbent already meets `lowerbound`. Statistic:
    `mandatory_free_lowerbound`."""
    if not mfd.optimization_options.get("use_mandatory_free_lowerbound", use_mandatory_free_lowerbound):
        return lowerbound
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
    """`optimize_with_anchored_split` (in the loop over k of `MinFlowDecomp`, before the split weights): at
    k = t + j with `anchored_split_min_extra` <= j <= `anchored_split_max_extra`, when the W mandatory-free edges of the
    anchor fill all 2j free layers (W = 2j) and the best decomposition known has k + 1 paths, decides k exactly by the
    cut-anchored `SplitMFDWModel` (covers, antichain labels, static guarded pairs within
    min(`anchored_split_static_pair_time_limit`, 1 s, 5% of the stage)), within the remaining time (or
    `anchored_split_time_limit`). A solution is a decomposition into k paths (optimal by the loop invariant); a proof of
    infeasibility excludes k. Returns ("infeasible", None), ("solved", model), (None, None) when not applicable, or
    ("unknown", None) after a time-out. Statistics: `anchored_split_decisions` ([k, j, status, seconds])."""
    if not mfd.optimization_options.get("optimize_with_anchored_split", optimize_with_anchored_split):
        return None, None
    if mfd._incumbent_upper_bound() != k + 1:
        return None, None
    data = _mfd_anchor(mfd)
    if not data:
        return None, None
    j = k - data["t"]
    lo = mfd.optimization_options.get("anchored_split_min_extra", anchored_split_min_extra)
    hi = mfd.optimization_options.get("anchored_split_max_extra", anchored_split_max_extra)
    if not (lo <= j <= hi and data["W"] == 2 * j):
        return None, None
    from . import solverwrapper as sw
    from .splitweights import SplitMFDWModel
    start = time.perf_counter()
    budget = mfd.time_limit - mfd.solve_time_elapsed
    cap = mfd.optimization_options.get("anchored_split_time_limit", anchored_split_time_limit)
    if cap is not None:
        budget = min(budget, cap)
    if not budget > 0.01:
        return None, None
    deadline = start + budget
    so = dict(mfd.solver_options)
    so["time_limit"] = budget
    so["build_time_limit"] = min(so.get("build_time_limit", float("inf")), budget)
    pair = mfd.optimization_options.get("anchored_split_static_pair_time_limit", anchored_split_static_pair_time_limit)
    pair = min(pair, 1.0, 0.05 * budget) if pair else 0.0
    status = "kTimeLimit"
    model = None
    try:
        model = SplitMFDWModel(mfd.G, mfd.flow_attr, data["V"], k, stG=data["stG"], anchor_cut=data["anchor"],
                               solver_options=so, decision_only=True, singleton_subset_covers=True,
                               label_mandatory_free=True, static_pair_time_limit=pair)
        left = deadline - time.perf_counter()
        if left > 0.01:
            model.solver_options["time_limit"] = left
            model.solver_options["build_time_limit"] = min(so["build_time_limit"], left)
            model.solve()
            status = model.solve_statistics.get("split_model_status", status)
    except sw.ModelBuildTimeLimitError:
        status = "kTimeLimit"
    decisions = mfd._bounds_statistics.setdefault("anchored_split_decisions", [])
    decisions.append([k, j, str(status), round(time.perf_counter() - start, 4)])
    if model is not None and model.is_solved() and model.is_valid_solution():
        return "solved", model
    if status == "kInfeasible":
        return "infeasible", None
    return "unknown", None

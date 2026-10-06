"""
Filling the gaps of subpath constraints that have a unique bridge (option `optimize_with_constraint_gap_filling`).

A subpath constraint is a list of edges R = (e_1, ..., e_r) that some path must contain (with full coverage: all of
them). Two consecutive edges e_j = (a, x) and e_{j+1} = (y, b) with x != y leave a *gap*: the path goes from x to y
through edges that R does not name. If the DAG has exactly one x-y path, every s-t path containing e_j and e_{j+1}
uses it, so adding its edges to R changes no feasible solution: the filling is exact.

Why it matters: gapped constraints arise naturally, e.g. `NodeExpandedDiGraph.get_expanded_subpath_constraints` maps a
node path (a contig in a contig variation graph) to the node edges (a.0, a.1), (b.0, b.1), ... only, leaving a gap at
every connecting edge (a.1, b.0). On long graphs every such gap costs:
- the safe zero-edge fixing scans all edges once per gap and per safe list (O(gaps * m));
- the walk completion of the objective-bound heuristics runs one widest-path search over the graph per gap;
- the polynomial minimum path cover with subpath constraints (one minimum flow, `constrainedcovers.py`) requires
  contiguous constraints, so the ILPs over k are used instead.
After the filling, the constraints are contiguous whenever every gap had a unique bridge.

The bridge is searched only among the nodes between x and y in a topological order (`_unique_bridge`), so on long,
narrow graphs a gap costs time proportional to the local part of the graph, not to the whole graph.
"""

import time

import networkx as nx


def has_gaps(constraints: list) -> bool:
    """Whether some constraint (a list of edges) has two consecutive edges that do not share their middle node."""
    return any(any(a[1] != b[0] for a, b in zip(R, R[1:])) for R in constraints or [])


def count_gaps(constraints: list) -> int:
    return sum(sum(1 for a, b in zip(R, R[1:]) if a[1] != b[0]) for R in constraints or [])


def topological_positions(G) -> dict:
    return {v: i for i, v in enumerate(nx.topological_sort(G))}


def _unique_bridge(G, x, y, pos: dict, max_nodes: int):
    """The edges of the unique x-y path of the DAG `G`, or None if there is no such path, more than one, or the search
    would visit more than `max_nodes` nodes. Only the nodes v with pos[x] <= pos[v] <= pos[y] can be on an x-y path."""
    if x not in pos or y not in pos or pos[x] >= pos[y]:
        return None
    py = pos[y]
    seen = {x}
    stack = [x]
    while stack:
        u = stack.pop()
        for v in G.successors(u):
            if v not in seen and pos[v] <= py:
                seen.add(v)
                if len(seen) > max_nodes:
                    return None
                stack.append(v)
    if y not in seen:
        return None
    # number of x-v paths, capped at 2, in topological order (only the nodes reachable from x are in seen)
    count = {x: 1}
    for u in sorted(seen, key=pos.__getitem__):
        c = count.get(u, 0)
        if c == 0:
            continue
        for v in G.successors(u):
            if v in seen:
                count[v] = min(2, count.get(v, 0) + c)
    if count.get(y, 0) != 1:
        return None
    # the unique path: from y back to x, through the only predecessor with a path from x
    path = [y]
    v = y
    while v != x:
        preds = [u for u in G.predecessors(v) if count.get(u, 0) >= 1]
        if len(preds) != 1:  # pragma: no cover - cannot happen when count[y] == 1
            return None
        v = preds[0]
        path.append(v)
    path.reverse()
    return list(zip(path[:-1], path[1:]))


def fill_unique_gaps(G, constraints: list, max_nodes_per_gap: int = 10000, pos: dict = None):
    """
    Returns `(filled, stats)`: the constraints with every gap that has a unique bridge in the DAG `G` filled with the
    bridge's edges (the other gaps are kept), and statistics (`gaps`, `gaps_filled`, `constraints_contiguous`, `time`).
    The input list is not changed. A constraint whose consecutive edges are not in path order (y before x) is kept as is.
    """
    start = time.perf_counter()
    stats = {"gaps": 0, "gaps_filled": 0}
    if not has_gaps(constraints):
        stats.update(constraints_contiguous=len(constraints or []), time=time.perf_counter() - start)
        return [list(R) for R in constraints or []], stats
    if pos is None:
        pos = topological_positions(G)
    cache = {}
    filled = []
    contiguous = 0
    for R in constraints:
        out = []
        whole = True
        for j, e in enumerate(R):
            if j > 0 and R[j - 1][1] != e[0]:
                stats["gaps"] += 1
                key = (R[j - 1][1], e[0])
                if key not in cache:
                    cache[key] = _unique_bridge(G, key[0], key[1], pos, max_nodes_per_gap)
                bridge = cache[key]
                if bridge is not None:
                    out.extend(bridge)
                    stats["gaps_filled"] += 1
                else:
                    whole = False
            out.append(tuple(e))
        contiguous += whole
        filled.append(out)
    stats.update(constraints_contiguous=contiguous, time=time.perf_counter() - start)
    return filled, stats

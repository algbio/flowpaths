"""Exact one-path loss reduction for mandatory full contiguous constraints.

The public dispatch establishes the witness and coverage semantics. A retained
edge lies on an original source-to-sink route containing every forced edge.
All routes in the retained support have this property by tightness of the
longest-reward potentials. Removed edges retain their original zero-load cost.
"""
import math

import networkx as nx

from flowpaths.utils import smallkloss


def restricted_routes(graph, patterns, deadline=None):
    smallkloss._expired(deadline)
    if graph.is_multigraph() or not nx.is_directed_acyclic_graph(graph):
        raise ValueError("a simple DAG is required")
    if not patterns or any(not p or any(a[1] != b[0] for a, b in zip(p, p[1:])) for p in patterns):
        raise ValueError("nonempty contiguous constraints required")
    forced = {edge for pattern in patterns for edge in pattern}
    if not forced <= set(graph.edges):
        raise ValueError("constraint edges must belong to the input graph")
    topo = list(nx.topological_sort(graph))
    prefix = {}
    for v in topo:
        smallkloss._expired(deadline)
        prefix[v] = max((prefix[u] + ((u, v) in forced) for u in graph.predecessors(v)), default=0)
    target = len(forced)
    best = max(prefix[v] for v in topo if not graph.out_degree(v))
    stats = dict(forced_edges=target, maximum_forced_edges_on_route=best)
    smallkloss._expired(deadline)
    if best < target:
        return None, stats
    suffix = {}
    for u in reversed(topo):
        smallkloss._expired(deadline)
        suffix[u] = max((suffix[v] + ((u, v) in forced) for v in graph[u]), default=0)
    kept = [(u, v) for u, v in graph.edges if prefix[u] + ((u, v) in forced) + suffix[v] == target]
    reduced = graph.edge_subgraph(kept).copy()
    # Every retained edge has a complete original-terminal witness. In
    # particular pruning must not manufacture a source or sink for the loss DP.
    assert all(graph.in_degree(v) == 0 for v in reduced if not reduced.in_degree(v))
    assert all(graph.out_degree(v) == 0 for v in reduced if not reduced.out_degree(v))
    smallkloss._expired(deadline)
    stats.update(retained_edges=len(kept), removed_edges=graph.number_of_edges() - len(kept))
    return reduced, stats


def solve(graph, patterns, flow_attr, *, squared=False, minimum_weight=0,
          integer_weights=True, ignored=(), scaling=None, deadline=None):
    ignored = set(ignored)
    scaling = scaling or {}
    minimum_weight = smallkloss._weight_floor(minimum_weight, integer_weights)
    if not ignored <= set(graph.edges):
        raise ValueError("ignored edges must belong to the input graph")
    # Preserve the original loss utility's numeric validation even when the
    # structural reduction proves infeasibility or deletes an invalid edge.
    for e in graph.edges:
        smallkloss._expired(deadline)
        f = graph.edges[e][flow_attr]
        c = 0 if e in ignored else scaling.get(e, 1)
        if not math.isfinite(f) or not math.isfinite(c) or c < 0:
            raise ValueError("finite observations and nonnegative finite coefficients required")
    reduced, stats = restricted_routes(graph, patterns, deadline)
    if reduced is None:
        return None, stats
    power = 2 if squared else 1
    omitted_loss = sum(smallkloss._rational(scaling.get(e, 1)) *
                       abs(smallkloss._rational(graph.edges[e][flow_attr])) ** power
                       for e in graph.edges if e not in reduced.edges and e not in ignored)
    kwargs = dict(integer_weights=integer_weights, ignored=ignored.intersection(reduced.edges),
                  scaling=scaling, deadline=deadline, minimum_weight=minimum_weight)
    result = (smallkloss.solve_one_squared(reduced, flow_attr, **kwargs) if squared else
              smallkloss.solve_l1(reduced, 1, flow_attr, **kwargs))
    result.objective += omitted_loss
    stats["removed_zero_load_loss"] = float(omitted_loss)
    result.statistics.update(constraint_reduction=stats)
    smallkloss._expired(deadline)
    return result, stats

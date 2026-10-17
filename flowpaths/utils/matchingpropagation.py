"""Matching support for incompatible mandatory items (opt-in, DAGs).

Every clique needs distinct witnessing layers. Removing a pair unsupported by
any covering matching preserves every feasible solution. This removes witness
candidates, never individual edges of a rejected item. Callers may fix a whole
item only when exactly one candidate remains. See notes/codex_matching_dual_results.md.
"""
import networkx as nx


def matching_support(domains):
    """All supported values, or None if no injection covers the items.

    One maximum matching, alternating SCCs and paths to unmatched values give
    generalized arc consistency for this AllDifferent constraint.
    """
    left = [(0, i) for i in range(len(domains))]
    graph = nx.Graph()
    graph.add_nodes_from(left)
    for i, domain in enumerate(domains):
        graph.add_edges_from((left[i], (1, j)) for j in domain)
    matching = nx.algorithms.bipartite.maximum_matching(graph, top_nodes=left)
    if any(v not in matching for v in left):
        return None
    alternating = nx.DiGraph()
    alternating.add_nodes_from(graph)
    for u in left:
        for v in graph[u]:
            alternating.add_edge(v, u) if matching[u] == v else alternating.add_edge(u, v)
    component = {}
    for c, nodes in enumerate(nx.strongly_connected_components(alternating)):
        component.update((v, c) for v in nodes)
    free = [v for v in graph if v[0] == 1 and v not in matching]
    can_reach_free = set(free)
    reverse = alternating.reverse(copy=False)
    stack = list(free)
    while stack:
        v = stack.pop()
        for u in reverse[v]:
            if u not in can_reach_free:
                can_reach_free.add(u)
                stack.append(u)
    return [{j for j in domain if matching[left[i]] == (1, j)
             or component[left[i]] == component[1, j] or (1, j) in can_reach_free}
            for i, domain in enumerate(domains)]


def clique_filter(reach, items, domains, max_cliques=20, max_items=200):
    """Bounded greedy incompatibility cliques; no exponential clique listing.

    Return supported domains and diagnostics. Input domains already include all
    sound anchor/weight exclusions. An omitted item/clique only weakens filtering.
    """
    supported = [set(d) for d in domains]
    selected = sorted(range(len(items)), key=lambda i: (len(domains[i]), -items[i].bit_count(), i))[:max_items]
    cones = {i: reach.comparable(items[i]) for i in selected}
    adjacent = {i: {j for j in selected if i != j and items[j] & ~cones[i]} for i in selected}
    seeds = sorted(selected, key=lambda i: (-len(adjacent[i]), len(domains[i]), i))
    seen, count, deleted = set(), 0, 0
    for seed in seeds:
        if count >= max_cliques:
            break
        clique, remaining = [seed], set(adjacent[seed])
        while remaining:
            j = min(remaining, key=lambda i: (-len(adjacent[i] & remaining), len(supported[i]), i))
            clique.append(j)
            remaining &= adjacent[j]
        key = tuple(sorted(clique))
        if len(clique) < 2 or key in seen:
            continue
        seen.add(key)
        count += 1
        filtered = matching_support([supported[i] for i in clique])
        if filtered is None:
            return None, {'cliques': count, 'deleted': deleted, 'infeasible': 1}
        for i, domain in zip(clique, filtered):
            deleted += len(supported[i] - domain)
            supported[i] = domain
    return supported, {'cliques': count, 'deleted': deleted, 'infeasible': 0}

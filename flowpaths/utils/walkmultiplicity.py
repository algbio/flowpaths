"""
Limits on the number of traversals of an edge by a walk, in the models with cycles that minimize an error
(`kLeastAbsErrorsCycles`, `kLeastSquaresCycles`, `kMinPathErrorCycles`, `kMinDiscordantNodesCycles`).

In an exact flow decomposition a walk of weight at least 1 traverses an edge at most as many times as its flow value.
With errors, this does not hold: if several cycles share an edge, a walk can go around each of them as often as its flow
values require, and the traversals of the shared edge add up. Below, some optimal solution is shown to satisfy limits
that are sums over the strongly connected component of the edge.

**Notation.** `S` is a strongly connected component (a walk visits it at most once, in one contiguous part; an edge
outside the components is traversed at most once), `x_i(e)` the number of traversals of `e` by walk `i`, `w_i <= W` its
weight, `flow(e)` its flow value, `phi(e) = sum_i w_i * x_i(e)` the explained flow. The weights are integers (float
weights: see the end).

**Lemma (cycles).** Call `e` *critical* for walk `i` if one traversal of `e` by walk `i` cannot be removed for free: if
`phi(e)` and the other terms of `e` changed as if walk `i` traversed `e` once less, the cost of `e` would increase (or
its constraint would be violated). An edge without an error term (ignored, additional) is never critical. Take an
optimal solution of minimum total number of traversals. Then for every walk `i`, the set `A_i` of the edges `e` that are
not critical for `i` and have `x_i(e) >= 2` contains no cycle.

*Proof.* If it contained a (simple) cycle, remove one traversal of each of its edges from walk `i`. The multiplicities
are still conserved at every node, and every edge used by the walk is still used, so they are still connected, that is,
they are those of a walk (an Eulerian one), which covers the same edges (subset constraints, edges that must be covered,
additional edges). No cost increases, and the solution is shorter.

**Limit.** Let `c(f)` be such that a walk critical at `f` traverses `f` at most `c(f)` times, and `b(f) = max(1, c(f))`;
so `x_i(f) <= b(f)` for all `f` not in `A_i`. Let `e = (u, v)` in `A_i`, and `X` the set of the nodes from which `u` is
reachable in `A_i`; `u` is in `X`, and `v` is not (`A_i` has no cycle). An edge entering `X` is not in `A_i` (its tail
would be in `X`). The walk enters `X` as many times as it leaves it, or once more. Hence

    x_i(e) <= 1 + sum of b(f) over the edges f of S that enter X  <=  1 + D(e),

where `D(e)` is an upper bound on the largest directed cut of `S` with `u` on its head side and `v` on its tail side: no
edge leaving `u` or entering `v` is in such a cut, and at every node either only entering or only leaving edges are, so

    D(e) = 1/2 * sum over the nodes y of S of max(b(edges entering y), b(edges leaving y)),   without those edges.

So `x_i(e) <= max(b(e), 1 + D(e))`, and `x_i(e) <= b(e)` for a self-loop (it is a cycle, so it is not in `A_i`). These
limits are then propagated: `e` is traversed at most as many times as the edges entering `u` together, and those leaving
`v` together.

**Explained flow.** The same sum bounds the products `w_i * x_i(e)`: if `p(f)` is at least `phi(f)` for every `f`
critical for some walk, then `w_i * x_i(f) <= max(W, p(f))` for `f` not in `A_i`, and so `w_i * x_i(e) <= max(W, p(e), W
+ D'(e))`, with `D'` as `D` for the values `max(W, p(f))`. Over all `k` walks, `phi(e) <= max(p(e), k * W + sum of max(k
* W, p(f)) over the f that can be in the cut of e)`. All these are linear in the flow values, whereas (limit on the
traversals) x `W` is quadratic: coefficients of that size are beyond the precision of the MILP solvers.

**The critical edges of the models** (`f` with an error term):

- `kLeastAbsErrorsCycles`, `kLeastSquaresCycles`: the cost of `f` increases with `|flow(f) - phi(f)|`, whatever its
  scaling factor. If `phi(f) >= flow(f) + w_i`, a removal does not increase it. So `f` critical means `phi(f) < flow(f)
  + w_i`; with `w_i * x_i(f) <= phi(f)` this gives `x_i(f) < flow(f) / w_i + 1`, so `x_i(f) <= ceil(flow(f))`, and `p(f)
  = flow(f) + W`. If moreover the optimum is at most `U`, then `phi(f) <= flow(f) + U / c_f` (`flow(f) + sqrt(U / c_f)`
  for the squares) in every optimal solution, which limits all traversals of `f`, critical or not.
- `kMinDiscordantNodesCycles`: `f` is critical only if it is concordant, `phi(f) <= ub(f)`, and `phi(f) - w_i < lb(f)`.
  So `x_i(f) <= ceil(lb(f))` and `p(f) = min(ub(f), lb(f) + W)`.
- `kMinPathErrorCycles`: see `slack_walk_extra_traversals()`.

**Float weights.** The arguments hold for walks of weight at least `min_weight` (see
`AbstractWalkModelDiGraph.get_walk_multiplicity_min_weight()`) with `flow(f) / min_weight` instead of `flow(f)`, and for
walks of weight 0. The walks of smaller weights are allowed, but the limits are not proven for them.
"""

import math
from collections import defaultdict


def _directed_cut_bounds(edges: list, values: dict) -> tuple:
    """
    `(halved, summed)`, two dictionaries giving for every edge `e = (u, v)` of `edges` (of one component) an upper bound
    on the sum of `values` over a directed cut with `u` on the head side and `v` on the tail side: `D(e)` of the module
    documentation, and the plain sum over the edges that can be in the cut (which also bounds the sum over several
    walks, each with its own cut).
    """
    entering, leaving = defaultdict(dict), defaultdict(dict)
    for (a, b) in edges:
        if a != b:
            leaving[a][b] = values[(a, b)]
            entering[b][a] = values[(a, b)]
    sum_in = {y: sum(d.values()) for y, d in entering.items()}
    sum_out = {y: sum(d.values()) for y, d in leaving.items()}
    nodes = set(sum_in) | set(sum_out)
    node_max = {y: max(sum_in.get(y, 0), sum_out.get(y, 0)) for y in nodes}
    total_max, total = sum(node_max.values()), sum(sum_in.values())

    halved, summed = {}, {}
    for (u, v) in edges:
        if u == v:
            halved[(u, v)] = summed[(u, v)] = 0
            continue
        # remove the edges leaving u and those entering v
        less_in, less_out = defaultdict(float), defaultdict(float)
        for y, value in leaving[u].items():
            less_in[y] += value
        for y, value in entering[v].items():
            less_out[y] += value
        bound = total_max
        for y in (set(less_in) | set(less_out) | {u, v}):
            bound -= node_max[y]
            if y == u:
                bound += sum_in.get(u, 0)
            elif y == v:
                bound += sum_out.get(v, 0)
            else:
                bound += max(sum_in.get(y, 0) - less_in.get(y, 0), sum_out.get(y, 0) - less_out.get(y, 0))
        halved[(u, v)] = bound / 2
        summed[(u, v)] = total - sum_out.get(u, 0) - sum_in.get(v, 0) + leaving[u][v]
    return halved, summed


def _propagate(G, limits: dict):
    """Lowers `limits` (in place) to the sums over the edges entering the tail, and over those leaving the head."""
    pending = {e for e in limits if e[0] != e[1]}
    while pending:
        (u, v) = pending.pop()
        entering = sum(limits[(a, u)] for a in G.predecessors(u) if a != u)
        leaving = sum(limits[(v, b)] for b in G.successors(v) if b != v)
        tighter = max(1, min(entering, leaving))
        if tighter < limits[(u, v)]:
            limits[(u, v)] = tighter
            pending.update((v, b) for b in G.successors(v) if b != v)
            pending.update((a, u) for a in G.predecessors(u) if a != u)


def component_edges(G) -> list:
    """The lists of the edges of the strongly connected components of the `stDiGraph` `G`, in the order of `G.edges()`."""
    components = defaultdict(list)
    for (u, v) in G.edges():
        if G.is_scc_edge(u, v):
            components[G._edge_to_condensation_node(u, v)].append((u, v))
    return list(components.values())


def traversal_limits(G, critical: dict, extra: dict = None, upper: dict = None) -> dict:
    """
    The limits on the number of traversals of every edge of the `stDiGraph` `G` by one walk (see the module
    documentation).

    - `critical[f]`: the largest number of traversals `c(f)` by a walk critical at `f`; absent if `f` is never critical.
    - `extra[f]`: added to the limits of the edges of the components (see `slack_walk_extra_traversals()`).
    - `upper[f]`: a limit on the traversals of `f` that every optimal solution satisfies.
    """
    extra, upper = extra or {}, upper or {}
    limits = {edge: 1 for edge in G.edges()}
    for edges in component_edges(G):
        b = {f: max(1, min(critical.get(f, 1), upper.get(f, math.inf))) for f in edges}
        halved, _ = _directed_cut_bounds(edges, b)
        for e in edges:
            limit = b[e] if e[0] == e[1] else max(b[e], 1 + math.floor(halved[e] + 1e-9))
            limits[e] = max(1, min(limit + extra.get(e, 0), upper.get(e, math.inf)))
    _propagate(G, limits)
    return limits


def explained_flow_limits(G, k: int, weight_ub: float, limits: dict, critical_flow: dict,
                          upper: dict = None, extra: dict = None) -> tuple:
    """
    `(products, totals)`: the limits on the products `w_i * x_i(e)` and on the explained flows `phi(e)`, given the
    limits on the traversals (see the module documentation).

    - `critical_flow[f]`: `p(f)`, at least the explained flow of `f` if `f` is critical for some walk; absent if it
      never is.
    - `upper[f]`: a limit on the explained flow of `f` that every optimal solution satisfies.
    - `extra[f]`: the additional traversals of `f` included in `limits` (see `traversal_limits()`).
    """
    upper, extra = upper or {}, extra or {}
    products = {e: limits[e] * weight_ub for e in G.edges()}
    totals = {e: k * products[e] for e in G.edges()}
    for edges in component_edges(G):
        single = {f: min(max(weight_ub, critical_flow.get(f, 0)), upper.get(f, math.inf)) for f in edges}
        joint = {f: min(max(k * weight_ub, critical_flow.get(f, 0)), upper.get(f, math.inf)) for f in edges}
        halved, _ = _directed_cut_bounds(edges, single)
        _, summed = _directed_cut_bounds(edges, joint)
        for e in edges:
            loop = e[0] == e[1]
            more = extra.get(e, 0) * weight_ub
            products[e] = min(products[e], more + (single[e] if loop else max(single[e], weight_ub + halved[e])))
            total = joint[e] if loop else max(joint[e], k * weight_ub + summed[e])
            totals[e] = min(totals[e], k * products[e], k * more + total)
    for e, value in upper.items():
        products[e] = min(products[e], value)
        totals[e] = min(totals[e], value)
    return products, totals


# Above this number of (entry, exit) pairs of a component, slack_walk_extra_traversals() does not enumerate the routes
MAX_ENTRY_EXIT_PAIRS = 10000


def slack_walk_extra_traversals(G, k: int, flow_values: dict, additional_edges=(), constraint_edges=(),
                                constraint_min_weight: float = 0) -> dict:
    """
    `kMinPathErrorCycles`: the `extra` argument of `traversal_limits()`, for integer weights and slacks, and error
    scaling 1. `flow_values` are those of the edges with an error term. (`{}` if `k` = 1.)

    The constraints are `|flow(e) - phi(e)| <= gamma(e)`, with `gamma(e) = sum_i r_i * x_i(e)` and `r_i` the slack of
    walk `i`. One traversal less by walk `i` lowers `phi(e)` by `w_i` and `gamma(e)` by `r_i`. If `r_i <= w_i`, then
    only `phi(e) + gamma(e) >= flow(e)` can become violated; so `e` critical means `(w_i + r_i) * (x_i(e) - 1) <
    flow(e)`, that is `x_i(e) <= ceil(flow(e))`, as in `kLeastAbsErrorsCycles`. But a *slack walk*, with `r_i > w_i`,
    can traverse an edge for its slack only: a walk of weight 0 and slack 1 that goes 1000 times around a cycle allows
    an error of 1000 on all its edges, at cost 1. Such solutions are really optimal for some graphs
    (tests/test_walk_traversal_limits.py), so the limit must allow them.

    **Claim.** Some optimal solution has at most `L(e) + extra(e)` traversals, where `L(e)` is the limit of the module
    documentation for `c(f) = ceil(flow(f))`. Take an optimal solution with minimum total weight, then with minimum
    total length, and a component `S`.

    *(a)* No slack walk visits `S`: by the lemma, `x_i(e) <= L(e)`.

    *(b)* Otherwise let `p` be the slack walk visiting `S` with the largest `B = r_p - w_p >= 1`. Let `p` cover all the
    edges of `S` (this costs nothing, since `r_p >= w_p`, unless `S` has additional edges: see below), and every other
    walk `j` go through `S` from its first to its last node only on a fixed simple path `P_j`. The weights and slacks,
    and so the cost, are the same. The constraints on the edges `f` of `S` hold if `x_p(f) >= flow(f)` and `B * x_p(f)
    >= sum of max(0, w_j - r_j) over the walks j != p with f in P_j`. So let `p` make a shortest walk satisfying the
    first condition (it has at most `L(e)` traversals, by the argument of the lemma, since more traversals never hurt),
    and in addition, for every such `j`, go `ceil(max(0, w_j - r_j) / B)` times around `P_j` followed by a fixed simple
    path back. If `T` is at least the sum of these numbers, then `extra(e) = T * (the largest number of times, over j,
    that such a closed walk uses e)`, which is 0, `T` or `2 * T`.

    *Values of T.* (1) If every edge entering `S` has an error term, then all the walks through them visit `S`, once,
    and adding up `phi(g) - gamma(g) <= flow(g)` over these edges `g` gives `sum_j (w_j - r_j) <= F`, their total flow
    value. The slack walks, `h >= 1` of them, contribute at least `-h * B`, so the others have `sum_j max(0, w_j - r_j)
    <= F + h * B`, and `T = F + k - 1` suffices (with the rounding up). The same holds for the edges leaving `S`. (2) In
    all cases `T = sum_j w_j` over the `k - 1` other walks suffices. The total weight is minimum, so lowering `w_j` by 1
    (if it is not needed for the minimum weight of a walk covering a subset constraint) violates a constraint of an edge
    `g` of walk `j`, which is not in a component of case (b), since there the multiplicities could be adapted. This is
    `phi(g) + gamma(g) >= flow(g)`, so the walks through `g` have total weight at most `ceil(flow(g))`. Hence `T` = the
    sum of the `k - 1` largest flow values of edges on a common walk with `S`.

    *Subset constraints* in `S`: every walk must still cover its edges of the constraints. If these are `m` edges, then
    instead of `P_j` walk `j` keeps one traversal of each, connected by simple paths, so at most `m + 1` traversals of
    any edge, `m + 2` with the way back. *Additional edges* in `S`: `p` can cover for free only the edges that are in
    cycles without unused additional edges. The argument then holds for the components without those edges, which are
    not known; so the value (1) and the fixed paths are not used.

    **Not covered.** With an error scaling factor `c` strictly between 0 and 1, a walk with `c * w_i < r_i <= w_i` is a
    slack walk only for some edges, with a gain `r_i - c * w_i` as small as `c` allows, so there is no such limit: the
    solutions with such walks are allowed, but the limits are not proven for them. With float slacks the infimum may not
    even be attained (slacks tending to 0, with more and more traversals); there the limits are part of the definition
    of the problem, and the model keeps those of the previous versions.
    """
    if k <= 1:
        return {}
    constraint_edges, additional_edges = set(constraint_edges), set(additional_edges)
    min_flow = math.ceil(constraint_min_weight)
    result = {}
    for edges in component_edges(G):
        nodes = {x for e in edges for x in e}
        some_node = edges[0][0]
        related = G.nodes_reachable(some_node) | G.nodes_reaching(some_node)
        largest = sorted((max(min_flow, math.ceil(value)) for (u, v), value in flow_values.items()
                          if u in related and v in related), reverse=True)[:k - 1]
        rounds = sum(largest) + min_flow * (k - 1 - len(largest))

        entering = {(a, y) for y in nodes for a in G.predecessors(y) if a not in nodes}
        leaving = {(y, b) for y in nodes for b in G.successors(y) if b not in nodes}
        entries, exits = {y for (_, y) in entering}, {y for (y, _) in leaving}
        marks = sum(1 for e in edges if e in constraint_edges)
        has_additional_edges = any(e in additional_edges for e in edges)
        if not has_additional_edges:
            for boundary in (entering, leaving):
                if all(g in flow_values for g in boundary):
                    rounds = min(rounds, sum(math.ceil(flow_values[g]) for g in boundary) + k - 1)
        if has_additional_edges or marks > 0 or len(entries) * len(exits) > MAX_ENTRY_EXIT_PAIRS:
            uses = {e: marks + 2 for e in edges}
        else:
            uses = _uses_by_closed_routes(edges, entries, exits)
        result.update({e: uses[e] * rounds for e in edges})
    return result


def _uses_by_closed_routes(edges: list, entries: set, exits: set) -> dict:
    """
    For fixed (shortest) paths between the `entries` and the `exits` of a component: the largest number of times that a
    path from an entry to an exit, followed by the path back, uses each edge (0, 1 or 2).
    """
    successors = defaultdict(list)
    for (u, v) in edges:
        successors[u].append(v)

    def shortest_path_tree(root):
        parent, queue = {root: None}, [root]
        for x in queue:
            for y in successors[x]:
                if y not in parent:
                    parent[y] = x
                    queue.append(y)
        return parent

    def path_edges(parent, target):
        result = set()
        while parent[target] is not None:
            result.add((parent[target], target))
            target = parent[target]
        return result

    trees_of_exits = {b: shortest_path_tree(b) for b in exits}
    uses = {e: 0 for e in edges}
    for a in entries:
        tree = shortest_path_tree(a)
        for b in exits:
            there, back = path_edges(tree, b), path_edges(trees_of_exits[b], a)
            for e in there | back:
                uses[e] = max(uses[e], (e in there) + (e in back))
    return uses

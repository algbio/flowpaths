"""
Minimum path covers with (contiguous) subpath constraints by one minimum flow, without a solver.

**Setting (vertex version).** `H` is a DAG with a unique source `s` and a unique sink `t`; an *item* is a path of `H`
(a tuple of vertices: a single vertex is a vertex to cover, a longer tuple a subpath constraint). A *cover* is a set of
s-t paths of `H` such that every item is a contiguous subpath of some path of the cover. This includes the minimum path
cover with subpath constraints (MPC-SC) of Rizzi, Tomescu and Maekinen (BMC Bioinformatics 15(S9):S5, 2014). The
*edge version* on an stDAG (edges to cover and edge-path constraints) reduces to it through the line graph
(`edge_instance`, `edge_min_cover`); `kPathCover` and `MinPathCover` use it (`optimize_with_min_flow_cover`).

**Why one minimum flow suffices.** After removing the items contained in another item, "X and Y lie on a common path,
and X starts before Y" is a strict partial order on the items (it is transitive by splicing paths at the end of Y in a
DAG), and a set of items is a chain iff some path contains all of them. So the minimum size of a cover is the minimum
number of chains (Dilworth), and no merging of overlapping constraints is needed (unlike RTM's reduction). It is
computed as a minimum flow on the network: every vertex v split into v- -> v+ (lower bound 1 if (v) is an item), arcs
u+ -> v- for the arcs (u, v) of H, and for every item X with at least two vertices a gadget
start(X)- -> in_X -> out_X -> end(X)+ with lower bound 1 on in_X -> out_X, plus an *overlap arc* out_X -> in_Y for every
pair of items such that a nonempty suffix of X is a proper prefix of Y. A path of the network decodes to an s-t path of
H containing the items whose gadgets it uses, and every s-t path of H is encoded by such a network path; so a
minimum flow satisfying the lower bounds, decomposed into paths, is a minimum cover.

Contiguity is essential: with *gapped* constraints (e.g. pairs of edges) the minimum cover is NP-hard (RTM, Theorem 4),
and `edge_instance` raises `ValueError`; the models then keep their ILPs.
"""

import time
from collections import defaultdict, deque

import networkx as nx


# ================================================================================================== items
def _check_deadline(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise TimeoutError("minimum cover deadline reached")


def _check_path(H, X):
    return len(X) >= 1 and all(v in H for v in X) and all(H.has_edge(a, b) for a, b in zip(X, X[1:]))


def is_subpath(X, W) -> bool:
    """Whether the vertex tuple X is a contiguous subsequence of W (paths of a DAG: vertices are distinct)."""
    n = len(X)
    if n == 0:
        return True
    try:
        i = W.index(X[0])
    except ValueError:
        return False
    return tuple(W[i:i + n]) == tuple(X)


def normalize_items(H, items, deadline=None) -> list:
    """Tuples, without duplicates and without the items contained (as subpaths) in another item."""
    xs, seen = [], set()
    for X in items:
        X = tuple(X)
        if len(X) == 0:
            continue
        if not _check_path(H, X):
            raise ValueError(f"item {X} is not a path of the graph")
        if X not in seen:
            seen.add(X)
            xs.append(X)
    xs.sort(key=len, reverse=True)
    kept, occ = [], defaultdict(list)
    for X in xs:
        _check_deadline(deadline)
        if any(pos + len(X) <= len(kept[i]) and kept[i][pos:pos + len(X)] == X for (i, pos) in occ.get(X[0], ())):
            continue
        idx = len(kept)
        kept.append(X)
        for pos, v in enumerate(X):
            occ[v].append((idx, pos))
    return kept


def _overlap_pairs(items, deadline=None):
    """[(i, j)]: a nonempty suffix of items[i] is a proper prefix of items[j] (items pairwise non-nested)."""
    occ = defaultdict(list)
    for i, X in enumerate(items):
        for pos, v in enumerate(X):
            occ[v].append((i, pos))
    pairs = []
    for j, Y in enumerate(items):
        _check_deadline(deadline)
        if len(Y) < 2:
            continue
        for (i, pos) in occ.get(Y[0], ()):
            X = items[i]
            if i == j or len(X) < 2:
                continue
            L = len(X) - pos
            if L < len(Y) and X[pos:] == Y[:L]:
                pairs.append((i, j))
    return pairs


# ================================================================================================== network
class _Net:
    """A DAG network with 0/1 lower bounds and infinite capacities."""

    __slots__ = ("tail", "head", "lb", "out", "inn", "arc_of", "label")

    def __init__(self):
        self.tail, self.head, self.lb, self.out, self.inn = [], [], [], [], []
        self.arc_of = {}
        self.label = []

    def node(self, label=None):
        self.out.append([])
        self.inn.append([])
        self.label.append(label)
        return len(self.out) - 1

    def arc(self, u, v, lb=0):
        key = (u, v)
        a = self.arc_of.get(key)
        if a is not None:
            if lb > self.lb[a]:
                self.lb[a] = lb
            return a
        a = len(self.tail)
        self.tail.append(u)
        self.head.append(v)
        self.lb.append(lb)
        self.out[u].append(a)
        self.inn[v].append(a)
        self.arc_of[key] = a
        return a


def _bfs_trees(net, src, snk):
    """par_f[v] = arc by which v is first reached from src; par_b[v] = arc leaving v on a shortest route to snk."""
    N = len(net.out)
    par_f = [-2] * N
    par_f[src] = -1
    dq = deque([src])
    while dq:
        u = dq.popleft()
        for a in net.out[u]:
            v = net.head[a]
            if par_f[v] == -2:
                par_f[v] = a
                dq.append(v)
    par_b = [-2] * N
    par_b[snk] = -1
    dq = deque([snk])
    while dq:
        v = dq.popleft()
        for a in net.inn[v]:
            u = net.tail[a]
            if par_b[u] == -2:
                par_b[u] = a
                dq.append(u)
    return par_f, par_b


def _route_through(net, a, par_f, par_b):
    """Arcs of a src-snk route through arc a (None if there is none)."""
    u, v = net.tail[a], net.head[a]
    if par_f[u] == -2 or par_b[v] == -2:
        return None
    pre = []
    x = u
    while par_f[x] != -1:
        b = par_f[x]
        pre.append(b)
        x = net.tail[b]
    pre.reverse()
    post = []
    x = v
    while par_b[x] != -1:
        b = par_b[x]
        post.append(b)
        x = net.head[b]
    return pre + [a] + post


def _complete_flow(net, flow, src, snk, deadline=None):
    """Adds one unit through every lower-bound arc not yet covered. Returns the added value, or None if infeasible."""
    par_f, par_b = _bfs_trees(net, src, snk)
    added = 0
    for a in range(len(net.tail)):
        _check_deadline(deadline)
        if net.lb[a] > flow[a]:
            r = _route_through(net, a, par_f, par_b)
            if r is None:
                return None
            for b in r:
                flow[b] += 1
            added += 1
    return added


def _reduce_flow(net, flow, src, snk, value, deadline=None):
    """Decreases the src-snk flow value by unit snk-src residual paths (infinite capacities: an arc can always gain
    flow; it can lose flow down to its lower bound) until there is none. The result is a minimum flow. Returns its
    value."""
    N = len(net.out)
    tail, head, lb, out, inn = net.tail, net.head, net.lb, net.out, net.inn
    while value > 0:
        _check_deadline(deadline)
        par = [-2] * N
        par[snk] = -1
        dq = deque([snk])
        found = False
        while dq and not found:
            u = dq.popleft()
            for a in out[u]:  # increase flow on a
                v = head[a]
                if par[v] == -2:
                    par[v] = 2 * a
                    if v == src:
                        found = True
                        break
                    dq.append(v)
            if found:
                break
            for a in inn[u]:  # decrease flow on a
                if flow[a] > lb[a]:
                    v = tail[a]
                    if par[v] == -2:
                        par[v] = 2 * a + 1
                        if v == src:
                            found = True
                            break
                        dq.append(v)
        if not found:
            break
        v = src
        while v != snk:
            code = par[v]
            a = code >> 1
            if code & 1:
                flow[a] -= 1
                v = head[a]
            else:
                flow[a] += 1
                v = tail[a]
        value -= 1
    return value


def _decompose(net, flow, src, snk, deadline=None):
    """The flow (integral, acyclic network) as a list of src-snk paths (lists of arcs)."""
    f = list(flow)
    paths = []
    while True:
        _check_deadline(deadline)
        a0 = next((a for a in net.out[src] if f[a] > 0), None)
        if a0 is None:
            break
        arcs = [a0]
        f[a0] -= 1
        v = net.head[a0]
        while v != snk:
            a = next(a for a in net.out[v] if f[a] > 0)
            f[a] -= 1
            arcs.append(a)
            v = net.head[a]
        paths.append(arcs)
    return paths


def _network(H, s, t, items, deadline=None):
    """The network of the module documentation for the (non-nested) items. Returns (net, src, snk)."""
    net = _Net()
    vin, vout = {}, {}
    for v in H.nodes():
        vin[v] = net.node(("v-", v))
        vout[v] = net.node(("v+", v))
        net.arc(vin[v], vout[v], 0)
    for (u, v) in H.edges():
        _check_deadline(deadline)
        net.arc(vout[u], vin[v])
    gin, gout = {}, {}
    for i, X in enumerate(items):
        if len(X) == 1:
            net.arc(vin[X[0]], vout[X[0]], 1)
            continue
        gin[i] = net.node(("in", i))
        gout[i] = net.node(("out", i))
        net.arc(vin[X[0]], gin[i])
        net.arc(gin[i], gout[i], 1)
        net.arc(gout[i], vout[X[-1]])
    for (i, j) in _overlap_pairs(items, deadline):
        net.arc(gout[i], gin[j])
    return net, vin[s], vout[t]


def _decode(net, items, arcs):
    """The s-t path of H of a network path: v- appends v; a gadget appends the rest of its item."""
    W = []
    for a in arcs:
        lu, lv = net.label[net.tail[a]], net.label[net.head[a]]
        if lu[0] == "v-" and (not W or W[-1] != lu[1]):
            W.append(lu[1])
        if lu[0] == "in" and lv[0] == "out":
            X = items[lu[1]]
            W += list(X[X.index(W[-1]) + 1:])
        if lv[0] == "v-" and lu[0] == "v+":
            W.append(lv[1])
    return tuple(W)


def min_cover(H, s, t, items, deadline=None):
    """
    A minimum cover of the items by s-t paths of the DAG H: `(size, paths)` (paths as tuples of vertices), or
    `(None, None)` if some item lies on no s-t path. One minimum flow (see the module documentation).
    """
    if not nx.is_directed_acyclic_graph(H):
        raise ValueError("H must be a DAG")
    items = normalize_items(H, items, deadline)
    net, src, snk = _network(H, s, t, items, deadline)
    flow = [0] * len(net.tail)
    added = _complete_flow(net, flow, src, snk, deadline)
    if added is None:
        return None, None
    value = _reduce_flow(net, flow, src, snk, added, deadline)
    paths = [_decode(net, items, arcs) for arcs in _decompose(net, flow, src, snk, deadline)]
    if len(paths) != value:  # pragma: no cover - a flow of value v decomposes into v paths
        raise AssertionError("decomposition size")
    return value, paths


# ================================================================================================== edge version
def is_contiguous_edge_path(edges) -> bool:
    """Whether the list of edges `edges` (tuples (u, v)) is nonempty and forms a path: the head of every edge is the
    tail of the next one."""
    edges = [tuple(e) for e in edges]
    return len(edges) > 0 and all(a[1] == b[0] for a, b in zip(edges, edges[1:]))


def edge_instance(D, required_edges=(), constraints=(), deadline=None):
    """
    The line-graph instance of an edge-cover problem on a DAG `D` with a unique source `D.source` and sink `D.sink`
    (an `stDAG`). The covers are the sets of source-sink paths of D containing every required edge, and every
    constraint (a list of edges forming a path of D) as a subpath. Returns `(L, s*, t*, items)`: the line graph L of D
    with a new source s* and sink t*, and the items (one vertex of L per required edge, and the vertex path of L of
    every constraint).

    Raises `ValueError` if a required edge is not an edge of D, or if a constraint is not a path of edges of D (gapped
    constraints are not supported: with gaps the problem is NP-hard, see the module documentation).
    """
    source, sink = D.source, D.sink
    E = list(D.edges())
    Eset = set(E)
    L = nx.DiGraph()
    s_, t_ = ("__s*__",), ("__t*__",)
    L.add_nodes_from(E)
    L.add_node(s_)
    L.add_node(t_)
    out_by_tail = defaultdict(list)
    for (u, v) in E:
        out_by_tail[u].append((u, v))
    for (u, v) in E:
        _check_deadline(deadline)
        for f in out_by_tail[v]:
            L.add_edge((u, v), f)
        if u == source:
            L.add_edge(s_, (u, v))
        if v == sink:
            L.add_edge((u, v), t_)
    items = []
    for e in required_edges:
        e = tuple(e)
        if e not in Eset:
            raise ValueError(f"required edge {e} is not an edge of the graph")
        items.append((e,))
    for R in constraints:
        R = tuple(tuple(e) for e in R)
        if not R:
            continue
        if any(e not in Eset for e in R) or any(a[1] != b[0] for a, b in zip(R, R[1:])):
            raise ValueError(f"constraint {R} is not a path of edges (gapped constraints are not supported)")
        items.append(R)
    return L, s_, t_, items


def edge_min_cover(D, required_edges=(), constraints=(), deadline=None):
    """
    A minimum cover in the edge version (see `edge_instance`): `(size, paths)`, where every path is a list of edges of
    D from `D.source` to `D.sink`, or `(None, None)` if there is no cover (some item is on no source-sink path). One
    minimum flow, no solver.
    """
    L, s_, t_, items = edge_instance(D, required_edges, constraints, deadline)
    size, paths = min_cover(L, s_, t_, items, deadline)
    if size is None:
        return None, None
    return size, [[e for e in W if e not in (s_, t_)] for W in paths]


def kpathcover_min_flow_cover(D, edges_to_ignore, constraints, full_coverage: bool, deadline=None):
    """
    The minimum cover used by `kPathCover` / `MinPathCover` (`optimize_with_min_flow_cover`) with subpath
    constraints: all edges of the stDAG `D` except `edges_to_ignore` (which include the source and sink edges) must be
    covered, and every constraint must be a subpath of a path. Applies only with full coverage of the constraints and
    contiguous constraints (each a path of edges; gapped ones are NP-hard in general).

    Returns `(reason, result)`: `result` is `(size, node paths without the source and sink of D, time)`, or `None`
    when it does not apply (`reason` says why) or no cover exists.
    """
    if not full_coverage:
        return "off (partial coverage of the subpath constraints)", None
    if not all(is_contiguous_edge_path(R) for R in constraints):
        return "off (gapped subpath constraints)", None
    start = time.perf_counter()
    required = [e for e in D.edges() if e not in edges_to_ignore]
    try:
        size, paths = edge_min_cover(D, required, constraints, deadline)
    except ValueError as e:
        return f"off ({e})", None
    if size is None:
        return "off (no cover exists)", None
    node_paths = [[u for (u, _) in P][1:] for P in paths]
    _check_deadline(deadline)
    return "on", (size, node_paths, time.perf_counter() - start)

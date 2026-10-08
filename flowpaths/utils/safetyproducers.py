"""
Pool producers and the extension of the pool of safe lists (notes/19, steps 1-2), for the path models on DAGs
(`AbstractPathModelDAG`). One hook, `apply(model, pool)`, runs after all other producers of the pool (and after
R_agg) and before the selection of the lists fixed to distinct layers.

An *item* of the pool is a list of edges of the model graph `D = model.G_model` (an stDAG), in path order, possibly
with gaps, that lies in one path of every considered solution (every solution of the model; with an objective upper
bound U, every solution of cost <= U). The hook adds:

1. **k-cover safety** (`optimize_with_k_cover_safety`, off by default): the safe paths of Caceres et al. (TCBB 2022,
   "constrained path covers", ell = k) on the *cover graph* H of the required edges R (below). They depend on k, so
   they are never cached across k.
2. **Extension** (`optimize_with_safe_lists_extension`, off by default): every item is extended by the edges that
   every s-t path of D containing it must contain (the edge dominators of its first node, the edge post-dominators of
   its last node, and the edges on all paths across each of its gaps), and the items contained in other items are
   removed. Sound for every model (pure graph argument: a layer is an s-t path of D).
3. **R_struct(k) with subpath constraints** (`optimize_with_cover_safety`, off by default): the safe paths of the covers
   of the trusted edges by at most k s-t paths that contain every subpath constraint (full coverage) and every known
   safe list, computed by minimum flows (`flowpaths/utils/constrainedcovers.py`; engine `cover_safety_engine = "flow"`,
   polynomial, the lists split into contiguous blocks) or by the ILP group testing of `flowpaths.research.CoverSafety`
   (engine `"ilp"`, the known lists fixed to distinct layers). k-dependent, like the k-cover lists.

**The cover graph H (optional elements).** Let R be the required edges (the trusted edges of the model, mapped to D:
every solution covers them) and A, with R a subset of A, the edges that the relevant paths can use. Every considered
solution contains a family of at most k s-t paths of D[A] covering R: all its k layers (A = all edges), or, for
kFlowDecomp, its positive-weight paths (A = the edges that are not exact with flow 0). The vertices of H are R plus
two new vertices s, t; H has the arc a -> b iff tail(b) is reachable from head(a) by a path of D[A] using no edge of
R (possibly empty), s -> b iff tail(b) is reachable so from D.source, a -> t iff D.sink is reachable so from head(a).
The *R-projection* of an s-t path of D[A] (its edges of R, in order, between s and t) is an s-t path of H, and every
s-t path of H is the R-projection of some s-t path of D[A] (concatenate the connecting paths). Hence the
R-projections of the covers of R by <= k paths of D[A] are exactly the constrained path covers of H with <= k paths
(Caceres et al.: s-t paths covering every vertex). A path a_1..a_p of H is safe for them iff every cover of R has a
path whose R-projection contains a_1..a_p *consecutively*; in particular that path contains a_1, ..., a_p (in this
order, with only edges of A \\ R in the gaps). So the safe paths of H are safe items (gapped when head(a_i) !=
tail(a_{i+1})). With A = R plus the source/sink edges (all edges must be covered), H is the line graph of D, and these
are Caceres et al.'s safe paths on the line graph. The converse direction ("contained in some path", not necessarily
consecutively in the R-projection) is strictly weaker and not computed here (notes/20 has a counterexample).

**Algorithm.** Caceres et al., Theorem 2 with the two-finger scan of a minimum constrained path cover of H: P =
x_1..x_p with x_1..x_{p-1} safe is safe iff x_{p-1} is a sink or x_p a source of the reduction H_P, or width(H_P) >
ell. width(H_P) is computed as a minimum flow with vertex lower bounds 1, starting from the flow of the minimum cover
of H rerouted around the removed arc (x_{p-1}, x_p) (Lemma 3 of the paper: width(H_P) <= width(H) + m, m = the paths
of the cover through the arc), with at most width(H) + m - ell decrementing paths (one BFS each).

All functions are on DAGs; the cyclic models are not supported.
"""

import time
from collections import defaultdict, deque

import networkx as nx

from flowpaths.utils.logging import logger
from flowpaths.utils import preprocessingcache
from flowpaths.utils import constrainedcovers

K_COVER_SAFETY = "optimize_with_k_cover_safety"
K_COVER_SAFETY_TIME_LIMIT = "k_cover_safety_time_limit"
K_COVER_SAFETY_MAX_ARCS = "k_cover_safety_max_arcs"
EXTENSION = "optimize_with_safe_lists_extension"
COVER_SAFETY = "optimize_with_cover_safety"
COVER_SAFETY_TIME_LIMIT = "cover_safety_time_limit"
COVER_SAFETY_GATE = "cover_safety_gate"
COVER_SAFETY_ENGINE = "cover_safety_engine"

# Defaults (class attributes of AbstractPathModelDAG mirror them)
DEFAULT_K_COVER_SAFETY = False
DEFAULT_K_COVER_SAFETY_TIME_LIMIT = 10.0
DEFAULT_K_COVER_SAFETY_MAX_ARCS = 300000
DEFAULT_EXTENSION = False
DEFAULT_COVER_SAFETY = False
DEFAULT_COVER_SAFETY_TIME_LIMIT = 10.0
DEFAULT_COVER_SAFETY_GATE = True
# "flow": minimum flows (flowpaths/utils/constrainedcovers.py); "ilp": the ILP group testing of research/cover-safety
DEFAULT_COVER_SAFETY_ENGINE = "flow"
COVER_SAFETY_ENGINES = ("flow", "ilp")
# the gate of the constrained cover safety (results/feeling/cover_safety/summary.md): k = the constrained width and
# (number of subpath constraints) / k >= this ratio
COVER_SAFETY_MIN_RATIO = 0.3

_S, _T = 0, 1  # the vertices s and t of the cover graph H


# ===================================================================================================== cover graph
class CoverGraph:
    """
    The cover graph H of the required edges `required` of the stDAG `D`, whose connecting paths use the edges of
    `allowed` (see the module docstring). Vertex 0 is s, 1 is t, vertex 2 + i is `self.required[i]`.

    Attributes: `succ`, `pred` (lists of lists of vertices), `num_arcs`, `required`, `index` (edge -> vertex),
    `unreachable` (the required edges not on an s-t path of H: no cover exists).
    """

    def __init__(self, D, required, allowed=None, max_arcs: int = None):
        edges = set(D.edges())
        self.required = []
        seen = set()
        for e in required:
            e = tuple(e)
            if e in edges and e not in seen:
                seen.add(e)
                self.required.append(e)
        allowed = edges if allowed is None else (set(tuple(e) for e in allowed) & edges) | seen
        self.index = {e: 2 + i for i, e in enumerate(self.required)}
        n = 2 + len(self.required)
        self.n = n
        tails = defaultdict(list)
        for e in self.required:
            tails[e[0]].append(self.index[e])
        free_succ = defaultdict(list)
        for (u, v) in allowed:
            if (u, v) not in seen:
                free_succ[u].append(v)
        order = list(nx.topological_sort(D))
        # reach[v]: the vertices of H whose tail is reachable from v in D[allowed \ required]; to_t[v]: whether D.sink is
        reach, to_t = {}, {}
        num_arcs = 0
        for v in reversed(order):
            r = set(tails.get(v, ()))
            tt = v == D.sink
            for w in free_succ.get(v, ()):
                r |= reach[w]
                tt = tt or to_t[w]
            reach[v] = r
            to_t[v] = tt
        self.succ = [[] for _ in range(n)]
        self.pred = [[] for _ in range(n)]

        def add(a, b):
            self.succ[a].append(b)
            self.pred[b].append(a)

        for b in sorted(reach[D.source]):
            add(_S, b)
        if to_t[D.source]:
            add(_S, _T)
        for e in self.required:
            a = self.index[e]
            for b in sorted(reach[e[1]]):
                add(a, b)
            if to_t[e[1]]:
                add(a, _T)
            num_arcs += len(reach[e[1]]) + 1
            if max_arcs is not None and num_arcs > max_arcs:
                raise OverflowError(f"the cover graph has more than {max_arcs} arcs")
        self.num_arcs = sum(len(s) for s in self.succ)
        # vertices on an s-t path
        fwd = self._reach(_S, self.succ)
        bwd = self._reach(_T, self.pred)
        self.unreachable = [self.required[v - 2] for v in range(2, n) if v not in fwd or v not in bwd]
        self.topo = self._topological_order()

    @staticmethod
    def _reach(root, adj) -> set:
        seen = {root}
        stack = [root]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        return seen

    def _topological_order(self) -> list:
        indeg = [len(p) for p in self.pred]
        queue = deque(v for v in range(self.n) if indeg[v] == 0)
        order = []
        while queue:
            x = queue.popleft()
            order.append(x)
            for y in self.succ[x]:
                indeg[y] -= 1
                if indeg[y] == 0:
                    queue.append(y)
        return order

    def label(self, v):
        return "s" if v == _S else ("t" if v == _T else self.required[v - 2])


# ===================================================================================================== min flow
class _MinFlowCover:
    """
    Minimum path cover (paths from s to t, possibly overlapping, covering every vertex) of the DAG H, as a minimum flow
    with lower bound 1 on every vertex, on the vertex-split network: v_in = 2v, v_out = 2v + 1; the flow enters at
    s_in and leaves at t_out; every arc has capacity infinity. Decrementing paths are found by BFS from t_out to s_in in
    the residual network (forward arcs: infinite capacity; backward arcs: flow minus lower bound).
    """

    def __init__(self, H: CoverGraph):
        self.H = H
        n = H.n
        self.tail, self.head, self.lb, self.flow = [], [], [], []
        self.out_arcs = [[] for _ in range(2 * n)]
        self.in_arcs = [[] for _ in range(2 * n)]
        for v in range(n):
            self._add_arc(2 * v, 2 * v + 1, 1)
        self.arc_of = {}
        for a in range(n):
            for b in H.succ[a]:
                self.arc_of[(a, b)] = self._add_arc(2 * a + 1, 2 * b, 0)
        self.num_base_arcs = len(self.tail)
        self.removed = set()
        self.delta = {}
        self.bfs_count = 0

    def _add_arc(self, x, y, lb) -> int:
        i = len(self.tail)
        self.tail.append(x)
        self.head.append(y)
        self.lb.append(lb)
        self.flow.append(0)
        self.out_arcs[x].append(i)
        self.in_arcs[y].append(i)
        return i

    def _pop_arc(self):
        i = len(self.tail) - 1
        self.out_arcs[self.tail[i]].pop()
        self.in_arcs[self.head[i]].pop()
        self.tail.pop(); self.head.pop(); self.lb.pop(); self.flow.pop()

    def _f(self, i) -> int:
        return self.flow[i] + self.delta.get(i, 0)

    def _add_flow_path(self, vertices, amount=1):
        # vertex arcs were added first: arc v is the arc v_in -> v_out of vertex v
        for j, v in enumerate(vertices):
            self.flow[v] += amount
            if j + 1 < len(vertices):
                self.flow[self.arc_of[(v, vertices[j + 1])]] += amount

    def initial_cover(self, deadline=None):
        """A greedy s-t cover (each path maximizes the uncovered vertices), then decremented to a minimum one."""
        H = self.H
        covered = [False] * H.n
        remaining = H.n
        value = 0
        while remaining > 0:
            best = [-1] * H.n
            nxt = [None] * H.n
            for x in reversed(H.topo):
                gain = 0 if covered[x] else 1
                if x == _T:
                    best[x] = gain
                    continue
                b, arg = -1, None
                for y in H.succ[x]:
                    if best[y] > b:
                        b, arg = best[y], y
                if arg is not None and b >= 0:
                    best[x] = b + gain
                    nxt[x] = arg
            if best[_S] <= 0:
                break
            path = [_S]
            while path[-1] != _T:
                path.append(nxt[path[-1]])
            for v in path:
                if not covered[v]:
                    covered[v] = True
                    remaining -= 1
            self._add_flow_path(path)
            value += 1
            if deadline is not None and time.perf_counter() > deadline:
                raise TimeoutError
        while True:
            pushed = self._decrement(None, None, 1 << 30)
            if pushed == 0:
                break
            value -= pushed
            if deadline is not None and time.perf_counter() > deadline:
                raise TimeoutError
        self.flow = [self._f(i) for i in range(len(self.flow))]
        self.delta = {}
        self.value = value
        return value

    def _decrement(self, extra_out, extra_in, limit) -> int:
        """One BFS from t_out to s_in in the residual network; pushes the bottleneck (at most `limit`). Returns it."""
        self.bfs_count += 1
        source, target = 2 * _T + 1, 2 * _S
        parent = {source: None}
        queue = deque([source])
        found = False
        tail, head, lb, removed = self.tail, self.head, self.lb, self.removed
        f = self._f
        while queue and not found:
            x = queue.popleft()
            for i in self.out_arcs[x]:
                if i in removed:
                    continue
                y = head[i]
                if y not in parent:
                    parent[y] = (i, 1)
                    if y == target:
                        found = True
                        break
                    queue.append(y)
            if found:
                break
            for i in self.in_arcs[x]:
                if i in removed:
                    continue
                y = tail[i]
                if y not in parent and f(i) > lb[i]:
                    parent[y] = (i, -1)
                    if y == target:
                        found = True
                        break
                    queue.append(y)
        if not found:
            return 0
        # bottleneck
        amount = limit
        y = target
        path = []
        while parent[y] is not None:
            i, d = parent[y]
            path.append((i, d))
            if d == -1:
                amount = min(amount, f(i) - lb[i])
            y = tail[i] if d == 1 else head[i]
        for i, d in path:
            self.delta[i] = self.delta.get(i, 0) + d * amount
        return amount

    def paths(self) -> list:
        """Decomposes the (integral) flow into s-t paths of H (vertex lists)."""
        flow = list(self.flow)
        out = []
        while flow[_S] > 0:
            path = [_S]
            flow[_S] -= 1
            x = _S
            while x != _T:
                for i in self.out_arcs[2 * x + 1]:
                    if flow[i] > 0:
                        flow[i] -= 1
                        x = self.head[i] // 2
                        flow[x] -= 1
                        path.append(x)
                        break
                else:  # pragma: no cover - flow conservation guarantees an arc
                    raise RuntimeError("flow decomposition failed")
            out.append(path)
        return out

    def width_exceeds(self, P, ell) -> bool:
        """For a proper path P = x_1..x_p of H (p >= 2): whether width(H_P) > ell (case 2 of Theorem 2 assumed)."""
        xa, xb = P[-2], P[-1]
        arc = self.arc_of[(xa, xb)]
        m = self.flow[arc]
        if self.value + m <= ell:
            return False
        need = self.value + m - ell
        # H_P: remove (xa, xb); add (u, xb) for u in N^-(x_i) \ {x_{i-1}}, i = 2..p; plus the transitive arcs (s, xb)
        # and (xa, t) (s reaches xb and xa reaches t in H_P in case 2, so they do not change the width), which carry
        # the m units rerouted from (xa, xb)
        H = self.H
        U = set()
        for i in range(1, len(P)):
            for u in H.pred[P[i]]:
                if u != P[i - 1]:
                    U.add(u)
        base = len(self.tail)
        self.removed = {arc}
        for u in U:
            self._add_arc(2 * u + 1, 2 * xb, 0)
        a_s = self._add_arc(2 * _S + 1, 2 * xb, 0)
        a_t = self._add_arc(2 * xa + 1, 2 * _T, 0)
        # (the vertex arcs of s and t carry the m extra units)
        self.delta = {a_s: m, a_t: m, _S: m, _T: m}
        self.flow[arc] -= m  # (restored below)
        pushed = 0
        try:
            while pushed < need:
                d = self._decrement(None, None, need - pushed)
                if d == 0:
                    break
                pushed += d
        finally:
            self.flow[arc] += m
            self.delta = {}
            self.removed = set()
            while len(self.tail) > base:
                self._pop_arc()
        return pushed < need

    def is_case1(self, P) -> bool:
        """x_{p-1} is a sink or x_p is a source of H_P."""
        H = self.H
        xa, xb = P[-2], P[-1]
        if len(H.succ[xa]) == 1:  # its only out-arc is (xa, xb); xa never gains an arc in H_P
            return True
        for i in range(1, len(P)):
            for u in H.pred[P[i]]:
                if u != P[i - 1]:
                    return False
        return True


def cover_safe_paths(H: CoverGraph, ell: int, deadline: float = None, stats: dict = None) -> tuple:
    """
    The maximal safe paths (vertex lists of H, with s and t) for the constrained path covers of H with at most `ell`
    paths. Returns `(status, paths)`: status "ok", "infeasible" (width(H) > ell, or a required edge on no s-t path:
    there is no cover), or "timeout" (the paths proven safe so far, each of them safe). Every vertex alone is safe and
    is not reported.
    """
    stats = stats if stats is not None else {}
    if H.unreachable:
        stats["width"] = None
        return "infeasible", []
    mf = _MinFlowCover(H)
    try:
        width = mf.initial_cover(deadline)
    except TimeoutError:
        stats["width"] = None
        return "timeout", []
    stats["width"] = width
    if width > ell:
        return "infeasible", []
    cover = mf.paths()
    cache = {}
    found = []
    status = "ok"
    tests = 0
    for Q in cover:
        x, y, last = 0, 0, len(Q) - 1
        while True:
            if y == last:
                found.append(tuple(Q[x:y + 1]))
                break
            if deadline is not None and time.perf_counter() > deadline:
                status = "timeout"
                if y > x:
                    found.append(tuple(Q[x:y + 1]))
                break
            P = tuple(Q[x:y + 2])
            safe = cache.get(P)
            if safe is None:
                tests += 1
                safe = mf.is_case1(P) or mf.width_exceeds(P, ell)
                cache[P] = safe
            if safe:
                y += 1
            else:
                found.append(tuple(Q[x:y + 1]))
                x += 1
                if x > y:
                    y = x
        if status == "timeout":
            break
    stats["tests"] = tests
    stats["bfs"] = mf.bfs_count
    return status, maximal_sequences([P for P in found if len(P) >= 2], contiguous=True)


def maximal_sequences(seqs, contiguous: bool = False) -> list:
    """The sequences not contained in another one (as contiguous blocks if `contiguous`, else as element sets),
    without duplicates, longest first."""
    uniq = sorted({tuple(s) for s in seqs if len(s) > 0}, key=lambda s: (-len(s), repr(s)))
    kept, kept_sets = [], []
    by_elem = defaultdict(list)
    for s in uniq:
        sset = set(s)
        cands = by_elem.get(s[0], ())
        if contiguous:
            contained = any(_is_block(s, kept[j]) for j in cands)
        else:
            contained = any(len(sset) <= len(kept_sets[j]) and sset <= kept_sets[j] for j in cands)
        if contained:
            continue
        kept.append(s)
        kept_sets.append(sset)
        for e in sset:
            by_elem[e].append(len(kept) - 1)
    return [list(s) for s in kept]


def _is_block(P, Q) -> bool:
    n = len(P)
    for i in range(len(Q) - n + 1):
        if Q[i] == P[0] and tuple(Q[i:i + n]) == tuple(P):
            return True
    return False


# ===================================================================================================== extension
class Extender:
    """
    Extends lists of edges of the stDAG `D` (in path order, possibly with gaps) by the edges that every s-t path of
    `D` containing them must contain: the edge dominators of the first node (from `D.source`), the edge
    post-dominators of the last node (to `D.sink`), and, in every gap (x, y), the edges on all x-y paths. The
    dominators are computed with networkx (`networkx.immediate_dominators`) on the node-split graph: globally once
    (`dominators.ArcDominance`), and for every gap on the node-split graph of its interval (nodes reachable from x and
    reaching y), cached by (x, y).
    """

    def __init__(self, D):
        from flowpaths.utils import dominators
        self.D = D
        self.dom = dominators.ArcDominance(D)
        self.pos = {v: i for i, v in enumerate(nx.topological_sort(D))}
        self._gap_cache = {}
        self.gaps_computed = 0

    def _reaches(self, x, y) -> bool:
        return y in self.D.reachable_nodes_from[x]

    def gap_edges(self, x, y) -> list:
        """The edges on every x-y path of D (in path order), or None if y is not reachable from x."""
        key = (x, y)
        if key in self._gap_cache:
            return self._gap_cache[key]
        D = self.D
        if not self._reaches(x, y):
            self._gap_cache[key] = None
            return None
        nodes = D.reachable_nodes_from[x] & D.nodes_reaching[y]
        S = nx.DiGraph()
        S.add_node(x)
        for u in nodes:
            for v in D.successors(u):
                if v in nodes:
                    e = ("__edge__", u, v)
                    S.add_edge(u, e)
                    S.add_edge(e, v)
        idom = nx.immediate_dominators(S, x)
        out = []
        d = idom.get(y, x)
        while d != x:
            if isinstance(d, tuple) and len(d) == 3 and d[0] == "__edge__":
                out.append((d[1], d[2]))
            d = idom[d]
        out.reverse()
        self._gap_cache[key] = out
        self.gaps_computed += 1
        return out

    def order(self, item):
        """The edges of `item` in path order (by the topological position of their tails), without duplicates, or
        None if they are not on one path of D."""
        edges = sorted({tuple(e) for e in item}, key=lambda e: (self.pos[e[0]], self.pos[e[1]]))
        for a, b in zip(edges[:-1], edges[1:]):
            if a[1] != b[0] and not self._reaches(a[1], b[0]):
                return None
        return edges

    def extend(self, item) -> list:
        """The extension of `item` (a list of edges of D on one path); `item` itself if it is not on one path."""
        edges = self.order(item)
        if not edges:
            return list(item)
        out = self.dom.s_dominators_of_node(edges[0][0])[::-1]
        for j, e in enumerate(edges):
            if j > 0 and edges[j - 1][1] != e[0]:
                out += self.gap_edges(edges[j - 1][1], e[0])
            out.append(e)
        out += self.dom.t_dominators_of_node(edges[-1][1])
        seen, result = set(), []
        for e in out:
            if e not in seen:
                seen.add(e)
                result.append(e)
        return result


def extend_lists(D, lists: list, extender: Extender = None, stats: dict = None) -> list:
    """Extends every list (see `Extender`), then removes the lists contained (as edge sets) in other lists."""
    stats = stats if stats is not None else {}
    ext = extender or Extender(D)
    grown, added = 0, 0
    extended = []
    for L in lists:
        X = ext.extend(L)
        if len(X) > len(set(map(tuple, L))):
            grown += 1
            added += len(X) - len(set(map(tuple, L)))
        extended.append(X)
    result = maximal_sequences(extended, contiguous=False)
    stats["extended"] = grown
    stats["added_edges"] = added
    stats["removed_contained"] = len(lists) - len(result)
    return result


# ===================================================================================================== model hooks
def init_options(model, optimization_options: dict):
    """Reads the options of this module into the model (an `AbstractPathModelDAG`)."""
    cls = type(model)
    # (literal keys: tests/test_optimization_options.py checks that every registered key is read)
    model.optimize_with_k_cover_safety = optimization_options.get(
        "optimize_with_k_cover_safety", getattr(cls, K_COVER_SAFETY, DEFAULT_K_COVER_SAFETY))
    model.k_cover_safety_time_limit = optimization_options.get(
        "k_cover_safety_time_limit", getattr(cls, K_COVER_SAFETY_TIME_LIMIT, DEFAULT_K_COVER_SAFETY_TIME_LIMIT))
    model.k_cover_safety_max_arcs = optimization_options.get(
        "k_cover_safety_max_arcs", getattr(cls, K_COVER_SAFETY_MAX_ARCS, DEFAULT_K_COVER_SAFETY_MAX_ARCS))
    model.optimize_with_safe_lists_extension = optimization_options.get(
        "optimize_with_safe_lists_extension", getattr(cls, EXTENSION, DEFAULT_EXTENSION))
    model.optimize_with_cover_safety = optimization_options.get(
        "optimize_with_cover_safety", getattr(cls, COVER_SAFETY, DEFAULT_COVER_SAFETY))
    model.cover_safety_time_limit = optimization_options.get(
        "cover_safety_time_limit", getattr(cls, COVER_SAFETY_TIME_LIMIT, DEFAULT_COVER_SAFETY_TIME_LIMIT))
    model.cover_safety_gate = optimization_options.get(
        "cover_safety_gate", getattr(cls, COVER_SAFETY_GATE, DEFAULT_COVER_SAFETY_GATE))
    model.cover_safety_engine = optimization_options.get(
        "cover_safety_engine", getattr(cls, COVER_SAFETY_ENGINE, DEFAULT_COVER_SAFETY_ENGINE))
    if model.cover_safety_engine not in COVER_SAFETY_ENGINES:
        raise ValueError(f"cover_safety_engine must be one of {COVER_SAFETY_ENGINES}, not {model.cover_safety_engine!r}")
    # The k-dependent part of the pool (None: nothing added by this module), part of model._safety_cache_key()
    model._safety_producers_key = None
    model._k_cover_safe_lists = []


def cover_family(model) -> tuple:
    """
    `(required, allowed, family)` for the k-cover safety of `model`, or a string with the reason why it does not apply.
    `required` = the trusted edges of the model graph (every considered solution covers them); `allowed` = the edges
    the paths of the family can use; `family` describes the paths ("positive-weight paths" for the models with exact
    flow edges (kFlowDecomp): they avoid the exact edges with flow 0; "all k layers" otherwise).
    """
    if getattr(model, "given_weights", None) is not None:
        return "the path weights are given (the layers are not interchangeable)"
    required = getattr(model, "_trusted_edges_for_safety_model", None)
    if not required:
        return "no trusted edges"
    D = model.G_model
    exact_hook = getattr(model, "_exact_flow_edges", None)
    exact = exact_hook() if exact_hook is not None else None
    if exact:
        allowed = {e for e in D.edges() if 0 not in model._model_edge_exact_flow_values(e)}
        missing = [e for e in required if e not in allowed]
        if missing:
            return "a trusted edge is exact with flow 0"
        return set(required), allowed, "positive-weight paths"
    return set(required), set(D.edges()), "all k layers"


def k_cover_safe_lists(model, deadline: float = None) -> list:
    """
    The k-cover safe lists of `model` (see the module docstring): lists of edges of the model graph with at least two
    required edges, each in one path of every considered solution. Records `k_cover_safety_*` statistics.
    """
    stats = model.solve_statistics
    start = time.perf_counter()
    family = cover_family(model)
    if isinstance(family, str):
        stats["k_cover_safety_status"] = "skipped: " + family
        return []
    required, allowed, kind = family
    try:
        H = CoverGraph(model.G_model, required, allowed, max_arcs=model.k_cover_safety_max_arcs)
    except OverflowError as err:
        stats["k_cover_safety_status"] = f"skipped: {err}"
        stats["k_cover_safety_time"] = time.perf_counter() - start
        return []
    run = {}
    status, paths = cover_safe_paths(H, model.k, deadline=deadline, stats=run)
    lists = []
    for P in paths:
        L = [H.required[v - 2] for v in P if v >= 2]
        if len(L) >= 2:
            lists.append(L)
    stats["k_cover_safety_status"] = status
    stats["k_cover_safety_family"] = kind
    stats["k_cover_safety_width"] = run.get("width")
    stats["k_cover_safety_arcs"] = H.num_arcs
    stats["k_cover_safety_tests"] = run.get("tests", 0)
    stats["k_cover_safety_lists"] = len(lists)
    stats["k_cover_safety_time"] = time.perf_counter() - start
    if status == "infeasible":
        logger.info(f"{__name__}: k-cover safety: no {model.k} paths cover the required edges (width {run.get('width')})")
    return lists


def _full_coverage_constraints(model) -> list:
    """The subpath constraints that every solution contains entirely (coverage 1), as lists of model-graph edges."""
    from flowpaths.utils import subpathused
    # (partially used constraints may be left out by a solution, see flowpaths/utils/subpathused.py)
    if len(model.subpath_constraints) == 0 or not subpathused.constraints_hold_entirely(model):
        return []
    return [list(R) for R in model._get_input_subpath_constraints_model() if len(R) > 0]


def _cover_solver_options(model, time_limit: float) -> dict:
    options = dict(model.solver_options or {})
    options["time_limit"] = max(0.01, time_limit)
    return options


def _contiguous_items(model, lists: list) -> list:
    """The contiguous blocks of the lists (of model-graph edges), without the source/sink edges of the model graph: the
    items of the minimum-flow engine (a gapped list lies in a path of every solution, so does each of its blocks)."""
    D = model.G_model
    edges = {e for e in D.edges() if e[0] != D.source and e[1] != D.sink}
    blocks = []
    for L in lists:
        blocks += constrainedcovers.contiguous_blocks(L, edges)
    return blocks


def _constrained_width(model, constraints: list):
    """The minimum number of s-t paths of the model graph covering the trusted edges and containing the contiguous
    blocks of the constraints (one minimum flow; k-independent, cached across k)."""
    trusted = list(model._trusted_edges_for_safety_model or [])
    items = _contiguous_items(model, constraints)
    key = ("constrained_width", model.contraction.method, frozenset(trusted), tuple(tuple(map(tuple, R)) for R in items))
    return preprocessingcache.cached(
        model._preprocessing_cache, key,
        lambda: constrainedcovers.edge_constrained_width(model.G_model, trusted, items), anchor=model.G)


def constrained_cover_feasible(model, j: int, constraints: list, time_limit: float):
    """
    Whether some j s-t paths of the model graph cover the trusted edges and contain every constraint: True, False, or
    None (time limit). Engine "flow": j >= the constrained width (one minimum flow, cached across k); engine "ilp": the
    0/1 model R_structural(j) of `flowpaths.research.CoverSafety` (first solution only; cached across k).
    """
    if j <= 0:
        return False
    if model.cover_safety_engine == "flow":
        width = _constrained_width(model, constraints)
        return width is not None and j >= width
    from flowpaths.research.coversafety import CoverSafety
    from flowpaths.research.givenweightssafety import (_clear_objective, _set_time_limit, _set_solution_limit,
                                                       _has_solution, _INFEASIBLE_STATUSES)
    trusted = list(model._trusted_edges_for_safety_model or [])

    def compute():
        cs = CoverSafety(model.G_model, j, trusted_edges=trusted, subpath_constraints=constraints,
                         solver_options=_cover_solver_options(model, time_limit), time_limit=time_limit)
        cs._build()
        if cs.stats.get("antichain_exceeds_k"):
            return False
        S = cs.solver
        _clear_objective(S)
        _set_time_limit(S, time_limit)
        _set_solution_limit(S, 1)
        S.optimize()
        if S.get_model_status() in _INFEASIBLE_STATUSES:
            return False
        return True if _has_solution(S) else None

    key = ("constrained_cover_feasible", j, model.contraction.method, frozenset(trusted),
           tuple(tuple(map(tuple, R)) for R in constraints))
    result = preprocessingcache.cached(model._preprocessing_cache, key, compute, anchor=model.G)
    return result


def _flow_cover_safe_paths(model, k: int, constraints: list, known_lists: list, budget: float):
    """
    Engine "flow" of `constrained_cover_safe_lists`: the maximal safe paths for the covers of the trusted edges by at
    most k s-t paths of the model graph that contain every constraint and every known safe list, as items (their
    contiguous blocks; `constrainedcovers.edge_cover_safe_paths`, no solver). Every solution of the model is such a
    cover, so these paths are safe; the gapped lists are split into blocks, which only removes information (sound).
    Returns `(status, new safe paths)`, the new ones being those not contained in a known block.
    """
    trusted = list(model._trusted_edges_for_safety_model or [])
    known_blocks = _contiguous_items(model, known_lists)
    items = _contiguous_items(model, constraints) + known_blocks
    deadline = time.perf_counter() + budget
    paths, st = constrainedcovers.edge_cover_safe_paths(model.G_model, k, trusted, items, return_stats=True,
                                                        deadline=deadline)
    model.solve_statistics["cover_safety_tests"] = int(st.get("tests", 0))
    if paths is None:
        return "infeasible", []
    known = [tuple(map(tuple, B)) for B in known_blocks]
    new = [list(P) for P in paths if not any(constrainedcovers.is_subpath(P, B) for B in known)]
    return st["status"], new


def constrained_cover_safe_lists(model, known_lists: list, budget: float) -> list:
    """
    The safe paths of R_struct(k) (covers of the trusted edges by at most k s-t paths containing every subpath
    constraint with full coverage, with the known safe lists `known_lists`) that are not known yet, as lists of
    model-graph edges; k-dependent. Engine `cover_safety_engine = "flow"` (default): the known lists are items of the
    covers (`_flow_cover_safe_paths`, minimum flows, polynomial); `"ilp"`: `flowpaths.research.CoverSafety` (group tests
    on a 0/1 k-layer ILP, the known lists fixed to distinct layers). With `cover_safety_gate` (default), only when
    (number of constraints) / k >= COVER_SAFETY_MIN_RATIO and k is the constrained width (k - 1 paths are not enough;
    see `constrained_cover_feasible`, cached across k). Records `cover_safety_*` statistics.
    """
    stats = model.solve_statistics
    start = time.perf_counter()

    def skip(reason):
        stats["cover_safety_status"] = "skipped: " + reason
        stats["cover_safety_time"] = time.perf_counter() - start
        return []

    if getattr(model, "given_weights", None) is not None:
        return skip("the path weights are given")
    if model.optimize_with_safety_as_subpath_constraints:
        return skip("not combined with optimize_with_safety_as_subpath_constraints")
    constraints = _full_coverage_constraints(model)
    if not constraints:
        return skip("no subpath constraints with full coverage")
    k = model.k
    if model.cover_safety_gate:
        ratio = len(constraints) / max(1, k)
        if ratio < COVER_SAFETY_MIN_RATIO:
            return skip(f"constraints / k = {ratio:.2f} < {COVER_SAFETY_MIN_RATIO}")
        below = constrained_cover_feasible(model, k - 1, constraints, max(0.01, budget - (time.perf_counter() - start)))
        if below is None:
            return skip("time limit (k - 1 check)")
        if below:
            return skip("k > the constrained width")
    remaining = budget - (time.perf_counter() - start)
    if remaining <= 0.05:
        return skip("time limit")
    if model.cover_safety_engine == "flow":
        status, new = _flow_cover_safe_paths(model, k, constraints, known_lists, remaining)
        stats["cover_safety_engine"] = "flow"
    else:
        from flowpaths.research.coversafety import CoverSafety
        trusted = list(model._trusted_edges_for_safety_model or [])
        engine = CoverSafety(model.G_model, k, trusted_edges=trusted, subpath_constraints=constraints,
                             known_safe_lists=known_lists, solver_options=_cover_solver_options(model, remaining),
                             time_limit=remaining)
        engine.compute()
        status = engine.status
        new = [list(P) for P in (engine.new_safe_paths or []) if len(P) > 0]
        stats["cover_safety_engine"] = "ilp"
        stats["cover_safety_ilp_calls"] = engine.stats.get("ilp_calls", 0)
    stats["cover_safety_status"] = status
    stats["cover_safety_time"] = time.perf_counter() - start
    stats["cover_safety_lists"] = len(new)
    if status == "infeasible":
        logger.info(f"{__name__}: cover safety: no {k} paths cover the trusted edges and the subpath constraints")
    return new


def _extender(model) -> Extender:
    return preprocessingcache.cached(
        model._preprocessing_cache, ("safe_lists_extender", model.contraction.method), lambda: Extender(model.G_model),
        anchor=model.G)


def apply(model, pool: list) -> list:
    """
    The hook of `AbstractPathModelDAG._compute_safe_lists()`: returns the pool with the k-cover safe lists added (if
    `optimize_with_k_cover_safety`) and every list extended, the contained ones removed (if
    `optimize_with_safe_lists_extension`). The extension of the k-independent pool is cached across k; the k-cover safe
    lists never are. Sets `model._safety_producers_key` (part of `model._safety_cache_key()`).
    """
    model._safety_producers_key = None
    model._k_cover_safe_lists = []
    kcover = bool(model.optimize_with_k_cover_safety)
    extension = bool(model.optimize_with_safe_lists_extension)
    ccover = bool(getattr(model, "optimize_with_cover_safety", False))
    if not (kcover or extension or ccover):
        return pool
    stats = model.solve_statistics
    start = time.perf_counter()
    k_lists = []
    if kcover:
        limit = model.k_cover_safety_time_limit
        k_lists = k_cover_safe_lists(model, deadline=None if limit is None else start + limit)
    if ccover:
        # R_struct(k) with the subpath constraints (engine "flow": minimum flows; "ilp": research/cover-safety), within
        # at most a quarter of the model's time limit; its lists are k-dependent like the k-cover lists
        budget = model.cover_safety_time_limit
        model_time_limit = (model.solver_options or {}).get("time_limit", float("inf"))
        if model_time_limit != float("inf"):
            budget = min(budget, 0.25 * model_time_limit)
        cc_lists = constrained_cover_safe_lists(model, list(pool) + [list(L) for L in k_lists], budget)
        if cc_lists:
            stats["optimizations_applied"].add(COVER_SAFETY)
        k_lists = list(k_lists) + cc_lists
        # the time it takes is subtracted from the solver's time limit (as for R_agg)
        if getattr(model, "solver", None) is not None and model_time_limit != float("inf"):
            model.solver.set_time_limit(max(0.1, model_time_limit - (time.perf_counter() - start)))
    kdep = kcover or ccover
    result = list(pool) + [list(L) for L in k_lists]
    independent_keys = {frozenset(map(tuple, L)) for L in pool}
    if extension:
        t0 = time.perf_counter()
        try:
            ext = _extender(model)
        except ValueError as err:  # a node not on an s-t path
            stats["safe_lists_extension_status"] = f"skipped: {err}"
            ext = None
        if ext is not None:
            ext_stats = {}
            base = preprocessingcache.cached(
                model._preprocessing_cache, ("safe_lists_extension", model._safety_cache_key()),
                lambda: (extend_lists(model.G_model, pool, ext, ext_stats), dict(ext_stats)), anchor=model.G)
            base_lists, base_stats = base
            k_ext = [ext.extend(L) for L in k_lists]
            result = maximal_sequences([list(L) for L in base_lists] + k_ext, contiguous=False)
            independent_keys = {frozenset(map(tuple, L)) for L in base_lists}
            stats["safe_lists_extension_status"] = "done"
            stats["safe_lists_extension_extended"] = base_stats.get("extended", 0) + sum(
                1 for L, X in zip(k_lists, k_ext) if len(X) > len(L))
            stats["safe_lists_extension_added_edges"] = base_stats.get("added_edges", 0) + sum(
                len(X) - len(L) for L, X in zip(k_lists, k_ext))
            stats["safe_lists_extension_removed"] = len(pool) + len(k_lists) - len(result)
            if stats["safe_lists_extension_added_edges"] > 0:
                stats["optimizations_applied"].add(EXTENSION)
        stats["safe_lists_extension_time"] = time.perf_counter() - t0
    # the k-cover lists that survive (possibly extended) are the k-dependent part of the pool
    k_dependent = [L for L in result if frozenset(map(tuple, L)) not in independent_keys] if kdep else []
    if kdep:
        model._k_cover_safe_lists = [list(L) for L in k_lists]
        stats["k_cover_safety_new_lists"] = len(k_dependent)
        if k_dependent and kcover:
            stats["optimizations_applied"].add(K_COVER_SAFETY)
    model._safety_producers_key = (kcover, extension, ccover, tuple(tuple(map(tuple, L)) for L in k_dependent))
    model._k_dependent_safe_lists = {frozenset(map(tuple, L)) for L in k_dependent}
    stats["safety_producers_time"] = time.perf_counter() - start
    stats["safe_lists_pool_size"] = len(result)
    return result


def guard_lower_bound(model, bound: int, fixed: list = None) -> int:
    """
    The safe-lists lower bound with k-dependent lists in the pool: they lie in a path of every solution *with k
    paths* only, so `bound` > k proves only that k is infeasible; the bound is then max(k + 1, the number of
    k-independent lists among the pairwise-incompatible `fixed` ones).
    """
    k_dependent = getattr(model, "_k_dependent_safe_lists", None)
    if not k_dependent or bound <= model.k:
        return bound
    independent = sum(1 for L in (fixed or []) if frozenset(map(tuple, L)) not in k_dependent)
    return max(model.k + 1, independent)

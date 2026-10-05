"""
Minimum path covers with subpath constraints, and the safe paths of the covers with at most k paths, in polynomial
time (one minimum flow per question, no solver).

**Setting (vertex version).** `H` is a DAG with a unique source `s` and a unique sink `t`; an *item* is a path of `H`
(a tuple of vertices: a single vertex is a vertex to cover, a longer tuple a subpath constraint). A *cover* is a set of
s-t paths of `H` such that every item is a contiguous subpath of some path of the cover. Special cases: the minimum
path cover with subpath constraints (MPC-SC) of Rizzi, Tomescu and Maekinen (BMC Bioinformatics 15(S9):S5, 2014;
vertices, edges and paths to cover, paths anywhere via a super source/sink, `add_super_source_sink`), and the
constrained path covers of Caceres et al. (IEEE/ACM TCBB 2022). The *edge version* on an stDAG (required edges,
optional edges and edge-path constraints) is reduced to it through the line graph (`edge_instance`,
`edge_min_cover`, `edge_constrained_width`, `edge_cover_safe_paths`).

**Results used** (proved in the notes of the flowpaths paper, "MPC with subpath constraints"; checked against brute
force on 32,000 random instances and against the ILPs of flowpaths):

1. After removing the items contained in another item, "X and Y lie on a common path, and X starts before Y" is a
   strict partial order on the items. So the minimum size of a cover is the minimum number of chains (Dilworth), i.e.
   the maximum number of pairwise-incompatible items: no merging of overlapping constraints is needed (unlike RTM's
   reduction).
2. (Theorem 2) Vertex-split H, one lower-bound-1 arc per item, and an *overlap arc* out(X) -> in(Y) for every pair of
   items such that a nonempty suffix of X is a proper prefix of Y. A minimum flow satisfying the lower bounds is a
   minimum cover (`CoverInstance.min_cover`, `min_cover`).
3. (Theorems 3, 4) Safety: if x_1..x_{p-1} is safe for the covers with at most ell paths, then P = x_1..x_p is safe iff
   the network built as in 2. on the product of H with the automaton "the path does not contain P" (the lifts of the
   items; two lifts with the same last copy merged into one gadget), with the extra item x_1..x_{p-1}, has no flow of
   value <= ell. A two-finger scan over a minimum cover gives all maximal safe paths with at most 2*ell*|V| tests
   (`CoverInstance.safe_paths`, `safe_paths`).

Contiguity is essential: with *gapped* constraints (pairs of vertices or edges) the minimum cover is NP-hard (RTM,
Theorem 4) and safety is coNP-hard; `edge_instance` raises `ValueError` for them, and the models keep their ILPs.

Used by `MinPathCover` / `kPathCover` (`optimize_with_min_flow_cover`), by the constrained-width lower bound of
`MinFlowDecomp` (`use_constrained_width_lowerbound`) and by the safe paths of R_structural(k)
(`optimize_with_cover_safety`, `flowpaths/utils/safetyproducers.py`). The research module
`flowpaths.research.mpcsc` re-exports this module and adds the reference implementations (RTM's reduction, the
Dilworth/Fulkerson algorithm, brute force).

Internal checks raise `TheoryError` if an invariant of the proofs fails (never observed).
"""

import time
from collections import defaultdict, deque

import networkx as nx


class TheoryError(AssertionError):
    """Raised when an invariant proved in notes/23 is violated (would indicate a bug in the theory or the code)."""


# ================================================================================================== items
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


def normalize_items(H, items) -> list:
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
        if any(pos + len(X) <= len(kept[i]) and kept[i][pos:pos + len(X)] == X for (i, pos) in occ.get(X[0], ())):
            continue
        idx = len(kept)
        kept.append(X)
        for pos, v in enumerate(X):
            occ[v].append((idx, pos))
    return kept


def _occurrences(items):
    occ = defaultdict(list)
    for i, X in enumerate(items):
        for pos, v in enumerate(X):
            occ[v].append((i, pos))
    return occ


def _overlap_pairs(items, occ=None):
    """{i: [(j, L)]}: the last L >= 1 vertices of items[i] are the first L of items[j] (items pairwise non-nested)."""
    occ = occ if occ is not None else _occurrences(items)
    out = defaultdict(list)
    for j, Y in enumerate(items):
        if len(Y) < 2:
            continue
        for (i, pos) in occ.get(Y[0], ()):
            if i == j:
                continue
            X = items[i]
            L = len(X) - pos
            if L < len(Y) and X[pos:] == Y[:L]:
                out[i].append((j, L))
    return out


def add_super_source_sink(H, S=None, T=None, s=("__s__",), t=("__t__",)):
    """Copy of H with a new source s -> S and a new sink T -> t (default: S = sources, T = sinks)."""
    H2 = nx.DiGraph()
    H2.add_nodes_from(H.nodes())
    H2.add_edges_from(H.edges())
    S = [v for v in H.nodes() if H.in_degree(v) == 0] if S is None else list(S)
    T = [v for v in H.nodes() if H.out_degree(v) == 0] if T is None else list(T)
    H2.add_edges_from((s, v) for v in S)
    H2.add_edges_from((v, t) for v in T)
    return H2, s, t



# ================================================================================================== networks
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


def _complete_flow(net, flow, src, snk):
    """Adds one unit through every lower-bound arc not yet covered. Returns the added value, or None if infeasible."""
    par_f, par_b = _bfs_trees(net, src, snk)
    added = 0
    for a in range(len(net.tail)):
        if net.lb[a] > flow[a]:
            r = _route_through(net, a, par_f, par_b)
            if r is None:
                return None
            for b in r:
                flow[b] += 1
            added += 1
    return added


def _reduce_flow(net, flow, src, snk, value, target):
    """Decreases the src-snk flow value by unit snk-src residual paths while value > target. Returns the value."""
    N = len(net.out)
    tail, head, lb, out, inn = net.tail, net.head, net.lb, net.out, net.inn
    while value > target:
        par = [-2] * N
        par[snk] = -1
        dq = deque([snk])
        found = False
        while dq and not found:
            u = dq.popleft()
            for a in out[u]:  # increase flow on a (infinite capacity)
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


def _decompose(net, flow, src, snk):
    f = list(flow)
    paths = []
    while True:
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


# ================================================================================================== avoidance automaton
class _Avoid:
    """
    The automaton of the paths not containing P = x_1..x_p (vertices of a DAG are distinct, so the state is the length
    of the current run along P). Copies of a vertex: bit 1 ("on": the path ends with x_1..x_j, 1 <= j <= p-1) or
    bit 0 (off). x_1 has only its on copy (only its off copy... none if p = 1: x_1 is forbidden), x_p only off.
    P = None gives the trivial automaton (no forbidden path).
    """

    __slots__ = ("P", "p", "pos")

    def __init__(self, P=None):
        self.P = tuple(P) if P else None
        self.p = len(P) if P else 0
        self.pos = {v: j + 1 for j, v in enumerate(P)} if P else {}

    def copies(self, v):
        j = self.pos.get(v)
        if j is None:
            return (0,)
        if self.p == 1:
            return ()
        if j == 1:
            return (1,)
        if j <= self.p - 1:
            return (1, 0)
        return (0,)

    def start_states(self, v):
        """Possible copies of v as the first vertex of an item (any history)."""
        return self.copies(v)

    def initial(self, v):
        """Copy of v as the first vertex of an s-t path (no history), or None if forbidden."""
        j = self.pos.get(v)
        if j is None:
            return 0
        if self.p == 1:
            return None
        return 1 if j == 1 else 0

    def step(self, v, b, w):
        jw = self.pos.get(w)
        if jw is None:
            return 0
        if b == 1 and jw == self.pos[v] + 1:
            return None if jw == self.p else 1
        if jw == 1:
            return None if self.p == 1 else 1
        return 0

    def lift(self, X, b0):
        bs = [b0]
        for v, w in zip(X, X[1:]):
            b = self.step(v, bs[-1], w)
            if b is None:
                return None
            bs.append(b)
        return bs


# ================================================================================================== the instance
class CoverInstance:
    """
    A DAG H with unique source s and sink t, and items (paths of H). Builds the networks N (no avoided path) and
    N^P (P avoided) and answers minimum-cover and safety queries.

    Interface:
    - `min_cover()` -> (size, list of s-t paths) or (None, None) if no cover exists;
    - `avoid_min_cover_at_most(P, ell)` -> whether some cover with <= ell paths avoids P, assuming that P[:-1] is
      safe for (H, items, ell) (Theorem 3 of notes/23); for |P| = 1 no assumption;
    - `safe_paths(ell)` -> maximal safe paths (Theorem 4 of notes/23: two-finger scan of a minimum cover).
    """

    def __init__(self, H, s, t, items):
        if not nx.is_directed_acyclic_graph(H):
            raise ValueError("H must be a DAG")
        self.H, self.s, self.t = H, s, t
        self.succ = {v: list(H.successors(v)) for v in H.nodes()}
        self.pred = {v: list(H.predecessors(v)) for v in H.nodes()}
        self.items = normalize_items(H, items)
        self.occ = _occurrences(self.items)
        self.ovl = _overlap_pairs(self.items, self.occ)
        self.by_start = defaultdict(list)
        for i, X in enumerate(self.items):
            self.by_start[X[0]].append(i)
        self.stats = defaultdict(float)
        self._base = None

    # ---------------------------------------------------------------- network construction
    def _network(self, A, extra=None):
        """
        Builds the network for automaton A, with the items (minus those contained in `extra`) and `extra` (the item
        x_1..x_{p-1} on its on copies, or None). Returns a dict, or "safe" if some item has no lift avoiding P.
        """
        H = self.H
        items = self.items
        keep = list(range(len(items)))
        extra_idx = None
        all_items = list(items)
        # The items with a vertex of P: only they (and their unions) have non-trivial lifts; every other item has the
        # single lift on the copies 0 (the automaton stays in state 0 outside P)
        touching = set()
        for v in (A.P or ()):
            for (i, _p) in self.occ.get(v, ()):
                touching.add(i)
        if extra is not None:
            C = tuple(extra)
            inside = lambda X: is_subpath(X, C)
            covered_by_item = any(is_subpath(C, items[i]) for (i, _p) in self.occ.get(C[0], ()))
            if not covered_by_item:  # (if C lies in an item, no other item lies in C: items are non-nested)
                keep = [i for i in keep if not (i in touching and inside(items[i]))]
                extra_idx = len(all_items)
                all_items.append(C)
                keep.append(extra_idx)
                touching.add(extra_idx)
        keep_set = set(keep)
        # lifts
        entries, exitbit = {}, {}
        for i in keep:
            if i not in touching:
                entries[i] = [0]
                exitbit[i] = 0
                continue
            X = all_items[i]
            ent, ends = [], set()
            for b0 in A.start_states(X[0]):
                bs = A.lift(X, b0)
                if bs is not None:
                    ent.append(b0)
                    ends.add(bs[-1])
            if not ent:
                return "safe"
            if len(ends) > 1:
                raise TheoryError(f"item {X} has two lifts with different last copies but is not inside x_1..x_(p-1)")
            entries[i] = ent
            exitbit[i] = ends.pop()
        net = _Net()
        vin, vout = {}, {}
        for v in H.nodes():
            for b in A.copies(v):
                vin[(v, b)] = net.node(("v-", v, b))
                vout[(v, b)] = net.node(("v+", v, b))
                net.arc(vin[(v, b)], vout[(v, b)], 0)
        for v in H.nodes():
            for b in A.copies(v):
                for w in self.succ[v]:
                    c = A.step(v, b, w)
                    if c is not None:
                        net.arc(vout[(v, b)], vin[(w, c)])
        gin, gout = {}, {}
        for i in keep:
            X = all_items[i]
            if len(X) == 1:
                net.arc(vin[(X[0], entries[i][0])], vout[(X[0], entries[i][0])], 1)
                continue
            gin[i] = net.node(("in", i))
            gout[i] = net.node(("out", i))
            for b0 in entries[i]:
                net.arc(vin[(X[0], b0)], gin[i])
            net.arc(gin[i], gout[i], 1)
            net.arc(gout[i], vout[(X[-1], exitbit[i])])
        # overlap arcs
        pairs = [(i, j, L) for i in keep for (j, L) in self.ovl.get(i, ()) if j in keep_set]
        if extra_idx is not None:
            C = all_items[extra_idx]
            for (j, pos) in self.occ.get(C[0], ()):  # X -> C
                if j in keep_set:
                    X = items[j]
                    L = len(X) - pos
                    if 1 <= L < len(C) and X[pos:] == C[:L] and len(X) > 1:
                        pairs.append((j, extra_idx, L))
            for pos in range(len(C)):  # C -> Y
                for j in self.by_start.get(C[pos], ()):
                    if j in keep_set:
                        Y = items[j]
                        L = len(C) - pos
                        if L < len(Y) and C[pos:] == Y[:L]:
                            pairs.append((extra_idx, j, L))
        n_ovl = 0
        for (i, j, L) in pairs:
            X, Y = all_items[i], all_items[j]
            if len(X) < 2 or len(Y) < 2:
                continue
            if i not in touching and j not in touching:  # (X ∪ Y has no vertex of P: its lift is on the copies 0)
                net.arc(gout[i], gin[j])
                n_ovl += 1
                continue
            ok = [A.lift(X + Y[L:], b0) is not None for b0 in entries[i]]
            if any(ok) != all(ok):
                raise TheoryError("overlap validity depends on the entry copy")
            if all(ok):
                net.arc(gout[i], gin[j])
                n_ovl += 1
        b_s = A.initial(self.s)
        if b_s is None or (self.t in A.pos and A.p == 1):
            return "safe"
        src = vin[(self.s, b_s)]
        snk = vout[(self.t, 0)]
        return dict(net=net, A=A, items=all_items, keep=keep, entries=entries, exitbit=exitbit, vin=vin,
                    vout=vout, gin=gin, gout=gout, src=src, snk=snk, n_ovl=n_ovl,
                    by_start=self._by_start_of(all_items, keep))

    @staticmethod
    def _by_start_of(all_items, keep):
        d = defaultdict(list)
        for i in keep:
            if len(all_items[i]) > 1:
                d[all_items[i][0]].append(i)
        return d

    # ---------------------------------------------------------------- encoding / decoding
    def _encode(self, nw, W):
        """Arcs of the network path that follows the s-t path W of H through the gadgets of all items inside W."""
        A, net = nw["A"], nw["net"]
        b0 = A.initial(W[0])
        bs = A.lift(W, b0) if b0 is not None else None
        if bs is None:
            return None
        items = nw["items"]
        found = []
        for pos, v in enumerate(W):
            for i in nw["by_start"].get(v, ()):
                X = items[i]
                if tuple(W[pos:pos + len(X)]) == X:
                    found.append((pos, i))
        found.sort()
        arc_of = net.arc_of
        vin, vout, gin, gout = nw["vin"], nw["vout"], nw["gin"], nw["gout"]
        arcs = []
        k = 0
        i = 0
        last = len(W) - 1
        try:
            while True:
                if k < len(found) and found[k][0] == i:
                    pos, x = found[k]
                    k += 1
                    arcs.append(arc_of[(vin[(W[i], bs[i])], gin[x])])
                    arcs.append(arc_of[(gin[x], gout[x])])
                    end = pos + len(items[x]) - 1
                    while k < len(found) and found[k][0] <= end:
                        pos2, y = found[k]
                        k += 1
                        arcs.append(arc_of[(gout[x], gin[y])])
                        arcs.append(arc_of[(gin[y], gout[y])])
                        x, end = y, pos2 + len(items[y]) - 1
                    arcs.append(arc_of[(gout[x], vout[(W[end], bs[end])])])
                    i = end
                else:
                    arcs.append(arc_of[(vin[(W[i], bs[i])], vout[(W[i], bs[i])])])
                if i == last:
                    break
                arcs.append(arc_of[(vout[(W[i], bs[i])], vin[(W[i + 1], bs[i + 1])])])
                i += 1
        except KeyError as e:
            raise TheoryError(f"encoding of a P-avoiding path failed: missing arc {e}")
        return arcs

    def _decode(self, nw, arcs):
        net, items = nw["net"], nw["items"]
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

    # ---------------------------------------------------------------- minimum cover
    def min_cover(self):
        """(size, paths) of a minimum cover, or (None, None) if there is none."""
        if self._base is not None:
            return self._base
        t0 = time.perf_counter()
        nw = self._network(_Avoid(None))
        if nw == "safe":  # cannot happen without an avoided path
            raise TheoryError("base network")
        net = nw["net"]
        flow = [0] * len(net.tail)
        added = _complete_flow(net, flow, nw["src"], nw["snk"])
        if added is None:
            self._base = (None, None)
            return self._base
        value = _reduce_flow(net, flow, nw["src"], nw["snk"], added, 0)
        paths = [self._decode(nw, arcs) for arcs in _decompose(net, flow, nw["src"], nw["snk"])]
        if len(paths) != value:
            raise TheoryError("decomposition size")
        self._base = (value, paths)
        self.stats["min_cover_time"] += time.perf_counter() - t0
        return self._base

    # ---------------------------------------------------------------- safety
    def avoid_min_cover_at_most(self, P, ell, base_paths=None):
        """
        Whether some cover with at most ell paths avoids P (no path contains P). Assumes that P[:-1] is safe when
        |P| >= 2 (otherwise the answer may be wrong). Returns True (P unsafe) / False (P safe).
        """
        P = tuple(P)
        A = _Avoid(P)
        extra = P[:-1] if len(P) >= 2 else None
        t0 = time.perf_counter()
        nw = self._network(A, extra)
        self.stats["build_time"] += time.perf_counter() - t0
        self.stats["tests"] += 1
        if nw == "safe":
            self.stats["tests_trivial"] += 1
            return False
        t0 = time.perf_counter()
        net, src, snk = nw["net"], nw["src"], nw["snk"]
        flow = [0] * len(net.tail)
        value = 0
        if base_paths is None:
            base_paths = self.min_cover()[1] or []
        pieces = []
        p = len(P)
        for W in base_paths:
            if not is_subpath(P, W):
                pieces.append(W)
                continue
            i = W.index(P[0])
            j = i + p - 1
            # p >= 2: W[..x_{p-1}] completed to t, and W[x_p..] completed from s; p = 1: the parts around x_1
            left, right = (W[:j], W[j:]) if p >= 2 else (W[:i], W[i + 1:])
            for part, at_end in ((left, True), (right, False)):
                if part:
                    Wc = self._complete_path(A, part, at_end)
                    if Wc is not None:
                        pieces.append(Wc)
        for W in pieces:
            arcs = self._encode(nw, W)
            if arcs is None:
                raise TheoryError("piece does not avoid P")
            for a in arcs:
                flow[a] += 1
            value += 1
        added = _complete_flow(net, flow, src, snk)
        if added is None:
            self.stats["flow_time"] += time.perf_counter() - t0
            self.stats["tests_infeasible"] += 1
            return False
        value += added
        self.stats["initial_excess"] += max(0, value - ell)
        value = _reduce_flow(net, flow, src, snk, value, ell)
        self.stats["flow_time"] += time.perf_counter() - t0
        return value <= ell

    def _complete_path(self, A, part, at_end):
        """
        Completes a P-avoiding prefix (at_end=True: append a route to t) or suffix (prepend a route from s) of an s-t
        path of H to a P-avoiding s-t path, by BFS on the copies. None if impossible.
        """
        H = self.H
        if at_end:
            b0 = A.initial(part[0])
            bs = A.lift(part, b0) if b0 is not None else None
            if bs is None:
                return None
            start = (part[-1], bs[-1])
            par = {start: None}
            dq = deque([start])
            goal = None
            while dq:
                v, b = dq.popleft()
                if v == self.t:
                    goal = (v, b)
                    break
                for w in self.succ[v]:
                    c = A.step(v, b, w)
                    if c is not None and (w, c) not in par:
                        par[(w, c)] = (v, b)
                        dq.append((w, c))
            if goal is None:
                return None
            route = []
            x = goal
            while x != start:
                route.append(x[0])
                x = par[x]
            return tuple(part) + tuple(reversed(route))
        # prepend a route from s to part[0] reaching it in a copy from which part is a valid lift
        first = part[0]
        b_s = A.initial(self.s)
        if b_s is None:
            return None
        par = {(self.s, b_s): None}
        dq = deque([(self.s, b_s)])
        while dq:
            v, b = dq.popleft()
            if v == first and A.lift(part, b) is not None:
                route = []
                x = (v, b)
                while x is not None:
                    route.append(x[0])
                    x = par[x]
                return tuple(reversed(route)) + tuple(part[1:])
            for w in self.succ[v]:
                c = A.step(v, b, w)
                if c is not None and (w, c) not in par:
                    par[(w, c)] = (v, b)
                    dq.append((w, c))
        return None

    def is_safe_extension(self, P, ell):
        """P safe, assuming P[:-1] safe (for |P| >= 2)."""
        return not self.avoid_min_cover_at_most(P, ell)

    def safe_paths(self, ell, report_single_vertices=True, deadline=None):
        """
        Maximal safe paths for the covers with at most ell paths (tuples of vertices of H, including s and t if they
        are on them). Returns None if there is no cover with at most ell paths.

        With `deadline` (a `time.perf_counter()` value), the scan stops when it is reached: the paths reported so far
        (and the current window) are safe, but other safe paths may be missing; `self.stats["timed_out"]` is then 1.
        """
        size, cover = self.min_cover()
        if size is None or size > ell:
            return None
        cache = {}

        def safe(P):
            r = cache.get(P)
            if r is None:
                r = cache[P] = self.is_safe_extension(P, ell)
            return r

        out = []
        timed_out = False
        for Q in cover:
            if timed_out:
                break
            m = len(Q)
            x, y = 0, -1  # window Q[x..y] is safe (empty if y < x)
            while x < m:
                if deadline is not None and time.perf_counter() > deadline:
                    # (sound: every reported window, and the current one, is safe)
                    if y >= x:
                        out.append(Q[x:y + 1])
                    timed_out = True
                    self.stats["timed_out"] = 1
                    break
                if y < x:
                    if safe(Q[x:x + 1]):
                        y = x
                    else:
                        x += 1
                    continue
                if y + 1 < m and safe(Q[x:y + 2]):
                    y += 1
                    continue
                out.append(Q[x:y + 1])
                if y + 1 == m:
                    break
                x += 1
        res = _maximal(out)
        if not report_single_vertices:
            res = [P for P in res if len(P) > 1]
        self.stats["distinct_tests"] = len(cache)
        return res


def _maximal(paths):
    """The distinct nonempty paths not contained (as subpaths) in another one."""
    uniq = sorted(set(tuple(P) for P in paths if len(P) > 0), key=lambda P: (-len(P), repr(P)))
    kept = []
    for P in uniq:
        if not any(len(P) <= len(Q) and is_subpath(P, Q) for Q in kept):
            kept.append(P)
    return kept


def min_cover(H, s, t, items):
    """Minimum cover of the items by s-t paths of the DAG H (result 2 of notes/23). Returns (size, paths)."""
    return CoverInstance(H, s, t, items).min_cover()


def safe_paths(H, s, t, items, ell):
    """Maximal safe paths for the covers of the items with at most ell s-t paths (None if there is no such cover)."""
    return CoverInstance(H, s, t, items).safe_paths(ell)


# ================================================================================================== edge version
def is_contiguous_edge_path(edges) -> bool:
    """Whether the list of edges `edges` (tuples (u, v)) is nonempty and forms a path: the head of every edge is the
    tail of the next one."""
    edges = [tuple(e) for e in edges]
    return len(edges) > 0 and all(a[1] == b[0] for a, b in zip(edges, edges[1:]))


def contiguous_blocks(edges, edge_set=None) -> list:
    """
    The maximal contiguous blocks (lists of consecutive edges forming a path) of the list of edges `edges`, in order,
    keeping only the edges in `edge_set` (if given). If a gapped list (e.g. a safe sequence) lies in a path of every
    solution, so does each of its blocks, so the blocks can be passed as contiguous items (constraints).
    """
    blocks, current = [], []
    for e in edges:
        e = tuple(e)
        if edge_set is not None and e not in edge_set:
            if current:
                blocks.append(current)
            current = []
            continue
        if current and current[-1][1] != e[0]:
            blocks.append(current)
            current = []
        current.append(e)
    if current:
        blocks.append(current)
    return blocks


def edge_instance(D, required_edges=(), constraints=(), allowed_edges=None, source=None, sink=None):
    """
    The line-graph instance of an edge-cover problem on a DAG `D` with a unique source and sink (e.g. an `stDAG`; by
    default `D.source` and `D.sink`). The covers are the sets of source-sink paths of D[allowed_edges] (default: all
    edges) containing every required edge, and every constraint (a list of edges forming a path of D) as a subpath.
    Returns `(L, s*, t*, items)`: the line graph L of D[allowed_edges] with a new source s* and sink t*, and the items
    (one vertex of L per required edge, and the vertex path of L of every constraint).

    Raises `ValueError` if a required edge is not allowed, or if a constraint is not a path of allowed edges (gapped
    constraints are not supported: with gaps the problem is NP-hard, see the module documentation).
    """
    source = D.source if source is None else source
    sink = D.sink if sink is None else sink
    E = list(D.edges()) if allowed_edges is None else [tuple(e) for e in allowed_edges]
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
            raise ValueError(f"required edge {e} is not allowed")
        items.append((e,))
    for R in constraints:
        R = tuple(tuple(e) for e in R)
        if not R:
            continue
        if any(e not in Eset for e in R) or any(a[1] != b[0] for a, b in zip(R, R[1:])):
            raise ValueError(f"constraint {R} is not a path of allowed edges (gapped constraints are not supported)")
        items.append(R)
    return L, s_, t_, items


def edge_min_cover(D, required_edges=(), constraints=(), allowed_edges=None):
    """
    A minimum cover in the edge version (see `edge_instance`): `(size, paths)`, where every path is a list of edges of
    D from `D.source` to `D.sink`, or `(None, None)` if there is no cover (some item is on no source-sink path). One
    minimum flow (Theorem 2 of the module documentation), no solver.
    """
    L, s_, t_, items = edge_instance(D, required_edges, constraints, allowed_edges)
    size, paths = CoverInstance(L, s_, t_, items).min_cover()
    if size is None:
        return None, None
    return size, [[e for e in W if e not in (s_, t_)] for W in paths]


def edge_constrained_width(D, required_edges=(), constraints=(), allowed_edges=None):
    """The minimum number of source-sink paths of D[allowed_edges] covering the required edges and containing the
    constraints (the *constrained width*), or None if there is no such cover. One minimum flow, no solver."""
    L, s_, t_, items = edge_instance(D, required_edges, constraints, allowed_edges)
    size, _ = CoverInstance(L, s_, t_, items).min_cover()
    return size


def edge_cover_safe_paths(D, k, required_edges=(), constraints=(), allowed_edges=None, strip_source_sink=True,
                          return_stats=False, deadline=None):
    """
    The maximal safe edge paths of D for the covers with at most k source-sink paths of D[allowed_edges] that contain
    every required edge and every constraint: the paths contained in some path of every such cover (Theorems 3 and 4
    of the module documentation; at most 2*k*|E| minimum-flow tests, no solver).

    This is "R_structural(k)" of the k-path models (`flowpaths.utils.safetyproducers`): every solution of a model with
    k paths (layers) is such a cover, with the trusted edges as the required edges.

    Returns the list of safe paths (tuples of edges; with `strip_source_sink`, the edges leaving `D.source` or entering
    `D.sink` are removed and the maximal paths re-filtered), or None if no cover with at most k paths exists (then a
    model whose solutions are such covers is infeasible for this k). With `deadline` (a `time.perf_counter()` value),
    the scan stops when it is reached and returns the safe paths found so far (`stats["timed_out"] = 1`). With
    `return_stats`, returns `(paths, stats)`.

    Raises `ValueError` for gapped constraints (see `edge_instance`); pass their contiguous blocks instead
    (`contiguous_blocks`), which is sound (it only removes items).
    """
    t0 = time.perf_counter()
    L, s_, t_, items = edge_instance(D, required_edges, constraints, allowed_edges)
    inst = CoverInstance(L, s_, t_, items)
    res = inst.safe_paths(k, deadline=deadline)
    stats = dict(inst.stats)
    stats["total_time"] = time.perf_counter() - t0
    if res is None:
        stats["status"] = "infeasible"
        stats["constrained_width"] = inst.min_cover()[0]
        return (None, stats) if return_stats else None
    out = []
    for P in res:
        Q = tuple(e for e in P if e not in (s_, t_))
        if strip_source_sink:
            Q = tuple(e for e in Q if e[0] != D.source and e[1] != D.sink)
        if Q:
            out.append(Q)
    out = _maximal(out)
    stats["status"] = "timeout" if stats.get("timed_out") else "ok"
    stats["constrained_width"] = inst.min_cover()[0]
    return (out, stats) if return_stats else out

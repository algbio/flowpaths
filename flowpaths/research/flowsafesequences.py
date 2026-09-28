"""
**Flow-safe sequences** (research prototype; see `notes/14_flow_safe_sequences.md`).

Setting. $G$ is a DAG with a unique source $s$ and sink $t$ (an `stDAG`), and $f$ is a flow on it: $f \\geq 0$, conserved
at every node other than $s$ and $t$, of total value $U$. A *decomposition* is a set of $s$-$t$ paths with positive
(real) weights whose sum on every edge is $f$. A sequence $S = (e_1, \\dots, e_k)$ of edges, $e_i = (u_i, v_i)$, is
*flow-safe* if every decomposition has a path that contains $e_1, \\dots, e_k$ (in this order, not necessarily
contiguously). This is the "min good flow > 0" test of AND-Quant (Zheng, Ma, Kingsford, JCB 2022) with the singleton
sets $\\{e_1\\}, \\dots, \\{e_k\\}$.

**Theorem (sequence excess).** For $v \\leq u$ ($u$ reachable from $v$) let $[v, u]$ be the set of nodes $x$ with
$v \\leq x \\leq u$, and let
$$\\kappa(v, u) = \\min \\{ f(\\delta^+(Y)) : \\{v, u\\} \\subseteq Y \\subseteq [v, u] \\}
            = f_{out}(u) + \\mu(v, u),$$
where $\\mu(v, u)$ is the maximum flow (capacities $f$) from $v$ to the nodes that cannot reach $u$, avoiding $u$
($\\kappa(v, v) = f_{out}(v)$). Let
$$\\mathrm{exc}(S) = \\sum_{i=1}^{k} f(e_i) - \\sum_{j=1}^{k-1} \\kappa(v_j, u_{j+1}).$$
Then the minimum, over all decompositions, of the total weight of the paths containing $S$ is $\\max(0, \\mathrm{exc}(S))$.
In particular, $S$ is flow-safe iff $\\mathrm{exc}(S) > 0$. For a path ($v_j = u_{j+1}$) this is the excess of Khan et al.
(RECOMB 2022), $\\sum_i f(e_i) - \\sum_{j} f_{out}(u_{j+1})$. If $f$ is integral, the minimum is attained by an integral
decomposition, so the same test characterizes safety for integer-weight decompositions (of any size). For decompositions
with at most $k$ paths (kFD, MFD) the test is sound but not complete. The proofs are in the notes.

This module computes $\\kappa$ with local maximum flows on the intervals $[v, u]$ (they are disjoint for the gaps of one
sequence), tests sequences, extends safe sequences to maximal ones, and enumerates all maximal flow-safe sequences on
small graphs. It also contains a literal implementation of AND-Quant (block graph and OR-Quant, Theorems 1 and 2 of the
paper), for cross-checking.

The model hook (`flow_safe_sequence_lists`, used by `AbstractPathModelDAG` with `optimize_with_flow_safe_sequences`)
extends the safe lists of the pool (flow-safe paths, dominator sequences, ...) to maximal flow-safe sequences.
"""

import time
from collections import deque

import networkx as nx

RELATIVE_TOLERANCE = 1e-9
NEG_INF = float("-inf")


# ----------------------------------------------------------------------------------------------------- max flow
def _max_flow(n: int, arcs: list, s: int, t: int, tol: float) -> float:
    """Dinic's algorithm (iterative) on nodes 0..n-1, `arcs` = [(u, v, capacity)]; returns the max s-t flow value."""
    head, cap = [], []
    adj = [[] for _ in range(n)]
    for u, v, c in arcs:
        adj[u].append(len(head)); head.append(v); cap.append(float(c))
        adj[v].append(len(head)); head.append(u); cap.append(0.0)
    flow = 0.0
    while True:
        level = [-1] * n
        level[s] = 0
        queue = deque([s])
        while queue:
            x = queue.popleft()
            for eid in adj[x]:
                y = head[eid]
                if level[y] < 0 and cap[eid] > tol:
                    level[y] = level[x] + 1
                    queue.append(y)
        if level[t] < 0:
            return flow
        it = [0] * n
        while True:
            path = []
            x = s
            while x != t:
                advanced = False
                ax = adj[x]
                while it[x] < len(ax):
                    eid = ax[it[x]]
                    y = head[eid]
                    if cap[eid] > tol and level[y] == level[x] + 1:
                        path.append(eid)
                        x = y
                        advanced = True
                        break
                    it[x] += 1
                if not advanced:
                    if x == s:
                        break
                    level[x] = -1  # dead end
                    eid = path.pop()
                    x = head[eid ^ 1]
                    it[x] += 1
            if x != t:
                break
            b = min(cap[eid] for eid in path)
            for eid in path:
                cap[eid] -= b
                cap[eid ^ 1] += b
            flow += b


# ----------------------------------------------------------------------------------------------------- core class
class FlowSafeSequences:
    """
    Flow-safe sequences of a flow on a DAG with a unique source and sink.

    Args:
        G: a networkx DiGraph (DAG), e.g. an `stDAG`.
        flows: dict edge -> flow value, for the edges of `G` (missing edges have flow 0). The flow must be conserved
            at every node except `source` and `sink` (checked, up to the tolerance).
        source, sink: default `G.source`, `G.sink`.
        tolerance: absolute tolerance (default `RELATIVE_TOLERANCE * max(1, max flow)`); edges with flow at most the
            tolerance are dropped (no decomposition path uses them), and a sequence is safe iff `excess > tolerance`.
    """

    def __init__(self, G, flows: dict, source=None, sink=None, tolerance: float = None):
        self.source = source if source is not None else getattr(G, "source", None)
        self.sink = sink if sink is not None else getattr(G, "sink", None)
        scale = max([1.0] + [abs(float(flows.get(e, 0))) for e in G.edges()])
        self.tol = tolerance if tolerance is not None else RELATIVE_TOLERANCE * scale
        self.f = {e: float(flows[e]) for e in G.edges() if float(flows.get(e, 0)) > self.tol}
        self.nodes = list(nx.topological_sort(G))
        self.idx = {v: i for i, v in enumerate(self.nodes)}
        self.out = {v: [] for v in self.nodes}
        self.inn = {v: [] for v in self.nodes}
        self.fout = {v: 0.0 for v in self.nodes}
        self.fin = {v: 0.0 for v in self.nodes}
        for (u, v), val in self.f.items():
            self.out[u].append((v, val))
            self.inn[v].append((u, val))
            self.fout[u] += val
            self.fin[v] += val
        for v in self.nodes:
            if v != self.source and v != self.sink and abs(self.fout[v] - self.fin[v]) > self.tol * max(1, len(self.out[v]) + len(self.inn[v])):
                raise ValueError(f"flow not conserved at node {v}: in {self.fin[v]}, out {self.fout[v]}")
        self.U = self.fout.get(self.source, 0.0) if self.source is not None else None
        # reachability bitsets over the positive edges (bit i = node self.nodes[i])
        self.rf = {}
        for v in reversed(self.nodes):
            mask = 1 << self.idx[v]
            for (w, _) in self.out[v]:
                mask |= self.rf[w]
            self.rf[v] = mask
        self.rt = {}
        for v in self.nodes:
            mask = 1 << self.idx[v]
            for (w, _) in self.inn[v]:
                mask |= self.rt[w]
            self.rt[v] = mask
        self._mu = {}
        self.num_max_flows = 0

    # ---------------------------------------------------------------- basic predicates
    def reaches(self, a, b) -> bool:
        """Whether `b` is reachable from `a` with positive edges (`a` reaches itself)."""
        return (self.rf[a] >> self.idx[b]) & 1 == 1

    def is_chain(self, seq) -> bool:
        """Whether some s-t path of positive edges contains the edges of `seq` in this order."""
        if len(seq) == 0:
            return False
        for e in seq:
            if tuple(e) not in self.f:
                return False
        for a, b in zip(seq[:-1], seq[1:]):
            if not self.reaches(a[1], b[0]):
                return False
        return True

    # ---------------------------------------------------------------- gap cut values
    def mu(self, v, u) -> float:
        """Max flow from `v` to the nodes that cannot reach `u`, inside the interval [v, u], avoiding `u`."""
        if v == u:
            return 0.0
        key = (v, u)
        if key in self._mu:
            return self._mu[key]
        if not self.reaches(v, u):
            raise ValueError(f"{u} is not reachable from {v}")
        interval = self.rf[v] & self.rt[u]
        idx = self.idx
        local = {v: 0}
        order = [v]
        arcs, sink_cap = [], {}
        queue = deque([v])
        while queue:
            x = queue.popleft()
            for (y, c) in self.out[x]:
                if y == u:
                    continue
                if (interval >> idx[y]) & 1:
                    if y not in local:
                        local[y] = len(order)
                        order.append(y)
                        queue.append(y)
                    arcs.append((local[x], local[y], c))
                else:
                    sink_cap[local[x]] = sink_cap.get(local[x], 0.0) + c
        if not sink_cap:
            value = 0.0
        else:
            T = len(order)
            arcs.extend((x, T, c) for x, c in sink_cap.items())
            self.num_max_flows += 1
            value = _max_flow(T + 1, arcs, 0, T, self.tol * 1e-3)
        self._mu[key] = value
        return value

    def kappa(self, v, u) -> float:
        """$\\kappa(v, u) = f_{out}(u) + \\mu(v, u)$, the minimum of $f(\\delta^+(Y))$ over $\\{v,u\\} \\subseteq Y \\subseteq [v,u]$."""
        return self.fout[u] + self.mu(v, u)

    # ---------------------------------------------------------------- sequences
    def excess(self, seq) -> float:
        """The sequence excess (see the module documentation); `-inf` if `seq` is not a chain of positive edges."""
        seq = [tuple(e) for e in seq]
        if not self.is_chain(seq):
            return NEG_INF
        value = sum(self.f[e] for e in seq)
        for a, b in zip(seq[:-1], seq[1:]):
            value -= self.kappa(a[1], b[0])
        return value

    def min_good_flow(self, seq) -> float:
        """The minimum over all decompositions of the total weight of the paths containing `seq`."""
        return max(0.0, self.excess(seq))

    def is_safe(self, seq) -> bool:
        return self.excess(seq) > self.tol

    def corridor(self, seq) -> set:
        """The positive edges lying on some s-t path that contains `seq` (the "bead string" of the notes)."""
        seq = [tuple(e) for e in seq]
        if not self.is_chain(seq):
            return set()
        idx = self.idx
        first, last = seq[0][0], seq[-1][1]
        gaps = [(a[1], b[0]) for a, b in zip(seq[:-1], seq[1:])]
        result = set(seq)
        for (x, y) in self.f:
            if (self.rt[first] >> idx[y]) & 1 or (self.rf[last] >> idx[x]) & 1:
                result.add((x, y))
                continue
            for (a, b) in gaps:
                if (self.rf[a] >> idx[x]) & 1 and (self.rt[b] >> idx[y]) & 1:
                    result.add((x, y))
                    break
        return result

    def _insertion_position(self, seq, e):
        """Index at which `e` can be inserted in the chain `seq` (keeping it a chain), or `None`."""
        pos = 0
        while pos < len(seq) and self.reaches(seq[pos][1], e[0]):
            pos += 1
        for j in range(pos, len(seq)):
            if not self.reaches(e[1], seq[j][0]):
                return None
        return pos

    def insertion_excess(self, seq, exc: float, e, pos: int = None) -> float:
        """The excess of `seq` with `e` inserted (at `pos`, computed if `None`), given `exc` = excess(seq)."""
        if pos is None:
            pos = self._insertion_position(seq, e)
            if pos is None:
                return NEG_INF
        fe = self.f[e]
        if pos == 0:
            nxt = seq[0]
            bound = exc + fe - max(self.fin[e[1]], self.fout[nxt[0]])
            if bound <= self.tol:
                return bound
            return exc + fe - self.kappa(e[1], nxt[0])
        if pos == len(seq):
            prv = seq[-1]
            bound = exc + fe - max(self.fin[prv[1]], self.fout[e[0]])
            if bound <= self.tol:
                return bound
            return exc + fe - self.kappa(prv[1], e[0])
        prv, nxt = seq[pos - 1], seq[pos]
        old = self.kappa(prv[1], nxt[0])
        bound = exc + fe + old - max(self.fin[prv[1]], self.fout[e[0]]) - max(self.fin[e[1]], self.fout[nxt[0]])
        if bound <= self.tol:
            return bound
        return exc + fe + old - self.kappa(prv[1], e[0]) - self.kappa(e[1], nxt[0])

    def extend(self, seq, candidates=None, deadline: float = None):
        """
        Extends the flow-safe sequence `seq` to a flow-safe sequence that is maximal with respect to insertions of
        the `candidates` (default: all edges of its corridor, in topological order), by one pass over them: a
        candidate is inserted if the excess stays positive. By monotonicity (adding edges never increases the excess),
        a rejected candidate never becomes insertable later, so with the default candidates the result is a maximal
        flow-safe sequence. Returns `(sequence, excess)`, or `(None, excess)` if `seq` is not flow-safe. Stops at
        `deadline` (time.perf_counter()), returning the current (safe, possibly non-maximal) sequence.
        """
        seq = [tuple(e) for e in seq]
        exc = self.excess(seq)
        if exc <= self.tol:
            return None, exc
        if candidates is None:
            idx = self.idx
            candidates = sorted(self.corridor(seq), key=lambda e: (idx[e[0]], idx[e[1]]))
        present = set(seq)
        for e in candidates:
            e = tuple(e)
            if e in present or e not in self.f:
                continue
            if deadline is not None and time.perf_counter() > deadline:
                break
            pos = self._insertion_position(seq, e)
            if pos is None:
                continue
            new = self.insertion_excess(seq, exc, e, pos)
            if new > self.tol:
                seq.insert(pos, e)
                present.add(e)
                exc = new
        return seq, exc

    def is_maximal(self, seq) -> bool:
        """Whether the flow-safe `seq` admits no insertion of an edge keeping it flow-safe."""
        seq = [tuple(e) for e in seq]
        exc = self.excess(seq)
        if exc <= self.tol:
            return False
        present = set(seq)
        for e in self.corridor(seq):
            if e in present:
                continue
            if self.insertion_excess(seq, exc, e) > self.tol:
                return False
        return True

    # ---------------------------------------------------------------- enumeration (small graphs)
    def all_safe_sequences(self, max_count: int = 10**6) -> list:
        """All flow-safe sequences (as tuples), by extension at the end (prefixes of safe sequences are safe)."""
        idx = self.idx
        edges = sorted(self.f, key=lambda e: (idx[e[0]], idx[e[1]]))
        result = []

        def rec(seq, exc):
            result.append(tuple(seq))
            if len(result) >= max_count:
                return
            last = seq[-1]
            for e in edges:
                if e in seq or not self.reaches(last[1], e[0]):
                    continue
                new = self.insertion_excess(seq, exc, e, len(seq))
                if new > self.tol:
                    rec(seq + [e], new)
                    if len(result) >= max_count:
                        return

        for e in edges:
            rec([e], self.f[e])
            if len(result) >= max_count:
                break
        return result

    def all_maximal_safe_sequences(self, max_count: int = 10**6) -> list:
        """All maximal flow-safe sequences (brute force over `all_safe_sequences`; for small graphs)."""
        return [s for s in self.all_safe_sequences(max_count) if self.is_maximal(s)]

    def maximal_safe_subsequences(self, path, max_nodes: int = 200000):
        """
        All flow-safe subsequences of the s-t path `path` (list of edges) that are maximal with respect to insertions
        of edges of `path`, by a left-to-right include/exclude search. Returns `(sequences, complete)`, where
        `complete` is False if the search stopped after `max_nodes` nodes.

        Pruning: once the next included edge `n` after an excluded edge `p` is chosen, the change of the excess when
        inserting `p` is fixed (its neighbours in the final sequence are known), `Delta_p <= 0`. The final sequence is
        maximal only if `exc + Delta_p <= tol` for every excluded `p`, and the final excess is > tol, so a branch with
        `Delta_p >= 0` (up to rounding) for some excluded `p` is cut: `p` stays insertable.
        """
        path = [tuple(e) for e in path]
        L = len(path)
        results, nodes = [], [0]
        tol = self.tol
        eps = -1e-3 * tol  # Delta_p > eps: inserting p never lowers the excess to tol (free insertion)

        def delta(prev, e, nxt):
            fe = self.f[e]
            if prev is None and nxt is None:
                return 0.0
            if prev is None:
                return fe - self.kappa(e[1], nxt[0])
            if nxt is None:
                return fe - self.kappa(prev[1], e[0])
            return fe + self.kappa(prev[1], nxt[0]) - self.kappa(prev[1], e[0]) - self.kappa(e[1], nxt[0])

        def rec(l, seq, exc, pending, deltas):
            # pending: excluded edges after the last included one; deltas: fixed Delta of the other excluded edges
            nodes[0] += 1
            if nodes[0] > max_nodes:
                return False
            if any(d > eps for d in deltas):
                return True
            if l == L:
                prev = seq[-1] if seq else None
                final = list(deltas) + [delta(prev, p, None) for p in pending] if seq else []
                if seq and all(exc + d <= tol for d in final):
                    results.append(tuple(seq))
                return True
            e = path[l]
            if e in self.f:
                if not seq:
                    new = self.f[e]
                    ok = True
                else:
                    new = self.insertion_excess(seq, exc, e, len(seq))
                    ok = new > tol
                if ok:
                    prev = seq[-1] if seq else None
                    fixed = [delta(prev, p, e) for p in pending]
                    if not rec(l + 1, seq + [e], new, [], deltas + fixed):
                        return False
            return rec(l + 1, seq, exc, pending + [e], deltas)

        complete = rec(0, [], 0.0, [], [])
        return results, complete

    # ---------------------------------------------------------------- a decomposition
    def greedy_decomposition(self) -> list:
        """A decomposition by repeated widest s-t paths: list of `(edges, weight)`."""
        residual = dict(self.f)
        paths = []
        while True:
            width = {self.source: float("inf")}
            parent = {}
            for x in self.nodes:
                if x not in width:
                    continue
                for (y, _) in self.out[x]:
                    c = residual.get((x, y), 0.0)
                    if c <= self.tol:
                        continue
                    w = min(width[x], c)
                    if w > width.get(y, 0.0):
                        width[y] = w
                        parent[y] = x
            if self.sink not in width or width[self.sink] <= self.tol:
                break
            w = width[self.sink]
            path, y = [], self.sink
            while y != self.source:
                path.append((parent[y], y))
                y = parent[y]
            path.reverse()
            for e in path:
                residual[e] -= w
            paths.append((path, w))
            if len(paths) > 10 * len(self.f) + 10:
                break
        return paths


def is_subsequence(seq, path) -> bool:
    """Whether the edges of `seq` appear in `path` in this order."""
    it = iter(path)
    return all(any(e == p for p in it) for e in seq)


# ----------------------------------------------------------------------------------------------------- AND-Quant
def and_quant(G, flows: dict, seq, source=None, sink=None):
    """
    Literal AND-Quant of Zheng, Ma, Kingsford (Theorem 2, singleton sets $E_i = \\{e_i\\}$): builds the block graph
    $G_B$ and solves OR-Quant$(G, E \\setminus G_B)$ with the two max flows of Theorem 1. Returns `(min, max)` total
    flow of the paths containing `seq` over all decompositions. For cross-checking `FlowSafeSequences.excess`.
    """
    source = source if source is not None else G.source
    sink = sink if sink is not None else G.sink
    edges = [e for e in G.edges()]
    U = sum(flows.get(e, 0) for e in G.out_edges(source))
    seq = [tuple(e) for e in seq]
    desc = {v: nx.descendants(G, v) | {v} for v in G.nodes()}
    # the chain condition (well-ordering and the filtering of Section S3: every e_i on a good path)
    ends = [source] + [e[1] for e in seq]
    starts = [e[0] for e in seq] + [sink]
    for a, b in zip(ends, starts):
        if b not in desc[a]:
            return 0.0, 0.0
    in_B = set(seq)
    for (x, y) in edges:
        for a, b in zip(ends, starts):
            if x in desc[a] and b in desc[y]:
                in_B.add((x, y))
                break
    E_prime = [e for e in edges if e not in in_B]
    # G-: without E'; l = U - maxflow(G-) is the min bad flow
    Gm = nx.DiGraph()
    Gm.add_nodes_from(G.nodes())
    for e in edges:
        if e not in E_prime:
            Gm.add_edge(*e, capacity=float(flows.get(e, 0)))
    l = U - nx.maximum_flow_value(Gm, source, sink)
    # G*: E' redirected to a new sink T'; r = maxflow(G*) is the max bad flow
    Gs = nx.DiGraph()
    Tp = ("__T_prime__",)
    Gs.add_nodes_from(G.nodes())
    Gs.add_node(Tp)
    for e in edges:
        c = float(flows.get(e, 0))
        if e in E_prime:
            prev = Gs.get_edge_data(e[0], Tp, {}).get("capacity", 0.0)
            Gs.add_edge(e[0], Tp, capacity=prev + c)
        else:
            Gs.add_edge(*e, capacity=c)
    r = nx.maximum_flow_value(Gs, source, Tp)
    return U - r, U - l


# ----------------------------------------------------------------------------------------------------- model hook
def _strip_implied_helper_edges(seq, source, sink):
    """Drops a first edge (s, x) followed by an edge out of x, and a last edge (y, t) preceded by an edge into y."""
    seq = list(seq)
    if len(seq) > 1 and seq[0][0] == source and seq[1][0] == seq[0][1]:
        seq = seq[1:]
    if len(seq) > 1 and seq[-1][1] == sink and seq[-2][1] == seq[-1][0]:
        seq = seq[:-1]
    return seq


def flow_safe_sequence_lists(model, pool: list) -> list:
    """
    The hook of `AbstractPathModelDAG` (option `optimize_with_flow_safe_sequences`): extends safe lists of the pool
    (lists of edges of the model graph) to maximal flow-safe sequences, and returns the extended lists (those that
    grew), as lists of edges of the model graph. Requires a model declaring `_exact_flow_edges()` on a DAG with
    known helper flows (see `flowpaths.utils.flowtigs.back_arc_flows`); otherwise returns `[]`, recording the reason.

    Options read from the model: `flow_safe_sequences_seeds` ("antichain": only the lists selected by the antichain
    of the pool; "all": every list of the pool) and `flow_safe_sequences_time_limit` (seconds; stopping early is sound).

    Soundness: every returned list is flow-safe (excess > 0), so every decomposition of the flow, in particular every
    solution of kFlowDecomp (whose positive-weight paths form a decomposition, possibly restricted by integrality,
    k, or subpath constraints), has a path containing it.
    """
    from flowpaths.utils import flowtigs
    stats = model.solve_statistics
    start = time.perf_counter()
    stats["flow_safe_sequences_status"] = None

    def skip(reason):
        stats["flow_safe_sequences_status"] = "skipped: " + reason
        stats["flow_safe_sequences_time"] = time.perf_counter() - start
        return []

    exact_hook = getattr(model, "_exact_flow_edges", None)
    exact = exact_hook() if exact_hook is not None else None
    if not exact:
        return skip("no exact flow edges")
    if not model._flowtigs_is_dag():
        return skip("not a DAG")
    flows, F, reason = flowtigs.back_arc_flows(model.G, exact)
    if flows is None:
        return skip(reason)
    flows = {e: v for e, v in flows.items() if e != (model.G.sink, model.G.source)}
    try:
        fss = FlowSafeSequences(model.G, flows)
    except ValueError as err:
        return skip(str(err))
    contraction = model.contraction
    seeds_mode = getattr(model, "flow_safe_sequences_seeds", "antichain")
    if seeds_mode == "antichain":
        seed_lists = model._select_safe_lists_by_antichain(pool)
    else:
        seed_lists = list(pool)
    time_limit = getattr(model, "flow_safe_sequences_time_limit", 30.0)
    deadline = start + time_limit if time_limit is not None else None

    decomposition = fss.greedy_decomposition()
    idx = fss.idx
    result, seen = [], set()
    num_safe, num_grown, added = 0, 0, 0
    for model_list in seed_lists:
        if deadline is not None and time.perf_counter() > deadline:
            stats["flow_safe_sequences_status"] = "time limit"
            break
        seed = [e for me in model_list for e in contraction.get_expansion(me)]
        if not fss.is_safe(seed):
            continue
        num_safe += 1
        # candidates: the heaviest decomposition path containing the seed, then the rest of the corridor
        paths = [(w, p) for (p, w) in decomposition if is_subsequence(seed, p)]
        first = max(paths)[1] if paths else []
        corridor = fss.corridor(seed)
        rest = sorted((e for e in corridor if e not in set(first)), key=lambda e: (idx[e[0]], idx[e[1]]))
        extended, _ = fss.extend(seed, candidates=list(first) + rest, deadline=deadline)
        if extended is None or len(extended) <= len(seed):
            continue
        extended = _strip_implied_helper_edges(extended, model.G.source, model.G.sink)
        model_seq = list(contraction.map_edge_sequence(extended))
        key = tuple(model_seq)
        if len(model_seq) <= len(model_list) or key in seen:
            continue
        seen.add(key)
        num_grown += 1
        added += len(extended) - len(seed)
        result.append(model_seq)
    if stats["flow_safe_sequences_status"] is None:
        stats["flow_safe_sequences_status"] = "done"
    stats["flow_safe_sequences_seeds"] = len(seed_lists)
    stats["flow_safe_sequences_safe_seeds"] = num_safe
    stats["flow_safe_sequences_extended"] = num_grown
    stats["flow_safe_sequences_added_edges"] = added
    stats["flow_safe_sequences_max_flows"] = fss.num_max_flows
    stats["flow_safe_sequences_time"] = time.perf_counter() - start
    return result

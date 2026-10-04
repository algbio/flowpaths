"""
A simplified Python version of the core idea of Catfish (Shao and Kingsford, "Theory and a heuristic for the minimum
path flow decomposition problem", IEEE/ACM TCBB 2019; https://github.com/Kingsford-Group/catfish, BSD 3-Clause,
(c) 2017 Mingfu Shao, Carl Kingsford and Carnegie Mellon University). Research prototype (branch research/catfish-ub):
written from the description of the algorithm and its C++ source, not a line-by-line port.

The flow is kept on a multigraph of *super-edges*; a super-edge u -> v of weight w stands for w units of flow that are
committed to follow one fixed subpath from u to v. Every operation keeps the flow conservation of the multigraph, so
that any decomposition of it is a decomposition of the input flow. The operations are:

- **contraction of trivial vertices** (in-degree 1 or out-degree 1): exact, every decomposition routes the flow that way;
- **equations** between edge weights, resolved by *merging* (committing paths that go through both sides):
  level 0, an in-edge and an out-edge of the same vertex with equal weights;
  level 1, two edges of equal weight joined by a path of edges of weight >= w; or one edge whose weight is the sum of a
  subset of other weights (subset sum); level 2, the sum of two edges equal to the sum of a subset;
  before resolving, an equation is also used to *resolve a vertex* (if the edges of one side all enter vertex x, which
  has exactly one other in-edge, the out-edges of x that cannot lead to the other side must be fed by that in-edge);
- **greedy** on the rest: the maximum-bottleneck s-t path of the multigraph, repeatedly.

Simplification with respect to Catfish: two edges are "adjacent mergeable" only if they are adjacent in the current
multigraph (Catfish also makes them adjacent by reversing nested subgraphs, `nested_graph.cc`); the non-fast mode is not
implemented (Catfish's default is the fast mode). Integer flow values.
"""

from collections import defaultdict


class _MultiGraph:
    def __init__(self, n_nodes: int, source: int, sink: int):
        self.n = n_nodes
        self.s, self.t = source, sink
        self.E = {}                      # id -> [u, v, w, seq]   (seq: the nodes from u to v, inclusive)
        self.inn = defaultdict(set)
        self.out = defaultdict(set)
        self.next_id = 0
        self.paths = []                  # (weight, node sequence)

    # ---- basic edits
    def add(self, u, v, w, seq):
        i = self.next_id
        self.next_id += 1
        self.E[i] = [u, v, w, seq]
        self.out[u].add(i)
        self.inn[v].add(i)
        return i

    def remove(self, i):
        u, v, _, _ = self.E.pop(i)
        self.out[u].discard(i)
        self.inn[v].discard(i)

    def w(self, i):
        return self.E[i][2]

    def split(self, i, w):
        """Edge i keeps weight w; a parallel copy gets the rest. Returns the id of the rest (or None)."""
        u, v, ww, seq = self.E[i]
        if ww == w:
            return None
        assert ww > w > 0
        self.E[i][2] = w
        return self.add(u, v, ww - w, seq)

    def merge_equal(self, x, y):
        """x = (a, m), y = (m, b) with equal weights -> one edge (a, b). Returns its id."""
        ux, vx, wx, sx = self.E[x]
        uy, vy, wy, sy = self.E[y]
        if vx != uy:
            assert vy == ux
            return self.merge_equal(y, x)
        assert wx == wy
        self.remove(x)
        self.remove(y)
        return self.add(ux, vy, wx, sx + sy[1:])

    def split_merge_path(self, p, w):
        """Commits w units of flow to the chain of consecutive edges p: returns (new edge, [rest of each edge])."""
        rests = [self.split(e, w) for e in p]
        e = p[0]
        for f in p[1:]:
            e = self.merge_equal(e, f)
        return e, rests

    def collect(self, i):
        u, v, w, seq = self.E[i]
        assert u == self.s and v == self.t
        self.paths.append((w, seq))
        self.remove(i)

    def deg(self, x):
        return len(self.inn[x]) + len(self.out[x])

    # ---- reachability
    def reach(self, starts, target=None, forbidden=(), reverse=False):
        """Nodes reachable from `starts` (backwards if reverse), avoiding the forbidden edges; or whether `target` is."""
        seen = set(starts)
        stack = list(starts)
        while stack:
            x = stack.pop()
            if x == target:
                return True
            for e in (self.inn[x] if reverse else self.out[x]):
                if e in forbidden:
                    continue
                y = self.E[e][0] if reverse else self.E[e][1]
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        return False if target is not None else seen

    def path_exists(self, a, b):
        return a == b or self.reach([a], target=b)

    def edges_around(self, i):
        """The edges on some path through edge i (reachable from its head, or reaching its tail), with i itself."""
        u, v = self.E[i][0], self.E[i][1]
        fw = self.reach([v])
        bw = self.reach([u], reverse=True)
        res = {i}
        for e, (a, b, _, _) in self.E.items():
            if a in fw or b in bw:
                res.add(e)
        return res

    def w_path(self, a, b, w):
        """A shortest path (in edges) from node a to node b using only edges of weight >= w, or None."""
        if a == b:
            return []
        back = {a: None}
        queue = [a]
        k = 0
        while k < len(queue):
            x = queue[k]
            k += 1
            for e in sorted(self.out[x]):
                if self.E[e][2] < w:
                    continue
                y = self.E[e][1]
                if y not in back:
                    back[y] = e
                    if y == b:
                        p = []
                        while y != a:
                            p.append(back[y])
                            y = self.E[back[y]][0]
                        return p[::-1]
                    queue.append(y)
        return None

    def topo(self):
        indeg = {x: len(self.inn[x]) for x in range(self.n)}
        order = [x for x in range(self.n) if indeg[x] == 0]
        k = 0
        while k < len(order):
            x = order[k]
            k += 1
            for e in self.out[x]:
                y = self.E[e][1]
                indeg[y] -= 1
                if indeg[y] == 0:
                    order.append(y)
        return order


class _Equation:
    __slots__ = ("s", "t", "f", "a", "d", "w")

    def __init__(self, s, t, w=0):
        self.s, self.t, self.w = list(s), list(t), w
        self.f = self.a = self.d = 0

    def key(self):
        # Catfish's equation_cmp2: f desc, distant asc, size asc, weight asc
        return (-self.f, self.d, len(self.s) + len(self.t), self.w)


class CatfishHeuristic:
    """
    `CatfishHeuristic(n, edges, source=0, sink=n-1, mode="full").solve()` returns a list of (weight, node list) paths
    decomposing the flow of the DAG given by `edges` = [(u, v, flow), ...] on the nodes 0..n-1 (integer flows).
    `mode`: "full" (equations, then greedy), "greedy" (greedy only).
    """

    def __init__(self, n, edges, source=0, sink=None, mode="full", max_subset_sum_bits=1 << 22, level1_pool=True):
        self.G = _MultiGraph(n, source, n - 1 if sink is None else sink)
        for u, v, f in edges:
            f = int(round(f))
            if f > 0:
                self.G.add(u, v, f, [u, v])
        self.mode = mode
        self.max_bits = max_subset_sum_bits
        # level1_pool=True: as Catfish, the equal-weight candidates and the subset-sum equations are pooled and the best
        # one is resolved; False: the equal-weight candidates are dropped unless one fires (a variant, better on the
        # simulated graphs, worse on Salmon; see notes/22)
        self.level1_pool = level1_pool

    # ------------------------------------------------------------------ driver
    def solve(self):
        G = self.G
        self._contract_trivial_vertices()
        if self.mode == "full":
            while True:
                if self._contract_trivial_vertices():
                    continue
                if self._equations(0) or self._equations(1) or self._equations(2):
                    continue
                break
        self._greedy()
        return [(w, seq) for w, seq in G.paths]

    # ------------------------------------------------------------------ trivial vertices
    def _contract_trivial_vertices(self):
        G = self.G
        changed = False
        again = True
        while again:
            again = False
            for x in range(G.n):
                if x in (G.s, G.t) or G.deg(x) == 0:
                    continue
                ins, outs = list(G.inn[x]), list(G.out[x])
                if len(ins) >= 2 and len(outs) >= 2:
                    continue
                if not ins or not outs:
                    continue
                self._resolve(_Equation(ins, outs))
                again = changed = True
        self._collect_st_edges()
        return changed

    def _collect_st_edges(self):
        G = self.G
        for e in [e for e in G.out[G.s] if G.E[e][1] == G.t]:
            G.collect(e)

    # ------------------------------------------------------------------ equations
    def _equations(self, level):
        if level == 0:
            eqns = self._identify0()
        elif level == 1:
            # (as in Catfish: the candidates of the equal-weight pairs and of the subset sums are pooled, unless an
            # equation already fired: an adjacent pair, or a vertex resolved with an equation)
            fired, eqns = self._identify1()
            if not fired:
                eqns = (eqns if self.level1_pool else []) + self._identify2()
        else:
            eqns = self._identify3()
        if not eqns:
            return False
        eqns.sort(key=_Equation.key)
        best = eqns[0]
        if best.f == 3:            # a vertex was already resolved with an equation
            return True
        self._resolve(best)
        return best.f >= 2

    def _identify0(self):
        G = self.G
        for x in range(G.n):
            if G.deg(x) == 0 or len(G.inn[x]) == 1 or len(G.out[x]) == 1:
                continue
            m2 = {}
            for e in sorted(G.out[x]):
                m2.setdefault(G.w(e), e)
            for e in sorted(G.inn[x], key=lambda e: (G.w(e), e)):
                if G.w(e) in m2:
                    eq = _Equation([e], [m2[G.w(e)]], G.w(e))
                    eq.f, eq.a = 2, 1
                    return [eq]
        return []

    def _adjacent(self, x, y):
        G = self.G
        return G.E[x][1] == G.E[y][0] or G.E[y][1] == G.E[x][0]

    def _distant(self, x, y, w):
        """The chain of edges x, ..., y (or y, ..., x) joined by a path of weight >= w, or None."""
        G = self.G
        ux, vx = G.E[x][0], G.E[x][1]
        uy, vy = G.E[y][0], G.E[y][1]
        if G.path_exists(vy, ux):
            p = self._distant(y, x, w)
            return p[::-1] if p is not None else None
        if not G.path_exists(vx, uy):
            return None
        mid = G.w_path(vx, uy, w)
        if mid is None:
            return None
        return [x] + mid + [y]

    def _identify1(self):
        G = self.G
        byw = defaultdict(list)
        for e in sorted(G.E):
            if G.E[e][0] == G.s and G.E[e][1] == G.t:
                continue
            byw[G.w(e)].append(e)
        eqns = []
        for w in sorted(byw):
            v = byw[w]
            for i in range(len(v)):
                for j in range(i + 1, len(v)):
                    eq = _Equation([v[i]], [v[j]], w)
                    if self._adjacent(v[i], v[j]):
                        eq.f, eq.a = 2, 1
                        return True, [eq]
                    eq.f = 2 if self._distant(v[i], v[j], w) is not None else 1
                    eq.d = 1
                    self._resolve_vertex(eq)
                    eqns.append(eq)
                    if eq.f == 3:
                        return True, eqns
        return False, eqns

    def _subset_sum_equations(self, targets):
        """For each (weight, id) in targets, one subset of the edge weights summing to it (Catfish's DP: the subset
        using the shortest prefix of the edges sorted by weight). Returns [(target id, [edge ids])]."""
        G = self.G
        items = sorted((G.w(e), e) for e in G.E if not (G.E[e][0] == G.s and G.E[e][1] == G.t) and G.w(e) > 0)
        if not items or not targets:
            return []
        ub = max(w for w, _ in targets)
        if ub * (len(items) + 1) > self.max_bits:
            return []
        mask = (1 << (ub + 1)) - 1
        B = [1]
        for w, _ in items:
            B.append((B[-1] | (B[-1] << w)) & mask)
        res = []
        for tw, tid in sorted(targets):
            if not (B[-1] >> tw) & 1:
                continue
            subset, x, hi = [], tw, len(items)
            while x > 0:
                i = next(i for i in range(1, hi + 1) if (B[i] >> x) & 1)
                subset.append(items[i - 1][1])
                x -= items[i - 1][0]
                hi = i - 1
            res.append((tid, subset))
        return res

    def _mergeable(self, eq):
        G = self.G
        if not eq.s or not eq.t:
            return False
        xx = set().union(*(G.edges_around(e) for e in eq.s))
        yy = set().union(*(G.edges_around(e) for e in eq.t))
        return all(e in yy for e in eq.s) and all(e in xx for e in eq.t)

    def _nontrivial(self, eq):
        G = self.G
        S, T = set(eq.s), set(eq.t)
        heads = lambda E: [G.E[e][1] for e in E]
        tails = lambda E: [G.E[e][0] for e in E]
        if not G.reach(heads(eq.s), target=G.t, forbidden=T) and \
                not G.reach(tails(eq.t), target=G.s, forbidden=S, reverse=True):
            return False
        if not G.reach(heads(eq.t), target=G.t, forbidden=S) and \
                not G.reach(tails(eq.s), target=G.s, forbidden=T, reverse=True):
            return False
        return True

    def _finish_identified(self, eq, eqns):
        if not self._mergeable(eq) or not self._nontrivial(eq):
            return False
        for x in eq.s:
            for y in eq.t:
                if self._adjacent(x, y):
                    eq.a += 1
                else:
                    eq.d += 1
        self._resolve_vertex(eq)
        eqns.append(eq)
        return eq.f == 3

    def _identify2(self):
        G = self.G
        targets = [(G.w(e), e) for e in G.E if not (G.E[e][0] == G.s and G.E[e][1] == G.t) and G.w(e) > 0]
        eqns = []
        for tid, subset in self._subset_sum_equations(targets):
            if len(subset) == 1:
                continue
            eq = _Equation([tid], subset, G.w(tid))
            if self._finish_identified(eq, eqns):
                return eqns
        return eqns

    def _identify3(self):
        G = self.G
        p = sorted(e for e in G.E if not (G.E[e][0] == G.s and G.E[e][1] == G.t) and G.w(e) > 0)
        pairs = [(p[i], p[j]) for i in range(len(p)) for j in range(i + 1, len(p))]
        targets = [(G.w(a) + G.w(b), k) for k, (a, b) in enumerate(pairs)]
        eqns = []
        for k, subset in self._subset_sum_equations(targets):
            if len(subset) == 1:
                continue
            a, b = pairs[k]
            if a in subset or b in subset:
                continue
            eq = _Equation([a, b], subset, G.w(a) + G.w(b))
            if self._finish_identified(eq, eqns):
                return eqns
        return eqns

    # ------------------------------------------------------------------ resolution
    def _resolve(self, eq):
        s, t = list(eq.s), list(eq.t)
        eq.a = eq.d = 0
        eq.f = self._resolve_rec(s, t, eq)

    def _resolve_rec(self, s, t, eq):
        G = self.G
        while True:
            if not s and not t:
                return 2
            if not s or not t:
                return 1 if (eq.a + eq.d) > 0 else 0
            done = False
            for i, x in enumerate(s):
                for j, y in enumerate(t):
                    if not self._adjacent(x, y):
                        continue
                    ww = min(G.w(x), G.w(y))
                    order = [x, y] if G.E[x][1] == G.E[y][0] else [y, x]
                    e, rests = G.split_merge_path(order, ww)
                    if G.E[e][0] == G.s and G.E[e][1] == G.t:
                        G.collect(e)
                    rx, ry = (rests[0], rests[1]) if order[0] == x else (rests[1], rests[0])
                    s[i:i + 1] = [rx] if rx is not None else []
                    t[j:j + 1] = [ry] if ry is not None else []
                    eq.a += 1
                    done = True
                    break
                if done:
                    break
            if done:
                continue
            S = set(s) | set(t)
            for i, x in enumerate(s):
                for j, y in enumerate(t):
                    ww = min(G.w(x), G.w(y))
                    p = self._distant(x, y, ww)
                    if p is None or any(e in S for e in p[1:-1]):
                        continue
                    first_is_x = p[0] == x
                    e, rests = G.split_merge_path(p, ww)
                    if G.E[e][0] == G.s and G.E[e][1] == G.t:
                        G.collect(e)
                    rx, ry = (rests[0], rests[-1]) if first_is_x else (rests[-1], rests[0])
                    s[i:i + 1] = [rx] if rx is not None else []
                    t[j:j + 1] = [ry] if ry is not None else []
                    eq.d += 1
                    done = True
                    break
                if done:
                    break
            if not done:
                return 1 if (eq.a + eq.d) > 0 else 0

    def _resolve_vertex(self, eq):
        if self._resolve_vertex1(eq) or self._resolve_vertex2(eq):
            return True
        eq.s, eq.t = eq.t, eq.s
        ok = self._resolve_vertex1(eq) or self._resolve_vertex2(eq)
        eq.s, eq.t = eq.t, eq.s
        return ok

    def _resolve_vertex1(self, eq):
        """The edges of S all enter vertex xt, which has exactly one other in-edge ex2: the out-edges of xt that
        cannot lead to (or come from) the edges of T are fed by ex2, if their total weight allows it."""
        G = self.G
        if not eq.s:
            return False
        xt = G.E[eq.s[0]][1]
        if any(G.E[e][1] != xt for e in eq.s):
            return False
        if not all(G.path_exists(xt, G.E[y][0]) for y in eq.t):
            return False
        if len(G.inn[xt]) != 1 + len(eq.s):
            return False
        ex2 = next(e for e in G.inn[xt] if e not in eq.s)
        w2 = G.w(ex2)
        sey = set(eq.t)
        for y in eq.t:
            back = G.reach([G.E[y][0]], reverse=True)
            sey |= {e for e, (a, b, _, _) in G.E.items() if b in back}
        ve = [e for e in sorted(G.out[xt]) if e not in sey]
        if not ve or sum(G.w(e) for e in ve) > w2:
            return False
        ei = ex2
        for e in ve:
            rest = G.split(ei, G.w(e))
            G.merge_equal(ei, e)
            ei = rest
        eq.f = 3
        self._collect_st_edges()
        return True

    def _resolve_vertex2(self, eq):
        """Symmetric: the edges of T all leave vertex ys, which has exactly one other out-edge."""
        G = self.G
        if not eq.t:
            return False
        ys = G.E[eq.t[0]][0]
        if any(G.E[e][0] != ys for e in eq.t):
            return False
        if not all(G.path_exists(G.E[x][1], ys) for x in eq.s):
            return False
        if len(G.out[ys]) != 1 + len(eq.t):
            return False
        ey2 = next(e for e in G.out[ys] if e not in eq.t)
        w2 = G.w(ey2)
        sex = set(eq.s)
        for x in eq.s:
            fwd = G.reach([G.E[x][1]])
            sex |= {e for e, (a, b, _, _) in G.E.items() if a in fwd}
        ve = [e for e in sorted(G.inn[ys]) if e not in sex]
        if not ve or sum(G.w(e) for e in ve) > w2:
            return False
        ei = ey2
        for e in ve:
            rest = G.split(ei, G.w(e))
            G.merge_equal(e, ei)
            ei = rest
        eq.f = 3
        self._collect_st_edges()
        return True

    # ------------------------------------------------------------------ greedy
    def _greedy(self):
        G = self.G
        while True:
            self._collect_st_edges()
            if not G.E:
                return
            order = G.topo()
            best = {G.s: (float("inf"), None)}
            for x in order:
                if x not in best:
                    continue
                bx = best[x][0]
                for e in G.out[x]:
                    y, w = G.E[e][1], G.E[e][2]
                    val = min(bx, w)
                    if y not in best or val > best[y][0]:
                        best[y] = (val, e)
            if G.t not in best or best[G.t][1] is None:
                raise RuntimeError("catfish heuristic: flow not conserved (no s-t path left with positive weight)")
            w, p, y = best[G.t][0], [], G.t
            while y != G.s:
                e = best[y][1]
                p.append(e)
                y = G.E[e][0]
            e, _ = G.split_merge_path(p[::-1], w)
            G.collect(e)


def catfish_decomposition(n, edges, source=0, sink=None, mode="full", level1_pool=True):
    """The paths of the simplified Catfish heuristic: a list of (weight, [nodes]) (identical paths merged)."""
    paths = CatfishHeuristic(n, edges, source, sink, mode, level1_pool=level1_pool).solve()
    merged = {}
    for w, seq in paths:
        merged[tuple(seq)] = merged.get(tuple(seq), 0) + w
    return [(w, list(p)) for p, w in merged.items()]


def catfish_upper_bound(n, edges, source=0, sink=None):
    """The smaller of the decompositions of the two variants (level1_pool True / False)."""
    best = None
    for pool in (True, False):
        paths = catfish_decomposition(n, edges, source, sink, "full", level1_pool=pool)
        if best is None or len(paths) < len(best):
            best = paths
    return best

"""
A simplified Python version of the Catfish heuristic for minimum flow decomposition (MFD), used by `MinFlowDecomp`
as an upper bound and as a source of path weights for MFDW (option `optimize_with_catfish`, see `minflowdecomp.py`).

Catfish: Mingfu Shao and Carl Kingsford, "Theory and a heuristic for the minimum path flow decomposition problem",
IEEE/ACM Transactions on Computational Biology and Bioinformatics 16(2):658-670, 2019;
https://github.com/Kingsford-Group/catfish. This module is a reimplementation of its idea in Python, written from the
description of the algorithm in the paper and from its C++ source; some parts follow that source closely (the order
of the candidate equations, `_Equation.key`, and the subset-sum dynamic program), so its license applies to them:

    BSD 3-Clause License

    Copyright (c) 2017, Mingfu Shao
    All rights reserved.

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright notice, this
      list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimer in the documentation
      and/or other materials provided with the distribution.

    * Neither the name of the copyright holder nor the names of its
      contributors may be used to endorse or promote products derived from
      this software without specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
    AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
    DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
    FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
    DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
    SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
    CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
    OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

**The algorithm.** The flow is kept on a multigraph of *super-edges*: a super-edge u -> v of weight w stands for w
units of flow committed to follow one fixed subpath from u to v. Every operation keeps the flow conservation of the
multigraph, so every decomposition of it is a decomposition of the input flow. The operations are:

- *contraction of trivial vertices* (in-degree 1 or out-degree 1): exact, every decomposition routes the flow so;
- *equations* between edge weights, resolved by *merging* (committing flow to paths through both sides):
  level 0: an in-edge and an out-edge of the same vertex with equal weights;
  level 1: two edges of equal weight joined by a path of edges of weight >= w, or one edge whose weight is the sum of
  a subset of other weights (subset sum); level 2: the sum of two edges equal to the sum of a subset. Before
  resolving, an equation is also used to *resolve a vertex*: if the edges of one side all enter a vertex x that has
  exactly one other in-edge, the out-edges of x that cannot lead to the other side are fed by that in-edge;
- *greedy* on the rest: a maximum-bottleneck s-t path of the multigraph, repeatedly.

Simplifications with respect to Catfish: two edges are merged as "adjacent" only if they are adjacent in the current
multigraph (Catfish also makes them adjacent by reversing nested subgraphs, `nested_graph.cc`); only Catfish's default
(fast) mode. Integer flow values. On the catfish-LP benchmark graphs (simulated and Salmon) the decompositions have
about as many paths as those of the C++ Catfish in aggregate (the better of the two variants `level1_pool`).

The result is always checked (`CatfishModel.is_valid_solution`); it is a heuristic, i.e. an upper bound on the MFD.
"""

import time
from collections import defaultdict

import networkx as nx


class CatfishTimeout(Exception):
    """Raised inside the heuristic when its deadline is reached."""


class _MultiGraph:
    """The multigraph of super-edges on the nodes 0..n-1 (see the module documentation)."""

    def __init__(self, n_nodes: int, source: int, sink: int):
        self.n = n_nodes
        self.s, self.t = source, sink
        self.E = {}                      # edge id -> [u, v, w, seq]   (seq: the nodes from u to v, inclusive)
        self.inn = defaultdict(set)
        self.out = defaultdict(set)
        self.next_id = 0
        self.paths = []                  # the collected (weight, node sequence) s-t paths

    # ------------------------------------------------------------------ edits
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
        """Edge i keeps weight w; a parallel copy gets the rest. Returns the id of the rest (None if nothing is left)."""
        u, v, ww, seq = self.E[i]
        if ww == w:
            return None
        assert ww > w > 0
        self.E[i][2] = w
        return self.add(u, v, ww - w, seq)

    def merge_equal(self, x, y):
        """Edges x = (a, m), y = (m, b) of equal weights become one edge (a, b). Returns its id."""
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
        """Commits w units of flow to the chain p of consecutive edges: returns (the new edge, [the rest of each edge])."""
        rests = [self.split(e, w) for e in p]
        e = p[0]
        for f in p[1:]:
            e = self.merge_equal(e, f)
        return e, rests

    def collect(self, i):
        """Moves the s-t edge i to the output paths."""
        u, v, w, seq = self.E[i]
        assert u == self.s and v == self.t
        self.paths.append((w, seq))
        self.remove(i)

    def deg(self, x):
        return len(self.inn[x]) + len(self.out[x])

    # ------------------------------------------------------------------ reachability
    def reach(self, starts, target=None, forbidden=(), reverse=False):
        """The nodes reachable from `starts` (backwards if `reverse`) avoiding the `forbidden` edges; or, with
        `target`, whether `target` is reachable."""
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
        """The edges on some s-t path through edge i (reachable from its head, or reaching its tail), and i itself."""
        u, v = self.E[i][0], self.E[i][1]
        forward = self.reach([v])
        backward = self.reach([u], reverse=True)
        result = {i}
        for e, (a, b, _, _) in self.E.items():
            if a in forward or b in backward:
                result.add(e)
        return result

    def w_path(self, a, b, w):
        """A path with fewest edges from node a to node b using only edges of weight >= w (list of edge ids), or None."""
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

    def topological_order(self):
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
    """sum of the weights of the edges `s` = sum of the weights of the edges `t` (= `w`). `f`: 0 unresolved, 1 partly
    resolved, 2 resolved (or resolvable: adjacent / joined by a path), 3 a vertex was resolved with it; `a`, `d`: the
    numbers of adjacent and distant merges."""
    __slots__ = ("s", "t", "f", "a", "d", "w")

    def __init__(self, s, t, w=0):
        self.s, self.t, self.w = list(s), list(t), w
        self.f = self.a = self.d = 0

    def key(self):
        # the order of Catfish's equation_cmp2: f descending, distant ascending, size ascending, weight ascending
        return (-self.f, self.d, len(self.s) + len(self.t), self.w)


class CatfishHeuristic:
    """
    `CatfishHeuristic(n, edges, source, sink).solve()` returns a list of `(weight, [nodes])` s-t paths decomposing the
    flow of the DAG on the nodes 0..n-1 with arcs `edges = [(u, v, flow), ...]` (integer flows, conserved at every node
    except `source` and `sink`; parallel arcs allowed).

    - `mode`: `"full"` (equations, then the greedy) or `"greedy"` (the greedy only);
    - `level1_pool`: `True` as Catfish (at level 1, the equal-weight candidates and the subset-sum equations are pooled
      and the best one is resolved); `False`: the equal-weight candidates are dropped unless one fires (a variant,
      better on simulated graphs, worse on Salmon graphs);
    - `max_subset_sum_bits`: the subset-sum equations are skipped when (largest weight) x (number of edges) exceeds it;
    - `deadline`: a `time.perf_counter()` value; `solve()` raises `CatfishTimeout` when it is reached.
    """

    def __init__(self, n, edges, source=0, sink=None, mode="full", max_subset_sum_bits=1 << 22, level1_pool=True,
                 deadline=None):
        if mode not in ("full", "greedy"):
            raise ValueError(f"mode must be 'full' or 'greedy', not {mode!r}")
        self.G = _MultiGraph(n, source, n - 1 if sink is None else sink)
        for u, v, f in edges:
            f = int(round(f))
            if f > 0:
                self.G.add(u, v, f, [u, v])
        self.mode = mode
        self.max_bits = max_subset_sum_bits
        self.level1_pool = level1_pool
        self.deadline = deadline

    def _check_time(self):
        if self.deadline is not None and time.perf_counter() > self.deadline:
            raise CatfishTimeout()

    # ------------------------------------------------------------------ driver
    def solve(self):
        self._contract_trivial_vertices()
        if self.mode == "full":
            while True:
                self._check_time()
                if self._contract_trivial_vertices():
                    continue
                if self._equations(0) or self._equations(1) or self._equations(2):
                    continue
                break
        self._greedy()
        return [(w, seq) for w, seq in self.G.paths]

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
                if (len(ins) >= 2 and len(outs) >= 2) or not ins or not outs:
                    continue
                self._resolve(_Equation(ins, outs))
                again = changed = True
        self._collect_st_edges()
        return changed

    def _collect_st_edges(self):
        G = self.G
        for e in [e for e in G.out[G.s] if G.E[e][1] == G.t]:
            G.collect(e)

    def _is_st_edge(self, e):
        return self.G.E[e][0] == self.G.s and self.G.E[e][1] == self.G.t

    # ------------------------------------------------------------------ equations
    def _equations(self, level):
        """Identifies the equations of `level` and resolves the best one. Returns whether the multigraph was changed
        so that the search restarts (an equation fully resolved, or a vertex resolved)."""
        if level == 0:
            eqns = self._identify_level0()
        elif level == 1:
            # (as in Catfish: the equal-weight candidates and the subset sums are pooled, unless an equation already
            # fired: an adjacent pair, or a vertex resolved with an equation)
            fired, eqns = self._identify_equal_weights()
            if not fired:
                eqns = (eqns if self.level1_pool else []) + self._identify_subset_sums()
        else:
            eqns = self._identify_pair_sums()
        if not eqns:
            return False
        eqns.sort(key=_Equation.key)
        best = eqns[0]
        if best.f == 3:  # a vertex was already resolved with an equation
            return True
        self._resolve(best)
        return best.f >= 2

    def _identify_level0(self):
        G = self.G
        for x in range(G.n):
            if G.deg(x) == 0 or len(G.inn[x]) == 1 or len(G.out[x]) == 1:
                continue
            first_out_of_weight = {}
            for e in sorted(G.out[x]):
                first_out_of_weight.setdefault(G.w(e), e)
            for e in sorted(G.inn[x], key=lambda e: (G.w(e), e)):
                if G.w(e) in first_out_of_weight:
                    eq = _Equation([e], [first_out_of_weight[G.w(e)]], G.w(e))
                    eq.f, eq.a = 2, 1
                    return [eq]
        return []

    def _adjacent(self, x, y):
        G = self.G
        return G.E[x][1] == G.E[y][0] or G.E[y][1] == G.E[x][0]

    def _distant(self, x, y, w):
        """The chain of edges x, ..., y (or y, ..., x) joined by a path of edges of weight >= w, or None."""
        G = self.G
        ux, vx = G.E[x][0], G.E[x][1]
        uy = G.E[y][0]
        vy = G.E[y][1]
        if G.path_exists(vy, ux):
            p = self._distant(y, x, w)
            return p[::-1] if p is not None else None
        if not G.path_exists(vx, uy):
            return None
        middle = G.w_path(vx, uy, w)
        if middle is None:
            return None
        return [x] + middle + [y]

    def _identify_equal_weights(self):
        """Level 1, first part: pairs of edges of equal weight. Returns (fired, equations)."""
        G = self.G
        by_weight = defaultdict(list)
        for e in sorted(G.E):
            if not self._is_st_edge(e):
                by_weight[G.w(e)].append(e)
        eqns = []
        for w in sorted(by_weight):
            same = by_weight[w]
            for i in range(len(same)):
                self._check_time()
                for j in range(i + 1, len(same)):
                    eq = _Equation([same[i]], [same[j]], w)
                    if self._adjacent(same[i], same[j]):
                        eq.f, eq.a = 2, 1
                        return True, [eq]
                    eq.f = 2 if self._distant(same[i], same[j], w) is not None else 1
                    eq.d = 1
                    self._resolve_vertex(eq)
                    eqns.append(eq)
                    if eq.f == 3:
                        return True, eqns
        return False, eqns

    def _subset_sum_equations(self, targets):
        """For every (weight, id) of `targets`, one subset of the edge weights summing to it (Catfish's dynamic program:
        the subset using the shortest prefix of the edges sorted by weight). Returns [(target id, [edge ids])]."""
        G = self.G
        items = sorted((G.w(e), e) for e in G.E if not self._is_st_edge(e) and G.w(e) > 0)
        if not items or not targets:
            return []
        upper = max(w for w, _ in targets)
        if upper * (len(items) + 1) > self.max_bits:
            return []
        mask = (1 << (upper + 1)) - 1
        reachable = [1]  # reachable[i]: bitset of the sums of subsets of the first i items
        for w, _ in items:
            reachable.append((reachable[-1] | (reachable[-1] << w)) & mask)
        result = []
        for target_weight, target_id in sorted(targets):
            if not (reachable[-1] >> target_weight) & 1:
                continue
            self._check_time()
            subset, x, high = [], target_weight, len(items)
            while x > 0:
                i = next(i for i in range(1, high + 1) if (reachable[i] >> x) & 1)
                subset.append(items[i - 1][1])
                x -= items[i - 1][0]
                high = i - 1
            result.append((target_id, subset))
        return result

    def _mergeable(self, eq):
        G = self.G
        if not eq.s or not eq.t:
            return False
        around_s = set().union(*(G.edges_around(e) for e in eq.s))
        around_t = set().union(*(G.edges_around(e) for e in eq.t))
        return all(e in around_t for e in eq.s) and all(e in around_s for e in eq.t)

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
        """Keeps a subset-sum equation if it is mergeable and nontrivial; returns whether a vertex was resolved."""
        self._check_time()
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

    def _identify_subset_sums(self):
        """Level 1, second part: one edge weight = the sum of a subset of the other weights."""
        G = self.G
        targets = [(G.w(e), e) for e in G.E if not self._is_st_edge(e) and G.w(e) > 0]
        eqns = []
        for target_id, subset in self._subset_sum_equations(targets):
            if len(subset) == 1:
                continue
            eq = _Equation([target_id], subset, G.w(target_id))
            if self._finish_identified(eq, eqns):
                return eqns
        return eqns

    def _identify_pair_sums(self):
        """Level 2: the sum of the weights of two edges = the sum of a subset of the other weights."""
        G = self.G
        edges = sorted(e for e in G.E if not self._is_st_edge(e) and G.w(e) > 0)
        pairs = [(edges[i], edges[j]) for i in range(len(edges)) for j in range(i + 1, len(edges))]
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
        eq.a = eq.d = 0
        eq.f = self._resolve_sides(list(eq.s), list(eq.t), eq)

    def _commit(self, chain, x_first, s, t, i, j):
        """Commits flow to the chain of edges from s[i] to t[j] (or from t[j] to s[i]), of the smaller weight of the
        two, and replaces s[i] and t[j] by their rests."""
        G = self.G
        w = min(G.w(s[i]), G.w(t[j]))
        e, rests = G.split_merge_path(chain, w)
        if self._is_st_edge(e):
            G.collect(e)
        rest_x, rest_y = (rests[0], rests[-1]) if x_first else (rests[-1], rests[0])
        s[i:i + 1] = [rest_x] if rest_x is not None else []
        t[j:j + 1] = [rest_y] if rest_y is not None else []

    def _resolve_sides(self, s, t, eq):
        """Merges the edges of the two sides, first adjacent pairs, then pairs joined by a path of heavy-enough edges.
        Returns 2 if both sides are used up, 1 if some merge was done, 0 otherwise."""
        G = self.G
        while True:
            if not s and not t:
                return 2
            if not s or not t:
                return 1 if (eq.a + eq.d) > 0 else 0
            done = False
            for i, x in enumerate(s):
                for j, y in enumerate(t):
                    if self._adjacent(x, y):
                        x_first = G.E[x][1] == G.E[y][0]
                        self._commit([x, y] if x_first else [y, x], x_first, s, t, i, j)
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
                    p = self._distant(x, y, min(G.w(x), G.w(y)))
                    if p is None or any(e in S for e in p[1:-1]):
                        continue
                    self._commit(p, p[0] == x, s, t, i, j)
                    eq.d += 1
                    done = True
                    break
                if done:
                    break
            if not done:
                return 1 if (eq.a + eq.d) > 0 else 0

    def _resolve_vertex(self, eq):
        if self._resolve_vertex_in(eq) or self._resolve_vertex_out(eq):
            return True
        eq.s, eq.t = eq.t, eq.s
        ok = self._resolve_vertex_in(eq) or self._resolve_vertex_out(eq)
        eq.s, eq.t = eq.t, eq.s
        return ok

    def _resolve_vertex_in(self, eq):
        """The edges of S all enter vertex x, which has exactly one other in-edge e2: the out-edges of x that cannot
        lead to the edges of T are fed by e2, if their total weight allows it."""
        G = self.G
        if not eq.s:
            return False
        x = G.E[eq.s[0]][1]
        if any(G.E[e][1] != x for e in eq.s):
            return False
        if not all(G.path_exists(x, G.E[y][0]) for y in eq.t):
            return False
        if len(G.inn[x]) != 1 + len(eq.s):
            return False
        e2 = next(e for e in G.inn[x] if e not in eq.s)
        leading_to_t = set(eq.t)
        for y in eq.t:
            back = G.reach([G.E[y][0]], reverse=True)
            leading_to_t |= {e for e, (a, b, _, _) in G.E.items() if b in back}
        fed = [e for e in sorted(G.out[x]) if e not in leading_to_t]
        if not fed or sum(G.w(e) for e in fed) > G.w(e2):
            return False
        current = e2
        for e in fed:
            rest = G.split(current, G.w(e))
            G.merge_equal(current, e)
            current = rest
        eq.f = 3
        self._collect_st_edges()
        return True

    def _resolve_vertex_out(self, eq):
        """Symmetric to `_resolve_vertex_in`: the edges of T all leave vertex y, which has exactly one other out-edge."""
        G = self.G
        if not eq.t:
            return False
        y = G.E[eq.t[0]][0]
        if any(G.E[e][0] != y for e in eq.t):
            return False
        if not all(G.path_exists(G.E[x][1], y) for x in eq.s):
            return False
        if len(G.out[y]) != 1 + len(eq.t):
            return False
        e2 = next(e for e in G.out[y] if e not in eq.t)
        coming_from_s = set(eq.s)
        for x in eq.s:
            forward = G.reach([G.E[x][1]])
            coming_from_s |= {e for e, (a, b, _, _) in G.E.items() if a in forward}
        fed = [e for e in sorted(G.inn[y]) if e not in coming_from_s]
        if not fed or sum(G.w(e) for e in fed) > G.w(e2):
            return False
        current = e2
        for e in fed:
            rest = G.split(current, G.w(e))
            G.merge_equal(e, current)
            current = rest
        eq.f = 3
        self._collect_st_edges()
        return True

    # ------------------------------------------------------------------ greedy
    def _greedy(self):
        G = self.G
        while True:
            self._check_time()
            self._collect_st_edges()
            if not G.E:
                return
            best = {G.s: (float("inf"), None)}  # node -> (bottleneck, last edge)
            for x in G.topological_order():
                if x not in best:
                    continue
                bx = best[x][0]
                for e in G.out[x]:
                    y, w = G.E[e][1], G.E[e][2]
                    value = min(bx, w)
                    if y not in best or value > best[y][0]:
                        best[y] = (value, e)
            if G.t not in best or best[G.t][1] is None:
                raise RuntimeError("catfish heuristic: flow not conserved (no s-t path with positive weight is left)")
            w, p, y = best[G.t][0], [], G.t
            while y != G.s:
                e = best[y][1]
                p.append(e)
                y = G.E[e][0]
            e, _ = G.split_merge_path(p[::-1], w)
            G.collect(e)


def catfish_decomposition(n, edges, source=0, sink=None, mode="full", level1_pool=True, deadline=None):
    """The paths of the heuristic, as a list of `(weight, [nodes])`, identical paths merged (see `CatfishHeuristic`)."""
    paths = CatfishHeuristic(n, edges, source, sink, mode, level1_pool=level1_pool, deadline=deadline).solve()
    merged = {}
    for w, seq in paths:
        merged[tuple(seq)] = merged.get(tuple(seq), 0) + w
    return [(w, list(p)) for p, w in merged.items()]


def catfish_upper_bound(n, edges, source=0, sink=None, deadline=None):
    """The decomposition with fewer paths of the two variants (`level1_pool` True, then False)."""
    best = None
    for pool in (True, False):
        paths = catfish_decomposition(n, edges, source, sink, "full", level1_pool=pool, deadline=deadline)
        if best is None or len(paths) < len(best):
            best = paths
    return best


class CatfishModel:
    """
    The heuristic on a flowpaths DAG, with the interface of `mfdbounds.MFDWModel` (`solve()`, `is_solved()`,
    `get_solution()`, `is_valid_solution()`, `solve_statistics`), so that `MinFlowDecomp` can use its decomposition as an
    incumbent (upper bound) of the loop over k, and its weights as candidate weights of MFDW.

    Parameters
    ----------
    - `G: nx.DiGraph`: the DAG, with flow values in the edge attribute `flow_attr`: non-negative integers, conserved at
      every node that is neither a source nor a sink (for node-weighted graphs, pass the node-expanded graph).
    - `flow_attr: str`.
    - `time_limit: float`: on the whole heuristic (both variants); when reached, no decomposition is returned.
    - `variants: tuple`: the values of `level1_pool` to run (the decomposition with fewest paths is kept).

    Raises `ValueError` if the flow values are not non-negative integers or are not conserved, or if an edge has no
    flow value.
    """

    def __init__(self, G, flow_attr: str, time_limit: float = None, variants: tuple = (True, False)):
        import flowpaths.stdag as stdag
        from flowpaths.utils import mfdbounds

        self.G = G
        self.stG = stdag.stDAG(G)
        self.flow_attr = flow_attr
        self.time_limit = time_limit
        self.variants = tuple(variants)
        self.flows = {}
        for u, v, data in G.edges(data=True):
            f = data.get(flow_attr, None)
            if f is None:
                raise ValueError(f"the edge {(u, v)} has no flow value")
            if f < 0 or not mfdbounds.is_integral(f):
                raise ValueError("the catfish heuristic needs non-negative integer flow values")
            self.flows[(u, v)] = int(round(f))
        # the excess of every node: positive only at the sources of G, negative only at its sinks
        self._excess = defaultdict(int)
        for (u, v), f in self.flows.items():
            self._excess[u] += f
            self._excess[v] -= f
        for v, excess in self._excess.items():
            if (excess > 0 and G.in_degree(v) > 0) or (excess < 0 and G.out_degree(v) > 0):
                raise ValueError("the flow is not conserved (the catfish heuristic needs a flow)")
        self.solve_statistics = {}
        self._solution = None
        self._is_solved = False

    def solve(self) -> bool:
        start = time.perf_counter()
        deadline = None if self.time_limit is None else start + self.time_limit
        # The multigraph of the heuristic: on G itself if the flow has one source and one sink (as Catfish's input),
        # otherwise on the stDAG, whose source and sink edges carry the excesses. The nodes are numbered in a
        # topological order (ties by their order in the graph).
        positive = [v for v, x in self._excess.items() if x > 0]
        negative = [v for v, x in self._excess.items() if x < 0]
        single = len(positive) == 1 and len(negative) == 1
        H = self.G if single else self.stG
        position = {v: i for i, v in enumerate(H.nodes())}
        nodes = list(nx.lexicographical_topological_sort(H, key=lambda v: position[v]))
        index = {v: i for i, v in enumerate(nodes)}
        edges = [(index[u], index[v], f) for (u, v), f in self.flows.items() if f > 0]
        if single:
            source, sink = index[positive[0]], index[negative[0]]
        else:
            source, sink = index[self.stG.source], index[self.stG.sink]
            for v, excess in self._excess.items():
                if excess > 0:
                    edges.append((source, index[v], excess))
                elif excess < 0:
                    edges.append((index[v], sink, -excess))
        best = None
        status = "ok"
        try:
            for pool in self.variants:
                paths = catfish_decomposition(len(nodes), edges, source, sink, "full", level1_pool=pool,
                                              deadline=deadline)
                self.solve_statistics[f"catfish_num_paths_pool={pool}"] = len(paths)
                if best is None or len(paths) < len(best):
                    best = paths
        except CatfishTimeout:
            status = "timeout"
        except (RuntimeError, AssertionError) as error:  # (defensive: the flow was checked in the constructor)
            status = f"error: {error}"
        self.solve_statistics["catfish_status"] = status
        self.solve_statistics["catfish_time"] = time.perf_counter() - start
        if best is None:
            return False
        trim = (lambda p: p) if single else (lambda p: p[1:-1])
        solution = {"paths": [[nodes[i] for i in trim(p)] for _, p in best], "weights": [w for w, _ in best]}
        if not self._is_valid_decomposition(solution):
            self.solve_statistics["catfish_status"] = "invalid"
            return False
        self._solution = solution
        self._is_solved = True
        self.solve_statistics["catfish_num_paths"] = len(solution["paths"])
        return True

    def accept_shorter_decomposition(self, solution: dict) -> bool:
        """Replace the decomposition by `solution` (e.g. its junction refinement) only if `solution` is a valid integer
        decomposition with fewer paths; returns whether it was replaced."""
        if (not self._is_solved or len(solution["paths"]) >= len(self._solution["paths"])
                or len(solution["paths"]) != len(solution["weights"])
                or any(w != int(w) for w in solution["weights"]) or not self._is_valid_decomposition(solution)):
            return False
        self._solution = {"paths": [list(p) for p in solution["paths"]], "weights": list(solution["weights"])}
        self.solve_statistics["catfish_num_paths"] = len(solution["paths"])
        return True

    def _is_valid_decomposition(self, solution: dict) -> bool:
        explained = {e: 0 for e in self.flows}
        for path, weight in zip(solution["paths"], solution["weights"]):
            if weight <= 0 or len(path) == 0:
                return False
            if not self.stG.has_edge(self.stG.source, path[0]) or not self.stG.has_edge(path[-1], self.stG.sink):
                return False
            for e in zip(path[:-1], path[1:]):
                if e not in explained:
                    return False
                explained[e] += weight
        return all(explained[e] == f for e, f in self.flows.items())

    def is_solved(self) -> bool:
        return self._is_solved

    def get_solution(self, remove_empty_paths: bool = True) -> dict:
        if not self._is_solved:
            raise Exception("The catfish heuristic found no decomposition.")
        return {"paths": [list(p) for p in self._solution["paths"]], "weights": list(self._solution["weights"])}

    def get_weights(self) -> list:
        """The distinct path weights of the decomposition (sorted)."""
        return sorted(set(self._solution["weights"])) if self._is_solved else []

    def is_valid_solution(self, tolerance: float = 0) -> bool:
        return self._is_solved and self._is_valid_decomposition(self._solution)

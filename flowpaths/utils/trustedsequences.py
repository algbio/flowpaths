"""
**U-trusted sequences** (budgeted flow-safe sequences) for [k-Least Absolute Errors](k-least-absolute-errors.md) on
DAGs, used by the option `optimize_with_objective_bound_trusted_sequences` of `ObjectiveBoundTrustedEdgesMixin`
(`flowpaths/utils/objectivebound.py`). Notes: `notes/14_flow_safe_sequences.md` §5 (definitions, proof, experiments).

**Setting.** $G$ is an `stDAG` with source $s$ and sink $t$. The *observed* edges $E_{obs}$ are those whose error counts
in the objective (not ignored, not additional, not incident to $s$ or $t$, error scaling $c_e > 0$), with flow values
$f(e)$. A *solution* is any finite family of weighted $s$-$t$ paths, with explained flow $g$ ($g(e)$ = the total weight of
the paths through $e$), and cost $\\sum_{e \\in E_{obs}} c_e |f(e) - g(e)|$. Reachability $\\leq$ is taken in the whole
graph $G$ (a solution can use edges of flow 0, or unobserved edges).

**Definitions.** For a chain $S = (e_1, \\dots, e_k)$ of distinct edges, $e_i = (u_i, v_i)$, $v_i \\leq u_{i+1}$, let
$I_j = [v_j, u_{j+1}]$ ($1 \\leq j < k$) be its gap intervals. Give every observed edge capacity $f(e)$ and every
unobserved edge capacity $\\infty$. The *forward* and *backward leakage* of gap $j$ are
$$\\lambda^+_j = \\min\\{ c(\\delta^+(Y) \\setminus e_{j+1}) : \\{v_j, u_{j+1}\\} \\subseteq Y \\subseteq I_j \\}, \\qquad
  \\lambda^-_j = \\min\\{ c(\\delta^-(Y) \\setminus e_j) : \\{v_j, u_{j+1}\\} \\subseteq Y \\subseteq I_j \\}.$$
For an observed pivot $e_p$, $\\mathrm{exc}^p_f(S) = f(e_p) - \\sum_{j < p} \\lambda^-_j - \\sum_{j \\geq p} \\lambda^+_j$,
and $\\mathrm{exc}_f(S) = \\max_p \\mathrm{exc}^p_f(S)$ over the observed pivots ($-\\infty$ if none, or if $S$ is not a
chain).

**Proposition.** If $\\mathrm{exc}_f(S) > U / c_{\\min}$, where $c_{\\min}$ is the smallest error scaling of an observed
edge, then every solution of cost at most $U$ has a path of positive weight containing $S$. For $k = 1$ this is the
trusted-edge rule $f(e) > U$ of $T(U)$. The proof (a leakage argument on $g$, and $|\\mathrm{exc}_g - \\mathrm{exc}_f|
\\leq \\|g - f\\|_1$ on distinct observed edges) is in the notes.

**Computation.** $\\lambda^+_j = c(\\delta^+(u_{j+1}) \\setminus e_{j+1}) + \\mu^+(v_j, u_{j+1})$, where $\\mu^+(v, u)$ is a
maximum flow from $v$ inside $[v, u] \\setminus \\{u\\}$ to a super-sink collecting the edges that leave $[v, u]$ (the edges
into $u$ are internal); symmetrically for $\\lambda^-_j$ on the reverse graph. The gaps of a sequence are disjoint, so a
test costs at most two max flows on $G$ in total. Both are memoized per pair of nodes.

**Completeness along a solution.** If a solution $H$ has cost at most $U$, then every $U$-trusted sequence lies in a
path of positive weight of $H$. So the candidates of the extension of a seed are the edges of the paths of $H$ containing
the seed (the heaviest one first). The soundness never depends on the candidates, only on the test.
"""

import time

from flowpaths.research.flowsafesequences import _max_flow, is_subsequence

NEG_INF = float("-inf")
# Relative tolerance of the comparisons with the threshold, and of the max flows
RELATIVE_TOLERANCE = 1e-9


class BudgetedSequences:
    """
    The $U$-trusted sequences of a (not necessarily conserving) flow on an `stDAG` (see the module documentation).

    Args:
        G: the `stDAG` (all its edges are used for reachability).
        flows: dict observed edge -> flow value $f(e) \\geq 0$; the other edges of `G` are unobserved (capacity infinity).
        threshold: a sequence is trusted iff its excess is `> threshold` (e.g. $U / c_{\\min}$, with a tiny slack).
    """

    def __init__(self, G, flows: dict, threshold: float):
        import networkx as nx
        self.G = G
        self.source, self.sink = G.source, G.sink
        self.threshold = float(threshold)
        self.f = {tuple(e): max(0.0, float(v)) for e, v in flows.items() if G.has_edge(*e)}
        scale = max([1.0, abs(self.threshold)] + list(self.f.values()))
        self.tol = RELATIVE_TOLERANCE * scale
        # "infinite" capacity of the unobserved edges: larger than every finite cut
        self.big = 4.0 * (sum(self.f.values()) + abs(self.threshold) + 1.0)
        self.nodes = list(nx.topological_sort(G))
        self.idx = {v: i for i, v in enumerate(self.nodes)}
        self.out = {v: [] for v in self.nodes}
        self.inn = {v: [] for v in self.nodes}
        for (u, v) in G.edges():
            c = self.f.get((u, v), self.big)
            self.out[u].append((v, c))
            self.inn[v].append((u, c))
        # reachability bitsets over all edges (bit i = node self.nodes[i])
        self.rf, self.rt = {}, {}
        for v in reversed(self.nodes):
            mask = 1 << self.idx[v]
            for (w, _) in self.out[v]:
                mask |= self.rf[w]
            self.rf[v] = mask
        for v in self.nodes:
            mask = 1 << self.idx[v]
            for (w, _) in self.inn[v]:
                mask |= self.rt[w]
            self.rt[v] = mask
        self._mu_out, self._mu_in = {}, {}
        self.num_max_flows = 0

    # ---------------------------------------------------------------- basic predicates
    def reaches(self, a, b) -> bool:
        return (self.rf[a] >> self.idx[b]) & 1 == 1

    def is_observed(self, e) -> bool:
        return tuple(e) in self.f

    def capacity(self, e) -> float:
        return self.f.get(tuple(e), self.big)

    def is_chain(self, seq) -> bool:
        if len(seq) == 0 or len(set(seq)) != len(seq):
            return False
        if not all(self.G.has_edge(*e) for e in seq):
            return False
        return all(self.reaches(a[1], b[0]) for a, b in zip(seq[:-1], seq[1:]))

    # ---------------------------------------------------------------- leakages
    def _gap_max_flow(self, v, u, forward: bool) -> float:
        """$\\mu^+(v, u)$ (forward) or $\\mu^-(v, u)$ (backward): see the module documentation."""
        if v == u:
            return 0.0
        memo = self._mu_out if forward else self._mu_in
        key = (v, u)
        if key in memo:
            return memo[key]
        interval = self.rf[v] & self.rt[u]
        idx = self.idx
        start, avoid = (v, u) if forward else (u, v)
        nbrs = self.out if forward else self.inn
        local = {start: 0}
        order = [start]
        arcs, sink_cap = [], {}
        queue = [start]
        head = 0
        while head < len(queue):
            x = queue[head]
            head += 1
            for (y, c) in nbrs[x]:
                if y == avoid:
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
        memo[key] = value
        return value

    def _out_part(self, u, e_next) -> float:
        """$c(\\delta^+(u) \\setminus e_{next})$."""
        return sum(c for (w, c) in self.out[u] if (u, w) != e_next)

    def _in_part(self, v, e_prev) -> float:
        """$c(\\delta^-(v) \\setminus e_{prev})$."""
        return sum(c for (w, c) in self.inn[v] if (w, v) != e_prev)

    def forward_leak(self, a, b, exact: bool = True) -> float:
        """$\\lambda^+$ of the gap between the consecutive edges `a` and `b` (a lower bound if not `exact`)."""
        value = self._out_part(b[0], b)
        if exact and value < self.big / 2:
            value += self._gap_max_flow(a[1], b[0], True)
        return value

    def backward_leak(self, a, b, exact: bool = True) -> float:
        """$\\lambda^-$ of the gap between the consecutive edges `a` and `b` (a lower bound if not `exact`)."""
        value = self._in_part(a[1], a)
        if exact and value < self.big / 2:
            value += self._gap_max_flow(a[1], b[0], False)
        return value

    # ---------------------------------------------------------------- excess
    def _excess_from_leaks(self, seq, fwd: list, bwd: list):
        """`(max_p exc^p, p)` from the leakages of the gaps (`fwd[j]`, `bwd[j]` for the gap between seq[j], seq[j+1])."""
        k = len(seq)
        total_fwd = sum(fwd)
        best, best_p = NEG_INF, None
        before = 0.0   # sum of bwd[j] for j < p
        after = total_fwd  # sum of fwd[j] for j >= p
        for p in range(k):
            if p > 0:
                before += bwd[p - 1]
                after -= fwd[p - 1]
            e = seq[p]
            if e in self.f:
                value = self.f[e] - before - after
                if value > best:
                    best, best_p = value, p
        if best <= -self.big / 4:
            return NEG_INF, None
        return best, best_p

    def leaks(self, seq, exact: bool = True):
        fwd = [self.forward_leak(a, b, exact) for a, b in zip(seq[:-1], seq[1:])]
        bwd = [self.backward_leak(a, b, exact) for a, b in zip(seq[:-1], seq[1:])]
        return fwd, bwd

    def excess(self, seq) -> float:
        """$\\mathrm{exc}_f(S)$ (see the module documentation); `-inf` if `seq` is not a chain or has no observed edge."""
        seq = [tuple(e) for e in seq]
        if not self.is_chain(seq):
            return NEG_INF
        fwd, bwd = self.leaks(seq)
        return self._excess_from_leaks(seq, fwd, bwd)[0]

    def is_trusted(self, seq) -> bool:
        return self.excess(seq) > self.threshold + self.tol

    # ---------------------------------------------------------------- extension
    def insertion_position(self, seq, e):
        """Index at which `e` can be inserted in the chain `seq` (keeping it a chain), or `None`."""
        pos = 0
        while pos < len(seq) and self.reaches(seq[pos][1], e[0]):
            pos += 1
        for j in range(pos, len(seq)):
            if not self.reaches(e[1], seq[j][0]):
                return None
        return pos

    def extend(self, seq, candidates, deadline: float = None, max_passes: int = 3):
        """
        Extends the $U$-trusted sequence `seq` by inserting the `candidates` (in this order) while the excess stays
        above the threshold. The excess is a maximum over pivots, so an insertion can make an earlier rejected candidate
        insertable: the pass is repeated (at most `max_passes` times) while it inserts something. Returns
        `(sequence, excess)`, or `(None, excess)` if `seq` is not trusted. Stops at `deadline`, returning the current
        (trusted) sequence.
        """
        seq = [tuple(e) for e in seq]
        if not self.is_chain(seq):
            return None, NEG_INF
        fwd, bwd = self.leaks(seq)
        exc, _ = self._excess_from_leaks(seq, fwd, bwd)
        limit = self.threshold + self.tol
        if exc <= limit:
            return None, exc
        present = set(seq)
        candidates = [tuple(e) for e in candidates]
        for _ in range(max_passes):
            inserted = False
            for e in candidates:
                if e in present or not self.G.has_edge(*e):
                    continue
                if deadline is not None and time.perf_counter() > deadline:
                    return seq, exc
                pos = self.insertion_position(seq, e)
                if pos is None:
                    continue
                new_seq = seq[:pos] + [e] + seq[pos:]
                # the gaps that change: the old gap pos-1 (if 0 < pos < len) is replaced by (seq[pos-1], e), (e, seq[pos])
                new_gaps = ([(seq[pos - 1], e)] if pos > 0 else []) + ([(e, seq[pos])] if pos < len(seq) else [])
                lo = max(pos - 1, 0)
                hi = pos if 0 < pos < len(seq) else lo

                def splice(old, new):
                    return old[:lo] + new + old[hi:]

                # cheap upper bound on the new excess: the leakages without their max-flow parts
                bound, _ = self._excess_from_leaks(
                    new_seq,
                    splice(fwd, [self.forward_leak(a, b, exact=False) for a, b in new_gaps]),
                    splice(bwd, [self.backward_leak(a, b, exact=False) for a, b in new_gaps]))
                if bound <= limit:
                    continue
                nf = splice(fwd, [self.forward_leak(a, b) for a, b in new_gaps])
                nb = splice(bwd, [self.backward_leak(a, b) for a, b in new_gaps])
                new_exc, _ = self._excess_from_leaks(new_seq, nf, nb)
                if new_exc > limit:
                    seq, fwd, bwd, exc = new_seq, nf, nb, new_exc
                    present.add(e)
                    inserted = True
            if not inserted:
                break
        return seq, exc

    # ---------------------------------------------------------------- candidates
    def corridor(self, seq) -> set:
        """The edges of `G` on some s-t path containing the chain `seq`."""
        seq = [tuple(e) for e in seq]
        if not self.is_chain(seq):
            return set()
        idx = self.idx
        first, last = seq[0][0], seq[-1][1]
        gaps = [(a[1], b[0]) for a, b in zip(seq[:-1], seq[1:])]
        result = set(seq)
        for (x, y) in self.G.edges():
            if (self.rt[first] >> idx[y]) & 1 or (self.rf[last] >> idx[x]) & 1:
                result.add((x, y))
                continue
            for (a, b) in gaps:
                if (self.rf[a] >> idx[x]) & 1 and (self.rt[b] >> idx[y]) & 1:
                    result.add((x, y))
                    break
        return result

    def topological_key(self, e):
        return (self.idx[e[0]], self.idx[e[1]])


def path_edges(G, walk: list) -> list:
    """The edges of the s-t path of `G` through the nodes `walk` (without `G.source` and `G.sink`)."""
    if len(walk) == 0:
        return []
    nodes = [G.source] + list(walk) + [G.sink]
    return list(zip(nodes[:-1], nodes[1:]))


def candidates_from_solution(bs: BudgetedSequences, seed: list, solution_paths: list):
    """
    The candidates for the extension of `seed` along a solution of cost at most U: the edges of the heaviest path of
    `solution_paths` (a list of `(edges, weight)`) containing the seed, then the edges of the other such paths, in
    topological order. Returns `None` if no path contains the seed (impossible if the seed is U-trusted and the solution
    has cost at most U, up to rounding).
    """
    containing = [(w, p) for (p, w) in solution_paths if is_subsequence(seed, p)]
    if len(containing) == 0:
        return None
    containing.sort(key=lambda item: -item[0])
    first = list(containing[0][1])
    in_first = set(first)
    rest = {e for (_, p) in containing[1:] for e in p if e not in in_first}
    return first + sorted(rest, key=bs.topological_key)

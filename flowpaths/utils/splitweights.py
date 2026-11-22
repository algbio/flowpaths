"""
**Split weights** at $k = t + j$ for exact flow decomposition on DAGs (`MinFlowDecomp`, the loop over $k$). The theory
and the experiments are in `notes/28_split_weights_and_cut_ordering.md`; this module documentation states the facts and
the proofs that the code relies on.

## 1. One-crossing cuts

Let $F$ be the exact (constrained) edges with their integer values $f$, $D = \\{e \\in F : f(e) > 0\\}$ and
$Z = \\{e \\in F : f(e) = 0\\}$. A path of positive weight never uses an edge of $Z$. A set of edges $C$ is a
*one-crossing cut* if every source-to-sink path that avoids $Z$ (and uses an edge of $D$) contains exactly one edge of
$C$, and $C \\subseteq F$ up to *dead* edges (edges on no such path). Its *value multiset* is
$V(C) = \\{f(c) : c \\in C \\cap D\\}$, of size $t = |C \\cap D|$.

Two families are used (both are checked edge by edge in the code, `one_crossing_cuts()`):

- **Level cuts** (`stDAG.get_level_cuts()`): every source-to-sink path crosses each of them exactly once; a level cut is
  used only if all its edges are exact or dead.
- **Maximum antichains.** For a closed set $S$ of the residual graph of a minimum flow covering $D$ (see
  `flowpaths/utils/antichains.py` §2), no edge outside $Z$ enters $S$, and the edges of $D$ leaving $S$ form a maximum
  antichain $A(S)$. A path avoiding $Z$ starts in $S$ and ends outside, it cannot re-enter $S$, so it leaves $S$ exactly
  once; if all edges leaving $S$ are exact or dead, it leaves through an edge of $A(S)$. So *every maximum antichain is a
  one-crossing cut* when nothing is ignored (always in `MinFlowDecomp` without `edges_to_ignore`). Conversely a
  one-crossing cut is an antichain (no path contains two of its edges), so $t \\le w$ (the width). The cuts used are the
  leftmost and rightmost maximum antichains and, for every middle strongly connected component $X$ of the residual graph
  whose in- and out-values differ, the two closed sets $S_{\\min} \\cup \\mathrm{Reach}(X)$ and that set minus $X$ (whose
  antichains differ exactly by $X$, `antichains.py` §3).

## 2. The partition claim

**Claim.** Let a decomposition have exactly $k$ paths, all of positive weight, with weight multiset $W$, and let $C$ be a
one-crossing cut with value multiset $V$, $|V| = t$. Then $W$ *refines* $V$ with $k - t$ extra parts: the paths can be
grouped by the edge of $C \\cap D$ that they cross, every group is non-empty, and the weights of a group sum to the value
of its edge. **Proof.** Every positive path crosses exactly one edge of $C \\cap D$ (it avoids $Z$). The explained flow of
$c \\in C \\cap D$ is $f(c) > 0$, the sum of the weights of the paths crossing it, so its group is non-empty and sums to
$f(c)$. $\\square$

In the loop of `MinFlowDecomp`, when $k$ is reached no decomposition into fewer paths exists, so every decomposition into
$k$ paths has $k$ positive paths (notes/17 §2): the claim applies to all of them, for every one-crossing cut at once. A
multiset $W$ of $k$ positive numbers refining all the cuts with the right numbers of extra parts is a *candidate*.

- $j = 0$ ($k = t$): $W = V$ (the antichain weights of `antichains.py`).
- **No candidate** $\\Rightarrow$ no decomposition into $k$ positive paths (a lower-bound certificate, `split_lower_bound()`).
- **A complete candidate set** (all candidates enumerated) gives a set of values $\\Omega$ that contains every weight of
  every decomposition into $k$ paths. Then MFDW with exactly $k$ paths and weights $\\Omega$ (notes/17 §2: the paths of
  weight $\\omega$ form an integer flow, and conversely) **decides** $k$: a solution is an optimal decomposition, and
  infeasibility proves that $k$ is infeasible. Bounds on the multiplicities of the values (the smallest and largest
  multiplicity over the candidates) are valid rows of that MFDW.

## 3. Enumerating the candidates of two cuts (`pair_refinements()`)

Let $V_1$, $V_2$ have $j_1 = k - |V_1|$ and $j_2 = k - |V_2|$ extra parts ($1 \\le j_i \\le 2$). A refinement of $V$ with
$j$ extra parts is $W = (V - X) + U$, where $X \\subseteq V$ are the values that are split ($|X| = 1$ for $j = 1$; for
$j = 2$, one value into 3 parts or two values into 2 parts each) and $U$ are their parts. So a common refinement is
$W = M + U_1 = N + U_2$ with $M = V_1 - X_1$, $N = V_2 - X_2$. Let $P = M - N$ and $Q = N - M$ (multiset differences;
disjoint). Then $U_1 - U_2 = Q - P$ as signed multisets, hence

$$U_1 = Q + Z, \\qquad U_2 = P + Z, \\qquad Z = U_1 \\cap U_2,$$

with $|Z| = |U_1| - |Q|$. For every choice of $(X_1, X_2)$ and every assignment of the elements of $U_1$ to the groups of
$X_1$ and of $U_2$ to the groups of $X_2$, the group sums are linear equations in the unknowns $Z$. If they determine $Z$
(unique solution, positive, integer for integer weights), $W = M + U_1$ is a candidate; if they are consistent but leave a
degree of freedom, there are infinitely many candidates (*free*), and the enumeration of this pair is incomplete. Every
common refinement arises in this way, so a pair without a free system gives all candidates. Examples:

- $j_1 = j_2 = 1$, $V_1 \\ne V_2$: never free. With $x_i \\in V_i$ the split values, $|P| = 1$ ($P = \\{p\\}$, $Q = \\{q\\}$)
  gives $W = M + \\{q, x_1 - q\\}$ when $p + x_1 - q = x_2$; $|P| = 2$ gives $W = M + Q$ when $\\Sigma Q = x_1$,
  $\\Sigma P = x_2$. Hence at $k = w + 1$ with two maximum antichains of different values, there are at most
  $d_1 d_2$ candidates ($d_i$ = distinct values), and none at all if $|V_1 - V_2| > 3$.
- $V_1 = V_2$ (e.g. all maximum antichains have the same values): free ($W = V - x + \\{a, x - a\\}$ for every $a$).
- In general a common refinement with $j$ extra parts per cut exists only if $|V_1 - V_2| \\le 3j$.

The candidates of the best pair are then filtered by all other cuts (`refines()`, an exact test). The filtering only
removes multisets that cannot be the weights of a decomposition, so completeness is kept.

**Why $j = 2$ is rarely complete.** If $W$ is a common refinement with $j$ extra parts, then splitting any element of
$W$ gives common refinements with $j + 1$ extra parts, for every split value: a free family. So the candidates at
$k = w + 2$ can be finite only if there is none at $w + 1$ (for the pair used), i.e. when $k = w + 1$ is itself
excluded. (In the bipartite "transportation" view, with $W$ as the edges between the elements of $V_1$ and $V_2$ that
contain them, a cycle gives a free parameter and a forest determines the values; pushing along a cycle until a part
vanishes gives a refinement with one part less.)

## 4. An exact model for every $j$ (`SplitMFDWModel`)

In a refinement of $V$ with $j$ extra parts, the singleton groups have weights in $V$, and the non-singleton groups
have at most $|X| + j \\le 2j$ parts. So every decomposition into $k = t + j$ positive paths consists of $t - |X|$
paths whose weights are values of $V$ (with $n_v = c_V(v) - \\delta_v$ paths of value $v$, $\\sum_v \\delta_v = |X|$) and at
most $2j$ other paths, whose weights sum to $\\sum_v v\\,\\delta_v$ and are smaller than the value they split. The
model has an integer flow per distinct value of $V$ for the first ones (as MFDW) and $2j$ free path layers for the
others (activity $a_i$, weight $w_i$, and the product $\\pi_{e,i} = w_i x_{e,i}$ encoded as a flow of value $w_i$ on
the path of layer $i$, $\\pi_{e,i} \\le \\min(f(e), \\max V - 1)\\, x_{e,i}$, plus the McCormick rows, which speed it
up; with the McCormick rows alone, HiGHS declared a feasible instance with flow values up to 328,184 infeasible, bug
E49). Every
decomposition into $k$ positive paths maps to a solution, and every solution is a decomposition into $k$ paths: in the
loop of `MinFlowDecomp` (where every decomposition into $k$ paths has $k$ positive paths) it decides $k$. At $j = 0$
it is MFDW with the multiplicities of $V$: the antichain weights of `antichains.py`.
"""

import itertools
import time
from collections import Counter
from fractions import Fraction

import networkx as nx

from . import antichains
from . import mfdbounds
from .logging import logger

# Defaults of the optimization options (MinFlowDecomp)
optimize_with_split_weights = False
split_weights_max_extra = 2          # j = k - width for which the candidates are computed (1 or 2)
split_weights_time_limit = 2.0       # seconds for the enumeration (per k)
split_weights_mfdw_time_limit = 10.0  # seconds for the MFDW with exactly k paths over the complete candidate values
split_weights_max_values = 400       # no MFDW over more candidate values than this
use_split_weights_lowerbound = False  # the lower-bound certificate (no candidate at k = w + 1, w + 2)

# Limits of the enumeration (sound: fewer cuts only give more candidates)
MAX_MIDDLE_COMPONENTS = 60
MAX_FILTER_EXTRA = 3
MAX_PAIRS = 12
MAX_CANDIDATES = 2000


class SplitTimeout(Exception):
    pass


# ============================================================================================ multisets
def _sub(a: Counter, b: Counter) -> Counter:
    """a - b (multiset difference, non-negative)."""
    return a - b


def _contains(a: Counter, b: Counter) -> bool:
    return all(a[v] >= c for v, c in b.items())


def _size(a: Counter) -> int:
    return sum(a.values())


def _key(a: Counter) -> tuple:
    return tuple(sorted(a.elements()))


def _partition_into_groups(elements: list, sums: list) -> bool:
    """Whether the list of numbers `elements` can be split into len(sums) groups of at least 2 elements, the i-th
    summing to sums[i] (all elements used)."""
    if not sums:
        return not elements
    if sum(elements) != sum(sums) or len(elements) < 2 * len(sums):
        return False
    target = sums[0]
    n = len(elements)
    rest_groups = len(sums) - 1
    for size in range(2, n - 2 * rest_groups + 1):
        for combo in itertools.combinations(range(n), size):
            if sum(elements[i] for i in combo) != target:
                continue
            chosen = set(combo)
            if _partition_into_groups([elements[i] for i in range(n) if i not in chosen], sums[1:]):
                return True
    return False


def refines(W: Counter, V: Counter, extra: int) -> bool:
    """Whether the multiset `W` (positive integers) can be grouped into |V| non-empty groups with sums `V` (exact, for
    small `extra` = |W| - |V|)."""
    if _size(W) != _size(V) + extra or extra < 0:
        return False
    if sum(v * c for v, c in W.items()) != sum(v * c for v, c in V.items()):
        return False
    if extra == 0:
        return W == V
    # The values of V that are not singletons of W must be split (X contains them)
    missing = _sub(V, W)
    if _size(missing) > extra:
        return False
    others = sorted((V - missing).items())
    budget = extra - _size(missing)
    # X = missing + Y, Y a sub-multiset of V - missing with |Y| <= budget; the groups have sizes >= 2 and
    # sum(sizes - 1) = extra, so |X| <= extra
    candidates_y = [Counter()]
    if budget > 0:
        values = [v for v, c in others for _ in range(min(c, budget))]
        seen = set()
        for size in range(1, budget + 1):
            for combo in itertools.combinations(values, size):
                if combo not in seen:
                    seen.add(combo)
                    candidates_y.append(Counter(combo))
    for Y in candidates_y:
        X = missing + Y
        singles = V - X
        if not _contains(W, singles):
            continue
        rest = list((W - singles).elements())
        if len(rest) != _size(X) + extra:
            continue
        if _partition_into_groups(sorted(rest, reverse=True), sorted(X.elements(), reverse=True)):
            return True
    return False


# ============================================================================================ pairs of cuts
def _split_patterns(V: Counter, j: int):
    """The (X, sizes) of the refinements of V with j extra parts: X a multiset of values of V (as a sorted tuple) and
    the group sizes (>= 2, sum(sizes - 1) = j)."""
    values = sorted(V)
    if j == 1:
        for x in values:
            yield (x,), (2,)
    elif j == 2:
        for x in values:
            yield (x,), (3,)
        for a, b in itertools.combinations_with_replacement(values, 2):
            if a == b and V[a] < 2:
                continue
            yield (a, b), (2, 2)
    else:
        raise ValueError("only 1 or 2 extra parts")


def _group_assignments(n_elements: int, sizes: tuple):
    """All ways to put the elements 0..n-1 into groups of the given sizes (as lists of index tuples); groups of equal
    size are unordered only if they have the same sum target, which the caller does not know, so all orders are
    generated (a few duplicates)."""
    if len(sizes) == 1:
        yield [tuple(range(n_elements))]
        return
    first = sizes[0]
    for combo in itertools.combinations(range(n_elements), first):
        rest = [i for i in range(n_elements) if i not in combo]
        for tail in _group_assignments(len(rest), sizes[1:]):
            yield [combo] + [tuple(rest[i] for i in group) for group in tail]


def _solve_linear(rows: list, n: int):
    """rows: list of (coefficients over n unknowns, rhs) with small integer coefficients. Returns ("unique", values),
    ("free", None) or ("none", None)."""
    if n == 0:
        return ("unique", []) if all(rhs == 0 for _, rhs in rows) else ("none", None)
    matrix = [[Fraction(c) for c in coef] + [Fraction(rhs)] for coef, rhs in rows]
    rank, pivots = 0, []
    for col in range(n):
        pivot = next((r for r in range(rank, len(matrix)) if matrix[r][col] != 0), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        p = matrix[rank][col]
        matrix[rank] = [x / p for x in matrix[rank]]
        for r in range(len(matrix)):
            if r != rank and matrix[r][col] != 0:
                factor = matrix[r][col]
                matrix[r] = [a - factor * b for a, b in zip(matrix[r], matrix[rank])]
        pivots.append(col)
        rank += 1
    for r in range(rank, len(matrix)):
        if matrix[r][n] != 0:
            return "none", None
    if rank < n:
        return "free", None
    values = [Fraction(0)] * n
    for r, col in enumerate(pivots):
        values[col] = matrix[r][n]
    return "unique", values


def pair_refinements(V1: Counter, j1: int, V2: Counter, j2: int, deadline: float = None, integer: bool = True):
    """
    All common refinements $W$ ($|W| = |V_1| + j_1 = |V_2| + j_2$) of the value multisets of two one-crossing cuts with
    $j_1, j_2 \\in \\{1, 2\\}$ extra parts (module documentation, §3). Returns `("finite", set of sorted tuples)` or
    `("free", None)` if some choice leaves a degree of freedom (infinitely many candidates).
    Raises `SplitTimeout` at the deadline.
    """
    k = _size(V1) + j1
    if _size(V2) + j2 != k:
        raise ValueError("the two cuts need the same number of parts")
    result = set()
    patterns2 = list(_split_patterns(V2, j2))
    for X1, sizes1 in _split_patterns(V1, j1):
        if deadline is not None and time.perf_counter() > deadline:
            raise SplitTimeout()
        M = V1 - Counter(X1)
        n_parts1 = sum(sizes1)
        # delta[v] = V2(v) - M(v): Q = N - M and P = M - N depend on X2 only through its values
        delta = {v: V2[v] - M[v] for v in set(V2) | set(M)}
        q_base = sum(max(0, d) for d in delta.values())
        for X2, sizes2 in patterns2:
            x2 = Counter(X2)
            q_size = q_base - sum(max(0, delta.get(v, 0)) - max(0, delta.get(v, 0) - c) for v, c in x2.items())
            if q_size > n_parts1:
                continue
            N = V2 - x2
            Q = N - M
            P = M - N
            Q_list = list(Q.elements())
            P_list = list(P.elements())
            r = n_parts1 - len(Q_list)          # number of unknowns z
            if r < 0 or len(P_list) + r != sum(sizes2):
                continue
            # elements of U1: Q_list (known) then z_0..z_{r-1}; of U2: P_list then z_0..z_{r-1}
            U1 = [("k", q) for q in Q_list] + [("z", i) for i in range(r)]
            U2 = [("k", p) for p in P_list] + [("z", i) for i in range(r)]
            for groups1 in _group_assignments(len(U1), sizes1):
                for order1 in set(itertools.permutations(range(len(X1)))):
                    rows1 = _group_rows(U1, groups1, [X1[i] for i in order1], r)
                    if rows1 is None:
                        continue
                    for groups2 in _group_assignments(len(U2), sizes2):
                        for order2 in set(itertools.permutations(range(len(X2)))):
                            rows2 = _group_rows(U2, groups2, [X2[i] for i in order2], r)
                            if rows2 is None:
                                continue
                            status, values = _solve_linear(rows1 + rows2, r)
                            if status == "none":
                                continue
                            if status == "free":
                                return "free", None
                            if any(z <= 0 for z in values) or (integer and any(z.denominator != 1 for z in values)):
                                continue
                            W = M + Counter(Q_list) + Counter(int(z) if integer else float(z) for z in values)
                            if any(w <= 0 for w in W):
                                continue
                            result.add(_key(W))
                            if len(result) > MAX_CANDIDATES:
                                return "free", None
    return "finite", result


def _group_rows(U, groups, targets, r):
    """The equations (over the r unknowns) saying that the elements of U in each group sum to its target; None if a
    group of known elements alone does not."""
    rows = []
    for group, target in zip(groups, targets):
        coef = [0] * r
        rhs = target
        for index in group:
            kind, value = U[index]
            if kind == "k":
                rhs -= value
            else:
                coef[value] += 1
        if not any(coef):
            if rhs != 0:
                return None
            continue
        rows.append((coef, rhs))
    return rows


# ============================================================================================ the cuts of a graph
def _dead_edges(stG, flows: dict, tolerance: float) -> set:
    """The edges of stG on no source-to-sink path that avoids the zero exact edges (no path of positive weight uses
    them)."""
    H = nx.DiGraph()
    H.add_nodes_from(stG.nodes())
    H.add_edges_from(e for e in stG.edges() if not (e in flows and flows[e] <= tolerance))
    from_source = nx.descendants(H, stG.source) | {stG.source}
    to_sink = nx.ancestors(H, stG.sink) | {stG.sink}
    live = {(u, v) for (u, v) in H.edges() if u in from_source and v in to_sink}
    return set(stG.edges()) - live


def one_crossing_cuts(stG, flows: dict, tolerance: float = 0.0, max_middle: int = MAX_MIDDLE_COMPONENTS,
                      include_level_cuts: bool = True, with_edges: bool = False, deadline: float = None) -> list:
    """
    The value multisets (Counters of integer values) of the one-crossing cuts of `stG` used for the split weights
    (module documentation, §1): the maximum antichains of the closed sets of a minimum flow (leftmost, rightmost, and
    two per middle component with different in- and out-values, at most `max_middle` of them) and the level cuts whose
    edges are all exact (or dead). Returns a list of `(name, Counter)`, distinct multisets only, largest first (with
    `with_edges`, `(name, Counter, edges)`).
    An optional absolute perf_counter `deadline` stops discovery cooperatively;
    every returned cut is complete and valid, even if later cuts were omitted.
    """
    def expired():
        return deadline is not None and time.perf_counter() >= deadline

    if expired():
        return []
    dead = _dead_edges(stG, flows, tolerance)
    result = []
    seen = set()

    def add(name, edges):
        if expired():
            return
        for e in edges:
            if e not in flows and e not in dead:
                return
        values = Counter(int(round(flows[e])) for e in edges if e in flows and flows[e] > tolerance)
        key = _key(values)
        if key and key not in seen:
            seen.add(key)
            result.append((name, values, list(edges)) if with_edges else (name, values))

    demand = {e for e, f in flows.items() if f > tolerance and stG.has_edge(*e)}
    zero = {e for e, f in flows.items() if f <= tolerance and stG.has_edge(*e)}
    if demand and not expired():
        lower = {e: 1 for e in demand}
        upper = {e: 0 for e in zero}
        mf = mfdbounds.min_flow(stG, lower, upper)
        if mf is not None and not expired():
            width, g = mf
            R = antichains._residual_graph(stG, g, lower, upper)
            C = nx.condensation(R)
            comp = C.graph["mapping"]
            order = list(nx.topological_sort(C))
            reach = [0] * C.number_of_nodes()
            for c in reversed(order):
                bits = 1 << c
                for d in C.successors(c):
                    bits |= reach[d]
                reach[c] = bits
            cs, ct = comp[stG.source], comp[stG.sink]
            left = reach[cs]
            right_set = {ct} | nx.ancestors(C, ct)
            right_bits = 0
            for c in right_set:
                right_bits |= 1 << c
            full = (1 << C.number_of_nodes()) - 1
            s_max = full & ~right_bits

            def leaving(S_bits):
                return [e for e in stG.edges() if (S_bits >> comp[e[0]]) & 1 and not (S_bits >> comp[e[1]]) & 1]

            add("antichain_left", leaving(left))
            add("antichain_right", leaving(s_max))
            in_values, out_values = dict(), dict()
            for e in demand:
                cu, cv = comp[e[0]], comp[e[1]]
                if cu != cv:
                    out_values.setdefault(cu, []).append(flows[e])
                    in_values.setdefault(cv, []).append(flows[e])
            middle = [c for c in order if not (left >> c) & 1 and c not in right_set
                      and sorted(in_values.get(c, [])) != sorted(out_values.get(c, []))]
            for c in middle[:max_middle]:
                if expired():
                    break
                S2 = left | reach[c]
                add(f"antichain_mid{c}_in", leaving(S2 & ~(1 << c)))
                add(f"antichain_mid{c}_out", leaving(S2))
    if include_level_cuts and not expired():
        for i, cut in enumerate(stG.get_level_cuts()):
            if expired():
                break
            add(f"level{i}", cut)
    result.sort(key=lambda item: -_size(item[1]))
    return result


# ============================================================================================ candidates at k
class SplitResult:
    """The candidates at k: `status` is "infeasible" (no candidate: no decomposition into k positive paths),
    "complete" (all candidates are in `candidates`, sorted tuples), "free" (infinitely many: the cuts do not determine
    the split), "skipped" (k - width outside 1..max_extra, or no cut) or "timeout"; `values` is the sorted union of the
    candidate values; `pair` the names of the two cuts that generated them; `num_cuts` the number of distinct cut
    multisets; `time` seconds."""

    def __init__(self, k, status, candidates=None, pair=None, num_cuts=0, width=None, elapsed=0.0):
        self.k = k
        self.status = status
        self.candidates = sorted(candidates or [])
        self.values = sorted({v for c in self.candidates for v in c})
        self.pair = pair
        self.num_cuts = num_cuts
        self.width = width
        self.time = elapsed

    def multiplicity_bounds(self) -> dict:
        """{value: (min, max) multiplicity over the candidates} (valid for every decomposition into k paths if the
        status is "complete")."""
        bounds = {}
        counters = [Counter(c) for c in self.candidates]
        for v in self.values:
            counts = [c[v] for c in counters]
            bounds[v] = (min(counts), max(counts))
        return bounds

    def as_dict(self) -> dict:
        return {"k": self.k, "status": self.status, "num_candidates": len(self.candidates),
                "num_values": len(self.values), "pair": self.pair, "num_cuts": self.num_cuts, "width": self.width,
                "time": round(self.time, 4)}


def split_candidates(cuts: list, k: int, max_extra: int = 2, deadline: float = None, integer: bool = True) -> SplitResult:
    """
    The candidates at k (module documentation, §2) from the cuts `cuts` (from `one_crossing_cuts()`): the multisets of
    k positive values refining every cut V with k - |V| extra parts.
    """
    start = time.perf_counter()
    if not cuts:
        return SplitResult(k, "skipped", elapsed=time.perf_counter() - start)
    width = max(_size(V) for _, V in cuts)
    if k < width:
        return SplitResult(k, "infeasible", num_cuts=len(cuts), width=width, elapsed=time.perf_counter() - start)
    j = k - width
    if j > max_extra:
        return SplitResult(k, "skipped", num_cuts=len(cuts), width=width, elapsed=time.perf_counter() - start)

    def finish(status, candidates=None, pair=None):
        return SplitResult(k, status, candidates, pair, len(cuts), width, time.perf_counter() - start)

    def filtered(candidates, skip=()):
        out = []
        for W in candidates:
            Wc = Counter(W)
            ok = True
            for name, V in cuts:
                if name in skip:
                    continue
                extra = k - _size(V)
                if extra > MAX_FILTER_EXTRA:
                    continue
                if deadline is not None and time.perf_counter() > deadline:
                    raise SplitTimeout()
                if not refines(Wc, V, extra):
                    ok = False
                    break
            if ok:
                out.append(W)
        return out

    try:
        if j == 0:
            V = cuts[0][1]
            return finish("complete" if filtered([_key(V)]) else "infeasible", filtered([_key(V)]), (cuts[0][0],))
        usable = [(name, V) for name, V in cuts if 1 <= k - _size(V) <= 2]
        # pairs of distinct cuts, the most different first
        pairs = []
        for (n1, V1), (n2, V2) in itertools.combinations(usable, 2):
            pairs.append((-(_size(V1 - V2) + _size(V2 - V1)), n1, V1, n2, V2))
        pairs.sort(key=lambda item: item[0])
        for _, n1, V1, n2, V2 in pairs[:MAX_PAIRS]:
            status, candidates = pair_refinements(V1, k - _size(V1), V2, k - _size(V2), deadline, integer)
            if status == "free":
                continue
            kept = filtered(sorted(candidates), skip=(n1, n2))
            return finish("complete" if kept else "infeasible", kept, (n1, n2))
        return finish("free")
    except SplitTimeout:
        return finish("timeout")


def free_split_values(cuts: list, k: int, pool: list) -> list:
    """For the free case at k = w + 1 with one value multiset V of the maximum antichains: the values V together with
    the parts {a, x - a} for a in `pool` and x in V (a heuristic candidate set, not complete)."""
    if not cuts:
        return []
    V = cuts[0][1]
    values = set(V)
    for a in pool:
        for x in V:
            if 0 < a < x:
                values.add(a)
                values.add(x - a)
    return sorted(values)


# ============================================================================================ the exact model at k = w + j
class SplitMFDWModel:
    """
    The exact decision model at $k = t + j$ (module documentation, §4) for a one-crossing cut with value multiset
    $V$ ($|V| = t$): the paths whose weight is a singleton group of $V$ are integer flows $g_v$ (one per distinct value
    $v$ of $V$, as in MFDW), with $n_v = c_V(v) - \\delta_v$ paths; the at most $2j$ *parts* of the split values are
    free path layers (binaries $x_{e,i}$, an activity $a_i$, an integer weight $1 \\le w_i < \\max V$ when active,
    products $\\pi_{e,i} = w_i x_{e,i}$ as a flow of value $w_i$ on the path of the layer), with
    $\\sum_i a_i = \\sum_v \\delta_v + j$ and $\\sum_i w_i = \\sum_v v\\,\\delta_v$.
    Every decomposition into exactly $k$ positive paths is a solution (put the paths of the non-singleton groups in
    the free layers), and every solution is a decomposition into $k$ paths: in the loop of `MinFlowDecomp`, it is
    feasible iff $k$ is. Integer flow values only; no subpath constraints (as MFDW). Interface of `MFDWModel`.

    Optional research strengthenings (all disabled by default):
    `anchor_cut` is an explicit positive one-crossing cut with value multiset V.
    Singleton class flows can cross only cut edges of their own weight, at most
    once per edge; remaining cut edges carry between two and j+1 free paths.
    This keeps the canonical grouping in the completeness proof, including
    repeated weights. The one-crossing property is checked independently.
    `path_count_bounds` enforces positive-edge coverage and the upper count
    k-|D|+1 on edges in positive one-crossing cuts D. These count positive
    paths only; this model does not implement structural zero-weight witnesses.
    `singleton_subset_covers` covers every edge whose flow is not a subset sum
    of compatible singleton anchor weights with a free layer. If these edges
    have width W, the first W sorted free layers are forced active. This option
    requires an explicit anchor_cut; it is disabled by default.
    `label_mandatory_free` additionally assigns the first W free layers to the
    mandatory-free antichain edges, removing their incompatible weight-order
    rows. Only the remaining unlabeled free layers are weight sorted.
    `decision_only` uses a constant objective, stopping at the first feasible
    decomposition instead of minimizing the auxiliary split-group count.
    `static_pair_time_limit` optionally spends at most that many seconds on
    guarded singleton-pair cuts before native solving (default zero/off).
    It requires a validated anchor and complete conserved exact-flow input,
    without ignored edges. Its time is deducted from the model's shared
    build+solve budget. A partial oracle adds only already proved valid rows.
    """

    def __init__(self, G: nx.DiGraph, flow_attr: str, V: Counter, k: int, edges_to_ignore: list = None,
                 solver_options: dict = None, stG=None, products: str = "both", anchor_cut=None,
                 decision_only: bool = False, path_count_bounds: bool = False,
                 singleton_subset_covers: bool = False, label_mandatory_free: bool = False,
                 static_pair_time_limit: float = 0.0):
        import flowpaths.stdag as stdag
        import math
        import numbers

        if (isinstance(static_pair_time_limit, bool)
                or not isinstance(static_pair_time_limit, numbers.Real)
                or not math.isfinite(static_pair_time_limit) or static_pair_time_limit < 0):
            raise ValueError("static_pair_time_limit must be a finite nonnegative number")
        if static_pair_time_limit and (anchor_cut is None or edges_to_ignore):
            raise ValueError("static pairing requires an anchor_cut and no ignored edges")
        if static_pair_time_limit and (G.is_multigraph() or not nx.is_directed_acyclic_graph(G)):
            raise ValueError("static pairing requires a simple DAG")

        self.stG = stG if stG is not None else stdag.stDAG(G)
        self.flow_attr = flow_attr
        self.edges_to_ignore = set(edges_to_ignore or [])
        flows = mfdbounds.get_constrained_flows(self.stG, flow_attr, self.edges_to_ignore)
        if not all(f >= 0 and mfdbounds.is_integral(f) for f in flows.values()):
            raise ValueError("the split-weights model needs non-negative integer flow values")
        self.flows = {e: int(round(f)) for e, f in flows.items()}
        self.static_pair_time_limit = float(static_pair_time_limit)
        if self.static_pair_time_limit:
            if any(e not in self.flows for e in G.edges()):
                raise ValueError("static pairing requires every original edge to have an exact flow")
            if any(G.in_degree(v) and G.out_degree(v)
                   and sum(self.flows[e] for e in G.in_edges(v)) != sum(self.flows[e] for e in G.out_edges(v))
                   for v in G):
                raise ValueError("static pairing requires conserved exact flows")
        self.V = Counter({int(v): c for v, c in V.items()})
        self.k = k
        self.j = k - _size(self.V)
        if self.j < 0:
            raise ValueError("k is smaller than the cut")
        self.solver_options = dict(solver_options or {})
        # "both" (default): the products of the free layers as path flows, and the McCormick rows (faster); "flow":
        # only the path flows; "mccormick": only the McCormick rows (with them alone, HiGHS declared a feasible model
        # with flow values up to 328,184 infeasible, E49)
        if products not in ("flow", "mccormick", "both"):
            raise ValueError("products must be 'flow', 'mccormick' or 'both'")
        self.products = products
        self.decision_only = decision_only
        self.path_count_bounds = path_count_bounds
        self.singleton_subset_covers = singleton_subset_covers
        self.label_mandatory_free = label_mandatory_free
        if label_mandatory_free and not singleton_subset_covers:
            raise ValueError("label_mandatory_free requires singleton_subset_covers")
        if singleton_subset_covers and anchor_cut is None:
            raise ValueError("singleton_subset_covers requires an explicit anchor_cut")
        # Optional stronger representation: singleton classes must cross their own
        # cut edge alone; every other cut edge has at least two free paths. This
        # retains the canonical representation used in the completeness proof.
        self.anchor_cut = None
        if anchor_cut is not None:
            cut = tuple(dict.fromkeys(tuple(e) for e in anchor_cut))
            if not cut or any(e not in self.flows or self.flows[e] <= 0 for e in cut):
                raise ValueError("anchor_cut must contain positive constrained edges")
            if Counter(self.flows[e] for e in cut) != self.V:
                raise ValueError("anchor_cut must have value multiset V")
            # Independently check the one-crossing property on positive-live paths.
            live = nx.DiGraph(self.stG)
            live.remove_edges_from(e for e, f in self.flows.items() if f == 0)
            reachable = nx.descendants(live, self.stG.source) | {self.stG.source}
            co_reachable = nx.ancestors(live, self.stG.sink) | {self.stG.sink}
            live = live.subgraph(reachable & co_reachable)
            dist_lo, dist_hi = {self.stG.source: 0}, {self.stG.source: 0}
            cut_set = set(cut)
            for node in nx.topological_sort(live):
                if node == self.stG.source:
                    continue
                vals_lo = [dist_lo[u] + ((u, node) in cut_set) for u in live.predecessors(node)]
                vals_hi = [dist_hi[u] + ((u, node) in cut_set) for u in live.predecessors(node)]
                if vals_lo:
                    dist_lo[node], dist_hi[node] = min(vals_lo), max(vals_hi)
            if (dist_lo.get(self.stG.sink), dist_hi.get(self.stG.sink)) != (1, 1):
                raise ValueError("anchor_cut is not crossed exactly once by every positive-live path")
            self.anchor_cut = cut
        self.solve_statistics = {}
        self.solver = None
        self._solution = None
        self._is_solved = False

    def solve(self) -> bool:
        from . import solverwrapper as sw

        start_time = time.perf_counter()
        stG, flows = self.stG, self.flows
        values = sorted(self.V)
        counts = [self.V[v] for v in values]
        j = self.j
        r = 2 * j
        F = max(flows.values()) if flows else 0
        part_ub = max(values) - 1 if values else 0
        stats = self.solve_statistics
        stats["split_model_values"] = len(values)
        stats["split_model_free_layers"] = r
        stats["split_model_anchor_cut"] = self.anchor_cut is not None
        if j > 0 and part_ub < 1:
            stats["split_model_status"] = "kInfeasible"
            return False
        mandatory_free, required_free_width, free_antichain = [], 0, []
        if self.singleton_subset_covers:
            from .splitfreecover import _anchor_free_cover
            mandatory_free, required_free_width, free_antichain = _anchor_free_cover(
                stG, flows, self.anchor_cut,
                deadline=start_time + self.solver_options.get("time_limit", float("inf")),
                with_antichain=self.label_mandatory_free)
            stats["split_model_mandatory_free_edges"] = len(mandatory_free)
            stats["split_model_required_free_width"] = required_free_width
            stats["split_model_labeled_free_layers"] = len(free_antichain)
            if required_free_width > r:
                stats["split_model_status"] = "kInfeasible"
                stats["split_model_infeasibility_source"] = "mandatory_free_antichain"
                stats["split_model_time"] = time.perf_counter() - start_time
                return False
        solver = sw.SolverWrapper(**self.solver_options)
        self.solver = solver
        # the singleton paths: integer flows g[., t] of weight values[t]
        g_index, g_ub = [], []
        anchor_set = set(self.anchor_cut or [])
        for (u, v) in stG.edges():
            f = flows.get((u, v))
            for t, w in enumerate(values):
                if (u, v) in anchor_set:
                    if f == w:
                        g_index.append((u, v, t))
                        g_ub.append(1)
                    continue
                if f is None:
                    g_index.append((u, v, t))
                    g_ub.append(counts[t])
                elif f >= w:
                    g_index.append((u, v, t))
                    g_ub.append(min(f // w, counts[t]))
        g = solver.add_variables(g_index, name_prefix="spl_g", lb=0, ub=g_ub, var_type="integer") if g_index else {}
        g_set = set(g_index)
        # the free layers
        x = {}
        if r > 0:
            x_index = [(u, v, i) for (u, v) in stG.edges() for i in range(r)]
            x = solver.add_variables(x_index, name_prefix="spl_x", lb=0, ub=1, var_type="integer")
            a = solver.add_variables(list(range(r)), name_prefix="spl_a", lb=0, ub=1, var_type="integer")
            wv = solver.add_variables(list(range(r)), name_prefix="spl_w", lb=0, ub=part_ub, var_type="integer")
            # pi[., i] = w_i x[., i], encoded as a flow of value w_i on the path of layer i (no lower big-M rows:
            # along a path, conservation makes pi equal on all its edges; better numerics with large flow values)
            pi_edges = list(stG.edges()) if self.products != "mccormick" else list(flows)
            pi_index = [(u, v, i) for (u, v) in pi_edges for i in range(r)]
            pi_ub = [min(flows[(u, v)], part_ub) if (u, v) in flows else part_ub for (u, v) in pi_edges for i in range(r)]
            pi = solver.add_variables(pi_index, name_prefix="spl_pi", lb=0, ub=pi_ub, var_type="integer")
        if mandatory_free:
            for u, v in mandatory_free:
                solver.add_constraint(solver.quicksum(x[(u, v, i)] for i in range(r)) >= 1,
                                      name=f"spl_free_cover_u={u}_v={v}")
            # Activities are sorted as a prefix. Every integer representation
            # needs W free paths, hence its first W activities are one. Fixing
            # the W-th activity is stronger than a fractional sum(a)>=W row.
            solver.add_constraint(a[required_free_width - 1] == 1, name="spl_free_active_prefix")
            for i, (u, v) in enumerate(free_antichain):
                solver.add_constraint(x[(u, v, i)] == 1, name=f"spl_free_label_i={i}")
        if self.anchor_cut is not None:
            for u, v in self.anchor_cut:
                t = values.index(flows[(u, v)])
                singleton = g[(u, v, t)]
                parts = solver.quicksum(x[(u, v, i)] for i in range(r))
                solver.add_constraint(parts >= 2 * (1 - singleton), name=f"spl_cut_min_u={u}_v={v}")
                solver.add_constraint(parts <= (j + 1) * (1 - singleton), name=f"spl_cut_max_u={u}_v={v}")
        if self.path_count_bounds:
            # Every positive constrained edge is covered by an integral number
            # of positive paths. Other edges of a one-crossing cut each consume
            # at least one of the k paths, giving a valid per-edge upper bound.
            count_upper = {e: self.k for e in flows}
            for _, cut_values, edges in one_crossing_cuts(stG, flows, with_edges=True):
                ub = self.k - _size(cut_values) + 1
                for e in edges:
                    if e in flows and flows[e] > 0:
                        count_upper[e] = min(count_upper[e], ub)
            for (u, v), f in flows.items():
                terms = [g[(u, v, t)] for t in range(len(values)) if (u, v, t) in g_set]
                terms += [x[(u, v, i)] for i in range(r)]
                count = solver.quicksum(terms)
                if f > 0:
                    # Singleton weights <= max(V), free weights < max(V).
                    solver.add_constraint(count >= (f + max(values) - 1) // max(values),
                                          name=f"spl_cover_u={u}_v={v}")
                    solver.add_constraint(count <= count_upper[(u, v)], name=f"spl_count_u={u}_v={v}")
                else:
                    solver.add_constraint(count == 0, name=f"spl_zero_u={u}_v={v}")
        for node in stG.nodes():
            if node == stG.source or node == stG.sink:
                continue
            for t in range(len(values)):
                ins = [g[(u, node, t)] for u in stG.predecessors(node) if (u, node, t) in g_set]
                outs = [g[(node, w, t)] for w in stG.successors(node) if (node, w, t) in g_set]
                if ins or outs:
                    solver.add_constraint(solver.quicksum(ins) - solver.quicksum(outs) == 0, name=f"spl_cg_v={node}_t={t}")
            for i in range(r):
                solver.add_constraint(
                    solver.quicksum(x[(u, node, i)] for u in stG.predecessors(node))
                    - solver.quicksum(x[(node, w, i)] for w in stG.successors(node)) == 0, name=f"spl_cx_v={node}_i={i}")
                if self.products != "mccormick":
                    solver.add_constraint(
                        solver.quicksum(pi[(u, node, i)] for u in stG.predecessors(node))
                        - solver.quicksum(pi[(node, w, i)] for w in stG.successors(node)) == 0, name=f"spl_cp_v={node}_i={i}")
        for i in range(r):
            solver.add_constraint(solver.quicksum(x[(stG.source, v, i)] for v in stG.successors(stG.source)) == a[i],
                                  name=f"spl_start_i={i}")
            solver.add_constraint(wv[i] >= a[i], name=f"spl_wpos_i={i}")
            solver.add_constraint(wv[i] <= part_ub * a[i], name=f"spl_wact_i={i}")
            if self.products != "mccormick":
                solver.add_constraint(solver.quicksum(pi[(stG.source, v, i)] for v in stG.successors(stG.source)) == wv[i],
                                      name=f"spl_pval_i={i}")
            for (u, v) in pi_edges:
                ub = min(flows[(u, v)], part_ub) if (u, v) in flows else part_ub
                solver.add_constraint(pi[(u, v, i)] <= ub * x[(u, v, i)], name=f"spl_pa_u={u}_v={v}_i={i}")
                if self.products != "flow" and (u, v) in flows:
                    solver.add_constraint(pi[(u, v, i)] <= wv[i], name=f"spl_pb_u={u}_v={v}_i={i}")
                    solver.add_constraint(pi[(u, v, i)] >= wv[i] - part_ub * (1 - x[(u, v, i)]), name=f"spl_pc_u={u}_v={v}_i={i}")
            if i + 1 < r:
                # active layers first, sorted by weight
                solver.add_constraint(a[i] >= a[i + 1], name=f"spl_sa_i={i}")
                # Antichain-labeled free paths have arbitrary relative weights;
                # only unlabeled layers can be sorted by weight without loss.
                if i >= len(free_antichain):
                    solver.add_constraint(wv[i] - wv[i + 1] <= part_ub * (1 - a[i + 1]), name=f"spl_sw_i={i}")
        # the flow values
        for (u, v), f in flows.items():
            terms = [values[t] * g[(u, v, t)] for t in range(len(values)) if (u, v, t) in g_set]
            terms += [pi[(u, v, i)] for i in range(r)]
            if not terms:
                if f != 0:
                    stats["split_model_status"] = "kInfeasible"
                    return False
                continue
            solver.add_constraint(solver.quicksum(terms) == f, name=f"spl_f_u={u}_v={v}")
        # the counts: n_t = c_t - delta_t; sum delta = active - j; sum of the parts = sum of the split values
        delta = solver.add_variables(list(range(len(values))), name_prefix="spl_d", lb=0, ub=counts, var_type="integer")
        for t in range(len(values)):
            n_t = solver.quicksum(g[(stG.source, v, t)] for v in stG.successors(stG.source) if (stG.source, v, t) in g_set)
            solver.add_constraint(n_t + delta[t] == counts[t], name=f"spl_n_t={t}")
        if r > 0:
            solver.add_constraint(solver.quicksum(a[i] for i in range(r)) - solver.quicksum(delta[t] for t in range(len(values))) == j,
                                  name="spl_active")
            solver.add_constraint(solver.quicksum(wv[i] for i in range(r))
                                  - solver.quicksum(values[t] * delta[t] for t in range(len(values))) == 0, name="spl_parts")
        else:
            for t in range(len(values)):
                solver.add_constraint(delta[t] == 0, name=f"spl_d0_t={t}")
        # With k fixed, every feasible solution already answers the decision
        # question; minimizing the auxiliary split count is optional.
        solver.set_objective(solver.quicksum([]) if self.decision_only else
                             solver.quicksum(delta[t] for t in range(len(values))), sense="minimize")
        if self.static_pair_time_limit:
            from .splitpair import static_pair_conflicts
            pair_start = time.perf_counter()
            model_deadline = start_time + self.solver_options.get("time_limit", float("inf"))
            pair_deadline = min(model_deadline, pair_start + self.static_pair_time_limit)
            paired = static_pair_conflicts(stG, flows, self.anchor_cut, self.k, pair_deadline)
            stats.update(split_model_pair_calls=paired["calls"], split_model_pair_cuts=paired["cuts"],
                         split_model_pair_status=paired["status"],
                         split_model_pair_certificates=paired["certificates"])
            if paired["infeasible"]:
                stats.update(split_model_pair_time=time.perf_counter()-pair_start,
                             split_model_status="kInfeasible", split_model_infeasibility_source="static_pair_empty_guard",
                             split_model_build_time=time.perf_counter()-start_time,
                             split_model_time=time.perf_counter()-start_time)
                return False
            for number, proof in enumerate(paired["certificates"]):
                terms = [g[(*self.anchor_cut[a], values.index(flows[self.anchor_cut[a]]))]
                         for a in proof["excluded"]]
                solver.add_constraint(solver.quicksum(terms) >= 1, name=f"spl_pair_guard_{number}")
            stats["split_model_pair_time"] = time.perf_counter()-pair_start
        stats["split_model_build_time"] = time.perf_counter() - start_time
        # This decision stage owns one build+solve budget, even when used directly.
        remaining = self.solver_options.get("time_limit", float("inf")) - stats["split_model_build_time"]
        if remaining <= 0:
            stats["split_model_status"] = "kTimeLimit"
            stats["split_model_time"] = time.perf_counter() - start_time
            return False
        solver.set_time_limit(remaining)
        solver.optimize()
        status = solver.get_model_status()
        stats["split_model_status"] = status
        if status == "kOptimal" or (status == "kTimeLimit" and solver.has_feasible_solution()):
            g_values = solver.get_values(g) if g else {}
            x_values = solver.get_values(x) if x else {}
            w_values = solver.get_values(wv) if r > 0 else {}
            self._solution = self._decompose(values, g_values, x_values, w_values, r)
            self._is_solved = self._solution is not None
        stats["split_model_time"] = time.perf_counter() - start_time
        return self._is_solved

    def _decompose(self, values, g_values, x_values, w_values, r):
        stG = self.stG
        path_weights = {}
        for t, w in enumerate(values):
            flow = {(u, v): int(round(val)) for (u, v, tt), val in g_values.items() if tt == t and val > 0.5}
            while any(flow.get((stG.source, v), 0) > 0 for v in stG.successors(stG.source)):
                path = [stG.source]
                while path[-1] != stG.sink:
                    nxt = next((v for v in stG.successors(path[-1]) if flow.get((path[-1], v), 0) > 0), None)
                    if nxt is None:
                        return None
                    path.append(nxt)
                b = min(flow[(path[i], path[i + 1])] for i in range(len(path) - 1))
                for i in range(len(path) - 1):
                    flow[(path[i], path[i + 1])] -= b
                key = tuple(path[1:-1])
                path_weights[key] = path_weights.get(key, 0) + b * w
        for i in range(r):
            weight = int(round(w_values.get(i, 0)))
            if weight <= 0:
                continue
            path = [stG.source]
            while path[-1] != stG.sink:
                nxt = next((v for v in stG.successors(path[-1]) if x_values.get((path[-1], v, i), 0) > 0.5), None)
                if nxt is None:
                    return None
                path.append(nxt)
            key = tuple(path[1:-1])
            path_weights[key] = path_weights.get(key, 0) + weight
        paths, weights = [], []
        for path, weight in path_weights.items():
            if any((path[i], path[i + 1]) in self.flows for i in range(len(path) - 1)):
                paths.append(list(path))
                weights.append(weight)
        solution = {"paths": paths, "weights": weights}
        return solution if self._is_valid_decomposition(solution) else None

    def _is_valid_decomposition(self, solution: dict) -> bool:
        explained = {e: 0 for e in self.flows}
        for path, weight in zip(solution["paths"], solution["weights"]):
            if weight <= 0:
                return False
            for i in range(len(path) - 1):
                e = (path[i], path[i + 1])
                if not self.stG.has_edge(*e):
                    return False
                if e in explained:
                    explained[e] += weight
            if not path or not self.stG.has_edge(self.stG.source, path[0]) or not self.stG.has_edge(path[-1], self.stG.sink):
                return False
        return all(explained[e] == f for e, f in self.flows.items())

    def is_solved(self) -> bool:
        return self._is_solved

    def get_solution(self, remove_empty_paths: bool = True) -> dict:
        if not self._is_solved:
            raise Exception("split-weights model not solved")
        return {"paths": [list(p) for p in self._solution["paths"]], "weights": list(self._solution["weights"])}

    def is_valid_solution(self, tolerance: float = 0.001) -> bool:
        return self._is_solved and self._is_valid_decomposition(self._solution)


# ============================================================================================ MinFlowDecomp hooks
def _mfd_cuts(mfd):
    """The one-crossing cuts of the stDAG of `mfd.G` (cached on the model), or None if the split weights do not apply
    (non-integer weights or flow values)."""
    if getattr(mfd, "_split_cuts", None) is not None:
        return mfd._split_cuts or None
    mfd._split_cuts = []
    if mfd.weight_type is not int:
        mfd._bounds_statistics["split_weights_skipped"] = "weight_type is not int"
        return None
    stG = mfd._st_graph()
    flows = mfdbounds.get_constrained_flows(stG, mfd.flow_attr, mfd.edges_to_ignore)
    if not flows or not all(f >= 0 and mfdbounds.is_integral(f) for f in flows.values()):
        mfd._bounds_statistics["split_weights_skipped"] = "flow values are not non-negative integers"
        return None
    start = time.perf_counter()
    cuts = one_crossing_cuts(stG, {e: int(round(f)) for e, f in flows.items()})
    mfd._split_cuts = cuts
    stats = mfd._bounds_statistics
    stats["split_weights_cuts"] = len(cuts)
    stats["split_weights_width"] = max((_size(V) for _, V in cuts), default=0)
    stats["split_weights_cuts_time"] = time.perf_counter() - start
    return cuts or None


def mfd_lower_bound(mfd, lowerbound: int) -> int:
    """
    `use_split_weights_lowerbound` (in `MinFlowDecomp.get_lowerbound_k()`): from `lowerbound` (a valid lower bound),
    while $k \\le w + $ `split_weights_max_extra` has no candidate (module documentation, §2: no decomposition into
    exactly $k$ positive paths), raise the bound to $k + 1$. Valid also with subpath constraints (they only remove
    decompositions) and ignored edges (the cuts are checked to be one-crossing); integer weights only.
    """
    if not mfd.optimization_options.get("use_split_weights_lowerbound", use_split_weights_lowerbound):
        return lowerbound
    cuts = _mfd_cuts(mfd)
    if cuts is None:
        return lowerbound
    stats = mfd._bounds_statistics
    start = time.perf_counter()
    max_extra = mfd.optimization_options.get("split_weights_max_extra", split_weights_max_extra)
    deadline = time.perf_counter() + mfd.optimization_options.get("split_weights_time_limit", split_weights_time_limit)
    width = max(_size(V) for _, V in cuts)
    stats["split_weights_lowerbound_before"] = lowerbound
    k = max(lowerbound, width)
    while k <= width + max_extra:
        result = split_candidates(cuts, k, max_extra, deadline)
        _record(mfd, result)
        if result.status != "infeasible":
            break
        k += 1
    if k > lowerbound:
        logger.info(f"{__name__}: no decomposition into {lowerbound}..{k - 1} paths (split weights); lower bound {k}")
    stats["split_weights_lowerbound"] = max(lowerbound, k)
    stats["split_weights_lowerbound_time"] = time.perf_counter() - start
    return max(lowerbound, k)


def _record(mfd, result):
    cache = mfd.__dict__.setdefault("_split_results", {})
    cache[result.k] = result


def _result_at(mfd, cuts, k, max_extra, deadline):
    cache = mfd.__dict__.setdefault("_split_results", {})
    if k not in cache:
        cache[k] = split_candidates(cuts, k, max_extra, deadline)
    return cache[k]


def mfd_decide_k(mfd, k: int):
    """
    `optimize_with_split_weights` (in the loop over $k$ of `MinFlowDecomp`, before the kFlowDecomp model at $k$ is
    built): for $k \\le w + $ `split_weights_max_extra`, decides $k$ exactly when possible (module documentation, §2, §4):

    1. no candidate: $k$ is infeasible (no ILP);
    2. complete candidates with at most `split_weights_max_values` values: MFDW with exactly $k$ paths over these values,
       with the multiplicity bounds;
    3. otherwise: `SplitMFDWModel` (the singleton paths as integer flows over the values of a maximum antichain, at most
       $2j$ free layers for the parts).

    Every solution found is a decomposition into $k$ paths, optimal by the loop invariant; a proof of infeasibility of
    an exact model proves $k$ infeasible. The models get `split_weights_mfdw_time_limit` seconds (and at most half of the
    remaining time); on a time-out, the loop goes on with the kFlowDecomp model at $k$. Returns `("infeasible", None)`,
    `("solved", model)` or `(None, None)`. Statistics: `split_weights_decisions` ([k, status, engine, seconds]).
    """
    if not mfd.optimization_options.get("optimize_with_split_weights", optimize_with_split_weights):
        return None, None
    stats = mfd._bounds_statistics
    if len(mfd.subpath_constraints) > 0:
        stats["split_weights_skipped"] = "subpath constraints"
        return None, None
    cuts = _mfd_cuts(mfd)
    if cuts is None:
        return None, None
    max_extra = mfd.optimization_options.get("split_weights_max_extra", split_weights_max_extra)
    width = max(_size(V) for _, V in cuts)
    if not (width <= k <= width + max_extra):
        return None, None
    start = time.perf_counter()
    decisions = stats.setdefault("split_weights_decisions", [])
    result = _result_at(mfd, cuts, k, max_extra, time.perf_counter() + mfd.optimization_options.get("split_weights_time_limit", split_weights_time_limit))
    if result.status == "infeasible":
        decisions.append([k, "infeasible", "candidates", round(time.perf_counter() - start, 4)])
        return "infeasible", None
    cap = mfd.optimization_options.get("split_weights_mfdw_time_limit", split_weights_mfdw_time_limit)
    remaining = mfd.time_limit - mfd.solve_time_elapsed
    budget = min(cap if cap is not None else float("inf"), 0.5 * remaining)
    if not budget > 0.01:
        return None, None
    solver_options = dict(mfd.solver_options)
    deadline = time.perf_counter() + budget
    models = []
    if result.status == "complete" and len(result.values) <= mfd.optimization_options.get("split_weights_max_values", split_weights_max_values):
        models.append(("mfdw_candidates", lambda so: mfdbounds.MFDWModel(
            G=mfd.G, flow_attr=mfd.flow_attr, edges_to_ignore=mfd.edges_to_ignore, weights=result.values,
            lowerbound=k, upperbound=k, solver_options=so, weight_count_bounds=result.multiplicity_bounds())))
    else:
        # (with ignored edges, the widest one-crossing cut can be a level cut and no maximum antichain is one-crossing:
        # then there is no split model, and k is left to the loop; bug E51)
        V = next((V for name, V in cuts if _size(V) == width and name.startswith("antichain")), None)
        if V is not None:
            models.append(("split_model", lambda so: SplitMFDWModel(
                mfd.G, mfd.flow_attr, V, k, edges_to_ignore=mfd.edges_to_ignore, solver_options=so)))
    for engine, make in models:
        left = deadline - time.perf_counter()
        if left <= 0.01:
            break
        so = dict(solver_options)
        so["time_limit"] = left
        t0 = time.perf_counter()
        try:
            model = make(so)
        except (ValueError, StopIteration):
            continue
        model.solve()
        status = model.solve_statistics.get("mfdw_status", model.solve_statistics.get("split_model_status"))
        elapsed = round(time.perf_counter() - t0, 4)
        if model.is_solved() and model.is_valid_solution():
            decisions.append([k, "solved", engine, elapsed])
            stats["split_weights_certified"] = k
            return "solved", model
        if status == "kInfeasible":
            decisions.append([k, "infeasible", engine, elapsed])
            return "infeasible", None
        decisions.append([k, str(status), engine, elapsed])
    return None, None

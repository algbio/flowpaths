"""
Flow decomposition with subpath constraints (FDSC): exact feasibility, the bridge reduction, and the paths that every
FDSC decomposition contains (FDSC-safe paths). Theory and proofs: notes/37_fdsc_safety.md.

**Setting.** A DAG `G` with flow values `f(e)` (non-negative integers, conserved at every node except the sources and
sinks), and *contiguous* subpath constraints (paths of `G`, as lists of edges). An *FDSC decomposition* is a family of
source-to-sink paths with integer weights >= 1 whose weighted sum is `f` on every edge, such that every constraint is a
subpath of one of its paths (Williams, Tomescu, Mumey, IEEE/ACM TCBB 2023; any number of paths). Every solution of
`kFlowDecomp` / `MinFlowDecomp` with these constraints (integer weights, a constraint covered by a path of weight >= 1)
has positive-weight paths forming an FDSC decomposition, so the results below hold for them at every k.

**Feasibility (Theorem 1 of notes/37).** Let `mu(e)` be the maximum number of constraints through `e` that pairwise lie
on no common path. An FDSC decomposition exists iff `f(e) >= mu(e)` for every edge `e`. `mu` is computed for all edges
at once by a greedy *merge*: constraints are processed by the topological order of their first node, and each one is
appended to the run of the not-yet-extended constraint with the longest suffix-prefix overlap (in edges) with it (the
greedy of Williams et al., Algorithm 1, made precise); the number of runs through `e` equals `mu(e)` for every `e`
simultaneously. Replacing every run by a *bridge* edge of flow 1 (and subtracting 1 on its edges) gives a flow
network whose decompositions expand to FDSC decompositions (Lemmas 7-8 of Williams et al.).

**Safety (Theorems 2-3 of notes/37).** A path `P = e_1..e_q` is *FDSC-safe* if every FDSC decomposition has a path
containing it. It is tested by avoid-and-test: the product graph `G^P` of `G` with the automaton "the path does not
contain P" has two copies (on: arrived along e_1.., off) of the internal nodes x_2..x_q of P, its paths are the paths
of G avoiding P, and P is not safe iff some integral flow f' on G^P projecting onto f (the copies of an edge sum to
f(e)) admits an FDSC decomposition for some choice of the *lifts* of the constraints (Theorem 1 on G^P: f' >= the
demands of the lifted constraints). A constraint starting at x_2..x_q (and not containing the rest of P) has two lifts;
under the hypothesis that `C = e_1..e_{q-1}` is safe (as in the two-finger scan), `C` is added as a constraint and the
constraints inside `C` are dropped.
- When no constraint has two lifts, the test is exact and polynomial: the demands of the lifted constraints (the same
  greedy on G^P) and one interval propagation along P (the "on" flow).
- Otherwise the *suffix relaxation* (each two-lift constraint is replaced by the part where its lifts coincide) is a
  polynomial sound test (if it fails, P is safe); a concrete choice of lifts that passes proves that P is not safe.
  `mode="exact"` enumerates the lift choices (exponential in their number); `mode="auto"` (default) enumerates up to
  `max_enumeration` two-lift constraints and otherwise keeps the relaxation's answer, which is sound (P is reported
  safe only when proved). Statistics record how often each case occurs.

All maximal FDSC-safe paths: the two-finger scan along the paths of one FDSC decomposition (every FDSC-safe path is a
subpath of one of them), testing a window's extension under the hypothesis that the window is safe.

Integer weights >= 1 only (with real weights, or a minimum weight > 1, other statements hold); DAGs only.
"""

import itertools
import time
from collections import defaultdict

import networkx as nx


# ======================================================================================= items, merges and demands
def is_subpath(path, sub) -> bool:
    """Whether the edge sequence `sub` is a contiguous subsequence of `path` (empty `sub`: True)."""
    L = len(sub)
    if L == 0:
        return True
    first = sub[0]
    for i in range(len(path) - L + 1):
        if path[i] == first and tuple(path[i:i + L]) == tuple(sub):
            return True
    return False


def normalize_items(items) -> list:
    """The distinct non-empty items (tuples of edges), without those contained in another one (contiguously)."""
    distinct = {tuple(tuple(e) for e in X) for X in items if len(X) > 0}
    by_length = sorted(distinct, key=lambda X: (-len(X), repr(X)))
    occ = defaultdict(list)  # edge -> [(kept index, position)]
    kept = []
    for X in by_length:
        contained = False
        for j, p in occ.get(X[0], ()):
            K = kept[j]
            if p + len(X) <= len(K) and tuple(K[p:p + len(X)]) == X:
                contained = True
                break
        if not contained:
            for p, e in enumerate(X):
                occ[e].append((len(kept), p))
            kept.append(X)
    return kept


def greedy_merge(items, rank) -> list:
    """
    The greedy merge of the non-nested items `items` (tuples of edges of a DAG; `rank[v]` a topological rank of the
    nodes): processed by the rank of their first node, each item is appended to the run ending with the not-yet-
    extended item with the longest suffix-prefix overlap (>= 1 edge) with it. Returns the runs, as lists of item
    indices in path order. The number of runs through an edge e is the maximum number of pairwise incompatible items
    through e (notes/37, Lemma 2), for every e simultaneously.
    """
    occ = defaultdict(list)  # edge -> [(item, position)]
    for j, X in enumerate(items):
        for p, e in enumerate(X):
            occ[e].append((j, p))
    order = sorted(range(len(items)), key=lambda j: (rank[items[j][0][0]], j))
    free_end = set()  # items whose successor slot is free
    pred = {}
    for j in order:
        Y = items[j]
        best, best_len = None, 0
        for i, p in occ.get(Y[0], ()):
            if i == j or i not in free_end or p == 0:
                continue
            X = items[i]
            L = len(X) - p
            if L <= best_len or L >= len(Y):
                continue
            if tuple(X[p:]) == tuple(Y[:L]):
                best, best_len = i, L
        if best is not None:
            pred[j] = best
            free_end.discard(best)
        free_end.add(j)
    succ = {i: j for j, i in pred.items()}
    runs = []
    for j in order:
        if j in pred:
            continue
        run = [j]
        while run[-1] in succ:
            run.append(succ[run[-1]])
        runs.append(run)
    return runs


def run_path(items, run) -> tuple:
    """The union of the items of a run (a path: consecutive items overlap)."""
    path = list(items[run[0]])
    for j in run[1:]:
        X = items[j]
        # the overlap with the current end
        L = min(len(X), len(path))
        while L > 0 and tuple(path[-L:]) != tuple(X[:L]):
            L -= 1
        path.extend(X[L:])
    return tuple(path)


def demands_from_runs(items, runs) -> dict:
    """The number of runs through every edge."""
    load = defaultdict(int)
    for run in runs:
        seen = set()
        for j in run:
            seen.update(items[j])
        for e in seen:
            load[e] += 1
    return dict(load)


def edge_demands(items, rank) -> dict:
    """mu(e) for every edge of an item: the maximum number of pairwise incompatible items through e (exact)."""
    items = normalize_items(items)
    return demands_from_runs(items, greedy_merge(items, rank))


def check_contiguous(G, constraint) -> tuple:
    """The constraint as a tuple of edges of G; raises ValueError if an edge is missing or it has a gap."""
    edges = tuple(tuple(e) for e in constraint)
    for a, b in zip(edges[:-1], edges[1:]):
        if a[1] != b[0]:
            raise ValueError(f"the subpath constraint {list(constraint)} is not contiguous (gap between {a} and {b})")
    for e in edges:
        if not G.has_edge(*e):
            raise ValueError(f"the edge {e} of a subpath constraint is not in the graph")
    return edges


# ======================================================================================= the instance
class FDSCInstance:
    """
    An FDSC instance: the DAG `G` (an `nx.DiGraph`), the integer flow values `flow` (a dict edge -> value, or the name
    of the edge attribute), and contiguous `constraints` (lists of edges). The edges with flow 0 are removed (no path of
    a decomposition uses them). The flow must be conserved at every node with in- and out-edges (checked).

    Methods: `demands()`, `is_feasible()`, `violations()`, `runs()`, `bridge_reduction()`, `decomposition()`,
    `excess(P)`, `is_safe(P, prefix_safe, mode)`, `maximal_safe_paths(paths, mode)`.
    """

    def __init__(self, G: nx.DiGraph, flow, constraints: list, max_enumeration: int = 8):
        if isinstance(flow, str):
            flow = {(u, v): d[flow] for u, v, d in G.edges(data=True)}
        self.flow = {}
        for (u, v) in G.edges():
            value = flow.get((u, v), 0)
            if value < 0 or abs(value - round(value)) > 1e-9:
                raise ValueError(f"the flow value {value} of the edge {(u, v)} is not a non-negative integer")
            if round(value) > 0:
                self.flow[(u, v)] = int(round(value))
        self.G = nx.DiGraph()
        self.G.add_nodes_from(G.nodes())
        self.G.add_edges_from(self.flow)
        if not nx.is_directed_acyclic_graph(self.G):
            raise ValueError("the graph is not a DAG")
        for v in self.G.nodes():
            if self.G.in_degree(v) > 0 and self.G.out_degree(v) > 0:
                fin = sum(self.flow[(u, v)] for u in self.G.predecessors(v))
                fout = sum(self.flow[(v, w)] for w in self.G.successors(v))
                if fin != fout:
                    raise ValueError(f"the flow is not conserved at the node {v}")
        self.order = list(nx.topological_sort(self.G))
        self.rank = {v: i for i, v in enumerate(self.order)}
        self.zero_flow_constraint = False
        cons = []
        for c in constraints:
            if len(c) == 0:
                continue
            edges = tuple(tuple(e) for e in c)
            for a, b in zip(edges[:-1], edges[1:]):
                if a[1] != b[0]:
                    raise ValueError(f"the subpath constraint {list(c)} is not contiguous (gap between {a} and {b})")
            if any(e not in self.flow for e in edges):
                if not all(G.has_edge(*e) for e in edges):
                    raise ValueError(f"an edge of the subpath constraint {list(c)} is not in the graph")
                self.zero_flow_constraint = True  # a constraint through an edge of flow 0: infeasible
            cons.append(edges)
        self.items = normalize_items(cons)
        self.max_enumeration = max_enumeration
        self._runs = None
        self._demands = None
        self._occ = None
        self.stats = defaultdict(int)

    # ------------------------------------------------------------------ feasibility (Theorem 1)
    def runs(self) -> list:
        """The greedy runs of the constraints (lists of item indices; `self.items` are the normalized constraints)."""
        if self._runs is None:
            valid = [j for j, X in enumerate(self.items) if all(e in self.flow for e in X)]
            if len(valid) < len(self.items):
                self._runs = []
            else:
                self._runs = greedy_merge(self.items, self.rank)
        return self._runs

    def demands(self) -> dict:
        """mu(e): the maximum number of pairwise incompatible constraints through every edge e."""
        if self._demands is None:
            self._demands = demands_from_runs(self.items, self.runs())
        return self._demands

    def violations(self) -> list:
        """The edges with f(e) < mu(e) (and the constraints through an edge of flow 0, as `None`)."""
        if self.zero_flow_constraint:
            return [None]
        return [e for e, m in self.demands().items() if self.flow[e] < m]

    def is_feasible(self) -> bool:
        """Whether an FDSC decomposition exists (Theorem 1: iff f(e) >= mu(e) for every edge)."""
        return len(self.violations()) == 0

    def run_paths(self) -> list:
        """The runs as paths (tuples of edges): every constraint is a subpath of one of them."""
        return [run_path(self.items, r) for r in self.runs()]

    # ------------------------------------------------------------------ bridge reduction (Lemmas 7-8 of Williams et al.)
    def bridge_reduction(self, reweight: bool = False):
        """
        The FD instance of the bridge reduction: returns `(H, flows, bridges)`, where `H` is the DAG G plus, for every
        run R, a new node `("__bridge__", i)` with the edges start(R) -> node -> end(R) (the bridge), `flows` the
        flow values of H (f minus the runs through each edge; the bridges carry 1, or more with `reweight`) and
        `bridges[i]` the run path. Every decomposition of `flows` (integer weights) expands to an FDSC decomposition of
        the instance (replace the bridge by its run). With `reweight` (Williams et al., Section 3.2, "bridge
        reweighting"): for every bridge in turn, the minimum flow left on its run's edges is moved onto the bridge.
        Raises ValueError if the instance is infeasible.
        """
        if not self.is_feasible():
            raise ValueError("the FDSC instance is infeasible")
        bridges = self.run_paths()
        flows = dict(self.flow)
        for R in bridges:
            for e in R:
                flows[e] -= 1
        H = nx.DiGraph()
        H.add_nodes_from(self.G.nodes())
        H.add_edges_from(self.G.edges())
        for i, R in enumerate(bridges):
            z = ("__bridge__", i)
            a, b = R[0][0], R[-1][1]
            H.add_edge(a, z)
            H.add_edge(z, b)
            flows[(a, z)] = 1
            flows[(z, b)] = 1
        if reweight:
            for i, R in enumerate(bridges):
                z = ("__bridge__", i)
                m = min(flows[e] for e in R)
                if m > 0:
                    for e in R:
                        flows[e] -= m
                    flows[(R[0][0], z)] += m
                    flows[(z, R[-1][1])] += m
        return H, flows, bridges

    @staticmethod
    def expand_bridges(path_nodes: list, bridges: list) -> list:
        """A node path of the bridge graph mapped back to G (each bridge node replaced by its run)."""
        out = []
        for v in path_nodes:
            if isinstance(v, tuple) and len(v) == 2 and v[0] == "__bridge__":
                R = bridges[v[1]]
                out.extend(e[1] for e in R[:-1])
            else:
                out.append(v)
        return out

    def decomposition(self, method: str = "greedy", reweight: bool = True, time_limit: float = None) -> list:
        """
        An FDSC decomposition, as a list of `(weight, [nodes])` source-to-sink paths of G: the bridge reduction (with
        bridge reweighting if `reweight`), decomposed by `method` = "greedy" (repeated maximum-bottleneck paths, as
        Williams et al.) or "catfish" (flowpaths/utils/catfishheuristic.py), and expanded. Identical paths are merged.
        Raises ValueError if the instance is infeasible.
        """
        H, flows, bridges = self.bridge_reduction(reweight=reweight)
        node_paths = _decompose(H, flows, method, time_limit)
        merged = {}
        for w, p in node_paths:
            q = tuple(self.expand_bridges(p, bridges))
            merged[q] = merged.get(q, 0) + w
        return [(w, list(p)) for p, w in merged.items()]

    # ------------------------------------------------------------------ safety
    def excess(self, P) -> int:
        """The excess of the path P (Khan et al.): positive iff P is flow-safe (in every decomposition of f)."""
        x = self.flow.get(tuple(P[0]), 0)
        for e in P[1:]:
            u = e[0]
            x -= sum(self.flow[(u, w)] for w in self.G.successors(u)) - self.flow.get(tuple(e), 0)
        return x

    def _components(self):
        """
        The connected components of the overlap relation of the items (two items are related if a suffix of one is a
        prefix of the other), with the number of greedy runs of each component through every edge: the greedy merge
        works independently on each component, so a safety test recomputes only the components touching P.
        Returns `(component of each item, list of per-component loads, total loads)`.
        """
        if getattr(self, "_comp", None) is None:
            parent = list(range(len(self.items)))

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            occ = self._item_occ()
            for j, Y in enumerate(self.items):
                for i, p in occ.get(Y[0], ()):
                    if i != j and p > 0 and len(self.items[i]) - p < len(Y) and \
                            tuple(self.items[i][p:]) == tuple(Y[:len(self.items[i]) - p]):
                        parent[find(i)] = find(j)
            comp = [find(j) for j in range(len(self.items))]
            loads = defaultdict(lambda: defaultdict(int))
            for run in self.runs():
                seen = set()
                for j in run:
                    seen.update(self.items[j])
                for e in seen:
                    loads[comp[run[0]]][e] += 1
            self._comp = (comp, loads, self.demands())
        return self._comp

    def _item_occ(self):
        if self._occ is None:
            occ = defaultdict(list)
            for j, X in enumerate(self.items):
                for p, e in enumerate(X):
                    occ[e].append((j, p))
            self._occ = occ
        return self._occ

    def _in_some_item(self, P) -> bool:
        for j, p in self._item_occ().get(P[0], ()):
            X = self.items[j]
            if p + len(P) <= len(X) and tuple(X[p:p + len(P)]) == tuple(P):
                return True
        return False

    def is_safe(self, P, prefix_safe: bool = False, mode: str = "auto"):
        """
        Whether the path P (a list of edges of G) is FDSC-safe (every FDSC decomposition has a path containing it).
        `prefix_safe`: P minus its last edge is known to be FDSC-safe (as in the two-finger scan; makes the test
        stronger and cheaper). `mode`: "auto" (default; sound: True only if proved), "exact" (enumerates the lift
        choices), "relaxation" (the suffix relaxation only; sound). Returns None if the instance is infeasible.
        """
        P = tuple(tuple(e) for e in P)
        if not self.is_feasible():
            return None
        if any(e not in self.flow for e in P):
            return False
        for a, b in zip(P[:-1], P[1:]):
            if a[1] != b[0]:
                raise ValueError("P must be a contiguous path")
        if len(P) == 1:
            return True
        if self.excess(P) > 0:
            self.stats["safe_by_excess"] += 1
            return True
        if self._in_some_item(P):
            self.stats["safe_in_constraint"] += 1
            return True
        return _AvoidTest(self, P, prefix_safe).decide(mode)

    def maximal_safe_paths(self, paths=None, mode: str = "auto", deadline: float = None) -> list:
        """
        All maximal FDSC-safe paths (lists of edges), by the two-finger scan along `paths` (the paths of one FDSC
        decomposition, as lists of nodes; default: those of `self.decomposition()`). Returns None if infeasible.
        With `deadline` (a `time.perf_counter()` value), the scan stops when it is reached: the windows found so far
        are safe (sound), but some maximal safe paths may be missing (`self.stats["deadline_reached"]`).
        """
        if not self.is_feasible():
            return None
        if paths is None:
            paths = [p for _, p in self.decomposition()]
        windows = set()
        for W in paths:
            W = _as_edges(W)
            W = [e for e in W if e in self.flow]
            n = len(W)
            if n == 0:
                continue
            x, y = 0, 1  # the window W[x:y] is safe
            while x < n:
                if deadline is not None and time.perf_counter() > deadline:
                    self.stats["deadline_reached"] = 1
                    windows.add(tuple(W[x:y]))
                    break
                if y < n and self.is_safe(W[x:y + 1], prefix_safe=True, mode=mode):
                    y += 1
                    continue
                windows.add(tuple(W[x:y]))
                x += 1
                y = max(y, x + 1)
            if self.stats.get("deadline_reached"):
                break
        return [list(P) for P in normalize_items(windows)]


def _as_edges(W) -> list:
    """A node path as its list of edges."""
    W = list(W)
    return list(zip(W[:-1], W[1:]))


# ======================================================================================= the avoid-and-test
class _AvoidTest:
    """
    The test "is there an FDSC decomposition avoiding P" on the product graph G^P (notes/37 §3). The copies of a node
    v are (v, state): state j >= 1 (on) for v = x_{j+1} reached along e_1..e_j, state 0 (off) otherwise; only
    x_2..x_q have two copies. Edges of G^P are pairs of copies.
    """

    def __init__(self, inst: FDSCInstance, P: tuple, prefix_safe: bool):
        self.inst = inst
        self.P = P
        self.q = len(P)
        self.xs = [P[0][0]] + [e[1] for e in P]  # x_1 .. x_{q+1}
        self.region = {self.xs[k]: k for k in range(1, self.q)}  # x_{k+1} -> k (0-based index of the node in xs)
        self.pidx = {e: i for i, e in enumerate(P)}
        self.prefix_safe = prefix_safe

    def delta(self, sigma, e):
        """The state after the edge e from state sigma (q: P completed)."""
        i = self.pidx.get(e)
        if i is not None:
            if sigma >= 1 and i == sigma:
                return sigma + 1
            if i == 0:
                return 1
        return 0

    def lift(self, X, a):
        """The lift of the path X from the start state a, as a tuple of copy edges, or None (invalid)."""
        sigma = a
        u = X[0][0]
        out = []
        for e in X:
            b = self.delta(sigma, e)
            if b == self.q:
                return None
            out.append(((e[0], sigma), (e[1], b)))
            sigma = b
        return tuple(out)

    def start_states(self, X):
        k = self.region.get(X[0][0])
        return (k, 0) if k is not None else (0,)

    def touches_region(self, X) -> bool:
        if X[0][0] in self.region:
            return True
        return any(e[1] in self.region for e in X)

    def decide(self, mode: str):
        inst = self.inst
        comp, comp_loads, total = inst._components()
        # the items of the components touching the region of P (the other components keep their runs and loads)
        touched = {comp[j] for j, X in enumerate(inst.items) if self.touches_region(X)}
        items = [X for j, X in enumerate(inst.items) if comp[j] in touched]
        base = dict(total)
        for c in touched:
            for e, m in comp_loads[c].items():
                base[e] -= m
        self.base = base
        if self.prefix_safe and self.q >= 2:
            C = self.P[:-1]
            items = [X for X in items if not is_subpath(C, X)]
            items.append(C)
        fixed, two = [], []  # fixed: lifted items; two: (on lift, off lift)
        for X in items:
            if not self.touches_region(X):
                fixed.append(tuple(((e[0], 0), (e[1], 0)) for e in X))
                continue
            lifts = [L for L in (self.lift(X, a) for a in self.start_states(X)) if L is not None]
            if len(lifts) == 0:
                return True  # X contains P in every lift: every decomposition has a path containing P
            if len(lifts) == 1:
                fixed.append(lifts[0])
            else:
                two.append((lifts[0], lifts[1]))
        if not two:
            inst.stats["tests_exact"] += 1
            return not self.feasible(fixed)
        # the suffix relaxation: the part where the two lifts coincide
        relaxed = list(fixed)
        for on, off in two:
            k = 0
            while k < len(on) and on[k] != off[k]:
                k += 1
            if k < len(on):
                relaxed.append(on[k:])
        if not self.feasible(relaxed):
            inst.stats["tests_relaxation_safe"] += 1
            return True
        if mode == "relaxation":
            inst.stats["tests_relaxation_unsafe"] += 1
            return False
        # a concrete choice of lifts that passes proves that P is not safe
        for choice in (1, 0):  # all off, all on
            if self.feasible(fixed + [pair[choice] for pair in two]):
                inst.stats["tests_two_lift_witness"] += 1
                return False
        if mode == "exact" or len(two) <= inst.max_enumeration:
            for bits in itertools.product((0, 1), repeat=len(two)):
                if len(set(bits)) == 1:
                    continue
                if self.feasible(fixed + [pair[b] for pair, b in zip(two, bits)]):
                    inst.stats["tests_two_lift_enumerated_unsafe"] += 1
                    return False
            inst.stats["tests_two_lift_enumerated_safe"] += 1
            return True
        inst.stats["tests_two_lift_undecided"] += 1
        return False  # sound: not proved safe

    def feasible(self, lifted) -> bool:
        """Whether an integral flow f' on G^P projecting onto f meets the demands of the lifted items (Theorem 1)."""
        inst = self.inst
        lifted = normalize_items(lifted)
        rank = _CopyRank(inst.rank)
        load = demands_from_runs(lifted, greedy_merge(lifted, rank))
        flow = inst.flow
        region = self.region
        on_load, off_load = defaultdict(int), defaultdict(int)
        for ce, m in load.items():
            (u, a), (v, b) = ce
            g = (u, v)
            if u in region:
                if a >= 1:
                    on_load[g] = m
                else:
                    off_load[g] = m
            elif m + self.base.get(g, 0) > flow[g]:
                return False
        # the on flow along P: a_1 = f(e_1); at x_k (k = 2..q) a_{k-1} = a_k + sum of the on flows of the other
        # out-edges; every two-copy edge g: on in [on_load, f - off_load]; a_q = 0 (e_q has no on copy)
        lo = hi = flow[self.P[0]]
        for k in range(1, self.q):
            x = self.xs[k]
            chain = self.P[k]
            Lo = Hi = 0
            for w in inst.G.successors(x):
                g = (x, w)
                a_lo, a_hi = on_load[g], flow[g] - off_load[g]
                if a_lo > a_hi:
                    return False
                if g == chain:
                    c_lo, c_hi = a_lo, a_hi
                else:
                    Lo += a_lo
                    Hi += a_hi
            if k == self.q - 1:
                c_lo, c_hi = 0, 0  # e_q has no on copy
                if off_load[chain] > flow[chain]:
                    return False
            lo, hi = max(c_lo, lo - Hi), min(c_hi, hi - Lo)
            if lo > hi:
                return False
        return True


class _CopyRank:
    """Topological rank of the copies (v, state) of G^P: that of v (copies of v are never adjacent)."""

    def __init__(self, rank):
        self.rank = rank

    def __getitem__(self, copy):
        return self.rank[copy[0]]


# ======================================================================================= plain decompositions
def _decompose(H: nx.DiGraph, flows: dict, method: str, time_limit: float = None) -> list:
    """A decomposition of the integral flow `flows` on the DAG H (sources to sinks), as `(weight, [nodes])`."""
    positive = {e: f for e, f in flows.items() if f > 0}
    if method == "catfish":
        from flowpaths.utils import catfishheuristic
        excess = defaultdict(int)
        for (u, v), f in positive.items():
            excess[u] += f
            excess[v] -= f
        Hp = nx.DiGraph()
        Hp.add_edges_from(positive)
        S, T = ("__S__",), ("__T__",)
        nodes = [S] + list(nx.topological_sort(Hp)) + [T]
        index = {v: i for i, v in enumerate(nodes)}
        edges = [(index[u], index[v], f) for (u, v), f in positive.items()]
        for v, x in excess.items():
            if x > 0:
                edges.append((0, index[v], x))
            elif x < 0:
                edges.append((index[v], len(nodes) - 1, -x))
        deadline = None if time_limit is None else time.perf_counter() + time_limit
        best = None
        for pool in (True, False):
            paths = catfishheuristic.catfish_decomposition(len(nodes), edges, 0, len(nodes) - 1, "full",
                                                           level1_pool=pool, deadline=deadline)
            if best is None or len(paths) < len(best):
                best = paths
        return [(w, [nodes[i] for i in p[1:-1]]) for w, p in best]
    if method != "greedy":
        raise ValueError(f"unknown decomposition method {method!r}")
    # greedy-width: repeatedly a maximum-bottleneck path from a super source (to the nodes with out-flow > in-flow)
    # to a super sink (from the nodes with in-flow > out-flow)
    remaining = dict(positive)
    excess = defaultdict(int)
    for (u, v), f in positive.items():
        excess[u] += f
        excess[v] -= f
    Hp = nx.DiGraph()
    Hp.add_edges_from(positive)
    order = list(nx.topological_sort(Hp))
    paths = []
    while any(x > 0 for x in excess.values()):
        best, arg = {}, {}
        for v in order:
            b, a = (excess[v], None) if excess[v] > 0 else (0, None)
            for u in Hp.predecessors(v):
                r = remaining.get((u, v), 0)
                if r > 0 and best.get(u, 0) > 0:
                    c = min(best[u], r)
                    if c > b:
                        b, a = c, u
            if b > 0:
                best[v], arg[v] = b, a
        cand = [(min(best[v], -excess[v]), v) for v in best if excess[v] < 0]
        if not cand:
            raise RuntimeError("the flow is not decomposable (not conserved)")
        b, v = max(cand, key=lambda t: t[0])
        path = [v]
        while arg[path[-1]] is not None:
            path.append(arg[path[-1]])
        path.reverse()
        for e in zip(path[:-1], path[1:]):
            remaining[e] -= b
            if remaining[e] == 0:
                del remaining[e]
        excess[path[0]] -= b
        excess[path[-1]] += b
        paths.append((b, path))
    return paths


# ======================================================================================= the hook of the models
FDSC_SAFE_PATHS = "optimize_with_fdsc_safe_paths"
FDSC_SAFE_PATHS_TIME_LIMIT = "fdsc_safe_paths_time_limit"
FDSC_SAFE_PATHS_MODE = "fdsc_safe_paths_mode"
DEFAULT_FDSC_SAFE_PATHS = False
DEFAULT_FDSC_SAFE_PATHS_TIME_LIMIT = 10.0
DEFAULT_FDSC_SAFE_PATHS_MODE = "auto"
FDSC_SAFE_PATHS_MODES = ("auto", "exact", "relaxation")


def init_options(model, optimization_options: dict):
    """Reads the options of the FDSC-safe paths into `model` (see `AbstractPathModelDAG`)."""
    # (the keys are spelled out for the registry test of the optimization options)
    model.optimize_with_fdsc_safe_paths = bool(optimization_options.get("optimize_with_fdsc_safe_paths", DEFAULT_FDSC_SAFE_PATHS))
    model.fdsc_safe_paths_time_limit = optimization_options.get("fdsc_safe_paths_time_limit", DEFAULT_FDSC_SAFE_PATHS_TIME_LIMIT)
    model.fdsc_safe_paths_mode = optimization_options.get("fdsc_safe_paths_mode", DEFAULT_FDSC_SAFE_PATHS_MODE)
    if model.fdsc_safe_paths_mode not in FDSC_SAFE_PATHS_MODES:
        raise ValueError(f"fdsc_safe_paths_mode must be one of {FDSC_SAFE_PATHS_MODES}, not {model.fdsc_safe_paths_mode!r}")


def cache_key(model) -> tuple:
    return (getattr(model, "optimize_with_fdsc_safe_paths", False), getattr(model, "fdsc_safe_paths_time_limit", None),
            getattr(model, "fdsc_safe_paths_mode", None))


def model_instance(model):
    """
    The FDSC instance of a path model on a DAG (`AbstractPathModelDAG` declaring `_exact_flow_edges()`, i.e.
    kFlowDecomp and the models of MinFlowDecomp), on its stDAG `model.G` with the forced flows of the source and sink
    edges, or `(None, reason)` if the FDSC theory does not apply: integer weights and a constraint covered by a path of
    weight >= 1 (`subpath_constraints_min_weight` None or in (0, 1]), full coverage, contiguous constraints, no given
    weights, every edge with an exact flow value except the source and sink edges, whose flows must be forced.
    """
    from flowpaths.utils import flowtigs
    if len(getattr(model, "subpath_constraints", []) or []) == 0:
        return None, "no subpath constraints"
    if getattr(model, "weight_type", None) is not int:
        return None, "not integer weights"
    min_weight = getattr(model, "subpath_constraints_min_weight", None)
    if min_weight is not None and not (0 < min_weight <= 1):
        return None, "subpath_constraints_min_weight not in (0, 1]"
    from flowpaths.utils import subpathused
    if not subpathused.full_coverage(model.G, model.subpath_constraints, model.subpath_constraints_coverage, model.subpath_constraints_coverage_length, model.length_attr):
        return None, "partial coverage of the constraints"
    if subpathused.is_relaxed(model):
        return None, "partially used subpath constraints"
    if getattr(model, "given_weights", None) is not None or getattr(model, "solution_weights_superset", None) is not None:
        return None, "given weights"
    exact_hook = getattr(model, "_exact_flow_edges", None)
    exact = exact_hook() if exact_hook is not None else None
    if not exact:
        return None, "no exact flow edges"
    if not model._flowtigs_is_dag():
        return None, "not a DAG"
    flows, F, reason = flowtigs.back_arc_flows(model.G, exact)
    if flows is None:
        return None, reason
    flows = {e: v for e, v in flows.items() if e != (model.G.sink, model.G.source)}
    if any(abs(v - round(v)) > 1e-9 or v < 0 for v in flows.values()):
        return None, "non-integral flow values"
    constraints = [list(c) for c in model.subpath_constraints[:model.num_input_subpath_constraints]]
    for c in constraints:
        if any(tuple(a)[1] != tuple(b)[0] for a, b in zip(c[:-1], c[1:])):
            return None, "gapped subpath constraints"
    try:
        return FDSCInstance(model.G, {e: int(round(v)) for e, v in flows.items()}, constraints), None
    except ValueError as err:
        return None, str(err)


def model_safe_lists(model) -> list:
    """
    The hook of `AbstractPathModelDAG._get_safe_lists()` (option `optimize_with_fdsc_safe_paths`): the maximal
    FDSC-safe paths, as lists of edges of the model graph, for the pool of safe lists. Every solution of the model
    (kFlowDecomp, any k) has positive-weight paths forming an FDSC decomposition, so every list lies in one of its
    paths. Statistics: `fdsc_safe_paths_*`.
    """
    stats = model.solve_statistics
    start = time.perf_counter()

    def done(status, lists=()):
        stats["fdsc_safe_paths_status"] = status
        stats["fdsc_safe_paths_time"] = time.perf_counter() - start
        return list(lists)

    if not getattr(model, "optimize_with_fdsc_safe_paths", False):
        return []
    inst, reason = model_instance(model)
    if inst is None:
        return done("skipped: " + reason)
    if not inst.is_feasible():
        stats["fdsc_infeasible_edges"] = len(inst.violations())
        return done("infeasible: no flow decomposition satisfies the subpath constraints")
    limit = getattr(model, "fdsc_safe_paths_time_limit", DEFAULT_FDSC_SAFE_PATHS_TIME_LIMIT)
    deadline = None if limit is None else start + limit
    paths = [p for _, p in inst.decomposition()]
    safe = inst.maximal_safe_paths(paths, mode=getattr(model, "fdsc_safe_paths_mode", DEFAULT_FDSC_SAFE_PATHS_MODE),
                                   deadline=deadline)
    contraction = model.contraction
    lists = []
    for P in safe:
        mapped = list(contraction.map_edge_sequence(list(P)))
        if len(mapped) > 0:
            lists.append(mapped)
    flow_safe_edges = 0
    for P in safe:
        # the edges of P not on a maximal flow-safe window of P (a rough measure of what the constraints add)
        if inst.excess(P) <= 0:
            flow_safe_edges += 1
    stats["fdsc_safe_paths_num"] = len(lists)
    stats["fdsc_safe_paths_not_flow_safe"] = flow_safe_edges
    for key, value in inst.stats.items():
        stats[f"fdsc_safe_paths_{key}"] = value
    if lists and flow_safe_edges > 0:
        stats["optimizations_applied"].add(FDSC_SAFE_PATHS)
    return done("time limit" if inst.stats.get("deadline_reached") else "done", lists)

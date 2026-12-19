"""
Flow decomposition with subpath constraints (FDSC): exact feasibility and the bridge reduction of Williams, Tomescu and
Mumey (IEEE/ACM TCBB 2023), used by `MinFlowDecomp` as an upper-bound heuristic with contiguous subpath constraints
(`optimize_with_fdsc_heuristic`).

**Setting.** A DAG `G` with flow values `f(e)` (non-negative integers, conserved at every node except the sources and
sinks), and *contiguous* subpath constraints (paths of `G`, as lists of edges). An *FDSC decomposition* is a family of
source-to-sink paths with integer weights >= 1 whose weighted sum is `f` on every edge, such that every constraint is a
subpath of one of its paths (any number of paths). Every solution of `MinFlowDecomp` with these constraints (integer
weights, full coverage, a constraint covered by a path of weight >= 1) is an FDSC decomposition, so an FDSC
decomposition with p paths is an upper bound p of the minimum.

**Feasibility.** Let `mu(e)` be the maximum number of constraints through `e` that pairwise lie on no common path. An
FDSC decomposition exists iff `f(e) >= mu(e)` for every edge `e`. `mu` is computed for all edges at once by a greedy
*merge*: constraints are processed by the topological order of their first node, and each one is appended to the run
of the not-yet-extended constraint with the longest suffix-prefix overlap (in edges) with it (the greedy of Williams et
al., Algorithm 1, made precise); the number of runs through `e` equals `mu(e)` for every `e` simultaneously.

**Bridge reduction.** Replacing every run by a *bridge* edge of flow 1 (and subtracting 1 on its edges) gives a flow
network whose decompositions expand to FDSC decompositions (Lemmas 7-8 of Williams et al.); with *bridge reweighting*
the minimum flow left on a run's edges is moved onto its bridge. The reduced flow is decomposed by the greedy
(maximum-bottleneck paths) or by the catfish heuristic (`flowpaths/utils/catfishheuristic.py`).

Integer weights >= 1 only; DAGs only.
"""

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
    through e, for every e simultaneously.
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


# ======================================================================================= the instance
class FDSCInstance:
    """
    An FDSC instance: the DAG `G` (an `nx.DiGraph`), the integer flow values `flow` (a dict edge -> value, or the name
    of the edge attribute), and contiguous `constraints` (lists of edges). The edges with flow 0 are removed (no path of
    a decomposition uses them). The flow must be conserved at every node with in- and out-edges (checked).

    Methods: `demands()`, `is_feasible()`, `violations()`, `runs()`, `bridge_reduction()`, `decomposition()`.
    """

    def __init__(self, G: nx.DiGraph, flow, constraints: list):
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
        self._runs = None
        self._demands = None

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


# ======================================================================================= the model of MinFlowDecomp
class FDSCHeuristicModel:
    """
    The best FDSC decomposition of the bridge reduction (with reweighting) over `methods` ("greedy", "catfish"), with
    the interface used by the loop over k of `MinFlowDecomp` (`is_solved()`, `get_solution()`, `is_valid_solution()`,
    `get_weights()`, `solve_statistics`). Solved only if the decomposition explains the flow of `G` exactly (every edge
    with a flow value) and covers every constraint. Raises ValueError (from `FDSCInstance`) if the constraints are
    not contiguous, the flow values are not non-negative integers or not conserved, or the graph is not a DAG.
    """

    def __init__(self, G: nx.DiGraph, flow_attr: str, constraints: list, methods: tuple = ("greedy", "catfish"),
                 time_limit: float = None):
        self.G = G
        self.flow_attr = flow_attr
        self.constraints = [tuple(tuple(e) for e in c) for c in constraints]
        self.methods = tuple(methods)
        self.time_limit = time_limit
        self.instance = FDSCInstance(G, flow_attr, constraints)
        self.solve_statistics = {}
        self._solution = None
        self._is_solved = False

    def solve(self) -> bool:
        start = time.perf_counter()
        stats = self.solve_statistics
        if not self.instance.is_feasible():
            stats["fdsc_heuristic_status"] = "infeasible"
            return False
        deadline = None if self.time_limit is None else start + self.time_limit
        best = None
        for method in self.methods:
            left = None if deadline is None else deadline - time.perf_counter()
            if left is not None and left <= 0:
                stats[f"fdsc_heuristic_{method}_status"] = "failed: time limit"
                continue
            try:
                decomposition = self.instance.decomposition(method=method, reweight=True, time_limit=left)
            except Exception as err:  # the catfish heuristic's time-out, or a defensive failure
                stats[f"fdsc_heuristic_{method}_status"] = f"failed: {type(err).__name__}"
                continue
            stats[f"fdsc_heuristic_num_paths_{method}"] = len(decomposition)
            if best is None or len(decomposition) < len(best):
                best = decomposition
        stats["fdsc_heuristic_time"] = time.perf_counter() - start
        if best is None:
            stats["fdsc_heuristic_status"] = "no decomposition"
            return False
        solution = {"paths": [list(p) for _, p in best], "weights": [w for w, _ in best]}
        if not self._is_valid_decomposition(solution):
            stats["fdsc_heuristic_status"] = "invalid"
            return False
        self._solution = solution
        self._is_solved = True
        stats["fdsc_heuristic_status"] = "ok"
        stats["fdsc_heuristic_num_paths"] = len(best)
        return True

    def _is_valid_decomposition(self, solution: dict) -> bool:
        explained = {(u, v): 0 for u, v in self.G.edges()}
        for path, weight in zip(solution["paths"], solution["weights"]):
            if weight < 1 or len(path) < 2:
                return False
            for e in zip(path[:-1], path[1:]):
                if e not in explained:
                    return False
                explained[e] += weight
        if any(explained[(u, v)] != d[self.flow_attr] for u, v, d in self.G.edges(data=True)):
            return False
        edge_paths = [list(zip(p[:-1], p[1:])) for p in solution["paths"]]
        return all(any(is_subpath(P, R) for P in edge_paths) for R in self.constraints)

    def is_solved(self) -> bool:
        return self._is_solved

    def get_solution(self, remove_empty_paths: bool = True) -> dict:
        if not self._is_solved:
            raise Exception("The FDSC heuristic found no decomposition.")
        return {"paths": [list(p) for p in self._solution["paths"]], "weights": list(self._solution["weights"])}

    def get_weights(self) -> list:
        """The distinct path weights of the decomposition (sorted)."""
        return sorted(set(self._solution["weights"])) if self._is_solved else []

    def is_valid_solution(self, tolerance: float = 0) -> bool:
        return self._is_solved and self._is_valid_decomposition(self._solution)

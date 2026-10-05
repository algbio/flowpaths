"""
The **path LP** of minimum flow decomposition, by column generation (notes/28 §3), and **cheap heuristic
decompositions** (notes/28 §4), as sources of candidate weights for the restricted-weight probe and as upper bounds.

## The LP

Columns are the source-to-sink paths $P$ of the stDAG, with a variable $\\lambda_P \\ge 0$ (the weight carried by $P$)
and the cost $1 / b(P)$, where $b(P)$ is the bottleneck (smallest flow value) of the constrained edges of $P$:

$$\\min \\sum_P \\frac{\\lambda_P}{b(P)} \\quad \\text{s.t.} \\quad \\sum_{P \\ni e} \\lambda_P = f(e) \\text{ for every constrained edge } e.$$

A decomposition into $k$ paths of weights $w_P \\le b(P)$ is a feasible point of cost $\\sum_P w_P / b(P) \\le k$, so the
optimum is a lower bound on the MFD (it is the LP relaxation of "$z_P \\ge w_P / b(P)$, minimize $\\sum_P z_P$"). It is
also at least the width: for an antichain $A$ of positive edges, $\\sum_P \\lambda_P / b(P) \\ge \\sum_{a \\in A}
\\sum_{P \\ni a} \\lambda_P / f(a) = |A|$.

**Pricing.** With the duals $\\pi_e$ of the flow rows, the reduced cost of $P$ is $1 / b(P) - \\sum_{e \\in P} \\pi_e$. For
every distinct flow value $\\beta$, a longest path by $\\pi$ in the subgraph of the edges with $f(e) \\ge \\beta$ (a DAG,
linear time) has bottleneck $\\ge \\beta$, hence reduced cost $\\le 1 / \\beta - \\pi(P)$; the most negative over $\\beta$ is
added, and the LP is optimal when none is negative (every path is considered at $\\beta = b(P)$). HiGHS solves the
restricted master LP; the greedy decomposition gives the first columns.

**Bounds at every iteration.** Every column contains a constrained edge, so $\\sum_P \\lambda_P \\le T = \\sum_e f(e)$,
and with $\\bar c_{\\min}$ the most negative reduced cost, $z_{RMP} + T \\bar c_{\\min}$ is a lower bound on the LP
(`lower_bound`); the column generation also stops (with this bound) when the pricing returns a column already present
(inaccurate duals).

**Weights and rounding.** The values $\\lambda_P$ (rounded) and $b(P)$ of the paths in the support are the *LP weights*;
a rounding (the support paths by decreasing $\\lambda_P$, each with the weight $\\min(\\mathrm{round}(\\lambda_P), $ residual
bottleneck$)$, then the greedy on the residual flow) gives a decomposition, an upper bound.
"""

import time

import networkx as nx

from . import mfdbounds
from .logging import logger


def _topological(stG):
    return list(stG.topological_order) if hasattr(stG, "topological_order") else list(nx.topological_sort(stG))


def _longest_path(stG, order, weight: dict, allowed) -> tuple:
    """The longest source-to-sink path (by `weight` on the edges, 0 on the others) using only the edges for which
    `allowed(e)` holds; returns (value, list of edges) or (None, None)."""
    best = {stG.source: 0.0}
    parent = {}
    for u in order:
        if u not in best:
            continue
        bu = best[u]
        for v in stG.successors(u):
            e = (u, v)
            if not allowed(e):
                continue
            val = bu + weight.get(e, 0.0)
            if v not in best or val > best[v] + 1e-12:
                best[v] = val
                parent[v] = u
    if stG.sink not in best:
        return None, None
    path = []
    v = stG.sink
    while v != stG.source:
        u = parent[v]
        path.append((u, v))
        v = u
    path.reverse()
    return best[stG.sink], path


class PathLP:
    """
    The path LP of `G` (integer or float flows; constrained edges as in MFDW: not ignored, not leaving the global source
    or entering the global sink). `solve()` runs the column generation within `time_limit` seconds (or
    `max_iterations`); then `value` is the LP optimum (a lower bound on the MFD if `optimal`), `support` the list of
    (path as list of edges, lambda, bottleneck) with lambda > 0, `fractional` the number of support paths with lambda
    below their bottleneck.
    """

    def __init__(self, G, flow_attr: str, edges_to_ignore=None, time_limit: float = 10.0, max_iterations: int = 5000,
                 stG=None):
        import flowpaths.stdag as stdag

        self.stG = stG if stG is not None else stdag.stDAG(G)
        self.flow_attr = flow_attr
        self.flows = mfdbounds.get_constrained_flows(self.stG, flow_attr, edges_to_ignore)
        self.time_limit = time_limit
        self.max_iterations = max_iterations
        self.value = None
        self.optimal = False
        self.support = []
        self.iterations = 0
        self.columns = 0
        self.time = 0.0

    def _bottleneck(self, path):
        values = [self.flows[e] for e in path if e in self.flows]
        return min(values) if values else None

    def solve(self) -> bool:
        import highspy
        import numpy as np

        start = time.perf_counter()
        stG = self.stG
        rows = [e for e, f in self.flows.items() if f > 0]
        zero = {e for e, f in self.flows.items() if f <= 0}
        if not rows:
            self.value, self.optimal = 0.0, True
            return True
        row_index = {e: i for i, e in enumerate(rows)}
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        inf = highspy.kHighsInf
        for e in rows:
            h.addRow(self.flows[e], self.flows[e], 0, np.array([], dtype=np.int32), np.array([], dtype=np.float64))
        columns = []

        def add_column(path):
            b = self._bottleneck(path)
            if b is None or b <= 0:
                return False
            idx = np.array(sorted(row_index[e] for e in path if e in row_index), dtype=np.int32)
            h.addCol(1.0 / b, 0.0, inf, len(idx), idx, np.ones(len(idx)))
            columns.append((path, b))
            return True

        # initial columns: the greedy decomposition
        flow_attr = self.flow_attr
        paths, _ = stG.decompose_using_max_bottleneck(flow_attr)
        for p in paths:
            add_column([(stG.source, p[0])] + list(zip(p[:-1], p[1:])) + [(p[-1], stG.sink)])
        order = _topological(stG)
        thresholds = sorted({f for f in self.flows.values() if f > 0})
        deadline = start + self.time_limit
        # every column contains a constrained edge, so Sum_P lambda_P <= Sum_e f(e) =: total, and
        # value + total * (most negative reduced cost) is a valid lower bound on the LP at every iteration
        total = sum(f for f in self.flows.values() if f > 0)
        existing = set()
        for path, _ in columns:
            existing.add(tuple(path))
        self.lower_bound = None
        while True:
            h.run()
            status = h.getModelStatus()
            if status != highspy.HighsModelStatus.kOptimal:
                logger.debug(f"{__name__}: path LP status {status}")
                break
            self.iterations += 1
            self.value = h.getInfo().objective_function_value
            duals = h.getSolution().row_dual
            pi = {e: duals[i] for e, i in row_index.items()}
            best = None
            for beta in thresholds:
                value, path = _longest_path(stG, order, pi,
                                            lambda e: e not in zero and (e not in self.flows or self.flows[e] >= beta))
                if path is None:
                    continue
                reduced = 1.0 / beta - value
                if best is None or reduced < best[0]:
                    best = (reduced, path)
            min_reduced = min(0.0, best[0]) if best is not None else 0.0
            bound = self.value + total * min_reduced
            self.lower_bound = bound if self.lower_bound is None else max(self.lower_bound, bound)
            if best is None or best[0] > -1e-9:
                self.optimal = True
                self.lower_bound = max(self.lower_bound, self.value - 1e-7 * max(1.0, self.value))
                break
            if tuple(best[1]) in existing:
                # (the duals are not accurate enough to price a new column: stop with the Lagrangian bound)
                break
            existing.add(tuple(best[1]))
            if not add_column(best[1]) or self.iterations >= self.max_iterations or time.perf_counter() > deadline:
                break
        values = h.getSolution().col_value if self.value is not None else [0.0] * len(columns)
        self.support = [(p, values[i], b) for i, (p, b) in enumerate(columns) if i < len(values) and values[i] > 1e-7]
        self.columns = len(columns)
        self.time = time.perf_counter() - start
        return self.optimal

    @property
    def fractional(self) -> int:
        return sum(1 for _, lam, b in self.support if lam < b - 1e-6)

    def weights(self, integer: bool = True) -> list:
        """The LP weights: the values lambda (rounded) and the bottlenecks of the support paths."""
        out = set()
        for _, lam, b in self.support:
            for x in (lam, b):
                x = int(round(x)) if integer else x
                if x > 0:
                    out.add(x)
        return sorted(out)

    def rounding(self) -> dict:
        """A decomposition from the support (see the module documentation): {"paths": node lists, "weights": ...}."""
        stG = self.stG
        residual = dict(self.flows)
        paths, weights = [], []
        for path, lam, b in sorted(self.support, key=lambda item: -item[1]):
            constrained = [e for e in path if e in residual]
            if not constrained:
                continue
            w = min(int(round(lam)), min(residual[e] for e in constrained))
            if w <= 0:
                continue
            for e in constrained:
                residual[e] -= w
            paths.append([v for (u, v) in path[:-1]])
            weights.append(w)
        # the greedy on the residual flow
        H = nx.DiGraph()
        for (u, v), f in residual.items():
            if f > 0:
                H.add_edge(u, v, flow=f)
        if H.number_of_edges() > 0:
            import flowpaths.stdag as stdag
            rest_paths, rest_weights = stdag.stDAG(H).decompose_using_max_bottleneck("flow")
            paths += [list(p) for p in rest_paths]
            weights += list(rest_weights)
        return {"paths": paths, "weights": weights}


# ============================================================================================ heuristic decompositions
def greedy_variant(stG, flow_attr: str, edges_to_ignore=None, rule: str = "bottleneck_long") -> dict:
    """
    A greedy decomposition of the flow of `stG` (integer or float): repeatedly a path of maximum bottleneck, ties broken
    by `rule` ("bottleneck_long": the most edges; "bottleneck_short": the fewest edges), or a path through the edge of
    largest residual flow with the largest bottleneck ("heaviest_edge"). Returns {"paths", "weights"} (node lists without
    the global source and sink), or None if the residual flow is not decomposable (not conserved).
    """
    flows = mfdbounds.get_constrained_flows(stG, flow_attr, edges_to_ignore)
    residual = {e: f for e, f in flows.items() if f > 0}
    order = _topological(stG)
    paths, weights = [], []
    guard = 0
    while residual:
        guard += 1
        if guard > 10 * len(flows) + 10:
            return None
        if rule == "heaviest_edge":
            target = max(residual, key=lambda e: (residual[e], str(e)))
            path = _widest_through(stG, order, residual, target)
        else:
            path = _widest_path(stG, order, residual, prefer_long=(rule == "bottleneck_long"))
        if path is None:
            return None
        constrained = [e for e in path if e in flows]
        b = min(residual[e] for e in constrained)
        for e in constrained:
            residual[e] -= b
            if residual[e] <= 1e-12:
                del residual[e]
        paths.append([v for (u, v) in path[:-1]])
        weights.append(b)
    return {"paths": paths, "weights": weights}


def _widest_path(stG, order, residual, prefer_long: bool):
    """Maximum-bottleneck source-to-sink path over the edges with residual flow (and the source/sink edges); ties by
    number of edges."""
    INF = float("inf")
    best = {stG.source: (INF, 0)}
    parent = {}
    for u in order:
        if u not in best:
            continue
        bu, lu = best[u]
        for v in stG.successors(u):
            e = (u, v)
            if e in residual:
                b = min(bu, residual[e])
            elif e[0] == stG.source or e[1] == stG.sink:
                b = bu
            else:
                continue
            length = lu + 1
            cand = (b, length if prefer_long else -length)
            if v not in best or cand > (best[v][0], best[v][1] if prefer_long else -best[v][1]):
                best[v] = (b, length)
                parent[v] = u
    if stG.sink not in best or best[stG.sink][0] in (INF, 0):
        return None
    path, v = [], stG.sink
    while v != stG.source:
        path.append((parent[v], v))
        v = parent[v]
    path.reverse()
    if not any(e in residual for e in path):
        return None
    return path


def _widest_through(stG, order, residual, target):
    """The maximum-bottleneck source-to-sink path through the edge `target`."""
    INF = float("inf")

    def widest(forward: bool):
        nodes = order if forward else list(reversed(order))
        start = stG.source if forward else stG.sink
        best = {start: INF}
        parent = {}
        for u in nodes:
            if u not in best:
                continue
            nbrs = stG.successors(u) if forward else stG.predecessors(u)
            for v in nbrs:
                e = (u, v) if forward else (v, u)
                if e in residual:
                    b = min(best[u], residual[e])
                elif e[0] == stG.source or e[1] == stG.sink:
                    b = best[u]
                else:
                    continue
                if v not in best or b > best[v]:
                    best[v] = b
                    parent[v] = u
        return best, parent

    fb, fp_ = widest(True)
    bb, bp = widest(False)
    u, v = target
    if u not in fb or v not in bb:
        return None
    left, x = [], u
    while x != stG.source:
        left.append((fp_[x], x))
        x = fp_[x]
    left.reverse()
    right, x = [], v
    while x != stG.sink:
        right.append((x, bp[x]))
        x = bp[x]
    return left + [target] + right


def heuristic_decompositions(G, flow_attr: str, edges_to_ignore=None, catfish_time_limit: float = 5.0, stG=None) -> dict:
    """{name: {"paths", "weights"}} of the cheap heuristics: the flowpaths greedy (maximum bottleneck), the greedy
    variants of `greedy_variant()`, and both variants of the catfish heuristic (integer flows only)."""
    import flowpaths.stdag as stdag
    from . import catfishheuristic

    stG = stG if stG is not None else stdag.stDAG(G)
    out = {}
    paths, weights = stG.decompose_using_max_bottleneck(flow_attr)
    out["greedy"] = {"paths": [list(p) for p in paths], "weights": list(weights)}
    for rule in ("bottleneck_long", "bottleneck_short", "heaviest_edge"):
        result = greedy_variant(stG, flow_attr, edges_to_ignore, rule)
        if result is not None:
            out[rule] = result
    for pool in (True, False):
        try:
            model = catfishheuristic.CatfishModel(G, flow_attr, time_limit=catfish_time_limit, variants=(pool,))
            model.solve()
            if model.is_solved():
                out[f"catfish_pool={pool}"] = model.get_solution()
        except Exception as e:  # (non-integer flows, ...)
            logger.debug(f"{__name__}: catfish skipped: {e}")
    return out


# ============================================================================================ MinFlowDecomp hook
use_path_lp_lowerbound = False
path_lp_time_limit = 5.0
# The LP optimum is rounded up after subtracting this margin (LP tolerances)
PATH_LP_MARGIN = 1e-4


def mfd_lower_bound(mfd, lowerbound: int) -> int:
    """
    `use_path_lp_lowerbound` (in `MinFlowDecomp.get_lowerbound_k()`): the path LP (module documentation) is a
    relaxation of MFD, so $\\lceil LB_{LP} \\rceil$ is a lower bound, where $LB_{LP}$ is the LP optimum when the column
    generation proves it within `path_lp_time_limit` seconds, and otherwise the Lagrangian bound $z_{RMP} + T \\cdot
    \\min(0, \\bar c_{\\min})$ ($T$ = the sum of the flow values, an upper bound on $\\sum_P \\lambda_P$). Valid with any weights (the LP relaxes them), with subpath constraints (they only
    remove decompositions) and with ignored edges (their flows are not constrained). Statistics: `path_lp_*`.
    """
    import math

    if not mfd.optimization_options.get("use_path_lp_lowerbound", use_path_lp_lowerbound):
        return lowerbound
    stats = mfd._bounds_statistics
    start = time.perf_counter()
    lp = PathLP(mfd.G, mfd.flow_attr, mfd.edges_to_ignore, stG=mfd._st_graph(),
                time_limit=mfd.optimization_options.get("path_lp_time_limit", path_lp_time_limit))
    try:
        lp.solve()
    except Exception as e:  # (an LP failure only loses the bound)
        stats["path_lp_status"] = f"error: {e}"
        return lowerbound
    stats["path_lp_time"] = time.perf_counter() - start
    stats["path_lp_value"] = lp.value
    stats["path_lp_optimal"] = lp.optimal
    stats["path_lp_iterations"] = lp.iterations
    stats["path_lp_bound"] = lp.lower_bound
    if lp.lower_bound is None:
        return lowerbound
    bound = math.ceil(lp.lower_bound - PATH_LP_MARGIN * max(1.0, lp.lower_bound))
    stats["path_lp_lowerbound"] = bound
    stats["path_lp_lowerbound_before"] = lowerbound
    return max(lowerbound, bound)

"""
Robust (minimum weighted inexact) flow decomposition: research prototype for the models of Stinzendorfer, Schiewe and
Oliveira, "A Robust Optimization Approach to Flow Decomposition", Oper. Res. Forum 7:67 (2026).

Input: a DAG and a finite set of scenarios, each giving an interval [lb_s(e), ub_s(e)] per edge. Objective of all
variants: a_y * (number of paths) + a_w * W, where W is the largest (over the scenarios) total weight (MWIFDP (7),
and (21a)/(24a) with a_y = a_w = 1).

Modes:
- "strict" (Section 5.2): one path set with one weight vector feasible for all scenarios; by Lemma 16 it is the
  MWIFDP on the intersected intervals [max_s lb_s, min_s ub_s]. Solved with a scan over k of kInexactFlowDecomp.
- "LA" (less adjustable, formulation (24)): the paths are shared by all scenarios, the weights are per scenario.
  Solved with a scan over k of the multi-scenario kInexactFlowDecomp, either monolithically (`use_ccg=False`) or by a
  column-and-constraint generation over the scenarios at every k (`use_ccg=True`; the idea of Algorithm 3 of the
  paper, with the fixed-path weight sub-problem (26)).
- "MA" (more adjustable, formulation (21)): only the number of paths is here-and-now. Given y with sum y = K, the
  constraints (21c)-(21j) of different scenarios share no variable, and W >= sum_i w_i^xi is the only coupling, so
      MA = min_K  a_y * K + a_w * max_s g_s(K),
  where g_s(K) is the minimum total weight of an inexact decomposition of scenario s with K paths (weights >= 0, as in
  (21i)). So MA needs no column-and-constraint generation: one single-scenario kInexactFlowDecomp per (s, K).

The scans over k are exact: the optimum W(k) is non-increasing in k (paths of weight 0 are allowed), every model is
solved with the objective cutoff W < (best - a_y * k) / a_w (only improving solutions), and the scan stops when
a_y * k + a_w * max_s L_s >= best, where L_s is the minimum flow value of scenario s (Lemma 11 of the paper). The
first k is a lower bound on the number of paths of positive weight (see kInexactFlowDecomp.get_lowerbound_k).

`reference_mip()` builds the monolithic formulations (7), (21) and (24) of the paper with a fixed bound K on the number
of paths (the y variables), without any flowpaths optimization: the baseline and the check of the optima.
"""

import math
import time
import itertools

import networkx as nx

import flowpaths as fp
import flowpaths.stdag as stdag
import flowpaths.utils.solverwrapper as sw
from flowpaths.kinexactflowdecomp import kInexactFlowDecomp
from flowpaths.utils import mfdbounds

INF = float("inf")


# ---------------------------------------------------------------------------------------------- helpers
def scenario_bounds(G: nx.DiGraph, scenarios: list, edges_to_ignore=()) -> tuple:
    """Lists (one per scenario) of dicts {edge: lb} and {edge: ub} over the edges of G not ignored."""
    ignore = set(edges_to_ignore)
    lbs, ubs = [], []
    for (la, ua) in scenarios:
        lbs.append({e: G.edges[e][la] for e in G.edges() if e not in ignore})
        ubs.append({e: G.edges[e][ua] for e in G.edges() if e not in ignore})
    return lbs, ubs


def intersect_scenarios(G: nx.DiGraph, scenarios: list, lb_attr="lb_strict", ub_attr="ub_strict", edges_to_ignore=()) -> nx.DiGraph:
    """A copy of G with the worst-case intervals [max_s lb_s, min_s ub_s] of Lemma 16 (ub < lb: no strict solution)."""
    H = G.copy()
    ignore = set(edges_to_ignore)
    for e in H.edges():
        if e in ignore:
            continue
        H.edges[e][lb_attr] = max(H.edges[e][la] for (la, ua) in scenarios)
        H.edges[e][ub_attr] = min(H.edges[e][ua] for (la, ua) in scenarios)
    return H


def weight_sum_lowerbounds(G: nx.DiGraph, scenarios: list, edges_to_ignore=()) -> list:
    """L_s = the minimum value of a flow within the intervals of scenario s (Lemma 11), None if there is none."""
    stG = stdag.stDAG(G)
    lbs, ubs = scenario_bounds(G, scenarios, edges_to_ignore)
    return [mfdbounds.min_flow_value(stG, lower=lb, upper=ub) for lb, ub in zip(lbs, ubs)]


def paths_lowerbound(G: nx.DiGraph, scenarios: list, edges_to_ignore=(), weight_type=int) -> int:
    """max over the scenarios of the minimum number of paths of positive weight (None if a scenario is infeasible)."""
    stG = stdag.stDAG(G)
    lbs, ubs = scenario_bounds(G, scenarios, edges_to_ignore)
    best = 1
    for lb, ub in zip(lbs, ubs):
        lower = {e: 1 for e in lb if lb[e] > 0}
        upper = dict(ub) if weight_type == int else {e: (0 if ub[e] == 0 else INF) for e in ub}
        value = mfdbounds.min_flow_value(stG, lower=lower, upper=upper)
        if value is None:
            return None
        best = max(best, value)
    return best


def min_weights_for_fixed_paths(paths: list, lb: dict, ub: dict, weight_type=int, solver_options=None):
    """Sub-problem (26) for one scenario: min sum_i w_i s.t. lb(e) <= sum_{i: e in P_i} w_i <= ub(e), w >= 0.
    `paths` are node lists (without the global source and sink). Returns (value, weights) or None if infeasible."""
    k = len(paths)
    on = {e: [] for e in lb}
    for i, p in enumerate(paths):
        for e in zip(p[:-1], p[1:]):
            if e in on:
                on[e].append(i)
    for e in lb:
        if lb[e] > 0 and len(on[e]) == 0:
            return None
    options = dict(solver_options or {})
    options.pop("objective_cutoff", None)
    options["threads"] = 1
    options["time_limit"] = max(1.0, float(options.get("time_limit", 60)))
    solver = sw.SolverWrapper(**options)
    w_ub = max([ub[e] for e in ub] + [0])
    w = solver.add_variables(list(range(k)), name_prefix="w", lb=0, ub=w_ub, var_type="integer" if weight_type == int else "continuous")
    for e in lb:
        if len(on[e]) == 0:
            continue
        expr = solver.quicksum(w[i] for i in on[e])
        solver.add_constraint(expr >= lb[e], name=f"lb_{e[0]}_{e[1]}")
        solver.add_constraint(expr <= ub[e], name=f"ub_{e[0]}_{e[1]}")
    solver.set_objective(solver.quicksum(w[i] for i in range(k)), sense="minimize")
    solver.optimize()
    if solver.get_model_status() != "kOptimal":
        return None
    values = solver.get_values(w)
    ws = [values[i] for i in range(k)]
    if weight_type == int:
        ws = [int(round(x)) for x in ws]
    return sum(ws), ws


def _cutoff_W(best, k, a_y, a_w, weight_type):
    """The largest W that improves on `best` at k (None: no cutoff)."""
    if best == INF or a_w == 0:
        return None
    c = (best - a_y * k) / a_w
    if weight_type == int and float(a_y).is_integer() and float(a_w).is_integer():
        return math.ceil(c - 1e-9) - 1
    return c - 1e-6 * max(1.0, abs(c))


# ---------------------------------------------------------------------------------------------- the solver
class RobustFlowDecomp:
    """
    Solves the strict, LA or MA robust flow decomposition (see the module docstring) with a scan over k.

    - `G`: DAG with string nodes; `scenarios`: list of (lb_attr, ub_attr).
    - `a_y`, `a_w`: objective weights (a_y > 0, or give `k_max`).
    - `use_ccg` (LA only): column-and-constraint generation over the scenarios at every k.
    - `use_cutoff`: the objective cutoff of the scan (exact); `False` solves every k to optimality.
    - `optimization_options`, `solver_options`: passed to every kInexactFlowDecomp (`time_limit` in `solver_options`
      is the time limit of the whole scan).
    """

    def __init__(self, G, scenarios, mode="LA", a_y=1, a_w=1, weight_type=int, k_max=None, use_ccg=False,
                 use_cutoff=True, lowerbound="flow_width", use_weight_sum_stop=True, edges_to_ignore=(),
                 optimization_options=None, solver_options=None):
        if mode not in ["strict", "LA", "MA"]:
            raise ValueError("mode must be 'strict', 'LA' or 'MA'")
        self.G = G
        self.scenarios = list(scenarios)
        self.mode = mode
        self.a_y, self.a_w = a_y, a_w
        self.weight_type = weight_type
        self.use_ccg = use_ccg and mode == "LA" and len(self.scenarios) > 1
        self.use_cutoff = use_cutoff
        if lowerbound not in ["flow_width", "width", "one"]:
            raise ValueError("lowerbound must be 'flow_width', 'width' or 'one'")
        # the first k of the scan: "flow_width" (the minimum number of paths of positive integer weight, at most ub(e)
        # of them through e), "width" (the paths covering the edges with lb > 0: the presolve of the paper, Lemma 13), 1
        self.lowerbound = lowerbound
        # stop the scan when a_y * k + a_w * max_s L_s >= best (L_s: Lemma 11); otherwise when a_y * k >= best
        self.use_weight_sum_stop = use_weight_sum_stop
        self.edges_to_ignore = list(edges_to_ignore)
        self.optimization_options = dict(optimization_options or {})
        self.solver_options = dict(solver_options or {})
        self.time_limit = float(self.solver_options.get("time_limit", INF))
        if k_max is None:
            if a_y <= 0:
                raise ValueError("a_y = 0 needs k_max (the problem is then polynomial, Lemma 11)")
            m = G.number_of_edges()
            k_max = m * (len(self.scenarios) if mode == "LA" else 1) + 1
        self.k_max = k_max
        self.stats = {"models": 0, "ccg_iterations": 0, "ccg_max_scenarios": 0, "subproblems": 0, "k_values": []}
        self.result = None

    # ---------------------------------------------------------------- building blocks
    def _remaining(self):
        return self.time_limit - (time.perf_counter() - self._start)

    def _solve_model(self, graph, scenarios, k, cutoff):
        """Builds and solves one kInexactFlowDecomp; returns (status, W, paths, scenario_weights, model)."""
        remaining = self._remaining()
        if remaining <= 0:
            return "timeout", None, None, None, None
        options = dict(self.solver_options)
        options["time_limit"] = remaining
        objective = "weight_sum" if self.a_w > 0 else "none"
        if cutoff is not None and self.use_cutoff and objective == "weight_sum":
            options["objective_cutoff"] = cutoff
        model = kInexactFlowDecomp(graph, k=k, scenarios=scenarios, weight_type=self.weight_type, objective=objective,
                                   edges_to_ignore=self.edges_to_ignore, optimization_options=dict(self.optimization_options),
                                   solver_options=options)
        self.stats["models"] += 1
        model.solve()
        if model.is_solved():
            sol = model.get_solution()
            W = max(sum(ws) for ws in sol["scenario_weights"])
            return "optimal", W, sol["paths"], sol["scenario_weights"], model
        status = model.solver.get_model_status()
        if status == "kInfeasible":
            return "infeasible", None, None, None, model
        return "timeout", None, None, None, model

    def _solve_LA_ccg(self, graph, k, cutoff):
        """Column-and-constraint generation over the scenarios, at fixed k."""
        lbs, ubs = scenario_bounds(graph, self.scenarios, self.edges_to_ignore)
        # start with the scenario of largest minimum flow value (the heaviest one)
        order = sorted(range(len(self.scenarios)), key=lambda s: -(self._L[s] or 0))
        active = [order[0]]
        while True:
            self.stats["ccg_iterations"] += 1
            self.stats["ccg_max_scenarios"] = max(self.stats["ccg_max_scenarios"], len(active))
            status, W_m, paths, weights, _ = self._solve_model(graph, [self.scenarios[s] for s in active], k, cutoff)
            if status != "optimal":
                return status, None, None, None
            W_m = W_m if self.a_w > 0 else 0
            all_weights = {s: weights[j] for j, s in enumerate(active)}
            worst_s, worst_val, infeasible_s = None, -INF, None
            for s in range(len(self.scenarios)):
                if s in all_weights:
                    continue
                if self._remaining() <= 0:
                    return "timeout", None, None, None
                self.stats["subproblems"] += 1
                r = min_weights_for_fixed_paths(paths, lbs[s], ubs[s], self.weight_type, self.solver_options)
                if r is None:
                    infeasible_s = s
                    break
                all_weights[s] = r[1]
                if r[0] > worst_val:
                    worst_s, worst_val = s, r[0]
            if infeasible_s is not None:
                active.append(infeasible_s)
                continue
            if self.a_w == 0 or worst_s is None or worst_val <= W_m + 1e-6:
                W = max(sum(all_weights[s]) for s in all_weights)
                return "optimal", W, paths, [all_weights[s] for s in range(len(self.scenarios))]
            active.append(worst_s)

    # ---------------------------------------------------------------- the scans
    def solve(self):
        self._start = time.perf_counter()
        graph = self.G
        scenarios = self.scenarios
        if self.mode == "strict":
            graph = intersect_scenarios(self.G, self.scenarios, edges_to_ignore=self.edges_to_ignore)
            scenarios = [("lb_strict", "ub_strict")]
            for e in graph.edges():
                if e not in set(self.edges_to_ignore) and graph.edges[e]["lb_strict"] > graph.edges[e]["ub_strict"]:
                    return self._finish("infeasible", INF, None, None, None)
        self._graph, self._scen = graph, scenarios
        self._L = weight_sum_lowerbounds(graph, scenarios, self.edges_to_ignore) if self.weight_type == int else [0] * len(scenarios)
        if any(L is None for L in self._L):
            return self._finish("infeasible", INF, None, None, None)
        Wlb = max(self._L) if (self.a_w > 0 and self.use_weight_sum_stop) else 0
        k_lb = paths_lowerbound(graph, scenarios, self.edges_to_ignore, self.weight_type if self.lowerbound == "flow_width" else float)
        if k_lb is None:
            return self._finish("infeasible", INF, None, None, None)
        if self.lowerbound == "one":
            k_lb = 1
        self.stats["k_lowerbound"] = k_lb
        self.stats["W_lowerbound"] = Wlb

        best, best_sol = INF, None
        status = "infeasible"
        for k in range(k_lb, self.k_max + 1):
            if self.a_y * k + self.a_w * Wlb >= best - 1e-9:
                break
            cutoff = _cutoff_W(best, k, self.a_y, self.a_w, self.weight_type)
            self.stats["k_values"].append(k)
            if self.mode == "MA":
                st, W, sol = self._solve_MA_k(graph, scenarios, k, cutoff)
            elif self.use_ccg:
                st, W, paths, weights = self._solve_LA_ccg(graph, k, cutoff)
                sol = (paths, weights)
            else:
                st, W, paths, weights, _ = self._solve_model(graph, scenarios, k, cutoff)
                sol = (paths, weights)
            if st == "timeout":
                status = "timeout"
                break
            if st == "infeasible":
                continue
            value = self.a_y * k + self.a_w * (W if self.a_w > 0 else 0)
            if value < best - 1e-9:
                best, best_sol = value, (k, W, sol)
            status = "optimal"
            if self.a_w == 0:
                break
        if status == "timeout":
            return self._finish("timeout", best, *(best_sol if best_sol else (None, None, None)))
        if best_sol is None:
            return self._finish("infeasible", INF, None, None, None)
        return self._finish("optimal", best, *best_sol)

    def _solve_MA_k(self, graph, scenarios, k, cutoff):
        # the scenarios in decreasing order of their last value (the likely maximum first: the cutoff prunes earlier)
        order = sorted(range(len(scenarios)), key=lambda s: -self._last_g.get(s, self._L[s] or 0)) if hasattr(self, "_last_g") else \
            sorted(range(len(scenarios)), key=lambda s: -(self._L[s] or 0))
        self._last_g = getattr(self, "_last_g", {})
        worst = 0
        sols = {}
        for s in order:
            st, W, paths, weights, _ = self._solve_model(graph, [scenarios[s]], k, cutoff)
            if st != "optimal":
                return st, None, None
            W = W if self.a_w > 0 else 0
            self._last_g[s] = W
            sols[s] = (paths, weights[0])
            worst = max(worst, W)
        return "optimal", worst, [sols[s] for s in range(len(scenarios))]

    def _finish(self, status, objective, k, W, sol):
        self.stats["time"] = time.perf_counter() - self._start if hasattr(self, "_start") else 0.0
        self.result = {"status": status, "objective": objective, "k": k, "W": W, "solution": sol, "stats": self.stats}
        return self.result


# ---------------------------------------------------------------------------------------------- the paper's MIPs
def reference_mip(G, scenarios, K, mode="LA", a_y=1, a_w=1, weight_type=int, edges_to_ignore=(), solver_options=None):
    """
    The monolithic formulations of the paper with K potential paths and binary y_i, no flowpaths optimization:
    mode "LA" = (24) (x shared, w per scenario), "MA" = (21) (x and w per scenario), "single" = (7) (one scenario).
    McCormick products with M_s = max_e ub_s(e). Returns (status, objective, solve time).
    """
    stG = stdag.stDAG(G)
    lbs, ubs = scenario_bounds(stG, scenarios, set(edges_to_ignore) | set(stG.source_sink_edges))
    S = len(scenarios)
    options = dict(solver_options or {})
    solver = sw.SolverWrapper(**options)
    vtype = "integer" if weight_type == int else "continuous"
    E = list(stG.edges())
    idx = list(range(K))
    y = solver.add_variables(idx, name_prefix="y", lb=0, ub=1, var_type="integer")
    xs = {}
    x_scen = range(S) if mode == "MA" else [0]
    for s in x_scen:
        xs[s] = solver.add_variables([(u, v, i) for (u, v) in E for i in idx], name_prefix=f"x{s}_", lb=0, ub=1, var_type="integer")
        x = xs[s]
        for i in idx:
            solver.add_constraint(solver.quicksum(x[(stG.source, v, i)] for v in stG.successors(stG.source)) == y[i], name=f"src_{s}_{i}")
            solver.add_constraint(solver.quicksum(x[(u, stG.sink, i)] for u in stG.predecessors(stG.sink)) == y[i], name=f"snk_{s}_{i}")
            for v in stG.nodes():
                if v in (stG.source, stG.sink):
                    continue
                solver.add_constraint(solver.quicksum(x[(u, v, i)] for u in stG.predecessors(v))
                                      == solver.quicksum(x[(v, w, i)] for w in stG.successors(v)), name=f"cons_{s}_{v}_{i}")
    W = solver.add_variables(["W"], name_prefix="W", lb=0, ub=INF, var_type=vtype)["W"]
    for s in range(S):
        M = max([ubs[s][e] for e in ubs[s]] + [0])
        x = xs[s] if mode == "MA" else xs[0]
        w = solver.add_variables(idx, name_prefix=f"w{s}_", lb=0, ub=M, var_type=vtype)
        pi = solver.add_variables([(u, v, i) for (u, v) in lbs[s] for i in idx], name_prefix=f"pi{s}_", lb=0, ub=M, var_type=vtype)
        for (u, v) in lbs[s]:
            for i in idx:
                solver.add_binary_continuous_product_constraint(binary_var=x[(u, v, i)], continuous_var=w[i], product_var=pi[(u, v, i)],
                                                                lb=0, ub=M, name=f"mc_{s}_{u}_{v}_{i}")
            expr = solver.quicksum(pi[(u, v, i)] for i in idx)
            solver.add_constraint(expr >= lbs[s][(u, v)], name=f"lb_{s}_{u}_{v}")
            solver.add_constraint(expr <= ubs[s][(u, v)], name=f"ub_{s}_{u}_{v}")
        solver.add_constraint(W >= solver.quicksum(w[i] for i in idx), name=f"W_{s}")
    solver.set_objective(a_y * solver.quicksum(y[i] for i in idx) + a_w * W, sense="minimize")
    start = time.perf_counter()
    solver.optimize()
    t = time.perf_counter() - start
    status = solver.get_model_status()
    if status == "kOptimal":
        return "optimal", solver.get_objective_value(), t
    if status == "kInfeasible":
        return "infeasible", INF, t
    return "timeout", None, t


# ---------------------------------------------------------------------------------------------- brute force (tests)
def _st_paths(G):
    sources = [v for v in G.nodes() if G.in_degree(v) == 0]
    sinks = [v for v in G.nodes() if G.out_degree(v) == 0]
    paths = []
    for s in sources:
        for t in sinks:
            paths += [list(p) for p in nx.all_simple_paths(G, s, t)] if s != t else []
    return paths


def _min_weights_brute(paths, lb, ub):
    """min sum of integer weights >= 0 on `paths` meeting the intervals (None if infeasible), by enumeration."""
    if len(paths) == 0:
        return 0 if all(lb[e] <= 0 for e in lb) else None
    w_ub = max([ub[e] for e in ub] + [0])
    best = None
    on = {e: [i for i, p in enumerate(paths) if e in set(zip(p[:-1], p[1:]))] for e in lb}
    for ws in itertools.product(range(w_ub + 1), repeat=len(paths)):
        if best is not None and sum(ws) >= best:
            continue
        if all(lb[e] <= sum(ws[i] for i in on[e]) <= ub[e] for e in lb):
            best = sum(ws)
    return best


def brute_force(G, scenarios, mode="LA", a_y=1, a_w=1, k_max=None):
    """The optimum of strict / LA / MA with integer weights by enumeration of path sets and weights (tiny graphs only).
    Returns (objective, number of paths) or (inf, None)."""
    all_paths = _st_paths(G)
    lbs, ubs = scenario_bounds(G, scenarios)
    if mode == "strict":
        lbs = [{e: max(lb[e] for lb in lbs) for e in lbs[0]}]
        ubs = [{e: min(ub[e] for ub in ubs) for e in ubs[0]}]
    S = len(lbs)
    k_max = k_max or len(all_paths)
    best, best_k = INF, None
    # g[s][k] for MA / values per path set for LA
    for k in range(0, k_max + 1):
        for subset in itertools.combinations(range(len(all_paths)), k):
            paths = [all_paths[i] for i in subset]
            if mode == "MA":
                continue
            vals = [_min_weights_brute(paths, lbs[s], ubs[s]) for s in range(S)]
            if any(v is None for v in vals):
                continue
            obj = a_y * k + a_w * max(vals)
            if obj < best:
                best, best_k = obj, k
    if mode == "MA":
        # distinct paths suffice: two copies of a path can be merged (weights summed) within a scenario
        for k in range(0, k_max + 1):
            worst = 0
            for s in range(S):
                g = None
                for kk in range(0, k + 1):
                    for subset in itertools.combinations(range(len(all_paths)), kk):
                        v = _min_weights_brute([all_paths[i] for i in subset], lbs[s], ubs[s])
                        if v is not None and (g is None or v < g):
                            g = v
                if g is None:
                    worst = None
                    break
                worst = max(worst, g)
            if worst is None:
                continue
            obj = a_y * k + a_w * worst
            if obj < best:
                best, best_k = obj, k
    return best, best_k

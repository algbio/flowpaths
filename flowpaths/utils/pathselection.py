"""
Path-selection reformulation of kLeastAbsErrors in annotated mode (research option; flowpaths-paper notes/52 §21).

Setting: the annotated mode without annotated paths (no annotated paths at all, or the model of the free paths on the
residual of fixed annotated weights, see `annotatedpaths.setup_residual`), k >= 1 free paths, and a group of
`novel_path_required_subpaths` whose members are all *source-to-sink* paths of the graph: the first node has no
in-edge and the last node no out-edge in the internal graph (with the additional edges). A free path of positive weight
contains a member P of that group; a source-to-sink path containing P starts at the first node of P (nothing enters it)
and ends at its last node, so it *is* P. Hence every used free path is one of the candidates C (the members of the
group that satisfy all the rules), and the model is equivalent to the path-selection model

    min  sum_e lambda_e |f(e) - sum_{c in C, e in c} w_c|  +  lambda_add sum_{additional e used} 1  +  lambda_nov sum_c u_c
    s.t. sum_c u_c <= k,   w_c <= W u_c,   w_c >= rho F u_c,   u_c binary,   w_c in [0, W] (integer with weight_type=int),

with the same error variables as kLeastAbsErrors (integer with weight_type=int), the same bound W of the free weights
(`annotatedpaths.free_weight_ub`; also sound for a candidate carrying several free paths: lowering w_c to W lowers every
error of c), and an additional edge "used" if a used candidate goes through it. Equal optima for every k:
- a solution of the model gives one: its used free paths are candidates; equal candidates merge (weights summed: at
  least rho F, one novelty cost instead of several, the same explained flow), unused free paths have weight 0;
- a solution of the selection gives one with at most k used free paths (one per used candidate); the unused free paths
  follow a used candidate, or an s-t path of the graph without additional edges (required to exist: otherwise the
  reformulation is not applied), so they add no cost.

Opt-in: `optimization_options={SELECTION_OPTION: True}` (default off). Not applied (the usual model is built) with
remaining subpath constraints, `cover_every_edge`, given weights, k = 0, a
graph whose every s-t path uses an additional edge, more than `MAX_CANDIDATES` candidates. The candidates are free of the k free-path variables x_{e,i} and of
the weight products, and of the k-fold symmetry: one binary and one weight per candidate.
"""
import math
import time

import flowpaths.utils as utils
from flowpaths.utils import annotatedpaths
from flowpaths.utils import solverwrapper as sw
from flowpaths.utils import timebudget
from flowpaths.utils import preprocessingcache

SELECTION_OPTION = "optimize_with_annotated_path_selection"
MAX_CANDIDATES = 5000


def _source_to_sink(model, edges) -> bool:
    G = model.G_internal
    return len(edges) > 0 and G.in_degree(edges[0][0]) == 0 and G.out_degree(edges[-1][1]) == 0


def candidate_paths(model):
    """The candidates (lists of edges of `model.G`) if the reformulation applies to `model`, else None."""
    if not getattr(model, "annotated_mode", False) or model.annotated_k_zero or model.num_annotated_paths > 0:
        return None
    if model.subpath_constraints or getattr(model, "cover_every_edge", False) \
            or getattr(model, "solution_weights_superset", None) is not None:
        return None
    groups = [g for g in getattr(model, "rule_groups", []) if g and all(_source_to_sink(model, p) for p in g)]
    if not groups:
        return None
    seen, candidates = set(), []
    for p in min(groups, key=len):
        key = tuple(p)
        if key in seen:
            continue
        seen.add(key)
        # (with the edges from s and to t: in edge-weighted graphs a forbidden / exclusive node stands for all its
        # out-edges, also the one to t)
        full = [(model.G.source, p[0][0])] + list(p) + [(p[-1][1], model.G.sink)]
        if annotatedpaths.check_rules(model, [full], [1.0], 0.0):
            candidates.append(list(p))
    if len(candidates) > MAX_CANDIDATES:
        return None
    return candidates


def _route_without_additional_edges(model):
    """An s-t path (nodes of `model.G` without s and t) that uses no additional edge, or None."""
    G, s, t = model.G, model.G.source, model.G.sink
    additional = set(model.additional_edges)
    parent, stack = {s: None}, [s]
    while stack:
        u = stack.pop()
        if u == t:
            break
        for v in G.successors(u):
            if v not in parent and (u, v) not in additional:
                parent[v] = u
                stack.append(v)
    if t not in parent:
        return None
    path, v = [], parent[t]
    while v is not None and v != s:
        path.append(v)
        v = parent[v]
    return path[::-1]


def setup_selection(model) -> bool:
    """Called by the constructor of kLeastAbsErrors in annotated mode (before the component split). If the
    reformulation applies, installs the selection model as `model._component_split` (the hook through which the model is
    solved) and returns True."""
    stats = model.solve_statistics
    user_optimization_options = getattr(model, "_annotated_user_optimization_options", {})
    if not user_optimization_options.get("optimize_with_annotated_path_selection", False):   # (= SELECTION_OPTION)
        stats["annotated_selection"] = "off"
        return False
    candidates = candidate_paths(model)
    if candidates is None:
        return False
    idle_route = _route_without_additional_edges(model) if model.additional_edges else None
    if model.additional_edges and idle_route is None:
        return False
    model._component_split = SelectionModel(model, candidates, idle_route)
    model.solver = _SelectionSolverStatus(model._component_split)
    stats["annotated_selection"] = len(candidates)
    utils.logger.info(f"{__name__}: graph id = {utils.fpid(model.G)}: every used free path is one of {len(candidates)} "
                      f"source-to-sink candidates, solved as a path-selection model")
    return True


class SelectionModel:
    """The path-selection model (see the module docstring), installed as `model._component_split`: the model calls its
    `solve()`, `get_objective_value()` and `is_valid_solution()`."""

    def __init__(self, model, candidates: list, idle_route):
        self.model, self.candidates, self.idle_route = model, candidates, idle_route
        self.solver = None
        self.status = None
        self.objective = None
        self.cutoff_used = False

    def _counted_edges(self):
        m = self.model
        return [(u, v) for u, v, data in m.G.edges(data=True)
                if m.flow_attr in data and (u, v) not in m.edges_to_ignore and (u, v) not in m.additional_edges]

    def solve(self) -> bool:
        """Solved with the objective cutoff U (the optimum with one free path fewer, passed by NumPathsOptimization:
        OPT(k) <= U), which prunes the search; if nothing is found within it (numerically), again without."""
        if self._solve(use_cutoff=True):
            return True
        if self.cutoff_used and self.status == sw.SolverWrapper.infeasible_status:
            return self._solve(use_cutoff=False)
        return False

    def _solve(self, use_cutoff: bool) -> bool:
        model = self.model
        start = time.perf_counter()
        integer = model.weight_type == int
        vtype = "integer" if integer else "continuous"
        W = annotatedpaths.free_weight_ub(model)
        min_w = model.novel_path_min_relative_weight * model.annotated_total_flow
        on_edge = {}
        for c, edges in enumerate(self.candidates):
            for e in edges:
                on_edge.setdefault(e, []).append(c)
        counted = self._counted_edges()
        self.counted = counted
        # integer weights and integer flow values: the errors |f - y| are integers, continuous variables suffice
        err_type = "integer" if integer and any(not float(model.G.edges[e][model.flow_attr]).is_integer()
                                                for e in counted) else "continuous"
        n = len(self.candidates)
        opts = timebudget.solver_options(model, model.solver_options)
        U = getattr(model, "annotated_objective_upper_bound", None)
        self.cutoff_used = use_cutoff and U is not None
        if self.cutoff_used:
            # (the solver's objective leaves out the constant errors of the edges on no candidate)
            pre_const = sum(model.edge_error_scaling.get(e, 1) * (math.ceil(model.G.edges[e][model.flow_attr] - 1e-9)
                            if integer else model.G.edges[e][model.flow_attr]) for e in self._counted_edges()
                            if not any(e in c for c in self.candidates))
            opts["objective_cutoff"] = float(U) - pre_const + 1e-6 * max(1.0, abs(float(U))) + 1e-6
        solver = sw.SolverWrapper(**opts)
        self.solver = solver
        # The bound of each candidate c: the weighted median m_c of the flow values of its counted edges (weights: the
        # error scaling factors), or rho F if larger. Some optimal solution has w_c <= max(m_c, rho F): if w_c > m_c, the
        # edges of c with f(e) <= m_c are over-explained (y(e) >= w_c > f(e)) and carry at least half of the scaled
        # weight of c, so lowering w_c towards m_c does not increase the objective (the other costs and constraints do
        # not change while w_c >= rho F > 0); repeated, w_c <= max(m_c, rho F).
        flow = {e: model.G.edges[e][model.flow_attr] for e in counted}
        scale = {e: model.edge_error_scaling.get(e, 1) for e in counted}
        Wc = []
        for edges in self.candidates:
            items = sorted((flow[e], scale[e]) for e in edges if e in flow)
            total, acc, m = sum(x for _, x in items), 0.0, 0.0
            for value, x in items:
                acc += x
                m = value
                if acc >= total - acc:
                    break
            b = max(m, min_w)
            b = min(W, math.ceil(b - 1e-9) if integer else b)
            Wc.append(b)
        w = solver.add_variables(list(range(n)), name_prefix="sel_w", lb=0, ub={c: Wc[c] for c in range(n)}, var_type=vtype)
        u = solver.add_variables(list(range(n)), name_prefix="sel_u", lb=0, ub=1, var_type="binary")
        for c in range(n):
            solver.add_constraint(w[c] <= Wc[c] * u[c], name=f"sel_ub_c={c}")
            if min_w > 0:
                solver.add_constraint(w[c] >= min_w * u[c], name=f"sel_lb_c={c}")
        if n > 0:
            solver.add_constraint(solver.quicksum(u[c] for c in range(n)) <= model.k, name="sel_k")
        # error terms: a variable for the edges on some candidate, a constant (the flow, as kLeastAbsErrors' error
        # variable: rounded up with integer weights) for the others
        scaled = {e: model.edge_error_scaling.get(e, 1) for e in counted}
        self.constant = 0.0
        self.error_const = {}
        on = [e for e in counted if e in on_edge]
        err = solver.add_variables(on, name_prefix="sel_err", lb=0, ub=float(max(
            [model.G.edges[e][model.flow_attr] for e in counted] + [0])) + n * W, var_type=err_type) if on else {}
        for e in counted:
            f = model.G.edges[e][model.flow_attr]
            if e in on_edge:
                expl = solver.quicksum(w[c] for c in on_edge[e])
                solver.add_constraint(f - expl <= err[e], name=f"sel_e1_{e}")
                solver.add_constraint(expl - f <= err[e], name=f"sel_e2_{e}")
            else:
                value = math.ceil(f - 1e-9) if integer else f
                self.error_const[e] = value
                self.constant += scaled[e] * value
        additional = [e for e in model.additional_edges if e in on_edge]
        y = solver.add_variables(additional, name_prefix="sel_add", lb=0, ub=1, var_type="binary") if additional else {}
        for e in additional:
            for c in on_edge[e]:
                solver.add_constraint(y[e] >= u[c], name=f"sel_add_{e}_c={c}")
        objective = solver.quicksum(err[e] * scaled[e] if scaled[e] != 1 else err[e] for e in on) \
            + (model.additional_edges_lambda * solver.quicksum(y[e] for e in additional) if additional else 0) \
            + (model.novel_path_penalty * solver.quicksum(u[c] for c in range(n)) if model.novel_path_penalty > 0 and n else 0)
        # MIP start: the solution for the previous k in a loop over k (NumPathsOptimization shares a preprocessing cache
        # across k; the solution with k - 1 used candidates is feasible for k)
        state = None
        cache = preprocessingcache.cache_for_st_graph(model.optimization_options, model.G)
        if cache is not None:
            state = cache.get("path_selection_state", dict, anchor=model.G)   # (mutable: the start, updated below)
        previous = state.get("start") if state else None
        if n and previous is not None and len([c for c in previous if previous[c] > 0]) <= model.k:
            values = {}
            for c, edges in enumerate(self.candidates):
                value = previous.get(tuple(edges), 0)
                if value > Wc[c]:
                    values = {}
                    break
                values[w[c]] = value
                values[u[c]] = 1 if value > 0 else 0
            solver.set_start_values(values)
        if n == 0:   # no candidate: no free path is used (an empty model, which the solvers report differently)
            self.status = "kOptimal"
        else:
            solver.set_objective(objective, sense="minimize")
            solver.optimize()
            self.status = solver.get_model_status()
        stats = dict(model.solve_statistics)
        stats["annotated_selection"] = n
        stats["model_status"] = self.status
        stats["solve_time"] = time.perf_counter() - start
        model.solve_statistics = stats
        if self.status != "kOptimal" and self.status != 2:
            model._is_solved = False
            return False
        wv = solver.get_values(w) if n else {}
        uv = solver.get_values(u, binary_values=True) if n else {}
        weights = [round(wv[c]) if integer else float(wv[c]) for c in range(n)]
        used = [c for c in range(n) if uv[c] > 0.5 and weights[c] > 0]
        ev = solver.get_values(err) if on else {}
        errors = dict(self.error_const)
        for e in on:
            errors[e] = round(ev[e]) if integer else float(ev[e])
        paths = [[self.candidates[c][0][0]] + [e[1] for e in self.candidates[c]] for c in used]
        path_weights = [weights[c] for c in used]
        idle = paths[0] if paths else self.idle_route
        if idle is None:  # no additional edges: any s-t path (here: a candidate, else a path of the s-t graph)
            idle = self._any_route()
        while len(paths) < model.k:
            paths.append(list(idle))
            path_weights.append(0 if integer else 0.0)
        solution = {}
        if model.flow_attr_origin == "node":
            solution["_paths_internal"] = paths
            solution["paths"] = model.G_internal.get_condensed_paths(paths)
        else:
            solution["paths"] = paths
        solution["weights"] = path_weights
        solution["edge_errors"] = errors
        solution["annotated"] = {"paths": [list(p) for p in model.annotated_paths_input], "weights": []}
        model._solution = solution
        model._is_solved = True
        if state is not None:
            state["start"] = {tuple(self.candidates[c]): weights[c] for c in used}
        self.used_additional = {e for c in used for e in self.candidates[c] if e in set(model.additional_edges)}
        self.objective = sum(scaled[e] * errors[e] for e in counted) \
            + model.additional_edges_lambda * len(self.used_additional) + model.novel_path_penalty * len(used)
        return True

    def _any_route(self):
        if self.candidates:
            c = self.candidates[0]
            return [c[0][0]] + [e[1] for e in c]
        G, s, t = self.model.G, self.model.G.source, self.model.G.sink
        path, v = [], next(iter(G.successors(s)))
        while v != t:
            path.append(v)
            v = next(iter(G.successors(v)))
        return path

    def get_objective_value(self):
        self.model.check_is_solved()
        return self.objective

    def is_valid_solution(self, tolerance: float = 0.001) -> bool:
        """On the graph of the model: every counted edge is explained up to its error by the free paths, the used free
        paths satisfy the minimum weight and the rules, at most k paths."""
        model = self.model
        if not model.is_solved():
            return False
        sol = model._solution
        paths = sol.get("_paths_internal", sol["paths"])
        if len(paths) > model.k:
            return False
        s, t = model.G.source, model.G.sink
        paths_edges = [[(s, p[0])] + [(p[i], p[i + 1]) for i in range(len(p) - 1)] + [(p[-1], t)] for p in paths]
        explained, count = {}, {}
        for edges, wgt in zip(paths_edges, sol["weights"]):
            for e in edges:
                explained[e] = explained.get(e, 0) + wgt
                count[e] = count.get(e, 0) + 1
        for e in self.counted:
            slack = tolerance * (1 + count.get(e, 0))
            if abs(model.G.edges[e][model.flow_attr] - explained.get(e, 0)) > sol["edge_errors"][e] + slack:
                return False
        min_w = model.novel_path_min_relative_weight * model.annotated_total_flow
        if any(tolerance < wgt < min_w - tolerance for wgt in sol["weights"]):
            return False
        return annotatedpaths.check_rules(model, paths_edges, sol["weights"], tolerance)


class _SelectionSolverStatus:
    """Stands in for `model.solver`: the status and objective of the selection model."""

    def __init__(self, selection: SelectionModel):
        self._selection = selection
        self.external_solver = selection.model.solver_options.get("external_solver", "highs")

    def get_model_status(self, raw=False):
        return self._selection.status if self._selection.status is not None else "kNotset"

    def get_objective_value(self):
        return self._selection.objective

    def has_feasible_solution(self) -> bool:
        return self._selection.objective is not None

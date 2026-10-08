"""
k-Inexact Flow Decomposition, with one or several scenarios of flow intervals (research prototype, branch
`research/robust-fd`).

Given a DAG whose edges carry *intervals* `[lb(e), ub(e)]` (an *inexact flow*, Williams et al., BIBM 2019; the MIFD of
Dias et al., JCB 2022), and a number `k`, find `k` source-to-sink paths with non-negative weights such that, for every
edge `e`, the sum of the weights of the paths through `e` (the *explained flow* of `e`) is in `[lb(e), ub(e)]`.

With several *scenarios* `s = 1..S` (intervals `[lb_s(e), ub_s(e)]`), the `k` paths are shared by all scenarios, and
every scenario has its own weights `w_s`. This is the fixed-`k` core of the *less adjustable* robust flow decomposition
(LA) of Stinzendorfer, Schiewe and Oliveira (Oper. Res. Forum 7:67, 2026, formulation (24)): the routes are decided
here-and-now, the weights wait-and-see. In bioinformatics terms it is a multi-sample inexact flow decomposition: shared
transcripts, sample-specific abundances.

Objective (`objective`):
- `"weight_sum"` (default): minimize `W = max_s sum_i w_s(i)`; with one scenario, the total weight (MWIFDP of the paper
  at fixed k: with `a_y * k` added, the objective (7a));
- `"none"`: feasibility only (MIFD at fixed k).

The paths may have weight 0 (as in `kFlowDecomp`, and as in formulations (7) and (24) of the paper, where `w_i` is in
Z+ = {0, 1, ...} and nothing forces `w_i > 0` when `y_i = 1`), so the model with `k` paths also represents all
solutions with fewer paths of positive weight: the optimum is non-increasing in `k`.

Hooks of the core that the model declares (see docs/adding-a-model.md):
- `trusted_edges_for_safety`: the edges with `lb_s(e) > 0` in some scenario (every solution covers them with a path
  of positive weight in that scenario): safe sequences/paths fixed to paths, zero-edge fixing, antichain selection;
- external safe paths: the *inexact flow-safe paths* (Khan et al. RECOMB 2022 / SEA 2024, inexact excess), per
  scenario (option `optimize_with_inexact_flow_safe_paths`, default True);
- the products `w_s(i) * x(e, i)` are encoded with `_encode_weight_product()`, with the tight bound
  `ub_s(e) * x(e, i)` if `optimize_with_tight_weight_bounds` (default True);
- `supports_symmetry_breaking_weight_order`: the free paths are interchangeable (ordered by their weight in scenario 0);
- `supports_contraction`: the terms of a model edge are the intersection of the intervals of the original edges.

New options of this model (all exact):
- `optimize_with_inexact_flow_safe_paths` (True): see above;
- `optimize_with_weight_sum_lowerbound` (True): `sum_i w_s(i) >= L_s`, where `L_s` is the minimum value of a flow
  within the intervals of scenario `s` (one min-cost flow; Lemma 11 of the paper): valid since the explained flow of
  any solution is such a flow, of value `sum_i w_s(i)`;
- `optimize_with_product_flow_conservation` (False; the core option of `flowpaths/utils/productflowconservation.py`):
  for every path `i`, scenario `s` and internal node `v`, the products are conserved: `sum_{(u,v)} pi_s(u,v,i) =
  sum_{(v,w)} pi_s(v,w,i)`, and `sum_{(src,v)} pi_s(src,v,i) = w_s(i)` (in every integer solution
  `pi_s(., i) = w_s(i) * x(., i)` is a flow along path `i`). Every scenario is a product family of kind `"weights"`
  (`"weights"` for scenario 0, `"weights:s<s>"` for the others); the core adds auxiliary products on the edges
  without terms.
"""

import time

import networkx as nx

import flowpaths.abstractpathmodeldag as pathmodel
import flowpaths.stdag as stdag
import flowpaths.utils as utils
from flowpaths.utils import mfdbounds
from flowpaths.utils import optimizationoptions

optimizationoptions.register_optimization_options(
    "optimize_with_inexact_flow_safe_paths",
    "optimize_with_weight_sum_lowerbound",
    "optimize_with_product_flow_conservation",
)

INF = float("inf")


def inexact_flow_safe_paths(G: nx.DiGraph, lb: dict, ub: dict, stop_nodes: set = frozenset()) -> list:
    """
    The inexact flow-safe paths of one scenario, as lists of edges of `G`.

    For a path `P = e_1 ... e_m` (nodes `v_0 ... v_m`), every flow `phi` with `lb <= phi <= ub` (the explained flow of a
    decomposition) sends through all of `P` at least `lb(e_1) - sum_{j=1..m-1} sum_{f in out(v_j) - e_{j+1}} ub(f)`
    (forward excess) and at least `lb(e_m) - sum_{j=1..m-1} sum_{f in in(v_j) - e_j} ub(f)` (backward excess). If one of
    them is positive, some path of positive weight of every decomposition contains `P`. The edges missing in `ub` have
    `ub = inf` (so no path extends past a node with such an edge), the edges missing in `lb` have `lb = 0`. Paths do not
    pass through `stop_nodes` (the global source and sink). Returns the maximal such paths found by extending every edge
    with `lb > 0` forwards (forward excess) and backwards (backward excess), keeping all positive extensions.
    """
    out_sum = {v: sum(ub.get(e, INF) for e in G.out_edges(v)) for v in G.nodes()}
    in_sum = {v: sum(ub.get(e, INF) for e in G.in_edges(v)) for v in G.nodes()}
    found = []

    def extend_forward(path, excess):
        v = path[-1][1]
        extended = False
        if v not in stop_nodes:
            for e in G.out_edges(v):
                if e[1] in stop_nodes:
                    continue
                new_excess = excess - (out_sum[v] - ub.get(e, INF))
                if new_excess > 0:
                    extended = True
                    extend_forward(path + [e], new_excess)
        if not extended and len(path) > 1:
            found.append(path)

    def extend_backward(path, excess):
        u = path[0][0]
        extended = False
        if u not in stop_nodes:
            for e in G.in_edges(u):
                if e[0] in stop_nodes:
                    continue
                new_excess = excess - (in_sum[u] - ub.get(e, INF))
                if new_excess > 0:
                    extended = True
                    extend_backward([e] + path, new_excess)
        if not extended and len(path) > 1:
            found.append(path)

    for e in G.edges():
        if e[0] in stop_nodes or e[1] in stop_nodes:
            continue
        if lb.get(e, 0) > 0:
            extend_forward([e], lb[e])
            extend_backward([e], lb[e])

    # Remove duplicates and the paths contained (contiguously) in another one
    unique = sorted({tuple(p) for p in found}, key=len, reverse=True)
    maximal = []
    for p in unique:
        if not any(len(q) > len(p) and any(q[j:j + len(p)] == p for j in range(len(q) - len(p) + 1)) for q in maximal):
            maximal.append(p)
    return [list(p) for p in maximal]


class kInexactFlowDecomp(pathmodel.AbstractPathModelDAG):
    """
    k-Inexact Flow Decomposition (research prototype): k source-to-sink paths with non-negative weights whose sum on
    every edge lies in the interval `[lb(e), ub(e)]` of the edge, in one or several scenarios (samples) that share the
    paths and have their own weights. See the module documentation above.
    """
    supports_symmetry_breaking_weight_order = True
    supports_contraction = True
    optimize_with_inexact_flow_safe_paths = True
    optimize_with_weight_sum_lowerbound = True
    optimize_with_product_flow_conservation = False

    def __init__(
        self,
        G: nx.DiGraph,
        k: int,
        lowerbound_attr: str = "lb",
        upperbound_attr: str = "ub",
        scenarios: list = None,
        weight_type: type = int,
        objective: str = "weight_sum",
        edges_to_ignore: list = [],
        subpath_constraints: list = [],
        optimization_options: dict = None,
        solver_options: dict = {},
    ):
        """
        - `G`: a DAG (nodes are strings); every edge not in `edges_to_ignore` has the attributes of every scenario.
        - `k`: the number of paths.
        - `scenarios`: a list of pairs `(lowerbound_attr, upperbound_attr)`; default `[(lowerbound_attr, upperbound_attr)]`.
        - `weight_type`: `int` (default, as in the paper) or `float`.
        - `objective`: `"weight_sum"` (minimize the largest total weight of a scenario) or `"none"` (feasibility).
        - `lowerbound_attr`, `upperbound_attr`: the edge attributes of the interval ends, with one scenario (default
          `"lb"`, `"ub"`).
        - `edges_to_ignore`: edges without intervals (explained flow unconstrained).
        - `subpath_constraints`: lists of edges, each of which must be a subpath of some solution path (see
          [Subpath constraints](subpath-constraints.md)).
        - `optimization_options`: see [Solver options and optimizations](solver-options-optimizations.md), and the
          options of this model in the module documentation above.
        - `solver_options`: see [Solver options and optimizations](solver-options-optimizations.md).
        """
        self.G_input = G
        self.stG = stdag.stDAG(G)
        self.scenarios = list(scenarios) if scenarios is not None else [(lowerbound_attr, upperbound_attr)]
        self.S = len(self.scenarios)
        if self.S == 0:
            raise ValueError("At least one scenario is needed")
        if weight_type not in [int, float]:
            raise ValueError(f"weight_type must be int or float, not {weight_type}")
        self.weight_type = weight_type
        if objective not in ["weight_sum", "none"]:
            raise ValueError(f"objective must be 'weight_sum' or 'none', not {objective}")
        self.objective = objective
        if k <= 0 or not isinstance(k, int):
            raise ValueError(f"k must be a positive integer, not {k}")
        self.edges_to_ignore = set(self.stG.source_sink_edges)
        self.edges_to_ignore |= set(edges_to_ignore)
        self._solution = None

        # The bounds of every scenario on the edges of stG that are not ignored
        self.lb = []
        self.ub = []
        for (lb_attr, ub_attr) in self.scenarios:
            lb, ub = {}, {}
            for e in self.stG.edges():
                if e in self.edges_to_ignore:
                    continue
                data = self.stG.edges[e]
                if lb_attr not in data or ub_attr not in data:
                    raise ValueError(f"Edge {e} misses the attribute {lb_attr} or {ub_attr}")
                lo, hi = data[lb_attr], data[ub_attr]
                if lo < 0 or hi < 0:
                    raise ValueError(f"Edge {e} has a negative bound")
                if weight_type == int:
                    # integer weights: the explained flow is an integer, so the bounds can be rounded inwards
                    lo, hi = int(-(-lo // 1)), int(hi // 1)
                lb[e], ub[e] = lo, hi
            self.lb.append(lb)
            self.ub.append(ub)
        self.w_max = [max([self.ub[s][e] for e in self.ub[s]] + [0]) for s in range(self.S)]
        if weight_type == int:
            self.w_max = [int(x) for x in self.w_max]

        optimization_options = dict(optimization_options or {})
        options = optimization_options
        options["trusted_edges_for_safety"] = {e for s in range(self.S) for e in self.lb[s] if self.lb[s][e] > 0}
        self.optimize_with_inexact_flow_safe_paths = optimization_options.get(
            "optimize_with_inexact_flow_safe_paths", kInexactFlowDecomp.optimize_with_inexact_flow_safe_paths)
        self.optimize_with_weight_sum_lowerbound = optimization_options.get(
            "optimize_with_weight_sum_lowerbound", kInexactFlowDecomp.optimize_with_weight_sum_lowerbound)
        self.optimize_with_product_flow_conservation = optimization_options.get(
            "optimize_with_product_flow_conservation", kInexactFlowDecomp.optimize_with_product_flow_conservation)
        # Given weights are not supported; flow-safe paths of the core need exact edges (none here)
        options["optimize_with_flow_safe_paths"] = False

        self.inexact_safe_paths_time = 0.0
        if self.optimize_with_inexact_flow_safe_paths and options.get("optimize_with_safe_sequences", True) is not False:
            start = time.perf_counter()
            stop = {self.stG.source, self.stG.sink}
            safe = []
            for s in range(self.S):
                # (an ignored edge has ub = inf: missing from self.ub[s])
                safe += inexact_flow_safe_paths(self.stG, self.lb[s], self.ub[s], stop_nodes=stop)
            if len(safe) > 0:
                options["external_safe_paths"] = list(options.get("external_safe_paths") or []) + safe
            self.inexact_safe_paths_time = time.perf_counter() - start
            self.num_inexact_safe_paths = len(safe)

        super().__init__(
            G=self.stG,
            k=k,
            subpath_constraints=subpath_constraints,
            optimization_options=options,
            solver_options=solver_options,
            solve_statistics={},
        )
        self.solve_statistics["inexact_safe_paths_time"] = self.inexact_safe_paths_time
        if self.optimize_with_inexact_flow_safe_paths and getattr(self, "num_inexact_safe_paths", 0) > 0:
            self.solve_statistics["optimizations_applied"].add("optimize_with_inexact_flow_safe_paths")
            self.solve_statistics["num_inexact_safe_paths"] = self.num_inexact_safe_paths

        self.create_solver_and_paths()
        self._encode_inexact_flow_decomposition()

    # ------------------------------------------------------------------ the model
    def _model_edge_bounds(self, edge, s):
        """The interval of the model edge in scenario s: the intersection of those of its terms (None if it has none)."""
        terms = [e for e in self.contraction.get_terms(edge) if e in self.lb[s]]
        if len(terms) == 0:
            return None
        return max(self.lb[s][e] for e in terms), min(self.ub[s][e] for e in terms)

    def _encode_inexact_flow_decomposition(self):
        vtype = "integer" if self.weight_type == int else "continuous"
        S, k = self.S, self.k
        self.path_weights_vars = {}
        self.pi_vars = {}
        model_edges = list(self.G_model.edges())
        for s in range(S):
            self.path_weights_vars[s] = self.solver.add_variables(
                self.path_indexes, name_prefix=f"w_s{s}_", lb=0, ub=self.w_max[s], var_type=vtype)
            bounds = {edge: self._model_edge_bounds(edge, s) for edge in model_edges}
            # the edges carrying products: those with terms (with the product flow conservation, the core adds
            # auxiliary products on the other edges, see flowpaths/utils/productflowconservation.py)
            edges_with_products = [edge for edge in model_edges if bounds[edge] is not None]
            indexes = [(u, v, i) for (u, v) in edges_with_products for i in range(k)]
            product_ub = {}
            for (u, v) in edges_with_products:
                b = bounds[(u, v)]
                tight = b is not None and self.optimize_with_tight_weight_bounds
                product_ub[(u, v)] = min(b[1], self.w_max[s]) if tight else self.w_max[s]
            pi = self.solver.add_variables(indexes, name_prefix=f"pi_s{s}_", lb=0,
                                           ub={(u, v, i): product_ub[(u, v)] for (u, v, i) in indexes}, var_type=vtype)
            self.pi_vars[s] = pi
            for (u, v) in edges_with_products:
                for i in range(k):
                    self._encode_weight_product(
                        u, v, i, product_var=pi[(u, v, i)], weight_var=self.path_weights_vars[s][i],
                        weight_ub=self.w_max[s], name=f"pi_s{s}_u={u}_v={v}_i={i}",
                        product_ub=product_ub[(u, v)] if self.optimize_with_tight_weight_bounds else None,
                        # scenario 0: the path weights known to the core (family "weights"); the other scenarios: one
                        # product family each, of kind "weights" (w_s(i) * x(e, i) is a flow of value w_s(i))
                        is_path_weight=(s == 0), product_family=None if s == 0 else f"weights:s{s}")
                b = bounds[(u, v)]
                if b is None:
                    continue
                explained = self.solver.quicksum(pi[(u, v, i)] for i in range(k))
                self.solver.add_constraint(explained >= b[0], name=f"lb_s{s}_u={u}_v={v}")
                self.solver.add_constraint(explained <= b[1], name=f"ub_s{s}_u={u}_v={v}")
            if self.optimize_with_tight_weight_bounds:
                self.solve_statistics["optimizations_applied"].add("optimize_with_tight_weight_bounds")


        # W >= the total weight of every scenario
        W_ub = sum(self.w_max) * k + 1
        self.W_var = self.solver.add_variables(["W"], name_prefix="W", lb=0, ub=W_ub, var_type="continuous")["W"]
        self.weight_sum_lowerbounds = self.get_weight_sum_lowerbounds() if self.optimize_with_weight_sum_lowerbound else None
        for s in range(S):
            total = self.solver.quicksum(self.path_weights_vars[s][i] for i in range(k))
            self.solver.add_constraint(self.W_var >= total, name=f"W_s{s}")
            if self.weight_sum_lowerbounds is not None and self.weight_sum_lowerbounds[s] is not None and self.weight_sum_lowerbounds[s] > 0:
                self.solver.add_constraint(total >= self.weight_sum_lowerbounds[s], name=f"Wlb_s{s}")
        if self.weight_sum_lowerbounds is not None:
            self.solve_statistics["optimizations_applied"].add("optimize_with_weight_sum_lowerbound")

        self._apply_symmetry_breaking_weight_order(self.path_weights_vars[0])

        if self.objective == "weight_sum":
            self.solver.set_objective(self.solver.quicksum([self.W_var]), sense="minimize")
        else:
            self.solver.set_objective(self.solver.quicksum([0 * self.W_var]), sense="minimize")

    def get_weight_sum_lowerbounds(self) -> list:
        """For every scenario, the minimum value of a flow within its intervals (None if there is no such flow; only for
        integer bounds, otherwise 0)."""
        cached = getattr(self, "_weight_sum_lbs", None)
        if cached is not None:
            return cached
        result = []
        for s in range(self.S):
            if self.weight_type != int:
                result.append(0)
                continue
            result.append(mfdbounds.min_flow_value(self.stG, lower=self.lb[s], upper=self.ub[s]))
        self._weight_sum_lbs = result
        return result

    # ------------------------------------------------------------------ the four methods of every model
    def get_solution(self):
        """The solution: a dict with the `"paths"` (lists of nodes), their `"weights"` (one list per scenario if there are
        several), and `"scenario_weights"` (always one list per scenario).
        """
        if self._solution is None:
            self.check_is_solved()
            paths = self.get_solution_paths()
            weights = []
            for s in range(self.S):
                values = self.solver.get_values(self.path_weights_vars[s])
                ws = [values[i] for i in range(self.k)]
                if self.weight_type == int:
                    ws = [int(round(x)) for x in ws]
                weights.append(ws)
            self._solution = {"paths": paths, "weights": weights[0] if self.S == 1 else weights, "scenario_weights": weights}
        return self._solution

    def get_objective_value(self):
        """The largest total weight of the paths in a scenario (`objective="weight_sum"`), or 0 (`objective="none"`)."""
        sol = self.get_solution()
        if self.objective == "none":
            return 0
        return max(sum(ws) for ws in sol["scenario_weights"])

    def is_valid_solution(self, tolerance: float = 1e-3) -> bool:
        """Whether the solution satisfies the constraints of the model (e.g. it explains the flow of every edge that is
        not ignored), up to a numerical tolerance.
        """
        sol = self.get_solution()
        for s in range(self.S):
            explained = {e: 0 for e in self.lb[s]}
            for path, w in zip(sol["paths"], sol["scenario_weights"][s]):
                for e in zip(path[:-1], path[1:]):
                    if e in explained:
                        explained[e] += w
            for e in explained:
                if explained[e] < self.lb[s][e] - tolerance * self.k or explained[e] > self.ub[s][e] + tolerance * self.k:
                    return False
        return True

    def get_lowerbound_k(self):
        """The largest, over the scenarios, minimum number of paths of positive weight: a minimum flow with at least 1
        on every edge with lb > 0 and (integer weights) at most ub(e) on every edge (a path of positive integer weight
        through e contributes at least 1 to its explained flow; the inexact analogue of the flow-width)."""
        best = 1
        for s in range(self.S):
            lower = {e: 1 for e in self.lb[s] if self.lb[s][e] > 0}
            upper = {e: self.ub[s][e] for e in self.ub[s]} if self.weight_type == int else {e: (0 if self.ub[s][e] == 0 else INF) for e in self.ub[s]}
            value = mfdbounds.min_flow_value(self.stG, lower=lower, upper=upper)
            if value is None:
                return None  # infeasible scenario
            best = max(best, value)
        return best

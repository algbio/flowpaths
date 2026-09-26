"""
Experimental: given-weights safety (the class-flow relaxation R_agg) for k-LeastAbsErrors and k-MinPathError on
graphs **with cycles**, i.e. for the walk models `kLeastAbsErrorsCycles` / `kMinPathErrorCycles` with integer weights.

This is a **research prototype** (branch `research/rag-cycles`); see `notes/07_given_weights_safety_prototype.md`
§7 for the proofs. It does not modify the library: the hand-over to the walk model is done by the subclass
`kLeastAbsErrorsCyclesWithSafeSequences`.

**Relaxation.** Integers y_{e,j} >= 0 (j = 0..L-1) on the edges of the stDiGraph, conserving in every class, with
value <= k per class, phi_e = sum_j 2^j y_{e,j}, and
- LAE: sum_e c_e |f_e - phi_e| <= U over the counted edges;
- MPE: a non-negative conserving flow sigma of value <= U with |f_e - phi_e| <= sigma_e on the counted edges;
- subset constraints: some class carries >= 1 unit on every edge of the constraint;
- optionally (`connectivity=True`), every class is connected: its support is reachable from s (then y_j is exactly
  a sum of val(y_j) unit s-t walks).

**Tests (both sound, neither exact on cyclic graphs).** For a candidate sequence P = (e_1..e_l),
- *walk view* (P a walk of G, containment = contiguous subwalk): excess_j(P) = y_j(e_1) - sum_{i>=2} (out_j(tail e_i)
  - y_j(e_i)). For any multiset of walks summing to y_j, #occurrences of P >= excess_j(P) (counting lemma, §7.2);
- *condensation view* (P a path of inter-SCC edges of the SCC condensation, containment = these edges in this order,
  with only intra-SCC edges in between): the same formula with out_j(tail e_i) replaced by the class flow leaving the
  SCC of tail(e_i) on inter-SCC edges. Every walk crosses every inter-SCC edge at most once, so projected walks are
  paths of the condensation DAG and the counting lemma applies.

If no y in R has excess_j(P) <= 0 for all j (an infeasible ILP), then P lies in a positive-weight walk of **every**
optimal solution of the walk model, provided U >= OPT.
"""

import math
import time
from collections import Counter, defaultdict

import networkx as nx
import numpy as np

import flowpaths.utils as utils
import flowpaths.utils.solverwrapper as sw
from flowpaths.kleastabserrorscycles import kLeastAbsErrorsCycles
from flowpaths.utils import objectivebound
from flowpaths.research.givenweightssafety import (
    _TopDown,
    _clear_objective,
    _delete_tail,
    _has_solution,
    _num_rows_cols,
    _set_solution_limit,
    _set_time_limit,
    _INFEASIBLE_STATUSES,
    is_subpath,
)


# --------------------------------------------------------------------------------------------------
# Small public helpers (also used by the tests)
# --------------------------------------------------------------------------------------------------

def walk_excess(P, flow: dict, out_flow: dict = None) -> float:
    """
    excess(P) = f(e_1) - sum_{i>=2} (out(tail(e_i)) - f(e_i)) for a walk P = (e_1..e_l) (edges may repeat), with
    respect to the edge values `flow`. For every multiset of walks (or closed walks) whose edge counts sum to `flow`,
    the total number of contiguous occurrences of P is at least excess(P) (notes/07 §7.2).
    """
    if out_flow is None:
        out_flow = defaultdict(int)
        for (u, _v), val in flow.items():
            out_flow[u] += val
    ex = flow.get(P[0], 0)
    for i in range(1, len(P)):
        ex -= out_flow.get(P[i][0], 0) - flow.get(P[i], 0)
    return ex


def count_occurrences(P, walk, closed: bool = False) -> int:
    """Number of contiguous occurrences of the edge sequence P in the edge sequence `walk` (cyclically if `closed`)."""
    P = tuple(P)
    n, m = len(P), len(walk)
    if n == 0:
        return 0
    seq = tuple(walk)
    if closed and m > 0:
        reps = n // m + 2
        seq = tuple(walk) * reps
        return sum(1 for i in range(m) if seq[i:i + n] == P)
    return sum(1 for i in range(m - n + 1) if seq[i:i + n] == P)


def is_subsequence(Q, W) -> bool:
    """True iff the edge list Q is a (not necessarily contiguous) subsequence of the edge list W."""
    it = iter(W)
    return all(any(x == e for x in it) for e in Q)


def contains_condensation_sequence(Q, W, inter_scc_edges) -> bool:
    """True iff the inter-SCC edges Q appear consecutively in the projection of the walk W onto its inter-SCC edges."""
    proj = [e for e in W if e in inter_scc_edges]
    return is_subpath(list(Q), proj)


def nodes_to_edges(nodes) -> list:
    return [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)]


# --------------------------------------------------------------------------------------------------
# Probe: the walk model without its ILP, for U, T(U), the heuristic solution and the edge bounds
# --------------------------------------------------------------------------------------------------

class _ProbeKLAECycles(kLeastAbsErrorsCycles):
    """kLeastAbsErrorsCycles whose constructor stops before building the ILP. It computes the stDiGraph, the walk
    multiplicity bounds, the objective upper bound U (the library heuristics) and records the best heuristic solution
    (walks and final weights)."""

    def __init__(self, *args, **kwargs):
        self._probe_best = None  # (value, walks (lists of nodes), weights)
        super().__init__(*args, **kwargs)

    def create_solver_and_walks(self):
        pass

    def _encode_leastabserrors_decomposition(self):
        pass

    def _encode_objective(self):
        pass

    def _objective_bound_evaluate(self, walks: list, weights: list):
        value = super()._objective_bound_evaluate(walks, weights)
        if value is None:
            return value
        # The weights as processed by the parent method (rounding, clipping, coverage repair)
        weight_ub = self._objective_bound_weight_ub()
        w = [int(min(math.floor(weight_ub + 1e-9), max(0, round(x)))) for x in weights]
        counts = [objectivebound.walk_edge_counts(self.G, walk) for walk in walks]
        min_weight = self._objective_bound_min_weight()
        for covering in self._objective_bound_covering_walks(counts):
            if any(w[i] >= min_weight for i in covering):
                continue
            if len(covering) == 0:
                break
            heaviest = max(covering, key=lambda i: w[i])
            w[heaviest] = int(math.ceil(min_weight))
        if self._probe_best is None or value < self._probe_best[0]:
            self._probe_best = (value, [list(x) for x in walks], w)
        return value


class kLeastAbsErrorsCyclesWithSafeSequences(kLeastAbsErrorsCycles):
    """
    kLeastAbsErrorsCycles that also uses the safe sequences `external_safe_sequences` (lists of edges of the input
    graph, each contained, in this order, in some positive-weight walk of every optimal solution) in its safety
    optimizations: they are added to the safe lists before the antichain of walks to fix is chosen.
    """

    def __init__(self, *args, external_safe_sequences=None, **kwargs):
        self._external_safe_sequences = [list(s) for s in (external_safe_sequences or []) if len(s) > 0]
        self._external_added = False
        super().__init__(*args, **kwargs)

    def _get_walks_to_fix_from_safe_lists(self):
        if not self._external_added:
            self._external_added = True
            mapped = [self.contraction.map_edge_sequence(s) for s in self._external_safe_sequences]
            mapped = [s for s in mapped if len(s) > 0]
            self.safe_lists = list(self.safe_lists or []) + mapped
            self.solve_statistics["external_safe_sequences"] = len(mapped)
        return super()._get_walks_to_fix_from_safe_lists()


# --------------------------------------------------------------------------------------------------
# The relaxation
# --------------------------------------------------------------------------------------------------

class _Solution:
    __slots__ = ("Y", "cache", "source")

    def __init__(self, Y, source=""):
        self.Y = Y
        self.cache = {}
        self.source = source


class _View:
    """An excess view: `group[i]` is the group of the tail of edge i (a node, or an SCC), and `out_inc` (|E| x |groups|)
    selects the edges whose flow counts as leaving a group."""

    def __init__(self, name, group, out_inc, edges_allowed):
        self.name = name
        self.group = group
        self.out_inc = out_inc
        self.edges_allowed = edges_allowed  # the edges that may appear in a candidate


class _Relaxation:
    def __init__(self, g):
        self.g = g
        self.solver = sw.SolverWrapper(**g.solver_options)
        self.block_counter = 0
        t0 = time.perf_counter()
        self._build()
        self.build_time = time.perf_counter() - t0

    def _build(self):
        g, S, L, D = self.g, self.solver, self.g.L, self.g.D
        self.y_index = [(u, v, j) for (u, v) in g.edges for j in range(L)]
        self.y = S.add_variables(self.y_index, name_prefix="cy", lb=0,
                                 ub={(u, v, j): g.y_ub[(u, v)][j] for (u, v, j) in self.y_index}, var_type="integer")
        for v in D.nodes():
            if v in (D.source, D.sink):
                continue
            for j in range(L):
                S.add_constraint(
                    S.quicksum(self.y[(u, v, j)] for u in D.predecessors(v))
                    - S.quicksum(self.y[(v, w, j)] for w in D.successors(v)) == 0, name=f"cycons_{v}_{j}")
        for j in range(L):
            S.add_constraint(S.quicksum(self.y[(D.source, v, j)] for v in D.successors(D.source)) <= g.k, name=f"cyval_{j}")

        def phi(e):
            return S.quicksum((2 ** j) * self.y[(e[0], e[1], j)] for j in range(L))

        if g.model == "lae":
            err_ub = {e: g.U_rhs / g.c[e] for e in g.counted_edges}
            self.err = S.add_variables(g.counted_edges, name_prefix="cyerr", lb=0, ub=err_ub, var_type="continuous")
            for e in g.counted_edges:
                S.add_constraint(self.err[e] + phi(e) >= g.f[e], name=f"cyea_{e}")
                S.add_constraint(self.err[e] - phi(e) >= -g.f[e], name=f"cyeb_{e}")
            if g.counted_edges:
                S.add_constraint(S.quicksum(g.c[e] * self.err[e] for e in g.counted_edges) <= g.U_rhs, name="cybudget")
        else:  # mpe: a slack flow sigma of value <= U
            # sigma_e = sum_i W_i(e) rho_i <= (max multiplicity of e) * U
            self.sig = S.add_variables(g.edges, name_prefix="cysig", lb=0,
                                       ub={e: g.U_rhs * g.mult_ub(e) for e in g.edges}, var_type="continuous")
            for v in D.nodes():
                if v in (D.source, D.sink):
                    continue
                S.add_constraint(S.quicksum(self.sig[(u, v)] for u in D.predecessors(v))
                                 - S.quicksum(self.sig[(v, w)] for w in D.successors(v)) == 0, name=f"cysc_{v}")
            S.add_constraint(S.quicksum(self.sig[(D.source, v)] for v in D.successors(D.source)) <= g.U_rhs, name="cysval")
            for e in g.counted_edges:
                S.add_constraint(self.sig[e] + g.c[e] * phi(e) >= g.c[e] * g.f[e], name=f"cysa_{e}")
                S.add_constraint(self.sig[e] - g.c[e] * phi(e) >= -g.c[e] * g.f[e], name=f"cysb_{e}")

        if g.subset_constraints:
            zi = [(c, j) for c in range(len(g.subset_constraints)) for j in range(L)]
            self.z = S.add_variables(zi, name_prefix="cyz", lb=0, ub=1, var_type="binary")
            for c, R in enumerate(g.subset_constraints):
                for j in range(L):
                    for (u, v) in R:
                        S.add_constraint(self.y[(u, v, j)] - self.z[(c, j)] >= 0, name=f"cysub_{c}_{j}_{u}_{v}")
                S.add_constraint(S.quicksum(self.z[(c, j)] for j in range(L)) >= 1, name=f"cysub_{c}")

        if g.connectivity:
            # Every node with in-flow in class j has a selected in-edge carrying flow; selected edges form a tree
            # rooted at s (distance labels), so the support of y_j is reachable from s.
            n = D.number_of_nodes()
            self.sel = S.add_variables(self.y_index, name_prefix="cysel", lb=0, ub=1, var_type="binary")
            di = [(v, j) for v in D.nodes() for j in range(L)]
            self.dist = S.add_variables(di, name_prefix="cyd", lb=0, ub=n + 1, var_type="continuous")
            for j in range(L):
                S.add_constraint(self.dist[(D.source, j)] == 0, name=f"cyds_{j}")
                for (u, v) in g.edges:
                    S.add_constraint(self.sel[(u, v, j)] - self.y[(u, v, j)] <= 0, name=f"cysely_{u}_{v}_{j}")
                    S.add_constraint(self.dist[(v, j)] - self.dist[(u, j)] - (n + 1) * self.sel[(u, v, j)] >= -n,
                                     name=f"cydist_{u}_{v}_{j}")
                for v in D.nodes():
                    if v == D.source:
                        continue
                    preds = list(D.predecessors(v))
                    if not preds:
                        continue
                    M = sum(g.y_ub[(u, v)][j] for u in preds)
                    S.add_constraint(S.quicksum(self.y[(u, v, j)] for u in preds)
                                     - M * S.quicksum(self.sel[(u, v, j)] for u in preds) <= 0, name=f"cyconn_{v}_{j}")
                    S.add_constraint(S.quicksum(self.sel[(u, v, j)] for u in preds) <= 1, name=f"cyone_{v}_{j}")

    def read_solution(self, source):
        g = self.g
        vals = self.solver.get_values(self.y)
        Y = np.zeros((g.L, len(g.edges)), dtype=np.int64)
        for (u, v, j), val in vals.items():
            Y[j, g.edge_pos[(u, v)]] = int(round(val))
        if not g.verify_class_flow(Y):
            utils.logger.warning(f"{__name__}: a rounded R solution failed exact verification (only used for pruning)")
            return None
        return _Solution(Y, source)

    def solve_any(self, time_limit):
        S = self.solver
        _clear_objective(S)
        _set_time_limit(S, time_limit)
        _set_solution_limit(S, 1)
        t0 = time.perf_counter()
        S.optimize()
        el = time.perf_counter() - t0
        st = S.get_model_status()
        sol = self.read_solution("any") if _has_solution(S) else None
        _set_solution_limit(S, None)
        return st, sol, el


class _ViewOracle:
    """The oracle of `_TopDown` for one view (shares the relaxation, and the pool of its solutions)."""

    def __init__(self, relax: _Relaxation, view: _View):
        self.relax = relax
        self.view = view
        self.core = []

    def register_core(self, core):
        g = self.relax.g
        self.core = core
        self.core_eidx = [np.array([g.edge_pos[e] for e in P], dtype=np.int64) for P in core]
        self.core_gidx = [np.array([self.view.group[g.edge_pos[e]] for e in P], dtype=np.int64) for P in core]

    def _out(self, sol):
        key = (self.view.name, "OUT")
        if key not in sol.cache:
            sol.cache[key] = sol.Y @ self.view.out_inc
        return sol.cache[key]

    def avoided_batch(self, sol, reps):
        out = np.zeros(len(reps), dtype=bool)
        OUT = self._out(sol)
        by_core = defaultdict(list)
        for pos, (ci, l, r) in enumerate(reps):
            by_core[ci].append((pos, l, r))
        for ci, items in by_core.items():
            key = (self.view.name, ci)
            arrs = sol.cache.get(key)
            if arrs is None:
                Yv = sol.Y[:, self.core_eidx[ci]]
                A = OUT[:, self.core_gidx[ci]] - Yv
                A[:, 0] = 0
                arrs = (Yv, np.cumsum(A, axis=1))
                sol.cache[key] = arrs
            Yv, PA = arrs
            pos = np.array([it[0] for it in items], dtype=np.int64)
            ls = np.array([it[1] for it in items], dtype=np.int64)
            rs = np.array([it[2] for it in items], dtype=np.int64)
            ex = Yv[:, ls] - (PA[:, rs - 1] - PA[:, ls])
            out[pos] = np.all(ex <= 0, axis=0)
        return out

    def excess_coefficients(self, P):
        """Linear coefficients (edge -> coefficient) of excess(P) in this view."""
        g = self.relax.g
        coef = defaultdict(int)
        coef[P[0]] += 1
        for i in range(1, len(P)):
            grp = self.view.group[g.edge_pos[P[i]]]
            for e in g.group_out_edges[self.view.name][grp]:
                coef[e] -= 1
            coef[P[i]] += 1
        return [(e, c) for e, c in coef.items() if c != 0]

    def group_test(self, candidates, time_limit, solution_limit):
        relax, g = self.relax, self.relax.g
        S, L = relax.solver, g.L
        r0, c0 = _num_rows_cols(S)
        relax.block_counter += 1
        b = relax.block_counter
        n = len(candidates)
        gamma = S.add_variables(list(range(n)), name_prefix=f"cyg{b}x", lb=0, ub=1, var_type="binary")
        for p, P in enumerate(candidates):
            coef = self.excess_coefficients(P)
            for j in range(L):
                M = g.y_ub[P[0]][j]
                if M <= 0:
                    continue
                S.add_constraint(S.quicksum(cf * relax.y[(u, v, j)] for (u, v), cf in coef) + M * gamma[p] <= M,
                                 name=f"cygt{b}_{p}_{j}")
        S.add_constraint(S.quicksum(gamma[p] for p in range(n)) >= 1, name=f"cygsum{b}")
        S.set_objective(S.quicksum(gamma[p] for p in range(n)), sense="maximize")
        _set_time_limit(S, time_limit)
        _set_solution_limit(S, solution_limit)
        t0 = time.perf_counter()
        S.optimize()
        el = time.perf_counter() - t0
        raw = S.get_model_status()
        sol = None
        if raw in _INFEASIBLE_STATUSES:
            st = "infeasible"
        elif _has_solution(S):
            st = "feasible"
            sol = relax.read_solution(f"gt{b}")
            if sol is None:
                st = "unknown"
        else:
            st = "unknown"
        _delete_tail(S, r0, c0)
        _set_solution_limit(S, None)
        _clear_objective(S)
        return st, sol, el


# --------------------------------------------------------------------------------------------------
# Main class
# --------------------------------------------------------------------------------------------------

class GivenWeightsSafetyCycles:
    """
    Safe sequences for kLeastAbsErrorsCycles (`model="lae"`) or kMinPathErrorCycles (`model="mpe"`) with integer
    weights, via the class-flow relaxation R_agg on walks (see the module docstring and notes/07 §7).

    Parameters
    ----------
    - `G`, `flow_attr`, `k`, `subset_constraints`: as for the walk model (edge flows only; `k=None` = the width).
    - `U`: an upper bound on the optimum (the objective of a feasible solution). For LAE, `None` = the library
      heuristics (`optimize_with_objective_bound_trusted_edges`); for MPE it is required.
    - `heuristic_solution`: optional `(walks as lists of nodes, weights)` of a feasible solution with objective <= U;
      its positive-weight walks are the trimming core. For LAE, `None` = the best heuristic solution.
    - `views`: a subset of `("walk", "condensation")`.
    - `connectivity`: add the class connectivity constraints to R (tighter, larger).
    - `solver_options`: for R (HiGHS by default; `{"external_solver": "gurobi"}`).
    - `x_optimization_options`: the optimization options of X (used by the probe that computes U).
    - `time_budget`: seconds for `compute()`; when it runs out, unproven candidates are dropped (sound).
    - `cover_safe_sequences`: add the dominator safe sequences of X's trusted edges to R as relaxed subset
      constraints (valid for the optimal solutions; the heuristic core may then fall outside R).
    - `group_test`: `"first"` (stop at the first feasible solution) or `"max"`.
    - `search`: `"topdown"` (btad640's level-by-level TopDown), `"pool"` (`_PoolGuidedSearch`), or `"auto"`
      (TopDown for the walk view, pool-guided for the condensation view: fastest in a first exploration).
    """

    def __init__(self, G, flow_attr, k=None, model="lae", subset_constraints=None, U=None, heuristic_solution=None,
                 views=("condensation", "walk"), connectivity=False, solver_options=None, x_optimization_options=None,
                 time_budget=60.0, group_test="first", use_pool=True, search="auto",
                 cover_safe_sequences=False):
        if model not in ("lae", "mpe"):
            raise ValueError("model must be 'lae' or 'mpe'")
        if model == "mpe" and U is None:
            raise ValueError("model='mpe' needs an upper bound U")
        self.G_in = G
        self.flow_attr = flow_attr
        self.model = model
        self.subset_constraints_in = [list(c) for c in (subset_constraints or [])]
        self.views = tuple(views)
        self.connectivity = connectivity
        self.solver_options = dict(solver_options or {})
        self.solver_options.setdefault("threads", 1)
        self.time_budget = float(time_budget)
        self.solution_limit = 1 if group_test == "first" else None
        self.use_pool = use_pool
        if search not in ("pool", "topdown", "auto"):
            raise ValueError("search must be 'pool', 'topdown' or 'auto' (topdown for the walk view, pool for the condensation view)")
        self.search = search
        self.stats = defaultdict(float)
        t0 = time.perf_counter()

        xopts = dict(x_optimization_options or {})
        xopts["optimize_with_component_split"] = False
        xopts["optimize_with_unitig_contraction"] = False
        if model == "mpe":
            xopts["optimize_with_objective_bound_trusted_edges"] = False
        probe = _ProbeKLAECycles(G, flow_attr=flow_attr, k=k, weight_type=int, subset_constraints=self.subset_constraints_in,
                                 optimization_options=xopts, solver_options=dict(self.solver_options))
        self.probe = probe
        self.D = probe.G
        self.k = probe.k
        self.edge_mult_ub = dict(probe.edge_upper_bounds)
        self.stats["probe_time"] = time.perf_counter() - t0
        self.T_U = set(getattr(probe, "objective_bound_trusted_edges", set()) or set())

        if U is None:
            U = probe.solve_statistics.get("objective_upper_bound")
            self.U_source = probe.solve_statistics.get("objective_upper_bound_source")
        else:
            self.U_source = "user"
        self.U = U
        if heuristic_solution is None and model == "lae" and probe._probe_best is not None \
                and U is not None and probe._probe_best[0] <= U + 1e-9:
            heuristic_solution = (probe._probe_best[1], probe._probe_best[2])
        self.heuristic_solution = heuristic_solution

        D = self.D
        self.edges = list(D.edges())
        self.edge_pos = {e: i for i, e in enumerate(self.edges)}
        self.nodes = list(D.nodes())
        self.node_pos = {v: i for i, v in enumerate(self.nodes)}
        self.base_edges = {e for e in self.edges if e[0] != D.source and e[1] != D.sink}
        ignored = set(probe.edges_to_ignore) | set(probe.additional_edges)
        scaling = probe.edge_error_scaling
        self.counted_edges = [e for e in self.edges if e not in ignored and scaling.get(e, 1) > 0]
        self.f = {e: float(D.edges[e][flow_attr]) for e in self.counted_edges}
        self.c = {e: float(scaling.get(e, 1)) for e in self.counted_edges}
        self.t = max(1, int(math.ceil(max(self.f.values(), default=1) - 1e-9)))
        self.L = max(1, int(math.ceil(math.log2(self.t + 1))))
        self.subset_constraints = [sorted(set(map(tuple, c))) for c in probe.subset_constraints]
        self.num_input_constraints = len(self.subset_constraints)
        if cover_safe_sequences:
            # Every optimal solution has a positive walk containing each dominator safe sequence of the trusted edges
            # (subset-constraint edges and T(U)), so its edges are covered by one class of pi(sigma'): a valid
            # relaxed subset constraint of R for the optimal solutions (the only ones safety speaks about).
            from flowpaths.utils import safetypathcoverscycles
            trusted = set(probe.optimization_options.get("trusted_edges_for_safety", set()) or set())
            if trusted:
                base = {e for e in probe.G.edges() if e[0] != probe.G.source and e[1] != probe.G.sink}
                seqs = safetypathcoverscycles.maximal_safe_sequences_via_dominators(G=probe.G, X=trusted) or []
                for q in seqs:
                    q = sorted({tuple(e) for e in q if tuple(e) in base})
                    if len(q) > 0 and q not in self.subset_constraints:
                        self.subset_constraints.append(q)
        self.U_rhs = None if U is None else float(U) + 1e-6 * max(1.0, float(U))

        # SCCs and the views
        scc_of = {}
        for i, comp in enumerate(nx.strongly_connected_components(D)):
            for v in comp:
                scc_of[v] = i
        self.scc_of = scc_of
        self.inter_scc_edges = {e for e in self.edges if scc_of[e[0]] != scc_of[e[1]]}
        E, N = len(self.edges), len(self.nodes)
        self.out_incidence = np.zeros((E, N), dtype=np.int64)
        for e, i in self.edge_pos.items():
            self.out_incidence[i, self.node_pos[e[0]]] = 1
        nscc = max(scc_of.values()) + 1
        out_scc = np.zeros((E, nscc), dtype=np.int64)
        for e in self.inter_scc_edges:
            out_scc[self.edge_pos[e], scc_of[e[0]]] = 1
        self.group_out_edges = {"walk": defaultdict(list), "condensation": defaultdict(list)}
        for e in self.edges:
            self.group_out_edges["walk"][self.node_pos[e[0]]].append(e)
            if e in self.inter_scc_edges:
                self.group_out_edges["condensation"][scc_of[e[0]]].append(e)
        self._views = {
            "walk": _View("walk", np.array([self.node_pos[e[0]] for e in self.edges]), self.out_incidence, self.base_edges),
            "condensation": _View("condensation", np.array([scc_of[e[0]] for e in self.edges]), out_scc,
                                  self.base_edges & self.inter_scc_edges),
        }
        self.safe = {v: [] for v in self.views}
        self.relax = None
        self.stats["init_time"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ bounds and exact checks
    def _y_ub(self):
        D = self.D
        ub = {}
        for e in self.edges:
            if e[0] == D.source or e[1] == D.sink:
                cap_k = self.k
            else:
                cap_k = self.k * int(self.edge_mult_ub.get(e, 1))
            if e in self.f:
                # c_e (phi_e - f_e) <= err_e <= U (LAE), or <= sigma_e <= mult_ub(e) U (MPE)
                cap = self.f[e] + (1 if self.model == "lae" else self.mult_ub(e)) * self.U_rhs / self.c[e]
                ub[e] = [int(min(cap_k, math.floor(cap / (2 ** j) + 1e-9))) for j in range(self.L)]
            else:
                ub[e] = [cap_k] * self.L
        return ub

    def mult_ub(self, e) -> int:
        """Upper bound on the number of times one walk of X traverses e (X's own variable bound; 1 on s/t edges)."""
        if e[0] == self.D.source or e[1] == self.D.sink:
            return 1
        return int(self.edge_mult_ub.get(e, 1))

    def _class_connected(self, row) -> bool:
        D = self.D
        sup = [self.edges[i] for i in np.nonzero(row)[0]]
        if not sup:
            return True
        H = nx.DiGraph(sup)
        if D.source not in H:
            return False
        reach = nx.descendants(H, D.source) | {D.source}
        return all(u in reach for (u, _v) in sup)

    def verify_class_flow(self, Y) -> bool:
        """Exact check of the constraints of R (except the continuous slack flow for MPE, checked by an LP bound)."""
        D = self.D
        if (Y < 0).any():
            return False
        for e, i in self.edge_pos.items():
            if (Y[:, i] > np.array(self.y_ub[e])).any():
                return False
        OUT = Y @ self.out_incidence
        IN = np.zeros_like(OUT)
        for e, i in self.edge_pos.items():
            IN[:, self.node_pos[e[1]]] += Y[:, i]
        for v in self.nodes:
            if v in (D.source, D.sink):
                continue
            if not np.array_equal(IN[:, self.node_pos[v]], OUT[:, self.node_pos[v]]):
                return False
        if (OUT[:, self.node_pos[D.source]] > self.k).any():
            return False
        pw = np.array([2 ** j for j in range(self.L)], dtype=np.int64)
        phi = pw @ Y
        if self.model == "lae":
            err = sum(self.c[e] * abs(self.f[e] - phi[self.edge_pos[e]]) for e in self.counted_edges)
            if err > self.U_rhs + 1e-6:
                return False
        else:
            if self._mpe_min_slack(phi) > self.U_rhs + 1e-6:
                return False
        for R in self.subset_constraints:
            if not any(all(Y[j, self.edge_pos[e]] >= 1 for e in R) for j in range(self.L)):
                return False
        if self.connectivity and not all(self._class_connected(Y[j]) for j in range(self.L)):
            return False
        return True

    def _mpe_min_slack(self, phi) -> float:
        """min value of a conserving flow sigma >= |f - phi| on the counted edges (an LP; exact up to tolerance)."""
        D = self.D
        S = sw.SolverWrapper(**{**self.solver_options, "threads": self.solver_options.get("threads", 1)})
        sig = S.add_variables(self.edges, name_prefix="s", lb=0, ub=None, var_type="continuous")
        for v in self.nodes:
            if v in (D.source, D.sink):
                continue
            S.add_constraint(S.quicksum(sig[(u, v)] for u in D.predecessors(v)) - S.quicksum(sig[(v, w)] for w in D.successors(v)) == 0, name=f"c{v}")
        for e in self.counted_edges:
            S.add_constraint(sig[e] >= self.c[e] * abs(self.f[e] - phi[self.edge_pos[e]]), name=f"b{self.edge_pos[e]}")
        S.set_objective(S.quicksum(sig[(D.source, v)] for v in D.successors(D.source)), sense="minimize")
        S.optimize()
        if S.get_model_status() != "kOptimal":
            return math.inf
        return S.get_objective_value()

    def embed(self, walks_edges, weights) -> np.ndarray:
        """pi: walk i (a list of s-t edges of D) adds its edge counts to class j for every 1-bit j of w_i."""
        Y = np.zeros((self.L, len(self.edges)), dtype=np.int64)
        for W, w in zip(walks_edges, weights):
            w = int(w)
            if w <= 0 or not W:
                continue
            if w > self.t:
                w = self.t  # Lemma 1 (§2.1, §7.1): an optimal solution with the same positive walks has w <= t
            cnt = Counter(W)
            for j in range(self.L):
                if (w >> j) & 1:
                    for e, m in cnt.items():
                        Y[j, self.edge_pos[e]] += m
        return Y

    def _st_walk(self, nodes):
        return nodes_to_edges([self.D.source] + list(nodes) + [self.D.sink])

    def class_walks(self, row):
        """Decompose one class flow into s-t walks (closed trails are spliced in where they touch a walk); returns
        (walks, floating closed trails), as lists of edges."""
        D = self.D
        rem = Counter({self.edges[i]: int(row[i]) for i in np.nonzero(row)[0]})
        out = defaultdict(list)
        for e in rem:
            out[e[0]].append(e)

        def take_trail(start):
            trail, v = [], start
            while True:
                nxt = next((e for e in out[v] if rem[e] > 0), None)
                if nxt is None:
                    return trail
                rem[nxt] -= 1
                trail.append(nxt)
                v = nxt[1]

        walks = []
        while any(rem[(D.source, w)] > 0 for w in D.successors(D.source) if (D.source, w) in rem):
            walks.append(take_trail(D.source))
        floating = []
        changed = True
        while changed and any(c > 0 for c in rem.values()):
            changed = False
            for wi, W in enumerate(walks + floating):
                for pos in range(len(W) + 1):
                    v = W[pos - 1][1] if pos > 0 else W[0][0]
                    if any(rem[e] > 0 for e in out[v]):
                        cyc = take_trail(v)
                        W[pos:pos] = cyc
                        changed = True
                        break
                if changed:
                    break
            if not changed:
                e0 = next(e for e, c in rem.items() if c > 0)
                floating.append(take_trail(e0[0]))
                changed = True
        return walks, floating

    # ------------------------------------------------------------------ main
    def compute(self) -> dict:
        """Returns {view: list of maximal safe sequences (tuples of edges of G)}."""
        t0 = time.perf_counter()
        deadline = t0 + self.time_budget
        st = self.stats
        if self.U_rhs is None:
            st["skipped"] = "no upper bound"
            return self.safe
        self.y_ub = self._y_ub()
        self.relax = _Relaxation(self)
        st["build_time"] = self.relax.build_time

        pool, core_walks = [], []
        if self.heuristic_solution is not None:
            walks, weights = self.heuristic_solution
            wedges = [self._st_walk(W) for W, w in zip(walks, weights) if int(w) > 0 and len(W) > 0]
            wpos = [int(w) for W, w in zip(walks, weights) if int(w) > 0 and len(W) > 0]
            Y = self.embed(wedges, wpos)
            if self.verify_class_flow(Y):
                pool.append(_Solution(Y, "heuristic"))
                core_walks = [[e for e in W if e in self.base_edges] for W in wedges]
            else:
                st["heuristic_not_in_R"] = 1
        if not core_walks:
            status, sol, el = self.relax.solve_any(max(0.01, deadline - time.perf_counter()))
            st["ilp_calls"] += 1
            st["ilp_time"] += el
            if sol is None:
                st["skipped"] = f"R: {status}"
                return self.safe
            pool.append(sol)
            for j in range(self.L):
                ws, fl = self.class_walks(sol.Y[j])
                core_walks += [[e for e in W if e in self.base_edges] for W in ws]
                core_walks += [[e for e in (C + C) if e in self.base_edges] for C in fl]
        st["core_walks"] = len(core_walks)
        st["core_length"] = sum(len(W) for W in core_walks)

        for view in self.views:
            vw = self._views[view]
            if view == "walk":
                core = core_walks
            else:
                core = [[e for e in W if e in vw.edges_allowed] for W in core_walks]
            core = [W for W in core if W]
            vst = defaultdict(float)
            oracle = _ViewOracle(self.relax, vw)
            search = self.search if self.search != "auto" else ("topdown" if view == "walk" else "pool")
            if search == "topdown":
                td = _TopDown(core, oracle, lambda P: False, deadline, self.solution_limit, pool, vst, use_pool=self.use_pool)
            else:
                td = _PoolGuidedSearch(core, oracle, deadline, self.solution_limit, pool, vst)
            out = td.run()
            self.safe[view] = _maximal(out)
            for key, val in vst.items():
                st[f"{view}_{key}"] = val
                if key in ("ilp_calls", "ilp_time"):
                    st[key] += val
            st[f"{view}_timed_out"] = int(td.timed_out)
            st[f"{view}_safe"] = len(self.safe[view])
            st[f"{view}_safe_length"] = sum(len(P) for P in self.safe[view])
        st["compute_time"] = time.perf_counter() - t0
        return self.safe

    def get_safe_sequences(self) -> list:
        """All safe sequences of all views (lists of edges of G)."""
        seen, out = set(), []
        for view in self.views:
            for P in self.safe[view]:
                if tuple(P) not in seen:
                    seen.add(tuple(P))
                    out.append(list(P))
        return out

    def get_x_model(self, optimization_options=None, solver_options=None, use_safe_sequences=True, **kwargs):
        """kLeastAbsErrorsCyclesWithSafeSequences with the safe sequences (the same k, subset constraints, int weights)."""
        if self.model != "lae":
            raise NotImplementedError("the hand-over is implemented for model='lae' only")
        return kLeastAbsErrorsCyclesWithSafeSequences(
            self.G_in, flow_attr=self.flow_attr, k=self.k, weight_type=int, subset_constraints=self.subset_constraints_in,
            optimization_options=optimization_options, solver_options=solver_options or {},
            external_safe_sequences=self.get_safe_sequences() if use_safe_sequences else [], **kwargs)


class _PoolGuidedSearch:
    """
    Maximal O-safe windows of the core walks, where O(P) = "no y in R has excess_j(P) <= 0 for all j".

    The windows refuted by the pool (some pool solution has excess <= 0 in all classes) are closed under taking
    super-windows (excess(P) <= excess(Q) for Q inside P, by conservation), so for every start l the unrefuted
    windows are [l, r) with r <= r_max(l). Each round group-tests the maximal unrefuted windows: if the ILP is
    infeasible they are all O-safe, hence maximal O-safe; otherwise its solution refutes at least one of them and
    joins the pool. This skips the level-by-level descent of TopDown (one ILP call per level on long walks).
    """

    def __init__(self, core, oracle, deadline, solution_limit, pool, stats):
        seen, self.core = set(), []
        for P in core:
            P = tuple(P)
            if P and P not in seen:
                seen.add(P)
                self.core.append(P)
        self.oracle, self.deadline, self.solution_limit = oracle, deadline, solution_limit
        self.pool, self.stats = pool, stats
        self.timed_out = False
        n_max = max((len(P) for P in self.core), default=0)
        self.rmax = [np.full(len(P), len(P), dtype=np.int64) for P in self.core]
        self._applied = [0] * len(self.core)
        self._n_max = n_max

    def _apply_pool(self):
        """Lower r_max(l) with the pool solutions not yet applied to each core walk."""
        g = self.oracle.relax.g
        for ci, P in enumerate(self.core):
            n = len(P)
            eidx, gidx = self.oracle.core_eidx[ci], self.oracle.core_gidx[ci]
            for sol in self.pool[self._applied[ci]:]:
                OUT = self.oracle._out(sol)
                Yv = sol.Y[:, eidx]
                A = OUT[:, gidx] - Yv
                A[:, 0] = 0
                PA = np.cumsum(A, axis=1)  # L x n
                # ex[j, l, r-1] = Yv[j, l] - (PA[j, r-1] - PA[j, l]) for r-1 >= l
                ex = Yv[:, :, None] - (PA[:, None, :] - PA[:, :, None])
                avoided = np.all(ex <= 0, axis=0)  # n x n, [l, r-1]
                avoided &= np.triu(np.ones((n, n), dtype=bool))
                any_av = avoided.any(axis=1)
                first = np.where(any_av, avoided.argmax(axis=1), n)  # first r-1 refuted
                self.rmax[ci] = np.minimum(self.rmax[ci], first)  # windows [l, r) with r <= first are unrefuted
            self._applied[ci] = len(self.pool)

    def _candidates(self):
        cands = set()
        for ci, P in enumerate(self.core):
            best_r = -1
            for l in range(len(P)):
                r = int(self.rmax[ci][l])
                if r <= l:
                    continue
                if r > best_r:  # not inside the window of an earlier start
                    cands.add(P[l:r])
                    best_r = r
        return cands

    def run(self):
        self.oracle.register_core(self.core)
        proven = set()
        while True:
            self._apply_pool()
            self.stats["levels"] += 1
            cands = self._candidates()
            self.stats["candidates_generated"] += len(cands)
            to_test = sorted(P for P in cands if P not in proven and not any(is_subpath(P, Q) for Q in proven))
            if not to_test:
                break
            now = time.perf_counter()
            if now >= self.deadline:
                self.timed_out = True
                break
            st, sol, el = self.oracle.group_test(to_test, self.deadline - now, self.solution_limit)
            self.stats["ilp_calls"] += 1
            self.stats["ilp_time"] += el
            self.stats["candidates_tested"] += len(to_test)
            if st == "infeasible":
                self.stats["infeasible_calls"] += 1
                proven.update(to_test)
                continue
            if sol is None:
                self.timed_out = True
                break
            if not self.oracle.avoided_batch(sol, [self._rep(P) for P in to_test]).any():
                utils.logger.warning(f"{__name__}: group-test solution refutes no candidate (numerical issue?); stopping")
                self.stats["stopped_no_progress"] = True
                self.timed_out = True
                break
            self.pool.append(sol)
        return proven

    def _rep(self, P):
        for ci, Q in enumerate(self.core):
            n = len(P)
            for l in range(len(Q) - n + 1):
                if Q[l:l + n] == P:
                    return (ci, l, l + n)
        raise KeyError(P)


def _maximal(seqs) -> list:
    uniq = sorted({tuple(P) for P in seqs if len(P) > 0}, key=lambda P: (-len(P), P))
    kept = []
    for P in uniq:
        if not any(is_subpath(P, Q) for Q in kept):
            kept.append(P)
    return kept

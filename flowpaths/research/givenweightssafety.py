"""
Experimental: safe paths for k-path models with integer path weights, via a power-of-two
class-flow relaxation and excess-flow group testing.

This is a **research prototype** (branch `research/given-weights-safety`). See the class
[`GivenWeightsSafety`](#GivenWeightsSafety) for the method, the soundness argument, and the API.
"""

import math
import time
from collections import defaultdict

import networkx as nx
import numpy as np

import flowpaths.stdag as stdag
import flowpaths.utils as utils
import flowpaths.utils.solverwrapper as sw
import flowpaths.utils.safetypathcoverscycles as safetypathcoverscycles


# --------------------------------------------------------------------------------------------------
# Small public helpers (also used by the tests)
# --------------------------------------------------------------------------------------------------

def is_subpath(Q, P) -> bool:
    """
    Return `True` iff the edge list `Q` is a contiguous subpath of the edge list `P`.
    Both are lists (or tuples) of edges `(u, v)`. The empty path is a subpath of every path.
    """
    n, m = len(Q), len(P)
    if n == 0:
        return True
    if n > m:
        return False
    first = Q[0]
    Qt = tuple(Q)
    for i in range(m - n + 1):
        if P[i] == first and tuple(P[i:i + n]) == Qt:
            return True
    return False


def nodes_to_edges(path_nodes) -> list:
    """Convert a path given as a list of nodes into the list of its edges."""
    return [(path_nodes[i], path_nodes[i + 1]) for i in range(len(path_nodes) - 1)]


def path_excess(path, flow: dict, out_flow: dict = None):
    """
    Excess flow (Khan et al. 2022) of the path `path` (list of edges) with respect to the
    edge flow `flow` (dict `edge -> value`, missing edges have value 0):

    $$\\mathrm{excess}(P) = f(e_1) - \\sum_{i=1}^{\\ell-1} \\big(\\mathrm{out}(u_i) - f(e_{i+1})\\big),$$

    where $u_1, \\dots, u_{\\ell-1}$ are the internal nodes of $P = (e_1, \\dots, e_\\ell)$ and
    $\\mathrm{out}(u)$ is the total flow leaving $u$.

    For an integer flow $y$ in a DAG, some decomposition of $y$ into unit $s$-$t$ paths has **no**
    path containing $P$ if and only if $\\mathrm{excess}(P) \\le 0$ (see the module notes).
    """
    if out_flow is None:
        out_flow = defaultdict(int)
        for (u, _v), val in flow.items():
            out_flow[u] += val
    ex = flow.get(path[0], 0)
    for i in range(1, len(path)):
        u = path[i][0]
        ex -= out_flow.get(u, 0) - flow.get(path[i], 0)
    return ex


def lae_objective(
    G: nx.DiGraph,
    flow_attr: str,
    paths: list,
    weights: list,
    error_scaling: dict = {},
    elements_to_ignore: list = [],
) -> float:
    """
    Objective of k-LeastAbsErrors of the weighted paths `paths` (lists of **nodes**, as returned by
    flowpaths models) with weights `weights`: $\\sum_e c_e |f_e - \\phi_e|$ over the edges that are not
    ignored and have scaling $c_e > 0$.
    """
    ignored = set(elements_to_ignore)
    phi = defaultdict(float)
    for path, w in zip(paths, weights):
        for e in nodes_to_edges(path):
            phi[e] += w
    total = 0.0
    for u, v, data in G.edges(data=True):
        if (u, v) in ignored:
            continue
        c = error_scaling.get((u, v), 1)
        if c == 0:
            continue
        total += c * abs(data[flow_attr] - phi[(u, v)])
    return total


def enforce_positive_weight_subpath_coverage(model) -> int:
    """
    **Workaround for a known bug on flowpaths `main`**: in `kLeastAbsErrors` / `kFlowDecomp`, a subpath
    constraint can be satisfied by a path of weight 0. The intended semantics (and the one under which
    [`GivenWeightsSafety`](#GivenWeightsSafety) is sound) is that every constraint lies inside a path of
    positive weight.

    This helper adds the rows $w_i \\ge r_{i,c}$ (integer weights) to an already built, not yet solved
    model, so that the indicator "$r_{i,c} = 1$: path $i$ covers constraint $c$" forces $w_i \\ge 1$. It
    does not change library code. Returns the number of rows added (0 if nothing to do, e.g. if the model
    was already solved by a heuristic, or has no subpath constraints).
    """
    if model.is_solved():
        return 0
    if not getattr(model, "subpaths_vars", None):
        return 0
    if model.weight_type != int:
        utils.logger.error(f"{__name__}: enforce_positive_weight_subpath_coverage requires weight_type=int")
        raise ValueError("enforce_positive_weight_subpath_coverage requires weight_type=int")
    added = 0
    for (i, j) in model.subpath_indexes:
        model.solver.add_constraint(
            model.path_weights_vars[i] - model.subpaths_vars[(i, j)] >= 0,
            name=f"gws_poscover_i={i}_j={j}",
        )
        added += 1
    return added


# --------------------------------------------------------------------------------------------------
# Backend helpers (the SolverWrapper API has no row deletion / solution limits)
# --------------------------------------------------------------------------------------------------

def _num_rows_cols(S: sw.SolverWrapper):
    if S.external_solver == "highs":
        return S.solver.getNumRow(), S.solver.getNumCol()
    S.solver.update()
    return S.solver.NumConstrs, S.solver.NumVars


def _delete_tail(S: sw.SolverWrapper, r0: int, c0: int):
    """Delete all rows with index >= r0 and all columns with index >= c0."""
    if S.external_solver == "highs":
        h = S.solver
        nr, nc = h.getNumRow(), h.getNumCol()
        if nr > r0:
            h.deleteRows(nr - r0, np.arange(r0, nr, dtype=np.int32))
        if nc > c0:
            h.deleteCols(nc - c0, np.arange(c0, nc, dtype=np.int32))
    else:
        m = S.solver
        m.update()
        constrs = m.getConstrs()[r0:]
        if constrs:
            m.remove(constrs)
        variables = m.getVars()[c0:]
        if variables:
            m.remove(variables)
        m.update()


def _set_time_limit(S: sw.SolverWrapper, seconds: float):
    seconds = max(0.01, float(seconds))
    if S.external_solver == "highs":
        S.solver.setOptionValue("time_limit", seconds)
    else:
        S.solver.Params.TimeLimit = seconds


def _set_solution_limit(S: sw.SolverWrapper, limit):
    if S.external_solver == "highs":
        S.solver.setOptionValue("mip_max_improving_sols", int(limit) if limit else 2147483647)
    else:
        S.solver.Params.SolutionLimit = int(limit) if limit else 2000000000


def _has_solution(S: sw.SolverWrapper) -> bool:
    if S.external_solver == "highs":
        try:
            return S.solver.getInfo().primal_solution_status == 2
        except Exception:
            return False
    try:
        return int(S.solver.SolCount) > 0
    except Exception:
        return False


def _clear_objective(S: sw.SolverWrapper):
    if S.external_solver == "highs":
        h = S.solver
        n = h.getNumCol()
        if n > 0:
            h.changeColsCost(n, np.arange(n, dtype=np.int32), np.zeros(n, dtype=np.float64))
    else:
        S.solver.setObjective(0.0)


_INFEASIBLE_STATUSES = ("kInfeasible", "kUnboundedOrInfeasible")


# --------------------------------------------------------------------------------------------------
# The class-flow relaxation R_agg
# --------------------------------------------------------------------------------------------------

class _ClassFlowSolution:
    """One integer class-flow solution y (L x |E(stDAG)| matrix) with cached out-sums."""

    __slots__ = ("Y", "OUT", "cache", "source")

    def __init__(self, Y: np.ndarray, out_incidence: np.ndarray, source: str = ""):
        self.Y = Y
        self.OUT = Y @ out_incidence  # L x |V(stDAG)|
        self.cache = {}
        self.source = source


class _ClassFlowRelaxation:
    """
    R_agg: integer flows y_j (j = 0..L-1) on the stDAG, value(y_j) <= k, phi_e = sum_j 2^j y_{e,j},
    and either phi_e = f_e (exact FD) or sum_e c_e |f_e - phi_e| <= U (LAE), plus the relaxed subpath
    constraints. Built once; group tests are appended as a block of rows/columns and deleted afterwards.
    """

    def __init__(self, gws):
        self.gws = gws
        self.solver = sw.SolverWrapper(**gws.solver_options)
        self.block_counter = 0
        self.core = []
        self.core_eidx = []
        self.core_tidx = []
        t0 = time.perf_counter()
        self._build()
        self.build_time = time.perf_counter() - t0

    # ---------------------------------------------------------------- model
    def _build(self):
        g = self.gws
        S = self.solver
        L = g.L
        D = g.D
        self.y_index = [(u, v, j) for (u, v) in g.st_edges for j in range(L)]
        ub = {(u, v, j): g.y_ub[(u, v)][j] for (u, v, j) in self.y_index}
        self.y = S.add_variables(self.y_index, name_prefix="gwy", lb=0, ub=ub, var_type="integer")

        for v in D.nodes():
            if v == D.source or v == D.sink:
                continue
            for j in range(L):
                S.add_constraint(
                    S.quicksum(self.y[(u, v, j)] for u in D.predecessors(v))
                    - S.quicksum(self.y[(v, w, j)] for w in D.successors(v))
                    == 0,
                    name=f"gwcons_v={v}_j={j}",
                )
        for j in range(L):
            S.add_constraint(
                S.quicksum(self.y[(D.source, v, j)] for v in D.successors(D.source)) <= g.k,
                name=f"gwval_j={j}",
            )

        if g.model == "fd":
            for (u, v) in g.counted_edges:
                S.add_constraint(
                    S.quicksum((2 ** j) * self.y[(u, v, j)] for j in range(L)) == g.f[(u, v)],
                    name=f"gwfd_u={u}_v={v}",
                )
        else:
            err_ub = {e: g.U_rhs / g.c[e] for e in g.counted_edges}
            self.err = S.add_variables(g.counted_edges, name_prefix="gwerr", lb=0, ub=err_ub, var_type="continuous")
            for (u, v) in g.counted_edges:
                phi = S.quicksum((2 ** j) * self.y[(u, v, j)] for j in range(L))
                S.add_constraint(self.err[(u, v)] + phi >= g.f[(u, v)], name=f"gwerra_u={u}_v={v}")
                S.add_constraint(self.err[(u, v)] - phi >= -g.f[(u, v)], name=f"gwerrb_u={u}_v={v}")
            if len(g.counted_edges) > 0:
                S.add_constraint(
                    S.quicksum(g.c[e] * self.err[e] for e in g.counted_edges) <= g.U_rhs,
                    name="gwerr_budget",
                )

        # Relaxed subpath constraints: some class j carries >= 1 unit on every edge of the constraint
        if len(g.subpath_constraints) > 0:
            z_index = [(c, j) for c in range(len(g.subpath_constraints)) for j in range(L)]
            self.z = S.add_variables(z_index, name_prefix="gwz", lb=0, ub=1, var_type="binary")
            for c, R in enumerate(g.subpath_constraints):
                for j in range(L):
                    for (u, v) in R:
                        S.add_constraint(self.y[(u, v, j)] - self.z[(c, j)] >= 0, name=f"gwsc_c={c}_j={j}_u={u}_v={v}")
                S.add_constraint(S.quicksum(self.z[(c, j)] for j in range(L)) >= 1, name=f"gwsc_c={c}")

    # ---------------------------------------------------------------- solutions
    def _read_solution(self, source: str) -> _ClassFlowSolution:
        g = self.gws
        vals = self.solver.get_values(self.y)
        Y = np.zeros((g.L, len(g.st_edges)), dtype=np.int64)
        for (u, v, j), val in vals.items():
            Y[j, g.edge_pos[(u, v)]] = int(round(val))
        sol = _ClassFlowSolution(Y, g.out_incidence, source=source)
        if not g._verify_class_flow(Y):
            utils.logger.warning(f"{__name__}: rounded R_agg solution failed exact verification (only used for pruning)")
        return sol

    def solve_any(self, time_limit: float):
        """Find any R_agg solution (no group test). Returns (status, solution or None, seconds)."""
        S = self.solver
        _clear_objective(S)
        _set_time_limit(S, time_limit)
        _set_solution_limit(S, 1)
        t0 = time.perf_counter()
        S.optimize()
        elapsed = time.perf_counter() - t0
        status = S.get_model_status()
        sol = self._read_solution("any") if _has_solution(S) else None
        _set_solution_limit(S, None)
        return status, sol, elapsed

    def solve_min_error(self, time_limit: float):
        """LAE only: minimise sum_e c_e err_e over R_agg (a lower bound on OPT_X). Returns (status, value, seconds)."""
        g = self.gws
        S = self.solver
        S.set_objective(S.quicksum(g.c[e] * self.err[e] for e in g.counted_edges), sense="minimize")
        _set_time_limit(S, time_limit)
        _set_solution_limit(S, None)
        t0 = time.perf_counter()
        S.optimize()
        elapsed = time.perf_counter() - t0
        status = S.get_model_status()
        value = None
        if status == "kOptimal":
            value = S.get_objective_value()
        elif S.external_solver == "highs":
            try:
                value = S.solver.getInfo().mip_dual_bound
            except Exception:
                value = None
        else:
            try:
                value = S.solver.ObjBound
            except Exception:
                value = None
        _clear_objective(S)
        return status, value, elapsed

    # ---------------------------------------------------------------- group test
    def register_core(self, core):
        g = self.gws
        self.core = core
        self.core_eidx = [np.array([g.edge_pos[e] for e in P], dtype=np.int64) for P in core]
        self.core_tidx = [np.array([g.node_pos[e[0]] for e in P], dtype=np.int64) for P in core]

    def avoided_batch(self, sol: _ClassFlowSolution, reps) -> np.ndarray:
        """reps: list of (core index, l, r). True where some decomposition of sol avoids core[ci][l:r]."""
        out = np.zeros(len(reps), dtype=bool)
        by_core = defaultdict(list)
        for pos, (ci, l, r) in enumerate(reps):
            by_core[ci].append((pos, l, r))
        for ci, items in by_core.items():
            arrs = sol.cache.get(ci)
            if arrs is None:
                eidx, tidx = self.core_eidx[ci], self.core_tidx[ci]
                Yv = sol.Y[:, eidx]
                A = sol.OUT[:, tidx] - Yv
                A[:, 0] = 0
                arrs = (Yv, np.cumsum(A, axis=1))
                sol.cache[ci] = arrs
            Yv, PA = arrs
            pos = np.array([it[0] for it in items], dtype=np.int64)
            ls = np.array([it[1] for it in items], dtype=np.int64)
            rs = np.array([it[2] for it in items], dtype=np.int64)
            ex = Yv[:, ls] - (PA[:, rs - 1] - PA[:, ls])
            out[pos] = np.all(ex <= 0, axis=0)
        return out

    def group_test(self, candidates, time_limit: float, solution_limit):
        """
        One btad640-style group test: binaries gamma_P, rows excess_j(P) <= M_j (1 - gamma_P) for all j,
        sum gamma >= 1, maximise sum gamma. Returns (status in {"infeasible", "feasible", "unknown"},
        solution or None, seconds).
        """
        g = self.gws
        S = self.solver
        L = g.L
        r0, c0 = _num_rows_cols(S)
        self.block_counter += 1
        b = self.block_counter
        n = len(candidates)
        gamma = S.add_variables(list(range(n)), name_prefix=f"gwg{b}x", lb=0, ub=1, var_type="binary")
        for p, P in enumerate(candidates):
            coef = g._excess_coefficients(P)
            e1 = P[0]
            for j in range(L):
                M = g.y_ub[e1][j]
                if M <= 0:
                    continue
                S.add_constraint(
                    S.quicksum(cf * self.y[(u, v, j)] for (u, v), cf in coef) + M * gamma[p] <= M,
                    name=f"gwgt{b}_p={p}_j={j}",
                )
        S.add_constraint(S.quicksum(gamma[p] for p in range(n)) >= 1, name=f"gwgsum{b}")
        S.set_objective(S.quicksum(gamma[p] for p in range(n)), sense="maximize")
        _set_time_limit(S, time_limit)
        _set_solution_limit(S, solution_limit)
        t0 = time.perf_counter()
        S.optimize()
        elapsed = time.perf_counter() - t0
        raw_status = S.get_model_status()
        sol = None
        if raw_status in _INFEASIBLE_STATUSES:
            status = "infeasible"
        elif _has_solution(S):
            status = "feasible"
            sol = self._read_solution(f"group_test_{b}")
        else:
            status = "unknown"
        _delete_tail(S, r0, c0)
        _set_solution_limit(S, None)
        return status, sol, elapsed


# --------------------------------------------------------------------------------------------------
# TopDown (btad640, Alg. 2) with GetSafe (Alg. 1), a solution pool and pre-checks
# --------------------------------------------------------------------------------------------------

class _TopDown:
    """
    Generic TopDown over a trimming core. The oracle must provide `register_core(core)`,
    `avoided_batch(sol, reps)` and `group_test(candidates, time_limit, solution_limit)`.
    `known_safe(P)` is a monotone predicate of paths known to be safe without an ILP call.
    """

    def __init__(self, core, oracle, known_safe, deadline, solution_limit, pool, stats, use_pool=True):
        seen = set()
        self.core = []
        for P in core:
            P = tuple(P)
            if len(P) > 0 and P not in seen:
                seen.add(P)
                self.core.append(P)
        self.oracle = oracle
        self.known_safe = known_safe
        self.deadline = deadline
        self.solution_limit = solution_limit
        self.pool = pool
        self.stats = stats
        self.use_pool = use_pool
        self.timed_out = False

    def _pool_resolve(self, to_test, reps, status):
        if not self.use_pool or not self.pool or not to_test:
            return to_test
        remaining = list(to_test)
        for sol in self.pool:
            if not remaining:
                break
            mask = self.oracle.avoided_batch(sol, [reps[P] for P in remaining])
            nxt = []
            for P, a in zip(remaining, mask):
                if a:
                    status[P] = "unsafe"
                    self.stats["resolved_by_pool"] += 1
                else:
                    nxt.append(P)
            remaining = nxt
        return remaining

    def run(self):
        self.oracle.register_core(self.core)
        status = {}
        safe_tested = []
        safe_out = set()
        frontier = {ci: {(0, len(P))} for ci, P in enumerate(self.core)}
        while frontier:
            self.stats["levels"] += 1
            reps = {}
            for ci in sorted(frontier):
                for (l, r) in sorted(frontier[ci]):
                    P = self.core[ci][l:r]
                    if P not in reps:
                        reps[P] = (ci, l, r)
            self.stats["candidates_generated"] += len(reps)

            to_test = []
            for P in reps:
                if P in status:
                    continue
                if self.known_safe(P) or any(is_subpath(P, Q) for Q in safe_tested):
                    status[P] = "safe"
                    self.stats["resolved_by_precheck"] += 1
                    continue
                to_test.append(P)
            remaining = self._pool_resolve(to_test, reps, status)

            # GetSafe on the remaining candidates
            while remaining:
                now = time.perf_counter()
                if now >= self.deadline:
                    self.timed_out = True
                    break
                st, sol, elapsed = self.oracle.group_test(remaining, self.deadline - now, self.solution_limit)
                self.stats["ilp_calls"] += 1
                self.stats["ilp_time"] += elapsed
                self.stats["candidates_tested"] += len(remaining)
                if st == "infeasible":
                    for P in remaining:
                        status[P] = "safe"
                        safe_tested.append(P)
                    self.stats["infeasible_calls"] += 1
                    remaining = []
                    break
                if sol is None:
                    self.timed_out = True
                    break
                self.pool.append(sol)
                mask = self.oracle.avoided_batch(sol, [reps[P] for P in remaining])
                if not mask.any():
                    utils.logger.warning(f"{__name__}: group-test solution avoids no candidate (numerical issue?); stopping")
                    self.stats["stopped_no_progress"] = True
                    self.timed_out = True
                    break
                nxt = []
                for P, a in zip(remaining, mask):
                    if a:
                        status[P] = "unsafe"
                    else:
                        nxt.append(P)
                remaining = nxt

            new_frontier = {}
            for ci, ivs in frontier.items():
                n_i = len(self.core[ci])
                unsafe_iv = set()
                for (l, r) in ivs:
                    s_ = status.get(self.core[ci][l:r])
                    if s_ == "safe":
                        safe_out.add(self.core[ci][l:r])
                    elif s_ == "unsafe":
                        unsafe_iv.add((l, r))
                if self.timed_out:
                    continue
                children = set()
                for (l, r) in unsafe_iv:
                    if r - l < 2:
                        continue
                    if r == n_i or (l + 1, r + 1) in unsafe_iv:
                        children.add((l + 1, r))
                    if l == 0 or (l - 1, r - 1) in unsafe_iv:
                        children.add((l, r - 1))
                if children:
                    new_frontier[ci] = children
            if self.timed_out:
                break
            frontier = new_frontier
        return safe_out


# --------------------------------------------------------------------------------------------------
# Alternative search strategies: seeded bottom-up and bidirectional (staircase) search
# --------------------------------------------------------------------------------------------------

SEARCH_STRATEGIES = ("topdown", "bottomup", "bidirectional")


class _StaircaseSearch:
    """
    Seeded bottom-up (`mode="bottomup"`) or bidirectional binary search (`mode="bidirectional"`) for the maximal
    O-safe subpaths of the core paths, where O(P) = "P is R-safe, or `known_safe(P)`" (monotone under subpaths).
    Same interface and same output (up to `_maximal_paths`) as `_TopDown`.

    Per core path C (n edges) and left end l, let R(l) = max{r : C[l:r] is O-safe} (R(l) = l if the edge C[l] is not).
    R is nondecreasing, and the maximal O-safe subpaths of C are the C[l:R(l)] with R(l) > max(l, R(l-1)) (the corners
    of the staircase). The search keeps bounds lo[l] <= R(l) < hi[l] (C[l:lo[l]] proven O-safe, C[l:hi[l]] proven
    O-unsafe, hi[l] = n+1 if unknown); lo propagates to the right and hi to the left (subpaths of O-safe paths are
    O-safe, superpaths of O-unsafe paths are O-unsafe).

    Knowledge comes from:
    - seeds: the maximal known-safe subpaths of C (the pre-check blocks mapped into C), giving the initial lo;
    - read-off: every R_agg solution (pool, group tests) proves O-unsafe every C[l:r] that it avoids and that is not
      known safe; since the excess of C[l:r] is nonincreasing in r, one pass per solution gives the smallest such r
      for every l (hi);
    - group tests (as in TopDown): infeasible => all candidates R-safe (lo); feasible => the avoided ones are unsafe,
      the others are tested again.

    Rounds:
    - bottomup: every unresolved l proposes the one-arc extension of its current safe path, to the right
      (C[l:lo[l]+1]) or, if the safe path of l+1 is longer, to the left (C[l:lo[l+1]], the left extension of
      C[l+1:lo[l+1]]); all proposals are tested together. A right extension contained in the pending right extension
      of l-1 waits for its outcome (lazy: it is tested only once that one is proven unsafe). Stops when every l is
      resolved (lo[l]+1 = hi[l]).
    - bidirectional: one walk per segment of C, starting at 0 and at every seed corner; a walk alternates a binary
      search for R(l) over (lo[l], hi[l]) and a binary search for the next corner l' = min{l' > l : C[l':R(l)+1]
      O-safe}; it stops when l' reaches the next walk's start. The probes of all walks form one group test per round.
    The output is exact (all corners are resolved exactly), so it equals TopDown's when nothing times out.
    """

    def __init__(self, core, oracle, known_safe, deadline, solution_limit, pool, stats, use_pool=True,
                 mode="bottomup"):
        if mode not in ("bottomup", "bidirectional"):
            raise ValueError(f"unknown search mode {mode}")
        seen = set()
        self.core = []
        for P in core:
            P = tuple(P)
            if len(P) > 0 and P not in seen:
                seen.add(P)
                self.core.append(P)
        self.oracle = oracle
        self.known_safe = known_safe
        self.deadline = deadline
        self.solution_limit = solution_limit
        self.pool = pool
        self.stats = stats
        self.use_pool = use_pool
        self.mode = mode
        self.timed_out = False

    # ---------------------------------------------------------------- bounds
    def _seed(self):
        self.seedlo, self.lo, self.hi = [], [], []
        seeds = 0
        for C in self.core:
            n = len(C)
            s = _seed_extents(C, self.known_safe)
            seeds += int(np.sum(s[1:] > np.maximum(s[:-1], np.arange(1, n)))) + int(n > 0 and s[0] > 0)
            self.seedlo.append(s)
            self.lo.append(s.copy())
            self.hi.append(np.full(n, n + 1, dtype=np.int64))
        self.stats["search_seeds"] = self.stats.get("search_seeds", 0) + seeds

    def _propagate(self, ci):
        lo, hi = self.lo[ci], self.hi[ci]
        np.maximum.accumulate(lo, out=lo)
        hi[:] = np.minimum.accumulate(hi[::-1])[::-1]
        bad = hi <= lo
        if bad.any():
            utils.logger.warning(f"{__name__}: safe/unsafe bounds conflict (numerical issue?); keeping the safe ones")
            hi[bad] = lo[bad] + 1

    def _read_off(self, sol):
        """Lower hi[ci][l] to the smallest r such that sol avoids C[l:r] and C[l:r] is not known safe."""
        if getattr(sol, "Y", None) is None or not hasattr(self.oracle, "core_eidx"):
            return  # not a class-flow solution (e.g. a test oracle): only the candidate-level read-off is used
        for ci, C in enumerate(self.core):
            n = len(C)
            eidx, tidx = self.oracle.core_eidx[ci], self.oracle.core_tidx[ci]
            Yv = sol.Y[:, eidx]
            A = sol.OUT[:, tidx] - Yv
            A[:, 0] = 0
            if (A < 0).any():
                continue  # not a flow (rounding): only the candidate-level read-off is used
            PA = np.cumsum(A, axis=1)
            ls = np.arange(n)
            r = ls + 1
            for j in range(PA.shape[0]):
                # avoided iff for all j: PA[j, r-1] >= Yv[j, l] + PA[j, l]
                idx = np.searchsorted(PA[j], Yv[j] + PA[j], side="left")
                r = np.maximum(r, np.maximum(idx, ls) + 1)
            r = np.where(r <= n, np.maximum(r, self.seedlo[ci] + 1), n + 1)
            np.minimum(self.hi[ci], r, out=self.hi[ci])
            self._propagate(ci)

    def _resolved(self, ci, l):
        return self.lo[ci][l] >= len(self.core[ci]) or self.hi[ci][l] == self.lo[ci][l] + 1

    def _status(self, ci, l, r):
        if r <= self.lo[ci][l]:
            return "safe"
        if r >= self.hi[ci][l]:
            return "unsafe"
        return None

    # ---------------------------------------------------------------- one batch of candidates
    def _test(self, cands):
        """cands: set of (ci, l, r). Resolves all of them (or times out)."""
        by_path = defaultdict(list)
        for (ci, l, r) in cands:
            by_path[self.core[ci][l:r]].append((ci, l, r))
        self.stats["candidates_generated"] += len(by_path)

        def apply(P, safe):
            for (ci, l, r) in by_path[P]:
                if safe:
                    self.lo[ci][l] = max(self.lo[ci][l], r)
                else:
                    self.hi[ci][l] = min(self.hi[ci][l], r)
            for ci in {c for (c, _l, _r) in by_path[P]}:
                self._propagate(ci)

        remaining = []
        for P, occ in by_path.items():
            sts = {self._status(*o) for o in occ} - {None}
            if "safe" in sts:
                apply(P, True)
                self.stats["resolved_by_precheck"] += 1
            elif "unsafe" in sts:
                apply(P, False)
                self.stats["resolved_by_pool"] += 1
            else:
                remaining.append(P)
        while remaining:
            now = time.perf_counter()
            if now >= self.deadline:
                self.timed_out = True
                return
            st, sol, elapsed = self.oracle.group_test(list(remaining), self.deadline - now, self.solution_limit)
            self.stats["ilp_calls"] += 1
            self.stats["ilp_time"] += elapsed
            self.stats["candidates_tested"] += len(remaining)
            if st == "infeasible":
                self.stats["infeasible_calls"] += 1
                for P in remaining:
                    apply(P, True)
                return
            if sol is None:
                self.timed_out = True
                return
            self.pool.append(sol)
            mask = self.oracle.avoided_batch(sol, [by_path[P][0] for P in remaining])
            if not mask.any():
                utils.logger.warning(f"{__name__}: group-test solution avoids no candidate (numerical issue?); stopping")
                self.stats["stopped_no_progress"] = True
                self.timed_out = True
                return
            for P, a in zip(remaining, mask):
                if a:
                    apply(P, False)
            self._read_off(sol)
            nxt = []
            for P in remaining:
                sts = {self._status(*o) for o in by_path[P]} - {None}
                if "safe" in sts:
                    apply(P, True)
                elif "unsafe" not in sts:
                    nxt.append(P)
            remaining = nxt

    # ---------------------------------------------------------------- strategies
    def _bottomup_candidates(self):
        cands = set()
        for ci, C in enumerate(self.core):
            n = len(C)
            lo, hi = self.lo[ci], self.hi[ci]
            for l in range(n):
                if self._resolved(ci, l):
                    continue
                r = lo[l] + 1
                if l + 1 < n and lo[l + 1] > r and hi[l] > lo[l + 1]:
                    r = int(lo[l + 1])  # the left extension of C[l+1:lo[l+1]]
                elif l > 0 and lo[l] == lo[l - 1] and hi[l - 1] > r:
                    continue  # C[l:r] lies in the pending extension of C[l-1:lo[l-1]]: wait for its outcome
                cands.add((ci, l, int(r)))
        return cands

    def _walk_probe(self, w):
        """Advance walk w as far as the bounds allow; return its next probe (ci, l, r), or None if it is finished."""
        ci = w["ci"]
        C = self.core[ci]
        n = len(C)
        lo, hi = self.lo[ci], self.hi[ci]
        while True:
            if w["phase"] == "A":
                l = w["l"]
                if l >= min(n, w["end"]) and l != w["start"]:
                    return None
                if self._resolved(ci, l):
                    R = int(lo[l])
                    if R >= n:
                        return None
                    w.update(phase="B", R=R, a=l, b=R + 1)
                    continue
                return (ci, l, int((lo[l] + hi[l]) // 2))
            # phase B: smallest l' in (a, b] with C[l':R+1] O-safe (b = R+1: the empty path)
            R, a, b = w["R"], w["a"], w["b"]
            while a + 1 < b and hi[a + 1] <= R + 1:
                a += 1
            while b - 1 > a and lo[b - 1] >= R + 1:
                b -= 1
            w["a"], w["b"] = a, b
            if a + 1 == b:
                if b >= min(n, w["end"]):
                    return None
                w.update(phase="A", l=b)
                continue
            return (ci, (a + b) // 2, R + 1)

    def run(self):
        self.oracle.register_core(self.core)
        self._seed()
        if self.use_pool:
            for sol in self.pool:
                self._read_off(sol)
        if self.mode == "bottomup":
            while not self.timed_out:
                cands = self._bottomup_candidates()
                if not cands:
                    break
                self.stats["levels"] += 1
                self._test(cands)
        else:
            walks = []
            for ci, C in enumerate(self.core):
                n = len(C)
                s = self.seedlo[ci]
                starts = [0] + [l for l in range(1, n) if s[l] > max(s[l - 1], l)]
                for i, l in enumerate(starts):
                    end = starts[i + 1] if i + 1 < len(starts) else n
                    walks.append(dict(ci=ci, start=l, end=end, phase="A", l=l))
            self.stats["search_walks"] = self.stats.get("search_walks", 0) + len(walks)
            while not self.timed_out:
                cands = set()
                active = []
                for w in walks:
                    probe = self._walk_probe(w)
                    if probe is not None:
                        cands.add(probe)
                        active.append(w)
                walks = active
                if not cands:
                    break
                self.stats["levels"] += 1
                self._test(cands)
        safe_out = set()
        for ci, C in enumerate(self.core):
            lo = self.lo[ci]
            for l in range(len(C)):
                if lo[l] > l and (l == 0 or lo[l] > lo[l - 1]):
                    safe_out.add(C[l:int(lo[l])])
        return safe_out


def _seed_extents(C, known_safe) -> np.ndarray:
    """s[l] = max{r : C[l:r] known safe} (s[l] = l if none); nondecreasing (two pointers, O(|C|) predicate calls)."""
    n = len(C)
    s = np.arange(n, dtype=np.int64)
    r = 0
    for l in range(n):
        r = max(r, l)
        while r < n and known_safe(C[l:r + 1]):
            r += 1
        s[l] = r
    return s


def seed_statistics(core, known_safe) -> dict:
    """Cheap features of the search instance: total core length, edges of the core covered by the seeds (the maximal
    known-safe subpaths of the core paths), and the number and total length of the seeds."""
    out = dict(core_length=0, seed_covered=0, seed_count=0, seed_total_length=0)
    for C in {tuple(P) for P in core if len(P) > 0}:
        s = _seed_extents(C, known_safe)
        n = len(C)
        out["core_length"] += n
        out["seed_covered"] += int(np.sum(s > np.arange(n)))
        for l in range(n):
            if s[l] > l and (l == 0 or s[l] > s[l - 1]):
                out["seed_count"] += 1
                out["seed_total_length"] += int(s[l] - l)
    return out


def make_safe_path_search(strategy, core, oracle, known_safe, deadline, solution_limit, pool, stats, use_pool=True):
    """The search engine for `strategy` in `SEARCH_STRATEGIES` (all return the same maximal safe paths)."""
    if strategy == "topdown":
        return _TopDown(core, oracle, known_safe, deadline, solution_limit, pool, stats, use_pool=use_pool)
    if strategy in ("bottomup", "bidirectional"):
        return _StaircaseSearch(core, oracle, known_safe, deadline, solution_limit, pool, stats, use_pool=use_pool,
                                mode=strategy)
    raise ValueError(f"given-weights safety strategy must be one of {SEARCH_STRATEGIES}, not {strategy!r}")


def _maximal_paths(paths) -> list:
    """Remove duplicates and every path that is a contiguous subpath of another one."""
    uniq = sorted({tuple(P) for P in paths if len(P) > 0}, key=lambda P: (-len(P), P))
    kept = []
    for P in uniq:
        if not any(is_subpath(P, Q) for Q in kept):
            kept.append(P)
    return kept


def _contiguous_blocks(sequence, allowed_edges) -> list:
    """Split an edge sequence into maximal contiguous blocks, keeping only edges in `allowed_edges`."""
    blocks, cur = [], []
    for e in sequence:
        if e not in allowed_edges:
            if cur:
                blocks.append(tuple(cur))
            cur = []
            continue
        if cur and cur[-1][1] != e[0]:
            blocks.append(tuple(cur))
            cur = []
        cur.append(e)
    if cur:
        blocks.append(tuple(cur))
    return blocks


# --------------------------------------------------------------------------------------------------
# Main class
# --------------------------------------------------------------------------------------------------

class GivenWeightsSafety:
    """
    **Experimental.** Safe paths for a path-finding ILP **X** with $k$ $s$-$t$ paths and integer
    weights $w_i \\in \\{0, \\dots, t\\}$ whose objective depends only on the explained flow
    $\\phi_e = \\sum_{i: e \\in P_i} w_i$. Two instances of X are supported:

    - `model="lae"`: [k-Least Absolute Errors](k-least-absolute-errors.md) (`kLeastAbsErrors`), and
    - `model="fd"`: exact [k-Flow Decomposition](k-flow-decomposition.md) (`kFlowDecomp`).

    Both on **DAGs only** (cyclic graphs are out of scope), with edge flows, `weight_type=int` for X,
    and subpath constraints with full coverage (subset constraints and partial coverage are out of
    scope).

    **Relaxation $R_{agg}$** (one integer flow per power of two, SEA 2024's MFDW class-flow model).
    Let $L = \\lceil \\log_2(t+1) \\rceil$. Variables $y_{e,j} \\in \\mathbb{N}$ ($j = 0..L-1$) on the edges
    of the stDAG, with flow conservation and value $\\mathrm{val}(y_j) \\le k$ for every class, and
    $\\phi_e = \\sum_j 2^j y_{e,j}$. X's objective becomes a **constraint** with a bound $U \\ge OPT_X$:
    $\\sum_e c_e |f_e - \\phi_e| \\le U$ (LAE) or $\\phi_e = f_e$ (FD). Valid strengthenings:
    $y_{e,j} \\le \\min(k, \\lfloor (f_e + U/c_e)/2^j \\rfloor)$ (LAE) and $\\min(k, \\lfloor f_e/2^j\\rfloor)$ (FD).
    A subpath constraint $R_c$ becomes: binaries $z_{c,j}$, $y_{e,j} \\ge z_{c,j}$ for $e \\in R_c$, and
    $\\sum_j z_{c,j} \\ge 1$.

    **Soundness.** Every optimal X-solution maps into $R_{agg}$: path $i$ puts one unit into class
    $j$ for every 1-bit $j$ of $w_i$ (weights above $t$ never occur in optimal solutions, up to paths
    without counted edges, whose weight can be clamped to $t$). A subpath constraint covered by a
    positive-weight path $P_i$ satisfies the $z$-rows for any 1-bit of $w_i$. Hence, if $P$ lies inside
    a unit path of **every** decomposition of **every** $R_{agg}$ solution, then $P$ lies inside a
    positive-weight path of every optimal X-solution. Using $OPT(R_{agg})$ instead of $U$ would be
    **unsound**. The subpath-constraint semantics assumed is "covered by a path of positive weight";
    flowpaths `main` also accepts zero-weight coverage (known bug), see
    [`enforce_positive_weight_subpath_coverage`](#enforce_positive_weight_subpath_coverage).

    **Avoidance test.** For $P = (e_1..e_\\ell)$, some unit-path decomposition of $y_j$ avoids $P$ iff
    $\\mathrm{excess}_j(P) = y_{e_1,j} - \\sum_i (\\mathrm{out}_j(u_i) - y_{e_{i+1},j}) \\le 0$ (route units
    locally along $P$, see `notes/03`). Classes decompose independently, so some $R_{agg}$ solution
    avoids $P$ iff some solution has $\\mathrm{excess}_j(P) \\le 0$ for all $j$. A group test (btad640) adds
    binaries $\\gamma_P$ and rows $\\mathrm{excess}_j(P) \\le M_j(1 - \\gamma_P)$, with $\\sum \\gamma_P \\ge 1$:
    infeasible $\\Rightarrow$ all tested $P$ are safe; otherwise every tested $P$ with all
    $\\mathrm{excess}_j \\le 0$ in the returned solution is unsafe (all of them are read off).

    **Search.** TopDown (btad640, Alg. 2) from a trimming core: the positive-weight paths of the
    heuristic X-solution that defines $U$ (LAE), or of the greedy FD if it has at most $k$ paths, or the
    unit paths of a first $R_{agg}$ solve. Candidates are first resolved by pre-checks that are provably
    safe (FD-safe paths for exact FD without ignored edges; path-cover safe sequences w.r.t. the edges
    that every solution must cover: $T(U) = \\{e : c_e f_e > U\\}$ for LAE, positive-flow edges for FD, and
    the edges of subpath constraints; the contiguous parts of the subpath constraints themselves), then
    by a pool of all $R_{agg}$ solutions found so far, and only then by group tests. A total time budget
    is respected; candidates not proven safe when it runs out are dropped, which is sound.

    Parameters
    ----------
    - `G: nx.DiGraph`

        The input DAG (node names must be strings, as everywhere in flowpaths).

    - `flow_attr: str`

        The edge attribute holding the flow values.

    - `k: int`

        The number of paths of X.

    - `model: str`, optional

        `"lae"` (default) or `"fd"`.

    - `U: float`, optional

        LAE only: an upper bound $U \\ge OPT_X$. If `None`, it is computed as the error of the best
        heuristic solution: the greedy (max-bottleneck) decomposition truncated to its $k$ heaviest paths,
        with the weights re-fitted by a tiny ILP (and, optionally, the same on a min-error-corrected flow).
        This is allowed only if the heuristic solution satisfies the subpath constraints with positive
        weights; otherwise `U` must be given.

    - `t: int`, optional

        Upper bound on the path weights. Default: the maximum flow value on counted edges (rounded up).

    - `error_scaling: dict`, optional

        LAE error scaling factors $c_e \\in [0,1]$ (missing edges have factor 1; factor 0 = ignored).

    - `elements_to_ignore: list`, optional

        Edges whose flow is not explained (no error, no equality).

    - `subpath_constraints: list`, optional

        List of subpath constraints (lists of edges); each must lie inside some positive-weight path.

    - `solver_options: dict`, optional

        Passed to [`SolverWrapper`](solver-wrapper.md) (HiGHS by default; `{"external_solver": "gurobi"}`
        for Gurobi). The time limit of each call is set from the remaining `time_budget`.

    - `time_budget: float`, optional

        Total wall-clock budget in seconds for `compute()` (default 60).

    - `group_test: str`, optional

        `"first"` (default): stop each group test at the first feasible solution
        (`Σγ ≥ 1` as a feasibility question). `"max"`: btad640's original, maximise Σγ to optimality.

    - `optimization_options: dict`, optional

        Research knobs: `"use_solution_pool"` (True), `"use_prechecks"` (True),
        `"heuristics"` (`["greedy", "min_error_flow_greedy"]`), `"refit_heuristic_weights"` (True),
        `"compute_lower_bound"` (False; LAE: minimise the error over $R_{agg}$, a lower bound on $OPT_X$),
        `"given_weights_safety_strategy"` (`"topdown"`, `"bottomup"` or `"bidirectional"`; see `_StaircaseSearch`).

    Use `compute()` to get the maximal safe paths (edge lists with the node names of `G`), `stats` for
    statistics, and `get_x_model(...)` / `get_optimization_options(...)` to hand the result over to X.
    """

    default_heuristics = ["greedy", "min_error_flow_greedy"]

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        k: int,
        model: str = "lae",
        U: float = None,
        t: int = None,
        error_scaling: dict = {},
        elements_to_ignore: list = [],
        subpath_constraints: list = [],
        solver_options: dict = {},
        time_budget: float = 60.0,
        group_test: str = "first",
        optimization_options: dict = None,
    ):
        utils.logger.info(f"{__name__}: START initializing with graph id = {utils.fpid(G)}, k = {k}, model = {model}")
        if model not in ("lae", "fd"):
            utils.logger.error(f"{__name__}: model must be 'lae' or 'fd', not {model}")
            raise ValueError(f"model must be 'lae' or 'fd', not {model}")
        if not isinstance(k, int) or k <= 0:
            utils.logger.error(f"{__name__}: k must be a positive integer, not {k}")
            raise ValueError(f"k must be a positive integer, not {k}")
        if not nx.is_directed_acyclic_graph(G):
            utils.logger.error(f"{__name__}: only DAGs are supported (cyclic graphs are out of scope)")
            raise ValueError("GivenWeightsSafety supports only DAGs (cyclic graphs are out of scope)")
        if group_test not in ("first", "max"):
            utils.logger.error(f"{__name__}: group_test must be 'first' or 'max', not {group_test}")
            raise ValueError(f"group_test must be 'first' or 'max', not {group_test}")
        if G.number_of_edges() == 0:
            raise ValueError("The input graph G has no edges.")

        self.G = G
        self.flow_attr = flow_attr
        self.k = k
        self.model = model
        self.time_budget = float(time_budget)
        self.group_test = group_test
        self.solution_limit = 1 if group_test == "first" else None
        self.solver_options = dict(solver_options or {})
        self.optimization_options = dict(optimization_options or {})
        self.use_solution_pool = self.optimization_options.get("use_solution_pool", True)
        self.use_prechecks = self.optimization_options.get("use_prechecks", True)
        self.strategy = self.optimization_options.get("given_weights_safety_strategy", "topdown")
        self.heuristics = self.optimization_options.get("heuristics", GivenWeightsSafety.default_heuristics)
        self.refit = self.optimization_options.get("refit_heuristic_weights", True)
        self.compute_lower_bound = self.optimization_options.get("compute_lower_bound", False)

        self.D = stdag.stDAG(G)
        self.base_edges = list(G.edges())
        self.base_edge_set = set(self.base_edges)
        self.st_edges = list(self.D.edges())
        self.edge_pos = {e: i for i, e in enumerate(self.st_edges)}
        self.nodes = list(self.D.nodes())
        self.node_pos = {v: i for i, v in enumerate(self.nodes)}
        self.out_incidence = np.zeros((len(self.st_edges), len(self.nodes)), dtype=np.int64)
        for e, i in self.edge_pos.items():
            self.out_incidence[i, self.node_pos[e[0]]] = 1

        for e in elements_to_ignore:
            if not (isinstance(e, tuple) and len(e) == 2 and G.has_edge(*e)):
                utils.logger.error(f"{__name__}: elements_to_ignore must contain edges of G, got {e}")
                raise ValueError(f"elements_to_ignore must contain edges of G, got {e}")
        for e, c in error_scaling.items():
            if c < 0 or c > 1:
                utils.logger.error(f"{__name__}: error scaling of {e} must be in [0,1]")
                raise ValueError(f"error scaling of {e} must be in [0,1]")
        self.elements_to_ignore = list(elements_to_ignore)
        self.error_scaling = dict(error_scaling)
        self.ignored = set(elements_to_ignore)
        if model == "lae":
            self.ignored |= {e for e, c in error_scaling.items() if c == 0}
        self.counted_edges = [e for e in self.base_edges if e not in self.ignored]
        self.f = {}
        for e in self.counted_edges:
            if flow_attr not in G.edges[e]:
                utils.logger.error(f"{__name__}: edge {e} has no attribute {flow_attr}")
                raise ValueError(f"edge {e} has no attribute {flow_attr}")
            val = G.edges[e][flow_attr]
            if val < 0:
                raise ValueError(f"edge {e} has negative flow {val}")
            self.f[e] = val
        self.c = {e: float(error_scaling.get(e, 1)) for e in self.counted_edges}
        if model == "fd":
            for e, val in self.f.items():
                if abs(val - round(val)) > 1e-9:
                    utils.logger.error(f"{__name__}: exact FD with integer weights needs integer flows (edge {e}: {val})")
                    raise ValueError(f"exact FD with integer weights needs integer flows (edge {e}: {val})")
            self.f = {e: int(round(val)) for e, val in self.f.items()}

        # subpath constraints
        self.subpath_constraints = []
        for R in subpath_constraints:
            R = [tuple(e) for e in R]
            if len(R) == 0 or not all(G.has_edge(*e) for e in R):
                utils.logger.error(f"{__name__}: invalid subpath constraint {R}")
                raise ValueError(f"invalid subpath constraint {R}")
            self.subpath_constraints.append(R)

        # weight bound t and number of classes L
        max_f = max(self.f.values()) if self.f else 1
        default_t = max(1, int(math.ceil(max_f - 1e-9)))
        self.t = default_t if t is None else int(t)
        if self.t < 1:
            raise ValueError("t must be >= 1")
        self.L = self.t.bit_length()  # = ceil(log2(t+1))

        self.U_given = U
        self.U = None
        self._heuristic_best = None
        self.U_rhs = None
        self.heuristic_solution = None
        self.safe_paths = None
        self.stats = {}
        self._pool = []
        utils.logger.info(f"{__name__}: END initializing, t = {self.t}, L = {self.L}")

    # ------------------------------------------------------------------ helpers
    def _excess_coefficients(self, P):
        coef = [(P[0], 1)]
        for i in range(1, len(P)):
            u = P[i][0]
            nxt = P[i]
            for w in self.D.successors(u):
                if (u, w) != nxt:
                    coef.append(((u, w), -1))
        return coef

    def _y_upper_bounds(self):
        ub = {}
        for e in self.st_edges:
            if e in self.f:
                if self.model == "fd":
                    cap = self.f[e]
                else:
                    cap = self.f[e] + self.U_rhs / self.c[e]
                ub[e] = [int(min(self.k, math.floor(cap / (2 ** j) + 1e-9))) for j in range(self.L)]
            else:
                ub[e] = [self.k] * self.L
        return ub

    def _verify_class_flow(self, Y: np.ndarray) -> bool:
        """Exact check of all R_agg constraints on an integer matrix Y."""
        D = self.D
        if (Y < 0).any():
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
        if self.model == "fd":
            for e in self.counted_edges:
                if phi[self.edge_pos[e]] != self.f[e]:
                    return False
        else:
            err = sum(self.c[e] * abs(self.f[e] - phi[self.edge_pos[e]]) for e in self.counted_edges)
            if err > self.U_rhs + 1e-6:
                return False
        for R in self.subpath_constraints:
            if not any(all(Y[j, self.edge_pos[e]] >= 1 for e in R) for j in range(self.L)):
                return False
        return True

    def _embed(self, paths_edges, weights) -> np.ndarray:
        """The map pi: path i puts one unit into class j for every 1-bit j of w_i."""
        Y = np.zeros((self.L, len(self.st_edges)), dtype=np.int64)
        for P, w in zip(paths_edges, weights):
            w = int(w)
            if w <= 0 or len(P) == 0:
                continue
            if w > self.t:
                raise ValueError(f"weight {w} > t = {self.t}")
            st_path = [(self.D.source, P[0][0])] + list(P) + [(P[-1][1], self.D.sink)]
            for j in range(self.L):
                if (w >> j) & 1:
                    for e in st_path:
                        Y[j, self.edge_pos[e]] += 1
        return Y

    def _unit_paths(self, sol: _ClassFlowSolution) -> list:
        """Decompose every class of `sol` into unit s-t paths; return the distinct ones (base edges)."""
        D = self.D
        paths = []
        seen = set()
        for j in range(self.L):
            rem = {e: int(sol.Y[j, i]) for e, i in self.edge_pos.items() if sol.Y[j, i] > 0}
            while True:
                starts = [(D.source, v) for v in D.successors(D.source) if rem.get((D.source, v), 0) > 0]
                if not starts:
                    break
                e = max(starts, key=lambda x: rem[x])
                path = []
                while True:
                    rem[e] -= 1
                    path.append(e)
                    if e[1] == D.sink:
                        break
                    outs = [(e[1], w) for w in D.successors(e[1]) if rem.get((e[1], w), 0) > 0]
                    if not outs:
                        utils.logger.error(f"{__name__}: class flow is not conserved; cannot decompose")
                        raise Exception("class flow is not conserved; cannot decompose")
                    e = max(outs, key=lambda x: rem[x])
                base = tuple(x for x in path if x in self.base_edge_set)
                if base and base not in seen:
                    seen.add(base)
                    paths.append(base)
        return paths

    def _lae_error_edges(self, paths_edges, weights) -> float:
        phi = defaultdict(float)
        for P, w in zip(paths_edges, weights):
            for e in P:
                phi[e] += w
        return sum(self.c[e] * abs(self.f[e] - phi[e]) for e in self.counted_edges)

    def _covers_constraints(self, paths_edges, weights) -> bool:
        for R in self.subpath_constraints:
            if not any(w >= 1 and self._sequence_in_path(R, P) for P, w in zip(paths_edges, weights)):
                return False
        return True

    @staticmethod
    def _sequence_in_path(R, P) -> bool:
        """R (list of edges, possibly with gaps) appears in P in this order."""
        pos = {e: i for i, e in enumerate(P)}
        last = -1
        for e in R:
            if e not in pos or pos[e] <= last:
                return False
            last = pos[e]
        return True

    # ------------------------------------------------------------------ heuristics for U (LAE)
    def _greedy_paths(self, flow: dict) -> list:
        """Max-bottleneck greedy on an arbitrary non-negative edge flow of the base DAG. Returns [(edges, bottleneck)]."""
        G = self.G
        topo = list(nx.topological_sort(G))
        res = dict(flow)
        out = []
        for _ in range(len(self.base_edges) + 1):
            best = {}
            pred = {}
            for v in topo:
                if G.in_degree(v) == 0:
                    best[v] = float("inf")
                    continue
                b = 0.0
                for u in G.predecessors(v):
                    val = min(best.get(u, 0.0), res[(u, v)])
                    if val > b:
                        b = val
                        pred[v] = u
                best[v] = b
            sinks = [v for v in topo if G.out_degree(v) == 0 and G.in_degree(v) > 0]
            if not sinks:
                break
            tnode = max(sinks, key=lambda v: best[v])
            bott = best[tnode]
            if bott <= 1e-9 or bott == float("inf"):
                break
            nodes = [tnode]
            while G.in_degree(nodes[-1]) > 0:
                nodes.append(pred[nodes[-1]])
            nodes.reverse()
            P = nodes_to_edges(nodes)
            for e in P:
                res[e] -= bott
            out.append((P, bott))
        return out

    def _refit_weights(self, paths_edges, init_weights):
        """Tiny ILP: best integer weights in [0, t] for fixed paths (positive coverage of constraints)."""
        S = sw.SolverWrapper(**{**self.solver_options, "time_limit": 10})
        n = len(paths_edges)
        w = S.add_variables(list(range(n)), name_prefix="rw", lb=0, ub=self.t, var_type="integer")
        through = defaultdict(list)
        for i, P in enumerate(paths_edges):
            for e in P:
                through[e].append(i)
        err = S.add_variables(self.counted_edges, name_prefix="re", lb=0,
                              ub={e: self.f[e] + n * self.t for e in self.counted_edges}, var_type="continuous")
        for e in self.counted_edges:
            if through[e]:
                phi = S.quicksum(w[i] for i in through[e])
                S.add_constraint(err[e] + phi >= self.f[e], name=f"rfa_{e}")
                S.add_constraint(err[e] - phi >= -self.f[e], name=f"rfb_{e}")
            else:
                S.add_constraint(err[e] >= self.f[e], name=f"rfc_{e}")
        if self.subpath_constraints:
            pos = S.add_variables(list(range(n)), name_prefix="rp", lb=0, ub=1, var_type="binary")
            for i in range(n):
                S.add_constraint(w[i] - pos[i] >= 0, name=f"rpos_{i}")
            for c, R in enumerate(self.subpath_constraints):
                cov = [i for i, P in enumerate(paths_edges) if self._sequence_in_path(R, P)]
                if not cov:
                    return None
                S.add_constraint(S.quicksum(pos[i] for i in cov) >= 1, name=f"rcov_{c}")
        S.set_objective(S.quicksum(self.c[e] * err[e] for e in self.counted_edges), sense="minimize")
        S.optimize()
        if not _has_solution(S):
            return None
        vals = S.get_values(w)
        return [int(round(vals[i])) for i in range(n)]

    def _heuristic_candidates(self):
        """Yield (name, flow dict) pairs whose greedy decompositions are heuristic X-solutions."""
        base_flow = {}
        for e in self.base_edges:
            base_flow[e] = float(self.f[e]) if e in self.f else float(self.t)
        for h in self.heuristics:
            if h == "greedy":
                yield "greedy", base_flow
            elif h == "min_error_flow_greedy":
                try:
                    from flowpaths.minerrorflow import MinErrorFlow
                    mef = MinErrorFlow(self.G, flow_attr=self.flow_attr, weight_type=int,
                                       elements_to_ignore=self.elements_to_ignore,
                                       error_scaling=self.error_scaling,
                                       solver_options={**self.solver_options, "time_limit": 10})
                    mef.solve()
                    if not mef.is_solved():
                        continue
                    CG = mef.get_corrected_graph()
                    flow = {}
                    for e in self.base_edges:
                        val = CG.edges[e].get(self.flow_attr, None)
                        flow[e] = float(val) if val is not None else float(self.t)
                    yield "min_error_flow_greedy", flow
                except Exception as exc:  # heuristic only
                    utils.logger.warning(f"{__name__}: min-error-flow heuristic failed: {exc}")
            else:
                raise ValueError(f"unknown heuristic {h}")

    def _compute_heuristic_solution(self):
        best = None
        tried = {}
        for name, flow in self._heuristic_candidates():
            decomposition = self._greedy_paths(flow)
            decomposition.sort(key=lambda pw: -pw[1])
            decomposition = decomposition[: self.k]
            paths = [P for P, _ in decomposition]
            weights = [int(min(self.t, max(0, round(b)))) for _, b in decomposition]
            options = []
            if self._covers_constraints(paths, weights):
                options.append((name, weights))
            if self.refit and paths:
                rw = self._refit_weights(paths, weights)
                if rw is not None and self._covers_constraints(paths, rw):
                    options.append((name + "+refit", rw))
            for oname, ws in options:
                err = self._lae_error_edges(paths, ws)
                tried[oname] = err
                if best is None or err < best[0] - 1e-12:
                    best = (err, oname, paths, ws)
        self.stats["heuristic_errors"] = tried
        return best

    # ------------------------------------------------------------------ upper bound only
    def compute_upper_bound(self) -> float:
        """
        LAE: compute $U$ (from the heuristics, or take the given one) and $T(U)$, without building the
        relaxation; FD: $U = 0$ and the positive-flow edges. Returns $U$. Idempotent.
        """
        if self.U is not None:
            return self.U
        st = self.stats
        self._heuristic_best = None
        if self.model == "lae":
            t0 = time.perf_counter()
            if self.U_given is None:
                heur = self._compute_heuristic_solution()
                if heur is None:
                    utils.logger.error(f"{__name__}: no heuristic solution satisfies the subpath constraints; pass U explicitly")
                    raise ValueError("No heuristic solution satisfies the subpath constraints (with positive weights); pass U explicitly.")
                self.U = heur[0]
                st["U_source"] = heur[1]
                self.heuristic_solution = (heur[2], heur[3])
                self._heuristic_best = heur
            else:
                self.U = float(self.U_given)
                st["U_source"] = "given"
            st["heuristic_time"] = time.perf_counter() - t0
            self.U_rhs = self.U + 1e-6 * max(1.0, abs(self.U))
            st["U"] = self.U
            self.trusted_X = sorted(e for e in self.counted_edges if self.c[e] * self.f[e] > self.U)
        else:
            self.U = 0.0
            self.U_rhs = 0.0
            self.trusted_X = sorted(e for e in self.counted_edges if self.f[e] > 0)
        st["num_trusted_edges"] = len(self.trusted_X)
        return self.U

    # ------------------------------------------------------------------ main entry point
    def compute(self) -> list:
        """
        Compute the maximal safe paths (within the time budget).

        Returns
        -------
        - `list` of safe paths, each a list of edges `(u, v)` of `G`. Every returned path lies inside a
          positive-weight path of every optimal solution of X (under the stated assumptions).
        """
        t_start = time.perf_counter()
        deadline = t_start + self.time_budget
        st = self.stats
        st.update(dict(model=self.model, k=self.k, t=self.t, L=self.L, group_test=self.group_test,
                       ilp_calls=0, ilp_time=0.0, infeasible_calls=0, levels=0, candidates_generated=0,
                       candidates_tested=0, resolved_by_precheck=0, resolved_by_pool=0,
                       timed_out=False, R_infeasible=False))

        # 1) U and the heuristic X-solution (LAE)
        self.compute_upper_bound()
        heur = self._heuristic_best
        self.y_ub = self._y_upper_bounds()

        # 2) trusted edges and pre-check blocks
        t0 = time.perf_counter()
        if self.model == "lae":
            trusted_R = {e for e in self.counted_edges if self.c[e] * self.f[e] > self.U_rhs}
        else:
            trusted_R = set(self.trusted_X)
        constraint_edges = {e for R in self.subpath_constraints for e in R}
        trusted_R |= constraint_edges
        blocks = []
        if self.use_prechecks and trusted_R:
            seqs = safetypathcoverscycles.maximal_safe_sequences_via_dominators(G=self.D, X=trusted_R)
            for S_ in seqs:
                blocks += _contiguous_blocks(S_, self.base_edge_set)
        for R in self.subpath_constraints:
            blocks += _contiguous_blocks(R, self.base_edge_set)
        self.fd_precheck = (self.model == "fd" and len(self.ignored) == 0 and utils.check_flow_conservation(self.G, self.flow_attr))
        if self.use_prechecks and self.fd_precheck:
            import flowpaths.utils.safetyflowdecomp as sfd
            blocks += [tuple(P) for P in sfd.compute_flow_decomp_safe_paths(G=self.G, flow_attr=self.flow_attr)]
        self.precheck_blocks = _maximal_paths(blocks)
        st["num_precheck_blocks"] = len(self.precheck_blocks)
        st["precheck_time"] = time.perf_counter() - t0

        out_f = defaultdict(int)
        for (u, _v), val in self.f.items():
            out_f[u] += val

        def known_safe(P):
            if not self.use_prechecks:
                return False
            if self.fd_precheck and path_excess(P, self.f, out_f) > 0:
                return True
            return any(is_subpath(P, B) for B in self.precheck_blocks)

        # 3) the relaxation
        relax = _ClassFlowRelaxation(self)
        st["build_time"] = relax.build_time
        self._relaxation = relax

        # 4) trimming core and pool seed
        pool = []
        core = None
        if heur is not None:
            paths, ws = heur[2], heur[3]
            Y = self._embed(paths, ws)
            if not self._verify_class_flow(Y):
                utils.logger.error(f"{__name__}: heuristic solution is not an R_agg solution (bug)")
                raise Exception("heuristic solution is not an R_agg solution")
            pool.append(_ClassFlowSolution(Y, self.out_incidence, source="heuristic"))
            core = [tuple(P) for P, w in zip(paths, ws) if w > 0 and len(P) > 0]
            st["core_source"] = "heuristic"
        elif self.model == "fd":
            D = self.D
            (gpaths, gweights) = D.decompose_using_max_bottleneck(self.flow_attr) if self.fd_precheck else ([], [])
            gpaths_e = [tuple(nodes_to_edges(P)) for P in gpaths]
            gweights = [int(round(w)) for w in gweights]
            if gpaths and len(gpaths) <= self.k and all(1 <= w <= self.t for w in gweights) and self._covers_constraints(gpaths_e, gweights):
                Y = self._embed(gpaths_e, gweights)
                if self._verify_class_flow(Y):
                    pool.append(_ClassFlowSolution(Y, self.out_incidence, source="greedy"))
                    core = gpaths_e
                    st["core_source"] = "greedy"
        if core is None:
            now = time.perf_counter()
            status, sol, elapsed = relax.solve_any(max(0.01, deadline - now))
            st["ilp_calls"] += 1
            st["ilp_time"] += elapsed
            if status in _INFEASIBLE_STATUSES:
                st["R_infeasible"] = True
                utils.logger.warning(f"{__name__}: R_agg is infeasible; X has no feasible solution (with these k, U, t)")
                self.safe_paths = [list(B) for B in self.precheck_blocks]
                st["total_time"] = time.perf_counter() - t_start
                self._finish_stats()
                return self.safe_paths
            if sol is None:
                st["timed_out"] = True
                self.safe_paths = [list(B) for B in self.precheck_blocks]
                st["total_time"] = time.perf_counter() - t_start
                self._finish_stats()
                return self.safe_paths
            pool.append(sol)
            core = self._unit_paths(sol)
            st["core_source"] = "R_solve"
        st["core_size"] = len(core)
        st["core_total_length"] = sum(len(P) for P in core)

        if self.model == "lae" and self.compute_lower_bound:
            now = time.perf_counter()
            status, lb, elapsed = relax.solve_min_error(max(0.01, deadline - now))
            st["lower_bound"] = lb
            st["lower_bound_status"] = status
            st["lower_bound_time"] = elapsed

        # 5) the search (TopDown by default)
        t0 = time.perf_counter()
        engine = make_safe_path_search(self.strategy, core, relax, known_safe, deadline, self.solution_limit, pool, st,
                                       use_pool=self.use_solution_pool)
        found = engine.run()
        st["strategy"] = self.strategy
        st["search_time"] = time.perf_counter() - t0
        st["timed_out"] = engine.timed_out
        self._pool = pool
        st["pool_size"] = len(pool)

        # 6) output: maximal paths among the proven ones and the pre-check blocks
        self.safe_paths = [list(P) for P in _maximal_paths(list(found) + list(self.precheck_blocks))]
        st["total_time"] = time.perf_counter() - t_start
        self._finish_stats()
        utils.logger.info(f"{__name__}: computed {len(self.safe_paths)} safe paths in {st['total_time']:.3f}s with {st['ilp_calls']} ILP calls")
        return self.safe_paths

    def _finish_stats(self):
        st = self.stats
        sp = self.safe_paths or []
        st["num_safe_paths"] = len(sp)
        st["safe_paths_total_length"] = sum(len(P) for P in sp)
        st["safe_paths_max_length"] = max((len(P) for P in sp), default=0)
        pre = self.precheck_blocks if hasattr(self, "precheck_blocks") else []
        st["precheck_total_length"] = sum(len(P) for P in pre)
        st["covered_edges"] = len({e for P in sp for e in P})

    # ------------------------------------------------------------------ hand-over to X
    def get_safe_paths(self) -> list:
        """The maximal safe paths (calls `compute()` if needed)."""
        if self.safe_paths is None:
            self.compute()
        return [list(P) for P in self.safe_paths]

    def get_trusted_edges(self) -> list:
        """LAE: $T(U) = \\{e : c_e f_e > U\\}$; FD: the positive-flow counted edges (computes $U$ if needed)."""
        self.compute_upper_bound()
        return list(self.trusted_X)

    def get_optimization_options(self, base_optimization_options: dict = None, use_safe_paths: bool = True) -> dict:
        """
        Optimization options for X: `external_safe_paths` = the safe paths. For `model="fd"`, `kFlowDecomp`
        would overwrite `external_safe_paths` with its FD-safe paths, so these are merged in here and
        `optimize_with_flow_safe_paths` is set to `False`.
        """
        opts = dict(base_optimization_options or {})
        safe = self.get_safe_paths() if use_safe_paths else []
        if self.model == "fd":
            extra = []
            if len(self.elements_to_ignore) == 0 and utils.check_flow_conservation(self.G, self.flow_attr) \
                    and opts.get("optimize_with_flow_safe_paths", True):
                import flowpaths.utils.safetyflowdecomp as sfd
                extra = sfd.compute_flow_decomp_safe_paths(G=self.G, flow_attr=self.flow_attr)
            merged = [list(P) for P in _maximal_paths([tuple(P) for P in safe] + [tuple(P) for P in extra])]
            opts["external_safe_paths"] = merged
            opts["optimize_with_flow_safe_paths"] = False
        else:
            opts["external_safe_paths"] = safe
        return opts

    def get_x_model(
        self,
        optimization_options: dict = None,
        solver_options: dict = None,
        use_safe_paths: bool = True,
        use_trusted_edges: bool = True,
        enforce_positive_coverage: bool = True,
    ):
        """
        Build X (`kLeastAbsErrors` or `kFlowDecomp`, `weight_type=int`) with the hand-over applied:
        `external_safe_paths` (if `use_safe_paths`), and for LAE `trusted_edges_for_safety = T(U)`
        (if `use_trusted_edges`). With subpath constraints, `enforce_positive_weight_subpath_coverage` is
        applied (if `enforce_positive_coverage`), so that X's semantics match the one assumed here.
        """
        import flowpaths as fp
        opts = self.get_optimization_options(optimization_options, use_safe_paths=use_safe_paths)
        if not use_safe_paths:
            opts.pop("external_safe_paths", None)
        sopts = dict(self.solver_options if solver_options is None else solver_options)
        if self.model == "lae":
            m = fp.kLeastAbsErrors(
                self.G, flow_attr=self.flow_attr, k=self.k, weight_type=int,
                subpath_constraints=[list(R) for R in self.subpath_constraints],
                elements_to_ignore=list(self.elements_to_ignore), error_scaling=dict(self.error_scaling),
                optimization_options=opts, solver_options=sopts,
                trusted_edges_for_safety=self.get_trusted_edges() if use_trusted_edges else None,
            )
        else:
            m = fp.kFlowDecomp(
                self.G, flow_attr=self.flow_attr, k=self.k, weight_type=int,
                subpath_constraints=[list(R) for R in self.subpath_constraints],
                elements_to_ignore=list(self.elements_to_ignore),
                optimization_options=opts, solver_options=sopts,
            )
        if enforce_positive_coverage:
            enforce_positive_weight_subpath_coverage(m)
        return m


# --------------------------------------------------------------------------------------------------
# Reference: btad640 run directly on X's ILP (k-LAE), to measure the maximal X-safety
# --------------------------------------------------------------------------------------------------

class XSafetyReferenceLAE:
    """
    **Experimental reference (slow).** btad640's TopDown with group tests run directly on the
    `kLeastAbsErrors` ILP with the objective turned into the constraint `objective <= OPT` (OPT must be
    the exact optimum). A candidate $P$ is avoided in a solution if no path of **positive weight**
    contains it: rows $w_i + W \\sum_{e \\in P} x_{e,i} + W \\gamma_P \\le W(|P|+1)$ for every layer $i$.
    This gives the maximal X-safe paths (safe for all optimal solutions), used as ground truth for how
    much the relaxation loses. The trimming core is the positive-weight paths of an optimal solution.

    `model_kwargs` are passed to `kLeastAbsErrors` (together with `weight_type=int`); the model must not
    use fixings that remove optimal solutions other than by permuting layers (the flowpaths safety
    fixings and symmetry breaking only permute layers, so they are allowed).
    """

    def __init__(self, G, flow_attr, k, opt_value, opt_paths, opt_weights, model_kwargs=None,
                 solver_options=None, time_budget=60.0, group_test="first"):
        self.G = G
        self.flow_attr = flow_attr
        self.k = k
        self.opt_value = float(opt_value)
        self.core = [tuple(nodes_to_edges(P)) for P, w in zip(opt_paths, opt_weights) if w > 0 and len(P) > 1]
        self.model_kwargs = dict(model_kwargs or {})
        self.solver_options = dict(solver_options or {})
        self.time_budget = float(time_budget)
        self.solution_limit = 1 if group_test == "first" else None
        self.stats = {}
        self.safe_paths = None

    # oracle interface -------------------------------------------------------------------------
    def register_core(self, core):
        self.core_list = core

    def avoided_batch(self, sol, reps):
        paths = sol  # list of positive-weight paths (edge tuples)
        out = np.zeros(len(reps), dtype=bool)
        for pos, (ci, l, r) in enumerate(reps):
            P = self.core_list[ci][l:r]
            out[pos] = not any(is_subpath(P, Q) for Q in paths)
        return out

    def group_test(self, candidates, time_limit, solution_limit):
        m = self.model
        S = m.solver
        r0, c0 = _num_rows_cols(S)
        self.block += 1
        b = self.block
        W = m.w_max
        n = len(candidates)
        gamma = S.add_variables(list(range(n)), name_prefix=f"xgw{b}x", lb=0, ub=1, var_type="binary")
        for p, P in enumerate(candidates):
            for i in range(m.k):
                S.add_constraint(
                    m.path_weights_vars[i] + W * S.quicksum(m.edge_vars[(u, v, i)] for (u, v) in P) + W * gamma[p]
                    <= W * (len(P) + 1),
                    name=f"xgwt{b}_p={p}_i={i}",
                )
        S.add_constraint(S.quicksum(gamma[p] for p in range(n)) >= 1, name=f"xgwsum{b}")
        S.set_objective(S.quicksum(gamma[p] for p in range(n)), sense="maximize")
        _set_time_limit(S, time_limit)
        _set_solution_limit(S, solution_limit)
        t0 = time.perf_counter()
        S.optimize()
        elapsed = time.perf_counter() - t0
        raw = S.get_model_status()
        sol = None
        if raw in _INFEASIBLE_STATUSES:
            status = "infeasible"
        elif _has_solution(S):
            status = "feasible"
            xv = S.get_values(m.edge_vars)
            wv = S.get_values(m.path_weights_vars)
            sol = []
            for i in range(m.k):
                if round(wv[i]) <= 0:
                    continue
                edges = [(u, v) for (u, v) in m.G.edges() if round(xv[(u, v, i)]) == 1]
                sol.append(tuple(e for e in self._order_path(edges) if e in self.base_edge_set))
        else:
            status = "unknown"
        _delete_tail(S, r0, c0)
        _set_solution_limit(S, None)
        return status, sol, elapsed

    @staticmethod
    def _order_path(edges):
        nxt = {u: (u, v) for (u, v) in edges}
        heads = {v for (_u, v) in edges}
        start = [u for (u, _v) in edges if u not in heads]
        if not start:
            return []
        out = []
        u = start[0]
        while u in nxt:
            out.append(nxt[u])
            u = nxt[u][1]
        return out

    def compute(self):
        import flowpaths as fp
        t_start = time.perf_counter()
        deadline = t_start + self.time_budget
        st = self.stats
        st.update(dict(ilp_calls=0, ilp_time=0.0, infeasible_calls=0, levels=0, candidates_generated=0,
                       candidates_tested=0, resolved_by_precheck=0, resolved_by_pool=0, timed_out=False))
        self.base_edge_set = set(self.G.edges())
        t0 = time.perf_counter()
        kwargs = dict(self.model_kwargs)
        self.model = fp.kLeastAbsErrors(self.G, flow_attr=self.flow_attr, k=self.k, weight_type=int,
                                        solver_options=self.solver_options, **kwargs)
        enforce_positive_weight_subpath_coverage(self.model)
        m = self.model
        S = m.solver
        S.add_constraint(
            S.quicksum(m.edge_error_scaling.get(e, 1) * m.edge_errors_vars[e] for e in m.edge_indexes_basic)
            <= self.opt_value + 1e-6 * max(1.0, abs(self.opt_value)),
            name="xgw_opt_bound",
        )
        self.block = 0
        st["build_time"] = time.perf_counter() - t0
        engine = _TopDown(self.core, self, lambda P: False, deadline, self.solution_limit, [], st, use_pool=True)
        found = engine.run()
        st["timed_out"] = engine.timed_out
        self.safe_paths = [list(P) for P in _maximal_paths(list(found))]
        st["total_time"] = time.perf_counter() - t_start
        st["num_safe_paths"] = len(self.safe_paths)
        st["safe_paths_total_length"] = sum(len(P) for P in self.safe_paths)
        return self.safe_paths

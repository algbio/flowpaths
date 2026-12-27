"""
Given-weights safety: safe paths for the k-path error models with **integer** weights on DAGs, from the power-of-two
class-flow relaxation $R_{agg}$, for [`kLeastAbsErrors`](k-least-absolute-errors.md) (kind `"lae"`) and
[`kLeastSquares`](k-least-squares.md) (kind `"ls"`). The models run it with the optimization option
`optimize_with_given_weights_safety` (see `AbstractPathModelDAG._compute_given_weights_safety` and
`docs/solver-options-optimizations.md`).

**The problem X.** $k$ source-to-sink paths $P_1, \\dots, P_k$ of the model graph $D$ (the stDAG of the model, or its
unitig contraction, whose edges carry the *terms* of the edges of the original graph that they stand for) with integer
weights $w_i \\ge 0$. The objective depends on the paths only through the explained flows
$\\phi_e = \\sum_{i : e \\in P_i} w_i$ and on the set of used additional edges.

**The relaxation $R_{agg}(U)$.** Let $t \\ge 1$ be a weight bound (below) and $L = \\lceil \\log_2(t+1) \\rceil$. Integer
flows $y_j$ ($j = 0..L-1$) on $D$ with $\\mathrm{val}(y_j) \\le k$, $\\phi_e = \\sum_j 2^j y_{e,j}$, binaries $a_e \\ge
y_{e,j}/\\mathrm{ub}(y_{e,j})$ on the edges with additional-edge penalties $p_e$ (the penalty $\\lambda$ times the number of
additional edges attached to $e$), and X's objective turned into the **budget** $B(y) + \\sum_e p_e a_e \\le U$, where
$U \\ge OPT_X$ is the objective value of a feasible solution of X:

- `lae`: $B = \\sum_{\\text{terms}} c\\,\\epsilon$, $\\epsilon \\ge \\pm(f - \\phi_e)$;
- `ls`: $B = \\sum_{\\text{terms}} c\\,(f - \\phi_e)^2$ (a convex quadratic constraint, for the exact model with Gurobi),
  or, for the piecewise-linear model (HiGHS), $B = \\sum c\\,q$ with $q \\ge 0$ and $q \\ge 2a(f - \\phi_e) - a^2$ for every
  breakpoint $a$ of the term **in X's approximation**.

A subpath constraint $R$ (when every solution covers all its edges) becomes: binaries $z_{R,j}$, $y_{e,j} \\ge z_{R,j}$ for
$e \\in R$, $\\sum_j z_{R,j} \\ge 1$ (no rows when a path of weight 0 may cover it, `subpath_constraints_min_weight = 0`).
Constraints with partial coverage are dropped (dropping constraints keeps $R_{agg}$ a relaxation).

**Soundness.** It suffices that every optimal solution $\\sigma$ of X has an optimal solution $\\sigma'$ with the same
positive-weight paths whose image $\\pi(\\sigma')$ (path $i$ puts one unit into class $j$ for every 1-bit $j$ of $w_i$) is a
solution of $R_{agg}(U)$. Then, if a path $P$ lies in a unit path of every decomposition of every solution of
$R_{agg}(U)$ (*R-safe*), it lies in a positive-weight path of every optimal solution of X. Whether a class flow has a
decomposition avoiding $P$ depends only on the *excess* of $P$ in every class (the flow on its first edge minus the
flow leaving its internal nodes off $P$): $P$ is avoidable iff every excess is $\\le 0$. A group test asks $R_{agg}(U)$ for a
solution avoiding at least one of a set of candidates; if infeasible, all of them are R-safe.

- **Weight bound.** $t = \\max(1, \\lceil \\max f \\rceil, \\lceil m \\rceil)$ over the terms, where $m$ is the minimum weight of a
  path covering a subpath constraint. If $w_i > t$, then every term on $P_i$ has $\\phi \\ge w_i > t \\ge f$; lowering $w_i$
  to $t$ keeps these terms over-explained and lowers $|f - \\phi|$ on them, so the objective does not increase (also with
  the integer error variables of kLeastAbsErrors, which are $\\lceil |f - \\phi| \\rceil$ at the optimum), and the paths,
  the used additional edges and the coverage of the constraints ($t \\ge m$) do not change.
- **Budget.** In $\\pi(\\sigma')$, an additional edge used by a class is used by a positive-weight path, so
  $\\sum p_e a_e$ is at most X's penalty; lae: $\\epsilon = |f - \\phi_e|$ is at most X's error variable; ls exact: equal;
  ls piecewise-linear: $q = $ X's variable, which satisfies the same tangent rows. So the budget of $\\pi(\\sigma')$ is at
  most $OPT_X \\le U$.
- **Bounds.** $y_{e,j} \\le \\min(k, \\lfloor \\Phi_e / 2^j \\rfloor)$, where $\\Phi_e = \\min(kt, f + U/c)$ (lae),
  $\\min(kt, f + \\sqrt{U/c})$ (ls exact), $kt$ (ls piecewise-linear), minimised over the terms of $e$.
- **Known safe lists.** The model's other safe lists (safe sequences of the trusted edges, subpath constraints, external
  safe paths) hold in every optimal solution of X; they are only used as pre-checks.
- **Contraction.** The unitig contraction is exact for X, and R is built on the contracted graph with the same terms.

**Upper bound U.** The one of the objective-bound heuristics (see `utils/objectivebound.py`), shared with the trusted
edges $T(U)$. A small *restricted master* ILP (X restricted to a pool of candidate paths: the greedy heaviest paths, a
minimum path cover of the edges with positive flow and of the subpath constraints, a path through every constraint, and
later the unit paths of a solution of $R_{agg}$) can improve it. Its solutions are used only if the model itself
evaluates them as feasible (`solution_value`, the model's `_objective_bound_evaluate`: all its constraints, also the
subpath constraints not passed to $R_{agg}$, and its objective with integer errors; bug E60 of the development version
used them unchecked with partial coverage).

**Lower bound and early stop.** $OPT(R_{agg}) \\le OPT_X$ (the dual bound of the solver). If it is at least $U$,
the heuristic solution is optimal, and the model fixes its $k$ paths to the layers (X then only has to
find the weights).

**Search.** TopDown (Grigorjew et al., Bioinformatics 2024, btad640) from the positive-weight paths of the heuristic
solution (or the unit paths of a solution of $R_{agg}$), with pre-checks and a pool of solutions, within a time limit;
unproven candidates are dropped.
"""

import math
import time
from collections import defaultdict
from fractions import Fraction

import numpy as np

import flowpaths.utils as utils
import flowpaths.utils.solverwrapper as sw
from flowpaths.utils import cpsatbackend
from flowpaths.utils import graphutils

KINDS = ("lae", "ls")

# Default of the option given_weights_safety_time_limit (at most a quarter of the model's time limit is used)
DEFAULT_TIME_LIMIT = 30.0
# Fractions of the time limit for the restricted master heuristic and for the lower bound
HEURISTIC_TIME_FRACTION = 0.25
LOWER_BOUND_TIME_FRACTION = 0.25
# The default gate (optimize_with_given_weights_safety = None): on iff the plain greedy U is positive and the edges it
# trusts are at most this fraction of the edges
MAX_TRUSTED_FRACTION = 0.5
# The values of `stats["U_source"]` for which U is the value of a solution of the restricted master (below the U given
# to the engine): the model then recomputes its trusted edges T(U) with this U
HEURISTIC_U_SOURCES = ("restricted_master", "restricted_master+R_agg")

_INFEASIBLE_STATUSES = ("kInfeasible", "kUnboundedOrInfeasible")


# --------------------------------------------------------------------------------------------------
# Path helpers
# --------------------------------------------------------------------------------------------------

def is_subpath(Q, P) -> bool:
    """Whether the edge list `Q` is a contiguous subpath of the edge list `P` (the empty path is a subpath of every path)."""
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


def _path_edges(nodes) -> list:
    return [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)]


def _maximal_paths(paths) -> list:
    """Removes duplicates and every path that is a contiguous subpath of another one."""
    uniq = sorted({tuple(P) for P in paths if len(P) > 0}, key=lambda P: (-len(P), P))
    kept = []
    for P in uniq:
        if not any(is_subpath(P, Q) for Q in kept):
            kept.append(P)
    return kept


def _contiguous_blocks(sequence, allowed_edges) -> list:
    """Splits an edge sequence into maximal contiguous blocks, keeping only the edges in `allowed_edges`."""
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
# Backend helpers (the SolverWrapper API has no row deletion / solution limits)
# --------------------------------------------------------------------------------------------------

def _num_rows_cols(S: sw.SolverWrapper):
    if S.external_solver == "highs":
        return S.solver.getNumRow(), S.solver.getNumCol()
    if S.external_solver == "cpsat":
        return len(S.solver.rows), len(S.solver.variables)
    S.solver.update()
    return S.solver.NumConstrs, S.solver.NumVars


def _delete_tail(S: sw.SolverWrapper, r0: int, c0: int):
    """Deletes all rows with index >= r0 and all columns with index >= c0."""
    if S.external_solver == "highs":
        h = S.solver
        nr, nc = h.getNumRow(), h.getNumCol()
        if nr > r0:
            h.deleteRows(nr - r0, np.arange(r0, nr, dtype=np.int32))
        if nc > c0:
            h.deleteCols(nc - c0, np.arange(c0, nc, dtype=np.int32))
    elif S.external_solver == "cpsat":
        S.solver.delete_tail(r0, c0)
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
    S.set_time_limit(max(0.01, float(seconds)))


def _set_solution_limit(S: sw.SolverWrapper, limit):
    if S.external_solver == "highs":
        S.solver.setOptionValue("mip_max_improving_sols", int(limit) if limit else 2147483647)
    elif S.external_solver == "cpsat":
        S.solver.solution_limit = int(limit) if limit else None
    else:
        S.solver.Params.SolutionLimit = int(limit) if limit else 2000000000


def _has_solution(S: sw.SolverWrapper) -> bool:
    if S.external_solver == "highs":
        try:
            return S.solver.getInfo().primal_solution_status == 2
        except Exception:
            return False
    if S.external_solver == "cpsat":
        return S.solver.solution is not None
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
    elif S.external_solver == "cpsat":
        S.solver.set_objective(0)
    else:
        S.solver.setObjective(0.0)


def _dual_bound(S: sw.SolverWrapper):
    return S.get_objective_bound()


# --------------------------------------------------------------------------------------------------
# The class-flow relaxation R_agg
# --------------------------------------------------------------------------------------------------

class _ClassFlowSolution:
    """One integer class-flow solution y (L x |E(D)| matrix) with cached out-sums."""

    __slots__ = ("Y", "OUT", "cache", "source")

    def __init__(self, Y: np.ndarray, out_incidence: np.ndarray, source: str = ""):
        self.Y = Y
        self.OUT = Y @ out_incidence  # L x |V(D)|
        self.cache = {}
        self.source = source


class _Relaxation:
    """$R_{agg}(U)$ (see the module documentation). Built once; the group tests are appended as a block of rows and
    columns, deleted afterwards."""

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

    def _build(self):
        g = self.gws
        S = self.solver
        L, D = g.L, g.D
        self.y_index = [(u, v, j) for (u, v) in g.st_edges for j in range(L)]
        self.y = S.add_variables(self.y_index, name_prefix="gwy", lb=0,
                                 ub={(u, v, j): g.y_ub[(u, v)][j] for (u, v, j) in self.y_index}, var_type="integer")
        for v in D.nodes():
            if v == D.source or v == D.sink:
                continue
            for j in range(L):
                S.add_constraint(
                    S.quicksum(self.y[(u, v, j)] for u in D.predecessors(v))
                    - S.quicksum(self.y[(v, w, j)] for w in D.successors(v)) == 0,
                    name=f"gwcons_v={v}_j={j}")
        for j in range(L):
            S.add_constraint(S.quicksum(self.y[(D.source, v, j)] for v in D.successors(D.source)) <= g.k, name=f"gwval_j={j}")

        def phi(e):
            return S.quicksum((2 ** j) * self.y[(e[0], e[1], j)] for j in range(L))

        term_index = [(u, v, ti) for (u, v), terms in g.terms.items() for ti in range(len(terms))]
        budget = []
        self.quadratic_budget = None
        if g.kind == "lae":
            err = S.add_variables(term_index, name_prefix="gwerr", lb=0,
                                  ub={(u, v, ti): g.U_rhs / g.terms[(u, v)][ti][1] for (u, v, ti) in term_index}
                                  if S.external_solver != "cpsat" else
                                  {(u, v, ti): math.floor(Fraction(g.U_rhs) / S.number(g.terms[(u, v)][ti][1])) for (u, v, ti) in term_index},
                                  var_type="continuous",
                                  # a solution stays one with err = |f - phi|, an integer if f is
                                  implied_integer=g.integral_terms)
            for (u, v, ti) in term_index:
                f = g.terms[(u, v)][ti][0]
                ph = phi((u, v))
                S.add_constraint(err[(u, v, ti)] + ph >= f, name=f"gwerra_u={u}_v={v}_t={ti}")
                S.add_constraint(err[(u, v, ti)] - ph >= -f, name=f"gwerrb_u={u}_v={v}_t={ti}")
            budget = [S.quicksum(g.terms[(u, v)][ti][1] * err[(u, v, ti)] for (u, v, ti) in term_index)]
        elif g.exact_quadratic:
            res = S.add_variables(term_index, name_prefix="gwres", lb=-float("inf"), ub=float("inf"), var_type="continuous")
            for (u, v, ti) in term_index:
                S.add_constraint(res[(u, v, ti)] + phi((u, v)) == g.terms[(u, v)][ti][0], name=f"gwres_u={u}_v={v}_t={ti}")
            self.quadratic_budget = S.quicksum(
                g.terms[(u, v)][ti][1] * res[(u, v, ti)] * res[(u, v, ti)] for (u, v, ti) in term_index)
        else:
            sq = S.add_variables(term_index, name_prefix="gwsq", lb=0, ub=float("inf"), var_type="continuous")
            for (u, v, ti) in term_index:
                f, _, breakpoints = g.terms[(u, v)][ti]
                ph = phi((u, v))
                for bi, a in enumerate(sorted(set(float(x) for x in breakpoints))):
                    # q >= 2 a (f - phi) - a^2
                    S.add_constraint(sq[(u, v, ti)] + 2.0 * a * ph >= 2.0 * a * f - a * a,
                                     name=f"gwpwl_u={u}_v={v}_t={ti}_b={bi}")
            budget = [S.quicksum(g.terms[(u, v)][ti][1] * sq[(u, v, ti)] for (u, v, ti) in term_index)]

        # Penalties of the used additional edges
        if len(g.penalties) > 0:
            used = S.add_variables(list(g.penalties), name_prefix="gwused", lb=0, ub=1, var_type="binary")
            for (u, v) in g.penalties:
                for j in range(L):
                    M = g.y_ub[(u, v)][j]
                    if M > 0:
                        S.add_constraint(self.y[(u, v, j)] - M * used[(u, v)] <= 0, name=f"gwusedr_u={u}_v={v}_j={j}")
            budget.append(S.quicksum(g.penalties[e] * used[e] for e in g.penalties))

        self.budget_linear = S.quicksum(budget) if budget else 0
        if self.quadratic_budget is not None:
            S.solver.addConstr(self.quadratic_budget + self.budget_linear <= g.U_rhs, name="gwbudget_q")
        elif budget:
            S.add_constraint(self.budget_linear <= g.U_rhs, name="gwbudget")

        # Relaxed subpath constraints (a constraint is covered by a path of weight >= 1, which has some bit j set; with
        # minimum weight 0 a path of weight 0 may cover it, which appears in no class: no rows then)
        if len(g.subpath_constraints) > 0 and g.min_weight > 0:
            z_index = [(c, j) for c in range(len(g.subpath_constraints)) for j in range(L)]
            z = S.add_variables(z_index, name_prefix="gwz", lb=0, ub=1, var_type="binary")
            for c, R in enumerate(g.subpath_constraints):
                for j in range(L):
                    for (u, v) in R:
                        S.add_constraint(self.y[(u, v, j)] - z[(c, j)] >= 0, name=f"gwsc_c={c}_j={j}_u={u}_v={v}")
                S.add_constraint(S.quicksum(z[(c, j)] for j in range(L)) >= 1, name=f"gwsc_c={c}")

    def _read_solution(self, source: str) -> _ClassFlowSolution:
        g = self.gws
        vals = self.solver.get_values(self.y)
        Y = np.zeros((g.L, len(g.st_edges)), dtype=np.int64)
        for (u, v, j), val in vals.items():
            Y[j, g.edge_pos[(u, v)]] = int(round(val))
        if not g._verify_class_flow(Y):
            utils.logger.debug(f"{__name__}: a rounded R_agg solution failed the exact verification (only used for pruning)")
        return _ClassFlowSolution(Y, g.out_incidence, source=source)

    def solve_min_budget(self, time_limit: float):
        """Minimises the budget over $R_{agg}(U)$. Returns (status, dual bound or None, solution or None, seconds)."""
        S = self.solver
        objective = self.budget_linear
        if self.quadratic_budget is not None:
            objective = self.quadratic_budget + self.budget_linear
        S.set_objective(objective, sense="minimize")
        _set_time_limit(S, time_limit)
        _set_solution_limit(S, None)
        t0 = time.perf_counter()
        S.optimize()
        elapsed = time.perf_counter() - t0
        status = S.get_model_status()
        bound = None if status in _INFEASIBLE_STATUSES else _dual_bound(S)
        sol = self._read_solution("lower_bound") if _has_solution(S) else None
        _clear_objective(S)
        return status, bound, sol, elapsed

    def solve_any(self, time_limit: float):
        """Any solution of $R_{agg}(U)$. Returns (status, solution or None, seconds)."""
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

    # ---------------------------------------------------------------- group test
    def register_core(self, core):
        g = self.gws
        self.core = core
        self.core_eidx = [np.array([g.edge_pos[e] for e in P], dtype=np.int64) for P in core]
        self.core_tidx = [np.array([g.node_pos[e[0]] for e in P], dtype=np.int64) for P in core]

    def avoided_batch(self, sol: _ClassFlowSolution, reps) -> np.ndarray:
        """reps: list of (core index, l, r). True where some decomposition of sol avoids core[ci][l:r] (every class has
        excess <= 0)."""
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
        One group test: binaries gamma_P, rows excess_j(P) <= M_j (1 - gamma_P) for all j, sum gamma >= 1, maximise
        sum gamma. Returns (status in {"infeasible", "feasible", "unknown"}, solution or None, seconds).
        """
        g = self.gws
        S = self.solver
        r0, c0 = _num_rows_cols(S)
        self.block_counter += 1
        b = self.block_counter
        n = len(candidates)
        gamma = S.add_variables(list(range(n)), name_prefix=f"gwg{b}x", lb=0, ub=1, var_type="binary")
        for p, P in enumerate(candidates):
            coef = g._excess_coefficients(P)
            for j in range(g.L):
                # the excess of P in class j is at most the flow of class j on its first edge
                M = g.y_ub[P[0]][j]
                if M <= 0:
                    continue
                S.add_constraint(
                    S.quicksum(cf * self.y[(u, v, j)] for (u, v), cf in coef) + M * gamma[p] <= M,
                    name=f"gwgt{b}_p={p}_j={j}")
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
        _clear_objective(S)
        return status, sol, elapsed


# --------------------------------------------------------------------------------------------------
# TopDown (btad640, Alg. 2) with GetSafe (Alg. 1), a solution pool and pre-checks
# --------------------------------------------------------------------------------------------------

class _TopDown:
    """
    TopDown over a trimming core. The oracle provides `register_core(core)`, `avoided_batch(sol, reps)` and
    `group_test(candidates, time_limit, solution_limit)`. `known_safe(P)` is a monotone predicate of the paths known to be
    safe without an ILP call. Only the candidates proven safe (infeasible group test, or pre-check) are returned.
    """

    def __init__(self, core, oracle, known_safe, deadline, solution_limit, pool, stats):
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
        self.timed_out = False

    def _pool_resolve(self, to_test, reps, status):
        if not self.pool or not to_test:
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
                    utils.logger.warning(f"{__name__}: a group-test solution avoids no candidate (numerical issue?); stopping")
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
# The engine
# --------------------------------------------------------------------------------------------------

class ModelGivenWeightsSafety:
    """
    Given-weights safety on the model graph of a model (see the module documentation). The model builds the instance
    (see `AbstractPathModelDAG._compute_given_weights_safety`); `compute()` returns the R-safe paths (lists of edges of
    `D` not incident to its source or sink), and sets `certificate` to the $k$ paths of the heuristic solution (lists of
    nodes of `D` from its source to its sink) if it is proven optimal ($OPT(R_{agg}) \\ge U$).

    Parameters
    ----------
    - `D`: the model graph (an stDAG); `k`: the number of paths; `kind`: one of `KINDS`.
    - `terms`: dict model edge -> list of terms `(f, c)` (lae) or `(f, c, breakpoints)` (ls; breakpoints `None` for the
      exact model), of the original edges attached to it with a term in the objective.
    - `t`: the weight bound (see the module documentation).
    - `U`: the upper bound, the objective value of a feasible solution of X.
    - `heuristic`: `(paths, weights)` of a feasible solution of X of objective value at most `U` (paths as lists of nodes
      of `D` from its source to its sink), or `None`.
    - `penalties`: dict model edge -> penalty of the additional edges attached to it.
    - `subpath_constraints`: lists of model edges that every solution covers entirely, by a path of weight at least
      `min_weight`.
    - `known_safe_lists`: X-safe edge lists (the model's other safe lists), used as pre-checks.
    - `cover_edges`: the model edges covered by a minimum path cover among the candidate paths of the heuristic.
    - `weight_ub`: X's bound on the weights (for the restricted master).
    - `exact_quadratic`: ls: whether the budget is the exact quadratic one (Gurobi).
    - `objective_integral`: whether X's objective value is always an integer (for the early stop).
    - `solution_value`: `None`, or a function `(paths, weights) -> (value, weights)` or `None` (paths as lists of nodes
      of `D` from its source to its sink) giving X's objective value of a solution of the restricted master heuristic
      (with the weights after the model's repairs), or `None` if it is not feasible for X. Without it, the restricted
      master is not run.
    - `solver_options`, `time_limit`.
    """

    def __init__(self, D, k, kind, terms, t, U, heuristic=None, penalties=None, subpath_constraints=(),
                 min_weight=1, known_safe_lists=(), cover_edges=(), weight_ub=None, exact_quadratic=False,
                 objective_integral=False, solution_value=None, solver_options=None, time_limit=DEFAULT_TIME_LIMIT):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {kind}")
        self.D = D
        self.k = int(k)
        self.kind = kind
        # (a term with a non-positive coefficient adds nothing to the budget)
        self.terms = {e: [term for term in ts if term[1] > 0] for e, ts in terms.items()}
        self.terms = {e: ts for e, ts in self.terms.items() if len(ts) > 0}
        self.t = max(1, int(t))
        self.L = self.t.bit_length()
        self.heuristic = heuristic
        self.penalties = {e: float(p) for e, p in (penalties or {}).items() if p > 0}
        self.subpath_constraints = [list(R) for R in subpath_constraints if len(R) > 0]
        # A constraint may be covered by a path of weight 0 when the model allows it (subpath_constraints_min_weight=0):
        # then 0, not 1 (which would be unsound)
        self.min_weight = 1 if min_weight is None else (0 if min_weight <= 0 else max(1, min_weight))
        self.known_safe_lists = list(known_safe_lists)
        self.cover_edges = set(cover_edges)
        self.weight_ub = weight_ub
        self.exact_quadratic = bool(exact_quadratic)
        self.objective_integral = bool(objective_integral)
        self.solution_value = solution_value
        self.solver_options = {key: value for key, value in (solver_options or {}).items()
                               if key not in ("time_limit", "objective_cutoff")}
        if cpsatbackend.is_cpsat(self.solver_options):
            # R_agg is a set of integer flows with one coupling budget: CP-SAT needs the full linear relaxation there
            # (with its default level 1, many group tests ran until the time limit; see
            # docs/solver-options-optimizations.md)
            self.solver_options["cpsat_params"] = {
                "linearization_level": 2, **(self.solver_options.get("cpsat_params") or {})}
        self.time_limit = float(time_limit)

        self.st_edges = list(D.edges())
        self.edge_pos = {e: i for i, e in enumerate(self.st_edges)}
        self.nodes = list(D.nodes())
        self.node_pos = {v: i for i, v in enumerate(self.nodes)}
        self.out_incidence = np.zeros((len(self.st_edges), len(self.nodes)), dtype=np.int64)
        for e, i in self.edge_pos.items():
            self.out_incidence[i, self.node_pos[e[0]]] = 1
        self.base_edge_set = {e for e in self.st_edges if e[0] != D.source and e[1] != D.sink}

        # whether the flow values of all terms are integers (needed with CP-SAT)
        self.integral_terms = all(term[0] == round(term[0]) for ts in self.terms.values() for term in ts)
        self._set_upper_bound(U)
        self.safe_paths = []
        self.certificate = None
        self.lower_bound = None
        self.stats = dict(status="not run", ilp_calls=0, ilp_time=0.0, infeasible_calls=0, levels=0,
                          candidates_generated=0, candidates_tested=0, resolved_by_precheck=0, resolved_by_pool=0,
                          timed_out=False)

    # ------------------------------------------------------------------ class flows
    def _excess_coefficients(self, P):
        coef = [(P[0], 1)]
        for i in range(1, len(P)):
            u = P[i][0]
            for w in self.D.successors(u):
                if (u, w) != P[i]:
                    coef.append(((u, w), -1))
        return coef

    def _budget_value(self, phi: np.ndarray) -> float:
        """The smallest budget of a class flow with explained flows `phi` (without the penalties)."""
        total = 0.0
        for e, terms in self.terms.items():
            value = float(phi[self.edge_pos[e]])
            for term in terms:
                if self.kind == "lae":
                    total += term[1] * abs(term[0] - value)
                else:
                    residual = term[0] - value
                    if self.exact_quadratic:
                        total += term[1] * residual * residual
                    else:
                        total += term[1] * max([0.0] + [2 * a * residual - a * a for a in term[2]])
        return total

    def _verify_class_flow(self, Y: np.ndarray) -> bool:
        D = self.D
        if (Y < 0).any():
            return False
        for e, i in self.edge_pos.items():
            if any(Y[j, i] > self.y_ub[e][j] for j in range(self.L)):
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
        for R in (self.subpath_constraints if self.min_weight > 0 else ()):
            if not any(all(Y[j, self.edge_pos[e]] >= 1 for e in R) for j in range(self.L)):
                return False
        phi = np.array([2 ** j for j in range(self.L)], dtype=np.int64) @ Y
        budget = self._budget_value(phi)
        budget += sum(p for e, p in self.penalties.items() if Y[:, self.edge_pos[e]].sum() > 0)
        return budget <= self.U_rhs + 1e-6 * max(1.0, abs(self.U_rhs))

    def _embed(self, paths, weights):
        """pi: path i (nodes of D from source to sink) puts one unit into class j for every 1-bit j of w_i."""
        Y = np.zeros((self.L, len(self.st_edges)), dtype=np.int64)
        for P, w in zip(paths, weights):
            w = int(round(w))
            if w <= 0:
                continue
            if w > self.t:
                return None
            for j in range(self.L):
                if (w >> j) & 1:
                    for e in _path_edges(P):
                        Y[j, self.edge_pos[e]] += 1
        return Y

    def _unit_paths(self, sol) -> list:
        """A decomposition of every class flow of `sol` into unit paths (their edges not incident to source or sink)."""
        D = self.D
        paths, seen = [], set()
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
                        return paths
                    e = max(outs, key=lambda x: rem[x])
                base = tuple(x for x in path if x in self.base_edge_set)
                if base and base not in seen:
                    seen.add(base)
                    paths.append(base)
        return paths

    def _phi_max(self, e) -> float:
        """An upper bound on phi_e in every solution of budget at most U (see the module documentation)."""
        cap = self.k * self.t
        for term in self.terms.get(e, []):
            if self.kind == "lae":
                cap = min(cap, term[0] + self.U_rhs / term[1])
            elif self.exact_quadratic:
                cap = min(cap, term[0] + math.sqrt(self.U_rhs / term[1]))
        return cap

    def _set_upper_bound(self, U):
        self.U = float(U)
        self.U_rhs = self.U + 1e-6 * max(1.0, abs(self.U))
        if cpsatbackend.is_cpsat(self.solver_options):
            # The rows are exact, and U is a float sum, possibly rounded down. The exact objective value of the heuristic
            # solution is a multiple of 1/D, D the common denominator of the factors and penalties (the flow values are
            # integers): the next multiple above the rounded one is an upper bound. With D = 1, U is an integer.
            exact = cpsatbackend.exact_number
            factors = [exact(term[1]) for ts in self.terms.values() for term in ts] + [exact(p) for p in self.penalties.values()]
            D = math.lcm(*[Fraction(factor).denominator for factor in factors])
            self.U_rhs = round(self.U) if D == 1 else Fraction(math.floor(exact(self.U) * D) + 1, D)
        self.phi_max = {e: self._phi_max(e) for e in self.st_edges}
        self.y_ub = {e: [int(min(self.k, math.floor(self.phi_max[e] / (2 ** j) + 1e-9))) for j in range(self.L)]
                     for e in self.st_edges}

    # ------------------------------------------------------------------ restricted master heuristic
    def _capacities(self, explained=None) -> dict:
        max_flow = max([term[0] for ts in self.terms.values() for term in ts] + [1])
        capacity = {}
        for e in self.base_edge_set:
            values = [term[0] for term in self.terms.get(e, [])]
            if not values:
                capacity[e] = max_flow if explained is None else float(self.t)
            else:
                capacity[e] = sum(values) / len(values) - (0 if explained is None else explained[e])
                capacity[e] = max(0.0, capacity[e])
        return capacity

    def _candidate_paths(self, deadline) -> list:
        """Candidate paths (lists of nodes of D from its source to its sink) for the restricted master heuristic."""
        from flowpaths.utils import objectivebound
        D = self.D
        capacity = self._capacities()
        candidates, seen = [], set()

        def add(walk):
            if walk is None or len(walk) == 0:
                return
            nodes = tuple([D.source] + list(walk) + [D.sink])
            if all(D.has_edge(*e) for e in _path_edges(nodes)) and nodes not in seen:
                seen.add(nodes)
                candidates.append(list(nodes))

        try:
            for walk, _ in objectivebound.widest_walks_greedy(D, {e: max(c, 1e-6) for e, c in capacity.items()}, 2 * self.k + 2):
                add(walk)
        except Exception as exception:  # a heuristic only
            utils.logger.debug(f"{__name__}: greedy candidates failed: {exception}")
        for walk in self._min_path_cover():
            add(walk)
        for R in self.subpath_constraints:
            if time.perf_counter() > deadline:
                break
            try:
                add(objectivebound.complete_walk_through(D, capacity, list(R)))
            except Exception as exception:  # a heuristic only
                utils.logger.debug(f"{__name__}: no candidate path through a subpath constraint: {exception}")
        return candidates

    def _min_path_cover(self) -> list:
        """
        A minimum set of source-to-sink paths of D covering `cover_edges` and the edges of the subpath constraints
        (a min flow with lower bounds), decomposed so that the paths follow the subpath constraints when possible.
        Returns walks (nodes of D without its source and sink).
        """
        import networkx as nx
        D = self.D
        required = {e for e in self.cover_edges if e in self.edge_pos}
        required |= {e for R in self.subpath_constraints for e in R if e in self.edge_pos}
        if len(required) == 0:
            return []
        G_nx = nx.DiGraph()
        G_nx.add_nodes_from(D.nodes())
        for (u, v) in D.edges():
            G_nx.add_edge(u, v, l=1 if (u, v) in required else 0, u=graphutils.bigNumber, c=1 if u == D.source else 0)
        try:
            _, flow = graphutils.min_cost_flow(G_nx, D.source, D.sink)
        except Exception as exception:  # a heuristic only
            utils.logger.debug(f"{__name__}: min path cover failed: {exception}")
            return []
        if flow is None:
            return []
        residual = {(u, v): int(round(flow[u][v])) for (u, v) in D.edges() if flow[u].get(v, 0) > 0.5}
        reach = D.reachable_nodes_from
        walks = []

        def bfs(a, b):
            """A path from a to b using edges with positive residual (list of nodes), or None."""
            if a == b:
                return [a]
            pred, frontier = {a: None}, [a]
            while frontier:
                nxt = []
                for x in frontier:
                    for y in D.successors(x):
                        if y not in pred and residual.get((x, y), 0) > 0:
                            pred[y] = x
                            if y == b:
                                path = [b]
                                while pred[path[-1]] is not None:
                                    path.append(pred[path[-1]])
                                return path[::-1]
                            nxt.append(y)
                frontier = nxt
            return None

        # First, one path of the flow through every subpath constraint, if possible
        uncovered = []
        for R in self.subpath_constraints:
            if any(residual.get(e, 0) <= 0 for e in R):
                uncovered.append(list(R))
                continue
            nodes, ok = [D.source], True
            for e in R:
                seg = bfs(nodes[-1], e[0])
                if seg is None:
                    ok = False
                    break
                nodes += seg[1:] + [e[1]]
            seg = bfs(nodes[-1], D.sink) if ok else None
            if seg is None or len(set(nodes + seg[1:])) != len(nodes + seg[1:]):
                uncovered.append(list(R))
                continue
            nodes += seg[1:]
            for e in _path_edges(nodes):
                residual[e] -= 1
            walks.append(nodes[1:-1])
        for _ in range(sum(val for (u, _v), val in residual.items() if u == D.source)):
            node, walk = D.source, []
            active, position = None, 0
            while node != D.sink:
                outs = [w for w in D.successors(node) if residual.get((node, w), 0) > 0]
                if not outs:
                    return walks
                choice = None
                if active is not None and position < len(active):
                    target = active[position]
                    if target[0] == node and target[1] in outs:
                        choice = target[1]
                    else:
                        towards = [w for w in outs if target[0] in reach[w] or w == target[0]]
                        choice = towards[0] if towards else None
                if choice is None:
                    active = None
                    starts = [R for R in uncovered if R[0][0] == node and R[0][1] in outs]
                    if starts:
                        active, position = starts[0], 0
                        choice = active[0][1]
                    else:
                        towards = [w for w in outs if any(R[0][0] in reach[w] or w == R[0][0] for R in uncovered)]
                        choice = towards[0] if towards else max(outs, key=lambda w: residual[(node, w)])
                if active is not None and position < len(active) and (node, choice) == active[position]:
                    position += 1
                    if position == len(active):
                        uncovered = [R for R in uncovered if R is not active]
                        active = None
                residual[(node, choice)] -= 1
                node = choice
                if node != D.sink:
                    walk.append(node)
            walks.append(walk)
        return walks

    def _restricted_master(self, deadline, rounds: int = 3, extra_candidates=()):
        """
        X restricted to candidate paths, solved again with the widest paths of the unexplained flow of the best solution
        as new candidates (at most `rounds` times). Returns (objective, paths, weights) or None.
        """
        from flowpaths.utils import objectivebound
        candidates = self._candidate_paths(deadline)
        seen = {tuple(P) for P in candidates}
        for P in extra_candidates:
            if tuple(P) not in seen and all(self.D.has_edge(*e) for e in _path_edges(P)):
                seen.add(tuple(P))
                candidates.append(list(P))
        best = None
        for _ in range(rounds):
            if time.perf_counter() >= deadline:
                break
            result = self._solve_restricted_master(candidates, deadline)
            if result is not None and (best is None or result[0] < best[0]):
                best = result
            if best is None or best[0] <= 0:
                break
            phi = defaultdict(int)
            for P, wt in zip(best[1], best[2]):
                for e in _path_edges(P):
                    phi[e] += wt
            new = 0
            try:
                for walk, _ in objectivebound.widest_walks_greedy(self.D, self._capacities(phi), self.k):
                    nodes = tuple([self.D.source] + list(walk) + [self.D.sink])
                    if nodes not in seen and all(self.D.has_edge(*e) for e in _path_edges(nodes)):
                        seen.add(nodes)
                        candidates.append(list(nodes))
                        new += 1
            except Exception:  # a heuristic only
                break
            if new == 0:
                break
        return best

    def _solve_restricted_master(self, candidates, deadline):
        """X restricted to the candidate paths (lists of nodes of D), with the absolute errors as objective (a surrogate
        for ls). Returns (X's objective value, paths, weights) or None."""
        if len(candidates) == 0 or self.weight_ub is None or self.weight_ub < 1:
            return None
        W = int(min(self.t, math.floor(self.weight_ub + 1e-9)))
        n = len(candidates)
        edges_of = [set(_path_edges(P)) for P in candidates]
        through = defaultdict(list)
        for p, E in enumerate(edges_of):
            for e in E:
                through[e].append(p)
        S = sw.SolverWrapper(**{**self.solver_options, "time_limit": max(0.05, deadline - time.perf_counter())})
        sel = S.add_variables(list(range(n)), name_prefix="rms", lb=0, ub=1, var_type="binary")
        w = S.add_variables(list(range(n)), name_prefix="rmw", lb=0, ub=W, var_type="integer")
        for p in range(n):
            S.add_constraint(w[p] - W * sel[p] <= 0, name=f"rmws_{p}")
        S.add_constraint(S.quicksum(sel[p] for p in range(n)) <= self.k, name="rmk")
        for c, R in enumerate(self.subpath_constraints):
            cov = [p for p in range(n) if all(e in edges_of[p] for e in R)]
            if len(cov) == 0 or self.min_weight > W:
                return None
            v = S.add_variables(cov, name_prefix=f"rmv{c}x", lb=0, ub=1, var_type="binary")
            for p in cov:
                S.add_constraint(v[p] - sel[p] <= 0, name=f"rmvs_{c}_{p}")
                S.add_constraint(w[p] - self.min_weight * v[p] >= 0, name=f"rmvw_{c}_{p}")
            S.add_constraint(S.quicksum(v[p] for p in cov) >= 1, name=f"rmv_{c}")
        objective = []
        if len(self.penalties) > 0:
            used = S.add_variables(list(self.penalties), name_prefix="rmu", lb=0, ub=1, var_type="binary")
            for e in self.penalties:
                for p in through[e]:
                    S.add_constraint(used[e] - sel[p] >= 0, name=f"rmu_{e}_{p}")
            objective.append(S.quicksum(self.penalties[e] * used[e] for e in self.penalties))
        term_index = [(u, v, ti) for (u, v), ts in self.terms.items() for ti in range(len(ts))]
        # (some optimal solution has err = |f - explained flow| <= max(f, n * W), an integer if f is; CP-SAT needs a bound)
        err = S.add_variables(term_index, name_prefix="rme", lb=0,
                              ub={(u, v, ti): max(self.terms[(u, v)][ti][0], n * W) for (u, v, ti) in term_index}
                              if S.external_solver == "cpsat" else float("inf"),
                              var_type="continuous", implied_integer=self.integral_terms)
        for (u, v, ti) in term_index:
            f = self.terms[(u, v)][ti][0]
            if not through[(u, v)]:
                S.add_constraint(err[(u, v, ti)] >= f, name=f"rme0_{u}_{v}_{ti}")
                continue
            ph = S.quicksum(w[p] for p in through[(u, v)])
            S.add_constraint(err[(u, v, ti)] + ph >= f, name=f"rmea_{u}_{v}_{ti}")
            S.add_constraint(err[(u, v, ti)] - ph >= -f, name=f"rmeb_{u}_{v}_{ti}")
        objective.append(S.quicksum(self.terms[(u, v)][ti][1] * err[(u, v, ti)] for (u, v, ti) in term_index))
        S.set_objective(S.quicksum(objective), sense="minimize")
        S.optimize()
        if not _has_solution(S):
            return None
        sel_v = S.get_values(sel)
        w_v = S.get_values(w)
        chosen = [p for p in range(n) if sel_v[p] > 0.5]
        if len(chosen) == 0:
            chosen = [0]
        paths = [candidates[p] for p in chosen]
        weights = [int(round(w_v[p])) if sel_v[p] > 0.5 else 0 for p in chosen]
        while len(paths) < self.k:
            paths.append(list(paths[0]))
            weights.append(0)
        # E60: the value of the model (all its constraints, its objective), not the restricted master's own
        evaluated = self.solution_value(paths, weights)
        if evaluated is None:
            self.stats["heuristic_rejected_by_model"] = self.stats.get("heuristic_rejected_by_model", 0) + 1
            return None
        value, weights = evaluated
        return value, paths, [int(round(wt)) for wt in weights]

    def _run_heuristic(self, deadline, extra_candidates=()):
        if self.solution_value is None:
            return None
        try:
            return self._restricted_master(deadline, extra_candidates=extra_candidates)
        except Exception as exception:  # a heuristic only
            utils.logger.warning(f"{__name__}: the restricted master heuristic failed: {exception}")
            return None

    def _embed_heuristic(self):
        """The image of the heuristic solution in R_agg (or None), and its positive-weight paths (the core)."""
        if self.heuristic is None:
            return None, None
        paths, weights = self.heuristic
        # Weights above t can be lowered to t without increasing the objective (see the weight bound above)
        weights = [max(0, min(int(round(w)), self.t)) for w in weights]
        Y = self._embed(paths, weights)
        if Y is None or not self._verify_class_flow(Y):
            utils.logger.warning(f"{__name__}: the heuristic solution is not a solution of R_agg (not used)")
            return None, None
        core = [tuple(e for e in _path_edges(P) if e in self.base_edge_set) for P, w in zip(paths, weights) if w > 0]
        return _ClassFlowSolution(Y, self.out_incidence, source="heuristic"), [P for P in core if len(P) > 0]

    def _certified(self) -> bool:
        return self.lower_bound is not None and self.heuristic is not None \
            and self.lower_bound >= self.U

    # ------------------------------------------------------------------ main entry point
    def compute(self) -> list:
        t_start = time.perf_counter()
        deadline = t_start + self.time_limit
        st = self.stats
        st["status"] = "running"
        st["U_source"] = "given"

        # 1) a better upper bound from the restricted master heuristic
        t0 = time.perf_counter()
        result = self._run_heuristic(t_start + HEURISTIC_TIME_FRACTION * self.time_limit)
        if result is not None and result[0] < self.U - 1e-9 * max(1.0, abs(self.U)):
            self.heuristic = (result[1], result[2])
            st["U_source"] = "restricted_master"
            self._set_upper_bound(result[0])
        st["heuristic_time"] = time.perf_counter() - t0

        # 2) pre-check blocks (X-safe)
        blocks = []
        for S_ in self.known_safe_lists:
            blocks += _contiguous_blocks(S_, self.base_edge_set)
        blocks = _maximal_paths(blocks)

        def known_safe(P):
            return any(is_subpath(P, B) for B in blocks)

        # 3) the relaxation, and the lower bound OPT(R_agg)
        relax = _Relaxation(self)
        st["build_time"] = relax.build_time
        lb_deadline = min(deadline, time.perf_counter() + LOWER_BOUND_TIME_FRACTION * self.time_limit)
        status, bound, sol, elapsed = relax.solve_min_budget(max(0.01, lb_deadline - time.perf_counter()))
        st["ilp_calls"] += 1
        st["ilp_time"] += elapsed
        if status in _INFEASIBLE_STATUSES:
            # Impossible when U is the value of a feasible solution of X (up to numerical issues): no safe paths
            st["status"] = "R_agg infeasible"
            st["total_time"] = time.perf_counter() - t_start
            return []
        if bound is not None:
            if self.objective_integral:
                bound = math.ceil(bound - 1e-6)
            self.lower_bound = max(0.0, float(bound))

        # 4) if U > LB: the unit paths of the optimal solution of R_agg become candidate paths of the heuristic; with a
        #    better U, R_agg is rebuilt (the old one is still a valid, weaker relaxation)
        if sol is not None and not self._certified() and time.perf_counter() < deadline:
            t0 = time.perf_counter()
            extra = [[self.D.source, P[0][0]] + [e[1] for e in P] + [self.D.sink] for P in self._unit_paths(sol)]
            result = self._run_heuristic(time.perf_counter() + HEURISTIC_TIME_FRACTION * self.time_limit, extra)
            st["heuristic_time"] += time.perf_counter() - t0
            if result is not None and result[0] < self.U - 1e-9 * max(1.0, abs(self.U)):
                self.heuristic = (result[1], result[2])
                st["U_source"] = "restricted_master+R_agg"
                self._set_upper_bound(result[0])
                if not self._certified():
                    relax = _Relaxation(self)
                    st["build_time"] += relax.build_time
                    sol = None
        st["U"] = self.U
        st["lower_bound"] = self.lower_bound
        if self._certified():
            self.certificate = [list(P) for P in self.heuristic[0]]
            st["status"] = "certified optimal"
            st["total_time"] = time.perf_counter() - t_start
            return []

        pool = []
        embedded, core = self._embed_heuristic()
        if embedded is not None:
            pool.append(embedded)
            st["core_source"] = "heuristic"
        if sol is not None:
            pool.append(sol)
        if core is None:
            if sol is None:
                status, sol, elapsed = relax.solve_any(max(0.01, deadline - time.perf_counter()))
                st["ilp_calls"] += 1
                st["ilp_time"] += elapsed
                if sol is None:
                    st["status"] = "timed out"
                    st["timed_out"] = True
                    st["total_time"] = time.perf_counter() - t_start
                    return []
                pool.append(sol)
            core = self._unit_paths(sol)
            st["core_source"] = "R_agg"

        # 5) TopDown
        engine = _TopDown(core, relax, known_safe, deadline, 1, pool, st)
        found = engine.run()
        st["timed_out"] = engine.timed_out
        self.safe_paths = [list(P) for P in _maximal_paths(list(found))]
        st["status"] = "timed out" if engine.timed_out else "applied"
        st["num_safe_paths"] = len(self.safe_paths)
        st["total_time"] = time.perf_counter() - t_start
        return self.safe_paths


# --------------------------------------------------------------------------------------------------
# Helpers for the models (they build the keyword arguments of ModelGivenWeightsSafety)
# --------------------------------------------------------------------------------------------------

def model_terms(model, make_term) -> dict:
    """model edge -> [make_term(original edge)] for the original edges attached to it that have a term in the objective
    (not ignored, and not additional edges)."""
    additional = set(getattr(model, "additional_edges", None) or [])
    terms = {}
    for edge in model.G_model.edges():
        ts = [make_term(e) for e in model.contraction.get_terms(edge) if e not in model.edges_to_ignore and e not in additional]
        ts = [term for term in ts if term is not None]
        if ts:
            terms[edge] = ts
    return terms


def model_penalties(model) -> dict:
    """model edge -> penalty of the additional edges attached to it (lambda times their number)."""
    additional = set(getattr(model, "additional_edges", None) or [])
    if len(additional) == 0:
        return {}
    from flowpaths.utils import contraction
    groups, _ = contraction.get_additional_edge_groups(model.contraction, additional)
    return {edge: model.additional_edges_lambda * count for (edge, _, count) in groups}


def model_subpath_constraints(model) -> list:
    """The input subpath constraints as lists of model edges, if every solution covers each of them entirely; otherwise
    none (dropping constraints keeps R_agg a relaxation; the restricted master's solutions are then checked by the model,
    E60)."""
    if model.num_input_subpath_constraints == 0 or not model._full_coverage_of_constraints():
        return []
    return [[edge for (edge, _, _) in triples] for triples in model._subpath_constraints_model[:model.num_input_subpath_constraints]]


def model_solution_value(model):
    """The function `solution_value` of the engine: X's objective value of a solution given on the model graph, as the
    model evaluates it (`_objective_bound_evaluate`: its constraints, bounds and objective), with the repaired weights."""
    G = model.G

    def value(paths, weights):
        walks = []
        for P in paths:
            nodes = model.contraction.expand_path(list(P))
            if len(nodes) < 2 or nodes[0] != G.source or nodes[-1] != G.sink:
                return None
            walks.append(nodes[1:-1])
        objective = model._objective_bound_evaluate(walks, list(weights))
        if objective is None:
            return None
        return objective, list(model._objective_bound_last_evaluated_weights)
    return value


def weight_bound(max_flow_value: float, model, constraints: list) -> int:
    """The weight bound t of the module documentation."""
    t = max(1, int(math.ceil(max(0.0, max_flow_value) - 1e-9)))
    if len(constraints) > 0:
        t = max(t, int(math.ceil(model._get_subpath_constraints_min_weight(int) - 1e-9)))
    return t


def objective_bound_heuristic(model, U):
    """The heuristic solution of the objective-bound mixin (paths as nodes of the model graph, weights), if its value is
    at most U (up to the solver tolerance), else None."""
    solution = getattr(model, "_objective_bound_heuristic_solution", None)
    weights = getattr(model, "_objective_bound_heuristic_weights", None)
    if solution is None or weights is None or U is None or len(weights) != len(solution[1]):
        return None
    value, walks = solution
    if value > U + 1e-9 * max(1.0, abs(U)):
        return None
    G = model.G
    paths = [model.contraction.contract_path([G.source] + list(walk) + [G.sink]) for walk in walks]
    if any(len(path) < 2 for path in paths) or len(paths) != model.k:
        return None
    return paths, [int(round(w)) for w in weights]


def is_integral(value, tolerance=1e-9) -> bool:
    return abs(value - round(value)) <= tolerance

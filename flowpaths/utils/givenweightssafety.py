"""
Given-weights safety: safe paths for the k-path models with **integer** weights on DAGs, from the power-of-two
class-flow relaxation $R_{agg}$ (see `flowpaths/research/givenweightssafety.py` for the research prototype, and
`notes/07_given_weights_safety_prototype.md`), for the models
[`kLeastAbsErrors`](k-least-absolute-errors.md) (`"lae"`), [`kMinPathError`](k-min-path-error.md) (`"mpe"`),
[`kLeastSquares`](k-least-squares.md) (`"ls"`) and [`kMinDiscordantNodes`](k-min-discordant-nodes.md) (`"dn"`).
The models run it when the optimization option `optimize_with_given_weights_safety` is set
(see `AbstractPathModelDAG._compute_given_weights_safety`).

**The problem X.** $k$ source-to-sink paths $P_1, \\dots, P_k$ of the model graph $D$ (the stDAG of the model, or its
unitig contraction, whose edges carry the *terms* of the edges of the original graph that they stand for) with integer
weights $w_i \\ge 0$. The objective depends on the paths only through the explained flows
$\\phi_e = \\sum_{i : e \\in P_i} w_i$, on the paths' slacks (kMPE), and on the set of used additional edges.

**The relaxation $R_{agg}(U)$.** Let $t \\ge 1$ be a weight bound (below) and $L = \\lceil \\log_2(t+1) \\rceil$. Integer
flows $y_j$ ($j = 0..L-1$) on $D$ with $\\mathrm{val}(y_j) \\le k$, $\\phi_e = \\sum_j 2^j y_{e,j}$, binaries $a_e \\ge
y_{e,j}/\\mathrm{ub}(y_{e,j})$ on the edges with additional-edge penalties $p_e$ (the penalty $\\lambda$ times the number of
additional edges attached to $e$), and X's objective turned into the **budget** $B(y) + \\sum_e p_e a_e \\le U$, where
$U \\ge OPT_X$ is the objective value of a feasible solution of X:

- `lae`: $B = \\sum_{\\text{terms}} c\\,\\epsilon$, $\\epsilon \\ge \\pm(f - \\phi_e)$;
- `mpe`: a continuous **slack flow** $\\sigma \\ge 0$ on $D$ with $c\\,|f - \\phi_e| \\le \\sigma_e$ for every term of $e$, and
  $B = \\mathrm{val}(\\sigma) / F$, where $F$ is the largest path-length slack factor (1 without them);
- `ls`: $B = \\sum_{\\text{terms}} c\\,(f - \\phi_e)^2$ (a convex quadratic constraint, for the exact model with Gurobi),
  or, for the piecewise-linear model (HiGHS), $B = \\sum c\\,q$ with $q \\ge 2a(f - \\phi_e) - a^2$ for every breakpoint $a$
  of the term **in X's approximation**;
- `dn`: binaries $d$ with $\\phi_e \\ge \\ell (1 - d)$ and $\\phi_e \\le h + (M_e - h) d$ for every term with concordance
  interval $[\\ell, h]$ ($M_e$ is the largest value of $\\phi_e$), and $B = \\sum d$.

A subpath constraint $R$ (covered with full coverage) becomes: binaries $z_{R,j}$, $y_{e,j} \\ge z_{R,j}$ for $e \\in R$,
$\\sum_j z_{R,j} \\ge 1$. Constraints with partial coverage are dropped (dropping constraints keeps $R_{agg}$ a relaxation).

**Soundness.** It suffices that every optimal solution $\\sigma$ of X has an optimal solution $\\sigma'$ with the same
positive-weight paths whose image $\\pi(\\sigma')$ (path $i$ puts one unit into class $j$ for every 1-bit $j$ of $w_i$) is a
solution of $R_{agg}(U)$. Then, if a path $P$ lies in a unit path of every decomposition of every solution of
$R_{agg}(U)$ (*R-safe*), it lies in a positive-weight path of every optimal solution of X (notes/07 §2.1). The excess
test and the group tests are those of notes/07 §2.2 (they depend only on the class flows).

- **Weight bound (all models).** Let $t = \\max(1, \\lceil \\max f \\rceil, \\lceil m \\rceil)$ over the terms, where $m$ is
  the minimum weight of a path covering a subpath constraint. If $w_i > t$, then every term on $P_i$ has
  $\\phi \\ge w_i > t \\ge f$; lowering $w_i$ to $t$ keeps all these terms over-explained and lowers $|f - \\phi|$ on them:
  the objective does not increase (lae, ls: it strictly decreases if $P_i$ has a term; mpe: the slacks stay feasible;
  dn: an over-explained term stays above $\\ell$ and does not become discordant), the paths, the used additional edges
  and the coverage of the constraints ($t \\ge m$) do not change. So $\\sigma'$ exists with all weights $\\le t$.
- **Budget.** In $\\pi(\\sigma')$, $\\phi_e$ is the explained flow of $\\sigma'$, and an additional edge used by a class is
  used by a positive-weight path, so $\\sum p_e a_e$ is at most X's penalty (X also pays for the edges used by zero-weight
  paths). The per-model terms:
    - lae: $\\epsilon = |f - \\phi_e|$ is at most X's error variable (X rounds the error up for integer weights);
    - mpe: $\\sigma = \\sum_i \\tilde\\rho_i \\cdot \\mathbf{1}_{P_i}$ (with the scaled slacks $\\tilde\\rho_i = F_i \\rho_i$ of all
      $k$ paths, including those of weight 0) is a flow of value $\\sum_i \\tilde\\rho_i \\le F \\sum_i \\rho_i$, and X's
      constraints say $c|f - \\phi_e| \\le \\sigma_e$. The slack of a path is constant along it, which is exactly why the
      slacks form a flow; R keeps only this flow, not its decomposition;
    - ls exact: equal; ls piecewise-linear: $q = $ X's variable $t_e$, which satisfies the same tangent rows;
    - dn: $d = z^{low} + z^{high}$ of X (X's rows for $d = 0$ are the same).

  So the budget of $\\pi(\\sigma')$ is at most X's objective, which is $OPT_X \\le U$.
- **Bounds.** $y_{e,j} \\le \\min(k, \\lfloor \\Phi_e / 2^j \\rfloor)$, where $\\Phi_e$ is an upper bound on $\\phi_e$ in every
  solution of budget $\\le U$: $f + U/c$ (lae), $f + FU/c$ (mpe, since $\\sigma_e \\le \\mathrm{val}(\\sigma)$),
  $f + \\sqrt{U/c}$ (ls exact), $h$ if $U < 1$ (dn), minimised over the terms of $e$, and $kt$ otherwise.
- **Subpath constraints.** A constraint covered by a path of weight $\\ge 1$ satisfies the $z$-rows for any 1-bit of the
  weight. The X-safe paths used as pre-checks (the model's other safe lists: path-cover safe sequences of the trusted
  edges, constraint sequences) are only used as "known safe", and are safe for X by themselves.
- **Contraction.** The unitig contraction is exact for X, and R is built on the contracted graph with the same terms.

**Upper bound U.** For kLeastAbsErrors and kLeastSquares, $U$ is the one of the objective-bound heuristics (see
`utils/objectivebound.py`), shared with the trusted edges $T(U)$. For kMinPathError and kMinDiscordantNodes it is
computed here by a small *restricted master* ILP: X restricted to a pool of candidate paths (the greedy heaviest paths, a
minimum path cover of the edges that must be covered, and a path through every subpath constraint), whose solution is
padded with zero-weight copies.

**Lower bound and early stop.** $OPT(R_{agg}) \\le OPT_X$ (take the dual bound of the solver). If it is at least $U$ (up
to the solver tolerance), the heuristic solution is optimal, and the model fixes its $k$ paths to the layers (X then only
has to find the weights).

**Search.** TopDown (btad640) from the positive-weight paths of the heuristic solution (or the unit paths of a first
solution of $R_{agg}$), with pre-checks and a pool of solutions, within a time limit; unproven candidates are dropped.
"""

import math
import time
from collections import defaultdict

import numpy as np

import flowpaths.utils as utils
import flowpaths.utils.solverwrapper as sw
from flowpaths.utils import graphutils
from flowpaths.research.givenweightssafety import (
    _ClassFlowRelaxation,
    _ClassFlowSolution,
    _TopDown,
    _maximal_paths,
    _contiguous_blocks,
    _set_time_limit,
    _set_solution_limit,
    _has_solution,
    _clear_objective,
    _INFEASIBLE_STATUSES,
    is_subpath,
)

KINDS = ("lae", "mpe", "ls", "dn")

# Defaults of the optimization options (read by AbstractPathModelDAG)
DEFAULT_TIME_LIMIT = 30.0
# Fractions of the time limit for the restricted master heuristic and for the lower bound
HEURISTIC_TIME_FRACTION = 0.25
LOWER_BOUND_TIME_FRACTION = 0.25


def _path_edges(nodes) -> list:
    return [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)]


class _ModelRelaxation(_ClassFlowRelaxation):
    """$R_{agg}(U)$ for the models of `KINDS` (see the module documentation)."""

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
        budget = []          # list of linear expressions (summed)
        self.quadratic_budget = None
        if g.kind == "lae":
            self.err = S.add_variables(term_index, name_prefix="gwerr", lb=0,
                                       ub={(u, v, ti): g.U_rhs / g.terms[(u, v)][ti][1] for (u, v, ti) in term_index},
                                       var_type="continuous")
            for (u, v, ti) in term_index:
                f, c = g.terms[(u, v)][ti][:2]
                ph = phi((u, v))
                S.add_constraint(self.err[(u, v, ti)] + ph >= f, name=f"gwerra_u={u}_v={v}_t={ti}")
                S.add_constraint(self.err[(u, v, ti)] - ph >= -f, name=f"gwerrb_u={u}_v={v}_t={ti}")
            budget = [S.quicksum(g.terms[(u, v)][ti][1] * self.err[(u, v, ti)] for (u, v, ti) in term_index)]
        elif g.kind == "mpe":
            self.sigma = S.add_variables(g.st_edges, name_prefix="gwsig", lb=0, ub=g.slack_factor * g.U_rhs,
                                         var_type="continuous")
            for v in D.nodes():
                if v == D.source or v == D.sink:
                    continue
                S.add_constraint(
                    S.quicksum(self.sigma[(u, v)] for u in D.predecessors(v))
                    - S.quicksum(self.sigma[(v, w)] for w in D.successors(v)) == 0,
                    name=f"gwsigcons_v={v}")
            for (u, v, ti) in term_index:
                f, c = g.terms[(u, v)][ti][:2]
                ph = phi((u, v))
                S.add_constraint(c * ph + self.sigma[(u, v)] >= c * f, name=f"gwsiga_u={u}_v={v}_t={ti}")
                S.add_constraint(c * ph - self.sigma[(u, v)] <= c * f, name=f"gwsigb_u={u}_v={v}_t={ti}")
            budget = [S.quicksum((1.0 / g.slack_factor) * self.sigma[(D.source, v)] for v in D.successors(D.source))]
        elif g.kind == "ls" and g.exact_quadratic:
            self.res = S.add_variables(term_index, name_prefix="gwres", lb=-float("inf"), ub=float("inf"),
                                       var_type="continuous")
            for (u, v, ti) in term_index:
                f = g.terms[(u, v)][ti][0]
                S.add_constraint(self.res[(u, v, ti)] + phi((u, v)) == f, name=f"gwres_u={u}_v={v}_t={ti}")
            self.quadratic_budget = S.quicksum(
                g.terms[(u, v)][ti][1] * self.res[(u, v, ti)] * self.res[(u, v, ti)] for (u, v, ti) in term_index)
        elif g.kind == "ls":
            self.sq = S.add_variables(term_index, name_prefix="gwsq", lb=0, ub=float("inf"), var_type="continuous")
            for (u, v, ti) in term_index:
                f, c, breakpoints = g.terms[(u, v)][ti]
                ph = phi((u, v))
                for bi, a in enumerate(sorted(set(float(x) for x in breakpoints))):
                    # q >= 2 a (f - phi) - a^2
                    S.add_constraint(self.sq[(u, v, ti)] + 2.0 * a * ph >= 2.0 * a * f - a * a,
                                     name=f"gwpwl_u={u}_v={v}_t={ti}_b={bi}")
            budget = [S.quicksum(g.terms[(u, v)][ti][1] * self.sq[(u, v, ti)] for (u, v, ti) in term_index)]
        elif g.kind == "dn":
            self.disc = S.add_variables(term_index, name_prefix="gwdisc", lb=0, ub=1, var_type="binary")
            for (u, v, ti) in term_index:
                lo, hi = g.terms[(u, v)][ti][:2]
                ph = phi((u, v))
                max_phi = g.phi_max[(u, v)]
                if lo > 0:
                    S.add_constraint(ph + lo * self.disc[(u, v, ti)] >= lo, name=f"gwdnlo_u={u}_v={v}_t={ti}")
                if max_phi > hi:
                    S.add_constraint(ph - (max_phi - hi) * self.disc[(u, v, ti)] <= hi, name=f"gwdnhi_u={u}_v={v}_t={ti}")
            budget = [S.quicksum(self.disc[i] for i in term_index)]
        else:
            raise ValueError(f"unknown kind {g.kind}")

        # Penalties of the used additional edges
        self.used = {}
        if len(g.penalties) > 0:
            self.used = S.add_variables(list(g.penalties), name_prefix="gwused", lb=0, ub=1, var_type="binary")
            for (u, v) in g.penalties:
                for j in range(L):
                    M = g.y_ub[(u, v)][j]
                    if M > 0:
                        S.add_constraint(self.y[(u, v, j)] - M * self.used[(u, v)] <= 0, name=f"gwusedr_u={u}_v={v}_j={j}")
            budget.append(S.quicksum(g.penalties[e] * self.used[e] for e in g.penalties))

        self.budget_linear = S.quicksum(budget) if budget else 0
        if self.quadratic_budget is not None:
            S.solver.addConstr(self.quadratic_budget + self.budget_linear <= g.U_rhs, name="gwbudget_q")
        elif budget:
            S.add_constraint(self.budget_linear <= g.U_rhs, name="gwbudget")

        # Relaxed subpath constraints (a constraint is covered by a path of weight >= 1, which has some bit j set; with
        # minimum weight 0 a path of weight 0 may cover it, which appears in no bit layer: no rows then)
        if len(g.subpath_constraints) > 0 and g.min_weight > 0:
            z_index = [(c, j) for c in range(len(g.subpath_constraints)) for j in range(L)]
            self.z = S.add_variables(z_index, name_prefix="gwz", lb=0, ub=1, var_type="binary")
            for c, R in enumerate(g.subpath_constraints):
                for j in range(L):
                    for (u, v) in R:
                        S.add_constraint(self.y[(u, v, j)] - self.z[(c, j)] >= 0, name=f"gwsc_c={c}_j={j}_u={u}_v={v}")
                S.add_constraint(S.quicksum(self.z[(c, j)] for j in range(L)) >= 1, name=f"gwsc_c={c}")

    def solve_min_budget(self, time_limit: float):
        """Minimise the budget expression over $R_{agg}(U)$. Returns (status, dual bound or None, solution or None, seconds)."""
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
        bound = None
        if status not in _INFEASIBLE_STATUSES:
            try:
                bound = S.solver.getInfo().mip_dual_bound if S.external_solver == "highs" else S.solver.ObjBound
            except Exception:
                bound = None
            if bound is not None and not math.isfinite(bound):
                bound = None
        sol = self._read_solution("lower_bound") if _has_solution(S) else None
        _clear_objective(S)
        return status, bound, sol, elapsed


# The values of `stats["U_source"]` for which U is the cost of a solution found by the heuristic (the restricted
# master, possibly with the unit paths of R_agg as extra candidates), so that U >= OPT and U is below the U given to
# the engine: the model then recomputes its objective-bound trusted edges T(U) with this U
HEURISTIC_U_SOURCES = ("restricted_master", "restricted_master+R_agg")


class ModelGivenWeightsSafety:
    """
    Given-weights safety on the model graph of a model (see the module documentation). The model builds the instance
    (see `AbstractPathModelDAG._compute_given_weights_safety`); `compute()` returns the R-safe paths (lists of edges of
    `D` not incident to its source or sink), and sets `certificate` to the $k$ paths of the heuristic solution
    (lists of nodes of `D` from its source to its sink) if it is proven optimal ($OPT(R_{agg}) \\ge U$).

    Parameters
    ----------
    - `D`: the model graph (an stDAG).
    - `k`: the number of paths.
    - `kind`: one of `KINDS`.
    - `terms`: dict model edge -> list of terms: `(f, c)` (lae, mpe), `(f, c, breakpoints)` (ls; breakpoints `None`
      for the exact model), `(lo, hi)` (dn: the integer concordance interval).
    - `t`: the weight bound (see the module documentation).
    - `U`: the upper bound (objective value of `heuristic`), or `None` (then the restricted master heuristic computes it;
      only for mpe and dn).
    - `heuristic`: `(paths, weights)` of a feasible solution of X of objective value `U` (paths as lists of nodes of `D`
      from its source to its sink), or `None`.
    - `penalties`: dict model edge -> penalty of the additional edges attached to it.
    - `subpath_constraints`: lists of model edges (full coverage), each to be covered by a path of weight at least
      `min_weight`.
    - `known_safe_lists`: X-safe edge lists (the model's other safe lists), used as pre-checks.
    - `required_edges`: model edges that every solution of X covers with some path (for the heuristic).
    - `cover_edges`: model edges covered by a minimum path cover among the candidate paths of the heuristic
      (default: `required_edges`).
    - `weight_ub`, `slack_ub`: X's bounds on the weights and on the slacks (mpe), for the heuristic.
    - `slack_factor`: mpe: the largest path-length slack factor ($F$).
    - `exact_quadratic`: ls: whether the budget is the exact quadratic one.
    - `objective_integral`: whether X's objective value is always an integer (for the early stop).
    - `improve_upper_bound`: lae, ls: also run the restricted master heuristic, and use its solution if it is better.
    - `solution_check`: `None`, or a function `(paths, weights) -> bool` (paths as lists of nodes of `D` from its source
      to its sink) telling whether a solution of the restricted master heuristic is feasible for the model (E60: when the
      model's subpath constraints are not all passed as `subpath_constraints`, e.g. with partial coverage or partially
      used constraints, the restricted master does not enforce them, and its solutions are used only if they pass).
    - `solver_options`, `time_limit`.
    """

    def __init__(self, D, k, kind, terms, t, U=None, heuristic=None, penalties=None, subpath_constraints=(),
                 min_weight=1, known_safe_lists=(), required_edges=(), cover_edges=None, weight_ub=None, slack_ub=None, slack_factor=1.0,
                 exact_quadratic=False, objective_integral=False, improve_upper_bound=True, solver_options=None,
                 time_limit=DEFAULT_TIME_LIMIT, solution_check=None):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {kind}")
        self.D = D
        self.k = int(k)
        self.kind = kind
        self.terms = {e: list(ts) for e, ts in terms.items() if len(ts) > 0}
        self.t = max(1, int(t))
        self.L = self.t.bit_length()
        self.U = None if U is None else float(U)
        self.heuristic = heuristic
        self.penalties = {e: float(p) for e, p in (penalties or {}).items() if p > 0}
        self.subpath_constraints = [list(R) for R in subpath_constraints if len(R) > 0]
        # A constraint may be covered by a path of weight 0 when the model allows it (subpath_constraints_min_weight=0,
        # e.g. the annotated mode of flowpaths-paper notes/51): then 0, not 1 (which would be unsound)
        self.min_weight = 1 if min_weight is None else (0 if min_weight <= 0 else max(1, min_weight))
        self.known_safe_lists = list(known_safe_lists)
        self.required_edges = set(required_edges)
        # The edges covered by the minimum path cover of the candidate paths (default: the required edges)
        self.cover_edges = set(required_edges) if cover_edges is None else set(cover_edges)
        self.weight_ub = weight_ub
        self.slack_ub = slack_ub
        self.slack_factor = float(slack_factor)
        self.exact_quadratic = bool(exact_quadratic)
        self.objective_integral = bool(objective_integral)
        self.improve_upper_bound = bool(improve_upper_bound)
        self.solution_check = solution_check
        self.solver_options = {key: value for key, value in (solver_options or {}).items() if key != "time_limit"}
        self.time_limit = float(time_limit)
        self.tolerance = float(self.solver_options.get("tolerance", sw.SolverWrapper.tolerance))

        self.st_edges = list(D.edges())
        self.edge_pos = {e: i for i, e in enumerate(self.st_edges)}
        self.nodes = list(D.nodes())
        self.node_pos = {v: i for i, v in enumerate(self.nodes)}
        self.out_incidence = np.zeros((len(self.st_edges), len(self.nodes)), dtype=np.int64)
        for e, i in self.edge_pos.items():
            self.out_incidence[i, self.node_pos[e[0]]] = 1
        self.base_edge_set = {e for e in self.st_edges if e[0] != D.source and e[1] != D.sink}

        self.safe_paths = []
        self.certificate = None
        self.lower_bound = None
        self.stats = dict(status="not run", ilp_calls=0, ilp_time=0.0, infeasible_calls=0, levels=0,
                          candidates_generated=0, candidates_tested=0, resolved_by_precheck=0, resolved_by_pool=0,
                          timed_out=False)

    # ------------------------------------------------------------------ helpers used by _ClassFlowRelaxation
    def _excess_coefficients(self, P):
        coef = [(P[0], 1)]
        for i in range(1, len(P)):
            u = P[i][0]
            for w in self.D.successors(u):
                if (u, w) != P[i]:
                    coef.append(((u, w), -1))
        return coef

    def _budget_value(self, phi: np.ndarray):
        """The smallest budget of a class flow with explained flows `phi` (None for mpe, which needs the slack flow)."""
        total = 0.0
        for e, terms in self.terms.items():
            value = float(phi[self.edge_pos[e]])
            for term in terms:
                if self.kind == "lae":
                    total += term[1] * abs(term[0] - value)
                elif self.kind == "ls":
                    residual = term[0] - value
                    if self.exact_quadratic:
                        total += term[1] * residual * residual
                    else:
                        total += term[1] * max([0.0] + [2 * a * residual - a * a for a in term[2]])
                elif self.kind == "dn":
                    total += 0 if term[0] <= value <= term[1] else 1
                else:
                    return None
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
        if budget is None:
            return True
        budget += sum(p for e, p in self.penalties.items() if Y[:, self.edge_pos[e]].sum() > 0)
        return budget <= self.U_rhs + 1e-6 * max(1.0, abs(self.U_rhs))

    def _embed(self, paths, weights) -> np.ndarray:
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
            elif self.kind == "mpe":
                cap = min(cap, term[0] + self.slack_factor * self.U_rhs / term[1])
            elif self.kind == "ls" and self.exact_quadratic:
                cap = min(cap, term[0] + math.sqrt(self.U_rhs / term[1]))
            elif self.kind == "dn" and self.U_rhs < 1:
                cap = min(cap, term[1])
        return cap

    # ------------------------------------------------------------------ heuristic (mpe, dn)
    def _candidate_paths(self, deadline) -> list:
        """Candidate paths (lists of nodes of D from its source to its sink) for the restricted master heuristic."""
        from flowpaths.utils import objectivebound
        D = self.D
        max_flow = max([term[0] for ts in self.terms.values() for term in ts] + [1])
        capacity = {}
        for e in self.base_edge_set:
            values = [term[0] if self.kind != "dn" else (term[0] + term[1]) / 2 for term in self.terms.get(e, [])]
            capacity[e] = sum(values) / len(values) if values else max_flow
        candidates = []
        seen = set()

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
            capacity = {}
            for e in self.base_edge_set:
                values = [term[0] if self.kind != "dn" else (term[0] + term[1]) / 2 for term in self.terms.get(e, [])]
                capacity[e] = max(0.0, sum(values) / len(values) - phi[e]) if values else float(self.t)
            new = 0
            try:
                for walk, _ in objectivebound.widest_walks_greedy(self.D, capacity, self.k):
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
        """X restricted to the candidate paths (lists of nodes of D). Returns (objective, paths, weights) or None."""
        if len(candidates) == 0 or self.weight_ub is None or self.weight_ub < 1:
            return None
        W = int(min(self.t, math.floor(self.weight_ub + 1e-9)))
        n = len(candidates)
        edges_of = [set(_path_edges(P)) for P in candidates]
        through = defaultdict(list)
        for p, E in enumerate(edges_of):
            for e in E:
                through[e].append(p)
        if any(len(through[e]) == 0 for e in self.required_edges if e in self.edge_pos):
            return None
        S = sw.SolverWrapper(**{**self.solver_options, "time_limit": max(0.05, deadline - time.perf_counter())})
        sel = S.add_variables(list(range(n)), name_prefix="rms", lb=0, ub=1, var_type="binary")
        w = S.add_variables(list(range(n)), name_prefix="rmw", lb=0, ub=W, var_type="integer")
        for p in range(n):
            S.add_constraint(w[p] - W * sel[p] <= 0, name=f"rmws_{p}")
        S.add_constraint(S.quicksum(sel[p] for p in range(n)) <= self.k, name="rmk")
        for e in self.required_edges:
            if e in self.edge_pos:
                S.add_constraint(S.quicksum(sel[p] for p in through[e]) >= 1, name=f"rmreq_{e}")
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
        if self.kind == "mpe":
            R_ub = int(math.floor(self.slack_ub + 1e-9)) if self.slack_ub is not None else self.k * W
            rho = S.add_variables(list(range(n)), name_prefix="rmr", lb=0, ub=R_ub, var_type="integer")
            for p in range(n):
                S.add_constraint(rho[p] - R_ub * sel[p] <= 0, name=f"rmrs_{p}")
            for (u, v, ti) in term_index:
                f, c = self.terms[(u, v)][ti][:2]
                if not through[(u, v)]:
                    if c * f > 0:
                        return None
                    continue
                ph = S.quicksum(w[p] for p in through[(u, v)])
                sl = S.quicksum(rho[p] for p in through[(u, v)])
                S.add_constraint(c * ph + sl >= c * f, name=f"rma_{u}_{v}_{ti}")
                S.add_constraint(c * ph - sl <= c * f, name=f"rmb_{u}_{v}_{ti}")
            objective.append(S.quicksum(rho[p] for p in range(n)))
        elif self.kind in ("lae", "ls"):
            # ls: the absolute errors as a surrogate; the solution is evaluated with the exact objective
            err = S.add_variables(term_index, name_prefix="rme", lb=0, ub=float("inf"), var_type="continuous")
            for (u, v, ti) in term_index:
                f, c = self.terms[(u, v)][ti][:2]
                if not through[(u, v)]:
                    S.add_constraint(err[(u, v, ti)] >= f, name=f"rme0_{u}_{v}_{ti}")
                    continue
                ph = S.quicksum(w[p] for p in through[(u, v)])
                S.add_constraint(err[(u, v, ti)] + ph >= f, name=f"rmea_{u}_{v}_{ti}")
                S.add_constraint(err[(u, v, ti)] - ph >= -f, name=f"rmeb_{u}_{v}_{ti}")
            objective.append(S.quicksum(self.terms[(u, v)][ti][1] * err[(u, v, ti)] for (u, v, ti) in term_index))
        else:
            d = S.add_variables(term_index, name_prefix="rmd", lb=0, ub=1, var_type="binary")
            for (u, v, ti) in term_index:
                lo, hi = self.terms[(u, v)][ti][:2]
                if not through[(u, v)]:
                    # phi = 0 on this edge
                    S.add_constraint(d[(u, v, ti)] == (0 if lo <= 0 <= hi else 1), name=f"rmd0_{u}_{v}_{ti}")
                    continue
                ph = S.quicksum(w[p] for p in through[(u, v)])
                M = len(through[(u, v)]) * W
                if lo > 0:
                    S.add_constraint(ph + lo * d[(u, v, ti)] >= lo, name=f"rmdl_{u}_{v}_{ti}")
                if M > hi:
                    S.add_constraint(ph - (M - hi) * d[(u, v, ti)] <= hi, name=f"rmdh_{u}_{v}_{ti}")
            objective.append(S.quicksum(d[i] for i in term_index))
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
        slacks = None
        if self.kind == "mpe":
            rho_v = S.get_values(rho)
            slacks = [int(round(rho_v[p])) if sel_v[p] > 0.5 else 0 for p in chosen]
        while len(paths) < self.k:
            paths.append(list(paths[0]))
            weights.append(0)
            if slacks is not None:
                slacks.append(0)
        value = self.evaluate(paths, weights, slacks)
        if value is None:
            return None
        return value, paths, weights

    def evaluate(self, paths, weights, slacks=None):
        """The objective value of X of a solution (paths as lists of nodes of D from source to sink), or None if infeasible
        (only the constraints relevant here are checked: coverage, subpath constraints, bounds, slacks)."""
        if len(paths) != self.k:
            return None
        W = min(self.t, math.floor(self.weight_ub + 1e-9)) if self.weight_ub is not None else self.t
        if any(wt < 0 or wt > W for wt in weights):
            return None
        edge_sets = [set(_path_edges(P)) for P in paths]
        used = set().union(*edge_sets)
        if any(e not in used for e in self.required_edges if e in self.edge_pos):
            return None
        for R in self.subpath_constraints:
            if not any(wt >= self.min_weight and all(e in E for e in R) for E, wt in zip(edge_sets, weights)):
                return None
        phi = defaultdict(int)
        for E, wt in zip(edge_sets, weights):
            for e in E:
                phi[e] += wt
        value = sum(p for e, p in self.penalties.items() if e in used)
        if self.kind == "mpe":
            if slacks is None or any(s < 0 or (self.slack_ub is not None and s > self.slack_ub + 1e-9) for s in slacks):
                return None
            sigma = defaultdict(float)
            for E, s in zip(edge_sets, slacks):
                for e in E:
                    sigma[e] += s
            for e, terms in self.terms.items():
                for f, c in (term[:2] for term in terms):
                    if c * abs(f - phi[e]) > sigma[e] + 1e-9 * max(1.0, abs(f)):
                        return None
            return value + sum(slacks)
        for e, terms in self.terms.items():
            for term in terms:
                if self.kind == "dn":
                    value += 0 if term[0] <= phi[e] <= term[1] else 1
                elif self.kind == "lae":
                    # X's error variables are integers (integer weights)
                    value += term[1] * math.ceil(abs(term[0] - phi[e]) - 1e-9)
                else:
                    value += term[1] * (term[0] - phi[e]) ** 2
        return value

    # ------------------------------------------------------------------ main entry point
    def _run_heuristic(self, deadline, extra_candidates=()):
        try:
            result = self._restricted_master(deadline, extra_candidates=extra_candidates)
        except Exception as exception:  # a heuristic only
            utils.logger.warning(f"{__name__}: the restricted master heuristic failed: {exception}")
            return None
        # E60: a solution violating constraints of the model that X does not contain is not an upper bound
        if result is not None and self.solution_check is not None and not self.solution_check(result[1], result[2]):
            self.stats["heuristic_rejected_by_model_check"] = self.stats.get("heuristic_rejected_by_model_check", 0) + 1
            return None
        return result

    def _set_upper_bound(self, U):
        self.U = float(U)
        self.U_rhs = self.U + 1e-6 * max(1.0, abs(self.U))
        self.phi_max = {e: self._phi_max(e) for e in self.st_edges}
        self.y_ub = {e: [int(min(self.k, math.floor(self.phi_max[e] / (2 ** j) + 1e-9))) for j in range(self.L)]
                     for e in self.st_edges}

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
            and self.lower_bound >= self.U - self.tolerance * max(1.0, abs(self.U))

    # ------------------------------------------------------------------ main entry point
    def compute(self) -> list:
        t_start = time.perf_counter()
        deadline = t_start + self.time_limit
        st = self.stats
        st["status"] = "running"
        heuristic_deadline = t_start + HEURISTIC_TIME_FRACTION * self.time_limit

        # 1) upper bound U and the heuristic solution
        t0 = time.perf_counter()
        if self.U is None:
            if self.kind not in ("mpe", "dn"):
                st["status"] = "skipped: no upper bound"
                return []
            result = self._run_heuristic(heuristic_deadline)
            if result is not None:
                self.U, paths, weights = result
                self.heuristic = (paths, weights)
                st["U_source"] = "restricted_master"
            else:
                # A trivial bound on the objective of every solution of X (so also U >= OPT): every node discordant
                # (dn), or every slack at its upper bound (mpe); the heuristic can still improve it below
                penalty = sum(self.penalties.values())
                if self.kind == "dn":
                    self.U = float(sum(len(ts) for ts in self.terms.values()))
                elif self.slack_ub is not None:
                    self.U = float(self.k * math.floor(self.slack_ub + 1e-9) + penalty)
                else:
                    st["status"] = "skipped: no upper bound"
                    st["heuristic_time"] = time.perf_counter() - t0
                    st["total_time"] = time.perf_counter() - t_start
                    return []
                st["U_source"] = "trivial"
        else:
            st["U_source"] = "given"
            if self.improve_upper_bound and self.kind in ("lae", "ls"):
                result = self._run_heuristic(heuristic_deadline)
                if result is not None and result[0] < self.U - 1e-9 * max(1.0, abs(self.U)):
                    self.U, paths, weights = result
                    self.heuristic = (paths, weights)
                    st["U_source"] = "restricted_master"
        st["heuristic_time"] = time.perf_counter() - t0
        self._set_upper_bound(self.U)

        # 2) pre-check blocks (X-safe)
        blocks = []
        for S_ in self.known_safe_lists:
            blocks += _contiguous_blocks(S_, self.base_edge_set)
        blocks = _maximal_paths(blocks)

        def known_safe(P):
            return any(is_subpath(P, B) for B in blocks)

        # 3) the relaxation, and the lower bound OPT(R_agg)
        relax = _ModelRelaxation(self)
        st["build_time"] = relax.build_time
        lb_deadline = min(deadline, time.perf_counter() + LOWER_BOUND_TIME_FRACTION * self.time_limit)
        status, bound, sol, elapsed = relax.solve_min_budget(max(0.01, lb_deadline - time.perf_counter()))
        st["ilp_calls"] += 1
        st["ilp_time"] += elapsed
        st["lower_bound_time"] = elapsed
        if status in _INFEASIBLE_STATUSES:
            # Impossible when U is the value of a feasible solution of X (up to numerical issues): no safe paths
            st["status"] = "R_agg infeasible"
            st["total_time"] = time.perf_counter() - t_start
            return []
        if bound is not None:
            if self.objective_integral:
                bound = math.ceil(bound - 1e-6)
            self.lower_bound = max(0.0, float(bound))
            st["lower_bound"] = self.lower_bound

        # 4) if U > LB: the unit paths of the optimal solution of R_agg become candidate paths of the heuristic; with a
        #    better U, R_agg is rebuilt (the old one is still a valid, weaker relaxation)
        if sol is not None and not self._certified() and self.weight_ub is not None and time.perf_counter() < deadline:
            t0 = time.perf_counter()
            extra = [[self.D.source, P[0][0]] + [e[1] for e in P] + [self.D.sink] for P in self._unit_paths(sol)]
            result = self._run_heuristic(time.perf_counter() + HEURISTIC_TIME_FRACTION * self.time_limit, extra)
            st["heuristic_time"] += time.perf_counter() - t0
            if result is not None and result[0] < self.U - 1e-9 * max(1.0, abs(self.U)):
                self.heuristic = (result[1], result[2])
                st["U_source"] = "restricted_master+R_agg"
                self._set_upper_bound(result[0])
                if not self._certified():
                    relax = _ModelRelaxation(self)
                    st["build_time"] += relax.build_time
                    sol = None
        st["U"] = self.U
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
            st["core_source"] = "R_solve"

        # 5) TopDown
        engine = _TopDown(core, relax, known_safe, deadline, 1, pool, st, use_pool=True)
        found = engine.run()
        st["timed_out"] = engine.timed_out
        st["pool_size"] = len(pool)
        self.safe_paths = [list(P) for P in _maximal_paths(list(found))]
        st["status"] = "timed out" if engine.timed_out else "applied"
        st["num_safe_paths"] = len(self.safe_paths)
        st["safe_paths_total_length"] = sum(len(P) for P in self.safe_paths)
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
    """The input subpath constraints as lists of model edges, if every solution covers each of them entirely (otherwise
    none: dropping constraints keeps R_agg a relaxation; partial coverage, or partially used constraints, see
    flowpaths/utils/subpathused.py). Then the model passes `model_solution_check(model)` to the engine (E60)."""
    from flowpaths.utils import subpathused
    if not subpathused.constraints_hold_entirely(model):
        return []
    return [[edge for (edge, _, _) in triples] for triples in model._subpath_constraints_model]


def model_solution_check(model):
    """E60: if the model has input subpath constraints that `model_subpath_constraints` does not pass to R_agg, the
    check of the solutions of the restricted master heuristic against them (paths as lists of nodes of the model graph
    from its source to its sink); otherwise `None`."""
    if model.num_input_subpath_constraints == 0 or len(model_subpath_constraints(model)) > 0:
        return None
    weight_type = getattr(model, "weight_type", int)

    def check(paths, weights):
        paths_edges = [set(e for me in _path_edges(P) for e in model.contraction.get_expansion(me)) for P in paths]
        return model._subpath_constraints_satisfied_by_edges(paths_edges, list(weights), weight_type, tolerance=1e-9)
    return check


def weight_bound(max_flow_value: float, model, constraints: list) -> int:
    """The weight bound t of the module documentation."""
    t = max(1, int(math.ceil(max(0.0, max_flow_value) - 1e-9)))
    if len(constraints) > 0:
        t = max(t, int(math.ceil(model._get_subpath_constraints_min_weight(int) - 1e-9)))
    return t


def model_path_nodes(model, walk) -> list:
    """A walk of the objective-bound heuristics (nodes of model.G without source and sink) as nodes of the model graph."""
    return model.contraction.contract_path([model.G.source] + list(walk) + [model.G.sink])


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
    paths = [model_path_nodes(model, walk) for walk in walks]
    if any(len(path) < 2 for path in paths) or len(paths) != model.k:
        return None
    return paths, [int(round(w)) for w in weights]


def is_integral(value, tolerance=1e-9) -> bool:
    return abs(value - round(value)) <= tolerance

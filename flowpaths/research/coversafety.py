"""
**Experimental research prototype: k-bounded path-cover safety ("R_structural(k)").**

The safety of flowpaths (dominator safe sequences, subpath constraints as safe sequences) holds for covers with
any number of paths. Every k-path model (kFD, kLAE, kMPE, kPathCover, ...) has only k layers, however, and the
layers of every (optimal) solution form a family of at most k s-t paths that

- covers the trusted edges T (every solution covers them), and
- contains every subpath constraint in some path (full coverage).

`R_structural(k)` is the set of all such families (no weights). A path contained in some path of *every* family
of `R_structural(k)` is thus contained in some layer of every (optimal) solution of the model: it is safe for it,
and can be fixed like the other safe lists.

The engine (`CoverSafety`) is btad640's TopDown with group tests (see `flowpaths/research/givenweightssafety.py`,
whose `_TopDown` it reuses), on a 0/1 k-layer path-cover ILP:

- x[e, i] binary, every layer i is one s-t path of the stDAG;
- sum_i x[e, i] >= 1 for e in T;
- r[c, i] binary, x[e, i] >= r[c, i] for e in R_c, sum_i r[c, i] >= 1;
- symmetry breaking: a maximum-weight antichain of edges covered in every family (T, and the edges of the
  known safe lists) is fixed to distinct layers, together with the longest known safe list through each of its
  edges, and the edges of those layers that cannot be on a path through the antichain edge are fixed to 0;
- group test on the candidates P: gamma_P binary, sum_{e in P} x[e, i] + gamma_P <= |P| for every layer i,
  sum gamma >= 1. Infeasible => every candidate is safe; feasible => every candidate not contained in a path of
  the returned family is unsafe (read off all of them, as btad640 does).

The candidates are the subpaths of the paths of one family (the first solution of the ILP): every safe path lies
in one of them. Without subpath constraints and with T = all edges, the output is the set of maximal safe paths
for the "constrained path covers" of Caceres et al. (TCBB 2022) with ell = k (on the line graph).

DAGs only.
"""

import time
from collections import defaultdict

import networkx as nx
import numpy as np

import flowpaths.utils.solverwrapper as sw
import flowpaths.utils as utils
from flowpaths.research.givenweightssafety import (
    _TopDown, _maximal_paths, _contiguous_blocks, _num_rows_cols, _delete_tail, _set_time_limit,
    _set_solution_limit, _has_solution, _clear_objective, _INFEASIBLE_STATUSES, is_subpath,
)


def _order_path(edges):
    """Order a set of edges forming one path (DAG)."""
    if not edges:
        return []
    nxt = {u: (u, v) for (u, v) in edges}
    heads = {v for (_u, v) in edges}
    start = [u for (u, _v) in edges if u not in heads]
    if len(start) != 1:
        return None
    out, u = [], start[0]
    while u in nxt:
        out.append(nxt[u])
        u = nxt[u][1]
    return out if len(out) == len(edges) else None


class _Cover:
    """One family of paths (tuples of edges), with a per-core cache of the containment runs."""

    __slots__ = ("paths", "pos", "cache")

    def __init__(self, paths):
        self.paths = [tuple(P) for P in paths]
        self.pos = defaultdict(list)  # edge -> [(path index, position)]
        for qi, Q in enumerate(self.paths):
            for p, e in enumerate(Q):
                self.pos[e].append((qi, p))
        self.cache = {}

    def runs(self, C):
        """run[l] = the length of the longest prefix of C[l:] contained in some path of the family."""
        n = len(C)
        run = np.zeros(n + 1, dtype=np.int64)
        # best[(qi, p)] for position l+1 -> matched length starting there at (qi, p)
        nxt = {}
        for l in range(n - 1, -1, -1):
            cur = {}
            best = 0
            for (qi, p) in self.pos.get(C[l], ()):
                val = 1 + nxt.get((qi, p + 1), 0)
                cur[(qi, p)] = val
                best = max(best, val)
            run[l] = best
            nxt = cur
        return run

    def contains(self, P) -> bool:
        return any(is_subpath(P, Q) for Q in self.paths)


class CoverSafety:
    """
    Safe paths of `R_structural(k)` on a stDAG `D` (see the module docstring).

    Parameters
    ----------
    - `D`: an `stDAG` (e.g. the model graph of a flowpaths model).
    - `k`: the number of paths.
    - `trusted_edges`: edges covered by every family.
    - `subpath_constraints`: lists of edges of `D`, each contained in some path of every family.
    - `known_safe_lists`: edge lists (possibly gapped sequences) known to be contained in some path of every
      family of interest. Their contiguous blocks are resolved without ILP calls, and they are fixed to the
      antichain layers (if `fix_known_safe_lists`). Lists that are safe for the target model X but not for
      `R_structural(k)` (e.g. flow-safe paths) are allowed: the ILP is then a relaxation R' of X only, and the
      output is safe for X (the layers of every optimal X-solution, permuted, form a family of R').
    - `solver_options`: passed to `SolverWrapper`.
    - `time_limit`: for the whole `compute()`; unproven candidates are dropped when it runs out (sound).
    - `group_test`: "first" (stop at the first feasible solution) or "max" (btad640's original).
    - `use_symmetry_breaking`: fix the antichain edges to distinct layers.
    """

    def __init__(self, D, k, trusted_edges=(), subpath_constraints=(), known_safe_lists=(), solver_options=None,
                 time_limit=30.0, group_test="first", use_symmetry_breaking=True, fix_known_safe_lists=True):
        self.D = D
        self.k = int(k)
        self.st_edges = list(D.edges())
        self.edge_set = set(self.st_edges)
        self.trusted = [e for e in trusted_edges if e in self.edge_set]
        self.constraints = [[tuple(e) for e in R] for R in subpath_constraints if len(R) > 0]
        self.known = [[tuple(e) for e in L] for L in known_safe_lists if len(L) > 0]
        self.solver_options = dict(solver_options or {})
        self.time_limit = float(time_limit)
        self.solution_limit = 1 if group_test == "first" else None
        self.use_symmetry_breaking = use_symmetry_breaking
        self.fix_known_safe_lists = fix_known_safe_lists
        self.ss_edges = set(D.out_edges(D.source)) | set(D.in_edges(D.sink))
        self.stats = {}
        self.safe_paths = None
        self.new_safe_paths = None
        self.status = None
        # contiguous blocks of the known lists (without source/sink edges)
        blocks = []
        for L in self.known:
            blocks += _contiguous_blocks([e for e in L if e not in self.ss_edges], self.edge_set)
        self.known_blocks = _maximal_paths(blocks)
        self._known_by_edge = defaultdict(list)
        for B in self.known_blocks:
            for e in B:
                self._known_by_edge[e].append(B)

    # ------------------------------------------------------------------ model
    def _build(self):
        D, k = self.D, self.k
        S = self.solver = sw.SolverWrapper(**self.solver_options)
        idx = [(u, v, i) for (u, v) in self.st_edges for i in range(k)]
        self.x = S.add_variables(idx, name_prefix="csx", lb=0, ub=1, var_type="binary")
        for i in range(k):
            S.add_constraint(S.quicksum(self.x[(D.source, v, i)] for v in D.successors(D.source)) == 1,
                             name=f"cssrc_i={i}")
            for v in D.nodes():
                if v == D.source or v == D.sink:
                    continue
                S.add_constraint(
                    S.quicksum(self.x[(u, v, i)] for u in D.predecessors(v))
                    - S.quicksum(self.x[(v, w, i)] for w in D.successors(v)) == 0,
                    name=f"cscons_v={v}_i={i}")
        for (u, v) in self.trusted:
            S.add_constraint(S.quicksum(self.x[(u, v, i)] for i in range(k)) >= 1, name=f"cscov_u={u}_v={v}")
        if self.constraints:
            ridx = [(c, i) for c in range(len(self.constraints)) for i in range(k)]
            self.r = S.add_variables(ridx, name_prefix="csr", lb=0, ub=1, var_type="binary")
            for c, R in enumerate(self.constraints):
                for i in range(k):
                    for (u, v) in R:
                        S.add_constraint(self.x[(u, v, i)] - self.r[(c, i)] >= 0, name=f"cssc_c={c}_i={i}_u={u}_v={v}")
                S.add_constraint(S.quicksum(self.r[(c, i)] for i in range(k)) >= 1, name=f"cssc_c={c}")
        self.zero = [set() for _ in range(k)]  # edges fixed to 0 per layer
        self.stats["fixed_layers"] = 0
        if self.use_symmetry_breaking:
            self._fix_antichain()

    def _fix_antichain(self):
        D, S, k = self.D, self.solver, self.k
        must = set(self.trusted) | {e for B in self.known_blocks for e in B} \
            | {e for R in self.constraints for e in R}
        if not must:
            return
        # the longest list (known block or constraint) through each edge
        big = len(self.st_edges) ** 2 + 1
        longest = {}
        lists = self.known_blocks if self.fix_known_safe_lists else []
        for L in lists:
            for e in L:
                if e not in longest or len(longest[e]) < len(L):
                    longest[e] = L
        weight = {e: big + (len(longest[e]) if e in longest else 1) for e in must}
        _, antichain = D.compute_max_edge_antichain(get_antichain=True, weight_function=weight)
        antichain = [tuple(e) for e in antichain if tuple(e) in weight]
        if len(antichain) > k:  # no family with <= k paths
            self.stats["antichain_exceeds_k"] = True
            antichain = antichain[:k]
        # constraint edges are in every family, but only a constraint (all its edges) is in one path; the edge
        # itself is covered, so it may anchor a layer
        desc = {}
        anc = {}
        for i, a in enumerate(antichain):
            path = longest.get(a, (a,))
            for e in path:
                S.add_constraint(self.x[(e[0], e[1], i)] == 1, name=f"csfix_i={i}_u={e[0]}_v={e[1]}")
            p, q = a
            if q not in desc:
                desc[q] = nx.descendants(D, q) | {q}
            if p not in anc:
                anc[p] = nx.ancestors(D, p) | {p}
            for (u, v) in self.st_edges:
                if (u, v) == a or v in anc[p] or u in desc[q]:
                    continue
                self.zero[i].add((u, v))
                S.add_constraint(self.x[(u, v, i)] == 0, name=f"cszero_i={i}_u={u}_v={v}")
        self.stats["fixed_layers"] = len(antichain)

    # ------------------------------------------------------------------ solutions
    def _read_cover(self):
        xv = self.solver.get_values(self.x)
        paths = []
        for i in range(self.k):
            edges = [(u, v) for (u, v) in self.st_edges if round(xv[(u, v, i)]) == 1]
            P = _order_path(edges)
            if P is None:
                utils.logger.warning(f"{__name__}: layer {i} is not a path (numerical issue?)")
                P = []
            paths.append(tuple(e for e in P if e not in self.ss_edges))
        return _Cover(paths)

    def _verify_cover(self, cov) -> bool:
        covered = {e for P in cov.paths for e in P}
        if any(e not in covered for e in self.trusted if e not in self.ss_edges):
            return False
        return all(cov.contains([e for e in R if e not in self.ss_edges]) for R in self.constraints)

    # ------------------------------------------------------------------ oracle interface of _TopDown
    def register_core(self, core):
        self.core = core

    def avoided_batch(self, sol, reps) -> np.ndarray:
        out = np.zeros(len(reps), dtype=bool)
        for pos, (ci, l, r) in enumerate(reps):
            run = sol.cache.get(ci)
            if run is None:
                run = sol.runs(self.core[ci])
                sol.cache[ci] = run
            out[pos] = run[l] < r - l
        return out

    def group_test(self, candidates, time_limit, solution_limit):
        S = self.solver
        r0, c0 = _num_rows_cols(S)
        self.block += 1
        b = self.block
        n = len(candidates)
        gamma = S.add_variables(list(range(n)), name_prefix=f"csg{b}x", lb=0, ub=1, var_type="binary")
        for p, P in enumerate(candidates):
            for i in range(self.k):
                if any(e in self.zero[i] for e in P):
                    continue
                S.add_constraint(
                    S.quicksum(self.x[(u, v, i)] for (u, v) in P) + gamma[p] <= len(P), name=f"csgt{b}_p={p}_i={i}")
        S.add_constraint(S.quicksum(gamma[p] for p in range(n)) >= 1, name=f"csgsum{b}")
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
            sol = self._read_cover()
            if not self._verify_cover(sol):
                utils.logger.warning(f"{__name__}: group-test cover failed verification (only used for pruning)")
        else:
            status = "unknown"
        _delete_tail(S, r0, c0)
        _set_solution_limit(S, None)
        _clear_objective(S)
        return status, sol, elapsed

    # ------------------------------------------------------------------ main
    def _known_safe(self, P) -> bool:
        return any(is_subpath(P, B) for B in self._known_by_edge.get(P[0], ()))

    def compute(self) -> list:
        """Returns the maximal safe paths (tuples of edges of D, without source/sink edges)."""
        t_start = time.perf_counter()
        deadline = t_start + self.time_limit
        st = self.stats
        st.update(dict(ilp_calls=0, ilp_time=0.0, infeasible_calls=0, levels=0, candidates_generated=0,
                       candidates_tested=0, resolved_by_precheck=0, resolved_by_pool=0, timed_out=False))
        t0 = time.perf_counter()
        self._build()
        self.block = 0
        st["build_time"] = time.perf_counter() - t0
        S = self.solver
        _clear_objective(S)
        _set_time_limit(S, max(0.01, deadline - time.perf_counter()))
        _set_solution_limit(S, 1)
        t0 = time.perf_counter()
        S.optimize()
        st["first_solve_time"] = time.perf_counter() - t0
        _set_solution_limit(S, None)
        raw = S.get_model_status()
        if raw in _INFEASIBLE_STATUSES:
            self.status = "infeasible"  # no family with <= k paths: the model X is infeasible for this k
            self.safe_paths, self.new_safe_paths = [], []
            st["status"] = self.status
            st["total_time"] = time.perf_counter() - t_start
            return []
        if not _has_solution(S):
            self.status = "timeout"
            self.safe_paths = list(self.known_blocks)
            self.new_safe_paths = []
            st["status"] = self.status
            st["timed_out"] = True
            st["total_time"] = time.perf_counter() - t_start
            return self.safe_paths
        first = self._read_cover()
        core = [P for P in first.paths if len(P) > 0]
        st["core_paths"] = len(set(core))
        engine = _TopDown(core, self, self._known_safe, deadline, self.solution_limit, [first], st, use_pool=True)
        found = engine.run()
        st["timed_out"] = engine.timed_out
        self.status = "timeout" if engine.timed_out else "ok"
        self.safe_paths = _maximal_paths(list(found) + list(self.known_blocks))
        self.new_safe_paths = [P for P in self.safe_paths if not self._known_safe(P)]
        st["status"] = self.status
        st["num_safe_paths"] = len(self.safe_paths)
        st["num_new_safe_paths"] = len(self.new_safe_paths)
        st["new_safe_paths_total_length"] = sum(len(P) for P in self.new_safe_paths)
        st["total_time"] = time.perf_counter() - t_start
        return self.safe_paths


# --------------------------------------------------------------------------------------------------
# Hook for AbstractPathModelDAG (optimization option "optimize_with_cover_safety")
# --------------------------------------------------------------------------------------------------

def model_cover_safety(model, known_safe_lists: list) -> list:
    """
    Computes the R_structural(k) safe paths of a flowpaths DAG path model (on its model graph), records the
    statistics in `model.solve_statistics` (keys `cover_safety_*`) and returns the new safe paths (lists of edges
    of the model graph). Returns [] when it does not apply.
    """
    stats = model.solve_statistics
    t0 = time.perf_counter()
    reason = None
    if getattr(model, "given_weights", None) is not None:
        reason = "the path weights are given"
    elif model.optimize_with_safety_as_subpath_constraints:
        reason = "not combined with optimize_with_safety_as_subpath_constraints"
    if reason is not None:
        stats["cover_safety_status"] = "skipped: " + reason
        return []
    constraints = []
    if len(model.subpath_constraints) > 0 and model.subpath_constraints_coverage == 1 \
            and model.subpath_constraints_coverage_length in [1, None]:
        constraints = [list(R) for R in model._get_input_subpath_constraints_model()]
    trusted = list(model._trusted_edges_for_safety_model or [])
    engine = CoverSafety(
        model.G_model, model.k, trusted_edges=trusted, subpath_constraints=constraints,
        known_safe_lists=known_safe_lists, solver_options=model.solver_options,
        time_limit=getattr(model, "cover_safety_time_limit", 30.0))
    engine.compute()
    st = engine.stats
    new = [list(P) for P in engine.new_safe_paths]
    stats["cover_safety_status"] = engine.status
    stats["cover_safety_time"] = time.perf_counter() - t0
    stats["cover_safety_ilp_calls"] = st.get("ilp_calls", 0)
    stats["cover_safety_ilp_time"] = st.get("ilp_time", 0.0)
    stats["cover_safety_num_new_safe_paths"] = len(new)
    stats["cover_safety_new_safe_paths_total_length"] = sum(
        len(model.contraction.get_expansion(edge)) for P in new for edge in P)
    model.cover_safety_paths = [[e for edge in P for e in model.contraction.get_expansion(edge)] for P in new]
    model._cover_safety_key = (model.k, tuple(tuple(P) for P in new))
    if new:
        stats["optimizations_applied"].add("optimize_with_cover_safety")
    return new


# --------------------------------------------------------------------------------------------------
# Reference: Caceres et al. (TCBB 2022), safe paths for constrained path covers (independent of the ILP)
# --------------------------------------------------------------------------------------------------

def _poset_width(H) -> int:
    """Minimum number of (possibly overlapping) paths covering all vertices of the DAG H (Dilworth)."""
    C = nx.transitive_closure_dag(H)
    B = nx.DiGraph()
    left = [("L", v) for v in C.nodes()]
    B.add_nodes_from(left)
    B.add_nodes_from(("R", v) for v in C.nodes())
    B.add_edges_from((("L", u), ("R", v)) for (u, v) in C.edges())
    M = nx.bipartite.hopcroft_karp_matching(B.to_undirected(), top_nodes=left)
    return C.number_of_nodes() - sum(1 for a in M if a[0] == "L")


def _min_path_cover_st(H, s, t) -> list:
    """An MPC of the DAG H (vertex cover), with every path extended to go from s to t."""
    C = nx.transitive_closure_dag(H)
    B = nx.Graph()
    left = [("L", v) for v in C.nodes()]
    B.add_nodes_from(left)
    B.add_nodes_from(("R", v) for v in C.nodes())
    B.add_edges_from((("L", u), ("R", v)) for (u, v) in C.edges())
    M = nx.bipartite.hopcroft_karp_matching(B, top_nodes=left)
    succ = {a[1]: M[a][1] for a in M if a[0] == "L"}
    has_pred = set(succ.values())
    paths = []
    for v in C.nodes():
        if v in has_pred:
            continue
        chain = [v]
        while chain[-1] in succ:
            chain.append(succ[chain[-1]])
        P = nx.shortest_path(H, s, chain[0])
        for a, b in zip(chain[:-1], chain[1:]):
            P += nx.shortest_path(H, a, b)[1:]
        P += nx.shortest_path(H, chain[-1], t)[1:]
        paths.append(P)
    return paths


def caceres_safe_paths_vertex(H, s, t, ell) -> list:
    """
    Maximal safe paths (vertex lists) for the constrained path covers of the DAG H with unique source s and unique
    sink t and at most `ell` paths (Caceres et al., TCBB 2022: Theorem 2 with the two-finger scan of an MPC).
    """
    E = set(H.edges())
    preds = {v: set(H.predecessors(v)) for v in H.nodes()}

    def extension_safe(P):
        # P = x_1..x_p, with x_1..x_{p-1} safe
        xp1, xp = P[-2], P[-1]
        GP = nx.DiGraph()
        GP.add_nodes_from(H.nodes())
        GP.add_edges_from(e for e in E if e != (xp1, xp))
        for i in range(1, len(P)):
            for u in preds[P[i]] - {P[i - 1]}:
                GP.add_edge(u, xp)
        if GP.out_degree(xp1) == 0 or GP.in_degree(xp) == 0:
            return True
        return _poset_width(GP) > ell

    out = []
    cache = {}
    for Q in _min_path_cover_st(H, s, t):
        x, y, m = 0, 0, len(Q) - 1
        while True:
            if y == m:
                out.append(tuple(Q[x:y + 1]))
                break
            P = tuple(Q[x:y + 2])
            if P not in cache:
                cache[P] = extension_safe(P)
            if cache[P]:
                y += 1
            else:
                out.append(tuple(Q[x:y + 1]))
                x += 1
                if x > y:
                    y = x
    uniq = sorted(set(out), key=lambda P: (-len(P), P))
    kept = []
    for P in uniq:
        if not any(len(P) <= len(Q) and any(Q[i:i + len(P)] == P for i in range(len(Q) - len(P) + 1)) for Q in kept):
            kept.append(P)
    return kept


def caceres_safe_paths(D, ell) -> list:
    """
    Caceres et al.'s maximal safe paths for the covers of all edges of the stDAG D with at most `ell` s-t paths
    (their vertex version applied to the line graph of D), as tuples of base edges (without source/sink edges).
    """
    H = nx.DiGraph()
    s_, t_ = ("__s__",), ("__t__",)
    H.add_nodes_from(D.edges())
    H.add_node(s_)
    H.add_node(t_)
    for (u, v) in D.edges():
        for w in D.successors(v):
            H.add_edge((u, v), (v, w))
        if u == D.source:
            H.add_edge(s_, (u, v))
        if v == D.sink:
            H.add_edge((u, v), t_)
    ss = set(D.out_edges(D.source)) | set(D.in_edges(D.sink))
    paths = []
    for P in caceres_safe_paths_vertex(H, s_, t_, ell):
        Q = tuple(e for e in P if e not in (s_, t_) and e not in ss)
        if Q:
            paths.append(Q)
    return _maximal_paths(paths)

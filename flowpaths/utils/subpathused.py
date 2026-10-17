"""
Partially used subpath constraints ("p-used", Bedaux 2026, notes/40): a fraction of the subpath constraints is enough.

With `subpath_constraints_used = p` (by number) or `subpath_constraints_used_length = p` (by length), a solution need
not use every subpath constraint: it must use constraints making up at least a fraction p of their number (of their
total length). A constraint $S_j$ is *used* if some solution path of weight at least `subpath_constraints_min_weight`
covers it (with the required coverage, `subpath_constraints_coverage` or `subpath_constraints_coverage_length`), as a
constraint of the default ("all-used") model. The motivation: contigs given as subpath constraints may be misassembled
(chimeric); a few wrong ones force extra paths or wrong haplotypes, and the ILP may then choose which ones to drop.

**Encoding** (on top of the default rows 7a: $\\sum_{e \\in S_j} c_e x_{e,i} \\ge \\mathrm{req}_j r_{i,j}$ and 7c: $w_i \\ge m\\,
r_{i,j}$): for every input constraint a variable $u_j \\in [0, 1]$ ("$S_j$ is used"), and

- 7b': $u_j \\le \\sum_i r_{i,j}$ (instead of $\\sum_i r_{i,j} \\ge 1$);
- 7d: $\\sum_j \\omega_j u_j \\ge R$, with $\\omega_j = 1$ and $R = \\lceil p\\,|S| \\rceil$ (by number), or $\\omega_j =
  \\ell(S_j)$ (the sum of the lengths of its edges, `length_attr`, missing lengths 1) and $R = p \\sum_j \\ell(S_j)$
  (by length).

In an integer solution $\\sum_i r_{i,j}$ is an integer, so $u_j \\le [S_j\\text{ is used}]$ and 7d says that the used
constraints reach the requirement; conversely every solution satisfying the requirement extends ($u_j = 1$ exactly for
its used constraints). So $u_j$ can be continuous (the default; `subpath_constraints_used_binary` makes them binary).
The safe lists added as subpath constraints (`optimize_with_safety_as_subpath_constraints`) stay hard
($\\sum_i r_{i,j} \\ge 1$). If no constraint can be left out (e.g. $p = 1$, or $\\lceil p |S| \\rceil = |S|$), the
model is the default one (all used), with all its optimizations.

**Soundness.** With some constraints optional, a constraint is no longer contained in every solution: it is not a safe
path, its edges are not trusted edges, and the lower bounds, feasibility checks, minimum-flow covers, component splits
and heuristics that assume every constraint holds do not apply. The models check `is_relaxed(model)` (notes/40 §2 lists
every optimization and what it does then). The feasible solutions of the relaxed model contain those of the all-used
model and are contained in those of the model without constraints, so the optimizations derived without the constraints
(safe lists of the trusted edges, objective bounds, R_agg without constraints, the width lower bounds), and every
solution of the all-used model (heuristics, MIP starts, upper bounds) stay valid.
"""

import math

from .logging import logger

# The default of the option "subpath_constraints_used_binary": the variables u_j are continuous in [0, 1] (exact, see
# the module documentation); with True they are binary
subpath_constraints_used_binary = False

# The defaults of these (exact) optimization options when some constraint may be left out (an option set by the user,
# or by a rule of the auto mode, wins): attribute name of AbstractPathModelDAG -> value. See notes/40 §3.
# Pilot (notes/40 §3; pc90, kLAE, 60 s; 21 Bedaux + 16 thesis graphs): C1 + weight order 1.76x with Gurobi (same solved),
# HiGHS +3 / +2 solved; C1 alone 1.41x / +0; clique cuts on top no gain; 0 objective mismatches.
RELAXED_DEFAULTS = {
    "optimize_with_disaggregated_subpath_constraints": True,
    "optimize_with_symmetry_breaking_weight_order": True,
}

# Relative tolerance of the requirement by length (a sum of real lengths)
LENGTH_TOLERANCE = 1e-9


def validate(used, used_length, length_attr, caller: str):
    """Checks the two parameters (the same rules as `subpath_constraints_coverage` / `_coverage_length`)."""
    for name, value in (("subpath_constraints_used", used), ("subpath_constraints_used_length", used_length)):
        if value is None and name == "subpath_constraints_used_length":
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0 < value <= 1):
            logger.error(f"{caller}: {name} must be in the range (0, 1], not {value!r}")
            raise ValueError(f"{name} must be in the range (0, 1], not {value!r}")
    if used_length is not None:
        if length_attr is None:
            logger.error(f"{caller}: If subpath_constraints_used_length is set, length_attr must be provided.")
            raise ValueError("If subpath_constraints_used_length is set, length_attr must be provided.")
        if used < 1:
            logger.error(f"{caller}: If subpath_constraints_used_length is set, you cannot set also subpath_constraints_used.")
            raise ValueError("If subpath_constraints_used_length is set, you cannot set also subpath_constraints_used.")


def constraint_weights(G, constraints: list, length_attr: str = None, by_length: bool = False) -> list:
    """The weight of every constraint (lists of edges of `G`) in the requirement: 1, or its length (the sum of the
    lengths `length_attr` of its edges, 1 if missing)."""
    if not by_length:
        return [1.0] * len(constraints)
    weights = []
    for constraint in constraints:
        total = 0.0
        for (u, v) in constraint:
            length = float(G[u][v].get(length_attr, 1)) if length_attr is not None else 1.0
            if not math.isfinite(length) or length < 0:
                raise ValueError("Constraint lengths must be finite and non-negative")
            total += length
        weights.append(total)
    return weights


def requirement(weights: list, used: float = 1, used_length: float = None):
    """
    `(required, relaxed)`: the right-hand side R of 7d (see the module documentation), and whether some constraint can be
    left out (otherwise every constraint must be used, as in the default model). By number, R = ceil(p n) (up to 1e-9).
    """
    n = len(weights)
    if n == 0:
        return 0.0, False
    if used_length is None:
        if used >= 1:
            return float(n), False
        required = math.ceil(used * n - 1e-9)
        return float(required), required < n
    total = float(sum(weights))
    required = used_length * total
    tolerance = LENGTH_TOLERANCE * max(1.0, total)
    # relaxed if leaving out the lightest constraint still meets the requirement
    relaxed = total - min(weights) >= required - tolerance
    return required, relaxed


def meets_requirement(used_flags: list, weights: list, required: float) -> bool:
    """Whether the constraints with `used_flags[j]` True make up the requirement (by their weights)."""
    reached = sum(w for flag, w in zip(used_flags, weights) if flag)
    return reached >= required - LENGTH_TOLERANCE * max(1.0, float(sum(weights)))


def is_relaxed(model) -> bool:
    """Whether some input subpath constraint of `model` may be left out (see the module documentation)."""
    return bool(getattr(model, "_subpath_constraints_relaxed", False))


def constraints_hold_entirely(model) -> bool:
    """Whether every solution of `model` covers every input subpath constraint entirely: full coverage, and none can be
    left out. The optimizations using the constraints as safe paths, trusted edges or lower bounds need this."""
    if is_relaxed(model):
        return False
    return full_coverage(model.G, model.subpath_constraints, model.subpath_constraints_coverage,
                         model.subpath_constraints_coverage_length, model.length_attr)


def full_coverage(G, constraints: list, coverage: float = 1, coverage_length: float = None,
                  length_attr: str = None) -> bool:
    """Whether coverage requires every named edge, independently of optional use.

    Length coverage one only forces positive-length elements.  Conservatively keep
    the ordinary coverage rows when any element has zero length; producers that
    assume whole constraints (trust, gap filling, cover flows, R_agg) must all use
    this predicate rather than inferring full edge coverage from the fraction alone.
    """
    if coverage_length is None:
        return coverage == 1
    positive = True
    for constraint in constraints:
        for u, v in constraint:
            length = float(G[u][v].get(length_attr, 1))
            if not math.isfinite(length) or length < 0:
                raise ValueError("Constraint lengths must be finite and non-negative")
            if length == 0:
                positive = False
    return coverage == 1 and coverage_length == 1 and positive


def option_kwargs(model) -> dict:
    """The two parameters of `model`, to pass to the models it creates internally."""
    return {"subpath_constraints_used": getattr(model, "subpath_constraints_used", 1.0),
            "subpath_constraints_used_length": getattr(model, "subpath_constraints_used_length", None)}


def relaxed_for(G, constraints: list, length_attr: str, used: float, used_length: float, caller: str = __name__) -> bool:
    """`is_relaxed` before the model is built (the child classes, before the parent constructor), and for the models that
    do not build the (M)ILP themselves (MinPathCover, MinFlowDecomp): `constraints` are lists of edges of `G` (the
    internal graph). Checks the parameters."""
    if len(constraints or []) == 0:
        return False
    validate(used, used_length, length_attr, caller)
    if used >= 1 and used_length is None:
        return False
    weights = constraint_weights(G, constraints, length_attr, by_length=used_length is not None)
    return requirement(weights, used, used_length)[1]


def used_flags(G, constraints: list, paths_edges: list, weights: list, coverage: float = 1, coverage_length: float = None,
               length_attr: str = None, min_weight: float = 0, tolerance: float = 0.001, solver_tolerance: float = 0.0) -> list:
    """
    For every constraint (a list of edges of `G`), whether a path of `paths_edges` (sets of edges) of weight at least
    `min_weight` (up to the relative `tolerance` and `solver_tolerance`) covers it with the required coverage: the
    fraction `coverage` of its edges, or `coverage_length` of its length (the lengths `length_attr`, 1 if missing).
    """
    flags = []
    for constraint in constraints:
        if coverage_length is None:
            edge_length = {e: 1 for e in constraint}
            fraction = coverage
        else:
            edge_length = {(u, v): G[u][v].get(length_attr, 1) for (u, v) in constraint}
            fraction = coverage_length
        required_length = sum(edge_length[e] for e in constraint) * fraction
        flags.append(any(
            weight >= min_weight * (1 - tolerance) - solver_tolerance
            and sum(edge_length[e] for e in constraint if e in path_edges) >= required_length - tolerance
            for path_edges, weight in zip(paths_edges, weights)))
    return flags


def solution_satisfies(G, constraints: list, paths_edges: list, weights: list, coverage: float = 1,
                       coverage_length: float = None, length_attr: str = None, min_weight: float = 0,
                       used: float = 1, used_length: float = None, tolerance: float = 0.001,
                       solver_tolerance: float = 0.0) -> bool:
    """Whether a solution (paths as sets of edges of `G`, weights) satisfies the constraints: every one is used, or
    enough of them (`used`, `used_length`, see the module documentation)."""
    flags = used_flags(G, constraints, paths_edges, weights, coverage, coverage_length, length_attr, min_weight,
                       tolerance, solver_tolerance)
    if len(constraints) == 0 or (used >= 1 and used_length is None):
        return all(flags)
    weights_c = constraint_weights(G, constraints, length_attr, by_length=used_length is not None)
    required, relaxed = requirement(weights_c, used, used_length)
    if not relaxed:
        return all(flags)
    return meets_requirement(flags, weights_c, required)


# ----------------------------------------------------------------------------------------------- speed-ups (exact)
# Option "optimize_with_forced_used_constraints": the constraints that every solution of cost at most U (every feasible
# solution, for the cover and flow decomposition models) uses anyway become hard (see forced_flags)
optimize_with_forced_used_constraints = True
# Option "optimize_with_used_constraints_cover_bound" (MinPathCover): a cover meeting the requirement, by dropping the
# critical constraints greedily (minimum flows), as an upper bound; the ILPs only for the values of k below it
optimize_with_used_constraints_cover_bound = True
# The share of the time limit (and the absolute cap, in seconds) of the greedy cover
used_constraints_cover_bound_time_fraction = 0.25
used_constraints_cover_bound_time_limit = 30.0


def forced_flags(G, constraints: list, positive_edges) -> list:
    """
    For every constraint (a list of edges of the stDAG `G`), whether it lies on every source-sink path of `G` through
    some edge of `positive_edges` (the edges that every considered solution uses with a path of at least the minimum
    weight): such a constraint is used by every considered solution, so it can be made hard. Computed with the maximal
    safe sequences via dominators (`safetypathcoverscycles.maximal_safe_sequences_via_dominators`): the extension of an
    edge e (the edges on all paths through e) is contained in a maximal one, and every maximal one is an extension.
    """
    from flowpaths.utils import safetypathcoverscycles
    if not positive_edges or not constraints:
        return [False] * len(constraints)
    seqs = [set(map(tuple, s)) for s in
            safetypathcoverscycles.maximal_safe_sequences_via_dominators(G, set(map(tuple, positive_edges)))]
    by_edge = {}
    for i, s in enumerate(seqs):
        for e in s:
            by_edge.setdefault(e, []).append(i)
    flags = []
    for c in constraints:
        edges = set(map(tuple, c))
        flags.append(len(edges) > 0 and any(edges <= seqs[i] for i in by_edge.get(tuple(c[0]), [])))
    return flags


def greedy_cover(D, required_edges: list, constraints: list, weights: list, required: float, lower_bound: int = 0,
                 deadline: float = None):
    """
    A cover of `required_edges` by source-sink paths of the stDAG `D` containing a subset of the `constraints` that
    meets the requirement (`weights`, `required`), by dropping critical constraints greedily: while the minimum cover
    with the kept constraints (one minimum flow, `constrainedcovers.edge_min_cover`) exceeds `lower_bound`, the critical
    kept constraints (whose removal lowers it; group testing) are dropped, the lightest first, as long as the kept ones
    still meet the requirement. The constraints must be contiguous (else `None` is returned). Returns `(size, paths,
    kept indices, statistics)`, paths as lists of edges of D from its source to its sink, or `None`.
    """
    import time
    from flowpaths.utils import constrainedcovers
    if not all(constrainedcovers.is_contiguous_edge_path(R) for R in constraints):
        return None
    calls = [0]

    def cover(indices):
        calls[0] += 1
        return constrainedcovers.edge_min_cover(D, required_edges=required_edges,
                                                constraints=[constraints[j] for j in indices])

    keep = list(range(len(constraints)))
    size, paths = cover(keep)
    if size is None:
        return None
    total = float(sum(weights))
    tolerance = LENGTH_TOLERANCE * max(1.0, total)
    budget = total - required + tolerance
    stats = {"size_all": size, "rounds": 0, "dropped": 0}
    while size > lower_bound and (deadline is None or time.perf_counter() < deadline):
        found, stack = [], [list(keep)]
        while stack and (deadline is None or time.perf_counter() < deadline):
            group = stack.pop()
            if min(weights[j] for j in group) > budget:
                continue
            removed = set(group)
            s, _ = cover([j for j in keep if j not in removed])
            if s is None or s >= size:
                continue
            if len(group) == 1:
                found.append(group[0])
            else:
                stack += [group[:len(group) // 2], group[len(group) // 2:]]
        found = [j for j in sorted(found, key=lambda j: (weights[j], j)) if weights[j] <= budget]
        if not found:
            break
        # drop the lightest critical constraint (the others may stop being critical without it)
        j = found[0]
        new_keep = [x for x in keep if x != j]
        new_size, new_paths = cover(new_keep)
        if new_size is None or new_size >= size:
            break
        keep, size, paths = new_keep, new_size, new_paths
        budget -= weights[j]
        stats["rounds"] += 1
        stats["dropped"] += 1
    stats["size"] = size
    stats["cover_calls"] = calls[0]
    return size, paths, keep, stats


# Option "optimize_with_constraint_clique_cuts": for sets A of pairwise-incompatible constraints (no path contains two of
# them), every path covers at most one: sum_{j in A} r[i, j] <= 1 for every path i (valid also with all-used constraints;
# the linear relaxation with paths split into fractions can otherwise cover several)
optimize_with_constraint_clique_cuts = False
# At most this many cliques (of size >= 3), found greedily
constraint_clique_cuts_max = 200


def incompatibility_cliques(G, lists: list, min_size: int = 3, max_cliques: int = constraint_clique_cuts_max) -> list:
    """
    Cliques of the incompatibility graph of `lists` (lists of edges of the DAG `G`: two are compatible iff some path
    contains both, i.e. all their edges are pairwise comparable, see `safeselection.ListCompatibility`), of size at least
    `min_size`, found greedily: from every list (most incompatible first) a clique is grown by adding the lists
    incompatible with all its members (most incompatible first). Distinct cliques only, at most `max_cliques`.
    """
    from flowpaths.utils import safeselection
    n = len(lists)
    if n < min_size:
        return []
    cp = safeselection.ListCompatibility(G, lists)
    incompatible = [set() for _ in range(n)]
    for a in range(n):
        for b in range(a + 1, n):
            if not (cp.compatible(a, b) and cp.compatible(b, a)):
                incompatible[a].add(b)
                incompatible[b].add(a)
    order = sorted(range(n), key=lambda j: (-len(incompatible[j]), j))
    cliques, seen = [], set()
    for start in order:
        if len(incompatible[start]) < min_size - 1:
            continue
        clique = [start]
        candidates = set(incompatible[start])
        while candidates:
            nxt = max(candidates, key=lambda j: (len(incompatible[j] & candidates), -j))
            clique.append(nxt)
            candidates &= incompatible[nxt]
        key = frozenset(clique)
        if len(clique) >= min_size and key not in seen:
            seen.add(key)
            cliques.append(sorted(clique))
            if len(cliques) >= max_cliques:
                break
    return cliques

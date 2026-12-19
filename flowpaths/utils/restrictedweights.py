"""
**Restricted-weight probe** of the loop over $k$ of [`MinFlowDecomp`](minimum-flow-decomposition.md) (option
`optimize_with_restricted_weights_probe`).

When the loop over $k$ reaches $k$, no decomposition with fewer than $k$ paths exists (every smaller $k$ was proved
infeasible, or skipped by a proven lower bound). So any decomposition into $k$ paths is optimal, whatever produced it.
Before the kFlowDecomp ILP at $k$, the probe solves the MFDW model of `flowpaths/utils/mfdbounds.py` (SEA 2024: one
integer flow per weight of a set $W$, no products of variables, no symmetry between paths) with exactly $k$ paths,
for small candidate sets $W$ (`restricted_weights_set`, in order):

- `"flows"`: the distinct positive flow values of the constrained edges;
- `"flows_diffs"`: these and the differences $|f(e) - f(e')|$ of an edge $e$ entering and an edge $e'$ leaving the same
  node (a path entering by $e$ and leaving by $e'$, when all other paths through $e$ also use $e'$, or conversely, has
  such a weight);
- `"flows_pow2"`: the flow values and the powers of two up to the largest one (the MFDW default weights);
- an explicit list of numbers.

The paths of weight $w$ of a decomposition with all weights in $W$ form an integer flow, and conversely, so the probe is
feasible iff some decomposition into $k$ paths has all its weights in $W$ (its solutions merge identical paths, so they
have at most $k$ paths). A solution found is optimal (*sound* for any $W$); if the probe is infeasible or times out
(budget: `restricted_weights_time_fraction` of the remaining time, at most `restricted_weights_time_limit` seconds, for all
sets at this $k$), the kFlowDecomp model is solved with the remaining time, and only time is lost. A solution that is
not a valid decomposition (numerics) is not used. The probe is skipped at $k$ when the MFDW run before the loop
(`optimize_with_mfdw`), over a superset of $W$, was solved to optimality or proved infeasible for $k$ paths: it cannot
find anything new.

Integer flow values only (MFDW). The probe with subpath constraints (dev/all's layered engine, the kFlowDecomp model with
a weight domain) is not part of this module. Theory and experiments: notes/17 of the research workspace.
"""

import copy
import time

from . import mfdbounds
from .logging import logger

RESTRICTED_WEIGHT_SETS = ("flows", "flows_diffs", "flows_pow2")


def candidate_weights(stG, flows: dict, method) -> list:
    """The candidate weight set $W$ (sorted positive integers) of `method` (see `RESTRICTED_WEIGHT_SETS`, or an explicit
    list of numbers) for the integer flow values `flows` of the constrained edges of the stDAG `stG`."""
    if isinstance(method, (list, tuple)):
        return sorted({int(round(w)) for w in method if w > 0})
    if method not in RESTRICTED_WEIGHT_SETS:
        logger.error(f"{__name__}: restricted_weights_set must contain only {RESTRICTED_WEIGHT_SETS}, not {method!r}")
        raise ValueError(f"restricted_weights_set must contain only {RESTRICTED_WEIGHT_SETS}, not {method!r}")
    base = sorted({int(round(f)) for f in flows.values() if f > 0})
    if method == "flows" or len(base) == 0:
        return base
    if method == "flows_pow2":
        return mfdbounds.get_mfdw_default_weights(flows)
    values = set(base)
    for v in stG.nodes():
        if v == stG.source or v == stG.sink:
            continue
        ins = [flows[e] for e in stG.in_edges(v) if flows.get(e, 0) > 0]
        outs = [flows[e] for e in stG.out_edges(v) if flows.get(e, 0) > 0]
        for a in ins:
            for b in outs:
                if a != b:
                    values.add(int(round(abs(a - b))))
    return sorted(values)


def _stages(method) -> list:
    """The candidate sets, tried in this order: a set name, a comma-separated string of names, or a list whose items
    are names or lists of numbers (a list of numbers alone is one explicit set)."""
    if isinstance(method, str):
        return [m.strip() for m in method.split(",") if m.strip()]
    if isinstance(method, (list, tuple)) and method and all(not isinstance(x, (list, tuple, str)) for x in method):
        return [list(method)]
    return list(method)


def run_probe(mfd, fd_model, k: int):
    """
    The probe at $k$ (module documentation), called by the loop over $k$ of `mfd` (a `MinFlowDecomp` for which the
    probe applies) with the kFlowDecomp model `fd_model` built for $k$, before solving it. Returns the MFDW model that
    found a decomposition into $k$ paths (optimal), and otherwise `fd_model`, whose time limit is reduced to the
    remaining time. Statistics: `restricted_weights_*` in `mfd._bounds_statistics`.
    """
    stats = mfd._bounds_statistics
    fraction = mfd.optimization_options.get("restricted_weights_time_fraction", mfd.restricted_weights_time_fraction)
    cap = mfd.optimization_options.get("restricted_weights_time_limit", mfd.restricted_weights_time_limit)
    remaining = mfd.time_limit - mfd.solve_time_elapsed
    deadline = time.perf_counter() + max(0.0, min(fraction * remaining, cap if cap is not None else float("inf")))

    if mfd._restricted_weights is None:
        start_time = time.perf_counter()
        stG = mfd._st_graph()
        flows = mfdbounds.get_constrained_flows(stG, mfd.flow_attr, mfd.edges_to_ignore)
        mfd._restricted_weights = [(method if isinstance(method, str) else "list", candidate_weights(stG, flows, method))
                                   for method in _stages(mfd.optimization_options.get("restricted_weights_set", mfd.restricted_weights_set))]
        stats["restricted_weights_size"] = {name: len(weights) for name, weights in mfd._restricted_weights}
        stats["restricted_weights_time"] = time.perf_counter() - start_time

    tried = []
    for name, weights in mfd._restricted_weights:
        if len(weights) == 0 or any(set(weights) <= set(previous) for previous in tried):
            # (empty, or a subset of a set already tried at this k: infeasible or timed out)
            continue
        reason = None
        if mfd._mfdw_decides(k, weights):
            reason = "mfdw_" + ("optimal" if stats.get("mfdw_optimal") else "infeasible")
        budget = min(deadline, time.perf_counter() + (mfd.time_limit - mfd.solve_time_elapsed)) - time.perf_counter()
        if reason is None and not budget > 0:
            reason = "no_time"
        if reason is not None:
            stats.setdefault("restricted_weights_probe_skipped", []).append([k, name, reason])
            continue
        tried.append(weights)
        solver_options = copy.deepcopy(mfd.solver_options)
        if budget < float("inf"):
            solver_options["time_limit"] = budget
        probe_start = time.perf_counter()
        probe = mfdbounds.MFDWModel(G=mfd.G, flow_attr=mfd.flow_attr, edges_to_ignore=mfd.edges_to_ignore,
                                    weights=weights, lowerbound=k, upperbound=k, solver_options=solver_options)
        probe.solve()
        status = "solved" if probe.is_solved() else str(probe.solve_statistics.get("mfdw_status"))
        elapsed = time.perf_counter() - probe_start
        stats["restricted_weights_probe_calls"] = stats.get("restricted_weights_probe_calls", 0) + 1
        stats["restricted_weights_probe_time"] = stats.get("restricted_weights_probe_time", 0.0) + elapsed
        stats.setdefault("restricted_weights_probe_status", []).append([k, name, status, round(elapsed, 4)])
        if probe.is_solved() and not probe.is_valid_solution():
            # (numerically invalid: not used, E42 in the research notes)
            stats["restricted_weights_probe_status"][-1][2] = "invalid"
            logger.warning(f"{__name__}: the restricted-weight probe returned an invalid solution at k = {k}; not used")
        elif probe.is_solved() and len(probe.get_solution()["paths"]) <= k:
            stats["restricted_weights_probe_certified"] = k
            stats["restricted_weights_probe_certified_set"] = name
            logger.info(f"{__name__}: the restricted-weight probe ({name}) found a decomposition into k = {k} paths (optimal)")
            return probe
    # The kFlowDecomp model gets the remaining time
    remaining = mfd.time_limit - mfd.solve_time_elapsed
    if remaining < float("inf") and getattr(fd_model, "solver", None) is not None and len(tried) > 0:
        fd_model.solver.set_time_limit(max(remaining, 1e-3))
    return fd_model

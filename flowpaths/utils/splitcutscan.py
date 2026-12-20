r"""
**Cut scan and saturated weight classes** of MinFlowDecomp (`use_split_cut_scan_lowerbound`,
`optimize_with_split_weight_classes`), for hard integer instances (see the gate in `minflowdecomp.py`).

- *Cut scan* (lower bound, no ILP): the mandatory-free antichain bound $k \ge t + \lceil W/2 \rceil$ of
  `flowpaths/utils/splitfreecover.py` is evaluated at every one-crossing cut of `splitweights.one_crossing_cuts` (also
  the narrower level cuts), not only at a widest one. When a cut is saturated at the current bound ($W = 2j$,
  $j = k - t \le$ `split_cut_scan_max_extra`), the empty-guard pairing test of `flowpaths/utils/splitpair.py` may prove
  that no decomposition into $k$ paths exists; by integer padding up to the source flow this also excludes fewer
  paths, so the bound becomes $k + 1$. Every retained bound has a physical cut and an antichain certificate
  (statistics `split_cut_scan_certificates`, `split_cut_scan_pair_exclusions`).
- *Weight classes* (exact decision of k in the loop): at a saturated cut, the model of `flowpaths/utils/splitclasses.py`
  routes the complete finite domains of the free path weights; a solution is a decomposition into k paths, an
  infeasibility excludes k. The cut with the smallest estimated model is chosen.

Unknown / time limit never excludes a k. Time: the scan within `split_cut_scan_time_limit` seconds and 5% of the
remaining time, each weight-class decision within `split_weight_classes_time_limit` seconds and 25% of the remaining
time. (Research branch, November 2026: the cut scan alone certified a simulated OPT 18 instance that timed out at
60 s; independent replays of 20,416 recorded cut bounds.)
"""
import math
from numbers import Integral, Real
import time

from . import splitclasses
from .splitfreecover import _anchor_free_cover
from .splitpair import conditional_pair_conflict
from .splitweights import one_crossing_cuts

DEFAULTS = {
    "split_cut_scan_time_limit": 1.0,
    "split_cut_scan_max_extra": 5,
    "split_weight_classes_time_limit": 10.0,
    "split_weight_classes_max_values": 512,
    "split_weight_classes_max_columns": 20_000,
}


def validate_options(options):
    """Reject malformed explicit numeric options even when a stage is disabled."""
    for name, default in DEFAULTS.items():
        if name not in options:
            continue
        value = options[name]
        if isinstance(default, int):
            valid = isinstance(value, Integral) and not isinstance(value, bool) and value > 0
        else:
            valid = isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
        if not valid:
            raise ValueError(f"invalid {name}: {value!r}")


def _deadline(mfd, cap, fraction):
    now = time.perf_counter()
    remaining = max(0.0, mfd.time_limit - mfd.solve_time_elapsed)
    return now + min(cap, fraction * remaining)


def _prepare(mfd, lower, outer_deadline=float("inf")):
    if hasattr(mfd, "_split_cut_scan_data"):
        return mfd._split_cut_scan_data
    mfd._split_cut_scan_data = None
    stats = mfd._bounds_statistics
    if mfd.weight_type is not int or mfd.subpath_constraints or mfd.edges_to_ignore:
        stats["split_cut_scan_scope"] = "out of scope"
        return None
    deadline = min(outer_deadline, _deadline(mfd, mfd.optimization_options.get("split_cut_scan_time_limit", DEFAULTS["split_cut_scan_time_limit"]), 0.05))
    start = time.perf_counter()
    records, exclusions = [], []
    bound, data = lower, None
    try:
        data = splitclasses._problem(mfd.G, mfd.flow_attr, deadline)
        if data is None:
            stats["split_cut_scan_scope"] = "zero flow"
            return None
        cuts = one_crossing_cuts(data["H"], data["positive"], with_edges=True, deadline=deadline)
        for name, values, edges in cuts:
            splitclasses._check(deadline)
            C = [e for e in edges if e in data["positive"]]
            _, W, Q = _anchor_free_cover(data["H"], data["positive"], C,
                                         deadline=deadline, with_antichain=True)
            splitclasses._check(deadline)
            record = dict(name=name, anchor=C, antichain=Q, t=len(C), W=W)
            records.append(record)
            bound = max(bound, len(C) + (W + 1) // 2)
            # Test immediately, so scanning more cuts cannot starve a cheap
            # complete pairing certificate on a previously visited cut.
            j = bound - len(C)
            if 1 <= j <= mfd.optimization_options.get("split_cut_scan_max_extra", DEFAULTS["split_cut_scan_max_extra"]) and W == 2 * j and bound < data["total"]:
                proof = conditional_pair_conflict(data["positive"], C, Q, [], data["reach"], bound, deadline)
                if proof["status"] == "infeasible":
                    exclusions.append(dict(k=bound, cut=name, proof=proof))
                    bound += 1
        stats["split_cut_scan_scope"] = "prepared"
    except ValueError:
        # Out-of-scope flows/graphs are handled by the ordinary entry point.
        stats["split_cut_scan_scope"] = "out of scope"
        return None
    except splitclasses._Limit:
        stats["split_cut_scan_scope"] = "time limit"
    finally:
        stats.update(split_cut_scan_seconds=time.perf_counter() - start,
                     split_cut_scan_cuts=len(records), split_cut_scan_lowerbound=bound,
                     split_cut_scan_certificates=records, split_cut_scan_pair_exclusions=exclusions)
    if data is not None:
        data.update(candidates=records, lower=bound)
        mfd._split_cut_scan_data = data
    return mfd._split_cut_scan_data


def mfd_lower_bound(mfd, lower):
    """The cut-scan lower bound (at least `lower`; called by `MinFlowDecomp.get_lowerbound_k` when it applies)."""
    upper = mfd._incumbent_upper_bound()
    if upper is not None and upper <= lower:
        mfd._bounds_statistics["split_cut_scan_scope"] = "already certified"
        return lower
    data = _prepare(mfd, lower)
    return max(lower, data["lower"]) if data else lower


def mfd_decide_k(mfd, k):
    """The weight-class decision of k: ("infeasible", None), ("solved", decomposition) or (None, None) (unknown)."""
    start = time.perf_counter()
    deadline = _deadline(mfd, mfd.optimization_options.get("split_weight_classes_time_limit", DEFAULTS["split_weight_classes_time_limit"]), 0.25)
    data = _prepare(mfd, k, deadline)
    if data is None:
        return None, None
    result, selected = dict(status="unknown", reason="no saturated cut"), None
    try:
        splitclasses._check(deadline)
        if k < data["lower"]:
            result = dict(status="infeasible", reason="cut scan bound")
        else:
            # Selection and domain preparation are charged to this same stage.
            selection_deadline = min(deadline, start + mfd.optimization_options.get("split_cut_scan_time_limit", DEFAULTS["split_cut_scan_time_limit"]))
            best = None
            for p in data["candidates"]:
                if time.perf_counter() >= selection_deadline:
                    break
                j = k - p["t"]
                if not 1 <= j <= mfd.optimization_options.get("split_cut_scan_max_extra", DEFAULTS["split_cut_scan_max_extra"]) or p["W"] != 2 * j:
                    continue
                try:
                    prep = splitclasses.prepare_saturated(data, p["anchor"], p["antichain"], k,
                        selection_deadline, max_values=mfd.optimization_options.get("split_weight_classes_max_values", DEFAULTS["split_weight_classes_max_values"]),
                        max_columns=mfd.optimization_options.get("split_weight_classes_max_columns", DEFAULTS["split_weight_classes_max_columns"]))
                except splitclasses._Limit:
                    continue
                score = (prep["estimated_columns"], len(prep["values"]))
                if best is None or score < best[0]:
                    best = (score, prep, p["name"])
            if best is not None:
                selected = best[2]
                result = splitclasses._solve_prepared(data, best[1], mfd.solver_options, deadline,
                    mfd.optimization_options.get("split_weight_classes_max_columns", DEFAULTS["split_weight_classes_max_columns"]))
    except splitclasses._Limit as error:
        result = dict(status="unknown", reason=str(error))
    mfd._bounds_statistics.setdefault("split_weight_class_decisions", []).append(dict(
        k=k, cut=selected, seconds=time.perf_counter() - start, **{key: value for key, value in result.items()
                                                                 if key not in ("paths", "k")}))
    if result["status"] == "feasible":
        return "solved", splitclasses._Solution(result)
    if result["status"] == "infeasible":
        return "infeasible", None
    # None asks the ordinary split / layered stages to continue, with current
    # remaining time. A prototype timeout is never a global infeasibility.
    return None, None

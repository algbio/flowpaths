"""Exact integer bounds propagation for fixed labeled DAG path domains.

Opt-in minimum-decomposition precheck. See notes/astra_reassessment.md.
No positivity of a structural path's weight is assumed.
"""
from dataclasses import dataclass


@dataclass
class IntervalResult:
    required: list
    allowed: list
    lower: list
    upper: list
    infeasible: bool = False
    reason: str = ""
    rounds: int = 0


def propagate_intervals(reach, required, allowed, exact, lower, upper,
                        total_weight=None, max_rounds=50):
    """Preserve every feasible integer weighted path tuple in the input domains.

    ``exact`` maps edge indices to nonnegative integer observations. All arrays
    refer to the same fixed labels, including optional unanchored layers. The
    caller may provide a certified equality sum(weights)=total_weight. Its
    validity is a caller precondition, not inferred from partial observations.
    """
    arrays = (required, allowed, lower, upper)
    if len({len(a) for a in arrays}) != 1:
        raise ValueError("Layer arrays must have the same length")
    if any(not isinstance(v, int) or v < 0
           for a in (lower, upper, list(exact.values())) for v in a):
        raise ValueError("Only nonnegative exact integers are supported")
    if total_weight is not None and (not isinstance(total_weight, int) or total_weight < 0):
        raise ValueError("Total weight must be a nonnegative integer")
    result = IntervalResult(*[list(a) for a in arrays])
    req, allow, lo, hi = result.required, result.allowed, result.lower, result.upper
    k = len(req)

    def fail(reason):
        result.infeasible = True
        result.reason = reason
        return result

    for iteration in range(max_rounds):
        result.rounds = iteration + 1
        old = (tuple(req), tuple(allow), tuple(lo), tuple(hi))
        for j in range(k):
            allow[j] &= reach.comparable(req[j])
            if req[j] & ~allow[j] or lo[j] > hi[j]:
                return fail("Empty required-path or weight domain")
        if total_weight is not None:
            sum_lo, sum_hi = sum(lo), sum(hi)
            if sum_lo > total_weight or sum_hi < total_weight:
                return fail("Total weight outside the sum of intervals")
            # Use simultaneous old bounds: stale bounds can only weaken a rule.
            old_lo, old_hi = lo[:], hi[:]
            for j in range(k):
                lo[j] = max(lo[j], total_weight - (sum_hi - old_hi[j]))
                hi[j] = min(hi[j], total_weight - (sum_lo - old_lo[j]))
        for edge, flow in exact.items():
            bit = 1 << edge
            candidates = [j for j in range(k) if allow[j] & bit]
            mandatory = {j for j in candidates if req[j] & bit}
            sum_hi = sum(hi[j] for j in candidates)
            sum_lo = sum(lo[j] for j in mandatory)
            if sum_lo > flow or sum_hi < flow:
                return fail("Edge flow outside the sum of contribution intervals")
            old_lo, old_hi = lo[:], hi[:]
            for j in candidates:
                if j in mandatory:
                    lo[j] = max(lo[j], flow - (sum_hi - old_hi[j]))
                    hi[j] = min(hi[j], flow - (sum_lo - old_lo[j]))
                elif sum_hi - old_hi[j] < flow:
                    req[j] |= bit
                    lo[j] = max(lo[j], flow - (sum_hi - old_hi[j]))
                    hi[j] = min(hi[j], flow - sum_lo)
                elif old_lo[j] + sum_lo > flow:
                    allow[j] &= ~bit
        if any(lo[j] > hi[j] or req[j] & ~allow[j] for j in range(k)):
            return fail("Empty interval or required incidence excluded")
        if old == (tuple(req), tuple(allow), tuple(lo), tuple(hi)):
            break
    return result


def mfd_pool_precheck(pool, before, k):
    """Necessary integer-domain check; never changes the pool's layer anchors.

    Only the infeasibility conclusion is consumed by MinFlowDecomp. Free-layer
    padding is local to these arrays and is not a collection of safe lists.
    Unsupported contracts return None rather than manufacture integer bounds.
    """
    import math
    from . import safetypropagation as sp

    if pool.weight_type is not int or pool.allow_empty_paths:
        return None
    if sp._skip_reason(pool) is not None or before.infeasible or before.p > k:
        return None
    # Keep this opt-in integration independent of the older length/partial-use
    # safety gates. Full cardinality requirements have ordinary path witnesses.
    for j in range(pool.num_input_subpath_constraints):
        if (pool._subpath_constraint_is_soft(j) or pool.subpath_constraints_coverage < 1
                or pool.subpath_constraints_coverage_length is not None):
            return None
    reach = sp._reach(pool)
    exact = sp._exact_by_index(pool, reach)
    if not exact or any(not math.isfinite(f) or f < 0 or int(f) != f for f in exact.values()):
        return None
    exact = {e: int(f) for e, f in exact.items()}
    minimum = pool._get_subpath_constraints_min_weight(int) if pool.subpath_constraints else 0
    # A counted path's weight cannot exceed the largest exact observation. An
    # entirely ignored witness can be clipped to its required minimum instead.
    upper_bound = max(max(exact.values()), math.ceil(minimum))
    if any(not math.isfinite(w) or w < 0 or int(w) != w for w in before.weights.values()):
        return None
    required = before.req + [0] * (k - before.p)
    allowed = before.allowed + [reach.full] * (k - before.p)
    lower = [int(before.weights.get(j, 0)) for j in range(k)]
    upper = [int(before.weights.get(j, upper_bound)) for j in range(k)]
    source_edges = [reach.edge_index[e] for e in pool.G_model.out_edges(pool.G_model.source)]
    total = sum(exact[e] for e in source_edges) if all(e in exact for e in source_edges) else None
    return propagate_intervals(reach, required, allowed, exact, lower, upper, total)

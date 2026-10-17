"""Exact integer bounds propagation for fixed labeled DAG path domains.

Research prototype, not enabled in any model. See notes/astra_reassessment.md.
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

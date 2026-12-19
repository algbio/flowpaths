"""Optional guarded split-pair cuts for exact positive integer flow decomposition.

Let C be a positive one-crossing anchor with t physical edges, k=t+j, and Q
an antichain of 2j edges. Under the explicit guard s[a]=0 for a in S, each Q
edge whose flow is not a subset sum of compatible C-minus-S singleton weights
needs a free carrier. Thus all 2j free carriers are active, each Q edge has
exactly one, and exactly j anchors split into two carriers each. A carrier's
positive weight is its Q-edge flow minus compatible singleton weights, and
is at most max(f(C))-1. Every actual solution therefore induces a perfect
pairing of Q, assigning distinct physical anchors to pairs with complementary
carrier weights, and selecting every anchor in S. Exhaustive failure proves
sum(s[a] for a in S)>=1 (D3). This is valid for every integer solution of the
canonical anchored SplitMFDWModel, including existing free-layer labels.

Equal anchor values remain separate physical copies. Compatible-anchor sets
and residual domains are overapproximations: pairing existence is not a
primal certificate. LP values are never treated as fixings. A partial search,
resource cap or timeout never supplies an exclusion. Already completed guarded
proofs remain valid if a later enumeration step exhausts its budget. Empty S
certifies full-model infeasibility. Used by the cut-anchored decision of MinFlowDecomp
(optimize_with_anchored_split, flowpaths/utils/splitfreecover.py), within at most 1 s.
"""

from collections import deque
from functools import lru_cache
from numbers import Integral
import math
import time

MAX_BITS = 2_000_000
MAX_WIDTH = 20
MAX_STATES = 100_000
_REVERSE_BYTE = bytes(int(f'{i:08b}'[::-1], 2) for i in range(256))


class _Limit(Exception):
    pass


def _reflect(bits, pivot):
    """Map bit b to pivot-b, for 0 <= b <= pivot, exactly."""
    nbytes = (pivot + 8) // 8
    reverse = int.from_bytes(bits.to_bytes(nbytes, 'little').translate(_REVERSE_BYTE), 'big')
    return reverse >> (8 * nbytes - pivot - 1)


def conditional_pair_conflict(flows, anchor, antichain, excluded, reach, k, deadline):
    """Test a necessary condition under the explicit guard s[a] == 0 (a in S).

    Parameters are a complete original edge->integer-flow mapping, an ordered
    positive one-crossing anchor cut, an edge antichain Q, physical anchor
    indices S, global reachability (including identity), exact positive path
    count k, and an absolute time.perf_counter() deadline.  Reachability may be
    a conservative superset and may include additional artificial routing
    edges.  The caller must ensure it omits no actual model route.

    Invalid graph/cut/antichain/guard inputs raise ValueError.  A false
    mandatory-free premise or wrong antichain size is not_applicable.  The
    only conclusive negative status is infeasible.  Deadline/resource limits
    return unknown, including when reached after otherwise finishing a proof.
    Hard real-time limits additionally require an outer process watchdog.
    """
    start = time.perf_counter()
    if not isinstance(deadline, (int, float)) or math.isnan(deadline):
        raise ValueError('absolute perf_counter deadline required')

    def check():
        if time.perf_counter() >= deadline:
            raise _Limit('deadline')

    def finish(status, **details):
        check()
        return dict(status=status, **details, wall=time.perf_counter() - start)

    try:
        check()
        if not isinstance(k, Integral) or isinstance(k, bool) or k < 0:
            raise ValueError('nonnegative integer k required')
        k = int(k)
        f = {}
        adjacency, predecessors = {}, {}
        for edge, value in flows.items():
            check()
            if not isinstance(edge, tuple) or len(edge) != 2 or edge[0] == edge[1]:
                raise ValueError('simple directed edge tuples required')
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
                raise ValueError('nonnegative integer flows required')
            u, v = edge
            f[edge] = int(value)
            adjacency.setdefault(u, []).append(v)
            adjacency.setdefault(v, [])
            predecessors.setdefault(v, []).append(u)
            predecessors.setdefault(u, [])
        indegree = {v: len(predecessors[v]) for v in adjacency}
        todo = deque(v for v, d in indegree.items() if not d)
        order = []
        while todo:
            check()
            u = todo.popleft()
            order.append(u)
            for v in adjacency[u]:
                indegree[v] -= 1
                if not indegree[v]:
                    todo.append(v)
        if len(order) != len(adjacency):
            raise ValueError('DAG required')
        for v in order:
            check()
            if v not in reach or v not in reach[v]:
                raise ValueError('reachability must include each vertex and identity')
            if predecessors[v] and adjacency[v] and sum(f[u, v] for u in predecessors[v]) != sum(f[v, w] for w in adjacency[v]):
                raise ValueError('conserved original flows required')
        # Check that supplied reachability contains every positive exact-edge
        # route.  Additional ignored/artificial routes remain the caller's
        # validated contract; extra reachability can only weaken this oracle.
        actual = {}
        for u in reversed(order):
            check()
            descendants = {u}
            for v in adjacency[u]:
                if f[u, v] > 0:
                    descendants.update(actual[v])
            if not descendants.issubset(reach[u]):
                raise ValueError('reachability omits a positive-flow route')
            actual[u] = descendants

        C = tuple(tuple(e) for e in anchor)
        Q = tuple(tuple(e) for e in antichain)
        if not C or len(C) != len(set(C)) or any(f.get(e, 0) <= 0 for e in C):
            raise ValueError('distinct positive anchor edges required')
        if len(Q) != len(set(Q)) or any(f.get(e, 0) <= 0 for e in Q):
            raise ValueError('distinct positive antichain edges required')
        supplied = tuple(excluded)
        if any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(C) for i in supplied):
            raise ValueError('excluded must contain physical anchor indices')
        S = tuple(sorted(set(int(i) for i in supplied)))
        if len(S) != len(supplied):
            raise ValueError('duplicate excluded anchor indices')
        cut = set(C)
        low, high = {}, {}
        for v in order:
            check()
            incoming = [u for u in predecessors[v] if f[u, v] > 0]
            if incoming:
                low[v] = min(low[u] + ((u, v) in cut) for u in incoming)
                high[v] = max(high[u] + ((u, v) in cut) for u in incoming)
            else:
                low[v] = high[v] = 0
            if incoming and not any(f[v, w] > 0 for w in adjacency[v]) and (low[v], high[v]) != (1, 1):
                raise ValueError('anchor must cross every positive path exactly once')
        for i, e in enumerate(Q):
            check()
            for h in Q[i + 1:]:
                if h[0] in reach[e[1]] or e[0] in reach[h[1]]:
                    raise ValueError('Q must be an edge antichain in global reachability')
        j = k - len(C)
        if j < 0:
            raise ValueError('k must be at least the anchor size')
        details = dict(k=k, j=j, width=len(Q), anchor=C, antichain=Q, excluded=S)
        if len(Q) != 2 * j:
            return finish('not_applicable', reason='width_not_2j', **details)
        if len(Q) > MAX_WIDTH or max(f[e] for e in C + Q) > MAX_BITS:
            raise _Limit('resource_cap')
        if len(S) > j:
            return finish('infeasible', reason='too_many_split_anchors', states=0, **details)
        if not j:
            return finish('feasible_relaxation', reason='empty_pairing', states=1, witness=[], **details)

        excluded_set = set(S)
        U = max(f[e] for e in C) - 1
        compatible, domains = [], []
        for e in Q:
            check()
            ids = [a for a, c in enumerate(C)
                   if e == c or c[0] in reach[e[1]] or e[0] in reach[c[1]]]
            compatible.append(set(ids))
            target = f[e]
            bits = 1
            mask = (1 << (target + 1)) - 1
            for a in ids:
                check()
                weight = f[C[a]]
                if a not in excluded_set and weight <= target:
                    bits |= (bits << weight) & mask
            if (bits >> target) & 1:
                return finish('not_applicable', reason='edge_not_mandatory', edge=e, **details)
            domains.append(_reflect(bits, target) & ~1 & ((1 << (U + 1)) - 1))
        check()
        reflected = [_reflect(d, U) for d in domains]
        triples, adj = [], [[] for _ in Q]
        for i in range(len(Q)):
            for h in range(i + 1, len(Q)):
                for a in sorted(compatible[i] & compatible[h]):
                    check()
                    shift = U - f[C[a]]
                    other = reflected[h] >> shift if shift >= 0 else reflected[h] << -shift
                    if domains[i] & other:
                        triples.append((i, h, a))
                        adj[i].append((h, a))
                        adj[h].append((i, a))
        states = 0
        forced_mask = sum(1 << a for a in S)

        @lru_cache(None)
        def search(mask, used):
            nonlocal states
            check()
            states += 1
            if states > MAX_STATES:
                raise _Limit('state_cap')
            if not mask:
                return () if used & forced_mask == forced_mask else None
            if (forced_mask & ~used).bit_count() > mask.bit_count() // 2:
                return None
            choices = []
            for i in range(len(Q)):
                if (mask >> i) & 1:
                    options = [(h, a) for h, a in adj[i] if (mask >> h) & 1 and not (used >> a) & 1]
                    if not options:
                        return None
                    choices.append((len(options), i, options))
            _, i, options = min(choices)
            for h, a in options:
                tail = search(mask ^ (1 << i) ^ (1 << h), used | (1 << a))
                if tail is not None:
                    return ((i, h, a),) + tail
            return None

        witness = search((1 << len(Q)) - 1, 0)
        return finish('infeasible' if witness is None else 'feasible_relaxation',
                      reason='no_guarded_pairing' if witness is None else 'pairing_exists',
                      domain_sizes=[d.bit_count() for d in domains], triples=triples,
                      states=states, witness=witness, **details)
    except _Limit as exc:
        return dict(status='unknown', reason=str(exc), wall=time.perf_counter() - start)


def static_pair_conflicts(stG, flows, anchor, k, deadline, max_cuts=500):
    """Enumerate small guarded conflicts within a shared absolute deadline.

    The caller supplies a validated complete conserved integer-flow DAG and
    canonical positive one-crossing anchor. The conditional oracle rechecks
    its scope before each proof. Only an unconditional mandatory antichain of
    width exactly 2j is used. Guards are enumerated in cardinality/index order
    up to size j; supersets of a proved conflict need no stronger row.

    ``certificates`` contains only completed proofs. ``infeasible`` is true
    only for a certified empty guard. A ``complete`` status means the finite
    chosen guard enumeration finished, not that the original model is feasible.
    Partial results keep their already proved cuts. All preprocessing and row
    insertion time must be charged to the caller's native model budget.
    """
    import itertools
    import networkx as nx
    from .splitfreecover import _anchor_free_cover

    start = time.perf_counter()
    if not isinstance(deadline, (int, float)) or math.isnan(deadline):
        raise ValueError('absolute perf_counter deadline required')
    if isinstance(max_cuts, bool) or not isinstance(max_cuts, Integral) or not 0 <= max_cuts <= 500:
        raise ValueError('max_cuts must be an integer in [0, 500]')
    if isinstance(k, bool) or not isinstance(k, Integral) or k < len(anchor):
        raise ValueError('integer k at least the anchor size required')
    j = int(k) - len(anchor)
    result = dict(status='not_applicable', calls=0, cuts=0, certificates=[],
                  infeasible=False, width=0, antichain=[], skipped_supersets=0)

    def finish(status, reason=None):
        result.update(status=status, reason=reason, elapsed=time.perf_counter()-start)
        return result

    def expired():
        return time.perf_counter() >= deadline

    if expired():
        return finish('partial', 'deadline')
    if not max_cuts:
        return finish('partial', 'cut_cap')
    if j <= 0:
        return finish('not_applicable', 'no_free_layers')
    if 2*j > MAX_WIDTH or any(flows[a] > MAX_BITS for a in anchor):
        return finish('unknown', 'resource_cap')
    _, width, antichain = _anchor_free_cover(
        stG, flows, anchor, deadline=deadline, with_antichain=True)
    result.update(width=width, antichain=antichain)
    if expired():
        return finish('partial', 'deadline')
    if width != 2*j:
        return finish('not_applicable', 'width_not_2j')
    live = nx.DiGraph(stG)
    live.remove_edges_from(e for e, f in flows.items() if f == 0)
    reach = {}
    for v in live:
        if expired():
            return finish('partial', 'deadline')
        reach[v] = nx.descendants(live, v) | {v}
    conflicts = []
    omitted = False
    for size in range(j+1):
        for guard in itertools.combinations(range(len(anchor)), size):
            if expired():
                return finish('partial', 'deadline')
            if result['cuts'] >= max_cuts:
                return finish('partial', 'cut_cap')
            guard_set = frozenset(guard)
            if any(previous <= guard_set for previous in conflicts):
                result['skipped_supersets'] += 1
                continue
            proof = conditional_pair_conflict(flows, anchor, antichain, guard, reach, k, deadline)
            result['calls'] += 1
            # Unknown is never a conflict, including a search finishing late.
            if proof['status'] != 'infeasible':
                omitted |= proof['status'] == 'unknown'
                continue
            conflicts.append(guard_set)
            result['cuts'] += 1
            result['certificates'].append(proof)
            if not guard:
                result['infeasible'] = True
                return finish('infeasible', 'empty_guard')
    return finish('partial' if omitted else 'complete', 'oracle_omission' if omitted else None)

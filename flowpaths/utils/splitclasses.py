"""
**Saturated weight classes** of MinFlowDecomp (`optimize_with_split_weight_classes`, used by
`flowpaths/utils/splitcutscan.py`): an exact decision of k for positive integer MFD at a saturated one-crossing cut.

For a positive one-crossing cut C of size t and k = t + j paths, at most 2j paths cross split anchor groups (see
`flowpaths/utils/splitfreecover.py`). If an antichain Q of 2j edges cannot be explained by compatible physical
singleton anchors, every free path crosses exactly one Q edge and each split anchor has exactly two carriers. Its weight
at e in Q is f(e) minus a subset sum of compatible anchor weights. These finite residual domains contain *every* free
weight, including repeated physical anchor values. Integral flows for those weights (one commodity per weight value)
are therefore an exact formulation, not a restricted-weight heuristic. Each integer commodity decomposes into paths; Q
counts and anchor counts force exactly k paths. An infeasible model excludes k (with k at most the source flow, any
decomposition into at most k positive paths can be split into exactly k), a feasible one gives k paths.

The implementation validates the conserved integer DAG, cut, antichain and mandatory premise. It removes zero edges
and isolated vertices before st augmentation, so zero-only components cannot create fictitious routes. Resource
exhaustion always returns unknown, and so does an infeasible verdict under an objective cutoff of the solver options
(the auxiliary objective is zero, so a cutoff can exclude a feasible k; research-branch fix ac81c57). Absolute
deadlines include all preprocessing, construction, optimization and primal replay; Python checks are cooperative.
(Research branch, November 2026: on a hard Salmon graph it gave the optimal 45-path witness that both solvers missed
in 60 s.)
"""
from collections import Counter, defaultdict
import copy
import math
from numbers import Integral, Real
import time

import networkx as nx

from flowpaths.stdag import stDAG
from .solverwrapper import SolverWrapper

MAX_BITS = 2_000_000
MAX_DOMAIN_VALUES = 20_000


class _Limit(Exception):
    pass


def _check(deadline):
    if time.perf_counter() >= deadline:
        raise _Limit("deadline")


def _problem(G, flow_attr, deadline):
    """Validate exact scope and return the positive support and its reachability."""
    _check(deadline)
    if not G.is_directed() or G.is_multigraph() or not nx.is_directed_acyclic_graph(G):
        raise ValueError("a simple directed acyclic graph is required")
    flows = {}
    for u, v, data in G.edges(data=True):
        _check(deadline)
        value = data.get(flow_attr)
        # Integral avoids converting arbitrarily large Python ints to float.
        if (not isinstance(value, Real) or isinstance(value, bool)
                or (not isinstance(value, Integral) and not math.isfinite(value))
                or value < 0 or int(value) != value):
            raise ValueError("nonnegative integral exact flows are required")
        flows[u, v] = int(value)
    for v in G:
        _check(deadline)
        if G.in_degree(v) and G.out_degree(v):
            if sum(flows[e] for e in G.in_edges(v)) != sum(flows[e] for e in G.out_edges(v)):
                raise ValueError("flows must be conserved at internal vertices")
    support = nx.DiGraph()
    support.add_edges_from((u, v, {flow_attr: f}) for (u, v), f in flows.items() if f > 0)
    if not support.number_of_edges():
        return None
    H = stDAG(support)
    reach = {}
    for v in reversed(list(nx.topological_sort(H))):
        _check(deadline)
        reach[v] = {v}
        for u in H.successors(v):
            reach[v].update(reach[u])
    _check(deadline)
    return dict(G=G, H=H, flows=flows, positive={e: f for e, f in flows.items() if f}, reach=reach,
                total=sum(f for (u, v), f in flows.items() if G.in_degree(u) == 0))


def _compatible(e, a, reach):
    return e == a or a[0] in reach[e[1]] or e[0] in reach[a[1]]


def _validate_anchor(data, anchor, antichain, k, deadline):
    f, H, reach = data["positive"], data["H"], data["reach"]
    C, Q = tuple(map(tuple, anchor)), tuple(map(tuple, antichain))
    if not isinstance(k, Integral) or isinstance(k, bool) or k < 0:
        raise ValueError("a nonnegative integer k is required")
    if not C or len(set(C)) != len(C) or any(e not in f for e in C):
        raise ValueError("distinct positive anchor edges are required")
    if len(set(Q)) != len(Q) or any(e not in f for e in Q):
        raise ValueError("distinct positive antichain edges are required")
    cut, low, high = set(C), {}, {}
    for v in nx.topological_sort(H):
        _check(deadline)
        low[v] = min((low[u] + ((u, v) in cut) for u in H.predecessors(v)), default=0)
        high[v] = max((high[u] + ((u, v) in cut) for u in H.predecessors(v)), default=0)
    if (low[H.sink], high[H.sink]) != (1, 1):
        raise ValueError("anchor must cross each positive source-sink path exactly once")
    for i, e in enumerate(Q):
        _check(deadline)
        if any(_compatible(e, a, reach) for a in Q[i + 1:]):
            raise ValueError("Q must be an edge antichain")
    if k <= len(C) or len(Q) != 2 * (k - len(C)):
        raise ValueError("the saturated premise |Q|=2(k-|C|)>0 is required")
    return C, Q


def _domains(data, C, Q, deadline, prune=True):
    f, reach = data["positive"], data["reach"]
    U = max(f[e] for e in C) - 1
    if max([U] + [f[e] for e in Q]) > MAX_BITS:
        raise _Limit("bitset cap")
    domains = []
    for e in Q:
        _check(deadline)
        bits, target = 1, f[e]
        mask = (1 << (target + 1)) - 1
        for a in C:
            _check(deadline)
            if f[a] <= target and _compatible(e, a, reach):
                bits |= (bits << f[a]) & mask
        if (bits >> target) & 1:
            raise ValueError("each Q edge must require a free carrier")
        values = set()
        while bits:
            if len(values) % 256 == 0:
                _check(deadline)
            smallest = bits & -bits
            residual = target - (smallest.bit_length() - 1)
            bits -= smallest
            if 0 < residual <= U:
                values.add(residual)
                if len(values) > MAX_DOMAIN_VALUES:
                    raise _Limit("domain cap")
        domains.append(values)
    if prune:
        while True:
            supported = [set() for _ in Q]
            for i, e in enumerate(Q):
                for h in range(i + 1, len(Q)):
                    for a in C:
                        _check(deadline)
                        if not (_compatible(e, a, reach) and _compatible(Q[h], a, reach)):
                            continue
                        for index, w in enumerate(domains[i]):
                            if index % 256 == 0:
                                _check(deadline)
                            if f[a] - w in domains[h]:
                                supported[i].add(w)
                                supported[h].add(f[a] - w)
            if supported == domains:
                break
            domains = supported
    _check(deadline)
    return domains


def prepare_saturated(data, anchor, antichain, k, deadline, *, max_values=512,
                      max_columns=20_000, prune=True):
    """A complete preparation or _Limit; no truncated domain is ever returned."""
    C, Q = _validate_anchor(data, anchor, antichain, k, deadline)
    domains = _domains(data, C, Q, deadline, prune)
    values = sorted(set().union(*domains))
    if len(values) > max_values:
        raise _Limit("weight class cap")
    estimate = 0
    for value in data["positive"].values():
        _check(deadline)
        estimate += sum(w <= value for w in values)
    if estimate > max_columns:
        raise _Limit("estimated column cap")
    return dict(anchor=C, antichain=Q, k=int(k), domains=domains,
                values=values, estimated_columns=estimate)


def _solve_prepared(data, prep, solver_options, deadline, max_columns):
    """Private native stage. Both input objects are produced by validated helpers."""
    H, f, G = data["H"], data["positive"], data["G"]
    C, Q, k = prep["anchor"], prep["antichain"], prep["k"]
    domains, values = prep["domains"], prep["values"]
    stats = dict(k=k, anchor=C, antichain=Q, free_values=len(values),
                 domain_sizes=[len(d) for d in domains])
    _check(deadline)
    if any(not d for d in domains):
        return dict(status="infeasible", reason="pair_domain_empty", **stats)
    counts = Counter(f[e] for e in C)
    Cset, qdomains = set(C), dict(zip(Q, domains))
    gi, gu, hi, hu = [], [], [], []
    for e in H.edges:
        _check(deadline)
        for w, count in sorted(counts.items()):
            if e in Cset:
                if f[e] == w:
                    gi.append((*e, w)); gu.append(1)
            elif e not in f or f[e] >= w:
                gi.append((*e, w)); gu.append(min(count, f[e] // w) if e in f else count)
    for w in values:
        _check(deadline)
        threshold = nx.DiGraph(H)
        threshold.remove_edges_from(e for e, value in f.items() if value < w)
        from_source = nx.descendants(threshold, H.source) | {H.source}
        to_sink = nx.ancestors(threshold, H.sink) | {H.sink}
        allowed = set()
        for q in Q:
            _check(deadline)
            if w not in qdomains[q] or q[0] not in from_source or q[1] not in to_sink:
                continue
            before = (nx.ancestors(threshold, q[0]) | {q[0]}) & from_source
            after = (nx.descendants(threshold, q[1]) | {q[1]}) & to_sink
            allowed.add(q)
            allowed.update(e for e in threshold.edges if
                           (e[0] in before and e[1] in before) or (e[0] in after and e[1] in after))
        count = sum(w in d for d in domains)
        for e in H.edges:
            if e in allowed and (e not in qdomains or w in qdomains[e]):
                hi.append((*e, w)); hu.append(min(count, f[e] // w) if e in f else count)
                if len(hi) > max_columns:
                    raise _Limit("column cap")
    stats.update(singleton_columns=len(gi), free_columns=len(hi))
    _check(deadline)
    options = copy.deepcopy(solver_options)
    left = deadline - time.perf_counter()
    if left <= 0:
        raise _Limit("deadline")
    options["time_limit"] = min(options.get("time_limit", float("inf")), left)
    solver = SolverWrapper(**options)
    g = solver.add_variables(gi, name_prefix="singleton", lb=0, ub=gu, var_type="integer")
    h = solver.add_variables(hi, name_prefix="free", lb=0, ub=hu, var_type="integer")
    ge, he = defaultdict(list), defaultdict(list)
    for variables, byedge in ((g, ge), (h, he)):
        ins, outs = defaultdict(list), defaultdict(list)
        for (u, v, w), var in variables.items():
            byedge[u, v].append((w, var)); outs[u, w].append(var); ins[v, w].append(var)
        for v, w in set(ins) | set(outs):
            _check(deadline)
            if v not in (H.source, H.sink):
                solver.add_constraint(solver.quicksum(ins[v, w]) - solver.quicksum(outs[v, w]) == 0)
    for e, value in f.items():
        _check(deadline)
        solver.add_constraint(solver.quicksum(w * x for w, x in ge[e] + he[e]) == value)
    for e in Q:
        _check(deadline)
        solver.add_constraint(solver.quicksum(x for _, x in he[e]) == 1)
    for e in C:
        _check(deadline)
        solver.add_constraint(solver.quicksum(x for _, x in he[e]) == 2 * (1 - g[(*e, f[e])]))
    solver.add_constraint(solver.quicksum(x for (u, v, w), x in h.items() if u == H.source) == len(Q))
    solver.set_objective(solver.quicksum([]), sense="minimize")
    _check(deadline)
    # Construction cannot borrow its time back from the native stage.
    left = deadline - time.perf_counter()
    if left <= 0:
        raise _Limit("deadline")
    solver.set_time_limit(min(solver.time_limit, left))
    solver.optimize()
    _check(deadline)
    status = solver.get_model_status()
    result = dict(status="infeasible" if status == "kInfeasible" else "unknown", native_status=status, **stats)
    if status == "kInfeasible":
        # This auxiliary objective is zero. A native cutoff can exclude even a
        # feasible decomposition; that verdict cannot advance the MFD lower bound.
        gurobi_controls = options.get("gurobi_params") or {}
        if (options.get("objective_cutoff") is not None
                or any(str(name).lower() == "cutoff" for name in gurobi_controls)):
            result.update(status="unknown", reason="native infeasibility with an objective cutoff")
    if solver.has_feasible_solution():
        paths = []
        for variables in (g, h):
            byweight = defaultdict(dict)
            for (u, v, w), value in solver.get_values(variables).items():
                _check(deadline)
                if not math.isfinite(value) or abs(value - round(value)) > 1e-5 or value < -1e-5:
                    return dict(result, status="unknown", reason="nonintegral primal")
                if round(value) > 0:
                    byweight[w][u, v] = int(round(value))
            for w, residual in byweight.items():
                while sum(residual.get((H.source, v), 0) for v in H.successors(H.source)):
                    _check(deadline)
                    path = [H.source]
                    while path[-1] != H.sink:
                        nxt = next((v for v in H.successors(path[-1]) if residual.get((path[-1], v), 0)), None)
                        if nxt is None:
                            return dict(result, status="unknown", reason="invalid commodity")
                        path.append(nxt)
                    for e in zip(path, path[1:]):
                        residual[e] -= 1
                    paths.append((w, path[1:-1]))
                if any(residual.values()):
                    return dict(result, status="unknown", reason="invalid commodity")
        explained = {e: 0 for e in data["flows"]}
        for w, path in paths:
            _check(deadline)
            if not path or G.in_degree(path[0]) or G.out_degree(path[-1]):
                return dict(result, status="unknown", reason="invalid endpoints")
            for e in zip(path, path[1:]):
                explained[e] += w
        if len(paths) != k or explained != data["flows"]:
            return dict(result, status="unknown", reason="invalid primal")
        result.update(status="feasible", paths=paths, valid=True)
    _check(deadline)
    return result


def solve_saturated_classes(G, flow_attr, anchor, antichain, k, *, solver_options=None,
                            deadline=float("inf"), max_values=512, max_columns=20_000, prune=True):
    """Decide exactly k positive paths; invalid premises raise ValueError.

    The deadline is absolute perf_counter time. The solver time limit, if
    supplied, is a whole-call cap as well. Infeasibility excludes at-most-k
    positive integer decompositions when k does not exceed the source flow.
    """
    start = time.perf_counter()
    options = dict(solver_options or {})
    if not isinstance(deadline, Real) or math.isnan(deadline):
        raise ValueError("absolute perf_counter deadline required")
    for name, value in (("max_values", max_values), ("max_columns", max_columns)):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    deadline = min(deadline, start + options.get("time_limit", float("inf")))
    try:
        data = _problem(G, flow_attr, deadline)
        if data is None:
            return dict(status="not_applicable", reason="zero flow")
        prep = prepare_saturated(data, anchor, antichain, k, deadline,
                                 max_values=max_values, max_columns=max_columns, prune=prune)
        result = _solve_prepared(data, prep, options, deadline, max_columns)
    except _Limit as error:
        result = dict(status="unknown", reason=str(error))
    result["seconds"] = time.perf_counter() - start
    return result


class _Solution:
    """A validated exact integer decomposition accepted by MinFlowDecomp."""
    def __init__(self, result):
        self._solution = dict(paths=[p for w, p in result["paths"]], weights=[w for w, p in result["paths"]])
        self.solve_statistics = {"split_weight_class_model": {k: v for k, v in result.items() if k != "paths"}}

    def get_solution(self, **kwargs):
        return copy.deepcopy(self._solution)

    def is_solved(self):
        return True

    def is_valid_solution(self):
        return True

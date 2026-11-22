"""
Error models on exact flows (notes/39).

If the flow values `f` of the edges that are not ignored are already a flow (conserved at every node, with the
ignored edges, which have no flow value to explain, free), then for the error models
[`kLeastAbsErrors`](k-least-absolute-errors.md), [`kLeastSquares`](k-least-squares.md) and
[`kMinPathError`](k-min-path-error.md) on DAGs:

- **k >= MFD(f)** (the minimum number of paths of a flow decomposition of `f` satisfying the constraints of the
  model): the optimum is 0, and every decomposition of `f` into at most k paths that satisfies the requirements of the
  model (subpath constraints and their coverage, covered by paths of weight at least the minimum weight; no additional
  edge; the weight type; `cover_every_edge`) is optimal, padded with copies of weight 0 (the models allow weight 0);
- **k < MFD(f)**: the optimum is positive, a genuine error-model problem. The LP bound of the product flow
  conservation (the distance from `f` to the nearest flow) is then 0, so its rows cannot raise the root bound.

This module implements, in an exact way:

1. **Zero-error certificate** (option `optimize_with_exact_flow_certificate`): if `f` is a flow and a heuristic
   decomposition of it (greedy-width; with integer flow values also the catfish heuristic, and with subpath constraints
   the bridge heuristic of Williams et al., see `flowpaths/utils/fdscsafety.py`) has at most k paths and satisfies every
   requirement of the model (checked exactly by `_validate`), it is returned as the optimal solution without building
   the (M)ILP. The model is solved, with the same interface as a model solved by the solver (`get_solution()`,
   `get_objective_value()`, `is_valid_solution()`, `solve_statistics`, `solver.get_model_status() == "kOptimal"`).
2. **Case 2 cheaply** (inside 3): a lower bound on MFD(f) larger than k (the lower bounds of `MinFlowDecomp`; with
   subpath constraints the constrained width, and Theorem 1 of notes/37, i.e. no completion of `f` on the ignored edges
   carries the constraint multiplicities) proves that the optimum is positive.
3. **Undecided** (option `exact_flow_mfd_time_limit` > 0, seconds): `MinFlowDecomp` (or one `kFlowDecomp` with exactly
   k paths, option `exact_flow_mfd_method = "kfd"`) on `f`, with the constraints of the model, stopping above k, within
   this time. A decomposition with at most k paths is a zero-error certificate; otherwise the error model is solved as
   usual. The result is cached for the other models of a loop over k (`NumPathsOptimization`).
4. **Product flow conservation gate** (option `exact_flow_pfc_gate`): if `f` is a flow, the product flow conservation
   is turned off (its LP bound is the distance to the nearest flow, 0 here).

All of this is exact: a certificate is a feasible solution of objective 0 (and every objective is >= 0); otherwise
the model is the usual one. The statistics are in `solve_statistics["exact_flow"]`.
"""

import math
import time
from collections import defaultdict

import networkx as nx

from flowpaths.utils.logging import logger
from flowpaths.utils import preprocessingcache, subpathused

# Relative tolerance of "f is a flow" and of "the decomposition explains f exactly" with float flow values (integer
# flow values are compared exactly)
FLOW_TOLERANCE = 1e-9

DEFAULT_CERTIFICATE = False
DEFAULT_MFD_TIME_LIMIT = 0.0
# one kFlowDecomp at exactly k (weight-0 paths allowed): faster than the MinFlowDecomp loop up to k on every exact-flow set
# (notes/39: the same certificates, median 0.08-0.14 s vs 0.15-0.27 s, max 0.9 s vs 5.2 s)
DEFAULT_MFD_METHOD = "kfd"
MFD_METHODS = ("mfd", "kfd")
DEFAULT_PFC_GATE = False
# The MFD step uses at most this share of the time left to the model
MFD_MAX_SHARE_OF_TIME_LEFT = 0.25
# The greedy decomposition used to decide "f is a flow" with ignored edges stops after this many paths per edge
GREEDY_MAX_PATHS_FACTOR = 1


class CertifiedSolver:
    """
    Stands in for the `solver` attribute of a model solved by a zero-error certificate (no (M)ILP is built), so that
    `model.solver.get_model_status()`, `model.solver.get_objective_value()` and `model.solver.get_values(...)` work as
    for a model solved by the solver: the "variables" of such a model are dicts of their values, and `get_values()`
    returns them.
    """

    def __init__(self, objective_value: float, external_solver: str = "highs", time_limit: float = float("inf")):
        self._objective_value = objective_value
        self.external_solver = external_solver
        self.time_limit = time_limit

    def get_model_status(self, raw=False):
        return "kOptimal"

    def get_objective_value(self):
        return self._objective_value

    def has_feasible_solution(self) -> bool:
        return True

    def get_values(self, variables, binary_values: bool = False):
        return dict(variables)

    def set_time_limit(self, time_limit: float):
        self.time_limit = time_limit

    def get_all_variable_names(self):
        return []

    def get_all_variable_values(self):
        return []

    def optimize(self):
        pass


# ------------------------------------------------------------------------------------------------ options
def init_options(model, optimization_options: dict):
    """Reads the options of this module into `model` (the error models on DAGs)."""
    optimization_options = optimization_options or {}
    # (the keys are spelled out for the registry test of the optimization options)
    model.optimize_with_exact_flow_certificate = bool(optimization_options.get("optimize_with_exact_flow_certificate", DEFAULT_CERTIFICATE))
    model.exact_flow_mfd_time_limit = optimization_options.get("exact_flow_mfd_time_limit", DEFAULT_MFD_TIME_LIMIT)
    model.exact_flow_mfd_method = optimization_options.get("exact_flow_mfd_method", DEFAULT_MFD_METHOD)
    model.exact_flow_pfc_gate = bool(optimization_options.get("exact_flow_pfc_gate", DEFAULT_PFC_GATE))
    t = model.exact_flow_mfd_time_limit
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not t >= 0:
        logger.error(f"{__name__}: exact_flow_mfd_time_limit must be a non-negative number, not {t!r}")
        raise ValueError(f"exact_flow_mfd_time_limit must be a non-negative number, not {t!r}")
    if model.exact_flow_mfd_method not in MFD_METHODS:
        logger.error(f"{__name__}: exact_flow_mfd_method must be one of {MFD_METHODS}, not {model.exact_flow_mfd_method!r}")
        raise ValueError(f"exact_flow_mfd_method must be one of {MFD_METHODS}, not {model.exact_flow_mfd_method!r}")


def _stats(model) -> dict:
    return model.solve_statistics.setdefault("exact_flow", {})


# ------------------------------------------------------------------------------------------------ f is a flow
def _counted_edges(model) -> list:
    """The edges whose flow value the model explains (not ignored, not additional)."""
    free = model.edges_to_ignore
    additional = model.additional_edges
    return [e for e in model.G.edges() if e not in free and e not in additional]


def _is_integral(value) -> bool:
    return abs(value - round(value)) <= 1e-9


def _record(model) -> dict:
    """
    The record of this module for the input of `model`, shared by the models of a loop over k through the
    preprocessing cache (anchored to the st-graph), or private to the model without a cache. It is created by this
    module and updated only by it.
    """
    cache = preprocessingcache.cache_for_st_graph(getattr(model, "optimization_options", None), model.G)
    if cache is None:
        if "_exact_flow_record" not in model.__dict__:
            model._exact_flow_record = {}
        return model._exact_flow_record
    key = ("exact_flow_record", model.flow_attr, len(model.edges_to_ignore), len(model.additional_edges),
           getattr(model, "weight_type", float).__name__)
    return preprocessingcache.cached(cache, key, dict, anchor=model.G)


def flow_status(model) -> dict:
    """
    Whether the flow values of the counted edges of `model` (not ignored, not additional) are a flow of its st-graph
    (`model.G`), with the inner ignored edges free (any non-negative flow), the additional edges carrying 0, and the
    edges from the global source and to the global sink free. Returns a dict with `"is_flow"`, `"method"` (how it was
    decided), `"time"`, and, if `f` is a flow, `"completion"`: a flow of `model.G` (all its edges) equal to `f` on the
    counted edges (or `None` if not computed), and `"greedy"`: a greedy decomposition `(paths, weights)` of it, if the
    greedy found one. Cached in the record of the input (see `_record`).
    """
    record = _record(model)
    if "status" not in record:
        start = time.perf_counter()
        status = _compute_flow_status(model)
        status["time"] = time.perf_counter() - start
        record["status"] = status
    return record["status"]


def _compute_flow_status(model) -> dict:
    G = model.G
    s, t = G.source, G.sink
    flow_attr = model.flow_attr
    counted = _counted_edges(model)
    counted_set = set(counted)
    additional = set(model.additional_edges)
    flows = {e: G.edges[e][flow_attr] for e in counted}
    max_flow = max([abs(v) for v in flows.values()], default=0)
    tolerance = FLOW_TOLERANCE * max(1.0, max_flow)
    integral = all(_is_integral(v) for v in flows.values())
    inner_free = [e for e in G.edges() if e[0] != s and e[1] != t and e not in counted_set and e not in additional]

    # 1. Net imbalance of the counted edges over the weakly connected components of the inner free edges: the free edges
    # inside a component cancel out, so the net must be 0, or <= 0 (> = 0) if the component has an edge from the source
    # (to the sink). With no inner free edge, this is flow conservation at every node, and it decides.
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    for u, v in inner_free:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    net = defaultdict(float)
    from_source = set()
    to_sink = set()
    for (u, v), value in flows.items():
        if u != s:
            net[find(u)] -= value
        if v != t:
            net[find(v)] += value
    for v in G.successors(s):
        from_source.add(find(v))
    for v in G.predecessors(t):
        to_sink.add(find(v))
    for root, value in net.items():
        if abs(value) <= tolerance:
            continue
        if value < 0 and root in from_source:
            continue
        if value > 0 and root in to_sink:
            continue
        return {"is_flow": False, "method": "imbalance", "integral": integral}
    if len(inner_free) == 0:
        return {"is_flow": True, "method": "conservation", "integral": integral, "completion": _completion_from_counted(model, flows), "greedy": None}

    # 2. The greedy decomposition with the inner free edges unbounded: if it explains f exactly, f is a flow (and the
    # explained flow of its paths is a completion)
    greedy = _greedy_decomposition(model, flows, max_paths=GREEDY_MAX_PATHS_FACTOR * len(counted) + 1)
    if greedy is not None:
        paths, weights = greedy
        completion = _explained_flow(G, paths, weights)
        _add_source_sink_flows(G, completion)
        return {"is_flow": True, "method": "greedy", "integral": integral, "completion": completion, "greedy": greedy}

    # 3. Exactly: a feasible flow equal to f on the counted edges (a minimum flow with integer values, an LP otherwise)
    completion = _feasible_completion(model, flows, integral, lower_free=None)
    if completion is None:
        return {"is_flow": False, "method": "min_flow" if integral else "lp", "integral": integral}
    return {"is_flow": True, "method": "min_flow" if integral else "lp", "integral": integral, "completion": completion, "greedy": None}


def _completion_from_counted(model, flows: dict) -> dict:
    """With no inner free edge: the flow of all edges of `model.G` (the source and sink edges carry the imbalances)."""
    completion = {e: 0 for e in model.G.edges()}
    completion.update(flows)
    _add_source_sink_flows(model.G, completion)
    return completion


def _add_source_sink_flows(G, flow: dict):
    """Sets the flow of the source and sink edges of `G` to the imbalance of the inner edges at their other end (the
    source edge brings a deficit, the sink edge takes an excess)."""
    s, t = G.source, G.sink
    balance = defaultdict(float)
    for (u, v), value in flow.items():
        if u == s or v == t:
            continue
        balance[u] -= value
        balance[v] += value
    for v in G.successors(s):
        flow[(s, v)] = max(0, -balance[v])
    for v in G.predecessors(t):
        flow[(v, t)] = max(0, balance[v])
    if all(_is_integral(x) for x in flow.values()):
        for e in list(flow):
            flow[e] = int(round(flow[e]))


def _explained_flow(G, paths: list, weights: list) -> dict:
    """The flow explained by `paths` (node lists without the source and sink) with `weights`, on all edges of `G`."""
    flow = {e: 0 for e in G.edges()}
    for path, weight in zip(paths, weights):
        for e in zip(path[:-1], path[1:]):
            flow[e] += weight
    return flow


def _greedy_decomposition(model, flows: dict, max_paths: int):
    """
    The greedy-width decomposition of `f` (repeated widest source-to-sink paths, the bottleneck over the counted edges
    only; the inner free edges unbounded, the additional edges unused), until the residual of every counted edge is 0
    (within the tolerance). Returns `(paths, weights)` (node lists without the source and sink), or `None` if it stops
    with a positive residual or after `max_paths` paths.
    """
    from flowpaths.utils import objectivebound
    G = model.G
    s, t = G.source, G.sink
    max_flow = max(flows.values(), default=0)
    if max_flow <= 0:
        return None
    integral = all(_is_integral(v) for v in flows.values())
    tolerance = 0 if integral else FLOW_TOLERANCE * max(1.0, max_flow)
    additional = set(model.additional_edges)
    unbounded = 2 * max_flow + 1
    capacity = {}
    for e in G.edges():
        if e[0] == s or e[1] == t:
            continue
        if e in flows:
            capacity[e] = flows[e]
        elif e not in additional:
            capacity[e] = unbounded
    residual = dict(flows)
    paths, weights = [], []
    positive = {e for e, v in residual.items() if v > tolerance}
    while len(positive) > 0:
        if len(paths) >= max_paths:
            return None
        walks = objectivebound.widest_walks_greedy(G, capacity, 1, min_bottleneck=tolerance)
        if len(walks) == 0:
            return None
        walk, bottleneck = walks[0]
        edges = list(zip(walk[:-1], walk[1:]))
        if not any(e in flows for e in edges):
            # only free edges: no progress
            return None
        if integral:
            bottleneck = int(round(bottleneck))
        for e in edges:
            if e in flows:
                residual[e] -= bottleneck
                capacity[e] = residual[e]
                if residual[e] <= tolerance:
                    positive.discard(e)
                    capacity[e] = 0
        paths.append(list(walk))
        weights.append(bottleneck)
    return paths, weights


def _feasible_completion(model, flows: dict, integral: bool, lower_free: dict = None):
    """
    A flow of `model.G` (all edges, the source and sink edges included) equal to `f` on the counted edges, 0 on the
    additional edges, and at least `lower_free[e]` on the free edges `e` of `lower_free`; `None` if there is none.
    With integer flow values: a minimum flow (network simplex, integral); otherwise an LP (the nearest flow).
    """
    G = model.G
    additional = set(model.additional_edges)
    if integral:
        from flowpaths.utils import mfdbounds
        lower = {e: int(round(v)) for e, v in flows.items()}
        upper = dict(lower)
        for e in additional:
            upper[e] = 0
        for e, value in (lower_free or {}).items():
            if e not in flows and e not in additional:
                lower[e] = max(lower.get(e, 0), int(math.ceil(value - 1e-9)))
        try:
            result = mfdbounds.min_flow(G, lower, upper)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"{__name__}: the minimum flow failed: {e}")
            return None
        if result is None:
            return None
        return {e: int(round(v)) for e, v in result[1].items()}
    if lower_free:
        # (float flow values with constraint multiplicities: not needed by the certificate, which then uses the greedy)
        return None
    from flowpaths.utils import objectivebound
    solver_options = {key: v for key, v in (getattr(model, "solver_options", None) or {}).items()
                      if key not in ("objective_cutoff", "objective_target", "build_time_limit", "time_limit")}
    try:
        corrected = objectivebound.min_error_flow_values(G, {e: float(v) for e, v in flows.items()}, {}, additional,
                                                         solver_options, 10.0)
    except Exception as e:  # pragma: no cover - defensive
        logger.debug(f"{__name__}: the nearest-flow LP failed: {e}")
        return None
    if corrected is None:
        return None
    max_flow = max(flows.values(), default=0)
    tolerance = 1e-6 * max(1.0, max_flow)
    if any(abs(corrected[e] - flows[e]) > tolerance for e in flows):
        return None
    for e in flows:
        corrected[e] = flows[e]
    return corrected


# ------------------------------------------------------------------------------------------------ pfc gate
def apply_pfc_gate(model, optimization_options: dict, default_pfc: bool) -> bool:
    """
    Option `exact_flow_pfc_gate`: if the product flow conservation would be on and `f` is a flow, it is turned off in
    `optimization_options` (which the caller then passes to the core). Called by the constructors of the error models
    on DAGs before the constructor of `AbstractPathModelDAG`. Returns whether the gate turned it off.
    """
    if not optimization_options.get("exact_flow_pfc_gate", DEFAULT_PFC_GATE):
        return False
    if not optimization_options.get("optimize_with_product_flow_conservation", default_pfc):
        return False
    if getattr(model, "solution_weights_superset", None) is not None:
        return False
    status = flow_status(model)
    stats = _stats(model)
    stats["is_flow"] = status["is_flow"]
    stats["flow_check"] = status["method"]
    stats["flow_check_time"] = status["time"]
    if not status["is_flow"]:
        stats["pfc_gate"] = False
        return False
    optimization_options["optimize_with_product_flow_conservation"] = False
    stats["pfc_gate"] = True
    logger.info(f"{__name__}: the flow values are a flow: product flow conservation off (its LP bound is 0)")
    return True


# ------------------------------------------------------------------------------------------------ certificate
def _min_weight(model) -> float:
    return model._get_subpath_constraints_min_weight(model.weight_type)


def _input_constraints(model) -> list:
    return [list(c) for c in (model.subpath_constraints or [])[:model.num_input_subpath_constraints]]


def _covers(model, path_edges: set, constraint: list) -> bool:
    if model.subpath_constraints_coverage_length is None:
        lengths = [1] * len(constraint)
        fraction = model.subpath_constraints_coverage
    else:
        lengths = [model.G[u][v].get(model.length_attr, 1) for (u, v) in constraint]
        fraction = model.subpath_constraints_coverage_length
    required = sum(lengths) * fraction - 1e-9
    return sum(length for e, length in zip(constraint, lengths) if e in path_edges) >= required


def _validate(model, paths: list, weights: list):
    """
    Checks that the `paths` (node lists of `model.G` without its source and sink) with the `weights` are a solution
    of `model` with objective 0: at most k paths, all source-to-sink paths of `model.G`; weights of the weight type,
    non-negative and within the bounds of the model; the flow explained on every counted edge equals its flow value
    (exactly for integer flow values, within the relative tolerance `FLOW_TOLERANCE` otherwise); no additional edge
    used; every subpath constraint covered (with the coverage of the model) by a path of weight at least the minimum
    weight; with `cover_every_edge`, every counted edge used by a path. Returns `(paths, weights, errors)` padded to k
    paths (copies of the first path, of weight 0), where `errors` are the absolute errors of the counted edges, or
    `None`.
    """
    G = model.G
    s, t = G.source, G.sink
    k = model.k
    pairs = [(list(p), w) for p, w in zip(paths, weights) if len(p) > 0]
    # identical paths merged (their weights added), paths of weight 0 dropped (re-added as padding)
    merged = {}
    for p, w in pairs:
        merged[tuple(p)] = merged.get(tuple(p), 0) + w
    pairs = [(list(p), w) for p, w in merged.items() if w != 0]
    if len(pairs) == 0 or len(pairs) > k:
        return None
    weight_type = model.weight_type
    out_paths, out_weights = [], []
    for p, w in pairs:
        if w < 0:
            return None
        if weight_type == int:
            if not _is_integral(w):
                return None
            w = int(round(w))
        else:
            w = float(w)
        if not G.has_edge(s, p[0]) or not G.has_edge(p[-1], t):
            return None
        if any(not G.has_edge(a, b) for a, b in zip(p[:-1], p[1:])):
            return None
        out_paths.append(p)
        out_weights.append(w)
    weight_ub = model._get_path_weights_ub(max_flow_value=model.max_flow_value, weight_type=weight_type, default_ub=model.w_max)
    if any(w > weight_ub * (1 + 1e-12) + 1e-12 for w in out_weights):
        return None
    additional = set(model.additional_edges)
    counted = _counted_edges(model)
    explained = defaultdict(float if weight_type == float else int)
    used = set()
    for p, w in zip(out_paths, out_weights):
        for e in zip(p[:-1], p[1:]):
            if e in additional:
                return None
            explained[e] += w
            used.add(e)
    flows = {e: G.edges[e][model.flow_attr] for e in counted}
    # integer data (flow values and weights): compared exactly; otherwise within the relative tolerance
    integral = all(_is_integral(v) for v in flows.values()) and all(_is_integral(w) for w in out_weights)
    max_flow = max(flows.values(), default=0)
    tolerance = 1e-12 if integral else FLOW_TOLERANCE * max(1.0, max_flow)
    errors = {}
    for e, value in flows.items():
        error = abs(value - explained.get(e, 0))
        if error > tolerance:
            return None
        errors[e] = int(round(error)) if weight_type == int else float(error)
    if getattr(model, "cover_every_edge", False) and any(e not in used for e in counted):
        return None
    min_weight = _min_weight(model)
    edge_sets = [set(zip(p[:-1], p[1:])) for p in out_paths]
    for constraint in _input_constraints(model):
        if len(constraint) == 0:
            continue
        if not any(w >= min_weight and _covers(model, edges, constraint) for edges, w in zip(edge_sets, out_weights)):
            return None
    # padding with copies of weight 0 of the first path (they explain nothing and use no new edge)
    while len(out_paths) < k:
        out_paths.append(list(out_paths[0]))
        out_weights.append(0 if weight_type == int else 0.0)
    return out_paths, out_weights, errors


def _decompositions(model, status: dict):
    """
    The heuristic decompositions of `f` tried by the certificate, lazily, as `(source, paths, weights)`: the greedy
    of the flow check (if any), the greedy-width of the completion, and with integer flow values the catfish heuristic
    (no subpath constraints) and the bridge heuristic of Williams et al. (contiguous subpath constraints of full
    coverage, after the gap filling).
    """
    G = model.G
    if status.get("greedy") is not None:
        yield ("greedy",) + tuple(status["greedy"])
    completion = status.get("completion")
    counted = _counted_edges(model)
    flows = {e: G.edges[e][model.flow_attr] for e in counted}
    if completion is None:
        return
    if status.get("greedy") is None:
        greedy = _greedy_on_completion(model, completion)
        if greedy is not None:
            yield ("greedy",) + greedy
    if not status.get("integral"):
        return
    constraints = _input_constraints(model)
    min_weight = _min_weight(model)
    if len(constraints) == 0:
        from flowpaths.utils import fdscsafety
        try:
            H = nx.DiGraph()
            H.add_edges_from(e for e, v in completion.items() if v > 0)
            decomposition = fdscsafety._decompose(H, {e: int(v) for e, v in completion.items() if v > 0}, "catfish",
                                                  time_limit=5.0)
            yield ("catfish", [p[1:-1] for _, p in decomposition], [w for w, _ in decomposition])
        except Exception as e:  # a heuristic only (e.g. its time-out)
            logger.debug(f"{__name__}: the catfish heuristic failed: {e}")
        return
    full_coverage = subpathused.full_coverage(model.G, model.subpath_constraints, model.subpath_constraints_coverage, model.subpath_constraints_coverage_length, model.length_attr)
    contiguous = all(all(a[1] == b[0] for a, b in zip(c[:-1], c[1:])) for c in constraints if len(c) > 0)
    if not (full_coverage and contiguous and 0 < min_weight <= 1):
        return
    from flowpaths.utils import fdscsafety, constraintflow
    # A completion carrying the constraint multiplicities on the free edges (Theorem 1 of notes/37: the constraints
    # can be satisfied by a decomposition of a flow g iff g(e) >= mu(e) on every edge)
    try:
        mu = constraintflow.edge_multiplicities(nx.DiGraph(G.edges()), [[tuple(e) for e in c] for c in constraints if len(c) > 0])
    except Exception as e:  # pragma: no cover - defensive
        logger.debug(f"{__name__}: the constraint multiplicities failed: {e}")
        return
    if any(completion.get(e, 0) < m for e, m in mu.items()):
        completion = _feasible_completion(model, flows, True, lower_free=mu)
        stats = _stats(model)
        stats["constraint_completion"] = completion is not None
        if completion is None:
            # no flow equal to f on the counted edges carries the multiplicities: no decomposition of f satisfies the
            # constraints (Theorem 1), so the optimum is positive
            _record(model)["mfd_lowerbound"] = math.inf
            return
    for method in ("greedy", "catfish"):
        try:
            H = nx.DiGraph()
            H.add_edges_from(e for e, v in completion.items() if v > 0)
            instance = fdscsafety.FDSCInstance(H, {e: int(v) for e, v in completion.items() if v > 0},
                                               [[tuple(e) for e in c] for c in constraints if len(c) > 0])
            if not instance.is_feasible():
                return
            decomposition = instance.decomposition(method=method, reweight=True, time_limit=5.0)
            yield ("fdsc_" + method, [p[1:-1] for _, p in decomposition], [w for w, _ in decomposition])
        except Exception as e:  # a heuristic only
            logger.debug(f"{__name__}: the bridge heuristic ({method}) failed: {e}")


def _greedy_on_completion(model, completion: dict):
    """The greedy-width decomposition of the flow `completion` of all edges of `model.G`."""
    from flowpaths.utils import objectivebound
    G = model.G
    s, t = G.source, G.sink
    values = [v for v in completion.values()]
    integral = all(_is_integral(v) for v in values)
    max_flow = max(values, default=0)
    tolerance = 0 if integral else FLOW_TOLERANCE * max(1.0, max_flow)
    capacity = {e: v for e, v in completion.items() if e[0] != s and e[1] != t and v > tolerance}
    paths, weights = [], []
    for _ in range(len(capacity) + 1):
        if len(capacity) == 0:
            return paths, weights
        walks = objectivebound.widest_walks_greedy(G, capacity, 1, min_bottleneck=tolerance)
        if len(walks) == 0:
            return None
        walk, bottleneck = walks[0]
        if integral:
            bottleneck = int(round(bottleneck))
        for e in zip(walk[:-1], walk[1:]):
            capacity[e] -= bottleneck
            if capacity[e] <= tolerance:
                del capacity[e]
        paths.append(list(walk))
        weights.append(bottleneck)
    return None


def note_certificate_not_implemented(model):
    """The walk models (graphs with cycles) have the gate only: an explicit certificate option is reported as such."""
    if model.optimize_with_exact_flow_certificate or model.exact_flow_mfd_time_limit > 0:
        _stats(model)["certificate"] = "not applicable: graphs with cycles (implemented on DAGs only)"


def certificate_applies(model) -> str:
    """`""` if the certificate can be tried on `model`, otherwise why not."""
    if getattr(model, "solution_weights_superset", None) is not None:
        return "given weights (solution_weights_superset)"
    if len(getattr(model, "path_length_factors", []) or []) > 0:
        return "path_length_factors"
    if getattr(model, "external_solution_paths", None) is not None:
        return "external solution"
    if getattr(model, "coverage_decay", None) is not None:
        # kMinPathError(coverage_decay=...) explains w_i * (decay) at each element, so a decomposition of f with zero
        # plain error is not one with zero error in that model (notes/41)
        return "coverage_decay"
    return ""


def try_certificate(model) -> bool:
    """
    Options `optimize_with_exact_flow_certificate` and `exact_flow_mfd_time_limit` (see the module documentation).
    Called by the constructors of the error models on DAGs after the constructor of `AbstractPathModelDAG` and before
    the component split. If a zero-error certificate is found, it is installed (`model._install_exact_flow_certificate`)
    and `True` is returned: the model is then solved, and the constructor returns without building the (M)ILP.
    """
    if not (model.optimize_with_exact_flow_certificate or model.exact_flow_mfd_time_limit > 0):
        return False
    stats = _stats(model)
    why_not = certificate_applies(model)
    if why_not:
        stats["certificate"] = f"not applicable: {why_not}"
        return False
    start = time.perf_counter()
    status = flow_status(model)
    stats["is_flow"] = status["is_flow"]
    stats["flow_check"] = status["method"]
    stats["flow_check_time"] = status["time"]
    if not status["is_flow"]:
        stats["certificate"] = None
        stats["case"] = "not a flow"
        return False
    record = _record(model)
    found = None
    # A decomposition with at most k paths found before (by another model of the loop over k), or by the heuristics
    for source, paths, weights in _known_decompositions(record):
        validated = _validate(model, paths, weights)
        if validated is not None:
            found = (source, validated)
            break
    if found is None and model.optimize_with_exact_flow_certificate:
        for source, paths, weights in _decompositions(model, status):
            _remember_decomposition(record, source, paths, weights)
            validated = _validate(model, paths, weights)
            if validated is not None:
                found = (source, validated)
                break
    stats["heuristics_time"] = time.perf_counter() - start
    if found is None and model.exact_flow_mfd_time_limit > 0:
        found = _try_mfd(model, record, stats)
    stats["time"] = time.perf_counter() - start
    if found is None:
        stats["certificate"] = None
        # the width of the positive counted edges (a lower bound on MFD), if the auto mode computed it
        width = ((getattr(model, "_auto_mode_report", None) or {}).get("features") or {}).get("width")
        if width is not None:
            record["mfd_lowerbound"] = max(record.get("mfd_lowerbound") or 0, width)
        lowerbound = record.get("mfd_lowerbound")
        stats["case"] = "positive" if lowerbound is not None and lowerbound > model.k else "undecided"
        return False
    source, (paths, weights, errors) = found
    stats["certificate"] = source
    stats["case"] = "zero"
    stats["certificate_paths"] = sum(1 for w in weights if w != 0)
    model._install_exact_flow_certificate(paths, weights, errors)
    model._exact_flow_certificate = source
    model._is_solved = True
    model.solve_statistics["optimizations_applied"].add("optimize_with_exact_flow_certificate")
    model.solve_statistics[f"milp_solve_time_for_num_paths_{model.k}"] = 0.0
    model.solve_statistics[f"milp_solver_status_for_num_paths_{model.k}"] = "kOptimal"
    model.solve_statistics["edge_number"] = model.G.number_of_edges()
    model.solve_statistics["node_number"] = model.G.number_of_nodes()
    logger.info(f"{__name__}: zero-error certificate ({source}) with {stats['certificate_paths']} paths, k = {model.k}: no (M)ILP")
    return True


def _known_decompositions(record: dict):
    for item in sorted(record.get("decompositions", []), key=lambda d: sum(1 for w in d[2] if w != 0)):
        yield item


def _remember_decomposition(record: dict, source: str, paths: list, weights: list):
    record.setdefault("decompositions", []).append((source, [list(p) for p in paths], list(weights)))


def install_solver(model, objective_value: float):
    """Sets `model.solver` to a `CertifiedSolver` (see `_install_exact_flow_certificate` of the models)."""
    from flowpaths.utils.solverwrapper import SolverWrapper
    solver_options = getattr(model, "solver_options", None) or {}
    model.solver = CertifiedSolver(objective_value, solver_options.get("external_solver", SolverWrapper.external_solver),
                                   solver_options.get("time_limit", float("inf")))


# ------------------------------------------------------------------------------------------------ MFD within a budget
def _try_mfd(model, record: dict, stats: dict):
    """
    Step 3: decides MFD(f) <= k within `exact_flow_mfd_time_limit` seconds (shared by the models of a loop over k:
    the result is cached in `record`). Returns `(source, validated)` or `None`.
    """
    k = model.k
    lowerbound = record.get("mfd_lowerbound")
    if lowerbound is not None and lowerbound > k:
        stats["mfd_status"] = f"skipped: MFD lower bound {lowerbound} > k = {k}"
        return None
    if record.get("mfd_value") is not None:
        stats["mfd_status"] = f"known: MFD = {record['mfd_value']}"
        return None
    if record.get("mfd_undecided_from") is not None and k >= record["mfd_undecided_from"] and model.exact_flow_mfd_method == "mfd":
        stats["mfd_status"] = f"skipped: undecided within the budget for k >= {record['mfd_undecided_from']}"
        return None
    if len(getattr(model.G, "additional_starts", []) or []) + len(getattr(model.G, "additional_ends", []) or []) > 0:
        stats["mfd_status"] = "skipped: additional starts or ends"
        return None
    from flowpaths.utils import timebudget
    budget = float(model.exact_flow_mfd_time_limit)
    left = timebudget.remaining(model)
    if left != float("inf"):
        # at most a quarter of the time left to the model (the error model may still need the rest)
        budget = min(budget, MFD_MAX_SHARE_OF_TIME_LEFT * left)
    if budget <= 0:
        stats["mfd_status"] = "skipped: no time left"
        return None
    start = time.perf_counter()
    G = model.G
    s, t = G.source, G.sink
    additional = set(model.additional_edges)
    H = nx.DiGraph()
    for u, v, data in model.G_internal.edges(data=True):
        if (u, v) in additional:
            continue
        H.add_edge(u, v, **data)
    ignored = [e for e in model.edges_to_ignore if e[0] != s and e[1] != t and H.has_edge(*e)]
    constraints = [c for c in _input_constraints(model) if len(c) > 0]
    if any(not H.has_edge(*e) for c in constraints for e in c):
        stats["mfd_status"] = "skipped: a subpath constraint uses an additional edge"
        return None
    solver_options = {key: v for key, v in (model.solver_options or {}).items()
                      if key not in ("objective_cutoff", "objective_target", "build_time_limit")}
    solver_options["time_limit"] = budget
    auto = getattr(model, "_auto_mode_report", None) is not None
    options = {"mode": "auto"} if auto else {}
    common = dict(flow_attr=model.flow_attr, weight_type=model.weight_type, subpath_constraints=constraints,
                  subpath_constraints_coverage=model.subpath_constraints_coverage,
                  subpath_constraints_coverage_length=model.subpath_constraints_coverage_length,
                  subpath_constraints_min_weight=_min_weight(model), length_attr=model.length_attr,
                  elements_to_ignore=ignored, solver_options=solver_options)
    method = model.exact_flow_mfd_method
    found = None
    try:
        if method == "mfd":
            import flowpaths.minflowdecomp as mfd
            options["exact_flow_max_k"] = k
            decomposer = mfd.MinFlowDecomp(H, optimization_options=options, **common)
            decomposer.solve()
            lb = decomposer.get_lowerbound_k() if decomposer._lowerbound_k is not None else None
            mfd_stats = decomposer.solve_statistics
            if decomposer.is_solved():
                solution = decomposer.get_solution()
                paths = solution.get("_paths_internal", solution["paths"])
                value = len([w for w in solution["weights"] if w != 0])
                record["mfd_value"] = value
                record["mfd_lowerbound"] = value
                _remember_decomposition(record, "mfd", paths, solution["weights"])
                if value <= k:
                    validated = _validate(model, paths, solution["weights"])
                    if validated is not None:
                        found = ("mfd", validated)
                    stats["mfd_status"] = f"solved: MFD = {value}" + ("" if validated is not None else " (invalid for the model)")
                else:
                    stats["mfd_status"] = f"solved: MFD = {value} > k"
            elif mfd_stats.get("exact_flow_max_k_exceeded"):
                record["mfd_lowerbound"] = max(record.get("mfd_lowerbound") or 0, k + 1)
                stats["mfd_status"] = f"MFD > k = {k} (every k' <= k excluded)"
            elif mfd_stats.get("constraint_flow_infeasible"):
                record["mfd_lowerbound"] = math.inf
                stats["mfd_status"] = "no decomposition satisfies the constraints"
            else:
                if lb is not None:
                    record["mfd_lowerbound"] = max(record.get("mfd_lowerbound") or 0, lb)
                record["mfd_undecided_from"] = min(record.get("mfd_undecided_from", math.inf), k)
                stats["mfd_status"] = "undecided within the budget"
            if lb is not None:
                stats["mfd_lowerbound"] = lb
        else:
            import flowpaths.kflowdecomp as kfd
            decomposer = kfd.kFlowDecomp(H, k=k, optimization_options=options, **common)
            decomposer.solve()
            if decomposer.is_solved():
                solution = decomposer.get_solution(remove_empty_paths=True)
                paths = solution.get("_paths_internal", solution["paths"])
                validated = _validate(model, paths, solution["weights"])
                if validated is not None:
                    found = ("kfd", validated)
                    _remember_decomposition(record, "kfd", paths, solution["weights"])
                stats["mfd_status"] = "kfd solved" + ("" if validated is not None else " (invalid for the model)")
            else:
                import flowpaths.utils.solverwrapper as sw
                status = decomposer.solver.get_model_status() if hasattr(decomposer, "solver") else None
                if status == sw.SolverWrapper.infeasible_status:
                    record["mfd_lowerbound"] = max(record.get("mfd_lowerbound") or 0, k + 1)
                    stats["mfd_status"] = f"kfd infeasible: MFD > k = {k}"
                else:
                    stats["mfd_status"] = f"kfd undecided ({status})"
    except Exception as e:  # the step only decides; the model is solved as usual otherwise
        logger.warning(f"{__name__}: the exact-flow MFD step failed: {type(e).__name__}: {e}")
        stats["mfd_status"] = f"failed: {type(e).__name__}"
    stats["mfd_time"] = time.perf_counter() - start
    return found

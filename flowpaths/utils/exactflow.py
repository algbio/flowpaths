"""
Error models on exact flows.

If the flow values `f` of the edges that are not ignored are already a flow (conserved at every node, with the
ignored edges, which have no flow value to explain, free), then for the error models
[`kLeastAbsErrors`](k-least-absolute-errors.md), [`kLeastSquares`](k-least-squares.md) and
[`kMinPathError`](k-min-path-error.md) on DAGs the optimum is 0 if and only if some decomposition of `f` into at most
k paths satisfies the requirements of the model (subpath constraints and their coverage, covered by paths of weight at
least the minimum weight; no additional edge; the weight type and the weight bounds; `cover_every_edge`; the trusted edges used): such a
decomposition, padded with copies of weight 0 (the models allow weight 0), is a feasible solution of objective 0, and
every objective is at least 0.

**Zero-error certificate** (option `optimize_with_exact_flow_certificate`, default `True`): if `f` is a flow, the
constructor tries heuristic decompositions of it (greedy-width; with integer flow values also the catfish heuristic
and, with contiguous subpath constraints of full coverage, the bridge heuristic of Williams et al., see
`flowpaths/utils/fdscheuristic.py`), and then one `kFlowDecomp` with exactly k paths within
`exact_flow_mfd_time_limit` seconds (default 2; at most a quarter of the time limit of the solver; 0 = no such step).
A decomposition that passes the exact check `_validate` is installed as the optimal solution, and no (M)ILP is built.
The model is then solved, with the same interface as a model solved by the solver (`get_solution()`,
`get_objective_value()`, `is_valid_solution()`, `solve_statistics`, `solver.get_model_status() == "kOptimal"`).
Otherwise the model is the usual one. The statistics are in `solve_statistics["exact_flow"]`.

**Product flow conservation gate** (option `exact_flow_pfc_gate`, default `True`; kLeastAbsErrors and kLeastSquares
on DAGs): when `optimize_with_product_flow_conservation` is not given and the model would turn it on by default, it is
turned off if there are no subpath constraints and `f` is a flow: the LP bound of these rows is the distance from `f` to
the nearest flow, 0 here, so they only cost. Exact (the rows are valid inequalities, not needed by the model).

The certificate is not applied with given weights, with `path_length_factors` (kMinPathError), with an external solution, with external safe
paths, with a `coverage_decay` attribute, with an objective cutoff that is not a number >= 0 (see NumPathsOptimization:
the solver would report no solution), or with solver options other than the common valid ones (so that their
validation by the solver is not bypassed) (a model in which a decomposition of `f` with zero plain error need not have objective 0).
"""

import math
import time
from collections import defaultdict

import networkx as nx

from flowpaths.utils.logging import logger

# Tolerance for finding candidate flows. Certificate replay below requires equality.
FLOW_TOLERANCE = 1e-9

DEFAULT_CERTIFICATE = True
DEFAULT_PFC_GATE = True
# One kFlowDecomp with exactly k paths (weight-0 paths allowed) within this many seconds
DEFAULT_MFD_TIME_LIMIT = 2.0
# The kFlowDecomp step uses at most this share of the time limit of the solver
MFD_MAX_SHARE_OF_TIME_LIMIT = 0.25
# The greedy decomposition used to decide "f is a flow" with ignored edges stops after this many paths per edge
GREEDY_MAX_PATHS_FACTOR = 1
# Time limit (seconds) of each heuristic decomposition (catfish, bridge heuristic)
HEURISTIC_TIME_LIMIT = 5.0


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
        if raw and self.external_solver == "gurobi":
            return 2  # GRB.OPTIMAL, without importing an optional backend
        if raw and self.external_solver == "cpsat":
            return "OPTIMAL"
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


class StoppedSolver(CertifiedSolver):
    """The same for a model whose solver stopped, for example at the time limit, with a known solution as its incumbent."""

    def __init__(self, certified: CertifiedSolver, status: str):
        super().__init__(certified.get_objective_value(), certified.external_solver, certified.time_limit)
        self._status = status

    def get_model_status(self, raw=False):
        if raw and self._status == "kTimeLimit":
            return {"gurobi": 9, "cpsat": "FEASIBLE"}.get(self.external_solver, self._status)
        return self._status


# ------------------------------------------------------------------------------------------------ options
def init_options(model, optimization_options: dict):
    """Reads the options of this module into `model` (the error models on DAGs)."""
    optimization_options = optimization_options or {}
    certificate = optimization_options.get("optimize_with_exact_flow_certificate", DEFAULT_CERTIFICATE)
    if not isinstance(certificate, bool):
        logger.error(f"{__name__}: optimize_with_exact_flow_certificate must be True or False, not {certificate!r}")
        raise ValueError(f"optimize_with_exact_flow_certificate must be True or False, not {certificate!r}")
    model.optimize_with_exact_flow_certificate = certificate
    t = optimization_options.get("exact_flow_mfd_time_limit", DEFAULT_MFD_TIME_LIMIT)
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not t >= 0:
        logger.error(f"{__name__}: exact_flow_mfd_time_limit must be a non-negative number, not {t!r}")
        raise ValueError(f"exact_flow_mfd_time_limit must be a non-negative number, not {t!r}")
    model.exact_flow_mfd_time_limit = t
    gate = optimization_options.get("exact_flow_pfc_gate", DEFAULT_PFC_GATE)
    if not isinstance(gate, bool):
        logger.error(f"{__name__}: exact_flow_pfc_gate must be True or False, not {gate!r}")
        raise ValueError(f"exact_flow_pfc_gate must be True or False, not {gate!r}")
    model.exact_flow_pfc_gate = gate


def pfc_gate_turns_off(model) -> bool:
    """
    Option `exact_flow_pfc_gate` (see the module documentation): whether the product flow conservation, on by default
    in `model`, is turned off because the flow values are a flow (no given weights, no subpath constraints). Called by
    `_product_flow_conservation_default()` of kLeastAbsErrors and kLeastSquares, only when the option
    `optimize_with_product_flow_conservation` is not given.
    """
    if not getattr(model, "exact_flow_pfc_gate", False):
        return False
    if getattr(model, "solution_weights_superset", None) is not None:
        return False
    if len([c for c in _input_constraints(model) if len(c) > 0]) > 0:
        return False
    status = flow_status(model)
    stats = _stats(model)
    stats["is_flow"] = status["is_flow"]
    stats["flow_check"] = status["method"]
    stats["flow_check_time"] = status["time"]
    stats["pfc_gate"] = bool(status["is_flow"])
    if status["is_flow"]:
        logger.info(f"{__name__}: the flow values are a flow: product flow conservation off (its LP bound is 0)")
    return bool(status["is_flow"])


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


def flow_status(model) -> dict:
    """
    Whether the flow values of the counted edges of `model` (not ignored, not additional) are a flow of its st-graph
    (`model.G`), with the inner ignored edges free (any non-negative flow), the additional edges carrying 0, and the
    edges from the global source and to the global sink free. Returns a dict with `"is_flow"`, `"method"` (how it was
    decided), `"time"`, `"integral"`, and, if `f` is a flow, `"completion"`: a flow of `model.G` (all its edges) equal
    to `f` on the counted edges, and `"greedy"`: a greedy decomposition `(paths, weights)` of it, if the greedy found
    one. Computed once per model.
    """
    status = model.__dict__.get("_exact_flow_status")
    if status is None:
        start = time.perf_counter()
        status = _compute_flow_status(model)
        status["time"] = time.perf_counter() - start
        model._exact_flow_status = status
    return status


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
    # inside a component cancel out, so the net must be 0, or <= 0 (>= 0) if the component has an edge from the source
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
        return {"is_flow": True, "method": "conservation", "integral": integral,
                "completion": _completion_from_counted(model, flows), "greedy": None}

    # 2. The greedy decomposition with the inner free edges unbounded: if it explains f exactly, f is a flow (and the
    # explained flow of its paths is a completion)
    greedy = _greedy_decomposition(model, flows, max_paths=GREEDY_MAX_PATHS_FACTOR * len(counted) + 1)
    if greedy is not None:
        paths, weights = greedy
        completion = _explained_flow(G, paths, weights)
        _add_source_sink_flows(G, completion)
        return {"is_flow": True, "method": "greedy", "integral": integral, "completion": completion, "greedy": greedy}

    # 3. Exactly: a feasible flow equal to f on the counted edges (a minimum flow with integer values, an LP otherwise)
    completion = _feasible_completion(model, flows, integral)
    if completion is None:
        return {"is_flow": False, "method": "min_flow" if integral else "lp", "integral": integral}
    return {"is_flow": True, "method": "min_flow" if integral else "lp", "integral": integral,
            "completion": completion, "greedy": None}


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


def _feasible_completion(model, flows: dict, integral: bool):
    """
    A flow of `model.G` (all edges, the source and sink edges included) equal to `f` on the counted edges and 0 on the
    additional edges; `None` if there is none. With integer flow values: a minimum flow (network simplex, integral);
    otherwise an LP (the nearest flow).
    """
    G = model.G
    additional = set(model.additional_edges)
    if integral:
        from flowpaths.utils import mfdbounds
        lower = {e: int(round(v)) for e, v in flows.items()}
        upper = dict(lower)
        for e in additional:
            upper[e] = 0
        try:
            result = mfdbounds.min_flow(G, lower, upper)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"{__name__}: the minimum flow failed: {e}")
            return None
        if result is None:
            return None
        return {e: int(round(v)) for e, v in result[1].items()}
    from flowpaths.utils import objectivebound
    solver_options = {key: v for key, v in (getattr(model, "solver_options", None) or {}).items()
                      if key not in ("objective_cutoff", "time_limit")}
    try:
        corrected = objectivebound.min_error_flow_values(G, {e: float(v) for e, v in flows.items()}, {}, additional,
                                                         solver_options, 10.0, statistics=model.solve_statistics)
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
    non-negative and within the bounds of the model (`model._exact_flow_weight_ub()`); the flow explained on every
    counted edge equals its flow value exactly; no additional edge used; every subpath constraint covered (with the coverage of the
    model) by a path of weight at least the minimum weight; with `cover_every_edge`, every counted edge used by a path;
    every trusted edge (`trusted_edges_for_safety`) used by a path.
    Returns `(paths, weights, errors)` padded to k paths (copies of the first path, of weight 0), where `errors` are
    the absolute errors of the counted edges, or `None`.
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
    weight_ub = model._exact_flow_weight_ub()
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
    # A relative residual can hide positive loss even for exactly representable data (e.g. 0.25 at 1e9): the
    # observations must be explained exactly. With float weights, exactly means up to the rounding of the float
    # arithmetic on these values: the greedy weights are differences of observations, explained[e] is a sum of
    # n = len(out_paths) of them, and the observations of a float flow are such sums too (0.1 + 0.2 is not the float
    # 0.3). A sum of n terms has n - 1 roundings, each of at most half a unit in the last place of the largest value,
    # on either side. One path is compared exactly; the residuals that remain are reported as the errors.
    if weight_type == float:
        largest = max([abs(value) for value in flows.values()] + [abs(value) for value in explained.values()], default=0.0)
        roundoff = 2 * (len(out_paths) - 1) * math.ulp(largest)
        errors = {e: abs(float(value) - explained[e]) for e, value in flows.items()}
        if any(error > roundoff for error in errors.values()):
            return None
    else:
        if any(explained[e] != value for e, value in flows.items()):
            return None
        errors = dict.fromkeys(flows, weight_type(0))
    if getattr(model, "cover_every_edge", False) and any(e not in used for e in counted):
        return None
    # the trusted edges (given, or edges of the subpath constraints of full coverage) are in every solution of the model
    trusted = (getattr(model, "optimization_options", None) or {}).get("trusted_edges_for_safety") or ()
    if any(e not in used for e in trusted):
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
    coverage).
    """
    completion = status.get("completion")
    if status.get("greedy") is not None:
        yield ("greedy",) + tuple(status["greedy"])
    if completion is None:
        return
    if status.get("greedy") is None:
        greedy = _greedy_on_completion(model, completion)
        if greedy is not None:
            yield ("greedy",) + greedy
    if not status.get("integral"):
        return
    from flowpaths.utils import fdscheuristic
    positive = {e: int(v) for e, v in completion.items() if v > 0}
    H = nx.DiGraph()
    H.add_edges_from(positive)
    constraints = [c for c in _input_constraints(model) if len(c) > 0]
    if len(constraints) == 0:
        try:
            decomposition = fdscheuristic._decompose(H, positive, "catfish", time_limit=HEURISTIC_TIME_LIMIT)
            yield ("catfish", [p[1:-1] for _, p in decomposition], [w for w, _ in decomposition])
        except Exception as e:  # a heuristic only (e.g. its time-out)
            logger.debug(f"{__name__}: the catfish heuristic failed: {e}")
        return
    contiguous = all(all(a[1] == b[0] for a, b in zip(c[:-1], c[1:])) for c in constraints)
    if not (model._full_coverage_of_constraints() and contiguous and 0 < _min_weight(model) <= 1):
        return
    for method in ("greedy", "catfish"):
        try:
            instance = fdscheuristic.FDSCInstance(H, positive, [[tuple(e) for e in c] for c in constraints])
            if not instance.is_feasible():
                return
            decomposition = instance.decomposition(method=method, reweight=True, time_limit=HEURISTIC_TIME_LIMIT)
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


def certificate_applies(model) -> str:
    """`""` if the certificate can be tried on `model`, otherwise why not."""
    if getattr(model, "solution_weights_superset", None) is not None:
        return "given weights (solution_weights_superset)"
    if len(getattr(model, "path_length_factors", []) or []) > 0:
        return "path_length_factors"
    if getattr(model, "external_solution_paths", None) is not None:
        return "external solution"
    if getattr(model, "external_safe_paths", None) is not None:
        # paths promised to be in every optimal solution, which the model enforces
        return "external safe paths"
    if getattr(model, "coverage_decay", None) is not None:
        # a model explaining w_i * (decay) at each element: a decomposition of f with zero plain error is not one with
        # zero error there
        return "coverage_decay"
    return _solver_options_reason(model)


# The solver options with which a certificate (no solver is built) has the same outcome as the solver
_ORDINARY_SOLVER_OPTIONS = {"external_solver", "time_limit", "threads", "tolerance", "log_to_console", "presolve",
                            "highs_run_rens", "objective_cutoff", "highs_presolve_aggregator", "cpsat_params"}


def _solver_options_reason(model) -> str:
    """
    A solver-free optimum must not bypass the semantics or the validation of the solver: the objective cutoff (of
    NumPathsOptimization; a certificate has objective 0, so it applies only if the cutoff is a number >= 0), and the
    errors that the solver would raise on its options. Only the common, valid configurations are accepted; otherwise
    the model is built and solved as usual. Returns `""` or why not.
    """
    from flowpaths.utils.solverwrapper import SolverWrapper
    options = getattr(model, "solver_options", None) or {}
    cutoffs = [options.get("objective_cutoff", None)]
    if getattr(model, "supports_objective_cutoff", False):
        cutoffs.append((getattr(model, "optimization_options", None) or {}).get("objective_cutoff", None))
    for cutoff in cutoffs:
        if cutoff is None:
            continue
        if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not cutoff >= 0:
            # (negative: no solution of objective 0 is within it; invalid: the solver raises)
            return "objective cutoff"
    if set(options) - _ORDINARY_SOLVER_OPTIONS:
        return "custom solver options"
    if options.get("external_solver", SolverWrapper.external_solver) not in ("highs", "gurobi", "cpsat"):
        return "unsupported solver"
    tolerance = options.get("tolerance", SolverWrapper.tolerance)
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not tolerance >= 1e-9:
        return "invalid solver tolerance"
    threads = options.get("threads", SolverWrapper.threads)
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        return "invalid solver threads"
    limit = options.get("time_limit", SolverWrapper.time_limit)
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not limit > 0:
        return "invalid solver time limit"
    if options.get("log_to_console", SolverWrapper.log_to_console) not in ("true", "false"):
        return "nonstandard solver logging"
    return ""


def try_certificate(model) -> bool:
    """
    Options `optimize_with_exact_flow_certificate` and `exact_flow_mfd_time_limit` (see the module documentation).
    Called by the constructors of the error models on DAGs after the constructor of `AbstractPathModelDAG` (whose
    graph contraction is still the identity) and before `create_solver_and_paths()`. If a zero-error certificate is
    found, it is installed (`model._install_exact_flow_certificate`) and `True` is returned: the model is then solved,
    and the constructor returns without building the (M)ILP.
    """
    if not model.optimize_with_exact_flow_certificate:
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
    found = None
    for source, paths, weights in _decompositions(model, status):
        validated = _validate(model, paths, weights)
        if validated is not None:
            found = (source, validated)
            break
    stats["heuristics_time"] = time.perf_counter() - start
    if found is None and model.exact_flow_mfd_time_limit > 0:
        found = _try_kfd(model, stats)
    stats["time"] = time.perf_counter() - start
    if found is None:
        stats["certificate"] = None
        stats["case"] = "undecided"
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


# The dictionaries of variables keyed by edges of the models (`contraction.OriginalEdgeKeyed` attributes of
# AbstractPathModelDAG): without an (M)ILP they are empty
VARIABLE_DICTS = ("edge_vars", "edge_vars_sol", "edge_position_vars", "pi_vars", "gamma_vars", "edge_selected_vars",
                  "edge_used_vars", "edge_errors_vars", "residual_vars", "squared_residual_vars",
                  "additional_edges_used_vars")


def install_solver(model, objective_value: float):
    """
    Sets `model.solver` to a `CertifiedSolver` (see `_install_exact_flow_certificate` of the models). The model has no
    (M)ILP: every dictionary of variables keyed by edges that the model has not set (`edge_vars`, `pi_vars`, ...; see
    `VARIABLE_DICTS`) is set to an empty dict, so reading it is safe; the solution is available only through
    `get_solution()`.
    """
    from flowpaths.utils.solverwrapper import SolverWrapper
    for name in VARIABLE_DICTS:
        if "_model_" + name not in model.__dict__:
            setattr(model, name, {})
    solver_options = getattr(model, "solver_options", None) or {}
    model.solver = CertifiedSolver(objective_value, solver_options.get("external_solver", SolverWrapper.external_solver),
                                   solver_options.get("time_limit", float("inf")))


# ------------------------------------------------------------------------------------------------ kFlowDecomp at k
def _try_kfd(model, stats: dict):
    """
    One `kFlowDecomp` with exactly k paths (weight-0 paths allowed) on `f`, with the subpath constraints of the model,
    within `exact_flow_mfd_time_limit` seconds (at most a quarter of the time limit of the solver). Returns
    `(source, validated)` or `None`.
    """
    k = model.k
    if len(getattr(model.G, "additional_starts", []) or []) + len(getattr(model.G, "additional_ends", []) or []) > 0:
        stats["mfd_status"] = "skipped: additional starts or ends"
        return None
    budget = float(model.exact_flow_mfd_time_limit)
    time_limit = (model.solver_options or {}).get("time_limit", float("inf"))
    if time_limit != float("inf"):
        budget = min(budget, MFD_MAX_SHARE_OF_TIME_LIMIT * time_limit)
    if budget <= 0:
        stats["mfd_status"] = "skipped: no time"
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
    solver_options = {key: v for key, v in (model.solver_options or {}).items() if key != "objective_cutoff"}
    solver_options["time_limit"] = budget
    # the preprocessing of kFlowDecomp (the exact selection of the safe lists) also within the budget
    options = {"safe_lists_selection_time_limit": MFD_MAX_SHARE_OF_TIME_LIMIT * budget}
    found = None
    try:
        import flowpaths.kflowdecomp as kfd
        decomposer = kfd.kFlowDecomp(H, k=k, flow_attr=model.flow_attr, weight_type=model.weight_type,
                                     subpath_constraints=constraints,
                                     subpath_constraints_coverage=model.subpath_constraints_coverage,
                                     subpath_constraints_coverage_length=model.subpath_constraints_coverage_length,
                                     subpath_constraints_min_weight=_min_weight(model), length_attr=model.length_attr,
                                     elements_to_ignore=ignored, optimization_options=options,
                                     solver_options=solver_options)
        decomposer.solve()
        if decomposer.is_solved():
            solution = decomposer.get_solution(remove_empty_paths=True)
            paths = solution.get("_paths_internal", solution["paths"])
            validated = _validate(model, paths, solution["weights"])
            if validated is not None:
                found = ("kfd", validated)
            stats["mfd_status"] = "kfd solved" + ("" if validated is not None else " (invalid for the model)")
        else:
            status = decomposer.solver.get_model_status() if hasattr(decomposer, "solver") else None
            stats["mfd_status"] = f"kfd not solved ({status})"
    except Exception as e:  # the step only decides; the model is solved as usual otherwise
        logger.warning(f"{__name__}: the exact-flow kFlowDecomp step failed: {type(e).__name__}: {e}")
        stats["mfd_status"] = f"failed: {type(e).__name__}"
    stats["mfd_time"] = time.perf_counter() - start
    return found

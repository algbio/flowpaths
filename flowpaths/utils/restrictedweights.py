"""
**Restricted-weight probe** and **forced weights** for exact flow decomposition on DAGs (`MinFlowDecomp` and the
`kFlowDecomp` models of its loop over $k$; `kFlowDecomp` on its own for the forced weights). The theory, the proofs and
the experiments are in `notes/17_restricted_weights.md`.

## 1. The probe (`optimize_with_restricted_weights_probe`, MinFlowDecomp)

When the loop over $k$ of `MinFlowDecomp` reaches $k$, no decomposition with fewer than $k$ paths exists (every smaller
$k$ was proved infeasible, or skipped by a proven lower bound). Before solving the full kFlowDecomp ILP at $k$, the probe
solves the same ILP (same safe lists, fixings, contraction, antichain weights, subpath constraints, preprocessing cache)
with the extra constraint that every path weight lies in a small set $W$ (`restricted_weights_set`). Every solution of the
probe is a solution of kFlowDecomp at $k$, and is therefore optimal: a found solution is always certified, whatever $W$ is.
If the probe is infeasible or times out (budget: `restricted_weights_time_fraction` of the remaining time, at most
`restricted_weights_time_limit` seconds), the full ILP is solved with the remaining time, and nothing is lost but time.

The weight domain is common to all layers, so the feasible set of the probe is invariant under permutations of the
layers, and the layer-based safety optimizations (safe lists fixed to layers, fixing to zero, the selection of the safe
lists, the antichain weights, the weight-order symmetry breaking) keep a solution of the probe whenever the probe without
them has one (they are "without loss of generality" for every permutation-invariant solution set). This matters only for
the *completeness* of the probe (it is feasible at the optimum iff some optimal decomposition has all its weights in $W$);
its *soundness* needs nothing, since the probe only adds constraints to a model whose solutions are all valid.

Encodings (`restricted_weights_encoding`): with `"z"`, binaries $z_{i,w}$ ($w \\in D_i \\subseteq W$), $\\sum_w z_{i,w} = 1$,
$w_i = \\sum_w w z_{i,w}$ (the products $w_i x_{e,i}$ keep their McCormick encoding); with `"y"`, also
$\\pi_{e,i} = \\sum_w w\\,y_{e,i,w}$, $\\sum_w y_{e,i,w} = x_{e,i}$, $0 \\le y_{e,i,w} \\le z_{i,w}$ (the exact linearization of
$x_{e,i} z_{i,w}$, tighter in the linear relaxation). $D_i = \\{w \\in W : w \\le b_i\\}$, where $b_i$ is the bottleneck of the
safe list fixed to layer $i$ (the smallest flow value of its edges; $b_i$ = the largest flow value for a free layer).

On a DAG without subpath constraints, the probe with $W \\subseteq W_{MFDW}$ is the MFDW model of `mfdbounds` (SEA 2024)
restricted to $k$ paths (the paths of weight $w$ form an integer flow, and conversely): if MFDW was solved to optimality
before the loop, or proved infeasible, the probe cannot find anything new, and it is skipped.

## 2. Forced weights (`optimize_with_forced_weights`, `optimize_with_forced_weight_counts`)

Facts that hold for **every** decomposition into $k$ paths (integer weights for (F1)):

- (F1) an edge with $f(e) = 1$ is on exactly one path of positive weight, of weight 1; so an antichain of such edges
  of size $c_1$ forces at least $c_1$ paths of weight 1;
- (F2) for an antichain $A$ of positive exact edges, at most $k - |A|$ of its edges are on two or more paths of positive
  weight, the others are on exactly one path, whose weight is their flow value, and distinct such edges are on distinct
  paths. So, with $c_A(m)$ the number of edges of $A$ with value $m$ and $n_m$ the number of paths of weight $m$,
  $\\sum_m \\max(0, c_A(m) - n_m) \\le k - |A|$.

These are permutation-invariant, so they are added (with `optimize_with_forced_weight_counts`) as constraints on the
counts $n_m = \\sum_i z_{i,m}$, with a "free" option $z_{i,\\text{free}}$ for the layers whose weight is not a forced value
(the hybrid model; in the probe there is no free option). Facts about a specific safe list are applied after its WLOG
assignment to a layer (with `optimize_with_forced_weights`, integer weights):

- (L1) if the safe list $S_i$ fixed to layer $i$ contains an edge with $f(e) = 1$, then the path containing $S_i$ is the
  only positive path through $e$ and has weight 1: $w_i = 1$ (a constant, so the products of layer $i$ become linear), and,
  when all paths have positive weight (the loop of MinFlowDecomp, internal option `positive_path_weights`),
  $x_{e,j} = 0$ for $j \\ne i$;
- (P) when all paths have positive weight (the loop of MinFlowDecomp): $w_i \\ge 1$ and $\\pi_{e,i} \\ge x_{e,i}$ (so
  $\\sum_i x_{e,i} \\le f(e)$) on the edges with $f(e) < k$.
"""

import copy
import time

from . import antichains
from . import mfdbounds
from . import preprocessingcache
from .logging import logger

# Defaults of the optimization options
optimize_with_restricted_weights_probe = False
restricted_weights_set = "flows,flows_diffs"
restricted_weights_time_fraction = 0.25
restricted_weights_time_limit = 10.0
restricted_weights_encoding = "z"
restricted_weights_free_layers = 0
restricted_weights_engine = "auto"
optimize_with_forced_weights = False
optimize_with_forced_weight_counts = False

RESTRICTED_WEIGHT_SETS = ("flows", "flows_pow2", "flows_diffs", "antichain", "mingenset", "mingenset_flows", "greedy_flows",
                          "flows_heuristics", "flows_lp")
RESTRICTED_WEIGHT_ENCODINGS = ("z", "y")
RESTRICTED_WEIGHT_ENGINES = ("auto", "mfdw", "layered")

# Values within this relative tolerance (times the largest flow value) are the same value
VALUE_RELATIVE_TOLERANCE = 1e-9
# The largest value times the solver tolerance for which the counting constraints are added (E42)
MAX_Z_VALUE_ERROR = 0.1
# The largest number of antichains whose counting constraints (F2) are added
MAX_COUNT_ANTICHAINS = 4


# ============================================================================================ candidate sets W
def _value_tolerance(values, solver_options=None) -> float:
    scale = max([1.0] + [abs(v) for v in values])
    solver_tolerance = (solver_options or {}).get("tolerance", 1e-6)
    return max(VALUE_RELATIVE_TOLERANCE * scale, 10 * solver_tolerance)


def _dedup(values, tolerance: float) -> list:
    result = []
    for value in sorted(values):
        if not result or value - result[-1] > tolerance:
            result.append(value)
    return result


def candidate_weights(G, flow_attr: str, edges_to_ignore, weight_type, method, solver_options: dict = None,
                      time_limit: float = None, stats: dict = None) -> list:
    """
    The candidate weight set $W$ of the probe (sorted, positive) for the DAG `G`, by `method` (see
    `RESTRICTED_WEIGHT_SETS`, or an explicit list of numbers):

    - `"flows"`: the distinct positive flow values of the constrained edges (not ignored);
    - `"flows_pow2"`: these and the powers of two up to the largest one (the MFDW default; integer weights only);
    - `"flows_diffs"`: these and the differences $|f(e) - f(e')|$ of an edge $e$ entering and an edge $e'$ leaving the
      same node (a path entering by $e$ and leaving by $e'$ when all other paths through $e$ also use $e'$, or
      conversely, has such a weight);
    - `"antichain"`: the flow values of the edges lying in some maximum antichain (a subset of `"flows"`);
    - `"mingenset"`, `"mingenset_flows"`: a minimum generating set of the flow values (MinGenSet, an ILP within
      `time_limit`), alone or with the flow values (without it, `"flows"`);
    - `"greedy_flows"`: the flow values and the weights of the greedy (maximum-bottleneck) decomposition;
    - `"flows_heuristics"`: the flow values and the weights of the cheap heuristic decompositions of
      `flowpaths/utils/pathlp.py` (the greedy, three greedy variants, both variants of the catfish heuristic);
    - `"flows_lp"`: the flow values and the LP weights of the path LP (column generation, `pathlp.PathLP`, within
      `time_limit`).
    """
    import flowpaths.stdag as stdag

    stats = stats if stats is not None else {}
    if isinstance(method, (list, tuple, set)):
        values = [float(w) if weight_type is float else w for w in method if w > 0]
        return _dedup(values, _value_tolerance(values, solver_options))
    if method not in RESTRICTED_WEIGHT_SETS:
        logger.error(f"{__name__}: restricted_weights_set must be one of {RESTRICTED_WEIGHT_SETS} or a list, not {method!r}")
        raise ValueError(f"restricted_weights_set must be one of {RESTRICTED_WEIGHT_SETS} or a list, not {method!r}")
    stG = stdag.stDAG(G)
    flows = mfdbounds.get_constrained_flows(stG, flow_attr, edges_to_ignore)
    positive = [f for f in flows.values() if f > 0]
    tolerance = _value_tolerance(positive, solver_options)
    base = _dedup(positive, tolerance)
    if len(base) == 0:
        return []
    integer = weight_type is int and all(mfdbounds.is_integral(f) for f in positive)
    if method == "flows":
        return base
    if method == "flows_pow2":
        if not integer:
            return base
        return mfdbounds.get_mfdw_default_weights(flows)
    if method == "flows_diffs":
        values = list(base)
        for v in stG.nodes():
            if v == stG.source or v == stG.sink:
                continue
            ins = [flows[e] for e in stG.in_edges(v) if e in flows and flows[e] > 0]
            outs = [flows[e] for e in stG.out_edges(v) if e in flows and flows[e] > 0]
            for a in ins:
                for b in outs:
                    if abs(a - b) > tolerance:
                        values.append(abs(a - b))
        return _dedup(values, tolerance)
    if method == "antichain":
        structure = antichains.compute_antichain_structure(stG, flows, 0.0, tolerance)
        if structure is None or not structure.antichain_edges:
            return base
        return _dedup([flows[e] for e in structure.antichain_edges], tolerance)
    if method == "greedy_flows":
        paths, weights = stG.decompose_using_max_bottleneck(flow_attr)
        return _dedup(base + [w for w in weights if w > tolerance], tolerance)
    if method in ("flows_heuristics", "flows_lp"):
        from . import pathlp
        start_time = time.perf_counter()
        if method == "flows_heuristics":
            decompositions = pathlp.heuristic_decompositions(
                G, flow_attr, edges_to_ignore, catfish_time_limit=min(5.0, time_limit) if time_limit else 5.0, stG=stG)
            extra = [w for dec in decompositions.values() for w in dec["weights"] if w > tolerance]
        else:
            lp = pathlp.PathLP(G, flow_attr, edges_to_ignore, time_limit=time_limit if time_limit else 10.0, stG=stG)
            lp.solve()
            extra = lp.weights(integer=integer)
            stats["restricted_weights_lp_value"] = lp.value
            stats["restricted_weights_lp_optimal"] = lp.optimal
        stats[f"restricted_weights_{method}_time"] = time.perf_counter() - start_time
        return _dedup(base + [float(w) if weight_type is float else w for w in extra], tolerance)
    # MinGenSet
    generating_set = minimum_generating_set(stG, flows, weight_type, solver_options, time_limit, stats)
    if generating_set is None:
        return base
    if method == "mingenset":
        return _dedup([w for w in generating_set if w > tolerance], tolerance)
    return _dedup(base + [w for w in generating_set if w > tolerance], tolerance)


def minimum_generating_set(stG, flows: dict, weight_type, solver_options: dict = None, time_limit: float = None,
                           stats: dict = None):
    """
    A minimum generating set of the flow values of the constrained edges (`flows`) summing up to the source flow (the
    MinGenSet model, as in `MinFlowDecomp._get_lowerbound_with_min_gen_set`), or `None` if it is not solved within
    `time_limit`, or if an edge leaving a source of the graph is not constrained (then the total flow is not known).
    """
    import flowpaths.mingenset as mgs

    stats = stats if stats is not None else {}
    start_time = time.perf_counter()
    total = 0
    for v in stG.successors(stG.source):
        for e in stG.out_edges(v):
            if e not in flows:
                return None
        total += sum(flows[e] for e in stG.out_edges(v))
    numbers = sorted({f for f in flows.values() if f > 0})
    if len(numbers) == 0:
        return None
    options = copy.deepcopy(solver_options or {})
    if time_limit is not None:
        options["time_limit"] = max(1e-3, time_limit)
    model = mgs.MinGenSet(numbers=numbers, total=total, weight_type=weight_type, lowerbound=1,
                          remove_sums_of_two=True, solver_options=options)
    model.solve()
    stats["restricted_weights_mingenset_time"] = time.perf_counter() - start_time
    if not model.is_solved():
        stats["restricted_weights_mingenset_status"] = "not solved"
        return None
    stats["restricted_weights_mingenset_status"] = "solved"
    solution = list(model.get_solution())
    stats["restricted_weights_mingenset_size"] = len(solution)
    return solution


# ============================================================================================ the probe (MinFlowDecomp)
def _probe_skip_reason(mfd, fd_model, k: int, weights: list) -> str:
    stats = fd_model.solve_statistics if fd_model is not None else {}
    if len(getattr(fd_model, "_core_fixed_path_weights", {}) or {}) >= k or stats.get("antichain_weights") in (
            "given", "given_values", "determined", "infeasible"):
        # k = the width: the weights are already those of a maximum antichain (a linear, given-weights model)
        return "weights_determined"
    bounds = mfd._bounds_statistics
    free_layers = mfd.optimization_options.get("restricted_weights_free_layers", restricted_weights_free_layers)
    if len(mfd.subpath_constraints) == 0 and not free_layers and (bounds.get("mfdw_optimal") or bounds.get("mfdw_status") == "kInfeasible"):
        # The probe with W within the MFDW weights is MFDW restricted to k paths (see the module documentation)
        flows = mfdbounds.get_constrained_flows(fd_model.G if fd_model is not None else mfd._st_graph(),
                                                mfd.flow_attr, mfd.edges_to_ignore)
        try:
            mfdw_weights = set(mfdbounds.get_mfdw_default_weights(flows))
        except (TypeError, ValueError):
            mfdw_weights = set()
        if mfdw_weights and all(any(abs(w - x) <= 1e-9 * max(1.0, abs(w)) for x in mfdw_weights) for w in weights):
            return "mfdw_" + ("optimal" if bounds.get("mfdw_optimal") else "infeasible")
    return None


def _stages(method) -> list:
    """The candidate sets of the probe, tried in this order: a method name, a comma-separated list of method names, or a
    list whose items are method names or lists of numbers (a list of numbers alone is one explicit set)."""
    if isinstance(method, str):
        return [m.strip() for m in method.split(",") if m.strip()]
    if isinstance(method, (list, tuple)) and method and all(not isinstance(x, (list, tuple, str)) for x in method):
        return [list(method)]
    return list(method)


def run_prebuild_probe(mfd, k: int):
    """Try the compact unconstrained engine before paying for a layered model.

    A failed or timed-out probe never excludes k. The original k-loop invariant
    certifies any validated decomposition found here. No second probe is run after
    the layered build at the same k, so the preprocessing budget is shared.
    """
    optimization_options = mfd.optimization_options
    if not optimization_options.get("restricted_weights_prebuild", False) or not optimization_options.get(
            "optimize_with_restricted_weights_probe", optimize_with_restricted_weights_probe):
        return None
    if mfd.subpath_constraints or optimization_options.get("restricted_weights_free_layers", restricted_weights_free_layers) \
            or optimization_options.get("restricted_weights_engine", restricted_weights_engine) == "layered":
        return None
    flows = mfdbounds.get_constrained_flows(mfd._st_graph(), mfd.flow_attr, mfd.edges_to_ignore)
    if not all(mfdbounds.is_integral(f) for f in flows.values()):
        return None
    greedy = mfd._greedy_num_paths()
    if greedy is not None and greedy <= k:
        return None  # the existing constructor accepts this certificate directly
    mfd._prebuild_probe_k = k
    mfd._bounds_statistics["restricted_weights_prebuild_calls"] = mfd._bounds_statistics.get(
        "restricted_weights_prebuild_calls", 0) + 1
    result = run_probe(mfd, None, k)
    if result is not None:
        mfd._bounds_statistics["restricted_weights_prebuild_solved"] = k
    return result


def _candidate_stages(mfd, deadline, stats):
    """Cache candidate sets across k; optionally construct expensive tiers on demand."""
    optimization_options = mfd.optimization_options
    methods = _stages(optimization_options.get("restricted_weights_set", restricted_weights_set))
    if getattr(mfd, "_restricted_weights", None) is None:
        mfd._restricted_weights = []

    def extend(i):
        method = methods[i]
        start = time.perf_counter()
        budget = deadline - start
        weights = candidate_weights(mfd.G, mfd.flow_attr, mfd.edges_to_ignore, mfd.weight_type, method,
                                    mfd.solver_options, time_limit=budget if budget < float("inf") else None, stats=stats)
        name = method if isinstance(method, str) else "list"
        mfd._restricted_weights.append((name, weights))
        stats.setdefault("restricted_weights_size", {})[name] = len(weights)
        stats["restricted_weights_time"] = stats.get("restricted_weights_time", 0) + time.perf_counter() - start

    lazy = optimization_options.get("restricted_weights_lazy_candidates", False)
    if not lazy:
        for i in range(len(mfd._restricted_weights), len(methods)):
            extend(i)
    for i in range(len(methods)):
        if i >= len(mfd._restricted_weights):
            if time.perf_counter() >= deadline:
                return
            extend(i)
        yield mfd._restricted_weights[i]


def run_probe(mfd, fd_model, k: int):
    """
    The hook of the loop over $k$ of `MinFlowDecomp` (called with the kFlowDecomp model `fd_model` built for $k$,
    before solving it). With `optimize_with_restricted_weights_probe`, solves the probe at $k$ (module documentation,
    §1) for every candidate set of `restricted_weights_set`, in order, within one budget; returns the model that found
    a solution (optimal, since no decomposition with fewer than $k$ paths exists), and otherwise `fd_model`, whose time
    limit is reduced by the time of the probe. Statistics: `restricted_weights_*` in `mfd._bounds_statistics` (added to
    `solve_statistics`).

    Engines (`restricted_weights_engine`): `"layered"` is the kFlowDecomp model at $k$ with the weight domain (it keeps the
    safe lists, the fixings, the subpath constraints, ...); `"mfdw"` is the MFDW model of `mfdbounds` with
    $\\sum_w |g_w| = k$ (one integer flow $g_w$ per weight; equivalent to the layered probe without subpath constraints,
    compact and without symmetry; integer flow values only); `"auto"` (default) is `"mfdw"` if there are no subpath
    constraints, the flow values are integers and no free layer is allowed, and `"layered"` otherwise.
    """
    optimization_options = mfd.optimization_options
    # (the last kFlowDecomp model of the loop, for the statistics of an unsolved MinFlowDecomp)
    if fd_model is not None:
        mfd._last_loop_model = fd_model
        if getattr(mfd, "_prebuild_probe_k", None) == k:
            return fd_model
    if not optimization_options.get("optimize_with_restricted_weights_probe", optimize_with_restricted_weights_probe):
        return fd_model
    if fd_model is not None and fd_model.is_solved():
        return fd_model

    start_time = time.perf_counter()
    stats = mfd._bounds_statistics
    fraction = optimization_options.get("restricted_weights_time_fraction", restricted_weights_time_fraction)
    cap = optimization_options.get("restricted_weights_time_limit", restricted_weights_time_limit)
    encoding = optimization_options.get("restricted_weights_encoding", restricted_weights_encoding)
    engine = optimization_options.get("restricted_weights_engine", restricted_weights_engine)
    free_layers = optimization_options.get("restricted_weights_free_layers", restricted_weights_free_layers)
    if encoding not in RESTRICTED_WEIGHT_ENCODINGS:
        raise ValueError(f"restricted_weights_encoding must be one of {RESTRICTED_WEIGHT_ENCODINGS}, not {encoding!r}")
    if engine not in RESTRICTED_WEIGHT_ENGINES:
        raise ValueError(f"restricted_weights_engine must be one of {RESTRICTED_WEIGHT_ENGINES}, not {engine!r}")
    remaining = mfd.time_limit - mfd.solve_time_elapsed
    deadline = time.perf_counter() + max(0.0, min(fraction * remaining, cap if cap is not None else float("inf")))

    use_mfdw = engine == "mfdw" or (engine == "auto" and len(mfd.subpath_constraints) == 0 and not free_layers)
    tried = []
    limit = optimization_options.get("restricted_weights_max_candidates", None)
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("restricted_weights_max_candidates must be a positive integer or None")
    for name, weights in _candidate_stages(mfd, deadline, stats):
        if len(weights) == 0 or any(set(weights) <= set(previous) for previous in tried):
            # (a subset of a set already tried at this k: infeasible or timed out)
            continue
        reason = _probe_skip_reason(mfd, fd_model, k, weights)
        if reason is None and limit is not None and len(weights) > limit:
            reason = "candidate_limit"
        budget = min(deadline, time.perf_counter() + (mfd.time_limit - mfd.solve_time_elapsed)) - time.perf_counter()
        if reason is None and not budget > 0:
            reason = "no_time"
        if reason is not None:
            stats.setdefault("restricted_weights_probe_skipped", []).append([k, name, reason])
            if reason == "weights_determined":
                break
            continue
        tried.append(weights)
        solver_options = copy.deepcopy(mfd.solver_options)
        if budget < float("inf"):
            solver_options["time_limit"] = max(budget, 1e-3)
        probe_start = time.perf_counter()
        probe = None
        if use_mfdw:
            try:
                probe = mfdbounds.MFDWModel(G=mfd.G, flow_attr=mfd.flow_attr, edges_to_ignore=mfd.edges_to_ignore,
                                            weights=weights, lowerbound=k, upperbound=k, solver_options=solver_options)
            except ValueError:
                probe = None
            if probe is not None:
                probe.solve()
                status = "solved" if probe.is_solved() else str(probe.solve_statistics.get("mfdw_status"))
        if probe is None and fd_model is None:
            continue  # pre-build never falls back to a layered model
        if probe is None:
            probe = _layered_probe(mfd, k, weights, encoding, free_layers, solver_options)
            layered_build = time.perf_counter() - probe_start
            layered_solve_start = time.perf_counter()
            probe.solve()
            layered_solve = time.perf_counter() - layered_solve_start
            status = "solved" if probe.is_solved() else str(
                probe.solver.get_model_status() if getattr(probe, "solver", None) is not None else "none")
        elapsed = time.perf_counter() - probe_start
        if isinstance(probe, mfdbounds.MFDWModel):
            build = probe.solve_statistics.get("mfdw_build_time", 0)
            solve = probe.solve_statistics.get("mfdw_solver_time", 0)
        else:
            build, solve = layered_build, layered_solve
        stats["restricted_weights_probe_build_time"] = stats.get("restricted_weights_probe_build_time", 0) + build
        stats["restricted_weights_probe_solver_time"] = stats.get("restricted_weights_probe_solver_time", 0) + solve
        stats["restricted_weights_probe_calls"] = stats.get("restricted_weights_probe_calls", 0) + 1
        stats["restricted_weights_probe_time"] = stats.get("restricted_weights_probe_time", 0.0) + elapsed
        stats.setdefault("restricted_weights_probe_status", []).append(
            [k, name, "mfdw" if isinstance(probe, mfdbounds.MFDWModel) else "layered", status, round(elapsed, 4)])
        if probe.is_solved() and not probe.is_valid_solution():
            # (numerically invalid, e.g. weights of millions with the integrality tolerance: not used, E42 in the notes)
            stats["restricted_weights_probe_status"][-1][3] = "invalid"
            logger.warning(f"{__name__}: the restricted-weight probe returned an invalid solution at k = {k}; not used")
        elif probe.is_solved() and len(probe.get_solution(remove_empty_paths=True)["paths"]) <= k:
            stats["restricted_weights_probe_certified"] = k
            stats["restricted_weights_probe_certified_set"] = name
            probe.solve_statistics["restricted_weights_probe_certified"] = k
            logger.info(f"{__name__}: the restricted-weight probe ({name}) found a decomposition into k = {k} paths (optimal)")
            return probe
    # The full model gets the remaining time
    if mfd.time_limit < float("inf") and getattr(fd_model, "solver", None) is not None:
        fd_model.solver.set_time_limit(max(mfd.time_limit - mfd.solve_time_elapsed, 1e-3))
    return fd_model


def _layered_probe(mfd, k: int, weights: list, encoding: str, free_layers: int, solver_options: dict):
    """The kFlowDecomp model at k of the loop of `mfd`, with the weight domain `weights`."""
    import flowpaths.kflowdecomp as kflowdecomp
    from flowpaths.utils import subpathused

    probe_options = {**mfd._get_optimization_options_with_cache(), "restricted_weights_domain": list(weights),
                     "restricted_weights_encoding": encoding, "optimize_with_greedy": False,
                     "restricted_weights_free_layers": free_layers}
    return kflowdecomp.kFlowDecomp(
        G=mfd.G,
        flow_attr=mfd.flow_attr,
        k=k,
        weight_type=mfd.weight_type,
        subpath_constraints=mfd.subpath_constraints,
        subpath_constraints_coverage=mfd.subpath_constraints_coverage,
        subpath_constraints_coverage_length=mfd.subpath_constraints_coverage_length,
        subpath_constraints_min_weight=mfd.subpath_constraints_min_weight,
        **subpathused.option_kwargs(mfd),
        length_attr=mfd.length_attr,
        elements_to_ignore=mfd.edges_to_ignore,
        optimization_options=probe_options,
        solver_options=solver_options,
    )


# ============================================================================================ forced weights (kFlowDecomp)
def _values_too_large(model) -> bool:
    """E42: flow values so large that the MIP integrality tolerance of a binary, times the value, exceeds
    MAX_Z_VALUE_ERROR; the forced weights are then not applied (with them, HiGHS returned invalid decompositions on a
    btad640 RefSim graph with flows up to 6.1 million, where the plain model happened to be valid)."""
    solver_tolerance = (getattr(model, "solver_options", None) or {}).get("tolerance", 1e-6)
    return float(model.w_max) * solver_tolerance > MAX_Z_VALUE_ERROR


def _positive_regime(model) -> bool:
    return bool(model.optimization_options.get("positive_path_weights", False))


def _fixed_layer_bottlenecks(model, exact: dict) -> dict:
    """{layer i: the smallest flow value of the exact edges of the safe list fixed to layer i} (fixed layers only)."""
    bottlenecks = {}
    for i, path in enumerate(model._fixed_layers()):
        values = [exact[e] for e in path if e in exact]
        if values:
            bottlenecks[i] = min(values)
    return bottlenecks


def apply_before_encoding(model):
    """
    (L1) of the module documentation, for a kFlowDecomp model, after the safety optimizations and before the products
    are encoded (so that the products of the layers with a forced weight are linear). With `optimize_with_forced_weights`
    and integer weights only.
    """
    optimization_options = model.optimization_options
    if not optimization_options.get("optimize_with_forced_weights", optimize_with_forced_weights) or model.is_solved():
        return
    if getattr(model, "solution_weights_superset", None) is not None or model.weight_type is not int:
        return
    exact = model._model_exact_flows()
    if not exact:
        return
    stats = model.solve_statistics
    if _values_too_large(model):
        stats["forced_weights_skipped"] = "values too large for the integrality tolerance"
        return
    positive = _positive_regime(model)
    num_layers, num_zero = 0, 0
    for i, path in enumerate(model._fixed_layers()):
        ones = [e for e in path if e in exact and abs(exact[e] - 1) <= 1e-9]
        if not ones:
            continue
        known = model._core_fixed_path_weights.get(i)
        if known is None:
            model._core_fixed_path_weights[i] = 1
        num_layers += 1
        if positive:
            for (u, v) in set(ones):
                for j in range(model.k):
                    if j != i and (u, v, j) not in model.edges_set_to_zero:
                        model._fix_edge_var(u, v, j, 0, "fw_one0")
                        num_zero += 1
    stats["forced_weights_layers"] = num_layers
    stats["forced_weights_zero_fixings"] = num_zero
    if num_layers > 0:
        stats["optimizations_applied"].add("optimize_with_forced_weights")


def _count_antichains(model, exact: dict, tolerance: float) -> list:
    """The antichains of (F2): the leftmost and rightmost maximum antichains and the level cuts with more than k/2
    positive exact edges, one per multiset of values (at most MAX_COUNT_ANTICHAINS)."""
    candidates = []
    structure = model._get_antichain_structure(exact, tolerance)
    if structure is not None:
        candidates += [structure.leftmost, structure.rightmost]
    level_cuts = preprocessingcache.cached(
        model._preprocessing_cache, ("level_cuts", model.contraction.method), model.G_model.get_level_cuts, anchor=model.G)
    cuts = sorted(([c for c in cut if c in exact and exact[c] > tolerance] for cut in level_cuts), key=lambda c: -len(c))
    candidates += cuts
    result, seen = [], set()
    for A in candidates:
        if 2 * len(A) <= model.k:
            continue
        key = tuple(sorted(exact[e] for e in A))
        if key in seen:
            continue
        seen.add(key)
        result.append(list(A))
        if len(result) >= MAX_COUNT_ANTICHAINS:
            break
    return result


def _weight_one_antichain_size(model, exact: dict, tolerance: float) -> int:
    """(F1): the largest number of pairwise incomparable exact edges with flow value 1 (integer weights)."""
    ones = {e for e, value in exact.items() if abs(value - 1) <= 1e-9}
    if not ones:
        return 0
    big = len(exact) + 1
    weights = {e: (big if e in ones else 1) for e, value in exact.items() if value > tolerance}

    def compute():
        result = antichains.max_weight_antichain(model.G_model, exact, weights, tolerance)
        return 0 if result is None else sum(1 for e in result[1] if e in ones)

    return preprocessingcache.cached(
        model._preprocessing_cache, ("forced_weights_ones", model.contraction.method), compute, anchor=model.G)


def apply_after_encoding(model):
    """
    For a kFlowDecomp model, after the products and the weight-order symmetry breaking are encoded:

    - with the internal option `restricted_weights_domain` (the probe): the weight domain $W$ (module documentation, §1);
    - with `optimize_with_forced_weight_counts`: the counting constraints (F1), (F2), with a free option per layer if
      there is no domain (the hybrid model);
    - with `optimize_with_forced_weights` or the probe, when all paths have positive weight (internal option
      `positive_path_weights`), integer weights: (P).
    """
    optimization_options = model.optimization_options
    if model.is_solved() or getattr(model, "solution_weights_superset", None) is not None:
        return
    domain = optimization_options.get("restricted_weights_domain", None)
    counts = optimization_options.get("optimize_with_forced_weight_counts", optimize_with_forced_weight_counts)
    forced = optimization_options.get("optimize_with_forced_weights", optimize_with_forced_weights)
    if domain is None and not counts and not forced:
        return
    if domain is None and _values_too_large(model):
        model.solve_statistics["forced_weights_skipped"] = "values too large for the integrality tolerance"
        return
    exact = model._model_exact_flows() or {}
    solver = model.solver
    stats = model.solve_statistics
    k = model.k
    weights = model.path_weights_vars
    all_values = [v for v in exact.values() if v > 0]
    value_tolerance = _value_tolerance(all_values, getattr(model, "solver_options", None))
    tolerance = VALUE_RELATIVE_TOLERANCE * max([1.0] + all_values)
    fixed_weights = dict(getattr(model, "_core_fixed_path_weights", {}) or {})
    bottlenecks = _fixed_layer_bottlenecks(model, exact)
    integer = model.weight_type is int
    start_time = time.perf_counter()

    # (P): all paths have positive weight
    free_layers = int(optimization_options.get("restricted_weights_free_layers", restricted_weights_free_layers) or 0)
    if domain is not None and free_layers == 0:
        lb = min(domain) if domain else None
    else:
        lb = 1 if integer else None
    if _positive_regime(model) and lb is not None and ((forced and integer) or domain is not None):
        num_rows = 0
        for i in range(k):
            if i not in fixed_weights:
                solver.add_constraint(weights[i] >= lb, name=f"fw_pos_i={i}")
        for (u, v, i) in model.edge_indexes:
            if (u, v, i) in model.edges_set_to_zero or (u, v, i) in model.edges_set_to_one:
                continue
            values = model._model_edge_exact_flow_values((u, v))
            if not values or min(values) >= k * lb:
                continue
            solver.add_constraint(model.pi_vars[(u, v, i)] >= lb * model.edge_vars[(u, v, i)], name=f"fw_pi_u={u}_v={v}_i={i}")
            num_rows += 1
        stats["forced_weights_positive_rows"] = num_rows

    if domain is None and not counts:
        return

    # The counting facts (F1), (F2): {value: required count}, and the antichain rows
    required = {}
    count_antichains = []
    if counts and exact:
        if integer:
            c1 = _weight_one_antichain_size(model, exact, tolerance)
            if c1 > 0:
                required[1] = c1
        count_antichains = _count_antichains(model, exact, tolerance)

    if domain is None and not required and not count_antichains:
        return

    def same(a, b):
        return abs(a - b) <= value_tolerance

    # The values with a z variable
    if domain is not None:
        values = _dedup(list(domain), value_tolerance)
        # (with restricted_weights_free_layers = r > 0, at most r layers have a weight outside the domain)
        allow_free = free_layers > 0
    else:
        values = _dedup(list(required) + [exact[e] for A in count_antichains for e in A], value_tolerance)
        allow_free = True

    # z[(i, w)]: layer i has weight w (w in its domain D_i); free[i]: layer i has a weight outside the forced values
    layer_domains = {}
    for i in range(k):
        if i in fixed_weights:
            continue
        ub = bottlenecks.get(i, model.w_max)
        layer_domains[i] = [t for t, w in enumerate(values) if w <= ub + value_tolerance]
    z_indexes = [(i, t) for i, ts in layer_domains.items() for t in ts]
    z_vars = solver.add_variables(z_indexes, name_prefix="kqz_", lb=0, ub=1, var_type="integer") if z_indexes else {}
    z = {(i, values[t]): z_vars[(i, t)] for (i, t) in z_indexes}
    free = {}
    if allow_free and layer_domains:
        free = solver.add_variables(list(layer_domains), name_prefix="kqf_", lb=0, ub=1, var_type="integer")
    if domain is not None and allow_free and free:
        solver.add_constraint(solver.quicksum(free[i] for i in free) <= free_layers, name="rw_free_layers")
    empty = [i for i, ts in layer_domains.items() if not ts and not allow_free]
    if empty:
        # no allowed weight for these layers: the probe is infeasible
        dummy = solver.add_variables(empty, name_prefix="kqe_", lb=0, ub=0, var_type="integer")
        for i in empty:
            solver.add_constraint(dummy[i] == 1, name=f"rw_empty_i={i}")
    for i, ts in layer_domains.items():
        if i in empty:
            continue
        ub = bottlenecks.get(i, model.w_max)
        terms = [z_vars[(i, t)] for t in ts] + ([free[i]] if allow_free else [])
        solver.add_constraint(solver.quicksum(terms) == 1, name=f"rw_one_i={i}")
        chosen = solver.quicksum(values[t] * z_vars[(i, t)] for t in ts) if ts else 0
        if allow_free:
            solver.add_constraint(weights[i] >= chosen, name=f"rw_lo_i={i}")
            solver.add_constraint(weights[i] <= chosen + ub * free[i], name=f"rw_hi_i={i}")
        else:
            solver.add_constraint(weights[i] == chosen, name=f"rw_w_i={i}")

    # The number of paths of weight m (a linear expression), for the counting constraints
    def count_of(m):
        constant = sum(1 for value in fixed_weights.values() if same(value, m))
        terms = [var for (i, w), var in z.items() if same(w, m)]
        return (solver.quicksum(terms) if terms else 0) + constant

    num_count_rows = 0
    for m, c in required.items():
        expression = count_of(m)
        if isinstance(expression, (int, float)):
            if expression < c:
                # no layer can take the value m: infeasible
                dummy = solver.add_variables([0], name_prefix="kqe_count_", lb=0, ub=0, var_type="integer")[0]
                solver.add_constraint(dummy == 1, name=f"fw_count_{num_count_rows}")
        else:
            solver.add_constraint(expression >= c, name=f"fw_count_{num_count_rows}")
        num_count_rows += 1
    for index, A in enumerate(count_antichains):
        multiplicity = {}
        for e in A:
            key = next((x for x in multiplicity if same(x, exact[e])), exact[e])
            multiplicity[key] = multiplicity.get(key, 0) + 1
        items = list(multiplicity.items())
        d = solver.add_variables([(index, t) for t in range(len(items))], name_prefix="kqd_", lb=0,
                                 ub=[c for _, c in items], var_type="continuous")
        for t, (m, c) in enumerate(items):
            solver.add_constraint(d[(index, t)] >= c - count_of(m), name=f"fw_def_{index}_{t}")
        solver.add_constraint(solver.quicksum(d[(index, t)] for t in range(len(items))) <= k - len(A),
                              name=f"fw_antichain_{index}")
        num_count_rows += 1

    # The exact linearization of the products with the domain (encoding "y", probe only)
    num_y = 0
    if domain is not None and not allow_free and optimization_options.get("restricted_weights_encoding", restricted_weights_encoding) == "y":
        y_indexes, rows = [], []
        for (u, v, i) in model.edge_indexes:
            if i not in layer_domains or (u, v, i) in model.edges_set_to_zero:
                continue
            flow_values = model._model_edge_exact_flow_values((u, v))
            if not flow_values:
                continue
            f = min(flow_values)
            ts = [t for t in layer_domains[i] if values[t] <= f + value_tolerance]
            if not ts:
                solver.add_constraint(model.edge_vars[(u, v, i)] == 0, name=f"rwy_none_u={u}_v={v}_i={i}")
                continue
            y_indexes += [(u, v, i, t) for t in ts]
            rows.append((u, v, i, ts))
        y = solver.add_variables(y_indexes, name_prefix="kqy_", lb=0, ub=1, var_type="continuous") if y_indexes else {}
        for (u, v, i, ts) in rows:
            for t in ts:
                solver.add_constraint(y[(u, v, i, t)] <= z_vars[(i, t)], name=f"rwy_z_u={u}_v={v}_i={i}_t={t}")
            solver.add_constraint(solver.quicksum(y[(u, v, i, t)] for t in ts) == model.edge_vars[(u, v, i)],
                                  name=f"rwy_x_u={u}_v={v}_i={i}")
            solver.add_constraint(model.pi_vars[(u, v, i)] == solver.quicksum(values[t] * y[(u, v, i, t)] for t in ts),
                                  name=f"rwy_pi_u={u}_v={v}_i={i}")
        num_y = len(y_indexes)

    stats["restricted_weights_z_variables"] = len(z)
    stats["restricted_weights_y_variables"] = num_y
    stats["forced_weights_count_rows"] = num_count_rows
    stats["forced_weights_required"] = {str(m): c for m, c in required.items()}
    stats["forced_weights_antichains"] = [len(A) for A in count_antichains]
    stats["restricted_weights_encoding_time"] = time.perf_counter() - start_time
    if domain is not None:
        stats["optimizations_applied"].add("restricted_weights_domain")
    if num_count_rows > 0:
        stats["optimizations_applied"].add("optimize_with_forced_weight_counts")

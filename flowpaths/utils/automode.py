"""
Feature-based choice of the optimizations (`optimization_options={"mode": "auto"}`).

Principle: *an optimization is applied when a cheap feature of the input says that its mechanism has something to
work on*. All optimizations chosen here are exact (they change the running time, never the optimal objective value),
so a wrong choice only costs time.

The module has three parts:

1. `compute_features()`: cheap features of an instance (milliseconds on the graphs of our benchmarks): the model, the
   weight type, the constraints, the number of weakly connected components, the fraction of edges kept by the unitig
   contraction, whether the graph has cycles and the share of edges inside strongly connected components, the width
   and k, the gap between a cheap upper bound and a cheap lower bound, and the fraction |T(U)|/m of edges trusted by
   the objective bound U.
2. `AUTO_RULES`: a short list of rules; each sets one or more keys of `optimization_options` from the features, and
   has a one-sentence mechanism (see `docs/solver-options-optimizations.md` and the decision diagram there).
3. `apply_auto_mode()`: called by the model constructors. It computes the features, applies the rules to the keys
   that the user did not set (explicit user options always win), and returns the resolved options (without the
   `"mode"` key, so that the models created internally, e.g. for the components or for the loop over k, reuse the
   decisions instead of recomputing them) and a report. The report is stored in `solve_statistics["auto_mode"]`.

Further rules (e.g. the given-weights safety R_agg of `flowpaths.research`) are added with `register_auto_rule()`,
see the placeholder `rule_given_weights_safety` below.
"""

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import networkx as nx

from flowpaths.utils.logging import logger

MODE_KEY = "mode"
MODES = ("default", "auto")
# The mode used when the user does not set `"mode"`. The static defaults of the models ("default") are kept for
# now; switching to "auto" is this one line, once the final experiments confirm the rules.
DEFAULT_MODE = "default"

# The model kinds known to the rules (see MODEL_KINDS_BY_CLASS)
MODEL_KINDS_BY_CLASS = {
    "MinFlowDecomp": "mfd",
    "kFlowDecomp": "kfd",
    "kLeastAbsErrors": "klae",
    "kLeastSquares": "kls",
    "kMinPathError": "kmpe",
    "MinFlowDecompCycles": "mfd_cycles",
    "kFlowDecompCycles": "kfd_cycles",
    "kLeastAbsErrorsCycles": "klae_cycles",
    "kLeastSquaresCycles": "kls_cycles",
    "kMinPathErrorCycles": "kmpe_cycles",
    # the discordant-nodes models (node-weighted DAGs; MinPathsMinDiscordantNodes resolves the rules once and passes the
    # resolved options to its kMinDiscordantNodes models; notes/43)
    "kMinDiscordantNodes": "dn",
    "MinPathsMinDiscordantNodes": "dn",
}
# The discordant-nodes models: their features come from the node-weighted graph (compute_dn_features)
DN_MODELS = {"dn"}
ERROR_MODELS = {"klae", "kmpe", "klae_cycles", "kmpe_cycles"}
MFD_MODELS = {"mfd", "mfd_cycles"}
# The least-squares models: objective sum_e c_e (f_e - phi_e)^2 (plus the penalty of the used additional edges)
LS_MODELS = {"kls", "kls_cycles"}


# --------------------------------------------------------------------------------------------------------------------
# 1. Features
# --------------------------------------------------------------------------------------------------------------------

def compute_dn_features(G: nx.DiGraph, flow_attr: str = None, constraints: list = None, solver: str = None,
                        additional_starts: list = None, additional_ends: list = None, **unused) -> dict:
    """
    The features of the discordant-nodes models (`"dn"`), on the node-weighted DAG `G`: its size, the number of
    subsequence constraints and of those left after the removal of the implied ones (flowpaths/utils/constraintclosure.py,
    milliseconds), the number of weakly connected components, the fraction of edges (u, v) with out-degree(u) = 1 =
    in-degree(v) (the chains that a unitig contraction would merge), and the solver.
    """
    start = time.perf_counter()
    constraints = [list(c) for c in (constraints or [])]
    f = {"model": "dn", "n": G.number_of_nodes(), "m": G.number_of_edges(), "constraints": len(constraints),
         "solver": solver, "additional_terminals": bool(additional_starts or additional_ends)}
    f["components"] = nx.number_weakly_connected_components(G) if G.number_of_nodes() else 0
    f["chain_edge_fraction"] = (sum(1 for u, v in G.edges() if G.out_degree(u) == 1 and G.in_degree(v) == 1)
                                / G.number_of_edges()) if G.number_of_edges() else 0.0
    f["constraints_after_reduction"] = None
    if constraints and not f["additional_terminals"]:
        try:
            from flowpaths.utils import constraintclosure
            reduced, _ = constraintclosure.close_and_reduce_constraints(G, constraints, mode="reduce")
            f["constraints_after_reduction"] = len(reduced)
        except Exception:  # pragma: no cover - defensive (e.g. a constraint with a node not in G)
            f["constraints_after_reduction"] = None
    f["time_ms"] = 1000 * (time.perf_counter() - start)
    return f


def _st_graph(G, cyclic: bool):
    # The models on DAGs and on graphs with cycles augment G with a global source and sink
    if isinstance(G, nx.DiGraph) and hasattr(G, "source") and hasattr(G, "sink"):
        return G
    if cyclic:
        from flowpaths import stdigraph
        return stdigraph.stDiGraph(G)
    from flowpaths import stdag
    return stdag.stDAG(G)


def compute_features(
    G: nx.DiGraph,
    model: str,
    flow_attr: str,
    weight_type: type = float,
    k: int = None,
    constraints: list = None,
    edges_to_ignore=None,
    error_scaling: dict = None,
    given_weights: list = None,
    compute_upper_bound: bool = True,
    full_coverage: bool = True,
    weight_type_converted: bool = False,
    solver: str = None,
    constraints_relaxed: bool = False,
    smallk_loss_counted_constraints: bool = False,
) -> dict:
    """
    Computes the features used by the rules of the auto mode.

    - `G`: the graph of the model (a `networkx.DiGraph`, or its `stDAG` / `stDiGraph`).
    - `model`: the model kind (`"mfd"`, `"klae"`, `"kmpe"`, `"mfd_cycles"`, `"kmpe_cycles"`, ...; see
      `MODEL_KINDS_BY_CLASS`).
    - `k`: the number of paths (for the models with a fixed number of paths; `None` means the width).
    - `constraints`: the subpath (or subset) constraints; `edges_to_ignore`: the ignored edges; `error_scaling`: the
      error scaling factors of `kLeastAbsErrors` (missing edges have factor 1); `given_weights`: the given path
      weights, if any; `full_coverage`: whether the subpath constraints must be covered entirely;
      `constraints_relaxed`: whether a solution may leave some constraints out (partially used constraints,
      flowpaths/utils/subpathused.py: then no rule may use them as safe paths, lower bounds or per-component).

    Returns a dict with the features, and their computation time in milliseconds (`"time_ms"`). Every feature that
    could not be computed is `None`.
    """
    start = time.perf_counter()
    edges_to_ignore = set(edges_to_ignore or [])
    constraints = constraints or []
    error_scaling = error_scaling or {}
    cyclic = model.endswith("_cycles")
    feats = {
        "model": model,
        "weight_type": getattr(weight_type, "__name__", str(weight_type)),
        "has_constraints": len(constraints) > 0,
        "num_constraints": len(constraints),
        # Set only by the loss constructors for full by-count coverage/use and
        # the default integer witness floor. Remaining API guards run later.
        "smallk_loss_counted_constraints": bool(smallk_loss_counted_constraints),
        # the constraints are contiguous paths of edges that must be covered entirely: the polynomial minimum path cover
        # with subpath constraints applies (flowpaths/utils/constrainedcovers.py)
        "contiguous_full_constraints": len(constraints) > 0 and bool(full_coverage) and not constraints_relaxed and all(
            len(R) > 0 and all(isinstance(e, tuple) and len(e) == 2 for e in R)
            and all(a[1] == b[0] for a, b in zip(R, R[1:])) for R in constraints),
        # the gaps of the constraints (consecutive edges not sharing a node), e.g. the node-path constraints of
        # NodeExpandedDiGraph; those with a unique bridge are filled by the rule constraint_gap_filling
        "constraint_gaps": sum(sum(1 for a, b in zip(R, R[1:]) if isinstance(a, tuple) and isinstance(b, tuple)
                                   and len(a) == 2 and len(b) == 2 and a[1] != b[0]) for R in constraints),
        "full_coverage": bool(full_coverage),
        # partially used subpath constraints (a solution may leave some out)
        "constraints_relaxed": bool(constraints_relaxed) and len(constraints) > 0,
        "has_ignored_edges": len(edges_to_ignore) > 0,
        "given_weights": given_weights is not None,
        # float weights requested, but every flow value integral: the model uses integer weights (see
        # integer_weights_for_integral_flows)
        "weight_type_converted": bool(weight_type_converted),
    }

    stG = _st_graph(G, cyclic)
    source, sink = stG.source, stG.sink
    inner_edges = [(u, v) for u, v in stG.edges() if u != source and v != sink]
    m = len(inner_edges)
    feats["n"] = stG.number_of_nodes() - 2
    feats["solver"] = solver   # the external solver, if the model passes it (kLeastAbsErrors)
    feats["m"] = m

    # Components: the weakly connected components with at least one edge (the global source and sink do not connect
    # them). A path lies in one component, so the problem can be split into them.
    H = nx.DiGraph()
    H.add_edges_from(inner_edges)
    feats["components"] = nx.number_weakly_connected_components(H) if m > 0 else 0

    # Cycles: the share of edges inside strongly connected components (0 on a DAG)
    if cyclic:
        scc_of = {}
        for i, scc in enumerate(nx.strongly_connected_components(H)):
            for v in scc:
                scc_of[v] = i
        scc_edges = sum(1 for u, v in inner_edges if scc_of[u] == scc_of[v])
        feats["cyclic"] = scc_edges > 0
        feats["scc_edge_share"] = scc_edges / m if m > 0 else 0.0
    else:
        feats["cyclic"] = False
        feats["scc_edge_share"] = 0.0

    # Depth: the number of edges of a longest path of the st-graph, without its global source and sink edges (DAGs)
    feats["longest_path_edges"] = None if cyclic else max(0, nx.dag_longest_path_length(stG) - 2)

    # Unitig contraction: the fraction of the edges of the st-graph kept by the contraction
    try:
        from flowpaths.utils import contraction
        stats = contraction.GraphContraction.unitigs(stG).get_statistics()
        feats["unitig_kept_fraction"] = stats["contracted_edge_number"] / max(1, stats["original_edge_number"])
    except Exception as e:  # pragma: no cover - defensive
        logger.debug(f"{__name__}: unitig feature failed: {e}")
        feats["unitig_kept_fraction"] = None

    # Width (of the edges with non-zero flow that are not ignored) and k
    zero_edges = stG.get_zero_flow_edges(flow_attr)
    width_ignored = edges_to_ignore | zero_edges
    try:
        width = stG.get_width(edges_to_ignore=list(width_ignored))
    except Exception as e:  # pragma: no cover - defensive
        logger.debug(f"{__name__}: width feature failed: {e}")
        width = None
    feats["width"] = width
    feats["k"] = k if k is not None else width

    flows = {e: stG.edges[e].get(flow_attr, 0) for e in inner_edges if e not in edges_to_ignore}
    feats["distinct_flow_values"] = len({f for f in flows.values() if f != 0})
    # Measured small-k loss regime. Broader rational/real cases remain available
    # by explicit opt-in; their native fallback is guarded in smallklossdispatch.
    feats["smallk_loss_integral_costs"] = model in {"klae", "kls"} and all(
        math.isfinite(value) and value == int(value) and error_scaling.get(edge, 1) in (0, 1)
        for edge, value in flows.items())
    # A two-path zero-error explanation has positive edge loads among x, y,
    # x+y. Preserve the existing native zero certificate whenever this cheap
    # necessary condition holds; conservation alone says nothing about k.
    two_scope = (model == "klae" and k == 2 and bool(constraints)
                 and feats["smallk_loss_integral_costs"]
                 and len(flows) == m and all(error_scaling.get(e, 1) == 1 for e in inner_edges))
    positive = sorted({int(value) for value in flows.values() if value > 0}) if two_scope else []
    feats["two_path_loss_bounded_domain"] = bool(two_scope and m <= 128 and feats["n"] <= 128
        and len(constraints) <= 16 and len(positive) <= 32)
    feats["two_path_loss_zero_possible"] = (len(positive) <= 2 or
        len(positive) == 3 and positive[0] + positive[1] == positive[2]) if two_scope else None

    # Cheap lower and upper bounds, and the fraction of trusted edges |T(U)|/m
    feats["lb"] = None
    feats["ub"] = None
    feats["gap"] = None
    feats["u_relative"] = None
    feats["trusted_by_u_fraction"] = None
    if compute_upper_bound and width is not None and m > 0:
        try:
            _bound_features(feats, stG, model, flow_attr, weight_type, flows, edges_to_ignore, error_scaling, constraints)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"{__name__}: bound features failed: {e}")

    feats["time_ms"] = 1000 * (time.perf_counter() - start)
    return feats


def _conserves_flow(stG, flow_attr, tolerance: float = 1e-9) -> bool:
    # Flow conservation at the nodes of G that are neither sources nor sinks of G (the nodes not adjacent to the
    # global source or sink of stG)
    for v in stG.nodes():
        if v == stG.source or v == stG.sink or stG.has_edge(stG.source, v) or stG.has_edge(v, stG.sink):
            continue
        inflow = sum(d.get(flow_attr, 0) for _, _, d in stG.in_edges(v, data=True))
        outflow = sum(d.get(flow_attr, 0) for _, _, d in stG.out_edges(v, data=True))
        if abs(inflow - outflow) > tolerance * max(1.0, abs(inflow)):
            return False
    return True


def _greedy_capacity(stG, flows: dict) -> dict:
    """The capacities of the greedy U of the error models: the flow of every counted edge, and for the ignored inner
    edges (no flow to explain, e.g. the edges between the expanded nodes of a node-weighted graph) the largest flow
    value, as the objective-bound heuristics of the models do (utils/objectivebound.py). Without them, no walk crossed
    an ignored edge, so on node-expanded graphs the greedy explained nothing and U was the total flow."""
    max_flow = max(flows.values(), default=0)
    inner = (e for e in stG.edges() if e[0] != stG.source and e[1] != stG.sink)
    return {e: (flows[e] if e in flows else max_flow) for e in inner if (flows.get(e, max_flow) or 0) > 0}


def _small_route_dimensions(stG, flows):
    """Return the total exchange dimension and the largest contribution at one vertex."""
    prefixes = {u: 1 for u in stG.successors(stG.source)
                if any(flows.get((u, v), 0) > 0 for v in stG[u])}
    dimension = routes = largest_local = 0
    for u in stG.topological_order:
        if u not in prefixes:
            continue
        count = prefixes[u]
        if count > 128:
            return None, largest_local
        outgoing = 0
        for v in stG[u]:
            if v == stG.sink:
                routes += count
            elif flows.get((u, v), 0) > 0:
                outgoing += 1
                prefixes[v] = prefixes.get(v, 0) + count
        local = (count - 1) * max(0, outgoing - 1)
        largest_local = max(largest_local, local)
        dimension += local
        if dimension > 8 or routes > 128:
            return None, largest_local
    return (dimension if routes else None), largest_local


def _bound_features(feats, stG, model, flow_attr, weight_type, flows, edges_to_ignore, error_scaling, constraints):
    from flowpaths.utils import mfdbounds, objectivebound
    width = feats["width"]
    if model in MFD_MODELS or model in ("kfd", "kfd_cycles"):
        # LB: the default lower bound of MinFlowDecomp (width, log2(D + 1), flow-width / weighted cut)
        lb = max(width, math.ceil(math.log2(feats["distinct_flow_values"] + 1)))
        wc = mfdbounds.compute_min_flow_lowerbound(stG, flow_attr=flow_attr, edges_to_ignore=edges_to_ignore,
                                                   weight_type=weight_type)
        if wc is not None:
            lb = max(lb, wc)
        feats["lb"] = lb
        # Antichain-determined weights (DAGs, flowpaths/utils/antichains.py): is k the width of the positive,
        # non-ignored edges (one min flow, the zero-flow edges removed), where k is the model's k (kFD) or the lower
        # bound, i.e. the first k tried (MFD)? Then the path weights are those of any maximum antichain. (The level cuts
        # with k positive edges, the former trigger, are a special case.)
        feats["antichain_width"] = None
        feats["antichain_width_matches_k"] = None
        if not model.endswith("_cycles"):
            target = feats["k"] if model == "kfd" else lb
            lower = {e: 1 for e, f in flows.items() if f > 0}
            upper = {e: 0 for e, f in flows.items() if f == 0}
            antichain_width = mfdbounds.min_flow_value(stG, lower, upper) if lower else None
            feats["antichain_width"] = antichain_width
            feats["antichain_width_matches_k"] = antichain_width is not None and target == antichain_width
        # UB: the greedy (maximum-bottleneck) decomposition, when the flow is conserved (DAGs only)
        if not model.endswith("_cycles") and len(edges_to_ignore) == 0 and _conserves_flow(stG, flow_attr):
            paths, weights = stG.decompose_using_max_bottleneck(flow_attr)
            # (reused by MinFlowDecomp, see apply_auto_mode)
            stG.__dict__["_auto_mode_greedy"] = (flow_attr, [list(p) for p in paths], list(weights))
            feats["ub"] = len(paths)
            feats["gap"] = len(paths) - lb
        if model == "mfd" and weight_type is int and not edges_to_ignore and len(flows) <= 256:
            feats["small_route_dimension"], feats["largest_local_exchange_dimension"] = _small_route_dimensions(stG, flows)
        return

    if model in ERROR_MODELS:
        # U: the greedy decomposition into the k heaviest paths (walks), weighted by their bottlenecks; the error of
        # this solution is an upper bound on the optimum of kLeastAbsErrors when it satisfies the constraints (the
        # library computes a possibly smaller U, see utils/objectivebound.py). LB = 0.
        k = feats["k"]
        capacity = _greedy_capacity(stG, flows)
        walks = objectivebound.widest_walks_greedy(stG, capacity, max_walks=k)
        explained = {}
        for walk, bottleneck in walks:
            for e in zip(walk[:-1], walk[1:]):
                explained[e] = explained.get(e, 0) + bottleneck
        total = sum(error_scaling.get(e, 1) * f for e, f in flows.items())
        u = sum(error_scaling.get(e, 1) * abs(f - explained.get(e, 0)) for e, f in flows.items())
        feats["lb"] = 0
        feats["ub"] = u
        feats["gap"] = u
        feats["u_relative"] = u / total if total > 0 else 0.0
        if model in ("klae", "klae_cycles"):
            trusted = sum(1 for e, f in flows.items() if error_scaling.get(e, 1) * f > u)
            feats["trusted_by_u_fraction"] = trusted / feats["m"]
        return

    if model in LS_MODELS:
        # As for the error models, with the least-squares objective: U = sum_e c_e (f_e - explained_e)^2 of the greedy
        # decomposition into the k heaviest paths (walks), and T(U) = {e : c_e f_e^2 > U} (utils/objectivebound.py).
        # LB = 0.
        k = feats["k"]
        capacity = _greedy_capacity(stG, flows)
        walks = objectivebound.widest_walks_greedy(stG, capacity, max_walks=k)
        explained = {}
        for walk, bottleneck in walks:
            for e in zip(walk[:-1], walk[1:]):
                explained[e] = explained.get(e, 0) + bottleneck
        total = sum(error_scaling.get(e, 1) * f * f for e, f in flows.items())
        u = sum(error_scaling.get(e, 1) * (f - explained.get(e, 0)) ** 2 for e, f in flows.items())
        feats["lb"] = 0
        feats["ub"] = u
        feats["gap"] = u
        feats["u_relative"] = u / total if total > 0 else 0.0
        trusted = sum(1 for e, f in flows.items() if error_scaling.get(e, 1) * f * f > u)
        feats["trusted_by_u_fraction"] = trusted / feats["m"]


# Integer weights for integral flows (research/long-narrow, notes/36): the models whose rules need integer weights (MFDW,
# catfish, the restricted-weight probe, the split weights, R_agg) skip themselves with float weights, although the flow
# values are often integers given as floats (e.g. the node abundances of the Huizenga-thesis perfect graphs).
INTEGER_WEIGHTS_KEY = "optimize_with_integer_weights_for_integral_flows"
INTEGER_WEIGHTS_MODELS = frozenset({"mfd"})
# Whether the auto mode converts (see rule integer_weights_for_integral_flows and notes/36 §2 for why this is not on)
INTEGER_WEIGHTS_IN_AUTO_MODE = False
INTEGRAL_FLOW_TOLERANCE = 1e-9


def flows_are_integral(G, flow_attr: str, edges_to_ignore=(), tolerance: float = INTEGRAL_FLOW_TOLERANCE) -> bool:
    """Whether every flow value of the edges of G that are not ignored is an integer (within `tolerance`, relative)."""
    ignored = set(edges_to_ignore or [])
    seen = False
    for u, v, f in G.edges(data=flow_attr):
        if (u, v) in ignored or f is None:
            continue
        seen = True
        if isinstance(f, bool) or not isinstance(f, (int, float)) or abs(f - round(f)) > tolerance * max(1.0, abs(f)):
            return False
    return seen


# Whether the warning of warn_if_integral_float_weights was issued (once per process: the models created internally, e.g.
# in the loop over k of MinFlowDecomp, would repeat it)
_integral_float_weights_warned = False


def warn_if_integral_float_weights(model_object, G, flow_attr: str, weight_type: type, edges_to_ignore=()) -> bool:
    """
    Logs a warning (once per process) when a model uses `weight_type=float` but every flow value is an integer: with
    `weight_type=int` more optimizations apply (e.g. the MFDW, catfish, restricted-weight and split-weight rules of the
    auto mode, and R_agg), so the model is usually faster. Returns whether the warning was issued now.
    """
    global _integral_float_weights_warned
    if _integral_float_weights_warned or weight_type is not float or not flow_attr:
        return False
    try:
        if not flows_are_integral(G, flow_attr, edges_to_ignore):
            return False
    except Exception:
        return False
    _integral_float_weights_warned = True
    logger.warning(
        f"{type(model_object).__name__}: weight_type=float, but all flow values are integers. If integer path weights "
        f"fit your data, pass weight_type=int: more optimizations apply and solving is usually faster. (For the error "
        f"models, integer weights can give a slightly larger optimum than real weights.) This warning is shown once.")
    return True


def integer_weight_type(model_object, G, flow_attr: str, weight_type: type, edges_to_ignore, optimization_options: dict):
    """
    The weight type a model should use: `int` instead of `float` when the option `optimize_with_integer_weights_for_integral_flows`
    is true (by default: in the auto mode iff INTEGER_WEIGHTS_IN_AUTO_MODE, for the models in INTEGER_WEIGHTS_MODELS) and
    every flow value is integral; otherwise `weight_type` unchanged. Returns `(weight_type, converted)`.

    For MinFlowDecomp, a decomposition with integer weights is one with real weights, so the minimum with integer weights
    is at least the minimum with real weights, and it can be larger: Vatinlen et al. (EJOR 2008, Fig. 5) give an integral
    flow whose unique minimum decomposition has fractional weights. Such flows appear rare (the two minima were equal on
    ~8,600 random small DAGs and on all 529 perfect-graph runs of notes/33), but the option is not exact: off by default.
    """
    if weight_type is not float:
        return weight_type, False
    optimization_options = optimization_options or {}
    kind = MODEL_KINDS_BY_CLASS.get(type(model_object).__name__)
    default = (INTEGER_WEIGHTS_IN_AUTO_MODE and optimization_options.get(MODE_KEY, DEFAULT_MODE) == "auto"
               and kind in INTEGER_WEIGHTS_MODELS)
    if not optimization_options.get("optimize_with_integer_weights_for_integral_flows", default):
        return weight_type, False
    if not flows_are_integral(G, flow_attr, edges_to_ignore):
        return weight_type, False
    return int, True


# --------------------------------------------------------------------------------------------------------------------
# 2. Rules
# --------------------------------------------------------------------------------------------------------------------

@dataclass
class AutoRule:
    """
    A rule of the auto mode.

    - `name`: a short identifier (reported in `solve_statistics["auto_mode"]`).
    - `keys`: the keys of `optimization_options` it sets. If the user set any of them, the rule is not applied.
    - `models`: the model kinds it applies to.
    - `mechanism`: one sentence: why the optimization helps.
    - `decide(features) -> (values: dict, reason: str[, fired: bool])`: the values of `keys`, why (with the feature
      values), and whether the optimization acts (default: some value is true).
    """
    name: str
    keys: tuple
    models: frozenset
    mechanism: str
    decide: Callable
    evidence: str = ""


AUTO_RULES: list = []


def register_auto_rule(rule: AutoRule, before: Optional[str] = None):
    """Adds a rule to the auto mode (at the end, or before the rule named `before`)."""
    names = [r.name for r in AUTO_RULES]
    if rule.name in names:
        AUTO_RULES[names.index(rule.name)] = rule
        return
    if before is not None and before in names:
        AUTO_RULES.insert(names.index(before), rule)
    else:
        AUTO_RULES.append(rule)


# Thresholds (derived on half A of the ablation study, validated on half B; results/feeling/auto_rules/summary.md)
UNITIG_KEPT_FRACTION_MAX = 0.99   # contract when the unitig contraction removes at least 1% of the edges
MFDW_MIN_GAP = 1                  # solve MFDW when the greedy decomposition is not certified by the lower bound
COMPONENT_DP_MIN_COMPONENTS = 2   # allocate the paths to the components by the DP when there are >= 2 components

# (the discordant-nodes models have their own rules, below)
ALL_MODELS = frozenset(MODEL_KINDS_BY_CLASS.values()) - DN_MODELS
# The models for which the product flow conservation is on in the auto mode (results/feeling/pfc_ext/summary.md)
PRODUCT_FLOW_CONSERVATION_MODELS = frozenset({"klae", "klae_cycles", "kls", "kls_cycles"})
# ... and for kMinPathError on DAGs only when k > width (research/integration2, results/feeling/integration2)
PRODUCT_FLOW_CONSERVATION_KPLUS_MODELS = frozenset({"kmpe"})
# The safe-list selection of the auto mode, per model (flowpaths/utils/safeselection.py, notes/05 §O11;
# results/feeling/auto_selection/summary.md); the other models keep the default "antichain"
SAFE_LISTS_SELECTION_BY_MODEL = {"mfd": "incompatible_lex", "kfd": "incompatible_lex", "klae": "incompatible_lex",
                                 "kmpe": "incompatible_lex", "mfd_cycles": "incompatible_lex",
                                 # discordant nodes (notes/43 §4): HiGHS 97 -> 99 solved, 1.14x on top of the closure
                                 "dn": "incompatible_lex"}
# The models for which the safe-lists lower bound on the number of paths is on in the auto mode
SAFE_LISTS_LOWERBOUND_MODELS = frozenset({"mfd", "mpc"})
SAFE_LISTS_SELECTION_EVIDENCE = (
    "vs the auto mode with the antichain selection, 1 thread, 60 s: MFD (with the flow-safe sequences and the lower "
    "bound below), 208 hard DAGs: HiGHS 103 -> 116 solved (1.46x), Gurobi 121 -> 132 (1.35x); 40 with subpath "
    "constraints: HiGHS 26 -> 29 (3.55x), Gurobi 28 -> 30 (2.02x); kMPE (k = width), 149 graphs: HiGHS 76 -> 91 "
    "(1.05x), Gurobi 131 -> 133 (1.37x); kLAE (k = width), 163 graphs: HiGHS 70 -> 74 (1.09x; 1.33x where the "
    "fixings differ), Gurobi 95 -> 103 (1.02x); largest_antichain: close on kMPE (89 / 132 solved), weaker on MFD and "
    "kLAE. Walk models and kLS (research/integration2, the 419 of 1,316 dev graphs where the fixings differ): MFD with "
    "cycles (87 of 209 RECOMB26 / viral perfect): HiGHS 80 -> 83 solved (1.04x; 1.30x > 1 s), Gurobi 81 -> 83 (1.10x; "
    "1.72x > 1 s), no graph lost: enabled; kMPE-cycles HiGHS 53 -> 52 (0.96x), Gurobi 67 -> 70 (1.14x); kLS DAGs HiGHS "
    "56 -> 57 (1.08x, 4 lost), Gurobi 61 -> 65 (1.13x); kLS-cycles 2 -> 2 of 38: not enabled"
    "; discordant nodes (MinPathsMinDiscordantNodes on MultiTrans graphs, 104 dev instances, HiGHS, on top of the "
    "constraint closure): 97 -> 99 solved, 1.14x (notes/43 §4)")
SAFE_LISTS_LOWERBOUND_EVIDENCE = (
    "on top of incompatible_lex, 248 MFD instances: HiGHS 145 -> 145 solved (1.04x), Gurobi 159 -> 162 (1.00x); k "
    "raised on 29; never above the optimum on 2,252 dev instances with a known optimum. MinPathCover with subpath "
    "constraints (research/integration2; 400 btad640 / sea24 dev graphs): HiGHS 394 -> 400, Gurobi 396 -> 400 solved "
    "(RefSim subpaths 114 -> 119, 116 -> 119; 2.1x / 3.0x on > 1 s), LB raised on 62; 0.86-0.97x on ms graphs")
CATFISH_EVIDENCE = (
    "vs auto, 1 thread, 60 s (research/mfd-loop, notes/25): 370 hard MFD DAGs (auto_selection 208, notes/17 sets, "
    "catfish-LP simulated and Salmon 300 s time-outs): HiGHS 156 -> 167 solved (+11, none lost), geo-mean 1.32x (1.49x "
    "where auto > 1 s); Gurobi 169 -> 172 (+5 / -2; both losses solved 1 of 3 times by either config near 60 s), 1.23x "
    "(1.39x); catfish-LP simulated time-outs HiGHS 25 -> 33, 1.88x, Gurobi 21 -> 23, 2.58x; catfish median 0.12 s, max "
    "4.5 s. One MFDW with W = default + catfish weights (union) beat a second MFDW run (1.17x / 1.09x)")
FDSC_HEURISTIC_EVIDENCE = (
    "vs auto, 1 thread, 60 s (research/fdsc-safety, notes/37 §6): 140 btad640 / SEA24 dev graphs with subpath "
    "constraints: HiGHS 105 -> 106 solved (+1 / -0), geo-mean 1.37x (1.47x where auto > 1 s), Gurobi 108 -> 108, 1.22x "
    "(1.53x); 1,125 provisional-benchmark graphs (bt_sub_*, sea_*): HiGHS 1062 -> 1064 (+3 / -1), 1.10x (1.82x), Gurobi "
    "1064 -> 1063 (+0 / -1), 1.05x (1.22x); the heuristic is returned as the optimum on 31/140 and 294/1125 graphs "
    "(median 0.01 s, max 1.6 s); 0 objective mismatches; recheck of the 44 discordant / > 2x pairs (3 runs each): the "
    "losses are noise near 60 s (solved 1-2 of 3 times by either config), fh 2x faster on 31 pairs, 2x slower on 5 "
    "(bimodal solver times seen in both configs)")
SPLIT_WEIGHTS_EVIDENCE = (
    "vs auto, 1 thread, 60 s (research/split-weights, notes/28): 370 hard MFD DAGs (as rule 16): HiGHS 164 -> 172 solved "
    "(+9 / -1), geo-mean 1.22x (1.48x where auto > 1 s); Gurobi 169 -> 181 (+12 / -0), 1.40x (1.94x); catfish-LP "
    "Salmon time-outs Gurobi 43 -> 50, 1.92x. The lower bound alone: 1.17x / 1.11x, +2 / +4 solved; it raised L on 211 "
    "of 370 graphs. With subpath constraints (140 btad640 / SEA24 graphs) the lower bound was 0.96x / 0.90x: not enabled")
ANCHORED_SPLIT_EVIDENCE = (
    "vs auto c531347, 1 thread, from scratch (review/astra-hard, notes/58), chosen on md5 half A, held-out half B: 73 "
    "hard MFD DAGs (catfish-LP graphs open before notes/46): 60 s HiGHS 3 -> 8 solved (+5 / -0), Gurobi 1 -> 10 "
    "(+9 / -0); 300 s HiGHS 5 -> 9 (+4 / -0), Gurobi 3 -> 11 (+8 / -0). 919 standard MFD instances (notes/24), 60 s: "
    "HiGHS 882 -> 882 (+1 / -1, both near 60 s), Gurobi 882 -> 883 (+1 / -0), geo-mean 0.99x / 1.00x (1.11x / 1.13x "
    "where auto > 1 s). With the loop fix of cda797c (no split decision once the greedy meets k), all 1,831 standard "
    "instances: HiGHS 1756 -> 1756, Gurobi 1758 -> 1759 (+2 / -1, the loss at 59 s), 1.05x / 1.01x (1.31x / 1.29x), none "
    "slower by > 1.5x + 0.5 s. Bound scan <= 0.08 s; the anchored stage fired on 2 of 73 hard graphs, on no standard one")
HEURISTIC_MIP_START_EVIDENCE = (
    "vs auto, 1 thread, 60 s (research/cover-weights, notes/29), kLAE (k = width, int), two independent runs (3e753ac, "
    "134d0f3): 140 btad640 / SEA24 graphs with their subpath constraints: HiGHS 31 -> 33 / 31 -> 33 solved (+2 / -0 "
    "both), geo-mean 1.38x / 1.42x (1.71x / 1.70x where auto > 1 s), Gurobi 47 -> 53 (+8 / -2) / 47 -> 52 (+7 / -2), "
    "1.11x / 1.04x; 146 TCBB24 noisy + IsoQuant raw graphs with simulated subpath constraints: HiGHS +3 / -1 and +4 / -1, "
    "1.06x / 1.10x, Gurobi +1 / -0 and +1 / -2, 1.00x / 1.02x. Without subpath constraints (146 graphs): HiGHS 76 -> 74 "
    "(1.09x), Gurobi 94 -> 99: not enabled there. kLeastSquares: 0.97-1.09x, -1 to -3 solved: not enabled. The minimum "
    "path cover of T(U) with fitted weights (optimize_with_cover_weights) never improved U for kLAE: not enabled")
MIN_FLOW_COVER_EVIDENCE = (
    "vs auto, 1 thread, 60 s (research/mfd-loop, notes/25): MinPathCover on the 400 btad640 / SEA24 dev graphs with "
    "subpath constraints: HiGHS 400 -> 400, Gurobi 400 -> 400 solved, geo-mean 4.8x / 6.7x (times clamped at 1 ms; "
    "9.9x / 10.5x where auto > 1 s), total time 94 -> 11 s / 83 -> 11 s; min flow median 1 ms, max 0.16 s")
# kLeastAbsErrors on deep DAGs: the objective-bound trusted edges are skipped when the greedy U trusts no edge and the
# longest path has at least this many edges (research/auto-depth, notes/33; the klae2 dev graphs have <= 188)
OBJECTIVE_BOUND_TRUST_MAX_DEPTH = 500
# The models on DAGs with subpath constraints (research/auto-depth, notes/33): the gap filling of the constraints
CONSTRAINT_GAP_FILLING_MODELS = frozenset({"mfd", "kfd", "klae", "kmpe", "kls", "mpc"})
CONSTRAINT_GAP_FILLING_EVIDENCE = (
    "Huizenga-thesis contig variation graphs (notes/33; 86 DAGs, 60 s, vs auto): kLAE 35 -> 37 / 34 -> 36 solved "
    "(Gurobi / HiGHS), 1.82x / 1.71x; MinPathCover 86 / 85 -> 86 solved, 3.6x / 3.8x; kMPE 0.95-1.01x; no change on "
    "klae2, SIRV kLAE 1.03x / 1.10x, kMPE 0.95x / 0.94x (ms instances), same solved")
# The least-squares models do not read optimize_with_tight_weight_bounds: kLeastSquares always bounds the path weights
# by F (see its constructor), kLeastSquaresCycles by k*F
WEIGHTED_MODELS = ALL_MODELS - LS_MODELS  # all models of MODEL_KINDS_BY_CLASS have path (walk) weights
# The least-squares models of the rules (results/feeling/auto_kls/tables.md). kLeastSquares supports the unitig
# contraction (kLeastSquaresCycles does not), but it gains only on contractible graphs: its own threshold. It supports
# the component split and DP too, but with the DP it lost graphs (it solves every component for every j <= k), so the
# component rules do not apply to it (its static defaults: split only when the allocation is forced). The given-weights
# safety R_agg applies to kLeastSquares on DAGs (see the evidence of the rule).
LS_CONTRACTION_MODELS = frozenset({"kls"})
LS_UNITIG_KEPT_FRACTION_MAX = 0.6
LS_OBJECTIVE_BOUND_TRUST_MODELS = frozenset({"kls", "kls_cycles"})
LS_GIVEN_WEIGHTS_SAFETY_MODELS = frozenset({"kls"})


def _fmt(value):
    return f"{value:.3g}" if isinstance(value, float) else str(value)


def _decide_component_split(f):
    c = f["components"]
    if f.get("constraints_relaxed"):
        return ({"optimize_with_component_split": False},
                "partially used subpath constraints: the requirement couples the components", False)
    if c >= 2:
        return {"optimize_with_component_split": True}, f"components = {c} >= 2: every component is solved separately", True
    return {"optimize_with_component_split": True}, f"components = {c}: nothing to split (no-op)", False


def _decide_component_dp(f):
    c, k, w = f["components"], f["k"], f["width"]
    if f.get("constraints_relaxed"):
        return ({"optimize_with_component_dp": False},
                "partially used subpath constraints: the requirement couples the components", False)
    # kMinPathError must cover every edge, so a component c needs at least width(c) paths: with k = width the
    # allocation is forced, and the DP has nothing to choose. kLeastAbsErrors components can get 0 paths.
    free = f["model"] in ("klae", "klae_cycles") or (k is not None and w is not None and k > w)
    if c >= COMPONENT_DP_MIN_COMPONENTS and free and not f["given_weights"]:
        return ({"optimize_with_component_dp": True},
                f"components = {c} >= {COMPONENT_DP_MIN_COMPONENTS} and the allocation of k = {k} paths is not forced", True)
    why = (f"components = {c} < {COMPONENT_DP_MIN_COMPONENTS}" if c < COMPONENT_DP_MIN_COMPONENTS else
           "given weights" if f["given_weights"] else f"the allocation of k = {k} = width paths is forced")
    return {"optimize_with_component_dp": False}, why, False


def _decide_unitig_contraction(f):
    kept = f["unitig_kept_fraction"]
    threshold = LS_UNITIG_KEPT_FRACTION_MAX if f["model"] in LS_MODELS else UNITIG_KEPT_FRACTION_MAX
    if kept is not None and kept <= threshold:
        return ({"optimize_with_unitig_contraction": True},
                f"unitig kept-edge fraction = {_fmt(kept)} <= {threshold}: fewer variables and rows", True)
    return ({"optimize_with_unitig_contraction": False},
            f"unitig kept-edge fraction = {_fmt(kept)} > {threshold}: "
            + ("too little to contract" if threshold < UNITIG_KEPT_FRACTION_MAX else "nothing to contract"), False)


def _decide_mfdw(f):
    gap = f["gap"]
    if f["has_constraints"]:
        return {"optimize_with_mfdw": False}, "subpath constraints (MFDW does not support them)", False
    if f["weight_type"] != "int":
        return {"optimize_with_mfdw": False}, f"weight_type = {f['weight_type']} (MFDW needs integer weights)", False
    if gap is not None and gap < MFDW_MIN_GAP:
        return {"optimize_with_mfdw": False}, f"greedy = {f['ub']} = lower bound {f['lb']}: already certified optimal", False
    return ({"optimize_with_mfdw": True},
            (f"gap greedy - LB = {f['ub']} - {f['lb']} = {gap} >= {MFDW_MIN_GAP}" if gap is not None
             else "no greedy certificate (ignored edges or flow not conserved)")
            + ": MFDW gives an upper bound that stops the search over k earlier", True)


def _decide_affine_mfd(f):
    dim = f.get("small_route_dimension")
    eligible = dim is not None and (not f["has_constraints"] or f.get("contiguous_full_constraints"))
    return ({"optimize_with_affine_decomposition": eligible}, f"small-route dimension = {dim}", eligible)


def _hard_integer_mfd(f):
    return (f["weight_type"] == "int" and not f["has_constraints"] and not f["has_ignored_edges"]
            and (f.get("width") or 0) >= 10 and (f.get("gap") or 0) >= 2 and f["m"] <= 1200)


def _decide_junction_mfd(f):
    eligible = _hard_integer_mfd(f)
    return ({"optimize_with_junction_refinement": eligible},
            "unconstrained integer flow, width >= 10 and greedy gap >= 2" if eligible else "outside refinement gate",
            eligible)


def _decide_junction_rescue(f):
    eligible = _hard_integer_mfd(f)
    return ({"optimize_with_junction_mfdw_rescue": eligible},
            "hard integer MFD; runtime requires improved gap-one witness and a new MFDW weight" if eligible
            else "outside refinement gate", eligible)


def _decide_split_cut_scan(f):
    eligible = _hard_integer_mfd(f)
    return ({"use_split_cut_scan_lowerbound": eligible}, "hard integer MFD cut search" if eligible else
            "outside cut search gate", eligible)


def _decide_split_classes(f):
    eligible = _hard_integer_mfd(f)
    return ({"optimize_with_split_weight_classes": eligible}, "hard integer MFD weight classes" if eligible else
            "outside weight-class gate", eligible)


def _decide_catfish(f):
    # The catfish heuristic (flowpaths/utils/catfishheuristic.py): gated like MFDW, whose weights it extends
    key = "optimize_with_catfish"
    gap = f["gap"]
    if f["has_constraints"]:
        return {key: False}, "subpath constraints (catfish's paths need not satisfy them)", False
    if f["weight_type"] != "int":
        return {key: False}, f"weight_type = {f['weight_type']} (as MFDW, integer weights)", False
    if gap is not None and gap < MFDW_MIN_GAP:
        return {key: False}, f"greedy = {f['ub']} = lower bound {f['lb']}: already certified optimal", False
    return ({key: True},
            (f"gap greedy - LB = {f['ub']} - {f['lb']} = {gap} >= {MFDW_MIN_GAP}" if gap is not None
             else "no greedy certificate (ignored edges or flow not conserved)")
            + ": catfish's decomposition is an upper bound, and its path weights are added to MFDW's", True)


# The restricted-weight probe also with subpath constraints on long, narrow DAGs (research/long-narrow, notes/36): the
# longest path has at least this many times the width (positive, non-ignored edges) edges. Huizenga-thesis perfect graphs
# 60-157; provisional-benchmark graphs with subpath constraints 1-11 (one at 79)
RESTRICTED_WEIGHTS_MIN_DEPTH_OVER_WIDTH = 50


def _decide_fdsc_heuristic(f):
    # The bridge reduction of Williams et al. (flowpaths/utils/fdscsafety.py): with contiguous subpath constraints, a
    # decomposition satisfying them is an upper bound of the search over k (catfish and MFDW do not apply there)
    key = "optimize_with_fdsc_heuristic"
    if not f["has_constraints"]:
        return {key: False}, "no subpath constraints (the catfish heuristic and MFDW give the upper bound)", False
    if f["weight_type"] != "int":
        return {key: False}, f"weight_type = {f['weight_type']} (the bridge reduction needs integer weights)", False
    if not f.get("contiguous_full_constraints"):
        return {key: False}, "gapped subpath constraints or partial coverage (the bridge reduction needs contiguous ones)", False
    if f.get("has_ignored_edges"):
        return {key: False}, "ignored edges (the flow values must be known)", False
    return ({key: True}, "contiguous subpath constraints with full coverage: the bridge reduction (constraints merged, "
                         "bridges, reweighting, greedy and catfish) gives a decomposition satisfying them, an upper "
                         "bound returned by the search over k when k reaches it (skipped if the greedy meets the lower "
                         "bound)", True)


def _decide_restricted_weights_probe(f):
    # The probe of flowpaths/utils/restrictedweights.py fires when its compact MFDW engine applies (no subpath
    # constraints, integer weights); the layered engine (with subpath constraints) lost time in the feeling run
    key = "optimize_with_restricted_weights_probe"
    gap = f["gap"]
    depth, width = f.get("longest_path_edges"), f.get("width")
    narrow = depth is not None and width is not None and depth >= RESTRICTED_WEIGHTS_MIN_DEPTH_OVER_WIDTH * max(1, width)
    if f["has_constraints"] and narrow:
        # Long, narrow graphs (notes/36): every path has edges of its own, so its weight is an edge flow value, and the
        # layered probe (subpath constraints, any weight type) decides k quickly
        return ({key: True}, f"subpath constraints on a long, narrow graph (longest path {depth} >= "
                             f"{RESTRICTED_WEIGHTS_MIN_DEPTH_OVER_WIDTH} x width {width}): the layered probe at every k", True)
    if f["has_constraints"]:
        return {key: False}, "subpath constraints (the layered probe was 0.86-0.97x there, notes/17)", False
    if f["weight_type"] != "int":
        return {key: False}, f"weight_type = {f['weight_type']} (the compact MFDW probe needs integer weights)", False
    if gap is not None and gap < MFDW_MIN_GAP:
        return {key: False}, f"greedy = {f['ub']} = lower bound {f['lb']}: already certified optimal", False
    return ({key: True},
            (f"gap greedy - LB = {f['ub']} - {f['lb']} = {gap} >= {MFDW_MIN_GAP}" if gap is not None
             else "no greedy certificate (ignored edges or flow not conserved)")
            + ": at every k, MFDW with exactly k paths and weights in the edge flows (then also their node "
              "differences) may find a decomposition, optimal since k - 1 is infeasible", True)


def _decide_split_weights(f):
    # The split weights of flowpaths/utils/splitweights.py: the lower-bound certificate and the exact decisions at
    # k = w .. w + 2 (MFDW over complete candidates, or the split model), gated like MFDW
    keys = ("use_split_weights_lowerbound", "optimize_with_split_weights")
    gap = f["gap"]
    if f["has_constraints"]:
        return ({k: False for k in keys}, "subpath constraints (the split lower bound was 0.90-0.96x there; the exact "
                                          "models need MFDW, which does not support them)", False)
    if f["weight_type"] != "int":
        return {k: False for k in keys}, f"weight_type = {f['weight_type']} (the candidates are integer multisets)", False
    if gap is not None and gap < MFDW_MIN_GAP:
        return {k: False for k in keys}, f"greedy = {f['ub']} = lower bound {f['lb']}: already certified optimal", False
    return ({k: True for k in keys},
            (f"gap greedy - LB = {f['ub']} - {f['lb']} = {gap} >= {MFDW_MIN_GAP}" if gap is not None
             else "no greedy certificate (ignored edges or flow not conserved)")
            + ": every one-crossing cut is partitioned by the weights with k - t extra parts, so k = w .. w + 2 is "
              "excluded combinatorially or decided by a compact exact model", True)


def _decide_anchored_split(f):
    # The mandatory-free antichain bound and the cut-anchored exact decision of flowpaths/utils/splitfreecover.py,
    # gated like the split weights (their mechanism needs integer weights, no subpath constraints and a gap)
    keys = ("use_mandatory_free_lowerbound", "optimize_with_anchored_split")
    gap = f["gap"]
    if f["has_constraints"]:
        return {k: False for k in keys}, "subpath constraints (the canonical cut grouping assumes unconstrained paths)", False
    if f["weight_type"] != "int":
        return {k: False for k in keys}, f"weight_type = {f['weight_type']} (subset sums of integer cut values)", False
    if gap is not None and gap < MFDW_MIN_GAP:
        return {k: False for k in keys}, f"greedy = {f['ub']} = lower bound {f['lb']}: already certified optimal", False
    return ({k: True for k in keys},
            (f"gap greedy - LB = {f['ub']} - {f['lb']} = {gap} >= {MFDW_MIN_GAP}" if gap is not None
             else "no greedy certificate (ignored edges or flow not conserved: skipped inside)")
            + ": with k = t + j paths at most 2j lie in the non-singleton groups of a one-crossing cut of t edges, so "
              "W pairwise incomparable edges whose flow is no subset sum of the comparable cut values give "
              "k >= t + ceil(W/2); when W = 2j (3 <= j <= 5) and a decomposition with k + 1 paths is known, k is "
              "decided by the cut-anchored model", True)


def _always(key, reason):
    return lambda f: ({key: True}, reason, True)


CONSTRAINT_CLOSURE_EVIDENCE = (
    "MultiTrans splicing graphs (TransLiG, SRR5133163 10%), MinPathsMinDiscordantNodes, 104 dev instances (91 small "
    "graphs, 13 components with > 500 paths), HiGHS, 2 threads, 300 s: 95 -> 98 solved, 1.26x geo-mean (33 faster, 4 "
    "slower); 6,081 pair constraints -> 1,077 (82% implied), at most 0.11 s; 0 objective differences (notes/43 §4)")


def _decide_constraint_closure(f):
    if f.get("additional_terminals"):
        return {"optimize_with_constraint_closure": False}, "additional starts or ends: the closure assumes sources "             "and sinks as terminals", False
    if not f.get("constraints"):
        return {"optimize_with_constraint_closure": False}, "no subsequence constraints", False
    return ({"optimize_with_constraint_closure": "close"},
            f"{f['constraints']} constraints, {f.get('constraints_after_reduction')} after removing the implied ones "
            "(their closures: dominators, nodes between, post-dominators)", True)


def _decide_safe_lists_selection(f):
    method = SAFE_LISTS_SELECTION_BY_MODEL[f["model"]]
    where = "with cycles (compatibility on the condensation)" if f["model"].endswith("_cycles") else "on a DAG"
    return ({"safe_lists_selection": method},
            f"{f['model']} {where}: {method} (exact search started from the antichain selection, so never fewer "
            "lists; milliseconds)", True)


def _decide_product_flow_conservation(f):
    if f["model"] in PRODUCT_FLOW_CONSERVATION_KPLUS_MODELS:
        k, w = f.get("k"), f.get("width")
        on = k is not None and w is not None and k > w
        return ({"optimize_with_product_flow_conservation": on},
                f"k = {k} > width = {w}: the paths are not all forced, the pfc rows (weights and slacks) tighten the LP"
                if on else f"k = {k} = width: off (no gain measured at k = width)", on)
    return {"optimize_with_product_flow_conservation": True}, "always (exact; k*|V| rows)", True


def _decide_safe_lists_lowerbound(f):
    if f["model"] == "mpc":
        # MinPathCover: the cover-safe lists alone give at most the width (its lower bound), only the subpath
        # constraints (with full coverage) can raise it
        on = bool(f.get("has_constraints")) and bool(f.get("full_coverage", True)) and not f.get("constraints_relaxed")
        return ({"use_safe_lists_lowerbound": on},
                "subpath constraints with full coverage: they can be pairwise incompatible beyond the width" if on else
                "no subpath constraints with full coverage: the cover-safe lists give at most the width", on)
    return {"use_safe_lists_lowerbound": True}, "always (MFD; free with safe_lists_selection = incompatible_lex)", True


def _decide_objective_bound_trust(f):
    # On deep graphs the objective upper bound U, a sum of errors along long paths, exceeds every single-edge cost, so
    # T(U) is empty and the heuristics for U only cost time (research/auto-depth, notes/33): kLeastAbsErrors on DAGs is
    # skipped when the longest path has >= OBJECTIVE_BOUND_TRUST_MAX_DEPTH edges and the greedy U of the features
    # trusts no edge
    key = "optimize_with_objective_bound_trusted_edges"
    depth, t = f.get("longest_path_edges"), f.get("trusted_by_u_fraction")
    if f["model"] == "klae" and depth is not None and depth >= OBJECTIVE_BOUND_TRUST_MAX_DEPTH and t is not None and t == 0:
        return ({key: False}, f"longest path = {depth} >= {OBJECTIVE_BOUND_TRUST_MAX_DEPTH} edges and |T(U)|/m = 0 for "
                              f"the greedy U: U exceeds every single-edge error, the heuristics would only cost time", False)
    return ({key: True}, "always (the heuristics for U are cheap)" if f["model"] != "klae" or depth is None else
            f"longest path = {depth} edges, |T(U)|/m = {_fmt(t)}", True)


NPO_DELTA_BOUNDS_EVIDENCE = (
    "NumPathsOptimization(kLeastAbsErrors, stop_on_delta_rel = 0.1), Huizenga-thesis contig graphs (notes/36; 46 DAGs, "
    "60 s, vs 744bd18 auto): Gurobi 4 -> 11 solved (22.8x on the 4 both solve), HiGHS 0 -> 10; the lower bound decides "
    "6-7 graphs and the cutoff 4; the same chosen k and objective as the exact rule (350 random cases, both solvers); "
    "SIRV intron graphs (16): same solved, 2.09x / 1.71x (HiGHS / Gurobi); TCBB24 (105): HiGHS 68 -> 71, Gurobi 84 -> 84 "
    "solved, 1.28x / 1.26x; 0 objective or chosen-k mismatches")
INTEGER_WEIGHTS_EVIDENCE = (
    "Huizenga-thesis perfect graphs (notes/33, 279 MFD instances with subpath constraints, 60 s): auto with weight_type "
    "= int vs float: HiGHS 265 -> 272 solved, Gurobi 265 -> 265 (+1 / -1), the same k on all 529 runs solved by both; "
    "not on by default: the integer minimum can in principle exceed the real one (no example known), notes/36")


def _decide_integer_weights(f):
    if f.get("weight_type_converted"):
        return ({INTEGER_WEIGHTS_KEY: True}, "float weights requested and every flow value integral: integer weights "
                                             "(the integer-only optimizations apply)", True)
    if f.get("weight_type") == "int":
        return {INTEGER_WEIGHTS_KEY: False}, "integer weights already", False
    return ({INTEGER_WEIGHTS_KEY: False}, "off in the auto mode (not exact: integer weights can need more paths, Vatinlen et al. 2008)"
            if not INTEGER_WEIGHTS_IN_AUTO_MODE else "some flow value is not integral", False)


def _decide_constraint_gap_filling(f):
    key = "optimize_with_constraint_gap_filling"
    gaps = f.get("constraint_gaps") or 0
    if gaps > 0 and f.get("full_coverage", True):
        return ({key: True}, f"{gaps} gaps in the subpath constraints: those with a unique bridge are filled (exact; "
                             "contiguous constraints avoid the per-gap scans of the safety fixings and of the walk "
                             "completions, and allow the minimum flow cover)", True)
    why = "no gaps in the subpath constraints" if gaps == 0 else "partial coverage of the constraints"
    return {key: False}, why, False


def _decide_min_flow_cover(f):
    # MinPathCover: one minimum flow (flowpaths/utils/constrainedcovers.py) instead of the kPathCover ILPs, when the
    # subpath constraints are contiguous with full coverage (or there are none: the minimum flow is then the width)
    key = "optimize_with_min_flow_cover"
    if not f.get("has_constraints"):
        return {key: True}, "no subpath constraints: a minimum path cover is one minimum flow", True
    if f.get("contiguous_full_constraints"):
        return ({key: True}, "contiguous subpath constraints with full coverage: one minimum flow without merging the "
                             "constraints (the minimum is the largest set of pairwise-incompatible items)", True)
    if f.get("contiguous_after_gap_filling") and not f.get("constraints_relaxed"):
        return ({key: True}, "subpath constraints contiguous after filling their gaps with unique bridges (rule "
                             "constraint_gap_filling): one minimum flow", True)
    return {key: False}, "gapped subpath constraints or partial coverage (NP-hard in general): the ILPs", False


def _decide_heuristic_mip_start(f):
    # The MIP start of the best objective-bound heuristic solution (flowpaths/utils/coverweights.py): with subpath
    # constraints the solvers find a first incumbent late, and the greedy solution, repaired to cover the constraints,
    # is one from the start
    key = "optimize_with_heuristic_mip_start"
    if f.get("has_constraints"):
        return {key: True}, "subpath constraints: the greedy solution covering them is a MIP start", True
    return {key: False}, "no subpath constraints (the start was neutral to negative there)", False


def _define_rules():
    AUTO_RULES[:] = []
    register_auto_rule(AutoRule(
        name="component_split", keys=("optimize_with_component_split",),
        models=frozenset({"mfd", "mfd_cycles", "klae", "kmpe", "klae_cycles", "kmpe_cycles"}),
        mechanism="Every path lies in one weakly connected component, so several small models replace one large one.",
        decide=_decide_component_split,
        evidence="components >= 2: MFD 1.32x (30 graphs), kMPE 1.26x (28); kLAE 1.00x (its allocation is never forced, see component_dp); "
                 "not for kLeastSquares (see component_dp; without the DP its split is forced only by constraints or "
                 "cover_every_edge, and then the static default splits)"))
    register_auto_rule(AutoRule(
        name="component_dp", keys=("optimize_with_component_dp",),
        models=frozenset({"klae", "kmpe", "klae_cycles", "kmpe_cycles"}),
        mechanism="When the allocation of the k paths to the components is not forced, a min-sum DP over small "
                  "per-component models replaces the model of the whole graph.",
        decide=_decide_component_dp,
        evidence="kLAE, components >= 2: 1.13x, 3 -> 4 solved of 28; kMPE with k = width + 2: 1.45x, 8 -> 12 solved; "
                 "kMPE with k = width: forced, 1.00x. Not for kLeastSquares: on IsoQuant raw human/mouse (k = width, 60 s) "
                 "the DP lost graphs, HiGHS 88 -> 74, Gurobi 91 -> 76 solved of 128 (it solves every component for "
                 "every j <= k; results/feeling/auto_kls)"))
    register_auto_rule(AutoRule(
        name="unitig_contraction", keys=("optimize_with_unitig_contraction",),
        models=(ALL_MODELS - LS_MODELS) | LS_CONTRACTION_MODELS,
        mechanism="A path uses all edges of a unitig or none, so one variable per unitig replaces one per edge.",
        decide=_decide_unitig_contraction,
        evidence="speed-up grows as the kept fraction falls: <= 0.48: MFD 1.29x, kLAE 1.40x, kMPE 1.93x; "
                 "> 0.76: 1.00-1.11x; kept = 1 (most cyclic graphs): 0.93-1.02x. kLeastSquares (threshold 0.6; 348 "
                 "IsoQuant raw and TCBB24 noisy DAGs, 60 s): kept <= 0.6: HiGHS 161 -> 165 solved, 1.11-1.28x, Gurobi "
                 "166 -> 167, 1.05-1.27x; kept > 0.6: 0.92-1.09x; kLeastSquaresCycles has no contraction"))
    register_auto_rule(AutoRule(
        name="mfdw", keys=("optimize_with_mfdw",), models=frozenset({"mfd"}),
        mechanism="The linear MFDW model (weights from a fixed set) gives an upper bound U, so the search over k "
                  "stops at U; it is useless when the greedy decomposition already meets the lower bound.",
        decide=_decide_mfdw,
        evidence="MFD without constraints: gap >= 2: 1.53-1.77x; gap = 0: 0.77x (overhead only)"))
    register_auto_rule(AutoRule(
        name="catfish", keys=("optimize_with_catfish",), models=frozenset({"mfd"}),
        mechanism="The Catfish heuristic (Shao and Kingsford) resolves equations between edge weights before a greedy; "
                  "its decomposition is an upper bound of the search over k (returned when k reaches it), and its path "
                  "weights, added to the weights of MFDW, let MFDW find better upper bounds.",
        decide=_decide_catfish,
        evidence=CATFISH_EVIDENCE))
    register_auto_rule(AutoRule(
        name="affine_mfd", keys=("optimize_with_affine_decomposition",), models=frozenset({"mfd"}),
        mechanism="At most two independent route exchanges per block can be optimized using lattice endpoints.",
        decide=_decide_affine_mfd, evidence="Original-edge replay on 929 low-route benchmark graphs, including full contiguous subpaths."))
    register_auto_rule(AutoRule(
        name="junction_refinement", keys=("optimize_with_junction_refinement",), models=frozenset({"mfd"}),
        mechanism="Reassign complete path segments at one or two junctions of the Catfish witness.",
        decide=_decide_junction_mfd, evidence="Validated Catfish path replacements on the hard MFD panel; 0.4 s maximum."))
    register_auto_rule(AutoRule(
        name="junction_mfdw_rescue", keys=("optimize_with_junction_mfdw_rescue",), models=frozenset({"mfd"}),
        mechanism="One bounded primal MFDW retry after refinement adds a new weight at gap one.",
        decide=_decide_junction_rescue, evidence="Gap-one new-weight retry reproduced two additional Gurobi development certificates; at most 10 s / 20% remaining."))
    register_auto_rule(AutoRule(
        name="split_cut_scan", keys=("use_split_cut_scan_lowerbound",), models=frozenset({"mfd"}),
        mechanism="Check necessary pairings at additional one-crossing cuts.",
        decide=_decide_split_cut_scan, evidence="Independent original-graph rechecks of the recorded cut bounds and saturated pairing exclusions."))
    register_auto_rule(AutoRule(
        name="split_weight_classes", keys=("optimize_with_split_weight_classes",), models=frozenset({"mfd"}),
        mechanism="Route integral weight classes over a complete domain at a saturated cut.",
        decide=_decide_split_classes, evidence="All 39 distinct development native exclusions confirmed by the other solver."))
    register_auto_rule(AutoRule(
        name="fdsc_heuristic", keys=("optimize_with_fdsc_heuristic",), models=frozenset({"mfd"}),
        mechanism="With contiguous subpath constraints, merging the constraints (Williams et al., Algorithm 1), "
                  "replacing each merged run by a bridge edge, bridge reweighting, and a greedy / catfish decomposition "
                  "of the reduced graph give a decomposition satisfying the constraints: an upper bound returned by "
                  "the search over k when k reaches it, instead of solving that last kFlowDecomp model.",
        decide=_decide_fdsc_heuristic,
        evidence=FDSC_HEURISTIC_EVIDENCE))
    register_auto_rule(AutoRule(
        name="restricted_weights_probe", keys=("optimize_with_restricted_weights_probe",), models=frozenset({"mfd"}),
        mechanism="When the search over k reaches k, no decomposition into fewer paths exists, so a decomposition into k "
                  "paths whose weights are edge flows (or node differences of edge flows) is optimal; MFDW with exactly "
                  "k paths finds it or proves there is none in well under a second on most graphs, where the full ILP "
                  "can take minutes.",
        decide=_decide_restricted_weights_probe,
        evidence="vs auto, 1 thread (notes/17, results/feeling/restricted_weights): catfish-LP simulated time-outs, 300 s "
                 "(57): HiGHS 14 -> 17 solved (1.08x shifted geo-mean), Gurobi 4 -> 6 (1.19x); 60 s, 50 of them: "
                 "HiGHS 8 -> 8, Gurobi 0 -> 5 (1.07x, 1.13x); 40 catfish-LP Salmon time-outs: same solved, 0.98-0.99x; "
                 "59 dev MFD graphs: HiGHS 42 -> 43, Gurobi 48 -> 48 (1.00-1.03x); not with subpath constraints, except on "
                 "long, narrow DAGs (longest path >= 50 x width; research/long-narrow, notes/36): 279 Huizenga-thesis "
                 "perfect graphs (contigs as constraints, float weights) Gurobi 266 -> 277, HiGHS 267 -> 276 solved (1.37x / "
                 "1.14x; h = 7-9: 19 -> 30, 20 -> 29); provisional MFD sample with constraints (40): same solved, 0.97x / "
                 "1.03x (ungated 0.91x / 0.96x)"))
    register_auto_rule(AutoRule(
        name="split_weights", keys=("use_split_weights_lowerbound", "optimize_with_split_weights"),
        models=frozenset({"mfd"}),
        mechanism="At k = width + j, the weights of a decomposition into k paths refine the flow values of every "
                  "one-crossing cut (maximum antichains, level cuts) with exactly k - t extra parts: when no multiset "
                  "does, k is excluded without an ILP (a lower bound); otherwise MFDW over the complete candidate values, "
                  "or MFDW over the values of a maximum antichain with 2j free paths, decides k exactly.",
        decide=_decide_split_weights,
        evidence=SPLIT_WEIGHTS_EVIDENCE))
    register_auto_rule(AutoRule(
        name="anchored_split", keys=("use_mandatory_free_lowerbound", "optimize_with_anchored_split"),
        models=frozenset({"mfd"}),
        mechanism="Every path crosses a one-crossing cut of t edges once; with k = t + j paths, the singleton groups carry "
                  "the cut values and at most 2j paths lie in the other groups, so W pairwise incomparable edges whose "
                  "flow is not a subset sum of the comparable cut values prove k >= t + ceil(W/2) without an ILP; at "
                  "W = 2j the cut-anchored split model (covers, antichain labels, guarded pairs) decides k exactly.",
        decide=_decide_anchored_split,
        evidence=ANCHORED_SPLIT_EVIDENCE))
    register_auto_rule(AutoRule(
        name="antichain_weights", keys=("optimize_with_antichain_weights",), models=frozenset({"mfd", "kfd"}),
        mechanism="If k = the width of the positive edges, every path contains exactly one edge of a maximum antichain, "
                  "so the path weights are its flow values and the model becomes linear (given weights); for MFD, two "
                  "maximum antichains with different values raise the lower bound to width + 1.",
        decide=lambda f: (({"optimize_with_antichain_weights": bool(f.get("antichain_width_matches_k"))},
                           f"k = width ({f.get('antichain_width')}): {f.get('antichain_width_matches_k')}",
                           bool(f.get("antichain_width_matches_k")))),
        evidence="hard MFD DAGs: k = width at the first k on 37/52; 34 -> 36 solved, 1.41x (geo-mean) vs off; "
                 "vs the level cuts: same solved, 1.20x (sum), 1.07x (geo-mean)"))
    register_auto_rule(AutoRule(
        name="flow_safe_sequences", keys=("optimize_with_flow_safe_sequences",), models=frozenset({"mfd", "kfd"}),
        mechanism="A sequence of edges with positive sequence excess lies in a path of every decomposition of the flow; "
                  "extending every safe list to a maximal such sequence gives longer lists, more pairwise-incompatible "
                  "lists, thus more fixed layers and fixings (one local max flow per insertion).",
        decide=_always("optimize_with_flow_safe_sequences", "always on DAGs with exact flows (milliseconds; skipped "
                                                           "without known helper flows)"),
        evidence="MFD, 183 hard DAGs (notes/14 set, RefSim, catfish-LP Salmon k+ >= 21 and sim v30), 60 s, with all "
                 "seeds: HiGHS 87 -> 101 solved (geo-mean 0.98x, 1.06x on > 1 s), Gurobi 112 -> 117 (1.18x, 1.39x); "
                 "preprocessing median < 1 ms, max 0.8 s; e.g. Salmon k = 29: 21 -> 29 fixed layers, infeasibility "
                 "proved in presolve"))
    register_auto_rule(AutoRule(
        name="safe_lists_selection", keys=("safe_lists_selection", "optimize_with_safety_from_largest_antichain"),
        models=frozenset(SAFE_LISTS_SELECTION_BY_MODEL),
        mechanism="Pairwise-incompatible safe lists (no s-t path contains two of them) lie in different paths of every "
                  "solution, so each fixes one layer; choosing the largest such set (then the one fixing the most "
                  "variables) instead of the lists through a maximum-weight edge antichain fixes more layers.",
        decide=_decide_safe_lists_selection,
        evidence=SAFE_LISTS_SELECTION_EVIDENCE))
    register_auto_rule(AutoRule(
        name="constraint_closure", keys=("optimize_with_constraint_closure",), models=frozenset(DN_MODELS),
        mechanism="Every path containing a subsequence constraint contains its closure (the dominators of its first "
                  "node, the nodes on every path between consecutive nodes, the post-dominators of its last node); a "
                  "constraint whose closure lies in another's is implied and removed, the others are replaced by "
                  "their closures (longer safe sequences).",
        decide=_decide_constraint_closure, evidence=CONSTRAINT_CLOSURE_EVIDENCE))
    register_auto_rule(AutoRule(
        name="safe_lists_lowerbound", keys=("use_safe_lists_lowerbound",), models=SAFE_LISTS_LOWERBOUND_MODELS,
        mechanism="Every list of the pool of kFlowDecomp lies in a path of every feasible solution, so c pairwise-"
                  "incompatible safe lists prove k >= c (can exceed the width with flow-safe lists and subpath "
                  "constraints); the loop over k skips the values below c. With incompatible_lex, c is the number of "
                  "fixed lists (no extra computation).",
        decide=_decide_safe_lists_lowerbound,
        evidence=SAFE_LISTS_LOWERBOUND_EVIDENCE))
    register_auto_rule(AutoRule(
        name="min_flow_cover", keys=("optimize_with_min_flow_cover",), models=frozenset({"mpc"}),
        mechanism="After removing the constraints contained in others, 'lie on a common path and start earlier' is a "
                  "partial order on the contiguous subpath constraints and the edges to cover, so a minimum path cover "
                  "with subpath constraints is one minimum flow (no ILP, no merging of overlapping constraints).",
        decide=_decide_min_flow_cover,
        evidence=MIN_FLOW_COVER_EVIDENCE))
    register_auto_rule(AutoRule(
        name="npo_delta_bounds", keys=("optimize_with_delta_bounds",), models=frozenset({"klae", "klae_cycles"}),
        mechanism="NumPathsOptimization's delta rule at k + 1 only asks whether OPT(k + 1) >= tau = (1 - delta) OPT(k): a "
                  "lower bound valid for every k (the distance to the nearest flow) or the solver's bound under the "
                  "objective cutoff tau decides it without solving the model for k + 1 to optimality (read by "
                  "NumPathsOptimization from the options of its models).",
        decide=_always("optimize_with_delta_bounds", "always (exact; used only inside NumPathsOptimization with a delta rule)"),
        evidence=NPO_DELTA_BOUNDS_EVIDENCE))
    register_auto_rule(AutoRule(
        name="integer_weights_for_integral_flows", keys=(INTEGER_WEIGHTS_KEY,), models=INTEGER_WEIGHTS_MODELS,
        mechanism="With float weights but integral flow values, the integer-only optimizations (MFDW, catfish, the "
                  "restricted-weight probe, the split weights) can apply if the model uses integer weights.",
        decide=_decide_integer_weights,
        evidence=INTEGER_WEIGHTS_EVIDENCE))
    register_auto_rule(AutoRule(
        name="constraint_gap_filling", keys=("optimize_with_constraint_gap_filling",),
        models=CONSTRAINT_GAP_FILLING_MODELS,
        mechanism="If the DAG has exactly one path between two consecutive edges of a subpath constraint, every path "
                  "containing the constraint uses it, so its edges are added to the constraint (exact); node-path "
                  "constraints of node-expanded graphs (contigs) become contiguous, which avoids one scan of the graph "
                  "per gap in the safety fixings and in the objective-bound walk completions, and allows the minimum "
                  "flow cover.",
        decide=_decide_constraint_gap_filling,
        evidence=CONSTRAINT_GAP_FILLING_EVIDENCE))
    register_auto_rule(AutoRule(
        name="weighted_cut_lb", keys=("use_weighted_cut_lowerbound",), models=frozenset({"mfd", "mfd_cycles"}),
        mechanism="A higher lower bound on the number of paths skips values of k, and certifies the greedy "
                  "decomposition when it meets the bound (milliseconds, one min-flow).",
        decide=_always("use_weighted_cut_lowerbound", "always (one min-flow, milliseconds)"),
        evidence="MFD 1.04x overall, 1.54x on the graphs where it closes the gap to the greedy; cyclic 1.00x"))
    register_auto_rule(AutoRule(
        name="objective_bound_trust", keys=("optimize_with_objective_bound_trusted_edges",),
        models=frozenset({"klae", "klae_cycles"}) | LS_OBJECTIVE_BOUND_TRUST_MODELS,
        mechanism="An edge whose error alone exceeds an upper bound U is in every optimal solution, so it is trusted "
                  "for safety (|T(U)|/m of the edges).",
        decide=_decide_objective_bound_trust,
        evidence="kLAE 1.03x; 1.08-1.09x when |T(U)|/m > 0, 1.01x otherwise. kLeastSquares (T(U) = {e : c_e f_e^2 > U}, "
                 "348 DAGs, 60 s): HiGHS 216 -> 229, Gurobi 230 -> 238 solved, time sums -5% / -9%, geo-mean 0.97x / "
                 "0.73x (the heuristics cost ~0.05 s on graphs solved in milliseconds); kLeastSquaresCycles (180 "
                 "RECOMB26 imperfect graphs): HiGHS 19 -> 28, Gurobi 21 -> 32 solved (3.0x, 2.5x)"))
    register_auto_rule(AutoRule(
        name="heuristic_mip_start", keys=("optimize_with_heuristic_mip_start",), models=frozenset({"klae"}),
        mechanism="With subpath constraints the solver finds a first feasible solution late; the best objective-bound "
                  "heuristic solution (the greedy decomposition, repaired to cover the constraints, with re-fitted "
                  "weights) is passed to it as a MIP start.",
        decide=_decide_heuristic_mip_start,
        evidence=HEURISTIC_MIP_START_EVIDENCE))
    register_auto_rule(AutoRule(
        name="tight_weight_bounds", keys=("optimize_with_tight_weight_bounds",), models=WEIGHTED_MODELS,
        mechanism="Bounding the path weights by the largest flow value F instead of k*F tightens the big-M "
                  "constants of the products, and the LP relaxation.",
        decide=_always("optimize_with_tight_weight_bounds", "always (exact, no cost)"),
        evidence="MFD 1.08x, kLAE 1.01x, kMPE 1.03x, cyclic MFD 1.01x, cyclic kMPE 0.95x (not reproduced across the halves)"))
    register_auto_rule(AutoRule(
        name="product_flow_conservation", keys=("optimize_with_product_flow_conservation",),
        models=PRODUCT_FLOW_CONSERVATION_MODELS | PRODUCT_FLOW_CONSERVATION_KPLUS_MODELS,
        mechanism="In every integer solution the products w_i * x(e, i) of a path are a flow of value w_i; adding these "
                  "rows makes the explained flow of the LP relaxation a flow, so the LP bound of kLAE is at least the "
                  "distance from f to the nearest flow.",
        decide=_decide_product_flow_conservation,
        evidence="kLAE on DAGs (IsoQuant raw human/mouse, 60 s): HiGHS 22 -> 37 and 35 -> 50 solved (1.9-2.4x), "
                 "Gurobi 31 -> 43 and 55 -> 63 (1.6-1.9x); kLAE with cycles (RECOMB26 imperfect, 180 graphs): HiGHS "
                 "7 -> 33, Gurobi 23 -> 58 solved. Not enabled: kMPE (Gurobi loses solved graphs on 2 of 3 sets, "
                 "0.9-1.8x), kMPE with cycles (0.92-1.04x, HiGHS 127 -> 121 solved), MFD with cycles (0.90-0.95x); "
                 "kLeastSquares (348 IsoQuant raw and TCBB24 noisy DAGs, 60 s, on top of the other auto rules): HiGHS "
                 "200 -> 238, Gurobi 214 -> 244 solved (1.24x, 1.08x); kLeastSquaresCycles (RECOMB26 imperfect, 180 "
                 "graphs, k = width): HiGHS 10 -> 28, Gurobi 16 -> 32 solved (4.9x, 4.5x). kMinPathError with k > width "
                 "(research/integration2, 146 TCBB24 noisy + IsoQuant raw graphs, on top of the other auto rules): "
                 "k = width + 1: HiGHS 67 -> 86, Gurobi 113 -> 117 solved (1.73x, 1.37x); k = width + 2: HiGHS 55 -> 90, "
                 "Gurobi 100 -> 114 (2.07x, 1.68x); at k = width it stays off (the slack family then adds little)"))
    register_auto_rule(AutoRule(
        name="smallk_loss_dp", keys=("optimize_with_smallk_loss_dp",),
        models=frozenset({"klae", "kls"}),
        mechanism="Exact DAG loss dynamic programs replace a solver model for one or two unconstrained paths.",
        decide=_decide_smallk_loss_dp,
        evidence="Natural k=width, integer weights, integral observations and unit loss scaling; frozen source/width "
                 "panel in notes/nov22_loss_integration.md. Half A: all 204/334 eligible HiGHS/Gurobi cases solved, "
                 "3.01x/2.64x aggregate speedup. Untouched half B: eligible 165/263 solved in both arms, "
                 "5.35x/4.51x; all 381/400 and 388/400 solved unchanged. Controls passed the frozen gates."))
    register_auto_rule(AutoRule(
        name="onepath_mandatory_loss_dp", keys=("optimize_with_smallk_loss_dp",),
        models=frozenset({"klae", "kls"}),
        mechanism="A forced-edge DAG reduction and exact one-path loss DP handle mandatory contiguous constraints.",
        decide=_decide_onepath_mandatory_loss_dp,
        evidence="Actual AUTO on 100 prospectively selected original RNA records, default integer witness floor: "
                 "100/100 certified in each arm (48 positive optima, 52 infeasible), no disagreements; "
                 "feasible-only 10.36x HiGHS L1, 7.51x Gurobi L1, 26.50x Gurobi exact L2. "
                 "64 unconstrained and 60 unsupported/opt-out controls pass no-harm gates; "
                 "notes/nov22_constrained_loss_auto.md."))
    register_auto_rule(AutoRule(
        name="twopath_mandatory_loss_dp", keys=("optimize_with_smallk_loss_dp",),
        models=frozenset({"klae"}),
        mechanism="Bounded integer two-path L1 DP with full mandatory reads, when the input edge values rule out zero loss.",
        decide=_decide_twopath_mandatory_loss_dp,
        evidence="80 unused original native-read RNA records: 80/80 outcomes preserved on each backend, complete "
                 "pipeline 1.83x HiGHS/1.70x Gurobi; feasible fits 1.94x/1.66x. All10 zero fits retain native "
                 "handling. 24 richer read controls include resource fallbacks; 836 paired calls have identical "
                 "objectives/statuses. Existing k1/unconstrained rules and unsupported controls are unchanged; "
                 "notes/nov22_two_constrained_auto.md."))
    # Placeholder: the given-weights safety R_agg (flowpaths/research, notes/09 §1) is registered here once it is an
    # option of the models, e.g. register_auto_rule(rule_given_weights_safety(), before="tight_weight_bounds").


def _decide_smallk_loss_dp(features):
    k = features.get("k")
    eligible = (features.get("weight_type") == "int"
                and features.get("smallk_loss_integral_costs", False)
                and not features.get("has_constraints", False)
                and not features.get("given_weights", False)
                and ((features.get("model") == "klae" and k in (1, 2))
                     or (features.get("model") == "kls" and k == 1 and features.get("solver") == "gurobi")))
    return ({"optimize_with_smallk_loss_dp": bool(eligible)},
            "measured integer small-k loss regime; constructor checks remaining scope and budgets" if eligible
            else "outside the measured small-k loss regime")


def _decide_onepath_mandatory_loss_dp(features):
    eligible = (features.get("weight_type") == "int" and features.get("k") == 1
                and features.get("smallk_loss_integral_costs", False)
                and features.get("smallk_loss_counted_constraints", False)
                and features.get("contiguous_full_constraints", False)
                and not features.get("given_weights", False)
                and (features.get("model") == "klae"
                     or (features.get("model") == "kls" and features.get("solver") == "gurobi")))
    # Leave the preceding unconstrained C2 decision exactly as it was whenever
    # this disjoint constrained scope does not apply. Explicit user keys skip
    # both rules in resolve_options().
    return ({"optimize_with_smallk_loss_dp": True} if eligible else {},
            "one mandatory full-counted path with default integer witness floor" if eligible
            else "outside the constrained one-path regime")


def _decide_twopath_mandatory_loss_dp(features):
    eligible = (features.get("model") == "klae" and features.get("k") == 2
                and features.get("weight_type") == "int"
                and features.get("smallk_loss_counted_constraints", False)
                and features.get("contiguous_full_constraints", False)
                and not features.get("given_weights", False)
                and features.get("two_path_loss_bounded_domain", False)
                and features.get("two_path_loss_zero_possible") is False)
    return ({"optimize_with_smallk_loss_dp": True} if eligible else {},
            "bounded integer two-path full-read regime; input values exclude a zero-error fit" if eligible
            else "outside the bounded positive-error two-path regime; preserve preceding decisions")


def rule_given_weights_safety(key: str = "optimize_with_given_weights_safety",
                              max_trusted_fraction: float = 0.5) -> AutoRule:
    """
    Hook for the given-weights safety (R_agg) of notes/09 §1, to be registered with `register_auto_rule()` once it is
    an option of the models (the option key is a parameter, since it does not exist yet). Draft rule (to be
    confirmed by its own ablation): error models with UB > LB (`gap > 0`, else U = LB certifies the optimum), and
    only when the objective-bound safety T(U) leaves most edges untrusted (`trusted_by_u_fraction <=
    max_trusted_fraction`), without given weights.
    """
    def decide(f):
        t = f.get("trusted_by_u_fraction")
        on = (not f["given_weights"] and f.get("gap") is not None and f["gap"] > 0
              and (t is None or t <= max_trusted_fraction))
        return ({key: on}, f"gap = {_fmt(f.get('gap'))}, |T(U)|/m = {_fmt(t)} (on iff gap > 0 and |T(U)|/m <= "
                           f"{max_trusted_fraction})", on)
    # Evidence (results/feeling/rag_models, notes/09): R_agg helped only kLAE on DAGs (HiGHS 21 -> 29 solved, 1.20x);
    # on kMPE and discordant nodes it was 2.5-3.6x slower, and the cyclic version gave no gain. kLeastSquares
    # (results/feeling/auto_kls, 348 DAGs, 60 s, on top of the other auto rules): HiGHS 229 -> 238, Gurobi 238 -> 244
    # solved, more or equal on each of the 6 dev files with both solvers; geo-mean 0.78x / 0.77x (its budget, up to 25%
    # of the time limit, on graphs solved in < 1 s), time sums -4% / +1%: enabled (LS_GIVEN_WEIGHTS_SAFETY_MODELS).
    return AutoRule(name="given_weights_safety", keys=(key,), models=frozenset({"klae"}) | LS_GIVEN_WEIGHTS_SAFETY_MODELS,
                    mechanism="The class-flow relaxation R_agg of a solution of objective <= U fixes the paths that "
                              "every such solution contains.", decide=decide,
                    evidence="kLAE on DAGs (40 graphs, 60 s): HiGHS 21 -> 29 solved, 1.20x; Gurobi 32 -> 36 solved; "
                             "kMPE and discordant nodes 2.5-3.6x slower (not enabled there); kLeastSquares (348 DAGs): "
                             "HiGHS 229 -> 238, Gurobi 238 -> 244 solved (no loss on any dev file), geo-mean 0.78x / 0.77x")


# --------------------------------------------------------------------------------------------------------------------
# 3. Resolution
# --------------------------------------------------------------------------------------------------------------------

_define_rules()
register_auto_rule(rule_given_weights_safety())
# R_agg is skipped on small models (research/integration2, notes/16 §5.E)
GIVEN_WEIGHTS_SAFETY_MIN_SIZE = 100
GIVEN_WEIGHTS_SAFETY_MIN_SIZE_MODELS = frozenset({"klae"})
register_auto_rule(AutoRule(
    name="given_weights_safety_min_size", keys=("given_weights_safety_min_size",),
    models=GIVEN_WEIGHTS_SAFETY_MIN_SIZE_MODELS,
    mechanism="On a model with (model-graph edges) x k < 100 (a small graph, or a component model of the component DP) "
              "the plain ILP is solved in milliseconds, so the R_agg relaxation is skipped there.",
    decide=lambda f: ({"given_weights_safety_min_size": GIVEN_WEIGHTS_SAFETY_MIN_SIZE},
                      f"always (R_agg skipped on the models with edges x k < {GIVEN_WEIGHTS_SAFETY_MIN_SIZE})", True),
    evidence="kLAE (research/integration2): on 146 TCBB24 noisy + IsoQuant raw graphs (k = width, 60 s) HiGHS 73 -> 75, "
             "Gurobi 93 -> 94 solved (1.34x, 1.17x geo-mean, no graph lost); on the graphs the defaults solve in < 1 s "
             "auto / defaults goes 0.81x -> 1.22x (HiGHS), 0.74x -> 0.94x (Gurobi). kLeastSquares: 1.09x / 1.03x, "
             "+1 / +1 solved: below the bar, not enabled"), before="tight_weight_bounds")
# R_agg deferred to after a short solve without it (research/viral-theses, notes/38)
GIVEN_WEIGHTS_SAFETY_DEFERRAL_TIME = 2.0
GIVEN_WEIGHTS_SAFETY_DEFERRAL_MODELS = frozenset({"klae"})


GIVEN_WEIGHTS_SAFETY_DEFERRAL_SOLVERS = frozenset({"gurobi"})


def _decide_given_weights_safety_deferral(f):
    t = f.get("trusted_by_u_fraction")
    rag = (not f["given_weights"] and f.get("gap") is not None and f["gap"] > 0 and (t is None or t <= 0.5))
    solver = f.get("solver") or "highs"
    on = rag and solver in GIVEN_WEIGHTS_SAFETY_DEFERRAL_SOLVERS
    if not on:
        reason = ("R_agg off" if not rag else
                  f"solver {solver}: off (with HiGHS the deferral lost a graph on TCBB24, notes/38 §C.3)")
        return {"given_weights_safety_deferral_time": 0}, reason, False
    return ({"given_weights_safety_deferral_time": GIVEN_WEIGHTS_SAFETY_DEFERRAL_TIME},
            f"R_agg on, solver {solver}: the model is first solved without R_agg for "
            f"min({GIVEN_WEIGHTS_SAFETY_DEFERRAL_TIME:g} s, 10% of the time limit)", True)


register_auto_rule(AutoRule(
    name="given_weights_safety_deferral", keys=("given_weights_safety_deferral_time",),
    models=GIVEN_WEIGHTS_SAFETY_DEFERRAL_MODELS,
    mechanism="R_agg runs many small ILPs (up to a quarter of the time limit), which pay off only on models the plain "
              "ILP does not solve quickly: the model is first solved without R_agg for a short time, and rebuilt with "
              "it (the incumbent as U and as a MIP start) only if that does not solve it.",
    decide=_decide_given_weights_safety_deferral,
    evidence="research/viral-theses (notes/38 §C.3), vs auto without it, Gurobi 13.0.3, 1 thread, 60 s: Bedaux's 120 "
             "artificial CVGs (kLAE, k = MPC): without constraints 8.5x (R_agg took 1.8-10.7 s where the ILP takes 0.1 s), "
             "with the contigs 1.00x, same solved; HIV CVGs (36) 1.05x, same solved; klae2 (30) 1.18x, 23 = 23 solved; SIRV "
             "(16) 1.10x; TCBB24 (105) NumPathsOptimization(kLAE, delta 0.3) 2.08x, 101 = 101; 0 objective mismatches. With "
             "HiGHS: 1.01-1.34x but TCBB24 89 -> 88 solved (one graph 41.5 s -> time-out, reproducible), so off for HiGHS"),
    before="tight_weight_bounds")


def get_mode(optimization_options: dict) -> str:
    mode = (optimization_options or {}).get(MODE_KEY, DEFAULT_MODE)
    if mode not in MODES:
        logger.error(f"{__name__}: optimization_options['{MODE_KEY}'] must be one of {MODES}, not {mode!r}")
        raise ValueError(f"optimization_options['{MODE_KEY}'] must be one of {MODES}, not {mode!r}")
    return mode


def resolve_options(model: str, features: dict, optimization_options: dict) -> tuple:
    """
    Applies the rules to `optimization_options` (without changing it) and returns `(options, report)`: the options
    with the values chosen by the rules for the keys that the user did not set, and without the `"mode"` key; and the
    report `{"mode": "auto", "features": ..., "rules": [...]}`, where every rule entry has its name, whether it fired,
    the values it set, and why (or `"overridden by the user"`).
    """
    user_keys = set(optimization_options) - {MODE_KEY}
    options = {key: value for key, value in optimization_options.items() if key != MODE_KEY}
    rules_report = []
    for rule in AUTO_RULES:
        if model not in rule.models:
            continue
        if user_keys & set(rule.keys):
            rules_report.append({"rule": rule.name, "fired": False, "values": {},
                                 "reason": f"overridden by the user ({', '.join(sorted(user_keys & set(rule.keys)))})"})
            continue
        try:
            decision = rule.decide(features)
            values, reason = decision[0], decision[1]
            fired = decision[2] if len(decision) > 2 else any(bool(v) for v in values.values())
        except Exception as e:  # pragma: no cover - defensive: a failing rule leaves the static defaults
            logger.warning(f"{__name__}: auto rule {rule.name} failed ({e}); using the default values")
            rules_report.append({"rule": rule.name, "fired": False, "values": {}, "reason": f"error: {e}"})
            continue
        options.update(values)
        rules_report.append({"rule": rule.name, "fired": bool(fired), "values": dict(values), "reason": reason})
    report = {"mode": "auto", "model": model, "features": features, "rules": rules_report}
    return options, report


def apply_auto_mode(model_object, G, optimization_options: dict, **feature_kwargs) -> dict:
    """
    Called by the model constructors. If `optimization_options["mode"]` is `"auto"`, computes the features of `G`,
    applies the rules, stores the report in `model_object._auto_mode_report`, and returns the resolved options;
    otherwise returns `optimization_options` without the `"mode"` key. `feature_kwargs` are passed to
    `compute_features()` (without `model`, which is taken from the class of `model_object`).
    """
    warn_if_integral_float_weights(model_object, G, feature_kwargs.get("flow_attr"), feature_kwargs.get("weight_type"),
                                   feature_kwargs.get("edges_to_ignore"))
    optimization_options = dict(optimization_options or {})
    mode = get_mode(optimization_options)
    optimization_options.pop(MODE_KEY, None)
    model_object._auto_mode_report = None
    if mode != "auto":
        return optimization_options
    model = MODEL_KINDS_BY_CLASS.get(type(model_object).__name__)
    if model is None:
        model = next((kind for cls, kind in MODEL_KINDS_BY_CLASS.items()
                      if any(base.__name__ == cls for base in type(model_object).__mro__)), None)
    if model is None:
        model_object._auto_mode_report = {"mode": "auto", "model": type(model_object).__name__, "features": None,
                                          "rules": [], "note": "no rules for this model: the static defaults are used"}
        return optimization_options
    if model in DN_MODELS:
        features = compute_dn_features(G, **feature_kwargs)
        options, report = resolve_options(model, features, optimization_options)
        model_object._auto_mode_report = report
        logger.info(f"{__name__}: auto mode for {model}: " + "; ".join(
            f"{r['rule']}={'on' if r['fired'] else 'off'} ({r['reason']})" for r in report["rules"]))
        return options
    # The st-graph of the features is kept: MinFlowDecomp reuses it (with its width and greedy decomposition) in the
    # cache of its loop over k, instead of recomputing them
    st_graph = _st_graph(G, model.endswith("_cycles"))
    model_object._auto_mode_st_graph = st_graph
    features = compute_features(st_graph, model, **feature_kwargs)
    options, report = resolve_options(model, features, optimization_options)
    model_object._auto_mode_report = report
    logger.info(f"{__name__}: auto mode for {model}: " + "; ".join(
        f"{r['rule']}={'on' if r['fired'] else 'off'} ({r['reason']})" for r in report["rules"]))
    return options


def record_report(model_object):
    """Stores the auto-mode report of `model_object` (if any) in its `solve_statistics["auto_mode"]`."""
    report = getattr(model_object, "_auto_mode_report", None)
    if report is not None and isinstance(getattr(model_object, "solve_statistics", None), dict):
        model_object.solve_statistics["auto_mode"] = report


# Error models on exact flows (research/exact-flow-shortcut, notes/39; flowpaths/utils/exactflow.py)
EXACT_FLOW_MODELS = frozenset({"klae", "kls", "kmpe"})
EXACT_FLOW_MFD_TIME_LIMIT = 2.0
EXACT_FLOW_PFC_GATE_MODELS = frozenset({"klae", "kls"})


def _decide_exact_flow_certificate(f):
    if f.get("given_weights"):
        return ({"optimize_with_exact_flow_certificate": False, "exact_flow_mfd_time_limit": 0},
                "given weights: the certificate does not apply", False)
    return ({"optimize_with_exact_flow_certificate": True, "exact_flow_mfd_time_limit": EXACT_FLOW_MFD_TIME_LIMIT},
            f"always (an O(m) flow check; acts only when the flow values are a flow): heuristics, then kFlowDecomp "
            f"with exactly k paths within {EXACT_FLOW_MFD_TIME_LIMIT:g} s", True)


def _decide_exact_flow_pfc_gate(f):
    if f.get("has_constraints"):
        return ({"exact_flow_pfc_gate": False},
                "subpath constraints: off (with constraints the gate was mixed: Bedaux's contigs, Huizenga's perfect "
                "graphs, notes/39)", False)
    return ({"exact_flow_pfc_gate": True},
            "no subpath constraints: product flow conservation off when the flow values are a flow (its LP bound, the "
            "distance to the nearest flow, is 0)", True)


register_auto_rule(AutoRule(
    name="exact_flow_certificate", keys=("optimize_with_exact_flow_certificate", "exact_flow_mfd_time_limit"),
    models=EXACT_FLOW_MODELS,
    mechanism="If the flow values are a flow, the optimum is 0 iff some decomposition of them into at most k paths "
              "satisfies the model (constraints, ignored and additional edges, weight type); a heuristic decomposition "
              "(greedy, catfish, FDSC bridge) or one kFlowDecomp with k paths within 2 s certifies it, and the model is solved "
              "without an (M)ILP.",
    decide=_decide_exact_flow_certificate,
    evidence="notes/39 (vs auto, 1 thread, 60 s, HiGHS / Gurobi), exact-flow sets: Huizenga perfect graphs (88 hap, 117 "
             "len), Bedaux artificial CVGs without / with contigs (120 + 120), TCBB24 sample with its exact flows (105); "
             "kLAE: zero-optimum instances 2.2-11.8x (hap HiGHS 31 -> 38 solved), positive 0.75-1.0x (+0.1-0.2 s for "
             "the MFD step, 0.37-0.8x only on millisecond graphs); kLS: hap HiGHS 32 -> 48, len 80 -> 115 solved, "
             "zero-optimum 4-78x; kMPE: hap HiGHS 47 -> 55 solved, 1.2-9.0x; 0 objective mismatches; no-harm (noisy) "
             "sets klae2, SIRV, TCBB24, noisy perfect graphs, HCV/HIV: 0.97-1.11x, same solved within noise; kFlowDecomp at "
             "exactly k instead of the MinFlowDecomp loop: the same certificates, 1.04-1.72x on the undecided graphs"),
    before="tight_weight_bounds")
register_auto_rule(AutoRule(
    name="exact_flow_pfc_gate", keys=("exact_flow_pfc_gate",), models=EXACT_FLOW_PFC_GATE_MODELS,
    mechanism="On exact flows the LP bound of the product flow conservation (the distance to the nearest flow) is 0, "
              "so its k*|V| rows only cost; without subpath constraints they are dropped.",
    decide=_decide_exact_flow_pfc_gate,
    evidence="notes/39, on top of rule exact_flow_certificate: Bedaux's 120 artificial CVGs without contigs (k = MPC < "
             "number of haplotypes): kLAE HiGHS 50 -> 75 of 84 positive-optimum graphs solved (1.37x), Gurobi 1.12x; "
             "kLS +6 / +9 solved (Gurobi / HiGHS); with subpath constraints mixed (Bedaux contigs kLAE HiGHS -3, "
             "Huizenga len +3 / -3) and kMPE / kLS with constraints 0.6-0.9x: not there; kLeastAbsErrorsCycles / "
             "kLeastSquaresCycles on exact flows (RECOMB26 perfect 180, viral perfect 29): HiGHS kLAE-cycles 131 -> 124 "
             "solved (0.89x), kLS-cycles 0.97x, Gurobi 0.93-1.26x: not there (option only)"),
    before="tight_weight_bounds")

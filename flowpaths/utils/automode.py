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
    "kMinPathError": "kmpe",
    "MinFlowDecompCycles": "mfd_cycles",
    "kFlowDecompCycles": "kfd_cycles",
    "kLeastAbsErrorsCycles": "klae_cycles",
    "kMinPathErrorCycles": "kmpe_cycles",
}
ERROR_MODELS = {"klae", "kmpe", "klae_cycles", "kmpe_cycles"}
MFD_MODELS = {"mfd", "mfd_cycles"}


# --------------------------------------------------------------------------------------------------------------------
# 1. Features
# --------------------------------------------------------------------------------------------------------------------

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
) -> dict:
    """
    Computes the features used by the rules of the auto mode.

    - `G`: the graph of the model (a `networkx.DiGraph`, or its `stDAG` / `stDiGraph`).
    - `model`: the model kind (`"mfd"`, `"klae"`, `"kmpe"`, `"mfd_cycles"`, `"kmpe_cycles"`, ...; see
      `MODEL_KINDS_BY_CLASS`).
    - `k`: the number of paths (for the models with a fixed number of paths; `None` means the width).
    - `constraints`: the subpath (or subset) constraints; `edges_to_ignore`: the ignored edges; `error_scaling`: the
      error scaling factors of `kLeastAbsErrors` (missing edges have factor 1); `given_weights`: the given path
      weights, if any.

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
        "has_ignored_edges": len(edges_to_ignore) > 0,
        "given_weights": given_weights is not None,
    }

    stG = _st_graph(G, cyclic)
    source, sink = stG.source, stG.sink
    inner_edges = [(u, v) for u, v in stG.edges() if u != source and v != sink]
    m = len(inner_edges)
    feats["n"] = stG.number_of_nodes() - 2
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
        # UB: the greedy (maximum-bottleneck) decomposition, when the flow is conserved (DAGs only)
        if not model.endswith("_cycles") and len(edges_to_ignore) == 0 and _conserves_flow(stG, flow_attr):
            paths, _ = stG.decompose_using_max_bottleneck(flow_attr)
            feats["ub"] = len(paths)
            feats["gap"] = len(paths) - lb
        return

    if model in ERROR_MODELS:
        # U: the greedy decomposition into the k heaviest paths (walks), weighted by their bottlenecks; the error of
        # this solution is an upper bound on the optimum of kLeastAbsErrors when it satisfies the constraints (the
        # library computes a possibly smaller U, see utils/objectivebound.py). LB = 0.
        k = feats["k"]
        capacity = {e: f for e, f in flows.items() if f > 0}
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
    - `decide(features) -> (values: dict, reason: str)`: the values of `keys`, and why (with the feature values).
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


# The rules are defined in _define_rules() below, after the ablation study (results/feeling/auto_rules/summary.md)


# --------------------------------------------------------------------------------------------------------------------
# 3. Resolution
# --------------------------------------------------------------------------------------------------------------------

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
            values, reason = rule.decide(features)
        except Exception as e:  # pragma: no cover - defensive: a failing rule leaves the static defaults
            logger.warning(f"{__name__}: auto rule {rule.name} failed ({e}); using the default values")
            rules_report.append({"rule": rule.name, "fired": False, "values": {}, "reason": f"error: {e}"})
            continue
        options.update(values)
        rules_report.append({"rule": rule.name, "fired": bool(values) and any(bool(v) for v in values.values()),
                             "values": dict(values), "reason": reason})
    report = {"mode": "auto", "model": model, "features": features, "rules": rules_report}
    return options, report


def apply_auto_mode(model_object, G, optimization_options: dict, **feature_kwargs) -> dict:
    """
    Called by the model constructors. If `optimization_options["mode"]` is `"auto"`, computes the features of `G`,
    applies the rules, stores the report in `model_object._auto_mode_report`, and returns the resolved options;
    otherwise returns `optimization_options` without the `"mode"` key. `feature_kwargs` are passed to
    `compute_features()` (without `model`, which is taken from the class of `model_object`).
    """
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
    features = compute_features(G, model, **feature_kwargs)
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

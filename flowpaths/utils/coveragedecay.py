"""
Coverage decay along the solution paths (the 5' coverage gradient of long reads; notes/41).

With `coverage_decay`, path $i$ of weight $w_i$ explains at an element $e$ (an edge, or a node of a node-weighted graph) not
$w_i$ but $w_i \\cdot g_i(e)$, where

$$g_i(e) = \\prod_{e' \\in P_i,\\ e' \\text{ at or after } e \\text{ towards the anchor}} \\varphi_{e'},$$

the product of the decay factors $\\varphi \\in (0, 1]$ of the elements of path $i$ from $e$ (included) to the anchor end
of the path (the sink side with `coverage_decay_anchor="sink"`, the source side with `"source"`). The weight $w_i$ is thus
the abundance at the anchor end (the 3' end of a transcript: the anchor is the sink side for the transcripts of the '+'
strand of an intron graph oriented left to right, and the source side for the '-' strand). With a single factor $\\rho$
on every edge between two intron vertices of an intron graph (an internal exon), $g_i(v) = \\rho^{d}$, where $d$ is the
number of internal exons of path $i$ between $v$ and its 3' end: a fraction $\\rho$ of the reads covering a junction also
cover the next junction towards the 5' end (the terminal vertices have the weight of their intron, the reads ending
there). Exonic lengths give $\\varphi = \\rho_{bp}^{\\ell}$.

**Encoding (no position variables).** Since $g$ is multiplicative along the path, the decayed products
$y_{e,i} = w_i \\, g_i(e) \\, x_{e,i}$ form a *flow with gains* along path $i$: for the anchor at the sink, at every node $b$
other than the source and the sink,

$$\\sum_{e \\in \\delta^-(b)} y_{e,i} / \\varphi_e = \\sum_{e' \\in \\delta^+(b)} y_{e',i},$$

on the edges into the sink $\\sum_{a} y_{(a,t),i} / \\varphi_{(a,t)} = w_i$ (if path $i$ is not empty), and
$0 \\le y_{e,i} \\le W \\bar g(e) \\, x_{e,i}$, where $\\bar g(e)$ is the largest gain from $e$ to the anchor over all paths. Path
$i$ uses one edge into and one edge out of every node it visits, and none elsewhere, so these rows determine
$y_{e,i} = w_i g_i(e)$ on its edges and $0$ elsewhere: the encoding is exact, linear, with $k|E|$ continuous variables and
$k(|E| + |V|)$ rows, and it replaces the products $\\pi_{e,i} = w_i x_{e,i}$ (3 McCormick rows each). A position
encoding (positions of the edges in the paths, a piecewise-constant indicator per element and path, and its products
with the weights) is needed only for a decay that is not a product of per-element factors.

**Weight bounds.** Some optimal solution has $w_i \\, \\min_{e \\in P_i} g_i(e) \\le f_{\\max}$ (otherwise every element of
path $i$ is over-explained, and lowering $w_i$ does not increase any error), so the weight bounds of the model are divided
by the smallest gain $g_{\\min}$ of an element with an error term.

The model graph must be the input graph itself (no unitig contraction: the gain changes inside a contracted edge).
"""

import networkx as nx
from .logging import logger

ANCHORS = ("sink", "source")


def resolve_option(caller: str, coverage_decay, coverage_decay_anchor: str, G, flow_attr_origin: str):
    """
    Validates `coverage_decay` and `coverage_decay_anchor` for the input graph `G` (before the node expansion), and
    returns `None` (option off) or the dict `{element: factor}` of the elements of `G` whose factor is not 1.

    - `None` (the default): off.
    - a number $\\rho \\in (0, 1]$: the factor of every element (every node of a node-weighted graph, every edge otherwise);
    - a dict `{element: factor}`, factors in $(0, 1]$, missing elements get 1. For a node-weighted graph, the elements
      are nodes or edges of `G`.

    An option with every factor equal to 1 is still on (the model then has the same optimum as without it).
    """
    if coverage_decay is None:
        return None
    if coverage_decay_anchor not in ANCHORS:
        logger.error(f"{caller}: coverage_decay_anchor must be one of {ANCHORS}, not {coverage_decay_anchor!r}")
        raise ValueError(f"coverage_decay_anchor must be one of {ANCHORS}, not {coverage_decay_anchor!r}")
    elements = list(G.nodes()) if flow_attr_origin == "node" else list(G.edges())
    # node-weighted graphs: the factors can also be on the edges (e.g. the exons between two introns of an intron graph)
    allowed = set(elements) | (set(G.edges()) if flow_attr_origin == "node" else set())
    if isinstance(coverage_decay, bool):
        raise ValueError("coverage_decay must be None, a number in (0, 1] or a dict {element: factor}")
    if isinstance(coverage_decay, (int, float)):
        factors = {e: float(coverage_decay) for e in elements}
    elif isinstance(coverage_decay, dict):
        factors = {}
        for e, f in coverage_decay.items():
            if isinstance(e, list):
                e = tuple(e)
            if e not in allowed:
                logger.error(f"{caller}: coverage_decay has the element {e!r}, which is not a "
                                   f"{'node' if flow_attr_origin == 'node' else 'edge'} of the graph")
                raise ValueError(f"coverage_decay has the element {e!r}, which is not a "
                                 f"{'node' if flow_attr_origin == 'node' else 'edge'} of the graph")
            factors[e] = f
    else:
        raise ValueError("coverage_decay must be None, a number in (0, 1] or a dict {element: factor}")
    for e, f in factors.items():
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not (0 < f <= 1):
            logger.error(f"{caller}: the coverage decay factor of {e!r} must be in (0, 1], not {f!r}")
            raise ValueError(f"the coverage decay factor of {e!r} must be in (0, 1], not {f!r}")
    return {e: float(f) for e, f in factors.items() if f != 1}


def edge_factors(stG, factors_internal: dict) -> dict:
    """The factor of every edge of the st-DAG `stG` (1 for the edges not in `factors_internal`)."""
    return {(u, v): factors_internal.get((u, v), 1.0) for (u, v) in stG.edges()}


def gain_bounds(stG, phi: dict, anchor: str) -> tuple:
    """
    For every edge e of `stG`, the largest and the smallest gain $g(e)$ over the source-to-sink paths through e: the
    product of the factors of the edges from e (included) to the anchor end.
    """
    order = list(nx.topological_sort(stG))
    gmax, gmin = {}, {}
    if anchor == "sink":
        ext_max, ext_min = {stG.sink: 1.0}, {stG.sink: 1.0}
        for b in reversed(order):
            outs = list(stG.out_edges(b))
            if b != stG.sink:
                ext_max[b] = max((gmax[e] for e in outs), default=1.0)
                ext_min[b] = min((gmin[e] for e in outs), default=1.0)
            for e in stG.in_edges(b):
                gmax[e] = phi[e] * ext_max[b]
                gmin[e] = phi[e] * ext_min[b]
    else:
        ext_max, ext_min = {stG.source: 1.0}, {stG.source: 1.0}
        for a in order:
            ins = list(stG.in_edges(a))
            if a != stG.source:
                ext_max[a] = max((gmax[e] for e in ins), default=1.0)
                ext_min[a] = min((gmin[e] for e in ins), default=1.0)
            for e in stG.out_edges(a):
                gmax[e] = phi[e] * ext_max[a]
                gmin[e] = phi[e] * ext_min[a]
    return gmax, gmin


def path_gains(edges: list, phi: dict, anchor: str) -> list:
    """The gains $g(e)$ of the edges of one source-to-sink path (the list of its edges, in order)."""
    gains = [1.0] * len(edges)
    acc = 1.0
    indexes = range(len(edges) - 1, -1, -1) if anchor == "sink" else range(len(edges))
    for j in indexes:
        acc *= phi.get(edges[j], 1.0)
        gains[j] = acc
    return gains


def encode_decayed_products(model, weight_vars: dict, weight_ub: float, phi: dict, gmax: dict, anchor: str,
                            name_prefix: str = "cdecay") -> dict:
    """
    Encodes $y_{e,i} = w_i g_i(e) x_{e,i}$ for every edge e of the model graph and path i (see the module documentation),
    and returns the dict `{(u, v, i): y}`. The model graph must be `model.G` (identity contraction).
    """
    G = model.G_model
    solver = model.solver
    ub = {(u, v, i): weight_ub * gmax[(u, v)] for (u, v, i) in model.edge_indexes}
    y = solver.add_variables(model.edge_indexes, name_prefix=name_prefix, lb=0, ub=ub, var_type="continuous")
    end = G.sink if anchor == "sink" else G.source
    for i in range(model.k):
        for (u, v) in G.edges():
            solver.add_constraint(y[(u, v, i)] <= ub[(u, v, i)] * model.edge_vars[(u, v, i)],
                                  name=f"{name_prefix}_ub_u={u}_v={v}_i={i}")
        for b in G.nodes():
            if b == G.source or b == G.sink:
                continue
            if anchor == "sink":
                lhs = solver.quicksum(y[(a, b, i)] * (1.0 / phi[(a, b)]) for a in G.predecessors(b))
                rhs = solver.quicksum(y[(b, c, i)] for c in G.successors(b))
            else:
                lhs = solver.quicksum(y[(b, c, i)] * (1.0 / phi[(b, c)]) for c in G.successors(b))
                rhs = solver.quicksum(y[(a, b, i)] for a in G.predecessors(b))
            solver.add_constraint(lhs == rhs, name=f"{name_prefix}_cons_v={b}_i={i}")
        if anchor == "sink":
            end_edges = [(a, end) for a in G.predecessors(end)]
        else:
            end_edges = [(end, c) for c in G.successors(end)]
        at_end = solver.quicksum(y[(a, b, i)] * (1.0 / phi[(a, b)]) for (a, b) in end_edges)
        if not model.allow_empty_paths:
            solver.add_constraint(at_end == weight_vars[i], name=f"{name_prefix}_end_i={i}")
        else:
            used = solver.quicksum(model.edge_vars[(a, b, i)] for (a, b) in end_edges)
            solver.add_constraint(at_end <= weight_vars[i], name=f"{name_prefix}_end_ub_i={i}")
            solver.add_constraint(at_end >= weight_vars[i] - weight_ub * (1 - used), name=f"{name_prefix}_end_lb_i={i}")
    return y


def ordered_path_edges(G, edges) -> list:
    """The edges of a source-to-sink path of the st-DAG `G` given as a set, in order (empty if they are not one path)."""
    succ = {}
    for (u, v) in edges:
        if u in succ:
            return []
        succ[u] = v
    out, node = [], G.source
    while node in succ:
        out.append((node, succ[node]))
        node = succ[node]
    return out if len(out) == len(edges) else []


def start_values(model, i: int, edges, weight) -> dict:
    """The values of the decayed products of layer `i` for a MIP start whose path i has the edges `edges` (a set of edges
    of the model graph) and weight `weight` (see `flowpaths/utils/warmstart.py`)."""
    y = getattr(model, "coverage_decay_vars", None) or {}
    if not y:
        return {}
    G = model.G_model
    ordered = ordered_path_edges(G, edges)
    gains = dict(zip(ordered, path_gains(ordered, model.coverage_decay_phi, model.coverage_decay_anchor)))
    return {y[(u, v, i)]: (weight * gains[(u, v)] if (u, v) in gains else 0.0) for (u, v) in G.edges()}

"""
A necessary condition, independent of the number of paths, for a flow decomposition with subpath constraints to exist
(used by `MinFlowDecomp`, option `check_constraint_flow_feasibility`, and by `MinErrorFlow` with `subpath_constraints`).

**The condition.** In a flow decomposition with subpath constraints, every constraint is contained in a path of weight at
least `min_weight` (1 for integer weights). Constraints through the same edge `e` that pairwise cannot lie on a common
path need different paths through `e`. So `e` carries a flow of at least `min_weight * mult(e)`, where `mult(e)` is a
number of pairwise-incompatible constraints through `e` (a maximum clique of the incompatibility graph of the
constraints through `e`; exact up to 24 constraints, greedy above). In a DAG, two constraints lie on a common path iff
all their edges are pairwise comparable by reachability. The flow values of the edges that are not ignored are fixed;
the ignored edges (e.g. the original edges of a node-expanded graph) are free, but the flow induced by the paths is
conserved at every node with in- and out-edges. If no such flow exists (one LP, `constraint_flow_is_infeasible`), then
no decomposition satisfying the constraints exists, for any number of paths.

**Exactness (notes/37, Theorem 1).** For contiguous constraints (after the gap filling below), integer weights and
`min_weight` = 1, the condition is also sufficient: a decomposition satisfying the constraints exists iff every edge has
flow >= mult(e) (the flow values of the free edges chosen by the LP, which has an integral solution if any). Then
mult(e) is computed exactly for all edges at once by the greedy merge of Williams et al. (`fdscsafety.edge_demands`).

**Gapped constraints.** Constraints are lists of edges, possibly with gaps (e.g. node constraints of a node-weighted
graph are lists of node edges `(v.0, v.1)`). A constraint goes through its edges and through the edges of the unique
path filling a gap, if the gap has a unique path in the graph (every path containing the constraint contains it).

Example (the R9 SIRV3 instance of the SIRV study, notes/30): after a minimum-error correction, the node-weighted flow
forces exactly one unit on the edge 14 -> 9, while the read constraints 19-14-9-4-2-23 and 19-14-9-21 both use it and
then diverge. They need two paths of weight >= 1 through 14 -> 9, so `MinFlowDecomp` with these constraints is
infeasible for every k (without this check, the loop over k climbs until the time limit).
"""

import time
from collections import defaultdict

import networkx as nx

import flowpaths.utils as utils
import flowpaths.utils.solverwrapper as sw


def _unique_path(G: nx.DiGraph, u, v, topo_index: dict, cache: dict):
    """The list of edges of the only u-v path of the DAG G, or None if there are none or several (u != v)."""
    key = (u, v)
    if key in cache:
        return cache[key]
    result = None
    if u in G and v in G and topo_index[u] < topo_index[v]:
        # The nodes between u and v: reachable from u (within the topological range) and reaching v
        limit = topo_index[v]
        forward, stack = {u}, [u]
        while stack:
            x = stack.pop()
            for y in G.successors(x):
                if y not in forward and topo_index[y] <= limit:
                    forward.add(y)
                    stack.append(y)
        if v in forward:
            backward, stack = {v}, [v]
            while stack:
                x = stack.pop()
                for y in G.predecessors(x):
                    if y in forward and y not in backward:
                        backward.add(y)
                        stack.append(y)
            # Unique iff every node of the u-v subgraph except v has exactly one successor in it
            path, x, ok = [], u, True
            while x != v:
                nexts = [y for y in G.successors(x) if y in backward]
                if len(nexts) != 1:
                    ok = False
                    break
                path.append((x, nexts[0]))
                x = nexts[0]
            ok = ok and len(path) + 1 == len(backward)
            result = path if ok else None
    cache[key] = result
    return result


def _forced_edges(G: nx.DiGraph, constraint: list, topo_index: dict, cache: dict) -> list:
    """The edges of the edge constraint `constraint` plus, for every gap between consecutive edges, the edges of the
    path between them if it is unique in the DAG `G`: every path of G containing the constraint contains them."""
    edges = [tuple(e) for e in constraint]
    forced = []
    for e in edges:
        if forced and forced[-1][1] != e[0]:
            gap = _unique_path(G, forced[-1][1], e[0], topo_index, cache)
            if gap is not None:
                forced.extend(gap)
        forced.append(e)
    return forced


def _reachability(G: nx.DiGraph, order: list) -> dict:
    """For every node v of the DAG G, the bitset of the nodes reachable from v (v included), indexed as in `order`."""
    index = {v: i for i, v in enumerate(order)}
    reach = {}
    for v in reversed(order):
        bits = 1 << index[v]
        for w in G.successors(v):
            bits |= reach[w]
        reach[v] = bits
    return reach, index


def _max_clique_size(H: nx.Graph, exact_max_nodes: int = 24) -> int:
    """The size of a maximum clique of H (exact up to `exact_max_nodes` nodes, else greedy: a lower bound)."""
    if H.number_of_edges() == 0:
        return 1 if H.number_of_nodes() > 0 else 0
    if H.number_of_nodes() <= exact_max_nodes:
        _, size = nx.max_weight_clique(H, weight=None)
        return size
    best = 1
    for start in sorted(H.nodes(), key=H.degree, reverse=True)[:exact_max_nodes]:
        clique = {start}
        candidates = set(H.neighbors(start))
        while candidates:
            x = max(candidates, key=lambda y: len(candidates & set(H.neighbors(y))))
            clique.add(x)
            candidates &= set(H.neighbors(x))
        best = max(best, len(clique))
    return best


def edge_multiplicities(G: nx.DiGraph, constraints: list, statistics: dict = None) -> dict:
    """
    For every edge `e` that every path containing some constraint uses (its edges, and the unique paths filling its
    gaps): a number of pairwise-incompatible constraints through `e` (constraints that no path of the DAG `G` contains
    together). It is a lower bound on the number of paths through `e` of any set of paths containing all the
    constraints. If every constraint is contiguous once its gaps are filled, it is the maximum number, for every edge,
    computed exactly by the greedy merge of `flowpaths/utils/fdscsafety.py` (notes/37, Theorem 1); otherwise it is the
    maximum one if at most 24 constraints go through `e` (a maximum clique of the incompatibility graph), else a greedy
    clique. `statistics["constraint_flow_multiplicities"]`: "exact (greedy merge)" or "clique".
    """
    order = list(nx.topological_sort(G))
    topo_index = {x: i for i, x in enumerate(order)}
    cache = {}
    distinct = sorted({tuple(tuple(e) for e in c) for c in constraints if len(c) > 0}, key=str)
    elements = [list(c) for c in distinct]
    forced_lists = [_forced_edges(G, list(c), topo_index, cache) for c in distinct]
    if all(all(a[1] == b[0] for a, b in zip(F[:-1], F[1:])) for F in forced_lists):
        # contiguous: the exact maximum, for all edges at once (two contiguous constraints through a common edge lie on
        # a common path iff they are nested or overlap, which is what the greedy merge uses)
        from flowpaths.utils import fdscsafety
        if statistics is not None:
            statistics["constraint_flow_multiplicities"] = "exact (greedy merge)"
        return fdscsafety.edge_demands([tuple(F) for F in forced_lists], topo_index)
    if statistics is not None:
        statistics["constraint_flow_multiplicities"] = "clique"
    through = defaultdict(list)
    for j, c in enumerate(distinct):
        for e in set(forced_lists[j]):
            through[e].append(j)
    if all(len(js) <= 1 for js in through.values()):
        return {e: 1 for e in through}
    reach, index = _reachability(G, order)

    def comparable(x, y):
        # Two edges lie on a common path of the DAG iff they are equal or one reaches the other
        return x == y or (reach[x[1]] >> index[y[0]]) & 1 or (reach[y[1]] >> index[x[0]]) & 1

    compatible_cache = {}

    def compatible(i, j):
        key = (min(i, j), max(i, j))
        if key not in compatible_cache:
            # A path contains both constraints iff all their edges are pairwise comparable (then they form a chain)
            compatible_cache[key] = all(comparable(x, y) for x in elements[i] for y in elements[j])
        return compatible_cache[key]

    multiplicity = {}
    for e, js in through.items():
        if len(js) <= 1:
            multiplicity[e] = 1
            continue
        H = nx.Graph()
        H.add_nodes_from(js)
        H.add_edges_from((i, j) for a, i in enumerate(js) for j in js[a + 1:] if not compatible(i, j))
        multiplicity[e] = _max_clique_size(H)
    return multiplicity


def edge_flow_lower_bounds(G: nx.DiGraph, constraints: list, min_weight: float, statistics: dict = None) -> dict:
    """The lower bound `min_weight * mult(e)` on the flow of the edges `e` used by the constraints (see the module)."""
    return {e: min_weight * m for e, m in edge_multiplicities(G, constraints, statistics).items()}


def constraint_flow_is_infeasible(
    G: nx.DiGraph,
    flow_attr: str,
    edges_to_ignore,
    constraints: list,
    min_weight: float,
    solver_options: dict,
    time_limit: float = None,
    statistics: dict = None,
) -> bool:
    """
    Whether no flow decomposition of the DAG `G` (flow values in `flow_attr` on the edges not in `edges_to_ignore`)
    satisfies the subpath constraints `constraints` (lists of edges, to be covered entirely by a path of weight at least
    `min_weight`), for any number of paths, by the condition of the module. `True` only if this is proved; `False` if
    the condition holds or could not be decided (missing flow values, LP not solved). Statistics (if `statistics` is a
    dict): `constraint_flow_check` ("feasible", "infeasible: <reason>" or "not decided: <reason>"),
    `constraint_flow_check_time`.
    """
    start_time = time.perf_counter()
    statistics = statistics if statistics is not None else {}

    def done(infeasible: bool, status: str) -> bool:
        statistics["constraint_flow_check"] = status
        statistics["constraint_flow_check_time"] = time.perf_counter() - start_time
        if infeasible:
            utils.logger.info(f"{__name__}: the subpath constraints are infeasible for this flow, for every number of paths ({status}), graph id = {utils.fpid(G)}")
        return infeasible

    if len(constraints) == 0 or min_weight <= 0:
        return done(False, "feasible")
    ignored = set(tuple(e) for e in edges_to_ignore)
    exact = {}
    for u, v, data in G.edges(data=True):
        if (u, v) in ignored:
            continue
        if flow_attr not in data:
            return done(False, "not decided: missing flow values")
        exact[(u, v)] = data[flow_attr]
    try:
        lower = edge_flow_lower_bounds(G, constraints, min_weight, statistics)
    except nx.NetworkXUnfeasible:
        return done(False, "not decided: the graph has a cycle")
    tolerance = solver_options.get("tolerance", sw.SolverWrapper.tolerance)
    for e, lb in lower.items():
        if e in exact and exact[e] < lb - tolerance:
            return done(True, f"infeasible: edge {e} has flow {exact[e]} < {lb}")
    # Only free edges with a positive lower bound can make the flow infeasible beyond the check above (the flow on the
    # edges that are not ignored is that of the input, which the models check separately)
    if not any(lb > 0 and e not in exact and G.has_edge(*e) for e, lb in lower.items()):
        return done(False, "feasible")

    options = {**solver_options, "log_to_console": "false"}
    if time_limit is not None:
        options["time_limit"] = max(time_limit, 1e-3)
    solver = sw.SolverWrapper(**options)
    edges = list(G.edges())
    x = solver.add_variables(
        edges, name_prefix="cflow_x",
        lb={e: (exact[e] if e in exact else lower.get(e, 0)) for e in edges},
        ub={e: (exact[e] if e in exact else float("inf")) for e in edges},
        var_type="continuous",
    )
    for v in G.nodes():
        if G.in_degree(v) == 0 or G.out_degree(v) == 0:
            continue
        solver.add_constraint(
            solver.quicksum(x[(u, v)] for u in G.predecessors(v)) - solver.quicksum(x[(v, w)] for w in G.successors(v)) == 0,
            name=f"cflow_cons_v={v}",
        )
    # (any bounded objective: only feasibility matters)
    solver.set_objective(solver.quicksum(x[e] for e in edges), sense="minimize")
    solver.optimize()
    status = solver.get_model_status()
    if status in (sw.SolverWrapper.infeasible_status, "kUnboundedOrInfeasible"):
        # (the objective is bounded below by 0: never unbounded)
        return done(True, "infeasible: no flow meets the lower bounds of the constraints (LP)")
    if status == "kOptimal":
        return done(False, "feasible")
    return done(False, f"not decided: LP status {status}")

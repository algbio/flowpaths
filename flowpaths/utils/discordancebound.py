"""
The minimum number of discordant nodes over all numbers of paths (MinPathsMinDiscordantNodes, notes/43 §1).

A solution of `kMinDiscordantNodes` with k paths explains the flow x = sum_i w_i P_i, a nonnegative flow on the
node-expanded st-DAG, and its discordant nodes are those whose explained flow x(v) is outside
[(1 - tau) f(v), (1 + tau) f(v)]. Conversely, every nonnegative flow x is the explained flow of a solution: decompose
x into paths with positive weights and add paths of weight 0 until every edge is covered. Hence, without subsequence
constraints,

    D* = min over the nonnegative flows x of #{v : x(v) outside [(1 - tau) f(v), (1 + tau) f(v)]}

is the minimum number of discordant nodes over all k, attained by a solution with finitely many paths. D* is a MILP
with one binary per node (z(v) = 0 forces x(v) into the interval; the other direction is not needed for a minimum)
and no path variables (`_solve_flow_milp`).

A subsequence constraint must be covered by a path of weight at least the minimum weight m (1e-4 by default with
float weights, 1 with int weights). The flow relaxation stays a lower bound with constraints. It is attained if the
witness below exists: a flow x0 >= 0 such that x0 + m * sum_j Q_j has the same concordant nodes, where Q_j is a fixed
path covering constraint j. The witness solution is the decomposition of x0, plus the paths Q_j with weight m, plus
paths of weight 0 covering the remaining edges (`compute_discordance_bounds` checks it by evaluating its explained
flow, with a margin of 1e-6 relative inside the intervals). If this fails, a second, exact formulation with one
path y_j per constraint gives a stronger lower bound (x >= m * y_j) and an attainable value (x >= m * sum_j y_j); if
these still differ, the bound is not certified, and MinPathsMinDiscordantNodes applies its documented fallback rule.

The function returns the lower bound, the attainable value with its witness solution (paths and weights, in the
original nodes), and whether the two coincide (`certified`).
"""

import math
import time

import networkx as nx

import flowpaths.utils as utils
import flowpaths.utils.solverwrapper as sw


def _thresholds(f, tolerance, weight_type):
    from flowpaths.kmindiscordantnodes import discordance_thresholds
    lb, ub, _, _ = discordance_thresholds(f, tolerance, weight_type)
    return float(lb), float(ub)


def _build_graph(G, flow_attr, subsequence_constraints, additional_starts, additional_ends):
    import flowpaths.nodeexpandeddigraph as nedg
    import flowpaths.stdag as stdag
    ne = nedg.NodeExpandedDiGraph(G, node_flow_attr=flow_attr)
    constraints = ne._get_expanded_subpath_constraints_nodes(subsequence_constraints or [])
    stG = stdag.stDAG(ne, additional_starts=ne.get_expanded_additional_starts(additional_starts or []),
                      additional_ends=ne.get_expanded_additional_ends(additional_ends or []))
    return ne, stG, constraints


def _solver_options(solver_options, time_limit):
    options = {key: value for key, value in (solver_options or {}).items()
               if key not in ("objective_cutoff", "objective_target", "build_time_limit")}
    options["time_limit"] = min(options.get("time_limit", float("inf")), time_limit)
    return options


def _solve_flow_milp(stG, flow_edges, constraints, min_weight, weight_type, solver_options, time_limit,
                     constraint_mode=None, fixed_concordant=None, margins=None, constraint_paths_count=None):
    """
    The flow MILP (or LP). `flow_edges`: {edge: (lb, ub)}. `constraint_mode`: None (no constraints), "relax"
    (one path y_j per constraint, x >= m y_j) or "construct" (x >= m sum_j y_j). With `fixed_concordant` (a set of
    flow edges), no binaries: the flow must make these edges concordant, with the margins `margins` inside the
    intervals, and with the fixed counts `constraint_paths_count` (edge -> number of paths Q_j through it) of flow of
    value m added; the objective is the total flow (a minimal flow). Returns (status, objective, x values, z values).
    """
    solver = sw.SolverWrapper(**_solver_options(solver_options, time_limit))
    edges = list(stG.edges())
    var_type = "integer" if weight_type == int else "continuous"
    # Every edge of the flow carries at most the total flow value; some optimal flow is a minimal flow, whose value is
    # at most the sum of the upper ends of the intervals (every path of its decomposition crosses a concordant node),
    # plus m for every constraint path
    total_ub = sum(ub for (_, ub) in flow_edges.values()) + min_weight * len(constraints) + 1
    if weight_type == int:
        total_ub = math.ceil(total_ub)
    x = solver.add_variables(edges, name_prefix="x", lb=0, ub=total_ub, var_type=var_type)
    for v in stG.nodes():
        if v in (stG.source, stG.sink):
            continue
        solver.add_constraint(
            solver.quicksum(x[(u, v)] for u in stG.predecessors(v)) == solver.quicksum(x[(v, w)] for w in stG.successors(v)),
            name=f"cons_{v}")
    q = constraint_paths_count or {}
    if fixed_concordant is not None:
        margins = margins or {}
        for e in fixed_concordant:
            lb, ub = flow_edges[e]
            d = margins.get(e, 0.0)
            solver.add_constraint(x[e] + min_weight * q.get(e, 0) >= lb + d, name=f"lb_{e}")
            solver.add_constraint(x[e] + min_weight * q.get(e, 0) <= ub - d, name=f"ub_{e}")
        solver.set_objective(solver.quicksum(x[e] for e in stG.source_edges), sense="minimize")
        solver.optimize()
        status = solver.get_model_status()
        if status != "kOptimal":
            return status, None, None, None
        return status, solver.get_objective_value(), solver.get_values(x), None

    flow_edge_list = list(flow_edges)
    z = solver.add_variables(flow_edge_list, name_prefix="z", lb=0, ub=1, var_type="binary")
    for e in flow_edge_list:
        lb, ub = flow_edges[e]
        solver.add_constraint(x[e] >= lb - lb * z[e], name=f"lb_{e}")
        if solver.external_solver == "gurobi":
            solver.add_indicator_constraint(z[e], 0, x[e] <= ub, name=f"ub_{e}")
        else:
            solver.add_constraint(x[e] <= ub + max(0.0, total_ub - ub) * z[e], name=f"ub_{e}")
    if constraint_mode is not None and constraints:
        y = {}
        for j, constraint in enumerate(constraints):
            yj = solver.add_variables(edges, name_prefix=f"y{j}_", lb=0, ub=1, var_type="binary")
            y[j] = yj
            solver.add_constraint(solver.quicksum(yj[e] for e in stG.source_edges) == 1, name=f"ysrc_{j}")
            for v in stG.nodes():
                if v in (stG.source, stG.sink):
                    continue
                solver.add_constraint(
                    solver.quicksum(yj[(u, v)] for u in stG.predecessors(v)) == solver.quicksum(yj[(v, w)] for w in stG.successors(v)),
                    name=f"ycons_{j}_{v}")
            for e in constraint:
                solver.add_constraint(yj[e] == 1, name=f"yfix_{j}_{e}")
            if constraint_mode == "relax":
                for e in edges:
                    solver.add_constraint(x[e] >= min_weight * yj[e], name=f"ymin_{j}_{e}")
        if constraint_mode == "construct":
            for e in edges:
                solver.add_constraint(x[e] >= min_weight * solver.quicksum(y[j][e] for j in y), name=f"ysum_{e}")
    solver.set_objective(solver.quicksum(z[e] for e in flow_edge_list), sense="minimize")
    solver.optimize()
    status = solver.get_model_status()
    if not solver.has_feasible_solution():
        return status, None, None, None
    x_values = solver.get_values(x)
    z_values = solver.get_values(z)
    y_values = None
    if constraint_mode is not None and constraints:
        y_values = {j: solver.get_values(y[j]) for j in y}
    return status, solver.get_objective_value(), x_values, (z_values, y_values)


def _decompose(stG, x_values, threshold=1e-9):
    """Greedy-width decomposition of a (nearly conserving) flow into source-to-sink paths with positive weights."""
    residual = {e: max(0.0, float(v)) for e, v in x_values.items()}
    paths, weights = [], []
    topo = list(nx.topological_sort(stG))
    for _ in range(10 * stG.number_of_edges() + 10):
        # the widest path from the source, by dynamic programming in topological order
        width = {stG.source: float("inf")}
        parent = {}
        for v in topo:
            if v not in width:
                continue
            for w in stG.successors(v):
                c = min(width[v], residual[(v, w)])
                if c > threshold and c > width.get(w, 0.0):
                    width[w] = c
                    parent[w] = v
        if stG.sink not in width or width[stG.sink] <= threshold:
            break
        path = [stG.sink]
        while path[-1] != stG.source:
            path.append(parent[path[-1]])
        path.reverse()
        weight = width[stG.sink]
        for e in zip(path[:-1], path[1:]):
            residual[e] -= weight
        paths.append(path)
        weights.append(weight)
    return paths, weights


def _cover_remaining_edges(stG, covered):
    """Paths (of weight 0) covering the edges not in `covered`: repeatedly the path covering most of them."""
    paths = []
    topo = list(nx.topological_sort(stG))
    uncovered = set(stG.edges()) - set(covered)
    while uncovered:
        best = {stG.source: 0}
        parent = {}
        for v in topo:
            if v not in best:
                continue
            for w in stG.successors(v):
                val = best[v] + (1 if (v, w) in uncovered else 0)
                if w not in best or val > best[w]:
                    best[w] = val
                    parent[w] = v
        if best.get(stG.sink, 0) == 0:
            break
        path = [stG.sink]
        while path[-1] != stG.source:
            path.append(parent[path[-1]])
        path.reverse()
        uncovered -= set(zip(path[:-1], path[1:]))
        paths.append(path)
    return paths


def _constraint_path(stG, constraint, avoid_cost):
    """A source-to-sink path of stG through the edges of `constraint` (in order), avoiding the edges of `avoid_cost`."""
    def cost(u, v, d):
        return avoid_cost.get((u, v), 1)
    nodes = [stG.source]
    for (a, b) in constraint:
        nodes.extend([a, b])
    nodes.append(stG.sink)
    path = [stG.source]
    try:
        for i in range(0, len(nodes) - 1):
            if nodes[i] == nodes[i + 1]:
                continue
            piece = nx.shortest_path(stG, nodes[i], nodes[i + 1], weight=cost)
            path.extend(piece[1:])
    except nx.NetworkXNoPath:
        return None
    return path


def _evaluate(stG, flow_edges, paths, weights, scale_tolerance=1e-9):
    explained = {e: 0.0 for e in flow_edges}
    for path, w in zip(paths, weights):
        for e in zip(path[:-1], path[1:]):
            if e in explained:
                explained[e] += w
    discordant = 0
    for e, (lb, ub) in flow_edges.items():
        tol = scale_tolerance * max(1.0, abs(ub))
        if explained[e] < lb - tol or explained[e] > ub + tol:
            discordant += 1
    return discordant


def compute_discordance_bounds(
    G: nx.DiGraph,
    flow_attr: str,
    discordance_tolerance: float = 0.1,
    weight_type: type = float,
    subsequence_constraints: list = None,
    additional_starts: list = None,
    additional_ends: list = None,
    min_weight: float = None,
    solver_options: dict = None,
    time_limit: float = float("inf"),
    use_exact_constraint_paths: bool = True,
    max_constraint_path_variables: int = 200000,
) -> dict:
    """
    The lower bound on the number of discordant nodes over all k, and an attainable value with a witness solution
    (see the module docstring). Returns a dict with keys `lower`, `upper`, `certified` (`lower == upper`),
    `witness` (`{"paths": [...], "weights": [...]}` in the original nodes, or `None`), `stage` (which formulation
    certified it), `time`, `status`.
    """
    start = time.perf_counter()
    if min_weight is None:
        # as kMinDiscordantNodes (AbstractPathModelDAG._get_subpath_constraints_min_weight)
        from flowpaths.abstractpathmodeldag import AbstractPathModelDAG
        min_weight = 1 if weight_type == int else AbstractPathModelDAG.subpath_constraints_min_weight_tolerance_factor * \
            (solver_options or {}).get("tolerance", sw.SolverWrapper.tolerance)
    constraints_nodes = subsequence_constraints or []
    ne, stG, constraints = _build_graph(G, flow_attr, constraints_nodes, additional_starts, additional_ends)
    ignored = set(ne.edges_to_ignore) | set(stG.source_sink_edges)
    flow_edges = {}
    flows = {}
    for (u, v, data) in stG.edges(data=True):
        if (u, v) in ignored or flow_attr not in data:
            continue
        flows[(u, v)] = float(data[flow_attr])
        flow_edges[(u, v)] = _thresholds(data[flow_attr], discordance_tolerance, weight_type)
    max_flow = max(flows.values()) if flows else 0.0
    result = {"lower": 0, "upper": None, "certified": False, "witness": None, "stage": None, "status": None,
              "n_flow_edges": len(flow_edges), "n_constraints": len(constraints)}

    def remaining():
        return max(0.0, time_limit - (time.perf_counter() - start))

    def finish():
        result["time"] = time.perf_counter() - start
        return result

    def make_witness(x_values, concordant, constraint_paths):
        """The witness solution: x0 (minimal, with margins), the constraint paths with weight m, zero-weight cover."""
        q = {}
        for path in constraint_paths:
            for e in zip(path[:-1], path[1:]):
                q[e] = q.get(e, 0) + 1
        if weight_type == int:
            margins = {}
        else:
            margins = {e: min(1e-6 * max(1.0, flow_edges[e][1]), (flow_edges[e][1] - flow_edges[e][0]) / 4)
                       for e in concordant}
        status, _, x0, _ = _solve_flow_milp(stG, flow_edges, constraints, min_weight, weight_type, solver_options,
                                            remaining(), fixed_concordant=concordant, margins=margins,
                                            constraint_paths_count=q)
        if x0 is None:
            return None
        paths, weights = _decompose(stG, x0)
        # lowering a weight above the maximum flow value to it does not change the concordant nodes (see
        # kMinDiscordantNodes._encode_discordance_decomposition)
        if weight_type == int:
            weights = [int(round(w)) for w in weights]
            keep = [i for i, w in enumerate(weights) if w > 0]
            paths, weights = [paths[i] for i in keep], [weights[i] for i in keep]
        weights = [min(w, max_flow) if max_flow > 0 else w for w in weights]
        paths = paths + [list(p) for p in constraint_paths]
        weights = weights + [min_weight] * len(constraint_paths)
        covered = set(e for p in paths for e in zip(p[:-1], p[1:]))
        zero_paths = _cover_remaining_edges(stG, covered)
        paths += zero_paths
        weights += [0 if weight_type == int else 0.0] * len(zero_paths)
        value = _evaluate(stG, flow_edges, paths, weights)
        condensed = ne.get_condensed_paths([p[1:-1] for p in paths])
        return value, {"paths": condensed, "weights": weights, "_paths_internal_st": paths}

    # Stage 1: the flow MILP without the constraints (a lower bound; exact without constraints)
    status, objective, x_values, zy = _solve_flow_milp(stG, flow_edges, constraints, min_weight, weight_type,
                                                       solver_options, remaining())
    result["status"] = status
    if x_values is None:
        return finish()
    z_values = zy[0]
    concordant = {e for e in flow_edges if z_values[e] < 0.5}
    lower = int(round(objective)) if status == "kOptimal" else 0
    result["lower"] = lower
    # The constraint paths: through the constraint edges, avoiding the concordant edges of interval [0, 0]
    avoid = {e: 10 ** 6 for e in concordant if flow_edges[e][1] <= 0}
    constraint_paths = []
    for constraint in constraints:
        path = _constraint_path(stG, constraint, avoid)
        if path is None:
            result["status"] = "constraint without path"
            return finish()
        constraint_paths.append(path)
    witness = make_witness(x_values, concordant, constraint_paths)
    if witness is not None:
        result["upper"], result["witness"] = witness
        result["stage"] = "flow"
        if status == "kOptimal" and result["upper"] == lower:
            result["certified"] = True
            return finish()
    if not constraints or not use_exact_constraint_paths:
        return finish()
    if len(constraints) * stG.number_of_edges() > max_constraint_path_variables:
        result["stage_constraint_paths"] = "skipped (size)"
        return finish()

    # Stage 2: one path per constraint (a stronger lower bound, and a constructive value)
    status2, objective2, x2, zy2 = _solve_flow_milp(stG, flow_edges, constraints, min_weight, weight_type,
                                                    solver_options, remaining(), constraint_mode="relax")
    if status2 == "kOptimal" and objective2 is not None:
        result["lower"] = max(result["lower"], int(round(objective2)))
    status3, objective3, x3, zy3 = _solve_flow_milp(stG, flow_edges, constraints, min_weight, weight_type,
                                                    solver_options, remaining(), constraint_mode="construct")
    if x3 is not None:
        z3, y3 = zy3
        concordant3 = {e for e in flow_edges if z3[e] < 0.5}
        paths3 = []
        for j in range(len(constraints)):
            used = {e for e, val in y3[j].items() if val > 0.5}
            # the path of y_j, from the source
            path, v = [stG.source], stG.source
            while v != stG.sink:
                nxt = next((w for w in stG.successors(v) if (v, w) in used), None)
                if nxt is None:
                    break
                path.append(nxt)
                v = nxt
            paths3.append(path if v == stG.sink else constraint_paths[j])
        witness3 = make_witness(x3, concordant3, paths3)
        if witness3 is not None and (result["upper"] is None or witness3[0] < result["upper"]):
            result["upper"], result["witness"] = witness3
            result["stage"] = "constraint paths"
    # (every value of result["lower"] comes from a formulation solved to optimality, so it is a valid lower bound)
    result["certified"] = result["upper"] is not None and result["upper"] == result["lower"]
    return finish()

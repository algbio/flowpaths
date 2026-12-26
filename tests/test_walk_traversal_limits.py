"""
The number of traversals of an edge by a walk, in the models with cycles that minimize an error. It was limited to the largest
flow value reachable from and to the edge. If cycles share a node or an edge, then this excluded the optimal solutions:
the traversals needed by several cycles add up. The limits are now proven (flowpaths/utils/walkmultiplicity.py).

Checked against brute force over all walks for k = 1, and for k = 2, 3 against optima computed with an independent CP-SAT model with
much larger limits (scripts/fix_041/fuzz_limits.py of the workspace of the paper).
"""
import itertools
import random

import networkx as nx
import numpy as np
import pytest

import flowpaths as fp
from flowpaths.utils import walkmultiplicity

SOLVERS = ["highs", "gurobi"]


def options(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 60}


def graph(edges):
    G = nx.DiGraph()
    for (u, v, flow) in edges:
        G.add_edge(u, v, flow=flow)
    return G


def two_cycles_sharing_an_edge():
    # The cycles c d a and c d b share (c, d), and must both be used 3 times
    return graph([("s", "c", 1), ("c", "d", 3), ("d", "a", 3), ("a", "c", 3), ("d", "b", 3), ("b", "c", 3), ("d", "t", 1)])


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
def test_cycles_sharing_an_edge(weight_type, solver):
    model = fp.kLeastAbsErrorsCycles(two_cycles_sharing_an_edge(), "flow", k=1, weight_type=weight_type, solver_options=options(solver))
    assert model.solve() and model.is_valid_solution()
    # (8 before)
    assert model.get_objective_value() == pytest.approx(4, abs=1e-4)


@pytest.mark.parametrize("solver", SOLVERS)
def test_cycles_sharing_a_node_discordant_nodes(solver):
    G = nx.DiGraph([("s", "c"), ("c", "a"), ("a", "c"), ("c", "b"), ("b", "c"), ("c", "t")])
    nx.set_node_attributes(G, dict(s=1, t=1, a=3, b=3, c=3), "flow")
    model = fp.kMinDiscordantNodesCycles(G, "flow", k=1, weight_type=int, discordance_tolerance=0.0, solver_options=options(solver))
    assert model.solve() and model.is_valid_solution()
    # only c is discordant (2 nodes before)
    assert model.get_objective_value() == 1


@pytest.mark.parametrize("solver", SOLVERS)
def test_discordant_nodes_feasible_with_small_flow_values(solver):
    # One walk must use the edges (a, c) and (b, c), so traverse c 3 times; it was limited to 2 traversals (infeasible)
    G = nx.DiGraph([("s", "c"), ("c", "a"), ("a", "c"), ("c", "b"), ("b", "c"), ("c", "t")])
    nx.set_node_attributes(G, 1, "flow")
    model = fp.kMinDiscordantNodesCycles(G, "flow", k=1, weight_type=int, discordance_tolerance=0.0, solver_options=options(solver))
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 1


@pytest.mark.parametrize("solver", SOLVERS)
def test_walk_used_for_its_slack(solver):
    # Two walks of weight 5 explain the edges of flow value 5, and 10 instead of 1 on (c, d). The optimum is a third walk of weight 0
    # and slack 1, which goes 9 times around the cycle. It was limited to 5 traversals: slack 2.
    G = graph([("s1", "c", 5), ("s2", "c", 5), ("c", "d", 1), ("d", "c", 1), ("d", "t1", 5), ("d", "t2", 5)])
    model = fp.kMinPathErrorCycles(G, "flow", k=3, weight_type=int, solver_options=options(solver))
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 1


# ------------------------------------------------------------------ brute force, k = 1
MAX_TURNS = 9


def random_graph(seed):
    """A small graph from s to t with 2 or 3 simple cycles, all sharing nodes or edges with other cycles or with a path."""
    rnd = random.Random(seed)
    while True:
        inner = [f"v{i}" for i in range(rnd.randint(2, 4))]
        G = nx.DiGraph([("s", rnd.choice(inner)), (rnd.choice(inner), "t")])
        for _ in range(rnd.randint(len(inner), len(inner) + 3)):
            u, v = rnd.choice(inner), rnd.choice(inner)
            if u != v or rnd.random() < 0.3:
                G.add_edge(u, v)
        if all(nx.has_path(G, "s", v) and nx.has_path(G, v, "t") for v in G) and 2 <= len(list(nx.simple_cycles(G))) <= 3:
            break
    for (u, v) in G.edges():
        G.edges[u, v]["flow"] = rnd.choice([0, 1, 1, 2, 3])
    for v in G:
        G.nodes[v]["flow"] = rnd.choice([0, 1, 1, 2, 3])
    return G


def all_traversals(G, edges):
    """The numbers of traversals of the edges by all the walks from s to t with at most MAX_TURNS turns of every simple cycle, as the rows of a matrix."""
    index = {e: i for i, e in enumerate(edges)}
    cycles = [[(c[i], c[(i + 1) % len(c)]) for i in range(len(c))] for c in nx.simple_cycles(G)]
    rows = []
    for path in nx.all_simple_paths(G, "s", "t"):
        for used in itertools.product([0, 1], repeat=len(cycles)):
            H = nx.DiGraph(list(zip(path, path[1:])) + [e for c, z in zip(cycles, used) if z for e in c])
            if not nx.is_weakly_connected(H):
                continue
            turns = np.array(list(itertools.product(*[range(1, MAX_TURNS + 1) if z else [0] for z in used])))
            matrix = np.zeros((len(cycles), len(edges)), dtype=int)
            for i, c in enumerate(cycles):
                for e in c:
                    matrix[i, index[e]] += 1
            x = turns @ matrix
            for e in zip(path, path[1:]):
                x[:, index[e]] += 1
            rows.append(x)
    return np.concatenate(rows)


def brute_force(G, model_class):
    edges = list(G.edges())
    x = all_traversals(G, edges)
    flow = np.array([G.edges[e]["flow"] for e in edges])
    if model_class is fp.kMinDiscordantNodesCycles:
        x = x[(x > 0).all(axis=1)]
        nodes = [v for v in G if v != "s"]
        x = np.stack([x[:, [i for i, e in enumerate(edges) if e[1] == v]].sum(axis=1) for v in nodes] + [np.ones(len(x), dtype=int)], axis=1)
        flow = np.array([G.nodes[v]["flow"] for v in nodes + ["s"]])
    best = np.inf
    for weight in range(0, 4):
        errors = np.abs(flow - weight * x)
        if model_class is fp.kLeastAbsErrorsCycles:
            values = errors.sum(axis=1)
        elif model_class is fp.kLeastSquaresCycles:
            values = (errors ** 2).sum(axis=1)
        elif model_class is fp.kMinDiscordantNodesCycles:
            values = (errors > 0).sum(axis=1)
        else:
            values = np.where(x > 0, np.ceil(errors / np.maximum(x, 1)), np.where(errors > 0, np.inf, 0)).max(axis=1)
        best = min([best, *values])
    return best


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("model_class", [fp.kLeastAbsErrorsCycles, fp.kLeastSquaresCycles, fp.kMinPathErrorCycles, fp.kMinDiscordantNodesCycles])
def test_against_brute_force(model_class, seed, solver):
    G = random_graph(seed)
    expected = brute_force(G, model_class)
    arguments = dict(discordance_tolerance=0.0) if model_class is fp.kMinDiscordantNodesCycles else {}
    model = model_class(G, "flow", k=1, weight_type=int, solver_options=options(solver), **arguments)
    assert model.solve() == np.isfinite(expected)
    if not np.isfinite(expected):
        return
    assert model.is_valid_solution()
    if model_class is fp.kLeastSquaresCycles and solver == "highs":
        # the piecewise-linear approximation from below
        assert model.solve_statistics["pwl_objective_value"] <= expected + 1e-4 <= model.get_objective_value() + 2e-4
    else:
        assert model.get_objective_value() == pytest.approx(expected, abs=1e-4)


# (model, edges with their flow values, arguments, optimum); before, the objective value was larger, or the model infeasible
CP_SAT_OPTIMA = [
    (fp.kLeastAbsErrorsCycles,  # 3 before
     [("s", "v1", 0), ("s", "v0", 1), ("v1", "v0", 2), ("v1", "t", 0), ("v0", "v3", 1), ("v3", "v1", 2), ("v3", "t", 1)],
     dict(k=1, elements_to_ignore=[("v1", "t")], additional_starts=["v0"]), 2),
    (fp.kLeastAbsErrorsCycles,  # 4.5 before
     [("s", "v0", 3), ("v0", "v1", 3), ("v1", "v0", 10), ("v1", "t", 1)],
     dict(k=2, additional_edges=[("v0", "v0")], additional_edges_lambda=2,
          error_scaling={("s", "v0"): 0, ("v0", "v1"): 0.5, ("v1", "v0"): 1, ("v1", "t"): 0.5}), 4),
    (fp.kLeastSquaresCycles,  # infeasible before
     [("s", "v0", 1), ("s", "v2", 1), ("v0", "v2", 1), ("v0", "t", 1), ("v2", "v1", 1), ("v1", "t", 1), ("v1", "v0", 0)],
     dict(k=2, subset_constraints=[[("v1", "t"), ("v1", "v0")]], additional_edges=[("v2", "v0")], additional_edges_lambda=1), 2),
    (fp.kMinPathErrorCycles,  # 2 before
     [("s", "v0", 1), ("s", "v1", 1), ("v0", "v1", 0), ("v0", "t", 0), ("v1", "v0", 1)],
     dict(k=3, subset_constraints=[[("v0", "v1"), ("v0", "t")]]), 1),
]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("model_class, edges, arguments, optimum", CP_SAT_OPTIMA)
def test_against_cp_sat(model_class, edges, arguments, optimum, solver):
    model = model_class(graph(edges), "flow", weight_type=int, solver_options=options(solver), **arguments)
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == pytest.approx(optimum, abs=1e-4)


@pytest.mark.parametrize("seed", range(0, 25, 2))
@pytest.mark.parametrize("model_class", [fp.kLeastAbsErrorsCycles, fp.kLeastSquaresCycles])
def test_float_weights_are_at_least_as_good(model_class, seed):
    G = random_graph(seed)
    values = []
    for weight_type in (int, float):
        model = model_class(G, "flow", k=2, weight_type=weight_type, solver_options=options("gurobi"))
        values.append(model.get_objective_value() if model.solve() else np.inf)
    assert values[1] <= values[0] + 1e-4


# ------------------------------------------------------------------ the limits
@pytest.mark.parametrize("seed", range(40))
def test_directed_cut_bounds(seed):
    # D(e) against all the directed cuts
    rnd = random.Random(seed)
    nodes = range(rnd.randint(2, 6))
    values = {(a, b): rnd.randint(0, 9) for a in nodes for b in nodes if rnd.random() < 0.4}
    halved, summed = walkmultiplicity._directed_cut_bounds(list(values), values)
    for (u, v) in values:
        if u == v:
            continue
        largest = 0
        for side in itertools.product([0, 1], repeat=len(nodes)):
            if side[u] and not side[v]:
                largest = max(largest, sum(x for (a, b), x in values.items() if side[b] and not side[a]))
        assert largest <= halved[u, v] + 1e-9 and halved[u, v] <= summed[u, v] + 1e-9


@pytest.mark.parametrize("model_class", [fp.kLeastAbsErrorsCycles, fp.kLeastSquaresCycles, fp.kMinPathErrorCycles, fp.kMinDiscordantNodesCycles])
def test_products_are_linear_in_the_flow_values(model_class):
    # (coefficients quadratic in the flow values made the answers of the solvers wrong; kMinPathErrorCycles still has them for
    # k > 1, on the edges where a walk can be needed for its slack)
    F, k = 10 ** 4, 1 if model_class is fp.kMinPathErrorCycles else 2
    G = two_cycles_sharing_an_edge()
    for (u, v) in G.edges():
        G.edges[u, v]["flow"] *= F
    for v in G:
        G.nodes[v]["flow"] = 3 * F
    model = model_class(G, "flow", k=k, weight_type=int, solver_options=options("highs"))
    names, uppers = model.solver.get_all_variable_names(), model.solver.solver.getLp().col_upper_
    products = [ub for name, ub in zip(names, uppers) if name.startswith("pi")]
    assert len(products) > 0 and max(products) <= 3 * F * 20


def test_exact_decompositions_keep_their_limits():
    G = graph([("s", "c", 1), ("c", "d", 7), ("d", "a", 3), ("a", "c", 3), ("d", "b", 3), ("b", "c", 3), ("d", "t", 1)])
    model = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=int, solver_options=options("highs"))
    assert all(model.edge_upper_bounds[e] == G.edges[e]["flow"] for e in G.edges())
    assert model.solve() and model.is_valid_solution()

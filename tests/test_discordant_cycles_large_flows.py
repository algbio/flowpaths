"""
kMinDiscordantNodesCycles with flow values around 1000: the products (walk weight) x (traversals of an edge) were bounded
by k * F^2 only, and with coefficients of this size Gurobi (13.0.3) returned wrong optima, "proven" by its bound (2 or 3
instead of 1 on the first graph below; the true optimum satisfies all its constraints exactly), and HiGHS could accept a
concordant node several units outside of its interval. The products now have a bound that is linear in F (see
_get_explained_flow_bounds()). Checked on planted solutions with large flow values, and against brute force on small
graphs with F large enough for the new bound to be active.
"""
import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp

from test_contraction import gurobi_available

needs_gurobi = pytest.mark.skipif(not gurobi_available(), reason="needs Gurobi")
SOLVERS = ["highs", pytest.param("gurobi", marks=needs_gurobi)]


def solve(G, k, tolerance, solver, options=None, **solver_options):
    model = fp.kMinDiscordantNodesCycles(
        G, "flow", k=k, weight_type=int, discordance_tolerance=tolerance, optimization_options=options,
        solver_options={"external_solver": solver, "threads": 1, **solver_options})
    model.solve()
    if not model.is_solved():
        return model, None
    # The objective is that of the returned walks, computed from the graph
    solution = model.get_solution(remove_empty_walks=False)
    explained = {v: sum(w * walk.count(v) for walk, w in zip(solution["walks"], solution["weights"])) for v in G}
    assert {e for walk in solution["walks"] for e in zip(walk, walk[1:])} == set(G.edges())
    discordant = sum(not (1 - tolerance) * f - 1e-6 <= explained[v] <= (1 + tolerance) * f + 1e-6 for v, f in G.nodes(data="flow"))
    assert model.get_objective_value() == discordant and model.is_valid_solution()
    return model, discordant


def six_nodes():
    G = nx.DiGraph([("s", "v0"), ("s", "v2"), ("s", "v3"), ("v0", "v2"), ("v0", "t"), ("v2", "v1"), ("v1", "v3"), ("v1", "v2"),
                    ("v1", "t"), ("v3", "v0"), ("v3", "t")])
    for v, f in {"s": 1999, "v0": 1748, "v2": 963, "v1": 963, "v3": 1297, "t": 1498}.items():
        G.nodes[v]["flow"] = f
    return G


@needs_gurobi
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("presolve", [-1, 0])
@pytest.mark.parametrize("safety", [True, False])
def test_gurobi_does_not_lose_the_optimum(safety, presolve, seed):
    _, value = solve(six_nodes(), 3, 0.0, "gurobi", {"optimize_with_safe_sequences": safety},
                     gurobi_params={"Presolve": presolve, "Seed": seed})
    assert value == 1


@pytest.mark.parametrize("seed", [30, 34, 45, 47, 51, 64])
@pytest.mark.parametrize("solver", SOLVERS)
def test_planted_solution(seed, solver):
    # The flow of 2 walks with some perturbed nodes: at most these nodes are discordant
    rnd = random.Random(seed)
    inner, G, flow = ["a", "b", "c"], nx.DiGraph(), {}
    for _ in range(2):
        walk = ["s"] + [rnd.choice(inner) for _ in range(6)] + ["t"]
        walk = [v for i, v in enumerate(walk) if v != walk[i - 1]]
        weight = rnd.randint(1, 1000)
        nx.add_path(G, walk)
        for v in walk:
            flow[v] = flow.get(v, 0) + weight
    perturbed = rnd.sample(sorted(flow), 1)
    for v in G:
        G.nodes[v]["flow"] = flow[v] + (rnd.randint(1, 1000) if v in perturbed else 0)
    _, value = solve(G, 2, 0.0, solver)
    assert value is not None and value <= 1


def count_vectors(G, bounds):
    """The numbers of traversals of the nodes, and the used edges, of all s-t walks within the traversal bounds."""
    node_bound = {v: bounds[(v + ".0", v + ".1")] for v in G}
    edge_bound = {(u, v): bounds[(u + ".1", v + ".0")] for u, v in G.edges()}
    edges = sorted(G.edges())
    start = ("s", tuple(int(v == "s") for v in G), (0,) * len(edges))
    seen, stack, nodes = {start}, [start], list(G)
    while stack:
        u, counts, used = stack.pop()
        for v in G.successors(u):
            i, j = nodes.index(v), edges.index((u, v))
            if counts[i] < node_bound[v] and used[j] < edge_bound[(u, v)]:
                state = (v, counts[:i] + (counts[i] + 1,) + counts[i + 1:], used[:j] + (used[j] + 1,) + used[j + 1:])
                if state not in seen:
                    seen.add(state)
                    stack.append(state)
    return {(counts, frozenset(e for e, x in zip(edges, used) if x)) for u, counts, used in seen if u == "t"}


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("solver", SOLVERS)
def test_bounds_against_brute_force(seed, solver):
    rnd = random.Random(seed)
    G = nx.DiGraph([("s", "a"), ("a", "b"), ("b", "a"), (rnd.choice("ab"), "t")])
    if rnd.random() < 0.3:
        G.add_edge("s", "b")
    top = rnd.randint(6, 9)
    for v in G:
        G.nodes[v]["flow"] = rnd.randint(1, top // 2) if v in "st" else rnd.randint(1, top)
    k, tolerance = 2 if G.has_edge("s", "b") else rnd.randint(1, 2), rnd.choice([0, 0.25])
    model, value = solve(G, k, tolerance, solver)
    W = model.path_weights_ub
    product_bounds, _ = model._get_explained_flow_bounds()
    # (the bound is active on some edge if the flow values are large enough)
    assert W < 7 or any(product_bounds[e] < model.edge_upper_bounds[e] * W for e in product_bounds)
    walks = count_vectors(G, model.edge_upper_bounds)
    flows, best = [f for _, f in G.nodes(data="flow")], None
    explained = {(tuple(w * c for c in counts), used) for counts, used in walks for w in range(W + 1)}
    for chosen in itertools.combinations_with_replacement(explained, k):
        if frozenset().union(*(used for _, used in chosen)) == set(G.edges()):
            total = [sum(x) for x in zip(*(x for x, _ in chosen))]
            objective = sum(not (1 - tolerance) * f - 1e-6 <= x <= (1 + tolerance) * f + 1e-6 for f, x in zip(flows, total))
            best = objective if best is None else min(best, objective)
    assert value == best

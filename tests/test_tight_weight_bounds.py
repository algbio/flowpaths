"""
Tests for the optimization `optimize_with_tight_weight_bounds` (default on): the models with path (walk) weights bound
them by the maximum flow value of an edge that is not ignored, instead of k times it (or (1 + discordance_tolerance)
times it, for the discordant nodes). kFlowDecomp and kFlowDecompCycles also bound pi(u,v,i) <= f(u,v) * x(u,v,i).

The optimum must be the same with and without this optimization, also with subpath (subset) constraints, ignored edges,
error scaling and additional edges.
"""

import random
import networkx as nx
import pytest
import flowpaths as fp

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
OFF = {"optimize_with_tight_weight_bounds": False}
# (the exact small-k loss DP would answer kLeastAbsErrors with k <= 2 without the weight bounds)
NO_DP = {"optimize_with_smallk_loss_dp": False}


def planted_dag(seed: int, noise: bool):
    """A DAG that is the union of 2-3 random weighted paths from 0 to n-1 (with edge and node flows), and a subpath of one of them."""
    rnd = random.Random(seed)
    n = rnd.randint(5, 8)
    G = nx.DiGraph()
    G.graph["id"] = f"planted_dag_{seed}"
    paths = []
    for _ in range(rnd.randint(2, 3)):
        path = [0] + sorted(rnd.sample(range(1, n - 1), rnd.randint(1, n - 2))) + [n - 1]
        weight = rnd.randint(1, 9)
        paths.append(path)
        for u, v in zip(path[:-1], path[1:]):
            G.add_edge(str(u), str(v))
            G[str(u)][str(v)]["flow"] = G[str(u)][str(v)].get("flow", 0) + weight
        for v in path:
            G.nodes[str(v)]["flow"] = G.nodes[str(v)].get("flow", 0) + weight
    if noise:
        for u, v in G.edges():
            G[u][v]["flow"] = max(0, G[u][v]["flow"] + rnd.choice([-2, -1, 0, 0, 1, 3]))
        for v in G.nodes():
            G.nodes[v]["flow"] = max(0, G.nodes[v]["flow"] + rnd.choice([-2, -1, 0, 0, 1, 3]))
    path = rnd.choice(paths)
    start = rnd.randint(0, len(path) - 2)
    subpath = [(str(u), str(v)) for u, v in zip(path[start:start + 3], path[start + 1:start + 3])]
    return G, subpath


def planted_cyclic(seed: int, noise: bool):
    """A graph that is the union of 1-2 random weighted walks from 0 to n-1, some going around cycles, and a subset of the edges of one walk."""
    rnd = random.Random(seed)
    n = rnd.randint(4, 6)
    G = nx.DiGraph()
    G.graph["id"] = f"planted_cyclic_{seed}"
    back_edges = [(j, i) for j in range(1, n - 1) for i in range(1, j + 1) if rnd.random() < 0.3] or [(n - 2, 1)]
    walks = []
    for _ in range(rnd.randint(1, 2)):
        weight = rnd.randint(1, 9)
        walk, v, steps = [0], 0, 0
        while v != n - 1:
            back = [e for e in back_edges if e[0] == v]
            if back and rnd.random() < 0.4 and steps < 12:
                v = rnd.choice(back)[1]
            else:
                v = rnd.randint(v + 1, n - 1) if v < n - 1 else v
            walk.append(v)
            steps += 1
        walks.append(walk)
        for u, v in zip(walk[:-1], walk[1:]):
            G.add_edge(str(u), str(v))
            G[str(u)][str(v)]["flow"] = G[str(u)][str(v)].get("flow", 0) + weight
    if noise:
        for u, v in G.edges():
            G[u][v]["flow"] = max(0, G[u][v]["flow"] + rnd.choice([-2, -1, 0, 0, 1, 3]))
    walk = rnd.choice(walks)
    subset = list({(str(u), str(v)) for u, v in zip(walk[:-1], walk[1:])})[:2]
    return G, subset


def solved_objective(model):
    model.solve()
    if not model.is_solved():
        return None
    assert model.is_valid_solution()
    return model.get_objective_value()


def assert_same_optimum(make_model):
    """make_model(optimization_options) creates a model; the optimum must not depend on optimize_with_tight_weight_bounds."""
    tight, loose = make_model(dict(NO_DP)), make_model({**OFF, **NO_DP})
    # (with float weights and discordance tolerance 0, the tight bound of the discordant nodes is the maximum flow plus
    # (|E| + 1) * 1e-6, and the loose one is the maximum flow)
    assert tight.path_weights_ub <= loose.path_weights_ub + 1e-3
    tight_objective, loose_objective = solved_objective(tight), solved_objective(loose)
    assert (tight_objective is None) == (loose_objective is None)
    if tight_objective is not None:
        assert tight_objective == pytest.approx(loose_objective, abs=1e-4)
    return tight_objective


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("model_type", [fp.kLeastAbsErrors, fp.kMinPathError])
@pytest.mark.parametrize("variant", ["plain", "subpath", "ignored_scaled_additional"])
def test_error_models_dag(model_type, weight_type, seed, variant):
    G, subpath = planted_dag(seed, noise=True)
    kwargs = {}
    if variant == "subpath":
        kwargs["subpath_constraints"] = [subpath]
    elif variant == "ignored_scaled_additional":
        edges = sorted(G.edges())
        kwargs["elements_to_ignore"] = [edges[seed % len(edges)]]
        kwargs["error_scaling"] = {edges[(seed + 1) % len(edges)]: 0.5}
        order = list(nx.topological_sort(G))
        kwargs["additional_edges"] = [(u, v) for i, u in enumerate(order) for v in order[i + 1:] if not G.has_edge(u, v)][:1]
    for k in [1, 2, 3]:
        assert_same_optimum(lambda options: model_type(
            G, flow_attr="flow", k=k, weight_type=weight_type, optimization_options=options, solver_options=SOLVER_OPTIONS, **kwargs,
        ))


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("model_type", [fp.kLeastAbsErrorsCycles, fp.kMinPathErrorCycles])
@pytest.mark.parametrize("subset", [False, True])
def test_error_models_cyclic(model_type, weight_type, seed, subset):
    G, subset_constraint = planted_cyclic(seed, noise=True)
    kwargs = {"subset_constraints": [subset_constraint]} if subset else {}
    for k in [1, 2]:
        assert_same_optimum(lambda options: model_type(
            G, flow_attr="flow", k=k, weight_type=weight_type, optimization_options=options, solver_options=SOLVER_OPTIONS, **kwargs,
        ))


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("model_type", [fp.kMinDiscordantNodes, fp.kMinDiscordantNodesCycles])
def test_discordant_nodes(model_type, weight_type, seed):
    G, _ = planted_dag(seed, noise=True)
    for tolerance in [0, 0.1]:
        for k in [2, 3]:
            assert_same_optimum(lambda options: model_type(
                G, flow_attr="flow", k=k, weight_type=weight_type, discordance_tolerance=tolerance,
                optimization_options=options, solver_options=SOLVER_OPTIONS,
            ))


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("subpath", [False, True])
def test_flow_decomposition(seed, subpath):
    G, subpath_constraint = planted_dag(seed, noise=False)
    kwargs = {"subpath_constraints": [subpath_constraint]} if subpath else {}
    num_paths = {}
    for name, options in [("tight", {}), ("loose", dict(OFF))]:
        options["optimize_with_greedy"] = False
        model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=options, solver_options=SOLVER_OPTIONS, **kwargs)
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        num_paths[name] = len(model.get_solution()["paths"])
    assert num_paths["tight"] == num_paths["loose"]

    # kFlowDecomp for k = the minimum number of paths (feasible) and one less (infeasible)
    k = num_paths["tight"]
    for options in [{}, dict(OFF)]:
        model = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, optimization_options={**options, "optimize_with_greedy": False}, solver_options=SOLVER_OPTIONS, **kwargs)
        assert model.solve()
        assert model.is_valid_solution()
        if k > 1:
            model = fp.kFlowDecomp(G, flow_attr="flow", k=k - 1, weight_type=int, optimization_options={**options, "optimize_with_greedy": False}, solver_options=SOLVER_OPTIONS, **kwargs)
            assert not model.solve()


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("weight_type", [int, float])
def test_flow_decomposition_cycles(seed, weight_type):
    G, _ = planted_cyclic(seed, noise=False)
    num_walks = {}
    for name, options in [("tight", {}), ("loose", dict(OFF))]:
        model = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=weight_type, optimization_options=options, solver_options=SOLVER_OPTIONS)
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        num_walks[name] = len(model.get_solution()["walks"])
    assert num_walks["tight"] == num_walks["loose"]


def test_bounds():
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=7)
    G.add_edge("a", "t", flow=5)
    G.add_edge("s", "t", flow=2)
    for model_type in [fp.kLeastAbsErrors, fp.kMinPathError, fp.kLeastAbsErrorsCycles, fp.kMinPathErrorCycles]:
        model = model_type(G, flow_attr="flow", k=3, weight_type=int)
        assert model.path_weights_ub == 7
        assert "optimize_with_tight_weight_bounds" in model.solve_statistics["optimizations_applied"]
        model = model_type(G, flow_attr="flow", k=3, weight_type=int, optimization_options=OFF)
        assert model.path_weights_ub == 21
        assert "optimize_with_tight_weight_bounds" not in model.solve_statistics["optimizations_applied"]
    # A path covering a subpath constraint must have weight at least subpath_constraints_min_weight
    model = fp.kLeastAbsErrors(G, flow_attr="flow", k=3, weight_type=int, subpath_constraints=[[("s", "a")]], subpath_constraints_min_weight=10)
    assert model.path_weights_ub == 10
    # Node-weighted graphs (nodes s, a, t of flows 9, 7, 9)
    H = nx.DiGraph()
    H.add_node("s", flow=9)
    H.add_node("a", flow=7)
    H.add_node("t", flow=9)
    H.add_edge("s", "a")
    H.add_edge("a", "t")
    H.add_edge("s", "t")
    for model_type in [fp.kMinDiscordantNodes, fp.kMinDiscordantNodesCycles]:
        assert model_type(H, flow_attr="flow", k=2, weight_type=int, discordance_tolerance=0.5).path_weights_ub == 9
        assert model_type(H, flow_attr="flow", k=2, weight_type=int, discordance_tolerance=0.5, optimization_options=OFF).path_weights_ub == 14


def test_int_weights_fractional_flows():
    # With int weights, the bound is the maximum flow rounded up
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=5.5)
    G.add_edge("a", "b", flow=5.5)
    G.add_edge("b", "t", flow=5.9)
    for model_type in [fp.kLeastAbsErrors, fp.kMinPathError]:
        model = model_type(G, flow_attr="flow", k=2, weight_type=int, solver_options=SOLVER_OPTIONS)
        assert model.path_weights_ub == 6
        model = model_type(G, flow_attr="flow", k=2, weight_type=float, solver_options=SOLVER_OPTIONS)
        assert model.path_weights_ub == 5.9


def test_kflowdecomp_product_bound():
    # pi(u,v,i) <= f(u,v) * x(u,v,i) for the edges that are not ignored
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=7)
    G.add_edge("a", "t", flow=5)
    G.add_edge("a", "b", flow=2)
    G.add_edge("b", "t", flow=2)
    # without unitig contraction, so that the model edges are the edges of G
    nc = {"optimize_with_unitig_contraction": False}
    model = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int, optimization_options={"optimize_with_greedy": False, **nc})
    assert model.pi_ubs[("a", "b", 0)] == 2
    assert model.pi_ubs[("s", "a", 1)] == 7
    assert model.solve()
    assert sorted(model.get_solution()["weights"]) == [2, 5]
    model = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int, optimization_options={"optimize_with_greedy": False, **OFF, **nc})
    assert model.pi_ubs[("a", "b", 0)] == 7

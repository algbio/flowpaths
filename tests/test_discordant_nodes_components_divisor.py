"""
MinPathsMinDiscordantNodes(Cycles) with several weakly connected components and flow_values_divisor: the flow values of
the components were divided (and rounded) twice. A graph with several components must have the solutions of its components.
"""
import random

import networkx as nx
import pytest

import flowpaths as fp

MODELS = [fp.MinPathsMinDiscordantNodes, fp.MinPathsMinDiscordantNodesCycles]


def solve(model_class, G, **arguments):
    model = model_class(G, "flow", solver_options={"threads": 1}, **arguments)
    assert model.solve() and model.is_valid_solution()
    solution = model.get_solution()
    sequences = solution["paths"] if "paths" in solution else solution["walks"]
    return model.get_objective_value(), sorted(zip(map(tuple, sequences), solution["weights"]))


def chain(prefix, flow):
    G = nx.DiGraph([(prefix + "a", prefix + "b"), (prefix + "b", prefix + "c")])
    nx.set_node_attributes(G, flow, "flow")
    return G


@pytest.mark.parametrize("model_class", MODELS)
@pytest.mark.parametrize("weight_type", [int, float])
def test_two_chains(model_class, weight_type):
    # 470 / 10 = 47, but 47 / 10 was rounded to 5: weights 500, and 6 discordant nodes
    G = nx.union(chain("x", 470), chain("y", 470))
    objective, paths = solve(model_class, G, weight_type=weight_type, flow_values_divisor=10, discordance_tolerance=0.02)
    assert objective == 0
    assert [path for path, _ in paths] == [("xa", "xb", "xc"), ("ya", "yb", "yc")]
    assert all(abs(weight - 470) <= 0.02 * 470 + 1e-3 for _, weight in paths)


def random_component(rnd, prefix, cyclic):
    nodes = [f"{prefix}{i}" for i in range(rnd.randint(3, 4))]
    G = nx.DiGraph()
    nx.add_path(G, nodes)
    for _ in range(rnd.randint(0, 2)):
        u, v = sorted(rnd.sample(nodes, 2))
        G.add_edge(u, v)
    if cyclic and len(nodes) == 4:
        G.add_edge(nodes[2], nodes[1])
    for v in nodes:
        G.nodes[v]["flow"] = rnd.randint(1, 900)
    return G


@pytest.mark.parametrize("model_class", MODELS)
@pytest.mark.parametrize("round_flow_values_to_int", [True, False])
@pytest.mark.parametrize("divisor", [1, 10, 37.5, 0.5])
@pytest.mark.parametrize("seed", range(4))
def test_components_against_single_graphs(model_class, round_flow_values_to_int, divisor, seed):
    rnd = random.Random(seed)
    components = [random_component(rnd, prefix, "Cycles" in model_class.__name__) for prefix in "xyz"]
    single_node = nx.DiGraph()
    single_node.add_node("single", flow=rnd.randint(1, 900))
    arguments = dict(weight_type=int, discordance_tolerance=0.1, flow_values_divisor=divisor,
                     round_flow_values_to_int=round_flow_values_to_int)

    def discordant_nodes_on_divided_values(G, paths):
        # What the models minimize. (get_objective_value() is on the original flow values, where optimal solutions of
        # the divided values can have different numbers of discordant nodes.)
        count = 0
        for v, flow in G.nodes(data="flow"):
            flow = round(flow / divisor) if round_flow_values_to_int else flow / divisor
            explained = sum(weight / divisor * path.count(v) for path, weight in paths)
            count += not 0.9 * flow - 1e-3 <= explained <= 1.1 * flow + 1e-3
        return count

    expected_objective, expected_paths = 0, 0
    for G in components + [single_node]:
        _, paths = solve(model_class, G, **arguments)
        expected_objective += discordant_nodes_on_divided_values(G, paths)
        expected_paths += len(paths)
    G = nx.union_all(components + [single_node])
    _, paths = solve(model_class, G, **arguments)
    assert discordant_nodes_on_divided_values(G, paths) == expected_objective
    assert len(paths) == expected_paths

import networkx as nx
import pytest

import flowpaths as fp


def node_weighted_cycle():
    # s -> a <-> b -> t; a and b have flow 3, so with integer weights one walk s,...,t is not enough.
    G = nx.DiGraph()
    for v, f in [("s", 2), ("a", 3), ("b", 3), ("t", 2)]:
        G.add_node(v, flow=f)
    G.add_edges_from([("s", "a"), ("a", "b"), ("b", "a"), ("b", "t")])
    return G


def node_flows_of(walks, weights):
    flows = {}
    for walk, weight in zip(walks, weights):
        for v in walk:
            flows[v] = flows.get(v, 0) + weight
    return flows


@pytest.mark.parametrize("weight_type", [int, float])
def test_min_flow_decomp_cycles_node_weights_with_additional_starts_and_ends(weight_type):
    # This used to raise ValueError (the node expansion was asked to fill in missing flow values).
    G = node_weighted_cycle()
    model = fp.MinFlowDecompCycles(
        G,
        flow_attr="flow",
        flow_attr_origin="node",
        weight_type=weight_type,
        additional_starts=["a"],
        additional_ends=["b"],
    )
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    solution = model.get_solution()
    walks, weights = solution["walks"], solution["weights"]
    assert len(walks) == 2
    for walk in walks:
        assert walk[0] in ("s", "a") and walk[-1] in ("t", "b")
        assert all(G.has_edge(u, v) for u, v in zip(walk[:-1], walk[1:]))
    flows = node_flows_of(walks, weights)
    assert all(abs(flows.get(v, 0) - G.nodes[v]["flow"]) < 1e-6 for v in G.nodes())

    # Same optimum as the k-model: infeasible with 1 walk, feasible with 2.
    for k, feasible in [(1, False), (2, True)]:
        k_model = fp.kFlowDecompCycles(
            G,
            flow_attr="flow",
            flow_attr_origin="node",
            weight_type=weight_type,
            k=k,
            additional_starts=["a"],
            additional_ends=["b"],
        )
        k_model.solve()
        assert k_model.is_solved() == feasible


def test_min_flow_decomp_cycles_additional_start_used_by_optimum():
    # Node flows: s 1, a 2, t 2. The second unit of a and t must come from a walk starting at a.
    G = nx.DiGraph()
    for v, f in [("s", 1), ("a", 2), ("t", 2)]:
        G.add_node(v, flow=f)
    G.add_edges_from([("s", "a"), ("a", "t")])
    model = fp.MinFlowDecompCycles(G, flow_attr="flow", flow_attr_origin="node", weight_type=int, additional_starts=["a"])
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    solution = model.get_solution()
    assert sorted(map(tuple, solution["walks"])) == [("a", "t"), ("s", "a", "t")]
    assert sorted(solution["weights"]) == [1, 1]

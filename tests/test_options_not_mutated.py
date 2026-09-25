import copy

import networkx as nx
import pytest

import flowpaths as fp


def dag():
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=2)
    G.add_edge("a", "t", flow=2)
    G.add_edge("s", "b", flow=5)
    G.add_edge("b", "t", flow=5)
    return G


def cyclic():
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=1)
    G.add_edge("a", "b", flow=2)
    G.add_edge("b", "a", flow=1)
    G.add_edge("b", "t", flow=1)
    return G


def node_weighted_dag():
    G = nx.DiGraph()
    for v, f in [("s", 7), ("a", 2), ("b", 5), ("t", 7)]:
        G.add_node(v, flow=f)
    G.add_edges_from([("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")])
    return G


def node_weighted_cyclic():
    G = nx.DiGraph()
    for v, f in [("s", 1), ("a", 2), ("b", 2), ("t", 1)]:
        G.add_node(v, flow=f)
    G.add_edges_from([("s", "a"), ("a", "b"), ("b", "a"), ("b", "t")])
    return G


BUILDERS = [
    ("kFlowDecomp", lambda o: fp.kFlowDecomp(dag(), flow_attr="flow", k=2, optimization_options=o)),
    ("MinFlowDecomp", lambda o: fp.MinFlowDecomp(dag(), flow_attr="flow", optimization_options=o)),
    ("kLeastAbsErrors", lambda o: fp.kLeastAbsErrors(dag(), flow_attr="flow", k=2, optimization_options=o)),
    ("kLeastAbsErrors superset", lambda o: fp.kLeastAbsErrors(dag(), flow_attr="flow", k=2, solution_weights_superset=[2, 5], optimization_options=o)),
    ("kMinPathError", lambda o: fp.kMinPathError(dag(), flow_attr="flow", k=2, optimization_options=o)),
    ("kMinPathError superset", lambda o: fp.kMinPathError(dag(), flow_attr="flow", k=2, solution_weights_superset=[2, 5], optimization_options=o)),
    ("kMinDiscordantNodes", lambda o: fp.kMinDiscordantNodes(node_weighted_dag(), flow_attr="flow", k=2, optimization_options=o)),
    ("MinPathCover", lambda o: fp.MinPathCover(dag(), optimization_options=o)),
    ("kFlowDecompCycles", lambda o: fp.kFlowDecompCycles(cyclic(), flow_attr="flow", k=1, optimization_options=o)),
    ("MinFlowDecompCycles", lambda o: fp.MinFlowDecompCycles(cyclic(), flow_attr="flow", optimization_options=o)),
    ("kLeastAbsErrorsCycles", lambda o: fp.kLeastAbsErrorsCycles(cyclic(), flow_attr="flow", k=1, optimization_options=o)),
    ("kMinPathErrorCycles", lambda o: fp.kMinPathErrorCycles(cyclic(), flow_attr="flow", k=1, optimization_options=o)),
    ("kMinDiscordantNodesCycles", lambda o: fp.kMinDiscordantNodesCycles(node_weighted_cyclic(), flow_attr="flow", k=1, optimization_options=o)),
    ("MinPathCoverCycles", lambda o: fp.MinPathCoverCycles(cyclic(), optimization_options=o)),
]


@pytest.mark.parametrize("name,build", BUILDERS, ids=[b[0] for b in BUILDERS])
def test_models_do_not_mutate_the_callers_options(name, build):
    options = {"optimize_with_safe_sequences": True}
    before = copy.deepcopy(options)
    model = build(options)
    model.solve()
    assert options == before, f"{name} modified the caller's optimization_options: {options}"

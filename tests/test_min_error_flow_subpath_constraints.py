import networkx as nx
import pytest

import flowpaths as fp


def node_graph():
    # Node-weighted: s -> a -> t and s -> b -> t, with a weakly supported branch b (weight 1) that a minimum-error
    # correction prefers to remove (setting it to 0 costs 1, keeping it costs more)
    G = nx.DiGraph()
    for v, w in [("s", 10), ("a", 10), ("b", 1), ("t", 9)]:
        G.add_node(v, flow=w)
    G.add_edges_from([("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")])
    return G


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("norm", ["l1", "l2"])
def test_constrained_elements_keep_positive_flow(solver, norm):
    if solver == "gurobi":
        pytest.importorskip("gurobipy")
    G = node_graph()
    constraints = [["s", "b", "t"]]
    free = fp.MinErrorFlow(G, flow_attr="flow", flow_attr_origin="node", weight_type=int, error_norm=norm,
                           solver_options={"external_solver": solver})
    free.solve()
    assert free.is_solved()
    kept = fp.MinErrorFlow(G, flow_attr="flow", flow_attr_origin="node", weight_type=int, error_norm=norm,
                           subpath_constraints=constraints, solver_options={"external_solver": solver})
    kept.solve()
    assert kept.is_solved()
    corrected = kept.get_corrected_graph()
    assert corrected.nodes["b"]["flow"] >= 1
    # The constrained decomposition of the corrected graph is feasible
    mfd = fp.MinFlowDecomp(corrected, flow_attr="flow", flow_attr_origin="node", weight_type=int,
                           subpath_constraints=constraints, solver_options={"external_solver": solver})
    mfd.solve()
    assert mfd.is_solved()
    assert kept.get_objective_value() >= free.get_objective_value() - 1e-9


def test_edge_origin_and_validation():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 5), ("a", "t", 5), ("s", "b", 0), ("b", "t", 1)]:
        G.add_edge(u, v, flow=f)
    model = fp.MinErrorFlow(G, flow_attr="flow", weight_type=int, subpath_constraints=[[("s", "b"), ("b", "t")]])
    model.solve()
    corrected = model.get_corrected_graph()
    assert corrected.edges["s", "b"]["flow"] >= 1 and corrected.edges["b", "t"]["flow"] >= 1
    with pytest.raises(ValueError):
        fp.MinErrorFlow(G, flow_attr="flow", weight_type=int, subpath_constraints=[[("s", "t")]])

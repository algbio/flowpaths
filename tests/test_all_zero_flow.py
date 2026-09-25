import networkx as nx
import pytest

import flowpaths as fp


def all_zero_dag():
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=0)
    G.add_edge("a", "t", flow=0)
    G.add_edge("s", "t", flow=0)
    return G


@pytest.mark.parametrize("optimize_with_greedy", [True, False])
def test_k_flow_decomp_all_zero_flows(optimize_with_greedy):
    # The greedy used to raise IndexError when it found no path (all flows zero).
    model = fp.kFlowDecomp(
        all_zero_dag(), flow_attr="flow", k=1, optimization_options={"optimize_with_greedy": optimize_with_greedy}
    )
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_solution()["weights"] == [0]


def test_min_flow_decomp_all_zero_flows():
    model = fp.MinFlowDecomp(all_zero_dag(), flow_attr="flow")
    model.solve()
    assert model.is_solved()
    assert all(w == 0 for w in model.get_solution()["weights"])

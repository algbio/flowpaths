import networkx as nx

from flowpaths.utils import graphutils as gu


def test_min_cost_flow_with_lower_bounds_above_big_number():
    # Weighted antichains give lower bounds above graphutils.bigNumber (2^32); the callers pass bigNumber as "no
    # capacity". min_cost_flow used to return None here (supply and capacities of bigNumber were too small).
    big = 5 * gu.bigNumber
    G = nx.DiGraph()
    for u, v, low in [("s", "a", 0), ("a", "b", big), ("a", "c", big + 7), ("b", "t", 0), ("c", "t", 0)]:
        G.add_edge(u, v, l=low, u=gu.bigNumber, c=1 if u == "s" else 0)
    cost, flow = gu.min_cost_flow(G, "s", "t")
    assert cost is not None
    assert flow["a"]["b"] >= big and flow["a"]["c"] >= big + 7
    assert flow["s"]["a"] == flow["a"]["b"] + flow["a"]["c"]
    assert cost == 2 * big + 7


def test_min_cost_flow_respects_small_capacities():
    G = nx.DiGraph()
    G.add_edge("s", "a", l=0, u=3, c=1)
    G.add_edge("a", "t", l=2, u=3, c=0)
    cost, flow = gu.min_cost_flow(G, "s", "t")
    assert cost == 2 and flow["a"]["t"] == 2

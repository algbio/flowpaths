"""E30: MinPathsMinDiscordantNodes(Cycles) started the search over k at a minimum path (walk) cover of the node-expanded
graph that covered only the nodes and the constraints, ignoring the edges (u.1, v.0). kMinDiscordantNodes(Cycles) covers
every edge too, so the first k could be infeasible, and NumPathsOptimization stops at an infeasible k: "infeasible"
was reported for a feasible instance."""
import networkx as nx
import pytest

import flowpaths as fp


def _graph(cyclic):
    G = nx.DiGraph()
    for v in ["s1", "s2", "a", "b", "t"]:
        G.add_node(v, flow=10)
    # a -> t bypasses b: covering the nodes and the constraints needs 2 paths (s1-a-b-t, s2-a-b-t), covering also the
    # edge (a, t) needs 3
    G.add_edges_from([("s1", "a"), ("s2", "a"), ("a", "b"), ("b", "t"), ("a", "t")])
    if cyclic:
        G.add_node("c", flow=10)
        G.add_edges_from([("b", "c"), ("c", "b")])
    return G


@pytest.mark.parametrize("cyclic", [False, True])
def test_first_k_is_feasible(cyclic):
    G = _graph(cyclic)
    constraints = [["s1", "a", "b"], ["s2", "a", "b"]]
    cls = fp.MinPathsMinDiscordantNodesCycles if cyclic else fp.MinPathsMinDiscordantNodes
    model = cls(G=G, flow_attr="flow", subsequence_constraints=constraints, solver_options={"threads": 1, "time_limit": 60})
    assert model.solve()
    sol = model.get_solution()
    key = "walks" if cyclic else "paths"
    assert len(sol[key]) >= 3

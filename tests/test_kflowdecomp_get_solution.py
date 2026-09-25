import networkx as nx
import pytest

import flowpaths as fp


@pytest.mark.parametrize("remove_empty_paths", [False, True])
def test_get_solution_returns_the_solution_when_computing_it(remove_empty_paths):
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=2)
    G.add_edge("a", "t", flow=2)
    G.add_edge("s", "b", flow=5)
    G.add_edge("b", "t", flow=5)
    model = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int, optimization_options={"optimize_with_greedy": False})
    model.solve()
    assert model.is_solved()
    # solve() caches the solution; drop it, so that get_solution() computes it again (as on its first call).
    model._solution = None
    solution = model.get_solution(remove_empty_paths=remove_empty_paths)
    assert solution is not None
    assert sorted(solution["weights"]) == [2, 5]

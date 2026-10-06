import networkx as nx
import pytest

import flowpaths as fp


def bottleneck_graph():
    # Width 2, but the three constraints below are pairwise incompatible, so they need 3 paths
    G = nx.DiGraph()
    for u, v, f in [("s", "a1", 6), ("s", "a2", 4), ("a1", "u", 6), ("a2", "u", 4), ("u", "v", 10),
                    ("v", "b1", 5), ("v", "b2", 5), ("b1", "t", 5), ("b2", "t", 5)]:
        G.add_edge(u, v, flow=f)
    return G


@pytest.mark.parametrize("model_type", [fp.kLeastAbsErrors, fp.kMinPathError])
def test_delta_search_skips_k_made_infeasible_by_subpath_constraints(model_type):
    # The search starts at the width (2), which the constraints make infeasible. With delta-based stopping it used to
    # stop there and report no solution (stop_on_infeasible_on_delta); now it goes on to k = 3.
    G = bottleneck_graph()
    constraints = [[("a1", "u"), ("u", "v"), ("v", "b1")], [("a1", "u"), ("u", "v"), ("v", "b2")],
                   [("a2", "u"), ("u", "v"), ("v", "b1")]]
    model = fp.NumPathsOptimization(
        model_type=model_type, stop_on_delta_rel=0.1, max_num_paths=4, min_num_paths=1,
        G=G, flow_attr="flow", weight_type=int, subpath_constraints=constraints,
        solver_options={"threads": 1},
    )
    model.solve()
    assert model.is_solved()
    assert len(model.get_solution()["paths"]) >= 3

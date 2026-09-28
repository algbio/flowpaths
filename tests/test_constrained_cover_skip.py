"""
optimize_with_constrained_cover_skip (MinFlowDecomp): with subpath constraints, a value of k is skipped when no k paths
cover the edges and contain the constraints (a 0/1 kPathCover model), since then kFlowDecomp with k paths is
infeasible. The optimum is unchanged.
"""
import networkx as nx
import pytest
import flowpaths as fp
from test_contraction import random_graph, random_subpaths

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
SKIP = {"optimize_with_constrained_cover_skip": True}


def x_graph():
    # a -> b -> c and d -> b -> e, with the four combinations as constraints: 4 paths, although the width is 2
    G = nx.DiGraph()
    for u, v in [("a", "b"), ("d", "b"), ("b", "c"), ("b", "e")]:
        G.add_edge(u, v, flow=2)
    constraints = [[("a", "b"), ("b", "c")], [("a", "b"), ("b", "e")], [("d", "b"), ("b", "c")], [("d", "b"), ("b", "e")]]
    return G, constraints


def test_skips_the_values_of_k_without_a_constrained_cover():
    G, constraints = x_graph()
    results = {}
    for name, options in [("off", {}), ("skip", SKIP)]:
        mfd = fp.MinFlowDecomp(G, flow_attr="flow", subpath_constraints=constraints, optimization_options=options,
                               solver_options=SOLVER_OPTIONS)
        mfd.solve()
        assert mfd.is_solved() and mfd.is_valid_solution()
        results[name] = mfd
    assert results["off"].get_objective_value() == results["skip"].get_objective_value() == 4
    assert results["skip"].solve_statistics["constrained_cover_skipped_k"] == [2, 3]
    assert "constrained_cover_skipped_k" not in results["off"].solve_statistics


@pytest.mark.parametrize("seed", range(10))
def test_same_optimum_on_random_graphs(seed):
    G, paths, weights = random_graph(seed)
    constraints = random_subpaths(paths, seed, num=3)
    values = []
    for options in [{}, SKIP]:
        mfd = fp.MinFlowDecomp(G, flow_attr="flow", subpath_constraints=constraints, optimization_options=options,
                               solver_options=SOLVER_OPTIONS)
        mfd.solve()
        assert mfd.is_solved() and mfd.is_valid_solution()
        values.append(mfd.get_objective_value())
    assert values[0] == values[1]

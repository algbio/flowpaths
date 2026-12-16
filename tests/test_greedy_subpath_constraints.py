"""The check that the greedy decomposition of kFlowDecomp satisfies the subpath constraints.

- E62: with `length_attr` set and the coverage by number of edges (`subpath_constraints_coverage`), the covered edges were
  counted by their lengths, so a decomposition violating a constraint could be returned.
- The covering path must have weight at least `subpath_constraints_min_weight` (E6), also in the greedy decomposition.
"""
import networkx as nx
import pytest

import flowpaths as fp

SOLVER_OPTIONS = {"threads": 1, "time_limit": 30}


def _covers(paths, weights, constraint, min_weight):
    return any(w >= min_weight and set(constraint) <= set(zip(P[:-1], P[1:])) for P, w in zip(paths, weights))


@pytest.mark.parametrize("optimize_with_greedy", [True, False])
def test_coverage_by_number_of_edges_with_length_attr(optimize_with_greedy):
    # The greedy decomposition is s1-b-c (3), s2-b-d (2): it does not contain the constraint s1-b-d. Counting the long
    # edge (s1, b) by its length 10 made it look covered.
    G = nx.DiGraph()
    for u, v, f, length in [("s1", "b", 3, 10), ("s2", "b", 2, 1), ("b", "c", 3, 1), ("b", "d", 2, 1)]:
        G.add_edge(u, v, flow=f, length=length)
    constraint = [("s1", "b"), ("b", "d")]
    model = fp.kFlowDecomp(G, flow_attr="flow", k=3, length_attr="length", subpath_constraints=[constraint],
                           optimization_options={"optimize_with_greedy": optimize_with_greedy}, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved() and model.is_valid_solution()
    sol = model.get_solution()
    assert _covers(sol["paths"], sol["weights"], constraint, 1)


@pytest.mark.parametrize("optimize_with_greedy", [True, False])
def test_greedy_covering_path_respects_the_minimum_weight(optimize_with_greedy):
    # The greedy decomposition is x-m-u (3), x-m-v (1), y-m-v (1): the constraint (m, v) is covered only by paths of
    # weight 1 < 2. A valid decomposition into 3 paths: x-m-v (2), x-m-u (2), y-m-u (1).
    G = nx.DiGraph()
    for u, v, f in [("x", "m", 4), ("y", "m", 1), ("m", "u", 3), ("m", "v", 2)]:
        G.add_edge(u, v, flow=f)
    constraint = [("m", "v")]
    model = fp.kFlowDecomp(G, flow_attr="flow", k=3, subpath_constraints=[constraint], subpath_constraints_min_weight=2,
                           optimization_options={"optimize_with_greedy": optimize_with_greedy}, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved() and model.is_valid_solution()
    sol = model.get_solution()
    assert _covers(sol["paths"], sol["weights"], constraint, 2)

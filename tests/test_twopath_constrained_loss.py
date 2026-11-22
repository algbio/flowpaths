"""Two-route subpath tests with complete, independently weighted route enumeration."""
import itertools
import math
import os

import networkx as nx
import pytest

from flowpaths.utils import twopathconstraints
from test_nov22_smallkloss import all_paths, replay
from test_onepath_constrained_loss import instance
from test_smallkloss_dispatch import model


def witness(paths, weights, patterns, floor):
    edge_lists = [list(zip(p, p[1:])) for p in paths]
    return all(any(weight >= floor and any(edges[j:j+len(pattern)] == pattern for j in range(len(edges)))
                   for weight, edges in zip(weights, edge_lists)) for pattern in patterns)


@pytest.mark.parametrize("seed", range(120))
def test_complete_route_weight_oracle(seed):
    graph, patterns, ignored, floor = instance(seed)
    scaling = {next(iter(graph.edges)): 0.5}
    if seed % 7 == 0:
        graph.edges[next(iter(graph.edges))]["flow"] = -2
    cap = math.ceil(max(floor, max(d["flow"] for _, _, d in graph.edges(data=True))))
    expected = min((replay(graph, paths, weights, ignored=ignored, scaling=scaling)
                    for paths in itertools.combinations_with_replacement(all_paths(graph), 2)
                    for weights in itertools.product(range(cap + 1), repeat=2)
                    if witness(paths, weights, patterns, floor)), default=math.inf)
    answer, _ = twopathconstraints.solve(graph, patterns, "flow", integer_weights=True,
                                         minimum_weight=floor, ignored=ignored, scaling=scaling)
    if math.isinf(expected):
        assert answer is None
    else:
        assert answer.objective == expected
        assert witness(answer.paths, answer.weights, patterns, floor)
        assert replay(graph, answer.paths, answer.weights, ignored=ignored, scaling=scaling) == expected


def diamonds():
    graph = nx.DiGraph()
    for start, end, left, right, left_flow, right_flow in [
            ("s", "m", "a", "b", 2, 7), ("m", "t", "c", "d", 7, 2)]:
        graph.add_weighted_edges_from([(start, left, left_flow), (left, end, left_flow),
                                      (start, right, right_flow), (right, end, right_flow)], weight="flow")
    return graph


@pytest.mark.parametrize("solver",os.environ.get("AUDIT_SOLVERS","highs").split(","))
@pytest.mark.parametrize("reverse",[False,True])
def test_public_disconnected_assignments_and_weights(solver, reverse):
    graph = diamonds()
    patterns = [[("s","a")],[("s","b")],[("m","c")],[("m","d")],[("a","m")]]
    if reverse:
        patterns.reverse()
    for enabled in (False, True):
        fit = model(graph, solver, k=2, enabled=enabled, subpath_constraints=patterns)
        assert fit.solve() and fit.is_valid_solution()
        assert fit.get_objective_value() == 0
        sol = fit.get_solution()
        assert witness(sol["paths"], sol["weights"], patterns, 1)
        if enabled:
            assert fit.solve_statistics["smallk_loss_dp"]["assignments"] == 2


def test_non_bipartite_and_resource_fallback():
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([("s",str(i),2) for i in range(3)], weight="flow")
    patterns = [[e] for e in graph.edges]
    fit = model(graph, k=2, subpath_constraints=patterns)
    assert not fit.solve() and not fit.has_incumbent_solution()
    assert fit.solve_statistics["smallk_loss_dp"]["status"] == "infeasible"
    graph = nx.path_graph([str(i) for i in range(10)], create_using=nx.DiGraph)
    nx.set_edge_attributes(graph, 2, "flow")
    fit = model(graph, k=2, subpath_constraints=[[e] for e in graph.edges])
    assert fit.solve() and fit.is_valid_solution()
    assert fit.solve_statistics["smallk_loss_dp"]["status"] == "fallback"

"""
Tests for the subpath constraints of the subgraph scanning lower bound of MinFlowDecomp
(option "use_subgraph_scanning_lowerbound"): the minimum flow decomposition of a window must satisfy the constraints
contained in the window and, if the constraints must be covered entirely, the part in the window of the other
constraints. (The constraints used to be filtered as if they were lists of nodes, which dropped all of them.)
"""

import networkx as nx
import pytest

import flowpaths as fp

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
PLAIN_DAG = {
    "optimize_with_greedy": False,
    "optimize_with_flow_safe_paths": False,
    "optimize_with_safe_paths": False,
    "optimize_with_safe_sequences": False,
    "optimize_with_safe_zero_edges": False,
    "optimize_with_subpath_constraints_as_safe_sequences": False,
}


def plain_mfd_size(G, **kwargs):
    """Smallest k for which kFlowDecomp, with all optimizations off, has a solution."""
    for k in range(1, G.number_of_edges() + 1):
        model = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, optimization_options=dict(PLAIN_DAG),
                               solver_options=SOLVER_OPTIONS, **kwargs)
        model.solve()
        if model.is_solved():
            assert model.is_valid_solution()
            return k
        assert model.solver.get_model_status() == "kInfeasible"
    raise AssertionError("no decomposition found")


def gadget_with_chain(chain_length=20):
    # Two bubbles x1/y1 and x2/y2 around m, with flow 2 on every edge, followed by a chain carrying flow 4.
    # Without constraints, 2 paths suffice; with the constraints below, 4 paths are needed.
    G = nx.DiGraph()
    for u, v in [("s", "x1"), ("s", "y1"), ("x1", "m"), ("y1", "m"), ("m", "x2"), ("m", "y2"), ("x2", "v"), ("y2", "v")]:
        G.add_edge(u, v, flow=2)
    chain = ["v"] + [f"c{i}" for i in range(chain_length)] + ["t"]
    for u, v in zip(chain[:-1], chain[1:]):
        G.add_edge(u, v, flow=4)
    return G


def test_subgraph_scanning_keeps_the_constraints_inside_a_window():
    G = gadget_with_chain()
    constraints = [[("x1", "m"), ("m", "y2")], [("y1", "m"), ("m", "y2")]]
    options = {"use_subgraph_scanning_lowerbound": True}
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=constraints,
                             optimization_options=options, solver_options=SOLVER_OPTIONS)
    # the first window (20 nodes in topological order) contains the two bubbles and the constraints
    assert model._get_lowerbound_with_subgraph_scanning() == 4
    unconstrained = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=options,
                                     solver_options=SOLVER_OPTIONS)
    assert unconstrained._get_lowerbound_with_subgraph_scanning() == 2
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 4 == plain_mfd_size(G, subpath_constraints=constraints)


@pytest.mark.parametrize("coverage", [1.0, 0.5])
def test_subgraph_scanning_trims_constraints_leaving_a_window(coverage):
    # The constraints continue along the chain, beyond the first window: with coverage 1 their part in the window
    # is kept (bound 4); with coverage 0.5 they are dropped (a path may cover only their part outside the window)
    G = gadget_with_chain()
    chain = ["v"] + [f"c{i}" for i in range(20)]
    tail = list(zip(chain[:-1], chain[1:]))
    constraints = [[("x1", "m"), ("m", "y2"), ("y2", "v")] + tail, [("y1", "m"), ("m", "y2"), ("y2", "v")] + tail]
    options = {"use_subgraph_scanning_lowerbound": True}
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=constraints,
                             subpath_constraints_coverage=coverage, optimization_options=options,
                             solver_options=SOLVER_OPTIONS)
    optimum = plain_mfd_size(G, subpath_constraints=constraints, subpath_constraints_coverage=coverage)
    bound = model._get_lowerbound_with_subgraph_scanning()
    assert bound <= optimum
    if coverage == 1.0:
        assert bound == optimum == 4
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == optimum

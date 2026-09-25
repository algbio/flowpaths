"""
Regression tests for graphs with source-to-sink paths longer than Python's recursion limit.

The safety computations (safe sequences via arc dominators) used recursive DFSs, whose depth is the number of
nodes of an s-t path, or the depth of the arc dominator tree. On such graphs they raised `RecursionError`.
The flows below are trivial, so that the ILPs are easy.
"""

import sys
import networkx as nx
import flowpaths as fp
from flowpaths.utils import safetypathcoverscycles

# More nodes on every source-to-sink path than the recursion limit
LONG = sys.getrecursionlimit() + 100
SOLVER_OPTIONS = {"external_solver": "highs", "time_limit": 60}


def ladder_graph(num_bubbles: int) -> nx.DiGraph:
    """A chain of bubbles v_i -> {a_i, b_i} -> v_{i+1}, with flow 1 through the a_i and flow 2 through the b_i."""
    G = nx.DiGraph()
    G.graph["id"] = f"ladder_{num_bubbles}"
    prev = "v0"
    for i in range(num_bubbles):
        G.add_edge(prev, f"a{i}", flow=1)
        G.add_edge(f"a{i}", f"v{i+1}", flow=1)
        G.add_edge(prev, f"b{i}", flow=2)
        G.add_edge(f"b{i}", f"v{i+1}", flow=2)
        prev = f"v{i+1}"
    return G


def chain_graph(num_nodes: int, cycle: bool = False) -> nx.DiGraph:
    """A path v0 -> v1 -> ... with flow 1. If `cycle`, the middle node also has a 2-cycle through node c, with flow 1."""
    G = nx.DiGraph()
    G.graph["id"] = f"chain_{num_nodes}_{cycle}"
    nx.add_path(G, [f"v{i}" for i in range(num_nodes)], flow=1)
    if cycle:
        middle = f"v{num_nodes // 2}"
        G.add_edge(middle, "c", flow=1)
        G.add_edge("c", middle, flow=1)
    return G


# Every s-t path in the ladder has 2 * num_bubbles + 1 nodes
LADDER = ladder_graph(LONG // 2)


def test_find_path_long_chain():
    adj_dict = {i: [i + 1] for i in range(LONG)}
    adj_dict[LONG] = []
    assert safetypathcoverscycles.find_path(adj_dict, 0, LONG) == list(range(LONG + 1))
    # No path: only the start node is returned
    assert safetypathcoverscycles.find_path(adj_dict, LONG, 0) == [LONG]


def test_safe_sequences_long_chain():
    # The arc dominator trees of a chain are as deep as the chain
    G = fp.stDAG(chain_graph(LONG))
    safe_sequences = safetypathcoverscycles.maximal_safe_sequences_via_dominators(G=G, X=set(G.edges()))
    assert len(safe_sequences) == 1
    assert set(safe_sequences[0]) == set(G.edges())


def test_min_flow_decomp_ladder():
    # Without greedy, MinFlowDecomp builds the ILPs, and applies the safety optimizations
    mfd_model = fp.MinFlowDecomp(
        LADDER,
        flow_attr="flow",
        weight_type=int,
        optimization_options={"optimize_with_greedy": False},
        solver_options=SOLVER_OPTIONS,
    )
    mfd_model.solve()
    assert mfd_model.is_solved()
    assert mfd_model.is_valid_solution()
    assert sorted(mfd_model.get_solution()["weights"]) == [1, 2]


def test_k_least_abs_errors_ladder():
    # Trusting all edges for safety makes the model compute the safe sequences
    klae_model = fp.kLeastAbsErrors(
        LADDER,
        flow_attr="flow",
        k=2,
        weight_type=int,
        trusted_edges_for_safety=list(LADDER.edges()),
        solver_options=SOLVER_OPTIONS,
    )
    klae_model.solve()
    assert klae_model.is_solved()
    assert klae_model.is_valid_solution()
    assert klae_model.get_objective_value() == 0


def test_k_min_path_error_ladder():
    kmpe_model = fp.kMinPathError(
        LADDER,
        flow_attr="flow",
        k=2,
        weight_type=int,
        solver_options=SOLVER_OPTIONS,
    )
    kmpe_model.solve()
    assert kmpe_model.is_solved()
    assert kmpe_model.is_valid_solution()
    assert kmpe_model.get_objective_value() == 0


def test_min_flow_decomp_cycles_long_chain():
    mfd_model = fp.MinFlowDecompCycles(
        chain_graph(LONG, cycle=True),
        flow_attr="flow",
        weight_type=int,
        solver_options=SOLVER_OPTIONS,
    )
    mfd_model.solve()
    assert mfd_model.is_solved()
    assert mfd_model.is_valid_solution()
    assert mfd_model.get_solution()["weights"] == [1]


def test_k_min_path_error_cycles_long_chain():
    kmpe_model = fp.kMinPathErrorCycles(
        chain_graph(LONG, cycle=True),
        flow_attr="flow",
        k=1,
        weight_type=int,
        solver_options=SOLVER_OPTIONS,
    )
    kmpe_model.solve()
    assert kmpe_model.is_solved()
    assert kmpe_model.is_valid_solution()
    assert kmpe_model.get_objective_value() == 0


def test_k_least_abs_errors_cycles_long_chain():
    G = chain_graph(LONG, cycle=True)
    klae_model = fp.kLeastAbsErrorsCycles(
        G,
        flow_attr="flow",
        k=1,
        weight_type=int,
        trusted_edges_for_safety=set(G.edges()),
        solver_options=SOLVER_OPTIONS,
    )
    klae_model.solve()
    assert klae_model.is_solved()
    assert klae_model.is_valid_solution()
    assert klae_model.get_objective_value() == 0

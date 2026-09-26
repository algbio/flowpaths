"""
kMinPathError encodes the path lengths only if they are needed, that is, with `path_length_factors`,
and it never encodes the edge positions (O(k * |E|^2) nonzeros).
"""

import networkx as nx
import pytest
import flowpaths as fp


def ladder(num_bubbles: int) -> nx.DiGraph:
    # A chain of bubbles v_j -> (a_j | b_j) -> v_{j+1}, with noisy flows
    G = nx.DiGraph()
    for j in range(num_bubbles):
        G.add_edge(f"v{j}", f"a{j}", flow=6 + j % 3)
        G.add_edge(f"a{j}", f"v{j + 1}", flow=6 + (j + 1) % 2)
        G.add_edge(f"v{j}", f"b{j}", flow=3 + j % 2)
        G.add_edge(f"b{j}", f"v{j + 1}", flow=3)
    return G


@pytest.mark.parametrize("weight_type", [int, float])
def test_no_path_length_or_position_variables(weight_type):
    model = fp.kMinPathError(ladder(6), flow_attr="flow", k=2, weight_type=weight_type, solver_options={"threads": 1})
    assert not model.encode_path_length and not model.encode_edge_position
    assert not hasattr(model, "path_length_vars")
    assert model.edge_position_vars == {}
    names = model.solver.get_all_variable_names()
    assert not any(name.startswith("path_length") or name.startswith("position") for name in names)
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.verify_edge_position() and model.verify_path_length()


def test_same_optimum_as_with_unit_path_length_factors():
    # path_length_factors = [1] encodes the path lengths, but does not change the optimum
    G = ladder(6)
    lean = fp.kMinPathError(G, flow_attr="flow", k=2, weight_type=int, solver_options={"threads": 1})
    with_lengths = fp.kMinPathError(G, flow_attr="flow", k=2, weight_type=int, path_length_ranges=[[0, 1000]], path_length_factors=[1.0], solver_options={"threads": 1})
    assert with_lengths.encode_path_length and len(with_lengths.path_length_vars) == 2
    assert len(lean.solver.get_all_variable_names()) < len(with_lengths.solver.get_all_variable_names())
    lean.solve()
    with_lengths.solve()
    assert lean.is_solved() and with_lengths.is_solved()
    assert lean.is_valid_solution() and with_lengths.is_valid_solution()
    assert lean.get_objective_value() == pytest.approx(with_lengths.get_objective_value())

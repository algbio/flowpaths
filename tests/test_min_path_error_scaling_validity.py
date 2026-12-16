import networkx as nx
import pytest

import flowpaths as fp


def test_k_min_path_error_valid_with_error_scaling():
    # One path of weight w: the slack must be at least max(0.5 * |4 - w|, |6 - w|), minimized by w = 16/3 (slack 2/3).
    # The validation used to require |4 - w| <= slack, and rejected this optimal solution.
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=4)
    G.add_edge("a", "t", flow=6)
    model = fp.kMinPathError(G, flow_attr="flow", k=1, weight_type=float, error_scaling={("s", "a"): 0.5})
    model.solve()
    assert model.is_solved()
    assert model.get_objective_value() == pytest.approx(2 / 3, abs=1e-4)
    assert model.is_valid_solution()


def test_k_min_path_error_cycles_valid_with_error_scaling():
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=4)
    G.add_edge("a", "b", flow=6)
    G.add_edge("b", "a", flow=1)
    G.add_edge("b", "t", flow=6)
    model = fp.kMinPathErrorCycles(G, flow_attr="flow", k=1, weight_type=float, error_scaling={("s", "a"): 0.5})
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()

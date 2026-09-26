"""
Regression test: is_valid_solution() of kMinPathError and kMinPathErrorCycles must check that the slacks cover the
errors scaled by error_scaling (as in the model), not the unscaled errors.
"""

import networkx as nx
import pytest
import flowpaths as fp


@pytest.mark.parametrize("model_type", [fp.kMinPathError, fp.kMinPathErrorCycles])
def test_valid_solution_with_error_scaling(model_type):
    # One path s, a, t: |10 - w| <= slack and 0.5 * |14 - w| <= slack, so w = 34 / 3 and slack = 4 / 3,
    # which is smaller than the unscaled error |14 - w| = 8 / 3
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=10)
    G.add_edge("a", "t", flow=14)
    model = model_type(G, flow_attr="flow", k=1, weight_type=float, error_scaling={("a", "t"): 0.5}, solver_options={"threads": 1})
    model.solve()
    assert model.is_solved()
    assert model.get_objective_value() == pytest.approx(4 / 3, abs=1e-4)
    assert model.is_valid_solution()

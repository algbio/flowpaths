"""Select the appropriate exact backend when both optional loss formulations are enabled."""
import networkx as nx
import pytest

from flowpaths import kLeastAbsErrors


@pytest.mark.parametrize("weights", [None, [1, 1]])
def test_given_weights_choose_the_eligible_backend(weights):
    graph = nx.DiGraph()
    graph.add_edge("s", "m", flow=2)
    graph.add_edge("m", "t", flow=7)
    model = kLeastAbsErrors(graph, "flow", k=2, weight_type=int, solution_weights_superset=weights,
                            optimization_options={"mode": "auto", "optimize_with_smallk_loss_dp": True,
                                                  "optimize_with_given_weight_quotient": True,
                                                  "given_weight_quotient_single_class_lp": True},
                            solver_options={"external_solver": "highs", "threads": 1, "time_limit": 10,
                                            "tolerance": 1e-6})
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 5
    report = model.solve_statistics["smallk_loss_dp"]
    if weights:
        assert report["reason"] == "given weights"
        assert model._given_weight_quotient is not None
        assert model.get_solution()["weights"] == weights
    else:
        assert report["status"] == "optimal"
        assert getattr(model, "_given_weight_quotient", None) is None

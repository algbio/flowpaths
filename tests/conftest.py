import pytest

from flowpaths.utils import objectivebound

# Tests of the (M)ILPs of the error models: on their small graphs the certificate of the nearest flow (see
# flowpaths/utils/flowtrust.py, tested in test_flow_trust.py) would often solve the model before an (M)ILP is built
MILP_TESTS = {
    "test_exact_flow", "test_given_weights_safety", "test_heuristic_mip_start", "test_highs_set_objective",
    "test_kls_sparse_upper_bound", "test_least_squares", "test_npo_delta_bounds", "test_original_edge_views", "test_product_flow_conservation",
    "test_pwl_loss_bounds", "test_shortcut_regressions", "test_tight_weight_bounds",
}


@pytest.fixture(autouse=True)
def milp_without_nearest_flow_certificate(request, monkeypatch):
    if request.module.__name__.rsplit(".", 1)[-1] in MILP_TESTS:
        monkeypatch.setattr(objectivebound.ObjectiveBoundTrustedEdgesMixin, "optimize_with_nearest_flow_certificate", False)

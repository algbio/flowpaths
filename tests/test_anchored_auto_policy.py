"""Correctness and opt-in boundaries of the experimental anchored AUTO policy."""
import json

import networkx as nx
import pytest

from flowpaths.minflowdecomp import _GivenDecomposition
from flowpaths.research.anchoredsplitauto import AnchoredSplitAutoMFD
from test_cut_anchored_split import graph, oracle


@pytest.mark.parametrize("seed", range(200))
def test_cheap_bound_never_exceeds_independent_optimum(seed):
    G = graph(seed)
    model = AnchoredSplitAutoMFD(G, "flow", weight_type=int,
        optimization_options={"optimize_with_greedy": False},
        solver_options={"threads": 1, "time_limit": 10})
    assert model.get_lowerbound_k() <= oracle(G)


def three_bubbles():
    # Each component has cuts {2,3} and {1,4}, optimum three. The union has
    # anchor width six and six mandatory-free incomparable edges (j=3).
    G = nx.DiGraph()
    paths, weights = [], []
    for c in range(3):
        s, a, b, m, x, y, t = [f"{c}{v}" for v in "sabmxyt"]
        for u, v, f in [(s,a,2),(s,b,3),(a,m,2),(b,m,3),(m,x,1),(m,y,4),(x,t,1),(y,t,4)]:
            G.add_edge(u,v,flow=f)
        paths.extend([[s,a,m,x,t], [s,a,m,y,t], [s,b,m,y,t]])
        weights.extend([1,1,3])
    # A valid ten-path incumbent, counting duplicate routes separately.
    weights[-1] = 1
    paths.append(list(paths[-1]))
    weights.append(2)
    return G, {"paths": paths, "weights": weights}


@pytest.mark.parametrize("override,uses_compact", [({}, True),
    ({"optimize_with_split_weights": False}, False), ({"split_weights_max_extra": 2}, False)])
def test_native_policy_and_manual_overrides(monkeypatch, override, uses_compact):
    G, solution = three_bubbles()
    model = AnchoredSplitAutoMFD(G, "flow", weight_type=int,
        optimization_options={"mode": "auto", "optimize_with_component_split": False,
            "optimize_with_greedy": False, "optimize_with_mfdw": False,
            "optimize_with_catfish": False, "optimize_with_restricted_weights_probe": False,
            "optimize_with_split_weights": True, "use_split_weights_lowerbound": True, **override},
        solver_options={"external_solver": "highs", "threads": 1, "tolerance": 1e-6, "time_limit": 10})
    incumbent = _GivenDecomposition(model, solution, solution["weights"])
    assert incumbent.is_solved()
    monkeypatch.setattr(model, "_best_incumbent", lambda: incumbent)
    assert model.solve()
    assert model.get_objective_value() == 9
    assert model.is_valid_solution()
    assert bool(model.solve_statistics.get("anchored_auto_decisions")) == uses_compact
    # Accepted native children receive parent statistics. Their saved stage
    # statistics must remain a snapshot, not a reference back to the parent.
    json.dumps(model.solve_statistics, default=list)


@pytest.mark.parametrize("kwargs", [
    {"weight_type": float}, {"elements_to_ignore": [("0s","0a")]},
    {"subpath_constraints": [[("0s","0a"), ("0a","0m")]]}])
def test_out_of_scope_models_do_not_get_new_deductions(kwargs):
    G, _ = three_bubbles()
    options = {"weight_type": int, **kwargs}
    model = AnchoredSplitAutoMFD(G, "flow", **options)
    assert model._prepare_anchored_split(1) is None
    assert model._bounds_statistics["anchored_auto_scope"] == "skipped"


def test_explicit_lowerbound_off_is_preserved():
    G, _ = three_bubbles()
    model = AnchoredSplitAutoMFD(G, "flow", weight_type=int,
        optimization_options={"use_split_weights_lowerbound": False})
    model.get_lowerbound_k()
    assert "anchored_auto_lowerbound" not in model._bounds_statistics


@pytest.mark.parametrize("name", ["anchored_split_preprocessing_time_limit", "anchored_split_time_limit",
                                  "anchored_split_probe_time_limit", "anchored_split_static_pair_time_limit"])
@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), -float("inf"), -1, "1"])
def test_time_caps_reject_invalid_values(name, value):
    G, _ = three_bubbles()
    with pytest.raises(ValueError, match=name):
        AnchoredSplitAutoMFD(G, "flow", **{name: value})


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), -1, 2.0, "2", None])
def test_max_extra_rejects_invalid_values(value):
    G, _ = three_bubbles()
    with pytest.raises(ValueError, match="anchored_split_max_extra"):
        AnchoredSplitAutoMFD(G, "flow", anchored_split_max_extra=value)


def test_preprocessing_cap_requires_number_and_zero_disables_work():
    G, _ = three_bubbles()
    with pytest.raises(ValueError, match="anchored_split_preprocessing_time_limit"):
        AnchoredSplitAutoMFD(G, "flow", anchored_split_preprocessing_time_limit=None)
    model = AnchoredSplitAutoMFD(G, "flow", weight_type=int, anchored_split_preprocessing_time_limit=0,
        anchored_split_max_extra=0, anchored_split_time_limit=0)
    assert model._prepare_anchored_split(1) is None
    assert model._bounds_statistics["anchored_auto_scope"] == "no time"


@pytest.mark.parametrize("cap,expected_probe", [(0, False), (0.5, True), (10, True)])
def test_optional_half_covered_probe_respects_remaining_budget(monkeypatch, cap, expected_probe):
    G, solution = three_bubbles()
    model = AnchoredSplitAutoMFD(G, "flow", weight_type=int, anchored_split_probe_time_limit=cap,
        optimization_options={"optimize_with_greedy": False, "optimize_with_split_weights": True},
        solver_options={"external_solver": "highs", "threads": 1, "tolerance": 1e-6, "time_limit": 10})
    incumbent = _GivenDecomposition(model, solution, solution["weights"])
    monkeypatch.setattr(model, "_best_incumbent", lambda: incumbent)
    data = model._prepare_anchored_split(9)
    # Deliberately retain only a weaker valid deduction: three of the six
    # incomparable forced edges. The native builder still derives its own rows.
    data["required_free"] = 3
    model._lowerbound_k = 9
    status, found = model._decide_split_k(9)
    decisions = model._bounds_statistics.get("anchored_auto_decisions", [])
    assert bool(decisions) == expected_probe
    if expected_probe:
        assert status == "solved" and found.is_valid_solution()
        assert decisions[0]["stage"] == "probe"
        assert 0 < decisions[0]["budget"] <= min(cap, 2.5)


@pytest.mark.parametrize("required,cap,expected", [(6, 1, True), (3, 1, False), (6, 0, False)])
def test_static_pair_prepass_only_in_explicit_saturated_stage(monkeypatch, required, cap, expected):
    from flowpaths.utils import splitweights
    G, solution = three_bubbles()
    model = AnchoredSplitAutoMFD(G, "flow", weight_type=int,
        anchored_split_probe_time_limit=15, anchored_split_static_pair_time_limit=cap,
        optimization_options={"optimize_with_greedy": False, "optimize_with_split_weights": True},
        solver_options={"external_solver": "highs", "threads": 1, "tolerance": 1e-6, "time_limit": 10})
    incumbent = _GivenDecomposition(model, solution, solution["weights"])
    monkeypatch.setattr(model, "_best_incumbent", lambda: incumbent)
    model._prepare_anchored_split(9)["required_free"] = required
    model._lowerbound_k = 9
    original = splitweights.SplitMFDWModel
    requests = []

    def build(*args, **kwargs):
        requests.append(kwargs.get("static_pair_time_limit", 0))
        return original(*args, **kwargs)

    monkeypatch.setattr(splitweights, "SplitMFDWModel", build)
    status, found = model._decide_split_k(9)
    assert status == "solved" and found.is_valid_solution()
    assert len(requests) == 1
    assert bool(requests[0]) == expected
    assert requests[0] <= 0.5  # Also below the hard one-second preprocessing cap.

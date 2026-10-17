"""Exercise real run_probe and MFDWModel construction with a deterministic clock."""
from types import SimpleNamespace

import networkx as nx
import pytest

from flowpaths.utils import mfdbounds, restrictedweights, timebudget
from flowpaths.utils.solverwrapper import ModelBuildTimeLimitError


@pytest.mark.parametrize("constructor,build,cap,fraction,build_cap,native,fallback", [
    (0, 8, None, 1, None, 2, .001),  # Original failure: native incorrectly received ten more seconds.
    (2, 3, None, 1, None, 5, .001),  # Constructor work also belongs to the deadline.
    (0, 4, 6, 1, None, 2, 4),       # Probe deadline is tighter than parent deadline.
    (0, 8, 15, 2, None, 2, .001),   # Parent remains binding even for fraction > 1.
    (2, 5, 6, 1, None, None, 3),    # Cooperative build overrun must not start native solve.
    (0, 4, 6, 1, 3, None, 6),       # Short build cap returns the remaining budget to fallback.
    (10, 0, None, 1, None, None, .001), # Constructor exhausts all time; no solver is constructed.
])
def test_real_inner_mfdw_probe_charges_all_stages(monkeypatch, constructor, build, cap,
                                                fraction, build_cap, native, fallback):
    clock = SimpleNamespace(now=100.0)
    timer = SimpleNamespace(perf_counter=lambda: clock.now)
    for module in (mfdbounds, restrictedweights, timebudget):
        monkeypatch.setattr(module, "time", timer)
    G = nx.DiGraph()
    G.add_edge("s", "t", flow=5)

    class Parent:
        time_limit = 10
        solve_time_start = 100
        solve_time_elapsed = property(lambda self: clock.now - self.solve_time_start)

    parent = Parent()
    parent.G, parent.flow_attr, parent.weight_type = G, "flow", int
    parent.edges_to_ignore, parent.subpath_constraints = [], []
    parent.optimization_options = {"optimize_with_restricted_weights_probe": True,
        "restricted_weights_engine": "mfdw", "restricted_weights_set": [[1]] if build_cap else [[1], [1, 2]],
        "restricted_weights_time_limit": cap, "restricted_weights_time_fraction": fraction}
    parent.solver_options = {"time_limit": 10}
    if build_cap is not None:
        parent.solver_options["build_time_limit"] = build_cap
    parent._bounds_statistics = {}
    parent._lowerbound_k = 2
    fallback_solver = SimpleNamespace(time_limit=10)
    fallback_solver.set_time_limit = lambda value: setattr(fallback_solver, "time_limit", value)
    fd = SimpleNamespace(G=G, solver=fallback_solver, solve_statistics={}, is_solved=lambda: False)

    original_flows = mfdbounds.get_constrained_flows

    def constructor_work(*args, **kwargs):
        clock.now += constructor
        return original_flows(*args, **kwargs)

    monkeypatch.setattr(mfdbounds, "get_constrained_flows", constructor_work)
    options_seen, native_limits = [], []

    class Solver:
        def __init__(self, **options):
            options_seen.append(options)
            self.time_limit = options["time_limit"]
            self.build_limit = options["build_time_limit"]

        def add_variables(self, indexes, **kwargs):
            clock.now += build
            if build_cap is not None and build > self.build_limit:
                raise ModelBuildTimeLimitError("simulated native builder checkpoint")
            return dict.fromkeys(indexes, 0)

        quicksum = staticmethod(sum)
        add_constraint = lambda self, *args, **kwargs: None
        set_objective = lambda self, *args, **kwargs: None
        get_model_status = lambda self: "kTimeLimit"
        has_feasible_solution = lambda self: False

        def set_time_limit(self, limit):
            self.time_limit = limit

        def optimize(self):
            native_limits.append(self.time_limit)
            clock.now += self.time_limit

    monkeypatch.setattr(mfdbounds.sw, "SolverWrapper", Solver)
    assert restrictedweights.run_probe(parent, fd, 2) is fd
    assert native_limits == ([] if native is None else [native])
    assert fallback_solver.time_limit == pytest.approx(fallback)
    assert parent._lowerbound_k == 2
    assert parent._bounds_statistics["restricted_weights_probe_calls"] == 1
    assert "restricted_weights_probe_certified" not in parent._bounds_statistics
    if constructor >= 10:
        assert not options_seen
    else:
        expected_build = min(10, cap if cap is not None else 10) - constructor
        if build_cap is not None:
            expected_build = min(expected_build, build_cap)
        assert options_seen[0]["build_time_limit"] == expected_build


@pytest.mark.parametrize("fraction,cap", [(0, 10), (1, 0)])
def test_disabled_probe_with_unlimited_parent_starts_no_candidate(monkeypatch, fraction, cap):
    parent = SimpleNamespace(time_limit=float("inf"), solve_time_elapsed=0,
        optimization_options={"optimize_with_restricted_weights_probe": True,
            "restricted_weights_time_fraction": fraction, "restricted_weights_time_limit": cap},
        _bounds_statistics={}, subpath_constraints=[], solver_options={})
    fd = SimpleNamespace(is_solved=lambda: False)
    monkeypatch.setattr(restrictedweights, "candidate_weights",
        lambda *args, **kwargs: pytest.fail("disabled probe must not prepare candidates"))
    assert restrictedweights.run_probe(parent, fd, 2) is fd
    assert parent._restricted_weights == []

"""The DAG MFD fallback must share one wall budget with its decision stages."""
import importlib
from types import SimpleNamespace

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import timebudget
from flowpaths.utils.solverwrapper import ModelBuildTimeLimitError

mfd_module = importlib.import_module("flowpaths.minflowdecomp")


def fake_loop(monkeypatch, *, limit=20, costs=None, build_limit=None, fail_at=None):
    costs = costs or {}
    clock = SimpleNamespace(now=100.0)
    timer = SimpleNamespace(perf_counter=lambda: clock.now)
    monkeypatch.setattr(mfd_module, "time", timer)
    monkeypatch.setattr(timebudget, "time", timer)
    calls = []

    def stage(name):
        calls.append(name)
        clock.now += costs.get(name, 0)
        if name == fail_at:
            raise ModelBuildTimeLimitError("simulated build deadline")

    graph = nx.DiGraph()
    graph.add_edge("s", "t", flow=1)
    solver_options = {} if limit is None else {"time_limit": limit}
    if build_limit is not None:
        solver_options["build_time_limit"] = build_limit
    model = fp.MinFlowDecomp(
        graph, "flow", weight_type=int, solver_options=solver_options,
        optimization_options={"optimize_with_component_split": False, "use_safe_lists_lowerbound": True,
                              "safe_lists_lowerbound_first": False})
    monkeypatch.setattr(model, "_constraint_flow_is_infeasible", lambda: False)
    monkeypatch.setattr(model, "_best_incumbent", lambda: None)
    # no known decomposition at all (otherwise the split stage is skipped once the greedy meets k)
    monkeypatch.setattr(model, "_greedy_num_paths", lambda: None)

    def lowerbound():
        stage("lowerbound")
        return 1

    def split(parent, k):
        stage("split")
        return None, None

    observed = {}

    def cover(k, options):
        observed["cover_options"] = options.copy()
        stage("cover")
        return False

    def propagate(parent, k):
        stage("propagate")
        return False

    class Child:
        def __init__(self, options):
            self.solver = SimpleNamespace(time_limit=options.get("time_limit", float("inf")),
                                          get_model_status=lambda: "kTimeLimit")
            self.solver.set_time_limit = lambda value: setattr(self.solver, "time_limit", value)

        def is_solved(self):
            return False

        def solve(self):
            # Match the shared solve core: lazy construction precedes the final budget refresh.
            stage("lazy_rows")
            timebudget.apply_to_solver(self)
            observed["native_limit"] = self.solver.time_limit
            stage("solve")
            return False

    def build(k, options, solver_options):
        observed["build_options"] = solver_options.copy()
        stage("build")
        return Child(solver_options)

    def safety(child, k):
        stage("safety")
        return k

    def probe(parent, child, k):
        stage("probe")
        return child

    monkeypatch.setattr(model, "get_lowerbound_k", lowerbound)
    monkeypatch.setattr(model, "_constrained_cover_is_infeasible", cover)
    monkeypatch.setattr(model, "_new_kflowdecomp_model", build)
    monkeypatch.setattr(model, "_safe_lists_lowerbound", safety)
    monkeypatch.setattr(mfd_module.splitweights, "mfd_decide_k", split)
    monkeypatch.setattr(mfd_module.safetypropagation, "mfd_k_is_infeasible", propagate)
    monkeypatch.setattr(mfd_module.restrictedweights, "run_probe", probe)
    return model, observed, calls


def test_split_cover_build_probe_and_lazy_rows_share_one_budget(monkeypatch):
    model, observed, calls = fake_loop(monkeypatch, costs={
        "lowerbound": 2, "split": 3, "cover": 2, "propagate": 1,
        "build": 2, "safety": 1, "probe": 3, "lazy_rows": 1})
    assert model.solve() is False
    assert observed["cover_options"]["time_limit"] == 15
    assert observed["build_options"]["time_limit"] == 12
    assert observed["build_options"]["build_time_limit"] == 12
    assert observed["native_limit"] == 5
    assert calls[-1] == "solve"
    assert model.solver_options == {"time_limit": 20}


@pytest.mark.parametrize("exhaust_at,next_stage", [
    ("lowerbound", "split"), ("split", "cover"), ("cover", "propagate"),
    ("propagate", "build"), ("build", "safety"), ("safety", "probe"), ("probe", "lazy_rows")])
def test_exhausted_stage_does_not_start_another_model(monkeypatch, exhaust_at, next_stage):
    model, observed, calls = fake_loop(monkeypatch, costs={exhaust_at: 20})
    assert model.solve() is False
    assert next_stage not in calls
    assert "native_limit" not in observed
    assert model.solve_statistics["time_limit_reached_k"] == 1


@pytest.mark.parametrize("fail_at", ["cover", "propagate", "build", "probe", "lazy_rows"])
def test_build_timeout_in_later_stages_is_an_unknown_decision(monkeypatch, fail_at):
    model, observed, calls = fake_loop(monkeypatch, fail_at=fail_at)
    assert model.solve() is False
    assert not model.is_solved()
    assert model.solve_statistics["build_time_limit_reached_k"] == 1
    assert "native_limit" not in observed


@pytest.mark.parametrize("split_cost", [3, 20])
def test_split_build_timeout_falls_back_only_while_time_remains(monkeypatch, split_cost):
    model, observed, calls = fake_loop(monkeypatch, costs={"split": split_cost}, fail_at="split")
    assert model.solve() is False
    assert model._bounds_statistics["split_weights_build_time_limit_reached_k"] == 1
    if split_cost == 20:
        assert "cover" not in calls
        assert "native_limit" not in observed
    else:
        assert observed["native_limit"] == 17


def test_explicit_shorter_build_limit_is_preserved(monkeypatch):
    model, observed, _ = fake_loop(monkeypatch, build_limit=2)
    assert model.solve() is False
    assert observed["cover_options"]["build_time_limit"] == 2
    assert observed["build_options"]["build_time_limit"] == 2


def test_unlimited_loop_keeps_unlimited_children(monkeypatch):
    model, observed, _ = fake_loop(monkeypatch, limit=None, costs={"split": 30, "build": 30})
    assert model.solve() is False
    assert "time_limit" not in observed["build_options"]
    assert "build_time_limit" not in observed["build_options"]
    assert observed["native_limit"] == float("inf")


@pytest.mark.parametrize("build_cost,expected_native_limit", [(4, 11), (15, None)])
def test_cover_check_charges_its_own_construction(monkeypatch, build_cost, expected_native_limit):
    clock = SimpleNamespace(now=105.0)
    timer = SimpleNamespace(perf_counter=lambda: clock.now)
    monkeypatch.setattr(mfd_module, "time", timer)
    monkeypatch.setattr(timebudget, "time", timer)
    graph = nx.DiGraph()
    graph.add_edge("s", "t", flow=1)
    model = fp.MinFlowDecomp(graph, "flow", weight_type=int, solver_options={"time_limit": 20})
    model.solve_time_start = 100.0
    monkeypatch.setattr(model, "_uses_constrained_width", lambda: True)
    monkeypatch.setattr(model, "_constrained_width_items", lambda st_graph: None)
    native_limits = []

    class Cover:
        def __init__(self, **kwargs):
            clock.now += build_cost
            self.solver = SimpleNamespace(time_limit=kwargs["solver_options"]["time_limit"],
                                          get_model_status=lambda: "kTimeLimit")
            self.solver.set_time_limit = lambda value: setattr(self.solver, "time_limit", value)

        def is_solved(self):
            return False

        def solve(self):
            timebudget.apply_to_solver(self)
            native_limits.append(self.solver.time_limit)

    monkeypatch.setattr(mfd_module.kpathcover, "kPathCover", Cover)
    assert model._constrained_cover_is_infeasible(1, {"time_limit": 15}) is False
    assert native_limits == ([] if expected_native_limit is None else [expected_native_limit])

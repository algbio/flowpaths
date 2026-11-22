"""The optional second MFDW is a bounded primal probe, never a lower bound."""
import time
import json
from types import SimpleNamespace

import networkx as nx
import pytest

from flowpaths.research import junctionrescue
from test_junction_schedule import Witness


def prepared(monkeypatch, solver="highs"):
    G = nx.DiGraph()
    for e in [("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")]:
        G.add_edge(*e, flow=2)
    m = junctionrescue.JunctionRescueMFD(G, "flow", weight_type=int,
        solver_options={"external_solver": solver, "threads": 1, "time_limit": 10, "tolerance": 1e-6})
    m.solve_time_start = time.perf_counter()
    m._catfish_model = Witness(dict(paths=[["s", "a", "t"], ["s", "b", "t"], ["s", "b", "t"]], weights=[2, 1, 1]))
    m._junction_original_attempts = [(1, 3, (1, 2))]
    monkeypatch.setattr(m, "_greedy_num_paths", lambda: None)
    monkeypatch.setattr(m, "get_lowerbound_k", lambda: 2)
    return m


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_native_rescue_is_valid_and_bounded(monkeypatch, solver):
    m = prepared(monkeypatch, solver)
    m._try_junction_rescue(4)
    assert m._bounds_statistics["junction_rescue_status"] == "improved"
    assert m._mfdw_model.is_valid_solution()
    assert len(m._mfdw_model.get_solution()["paths"]) == 2
    assert m._bounds_statistics["junction_rescue_seconds"] <= m._bounds_statistics["junction_rescue_budget"]
    m._accept_decomposition(m._mfdw_model)
    json.dumps(m.solve_statistics, default=str)  # acceptance must not create a cycle
    assert m.solve_statistics["junction_rescue_native"]["mfdw_num_paths"] == 2
    m._try_junction_rescue(4)
    assert "already tried" in m._bounds_statistics["junction_rescue_status"]


@pytest.mark.parametrize("reason", ["not_improved", "gap", "unchanged", "certified", "disabled"])
def test_gate_skips_without_model(monkeypatch, reason):
    m = prepared(monkeypatch)
    previous = 3 if reason == "not_improved" else 4
    if reason == "gap": monkeypatch.setattr(m, "get_lowerbound_k", lambda: 1)
    if reason == "certified": monkeypatch.setattr(m, "get_lowerbound_k", lambda: 3)
    if reason == "disabled": m._junction_rescue_cap = 0
    if reason == "unchanged":
        flows = junctionrescue.mfdbounds.get_constrained_flows(m._st_graph(), "flow", [])
        values = set(junctionrescue.mfdbounds.get_mfdw_default_weights(flows)) | {1, 2}
        m._junction_original_attempts = [(1, 2, tuple(sorted(values)))]
    monkeypatch.setattr(junctionrescue.mfdbounds, "MFDWModel", lambda *a, **kw: pytest.fail("gate created a native model"))
    m._try_junction_rescue(previous)
    assert not m._junction_rescue_used


def test_infeasible_probe_does_not_raise_lowerbound(monkeypatch):
    m = prepared(monkeypatch); m._lowerbound_k = 2
    child = SimpleNamespace(solve=lambda: False, is_solved=lambda: False, solve_statistics={"mfdw_status": "kInfeasible"})
    monkeypatch.setattr(junctionrescue.mfdbounds, "MFDWModel", lambda *a, **kw: child)
    m._try_junction_rescue(4)
    assert m._lowerbound_k == 2 and m._mfdw_model is None
    assert m._bounds_statistics["junction_rescue_status"] == "no improved primal"


def test_preparation_and_construction_use_remaining_budget(monkeypatch):
    m = prepared(monkeypatch)
    clock = SimpleNamespace(now=109.0)
    m.solve_time_start = 100.0
    timer = SimpleNamespace(perf_counter=lambda: clock.now)
    monkeypatch.setattr(junctionrescue, "time", timer)
    import importlib
    monkeypatch.setattr(importlib.import_module("flowpaths.minflowdecomp"), "time", timer)
    calls = []
    def constructor(*args, **options):
        calls.append(options["solver_options"]["time_limit"])
        clock.now += .3
        return SimpleNamespace(solve=lambda: pytest.fail("native solve after stage deadline"))
    monkeypatch.setattr(junctionrescue.mfdbounds, "MFDWModel", constructor)
    m._try_junction_rescue(4)
    assert calls == pytest.approx([.2])
    assert m._bounds_statistics["junction_rescue_status"] == "time limit"


@pytest.mark.parametrize("kwargs", [{"junction_mfdw_rescue_time_limit": -1},
    {"junction_mfdw_rescue_time_limit": float("nan")}, {"junction_mfdw_rescue_max_gap": 0}])
def test_invalid_knobs(kwargs):
    with pytest.raises(ValueError):
        junctionrescue.JunctionRescueMFD(None, "flow", **kwargs)

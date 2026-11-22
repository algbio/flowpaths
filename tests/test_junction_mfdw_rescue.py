"""A refined new-weight MFDW retry supplies only a validated upper bound."""
import importlib
import json
import time
from types import SimpleNamespace

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import automode, mfdbounds
from test_auto_mode import _features
from test_junction_schedule import Witness

module = importlib.import_module("flowpaths.minflowdecomp")


def prepared(monkeypatch, solver="highs", **options):
    G = nx.DiGraph()
    for e in [("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")]:
        G.add_edge(*e, flow=2)
    m = fp.MinFlowDecomp(G, "flow", weight_type=int,
        optimization_options={"optimize_with_junction_mfdw_rescue": True, **options},
        solver_options={"external_solver": solver, "threads": 1, "time_limit": 10, "tolerance": 1e-6})
    m.solve_time_start = time.perf_counter()
    m._catfish_model = Witness(dict(paths=[["s", "a", "t"], ["s", "b", "t"], ["s", "b", "t"]], weights=[2, 1, 1]))
    m._junction_original_mfdw = (1, 3, frozenset({1}))
    monkeypatch.setattr(m, "_greedy_num_paths", lambda: None)
    monkeypatch.setattr(m, "get_lowerbound_k", lambda: 2)
    return m


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_new_weight_native_retry_and_acceptance(monkeypatch, solver):
    m = prepared(monkeypatch, solver)
    m._rescue_junction_mfdw(4)
    assert m._bounds_statistics["junction_rescue_status"] == "improved"
    assert m._bounds_statistics["junction_rescue_new_weights"] == [2]
    solution = m._mfdw_model.get_solution()
    assert len(solution["paths"]) == 2  # the two disjoint branches are an independent lower bound
    rebuilt = dict.fromkeys(m.G.edges, 0)
    for path, weight in zip(solution["paths"], solution["weights"]):
        assert path[0] == "s" and path[-1] == "t" and weight == int(weight) and weight > 0
        for edge in zip(path, path[1:]): rebuilt[edge] += weight
    assert all(value == m.G.edges[edge]["flow"] for edge, value in rebuilt.items())
    assert m._bounds_statistics["junction_rescue_seconds"] <= m._bounds_statistics["junction_rescue_budget"]
    m._accept_decomposition(m._mfdw_model)
    json.dumps(m.solve_statistics, default=str)
    m._rescue_junction_mfdw(4)
    assert "already tried" in m._bounds_statistics["junction_rescue_status"]


@pytest.mark.parametrize("reason", ["no_new_weight", "not_improved", "gap", "certified", "zero_cap", "no_original", "second_run"])
def test_skips_without_native_model(monkeypatch, reason):
    m = prepared(monkeypatch)
    previous = 3 if reason == "not_improved" else 4
    if reason == "no_new_weight": m._junction_original_mfdw = (1, 3, frozenset({1, 2}))
    if reason == "gap": monkeypatch.setattr(m, "get_lowerbound_k", lambda: 1)
    if reason == "certified": monkeypatch.setattr(m, "get_lowerbound_k", lambda: 3)
    if reason == "zero_cap": m.optimization_options["junction_mfdw_rescue_time_limit"] = 0
    if reason == "no_original": m._junction_original_mfdw = None
    if reason == "second_run": m.optimization_options["catfish_mfdw_weights"] = "second_run"
    monkeypatch.setattr(m, "_run_mfdw", lambda *a, **kw: pytest.fail("ineligible retry"))
    m._rescue_junction_mfdw(previous)
    assert not m._junction_rescue_used
    if reason == "no_new_weight": assert m._bounds_statistics["junction_rescue_status"] == "no new weight"


def test_default_domain_recorded_in_full(monkeypatch):
    m = prepared(monkeypatch)
    m._run_mfdw(1, 1, None, key="mfdw")
    expected = frozenset(mfdbounds.get_mfdw_default_weights(mfdbounds.get_constrained_flows(m._st_graph(), "flow", [])))
    assert m._junction_original_mfdw == (1, 1, expected)


@pytest.mark.parametrize("invalid_primal", [False, True])
def test_restricted_infeasibility_and_invalid_primal_do_not_raise_lb(monkeypatch, invalid_primal):
    m = prepared(monkeypatch); m._lowerbound_k = 2
    child = SimpleNamespace(solve=lambda: None, is_solved=lambda: invalid_primal,
        is_valid_solution=lambda **kw: False,
        solve_statistics={"mfdw_status": "kOptimal" if invalid_primal else "kInfeasible"})
    monkeypatch.setattr(mfdbounds, "MFDWModel", lambda *a, **kw: child)
    m._rescue_junction_mfdw(4)
    assert m._lowerbound_k == 2 and m._mfdw_model is None
    assert m._bounds_statistics["junction_rescue_status"] == "no improved primal"


@pytest.mark.parametrize("phase", ["preparation", "construction", "solve", "validation", "extraction"])
def test_original_deadline_is_not_refreshed(monkeypatch, phase):
    m = prepared(monkeypatch); m.solve_time_start = 100.0
    clock = SimpleNamespace(now=109.0)
    monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    calls = []
    original_weights = mfdbounds.get_mfdw_default_weights
    def prepare(flows):
        if phase == "preparation": clock.now += .3
        return original_weights(flows)
    monkeypatch.setattr(mfdbounds, "get_mfdw_default_weights", prepare)
    def constructor(**kw):
        calls.append(kw)
        assert kw["deadline"] == pytest.approx(109.2)
        assert kw["solver_options"]["time_limit"] <= .2 + 1e-12
        if phase == "construction": clock.now += .3
        def solve():
            assert phase != "construction"
            if phase == "solve": clock.now += .3
        def valid(**kw):
            if phase == "validation": clock.now += .3
            return True
        def extract():
            if phase == "extraction": clock.now += .3
            return {"paths": [["s", "a", "t"], ["s", "b", "t"]], "weights": [2, 2]}
        return SimpleNamespace(solve=solve, solve_statistics={}, is_solved=lambda: True,
                               is_valid_solution=valid, get_solution=extract)
    monkeypatch.setattr(mfdbounds, "MFDWModel", constructor)
    m._rescue_junction_mfdw(4)
    assert m._bounds_statistics["junction_rescue_status"] == "time limit"
    assert m._mfdw_model is None
    assert len(calls) == (phase != "preparation")


def test_inner_mfdw_absolute_deadline_charges_constructor(monkeypatch):
    m = prepared(monkeypatch)
    clock = SimpleNamespace(now=101.0)
    monkeypatch.setattr(mfdbounds, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    stdag = importlib.import_module("flowpaths.stdag"); original = stdag.stDAG
    def slow_stdag(G):
        clock.now += 8.0
        return original(G)
    monkeypatch.setattr(stdag, "stDAG", slow_stdag)
    inner = mfdbounds.MFDWModel(m.G, "flow", solver_options={"time_limit": 20}, deadline=110.0)
    assert inner._remaining_time() == 1.0
    clock.now = 110.1
    assert not inner.solve() and inner.solver is None
    assert inner.solve_statistics["mfdw_status"] == "kTimeLimit"


def test_auto_gate_and_explicit_optout():
    f = _features(width=10, gap=2, m=100)
    key = "optimize_with_junction_mfdw_rescue"
    selected, report = automode.resolve_options("mfd", f, {"mode": "auto"})
    assert selected[key]
    selected, report = automode.resolve_options("mfd", f, {"mode": "auto", key: False})
    assert not selected[key]
    selected, _ = automode.resolve_options("mfd", _features(width=9, gap=2, m=100), {"mode": "auto"})
    assert not selected[key]
    assert not fp.MinFlowDecomp.optimize_with_junction_mfdw_rescue


@pytest.mark.parametrize("cap", [-1, float("nan"), float("inf"), True])
def test_invalid_budget_option(monkeypatch, cap):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        prepared(monkeypatch, junction_mfdw_rescue_time_limit=cap)


def test_textual_false_cannot_enable_the_retry(monkeypatch):
    with pytest.raises(ValueError, match="optimize_with_junction_mfdw_rescue"):
        prepared(monkeypatch, optimize_with_junction_mfdw_rescue="False")


def test_explicit_optout_does_not_dispatch(monkeypatch):
    from test_junction_schedule import model
    m, initial, improved = model(monkeypatch)
    m.optimization_options["optimize_with_junction_mfdw_rescue"] = False
    monkeypatch.setattr(m, "_solve_with_mfdw", lambda *a: None)
    monkeypatch.setattr(module.junctionrefinement, "refine", lambda *a: improved)
    monkeypatch.setattr(m, "_rescue_junction_mfdw", lambda *a: pytest.fail("explicitly disabled rescue"))
    assert m.solve()

"""Tests of the fixes found on the IsoQuant 4.1 SIRV intron graphs (notes/34, REPORT §5 E54-E58).

- E54: HiGHS' QP solver cycles on the continuous "l2" QP of MinErrorFlow; the QP is retried with a scaled objective.
- E55: a failed "l2" QP is reported by solve() (returns False) instead of raising in the constructor, and the QP and the
  MILP windows share the time limit.
- E56: the time limit is the budget of the whole model, from its construction (utils/timebudget.py).
- E57: the constrained-width lower bound of kMinPathError (NumPathsOptimization) falls back to a lower bound when
  MinPathCover does not finish, instead of raising.
- E58: the incumbent of a model stopped at the time limit is reported in the vertex names of the input graph.
"""
import json
import os
import time

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths import minpathcover as mpcmod
from flowpaths import stdag
from flowpaths.utils import timebudget

HERE = os.path.dirname(os.path.abspath(__file__))


def sirv3_graph():
    with open(os.path.join(HERE, "data", "isoquant_sirv3_r9full.json")) as h:
        data = json.load(h)
    G = nx.DiGraph()
    for v, w in data["vertices"]:
        G.add_node(v, flow=w)
    G.add_edges_from(data["edges"])
    return G


def small_node_graph():
    G = nx.DiGraph()
    for v, w in {"a": 10, "b": 7, "c": 3, "d": 7, "e": 3, "f": 10}.items():
        G.add_node(v, flow=w)
    G.add_edges_from([("a", "b"), ("a", "c"), ("b", "d"), ("c", "e"), ("d", "f"), ("e", "f")])
    return G


# ------------------------------------------------------------------ E54 / E55
def test_l2_highs_qp_cycling_is_avoided():
    G = sirv3_graph()
    start = time.perf_counter()
    mef = fp.MinErrorFlow(G, "flow", flow_attr_origin="node", weight_type=int, error_norm="l2",
                          solver_options={"external_solver": "highs", "threads": 1, "time_limit": 30})
    assert mef.solve()
    assert time.perf_counter() - start < 30
    assert mef.solve_statistics["l2_continuous_status"] == "kOptimal"
    # the first attempt hits the QP iteration limit, the scaled objective solves it
    assert mef.solve_statistics["l2_continuous_attempts"] >= 2
    # the continuous optimum (Gurobi: 36900595.5997)
    assert abs(mef.solve_statistics["l2_continuous_objective_value"] - 36900595.5997) < 1


def test_l2_failed_qp_is_reported_by_solve(monkeypatch):
    monkeypatch.setattr(fp.MinErrorFlow, "_optimize_l2_continuous_qp", lambda self: "kTimeLimit")
    mef = fp.MinErrorFlow(small_node_graph(), "flow", flow_attr_origin="node", weight_type=int, error_norm="l2",
                          solver_options={"external_solver": "highs", "time_limit": 5})
    assert mef.solve() is False
    assert not mef.is_solved()
    assert mef.solve_statistics["l2_continuous_status"] == "kTimeLimit"
    assert mef.solve_statistics["milp_solver_status"] == "l2_continuous_kTimeLimit"


def test_l2_time_limit_shared_with_the_windows(monkeypatch):
    # The QP took (fictitiously) the whole time limit: the windows are not solved
    G = small_node_graph()
    mef = fp.MinErrorFlow(G, "flow", flow_attr_origin="node", weight_type=int, error_norm="l2",
                          solver_options={"external_solver": "highs", "time_limit": 5})
    mef._l2_start_time -= 10
    assert mef.solve() is False
    assert mef.solve_statistics["milp_solver_status"] == "kTimeLimit"


def test_l2_unchanged_on_easy_instance():
    G = small_node_graph()
    for solver in ("highs",):
        mef = fp.MinErrorFlow(G, "flow", flow_attr_origin="node", weight_type=int, error_norm="l2",
                              solver_options={"external_solver": solver, "time_limit": 30})
        assert mef.solve()
        assert mef.get_solution()["error"] == 0
        assert mef.solve_statistics["l2_continuous_attempts"] == 1


# ------------------------------------------------------------------ E56
def test_timebudget_helpers():
    class M:
        pass
    m = M()
    assert timebudget.remaining(m) == float("inf")
    timebudget.start(m, {"time_limit": 10})
    assert 9 < timebudget.remaining(m) <= 10
    m._time_budget_start -= 20
    assert timebudget.remaining(m) < 0
    assert timebudget.solver_options(m, {"time_limit": 10, "threads": 1}) == {"time_limit": timebudget.MIN_TIME_LIMIT, "threads": 1}
    n = M()
    timebudget.start(n, {})
    assert timebudget.solver_options(n, {"threads": 1}) == {"threads": 1}
    assert timebudget.apply_to_solver(n)


def test_time_budget_counts_the_constructor(monkeypatch):
    # A constrained width that takes longer than the time limit (simulated): the solve stops at once
    original = stdag.stDAG.get_width

    def slow_width(self, *args, **kwargs):
        if kwargs.get("subpath_constraints"):
            time.sleep(1.5)
        return original(self, *args, **{k: v for k, v in kwargs.items() if k not in ("subpath_constraints",)})
    monkeypatch.setattr(stdag.stDAG, "get_width", slow_width)
    G = small_node_graph()
    start = time.perf_counter()
    model = fp.kLeastAbsErrors(G, "flow", k=None, flow_attr_origin="node", weight_type=int,
                               subpath_constraints=[["a", "b", "d"]],
                               solver_options={"external_solver": "highs", "time_limit": 1})
    assert model.solve() is False
    assert time.perf_counter() - start < 3
    assert model.solve_statistics.get("time_budget_exhausted_before_solve")


def test_time_budget_does_not_change_normal_solves():
    G = small_node_graph()
    model = fp.kLeastAbsErrors(G, "flow", k=None, flow_attr_origin="node", weight_type=int,
                               subpath_constraints=[["a", "b", "d"]],
                               solver_options={"external_solver": "highs", "time_limit": 30})
    assert model.solve()
    assert sorted(map(tuple, model.get_solution()["paths"])) == [("a", "b", "d", "f"), ("a", "c", "e", "f")]


# ------------------------------------------------------------------ E57
def _timeout_mpc(monkeypatch, proven_k):
    def fake_solve(self):
        self.solve_time_start = time.perf_counter()
        self._incumbent_k = None
        self._proven_lowerbound_k = proven_k
        return False
    monkeypatch.setattr(mpcmod.MinPathCover, "solve", fake_solve)


def test_get_width_lower_bound_on_timeout(monkeypatch):
    G = small_node_graph()
    st = stdag.stDAG(G)
    unconstrained = st.get_width()
    _timeout_mpc(monkeypatch, proven_k=unconstrained + 3)
    with pytest.raises(ValueError):
        st.get_width(subpath_constraints=[["a", "b"]], on_timeout="raise")
    assert st.get_width(subpath_constraints=[["a", "b"]], on_timeout="lower_bound") == unconstrained + 3
    assert st.constrained_width_statistics["constrained_width_status"] == "lower_bound"
    _timeout_mpc(monkeypatch, proven_k=None)
    assert st.get_width(subpath_constraints=[["a", "b"]], on_timeout="lower_bound") == unconstrained


def test_kmpe_lowerbound_and_npo_do_not_raise(monkeypatch):
    _timeout_mpc(monkeypatch, proven_k=None)
    G = small_node_graph()
    kw = dict(flow_attr_origin="node", weight_type=int, subpath_constraints=[["a", "b", "d"]],
              solver_options={"external_solver": "highs", "time_limit": 10})
    model = fp.kMinPathError(G, "flow", k=2, **kw)
    assert model.get_lowerbound_k() >= 1
    npo = fp.NumPathsOptimization(model_type=fp.kMinPathError, stop_on_delta_rel=0.1, time_limit=20, G=G, flow_attr="flow", **kw)
    assert npo.solve()


def test_npo_lowerbound_time_fraction(monkeypatch):
    seen = {}
    original = fp.kMinPathError.get_lowerbound_k

    def spy(self):
        seen["time_limit"] = self.solver_options.get("time_limit")
        return original(self)
    monkeypatch.setattr(fp.kMinPathError, "get_lowerbound_k", spy)
    G = small_node_graph()
    npo = fp.NumPathsOptimization(model_type=fp.kMinPathError, stop_on_delta_rel=0.1, time_limit=40, G=G, flow_attr="flow",
                                  flow_attr_origin="node", weight_type=int, subpath_constraints=[["a", "b", "d"]],
                                  solver_options={"external_solver": "highs", "time_limit": 30})
    npo.get_lowerbound_k()
    assert seen["time_limit"] == pytest.approx(fp.NumPathsOptimization.lowerbound_time_fraction * 40)


# ------------------------------------------------------------------ E58
@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kMinPathError])
def test_incumbent_in_input_vertex_names(cls):
    G = small_node_graph()
    model = cls(G, "flow", k=2, flow_attr_origin="node", weight_type=int,
                solver_options={"external_solver": "highs", "time_limit": 30})
    assert model.solve()
    # The optimal solution stored as if it were the incumbent of a time-out
    model._store_incumbent_solution()
    incumbent = model.get_incumbent_solution()
    solution = model.get_solution()
    assert all(not str(v).endswith((".0", ".1")) for p in incumbent["paths"] for v in p)
    assert sorted(zip(map(tuple, incumbent["paths"]), incumbent["weights"])) == \
        sorted(zip(map(tuple, solution["paths"]), solution["weights"]))
    # the internal paths stay available (node-expanded graph)
    assert all(str(v).endswith((".0", ".1")) for p in incumbent["_paths_internal"] for v in p)

"""
Tests of the MFDW retry after the junction refinement in MinFlowDecomp (optimize_with_junction_mfdw_rescue): it runs
once, only after a strict improvement to gap one with a new weight, within a fraction of the remaining time, gives an
upper bound only (never raises the lower bound), and the optimum is the same on vs off with HiGHS and Gurobi.
"""
import time
from types import SimpleNamespace

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import mfdbounds

from test_contraction import random_graph, gurobi_available
from test_junction_refinement import Witness, replay

@pytest.fixture(autouse=True)
def _extended_mode(monkeypatch):
    """These tests are about optimizations that are only in the mode "extended" with CP-SAT and Gurobi."""
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")


SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])




def prepared(monkeypatch, solver="highs", **options):
    G = nx.DiGraph()
    for e in [("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")]:
        G.add_edge(*e, flow=2)
    m = fp.MinFlowDecomp(G, "flow", weight_type=int,
        optimization_options={"optimize_with_junction_mfdw_rescue": True, **options},
        solver_options={"external_solver": solver, "threads": 1, "time_limit": 10, "tolerance": 1e-6})
    m.solve_time_start = time.perf_counter()
    m._catfish_model = Witness(dict(paths=[["s", "a", "t"], ["s", "b", "t"], ["s", "b", "t"]], weights=[2, 1, 1]))
    m._add_incumbent("catfish", m._catfish_model)
    m._mfdw_run = ({1}, 3)
    m._mfdw_lowerbound = 1
    m._upper_before_refinement = 4
    monkeypatch.setattr(m, "_greedy_num_paths", lambda: None)
    monkeypatch.setattr(m, "get_lowerbound_k", lambda: 2)
    return m


@pytest.mark.parametrize("solver", SOLVERS)
def test_new_weight_retry_and_acceptance(monkeypatch, solver):
    m = prepared(monkeypatch, solver)
    m._solve_with_junction_mfdw_rescue()
    stats = m._bounds_statistics
    assert stats["junction_rescue_status"] == "improved"
    assert stats["junction_rescue_new_weights"] == [2]
    name, incumbent = m._best_incumbent()
    assert name == "junction_mfdw_rescue"
    solution = incumbent.get_solution()
    assert len(solution["paths"]) == 2
    replay(m.G, solution)
    assert stats["junction_rescue_seconds"] <= stats["junction_rescue_budget"] + 1
    m._solve_with_junction_mfdw_rescue()
    assert stats["junction_rescue_status"] == "already tried"


@pytest.mark.parametrize("reason", ["no_new_weight", "not_improved", "gap", "certified", "zero_cap", "no_mfdw",
                                    "no_refinement", "off"])
def test_skips_without_model(monkeypatch, reason):
    m = prepared(monkeypatch)
    if reason == "no_new_weight":
        m._mfdw_run = ({1, 2}, 3)
    if reason == "not_improved":
        m._upper_before_refinement = 3
    if reason == "gap":
        monkeypatch.setattr(m, "get_lowerbound_k", lambda: 1)
    if reason == "certified":
        monkeypatch.setattr(m, "get_lowerbound_k", lambda: 3)
    if reason == "zero_cap":
        m.optimization_options["junction_mfdw_rescue_time_limit"] = 0
    if reason == "no_mfdw":
        m._mfdw_run = None
    if reason == "no_refinement":
        m._upper_before_refinement = None
    if reason == "off":
        m.optimization_options["optimize_with_junction_mfdw_rescue"] = False
    monkeypatch.setattr(mfdbounds, "MFDWModel", lambda *a, **kw: pytest.fail("ineligible retry"))
    m._solve_with_junction_mfdw_rescue()
    assert m._best_incumbent()[0] == "catfish"
    if reason == "no_new_weight":
        assert m._bounds_statistics["junction_rescue_status"] == "no new weight"


@pytest.mark.parametrize("invalid_primal", [False, True])
def test_restricted_infeasibility_and_invalid_primal_do_not_raise_lb(monkeypatch, invalid_primal):
    m = prepared(monkeypatch)
    m._lowerbound_k = 2
    child = SimpleNamespace(solve=lambda: None, is_solved=lambda: invalid_primal,
                            is_valid_solution=lambda **kw: False,
                            get_solution=lambda **kw: {"paths": [["s", "a", "t"]], "weights": [2]},
                            solve_statistics={"mfdw_status": "kOptimal" if invalid_primal else "kInfeasible"})
    monkeypatch.setattr(mfdbounds, "MFDWModel", lambda *a, **kw: child)
    m._solve_with_junction_mfdw_rescue()
    assert m._lowerbound_k == 2 and m._best_incumbent()[0] == "catfish"
    assert m._bounds_statistics["junction_rescue_status"] == "no improved primal"


def test_rescue_budget_is_a_fraction_of_the_remaining_time(monkeypatch):
    m = prepared(monkeypatch)
    limits = []

    class Child:
        def __init__(self, **kwargs):
            limits.append(kwargs["solver_options"]["time_limit"])
            self.solve_statistics = {}

        def solve(self):
            pass

        def is_solved(self):
            return False
    monkeypatch.setattr(mfdbounds, "MFDWModel", Child)
    m._solve_with_junction_mfdw_rescue()
    assert len(limits) == 1 and limits[0] <= 0.2 * 10 + 1e-9


def test_gate_and_option_values():
    from test_split_weight_classes import raw_graph
    model = fp.MinFlowDecomp(raw_graph("sim-v20-p16-l13-w5000-14.graph"), "flow", weight_type=int,
                             solver_options={"external_solver": "highs", "time_limit": 60, "threads": 1})
    assert model.solve() and model.get_objective_value() == 16
    assert model.solve_statistics["hard_mfd"]["optimize_with_junction_mfdw_rescue"] == "on"
    assert "junction_rescue_status" in model.solve_statistics
    G = nx.DiGraph()
    G.add_edge("s", "t", flow=2)
    with pytest.raises(ValueError):
        fp.MinFlowDecomp(G, "flow", weight_type=int,
                         optimization_options={"optimize_with_junction_mfdw_rescue": "False",
                                               "optimize_with_affine_decomposition": False}).solve()


@pytest.mark.parametrize("solver", SOLVERS)
def test_same_optimum_on_off(solver):
    for seed in range(30):
        G, _, _ = random_graph(seed, n=16, num_paths=10, max_weight=12)
        objectives = []
        for option in (True, False, None):
            model = fp.MinFlowDecomp(G, "flow", weight_type=int,
                optimization_options={"optimize_with_junction_refinement": True,
                                      "optimize_with_junction_mfdw_rescue": option,
                                      "optimize_with_affine_decomposition": False},
                solver_options={"external_solver": solver, "threads": 1, "time_limit": 20})
            assert model.solve() and model.is_valid_solution()
            replay(G, model.get_solution())
            objectives.append(model.get_objective_value())
        assert len(set(objectives)) == 1, (seed, objectives)

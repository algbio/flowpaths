import logging

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils.solverwrapper import SolverWrapper


def small_graph():
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=3)
    G.add_edge("a", "t", flow=4)
    G.add_edge("s", "b", flow=2)
    G.add_edge("b", "a", flow=1)
    G.add_edge("b", "t", flow=1)
    return G


def test_highs_options_are_set_and_the_solution_is_unchanged():
    options = {"mip_detect_symmetry": False, "mip_heuristic_effort": 0.2, "presolve": "off"}
    plain = fp.kMinPathError(small_graph(), flow_attr="flow", k=3, weight_type=int)
    plain.solve()
    model = fp.kMinPathError(small_graph(), flow_attr="flow", k=3, weight_type=int,
                             solver_options={"highs_options": options})
    model.solve()
    assert model.is_solved() and model.is_valid_solution()
    assert model.get_objective_value() == pytest.approx(plain.get_objective_value())
    for name, value in options.items():
        assert model.solver.solver.getOptionValue(name)[1] == value


def test_highs_options_reach_the_inner_models():
    # MinFlowDecomp builds one kFlowDecomp per k (and heuristics); all must receive the options
    from flowpaths.utils import solverwrapper as sw
    seen = []
    original = sw.SolverWrapper.__init__

    def init(self, **kwargs):
        original(self, **kwargs)
        if self.external_solver == "highs":
            seen.append(self.solver.getOptionValue("mip_detect_symmetry")[1])

    sw.SolverWrapper.__init__ = init
    try:
        model = fp.MinFlowDecomp(small_graph(), flow_attr="flow", weight_type=int,
                                 optimization_options={"optimize_with_greedy": False},
                                 solver_options={"highs_options": {"mip_detect_symmetry": False}})
        model.solve()
    finally:
        sw.SolverWrapper.__init__ = original
    assert model.is_solved()
    assert seen and not any(seen)


@pytest.mark.parametrize("bad", [{"no_such_option": 1}, {"mip_heuristic_effort": 2.0}, {"presolve": "maybe"}, "presolve"])
def test_invalid_highs_options_raise(bad):
    with pytest.raises(ValueError):
        SolverWrapper(highs_options=bad)


def test_overriding_a_tolerance_is_logged(caplog):
    with caplog.at_level(logging.WARNING):
        SolverWrapper(highs_options={"mip_rel_gap": 1e-4})
    assert any("mip_rel_gap" in r.getMessage() for r in caplog.records)


def test_highs_options_ignored_with_gurobi():
    pytest.importorskip("gurobipy")
    model = fp.kMinPathError(small_graph(), flow_attr="flow", k=3, weight_type=int,
                             solver_options={"external_solver": "gurobi", "highs_options": {"presolve": "off"}})
    model.solve()
    assert model.is_solved()

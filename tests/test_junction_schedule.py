"""Refinement must not mutate the initial MFDW problem or refresh its budget."""
import copy
import importlib
from types import SimpleNamespace

import networkx as nx
import pytest

import flowpaths as fp

mfd_module = importlib.import_module("flowpaths.minflowdecomp")


class Witness:
    def __init__(self, solution):
        self.solution = copy.deepcopy(solution)
        self.solve_statistics = {}

    def get_solution(self, **kwargs):
        return copy.deepcopy(self.solution)

    def get_weights(self):
        return list(self.solution["weights"])

    def is_solved(self):
        return True

    def is_valid_solution(self):
        return True

    def accept_shorter_decomposition(self, solution):
        if len(solution["paths"]) < len(self.solution["paths"]):
            self.solution = copy.deepcopy(solution)


def model(monkeypatch, *, mfdw=True):
    G = nx.DiGraph()
    for u, v in [("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")]:
        G.add_edge(u, v, flow=2)
    initial = dict(paths=[["s", "a", "t"]] * 2 + [["s", "b", "t"]] * 2, weights=[1] * 4)
    improved = dict(paths=[["s", "a", "t"], ["s", "b", "t"]], weights=[2, 2])
    m = fp.MinFlowDecomp(G, "flow", weight_type=int,
        optimization_options={"optimize_with_component_split": False, "optimize_with_catfish": True,
                              "optimize_with_mfdw": mfdw, "optimize_with_junction_refinement": True},
        solver_options={"time_limit": 10, "threads": 1})
    monkeypatch.setattr(m, "_greedy_num_paths", lambda: None)
    monkeypatch.setattr(m, "get_lowerbound_k", lambda: 2)
    monkeypatch.setattr(m, "_solve_with_catfish", lambda: setattr(m, "_catfish_model", Witness(initial)))
    return m, initial, improved


@pytest.mark.parametrize("mfdw_certifies", [False, True])
def test_mfdw_sees_original_inputs_then_refinement(monkeypatch, mfdw_certifies):
    m, initial, improved = model(monkeypatch)
    events = []
    def mfdw(bound):
        events.append("mfdw")
        assert m._incumbent_upper_bound() == 4
        assert m._catfish_model.get_weights() == [1] * 4
        if mfdw_certifies:
            m._mfdw_model = Witness(improved)
    def refine(G, solution, target, deadline):
        events.append("refine")
        assert solution == initial and target == 2
        assert deadline <= m.solve_time_start + m.time_limit
        return improved
    monkeypatch.setattr(m, "_solve_with_mfdw", mfdw)
    monkeypatch.setattr(mfd_module.junctionrefinement, "refine", refine)
    assert m.solve()
    assert events == (["mfdw"] if mfdw_certifies else ["mfdw", "refine"])
    assert len(m.get_solution()["paths"]) == 2
    if mfdw_certifies:
        assert m.solve_statistics["junction_status"] == "skipped: incumbent meets lower bound"


def test_refinement_still_runs_without_mfdw(monkeypatch):
    m, initial, improved = model(monkeypatch, mfdw=False)
    monkeypatch.setattr(m, "_solve_with_mfdw", lambda *args: pytest.fail("MFDW disabled"))
    calls = []
    def refine(G, solution, target, deadline):
        calls.append(solution)
        return improved
    monkeypatch.setattr(mfd_module.junctionrefinement, "refine", refine)
    assert m.solve() and calls == [initial]


def test_deferred_refinement_uses_only_remaining_time(monkeypatch):
    m, initial, improved = model(monkeypatch)
    m._catfish_model = Witness(initial)
    m.solve_time_start = 100.0
    clock = SimpleNamespace(now=109.9)
    monkeypatch.setattr(mfd_module, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    deadlines = []
    def refine(G, solution, target, deadline):
        deadlines.append(deadline)
        return initial
    monkeypatch.setattr(mfd_module.junctionrefinement, "refine", refine)
    m._refine_catfish_incumbent()
    assert deadlines == [110.0]
    clock.now = 110.1
    m._refine_catfish_incumbent()
    assert deadlines == [110.0]

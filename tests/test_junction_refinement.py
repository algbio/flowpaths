"""
Tests of the junction refinement of the catfish decomposition in MinFlowDecomp (optimize_with_junction_refinement,
flowpaths/utils/junctionrefinement.py): valid refinements, the schedule (after MFDW, which sees the original catfish
decomposition), the gate, time limits, and the same optimum on vs off with HiGHS and Gurobi.
"""
from collections import Counter
import copy
import importlib
import time
from types import SimpleNamespace

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import junctionrefinement, mfdbounds

from test_contraction import random_graph, gurobi_available

@pytest.fixture(autouse=True)
def _extended_mode(monkeypatch):
    """These tests are about optimizations that are only in the mode "extended" with CP-SAT and Gurobi."""
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")


mfd_module = importlib.import_module("flowpaths.minflowdecomp")
SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])


def graph_of(weighted):
    g = nx.DiGraph()
    for p, w in weighted:
        for u, v in zip(p, p[1:]):
            g.add_edge(u, v, flow=g.get_edge_data(u, v, {}).get('flow', 0) + w)
    return g


def replay(g, sol):
    explained = Counter()
    for p, w in zip(sol['paths'], sol['weights']):
        assert w > 0 and int(w) == w and not g.in_degree(p[0]) and not g.out_degree(p[-1])
        for edge in zip(p, p[1:]):
            explained[edge] += w
    assert explained == Counter({e: g.edges[e]['flow'] for e in g.edges if g.edges[e]['flow'] > 0})


class Witness:
    def __init__(self, solution):
        self.solution = copy.deepcopy(solution)
        self.solve_statistics = {}

    def get_solution(self, **kwargs):
        return copy.deepcopy(self.solution)

    def get_weights(self):
        return sorted(set(self.solution["weights"]))

    def is_solved(self):
        return True

    def is_valid_solution(self, tolerance=0):
        return True

    def accept_shorter_decomposition(self, solution):
        if len(solution["paths"]) < len(self.solution["paths"]):
            self.solution = copy.deepcopy(solution)
            return True
        return False


# ---------------------------------------------------------------------------------------------------- refinement


def test_two_junctions_escape_one_junction_local_optimum():
    weighted = [(('s', a, 'u', b, 'v', c, 't'), 1) for a, b, c in [(0, 2, 4), (0, 3, 5), (1, 2, 5), (1, 3, 4)]]
    g = graph_of(weighted)
    initial = {'paths': [list(p) for p, w in weighted], 'weights': [w for p, w in weighted]}
    result = junctionrefinement.refine(g, initial, 2, time.perf_counter() + 1)
    assert len(result['paths']) == 2
    replay(g, result)


def test_expired_budget_returns_original():
    weighted = [((0, 1, 3, 4), 2), ((0, 2, 3, 5), 4)]
    g = graph_of(weighted)
    sol = {'paths': [list(p) for p, w in weighted], 'weights': [w for _, w in weighted]}
    assert junctionrefinement.refine(g, sol, 1, time.perf_counter() - 1) == sol


@pytest.mark.parametrize("seed", range(20))
def test_refinement_of_catfish_is_valid(seed):
    from flowpaths.utils import catfishheuristic
    G, _, _ = random_graph(seed, n=12, num_paths=6, max_weight=8)
    model = catfishheuristic.CatfishModel(G, "flow")
    assert model.solve()
    refined = junctionrefinement.refine(G, model.get_solution(), 1, time.perf_counter() + 0.2)
    replay(G, refined)
    before = len(model.get_solution()["paths"])
    assert model.accept_shorter_decomposition(refined) == (len(refined["paths"]) < before)
    assert model.is_valid_solution()


def test_catfish_rejects_invalid_or_longer_refinements():
    from flowpaths.utils import catfishheuristic
    g = graph_of([(('s', 'a', 't'), 2), (('s', 'b', 't'), 3)])
    model = catfishheuristic.CatfishModel(g, "flow")
    assert model.solve() and len(model.get_solution()["paths"]) == 2
    assert not model.accept_shorter_decomposition({"paths": [['s', 'a', 't']], "weights": [2]})
    assert not model.accept_shorter_decomposition(model.get_solution())
    assert model.is_valid_solution() and len(model.get_solution()["paths"]) == 2


# ---------------------------------------------------------------------------------------------------- schedule


def model(monkeypatch, *, mfdw=True):
    G = nx.DiGraph()
    for u, v in [("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")]:
        G.add_edge(u, v, flow=2)
    initial = dict(paths=[["s", "a", "t"]] * 2 + [["s", "b", "t"]] * 2, weights=[1] * 4)
    improved = dict(paths=[["s", "a", "t"], ["s", "b", "t"]], weights=[2, 2])
    m = fp.MinFlowDecomp(G, "flow", weight_type=int,
        optimization_options={"optimize_with_component_split": False, "optimize_with_catfish": True,
                              "optimize_with_affine_decomposition": False,
                              "optimize_with_mfdw": mfdw, "optimize_with_junction_refinement": True},
        solver_options={"external_solver": "highs", "time_limit": 10, "threads": 1})
    monkeypatch.setattr(m, "_greedy_num_paths", lambda: None)
    monkeypatch.setattr(m, "get_lowerbound_k", lambda: 2)

    def catfish():
        m._catfish_model = Witness(initial)
        m._add_incumbent("catfish", m._catfish_model)
    monkeypatch.setattr(m, "_solve_with_catfish", catfish)
    return m, initial, improved


@pytest.mark.parametrize("mfdw_certifies", [False, True])
def test_mfdw_sees_original_inputs_then_refinement(monkeypatch, mfdw_certifies):
    m, initial, improved = model(monkeypatch)
    events = []

    def mfdw():
        events.append("mfdw")
        assert m._incumbent_upper_bound() == 4
        assert m._catfish_model.get_solution() == initial
        if mfdw_certifies:
            m._add_incumbent("mfdw", Witness(improved))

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
        assert m.solve_statistics["junction_status"] == "skipped: a known decomposition meets the lower bound"
    else:
        assert m.solve_statistics["upper_bound_accepted"] == "catfish"
        assert m.solve_statistics["junction_initial_paths"] == 4 and m.solve_statistics["junction_final_paths"] == 2


def test_refinement_runs_without_mfdw(monkeypatch):
    m, initial, improved = model(monkeypatch, mfdw=False)
    calls = []

    def refine(G, solution, target, deadline):
        calls.append(solution)
        return improved
    monkeypatch.setattr(mfd_module.junctionrefinement, "refine", refine)
    assert m.solve() and calls == [initial]
    assert len(m.get_solution()["paths"]) == 2


def test_refinement_uses_only_remaining_time(monkeypatch):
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
    m._solve_with_junction_refinement()
    # 0.1 s left: at most a fraction of it (never the whole remaining time)
    assert len(deadlines) == 1 and 109.9 < deadlines[0] < 110.0
    clock.now = 110.1
    m._solve_with_junction_refinement()
    assert len(deadlines) == 1


def test_explicit_optout_prevents_refinement(monkeypatch):
    m, initial, improved = model(monkeypatch)
    m.optimization_options["optimize_with_junction_refinement"] = False
    monkeypatch.setattr(mfd_module.junctionrefinement, "refine", lambda *a: pytest.fail("refinement disabled"))
    assert m.solve()
    assert m.solve_statistics["hard_mfd"]["optimize_with_junction_refinement"].endswith("= False")


# ---------------------------------------------------------------------------------------------------- gates, optimum


def hard_graph():
    from test_split_weight_classes import raw_graph
    return raw_graph("sim-v20-p16-l13-w5000-14.graph")


def test_hard_gate_defaults():
    G = hard_graph()
    model = fp.MinFlowDecomp(G, "flow", weight_type=int, solver_options={"external_solver": "highs", "time_limit": 60, "threads": 1})
    assert model.solve()
    hard = model.solve_statistics["hard_mfd"]
    assert hard["optimize_with_junction_refinement"] == "on"
    assert "junction_initial_paths" in model.solve_statistics
    assert model.get_objective_value() == 16
    small = graph_of([(('s', 'a', 'v', 'c', 't'), 3), (('s', 'b', 'v', 'd', 't'), 5)])
    model = fp.MinFlowDecomp(small, "flow", weight_type=int,
                             solver_options={"external_solver": "highs"},
                             optimization_options={"optimize_with_affine_decomposition": False})
    assert model.solve()
    assert model.solve_statistics["hard_mfd"]["optimize_with_junction_refinement"].startswith("off")
    with pytest.raises(ValueError):
        fp.MinFlowDecomp(small, "flow", weight_type=int,
                         optimization_options={"optimize_with_junction_refinement": "yes",
                                               "optimize_with_affine_decomposition": False}).solve()


@pytest.mark.parametrize("solver", SOLVERS)
def test_same_optimum_on_off(solver):
    refined = 0
    for seed in range(30):
        G, _, _ = random_graph(seed, n=16, num_paths=10, max_weight=12)
        objectives = []
        for option in (True, False, None):
            model = fp.MinFlowDecomp(G, "flow", weight_type=int,
                optimization_options={"optimize_with_junction_refinement": option,
                                      "optimize_with_affine_decomposition": False, "optimize_with_mfdw": False},
                solver_options={"external_solver": solver, "threads": 1, "time_limit": 20})
            assert model.solve() and model.is_valid_solution()
            replay(G, model.get_solution())
            objectives.append(model.get_objective_value())
            refined += model.solve_statistics.get("junction_status") == "improved"
        assert len(set(objectives)) == 1, (seed, objectives)
    assert refined >= 4

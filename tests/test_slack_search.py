"""The option optimize_with_slack_local_search of kMinPathError (flowpaths/utils/slacksearch.py)."""
import random

import networkx as nx
import numpy as np
import pytest

import flowpaths as fp
from flowpaths.utils import slacksearch

SOLVERS = ["highs"]
try:
    import ortools  # noqa: F401
    SOLVERS.append("cpsat")
except ImportError:
    pass
try:
    import gurobipy
    gurobipy.Env().dispose()
    SOLVERS.append("gurobi")
except Exception:
    pass


def random_graph(seed: int, n: int = 9, real: bool = False) -> nx.DiGraph:
    """The sum of some weighted paths, with errors."""
    rnd = random.Random(seed)
    G = nx.DiGraph()
    for _ in range(4):
        path = [0] + sorted(rnd.sample(range(1, n), rnd.randint(2, n - 3))) + [n]
        weight = rnd.randint(1, 30)
        for u, v in zip(path, path[1:]):
            G.add_edge(str(u), str(v), flow=G.get_edge_data(str(u), str(v), {"flow": 0})["flow"] + weight)
    for u, v in G.edges:
        G.edges[u, v]["flow"] = max(0, G.edges[u, v]["flow"] + (rnd.uniform(-4, 4) if real else rnd.randint(-4, 4)))
    return G


def model(G, solver, weight_type, on=True, first=1e-3, **kwargs):
    options = {"optimize_with_slack_local_search": on, "slack_local_search_start_time": first, "slack_local_search_time_limit": 0.1}
    options.update(kwargs.pop("optimization_options", {}))
    return fp.kMinPathError(G, "flow", weight_type=weight_type, optimization_options=options,
                            solver_options={"external_solver": solver, "threads": 1, "time_limit": 60, **kwargs.pop("solver_options", {})}, **kwargs)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("seed", range(12))
def test_same_optimum(solver, weight_type, seed):
    G = random_graph(seed, real=weight_type == float and seed % 2 == 1)
    kwargs = {}
    if seed % 3 == 1:
        rnd = random.Random(seed)
        kwargs["error_scaling"] = {e: rnd.choice([0, 0.25, 0.5, 1]) for e in G.edges}
    if seed % 4 == 2:
        kwargs["elements_to_ignore"] = list(G.edges)[::4]
    if seed % 4 == 3:
        kwargs["additional_starts"], kwargs["additional_ends"] = [list(G.nodes)[1]], [list(G.nodes)[2]]
    k = fp.kMinPathError(G, "flow", **kwargs).k + seed % 2
    plain, searched = model(G, solver, weight_type, on=False, k=k, **kwargs), model(G, solver, weight_type, k=k, **kwargs)
    assert plain.solve() and searched.solve()
    assert "slack_local_search" not in plain.solve_statistics
    assert searched.solve_statistics["slack_local_search_decision"] == "on"
    assert searched.is_valid_solution()
    limit = 1e-3 * max(1, plain.get_objective_value()) if weight_type == float else 1e-6
    assert searched.get_objective_value() == pytest.approx(plain.get_objective_value(), abs=limit)
    assert len(searched.get_solution()["paths"]) <= k


@pytest.mark.parametrize("solver", SOLVERS)
def test_refutation_and_better_solution(solver, monkeypatch):
    # The known solution is optimal: proven by an infeasible model. A bad known solution: the solver finds a better one.
    G = random_graph(3)
    optimum = model(G, solver, int, on=False)
    assert optimum.solve()
    value = optimum.get_objective_value()
    assert value > 0
    solution = optimum.get_solution(remove_empty_paths=False)
    first_solve = {"solved": False}
    real_solve = fp.AbstractPathModelDAG.solve

    def stopped_first(self):  # (the first solve always stops at its time limit)
        if first_solve["solved"]:
            return real_solve(self)
        first_solve["solved"] = True
        monkeypatch.setattr(type(self.solver), "get_model_status", lambda *a, **b: "kTimeLimit")
        return False

    for worse in (0, 5):
        first_solve["solved"] = False
        m = model(G, solver, int)
        monkeypatch.setattr(fp.AbstractPathModelDAG, "solve", stopped_first)

        def known(*args):
            monkeypatch.undo()
            slacks = list(solution["slacks"])
            slacks[0] += worse
            return value + worse, solution["paths"], solution["weights"], slacks

        monkeypatch.setattr(slacksearch, "search", known)
        assert m.solve()
        assert m.get_objective_value() == value
        assert m.is_valid_solution()
        assert m.solve_statistics["slack_local_search"].get("known_solution_proven_optimal", False) == (worse == 0)
        assert m.solver.get_model_status() == "kOptimal"
        assert m.solve()  # (again)


def test_node_weights():
    G = nx.DiGraph()
    for v, f in dict(s=9, a=5, b=3, c=8, d=4, e=6, t=11).items():
        G.add_node(v, flow=f)
    G.add_edges_from(["sa", "sb", "ac", "bc", "cd", "ce", "dt", "et"])
    values = []
    for on in (False, True):
        m = model(G, "highs", int, on=on, flow_attr_origin="node")
        assert m.solve() and m.is_valid_solution()
        values.append(m.get_objective_value())
    assert values[0] == values[1]


@pytest.mark.parametrize("solver", SOLVERS)
def test_known_solution_is_the_incumbent_at_the_time_limit(solver):
    G = random_graph(5)
    m = model(G, solver, int, on=True)
    paths = m.G.get_min_edge_cover_paths(edges_to_ignore=list(m.edges_to_ignore | m.G.get_zero_flow_edges("flow")))
    m.solve_statistics["slack_local_search"] = {}
    known = slacksearch.search(m, 0.05, paths)
    assert not slacksearch._install(m, known, "kTimeLimit")
    assert not m.is_solved() and m.has_incumbent_solution()
    assert m.get_incumbent_objective_value() == known[0]
    assert sorted(map(tuple, m.get_incumbent_solution_paths())) == sorted(map(tuple, known[1]))
    assert m.solver.get_model_status() == "kTimeLimit"


@pytest.mark.parametrize("integer", [True, False])
def test_best_weights_and_slacks(integer):
    on = np.array([[1, 0], [0, 1], [1, 1]], dtype=bool)
    value, weights, slacks = slacksearch.best_weights_and_slacks(on, np.array([4.0, 6.0, 13.0]), np.ones(3), integer)
    assert value == pytest.approx(2 if integer else 1.5)
    assert (np.abs(np.array([4, 6, 13]) - on @ weights) <= on @ slacks + 1e-6).all()
    # an edge of positive flow on no path
    assert slacksearch.best_weights_and_slacks(on[:, :1], np.array([4.0, 6.0, 13.0]), np.ones(3), integer) is None


def test_decisions():
    G = random_graph(1)
    def decision(**kwargs):
        solver = kwargs.pop("solver", "highs")
        on = kwargs.pop("on", True)
        return model(G, solver, kwargs.pop("weight_type", int), on=on, **kwargs).solve_statistics["slack_local_search_decision"]
    assert decision() == decision(on=None, weight_type=float) == "on"
    assert decision(on=None) == decision(on=False) == "off"
    for solver in SOLVERS[1:]:
        assert decision(solver=solver) == "on"
        for weight_type in (int, float):
            expected = "on" if solver == "cpsat" else "off"
            # the mode "auto": only with one thread
            assert decision(on=None, solver=solver, weight_type=weight_type, solver_options={"threads": 1}) == expected
            assert decision(on=None, solver=solver, weight_type=weight_type, solver_options={"threads": 4}) == "off"
            assert decision(on=None, solver=solver, weight_type=weight_type, optimization_options={"mode": "extended"}) == expected
    edge = next(iter(G.edges))
    assert decision(subpath_constraints=[[edge]]) == "on"  # (see test_local_search_constraints.py)
    assert decision(path_length_ranges=[[0, 100]], path_length_factors=[1]).startswith("off: ")
    assert decision(solution_weights_superset=[1, 2, 3, 4, 5, 6, 7, 8]).startswith("off: ")
    assert decision(solver_options={"objective_cutoff": 1000}).startswith("off: ")


@pytest.mark.parametrize("options", [{"optimize_with_slack_local_search": 1}, {"slack_local_search_start_time": -1},
                                     {"slack_local_search_time_limit": "1"}])
def test_wrong_options(options):
    with pytest.raises(ValueError):
        model(random_graph(1), "highs", int, optimization_options=options)

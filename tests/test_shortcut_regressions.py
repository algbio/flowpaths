"""Regression cases for exact shortcuts and their solver fallbacks."""
import networkx as nx
import pytest

import flowpaths as fp


SOLVER = {"external_solver": "highs", "threads": 1, "tolerance": 1e-6}


def graph(*edges):
    g = nx.DiGraph()
    g.add_weighted_edges_from(edges, weight="f")
    return g


@pytest.mark.parametrize("mfdw", [True, False])
def test_fractional_counted_flow(mfdw):
    g = graph(("s", "a", 1_000_000_000.25), ("a", "t", 1))
    model = fp.MinFlowDecomp(g, "f", weight_type=int, elements_to_ignore=[("a", "t")],
                             optimization_options={"optimize_with_mfdw": mfdw}, solver_options=SOLVER)
    assert not model.solve()


@pytest.mark.parametrize("cls,optimum", [(fp.kLeastAbsErrors, 0.25), (fp.kMinPathError, 0.125)])
def test_positive_loss_cannot_certify_zero(cls, optimum):
    f = 1_000_000_000
    g = graph(("s", "a", f), ("a", "b", f + .25), ("b", "t", f + .25))
    model = cls(g, "f", k=1, weight_type=float, solver_options=SOLVER)
    assert model.solve()
    assert model.get_objective_value() == pytest.approx(optimum)


def test_unsigned_loss():
    import numpy as np

    g = graph(("s", "a", np.uint8(1)), ("a", "b", np.uint8(10)), ("b", "t", np.uint8(10)))
    model = fp.kLeastAbsErrors(g, "f", k=1, weight_type=int, solver_options=SOLVER)
    assert model.solve()
    assert model.get_objective_value() == 9
    assert model.get_solution()["edge_errors"]["s", "a"] == 9


def test_large_fixed_cost_does_not_certify_heuristic():
    g = graph(("s", "u", 2), ("v", "a", 1), ("a", "t", 1), ("v", "b", 2), ("b", "t", 2))
    options = {
        "optimize_with_given_weights_safety": True, "given_weights_safety_min_size": 0,
        "given_weights_safety_deferral_time": 0, "given_weights_safety_time_limit": 0,
        "objective_bound_heuristics": [],
        "objective_upper_bound_solution": ([["s", "u", "v", "a", "t"]], [1]),
    }
    model = fp.kLeastAbsErrors(g, "f", k=1, weight_type=int, additional_edges=[("u", "v")],
                               additional_edges_lambda=10_000_000, subpath_constraints=[[("u", "v")]],
                               optimization_options=options, solver_options=SOLVER)
    assert model.solve()
    assert model.get_objective_value() == 10_000_002


def test_absolute_delta_with_fixed_cost():
    g = graph(("s", "a", 2), ("b", "t", 2), ("x", "y", 1))
    model = fp.NumPathsOptimization(
        fp.kLeastAbsErrors, G=g, flow_attr="f", weight_type=int, additional_edges=[("a", "b")],
        additional_edges_lambda=2_000_000, subpath_constraints=[[("a", "b")]],
        stop_on_delta_abs=0, max_num_paths=3, solver_options=SOLVER,
    )
    assert model.solve()
    assert model.model.k == 2
    assert model.get_objective_value() == 2_000_000


def test_previous_bound_preserves_pwl_grid():
    # Without the sparse upper bound: the stopping rule then sees the objectives of the solutions of the approximation
    # (232 at k = 1, 220 at k = 2), and stops at k = 1. With it (the default) the rule sees 231 and 215 and stops at
    # k = 2, as with the exact model: see test_num_paths_optimization_stops_where_the_exact_model_does in
    # tests/test_kls_sparse_upper_bound.py, which also checks that the grid is the same.
    g = graph(("s", "a", 5), ("a", "v", 19), ("s", "b", 3), ("b", "v", 9), ("v", "t", 4))
    model = fp.NumPathsOptimization(
        fp.kLeastSquares, G=g, flow_attr="f", weight_type=int, exact=False,
        stop_on_delta_abs=13, max_num_paths=4, solver_options=SOLVER,
        # (the approximation has several optimal solutions at k = 1: the flow trust can lead to one of objective 231)
        optimization_options={"optimize_with_given_weights_safety": False, "optimize_with_sparse_upper_bound": False,
                              "optimize_with_flow_trusted_edges": False, "optimize_with_flow_intervals": False},
    )
    assert model.solve()
    assert model.model.k == 1


def deferred_model(g, **solver_options):
    options = {
        "optimize_with_smallk_loss_dp": False, "optimize_with_given_weights_safety": True,
        "given_weights_safety_min_size": 0, "given_weights_safety_deferral_time": 1,
    }
    return fp.kLeastAbsErrors(g, "f", k=3, weight_type=int, optimization_options=options,
                              solver_options={**SOLVER, **solver_options})


def test_deferred_graph_snapshot(monkeypatch):
    from flowpaths.abstractpathmodeldag import AbstractPathModelDAG

    g = graph(("s", "a", 2), ("a", "t", 7))
    model = deferred_model(g)
    g["a"]["t"]["f"] = 2
    solve = AbstractPathModelDAG.solve

    def first_timeout(self):
        if self is model:
            self.solver.get_model_status = lambda raw=False: "kTimeLimit"
            return False
        return solve(self)

    monkeypatch.setattr(AbstractPathModelDAG, "solve", first_timeout)
    assert model.solve()
    assert model.get_objective_value() == 5


def test_deferred_incumbent_survives_timeout(monkeypatch):
    from flowpaths.abstractpathmodeldag import AbstractPathModelDAG

    model = deferred_model(graph(("s", "a", 2), ("a", "t", 7)))
    solve = AbstractPathModelDAG.solve

    def both_timeout(self):
        if self is model:
            assert solve(self)
            self._store_incumbent_solution()
            self._is_solved = False
        self.solver.get_model_status = lambda raw=False: "kTimeLimit"
        return False

    monkeypatch.setattr(AbstractPathModelDAG, "solve", both_timeout)
    assert not model.solve()
    assert model.has_incumbent_solution()
    assert model.get_incumbent_objective_value() == 5
    assert ["s", "a", "t"] in model.get_incumbent_solution_paths()


def test_expired_rebuild_skips_second_solve(monkeypatch):
    from types import SimpleNamespace
    from flowpaths.abstractpathmodeldag import AbstractPathModelDAG
    from flowpaths.utils import objectivebound

    model = deferred_model(graph(("s", "a", 2), ("a", "t", 7)), time_limit=1)
    init = fp.kLeastAbsErrors.__init__
    now = 0

    def slow_init(self, *args, **kwargs):
        nonlocal now
        init(self, *args, **kwargs)
        now += 2

    def timeout(self):
        assert self is model, "second solve started after the deadline"
        self.solver.get_model_status = lambda raw=False: "kTimeLimit"
        return False

    monkeypatch.setattr(objectivebound, "time", SimpleNamespace(perf_counter=lambda: now))
    monkeypatch.setattr(fp.kLeastAbsErrors, "__init__", slow_init)
    monkeypatch.setattr(AbstractPathModelDAG, "solve", timeout)
    assert not model.solve()
    assert model.solver.get_model_status() == "kTimeLimit"


@pytest.mark.parametrize("backend,expected", [("gurobi", 2), ("highs", "kOptimal")])
def test_raw_status_for_solver_free_answers(backend, expected):
    from flowpaths.utils.exactflow import CertifiedSolver

    solver = CertifiedSolver(0, external_solver=backend)
    assert solver.get_model_status() == "kOptimal"
    assert solver.get_model_status(raw=True) == expected


def test_cover_deadline_during_augmentation(monkeypatch):
    from types import SimpleNamespace
    from flowpaths.utils import constrainedcovers

    g = graph(("s", "a", 1), ("a", "t", 1))
    model = fp.MinPathCover(g, subpath_constraints=[[("s", "a")]], solver_options={**SOLVER, "time_limit": 1})
    original = constrainedcovers._reduce_flow

    def expire(*args, **kwargs):
        monkeypatch.setattr(constrainedcovers, "time", SimpleNamespace(perf_counter=lambda: float("inf")))
        return original(*args, **kwargs)

    monkeypatch.setattr(constrainedcovers, "_reduce_flow", expire)
    assert not model.solve()
    assert not model.is_solved()


@pytest.mark.parametrize("cyclic", [False, True])
def test_zero_weight_witness(cyclic):
    g = graph(("s", "t", 0))
    constraints = [[("s", "t")]]
    if cyclic:
        model = fp.MinFlowDecompCycles(g, "f", weight_type=int, subset_constraints=constraints,
                                       subset_constraints_min_weight=0, solver_options=SOLVER)
    else:
        model = fp.MinFlowDecomp(g, "f", weight_type=int, subpath_constraints=constraints,
                                 subpath_constraints_min_weight=0, solver_options=SOLVER)
    assert model.solve()
    assert model.get_objective_value() == 1
    assert model.get_solution()["weights"] == [0]


def test_all_ignored_cyclic_witness():
    g = graph(("s", "t", 0))
    model = fp.MinFlowDecompCycles(g, "f", weight_type=int, elements_to_ignore=[("s", "t")],
                                   subset_constraints=[[("s", "t")]], subset_constraints_min_weight=10,
                                   solver_options=SOLVER)
    assert model.solve()
    assert model.get_objective_value() == 1
    assert model.get_solution()["weights"][0] >= 10


@pytest.mark.parametrize("kind", ["mfd", "cycles", "partial_cover"])
def test_more_required_routes_than_edges(kind):
    g = nx.DiGraph()
    for i in range(4):
        a, b, d = str(i), str(i + 1), f"d{i}"
        g.add_edges_from([(a, b), (a, d), (d, b)], f=8)
    routes = [list(zip(path, path[1:])) for path in nx.all_simple_paths(g, "0", "4")]
    # All sixteen routes are required, even at 99% coverage (at most eight edges per route).
    if kind == "partial_cover":
        model = fp.MinPathCover(g, subpath_constraints=routes, subpath_constraints_coverage=.99,
                                solver_options=SOLVER)
    elif kind == "cycles":
        # Supply the known lower bound and weights to exercise the loop without
        # spending a minute rediscovering them in the symmetric walk formulation.
        model = fp.MinFlowDecompCycles(
            g, "f", weight_type=int, subset_constraints=routes, solver_options=SOLVER,
            optimization_options={"lowerbound_k": 16, "given_weights": [1] * 16},
        )
    else:
        model = fp.MinFlowDecomp(g, "f", weight_type=int, subpath_constraints=routes,
                                 solver_options=SOLVER)
    assert model.solve()
    assert model.get_objective_value() == 16

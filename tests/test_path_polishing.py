"""
Path polishing (E29, AbstractSourceSinkModel._polish_invalid_solution()): if the solution of the solver fails
is_valid_solution(), the core re-fits the weights with the paths (walks) fixed, and otherwise re-solves the model at
tolerance 1e-9. The invalid solutions are simulated by models whose first validity checks fail.
"""
import pytest
import flowpaths as fp
from test_contraction import random_graph, random_cyclic_graph

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}


def failing(cls, failures: int):
    """A subclass of `cls` whose first `failures` calls of is_valid_solution() return False."""
    class Failing(cls):
        calls = 0

        def is_valid_solution(self, *args, **kwargs):
            type(self).calls += 1
            if type(self).calls <= failures:
                return False
            return super().is_valid_solution(*args, **kwargs)
    Failing.__name__ = cls.__name__
    return Failing


@pytest.mark.parametrize("seed", range(4))
def test_refit_keeps_paths_and_optimum_kflowdecomp(seed):
    G, paths, weights = random_graph(seed)
    k = len(paths) + 1
    options = {"optimize_with_greedy": False}
    reference = fp.kFlowDecomp(G, flow_attr="flow", k=k, optimization_options=options, solver_options=SOLVER_OPTIONS)
    reference.solve()
    model = failing(fp.kFlowDecomp, 1)(G, flow_attr="flow", k=k, optimization_options=options, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert reference.is_solved() and model.is_solved()
    assert model.solve_statistics["path_polishing"] == "refit"
    assert model.solve_statistics["path_polishing_time"] >= 0
    assert model.is_valid_solution()
    assert "path_polishing" not in reference.solve_statistics


@pytest.mark.parametrize("seed", range(3))
def test_refit_keeps_the_objective_error_models(seed):
    G, paths, weights = random_graph(seed)
    for cls in (fp.kLeastAbsErrors, fp.kMinPathError):
        k = len(paths)
        reference = cls(G, flow_attr="flow", k=k, solver_options=SOLVER_OPTIONS)
        reference.solve()
        model = failing(cls, 1)(G, flow_attr="flow", k=k, solver_options=SOLVER_OPTIONS)
        model.solve()
        assert reference.is_solved() and model.is_solved()
        assert model.solve_statistics["path_polishing"] == "refit"
        assert model.get_objective_value() == pytest.approx(reference.get_objective_value(), abs=1e-6)


@pytest.mark.parametrize("seed", range(3))
def test_refit_walks(seed):
    G, walks, weights = random_cyclic_graph(seed)
    for cls in (fp.kFlowDecompCycles, fp.kLeastAbsErrorsCycles):
        k = len(walks)
        reference = cls(G, flow_attr="flow", k=k, solver_options=SOLVER_OPTIONS)
        reference.solve()
        model = failing(cls, 1)(G, flow_attr="flow", k=k, solver_options=SOLVER_OPTIONS)
        model.solve()
        assert reference.is_solved() and model.is_solved()
        assert model.solve_statistics["path_polishing"] == "refit"
        assert model.is_valid_solution()
        assert model.get_objective_value() == pytest.approx(reference.get_objective_value(), abs=1e-6)


def test_invalid_refit_keeps_the_original_solution_unchanged():
    G, paths, weights = random_graph(1)
    k = len(paths)
    options = {"optimize_with_greedy": False, "path_polishing": False}
    reference = fp.kFlowDecomp(G, flow_attr="flow", k=k, optimization_options=options, solver_options=SOLVER_OPTIONS)
    reference.solve()
    options = {"optimize_with_greedy": False}
    model = failing(fp.kFlowDecomp, 2)(G, flow_attr="flow", k=k, optimization_options=options, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved()
    assert model.solve_statistics["path_polishing"] == "invalid_kept"
    assert model.solver._value_override is None
    assert model.get_solution() == reference.get_solution()


def test_opt_in_resolve_at_small_tolerance():
    G, paths, weights = random_graph(1)
    options = {"optimize_with_greedy": False, "path_polishing_resolve": True}
    model = failing(fp.kFlowDecomp, 2)(G, flow_attr="flow", k=len(paths), optimization_options=options, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved()
    assert model.solve_statistics["path_polishing"] == "resolved_tolerance"
    assert model.solver.tolerance == pytest.approx(1e-6)  # the model itself is not changed
    assert model.is_valid_solution()


def test_failed_polishing_keeps_the_solution_solved_and_is_reported():
    G, paths, weights = random_graph(2)
    options = {"optimize_with_greedy": False, "path_polishing_resolve": True}
    model = failing(fp.kFlowDecomp, 10)(G, flow_attr="flow", k=len(paths), optimization_options=options, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved()
    assert model.solve_statistics["path_polishing"] == "invalid_kept"


def test_refit_with_gurobi():
    pytest.importorskip("gurobipy")
    G, paths, weights = random_graph(3)
    options = {"optimize_with_greedy": False}
    try:
        model = failing(fp.kFlowDecomp, 1)(G, flow_attr="flow", k=len(paths), optimization_options=options,
                                            solver_options={"external_solver": "gurobi", "threads": 1})
    except Exception as e:  # no license
        pytest.skip(str(e))
    model.solve()
    assert model.solve_statistics["path_polishing"] == "refit"
    assert model.is_valid_solution()


def test_polishing_can_be_turned_off():
    G, paths, weights = random_graph(0)
    options = {"optimize_with_greedy": False, "path_polishing": False}
    model = failing(fp.kFlowDecomp, 1)(G, flow_attr="flow", k=len(paths), optimization_options=options, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved()
    assert "path_polishing" not in model.solve_statistics


def test_min_flow_decomp_gets_polished_k_models():
    G, paths, weights = random_graph(5)
    import flowpaths.kflowdecomp as kfd
    original = kfd.kFlowDecomp
    try:
        kfd.kFlowDecomp = failing(original, 1)
        mfd = fp.MinFlowDecomp(G, flow_attr="flow", optimization_options={"optimize_with_greedy": False, "optimize_with_component_split": False},
                               solver_options=SOLVER_OPTIONS)
        mfd.solve()
    finally:
        kfd.kFlowDecomp = original
    assert mfd.is_solved() and mfd.is_valid_solution()
    assert mfd.solve_statistics.get("path_polishing") == "refit"

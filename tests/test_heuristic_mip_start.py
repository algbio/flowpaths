"""The heuristic MIP start of kLeastAbsErrors (option optimize_with_heuristic_mip_start; default only with subpath
constraints): the best objective-bound heuristic solution is passed to the solver as a MIP start; the optimum is the
same with and without it (both solvers); the MIP start values of HiGHS (SolverWrapper.set_start_values)."""
import pytest

import flowpaths as fp
from flowpaths.utils import solverwrapper as sw

from test_npo_delta_bounds import random_noisy_dag, constraints_from, solvers

ON = {"optimize_with_heuristic_mip_start": True}
OFF = {"optimize_with_heuristic_mip_start": False}


def solve(G, k, options, solver, **kwargs):
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, optimization_options=dict(options),
                           solver_options={"external_solver": solver, "threads": 1, "time_limit": 60}, **kwargs)
    m.solve()
    return m


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("seed", range(12))
def test_same_optimum_with_and_without_the_start(solver, seed):
    weight_type = int if seed % 2 else float
    G, truth = random_noisy_dag(seed + 600, n_range=(7, 10), paths_range=(3, 5))
    constraints = constraints_from(truth, seed, count=3)
    contraction = {"optimize_with_unitig_contraction": seed % 3 == 0}
    for k in (2, 3, 4):
        a = solve(G, k, {**OFF, **contraction}, solver, weight_type=weight_type, subpath_constraints=constraints)
        b = solve(G, k, {**ON, **contraction}, solver, weight_type=weight_type, subpath_constraints=constraints)
        assert a.is_solved() == b.is_solved()
        if not a.is_solved():
            continue
        assert b.get_objective_value() == pytest.approx(a.get_objective_value(), rel=1e-6, abs=1e-6)
        assert b.is_valid_solution()
        status = b.solve_statistics.get("heuristic_mip_start")
        if status == "set":
            assert "optimize_with_heuristic_mip_start" in b.solve_statistics["optimizations_applied"]
            # the start is a feasible solution: its objective is at least the optimum
            assert b.solve_statistics["heuristic_mip_start_objective"] >= b.get_objective_value() - 1e-6


def test_default_only_with_subpath_constraints():
    G, truth = random_noisy_dag(3, n_range=(7, 9))
    constraints = constraints_from(truth, 3)
    m = solve(G, 3, {}, "highs", subpath_constraints=constraints)
    assert m.optimize_with_heuristic_mip_start is True
    assert m.solve_statistics.get("heuristic_mip_start") in ("set", "not set (layer fixings, or more than k paths)",
                                                            "no heuristic solution")
    m = solve(G, 3, {}, "highs")
    assert m.optimize_with_heuristic_mip_start is False
    assert "heuristic_mip_start" not in m.solve_statistics
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(G, flow_attr="flow", k=2, optimization_options={"optimize_with_heuristic_mip_start": 1})


def test_some_start_is_set():
    found = False
    for seed in range(10):
        G, truth = random_noisy_dag(seed + 700, n_range=(7, 10), paths_range=(3, 5))
        m = solve(G, 3, ON, "highs", subpath_constraints=constraints_from(truth, seed))
        found |= m.solve_statistics.get("heuristic_mip_start") == "set"
    assert found


@pytest.mark.parametrize("feasible", [True, False])
def test_highs_start_values(feasible):
    # min x + y, x + y >= 3, x, y integer in [0, 5]: the start is passed with setSolution before optimize()
    solver = sw.SolverWrapper(external_solver="highs", threads=1)
    x = solver.add_variables(["x"], name_prefix="x", lb=0, ub=5, var_type="integer")
    y = solver.add_variables(["y"], name_prefix="y", lb=0, ub=5, var_type="integer")
    solver.add_constraint(x["x"] + y["y"] >= 3, name="c")
    solver.set_objective(x["x"] + y["y"], sense="minimize")
    solver.set_start_values({x["x"]: 2, y["y"]: 1} if feasible else {x["x"]: 0, y["y"]: 0})
    assert len(solver._pending_start_values) == 2
    solver.optimize()
    assert solver._pending_start_values == {}
    assert solver.get_model_status() == "kOptimal"
    assert solver.get_objective_value() == pytest.approx(3)

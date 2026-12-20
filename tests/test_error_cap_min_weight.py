"""
Regression test: kLeastAbsErrors on DAGs with optimize_with_tight_weight_bounds=False capped the edge errors at
w_max = k * F, so an instance whose path weights must exceed F (a constraint minimum weight 10 on an edge of flow 1)
was infeasible (optimum 9). The error of an edge is now always bounded by max(f, k * W - f). The other error models
(kMinPathError, kLeastSquares and the versions with cycles) are checked on the same instance.
"""

import networkx as nx
import pytest

import flowpaths as fp

from test_contraction import gurobi_available

SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])
MODELS = [
    (fp.kLeastAbsErrors, 9), (fp.kMinPathError, 9), (fp.kLeastSquares, 81),
    (fp.kLeastAbsErrorsCycles, 9), (fp.kMinPathErrorCycles, 9), (fp.kLeastSquaresCycles, 81),
]


def instance():
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    return G


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("tight", [True, False])
@pytest.mark.parametrize("model_class,optimum", MODELS, ids=[m.__name__ for m, _ in MODELS])
def test_min_weight_above_the_flow(model_class, optimum, tight, solver):
    if "Cycles" in model_class.__name__:
        constraints = dict(subset_constraints=[[("a", "b")]], subset_constraints_min_weight=10)
    else:
        constraints = dict(subpath_constraints=[[("a", "b")]], subpath_constraints_min_weight=10)
    model = model_class(instance(), "flow", k=1, weight_type=int,
                        optimization_options={"optimize_with_tight_weight_bounds": tight},
                        solver_options={"external_solver": solver, "threads": 1}, **constraints)
    model.solve()
    assert model.is_solved()
    assert model.get_objective_value() == pytest.approx(optimum)
    assert model.get_solution()["weights"] == [10]


@pytest.mark.parametrize("solver", SOLVERS)
def test_klae_two_paths_on_a_shared_edge(solver):
    # k = 2 paths of weight >= 10 through an edge of flow 1: error 19 > k * F = 2 (also above the old cap)
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=1)
    G.add_edge("a", "b", flow=1)
    G.add_edge("a", "c", flow=1)
    G.add_edge("b", "t", flow=1)
    G.add_edge("c", "t", flow=1)
    for tight in (True, False):
        model = fp.kLeastAbsErrors(G, "flow", k=2, weight_type=int,
                                   subpath_constraints=[[("a", "b")], [("a", "c")]], subpath_constraints_min_weight=10,
                                   optimization_options={"optimize_with_tight_weight_bounds": tight},
                                   solver_options={"external_solver": solver, "threads": 1})
        model.solve()
        assert model.is_solved()
        # s-a carries 20 (error 19); a-b, b-t, a-c, c-t carry 10 (error 9 each)
        assert model.get_objective_value() == pytest.approx(19 + 4 * 9)


@pytest.mark.parametrize("tight", [True, False])
def test_klae_objective_bound_accepts_heavy_paths(tight):
    # The objective-bound heuristics check their solutions against the bounds of the model's error variables: with
    # the old cap k * F (tight bounds off), the heuristic solution (weight 10, error 9) was rejected (no U)
    model = fp.kLeastAbsErrors(instance(), "flow", k=1, weight_type=int,
                               subpath_constraints=[[("a", "b")]], subpath_constraints_min_weight=10,
                               optimization_options={"optimize_with_tight_weight_bounds": tight},
                               solver_options={"threads": 1})
    assert model.solve_statistics["objective_upper_bound"] == 9

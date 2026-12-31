"""Least squares with CP-SAT: with integer weights and flow values, the squares are encoded exactly."""
import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils.solverwrapper import SolverWrapper

pytest.importorskip("ortools")
CPSAT = {"external_solver": "cpsat", "threads": 1}


@pytest.mark.parametrize("lb, ub", [(-3, 4), (0, 0), (2, 7), (-40, 200), (-500, -90)])
def test_exact_square(lb, ub):
    for target in {lb, (lb + ub) // 2, ub}:
        solver = SolverWrapper(**CPSAT)
        x = solver.add_variables([0], "x", lb=lb, ub=ub, var_type="integer")
        t = solver.add_variables([0], "t", lb=0, ub=max(lb * lb, ub * ub), var_type="integer")
        rows = solver.add_exact_square_constraint(x[0], t[0], lb, ub, "square")
        assert rows <= max(1, SolverWrapper.EXACT_SQUARE_MAX_ROWS)
        solver.fix_variable(x[0], target)
        solver.set_objective(t[0], sense="minimize")
        solver.optimize()
        assert solver.get_objective_value() == target * target


@pytest.mark.parametrize("seed", range(25))
def test_brute_force(seed):
    R = random.Random(seed)
    G = nx.DiGraph([("s", "a"), ("s", "b"), ("a", "b"), ("a", "t"), ("b", "t")])
    for e in G.edges:
        G.edges[e]["flow"] = R.randint(0, 6)
    k = R.randint(1, 2)
    paths = [list(zip(p, p[1:])) for p in nx.all_simple_paths(G, "s", "t")]
    best = min(sum((G.edges[e]["flow"] - sum(w for p, w in zip(chosen, weights) if e in p)) ** 2 for e in G.edges)
               for chosen in itertools.combinations_with_replacement(paths, k) for weights in itertools.product(range(7), repeat=k))
    # exact=True without a solver: CP-SAT
    model = fp.kLeastSquares(G, "flow", k=k, weight_type=int, exact=True)
    model.solve()
    assert model.is_solved() and model.is_valid_solution() and model.get_objective_value() == best
    assert model.solve_statistics["approximate"] is False
    assert model.solve_statistics["external_solver"] == "cpsat" and "exact=True" in model.solve_statistics["external_solver_reason"]
    cyclic = G.copy()
    cyclic.add_edge("b", "a", flow=0)
    model = fp.kLeastSquaresCycles(cyclic, "flow", k=k, weight_type=int, solver_options=CPSAT)
    model.solve()
    assert model.is_solved() and model.is_valid_solution() and model.get_objective_value() <= best


def test_errors_and_default():
    G = nx.DiGraph()
    G.add_weighted_edges_from([("s", "a", 3), ("a", "t", 5)], weight="flow")
    for cls in (fp.kLeastSquares, fp.kLeastSquaresCycles):
        with pytest.raises(ValueError):
            cls(G, "flow", k=1, weight_type=float, solver_options=CPSAT)
        with pytest.raises(ValueError):
            cls(G, "flow", k=1, weight_type=int, exact=False, solver_options=CPSAT)
        with pytest.raises(ValueError):
            cls(G, "flow", k=1, exact=True, weight_type=float)
        model = cls(G, "flow", k=1, weight_type=int)
        assert model.exact is True and (model.external_solver, model.external_solver_reason) == ("cpsat", "auto: integer weights")
        model = cls(G, "flow", k=1, exact=True)  # integer weights by default
        assert model.exact is True and model.weight_type is int and model.external_solver == "cpsat"
        model = cls(G, "flow", k=1, weight_type=float)
        assert model.exact is False and (model.external_solver, model.external_solver_reason) == ("highs", f"auto: the default of {cls.__name__}")
        assert cls(G, "flow", k=1, solver_options={"external_solver": "highs"}).external_solver_reason == "given"
    G.edges["s", "a"]["flow"] = 2.5
    with pytest.raises(ValueError):
        fp.kLeastSquares(G, "flow", k=1, exact=True)  # real weights: only with Gurobi
    with pytest.raises(ValueError, match="not an integer"):
        fp.kLeastSquares(G, "flow", k=1, weight_type=int, solver_options=CPSAT)

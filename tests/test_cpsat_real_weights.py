"""Real weights with CP-SAT: multiples of a step, and then a linear program (flowpaths/utils/cpsatbackend.py)."""
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils.solverwrapper import SolverWrapper

pytest.importorskip("ortools")
MODELS = {"kMinPathError": fp.kMinPathError, "kLeastAbsErrors": fp.kLeastAbsErrors}


def _solver(**kwargs):
    return SolverWrapper(external_solver="cpsat", threads=1, cpsat_real_step=0.01, **kwargs)


def _random_graph(seed):
    R = random.Random(seed)
    n, G = R.randint(4, 8), nx.DiGraph()
    for _ in range(R.randint(2, 5)):
        nx.add_path(G, [str(v) for v in [0] + sorted(R.sample(range(1, n - 1), R.randint(0, n - 2))) + [n - 1]])
    for e in G.edges:
        G.edges[e]["flow"] = R.choice([R.randint(0, 30), round(R.random() * 30, R.choice([1, 2, 3])), R.random() * 20])
    return G, R


def test_linear_program_after_the_grid():
    solver = _solver()
    x = solver.add_variables([0, 1], "x", lb=0, ub=10, var_type="continuous")
    b = solver.add_variables([0], "b", lb=0, ub=1, var_type="binary")
    solver.add_constraint(3 * x[0] + x[1] >= 1 + b[0])
    solver.set_objective(x[0] + x[1] + 0.001 * (1 - b[0]) * 1.0 + 2 * b[0], sense="minimize")
    solver.optimize()
    # on the grid: 0.33 + 0.01, without it: 1/3
    assert solver.get_values(x)[0] == pytest.approx(1 / 3, abs=1e-7) and solver.get_values(b)[0] == 0
    assert solver.get_objective_value() == pytest.approx(1 / 3 + 0.001, abs=1e-7)
    assert solver.get_objective_bound() is None


def test_bounds_and_fixing():
    solver = _solver()
    x = solver.add_variables([0], "x", lb=0.123, ub=5.678, var_type="continuous")
    solver.set_objective(-1 * x[0], sense="minimize")
    solver.optimize()
    assert 5.67 - 1e-9 <= solver.get_values(x)[0] <= 5.678 + 1e-9
    solver.fix_variable(x[0], 2.5)
    solver.optimize()
    assert solver.get_values(x)[0] == pytest.approx(2.5)


@pytest.mark.parametrize("step", [0, -0.01, 0.03, 2, "a", True, float("nan")])
def test_invalid_step(step):
    with pytest.raises(ValueError):
        SolverWrapper(external_solver="cpsat", cpsat_real_step=step)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("seed", range(40))
def test_random_real_flows(name, seed):
    G, R = _random_graph(seed)
    k = fp.stDAG(G).get_width() + R.randint(0, 1)
    arguments = {"error_scaling": {R.choice(sorted(G.edges)): 0.3}} if seed % 3 == 0 else {}
    path = nx.dag_longest_path(G)
    if seed % 4 == 1:
        arguments["subpath_constraints"] = [list(zip(path, path[1:]))[:2]]
    values = {}
    for solver in ("cpsat", "highs"):
        model = MODELS[name](G, "flow", k=k, weight_type=float, solver_options={"external_solver": solver, "threads": 1}, **arguments)
        model.solve()
        assert model.is_solved() and model.is_valid_solution()
        values[solver] = model.get_objective_value()
    # the proven limits: 2 k / D, and (k * longest path + number of edges) / D
    limit = 0.02 * k if name == "kMinPathError" else 0.01 * (k * (len(path) + 1) + G.number_of_edges() + 2)
    assert -1e-4 <= values["cpsat"] - values["highs"] <= limit + 1e-4


def test_models_without_real_weights():
    G, _ = _random_graph(1)
    with pytest.raises(ValueError):
        fp.kLeastAbsErrorsCycles(G, "flow", k=3, weight_type=float, solver_options={"external_solver": "cpsat"})

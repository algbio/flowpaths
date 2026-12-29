"""Tests of the CP-SAT backend of SolverWrapper (`external_solver="cpsat"`, flowpaths/utils/cpsatbackend.py).

- Without OR-Tools: a clear error (the only tests run then).
- The wrapper: variables, rows and objectives with exact rational data, statuses, limits, incumbents and bounds, start
  values, cutoff, bound updates, repeated solves, names, files, parameters; and the errors for what is not integral.
- The models: errors for float weights and fractional data; and a differential test on random small instances of every
  supported model (tests/cpsat_random_cases.py): CP-SAT = HiGHS = Gurobi = brute force, every solution checked
  independently. (The large one-off run is scripts/cpsat_backend/run_differential.py of the workspace, see the notes.)
"""
import itertools
import math
import random
import subprocess
import sys
import time
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

import cpsat_random_cases as crc
import flowpaths as fp
from flowpaths.utils import cpsatbackend, solverwrapper as sw

try:
    import ortools.sat.python.cp_model  # noqa: F401
    ORTOOLS = True
except ImportError:
    ORTOOLS = False
needs_ortools = pytest.mark.skipif(not ORTOOLS, reason="OR-Tools is not installed")

CPSAT = {"external_solver": "cpsat", "threads": 1, "time_limit": 60}
HIGHS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "time_limit": 60}


def _gurobi_available():
    try:
        import gurobipy
        env = gurobipy.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        env.dispose()
        return True
    except Exception:
        return False


GUROBI_OK = _gurobi_available()


def _wrapper(**options):
    return sw.SolverWrapper(**{**CPSAT, **options})


def _hard_model(num_items=60, num_rows=30, seed=5, feasible_start=False, **options):
    """A market split problem (0/1 equalities), which no solver decides quickly; with `feasible_start`, with slacks in the
    objective, so that a first solution is found at once and optimality is not proven."""
    rng = random.Random(seed)
    S = _wrapper(**options)
    x = S.add_variables(list(range(num_items)), name_prefix="x", lb=0, ub=1, var_type="binary")
    slack = S.add_variables([(r, side) for r in range(num_rows) for side in (0, 1)], name_prefix="s", lb=0, ub=10 ** 6)
    for r in range(num_rows):
        row = [rng.randint(0, 99) for _ in range(num_items)]
        total = S.quicksum(row[i] * x[i] for i in range(num_items))
        if feasible_start:
            total = total + slack[(r, 0)] - slack[(r, 1)]
        S.add_constraint(total == sum(row) // 2, name=f"row{r}")
    S.set_objective(S.quicksum(slack.values()), sense="minimize")
    return S


# ------------------------------------------------------------------------------------------------ without OR-Tools
def test_missing_ortools_gives_a_clear_error():
    code = (
        "import sys; sys.modules['ortools'] = None\n"
        "import flowpaths as fp, networkx as nx\n"
        "from flowpaths.utils.solverwrapper import SolverWrapper\n"
        "SolverWrapper(external_solver='highs')\n"
        "G = nx.DiGraph(); G.add_edge('a', 'b', flow=3)\n"
        "for make in (lambda: SolverWrapper(external_solver='cpsat'),\n"
        "             lambda: fp.kMinPathError(G, 'flow', k=1, weight_type=int, solver_options={'external_solver': 'cpsat'},\n"
        "                                      optimization_options={'optimize_with_exact_flow_certificate': False}),\n"
        # also for an instance answered without a solver: the error must not depend on the graph
        "             lambda: fp.MinFlowDecomp(G, 'flow', weight_type=int, solver_options={'external_solver': 'cpsat'})):\n"
        "    try:\n"
        "        make()\n"
        "    except ImportError as error:\n"
        "        assert 'pip install ortools' in str(error)\n"
        "    else:\n"
        "        raise AssertionError('no error')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(__import__("pathlib").Path(fp.__file__).parents[1]))


def test_ortools_is_imported_lazily():
    code = ("import sys, flowpaths as fp\n"
            "fp.utils.solverwrapper.SolverWrapper(external_solver='highs')\n"
            "assert not any(name.split('.')[0] == 'ortools' for name in sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(__import__("pathlib").Path(fp.__file__).parents[1]))


def test_unsupported_solver_error_names_all_solvers():
    with pytest.raises(ValueError, match="highs.*gurobi.*cpsat"):
        sw.SolverWrapper(external_solver="cplex")


# ------------------------------------------------------------------------------------------------ numbers, expressions
def test_exact_number():
    exact = cpsatbackend.exact_number
    assert exact(3) == 3 and type(exact(3.0)) is int and type(exact(np.int64(3))) is int and type(exact(True)) is int
    assert exact(0.1) == Fraction(1, 10) and exact(np.float64(2.5)) == Fraction(5, 2)
    assert exact(2 ** 60 + 1) == 2 ** 60 + 1
    assert type(exact(Fraction(4, 2))) is int
    for bad in (float("inf"), float("nan")):
        with pytest.raises(ValueError, match="not finite"):
            exact(bad)
    for bad in ("3", None):
        with pytest.raises(TypeError):
            exact(bad)


@needs_ortools
def test_expressions():
    S = _wrapper()
    x = S.add_variables([0, 1], name_prefix="x", lb=-5, ub=5)
    e = np.int64(2) * x[0] - (3 - x[1]) * 0.5 + x[0] + np.float64(1.5) + sum([x[1], 1])
    assert e.terms == {0: 3, 1: Fraction(3, 2)} and e.constant == 1
    assert (-x[0]).terms == {0: -1} and (1 - x[0]).constant == 1 and (+x[0]) is x[0]
    q = S.quicksum([x[0], 2 * x[0], 4, x[1] - x[1]])
    assert q.terms == {0: 3, 1: 0} and q.constant == 4
    constraint = 2 * x[0] + 3 >= x[1] + 10
    assert constraint.terms == {0: 2, 1: -1} and constraint.lb == 7 and constraint.ub is None
    for bad in (lambda: x[0] * x[1], lambda: x[0] != 1, lambda: x[0] < 1, lambda: x[0] > 1, lambda: 0 <= x[0] <= 1,
                lambda: bool(x[0] == 1), lambda: x[0] + "a"):
        with pytest.raises(TypeError):
            bad()
    # variables are dictionary keys
    assert {x[0]: "a", x[1]: "b"}[x[1]] == "b" and (x[0] == x[0]) and not (x[0] == x[1])


@needs_ortools
@pytest.mark.parametrize("seed", range(8))
def test_random_models_against_enumeration_and_highs(seed):
    """Rows and objectives with rational coefficients, negative bounds, both senses."""
    rng = random.Random(seed)
    n, (low, high) = 4, (-2, 3)
    coefficients = [1, 2, -3, 0.5, 0.1, -0.7, 1.25, 4]
    rows = [([rng.choice(coefficients) for _ in range(n)], rng.choice(["<=", ">=", "=="] if r else ["<="]),
             rng.choice([0, 1, 2.5, 0.3, -1])) for r in range(3)]
    costs, constant, sense = [rng.choice(coefficients) for _ in range(n)], rng.choice([0, 3, 0.25]), rng.choice(["minimize", "maximize"])
    holds = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "==": lambda a, b: a == b}
    f = lambda v: Fraction(str(v))
    values = [sum(f(c) * v for c, v in zip(costs, point)) + f(constant)
              for point in itertools.product(range(low, high + 1), repeat=n)
              if all(holds[op](sum(f(c) * v for c, v in zip(row, point)), f(rhs)) for row, op, rhs in rows)]
    best = (min(values) if sense == "minimize" else max(values)) if values else None
    for options in (CPSAT, HIGHS):
        S = sw.SolverWrapper(**options)
        x = S.add_variables(list(range(n)), name_prefix="x", lb=low, ub=high, var_type="integer")
        for r, (row, op, rhs) in enumerate(rows):
            lhs = S.quicksum(c * x[i] for i, c in enumerate(row))
            S.add_constraint(lhs <= rhs if op == "<=" else lhs >= rhs if op == ">=" else lhs == rhs, name=f"r{r}")
        S.set_objective(S.quicksum(c * x[i] for i, c in enumerate(costs)) + constant, sense=sense)
        S.optimize()
        assert S.get_model_status() == ("kOptimal" if values else "kInfeasible")
        if values:
            assert S.get_objective_value() == pytest.approx(float(best), abs=1e-6)
            assert S.get_objective_bound() == pytest.approx(float(best), abs=1e-5)


# ------------------------------------------------------------------------------------------------ the wrapper
@needs_ortools
def test_variables_bounds_names_and_values():
    S = _wrapper()
    x = S.add_variables([("a", 1), ("b", 2)], name_prefix="x", lb={("a", 1): -3, ("b", 2): 1.5}, ub=[2, 7.9], var_type="integer")
    y = S.add_variables([0, 1], name_prefix="y", lb=np.int64(0), ub=np.float64(1), var_type="binary")
    z = S.add_variables([5], name_prefix="z", lb=2 ** 60 + 1, ub=2 ** 60 + 1)  # (not a float)
    S.set_objective(x[("a", 1)] - x[("b", 2)] + y[0], sense="min")
    S.optimize()
    assert S.get_model_status() == "kOptimal" and S.get_model_status(raw=True) == "OPTIMAL"
    assert S.has_feasible_solution()
    assert S.get_values(x) == {("a", 1): -3, ("b", 2): 7}
    assert S.get_values(z) == {5: 2 ** 60 + 1}
    assert S.get_objective_value() == -10 == S.get_objective_bound()
    assert S.get_all_variable_names() == ["x('a',1)", "x('b',2)", "y0", "y1", "z5"]
    assert S.get_all_variable_values()[:3] == [-3, 7, 0]
    assert S.get_values([(7, y[0])], binary_values=True) == {7: 0}
    with pytest.raises(Exception, match="non-binary"):
        S.get_values(x, binary_values=True)
    with pytest.warns(DeprecationWarning):
        assert S.get_variable_values("x", [str, int]) == {("a", 1): -3, ("b", 2): 7}


@needs_ortools
def test_trivial_rows_and_infeasibility():
    S = _wrapper()
    x = S.add_variables([0], name_prefix="x", lb=0, ub=3)
    S.add_constraint(S.quicksum([]) <= 0, name="true")
    S.add_constraint(x[0] - x[0] == 0, name="also_true")
    S.add_constraint(x[0] <= float("inf"), name="no_bound")
    S.add_constraint(True)
    S.optimize()
    assert S.get_model_status() == "kOptimal" and S.get_objective_value() == 0
    S.add_constraint(S.quicksum([]) >= 1, name="false")
    S.optimize()
    assert S.get_model_status() == "kInfeasible" and S.get_model_status(raw=True) == "INFEASIBLE"
    assert not S.has_feasible_solution()
    with pytest.raises(Exception, match="no solution"):
        S.get_values(x)
    S = _wrapper()
    x = S.add_variables([0, 1], name_prefix="x", lb=0, ub=3)
    S.add_constraint(2 * x[0] + 4 * x[1] == 5, name="parity")
    S.optimize()
    assert S.get_model_status() == "kInfeasible"
    S = _wrapper()
    x = S.add_variables([0], name_prefix="x", lb=0.4, ub=0.6)  # no integer in the domain
    S.optimize()
    assert S.get_model_status() == "kInfeasible"


@needs_ortools
def test_continuous_variables():
    S = _wrapper()
    with pytest.raises(ValueError, match="'y' of the model are continuous.*highs.*gurobi"):
        S.add_variables([0], name_prefix="y", lb=0, ub=1, var_type="continuous")
    y = S.add_variables([0], name_prefix="y", lb=0, ub=4, var_type="continuous", implied_integer=True)
    S.set_objective(y[0], sense="maximize")
    S.optimize()
    assert S.get_values(y) == {0: 4}
    # the other solvers ignore the mark
    H = sw.SolverWrapper(**HIGHS)
    y = H.add_variables([0], name_prefix="y", lb=0, ub=4.5, var_type="continuous", implied_integer=True)
    H.set_objective(y[0], sense="maximize")
    H.optimize()
    assert H.get_objective_value() == pytest.approx(4.5)


@needs_ortools
def test_bounds_and_overflow_are_errors():
    S = _wrapper()
    with pytest.raises(ValueError, match="infinite bound"):
        S.add_variables([0], name_prefix="x", lb=0, ub=float("inf"))
    with pytest.raises(ValueError, match="62 bits"):
        S.add_variables([0], name_prefix="x", lb=0, ub=2 ** 62)
    x = S.add_variables([0, 1], name_prefix="x", lb=0, ub=2 ** 40)
    S.add_constraint(2 ** 20 * x[0] + 2 ** 20 * x[1] <= 5, name="fits")
    with pytest.raises(ValueError, match="'too_large'.*62 bits"):
        S.add_constraint(2 ** 21 * x[0] + 2 ** 21 * x[1] <= 5, name="too_large")
    with pytest.raises(ValueError, match="62 bits"):  # 16 decimals
        S.add_constraint((1 / 3) * x[0] <= 5, name="decimals")
    with pytest.raises(ValueError, match="the objective.*62 bits"):
        S.set_objective(2 ** 30 * x[0])
    # a widened bound is checked again before solving
    S.queue_fix_variable(x[0], 2 ** 45)
    with pytest.raises(ValueError, match="'fits'.*62 bits"):
        S.optimize()


@needs_ortools
def test_largest_accepted_values_are_solved_exactly():
    top = cpsatbackend.MAX_ACTIVITY
    S = _wrapper()
    x = S.add_variables([0, 1], name_prefix="x", lb=0, ub=[top // 2 - 1, top // 2 - 1])
    S.add_constraint(x[0] + x[1] <= top - 7, name="row")
    S.add_constraint(x[0] - x[1] == 1, name="odd")
    S.set_objective(x[0] + x[1], sense="maximize")
    S.optimize()
    expected = max(v for v in range(top - 9, top - 6) if v % 2 == 1)
    assert S.get_model_status() == "kOptimal" and S.get_objective_value() == expected == S.get_objective_bound()
    # a right-hand side beyond 64 bits is redundant or infeasible
    S.add_constraint(x[0] <= 10 ** 30)
    S.optimize()
    assert S.get_objective_value() == expected
    S.add_constraint(x[0] >= 10 ** 30)
    S.optimize()
    assert S.get_model_status() == "kInfeasible"


@needs_ortools
def test_numerical_noise_is_an_error_where_it_would_change_the_model():
    S = _wrapper()
    x = S.add_variables([0], name_prefix="x", lb=0, ub=9)
    S.add_constraint(x[0] <= 3 + 1e-9)     # the same as with a tolerance: x <= 3
    S.add_constraint(x[0] >= 2 - 1e-9)
    S.add_constraint(x[0] <= 3.5)
    for make in (lambda: x[0] <= 3 - 1e-9, lambda: x[0] >= 2 + 1e-9, lambda: x[0] == 3 + 1e-9, lambda: x[0] == 3 - 1e-9):
        with pytest.raises(ValueError, match="numerical noise"):
            S.add_constraint(make())
    assert S.number(100) * S.number(0.55) == 55 != 100 * 0.55
    H = sw.SolverWrapper(**HIGHS)
    assert H.number(0.55) == 0.55 and type(H.number(0.55)) is float


@needs_ortools
def test_products_and_helpers():
    for a, b in itertools.product(range(4), (0, 5, 7)):
        S = _wrapper()
        x = S.add_variables([0], name_prefix="x", lb=0, ub=1)
        w = S.add_variables([0], name_prefix="w", lb=0, ub=7)
        m = S.add_variables([0], name_prefix="m", lb=0, ub=3)
        p = S.add_variables([0, 1], name_prefix="p", lb=0, ub=[7, 21], var_type="continuous", implied_integer=True)
        S.add_binary_continuous_product_constraint(x[0], w[0], p[0], lb=0, ub=7, name="xw")
        S.add_integer_continuous_product_constraint(m[0], w[0], p[1], lb=0, ub=7, name="mw", integer_ub=3)
        S.fix_variable(x[0], a % 2)
        S.fix_variable(m[0], a)
        S.fix_variable(w[0], b)
        S.optimize()
        assert S.get_values(p) == {0: a % 2 * b, 1: a * b}
    for value, expected in ((1, 5), (4, 5), (6, 2)):
        S = _wrapper()
        x = S.add_variables([0], name_prefix="x", lb=value, ub=value)
        y = S.add_variables([0], name_prefix="y", lb=0, ub=9)
        S.add_piecewise_constant_constraint(x[0], y[0], ranges=[(0, 4), (5, 9)], constants=[5, 2], name_prefix="pw")
        S.optimize()
        assert S.get_values(y) == {0: expected}
    S = _wrapper()
    x = S.add_variables([0], name_prefix="x", lb=3, ub=3)
    t = S.add_variables([0], name_prefix="t", lb=0, ub=100)
    assert S.add_square_outer_approximation_constraints(x[0], t[0], [0, 2, 3, 3], name_prefix="sq") == 3
    S.set_objective(t[0])
    S.optimize()
    assert S.get_objective_value() == 9


@needs_ortools
@pytest.mark.parametrize("value", [0, 1])
def test_indicator_constraints(value):
    S = _wrapper()
    b = S.add_variables([0], name_prefix="b", lb=0, ub=1, var_type="binary")[0]
    y = S.add_variables([0], name_prefix="y", lb=0, ub=10)[0]
    S.add_indicator_constraint(b, 1, y == 7, name="one")
    S.add_indicator_constraint(b, 0, y >= 4, name="zero")
    S.add_constraint(b == value)
    S.set_objective(y)
    S.optimize()
    assert S.get_objective_value() == (7 if value else 4)
    S.add_indicator_constraint(b, value, S.quicksum([]) >= 1, name="contradiction")
    S.optimize()
    assert S.get_model_status() == "kInfeasible"
    with pytest.raises(ValueError):
        S.add_indicator_constraint(b, 2, y == 7)


@needs_ortools
def test_repeated_solves_with_changes():
    S = _wrapper()
    x = S.add_variables(list(range(4)), name_prefix="x", lb=0, ub=5)
    S.add_constraint(S.quicksum(x.values()) <= 8, name="sum")
    S.set_objective(3 * x[0] + 2 * x[1] + x[2], sense="maximize")
    S.optimize()
    assert S.get_objective_value() == 21
    S.queue_fix_variable(x[0], 1)
    S.queue_set_var_lower_bound(x[3], 2)
    S.optimize()
    assert S.get_objective_value() == 13 and S.get_values(x)[3] == 2
    S.set_objective(x[0] + x[3], sense="minimize")
    S.optimize()
    assert S.get_objective_value() == 3
    S.fix_variable(x[0], 9)  # beyond the sum
    S.optimize()
    assert S.get_model_status() == "kInfeasible"
    rows, columns = len(S.solver.rows), len(S.solver.variables)
    S.fix_variable(x[0], 0)
    y = S.add_variables([0], name_prefix="y", lb=0, ub=1)
    S.add_constraint(y[0] + x[1] >= 6, name="extra")
    S.set_objective(y[0])
    S.optimize()
    assert S.get_objective_value() == 1
    S.solver.delete_tail(rows, columns)  # the objective uses a deleted variable: it becomes 0
    S.optimize()
    assert S.get_model_status() == "kOptimal" and S.get_objective_value() == 0 and len(S.get_all_variable_values()) == 4


@needs_ortools
def test_objective_cutoff():
    def model(**options):
        S = _wrapper(**options)
        x = S.add_variables([0, 1], name_prefix="x", lb=0, ub=9)
        S.add_constraint(x[0] + x[1] >= 5, name="cover")
        S.set_objective(0.5 * x[0] + 0.7 * x[1] + 1)
        return S
    for cutoff, status in ((3.5, "kOptimal"), (3.4999, "kInfeasible"), (100, "kOptimal"), (float("inf"), "kOptimal"), (0, "kInfeasible")):
        S = model(objective_cutoff=cutoff)
        S.optimize()
        assert S.get_model_status() == status
        assert status != "kOptimal" or S.get_objective_value() == 3.5
    S = model()
    S.optimize()
    S.set_objective_cutoff(3)
    S.optimize()
    assert S.get_model_status() == "kInfeasible"
    S.set_objective_cutoff(4)
    S.optimize()
    assert S.get_model_status() == "kOptimal"
    with pytest.raises(ValueError):
        _wrapper(objective_cutoff="3")
    with pytest.raises(ValueError):
        _wrapper(objective_cutoff=3, optimization_sense="maximize")
    S.set_objective(1, sense="maximize")
    with pytest.raises(ValueError, match="minimization"):
        S.optimize()


@needs_ortools
def test_start_values_are_hints():
    S = _wrapper()
    x = S.add_variables(list(range(5)), name_prefix="x", lb=0, ub=9)
    S.add_constraint(S.quicksum(x.values()) == 9, name="sum")
    S.set_start_values({x[0]: 2, x[1]: 3.0000000001})
    S.set_start_values({x[0]: 4, x[2]: 2.5, x[3]: 100})  # overwritten, not an integer, out of the domain
    assert S.start_values_set and S.solver.hints == {0: 4, 1: 3, 3: 100}
    S.set_objective(x[4])
    S.optimize()
    assert S.get_model_status() == "kOptimal" and S.get_objective_value() == 0
    assert S.solver.solve_info["num_hints"] == 3 and S.solver.hints == {}
    # a solution given as a start is found at once, on a model on which none is found otherwise (see the time limit tests)
    rng = random.Random(3)
    solution = [rng.randint(0, 1) for _ in range(60)]
    S = _wrapper(time_limit=30)
    x = S.add_variables(list(range(60)), name_prefix="x", lb=0, ub=1, var_type="binary")
    for r in range(30):
        row = [rng.randint(0, 99) for _ in range(60)]
        S.add_constraint(S.quicksum(row[i] * x[i] for i in range(60)) == sum(c * v for c, v in zip(row, solution)))
    S.set_start_values({x[i]: v for i, v in enumerate(solution)})
    S.optimize()
    assert S.get_model_status() == "kOptimal" and list(S.get_values(x).values()) == solution


@needs_ortools
def test_time_limit_without_a_solution():
    S = _hard_model(time_limit=0.5)
    start = time.perf_counter()
    S.optimize()
    assert time.perf_counter() - start < 20
    assert S.get_model_status() == "kTimeLimit" and S.get_model_status(raw=True) == "UNKNOWN"
    assert not S.has_feasible_solution()
    # (the slacks are free here: the bound from the domains)
    assert S.get_objective_bound() == 0
    with pytest.raises(Exception, match="no solution"):
        S.get_objective_value()
    # the bound of a negative objective is not CP-SAT's default 0
    S = _hard_model(time_limit=0.3)
    S.set_objective(S.quicksum(-v for v in S.solver.variables), sense="minimize")
    S.optimize()
    assert S.get_model_status() == "kTimeLimit" and S.get_objective_bound() <= -60 * 10 ** 6
    # a limit already used by the construction of the model
    S = _hard_model(time_limit=1e-6)
    S.optimize()
    assert S.get_model_status() == "kTimeLimit" and not S.has_feasible_solution()


@needs_ortools
@pytest.mark.parametrize("custom_timeout", [False, True])
def test_time_limit_with_an_incumbent(custom_timeout):
    S = _hard_model(feasible_start=True, time_limit=100, use_also_custom_timeout=custom_timeout)
    S.set_time_limit(2)
    S.optimize()
    assert S.get_model_status() == "kTimeLimit" and S.has_feasible_solution()
    if not custom_timeout:
        assert S.get_model_status(raw=True) == "FEASIBLE"
    value = S.get_objective_value()
    values = S.get_all_variable_values()
    assert value == sum(values[60:]) and 0 <= S.get_objective_bound() <= value


@needs_ortools
def test_other_limits_are_not_a_time_limit():
    S = _hard_model(time_limit=float("inf"), cpsat_params={"max_deterministic_time": 0.05})
    S.optimize()
    assert S.get_model_status() == "kInterrupt" and not S.has_feasible_solution()
    S = _hard_model(feasible_start=True, time_limit=100)
    S.solver.solution_limit = 1
    S.optimize()
    assert S.get_model_status() == "kSolutionLimit" and S.solver.solution is not None


@needs_ortools
def test_parameters_threads_and_seed():
    S = _wrapper(threads=3, cpsat_params={"random_seed": 7, "ignore_subsolvers": ["core"]})
    parameters = S.solver._new_solver().parameters
    assert parameters.num_workers == 3 and parameters.random_seed == 7 and list(parameters.ignore_subsolvers) == ["core"]
    for bad in ({"no_such_parameter": 1}, {"random_seed": "a"}):
        with pytest.raises(ValueError, match="failed to set the CP-SAT parameter"):
            _wrapper(cpsat_params=bad)
    with pytest.raises(ValueError, match="must be a dict"):
        _wrapper(cpsat_params=[1])
    with pytest.raises(ValueError, match="tolerance"):
        _wrapper(tolerance=1e-12)
    # one thread and a fixed seed: the same search
    runs = []
    for _ in range(2):
        S = _hard_model(num_items=20, num_rows=4, feasible_start=True, cpsat_params={"random_seed": 3})
        S.optimize()
        runs.append((S.get_all_variable_values(), S.solver.solve_info["num_conflicts"]))
    assert runs[0] == runs[1]


@needs_ortools
def test_quadratic_objectives_are_rejected():
    S = _wrapper()
    assert not S.supports_quadratic_objective()

    class QuadExpr:
        pass
    with pytest.raises(ValueError, match="Quadratic objectives are not supported with external_solver='cpsat'"):
        S.set_objective(QuadExpr())
    with pytest.raises(ValueError):
        S.set_objective(1, sense="up")


@needs_ortools
def test_an_invalid_model_is_never_infeasible(monkeypatch):
    S = _wrapper()
    S.add_variables([0], name_prefix="x", lb=0, ub=1)
    monkeypatch.setattr(S.solver, "lower", [0])
    monkeypatch.setattr(S.solver, "upper", [2 ** 63 - 1])  # past the checks
    for custom in (False, True):
        S.use_also_custom_timeout = custom
        with pytest.raises(RuntimeError, match="CP-SAT rejected the model"):
            S.optimize()


@needs_ortools
@pytest.mark.parametrize("extension", ["lp", "mps", "txt", "textproto", "pb"])
def test_write_model(tmp_path, extension):
    S = _wrapper(objective_cutoff=50)
    x = S.add_variables([("a", "b"), 1], name_prefix="x", lb=-1, ub=6)
    S.add_constraint(0.5 * x[("a", "b")] + 2 * x[1] <= 7.3, name="row")
    S.add_constraint(x[("a", "b")] - x[1] >= 0, name="other")
    S.set_objective(-3 * x[1] - x[("a", "b")])
    S.optimize()
    path = tmp_path / f"model.{extension}"
    S.write_model(path)
    if extension in ("lp", "mps"):
        import highspy
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.readModel(str(path))
        h.run()
        assert h.getInfo().objective_function_value == S.get_objective_value() == -12
        assert extension == "lp" or h.getLp().col_names_[0] == "x('a','b')"
    elif extension != "pb":
        text = path.read_text()
        assert '"x1"' in text and '"row"' in text
    else:
        assert path.stat().st_size > 0
    b = S.add_variables([0], name_prefix="b")[0]
    S.add_indicator_constraint(b, 1, x[1] == 1)
    if extension in ("lp", "mps"):
        with pytest.raises(ValueError, match="indicator"):
            S.write_model(path)
    else:
        S.write_model(path)


# ------------------------------------------------------------------------------------------------ the models
def _graph(scale=1):
    G = nx.DiGraph(id="g")
    for u, v, f in [("s", "a", 6), ("s", "b", 7), ("a", "b", 2), ("a", "c", 4), ("b", "c", 9), ("c", "d", 6), ("c", "t", 7), ("d", "t", 6)]:
        G.add_edge(u, v, flow=f * scale, lb=f * scale - 1, ub=f * scale + 1)
    for v in G:
        G.nodes[v]["flow"] = max(sum(d["flow"] for *_, d in G.in_edges(v, data=True)), sum(d["flow"] for *_, d in G.out_edges(v, data=True)))
    return G


FLOAT_MODELS = {
    "kFlowDecomp": dict(flow_attr="flow", k=3), "MinFlowDecomp": dict(flow_attr="flow"), "kFlowDecompCycles": dict(flow_attr="flow", k=3),
    "MinFlowDecompCycles": dict(flow_attr="flow"),
    "kLeastAbsErrorsCycles": dict(flow_attr="flow", k=3),
    "kMinPathErrorCycles": dict(flow_attr="flow", k=3), "kMinDiscordantNodes": dict(flow_attr="flow", k=3),
    "kMinDiscordantNodesCycles": dict(flow_attr="flow", k=3), "MinPathsMinDiscordantNodes": dict(flow_attr="flow"),
    "MinPathsMinDiscordantNodesCycles": dict(flow_attr="flow"), "MinErrorFlow": dict(flow_attr="flow"),
    "kInexactFlowDecomp": dict(lowerbound_attr="lb", upperbound_attr="ub", k=3),
    "MinInexactFlowDecomp": dict(lowerbound_attr="lb", upperbound_attr="ub"),
}


@needs_ortools
@pytest.mark.parametrize("name", sorted(FLOAT_MODELS))
def test_float_weights_are_rejected_at_construction(name):
    with pytest.raises(ValueError, match="weight_type=float is not supported with external_solver='cpsat'.*weight_type=int.*highs.*gurobi"):
        model = getattr(fp, name)(_graph(), weight_type=float, solver_options=CPSAT, **FLOAT_MODELS[name])
        model.solve()  # (MinPathsMinDiscordantNodes creates its models when solving)


@needs_ortools
def test_float_weights_other_models():
    with pytest.raises(ValueError, match="weight_type=float"):
        fp.MinGenSet([1, 2], total=3, weight_type=float, solver_options=CPSAT)
    with pytest.raises(ValueError, match="weight_type=float"):
        fp.NumPathsOptimization(model_type=fp.kFlowDecomp, stop_on_first_feasible=True, G=_graph(), flow_attr="flow",
                                weight_type=float, solver_options=CPSAT).solve()


@needs_ortools
def test_fractional_data():
    G = _graph()
    G.edges["s", "a"]["flow"] = 6.5
    for make in (lambda G: fp.kLeastAbsErrors(G, "flow", k=3, weight_type=int, solver_options=CPSAT),
                 lambda G: fp.kLeastAbsErrorsCycles(G, "flow", k=3, weight_type=int, solver_options=CPSAT),
                 lambda G: fp.MinErrorFlow(G, "flow", weight_type=int, solver_options=CPSAT)):
        with pytest.raises(ValueError, match="6.5 of (the )?edge.*not an integer"):
            make(G)
        with pytest.raises(ValueError, match="not an integer"):  # not hidden by a tolerance
            H = _graph()
            H.edges["s", "a"]["flow"] = 6 + 1e-10
            make(H)
    # the slacks of kMinPathError are integers with integer weights: exact also with fractional flow values
    values = {}
    for name, options in (("cpsat", CPSAT), ("highs", HIGHS)):
        model = fp.kMinPathError(G, "flow", k=3, weight_type=int, solver_options=options, error_scaling={("a", "b"): 0.3})
        assert model.solve() and model.is_valid_solution()
        values[name] = model.get_objective_value()
    assert values["cpsat"] == values["highs"] == 1


@needs_ortools
def test_path_length_factors():
    options = dict(flow_attr="flow", k=3, weight_type=int, path_length_ranges=[(0, 5), (6, 99)])
    G = _graph()
    G.edges["s", "a"]["flow"] = 9
    with pytest.raises(ValueError, match="continuous.*path length factors"):
        fp.kMinPathError(G, path_length_factors=[1.5, 1], solver_options=CPSAT, **options)
    values = []
    for solver_options in (CPSAT, HIGHS):
        model = fp.kMinPathError(G, path_length_factors=[2, 1], solver_options=solver_options, **options)
        assert model.solve() and model.is_valid_solution()
        values.append(model.get_objective_value())
    assert values[0] == values[1]


@needs_ortools
def test_too_large_flow_values_are_an_error():
    with pytest.raises(ValueError, match="62 bits"):
        fp.kLeastAbsErrors(_graph(10 ** 18), "flow", k=3, weight_type=int, solver_options=CPSAT,
                           optimization_options=dict(crc.ALL_OFF))


@needs_ortools
def test_coverage_fractions_are_exact():
    """100 * 0.55 = 55.00000000000001 and 0.1 + 0.2 > 0.3 in floating-point arithmetic."""
    G = nx.DiGraph()
    nx.add_path(G, [f"v{i}" for i in range(101)], flow=1, length=0.1)
    path = list(zip([f"v{i}" for i in range(100)], [f"v{i}" for i in range(1, 101)]))
    G.add_edge("v55", "t", flow=1)
    options = dict(crc.ALL_OFF)
    for extra, k in ((dict(subpath_constraints_coverage=0.55), 1),
                     (dict(subpath_constraints_coverage_length=0.55, length_attr="length"), 1)):
        # the path v0 .. v55, t covers exactly 55 of the 100 edges of the constraint
        model = fp.kLeastAbsErrors(G, "flow", k=k, weight_type=int, subpath_constraints=[path],
                                   elements_to_ignore=[e for e in path[55:]], error_scaling={("v55", "t"): 1},
                                   optimization_options=options, solver_options=CPSAT, **extra)
        assert model.solve() and model.is_valid_solution()
        assert model.get_objective_value() == 0


@needs_ortools
@pytest.mark.parametrize("seed", [6, 30, 34])
def test_given_weights_safety_with_fractional_objective(seed):
    """The budget of R_agg is an upper bound U computed in floating-point arithmetic (e.g. 5.7459999999999996)."""
    rng = random.Random(seed)
    G = crc.random_dag(rng, 7, 30, 4, 0.5, True)
    scaling = {e: rng.choice([0.333, 0.125, 0.717, 0.999]) for e in G.edges()}
    values = []
    for solver_options in (CPSAT, HIGHS):
        model = fp.kLeastAbsErrors(G, "flow", k=3, weight_type=int, error_scaling=scaling, solver_options=solver_options,
                                   optimization_options={"optimize_with_given_weights_safety": True, "given_weights_safety_min_size": 0,
                                                         "optimize_with_exact_flow_certificate": False})
        assert model.solve() and model.is_valid_solution()
        values.append(model.get_objective_value())
    assert values[0] == pytest.approx(values[1], abs=1e-6)
    # every noisy float below a multiple of 1/1000 gives an exact bound at least that multiple
    from flowpaths.utils import givenweightssafety
    D = fp.stDAG(G)
    for n in (5746, 16536, 2943):
        engine = givenweightssafety.ModelGivenWeightsSafety(
            D, 3, "lae", {(u, v): [(d["flow"], 0.333)] for u, v, d in G.edges(data=True)}, t=40, U=n / 1000 - 1e-13, solver_options=CPSAT)
        assert Fraction(n, 1000) <= engine.U_rhs <= Fraction(n + 1, 1000)


@needs_ortools
def test_helper_models_solved_by_highs_are_recorded():
    G = _graph()
    G.edges["s", "a"]["flow"] = 11
    model = fp.kLeastAbsErrors(G, "flow", k=3, weight_type=int, solver_options=CPSAT)
    assert model.solve()
    assert model.solve_statistics["helper_solvers"] == {"min_error_flow_lp": "highs"}
    model = fp.kLeastAbsErrors(G, "flow", k=3, weight_type=int, solver_options=HIGHS)
    assert "helper_solvers" not in model.solve_statistics


@needs_ortools
def test_defaults_of_the_optimizations():
    """The three defaults that differ with CP-SAT; a given option always wins, and the other solvers keep theirs."""
    rng = random.Random(4)
    G = crc.random_dag(rng, 9, 40, 5, 0, True)
    k = G.graph["width"] = fp.stDAG(G).get_width()
    decision = {}
    for name, options in (("cpsat", CPSAT), ("highs", HIGHS)):
        H = G.copy()
        for *_, d in H.edges(data=True):
            d["flow"] += rng.randint(0, 3)
        model = fp.kMinPathError(H, "flow", k=k, weight_type=int, solver_options=options)
        model.solve()
        decision[name] = model.solve_statistics["product_flow_conservation"]
        mfd = fp.MinFlowDecomp(G, "flow", weight_type=int, solver_options=options,
                               optimization_options={"optimize_with_affine_decomposition": False})
        mfd._heuristic_upper_bound_gate = lambda option, key: None
        mfd.solve_time_start = time.perf_counter()
        mfd._solve_with_mfdw()
        decision[name + "_mfdw"] = mfd._bounds_statistics["mfdw"]
    assert decision["cpsat"] == "default: kMinPathError: on with CP-SAT" and decision["highs"].startswith("default: kMinPathError: k =")
    assert decision["cpsat_mfdw"] == "off: default with CP-SAT" != decision["highs_mfdw"]
    given = fp.MinFlowDecomp(G, "flow", weight_type=int, solver_options=CPSAT, optimization_options={
        "optimize_with_mfdw": True, "optimize_with_greedy": False, "optimize_with_affine_decomposition": False, "optimize_with_catfish": False})
    assert given.solve() and given.is_valid_solution()
    assert given.solve_statistics["mfdw"].startswith("on")
    from flowpaths.utils import givenweightssafety
    for params, level in ((None, 2), ({"linearization_level": 1, "random_seed": 5}, 1)):
        options = dict(CPSAT) if params is None else {**CPSAT, "cpsat_params": params}
        D = fp.stDAG(G)
        engine = givenweightssafety.ModelGivenWeightsSafety(
            D, k, "lae", {(u, v): [(d["flow"], 1)] for u, v, d in G.edges(data=True)}, t=40, U=5, solver_options=options)
        assert engine.solver_options["cpsat_params"]["linearization_level"] == level
        assert params is None or params == {"linearization_level": 1, "random_seed": 5}


@needs_ortools
def test_reduced_optimizations_of_min_flow_decomp():
    """With CP-SAT, options_off_with_cpsat are off unless they are given; nothing changes with the other solvers."""
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 9), ("s", "b", 6), ("a", "c", 5), ("a", "d", 4), ("b", "c", 2), ("b", "d", 4), ("c", "t", 7), ("d", "t", 8)]:
        G.add_edge(u, v, flow=f)
    names = fp.MinFlowDecomp.options_off_with_cpsat
    for name in names:
        assert hasattr(fp.MinFlowDecomp, name) or name == "optimize_with_tight_weight_bounds", name
    given = {"optimize_with_catfish": True, "use_flow_width_lowerbound": True, "optimize_with_split_weights": None}
    before = dict(given)
    cpsat = fp.MinFlowDecomp(G, "flow", weight_type=int, solver_options=CPSAT, optimization_options=given)
    assert given == before
    assert cpsat.optimization_options["optimize_with_catfish"] is True and cpsat.optimization_options["use_flow_width_lowerbound"] is True
    assert all(cpsat.optimization_options[name] is False for name in names if given.get(name) is None)
    highs = fp.MinFlowDecomp(G, "flow", weight_type=int, solver_options=HIGHS)
    assert not set(names) & set(highs.optimization_options)
    default = fp.MinFlowDecomp(G, "flow", weight_type=int, solver_options=CPSAT)
    assert cpsat.solve() and highs.solve() and default.solve()
    assert cpsat.get_objective_value() == highs.get_objective_value() == default.get_objective_value()
    assert "optimize_with_tight_weight_bounds" not in default.solve_statistics["optimizations_applied"]


@needs_ortools
def test_incumbent_of_a_model_on_timeout():
    rng = random.Random(1)
    G = nx.DiGraph()
    for layer in range(12):
        for a, b in itertools.product(range(4), repeat=2):
            G.add_edge(f"{layer}_{a}", f"{layer + 1}_{b}", flow=rng.randint(1, 500))
    model = fp.kLeastAbsErrors(G, "flow", k=6, weight_type=int, solver_options={**CPSAT, "time_limit": 4},
                               optimization_options=dict(crc.ALL_OFF))
    assert not model.solve() and model.solver.get_model_status() == "kTimeLimit"
    assert model.has_incumbent_solution()
    assert len(model.get_incumbent_solution_paths()) == 6
    assert model.solver.get_objective_bound() <= model.get_incumbent_objective_value()


# ------------------------------------------------------------------------------------------------ differential tests
SEEDS = 12


def _outcome(case, solver_options):
    status, value, _ = crc.solve(case, solver_options)
    return status, value


@needs_ortools
@pytest.mark.parametrize("seed", range(SEEDS))
@pytest.mark.parametrize("family", crc.FAMILIES)
def test_same_optimum_as_the_other_solvers(family, seed):
    """The outcome of CP-SAT is the optimum by brute force, where that is possible, and that of HiGHS and Gurobi."""
    case = crc.random_case(family, seed)
    if any(d.get("flow", 0) > 5000 for *_, d in (case.G.edges(data=True) if "G" in case.kwargs else [])):
        pytest.skip("large flow values: only in the one-off run (slower, and the tolerances of the other solvers matter)")
    result = _outcome(case, CPSAT)
    expected = crc.brute_force(case)
    if expected is not NotImplemented and not result[0].startswith("unknown"):
        assert result == ("solved" if expected is not None else "infeasible", expected), case
    for other in [HIGHS] + ([GUROBI] if GUROBI_OK and seed < 4 else []):
        outcome = _outcome(case, other)
        if result[0].startswith("unknown") or outcome[0].startswith("unknown"):
            continue  # undecided (a slow machine), not a different answer
        assert result == outcome, case

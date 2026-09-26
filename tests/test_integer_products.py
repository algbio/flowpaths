"""
Tests for SolverWrapper.add_integer_continuous_product_constraint: the binary expansion encodes the integer variable,
so its number of bits depends on the upper bound of the integer variable (integer_ub), and a single binary * continuous
product is used when this bound is at most 1 (e.g. for the edges outside the strongly connected components, in the
models with cycles).
"""

import math
import networkx as nx
import pytest
import flowpaths as fp
from flowpaths.utils import solverwrapper as sw

SOLVERS = ["highs", "gurobi"]


def product_model(solver, integer_ub, integer_value, continuous_value, continuous_ub=10.0):
    """A model with the product of an integer variable (fixed to integer_value) and a continuous variable (fixed to continuous_value)."""
    s = sw.SolverWrapper(external_solver=solver, threads=1)
    x = s.add_variables([0], name_prefix="x", lb=0, ub=integer_ub, var_type="integer")[0]
    w = s.add_variables([0], name_prefix="w", lb=0, ub=continuous_ub, var_type="continuous")[0]
    p = s.add_variables([0], name_prefix="p", lb=0, ub=integer_ub * continuous_ub, var_type="continuous")[0]
    num_columns_before = len(s.get_all_variable_names())
    s.add_integer_continuous_product_constraint(
        integer_var=x, integer_ub=integer_ub, continuous_var=w, product_var=p, lb=0, ub=continuous_ub, name="prod",
    )
    num_added_columns = len(s.get_all_variable_names()) - num_columns_before
    s.add_constraint(x == integer_value, name="fix_x")
    s.add_constraint(w == continuous_value, name="fix_w")
    return s, p, num_added_columns


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("integer_ub", [0, 1, 2, 3, 5, 8, 2.5])
def test_product_values_and_number_of_bits(solver, integer_ub):
    num_bits = 0 if integer_ub <= 1 else math.ceil(math.log2(integer_ub + 1))
    for integer_value in range(math.floor(integer_ub) + 1):
        for continuous_value in [0.0, 3.25, 10.0]:
            s, p, num_added_columns = product_model(solver, integer_ub, integer_value, continuous_value)
            # One binary and one product variable per bit, and none for a binary integer variable
            assert num_added_columns == 2 * num_bits
            for sense in ["minimize", "maximize"]:
                s.set_objective(s.quicksum([p]), sense=sense)
                s.optimize()
                assert s.get_model_status() == "kOptimal"
                assert s.get_values({0: p})[0] == pytest.approx(integer_value * continuous_value, abs=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_integer_ub_larger_than_continuous_ub(solver):
    # The number of bits must not depend on the bound of the continuous variable
    s, p, num_added_columns = product_model(solver, integer_ub=12, integer_value=11, continuous_value=0.5, continuous_ub=1.0)
    assert num_added_columns == 2 * 4
    s.set_objective(s.quicksum([p]), sense="maximize")
    s.optimize()
    assert s.get_values({0: p})[0] == pytest.approx(5.5, abs=1e-6)


def test_no_bits_outside_strongly_connected_components():
    # A DAG given to a model with cycles: every edge can be used at most once, so there are no bit variables.
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=5)
    G.add_edge("a", "b", flow=3)
    G.add_edge("a", "c", flow=2)
    G.add_edge("b", "t", flow=3)
    G.add_edge("c", "t", flow=2)
    for model_type in [fp.kFlowDecompCycles, fp.kLeastAbsErrorsCycles, fp.kMinPathErrorCycles]:
        model = model_type(G, flow_attr="flow", k=2, weight_type=int, solver_options={"threads": 1})
        assert not any(name.startswith("binary_") for name in model.solver.get_all_variable_names())
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS)
def test_min_gen_set_with_multiplicities(solver):
    # {1, 2} sums to 3, and generates 2 = 2, 4 = 2 * 2, 6 = 3 * 2; no single number does
    model = fp.MinGenSet(
        numbers=[2, 4, 6], total=3, weight_type=int, max_multiplicity=6, remove_complement_values=False,
        solver_options={"external_solver": solver, "threads": 1},
    )
    model.solve()
    assert model.is_solved()
    assert sorted(model.get_solution()) == [1, 2]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("factor, expected", [(1.0, 2), (2.0, 1)])
def test_min_path_error_path_length_factors(solver, factor, expected):
    # One path s, a, t, of weight 12 and slack 2 (|10 - 12| <= 2, |14 - 12| <= 2);
    # with factor 2, the slack 1 suffices (|10 - 12| <= 2 * 1)
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=10)
    G.add_edge("a", "t", flow=14)
    model = fp.kMinPathError(
        G, flow_attr="flow", k=1, weight_type=int, path_length_ranges=[[0, 1000]], path_length_factors=[factor],
        solver_options={"external_solver": solver, "threads": 1},
    )
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_objective_value() == expected


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("integer_ub", [1, 3])
def test_product_ub(solver, integer_ub):
    # With product_ub, the product is at most product_ub * integer_var; for a binary integer variable, this replaces
    # the row product <= ub * integer_var (the number of rows does not change)
    rows = {}
    for product_ub in [None, 4.0]:
        s = sw.SolverWrapper(external_solver=solver, threads=1)
        x = s.add_variables([0], name_prefix="x", lb=0, ub=integer_ub, var_type="integer")[0]
        w = s.add_variables([0], name_prefix="w", lb=0, ub=10.0, var_type="continuous")[0]
        p = s.add_variables([0], name_prefix="p", lb=0, ub=integer_ub * 10.0, var_type="continuous")[0]
        s.add_integer_continuous_product_constraint(
            integer_var=x, integer_ub=integer_ub, continuous_var=w, product_var=p, lb=0, ub=10.0, name="prod", product_ub=product_ub,
        )
        if solver == "gurobi":
            s.solver.update()
        rows[product_ub] = s.solver.getNumRow() if solver == "highs" else s.solver.NumConstrs
        s.add_constraint(x == 1, name="fix_x")
        s.set_objective(s.quicksum([p]), sense="maximize")
        s.optimize()
        assert s.get_model_status() == "kOptimal"
        assert s.get_values({0: p})[0] == pytest.approx(10.0 if product_ub is None else 4.0, abs=1e-6)
    assert rows[4.0] == rows[None] + (0 if integer_ub <= 1 else 1)

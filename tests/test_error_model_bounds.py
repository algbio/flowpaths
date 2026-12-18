"""Upper bounds of the weight, slack and error variables of the error models must not exclude optimal solutions:
kMinPathError slacks with path_length_factors below 1 (C4), constraint minimum weights above the flow values (also
without tight weight bounds), given weights larger than the flows, all-ignored graphs. Every expected optimum is
derived by hand."""
import math

import networkx as nx
import pytest

import flowpaths as fp


def gurobi_available() -> bool:
    try:
        import gurobipy
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])


def options(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 10, "tolerance": 1e-6}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("factor", [0.1, 0.5, 1, 2])
@pytest.mark.parametrize("given", [False, True])
def test_mpe_slack_bounds_with_length_factors(solver, factor, given):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    G.add_edge("b", "c", flow=3)
    kwargs = {"solution_weights_superset": [2]} if given else {}
    m = fp.kMinPathError(G, "flow", k=1, weight_type=int,
                         path_length_ranges=[(0, 100)], path_length_factors=[factor],
                         solver_options=options(solver), **kwargs)
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(math.ceil(1 / factor - 1e-9))

@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("tight", [False, True])
def test_mpe_slack_bound_for_large_constraint_minimum(solver, cyclic, tight):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    cls = fp.kMinPathErrorCycles if cyclic else fp.kMinPathError
    kwargs = {"subset_constraints": [[("a", "b")]], "subset_constraints_min_weight": 10} if cyclic else {
        "subpath_constraints": [[("a", "b")]], "subpath_constraints_min_weight": 10}
    m = cls(G, "flow", k=1, weight_type=int, solver_options=options(solver),
            optimization_options={"optimize_with_tight_weight_bounds": tight}, **kwargs)
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(9)

@pytest.mark.parametrize("solver", SOLVERS)
def test_exact_ignored_walk_keeps_large_given_weight_without_tight_bounds(solver):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=0)
    m = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=int, elements_to_ignore=[("a", "b")],
                             optimization_options={"given_weights": [10], "optimize_with_tight_weight_bounds": False},
                             solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_solution()["weights"] == [10]

@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cls", [fp.kFlowDecomp, fp.kFlowDecompCycles, fp.kLeastAbsErrors,
                                  fp.kLeastAbsErrorsCycles, fp.kMinPathError, fp.kMinPathErrorCycles])
def test_all_ignored_edges_allow_positive_constraint_witness(solver, cls):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=0)
    cyclic = cls.__name__.endswith("Cycles")
    constraints = {"subset_constraints": [[("a", "b")]], "subset_constraints_min_weight": 3} if cyclic else {
        "subpath_constraints": [[("a", "b")]], "subpath_constraints_min_weight": 3}
    m = cls(G, "flow", k=1, weight_type=int, elements_to_ignore=[("a", "b")],
            solver_options=options(solver), **constraints)
    assert m.solve() and m.is_valid_solution()
    assert m.get_solution()["weights"][0] >= 3


@pytest.mark.parametrize("solver", SOLVERS)
def test_given_lae_weights_can_overexplain_shared_edge_integer_flows(solver):
    """Given weights 10, 10 on two paths (each must cover one of two disjoint constraints) over flows 1: the shared
    edge v->t explains 20, error 19; the other four edges 9 each. The old error bound k * max(F, given) = 10 < 19
    made the model infeasible."""
    G = nx.DiGraph()
    G.add_edges_from([("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")], flow=1)
    m = fp.kLeastAbsErrors(G, "flow", k=2, weight_type=int, solution_weights_superset=[10, 10],
                           subpath_constraints=[[("s", "a")], [("s", "b")]], solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(4 * 9 + 19)


@pytest.mark.parametrize("factor", [-1, math.inf, math.nan])
def test_mpe_rejects_invalid_length_factors(factor):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    with pytest.raises(ValueError):
        fp.kMinPathError(G, "flow", k=1, weight_type=int, path_length_ranges=[(0, 100)], path_length_factors=[factor])

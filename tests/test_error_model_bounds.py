"""Upper bounds of the weight, slack, error and product variables of the error models must not exclude optimal
solutions: kMinPathError slacks with path_length_factors below 1 (C4), constraint minimum weights above the flow
values (also without tight weight bounds), integer bounds from fractional observations (ceil, not int()), given
weights larger than the flows, all-ignored graphs. Every expected optimum is derived by hand or by enumeration."""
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


solver_options = options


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
@pytest.mark.parametrize("cyclic", [False, True])
def test_least_squares_keeps_large_constraint_minimum(solver, cyclic):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1.5)
    cls = fp.kLeastSquaresCycles if cyclic else fp.kLeastSquares
    constraints = {"subset_constraints": [[("a", "b")]], "subset_constraints_min_weight": 10} if cyclic else {
        "subpath_constraints": [[("a", "b")]], "subpath_constraints_min_weight": 10}
    m = cls(G, "flow", k=1, weight_type=int, solver_options=options(solver), **constraints)
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(8.5**2)

@pytest.mark.parametrize("solver", SOLVERS)
def test_mpe_annotation_with_large_novel_minimum(solver):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    m = fp.kMinPathError(G, "flow", k=1, weight_type=int,
                         annotated_paths=[["a", "b"]], annotated_paths_weights=[10],
                         annotated_paths_cover_constraints=False, subpath_constraints=[[("a", "b")]],
                         subpath_constraints_min_weight=10, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(19)

@pytest.mark.parametrize("solver", SOLVERS)
def test_mpe_decay_with_length_factor(solver):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    G.add_edge("b", "c", flow=3)
    # Gains .01,.1: independent enumeration over integer w gives min s=7.
    expected = min(math.ceil(max(abs(1 - .01*w), abs(3 - .1*w)) / .1 - 1e-9) for w in range(301))
    m = fp.kMinPathError(G, "flow", k=1, weight_type=int, coverage_decay=.1,
                         path_length_ranges=[(0, 100)], path_length_factors=[.1],
                         solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(expected)

@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("tight", [False, True])
def test_fractional_observation_decay_keeps_integer_weight(solver, tight):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=.5)
    m = fp.kMinPathError(G, "flow", k=1, weight_type=int, coverage_decay=.1,
                         optimization_options={"optimize_with_tight_weight_bounds": tight},
                         solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(0, abs=2e-6)
    assert m.get_solution()["weights"] == [5]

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
                                  fp.kLeastAbsErrorsCycles, fp.kMinPathError, fp.kMinPathErrorCycles,
                                  fp.kLeastSquares, fp.kLeastSquaresCycles])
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
@pytest.mark.parametrize("cyclic", [False, True])
def test_float_least_squares_default_constraint_minimum(solver, cyclic):
    # The unique path of weight 2 fits both observations exactly; nonnegative
    # squared loss proves optimality without consulting another formulation.
    # Leave the constraint minimum at its public default, which previously
    # raised NameError during the default float-weight constructor.
    graph = nx.DiGraph()
    graph.add_edge('s', 'v', flow=2)
    graph.add_edge('v', 't', flow=2)
    model_type = fp.kLeastSquaresCycles if cyclic else fp.kLeastSquares
    constraints = {'subset_constraints' if cyclic else 'subpath_constraints':
                   [[('s', 'v'), ('v', 't')]]}
    model = model_type(graph, 'flow', k=1, **constraints,
        solver_options=solver_options(solver))
    assert model.solve() and model.is_valid_solution()
    solution = model.get_solution()
    assert model.get_objective_value() == pytest.approx(0, abs=1e-6)
    assert solution['walks' if cyclic else 'paths'] == [['s', 'v', 't']]
    # Replay the squared loss directly. An objective tolerance of epsilon only
    # bounds the weight error by sqrt(epsilon / 2), not by epsilon itself.
    assert len(solution['weights']) == 1
    assert 2 * (solution['weights'][0] - 2) ** 2 <= 1e-6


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


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cls", [fp.kLeastSquares, fp.kLeastSquaresCycles])
def test_integer_weight_bounds_round_fractional_flows_up(solver, cls):
    """Integer weights, one edge of flow 1.75, k = 1: the optimal weight is 2 (squared error .0625; weight 1 gives
    .5625). The old cyclic bound k * int(1.75) = 1 excluded it."""
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1.75)
    m = cls(G, "flow", k=1, weight_type=int, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_solution()["weights"] == [2]
    assert m.get_objective_value() == pytest.approx(.0625, abs=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_least_squares_cycles_default_domain_product_cap(solver):
    """Default options (no explicit domain), noisy flows: two cycles a,h,b,a and a,h,c,a share a->h (observed 5,
    all other edges 5). One walk traversing both cycles with weight 4 explains 8 on a->h: 6 * 1 + 3^2 = 15, the
    unique integer optimum. The old product cap k * F = 5 forbade explaining more than 5 on a->h (c531347: 50-55)."""
    G = nx.DiGraph()
    for u, v in [("s", "a"), ("a", "h"), ("h", "b"), ("b", "a"), ("h", "c"), ("c", "a"), ("a", "t")]:
        G.add_edge(u, v, flow=5)
    m = fp.kLeastSquaresCycles(G, "flow", k=1, weight_type=int, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(15)
    assert m.get_solution()["weights"] == [4]

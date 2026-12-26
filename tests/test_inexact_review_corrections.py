"""
Regression cases for kInexactFlowDecomp and MinInexactFlowDecomp, after the review of the shortcut fixes of the exact
models (the corrections of the inexact models that are analogous to those fixes).
"""
import networkx as nx
import pytest

import flowpaths as fp

INF = float("inf")


def _gurobi_available():
    try:
        import gurobipy  # noqa: F401
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


HIGHS = {"external_solver": "highs", "threads": 1, "tolerance": 1e-6, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "tolerance": 1e-6, "time_limit": 60}
SOLVERS = [HIGHS] + ([GUROBI] if _gurobi_available() else [])
SOLVER_IDS = ["highs", "gurobi"][:len(SOLVERS)]
NO_HEURISTICS = {"optimize_with_greedy": False, "optimize_with_catfish": False}


def graph(*edges):
    g = nx.DiGraph()
    for u, v, lb, ub in edges:
        g.add_edge(u, v, lb=lb, ub=ub)
    return g


# ---------------------------------------------------------------------------------------------- integer intervals
@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("options", [{}, NO_HEURISTICS], ids=["default", "no_heuristics"])
@pytest.mark.parametrize("lb,ub,weight", [
    (600_000_000.6, INF, 600_000_001),
    (1_000_000_001, 1_000_000_001, 1_000_000_001),
    (2_000_000_000, 2_000_000_000.9, 2_000_000_000),
    (3_000_000_000.5, 3_000_000_002, 3_000_000_001),
])
def test_integer_weights_round_the_interval_exactly(solver, options, lb, ub, weight):
    # With integer weights, [lb, ub] is [ceil(lb), floor(ub)]; a relative rounding margin of 1e-9 moved large interval
    # ends by one unit (600000000.6 became 600000000, and every integer lower bound above 1e9 lost one unit).
    g = graph(("s", "t", lb, ub))
    for model in (fp.MinInexactFlowDecomp(g, "lb", "ub", weight_type=int, optimization_options=options, solver_options=solver),
                  fp.kInexactFlowDecomp(g, "lb", "ub", weight_type=int, k=1, optimization_options=options, solver_options=solver)):
        assert model.solve()
        assert model.get_solution()["weights"] == [weight]
        assert model.is_valid_solution(tolerance=1e-9)


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("options", [{}, NO_HEURISTICS], ids=["default", "no_heuristics"])
@pytest.mark.parametrize("lb,ub,weight", [
    (7.000000000000001, 7.000000000000001, 7),            # one ulp above 7 (ceil would give 8 > floor = 7)
    (6.999999999999999, 6.999999999999999, 7),            # one ulp below 7
    ((0.1 + 0.2) * 10, (0.1 + 0.2) * 10, 3),              # 3.0000000000000004
    (1_000_000_000 + 1e-7, 1_000_000_000 + 1e-7, 1_000_000_000),
])
def test_integer_weights_ignore_float_noise_at_interval_ends(solver, options, lb, ub, weight):
    # Float noise of a few ulps at an interval end is not a fractional bound: 7.000000000000001 is 7, not 8.
    g = graph(("s", "t", lb, ub))
    model = fp.kInexactFlowDecomp(g, "lb", "ub", weight_type=int, k=1, optimization_options=options, solver_options=solver)
    assert model.solve()
    assert model.get_solution()["weights"] == [weight]


def test_integer_rounding_allowance_is_a_few_ulps():
    from flowpaths.utils import inexactflow as ifl
    assert ifl._integer_interval(7.000000000000001, 6.999999999999999) == (7, 7)
    assert ifl._integer_interval(1e-17, 2.9999999999999996) == (0, 3)
    # fractional parts that are not float noise are rounded as usual
    assert ifl._integer_interval(7.0000001, 7.9999999) == (8, 7)
    assert ifl._integer_interval(600_000_000.6, 1_000_000_000.000001) == (600_000_001, 1_000_000_000)
    # at 1e9 the allowance is far below one unit
    assert ifl._integer_interval(1_000_000_000 + 1e-5, 2_000_000_000 - 1e-5) == (1_000_000_001, 1_999_999_999)
    # beyond 2**53 every float is an integer
    assert ifl._integer_interval(2.0 ** 60, 2.0 ** 61) == (2 ** 60, 2 ** 61)


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("lb,ub", [(10_000_000.005, 10_000_000.5), (1_000_000_000.25, 1_000_000_000.75)])
def test_integer_weights_interval_without_integer(solver, lb, ub):
    g = graph(("s", "a", lb, ub), ("a", "t", 0, INF))
    model = fp.kInexactFlowDecomp(g, "lb", "ub", weight_type=int, k=1, solver_options=solver)
    assert not model.solve()
    assert model.get_model_status() == "kInfeasible"
    assert not fp.MinInexactFlowDecomp(g, "lb", "ub", weight_type=int, solver_options=solver).solve()
    # with float weights the interval is not empty
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", weight_type=float, solver_options=solver)
    assert model.solve()
    assert lb <= model.get_solution()["weights"][0] <= ub


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
def test_integer_weights_large_tightened_intervals(solver):
    # Interval tightening on integer intervals above 1e9 is exact too: the conservation at a implies f(a, t) = 1
    g = graph(("s", "a", 1_000_000_001, 1_000_000_001), ("a", "b", 1_000_000_000, 1_000_000_000), ("b", "t", 0, INF),
              ("a", "t", 0, 5))
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", solver_options=solver)
    assert model.solve()
    assert sorted(model.get_solution()["weights"]) == [1, 1_000_000_000]
    assert model.is_valid_solution(tolerance=1e-9)


# ------------------------------------------------------------------------------- heuristic decompositions as answers
def _residual_graph(unit):
    # The minimum-value flow (and the minimum-total one) is unique: f(a, b) = unit. The greedy decomposition takes
    # s-a-t and s2-b-t with weight B, which leaves `unit` on (s, a), (a, b), (b, t); a relative margin of 1e-9 dropped
    # it (it is at most 1e-9 * B), and the validity check accepted the decomposition, `unit` below two lower bounds.
    B = 1_000_000_000
    return graph(("s", "a", B + unit, B + unit), ("a", "t", B, B + unit), ("a", "b", 0, unit),
                 ("s2", "b", B, B + unit), ("b", "t", B + unit, B + unit))


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("weight_type,unit", [(int, 1), (float, 0.25), (float, 1.0)])
def test_heuristic_decomposition_explains_the_intervals_exactly(solver, weight_type, unit):
    g = _residual_graph(unit)
    tolerance = 1e-9 if weight_type == int else 1e-3
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", weight_type=weight_type, solver_options=solver)
    assert model.solve()
    assert model.is_valid_solution(tolerance=tolerance)
    assert model.get_objective_value() == 2
    for k in (2, 3):
        model = fp.kInexactFlowDecomp(g, "lb", "ub", k=k, weight_type=weight_type, solver_options=solver)
        assert model.solve()
        assert model.is_valid_solution(tolerance=tolerance)


def test_greedy_decomposition_is_exact():
    from flowpaths.utils import inexactflow

    g = _residual_graph(1)
    instance = inexactflow.prepare_instance(g, "lb", "ub", [], int, [], {}, {})
    assert instance.decompositions
    for _, paths, weights in instance.decompositions:
        assert inexactflow.is_valid_decomposition(instance, paths, weights)
        assert sorted(weights) == [1, 1_000_000_000, 1_000_000_000]
    # one unit below a lower bound of 1e9 is not a solution
    assert not inexactflow.is_valid_decomposition(instance, [["s", "a", "t"], ["s2", "b", "t"]],
                                                  [1_000_000_000, 1_000_000_000])


# -------------------------------------------------------------------------------------- inexact flow-safe paths
# A path of the decomposition (0, 1, ..., 5) with side edges leaving its internal nodes (ub only)
_CRASH = [("0", "1", 3.3), ("1", "2", 0.2), ("2", "3", 1.1), ("3", "4", 0.2), ("4", "5", 2.2)], \
    [("1", "x1", 0.1), ("2", "x2", 2.2), ("2", "y2", 2.2)]
_NOISE = [("0", "1", 3.3), ("1", "2", 0.4), ("2", "3", 0.3), ("3", "4", 2.2), ("4", "5", 3.3)], \
    [("1", "x1", 0.3), ("2", "x2", 0.4), ("2", "y2", 0.4), ("2", "z2", 0.7), ("3", "x3", 0.5), ("3", "y3", 0.7),
     ("4", "x4", 0.3)]


def _side_graph(case):
    path_edges, side_edges = case
    g = nx.DiGraph()
    for u, v, lb in path_edges:
        g.add_edge(u, v, lb=lb, ub=10.0)
    for u, v, ub in side_edges:
        g.add_edge(u, v, lb=0.0, ub=ub)
    return g


def _exact_excess(g, nodes):
    from fractions import Fraction

    excess = Fraction(g.edges[nodes[0], nodes[1]]["lb"])
    for i in range(1, len(nodes) - 1):
        excess -= sum(Fraction(g.edges[e]["ub"]) for e in g.out_edges(nodes[i]) if e[1] != nodes[i + 1])
    return excess


@pytest.mark.parametrize("case", [_CRASH, _NOISE], ids=["crash", "noise"])
def test_inexact_safe_paths_with_float_bounds(case):
    # The sliding excess was a float sum: it asserted an exact zero after removing the window (AssertionError on 545
    # of 20000 random paths with one-decimal bounds), and the rounding made windows of excess <= 0 look safe (4 of
    # 20000; here 3.3 - 0.3 - 1.5 - 1.2 - 0.3).
    from flowpaths.utils import safetyflowdecomp as sfd

    g = _side_graph(case)
    path = [str(i) for i in range(6)]
    safe = sfd.compute_inexact_flow_decomp_safe_paths(g, "lb", "ub", [path])
    assert safe
    for safe_path in safe:
        nodes = [safe_path[0][0]] + [v for _, v in safe_path]
        assert _exact_excess(g, nodes) > 0


# (a random instance with two-decimal bounds; preparing it raised the AssertionError)
_FRACTIONAL = [("0", "1", 19.47, INF), ("0", "4", 20.24, 30.36), ("1", "2", 4.08, 6.12), ("1", "4", 14.37, 14.37),
               ("2", "3", 0.0, 0.0), ("2", "4", 4.59, 5.61), ("3", "4", 0.0, INF), ("3", "5", 0.0, 0.0),
               ("3", "6", 0.0, 0.0), ("4", "5", 30.4, INF), ("4", "6", 12.93, INF), ("5", "6", 30.4, 30.4)]


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
def test_float_weights_with_fractional_bounds(solver):
    g = graph(*_FRACTIONAL)
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", weight_type=float, solver_options=solver)
    assert model.solve()
    assert model.is_valid_solution()
    reference = fp.MinInexactFlowDecomp(g, "lb", "ub", weight_type=float, solver_options=solver,
                                        optimization_options={"optimize_with_flow_safe_paths": False})
    assert reference.solve()
    assert model.get_objective_value() == reference.get_objective_value()


# ------------------------------------------------------------------------------------------- zero-weight witnesses
_WITNESS_CASES = {
    # (edges, constraints, minimum number of paths, sorted weights)
    "zero_edge": ([("s", "a", 0, 0), ("a", "t", 0, 5), ("s", "t", 0, 3)], [[("s", "a")]], 1, [0]),
    "all_lb_zero": ([("s", "a", 0, 4), ("a", "t", 0, 5), ("s", "b", 0, 3), ("b", "t", 0, 3)], [[("s", "a")]], 1, [0]),
    "exact_flow": ([("s", "a", 0, 0), ("a", "t", 0, 0), ("s", "t", 2, 2)], [[("s", "a")]], 2, [0, 2]),
    "two_components": ([("s", "t", 2, 3), ("s2", "a", 0, 0), ("a", "t2", 0, 4)], [[("s2", "a")]], 2, [0, 2]),
}


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("options", [{}, NO_HEURISTICS, {"optimize_with_exact_flow_delegation": False,
                                                          "optimize_with_component_split": False}],
                         ids=["default", "no_heuristics", "no_delegation_no_split"])
@pytest.mark.parametrize("case", list(_WITNESS_CASES), ids=list(_WITNESS_CASES))
def test_zero_weight_witness_of_a_zero_minimum_weight_constraint(solver, options, case):
    # With subpath_constraints_min_weight=0 a path of weight 0 can be the only witness of a constraint; it was removed
    # with the other paths of weight 0, and the answer did not cover the constraint (as 0538fff for MinFlowDecomp)
    edges, constraints, k, weights = _WITNESS_CASES[case]
    g = graph(*edges)
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", subpath_constraints=constraints, subpath_constraints_min_weight=0,
                                    optimization_options=options, solver_options=solver)
    assert model.solve()
    assert model.get_objective_value() == k
    assert sorted(model.get_solution()["weights"]) == weights
    assert model.is_valid_solution()
    # with the default minimum weight the witness has a positive weight
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", subpath_constraints=constraints, optimization_options=options,
                                    solver_options=solver)
    if model.solve():
        assert all(w > 0 for w in model.get_solution()["weights"])
        assert model.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("options", [{}, NO_HEURISTICS, {"optimize_with_exact_flow_delegation": False,
                                                          "optimize_with_component_split": False}],
                         ids=["default", "no_heuristics", "no_delegation_no_split"])
@pytest.mark.parametrize("case", list(_WITNESS_CASES), ids=list(_WITNESS_CASES))
def test_k_model_keeps_zero_weight_witnesses_when_removing_empty_paths(solver, options, case):
    # get_solution(remove_empty_paths=True) removed every path of weight 0, also the only witness of a constraint
    edges, constraints, k, weights = _WITNESS_CASES[case]
    g = graph(*edges)
    model = fp.kInexactFlowDecomp(g, "lb", "ub", k=k + 1, subpath_constraints=constraints,
                                  subpath_constraints_min_weight=0, optimization_options=options,
                                  solver_options=solver)
    assert model.solve()
    full = model.get_solution()
    reduced = model.get_solution(remove_empty_paths=True)
    assert len(reduced["paths"]) == len(reduced["weights"]) <= len(full["paths"])
    # every constraint is still covered by a path of the reduced solution
    for constraint in constraints:
        assert any(all(any(p[j] == u and p[j + 1] == v for j in range(len(p) - 1)) for u, v in constraint)
                   for p in reduced["paths"])
    # the positive weights are all kept, and at most one zero-weight path per constraint
    assert sorted(w for w in reduced["weights"] if w > 0) == sorted(w for w in full["weights"] if w > 0)
    assert sum(1 for w in reduced["weights"] if w == 0) <= len(constraints)
    # with the default minimum weight nothing of weight 0 is kept
    model = fp.kInexactFlowDecomp(g, "lb", "ub", k=k + 1, subpath_constraints=constraints,
                                  optimization_options=options, solver_options=solver)
    if model.solve():
        assert all(w > 0 for w in model.get_solution(remove_empty_paths=True)["weights"])


# ----------------------------------------------------------------------------------------- raw solver status
@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("case", ["greedy", "all_lower_bounds_zero", "delegation", "milp", "infeasible"])
def test_raw_status_without_a_solver(solver, case):
    # As the CertifiedSolver of the exact models (b7e1210): the answers found without a solver report the native
    # optimal (2) and infeasible (3) codes of Gurobi with raw=True, like the answers of the solver
    edges = {"greedy": [("s", "t", 2, 3)], "all_lower_bounds_zero": [("s", "t", 0, 3)],
             "delegation": [("s", "t", 2, 2)], "milp": [("s", "t", 2, 3)], "infeasible": [("s", "a", 2, 3), ("a", "t", 4, 5)]}
    options = NO_HEURISTICS if case == "milp" else {}
    model = fp.kInexactFlowDecomp(graph(*edges[case]), "lb", "ub", k=1, optimization_options=options,
                                  solver_options=solver)
    solved = model.solve()
    assert solved == (case != "infeasible")
    status = "kOptimal" if solved else "kInfeasible"
    assert model.get_model_status() == status
    gurobi = solver["external_solver"] == "gurobi"
    assert model.get_model_status(raw=True) == ((2 if solved else 3) if gurobi else status)


# ------------------------------------------------------------------------------------------------------ deadlines
def _lp_timeout(monkeypatch):
    # Every SolverWrapper reports a time limit; the time limits given to them are recorded
    from flowpaths.utils import solverwrapper as sw

    limits = []
    init = sw.SolverWrapper.__init__

    def recording_init(self, **kwargs):
        limits.append(kwargs.get("time_limit"))
        init(self, **kwargs)

    monkeypatch.setattr(sw.SolverWrapper, "__init__", recording_init)
    monkeypatch.setattr(sw.SolverWrapper, "get_model_status", lambda self, raw=False: 9 if raw else "kTimeLimit")
    return limits


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
def test_interval_flow_lp_time_limit(solver, monkeypatch):
    # With fractional bounds and float weights the feasibility of the intervals is an LP. It ran with a fixed time
    # limit of 10 s whatever the time limit of the model, and a timeout was reported as infeasible intervals
    # (solve() False, status kInfeasible), a certificate without a proof (as 8a3c7e1 and dee6fd2 for the deadlines).
    g = graph(("s", "a", 1.5, 2.5), ("a", "t", 0.5, 3.25), ("s", "t", 0.25, 1.0))
    limits = _lp_timeout(monkeypatch)
    options = {**solver, "time_limit": 0.5}
    model = fp.kInexactFlowDecomp(g, "lb", "ub", k=2, weight_type=float, solver_options=options)
    assert limits and all(limit is not None and limit <= 0.5 for limit in limits)
    assert not model.solve()
    assert model.get_model_status() == "kTimeLimit"
    assert model.solve_statistics["solve_status"] == "time_limit"
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", weight_type=float, solver_options=options)
    assert not model.solve()
    assert model.solve_statistics["solve_status"] == "time_limit"
    assert all(limit <= 0.5 for limit in limits)


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
def test_interval_flow_lp_within_the_time_limit(solver):
    g = graph(("s", "a", 1.5, 2.5), ("a", "t", 0.5, 3.25), ("s", "t", 0.25, 1.0))
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", weight_type=float, solver_options={**solver, "time_limit": 5})
    assert model.solve()
    assert model.is_valid_solution()
    assert model.get_objective_value() == 2


# --------------------------------------------------------------------------------------- the search limit (b7a08e1)
@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
def test_search_reaches_more_paths_than_edges(solver):
    # The search stops at |E| + |R| paths (one witness per subpath constraint more than the paths of a flow
    # decomposition), as MinFlowDecomp since b7a08e1: here every one of the 2^5 = 32 source-to-sink paths of 5
    # diamonds in series (20 edges) is a constraint, so the minimum is 32 > |E|.
    import itertools

    g = nx.DiGraph()
    for i in range(5):
        for side in ("a", "b"):
            g.add_edge(f"v{i}", f"{side}{i}", lb=0, ub=INF)
            g.add_edge(f"{side}{i}", f"v{i + 1}", lb=0, ub=INF)
    constraints = []
    for sides in itertools.product("ab", repeat=5):
        path = ["v0"]
        for i, side in enumerate(sides):
            path += [f"{side}{i}", f"v{i + 1}"]
        constraints.append(list(zip(path[:-1], path[1:])))
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", subpath_constraints=constraints, solver_options=solver)
    assert model.solve()
    assert model.get_objective_value() == 32
    assert model.is_valid_solution()


# ------------------------------------------------------------------------------- exact flows of float intervals
# (random instances with two-decimal bounds; the interval tightening makes every interval a single value)
_TIGHTENED_TO_EXACT = [
    [("0", "1", 16.18, 24.27), ("0", "3", 15.9, 15.9), ("0", "5", 16.97, 16.97), ("0", "6", 0.0, 0.0),
     ("1", "2", 0.0, 0.0), ("1", "3", 0.0, 0.0), ("1", "4", 0.0, 0.0), ("1", "5", 20.23, 20.23), ("2", "3", 0.0, 0.0),
     ("2", "5", 0.0, INF), ("3", "4", 12.72, 19.08), ("4", "5", 12.72, 19.08), ("4", "6", 0.0, 0.0),
     ("5", "6", 53.1, 53.1)],
    [("0", "1", 27.9, 34.1), ("0", "2", 11.9, 11.9), ("0", "3", 0.0, 0.0), ("1", "2", 19.3, INF), ("1", "5", 11.7, 11.7),
     ("2", "3", 28.08, 34.32), ("2", "4", 0.0, 0.0), ("2", "5", 0.0, 0.0), ("3", "4", 24.96, 37.44),
     ("4", "5", 31.2, 31.2)],
]


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("case", [0, 1])
def test_exact_flow_delegation_of_tightened_float_intervals(solver, case):
    # The tightened single values are float differences, which need not be conserved exactly, and MinFlowDecomp /
    # kFlowDecomp reject a flow that is not conserved (ValueError). Such an instance is not delegated.
    g = graph(*_TIGHTENED_TO_EXACT[case])
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", weight_type=float, solver_options=solver)
    assert model.solve()
    assert model.is_valid_solution()
    reference = fp.MinInexactFlowDecomp(g, "lb", "ub", weight_type=float, solver_options=solver,
                                        optimization_options={"optimize_with_exact_flow_delegation": False})
    assert reference.solve()
    assert model.get_objective_value() == reference.get_objective_value()
    model = fp.kInexactFlowDecomp(g, "lb", "ub", k=reference.get_objective_value(), weight_type=float,
                                  optimization_options=NO_HEURISTICS, solver_options=solver)
    assert model.solve()
    assert model.is_valid_solution()


# ------------------------------------------------------------------------------- tightening of float intervals
# (a random instance with two-decimal bounds; minimum 3 paths, e.g. 15.99 on 0-1-2-3-6, 12.78 on 0-1-5-6, 33.17 on
# 0-5-6). The tightening of (0, 1) to 12.78 + 15.99 rounded the float sum upwards, and with the exact excess of the
# safe paths, 28.77 - 12.78 - 15.99 > 0 made 0-1-2-3-5-6 safe, which excludes every 3-path solution.
_ROUNDED_TIGHTENING = [
    ("0", "1", 25.89, 31.65), ("0", "2", 0.0, 0.0), ("0", "3", 0.0, 0.0), ("0", "5", 29.85, 36.49),
    ("1", "2", 15.99, 15.99), ("1", "4", 0.0, 0.0), ("1", "5", 12.78, 12.78), ("2", "3", 14.39, 17.59),
    ("2", "4", 0.0, 0.0), ("2", "5", 0.0, 0.0), ("2", "6", 0.0, 0.0), ("3", "4", 0.0, 0.0), ("3", "5", 0.0, INF),
    ("3", "6", 12.79, 19.19), ("4", "5", 0.0, 0.0), ("4", "6", 0.0, 0.0), ("5", "6", 45.95, 45.95)]


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
@pytest.mark.parametrize("options", [{}, NO_HEURISTICS], ids=["default", "no_heuristics"])
def test_float_tightening_contains_the_exact_interval(solver, options):
    from fractions import Fraction
    from flowpaths.utils import inexactflow

    g = graph(*_ROUNDED_TIGHTENING)
    model = fp.MinInexactFlowDecomp(g, "lb", "ub", weight_type=float, optimization_options=options,
                                    solver_options=solver)
    assert model.solve()
    assert model.get_objective_value() == 3
    assert model.is_valid_solution()
    # the tightened interval of (0, 1) contains the exact value 12.78 + 15.99 of the input floats
    instance = inexactflow.prepare_instance(g, "lb", "ub", [], float, [], {}, {})
    data = instance.G_work.edges["0", "1"]
    assert Fraction(data[inexactflow.LB_ATTR]) <= Fraction(12.78) + Fraction(15.99) <= Fraction(data[inexactflow.UB_ATTR])

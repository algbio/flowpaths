"""Tests for the k-Least Squares models (kLeastSquares, kLeastSquaresCycles) and the related SolverWrapper extensions.

- HiGHS tests solve the piecewise-linear (PWL) outer approximation.
- Gurobi tests solve the exact MIQP; they are skipped if gurobipy or a Gurobi license is not available.
- On tiny graphs, the optima are cross-checked against brute force (enumerating paths and integer weights,
  or solving a non-negative least squares problem for every choice of paths, for float weights).
"""
import itertools
import math
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

import flowpaths as fp
from flowpaths.utils import leastsquares as lsutils
from flowpaths.utils import solverwrapper as sw

# We do not set "threads" for HiGHS: HiGHS refuses to solve (status kNotset) with a thread count different from the one
# its global scheduler was first initialized with in the same process, and the other tests use the default.
HIGHS = {"external_solver": "highs"}
GUROBI = {"external_solver": "gurobi", "threads": 1}
NO_SYMMETRY_BREAKING = {"optimize_with_symmetry_breaking_lexicographic_paths": False}
TOL = 1e-6


@pytest.fixture(scope="module")
def gurobi():
    """Skip the test if gurobipy is not installed or no Gurobi license is available."""
    gp = pytest.importorskip("gurobipy")
    try:
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        model = gp.Model(env=env)
        x = model.addVar(lb=0, ub=10, vtype=gp.GRB.INTEGER)
        model.setObjective((x - 2.5) * (x - 2.5))
        model.optimize()
        model.dispose()
        env.dispose()
    except gp.GurobiError as e:
        pytest.skip(f"Gurobi license not available: {e}")
    return gp


# --------------------------------------------------------------------------------------
# Tiny graphs and brute force
# --------------------------------------------------------------------------------------

def tiny_dag():
    # 6 source-to-sink paths, flows do not satisfy flow conservation
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=6)
    G.add_edge("s", "b", flow=4)
    G.add_edge("a", "b", flow=2)
    G.add_edge("a", "c", flow=3)
    G.add_edge("b", "c", flow=5)
    G.add_edge("b", "d", flow=2)
    G.add_edge("c", "t", flow=7)
    G.add_edge("d", "t", flow=3)
    G.add_edge("a", "d", flow=1)
    return G


def tiny_dag_two_sources():
    # Two sources (s1, s2) and two sinks (t1, t2)
    G = nx.DiGraph()
    G.add_edge("s1", "a", flow=5)
    G.add_edge("s2", "a", flow=2)
    G.add_edge("a", "b", flow=6)
    G.add_edge("b", "t1", flow=4)
    G.add_edge("b", "t2", flow=3)
    G.add_edge("s2", "b", flow=1)
    return G


def tiny_node_weighted_dag():
    G = nx.DiGraph()
    for node, flow in {"s": 7, "a": 4, "b": 5, "c": 6, "t": 8}.items():
        G.add_node(node, flow=flow)
    G.add_edges_from([("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("a", "t"), ("c", "t")])
    return G


def tiny_cyclic_graph():
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=5)
    G.add_edge("a", "b", flow=9)
    G.add_edge("b", "a", flow=4)
    G.add_edge("b", "t", flow=5)
    G.add_edge("s", "c", flow=3)
    G.add_edge("c", "t", flow=2)
    return G


def st_paths(G, additional_starts=(), additional_ends=(), additional_edges=()):
    """All source-to-sink paths (as tuples of nodes) of G plus additional_edges, starting/ending also in additional starts/ends."""
    H = nx.DiGraph(G)
    H.add_edges_from(additional_edges)
    st = fp.stDAG(H, additional_starts=list(additional_starts), additional_ends=list(additional_ends))
    return [tuple(p[1:-1]) for p in nx.all_simple_paths(st, st.source, st.sink)]


def path_edges(path):
    return list(zip(path[:-1], path[1:]))


def brute_force_int(paths, k, flows, elements_of_path, max_weight, scaling=None, penalty=None, feasible=None):
    """
    Minimum of sum_e c_e (f_e - phi_e)^2 + penalty(paths) over all multisets of k paths and all integer weights in [0, max_weight].
    `flows` maps every element (edge or node) with a term in the objective to its flow value.
    """
    scaling = scaling or {}
    elements = list(flows)
    best = math.inf
    incidence = [set(elements_of_path(p)) for p in paths]
    for combo in itertools.combinations_with_replacement(range(len(paths)), k):
        if feasible is not None and not feasible([paths[i] for i in combo]):
            continue
        extra = penalty([paths[i] for i in combo]) if penalty else 0
        for weights in itertools.product(range(max_weight + 1), repeat=k):
            obj = extra
            for e in elements:
                phi = sum(w for i, w in zip(combo, weights) if e in incidence[i])
                obj += scaling.get(e, 1) * (flows[e] - phi) ** 2
                if obj >= best:
                    break
            best = min(best, obj)
    return best


def nnls_objective(A, f, c):
    """Exact min_{w >= 0} sum_e c_e (f_e - (A w)_e)^2, by enumerating the supports of w (small number of columns)."""
    sqrt_c = np.sqrt(c)
    best = float(np.sum(c * f ** 2))  # w = 0
    ncols = A.shape[1]
    for size in range(1, ncols + 1):
        for support in itertools.combinations(range(ncols), size):
            As = A[:, support] * sqrt_c[:, None]
            w, *_ = np.linalg.lstsq(As, f * sqrt_c, rcond=None)
            if np.all(w >= -1e-9):
                w = np.maximum(w, 0)
                best = min(best, float(np.sum(c * (f - A[:, support] @ w) ** 2)))
    return best


def brute_force_float(paths, k, flows, elements_of_path, scaling=None):
    scaling = scaling or {}
    elements = list(flows)
    f = np.array([flows[e] for e in elements], dtype=float)
    c = np.array([scaling.get(e, 1) for e in elements], dtype=float)
    best = math.inf
    for combo in itertools.combinations_with_replacement(range(len(paths)), k):
        A = np.array([[1.0 if e in set(elements_of_path(paths[i])) else 0.0 for i in combo] for e in elements])
        best = min(best, nnls_objective(A, f, c))
    return best


def edge_flows(G, ignore=()):
    return {(u, v): d["flow"] for u, v, d in G.edges(data=True) if (u, v) not in set(ignore)}


def assert_valid_and_consistent(model, approximate):
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.solve_statistics["approximate"] is approximate
    true_obj = model.get_objective_value()
    assert abs(model.solve_statistics["true_objective_value"] - true_obj) <= TOL * max(1, true_obj)
    if approximate:
        # The piecewise-linear objective under-estimates the true objective of the same solution
        assert model.solve_statistics["pwl_objective_value"] <= true_obj + TOL * max(1, true_obj)
        assert 0 <= model.solve_statistics["pwl_relative_gap"] <= 1
    return true_obj


# --------------------------------------------------------------------------------------
# SolverWrapper extensions
# --------------------------------------------------------------------------------------

def test_solverwrapper_quadratic_objective_gurobi(gurobi):
    solver = sw.SolverWrapper(**GUROBI)
    assert solver.supports_quadratic_objective()
    x = solver.add_variables([0], name_prefix="x", lb=0, ub=10, var_type="integer")
    solver.set_objective((x[0] - 2.5) * (x[0] - 2.5), sense="minimize")
    assert solver.objective_is_quadratic
    solver.optimize()
    assert solver.get_model_status() == "kOptimal"
    assert abs(solver.get_objective_value() - 0.25) < TOL
    assert round(solver.get_values(x)[0]) in (2, 3)
    # Setting a linear objective again resets the flag
    solver.set_objective(solver.quicksum([x[0]]), sense="minimize")
    assert not solver.objective_is_quadratic


def test_solverwrapper_quadratic_objective_rejected_by_highs():
    class QuadExpr:  # stands for gurobipy.QuadExpr, without requiring gurobipy
        pass

    solver = sw.SolverWrapper(**HIGHS)
    assert not solver.supports_quadratic_objective()
    assert sw.SolverWrapper.is_quadratic_expression(QuadExpr())
    solver.add_variables([0], name_prefix="x", lb=0, ub=10, var_type="integer")
    with pytest.raises(ValueError, match="cannot solve mixed-integer quadratic programs"):
        solver.set_objective(QuadExpr(), sense="minimize")


@pytest.mark.parametrize("x_value, expected", [(3.0, 9.0), (-2.0, 4.0), (0.0, 0.0), (2.0, 3.0), (1.0, 0.0), (5.0, 21.0)])
def test_solverwrapper_square_outer_approximation(x_value, expected):
    # Tangents of x^2 at 0, 3, -2 (and 3 again, removed as duplicate):
    # t >= 0, t >= 6x - 9, t >= -4x - 4
    solver = sw.SolverWrapper(**HIGHS)
    x = solver.add_variables([0], name_prefix="x", lb=x_value, ub=x_value, var_type="continuous")
    t = solver.add_variables([0], name_prefix="t", lb=0, ub=1e6, var_type="continuous")
    num = solver.add_square_outer_approximation_constraints(x[0], t[0], [0, 3, -2, 3], name_prefix="sq")
    assert num == 3
    solver.set_objective(solver.quicksum([t[0]]), sense="minimize")
    solver.optimize()
    t_value = solver.get_values(t)[0]
    assert abs(t_value - expected) < 1e-6
    assert t_value <= x_value ** 2 + 1e-9  # outer approximation: under-estimates the square


# --------------------------------------------------------------------------------------
# Breakpoints and option validation
# --------------------------------------------------------------------------------------

def test_residual_breakpoints_geometric():
    # flow 10, 2 paths of weight <= 10: residual in [-10, 10]
    bps = lsutils.residual_breakpoints(flow=10, lo=-10, hi=10, spec=None, min_step=1, integer_lattice=True)
    assert bps == [-10, -8, -4, -2, -1, 0, 1, 2, 4, 8, 10]
    # ratio 1.5, float weights (no lattice)
    bps = lsutils.residual_breakpoints(flow=10, lo=-5, hi=10, spec=1.5, min_step=1, integer_lattice=False)
    assert bps[0] == -5 and bps[-1] == 10 and 0 in bps and 1 in bps and 1.5 in bps and -2.25 in bps
    assert all(-5 <= a <= 10 for a in bps)
    # integer weights and a non-integer flow: breakpoints are snapped to the reachable residuals 2.5 - j
    bps = lsutils.residual_breakpoints(flow=2.5, lo=-7.5, hi=2.5, spec=None, min_step=1, integer_lattice=True)
    assert all(float(2.5 - a).is_integer() for a in bps)
    assert 2.5 in bps and -7.5 in bps and 0.5 in bps and -0.5 in bps


def test_residual_breakpoints_integer_and_list():
    bps = lsutils.residual_breakpoints(flow=3, lo=-3, hi=3, spec="integer", min_step=1, integer_lattice=True)
    assert bps == [-3, -2, -1, 0, 1, 2, 3]
    bps = lsutils.residual_breakpoints(flow=3, lo=-3, hi=3, spec=[-1.5, 1.5], min_step=1, integer_lattice=False)
    assert bps == [-1.5, 0, 1.5, 3]


@pytest.mark.parametrize("spec", [0.5, 1, "foo", [1, "x"], [float("nan")], {("s", "a"): {("s", "a"): 2}}, True])
def test_invalid_breakpoints_raise(spec):
    with pytest.raises(ValueError):
        fp.kLeastSquares(tiny_dag(), flow_attr="flow", k=2, least_squares_breakpoints=spec, solver_options=HIGHS)


@pytest.mark.parametrize("upper_bound", [-1, float("inf"), "10"])
def test_invalid_objective_upper_bound_raises(upper_bound):
    with pytest.raises(ValueError):
        fp.kLeastSquares(tiny_dag(), flow_attr="flow", k=2, objective_upper_bound=upper_bound, solver_options=HIGHS)


def test_exact_true_with_highs_raises():
    with pytest.raises(ValueError, match="HiGHS cannot solve mixed-integer quadratic programs"):
        fp.kLeastSquares(tiny_dag(), flow_attr="flow", k=2, exact=True, solver_options=HIGHS)
    with pytest.raises(ValueError, match="HiGHS cannot solve mixed-integer quadratic programs"):
        fp.kLeastSquares(tiny_dag(), flow_attr="flow", k=2, exact=True, weight_type=float)  # HiGHS is the default solver
    with pytest.raises(ValueError, match="HiGHS cannot solve mixed-integer quadratic programs"):
        fp.kLeastSquaresCycles(tiny_cyclic_graph(), flow_attr="flow", k=2, exact=True, solver_options=HIGHS)
    with pytest.raises(ValueError):
        fp.kLeastSquares(tiny_dag(), flow_attr="flow", k=2, exact="yes", solver_options=HIGHS)


# --------------------------------------------------------------------------------------
# DAG model: HiGHS piecewise-linear approximation vs brute force
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 3])
def test_highs_pwl_vs_brute_force(k):
    G = tiny_dag()
    paths = st_paths(G)
    # We brute force weights up to 9 > max flow value 7, to check that the weight bound of the model is valid
    opt = brute_force_int(paths, k, edge_flows(G), path_edges, max_weight=9)

    # Default (geometric) breakpoints: an approximation
    model = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS)
    model.solve()
    true_obj = assert_valid_and_consistent(model, approximate=True)
    assert true_obj >= opt - TOL
    assert model.solve_statistics["pwl_objective_value"] <= opt + TOL  # the PWL optimum is a lower bound
    assert model.solve_statistics["least_squares_method"] == "pwl"

    # Dense breakpoints (every integer): exact for integer weights
    model = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, least_squares_breakpoints="integer", solver_options=HIGHS)
    model.solve()
    true_obj = assert_valid_and_consistent(model, approximate=True)
    assert abs(true_obj - opt) < TOL
    assert abs(model.solve_statistics["pwl_objective_value"] - opt) < TOL


def test_highs_pwl_sparse_breakpoints_is_lower_bound():
    # With very few breakpoints, the PWL objective is (much) smaller than the true objective, but still a lower bound on OPT
    G = tiny_dag()
    opt = brute_force_int(st_paths(G), 2, edge_flows(G), path_edges, max_weight=7)
    model = fp.kLeastSquares(G, flow_attr="flow", k=2, weight_type=int, least_squares_breakpoints=[], solver_options=HIGHS)
    model.solve()
    true_obj = assert_valid_and_consistent(model, approximate=True)
    assert model.solve_statistics["pwl_objective_value"] <= opt + TOL <= true_obj + 2 * TOL


# --------------------------------------------------------------------------------------
# DAG model: Gurobi exact MIQP vs brute force
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 3])
def test_gurobi_exact_vs_brute_force_int(gurobi, k):
    G = tiny_dag()
    opt = brute_force_int(st_paths(G), k, edge_flows(G), path_edges, max_weight=9)
    # (the MIQP: with k = 1 the exact small-k loss DP would answer without it)
    model = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, solver_options=GUROBI,
                             optimization_options={"optimize_with_smallk_loss_dp": False})
    model.solve()
    assert model.solve_statistics["least_squares_method"] == "miqp"
    assert model.solver.objective_is_quadratic
    true_obj = assert_valid_and_consistent(model, approximate=False)
    assert abs(true_obj - opt) < TOL

    # The PWL approximation (also solvable with Gurobi) returns a solution which is not better than the optimum
    model = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, exact=False, solver_options=GUROBI)
    model.solve()
    assert assert_valid_and_consistent(model, approximate=True) >= opt - TOL


@pytest.mark.parametrize("k", [1, 2])
def test_gurobi_exact_vs_brute_force_float(gurobi, k):
    G = tiny_dag()
    opt = brute_force_float(st_paths(G), k, edge_flows(G), path_edges)
    model = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=float, solver_options=GUROBI)
    model.solve()
    true_obj = assert_valid_and_consistent(model, approximate=False)
    assert abs(true_obj - opt) < 1e-4 * max(1, opt)

    # HiGHS PWL: true objective >= OPT, PWL objective <= OPT
    model = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=float, solver_options=HIGHS)
    model.solve()
    true_obj = assert_valid_and_consistent(model, approximate=True)
    assert true_obj >= opt - 1e-4 * max(1, opt)
    assert model.solve_statistics["pwl_objective_value"] <= opt + 1e-4 * max(1, opt)


# --------------------------------------------------------------------------------------
# DAG model: features, checked against brute force (HiGHS dense breakpoints, and Gurobi)
# --------------------------------------------------------------------------------------

def feature_cases():
    G = tiny_dag()
    flows = edge_flows(G)
    cases = []

    scaling = {("s", "a"): 0.5, ("c", "t"): 0.25}
    cases.append(("error_scaling", G, dict(error_scaling=scaling), dict(flows=flows, scaling=scaling)))

    ignore = [("a", "c"), ("s", "b")]
    cases.append(("elements_to_ignore", G, dict(elements_to_ignore=ignore), dict(flows=edge_flows(G, ignore))))

    # an edge with scaling 0 is ignored
    cases.append(("zero_error_scaling", G, dict(error_scaling={("c", "t"): 0}), dict(flows=edge_flows(G, [("c", "t")]))))

    # (the width of the graph is 4, so we need k >= 4 to cover every edge)
    cases.append(("cover_every_edge", G, dict(cover_every_edge=True),
                  dict(flows=flows, min_k=4, feasible=lambda ps: set(flows) <= {e for p in ps for e in path_edges(p)})))

    extra = [("s", "c"), ("d", "c")]
    lam = 2.0
    cases.append(("additional_edges", G, dict(additional_edges=extra, additional_edges_lambda=lam),
                  dict(flows=flows, additional_edges=extra,
                       penalty=lambda ps: lam * len({e for p in ps for e in path_edges(p)} & set(extra)))))

    G2 = tiny_dag_two_sources()
    cases.append(("additional_starts_ends", G2, dict(additional_starts=["b"], additional_ends=["a"]),
                  dict(flows=edge_flows(G2), additional_starts=["b"], additional_ends=["a"])))
    return cases


@pytest.mark.parametrize("name, G, kwargs, bf", feature_cases(), ids=[c[0] for c in feature_cases()])
@pytest.mark.parametrize("k", [2, 3])
def test_features_highs_dense_vs_brute_force(name, G, kwargs, bf, k):
    k = max(k, bf.get("min_k", 0))
    paths = st_paths(G, bf.get("additional_starts", ()), bf.get("additional_ends", ()), bf.get("additional_edges", ()))
    opt = brute_force_int(paths, k, bf["flows"], path_edges, max_weight=7, scaling=bf.get("scaling"),
                          penalty=bf.get("penalty"), feasible=bf.get("feasible"))
    model = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, least_squares_breakpoints="integer",
                             solver_options=HIGHS, **kwargs)
    model.solve()
    true_obj = assert_valid_and_consistent(model, approximate=True)
    assert abs(true_obj - opt) < TOL, f"{name}: {true_obj} != {opt}"


@pytest.mark.parametrize("name, G, kwargs, bf", feature_cases(), ids=[c[0] for c in feature_cases()])
def test_features_gurobi_vs_brute_force(gurobi, name, G, kwargs, bf):
    k = max(2, bf.get("min_k", 0))
    paths = st_paths(G, bf.get("additional_starts", ()), bf.get("additional_ends", ()), bf.get("additional_edges", ()))
    opt = brute_force_int(paths, k, bf["flows"], path_edges, max_weight=7, scaling=bf.get("scaling"),
                          penalty=bf.get("penalty"), feasible=bf.get("feasible"))
    model = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, solver_options=GUROBI, **kwargs)
    model.solve()
    true_obj = assert_valid_and_consistent(model, approximate=False)
    assert abs(true_obj - opt) < TOL, f"{name}: {true_obj} != {opt}"


def test_node_weighted_vs_brute_force():
    G = tiny_node_weighted_dag()
    flows = {v: d["flow"] for v, d in G.nodes(data=True)}
    paths = st_paths(G)
    for k in [1, 2]:
        opt = brute_force_int(paths, k, flows, lambda p: list(p), max_weight=8)
        model = fp.kLeastSquares(G, flow_attr="flow", flow_attr_origin="node", k=k, weight_type=int,
                                 least_squares_breakpoints="integer", solver_options=HIGHS)
        model.solve()
        assert abs(assert_valid_and_consistent(model, approximate=True) - opt) < TOL
        # paths are reported in the original (node-weighted) graph
        assert all(tuple(p) in set(paths) for p in model.get_solution()["paths"])


def test_node_weighted_gurobi(gurobi):
    G = tiny_node_weighted_dag()
    flows = {v: d["flow"] for v, d in G.nodes(data=True)}
    scaling = {"c": 0.5}
    opt = brute_force_int(st_paths(G), 2, {v: f for v, f in flows.items() if v != "a"}, lambda p: list(p),
                          max_weight=8, scaling=scaling)
    model = fp.kLeastSquares(G, flow_attr="flow", flow_attr_origin="node", k=2, weight_type=int,
                             elements_to_ignore=["a"], error_scaling=scaling, solver_options=GUROBI)
    model.solve()
    assert abs(assert_valid_and_consistent(model, approximate=False) - opt) < TOL
    # node-level breakpoints dict is accepted (and ignored by the exact model)
    model = fp.kLeastSquares(G, flow_attr="flow", flow_attr_origin="node", k=2, weight_type=int, exact=False,
                             elements_to_ignore=["a"], error_scaling=scaling,
                             least_squares_breakpoints={"c": "integer", "s": "integer", "b": "integer", "t": "integer"},
                             solver_options=GUROBI)
    model.solve()
    assert abs(assert_valid_and_consistent(model, approximate=True) - opt) < TOL


def test_subpath_constraints(gurobi):
    G = tiny_dag()
    subpath_constraints = [[("a", "d"), ("d", "t")]]
    unconstrained = fp.kLeastSquares(G, flow_attr="flow", k=2, weight_type=int, solver_options=GUROBI)
    unconstrained.solve()
    results = []
    for solver_options, spec in [(GUROBI, None), (HIGHS, "integer")]:
        model = fp.kLeastSquares(G, flow_attr="flow", k=2, weight_type=int, subpath_constraints=subpath_constraints,
                                 least_squares_breakpoints=spec, solver_options=solver_options)
        model.solve()
        results.append(assert_valid_and_consistent(model, approximate=spec is not None))
        paths = model.get_solution(remove_empty_paths=False)["paths"]
        assert any(set(subpath_constraints[0]) <= set(path_edges(p)) for p in paths)
    assert abs(results[0] - results[1]) < TOL
    assert results[0] >= unconstrained.get_objective_value() - TOL

    # Relaxed coverage
    for solver_options, spec in [(GUROBI, None), (HIGHS, "integer")]:
        model = fp.kLeastSquares(G, flow_attr="flow", k=2, weight_type=int, subpath_constraints=subpath_constraints,
                                 subpath_constraints_coverage=0.5, least_squares_breakpoints=spec, solver_options=solver_options)
        model.solve()
        results.append(assert_valid_and_consistent(model, approximate=spec is not None))
    assert abs(results[2] - results[3]) < TOL
    assert results[2] <= results[0] + TOL


def test_k_none_is_width():
    G = tiny_dag()
    model = fp.kLeastSquares(G, flow_attr="flow", k=None, weight_type=int, solver_options=HIGHS)
    assert model.k == fp.stDAG(G).get_width()
    model.solve()
    assert_valid_and_consistent(model, approximate=True)


def test_solution_weights_superset():
    G = tiny_dag()
    superset = [3, 4, 2, 5]
    k = 2
    paths = st_paths(G)
    flows = edge_flows(G)
    # brute force: every weight of the superset is used by at most one path, at most k paths
    best = math.inf
    options = [None] + list(range(len(paths)))
    for assignment in itertools.product(options, repeat=len(superset)):
        if sum(a is not None for a in assignment) > k:
            continue
        phi = {e: 0 for e in flows}
        for w, a in zip(superset, assignment):
            if a is not None:
                for e in path_edges(paths[a]):
                    phi[e] += w
        best = min(best, sum((flows[e] - phi[e]) ** 2 for e in flows))

    model = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, solution_weights_superset=superset,
                             least_squares_breakpoints="integer", optimization_options=NO_SYMMETRY_BREAKING,
                             solver_options=HIGHS)
    model.solve()
    assert abs(assert_valid_and_consistent(model, approximate=True) - best) < TOL
    solution = model.get_solution()
    assert len(solution["paths"]) <= k
    assert not (Counter(solution["weights"]) - Counter(superset))  # every weight of the superset is used at most once


def test_solution_weights_superset_gurobi(gurobi):
    G = tiny_dag()
    superset = [3, 4, 2, 5]
    exact = fp.kLeastSquares(G, flow_attr="flow", k=2, weight_type=int, solution_weights_superset=superset,
                             optimization_options=NO_SYMMETRY_BREAKING, solver_options=GUROBI)
    exact.solve()
    pwl = fp.kLeastSquares(G, flow_attr="flow", k=2, weight_type=int, solution_weights_superset=superset,
                           least_squares_breakpoints="integer", optimization_options=NO_SYMMETRY_BREAKING, solver_options=HIGHS)
    pwl.solve()
    assert abs(assert_valid_and_consistent(exact, approximate=False) - assert_valid_and_consistent(pwl, approximate=True)) < TOL


def test_objective_upper_bound_highs():
    G = tiny_dag()
    k = 2
    opt = brute_force_int(st_paths(G), k, edge_flows(G), path_edges, max_weight=7)
    # An upper bound from a feasible solution: the true objective of the PWL solution with default breakpoints
    first = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS)
    first.solve()
    for upper_bound in [first.get_objective_value(), opt]:
        model = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, objective_upper_bound=upper_bound,
                                 least_squares_breakpoints="integer", solver_options=HIGHS)
        # edges with f_e^2 > U must be covered, they are trusted for safety
        forced = {e for e, f in edge_flows(G).items() if f * f > upper_bound}
        assert model.edges_forced_by_objective_upper_bound == forced
        assert model.solve_statistics["objective_upper_bound_trusted_edges"] == len(forced)
        assert forced <= model.optimization_options["trusted_edges_for_safety"]
        model.solve()
        assert abs(assert_valid_and_consistent(model, approximate=True) - opt) < TOL
        if forced:
            assert model.solve_statistics["edge_variables=1"] > 0
        covered = {e for p in model.get_solution()["paths"] for e in path_edges(p)}
        assert forced <= covered

    # An upper bound below the minimum possible error raises an error (here, with a superset of small weights)
    with pytest.raises(ValueError, match="objective_upper_bound"):
        fp.kLeastSquares(G, flow_attr="flow", k=1, weight_type=int, solution_weights_superset=[1],
                         objective_upper_bound=1, solver_options=HIGHS)


def test_objective_upper_bound_gurobi(gurobi):
    G = tiny_dag()
    for k in [2, 3]:
        exact = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, solver_options=GUROBI)
        exact.solve()
        opt = exact.get_objective_value()
        # U from the (approximate) HiGHS solution, as one would do in practice
        pwl = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS)
        pwl.solve()
        for upper_bound in [pwl.get_objective_value(), opt]:
            model = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, objective_upper_bound=upper_bound,
                                     solver_options=GUROBI)
            model.solve()
            assert abs(assert_valid_and_consistent(model, approximate=False) - opt) < TOL


def test_trusted_edges_for_safety(gurobi):
    G = tiny_dag()
    exact = fp.kLeastSquares(G, flow_attr="flow", k=2, weight_type=int, solver_options=GUROBI)
    exact.solve()
    opt = exact.get_objective_value()
    # The heaviest edges are covered by every optimal solution (7^2 > OPT)
    trusted = [("c", "t"), ("s", "a")]
    assert all(G.edges[e]["flow"] ** 2 > opt for e in trusted)
    for solver_options, spec in [(GUROBI, None), (HIGHS, "integer")]:
        model = fp.kLeastSquares(G, flow_attr="flow", k=2, weight_type=int, trusted_edges_for_safety=trusted,
                                 least_squares_breakpoints=spec, solver_options=solver_options)
        model.solve()
        assert abs(assert_valid_and_consistent(model, approximate=spec is not None) - opt) < TOL
        assert model.solve_statistics["edge_variables=1"] > 0


# --------------------------------------------------------------------------------------
# DAG model: small test graphs
# --------------------------------------------------------------------------------------

error_graphs = fp.graphutils.read_graphs(str(Path(__file__).parent / "test_graphs_errors.graph"))


@pytest.mark.parametrize("idx", range(len(error_graphs)))
def test_highs_pwl_small_graphs(idx):
    graph = error_graphs[idx]
    width = fp.stDAG(graph).get_width()
    model = fp.kLeastSquares(G=graph, k=width, flow_attr="flow", weight_type=int, solver_options=HIGHS)
    model.solve()
    true_obj = assert_valid_and_consistent(model, approximate=True)
    assert model.solve_statistics["pwl_tangents"] > 0
    # The least-squares optimum is at most the squared-error of the least-absolute-errors optimum
    lae = fp.kLeastAbsErrors(G=graph, k=width, flow_attr="flow", weight_type=int, solver_options=HIGHS)
    lae.solve()
    lae_sq = sum(err ** 2 for err in lae.get_solution()["edge_errors"].values())
    assert model.solve_statistics["pwl_objective_value"] <= lae_sq + TOL * max(1, lae_sq)
    assert true_obj >= 0


@pytest.mark.parametrize("idx", range(len(error_graphs)))
def test_gurobi_exact_small_graphs(gurobi, idx):
    graph = error_graphs[idx]
    width = fp.stDAG(graph).get_width()
    exact = fp.kLeastSquares(G=graph, k=width, flow_attr="flow", weight_type=int, solver_options=GUROBI)
    exact.solve()
    opt = assert_valid_and_consistent(exact, approximate=False)
    pwl = fp.kLeastSquares(G=graph, k=width, flow_attr="flow", weight_type=int, solver_options=HIGHS)
    pwl.solve()
    true_obj = assert_valid_and_consistent(pwl, approximate=True)
    assert true_obj >= opt - TOL * max(1, opt)
    assert pwl.solve_statistics["pwl_objective_value"] <= opt + TOL * max(1, opt)
    # With U = OPT, the exact model finds the same optimum
    bounded = fp.kLeastSquares(G=graph, k=width, flow_attr="flow", weight_type=int, objective_upper_bound=true_obj,
                               solver_options=GUROBI)
    bounded.solve()
    assert abs(assert_valid_and_consistent(bounded, approximate=False) - opt) <= TOL * max(1, opt)


# --------------------------------------------------------------------------------------
# Cyclic model
# --------------------------------------------------------------------------------------

def test_cycles_highs():
    G = tiny_cyclic_graph()
    for wt in [int, float]:
        model = fp.kLeastSquaresCycles(G, flow_attr="flow", k=2, weight_type=wt, solver_options=HIGHS)
        model.solve()
        assert_valid_and_consistent(model, approximate=True)
    dense = fp.kLeastSquaresCycles(G, flow_attr="flow", k=2, weight_type=int, least_squares_breakpoints="integer", solver_options=HIGHS)
    dense.solve()
    # e.g. walks s,c,t (weight 3) and s,a,b,a,b,t (weight 5): errors 1 on (a,b), (b,a), (c,t)
    assert abs(assert_valid_and_consistent(dense, approximate=True) - 3) < TOL


def test_cycles_gurobi_vs_highs_dense(gurobi):
    G = tiny_cyclic_graph()
    cases = [
        dict(),
        dict(error_scaling={("a", "b"): 0.5}),
        dict(elements_to_ignore=[("b", "a")]),
        dict(additional_edges=[("a", "t")], additional_edges_lambda=1.0),
        dict(subset_constraints=[[("s", "c"), ("c", "t")]]),
    ]
    for kwargs in cases:
        for k in [1, 2]:
            exact = fp.kLeastSquaresCycles(G, flow_attr="flow", k=k, weight_type=int, solver_options=GUROBI, **kwargs)
            exact.solve()
            opt = assert_valid_and_consistent(exact, approximate=False)
            dense = fp.kLeastSquaresCycles(G, flow_attr="flow", k=k, weight_type=int, least_squares_breakpoints="integer",
                                           solver_options=HIGHS, **kwargs)
            dense.solve()
            assert abs(assert_valid_and_consistent(dense, approximate=True) - opt) < TOL, kwargs
            pwl = fp.kLeastSquaresCycles(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS, **kwargs)
            pwl.solve()
            assert assert_valid_and_consistent(pwl, approximate=True) >= opt - TOL
            bounded = fp.kLeastSquaresCycles(G, flow_attr="flow", k=k, weight_type=int, objective_upper_bound=opt,
                                             solver_options=GUROBI, **kwargs)
            bounded.solve()
            assert abs(assert_valid_and_consistent(bounded, approximate=False) - opt) < TOL


def test_cycles_node_weighted(gurobi):
    G = nx.DiGraph()
    for node, flow in {"s": 6, "a": 9, "b": 8, "c": 2, "t": 5}.items():
        G.add_node(node, flow=flow)
    G.add_edges_from([("s", "a"), ("a", "b"), ("b", "a"), ("b", "t"), ("s", "c"), ("c", "t")])
    exact = fp.kLeastSquaresCycles(G, flow_attr="flow", flow_attr_origin="node", k=2, weight_type=int, solver_options=GUROBI)
    exact.solve()
    opt = assert_valid_and_consistent(exact, approximate=False)
    dense = fp.kLeastSquaresCycles(G, flow_attr="flow", flow_attr_origin="node", k=2, weight_type=int,
                                   least_squares_breakpoints="integer", solver_options=HIGHS)
    dense.solve()
    assert abs(assert_valid_and_consistent(dense, approximate=True) - opt) < TOL
    assert all(len(walk) > 0 for walk in dense.get_solution()["walks"])


cyclic_graph_files = [
    "gt1.kmer27.(0.10000).V28.E36.mincyc100.perf.graph",
    "gt3.kmer15.(130000.132000).V23.E32.cyc100.graph",
]


@pytest.mark.parametrize("filename", cyclic_graph_files)
def test_cycles_highs_small_graphs(filename):
    graph = fp.graphutils.read_graphs(str(Path(__file__).parent / "cyclic_graphs" / filename))[0]
    model = fp.kLeastSquaresCycles(G=graph, flow_attr="flow", k=None, weight_type=float, solver_options=HIGHS,
                                   trusted_edges_for_safety=graph.edges)
    model.solve()
    assert_valid_and_consistent(model, approximate=True)


def test_incumbent_objective_is_exact():
    # The objective of an incumbent (used at the time limit) is computed from its decoded paths/walks and rounded weights;
    # we emulate an incumbent by storing the optimal solver values as incumbent
    # (without the sparse bound: with it, the model can return the heuristic solution instead of that of the solver)
    model = fp.kLeastSquares(tiny_dag(), flow_attr="flow", k=2, weight_type=int, solver_options=HIGHS,
                             optimization_options={"optimize_with_sparse_upper_bound": False})
    model.solve()
    model._store_incumbent_solution()
    incumbent_obj = model._get_least_squares_objective(model.get_incumbent_solution_paths(), model._get_rounded_path_weights())
    assert incumbent_obj == model.get_objective_value()
    assert isinstance(incumbent_obj, int)  # integer flows and weights: no floating point noise

    cyclic = fp.kLeastSquaresCycles(tiny_cyclic_graph(), flow_attr="flow", k=2, weight_type=int, solver_options=HIGHS)
    cyclic.solve()
    cyclic._store_incumbent_solution()
    incumbent_obj = cyclic._get_least_squares_objective(cyclic.get_incumbent_solution_walks(), cyclic._get_rounded_walk_weights())
    assert incumbent_obj == cyclic.get_objective_value()


# --------------------------------------------------------------------------------------
# Bug fixes of dev/fixes, ported to the least-squares models
# --------------------------------------------------------------------------------------

def zero_flow_branch_dag():
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=5)
    G.add_edge("a", "t", flow=5)
    G.add_edge("s", "b", flow=0)
    G.add_edge("b", "t", flow=0)
    return G


def test_subpath_constraint_needs_a_path_of_positive_weight():
    # E6: a path of weight 0 used to cover the constraint on the zero-flow branch at no cost (objective 0).
    # Now the covering path has weight >= 1, so the residuals on (s, b) and (b, t) are at least 1 each.
    model = fp.kLeastSquares(
        zero_flow_branch_dag(),
        flow_attr="flow",
        k=2,
        weight_type=int,
        subpath_constraints=[[("s", "b"), ("b", "t")]],
        least_squares_breakpoints="integer",
        solver_options=HIGHS,
    )
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert abs(model.get_objective_value() - 2) < TOL
    solution = model.get_solution()
    covering = [w for p, w in zip(solution["paths"], solution["weights"]) if p == ["s", "b", "t"]]
    assert covering and max(covering) >= 1


def test_k_none_ignores_zero_flow_edges():
    # E8: the width used for k=None counted the zero-flow edges (k = 2 here instead of 1).
    model = fp.kLeastSquares(zero_flow_branch_dag(), flow_attr="flow", k=None, weight_type=int, solver_options=HIGHS)
    assert model.k == 1
    model = fp.kLeastSquares(zero_flow_branch_dag(), flow_attr="flow", k=None, weight_type=int, cover_every_edge=True, solver_options=HIGHS)
    assert model.k == 2


def test_cycles_float_weight_below_one(gurobi):
    # E16: with float weights, the multiplicity of an edge in a walk was bounded as if walks had weight >= 1, so the
    # walk s, a, b, a, b, t of weight 0.5, which explains all flows exactly, was excluded.
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=0.5)
    G.add_edge("a", "b", flow=1.0)
    G.add_edge("b", "a", flow=0.5)
    G.add_edge("b", "t", flow=0.5)
    model = fp.kLeastSquaresCycles(G, flow_attr="flow", k=1, weight_type=float, exact=True, solver_options=GUROBI)
    model.solve()
    assert model.is_solved()
    assert model.get_objective_value() < TOL
    assert model.get_solution()["walks"] == [["s", "a", "b", "a", "b", "t"]]


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kLeastSquares])
def test_cover_every_edge_lowerbound_k(request, solver, cls):
    """With cover_every_edge, get_lowerbound_k() is the width of all the (non-ignored) edges, zero-flow ones included,
    so NumPathsOptimization starts at a feasible k; the solution covers every edge (dev/all 7be9459)."""
    if solver == "gurobi":
        request.getfixturevalue("gurobi")
    so = HIGHS if solver == "highs" else GUROBI
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 6), ("s", "b", 4), ("a", "t", 5), ("b", "t", 5), ("a", "b", 0), ("s", "t", 1)]:
        G.add_edge(u, v, flow=f)
    kw = dict(weight_type=int, cover_every_edge=True, solver_options=dict(so))
    if cls is fp.kLeastSquares:
        kw["exact"] = False
    m = cls(G, "flow", k=4, **kw)
    assert m.get_lowerbound_k() == 4
    assert m.solve()
    sol = m.get_solution(remove_empty_paths=False)
    covered = {e for p in sol["paths"] for e in zip(p[:-1], p[1:])}
    assert covered == set(G.edges())
    m3 = cls(G, "flow", k=3, **kw)
    m3.solve()
    assert not m3.is_solved()
    # without cover_every_edge the lower bound stays 1
    assert cls(G, "flow", k=2, weight_type=int, solver_options=dict(so)).get_lowerbound_k() == 1
    npo = fp.NumPathsOptimization(model_type=cls, stop_on_delta_rel=0.3, G=G, flow_attr="flow", **kw)
    assert npo.solve()
    assert len(npo.get_solution(remove_empty_paths=False)["paths"]) >= 4


def test_resolve_exact_uses_the_default_backend(monkeypatch):
    """exact=None without external_solver resolves against SolverWrapper's default backend, not a hard-coded "highs"
    (dev/all f3bc4af)."""
    assert lsutils.resolve_exact(None, {}, "test") is False
    monkeypatch.setattr(sw.SolverWrapper, "external_solver", "gurobi")
    assert lsutils.resolve_exact(None, {}, "test") is True
    assert lsutils.resolve_exact(None, {"external_solver": "highs"}, "test") is False

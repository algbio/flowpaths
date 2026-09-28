"""Tests for the L2 options of MinErrorFlow (error_norm="l2", "l2_normalized"), the SolverWrapper extensions they use
(set_sum_of_squares_objective, objective_cutoff), and SparsestLeastSquares.

- The L2 projection onto the cone of flows is checked through its optimality conditions: x* is a flow, and
  <c (r - x*), x*> = 0 and <c (r - x*), P> <= 0 for every source-to-sink path P (the generators of the cone of flows of a DAG).
- The integer versions and SparsestLeastSquares are checked against brute force on tiny DAGs.
- The L1 version (the default) is checked to be unchanged.
"""
import itertools
import math
import random

import networkx as nx
import numpy as np
import pytest

import flowpaths as fp
from flowpaths.utils import solverwrapper as sw

HIGHS = {"external_solver": "highs"}
GUROBI = {"external_solver": "gurobi", "threads": 1}
TOL = 1e-5


@pytest.fixture(scope="module")
def gurobi():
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


def tiny_dag():
    # 6 source-to-sink paths, flows do not satisfy flow conservation
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 6), ("s", "b", 4), ("a", "b", 2), ("a", "c", 3), ("b", "c", 5), ("b", "d", 2),
                    ("c", "t", 7), ("d", "t", 3), ("a", "d", 1)]:
        G.add_edge(u, v, flow=f)
    return G


def doc_dag():
    # The example of docs/minimum-error-flow.md
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 7), ("s", "b", 7), ("a", "b", 2), ("a", "c", 4), ("b", "c", 9), ("c", "d", 7),
                    ("d", "t", 6), ("c", "t", 7)]:
        G.add_edge(u, v, flow=f)
    return G


def diamond():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 5), ("s", "b", 2), ("a", "t", 3), ("b", "t", 5), ("a", "b", 1)]:
        G.add_edge(u, v, flow=f)
    return G


def random_dag(seed, n=7, p=0.45, max_flow=20):
    rng = random.Random(seed)
    G = nx.DiGraph()
    nodes = [f"v{i}" for i in range(n)]
    for i in range(n - 1):
        G.add_edge(nodes[i], nodes[i + 1], flow=rng.randint(0, max_flow))
        for j in range(i + 2, n):
            if rng.random() < p:
                G.add_edge(nodes[i], nodes[j], flow=rng.randint(0, max_flow))
    return G


def st_paths(G):
    st = fp.stDAG(G)
    return [tuple(p[1:-1]) for p in nx.all_simple_paths(st, st.source, st.sink)]


def path_edges(path):
    return set(zip(path[:-1], path[1:]))


def corrected(model, G):
    H = model.get_corrected_graph()
    return {e: H.edges[e]["flow"] for e in G.edges()}


def assert_is_flow(G, x):
    for v in G.nodes():
        if G.in_degree(v) > 0 and G.out_degree(v) > 0:
            assert abs(sum(x[e] for e in G.in_edges(v)) - sum(x[e] for e in G.out_edges(v))) < TOL
    assert all(value >= -TOL for value in x.values())


def assert_projection_kkt(G, x, scaling=None):
    """x is the (c-weighted) Euclidean projection of the weights onto the cone of flows of the DAG G."""
    scaling = scaling or {}
    assert_is_flow(G, x)
    g = {e: scaling.get(e, 1) * (G.edges[e]["flow"] - x[e]) for e in G.edges()}  # minus the gradient / 2
    scale = max(1.0, max(abs(v) for v in g.values()))
    assert abs(sum(g[e] * x[e] for e in G.edges())) <= 1e-4 * scale * max(1.0, sum(x.values()))
    for path in st_paths(G):
        assert sum(g[e] for e in path_edges(path)) <= 1e-4 * scale


def squared_error(G, x, scaling=None):
    scaling = scaling or {}
    return sum(scaling.get(e, 1) * (G.edges[e]["flow"] - x[e]) ** 2 for e in G.edges())


# --------------------------------------------------------------------------------------
# SolverWrapper
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_sum_of_squares_objective(solver, request):
    if solver == "gurobi":
        request.getfixturevalue("gurobi")
    s = sw.SolverWrapper(external_solver=solver, threads=1)
    v = s.add_variables(["a", "b", "c"], "x", lb=0, ub=10, var_type="continuous")
    s.add_constraint(v["a"] + v["b"] == 3, "c")
    # (a-2)^2 + (b-2)^2 + 2a^2 + 3(a-2c-1)^2 + (c+b-4)^2 + b
    s.set_sum_of_squares_objective(
        [(1, v["a"], 2), (1, v["b"], 2), (2, v["a"], 0), (3, [(1, v["a"]), (-2, v["c"])], 1), (1, [(1, v["c"]), (1, v["b"])], 4)],
        linear_expr=s.quicksum([v["b"]]))
    s.optimize()
    assert s.get_model_status() == "kOptimal"
    assert abs(s.get_objective_value() - 8.21875) < 1e-5
    values = s.get_values(v)
    assert abs(values["a"] - 0.6875) < 1e-4 and abs(values["c"]) < 1e-4
    # A linear objective afterwards replaces the quadratic one
    s.set_objective(s.quicksum([v["a"]]))
    s.optimize()
    assert abs(s.get_objective_value()) < 1e-6


def test_sum_of_squares_objective_highs_rejects_integers():
    s = sw.SolverWrapper(external_solver="highs")
    x = s.add_variables(["a"], "x", lb=0, ub=10, var_type="integer")
    with pytest.raises(ValueError):
        s.set_sum_of_squares_objective([(1, x["a"], 2.5)])


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_objective_cutoff(solver, request):
    if solver == "gurobi":
        request.getfixturevalue("gurobi")
    for cutoff, expected in [(2.5, "kInfeasible"), (3.0, "kOptimal"), (10, "kOptimal")]:
        s = sw.SolverWrapper(external_solver=solver, threads=1, objective_cutoff=cutoff)
        x = s.add_variables([0, 1, 2], "x", lb=0, ub=10, var_type="integer")
        s.add_constraint(2 * x[0] + 3 * x[1] + 5 * x[2] >= 11.5, "c")
        s.set_objective(s.quicksum([x[0], x[1], x[2]]))
        s.optimize()
        assert s.get_model_status() == expected
        if expected == "kOptimal":
            assert abs(s.get_objective_value() - 3) < 1e-6
    with pytest.raises(ValueError):
        sw.SolverWrapper(external_solver="highs", objective_cutoff="1")


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_objective_target(solver, request):
    if solver == "gurobi":
        request.getfixturevalue("gurobi")
    rng = random.Random(1)
    n = 30
    weights = [rng.randint(5, 50) for _ in range(n)]
    costs = [rng.randint(5, 50) for _ in range(n)]

    def solve(**options):
        s = sw.SolverWrapper(external_solver=solver, threads=1, **options)
        x = s.add_variables(list(range(n)), "x", lb=0, ub=1, var_type="binary")
        s.add_constraint(s.quicksum(weights[i] * x[i] for i in range(n)) >= 300, "c")
        s.set_objective(s.quicksum(costs[i] * x[i] for i in range(n)))
        s.optimize()
        return s

    optimum = solve().get_objective_value()
    s = solve(objective_target=10 * optimum)
    assert s.get_model_status() in ("kObjectiveTarget", "kOptimal")
    assert s.has_feasible_solution()
    assert s.get_objective_value() <= 10 * optimum + 1e-6


# --------------------------------------------------------------------------------------
# MinErrorFlow
# --------------------------------------------------------------------------------------

def test_l1_unchanged():
    G = doc_dag()
    for weight_type in [float, int]:
        default = fp.MinErrorFlow(G, flow_attr="flow", weight_type=weight_type)
        explicit = fp.MinErrorFlow(G, flow_attr="flow", weight_type=weight_type, error_norm="l1")
        for model in (default, explicit):
            model.solve()
            assert model.is_solved()
            assert abs(model.get_objective_value() - 2) < TOL
            assert_is_flow(G, corrected(model, G))
        assert default.error_norm == "l1"
    with pytest.raises(ValueError):
        fp.MinErrorFlow(G, flow_attr="flow", error_norm="l3")
    with pytest.raises(ValueError):
        fp.MinErrorFlow(G, flow_attr="flow", error_norm="l2", few_flow_values_epsilon=0.1)


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("graph", ["doc", "tiny", "r1", "r2", "r3"])
def test_l2_projection_kkt(solver, graph, request):
    if solver == "gurobi":
        request.getfixturevalue("gurobi")
    G = {"doc": doc_dag, "tiny": tiny_dag}.get(graph, lambda: random_dag(int(graph[1:])))()
    options = HIGHS if solver == "highs" else GUROBI
    model = fp.MinErrorFlow(G, flow_attr="flow", error_norm="l2", solver_options=options)
    model.solve()
    assert model.is_solved()
    x = corrected(model, G)
    assert_projection_kkt(G, x)
    assert abs(model.get_objective_value() - squared_error(G, x)) < TOL * max(1, squared_error(G, x))
    # the L2 error is at most the L2 error of the L1-optimal flow
    l1 = fp.MinErrorFlow(G, flow_attr="flow", solver_options=options)
    l1.solve()
    assert model.get_objective_value() <= squared_error(G, corrected(l1, G)) + TOL
    if graph == "doc":
        assert abs(model.get_objective_value() - 0.875) < TOL


def test_l2_projection_kkt_with_scaling_and_ignored_edges():
    G = tiny_dag()
    scaling = {("a", "c"): 0.5, ("b", "c"): 0.25}
    model = fp.MinErrorFlow(G, flow_attr="flow", error_norm="l2", error_scaling=scaling, elements_to_ignore=[("a", "d")])
    model.solve()
    x = corrected(model, G)
    full_scaling = dict(scaling)
    full_scaling[("a", "d")] = 0
    assert_projection_kkt(G, x, full_scaling)


def brute_force_integer_flow(G, max_weight):
    """The least squared error of an integer flow of G (a nonnegative integer combination of its paths)."""
    paths = st_paths(G)
    best = math.inf
    for weights in itertools.product(range(max_weight + 1), repeat=len(paths)):
        x = {e: 0 for e in G.edges()}
        for p, w in zip(paths, weights):
            for e in path_edges(p):
                x[e] += w
        best = min(best, squared_error(G, x))
    return best


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_l2_integer_vs_brute_force(solver, request):
    if solver == "gurobi":
        request.getfixturevalue("gurobi")
    options = HIGHS if solver == "highs" else GUROBI
    graphs = [diamond()]
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 4), ("a", "t", 1), ("s", "t", 3), ("a", "b", 4), ("b", "t", 2)]:
        G.add_edge(u, v, flow=f)
    graphs.append(G)
    for G in graphs:
        model = fp.MinErrorFlow(G, flow_attr="flow", weight_type=int, error_norm="l2", solver_options=options)
        model.solve()
        assert model.is_solved()
        x = corrected(model, G)
        assert all(isinstance(value, int) for value in x.values())
        assert_is_flow(G, x)
        expected = brute_force_integer_flow(G, max_weight=6)
        assert abs(model.get_objective_value() - expected) < TOL
        assert abs(model.get_solution()["objective_value"] - expected) < TOL


@pytest.mark.parametrize("seed", [1, 2, 3, 5, 8])
def test_l2_integer_window_growth(seed, monkeypatch):
    # The adaptive window (starting at half-width 1) gives the same optimum as the full proximity window
    G = random_dag(seed, n=8, max_flow=40)
    results = []
    for initial in (1, 10 ** 6):
        monkeypatch.setattr(fp.MinErrorFlow, "l2_initial_window", initial)
        model = fp.MinErrorFlow(G, flow_attr="flow", weight_type=int, error_norm="l2")
        model.solve()
        assert model.is_solved()
        assert_is_flow(G, corrected(model, G))
        results.append(model.get_objective_value())
        windows = model.solve_statistics["l2_windows"]
        assert windows == sorted(windows) and windows[-1] <= G.number_of_edges()
    assert abs(results[0] - results[1]) < TOL
    continuous = fp.MinErrorFlow(G, flow_attr="flow", error_norm="l2")
    continuous.solve()
    assert continuous.get_objective_value() <= results[0] + TOL


def test_l2_normalized_is_the_frank_wolfe_relaxation():
    # min_{x unit flow, tau >= 0} ||x - tau r||^2, then rescaled by alpha = <x, r> / ||x||^2
    for G in (doc_dag(), tiny_dag(), random_dag(4)):
        model = fp.MinErrorFlow(G, flow_attr="flow", error_norm="l2_normalized")
        model.solve()
        assert model.is_solved()
        y = corrected(model, G)
        assert_is_flow(G, y)
        r = {e: G.edges[e]["flow"] for e in G.edges()}
        # alpha is the best scaling of the returned flow
        assert abs(sum((y[e] - r[e]) * y[e] for e in G.edges())) < 1e-4 * max(1.0, sum(r.values()))
        # it is a flow, so its error is at least the L2 projection error
        l2 = fp.MinErrorFlow(G, flow_attr="flow", error_norm="l2")
        l2.solve()
        assert squared_error(G, y) >= l2.get_objective_value() - TOL
        # optimality of the relaxation: no unit flow x (here: the path indicators and the unit-scaled L2 projection)
        # has a smaller normalized error min_tau ||x - tau r||^2 = ||x||^2 - <x, r>^2 / ||r||^2
        def normalized(x):
            return sum(v * v for v in x.values()) - sum(x[e] * r[e] for e in G.edges()) ** 2 / sum(v * v for v in r.values())
        source = next(v for v in G.nodes() if G.in_degree(v) == 0)
        value = sum(y[e] for e in G.out_edges(source))
        x_star = {e: y[e] / value for e in G.edges()}
        candidates = [{e: (1.0 if e in path_edges(p) else 0.0) for e in G.edges()} for p in st_paths(G)]
        xq = corrected(l2, G)
        value_q = sum(xq[e] for e in G.out_edges(source))
        if value_q > 0:
            candidates.append({e: xq[e] / value_q for e in G.edges()})
        assert abs(model.get_solution()["objective_value"] - normalized(x_star)) < 1e-4
        for x in candidates:
            assert normalized(x_star) <= normalized(x) + 1e-6
    with pytest.raises(ValueError):
        fp.MinErrorFlow(doc_dag(), flow_attr="flow", error_norm="l2_normalized", weight_type=int)


def test_l2_cyclic_graph():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 5), ("a", "b", 9), ("b", "a", 4), ("b", "t", 5), ("s", "c", 3), ("c", "t", 2)]:
        G.add_edge(u, v, flow=f)
    model = fp.MinErrorFlow(G, flow_attr="flow", error_norm="l2")
    model.solve()
    assert model.is_solved()
    x = corrected(model, G)
    assert_is_flow(G, x)
    # s -> a -> b -> t is the only way through a and b (plus the cycle a-b-a): the squared error is small but positive
    assert 0 < model.get_objective_value() < 10


# --------------------------------------------------------------------------------------
# SparsestLeastSquares
# --------------------------------------------------------------------------------------

def brute_force_min_error(G, k, max_weight, subpath_constraints=()):
    """Minimum over k paths and integer weights in [0, max_weight] of the squared error (the covering paths of the
    subpath constraints have weight >= 1)."""
    paths = st_paths(G)
    incidence = [path_edges(p) for p in paths]
    flows = {e: G.edges[e]["flow"] for e in G.edges()}
    best = math.inf
    for combo in itertools.combinations_with_replacement(range(len(paths)), k):
        for weights in itertools.product(range(max_weight + 1), repeat=k):
            if subpath_constraints and not all(
                    any(set(c) <= incidence[i] and w >= 1 for i, w in zip(combo, weights)) for c in subpath_constraints):
                continue
            obj = 0
            for e, f in flows.items():
                obj += (f - sum(w for i, w in zip(combo, weights) if e in incidence[i])) ** 2
                if obj >= best:
                    break
            best = min(best, obj)
    return best


@pytest.fixture(scope="module")
def tiny_brute_force():
    G = tiny_dag()
    return {k: brute_force_min_error(G, k, max_weight=7) for k in (1, 2, 3)}


def sparsest(G, solver, **kwargs):
    options = GUROBI if solver == "gurobi" else HIGHS
    extra = {} if solver == "gurobi" else {"least_squares_breakpoints": "integer"}
    model = fp.SparsestLeastSquares(G, flow_attr="flow", weight_type=int, solver_options=options, **extra, **kwargs)
    model.solve()
    return model


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_sparsest_vs_brute_force(solver, tiny_brute_force, request):
    if solver == "gurobi":
        request.getfixturevalue("gurobi")
    G = tiny_dag()
    bf = tiny_brute_force
    for budget in [bf[3], (bf[2] + bf[3]) / 2, bf[2], (bf[1] + bf[2]) / 2, bf[1], bf[1] + 5]:
        expected_k = min(k for k in bf if bf[k] <= budget + 1e-9)
        model = sparsest(G, solver, objective_budget=budget)
        assert model.is_solved()
        assert model.solve_statistics["num_paths"] == expected_k
        assert model.solve_statistics["budget_satisfied"]
        assert abs(model.get_objective_value() - bf[expected_k]) < TOL
        assert model.is_valid_solution()
        # Stopping at the first decomposition within the budget: same k, objective within the budget
        first = sparsest(G, solver, objective_budget=budget, optimize_fit=False)
        assert first.is_solved()
        assert first.solve_statistics["num_paths"] == expected_k
        assert first.get_objective_value() <= budget + 1e-6


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_sparsest_highs_pwl_respects_the_budget_on_the_approximation(seed):
    # With the default (geometric) breakpoints, the budget applies to the piecewise-linear objective of every k tried
    G = random_dag(seed, n=7, max_flow=30)
    lower = fp.MinErrorFlow(G, flow_attr="flow", error_norm="l2")
    lower.solve()
    budget = 1.2 * lower.get_objective_value() + 20
    model = fp.SparsestLeastSquares(G, flow_attr="flow", weight_type=int, objective_budget=budget)
    model.solve()
    assert model.is_solved()
    assert model.model.solve_statistics["pwl_objective_value"] <= budget * (1 + 1e-6)
    for k in range(1, model.solve_statistics["num_paths"]):
        smaller = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int)
        smaller.solve()
        assert smaller.solve_statistics["pwl_objective_value"] > budget * (1 - 1e-6)


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_sparsest_default_budget_is_integer_optimum(solver, request):
    if solver == "gurobi":
        request.getfixturevalue("gurobi")
    G = diamond()
    model = sparsest(G, solver)
    assert model.is_solved()
    stats = model.solve_statistics
    L_int = brute_force_integer_flow(G, max_weight=6)
    assert abs(stats["L_star_int"] - L_int) < TOL
    assert stats["L_star"] <= stats["L_star_int"] + TOL
    assert abs(stats["objective_budget"] - L_int) < TOL
    bf = {k: brute_force_min_error(G, k, max_weight=6) for k in (1, 2, 3)}
    expected_k = min(k for k in bf if bf[k] <= L_int + 1e-9)
    assert stats["num_paths"] == expected_k
    assert abs(model.get_objective_value() - L_int) < TOL
    # relative slack: a larger budget never needs more paths
    relaxed = sparsest(G, solver, epsilon_rel=1.0)
    assert relaxed.solve_statistics["num_paths"] <= expected_k
    assert relaxed.get_objective_value() <= relaxed.solve_statistics["objective_budget"] + TOL


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_sparsest_with_subpath_constraints(solver, request):
    if solver == "gurobi":
        request.getfixturevalue("gurobi")
    G = tiny_dag()
    constraints = [[("a", "d"), ("d", "t")]]
    bf = {k: brute_force_min_error(G, k, max_weight=7, subpath_constraints=constraints) for k in (1, 2, 3)}
    for budget in [bf[2], bf[3]]:
        expected_k = min(k for k in bf if bf[k] <= budget + 1e-9)
        model = sparsest(G, solver, objective_budget=budget, subpath_constraints=constraints)
        assert model.is_solved()
        assert model.solve_statistics["num_paths"] == expected_k
        assert abs(model.get_objective_value() - bf[expected_k]) < TOL
        paths = model.get_solution()["paths"]
        assert any(set(constraints[0]) <= path_edges(p) for p in paths)


def test_sparsest_float_weights_gurobi(gurobi):
    # With float weights, the budget L* is attained (every flow is a sum of at most |E| - |V| + 2 paths)
    G = doc_dag()
    model = fp.SparsestLeastSquares(G, flow_attr="flow", solver_options=GUROBI)
    model.solve()
    assert model.is_solved()
    assert abs(model.solve_statistics["L_star"] - 0.875) < TOL
    assert model.get_objective_value() <= 0.875 + 1e-4
    assert model.solve_statistics["num_paths"] == 4
    loose = fp.SparsestLeastSquares(G, flow_attr="flow", epsilon_rel=0.5, solver_options=GUROBI)
    loose.solve()
    assert loose.solve_statistics["num_paths"] == 3


def test_sparsest_invalid_arguments():
    G = tiny_dag()
    with pytest.raises(ValueError):
        fp.SparsestLeastSquares(G, flow_attr="flow", k=2)
    with pytest.raises(ValueError):
        fp.SparsestLeastSquares(G, flow_attr="flow", epsilon_rel=-1)
    H = G.copy()
    H.add_edge("t", "s", flow=1)
    with pytest.raises(ValueError):
        fp.SparsestLeastSquares(H, flow_attr="flow")

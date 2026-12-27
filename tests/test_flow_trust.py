"""
Tests of the flow trust (flowpaths/utils/flowtrust.py): the nearest flow, the trusted edges and the intervals are
compared with brute force on small graphs, and the options of the error models with the models without them.
"""

import itertools
import math
import random
import time
from collections import defaultdict
from fractions import Fraction

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import flowtrust

try:
    import gurobipy
    gurobipy.Env(params={"OutputFlag": 0}).dispose()
    SOLVERS = ["highs", "gurobi"]
except Exception:
    SOLVERS = ["highs"]

PLAIN = {
    "optimize_with_objective_bound_trusted_edges": False, "optimize_with_given_weights_safety": False,
    "optimize_with_smallk_loss_dp": False, "optimize_with_exact_flow_certificate": False, "optimize_with_sparse_upper_bound": False,
}
TRUST = {**PLAIN, "optimize_with_objective_bound_trusted_edges": True, "optimize_with_flow_trusted_edges": True,
         "optimize_with_flow_intervals": False, "optimize_with_flow_trusted_paths": False,
         "optimize_with_nearest_flow_certificate": False}
CONFIGURATIONS = {
    "trust": TRUST,
    "intervals": {**TRUST, "optimize_with_flow_intervals": True},
    "safe_paths": {**TRUST, "optimize_with_flow_trusted_paths": True},
    "certificate": {**TRUST, "optimize_with_nearest_flow_certificate": True, "optimize_with_flow_intervals": True},
    "given_weights_safety": {**TRUST, "optimize_with_flow_intervals": True, "optimize_with_given_weights_safety": True,
                             "optimize_with_flow_trusted_paths": True, "given_weights_safety_min_size": 0, "given_weights_safety_deferral_time": 0},
    "default": {},
}


def small_network(r, cyclic: bool):
    """A few edges between s, t and two or three nodes, all on s-t walks."""
    nodes = ["a", "b", "c"][:r.randint(2, 3)]
    edges = [("s", "a"), (nodes[-1], "t")] + list(zip(nodes, nodes[1:]))
    others = [("a", "t"), ("s", nodes[-1]), ("a", nodes[-1])] + ([(nodes[-1], "a"), ("a", "a")] if cyclic else [])
    return (edges + [e for e in others if e not in edges and r.random() < 0.6])[:6]


def all_flows(edges, largest: int):
    """All integral flows with values up to `largest`."""
    for values in itertools.product(range(largest + 1), repeat=len(edges)):
        balance = defaultdict(int)
        for (u, v), x in zip(edges, values):
            balance[u] -= x
            balance[v] += x
        if all(balance[v] == 0 for v in balance if v not in ("s", "t")):
            yield dict(zip(edges, values))


@pytest.mark.parametrize("kind", ["absolute", "tangents", "squares"])
@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("lp_start", [False, True])
def test_brute_force_over_integral_flows(kind, cyclic, lp_start, monkeypatch):
    monkeypatch.setattr(flowtrust, "LP_START_MIN_SEGMENTS", 0 if lp_start else 10 ** 9)
    r = random.Random(f"{kind}{cyclic}")
    largest = 4
    checked = defaultdict(int)
    for _ in range(12):
        edges = small_network(r, cyclic)
        counted = [e for e in edges if r.random() < 0.8] or edges[:1]
        fractional = kind != "squares" and r.random() < 0.4
        flows = {e: r.randint(0, 2) + (0.5 if fractional else 0) for e in counted}
        factors = {e: r.choice([1, 1, 0.5, 0.3]) for e in counted}
        costs, true_cost = {}, {}
        for e in counted:
            f, c = Fraction(flows[e]), Fraction(factors[e])
            if kind == "absolute":
                costs[e] = flowtrust.absolute_error(flows[e], factors[e])
                true_cost[e] = lambda x, f=f, c=c: c * abs(f - x)
            elif kind == "tangents":
                residuals = [flows[e], 1, -2]
                costs[e] = flowtrust.tangent_model_of_square(flows[e], factors[e], residuals)
                true_cost[e] = lambda x, f=f, c=c, R=residuals: c * max([0] + [2 * Fraction(a) * (f - x) - Fraction(a) ** 2 for a in R])
            else:
                # exact at all integers up to 5: every chord is there
                costs[e] = flowtrust.square_at_integers(flows[e], factors[e], range(largest + 2), 1.5, 8)
                true_cost[e] = lambda x, f=f, c=c: c * (f - x) ** 2
        candidates = [(sum(true_cost[e](x[e]) for e in counted), x) for x in all_flows(edges, largest)]
        best = min(cost for cost, _ in candidates)
        analysis = flowtrust.FlowTrust(edges, "s", "t", costs, True, 60)
        assert analysis.network.lower_bound() <= best
        if max(analysis.flow_value(e) for e in edges) > largest:
            continue        # not enumerated
        assert analysis.network.lower_bound() == best
        upper_bound = float(best) + r.choice([0, 0.5, 1]) + 1e-9
        near = [x for cost, x in candidates if cost <= upper_bound]
        trusted = analysis.trusted_edges(upper_bound, 60)
        intervals = analysis.intervals(upper_bound, 60)
        # (some flow in F(U) has a value above `largest`: only the inclusions can be checked)
        complete = max(max(x.values()) for x in near) < largest
        for e in edges:
            low, high = min(x[e] for x in near), max(x[e] for x in near)
            assert intervals[e][0] <= low and (intervals[e][1] is None or intervals[e][1] >= high)
            assert e not in trusted or low > 0
            if complete:
                assert intervals[e] == (low, high) and (e in trusted) == (low > 0)
        checked["complete"] += complete
        checked["trusted"] += len(trusted)
    assert checked["trusted"] > 0 and checked["complete"] > 2


def test_safe_paths_against_brute_force():
    r = random.Random(5)
    largest = 4
    safe = unsafe = 0
    for _ in range(80):
        edges = [("s", "a"), ("a", "b"), ("b", "c"), ("c", "t")] + r.sample([("s", "b"), ("a", "c"), ("b", "t"), ("a", "t"), ("s", "c")], 2)
        flows = {e: r.randint(0, 3) for e in edges if r.random() < 0.9}
        costs = {e: flowtrust.absolute_error(f) for e, f in flows.items()}
        analysis = flowtrust.FlowTrust(edges, "s", "t", costs, True, 60)
        if max(analysis.flow_value(e) for e in edges) >= largest:
            continue
        upper_bound = float(analysis.network.lower_bound()) + r.choice([0, 1, 2])
        trusted = analysis.trusted_edges(upper_bound, 60)
        found = analysis.safe_paths(upper_bound, trusted, 60)
        near = [x for x in all_flows(edges, largest) if sum(abs(f - x[e]) for e, f in flows.items()) <= upper_bound]
        if max(max(x.values()) for x in near) == largest:
            continue        # not all flows are enumerated
        out = defaultdict(list)
        for e in edges:
            out[e[0]].append(e)

        def is_safe(path):
            return all(x[path[0]] - sum(x[e] for a, b in zip(path, path[1:]) for e in out[a[1]] if e != b) > 0 for x in near)

        assert all(is_safe(path) for path in found)
        paths = [p for p in ([("s", "a"), ("a", "b"), ("b", "c"), ("c", "t")][i:j] for i in range(4) for j in range(i + 2, 5))]
        for path in paths:
            contained = any(path == other[i:i + len(path)] for other in found for i in range(len(other)))
            # (a path of one arc of the network is not reported: its edges are trusted)
            if is_safe(path) and len({analysis.network.arc_of_edge[e] for e in path}) > 1:
                assert contained
                safe += 1
            elif not is_safe(path):
                unsafe += 1
    assert safe > 20 and unsafe > 20


def test_square_functions_are_lower_bounds():
    r = random.Random(3)
    for _ in range(40):
        f, c, ratio = r.randint(0, 60), r.choice([1, 0.3]), r.choice([1.1, 1.5, 2])
        function = flowtrust.square_at_integers(f, c, [f, r.randint(0, 80)], ratio, 80)
        for x in range(120):
            assert flowtrust.evaluate(function, x) <= Fraction(c) * (f - x) ** 2
        assert flowtrust.evaluate(function, 0) == Fraction(c) * f * f
        g = f + r.random()
        function = flowtrust.square_with_tangents(g, c, [g, r.uniform(0, 80)], ratio, 80)
        for x in range(0, 960, 7):
            assert flowtrust.evaluate(function, Fraction(x, 8)) <= Fraction(c) * (Fraction(g) - Fraction(x, 8)) ** 2
        for breakpoints, slopes in [function[1:]]:
            assert all(a < b for a, b in zip([0] + breakpoints, breakpoints)) and all(a < b for a, b in zip(slopes, slopes[1:]))


def test_no_trust_by_rounding():
    # The flow without (a, b) costs exactly 0.1 + 0.2, whose floating-point value is above the float 0.3: with U = 0.1 + 0.2 the
    # edge is not trusted, and with the next smaller float it is
    edges = [("s", "a"), ("a", "b"), ("b", "t"), ("a", "t")]
    costs = {("a", "b"): flowtrust.absolute_error(0.1), ("b", "t"): flowtrust.absolute_error(0.2)}
    exact = Fraction(0.1) + Fraction(0.2)
    analysis = flowtrust.FlowTrust(edges, "s", "t", costs, False, 60)
    assert ("a", "b") not in analysis.trusted_edges(math.nextafter(float(exact), 1), 60)
    below = float(exact) if Fraction(float(exact)) < exact else math.nextafter(float(exact), 0)
    assert ("a", "b") in analysis.trusted_edges(below, 60)


def test_deadline_and_invalid_upper_bound():
    edges = [("s", "a"), ("a", "b"), ("b", "t"), ("a", "t")]
    costs = {("s", "a"): flowtrust.absolute_error(5), ("a", "b"): flowtrust.absolute_error(9), ("a", "t"): flowtrust.absolute_error(1)}
    with pytest.raises(flowtrust.OutOfTime):
        flowtrust.FlowTrust(edges, "s", "t", costs, True, -1)
    analysis = flowtrust.FlowTrust(edges, "s", "t", costs, True, 60)
    assert analysis.network.lower_bound() == 5
    assert ("a", "b") in analysis.trusted_edges(6, 60)
    # an upper bound smaller than the nearest flow is not an upper bound on an optimum
    assert analysis.trusted_edges(4, 60) == set() and analysis.intervals(4, 60) == {}
    fresh = flowtrust.FlowTrust(edges, "s", "t", costs, True, 60)
    assert fresh.trusted_edges(6, -1) == set() and not fresh.complete
    assert fresh.intervals(6, -1)[("a", "b")] == (0, None)


# ------------------------------------------------------------------ the models
def random_instance(r, cyclic: bool):
    inner = [str(i) for i in range(r.randint(3, 6))]
    G = nx.DiGraph()
    largest = r.choice([3, 6, 30])
    for _ in range(r.randint(2, 4)):
        path = ["s"] + sorted(r.sample(inner, r.randint(1, 3)), key=int) + ["t"]
        if cyclic and r.random() < 0.6:
            i = r.randrange(1, len(path) - 1)
            other = r.choice([v for v in inner if v != path[i]])
            path = path[:i + 1] + [other] + path[i:]
        weight = r.randint(1, largest)
        for u, v in zip(path, path[1:]):
            G.add_edge(u, v, flow=(G.edges[u, v]["flow"] if G.has_edge(u, v) else 0) + weight)
    fractional = r.random() < 0.25
    for u, v in G.edges:
        noise = round(r.uniform(-2, 2), 2) if fractional else r.randint(-2, 2)
        G.edges[u, v]["flow"] = max(0, G.edges[u, v]["flow"] + noise)
    arguments = {"k": r.randint(1, 3), "weight_type": r.choice([int, int, float])}
    edges = list(G.edges)
    inner = [v for v in G if v not in ("s", "t")]
    if r.random() < 0.3:
        arguments["elements_to_ignore"] = r.sample(edges, 1)
    if r.random() < 0.3:
        arguments["error_scaling"] = {e: r.choice([0, 0.5, 0.25]) for e in r.sample(edges, 2)}
    if r.random() < 0.3:
        path = nx.shortest_path(G, "s", "t")
        arguments["subset_constraints" if cyclic else "subpath_constraints"] = [list(zip(path, path[1:]))[:2]]
    if r.random() < 0.3:
        arguments["additional_starts"], arguments["additional_ends"] = [r.choice(inner)], [r.choice(inner)]
    if r.random() < 0.3:
        missing = [(u, v) for u in inner for v in inner if int(u) < int(v) and not G.has_edge(u, v)]
        if missing:
            arguments["additional_edges"] = [r.choice(missing)]
            arguments["additional_edges_lambda"] = r.choice([0, 1, 3])
    return G, arguments


def solve(cls, G, solver, options, **arguments):
    model = cls(G, flow_attr="flow", solver_options={"external_solver": solver, "threads": 1, "time_limit": 60},
                optimization_options=dict(options), **arguments)
    model.solve()
    return model


def test_certificate_of_the_approximation_is_about_the_squares():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 20), ("a", "b", 13), ("a", "c", 4), ("b", "t", 13), ("c", "t", 4)]:
        G.add_edge(u, v, flow=f)
    options = {**TRUST, "optimize_with_nearest_flow_certificate": True, "optimize_with_sparse_upper_bound": True}
    model = solve(fp.kLeastSquares, G, "highs", options, k=2, weight_type=int)
    stats = model.solve_statistics
    assert stats["nearest_flow_certificate"] is True and stats["approximate"] is False
    assert "pwl_objective_value" not in stats and stats["true_objective_value"] == model.get_objective_value()
    # brute force over the weights of the two paths
    assert model.get_objective_value() == min(
        (20 - x - y) ** 2 + 2 * (13 - x) ** 2 + 2 * (4 - y) ** 2 for x in range(25) for y in range(25))


def solver_objective(model):
    """The optimum of the model that was solved (with the tangents, for the least squares with HiGHS)."""
    return model.solver.get_objective_value()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kLeastSquares, fp.kLeastAbsErrorsCycles, fp.kLeastSquaresCycles])
def test_same_optimum_with_all_option_families(cls, solver):
    cyclic = cls.__name__.endswith("Cycles")
    checked = 0
    for seed in range(6 if cyclic else 20):
        r = random.Random(seed)
        G, arguments = random_instance(r, cyclic)
        reference = solve(cls, G, solver, PLAIN, **arguments)
        if not reference.is_solved():
            continue
        objective, optimum = reference.get_objective_value(), solver_objective(reference)
        if seed % 4 == 0:
            # (the breakpoints of the tangents depend on the given bound, thus also the optimum of the approximation)
            arguments["objective_upper_bound"] = objective * 1.01 + 0.01
            reference = solve(cls, G, solver, PLAIN, **arguments)
            objective, optimum = reference.get_objective_value(), solver_objective(reference)
        tolerance = 1e-4 * max(1, objective)
        for name, options in CONFIGURATIONS.items():
            model = solve(cls, G, solver, options, **arguments)
            assert model.is_solved() and model.is_valid_solution(), (seed, name)
            stats = model.solve_statistics
            checked += stats.get("flow_trusted_edges") or 0
            if stats.get("approximate") and name != "default":
                assert solver_objective(model) == pytest.approx(optimum, abs=tolerance), (seed, name)
            elif stats.get("approximate") is None or solver == "gurobi":
                assert model.get_objective_value() == pytest.approx(objective, abs=tolerance), (seed, name)
            elif stats.get("approximate") is False:
                # a certificate proved the solution optimal for the squares
                assert model.get_objective_value() <= objective + tolerance, (seed, name)
    assert checked > 0


@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kLeastSquares])
@pytest.mark.parametrize("solver", SOLVERS)
def test_trusted_edges_by_solving_without_them(cls, solver):
    """
    Every trusted edge: ignoring it and forbidding it (error scaling 0 for the edge, and its flow value paid) costs more than U. The
    optimum without e is computed on the graph without e, whose other edges that are on no source-to-sink path stay uncovered.
    """
    squares = cls is fp.kLeastSquares
    if squares and solver == "highs":
        pytest.skip("the approximation is checked by its optimum in test_same_optimum_with_all_option_families")
    checked = 0
    for seed in range(100, 112):
        r = random.Random(seed)
        G, _ = random_instance(r, False)
        arguments = {"k": r.randint(1, 3), "weight_type": r.choice([int, float])}
        model = solve(cls, G, solver, {**TRUST, "optimize_with_flow_intervals": True}, **arguments)
        optimum = model.get_objective_value()
        assert optimum <= model.solve_statistics["objective_upper_bound"] + 1e-6
        explained = defaultdict(float)
        solution = model.get_solution()
        for path, weight in zip(solution["paths"], solution["weights"]):
            for e in zip(path, path[1:]):
                explained[e] += weight
        for e in G.edges:
            low, high = model.flow_intervals[e]
            assert low - 1e-4 <= explained[e] and (high is None or explained[e] <= high + 1e-4)
        for e in model.objective_bound_trusted_edges:
            H = G.copy()
            H.remove_edge(*e)
            keep = ({"s"} | nx.descendants(H, "s")) & ({"t"} | nx.ancestors(H, "t"))
            H = H.subgraph(keep).copy()
            lost = [G.edges[a]["flow"] for a in G.edges if not H.has_edge(*a)]
            paid = sum(f * f if squares else f for f in lost)
            if H.number_of_edges() > 0:
                paid += solve(cls, H, solver, PLAIN, **arguments).get_objective_value()
            assert paid > optimum + 1e-9
            checked += 1
    assert checked > 20


@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kLeastSquares])
def test_nearest_flow_certificate(cls):
    # The two heaviest paths explain the nearest flow
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 10), ("a", "b", 7), ("a", "c", 4), ("b", "t", 7), ("c", "t", 4)]:
        G.add_edge(u, v, flow=f)
    options = {**TRUST, "optimize_with_nearest_flow_certificate": True}
    model = solve(cls, G, "highs", options, k=2, weight_type=int)
    assert model.solve_statistics["nearest_flow_certificate"] is True
    assert "optimize_with_nearest_flow_certificate" in model.solve_statistics["optimizations_applied"]
    assert model.is_solved() and model.is_valid_solution() and model.get_objective_value() == 1
    reference = solve(cls, G, "highs", PLAIN, k=2, weight_type=int)
    assert reference.get_objective_value() == 1
    # one path is not enough: no certificate
    model = solve(cls, G, "highs", options, k=1, weight_type=int)
    assert model.solve_statistics["nearest_flow_certificate"] is False
    # a cutoff below the optimum: the model must stay without solution
    model = cls(G, flow_attr="flow", k=2, weight_type=int, optimization_options=options,
                solver_options={"external_solver": "highs", "objective_cutoff": 0.5})
    assert model.solve_statistics["nearest_flow_certificate"] is False


def test_multiplicities_of_the_walks():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 40), ("a", "b", 42), ("b", "a", 3), ("b", "t", 39), ("a", "c", 1), ("c", "a", 1)]:
        G.add_edge(u, v, flow=f)
    options = {**TRUST, "optimize_with_flow_intervals": True}
    results = {}
    for name, options in {"off": PLAIN, "on": options}.items():
        for case, arguments in {"int": {}, "float": {"weight_type": float}, "given": {"trusted_edges_for_safety": [("a", "c")]},
                                "constraint": {"subset_constraints": [[("a", "c")]]}}.items():
            results[name, case] = solve(fp.kLeastAbsErrorsCycles, G, "highs", options, **{"k": 2, "weight_type": int, **arguments})
            assert results[name, case].is_solved() and results[name, case].is_valid_solution()
    for case in ("int", "float", "given", "constraint"):
        assert results["on", case].get_objective_value() == pytest.approx(results["off", case].get_objective_value(), abs=1e-4)
    # a walk of weight 0 can cover the trusted edges given by the user, and with float weights the weights can be below 1
    assert results["on", "int"].edge_upper_bounds["b", "a"] < results["off", "int"].edge_upper_bounds["b", "a"]
    for case in ("float", "given"):
        for edge in G.edges:
            assert results["on", case].edge_upper_bounds[edge] == results["off", case].edge_upper_bounds[edge]


def test_unsupported_options_and_statistics():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 9), ("a", "b", 5), ("a", "t", 5), ("b", "t", 4)]:
        G.add_edge(u, v, flow=f)
    model = solve(fp.kLeastAbsErrors, G, "highs", TRUST, k=2, weight_type=int)
    assert model.solve_statistics["flow_trusted_edges"] > 0
    assert model.solve_statistics["nearest_flow_objective"] <= model.get_objective_value()
    given = solve(fp.kLeastAbsErrors, G, "highs", {}, k=2, weight_type=int, solution_weights_superset=[4, 5])
    assert given.solve_statistics.get("flow_trusted_edges") is None and given.is_solved()
    for name in ("optimize_with_flow_trusted_edges", "optimize_with_flow_intervals",
                 "optimize_with_flow_trusted_paths", "optimize_with_nearest_flow_certificate", "flow_trust_time_limit"):
        with pytest.raises(ValueError):
            solve(fp.kLeastAbsErrors, G, "highs", {**TRUST, name: "yes"}, k=2, weight_type=int)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cls", [fp.kLeastAbsErrorsCycles, fp.kLeastSquaresCycles])
def test_defaults_in_graphs_with_cycles(cls, solver):
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 40), ("a", "b", 42), ("b", "a", 3), ("b", "t", 39)]:
        G.add_edge(u, v, flow=f)
    default = solve(cls, G, solver, {}, k=2, weight_type=int)
    assert default.optimize_with_flow_trusted_edges is True and default.optimize_with_flow_intervals is True
    assert default.solve_statistics["flow_trusted_edges"] > 0
    off = solve(cls, G, solver, {"optimize_with_flow_trusted_edges": False, "optimize_with_flow_intervals": False}, k=2, weight_type=int)
    assert not off.solve_statistics.get("flow_trusted_edges")
    assert off.get_objective_value() == pytest.approx(default.get_objective_value(), abs=1e-6)


@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kLeastSquares])
def test_node_weights_and_num_paths(cls):
    G = nx.DiGraph()
    for v, f in [("a", 12), ("b", 7), ("c", 4), ("d", 11), ("e", 2)]:
        G.add_node(v, flow=f)
    G.add_edges_from([("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"), ("d", "e")])
    objectives = [solve(cls, G, "highs", options, k=2, weight_type=int, flow_attr_origin="node").get_objective_value()
                  for options in (PLAIN, CONFIGURATIONS["certificate"], {})]
    assert objectives[1] <= objectives[0] and objectives[2] <= objectives[0]
    H = nx.DiGraph()
    for u, v, f in [("s", "a", 9), ("a", "b", 5), ("a", "t", 5), ("b", "t", 4), ("s", "b", 3)]:
        H.add_edge(u, v, flow=f)
    results = []
    for options in (PLAIN, CONFIGURATIONS["certificate"]):
        loop = fp.NumPathsOptimization(model_type=cls, stop_on_first_feasible=False, stop_on_delta_abs=0.1, max_num_paths=4,
                                       G=H, flow_attr="flow", weight_type=int, optimization_options=options, solver_options={"threads": 1})
        loop.solve()
        results.append(loop.get_objective_value())
    assert results[1] == pytest.approx(results[0], abs=1e-6)

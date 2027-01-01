"""The local search for the upper bound of kLeastAbsErrors and kLeastSquares (option optimize_with_loss_local_search)."""
import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import losslocalsearch

from test_cpsat_backend import GUROBI_OK

SOLVERS = ["highs", "cpsat"]


def random_dag(seed, n=9, p=0.4, num_paths=5, noise=3, real=False):
    rng = random.Random(seed)
    G = nx.DiGraph()
    for v in range(n - 1):
        G.add_edge(v, v + 1, flow=0)
    for u, v in itertools.combinations(range(n), 2):
        if v > u + 1 and rng.random() < p:
            G.add_edge(u, v, flow=0)
    for _ in range(num_paths):
        w, v = rng.randint(1, 30), 0
        while v != n - 1:
            u = rng.choice(list(G.successors(v)))
            G[v][u]["flow"] += w
            v = u
    for u, v in G.edges:
        G[u][v]["flow"] = max(0, G[u][v]["flow"] + (rng.uniform(-noise, noise) if real else rng.randint(-noise, noise)))
    return G


def cost(G, paths, weights, factors=None, power=1):
    explained = {e: 0 for e in G.edges}
    for path, weight in zip(paths, weights):
        for e in zip(path, path[1:]):
            explained[e] += weight
    return sum((factors or {}).get(e, 1) * abs(G.edges[e]["flow"] - explained[e]) ** power for e in G.edges)


def model(G, k, on, solver="cpsat", options=None, time_limit=60, cls=fp.kLeastAbsErrors, **kwargs):
    """The model on `G` with the nodes as strings."""
    options = {"optimize_with_smallk_loss_dp": False, "optimize_with_loss_local_search": on, **(options or {})}
    return cls(nx.relabel_nodes(G, str), "flow", k=k, optimization_options=options,
                              solver_options={"external_solver": solver, "time_limit": time_limit, "threads": 1}, **kwargs)


@pytest.mark.parametrize("seed", range(6))
def test_best_path_is_optimal(seed):
    """One path: the search is exact (all paths, all weights)."""
    G = random_dag(seed, n=7)
    terms = {e: (G.edges[e]["flow"], 1 + (i + seed) % 3) for i, e in enumerate(G.edges)}
    factors = {e: c for e, (_, c) in terms.items()}
    search = losslocalsearch.LossLocalSearch(G, 0, 6, terms)
    value, paths, weights = search.run(1, 0.05)
    best = min(cost(G, [path], [w], factors) for path in nx.all_simple_paths(G, 0, 6) for w in range(0, 200))
    assert value == best == cost(G, paths, weights, factors)


@pytest.mark.parametrize("integer", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_best_path_for_squares(seed, integer):
    """One path, squares: no better weight for the path, no better path for the weight."""
    G = random_dag(seed, n=7, real=not integer)
    terms = {e: (G.edges[e]["flow"], 1 + (i + seed) % 3) for i, e in enumerate(G.edges)}
    factors = {e: c for e, (_, c) in terms.items()}
    search = losslocalsearch.LossLocalSearch(G, 0, 6, terms, integer=integer, squared=True)
    value, [path], [weight] = search.run(1, 0.05)
    assert value == pytest.approx(cost(G, [path], [weight], factors, 2))
    others = [cost(G, [p], [weight], factors, 2) for p in nx.all_simple_paths(G, 0, 6)]
    others += [cost(G, [path], [weight + d], factors, 2) for d in ((-1, 1) if integer else (-0.01, 0.01))]
    assert value <= min(others) + 1e-6


@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_search_solutions(seed, real, squared):
    G = random_dag(seed, n=12, real=real)
    terms = {e: (G.edges[e]["flow"], 1) for e in G.edges}
    search = losslocalsearch.LossLocalSearch(G, 0, 11, terms, integer=not real, squared=squared)
    start = ([list(range(12))], [3])
    value, paths, weights = search.run(4, 0.2, start)
    assert len(paths) == len(weights) == 4
    assert all(path[0] == 0 and path[-1] == 11 and all(G.has_edge(*e) for e in zip(path, path[1:])) for path in paths)
    assert all(w >= 0 for w in weights) and (real or all(isinstance(w, int) for w in weights))
    assert value == pytest.approx(cost(G, paths, weights, power=1 + squared))
    assert value <= cost(G, *start, power=1 + squared)


@pytest.mark.parametrize("move", ["_transfer_weight", "_exchange_segment"])
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("real", [False, True])
def test_moves_of_two_paths(move, real, squared):
    """The change that a move returns is the change of the cost, and no transfer / exchange is better."""
    rng, power = random.Random(7), 1 + squared
    num_improved = 0
    for seed in range(60):
        G = random_dag(seed, n=8, real=real)
        terms = {e: (G.edges[e]["flow"], rng.choice((1, 1, 2, 0))) for e in G.edges}
        max_weight = rng.choice((25, 10 ** 6))
        search = losslocalsearch.LossLocalSearch(G, 0, 7, terms, max_weight=max_weight, integer=not real, squared=squared)
        factors = {e: c for e, (_, c) in terms.items()}
        paths = rng.sample(list(nx.all_simple_paths(G, 0, 7)), 2)
        weights = [rng.randint(0, 25) for _ in paths]
        solution = [(w, [search.position[e] for e in zip(p, p[1:])]) for p, w in zip(paths, weights)]
        residual = search._residual(solution)
        before = cost(G, paths, weights, factors, power)
        change = getattr(search, move)(solution, 0, 1, residual)
        new_paths = [[0] + [search.edges[e][1] for e in p] for _, p in solution]
        new_weights = [w for w, _ in solution]
        assert all(G.has_edge(*e) for p in new_paths for e in zip(p, p[1:])) and all(p[-1] == 7 for p in new_paths)
        assert all(0 <= w <= max_weight for w in new_weights) and sum(new_weights) == pytest.approx(sum(weights))
        assert search.cost(residual) == pytest.approx(before + change) == pytest.approx(cost(G, new_paths, new_weights, factors, power))
        num_improved += change < 0
        if move == "_transfer_weight":
            others = [cost(G, paths, [weights[0] + d, weights[1] - d], factors, power) for d in range(-weights[0], weights[1] + 1)
                      if max(weights[0] + d, weights[1] - d) <= max_weight]
        else:
            p, q = paths
            common = [v for v in p if v in q]
            others = [cost(G, [p[:p.index(a)] + q[q.index(a):q.index(b)] + p[p.index(b):], q[:q.index(a)] + p[p.index(a):p.index(b)] + q[q.index(b):]], weights, factors, power)
                      for a, b in itertools.combinations(common, 2)]
        assert before + change <= min(others) * (1 + 1e-9) + 1e-6
    assert num_improved > 10


def test_target_and_max_weight():
    G = random_dag(1, n=12)
    terms = {e: (G.edges[e]["flow"], 1) for e in G.edges}
    search = losslocalsearch.LossLocalSearch(G, 0, 11, terms, max_weight=4)
    value, _, weights = search.run(3, 5, target=10 ** 9)
    assert search.kicks == 0 and max(weights) <= 4


@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("max_weight", [float("inf"), 12])
@pytest.mark.parametrize("seed", range(8))
def test_best_weights_for_squares(seed, max_weight, real):
    """All weights together: consistent residual, never worse, and optimal for real weights if no weight is at a bound."""
    G = random_dag(seed, n=9, real=real)
    terms = {e: (G.edges[e]["flow"], 1 + (i + seed) % 3) for i, e in enumerate(G.edges)}
    search = losslocalsearch.LossLocalSearch(G, 0, 8, terms, max_weight=max_weight, integer=not real, squared=True)
    rng = random.Random(seed)
    paths = rng.sample(list(nx.all_simple_paths(G, 0, 8)), 4)
    paths.append(paths[0])  # (a singular system)
    solution = [(rng.randint(0, 9), [search.position[e] for e in zip(p, p[1:])]) for p in paths]
    residual = search._residual(solution)
    before = search.cost(residual)
    change = search._refit(solution, residual)
    assert change <= 0 and search.cost(residual) == pytest.approx(before + change)
    assert residual == pytest.approx(search._residual(solution))
    assert all(0 <= w <= max_weight for w, _ in solution)
    if real and all(1e-6 < w < max_weight - 1e-6 for w, _ in solution):
        for _, path in solution:  # (the gradient)
            assert (search.factor[path] * residual[path]).sum() == pytest.approx(0, abs=1e-6)


def test_no_overflow_of_the_squares():
    G = random_dag(1, n=12)
    terms = {e: (G.edges[e]["flow"] * 10 ** 9, 1) for e in G.edges}
    assert losslocalsearch.LossLocalSearch(G, 0, 11, terms, squared=True).run(3, 0.1)[0] >= 0


# The local search starts at once (the first solve has almost no time)
AT_ONCE = {"loss_local_search_start_time": 1e-4, "loss_local_search_time_limit": 0.2}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("seed", range(5))
def test_same_optimum(seed, weight_type, solver):
    G = random_dag(seed)
    k = 3 + seed % 2
    ignore = [("3", "4")] if seed % 2 else []
    scaling = {("0", "1"): 0.5, ("1", "2"): 0} if seed % 3 == 0 else {}
    kwargs = dict(weight_type=weight_type, elements_to_ignore=ignore, error_scaling=scaling)
    off = model(G, k, False, solver, **kwargs)
    on = model(G, k, True, solver, AT_ONCE, **kwargs)
    assert off.solve() and on.solve()
    assert on.get_objective_value() == pytest.approx(off.get_objective_value(), abs=1e-3)
    assert on.is_valid_solution()
    # (without a decision: solved without an (M)ILP, by the certificate of the nearest flow)
    assert on.solve_statistics.get("loss_local_search_decision", "on") == "on"


@pytest.mark.parametrize("solver, weight_type, exact", [("highs", int, None), ("highs", float, None), ("cpsat", int, True)] + (
    [("gurobi", int, True), ("gurobi", float, True), ("gurobi", int, False)] if GUROBI_OK else []))
@pytest.mark.parametrize("seed", range(5))
def test_same_optimum_squares(seed, solver, weight_type, exact):
    G = random_dag(seed)
    kwargs = dict(weight_type=weight_type, exact=exact, elements_to_ignore=[("3", "4")] if seed % 2 else [],
                  error_scaling={("0", "1"): 0.5, ("1", "2"): 0} if seed % 3 == 0 and solver != "cpsat" else {}, cls=fp.kLeastSquares)
    off = model(G, 3, False, solver, **kwargs)
    on = model(G, 3, True, solver, AT_ONCE, **kwargs)
    assert off.solve() and on.solve() and on.is_valid_solution()
    if off.exact:
        assert on.get_objective_value() == pytest.approx(off.get_objective_value(), rel=1e-4, abs=1e-2)
    elif not (off.solve_statistics["nearest_flow_certificate"] or on.solve_statistics["nearest_flow_certificate"]):
        # the approximation is the same (its optimum can have different true objective values)
        assert on.solver.get_objective_value() == pytest.approx(off.solver.get_objective_value(), rel=1e-4, abs=1e-2)
    assert "search_error" not in on.solve_statistics.get("loss_local_search", {})


def rebuilt_model(**kwargs):
    for seed in range(20):
        G = random_dag(100 + seed, n=14, num_paths=8, noise=6)
        m = model(G, 5, True, options={**AT_ONCE, **kwargs})
        if m.solve() and m.solve_statistics.get("loss_local_search", {}).get("rebuilt"):
            return G, m
    pytest.fail("no instance reached the local search")


def test_statistics():
    G, m = rebuilt_model()
    phase = m.solve_statistics["loss_local_search"]
    assert phase["search_objective"] <= phase["search_start_objective"]
    assert "search_error" not in phase
    assert m.solve_statistics["objective_upper_bound"] == phase["search_objective"] >= m.get_objective_value() - 1e-6
    assert m.solve_statistics["given_weights_safety"].startswith("off")
    assert "given_weights_safety_deferral" not in m.solve_statistics


@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kLeastSquares])
def test_modes(cls):
    """With CP-SAT only on in the mode "extended", or if asked for; the given-weights safety is then off."""
    G = random_dag(103, n=14, num_paths=8, noise=6)
    for solver, mode, given in [("cpsat", "auto", None), ("cpsat", "auto", True), ("cpsat", "extended", None), ("cpsat", "extended", False), ("highs", "auto", None)]:
        expected = given is True or given is None and (solver, mode) != ("cpsat", "auto")
        m = model(G, 5, given, solver, {"mode": mode}, cls=cls, weight_type=int)
        assert m.optimize_with_loss_local_search is expected
        assert (m.solve_statistics["loss_local_search_decision"] == "on") is expected
        if cls is fp.kLeastAbsErrors or solver == "highs":  # (CP-SAT has no given-weights safety for squares)
            assert m.solve_statistics["given_weights_safety"].startswith("off: with the local search" if expected else "on")


@pytest.mark.parametrize("cls, solver, expected", [
    (fp.kLeastAbsErrors, "cpsat", 1), (fp.kLeastAbsErrors, "highs", 1), (fp.kLeastSquares, "cpsat", 2), (fp.kLeastSquares, "highs", 5),
    (fp.kLeastAbsErrors, "auto", 1), (fp.kLeastSquares, "auto", 2), (fp.kLeastSquares, None, 2)])
def test_start_time(cls, solver, expected):
    G = nx.relabel_nodes(random_dag(103, n=14, num_paths=8, noise=6), str)
    options = {} if solver is None else {"external_solver": solver}
    m = cls(G, "flow", k=5, weight_type=int, solver_options=options)  # ("auto" is CP-SAT)
    assert m.loss_local_search_start_time == expected
    m = cls(G, "flow", k=5, weight_type=float)  # (HiGHS)
    assert m.loss_local_search_start_time == (5 if cls is fp.kLeastSquares else 1)
    m = cls(G, "flow", k=5, weight_type=int, solver_options=options, optimization_options={"loss_local_search_start_time": 3})
    assert m.loss_local_search_start_time == 3


@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kLeastSquares])
@pytest.mark.parametrize("solver", SOLVERS + (["gurobi"] if GUROBI_OK else []))
def test_start_time_zero(cls, solver):
    G = random_dag(103, n=14, num_paths=8, noise=6)
    m = model(G, 5, True, solver, {"loss_local_search_start_time": 0}, cls=cls, weight_type=int)
    assert m.solve() and m.is_valid_solution() and "loss_local_search" in m.solve_statistics


def test_given_weights_safety_on_request():
    G, m = rebuilt_model(optimize_with_given_weights_safety=True, given_weights_safety_min_size=0)
    assert m.solve_statistics["given_weights_safety"].startswith("on")


def test_a_failure_of_the_search_is_harmless(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("test")
    monkeypatch.setattr(losslocalsearch.LossLocalSearch, "run", fail)
    G, m = rebuilt_model()
    assert m.solve_statistics["loss_local_search"]["search_error"] == "RuntimeError: test"
    off = model(G, 5, False)
    assert off.solve() and off.get_objective_value() == pytest.approx(m.get_objective_value(), abs=1e-3)


def test_input_changed_before_solve():
    """The rebuilt model uses the input of the constructor."""
    G = nx.relabel_nodes(random_dag(103, n=11, num_paths=6, noise=6), str)
    expected = model(G, 4, False)
    assert expected.solve()
    options = {"optimize_with_smallk_loss_dp": False, "optimize_with_loss_local_search": True, **AT_ONCE}
    m = fp.kLeastAbsErrors(G, "flow", k=4, optimization_options=options, solver_options={"external_solver": "cpsat", "threads": 1})
    for e in G.edges:
        G.edges[e]["flow"] = 1
    assert m.solve() and m.get_objective_value() == pytest.approx(expected.get_objective_value(), abs=1e-3)


@pytest.mark.parametrize("kwargs, reason", [
    (dict(subpath_constraints=[[("0", "1"), ("1", "2")]]), "on"),
    (dict(additional_starts=["3"]), "on"),
    (dict(trusted_edges_for_safety=[("0", "1")]), "off: trusted edges given by the user"),
    (dict(trusted_edges_for_safety=[]), "on"),
    (dict(solution_weights_superset=[1, 2, 3, 4]), "off: no use of an upper bound"),
])
def test_decision(kwargs, reason):
    G = random_dag(3, noise=6)
    m = model(G, 3, True, options=AT_ONCE, **kwargs)
    assert m.solve_statistics.get("loss_local_search_decision", reason).startswith(reason)
    assert m.solve()


@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kLeastSquares])
@pytest.mark.parametrize("seed", range(6))
def test_trusted_edges_of_the_user(seed, cls):
    """Edges that need not be in an optimal solution: the search must not return a solution without them that the model does not have."""
    G = random_dag(seed, noise=6)
    trusted = [tuple(map(str, e)) for e in random.Random(seed).sample(sorted(G.edges), 2)]
    results = []
    for on in (True, False):
        m = model(G, 2, on, options=AT_ONCE if on else None, cls=cls, trusted_edges_for_safety=trusted, weight_type=int)
        results.append((m.solve(), m.get_objective_value() if m.is_solved() else None))
    assert results[0] == results[1]


@pytest.mark.parametrize("options", [{"optimize_with_loss_local_search": 1}, {"loss_local_search_start_time": -1},
                                     {"loss_local_search_time_limit": True}])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        model(random_dag(3, noise=6), 3, True, options=options)


def test_time_limit():
    """The first solve, the search and the rebuilt model share the time limit."""
    import time
    G = random_dag(5, n=40, p=0.25, num_paths=25, noise=20)
    m = model(G, 14, True, time_limit=4)
    start = time.perf_counter()
    m.solve()
    assert time.perf_counter() - start < 8
    phase = m.solve_statistics.get("loss_local_search")
    if phase is not None and phase.get("rebuilt"):
        assert phase["time_limit"] <= 0.4 + 1e-9 and phase["search_time"] < 1.5


# ---------------------------------------------------------------- refutation of better solutions (option loss_local_search_refutation)
REFUTATION_SOLVERS = SOLVERS + (["gurobi"] if GUROBI_OK else [])


def refutation(G, k, on, solver, cls, **kwargs):
    # (without the certificate of the nearest flow, which would solve many of the small graphs)
    options = {**AT_ONCE, "loss_local_search_refutation": on, "optimize_with_nearest_flow_certificate": False}
    if cls is fp.kLeastSquares:
        kwargs["exact"] = True
    return model(G, k, True, solver, options, cls=cls, weight_type=int, **kwargs)


def check(G, m, k, factors=None):
    solution, power = m.get_solution(), 2 if isinstance(m, fp.kLeastSquares) else 1
    H = nx.relabel_nodes(G, str)
    assert m.is_valid_solution() and len(solution["paths"]) <= k
    assert all(H.has_edge(*e) for path in solution["paths"] for e in zip(path, path[1:]))
    assert m.get_objective_value() == cost(H, solution["paths"], solution["weights"], factors, power)


@pytest.mark.parametrize("cls,solver", [(cls, s) for cls in (fp.kLeastAbsErrors, fp.kLeastSquares) for s in REFUTATION_SOLVERS
                                        if cls is fp.kLeastAbsErrors or s != "highs"])
@pytest.mark.parametrize("seed", range(8))
def test_refutation(seed, cls, solver):
    """The same optimum with and without the refutation, also with ignored edges (factor 0), and if the local search does not find the optimum."""
    G, k = random_dag(seed, noise=8), 2 + seed % 3
    factors = {(str(u), str(v)): 0 for u, v in G.edges if (u + v) % 5 == 0} if seed % 2 else {}
    models = {}
    for on in (False, True):
        models[on] = m = refutation(G, k, on, solver, cls, error_scaling=factors)
        assert m.solve()
        check(G, m, k, factors)
    assert models[True].get_objective_value() == models[False].get_objective_value()
    phase = models[True].solve_statistics["loss_local_search"]
    if phase["rebuilt"]:
        # (no entry if the first solve of the other model finished)
        assert phase["refutation"] and not models[False].solve_statistics["loss_local_search"].get("refutation", False)
        proven = phase.get("known_solution_proven_optimal", False)
        assert proven == (phase["search_objective"] == models[True].get_objective_value())
    assert models[True].solve()  # (a second time: no change)
    check(G, models[True], k, factors)


@pytest.mark.parametrize("cls,solver", [(fp.kLeastAbsErrors, "cpsat"), (fp.kLeastSquares, "cpsat")])
def test_refutation_of_a_bad_solution(monkeypatch, cls, solver):
    """The known solution is not optimal: the rebuilt model finds a better one."""
    found = 0
    for seed in range(6):
        G = random_dag(seed, noise=8)
        optimum = refutation(G, 3, False, solver, cls)
        optimum.solve()
        with monkeypatch.context() as patch:
            def bad(self, k, time_limit, start=None, target=0):
                graph = nx.DiGraph(self.edges)
                path = nx.shortest_path(graph, *[next(v for v in graph if degree(v) == 0) for degree in (graph.in_degree, graph.out_degree)])
                return float("inf"), [path] * k, [0] * k
            patch.setattr(losslocalsearch.LossLocalSearch, "run", bad)
            m = refutation(G, 3, True, solver, cls)
            assert m.solve()
        check(G, m, 3)
        assert m.get_objective_value() == optimum.get_objective_value()
        phase = m.solve_statistics["loss_local_search"]
        found += bool(phase.get("refutation")) and not phase.get("known_solution_proven_optimal", False)
    assert found > 0


@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kLeastSquares])
def test_refutation_at_the_time_limit(monkeypatch, cls):
    """If the solver stops, the known solution is the incumbent."""
    G = random_dag(5, n=40, p=0.25, num_paths=25, noise=20)
    m = refutation(G, 14, True, "cpsat", cls)
    m.solver_options["time_limit"] = 6
    m = cls(nx.relabel_nodes(G, str), "flow", k=14, weight_type=int, optimization_options=m._init_kwargs["optimization_options"],
            solver_options={"external_solver": "cpsat", "time_limit": 6, "threads": 1}, **({"exact": True} if cls is fp.kLeastSquares else {}))
    assert not m.solve() and not m.is_solved() and m.has_incumbent_solution()
    phase = m.solve_statistics["loss_local_search"]
    assert phase["refutation"] and m.get_incumbent_objective_value() <= phase["search_objective"]
    paths = m.get_incumbent_solution_paths()
    weights = m.solver.get_values(m.path_weights_vars)
    assert len(paths) == 14
    H = nx.relabel_nodes(G, str)
    assert cost(H, paths, [round(weights[i]) for i in range(14)], power=2 if cls is fp.kLeastSquares else 1) == m.get_incumbent_objective_value()
    assert m.solver.get_model_status() == "kTimeLimit"
    with pytest.raises(Exception):
        m.get_solution()


def test_refutation_only_for_integers():
    for kwargs in ({"weight_type": float}, {"weight_type": int, "error_scaling": {("0", "1"): 0.5}}):
        m = model(random_dag(5, n=12, noise=6), 4, True, "highs", {**AT_ONCE, "loss_local_search_refutation": True}, **kwargs)
        assert m.solve()
        assert not m.solve_statistics["loss_local_search"].get("refutation", False)


@pytest.mark.parametrize("value", ["yes", 1, 0.5])
def test_refutation_invalid_option(value):
    with pytest.raises(ValueError):
        model(random_dag(3, noise=6), 3, True, options={"loss_local_search_refutation": value})

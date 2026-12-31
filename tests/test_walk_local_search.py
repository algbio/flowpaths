"""The local searches of the models on graphs with cycles (flowpaths/utils/walklocalsearch.py and slacksearch.py)."""
import itertools
import random

import networkx as nx
import numpy as np
import pytest

import flowpaths as fp
from flowpaths.utils import slacksearch, walklocalsearch, warmstart

from test_cpsat_backend import GUROBI_OK

SOLVERS = ["highs", "cpsat"] + (["gurobi"] if GUROBI_OK else [])
MODELS = [fp.kLeastAbsErrorsCycles, fp.kLeastSquaresCycles, fp.kMinPathErrorCycles]


def random_graph(seed, n=6, num_walks=3, noise=3, real=False):
    """The sum of some weighted walks from "0" to str(n - 1) in a random graph with cycles, with errors."""
    rng = random.Random(seed)
    G = nx.DiGraph()
    G.add_edges_from((v, v + 1) for v in range(n - 1))
    G.add_edges_from((u, v) for u, v in itertools.permutations(range(n), 2) if v != 0 and u != n - 1 and rng.random() < 0.25)
    if seed % 3 == 0:
        G.add_edge(2, 2)
    flow = dict.fromkeys(G.edges, 0)
    for _ in range(num_walks):
        weight, v, steps = rng.randint(1, 12), 0, 0
        while v != n - 1:
            u = rng.choice(list(G.successors(v))) if steps < 10 else v + 1
            flow[v, u] += weight
            v, steps = u, steps + 1
    result = nx.DiGraph()
    for (u, v), f in flow.items():
        result.add_edge(str(u), str(v), flow=max(0, f + (rng.uniform(-noise, noise) if real else rng.randint(-noise, noise))))
    return result


def some_constraints(G, seed, number=2):
    rng, result = random.Random(seed), []
    for _ in range(number):
        v, walk = "0", []
        while G.out_degree(v) > 0 and len(walk) < 6:
            u = rng.choice(list(G.successors(v)))
            walk.append((v, u))
            v = u
        result.append(rng.sample(sorted(set(walk)), min(3, len(set(walk)))))
    return result


def cost(G, walks, weights, factors=None, power=1):
    explained = dict.fromkeys(G.edges, 0)
    for walk, weight in zip(walks, weights):
        for e in zip(walk, walk[1:]):
            explained[e] += weight
    return sum((factors or {}).get(e, 1) * abs(G.edges[e]["flow"] - explained[e]) ** power for e in G.edges)


def the_search(G, limit=3, factors=None, **kwargs):
    terms = {e: (G.edges[e]["flow"], (factors or {}).get(e, 1)) for e in G.edges}
    return walklocalsearch.WalkLocalSearch(G, "0", str(len(G) - 1), terms, {e: limit for e in G.edges}, **kwargs)


def all_walks(G, limit):
    """All walks from "0" to the last node with at most `limit` traversals of every edge, one for every vector of multiplicities."""
    sink, found = str(len(G) - 1), {}

    def extend(walk, counts):
        if walk[-1] == sink:
            found.setdefault(tuple(sorted(counts.items())), list(walk))
            return
        for v in G.successors(walk[-1]):
            e = (walk[-1], v)
            if counts.get(e, 0) < limit:
                extend(walk + [v], {**counts, e: counts.get(e, 0) + 1})
    extend(["0"], {})
    return list(found.values())


def is_walk(G, walk, limit):
    edges = list(zip(walk, walk[1:]))
    return walk[0] == "0" and walk[-1] == str(len(G) - 1) and all(G.has_edge(*e) for e in edges) and max(edges.count(e) for e in edges) <= limit


@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("seed", range(8))
def test_search_solutions(seed, real, squared):
    G = random_graph(seed, n=9, num_walks=5, real=real)
    factors = {e: random.Random(seed).choice([1, 0.5, 2]) for e in G.edges}
    search = the_search(G, 3, factors, integer=not real, squared=squared, max_weight=20)
    start = ([[str(v) for v in range(9)]], [3])
    value, walks, weights = search.run(4, 0.15, start)
    assert len(walks) == len(weights) == 4 and all(is_walk(G, walk, 3) for walk in walks)
    assert all(0 <= w <= 20 for w in weights) and (real or all(isinstance(w, int) for w in weights))
    assert value == pytest.approx(cost(G, walks, weights, factors, 1 + squared))
    assert value <= cost(G, *start, factors, 1 + squared) + 1e-9


@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("seed", range(10))
def test_brute_force(seed, squared):
    """One and two walks, against all walks and all integer weights."""
    G = random_graph(seed, n=4, num_walks=2, noise=2)
    walks, edges = all_walks(G, 2), list(G.edges)
    X = np.array([[list(zip(walk, walk[1:])).count(e) for e in edges] for walk in walks])
    flow, power = np.array([G.edges[e]["flow"] for e in edges]), 1 + squared
    weights = np.arange(0, 21)
    products = weights[:, None, None] * X  # (weight, walk, edge)
    one = (abs(flow - products) ** power).sum(axis=-1)
    assert the_search(G, 2, squared=squared, max_weight=20).run(1, 0.3)[0] == one.min()
    if len(walks) <= 40:
        flat = products.reshape(-1, len(edges))
        two = min((abs(flow - row - flat) ** power).sum(axis=1).min() for row in flat)
        assert the_search(G, 2, squared=squared, max_weight=20).run(2, 0.5)[0] <= two * 1.2


@pytest.mark.parametrize("seed", range(6))
def test_constraints(seed):
    """The solutions cover the constraints with walks of the minimum weight, also without a start."""
    G = random_graph(seed, n=8, num_walks=5)
    needed = [0.6, 1][seed % 2]
    constraints = [(set(c), needed * len(c)) for c in some_constraints(G, seed)]
    result = the_search(G, 4, constraints=constraints, min_weight=2).run(4, 0.3)
    assert result is not None
    _, walks, weights = result
    assert all(is_walk(G, walk, 4) for walk in walks)
    for edges, number in constraints:
        assert any(w >= 2 and len(edges & set(zip(walk, walk[1:]))) >= number - 1e-6 for walk, w in zip(walks, weights))


@pytest.mark.parametrize("seed", range(10))
def test_cover(seed):
    G = random_graph(seed, n=9, num_walks=4)
    search = the_search(G, 10)
    k = fp.stDiGraph(G).get_width()
    for number in (k, k + 2):
        X = search.cover(number, np.ones(search.number, dtype=bool), float("inf"))
        assert X.shape[1] == number and (X.sum(axis=1) > 0).all()
        assert all(is_walk(G, search.walk(x), 10) for x in X.T)
    assert k == 1 or search.cover(k - 1, np.ones(search.number, dtype=bool), float("inf")) is None


# ---------------------------------------------------------------- the models
def solve(cls, G, solver, weight_type, on=True, start_time=0, options=None, use=None, monkeypatch=None, **kwargs):
    name = "slack_local_search" if cls is fp.kMinPathErrorCycles else "loss_local_search"
    options = {f"optimize_with_{name}": on, f"{name}_start_time": start_time, f"{name}_time_limit": 0.1, **(options or {})}
    if use is not None and cls is fp.kMinPathErrorCycles:
        monkeypatch.setattr(cls, "slack_local_search_use", use)
    m = cls(G, "flow", k=kwargs.pop("k", 2), weight_type=weight_type, optimization_options=options,
            solver_options={"external_solver": solver, "threads": 1, "time_limit": 60}, **kwargs)
    m.solve()
    return m, m.solve_statistics.get(name, {}), m.solve_statistics.get(f"{name}_decision")


def check(plain, searched, tolerance=1e-6):
    assert plain.is_solved() and searched.is_solved() and searched.is_valid_solution()
    assert searched.get_objective_value() == pytest.approx(plain.get_objective_value(), abs=tolerance)


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("coverage", [None, 1.0, 0.6])
@pytest.mark.parametrize("seed", range(3))
def test_same_optimum(cls, solver, coverage, seed):
    if cls is fp.kLeastSquaresCycles and solver == "highs":
        pytest.skip("an approximation, see test_squares_with_highs")
    G = random_graph(seed + 20 * (coverage is not None))
    kwargs = {} if coverage is None else dict(subset_constraints=some_constraints(G, seed), subset_constraints_coverage=coverage)
    if seed % 2 == 1:
        kwargs["elements_to_ignore"] = [("1", "2")]
    if cls is fp.kMinPathErrorCycles:
        kwargs["k"] = None
    plain, _, _ = solve(cls, G, solver, int, on=False, **kwargs)
    searched, phase, decision = solve(cls, G, solver, int, **kwargs)
    check(plain, searched)
    assert decision == "on" and "error" not in phase and "search_error" not in phase
    if phase.get("search_objective") is not None:
        assert phase["search_objective"] >= plain.get_objective_value()


@pytest.mark.parametrize("cls", [fp.kLeastAbsErrorsCycles, fp.kMinPathErrorCycles])
@pytest.mark.parametrize("solver", [s for s in SOLVERS if s != "cpsat"])
@pytest.mark.parametrize("seed", range(4))
def test_real_weights(cls, solver, seed):
    G = random_graph(seed, real=seed % 2 == 0)
    kwargs = dict(k=None) if cls is fp.kMinPathErrorCycles else {}
    check(solve(cls, G, solver, float, on=False, **kwargs)[0], solve(cls, G, solver, float, **kwargs)[0], 1e-3)


@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("seed", range(3))
def test_squares_with_highs(seed, weight_type):
    """The optimum of the piecewise-linear approximation is the same; it is never refuted with a true value."""
    G = random_graph(seed)
    plain, _, _ = solve(fp.kLeastSquaresCycles, G, "highs", weight_type, on=False)
    searched, phase, _ = solve(fp.kLeastSquaresCycles, G, "highs", weight_type)
    assert plain.is_solved() and searched.is_solved() and searched.is_valid_solution() and not phase.get("refutation")
    assert searched.solver.get_objective_value() == pytest.approx(plain.solver.get_objective_value(), rel=0.05, abs=1e-2)


@pytest.mark.parametrize("cls", [fp.kLeastAbsErrorsCycles, fp.kLeastSquaresCycles])
@pytest.mark.parametrize("solver", SOLVERS)
def test_refutation(cls, solver):
    if cls is fp.kLeastSquaresCycles and solver == "highs":
        pytest.skip("no refutation for the approximation")
    proven = 0
    for seed in range(6):
        G = random_graph(seed, noise=5)
        plain, _, _ = solve(cls, G, solver, int, on=False)
        searched, phase, _ = solve(cls, G, solver, int, options={"loss_local_search_refutation": True})
        check(plain, searched)
        proven += phase.get("known_solution_proven_optimal", False)
        assert searched.solve() and searched.get_objective_value() == plain.get_objective_value()
    assert proven >= 3


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("use", ["start", "cutoff", "refutation"])
def test_uses_of_the_slack_search(monkeypatch, solver, use):
    for seed in range(5):
        G = random_graph(seed, noise=5)
        plain, _, _ = solve(fp.kMinPathErrorCycles, G, solver, int, on=False, k=None)
        searched, phase, _ = solve(fp.kMinPathErrorCycles, G, solver, int, use=use, monkeypatch=monkeypatch, start_time=0.001 * (seed % 2), k=None)
        check(plain, searched)
        if phase.get("search_objective"):
            assert phase["refutation"] == (use == "refutation") and (use == "refutation" or phase["start_set"])


@pytest.mark.parametrize("cls", [fp.kLeastAbsErrorsCycles, fp.kMinPathErrorCycles])
def test_a_bad_known_solution(monkeypatch, cls):
    """The solver finds a better solution than the known one."""
    def bad(self, k, *args):
        x = self._direction(self._path({self.source}, {self.sink}, [1.0] * self.number + [float("inf")] * self.number, 1e300))
        return float("inf"), [self.walk(x)] * k, [0] * k
    G, better = random_graph(4, noise=5), slacksearch.search_walks

    def bad_slacks(model, *args):
        value, walks, weights, slacks = better(model, *args)
        return value + 7, walks, weights, [slacks[0] + 7, *slacks[1:]]
    plain, _, _ = solve(cls, G, "cpsat", int, on=False)
    monkeypatch.setattr(walklocalsearch.WalkLocalSearch, "run", bad)
    monkeypatch.setattr(slacksearch, "search_walks", bad_slacks)
    for use in ("refutation", "start"):
        searched, phase, _ = solve(cls, G, "cpsat", int, use=use, monkeypatch=monkeypatch, options={"objective_bound_heuristics": []})
        check(plain, searched)
        assert not phase.get("known_solution_proven_optimal", False)


@pytest.mark.parametrize("cls", [fp.kLeastAbsErrorsCycles, fp.kLeastSquaresCycles, fp.kMinPathErrorCycles])
def test_time_limit(cls):
    """If the solver stops, the incumbent is at least as good as the known solution."""
    G = random_graph(3, n=30, num_walks=20, noise=20)
    options = {"objective_bound_heuristics": []} if cls is not fp.kMinPathErrorCycles else {}
    name = "slack_local_search" if cls is fp.kMinPathErrorCycles else "loss_local_search"
    m = cls(G, "flow", k=12, weight_type=int, optimization_options={f"optimize_with_{name}": True, f"{name}_start_time": 0, **options},
            solver_options={"external_solver": "cpsat", "threads": 1, "time_limit": 5})
    if m.solve():
        pytest.skip("solved")
    known = m.solve_statistics[name]["search_objective"]
    assert m.has_incumbent_solution() and m.get_incumbent_objective_value() <= known + 1e-6
    walks = m.get_incumbent_solution_walks()
    assert len(walks) == 12 and all(G.has_edge(*e) for walk in walks for e in zip(walk, walk[1:]))


@pytest.mark.parametrize("cls", MODELS)
def test_a_failure_of_the_search_is_harmless(monkeypatch, cls):
    def fail(*args, **kwargs):
        raise RuntimeError("test")
    G = random_graph(1, noise=5)
    plain, _, _ = solve(cls, G, "cpsat", int, on=False)
    monkeypatch.setattr(walklocalsearch.WalkLocalSearch, "__init__", fail)
    searched, phase, _ = solve(cls, G, "cpsat", int)
    check(plain, searched)
    assert "RuntimeError: test" in (phase.get("error") or phase.get("search_error"))


@pytest.mark.parametrize("cls", MODELS)
def test_modes(cls):
    """In the mode "auto" with CP-SAT, only on in kLeastSquaresCycles."""
    G = random_graph(1)
    name = "slack_local_search" if cls is fp.kMinPathErrorCycles else "loss_local_search"
    for mode, expected in (("auto", False), ("extended", True)):
        m = cls(G, "flow", k=2, weight_type=int, optimization_options={"mode": mode}, solver_options={"external_solver": "cpsat"})
        assert (m.solve_statistics[f"{name}_decision"] == "on") is (expected or cls is fp.kLeastSquaresCycles)


@pytest.mark.parametrize("kwargs, options", [
    (dict(additional_edges=[("1", "3")]), {}), (dict(trusted_edges_for_safety=[("0", "1")]), {}), ({}, {"allow_empty_walks": True})])
def test_unsupported(kwargs, options):
    G = nx.DiGraph([("0", "1"), ("1", "2"), ("2", "1"), ("2", "3")])
    nx.set_edge_attributes(G, {("0", "1"): 5, ("1", "2"): 9, ("2", "1"): 3, ("2", "3"): 6}, "flow")
    m, _, decision = solve(fp.kLeastAbsErrorsCycles, G, "cpsat", int, options=options, **kwargs)
    assert decision.startswith("off: ") and m.is_solved()


def test_unsupported_trusted_edges():
    """The search for kMinPathErrorCycles does not know trusted edges that need not be covered otherwise."""
    G = random_graph(1)
    G.add_edge("1", "9", flow=0)
    G.add_edge("9", "2", flow=0)
    for percentile, expected in ((0, "off: trusted edges without flow"), (80, "on")):
        plain, _, _ = solve(fp.kMinPathErrorCycles, G, "cpsat", int, on=False, trusted_edges_for_safety_percentile=percentile)
        searched, _, decision = solve(fp.kMinPathErrorCycles, G, "cpsat", int, trusted_edges_for_safety_percentile=percentile)
        assert decision == expected
        check(plain, searched)


@pytest.mark.parametrize("solver", SOLVERS)
def test_start(solver):
    """An optimal solution is accepted as a start: no solver returns a worse one."""
    for seed in range(4):
        G = random_graph(seed)
        optimum, _, _ = solve(fp.kLeastAbsErrorsCycles, G, solver, int, on=False)
        m = fp.kLeastAbsErrorsCycles(G, "flow", k=2, weight_type=int, solver_options={"external_solver": solver, "threads": 1})
        walks = [walk[1:-1] if walk[0] == m.G.source else walk for walk in optimum.get_solution()["walks"]]
        if not m.is_solved():  # (not solved by a certificate)
            assert warmstart.set_mip_start_from_walks(m, walks, optimum.get_solution()["weights"])
        assert m.solve() and m.get_objective_value() == optimum.get_objective_value()


@pytest.mark.parametrize("cls, solver, weight_type, expected", [
    (fp.kLeastAbsErrorsCycles, "cpsat", int, True), (fp.kLeastAbsErrorsCycles, "gurobi", int, False), (fp.kLeastAbsErrorsCycles, "highs", int, False),
    (fp.kMinPathErrorCycles, "cpsat", int, True), (fp.kMinPathErrorCycles, "highs", float, False), (fp.kMinPathErrorCycles, "highs", int, False), (fp.kMinPathErrorCycles, "gurobi", int, False)])
def test_solvers(cls, solver, weight_type, expected):
    """The solvers with which the search is on by default in the mode "extended"; an explicit True always turns it on."""
    if solver not in SOLVERS:
        pytest.skip("not available")
    name = "slack_local_search" if cls is fp.kMinPathErrorCycles else "loss_local_search"
    for on, result in ((None, expected), (True, True)):
        m = cls(random_graph(1), "flow", k=2, weight_type=weight_type, optimization_options={"mode": "extended", f"optimize_with_{name}": on}, solver_options={"external_solver": solver})
        assert (m.solve_statistics[f"{name}_decision"] == "on") is result

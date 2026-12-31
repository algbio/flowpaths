"""The local searches of kLeastAbsErrors, kLeastSquares and kMinPathError with subpath constraints."""
import random

import networkx as nx
import numpy as np
import pytest

import flowpaths as fp
from flowpaths.utils import losslocalsearch, slacksearch

from test_slack_search import SOLVERS

MODELS = {"klae": fp.kLeastAbsErrors, "kls": fp.kLeastSquares, "kmpe": fp.kMinPathError}
SEARCH = {"klae": "loss_local_search", "kls": "loss_local_search", "kmpe": "slack_local_search"}


def instance(seed: int, n: int = 11, num_paths: int = 5):
    """A graph with errors, and parts of the paths behind it (some without their inner edges) as constraints."""
    rnd = random.Random(seed)
    G, constraints = nx.DiGraph(), []
    for _ in range(num_paths):
        path = [0] + sorted(rnd.sample(range(1, n), rnd.randint(3, n - 4))) + [n]
        weight = rnd.randint(1, 20)
        edges = [(str(u), str(v)) for u, v in zip(path, path[1:])]
        for u, v in edges:
            G.add_edge(u, v, flow=G.get_edge_data(u, v, {"flow": 0})["flow"] + weight, length=rnd.randint(1, 9))
        first = rnd.randint(0, len(edges) - 3)
        part = edges[first:first + rnd.randint(2, 4)]
        constraints.append(part if rnd.random() < 0.7 or len(part) < 3 else [part[0], part[-1]])
    for e in G.edges:
        G.edges[e]["flow"] = max(0, G.edges[e]["flow"] + rnd.randint(-3, 3))
    return G, constraints


def coverage(seed):
    return [{}, {"subpath_constraints_coverage": 0.6}, {"subpath_constraints_coverage_length": 0.5, "length_attr": "length"},
            {"subpath_constraints_min_weight": 3}][seed % 4]


def model(name, G, constraints, solver="highs", on=True, k=6, weight_type=int, **kwargs):
    search = SEARCH[name]
    options = {"mode": "extended", f"optimize_with_{search}": on, f"{search}_start_time": 1e-3, f"{search}_time_limit": 0.15}
    return MODELS[name](G, "flow", k=k, weight_type=weight_type, subpath_constraints=constraints, optimization_options=options,
                        solver_options={"external_solver": solver, "threads": 1, "time_limit": 60}, **kwargs)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("seed", range(8))
def test_same_optimum(name, solver, seed):
    G, constraints = instance(seed)
    values = []
    for on in (False, True):
        m = model(name, G, constraints, solver, on, **coverage(seed))
        assert m.solve() and m.is_valid_solution()
        values.append(m.solve_statistics.get("true_objective_value", m.get_objective_value()) if name == "kls" else m.get_objective_value())
    assert m.solve_statistics.get(f"{SEARCH[name]}_decision", "on") == "on"  # (not decided, if the model was solved before)
    assert "search_error" not in m.solve_statistics.get(SEARCH[name], {}) and "error" not in m.solve_statistics.get(SEARCH[name], {})
    if name == "kls" and solver == "highs":  # (an approximation)
        assert values[1] == pytest.approx(values[0], rel=0.05, abs=1)
    else:
        assert values[1] == values[0]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(4))
def test_real_weights(solver, seed):
    G, constraints = instance(seed)
    plain, searched = (model("kmpe", G, constraints, solver, on, weight_type=float, **coverage(seed)) for on in (False, True))
    assert plain.solve() and searched.solve() and searched.is_valid_solution()
    limit = plain.solve_statistics.get("objective_error_limit", 0) + 1e-3 * max(1, plain.get_objective_value())
    assert searched.get_objective_value() == pytest.approx(plain.get_objective_value(), abs=limit)
    assert searched.solve_statistics["slack_local_search"].get("search_objective") is not None


@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("seed", range(12))
def test_every_solution_of_the_search_satisfies_the_constraints(seed, squared, monkeypatch):
    G, constraints = instance(seed, 16, 7)
    m = model("klae", G, constraints, on=False, k=8, **coverage(seed))
    # as start, the paths of a minimum cover
    m.edges_to_ignore = set(m.G.source_sink_edges)
    start = [[m.G.source, *path, m.G.sink] for path in slacksearch._cover(m, 10)]
    terms = {e: (G.edges[e]["flow"], 1) for e in G.edges}
    min_weight = coverage(seed).get("subpath_constraints_min_weight", 1)
    ls = losslocalsearch.LossLocalSearch(m.G, m.G.source, m.G.sink, terms, max_weight=50, squared=squared, seed=seed,
                                         constraints=losslocalsearch.constraints_of_model(m), min_weight=min_weight)
    descend, costs = ls._descend, []

    def checked(solution, residual, cost, end):
        residual, cost = descend(solution, residual, cost, end)
        assert not ls._uncovered(solution).any()
        assert (residual == ls._residual(solution)).all()
        assert cost == pytest.approx(ls.cost(residual))
        costs.append(cost)
        return residual, cost

    monkeypatch.setattr(ls, "_descend", checked)
    cost, paths, weights = ls.run(8, 0.4, (start, [min_weight] * len(start)))
    assert len(costs) > 5 and cost == min(costs)
    assert m._verify_subpath_constraints_min_weight([path[1:-1] for path in paths], weights, int)
    explained = {e: 0 for e in G.edges}
    for path, weight in zip(paths, weights):
        assert path[0] == m.G.source and path[-1] == m.G.sink
        for e in zip(path[1:-1], path[2:-1]):
            explained[e] += weight
    assert cost == sum(abs(G.edges[e]["flow"] - explained[e]) ** (2 if squared else 1) for e in G.edges)
    # without the constraints, at least as good a solution exists; a start that violates them is refused
    if min_weight == 1:
        assert ls.run(8, 0.1, ([start[0]], [1])) is None or len(constraints) <= 1


def test_path_through_given_edges():
    # the best path containing given edges, against all paths
    for seed in range(10):
        G, _ = instance(seed)
        H = fp.stDAG(G)
        rnd = random.Random(seed)
        paths = list(nx.all_simple_paths(H, H.source, H.sink))
        given = rnd.choice(paths)[1:-1]
        given = rnd.sample(list(zip(given, given[1:])), 2)
        ls = losslocalsearch.LossLocalSearch(H, H.source, H.sink, {e: (G.edges[e]["flow"], 1) for e in G.edges}, constraints=[({e: 1 for e in given}, 2)], min_weight=1)
        weight = 5
        change, _, path = ls.best_path(ls.flow, np.array([weight]), tuple(ls.position[e] for e in given))
        path = {ls.edges[e] for e in path}
        assert path >= set(given)
        cost = lambda edges: sum(abs(G.edges[e]["flow"] - weight) - G.edges[e]["flow"] for e in edges if e in G.edges)
        assert change == cost(path) == min(cost(edges) for edges in (set(zip(p, p[1:])) for p in paths) if edges >= set(given))

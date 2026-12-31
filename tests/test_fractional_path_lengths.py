"""Edge lengths that are not integers in kMinPathError (the path lengths were integer variables)."""
import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp

SOLVERS = ["highs", "cpsat", "gurobi"]


def _options(solver):
    if solver == "gurobi":
        pytest.importorskip("gurobipy")
    return {"external_solver": solver, "threads": 1}


def _solve(G, k, solver, **kwargs):
    model = fp.kMinPathError(G, "flow", k=k, weight_type=int, solver_options=_options(solver), **kwargs)
    model.solve()
    return model


def _random_graph(rnd):
    n = rnd.randint(4, 6)
    G = nx.DiGraph()
    for u, v in itertools.combinations(range(n), 2):
        if v == u + 1 or rnd.random() < 0.4:
            G.add_edge(str(u), str(v), flow=rnd.randint(1, 9), length=rnd.choice([0.25, 0.5, 0.1, 1.5, 2, 1 / 3]))
    return G


@pytest.mark.parametrize("solver", SOLVERS)
def test_two_edges(solver):
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=3, length=0.5)
    G.add_edge("a", "t", flow=2, length=0.25)
    model = _solve(G, 1, solver, length_attr="length")
    assert model.is_solved() and model.get_objective_value() == 1 and model.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(15))
def test_same_optimum_as_without_lengths(solver, seed):
    G = _random_graph(random.Random(seed))
    expected = _solve(G, None, solver)
    model = _solve(G, None, solver, length_attr="length")
    assert model.is_solved() and model.is_valid_solution()
    assert model.get_objective_value() == expected.get_objective_value()


def _brute_force(G, ranges, factors):
    """k = 2, integer weights and slacks: the smallest sum of the slacks."""
    paths = [p for p in nx.all_simple_paths(G, "0", max(G.nodes, key=int))]
    factor = {}
    for i, p in enumerate(paths):
        length = sum(G.edges[e]["length"] for e in zip(p, p[1:]))
        factor[i] = next(f for (low, high), f in zip(ranges, factors) if low <= length <= high)
    edges = [set(zip(p, p[1:])) for p in paths]
    W = max(f for *_, f in G.edges(data="flow"))
    for total in range(4 * W):
        for i, j in itertools.combinations_with_replacement(range(len(paths)), 2):
            for r1 in range(total + 1):
                r2 = total - r1
                slack = {e: (e in edges[i]) * factor[i] * r1 + (e in edges[j]) * factor[j] * r2 for e in G.edges}
                for w1, w2 in itertools.product(range(W + 1), repeat=2):
                    if all(abs(G.edges[e]["flow"] - (e in edges[i]) * w1 - (e in edges[j]) * w2) <= slack[e] for e in G.edges):
                        return total
    return None


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("seed", range(8))
def test_path_length_factors_against_brute_force(solver, seed):
    rnd = random.Random(100 + seed)
    G = nx.DiGraph()
    for u, v in [(0, 1), (1, 2), (0, 2), (2, 3), (1, 3)]:
        G.add_edge(str(u), str(v), flow=rnd.randint(1, 5), length=rnd.choice([0.3, 0.55, 1.2, 0.75]))
    ranges, factors = [[0, 1.01], [1.02, 1.93], [1.94, 100]], [1, 3, 2]
    expected = _brute_force(G, ranges, factors)
    model = _solve(G, 2, solver, length_attr="length", path_length_ranges=ranges, path_length_factors=factors)
    assert model.is_solved() == (expected is not None)
    if expected is not None:
        assert model.get_objective_value() == expected and model.is_valid_solution()


def test_solver_choice_with_factors():
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=3, length=0.5)
    G.add_edge("a", "t", flow=2, length=0.25)
    arguments = dict(length_attr="length", path_length_ranges=[[0, 1], [1, 5]], path_length_factors=[1, 2])
    model = fp.kMinPathError(G, "flow", k=1, weight_type=int, **arguments)
    model.solve()
    assert model.solver.external_solver == "highs" and model.is_solved() and model.get_objective_value() == 1
    with pytest.raises(ValueError):
        _solve(G, 1, "cpsat", **arguments)

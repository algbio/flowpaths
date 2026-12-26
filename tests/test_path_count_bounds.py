"""optimize_with_path_count_bounds (flowpaths/utils/pathcounts.py): the bounds against an enumeration, and the same optimum with and without them."""
import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import pathcounts

OPTION = "optimize_with_path_count_bounds"


def _random_dag(generator):
    n = generator.randint(4, 6)
    G = nx.DiGraph()
    for _ in range(generator.randint(2, 4)):
        path = [0] + sorted(generator.sample(range(1, n - 1), generator.randint(0, n - 2))) + [n - 1]
        nx.add_path(G, [str(v) for v in path])
    return G, "0", str(n - 1)


@pytest.mark.parametrize("seed", range(60))
def test_bounds_against_enumeration(seed):
    generator = random.Random(seed)
    G, source, sink = _random_dag(generator)
    edges = list(G.edges())
    trusted = set(generator.sample(edges, generator.randint(0, len(edges))))
    paths = [set(zip(p, p[1:])) for p in nx.all_simple_paths(G, source, sink)]
    for k in range(1, 5):
        counts = [{e: sum(e in path for path in chosen) for e in edges}
                  for chosen in itertools.combinations_with_replacement(paths, k)]
        counts = [n for n in counts if all(n[e] >= 1 for e in trusted)]
        bounds = pathcounts.count_bounds(edges, source, sink, trusted, k)
        if not counts:
            assert bounds is None
        else:
            assert bounds == {e: (min(n[e] for n in counts), max(n[e] for n in counts)) for e in edges}


def _solve(G, solver="highs", option=None, **kwargs):
    if solver == "gurobi":
        pytest.importorskip("gurobipy")
    options = {} if option is None else {OPTION: option}
    model = fp.kMinPathError(G, "flow", optimization_options=options, solver_options={"external_solver": solver, "threads": 1}, **kwargs)
    model.solve()
    return model


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("seed", range(12))
def test_same_optimum(seed, solver):
    generator = random.Random(seed)
    G, _, _ = _random_dag(generator)
    for e in G.edges:
        G.edges[e]["flow"] = generator.choice([0, 1, 2, 5, 9, 20])
    ignored = generator.sample(list(G.edges), generator.randint(0, 1))
    for k in (fp.stDAG(G).get_width(), fp.stDAG(G).get_width() + 1):
        for weight_type in (int, float):
            models = [_solve(G, solver, option, k=k, weight_type=weight_type, elements_to_ignore=ignored) for option in (True, False)]
            assert models[0].is_solved() == models[1].is_solved()
            if models[0].is_solved():
                assert models[0].is_valid_solution()
                assert models[0].get_objective_value() == pytest.approx(models[1].get_objective_value(), abs=1e-4)


def _noisy_graph():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 6), ("s", "b", 7), ("a", "b", 2), ("a", "c", 5), ("b", "c", 9), ("c", "d", 6), ("c", "t", 7), ("d", "t", 6)]:
        G.add_edge(u, v, flow=f)
    return G


def test_default_and_statistics():
    k = fp.stDAG(_noisy_graph()).get_width()
    on, off = _solve(_noisy_graph(), k=k), _solve(_noisy_graph(), option=False, k=k)
    assert on.solve_statistics["path_count_bounds_rows"] > 0 and OPTION in on.solve_statistics["optimizations_applied"]
    assert "path_count_bounds_rows" not in off.solve_statistics
    assert on.get_objective_value() == pytest.approx(off.get_objective_value())
    assert "path_count_bounds_rows" not in _solve(_noisy_graph(), "gurobi", k=k).solve_statistics


def test_not_with_given_weights():
    model = _solve(_noisy_graph(), option=True, k=4, solution_weights_superset=[2, 4, 5, 6, 7])
    assert model.is_solved() and "path_count_bounds_rows" not in model.solve_statistics


def test_invalid_option():
    with pytest.raises(ValueError):
        _solve(_noisy_graph(), option="yes", k=3)

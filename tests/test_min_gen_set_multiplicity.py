"""
MinGenSet with max_multiplicity > 1: the default remove_complement_values=True removed total - x if x is in the list,
which is valid only if every element is used at most once ([2, 9] with total 11 gave [1, 10], which does not generate 9).
MinFlowDecompCycles uses this combination for its lower bound (option use_min_gen_set_lowerbound): fewer numbers only
make this bound weaker. But with float weights it bounded the multiplicities by the maximum flow value, although a walk of
weight 0.1 can use an edge of flow 0.5 five times: the lower bound could exceed the optimum (3 instead of 2 below), and
flow values below 1 raised a ValueError.
"""
import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp

from test_contraction import gurobi_available
from test_rounding_of_solver_values import partitions

SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])


def generates(elements, numbers, max_multiplicity):
    sums = {sum(m * x for m, x in zip(multiplicities, elements))
            for multiplicities in itertools.product(range(max_multiplicity + 1), repeat=len(elements))}
    return set(numbers) <= sums


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(20))
def test_random_against_brute_force(seed, solver):
    rnd = random.Random(seed)
    total, max_multiplicity = (11, 2) if seed == 0 else (rnd.randint(8, 16), rnd.randint(1, 3))
    x = rnd.randint(1, total - 1)
    numbers = [2, 9] if seed == 0 else sorted({x, total - x, rnd.randint(1, total + 3)})
    # a list with a generating set: one element per number and one for the rest is enough if they are at most total
    best = next((k for k in range(1, len(numbers) + 2)
                 if any(generates(p, numbers, max_multiplicity) for p in partitions(total, k))), None)
    model = fp.MinGenSet(numbers, total=total, weight_type=int, max_multiplicity=max_multiplicity,
                         solver_options={"external_solver": solver, "threads": 1})
    assert model.solve() == (best is not None)
    if best is not None:
        solution = model.get_solution()
        assert sum(solution) == total and generates(solution, numbers, max_multiplicity)
        assert len(solution) == best


@pytest.mark.parametrize("scale", [1, 2])
def test_lower_bound_with_float_weights(scale):
    # Two walks: s a t of weight 0.9, and s c b (c b)^4 t of weight 0.1
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 9), ("a", "t", 9), ("s", "c", 1), ("c", "b", 5), ("b", "c", 4), ("b", "t", 1)]:
        G.add_edge(u, v, flow=scale * f / 10)
    model = fp.MinFlowDecompCycles(G, "flow", weight_type=float, solver_options={"threads": 1},
                                   optimization_options={"use_min_gen_set_lowerbound": True})
    assert model.solve() and model.is_valid_solution()
    assert model.get_lowerbound_k() == 2 and len(model.get_solution()["walks"]) == 2


@pytest.mark.parametrize("seed", range(12))
def test_lower_bound_is_at_most_the_minimum(seed):
    rnd = random.Random(seed)
    G, inner = nx.DiGraph(), ["a", "b", "c"]
    unit = 1 if seed % 2 else 0.25
    for _ in range(2):
        walk = ["s"] + [rnd.choice(inner) for _ in range(5)] + ["t"]
        walk = [v for i, v in enumerate(walk) if v != walk[i - 1]]
        weight = unit * rnd.randint(1, 5)
        for u, v in zip(walk, walk[1:]):
            G.add_edge(u, v, flow=(G.edges[u, v]["flow"] if G.has_edge(u, v) else 0) + weight)
    sizes = []
    for option in (False, True):
        model = fp.MinFlowDecompCycles(G, "flow", weight_type=int if unit == 1 else float, solver_options={"threads": 1},
                                       optimization_options={"use_min_gen_set_lowerbound": option})
        assert model.solve() and model.is_valid_solution()
        sizes.append(len(model.get_solution()["walks"]))
        assert model.get_lowerbound_k() <= sizes[0]
    assert sizes[0] == sizes[1]

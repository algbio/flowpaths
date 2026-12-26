"""
The values of integer variables returned by the solvers are integral only within their tolerance. MinGenSet truncated
them with int() (2.9999999 gave 2, so the set had a wrong sum), and MinSetCover compared them with == 1 (0.9999999 left
a chosen subset out of the cover). MinPathsMinDiscordantNodes truncated a fractional flow value of an isolated node.
"""
import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp

from test_contraction import gurobi_available

SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])


def subset_sums(elements):
    return {sum(c) for r in range(len(elements) + 1) for c in itertools.combinations(elements, r)}


def partitions(total, parts, smallest=0):
    if parts == 1:
        if total >= smallest:
            yield (total,)
        return
    for first in range(smallest, total // parts + 1):
        for rest in partitions(total - first, parts - 1, first):
            yield (first,) + rest


def brute_force_size(numbers, total):
    return next(k for k in range(1, len(numbers) + 2)
                if any(set(numbers) <= subset_sums(p) for p in partitions(total, k)))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("numbers, total", [([39, 44], 52), ([14, 26, 36, 48], 69)] + [
    (random.Random(seed).sample(range(1, 40), 3 + seed % 2), 40 + seed) for seed in range(20)])
def test_min_gen_set_generates_the_numbers(numbers, total, solver):
    model = fp.MinGenSet(numbers, total=total, weight_type=int, solver_options={"external_solver": solver, "threads": 1})
    assert model.solve()
    solution = model.get_solution()
    assert all(isinstance(x, int) for x in solution)
    assert sum(solution) == total and set(numbers) <= subset_sums(solution)
    assert len(solution) == brute_force_size(numbers, total)


def _inexact_solver_values(monkeypatch):
    # The values of a solver that are off by less than the integrality tolerance
    original = fp.utils.solverwrapper.SolverWrapper.get_values
    monkeypatch.setattr(fp.utils.solverwrapper.SolverWrapper, "get_values", lambda self, variables, binary_values=False: {
        key: value - 1e-7 for key, value in original(self, variables, binary_values).items()})


def test_min_gen_set_values_within_the_tolerance(monkeypatch):
    _inexact_solver_values(monkeypatch)
    model = fp.MinGenSet([2, 3], total=5, weight_type=int)
    assert model.solve() and model.get_solution() == [2, 3]


def test_min_set_cover_values_within_the_tolerance(monkeypatch):
    _inexact_solver_values(monkeypatch)
    model = fp.MinSetCover(universe=[1, 2, 3], subsets=[[1, 2], [3], [1, 2, 3]], subset_weights=[1, 1, 3])
    assert model.solve() and model.get_solution() == [0, 1]


@pytest.mark.parametrize("flow, weight, objective", [(2.9, 3, 0), (2.5, 2, 1), (3, 3, 0)])
def test_isolated_node_with_fractional_flow(flow, weight, objective):
    G = nx.DiGraph()
    G.add_node("a", flow=flow)
    model = fp.MinPathsMinDiscordantNodes(G, "flow", weight_type=int, round_flow_values_to_int=False)
    assert model.solve()
    assert model.get_solution(remove_empty_paths=False)["weights"] == [weight] and model.get_objective_value() == objective

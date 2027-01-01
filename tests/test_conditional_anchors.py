"""Conditional anchors (option optimize_with_conditional_anchors, flowpaths/utils/conditionalanchors.py)."""
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import conditionalanchors, warmstart

from test_cpsat_backend import GUROBI_OK

DAG, CYCLES = (fp.kLeastAbsErrors, fp.kLeastSquares), (fp.kLeastAbsErrorsCycles, fp.kLeastSquaresCycles)
SOLVERS = ["cpsat", "highs", pytest.param("gurobi", marks=pytest.mark.skipif(not GUROBI_OK, reason="needs Gurobi"))]
OFF = {"optimize_with_loss_local_search": False}
ALWAYS_MODEL = {"optimize_with_exact_flow_certificate": False, "optimize_with_nearest_flow_certificate": False}  # (no solution without a model)
AT_ONCE = {"optimize_with_loss_local_search": True, "loss_local_search_start_time": 1e-3, "loss_local_search_time_limit": 0.1}


def random_graph(seed, cycles):
    rng = random.Random(seed)
    n, G = rng.randint(5, 8), nx.DiGraph()
    for _ in range(rng.randint(3, 5)):
        path, w = sorted(rng.sample(range(n), rng.randint(2, 4))), rng.randint(1, 20)
        for e in zip(path, path[1:]):
            u, v = map(str, e)
            G.add_edge(u, v, flow=(G.edges[u, v]["flow"] if G.has_edge(u, v) else 0) + w)
    if cycles:
        for _ in range(3):
            u, v = rng.sample(sorted(G.nodes), 2)
            if not G.has_edge(u, v):
                G.add_edge(u, v, flow=rng.randint(1, 20))
        nodes = sorted(G.nodes)
        for v in rng.sample(nodes, 2):
            G.add_edge("S", v, flow=rng.randint(1, 20))
        for v in rng.sample(nodes, 2):
            G.add_edge(v, "T", flow=rng.randint(1, 20))
    for e in G.edges:
        G.edges[e]["flow"] = max(0, G.edges[e]["flow"] + rng.choice([0, 0, 1, -1, 3, -2]))
    return G


def solve(cls, G, k, solver, **options):
    m = cls(G, "flow", k=k, weight_type=int, optimization_options=options, solver_options={"external_solver": solver, "threads": 1, "time_limit": 60})
    assert m.solve() and m.is_valid_solution()
    return m


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("cls", DAG + CYCLES)
def test_same_optimum(cls, seed, solver):
    if solver == "highs" and cls in (fp.kLeastSquares, fp.kLeastSquaresCycles):
        pytest.skip("HiGHS minimizes an approximation")
    G = random_graph(seed, cls in CYCLES)
    expected = solve(cls, G, 3, solver, optimize_with_conditional_anchors=False, **OFF).get_objective_value()
    for options in (OFF, AT_ONCE, {**AT_ONCE, "loss_local_search_refutation": False}):
        assert solve(cls, G, 3, solver, optimize_with_conditional_anchors=True, **options).get_objective_value() == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("cls", DAG + CYCLES)
def test_the_chosen_edges_are_incompatible(cls):
    """No path (walk) contains two of the edges, or one of them and a fixed safe list."""
    found = 0
    for seed in range(20):
        G = random_graph(seed, cls in CYCLES)
        m = cls(G, "flow", k=4, weight_type=int, optimization_options={"optimize_with_conditional_anchors": True, **OFF, **(ALWAYS_MODEL if cls in DAG else {})}, solver_options={"external_solver": "cpsat"})
        D, edges = m.G_model, list(m.conditional_anchors.values())
        lists = (m.paths_to_fix if cls in DAG else m.walks_to_fix) or []
        found += len(edges)
        assert list(m.conditional_anchors) == list(range(len(lists), len(lists) + len(edges))) and len(lists) + len(edges) <= 4
        for i, e in enumerate(edges):
            for f in edges[:i]:
                assert not nx.has_path(D, e[1], f[0]) and not nx.has_path(D, f[1], e[0])
            for safe in lists:
                assert any(not nx.has_path(D, e[1], f[0]) and not nx.has_path(D, f[1], e[0]) for f in safe) or all((*e, j) in m.edges_set_to_zero for j in range(len(lists)))
    assert found > 0


@pytest.mark.parametrize("cls", DAG + CYCLES)
def test_starts_satisfy_the_rows(cls):
    """The layer of an edge gets a path that uses it, whatever the order of the paths in the start."""
    checked = 0
    for seed in range(20):
        G = random_graph(seed, cls in CYCLES)
        solution = solve(cls, G, 4, "cpsat", **OFF).get_solution(remove_empty_walks=False) if cls in CYCLES else solve(cls, G, 4, "cpsat", **OFF).get_solution()
        walks, weights = list(solution["walks" if cls in CYCLES else "paths"]), list(solution["weights"])
        order = list(range(len(walks)))
        random.Random(seed).shuffle(order)
        m = cls(G, "flow", k=4, weight_type=int, optimization_options={"optimize_with_conditional_anchors": True, **OFF, **(ALWAYS_MODEL if cls in DAG else {})}, solver_options={"external_solver": "cpsat"})
        starts = []
        m.solver.set_start_values = starts.append
        set_start = warmstart.set_mip_start_from_walks if cls in CYCLES else warmstart.set_mip_start_from_smaller_solution
        if not m.conditional_anchors or not set_start(m, [walks[i] for i in order], [weights[i] for i in order]):
            continue
        first = min(m.conditional_anchors)
        for layer, e in m.conditional_anchors.items():
            used = [starts[0][m._model_edge_vars[(*e, i)]] for i in range(first, 4)]
            assert used[layer - first] > 0 or not any(used)
            checked += any(used)
    assert checked > 0


@pytest.mark.parametrize("cls, solver, on", [
    (fp.kLeastAbsErrors, "cpsat", True), (fp.kLeastAbsErrors, "highs", False),
    (fp.kLeastSquares, "cpsat", True), (fp.kLeastSquares, "highs", False),
    (fp.kLeastAbsErrorsCycles, "cpsat", False), (fp.kLeastSquaresCycles, "cpsat", True), (fp.kLeastSquaresCycles, "highs", False),
])
def test_defaults(cls, solver, on):
    """With CP-SAT only in the mode "extended"."""
    for mode, expected in (("auto", False), ("extended", on)):
        m = cls(random_graph(1, cls in CYCLES), "flow", k=3, weight_type=int, optimization_options={"mode": mode}, solver_options={"external_solver": solver})
        assert conditionalanchors.is_on(m) == expected


def test_not_with_other_orders_of_the_paths():
    G = random_graph(1, False)
    for options in ({"optimize_with_symmetry_breaking_lexicographic_paths": True}, {"optimize_with_safe_zero_edges": False}):
        assert fp.kLeastAbsErrors(G, "flow", k=4, weight_type=int, optimization_options={"optimize_with_conditional_anchors": True, **ALWAYS_MODEL, **options}).conditional_anchors == {}


def test_invalid_option():
    with pytest.raises(ValueError, match="optimize_with_conditional_anchors"):
        fp.kLeastAbsErrors(random_graph(1, False), "flow", k=2, optimization_options={"optimize_with_conditional_anchors": 1})

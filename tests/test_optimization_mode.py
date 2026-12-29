"""The optimization option "mode" ("auto", "extended"): flowpaths/utils/optimizationmode.py."""
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import optimizationmode, optimizationoptions

from test_cpsat_backend import GUROBI_OK, ORTOOLS

SOLVERS = ["highs"] + (["cpsat"] if ORTOOLS else []) + (["gurobi"] if GUROBI_OK else [])
MODELS = {
    "MinFlowDecomp": lambda G, **kw: fp.MinFlowDecomp(G, "flow", weight_type=int, **kw),
    "kLeastAbsErrors": lambda G, **kw: fp.kLeastAbsErrors(G, "flow", k=2, weight_type=int, **kw),
    "kLeastSquares": lambda G, **kw: fp.kLeastSquares(G, "flow", k=2, weight_type=int, **kw),
}


def graph(error=0):
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 9 + error), ("s", "b", 6), ("a", "c", 5), ("a", "d", 4), ("b", "c", 2), ("b", "d", 4), ("c", "t", 7), ("d", "t", 8)]:
        G.add_edge(u, v, flow=f)
    return G


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", MODELS)
def test_options_of_the_modes(name, solver):
    build, only_extended = MODELS[name], getattr(fp, name).options_only_in_extended_mode
    assert set(only_extended) <= optimizationoptions.OPTIMIZATION_OPTIONS
    so = {"external_solver": solver, "threads": 1, "time_limit": 60}
    values, modes = {}, {}
    for mode in (None, "auto", "extended"):
        given = {} if mode is None else {"mode": mode}
        before = dict(given)
        model = build(graph(1 if name != "MinFlowDecomp" else 0), optimization_options=given, solver_options=so)
        assert given == before
        off = {o for o in only_extended if model.optimization_options.get(o, None) is False}
        reduced = solver != "highs" and mode != "extended"
        assert off == (set(only_extended) if reduced else set())
        modes[mode] = model.solve_statistics["optimization_mode"]
        assert modes[mode] == ("auto" if reduced else "extended")
        assert model.solve() is not False and model.is_solved() and model.is_valid_solution()
        assert model.solve_statistics["optimization_mode"] == modes[mode]  # (also after solve(), which rebuilds the statistics of some models)
        values[mode] = model.get_objective_value()
    assert len({round(v, 6) for v in values.values()}) == 1


@pytest.mark.parametrize("solver", SOLVERS)
def test_a_given_option_wins(solver):
    options = {"optimize_with_catfish": True, "use_flow_width_lowerbound": True, "optimize_with_split_weights": None}
    model = fp.MinFlowDecomp(graph(), "flow", weight_type=int, optimization_options=options, solver_options={"external_solver": solver})
    assert model.optimization_options["optimize_with_catfish"] is True and model.optimization_options["use_flow_width_lowerbound"] is True
    assert model.optimization_options["optimize_with_split_weights"] is (None if solver == "highs" else False)
    extended = fp.MinFlowDecomp(graph(), "flow", weight_type=int, optimization_options={"mode": "extended", "optimize_with_catfish": False},
                                solver_options={"external_solver": solver})
    assert extended.optimization_options["optimize_with_catfish"] is False


def _random_graph(rng, noise, cycle):
    nodes = [str(i) for i in range(rng.randint(6, 10))]
    G = nx.DiGraph()
    for _ in range(rng.randint(4, 7)):
        path = [nodes[0]] + sorted(rng.sample(nodes[1:-1], rng.randint(1, len(nodes) - 2)), key=int) + [nodes[-1]]
        weight = rng.randint(1, 60)
        for u, v in zip(path, path[1:]):
            G.add_edge(u, v, flow=G.edges[u, v]["flow"] + weight if G.has_edge(u, v) else weight)
    if cycle:
        G.add_edge(path[1], "c", flow=4)
        G.add_edge("c", path[1], flow=4)
    for u, v, d in G.edges(data=True):
        if noise:
            d["flow"] = max(0, d["flow"] + rng.randint(-5, 5))
        d["lb"], d["ub"] = max(0, d["flow"] - 2), d["flow"] + 2
    return G


SAME_MODELS = {  # name: (noise, cycle, model)
    "MinFlowDecomp": (False, False, lambda G, k, **kw: fp.MinFlowDecomp(G, "flow", **kw)),
    "MinFlowDecompCycles": (False, True, lambda G, k, **kw: fp.MinFlowDecompCycles(G, "flow", **kw)),
    "MinInexactFlowDecomp": (False, False, lambda G, k, **kw: fp.MinInexactFlowDecomp(G, "lb", "ub", **kw)),
    "kLeastAbsErrors": (True, False, lambda G, k, **kw: fp.kLeastAbsErrors(G, "flow", k=k, **kw)),
    "kLeastAbsErrorsCycles": (True, True, lambda G, k, **kw: fp.kLeastAbsErrorsCycles(G, "flow", k=k, **kw)),
    "kLeastSquares": (True, False, lambda G, k, **kw: fp.kLeastSquares(G, "flow", k=k, exact=True, **kw)),
    "kMinPathError": (True, False, lambda G, k, **kw: fp.kMinPathError(G, "flow", k=k, **kw)),
    "kMinPathErrorCycles": (True, True, lambda G, k, **kw: fp.kMinPathErrorCycles(G, "flow", k=k, **kw)),
    "kMinDiscordantNodes": (True, False, lambda G, k, **kw: fp.kMinDiscordantNodes(_node_flows(G), "flow", k=k, **kw)),
}


def _node_flows(G):
    H = nx.DiGraph(G)
    for v in G:
        H.nodes[v]["flow"] = sum(d["flow"] for _, _, d in G.out_edges(v, data=True)) or sum(d["flow"] for _, _, d in G.in_edges(v, data=True))
    return H


@pytest.mark.skipif(not (ORTOOLS and GUROBI_OK), reason="needs OR-Tools and Gurobi")
@pytest.mark.parametrize("name", SAME_MODELS)
def test_auto_is_the_same_with_cpsat_and_gurobi(name):
    """In the mode "auto", exactly the same optimizations are applied with CP-SAT and Gurobi."""
    noise, cycle, build = SAME_MODELS[name]
    for seed in range(4):
        G = _random_graph(random.Random(seed), noise, cycle)
        k = (fp.stDiGraph(G) if cycle else fp.stDAG(G)).get_width() + seed % 2
        used, values = {}, {}
        for solver in ("cpsat", "gurobi"):
            model = build(G, k, weight_type=int, solver_options={"external_solver": solver, "threads": 1, "time_limit": 60})
            model.solve()
            assert model.is_solved()
            stats = model.solve_statistics
            order_rules = stats.get("weight_order_rules")
            pfc = stats.get("product_flow_conservation")
            used[solver] = (stats["optimizations_applied"], order_rules and order_rules["decision"].split(":")[0], stats.get("given_weights_safety"),
                            pfc and "on" in pfc)
            values[solver] = round(model.get_objective_value(), 4)
        assert used["cpsat"] == used["gurobi"], (name, seed)
        assert values["cpsat"] == values["gurobi"]


def test_automatic_solver():
    model = fp.MinFlowDecomp(graph(), "flow", weight_type=int)
    assert model.solve_statistics["optimization_mode"] == ("auto" if model.solve_statistics["external_solver"] == "cpsat" else "extended")


def test_unknown_mode():
    for name, build in MODELS.items():
        with pytest.raises(ValueError, match="mode"):
            build(graph(), optimization_options={"mode": "fast"})
    with pytest.raises(ValueError, match="mode"):
        fp.kMinPathError(graph(), "flow", k=2, optimization_options={"mode": "fast"})
    with pytest.raises(ValueError, match="mode"):
        fp.kPathCover(graph(), k=3, optimization_options={"mode": "fast"})
    assert optimizationmode.check_mode(None) == optimizationmode.check_mode({"mode": None}) == "auto"

"""The optimization option "mode" ("auto", "extended"): flowpaths/utils/optimizationmode.py."""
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

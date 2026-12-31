"""external_solver="auto" (the default of the models): CP-SAT for integer weights, HiGHS otherwise (flowpaths/utils/solverchoice.py)."""
import time

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import solverchoice
from flowpaths.utils.solverwrapper import SolverWrapper

needs_ortools = pytest.mark.skipif(not solverchoice.cpsat_is_available(), reason="OR-Tools is not installed")
FLOW = [("s", "a", 6), ("s", "b", 7), ("a", "b", 2), ("a", "c", 4), ("b", "c", 9), ("c", "d", 6), ("c", "t", 7), ("d", "t", 6)]
MODELS = {
    "kFlowDecomp": (fp.kFlowDecomp, {"k": 3, "optimization_options": {"optimize_with_greedy": False}}), "MinFlowDecomp": (fp.MinFlowDecomp, {}),
    "kFlowDecompCycles": (fp.kFlowDecompCycles, {"k": 3}), "MinFlowDecompCycles": (fp.MinFlowDecompCycles, {}),
    "kLeastAbsErrors": (fp.kLeastAbsErrors, {"k": 2}), "kLeastAbsErrorsCycles": (fp.kLeastAbsErrorsCycles, {"k": 2}),
    "kMinPathError": (fp.kMinPathError, {"k": 3}), "kMinPathErrorCycles": (fp.kMinPathErrorCycles, {"k": 3}),
    "MinFlowDecompSafePaths": (fp.MinFlowDecompSafePaths, {}),
}


def _graph(scale=1, error=0):
    G = nx.DiGraph()
    G.add_weighted_edges_from([(u, v, f * scale + (error if (u, v) == ("a", "b") else 0)) for u, v, f in FLOW], weight="flow")
    return G


def _choice(name, G=None, **kwargs):
    cls, arguments = MODELS[name]
    model = cls(_graph() if G is None else G, flow_attr="flow", **{**arguments, "weight_type": int, **kwargs})
    return model, model.external_solver, model.external_solver_reason


@needs_ortools
@pytest.mark.parametrize("name", MODELS)
def test_integer_weights(name):
    for options in ({}, {"external_solver": "auto"}, {"threads": 1}):
        given = dict(options)
        model, solver, reason = _choice(name, solver_options=options)
        assert (solver, reason) == ("cpsat", "auto: integer weights")
        assert options == given  # the dict of the user is not changed
    model.solve()
    assert model.is_solved()
    assert model.solve_statistics["external_solver"] == "cpsat" and model.solve_statistics["external_solver_reason"] == reason
    if getattr(model, "solver", None) is not None:
        assert model.solver.external_solver == "cpsat"


@pytest.mark.parametrize("name", MODELS)
def test_highs_otherwise(name, monkeypatch):
    model, solver, reason = _choice(name, weight_type=float)
    if name == "kMinPathError" and solverchoice.cpsat_is_available():
        assert (solver, reason) == ("cpsat", "auto: real weights, in steps")
        assert model.solve_statistics["cpsat_real_step"] == 0.01 and model.solve_statistics["objective_error_limit"] == pytest.approx(0.06)
    else:
        assert solver == "highs" and ("not integers" in reason or "not installed" in reason)
    model.solve()
    assert model.is_solved()
    assert _choice(name, solver_options={"presolve": "on"})[1] == "highs"
    if name != "MinFlowDecompSafePaths":
        flows = {(u, v): f * 10 ** 15 for u, v, f in FLOW}  # (HiGHS does not accept such numbers either, but says so)
        assert solverchoice.resolve_solver(model, {}, int, flows)["external_solver"] == "highs"
        assert model.external_solver_reason in ("auto: the numbers are too large", "auto: OR-Tools is not installed")
    monkeypatch.setattr(solverchoice, "cpsat_is_available", lambda: False)
    model, solver, reason = _choice(name)
    assert (solver, reason) == ("highs", "auto: OR-Tools is not installed")
    model.solve()
    assert model.is_solved()


@pytest.mark.parametrize("name", MODELS)
def test_given_solver_is_not_changed(name, monkeypatch):
    assert _choice(name, solver_options={"external_solver": "highs"})[1:] == ("highs", "given")
    monkeypatch.setattr(SolverWrapper, "external_solver", "gurobi")
    assert solverchoice.resolve_solver(fp.MinFlowDecomp.__new__(fp.MinFlowDecomp), {}, int, {})["external_solver"] == "gurobi"


@needs_ortools
def test_unsupported_data():
    G = _graph()
    G.edges["a", "b"]["flow"] = 2.5
    for name in ("kLeastAbsErrors", "kLeastAbsErrorsCycles"):
        model, solver, reason = _choice(name, G)
        assert solver == "highs" and "not an integer" in reason
        # an ignored edge does not count
        assert _choice(name, G, elements_to_ignore=[("a", "b")])[1] == "cpsat"
    # the slacks of kMinPathError are integers also with fractional flow values
    assert _choice("kMinPathError", G)[1] == "cpsat"
    # scaling factors with huge common denominators
    scaling = {("a", "b"): 0.123456789012345, ("a", "c"): 0.3333333333333333}
    model, solver, reason = _choice("kLeastAbsErrors", _graph(error=1), error_scaling=scaling)
    assert (solver, reason) == ("highs", "auto: the numbers are too large")
    model.solve()
    assert model.is_solved()
    for factors, expected in (([1.0, 2.0], "cpsat"), ([1.0, 1.5], "highs")):
        G = _graph(error=1)
        nx.set_edge_attributes(G, 1, "length")
        model, solver, reason = _choice("kMinPathError", G, length_attr="length", path_length_ranges=[[0, 3], [4, 100]], path_length_factors=factors)
        assert solver == expected
        model.solve()
        assert model.is_solved() and model.is_valid_solution()


@needs_ortools
def test_cpsat_params_choose_cpsat():
    assert _choice("MinFlowDecomp", solver_options={"cpsat_params": {"random_seed": 1}})[1] == "cpsat"
    with pytest.raises(ValueError):
        _choice("MinFlowDecomp", weight_type=float, solver_options={"cpsat_params": {"random_seed": 1}})


def test_models_without_the_choice_use_highs():
    model = fp.MinPathCover(_graph(), solver_options={"external_solver": "auto"})
    assert model.solve()
    assert SolverWrapper(external_solver="auto").external_solver == "highs"
    model = fp.kLeastSquares(_graph(error=1), "flow", k=3, solver_options={"external_solver": "auto"})
    model.solve()
    assert model.is_solved()


@needs_ortools
@pytest.mark.parametrize("cls", [fp.kLeastSquares, fp.kLeastSquaresCycles])
def test_least_squares(cls):
    """CP-SAT for integer weights and integer flow values, unless something else is asked for; the exact optimum."""
    cycle = cls is fp.kLeastSquaresCycles
    def model(G=None, **kwargs):
        G = _graph(error=1) if G is None else G
        if cycle:
            G.add_edge("c", "b", flow=2)
        return cls(G, "flow", k=2, **{"weight_type": int, **kwargs})
    chosen = model()
    assert (chosen.external_solver, chosen.external_solver_reason, chosen.exact) == ("cpsat", "auto: integer weights", True)
    values = []
    for m in (chosen, model(exact=True), model(solver_options={"external_solver": "cpsat"})):
        m.solve()
        assert m.is_solved() and m.is_valid_solution() and m.solve_statistics["approximate"] is False
        values.append(m.get_objective_value())
    assert len(set(values)) == 1
    fractional, large = _graph(error=0.5), _graph(scale=10 ** 9)
    for kwargs in ({"weight_type": float}, {"exact": False}, {"least_squares_breakpoints": 1.5}, {"solver_options": {"external_solver": "highs"}},
                   {"solver_options": {"presolve": "off"}}, {"G": fractional}, {"G": large}):
        m = model(**kwargs)
        assert m.external_solver == "highs" and m.exact is False, kwargs
        if kwargs.get("G") is not large:
            m.solve()
            assert m.is_solved() and m.is_valid_solution()
            if m.weight_type is int and "G" not in kwargs:
                assert m.get_objective_value() >= values[0] - 1e-6  # (HiGHS minimizes an approximation)
    # an ignored edge can have any flow value
    assert model(fractional, elements_to_ignore=[("a", "b")]).external_solver == "cpsat"
    # the default weight type: integers for integer flow values
    assert model(weight_type="auto").external_solver == "cpsat" and model(fractional, weight_type="auto").weight_type is float


@needs_ortools
def test_num_paths_optimization():
    model = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, stop_on_first_feasible=True, G=_graph(error=1), flow_attr="flow")
    assert model.solve() and model.model.external_solver == "cpsat"


def _node_graph():
    G = nx.DiGraph([(u, v) for u, v, _ in FLOW])
    for v, f in {"s": 13, "a": 6, "b": 9, "c": 12, "d": 6, "t": 13}.items():
        G.add_node(v, flow=f)
    return G


def _interval_graph(ub=0):
    G = nx.DiGraph()
    for u, v, f in FLOW:
        G.add_edge(u, v, lb=max(0, f - 1), ub=ub or f + 1)
    return G


@needs_ortools
def test_other_models(monkeypatch):
    interval = {"lowerbound_attr": "lb", "upperbound_attr": "ub"}
    makers = [
        lambda t: fp.MinInexactFlowDecomp(_interval_graph(), weight_type=t, **interval),
        lambda t: fp.MinInexactFlowDecomp(_interval_graph(float("inf")), weight_type=t, **interval),
        lambda t: fp.kInexactFlowDecomp(_interval_graph(), k=4, weight_type=t, **interval),
        lambda t: fp.kMinDiscordantNodes(_node_graph(), "flow", k=3, weight_type=t),
        lambda t: fp.kMinDiscordantNodesCycles(_node_graph(), "flow", k=3, weight_type=t),
        lambda t: fp.MinGenSet([2, 5, 7], total=9, weight_type=t),
        lambda t: fp.MinErrorFlow(_graph(error=1), "flow", weight_type=t, few_flow_values_epsilon=0.1),
    ]
    for make in makers:
        for weight_type, solver in ((int, "cpsat"), (float, "highs")):
            model = make(weight_type)
            assert model.external_solver == solver, type(model)
            model.solve()
            assert model.is_solved() and model.solve_statistics["external_solver"] == solver, type(model)
    model = fp.MinErrorFlow(_graph(error=1), "flow", weight_type=int)
    assert model.external_solver == "highs" and "few_flow_values_epsilon" in model.external_solver_reason
    model = fp.MinPathCoverCycles(_graph())
    assert (model.external_solver, model.external_solver_reason) == ("cpsat", "auto: no weights")
    assert model.solve()


@pytest.mark.parametrize("solver", ["highs", "auto"])
def test_discordant_nodes_when_the_path_cover_reaches_its_time_limit(solver, monkeypatch):
    from flowpaths import minpathcovercycles
    G = _node_graph()
    options = {"external_solver": solver}
    expected = fp.MinPathsMinDiscordantNodesCycles(G, "flow", solver_options=options)
    expected.solve()

    class Unsolved(fp.MinPathCoverCycles):
        def solve(self):
            time.sleep(self.solver_options["time_limit"] if self.solver_options["time_limit"] < 1 else 0)
            return False
    original = minpathcovercycles.MinPathCoverCycles
    monkeypatch.setattr("flowpaths.minpathsmindiscordantnodescycles.minpathcovercycles.MinPathCoverCycles", Unsolved)
    model = fp.MinPathsMinDiscordantNodesCycles(G, "flow", solver_options={**options, "time_limit": 0.5})
    monkeypatch.setattr("flowpaths.minpathsmindiscordantnodescycles.minpathcovercycles.MinPathCoverCycles", original)
    assert model.solve() and model.get_objective_value() == expected.get_objective_value()
    # not solved for another reason: infeasible, without an endless search
    monkeypatch.setattr("flowpaths.minpathsmindiscordantnodescycles.minpathcovercycles.MinPathCoverCycles", Unsolved)
    model = fp.MinPathsMinDiscordantNodesCycles(G, "flow", time_limit=60, solver_options=options)
    assert 0 < model.time_limit <= 60 and not model.solve()


@needs_ortools
def test_defaults_of_min_flow_decomp_with_cpsat():
    # three stages for hard instances are off by default with CP-SAT, and can be turned on
    from test_restricted_weights import random_graph
    keys = ("use_split_cut_scan_lowerbound", "optimize_with_split_weight_classes")
    G, _, _ = random_graph(5, n=14, num_paths=7, max_weight=20)
    for option in (None, True):
        options = {"optimize_with_greedy": False, **({} if option is None else dict.fromkeys((*keys, "optimize_with_restricted_weights_probe"), True))}
        model = fp.MinFlowDecomp(G, "flow", optimization_options=options, solver_options={"external_solver": "cpsat", "threads": 1})
        assert model.solve() and model.is_valid_solution()
        for key in keys:
            assert model._hard_mfd_gate(key, options.get(key)) == ("off: default with CP-SAT" if option is None else None)
        assert model._restricted_weights_probe_applies() is (option is True)

"""With node weights, a path (walk) of a single node is a path of the solution: it must not be removed as an empty one."""
import networkx as nx
import pytest

import flowpaths as fp

SO = {"external_solver": "highs", "threads": 1}


def _graph():
    # a -> b with flow 5, and the isolated node x with flow 7 (e.g. a transcript with a single exon)
    G = nx.DiGraph([("a", "b")])
    G.add_node("x")
    for v, f in dict(a=5, b=5, x=7).items():
        G.nodes[v]["flow"] = f
    return G


def _sorted(solution):
    sequences = solution["paths"] if "paths" in solution else solution["walks"]
    assert len(sequences) == len(solution["weights"])
    for key in ("_paths_internal", "_walks_internal", "slacks"):
        if key in solution:
            assert len(solution[key]) == len(sequences), key
    return sorted(zip(sequences, solution["weights"]))


EXPECTED = [(["a", "b"], 5), (["x"], 7)]
K_MODELS = [fp.kFlowDecomp, fp.kFlowDecompCycles, fp.kLeastAbsErrors, fp.kLeastAbsErrorsCycles, fp.kLeastSquares, fp.kLeastSquaresCycles,
            fp.kMinPathError, fp.kMinPathErrorCycles]


@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("cls", K_MODELS, ids=lambda c: c.__name__)
def test_k_models(cls, weight_type):
    model = cls(_graph(), "flow", k=2, flow_attr_origin="node", weight_type=weight_type, solver_options=SO)
    assert model.solve()
    solution = _sorted(model.get_solution())
    assert [p for p, _ in solution] == [p for p, _ in EXPECTED]
    # (kLeastSquares with HiGHS and float weights is an approximation)
    assert [w for _, w in solution] == pytest.approx([5, 7], abs=0.05)
    assert model.is_valid_solution()
    # again, from the cached solution
    assert [p for p, _ in _sorted(model.get_solution())] == [p for p, _ in EXPECTED]


@pytest.mark.parametrize("cls", [fp.kFlowDecomp, fp.kLeastAbsErrors, fp.kMinPathError], ids=lambda c: c.__name__)
def test_empty_paths_are_still_removed(cls):
    # allow_empty_paths and one path more than needed: the empty path is removed on request, the one of a single node is not
    key = {"remove_empty_paths": True}
    model = cls(_graph(), "flow", k=3, flow_attr_origin="node", weight_type=int, solver_options=SO,
                optimization_options={"allow_empty_paths": True, "optimize_with_greedy": False})
    assert model.solve()
    solution = _sorted(model.get_solution(**key))
    assert ["x"] in [p for p, _ in solution] and [] not in [p for p, _ in solution]
    assert sum(w for p, w in solution if p == ["x"]) == 7


@pytest.mark.parametrize("cls", [fp.kMinDiscordantNodes, fp.kMinDiscordantNodesCycles], ids=lambda c: c.__name__)
def test_discordant_nodes(cls):
    model = cls(_graph(), "flow", k=2, weight_type=int, discordance_tolerance=0.0, solver_options=SO)
    assert model.solve() and model.get_objective_value() == 0
    assert _sorted(model.get_solution()) == EXPECTED


@pytest.mark.parametrize("cls", [fp.MinPathsMinDiscordantNodes, fp.MinPathsMinDiscordantNodesCycles], ids=lambda c: c.__name__)
@pytest.mark.parametrize("connected", [False, True])
def test_min_paths_min_discordant_nodes(cls, connected):
    # as two components, and as one component in which x is an additional start and end
    G, options, expected = _graph(), {}, EXPECTED
    if connected:
        G.add_edge("x", "y")
        G.nodes["y"]["flow"] = 0
        G.add_edge("a", "y")
        options = dict(additional_starts=["x"], additional_ends=["x"])
    model = cls(G, "flow", weight_type=int, discordance_tolerance=0.0, solver_options=SO, **options)
    assert model.solve()
    if connected:
        assert any(p == ["x"] for p, w in _sorted(model.get_solution()) if w > 0) or model.get_objective_value() == 0
    else:
        assert _sorted(model.get_solution()) == expected


def test_graph_of_a_single_node():
    G = nx.DiGraph()
    G.add_node("x", flow=7)
    for cls in (fp.MinPathsMinDiscordantNodes, fp.MinPathsMinDiscordantNodesCycles):
        model = cls(G, "flow", weight_type=int, solver_options=SO)
        assert model.solve()
        assert _sorted(model.get_solution()) == [(["x"], 7)]


@pytest.mark.parametrize("model_type", [fp.kLeastAbsErrors, fp.kMinPathError, fp.kLeastAbsErrorsCycles], ids=lambda c: c.__name__)
def test_num_paths_optimization(model_type):
    model = fp.NumPathsOptimization(model_type, stop_on_delta_abs=0, G=_graph(), flow_attr="flow", flow_attr_origin="node", weight_type=int, solver_options=SO)
    assert model.solve()
    for remove in (False, True):
        assert _sorted(model.get_solution(remove_empty_paths=remove)) == EXPECTED


@pytest.mark.parametrize("cls", [fp.MinFlowDecomp, fp.MinFlowDecompCycles], ids=lambda c: c.__name__)
def test_min_flow_decomposition(cls):
    model = cls(_graph(), "flow", flow_attr_origin="node", weight_type=int, solver_options=SO)
    assert model.solve()
    assert _sorted(model.get_solution()) == EXPECTED

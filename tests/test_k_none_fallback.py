"""
E27: with k=None and subpath (subset) constraints, k is the constrained width, computed by MinPathCover(Cycles). If this
does not finish within the time limit, the models do not raise: they use the number of paths of the best cover found
(the incumbent), or else the width without the constraints, with a warning. The timeouts are simulated.
"""
import networkx as nx
import pytest
import flowpaths as fp
import flowpaths.minpathcover as mpc
import flowpaths.minpathcovercycles as mpcc

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}


def x_graph(cyclic=False):
    # The four combinations a-b-c, a-b-e, d-b-c, d-b-e are constraints: constrained width 4, width 2
    G = nx.DiGraph()
    for u, v in [("a", "b"), ("d", "b"), ("b", "c"), ("b", "e")]:
        G.add_edge(u, v, flow=2)
    if cyclic:
        G.add_edge("b", "x", flow=1)
        G.add_edge("x", "b", flow=1)
    constraints = [[("a", "b"), ("b", "c")], [("a", "b"), ("b", "e")], [("d", "b"), ("b", "c")], [("d", "b"), ("b", "e")]]
    return G, constraints


def timing_out(cls, incumbent_k):
    """Replaces cls.solve by a solve that stops at the time limit, with (or without) a cover of incumbent_k paths."""
    def solve(self):
        self._incumbent_k = incumbent_k
        self._is_solved = False
        return False
    return solve


@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("incumbent_k", [5, 2, None])
def test_get_width_falls_back(monkeypatch, cyclic, incumbent_k):
    G, constraints = x_graph(cyclic)
    cls = mpcc.MinPathCoverCycles if cyclic else mpc.MinPathCover
    stG = fp.stDiGraph(G) if cyclic else fp.stDAG(G)
    key = "subset_constraints" if cyclic else "subpath_constraints"
    assert stG.get_width(**{key: constraints}, solver_options=SOLVER_OPTIONS) == 4
    assert stG.constrained_width_statistics["constrained_width_status"] == "optimal"

    monkeypatch.setattr(cls, "solve", timing_out(cls, incumbent_k))
    with pytest.raises(ValueError):
        stG.get_width(**{key: constraints}, solver_options=SOLVER_OPTIONS)
    width = stG.get_width(**{key: constraints}, solver_options=SOLVER_OPTIONS, on_timeout="fallback")
    if incumbent_k is not None:
        assert width == incumbent_k
        # A cover of the size of the width without the constraints (a lower bound) is optimal
        expected = "optimal" if incumbent_k == stG.get_width() else "incumbent"
        assert stG.constrained_width_statistics["constrained_width_status"] == expected
    else:
        assert width == stG.get_width()
        assert stG.constrained_width_statistics["constrained_width_status"] == "unconstrained_fallback"


@pytest.mark.parametrize("cyclic", [False, True])
def test_models_with_k_none_do_not_raise(monkeypatch, cyclic):
    G, constraints = x_graph(cyclic)
    cls = mpcc.MinPathCoverCycles if cyclic else mpc.MinPathCover
    models = [fp.kLeastAbsErrorsCycles, fp.kMinPathErrorCycles] if cyclic else [fp.kLeastAbsErrors, fp.kMinPathError]
    key = "subset_constraints" if cyclic else "subpath_constraints"
    monkeypatch.setattr(cls, "solve", timing_out(cls, 4))
    for model_class in models:
        model = model_class(G, flow_attr="flow", k=None, weight_type=int, solver_options=SOLVER_OPTIONS,
                            optimization_options={"optimize_with_component_split": False}, **{key: constraints})
        assert model.k == 4
        model.solve()
        assert model.is_solved()
        assert model.solve_statistics["constrained_width_status"] == "incumbent"


def test_min_path_cover_keeps_the_incumbent_k():
    # A real timeout is not reproducible in a test; the incumbent k is recorded only on a timeout
    G, constraints = x_graph()
    model = fp.MinPathCover(G, subpath_constraints=constraints, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved() and model.get_objective_value() == 4
    assert model.get_incumbent_k() is None

"""Regression cases for the corrections that followed the review of the shortcut fixes."""
import networkx as nx
import pytest

import flowpaths as fp


SOLVER = {"external_solver": "highs", "threads": 1, "tolerance": 1e-6}


def graph(*edges):
    g = nx.DiGraph()
    g.add_weighted_edges_from(edges, weight="f")
    return g


@pytest.mark.parametrize("edges", [
    [("s", "a", 2.5), ("a", "t", 2.5)],
    [("s", "a", 2.5), ("a", "t", 2.5), ("s", "b", 1.5), ("b", "t", 1.5)],
    [("s", "a", 1_000_000_000.25), ("a", "t", 1_000_000_000.25)],
])
def test_greedy_respects_integer_weights(edges):
    # A fractional flow has no decomposition with integer weights; the greedy shortcut returned its bottlenecks.
    g = graph(*edges)
    for k in (1, 2):
        model = fp.kFlowDecomp(g, "f", k=k, weight_type=int, solver_options=SOLVER)
        assert not model.solve()
    assert not fp.MinFlowDecomp(g, "f", weight_type=int, solver_options=SOLVER).solve()
    # with float weights the greedy still answers
    model = fp.MinFlowDecomp(g, "f", weight_type=float, solver_options=SOLVER)
    assert model.solve()
    assert "greedy_solve_time" in model.solve_statistics


def test_greedy_keeps_integral_float_observations():
    g = graph(("s", "a", 2.0), ("a", "t", 2.0), ("s", "b", 3.0), ("b", "t", 3.0))
    model = fp.kFlowDecomp(g, "f", k=2, weight_type=int, solver_options=SOLVER)
    assert model.solve()
    assert "greedy_solve_time" in model.solve_statistics
    assert sorted(model.get_solution()["weights"]) == [2, 3]


def diamond(top, bottom):
    return graph(("0", "1", top), ("1", "3", top), ("0", "2", bottom), ("2", "3", bottom))


def test_single_zero_weight_witness_on_wide_graph():
    # Nothing must be covered (all flows are zero), so the width 2 of the graph is not a lower bound: one witness of
    # the constraint suffices. Before, the search started at k = 2 and returned two copies of the witness.
    model = fp.MinFlowDecomp(diamond(0, 0), "f", weight_type=int, subpath_constraints=[[("0", "1")]],
                             subpath_constraints_min_weight=0, solver_options=SOLVER)
    assert model.solve()
    assert model.get_solution() == {"paths": [["0", "1", "3"]], "weights": [0]}
    assert model.get_objective_value() == 1


def test_two_incompatible_zero_weight_witnesses():
    model = fp.MinFlowDecomp(diamond(0, 0), "f", weight_type=int,
                             subpath_constraints=[[("0", "1")], [("2", "3")]],
                             subpath_constraints_min_weight=0, solver_options=SOLVER)
    assert model.solve()
    assert sorted(model.get_solution()["paths"]) == [["0", "1", "3"], ["0", "2", "3"]]
    assert model.get_solution()["weights"] == [0, 0]


def test_single_witness_when_every_edge_is_ignored():
    g = diamond(3, 4)
    model = fp.MinFlowDecomp(g, "f", weight_type=int, elements_to_ignore=list(g.edges),
                             subpath_constraints=[[("0", "1")]], solver_options=SOLVER)
    assert model.solve()
    assert model.get_solution()["paths"] == [["0", "1", "3"]]


def test_zero_flow_without_constraints_has_no_paths():
    model = fp.MinFlowDecomp(diamond(0, 0), "f", weight_type=int, solver_options=SOLVER)
    assert model.solve()
    assert model.get_solution() == {"paths": [], "weights": []}


@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kMinPathError, fp.kLeastSquares])
def test_float_flow_keeps_zero_loss_certificate(cls):
    # A flow in real arithmetic whose float sums differ in the last place: 0.1 + 0.2 != 0.3 and 0.3 - 0.1 != 0.2.
    g = graph(("s", "a", 0.1), ("a", "v", 0.1), ("s", "b", 0.2), ("b", "v", 0.2), ("v", "c", 0.3), ("c", "t", 0.3))
    model = cls(g, "f", k=2, weight_type=float, solver_options=SOLVER,
                optimization_options={"optimize_with_smallk_loss_dp": False})
    assert model.solve()
    assert model.solve_statistics["exact_flow"]["certificate"] is not None
    assert model.get_objective_value() <= 1e-16


@pytest.mark.parametrize("delta", [2.0 ** -20, 2.0 ** -22])
def test_representable_residual_is_not_rounding(delta):
    # The residual is a few units in the last place of 1e9 (1.2e-7), yet exactly representable: it is a loss
    # (one path has no rounding).
    f = 1_000_000_000.0
    assert f + delta != f
    g = graph(("s", "a", f), ("a", "b", f + delta), ("b", "t", f + delta))
    model = fp.kLeastAbsErrors(g, "f", k=1, weight_type=float, solver_options=SOLVER,
                               optimization_options={"optimize_with_smallk_loss_dp": False})
    model.solve()
    assert model.solve_statistics["exact_flow"].get("certificate") is None


def test_float_tie_is_the_same_with_and_without_delta_bounds():
    # OPT(3) = OPT(4) = 12.4 up to the last bits of the float losses. The rule stops at k = 3 in both modes
    # (before, only the mode with bounds allowed for the roundoff, and the other one went on to k = 5).
    g = graph(("0", "1", 0.0), ("0", "2", 1.5), ("1", "2", 0.2), ("2", "3", 0.3), ("2", "4", 13.6), ("3", "4", 0.3),
              ("4", "5", 1.7999999999999998))
    selected = {}
    for bounds in (True, False):
        model = fp.NumPathsOptimization(
            fp.kLeastAbsErrors, G=g, flow_attr="f", weight_type=float, stop_on_delta_abs=0, max_num_paths=6,
            solver_options=SOLVER, optimization_options={"optimize_with_delta_bounds": bounds},
        )
        assert model.solve()
        selected[bounds] = model.model.k
        assert model.get_objective_value() == pytest.approx(12.4)
    assert selected == {True: 3, False: 3}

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


def _global_ignored_bound(bounds, ignored):
    # the bound that every ignored edge had before: all observed traversals, one mark per ignored edge, two ends
    return sum(max(1, -(-b // 1)) for e, b in bounds.items() if e not in ignored) + len(ignored) + 2


def test_ignored_edges_are_bounded_within_their_component():
    from flowpaths.abstractwalkmodeldigraph import AbstractWalkModelDiGraph

    # two cycles joined by a bridge: the large flow of the second cycle does not bound the ignored edge of the first
    bounds = {("s", "a"): 1, ("a", "b"): 3, ("b", "a"): 0, ("b", "c"): 1, ("c", "d"): 1000, ("d", "c"): 0, ("d", "t"): 1}
    ignored = [("b", "a"), ("d", "c")]
    result = AbstractWalkModelDiGraph.get_walk_multiplicity_bounds(bounds, int, 1, ignored_edges=ignored)
    assert result[("b", "a")] == 3 and result[("d", "c")] == 1000
    assert _global_ignored_bound(bounds, ignored) == 1010
    # an ignored edge between two ignored edges takes the bound of its component (nothing tighter is known)
    bounds = {("s", "a"): 1, ("a", "b"): 0, ("b", "c"): 0, ("c", "a"): 0, ("a", "d"): 4, ("d", "a"): 4, ("a", "t"): 1}
    ignored = [("a", "b"), ("b", "c"), ("c", "a")]
    result = AbstractWalkModelDiGraph.get_walk_multiplicity_bounds(bounds, int, 1, ignored_edges=ignored)
    assert all(result[e] == 8 + 3 for e in ignored)


@pytest.mark.parametrize("seed", range(40))
def test_ignored_bounds_never_exceed_the_global_bound(seed):
    import random
    from flowpaths.abstractwalkmodeldigraph import AbstractWalkModelDiGraph

    rng = random.Random(seed)
    n = rng.randint(3, 9)
    edges = {(str(u), str(v)) for u in range(n) for v in range(n) if u != v and rng.random() < 0.3}
    if not edges:
        return
    bounds = {e: rng.choice([0, 1, 2, 2.5, 7, 40]) for e in sorted(edges)}
    ignored = [e for e in sorted(edges) if rng.random() < 0.4]
    result = AbstractWalkModelDiGraph.get_walk_multiplicity_bounds(bounds, int, 1, ignored_edges=ignored)
    plain = AbstractWalkModelDiGraph.get_walk_multiplicity_bounds(bounds, int, 1)
    for e in bounds:
        if e in ignored:
            assert 1 <= result[e] <= _global_ignored_bound(bounds, ignored) and result[e] == int(result[e])
        else:
            assert result[e] == plain[e]


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("weight_type", [int, float])
def test_ignored_return_edge_repeats_as_often_as_the_loop(solver, weight_type):
    # The loop a -> b carries 5 units on a single entry and exit: its ignored return edge is traversed 4 times.
    g = graph(("s", "a", 1), ("a", "b", 5), ("b", "a", 0), ("b", "t", 1))
    options = dict(SOLVER, external_solver=solver)
    model = fp.kFlowDecompCycles(g, "f", k=1, weight_type=weight_type, elements_to_ignore=[("b", "a")],
                                 solver_options=options)
    assert model.edge_upper_bounds[("b", "a")] == 5
    assert model.solve() and model.is_valid_solution()
    walk = model.get_solution()["walks"][0]
    assert sum(1 for edge in zip(walk, walk[1:]) if edge == ("b", "a")) == 4
    model = fp.MinFlowDecompCycles(g, "f", weight_type=weight_type, elements_to_ignore=[("b", "a")],
                                   solver_options=options)
    assert model.solve() and len(model.get_solution()["walks"]) == 1


class _ScriptedModel:
    """A model whose optimum for k paths is scripted: an approximate model (least squares with HiGHS) or a solver
    gap can give a larger objective for more paths."""
    values = {}

    def __init__(self, G=None, k=1, **kwargs):
        self.k, self.solve_statistics = k, {}

    def get_lowerbound_k(self):
        return 1

    def solve(self):
        return True

    def is_solved(self):
        return True

    def get_objective_value(self):
        return self.values[self.k]

    def get_solution(self, remove_empty_paths=False):
        return {"paths": [["s", "t"]] * self.k, "weights": [1] * self.k}


@pytest.mark.parametrize("rule", [{"stop_on_delta_abs": 0}, {"stop_on_delta_abs": 2}, {"stop_on_delta_rel": 0.0}])
def test_delta_rule_stops_when_the_objective_increases(rule):
    # OPT(2) = 53233 < OPT(3) = 53236 = OPT(4): k = 3 does not improve on k = 2, so the rule returns k = 2.
    # (It compared |OPT(k) - OPT(k + 1)|, so the increase of 3 counted as a change, and it returned k = 3, with one more
    # path and a larger objective; the documentation and the rule with bounds are one-sided.)
    _ScriptedModel.values = {1: 53329, 2: 53233, 3: 53236, 4: 53236, 5: 50000}
    model = fp.NumPathsOptimization(_ScriptedModel, G=graph(("s", "t", 1)), max_num_paths=5, **rule)
    assert model.solve()
    assert model.model.k == 2 and model.get_objective_value() == 53233


@pytest.mark.parametrize("rule,selected", [({"stop_on_delta_abs": 0}, 3), ({"stop_on_delta_abs": 5}, 2),
                                           ({"stop_on_delta_rel": 0.1}, 1), ({"stop_on_delta_rel": 0.01}, 3)])
def test_delta_rule_on_decreasing_objectives_is_unchanged(rule, selected):
    _ScriptedModel.values = {1: 100, 2: 92, 3: 88, 4: 88, 5: 80}
    model = fp.NumPathsOptimization(_ScriptedModel, G=graph(("s", "t", 1)), max_num_paths=5, **rule)
    assert model.solve() and model.model.k == selected

"""Traversal bounds of the cyclic (walk) models. Edges in elements_to_ignore have no observed flow, so the old
bound k * max flow did not hold: a single walk may need to repeat an ignored connector (C3). The new bound marks
every observed traversal and one occurrence of each ignored edge; removing ignored-only closed subwalks between
marks keeps all observed traversals and the support, so N + |I| + 2 traversals suffice (N = sum of the observed
bounds). Zero-weight witnesses of subset constraints of minimum weight 0 get the structural bound |E| + 2."""
import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.abstractwalkmodeldigraph import AbstractWalkModelDiGraph


def gurobi_available() -> bool:
    try:
        import gurobipy
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])


def options(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 10, "tolerance": 1e-6}


solver_options = options


def bridge_graph(flow=1):
    # One walk s,h,a,b,h,a,c,h,t (weight 1) explains a->b = a->c = 1; it uses the ignored h->a twice.
    G = nx.DiGraph()
    G.add_edges_from([("s", "h"), ("h", "a"), ("a", "b"), ("b", "h"), ("a", "c"), ("c", "h"), ("h", "t")], flow=flow)
    return G


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
def test_ignored_cyclic_bridge_can_repeat(solver, weight_type):
    G = nx.DiGraph()
    G.add_edges_from([("s", "h"), ("h", "a"), ("a", "b"), ("b", "h"),
                      ("a", "c"), ("c", "h"), ("h", "t")], flow=1)
    ignored = [e for e in G.edges if e not in [("a", "b"), ("a", "c")]]
    m = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=weight_type,
                             elements_to_ignore=ignored, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert len(m.get_solution()["walks"]) == 1

@pytest.mark.parametrize("solver", SOLVERS)
def test_zero_weight_subset_witness_keeps_support(solver):
    G = nx.DiGraph()
    G.add_edges_from([("s", "h"), ("h", "a"), ("a", "b"), ("b", "h"),
                      ("a", "c"), ("c", "h"), ("h", "t")], flow=0)
    m = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=int,
                             subset_constraints=[[("a", "b"), ("a", "c")]], subset_constraints_min_weight=0,
                             solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_solution()["weights"] == [0]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cls", [fp.kLeastAbsErrorsCycles, fp.kMinPathErrorCycles, fp.kLeastSquaresCycles])
@pytest.mark.parametrize("weight_type", [int, float])
def test_noisy_models_may_repeat_ignored_connector(solver, cls, weight_type):
    """Only a->b and a->c are observed (flow 1); the walk above explains both exactly, so the optimum is 0 at
    k = 1 (with the old bound of the ignored h->a, one walk covers only one of them: objective 1)."""
    G = bridge_graph()
    ignored = [e for e in G.edges if e not in [("a", "b"), ("a", "c")]]
    m = cls(G, "flow", k=1, weight_type=weight_type, elements_to_ignore=ignored, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(0, abs=2e-6)


def test_multiplicity_bounds_of_ignored_edges():
    bounds = {("s", "h"): 0, ("h", "a"): 0, ("a", "b"): 1, ("b", "h"): 0, ("a", "c"): 1.5, ("c", "h"): 0, ("h", "t"): 0}
    ignored = [e for e in bounds if e not in [("a", "b"), ("a", "c")]]
    result = AbstractWalkModelDiGraph.get_walk_multiplicity_bounds(bounds, int, 1, ignored_edges=ignored)
    # observed: ceil of the bounds (at least 1); ignored edges of the component {h, a, b, c}: at most
    # N_S + |I_S| = (1 + 2) + 3 = 6, and at most the bounds of the edges leaving their head or entering their tail
    assert result[("a", "b")] == 1 and result[("a", "c")] == 2
    assert result[("h", "a")] == 3 and result[("b", "h")] == 1 and result[("c", "h")] == 2
    assert result[("s", "h")] == 1 and result[("h", "t")] == 1
    result = AbstractWalkModelDiGraph.get_walk_multiplicity_bounds(bounds, int, 1, preserve_zero_weight_support=True)
    assert all(value == len(bounds) + 2 for value in result.values())
    # without ignored edges and zero-weight witnesses: the old bounds (rounded up)
    assert AbstractWalkModelDiGraph.get_walk_multiplicity_bounds(bounds, int, 1) == {
        e: max(1, -(-b // 1)) for e, b in bounds.items()}

"""Traversal bounds of the cyclic (walk) models. Edges in elements_to_ignore have no observed flow, so the old
bound k * max flow did not hold: a single walk may need to repeat an ignored connector (C3). The new bound marks
every observed traversal and one occurrence of each ignored edge; removing ignored-only closed subwalks between
marks keeps all observed traversals and the support, so N + |I| + 2 traversals suffice (N = sum of the observed
bounds). Zero-weight witnesses of subset constraints of minimum weight 0 get the structural bound |E| + 2.

The opt-in explicit domains (walk_multiplicity_cap, walk_positive_weight_floor) define the bounded problem that
is solved; they are checked against hand-derived optima and an enumeration of all bounded walks."""
from collections import Counter
import itertools
import math
import random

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
    # observed: ceil of the bounds (at least 1); ignored: N + |I| + 2 = (1 + 2) + 5 + 2
    assert result[("a", "b")] == 1 and result[("a", "c")] == 2
    assert all(result[e] == 10 for e in ignored)
    result = AbstractWalkModelDiGraph.get_walk_multiplicity_bounds(bounds, int, 1, preserve_zero_weight_support=True)
    assert all(value == len(bounds) + 2 for value in result.values())
    # without ignored edges and zero-weight witnesses: the old bounds (rounded up)
    assert AbstractWalkModelDiGraph.get_walk_multiplicity_bounds(bounds, int, 1) == {
        e: max(1, -(-b // 1)) for e, b in bounds.items()}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("contract", [{"walk_multiplicity_cap": 3}, {"walk_positive_weight_floor": .5}])
def test_explicit_cyclic_contract_keeps_fractional_exact_walk(solver, contract):
    G = nx.DiGraph()
    for u, v, flow in [("s", "a", 0), ("a", "b", 1), ("b", "a", 1),
                       ("a", "c", 1.5), ("c", "a", 1.5), ("a", "t", 0)]:
        G.add_edge(u, v, flow=flow)
    m = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=float,
                             elements_to_ignore=[("s", "a"), ("a", "t")],
                             optimization_options=contract, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_solution()["weights"] == pytest.approx([.5])
    assert m.solve_statistics["walk_domain_completeness_certified"]

@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cls", [fp.kLeastAbsErrorsCycles, fp.kLeastSquaresCycles, fp.kMinPathErrorCycles])
def test_noisy_integer_walk_may_overexplain_observed_corridor(solver, cls):
    G = nx.DiGraph()
    G.add_edges_from([("s", "h"), ("h", "a"), ("a", "b"), ("b", "h"),
                      ("a", "c"), ("c", "h"), ("h", "t")], flow=1)
    counted = {("h", "a"), ("a", "b"), ("a", "c")}
    m = cls(G, "flow", k=1, weight_type=int,
            subset_constraints=[[("a", "b"), ("a", "c")]],
            elements_to_ignore=list(set(G.edges) - counted),
            optimization_options={"walk_multiplicity_cap": 2}, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(1, abs=2e-6)

@pytest.mark.parametrize("solver", SOLVERS)
def test_zero_explicit_cap_forbids_acyclic_edges(solver):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    m = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=int,
                             optimization_options={"walk_multiplicity_cap": 0}, solver_options=options(solver))
    assert not m.solve()
    assert m.solver.get_model_status() == m.solver.infeasible_status

def disjoint_cycles():
    graph = nx.DiGraph()
    for component in range(2):
        for u, v in [("s", "a"), ("a", "b"), ("b", "a"), ("a", "t")]:
            graph.add_edge(str(component)+u, str(component)+v, flow=1)
    return graph

@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("kind", ["kLeastAbsErrorsCycles", "kMinPathErrorCycles", "MinFlowDecompCycles"])
@pytest.mark.parametrize("cap_kind", ["full", "scc", "forbidden", "scalar"])
def test_component_domains_keep_explicit_caps(solver, kind, cap_kind):
    graph = disjoint_cycles()
    cap = {edge: 2 for edge in graph.edges()}
    if cap_kind == "scc":
        cap = {edge: bound for edge, bound in cap.items() if edge[0][-1] in "ab" and edge[1][-1] in "ab"}
    elif cap_kind == "forbidden":
        cap['0a', '0b'] = 0
    elif cap_kind == "scalar":
        cap = 2
    minimum = kind == "MinFlowDecompCycles"
    model = getattr(fp, kind)(graph, "flow", **({} if minimum else {"k": 3}), weight_type=int,
                             optimization_options=dict(walk_multiplicity_cap=cap,
                                 optimize_with_component_split=True, optimize_with_component_dp=True),
                             solver_options=solver_options(solver))
    solved = model.solve()
    # Each component has the explicit one-cycle walk of weight1. Forbidding an
    # observed cycle edge excludes exact/MPE solutions, and costs two LAE units.
    if cap_kind == "forbidden" and kind != "kLeastAbsErrorsCycles":
        assert not solved
        return
    assert solved and model.is_valid_solution()
    assert model.get_objective_value() == pytest.approx(2 if minimum or cap_kind == "forbidden" else 0)
    for walk in model.get_solution()['walks']:
        counts = Counter(zip(walk, walk[1:]))
        assert all(count <= (cap if isinstance(cap, int) else cap.get(edge, 1)) for edge, count in counts.items())

def enumerate_walks(graph, cap):
    """Enumerate actual sequences; no circulation or flowpaths encoding used."""
    def extend(path, counts):
        if path[-1] == 't':
            yield Counter(counts)
            return
        for nxt in graph.successors(path[-1]):
            edge = path[-1], nxt
            if counts[edge] < cap:
                counts[edge] += 1
                yield from extend(path+[nxt], counts)
                counts[edge] -= 1
    yield from extend(['s'], Counter())

@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("loss", ["lae", "mpe"])
def test_enumerated_bounded_walk_oracle(solver, loss):
    rng = random.Random(20261017)
    for trial in range(24):
        graph = nx.DiGraph()
        edges = [('s', 'a'), ('a', 'b'), ('b', 'a'), ('a', 't')]
        if trial % 2:
            edges += [('a', 'c'), ('c', 'a')]
        for edge in edges:
            graph.add_edge(*edge, flow=rng.choice([0, .25, .5, 1, 1.5, 2, 3]))
        cap = 1 + trial % 3
        weights = range(1+math.ceil(max(graph.edges[e]['flow'] for e in edges)))
        best = math.inf
        for counts, weight in itertools.product(enumerate_walks(graph, cap), weights):
            if loss == 'lae':
                cost = sum(abs(graph.edges[e]['flow']-counts[e]*weight) for e in edges)
            else:
                if any(counts[e] == 0 and graph.edges[e]['flow'] > 0 for e in edges):
                    continue
                cost = math.ceil(max((abs(graph.edges[e]['flow']-counts[e]*weight)/counts[e]
                                      for e in edges if counts[e]), default=0)-1e-9)
            best = min(best, cost)
        cls = fp.kLeastAbsErrorsCycles if loss == 'lae' else fp.kMinPathErrorCycles
        model = cls(graph, "flow", k=1, weight_type=int,
                    optimization_options=dict(walk_multiplicity_cap=cap,
                                              optimize_with_unitig_contraction=bool(trial % 2)),
                    solver_options=solver_options(solver))
        assert model.solve() and model.is_valid_solution(), (loss, trial)
        assert model.get_objective_value() == pytest.approx(best, abs=2e-6), (loss, trial, dict(graph.edges))


@pytest.mark.parametrize("solver", SOLVERS)
def test_least_squares_cycles_product_cap_is_multiplicity_times_weight(solver):
    """Two cycles a,h,b,a and a,h,c,a share a->h; the subset constraint [(h,b), (h,c)] with minimum weight 10 forces
    one walk s,a,h,b,a,h,c,a,t of weight 10, which explains 20 on a->h: 6 * 9^2 + 19^2 = 847. The old product cap
    (the weight cap 10) made the model infeasible."""
    G = nx.DiGraph()
    G.add_edges_from([("s", "a"), ("a", "h"), ("h", "b"), ("b", "a"), ("h", "c"), ("c", "a"), ("a", "t")], flow=1)
    m = fp.kLeastSquaresCycles(G, "flow", k=1, weight_type=int, subset_constraints=[[("h", "b"), ("h", "c")]],
                               subset_constraints_min_weight=10, optimization_options={"walk_multiplicity_cap": 2},
                               solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(847)
    assert m.get_solution()["weights"] == [10]


def test_declared_domain_statistics():
    G = bridge_graph()
    legacy = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=float)
    assert legacy.solve_statistics["walk_multiplicity_domain"] == "legacy_flow_derived_bounds_unverified"
    assert not legacy.solve_statistics["walk_domain_completeness_certified"]
    exact_int = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=int)
    assert exact_int.solve_statistics["walk_domain_completeness_certified"]
    capped = fp.kLeastAbsErrorsCycles(G, "flow", k=1, optimization_options={"walk_multiplicity_cap": 2})
    assert capped.solve_statistics["walk_multiplicity_domain"] == "explicit_bounded_walks"
    with pytest.raises(ValueError):
        fp.kLeastAbsErrorsCycles(G, "flow", k=1, optimization_options={"walk_positive_weight_floor": .5})
    with pytest.raises(ValueError):
        fp.kFlowDecompCycles(G, "flow", k=1, optimization_options={"walk_multiplicity_cap": 1.5})


@pytest.mark.parametrize("solver", SOLVERS)
def test_positive_weight_floor_is_enforced(solver):
    """walk_positive_weight_floor = .5 restricts every weight to {0} or [.5, W]: the flow .3 on a path cannot be
    decomposed (with any k), while the floor .3 admits the single walk of weight .3."""
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=.3)
    G.add_edge("a", "t", flow=.3)
    m = fp.kFlowDecompCycles(G, "flow", k=2, weight_type=float,
                             optimization_options={"walk_positive_weight_floor": .5}, solver_options=options(solver))
    assert not m.solve()
    m = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=float,
                             optimization_options={"walk_positive_weight_floor": .3}, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_solution()["weights"] == pytest.approx([.3])


@pytest.mark.parametrize("solver", SOLVERS)
def test_explicit_cap_mapping_is_validated_before_component_split(solver):
    """A per-edge cap mapping is validated on the whole graph before it is projected to the components: an
    edge outside the graph is an error, not silently dropped."""
    cap = {edge: 2 for edge in disjoint_cycles().edges()}
    cap[("0a", "1b")] = 2
    with pytest.raises(ValueError):
        fp.MinFlowDecompCycles(disjoint_cycles(), "flow", weight_type=int,
                               optimization_options={"walk_multiplicity_cap": cap,
                                                     "optimize_with_component_split": True},
                               solver_options=options(solver)).solve()

"""Independent witnesses and exhaustive finite-walk checks for the second audit."""
from collections import Counter
import itertools
import math
import os
import random

import networkx as nx
import pytest

import flowpaths as fp

SOLVERS = os.environ.get("AUDIT_SOLVERS", "highs").split(",")


def solver_options(solver):
    return dict(external_solver=solver, threads=1, tolerance=1e-6, time_limit=15)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cyclic", [False, True])
def test_float_least_squares_default_constraint_minimum(solver, cyclic):
    # The unique path of weight 2 fits both observations exactly; nonnegative
    # squared loss proves optimality without consulting another formulation.
    # Leave the constraint minimum at its public default, which previously
    # raised NameError during the default float-weight constructor.
    graph = nx.DiGraph()
    graph.add_edge('s', 'v', flow=2)
    graph.add_edge('v', 't', flow=2)
    model_type = fp.kLeastSquaresCycles if cyclic else fp.kLeastSquares
    constraints = {'subset_constraints' if cyclic else 'subpath_constraints':
                   [[('s', 'v'), ('v', 't')]]}
    model = model_type(graph, 'flow', k=1, **constraints,
        solver_options=solver_options(solver))
    assert model.solve() and model.is_valid_solution()
    solution = model.get_solution()
    assert model.get_objective_value() == pytest.approx(0, abs=1e-6)
    assert solution['walks' if cyclic else 'paths'] == [['s', 'v', 't']]
    # Replay the squared loss directly. An objective tolerance of epsilon only
    # bounds the weight error by sqrt(epsilon / 2), not by epsilon itself.
    assert len(solution['weights']) == 1
    assert 2 * (solution['weights'][0] - 2) ** 2 <= 1e-6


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


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("components", [1, 2])
def test_mfd_keeps_required_zero_weight_witnesses(solver, cyclic, components):
    graph = nx.DiGraph()
    constraints = []
    for component in range(components):
        edge = (str(component)+"a", str(component)+"b")
        graph.add_edge(*edge, flow=0)
        constraints.append([edge])
    cls = fp.MinFlowDecompCycles if cyclic else fp.MinFlowDecomp
    prefix = "subset" if cyclic else "subpath"
    model = cls(graph, "flow", **{prefix+"_constraints": constraints, prefix+"_constraints_min_weight": 0},
                solver_options=solver_options(solver))
    assert model.solve() and model.is_valid_solution()
    solution = model.get_solution()
    walks = solution['walks' if cyclic else 'paths']
    assert model.get_objective_value() == components  # disconnected witnesses cannot share a path
    assert all(any(set(constraint) <= set(zip(walk, walk[1:])) for walk in walks) for constraint in constraints)
    assert all(weight == 0 for weight in solution['weights'])


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
def test_cyclic_minimum_search_can_exceed_edge_count(solver, weight_type):
    graph = nx.DiGraph()
    for stage in range(4):
        for edge in [(str(stage), str(stage+1)), (str(stage), 'b'+str(stage)), ('b'+str(stage), str(stage+1))]:
            graph.add_edge(*edge, flow=8)
    paths = list(nx.all_simple_paths(graph, '0', '4'))
    constraints = [list(zip(path, path[1:])) for path in paths]
    assert len(paths) == 16 > graph.number_of_edges()
    # Every complete source-sink constraint requires its own distinct walk, so16
    # is an independent lower bound; their unit-weight family attains it exactly.
    assert all(sum(edge in constraint for constraint in constraints) == graph.edges[edge]['flow'] for edge in graph.edges)
    model = fp.MinFlowDecompCycles(graph, "flow", weight_type=weight_type, subset_constraints=constraints,
        optimization_options=dict(lowerbound_k=16, walk_multiplicity_cap=1), solver_options=solver_options(solver))
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 16


@pytest.mark.parametrize("solver", SOLVERS)
def test_all_ignored_cyclic_minimum_keeps_witness(solver):
    graph = nx.DiGraph()
    graph.add_edge('a', 'b', flow=1)
    model = fp.MinFlowDecompCycles(graph, "flow", subset_constraints=[[('a', 'b')]],
        elements_to_ignore=[('a', 'b')], subset_constraints_min_weight=10,
        solver_options=solver_options(solver))
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 1
    assert model.get_solution()['weights'] == [10]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("kind", ["kLeastAbsErrors", "kLeastAbsErrorsCycles", "kLeastSquares"])
@pytest.mark.parametrize("annotated", [False, True])
def test_component_residuals_are_real_when_weights_are_integer(solver, kind, annotated):
    if annotated and kind != "kLeastAbsErrors":
        pytest.skip("only LAE supports fixed annotation residual reduction")
    graph = nx.DiGraph()
    graph.add_edge('a', 'b', flow=.25)
    graph.add_edge('c', 'd', flow=1)
    extra = {}
    if annotated:
        graph.add_edge('e', 'f', flow=.5)
        extra = dict(annotated_paths=[['e', 'f']], annotated_paths_weights=[.75])
    model = getattr(fp, kind)(graph, "flow", k=1, weight_type=int,
                             optimization_options=dict(optimize_with_component_dp=True),
                             solver_options=solver_options(solver), **extra)
    assert model.solve() and model.is_valid_solution()
    assert model.get_solution()['edge_errors']['a', 'b'] == pytest.approx(.25)
    if annotated:
        assert model.get_solution()['edge_errors']['e', 'f'] == pytest.approx(.25)
    expected = (.25**2 if kind == "kLeastSquares" else .25) + (.25 if annotated else 0)
    assert model.get_objective_value() == pytest.approx(expected)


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
def test_generating_set_build_uses_shared_deadline(solver, monkeypatch):
    import time
    from flowpaths.mingenset import MinGenSet
    from flowpaths.utils.solverwrapper import SolverWrapper
    model = MinGenSet([1], total=1, weight_type=int,
                      solver_options=dict(solver_options(solver), time_limit=1))
    original_build, original_optimize = model._create_solver, SolverWrapper.optimize
    original_clock = time.perf_counter
    offset = [0.0]
    limits = []
    monkeypatch.setattr(time, 'perf_counter', lambda: original_clock()+offset[0])
    def elapsed_build(*args, **kwargs):
        original_build(*args, **kwargs)
        offset[0] += .75
    def record_limit(native):
        limits.append(native.time_limit)
        return original_optimize(native)
    monkeypatch.setattr(model, '_create_solver', elapsed_build)
    monkeypatch.setattr(SolverWrapper, 'optimize', record_limit)
    assert model.solve()
    assert limits and 0 < limits[0] <= .25


@pytest.mark.parametrize("solver", SOLVERS)
def test_cyclic_given_weights_build_uses_outer_deadline(solver, monkeypatch):
    from flowpaths import kflowdecompcycles
    graph = nx.DiGraph()
    graph.add_edge('a', 'b', flow=1)
    model = fp.MinFlowDecompCycles(graph, "flow",
        optimization_options=dict(optimize_with_given_weights=True),
        solver_options=dict(solver_options(solver), time_limit=1))
    original_build = kflowdecompcycles.kFlowDecompCycles
    limits = []
    def elapsed_build(*args, **kwargs):
        child = original_build(*args, **kwargs)
        model.solve_time_start -= .75
        original_optimize = child.solver.optimize
        def record_limit():
            limits.append(child.solver.time_limit)
            return original_optimize()
        child.solver.optimize = record_limit
        return child
    monkeypatch.setattr(kflowdecompcycles, 'kFlowDecompCycles', elapsed_build)
    assert model.solve() and model.is_valid_solution()
    assert limits and 0 < limits[0] <= .25

"""MinFlowDecomp(Cycles) wrappers: zero-weight paths/walks are kept when they are the only witnesses of subset
constraints of minimum weight 0; the cyclic k-loop may go beyond |E| when subset constraints need more walks
(one per constraint), with a finite bound that stays |E| + (number of constraints) for integer weights without
explicit caps (so infeasible inputs still stop early); all-ignored graphs. Optima derived by hand."""
import networkx as nx
import pytest

import flowpaths as fp


def gurobi_available() -> bool:
    try:
        import gurobipy
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])


def solver_options(solver):
    return dict(external_solver=solver, threads=1, tolerance=1e-6, time_limit=15)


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


def unsatisfiable_cyclic_instance():
    # A cycle a,b,a and two branches a,c,t and a,d,t; no s-t walk contains both (a,c) and (d,t).
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 300), ("a", "b", 200), ("b", "a", 100), ("a", "c", 100), ("a", "d", 100),
                    ("c", "t", 100), ("d", "t", 100), ("b", "t", 100)]:
        G.add_edge(u, v, flow=f)
    return G


@pytest.mark.parametrize("solver", SOLVERS)
def test_cyclic_integer_walk_count_bound_stays_edges_plus_constraints(solver):
    """Integer weights: at most |E| walks explain the flow (simple paths and cycles, cycles merged into walks without
    increasing the count), plus one witness per subset constraint. The loop over k thus stops after |E| + 1 on
    this infeasible input (|E| counts the source and sink edges of the internal graph), as before, instead of
    running up to the total flow (300)."""
    m = fp.MinFlowDecompCycles(unsatisfiable_cyclic_instance(), "flow", weight_type=int,
                               subset_constraints=[[("a", "c"), ("d", "t")]],
                               solver_options=dict(solver_options(solver), time_limit=120))
    assert m._walk_count_upper_bound() == m.G.number_of_edges() + 1
    assert not m.solve()
    assert m.solve_statistics["model_status"] == "kInfeasible"
    capped = fp.MinFlowDecompCycles(unsatisfiable_cyclic_instance(), "flow", weight_type=int,
                                    subset_constraints=[[("a", "c"), ("d", "t")]],
                                    optimization_options={"walk_multiplicity_cap": 300},
                                    solver_options=solver_options(solver))
    # with explicit caps, merged walks could exceed them: the bound is the total flow out of the source (+ 1)
    assert capped._walk_count_upper_bound() >= 300 + 1

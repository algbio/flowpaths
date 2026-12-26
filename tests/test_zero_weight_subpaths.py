"""
Regression tests: a subpath constraint (DAG models) or a subset / subsequence constraint (cyclic models) must be covered
by a solution path (walk) of weight at least the minimum weight (`subpath_constraints_min_weight`, 1 for int weights),
and not by a path of weight 0.

In the toy graph below, the constraint is the edge (a, b) of flow 0. Only a path of weight 0 can go through it
without changing the flow, so the flow decomposition models become infeasible, and the error models pay for it.
"""

import networkx as nx
import pytest
import flowpaths as fp

SOLVER_OPTIONS = {"external_solver": "highs", "time_limit": 60}
CONSTRAINTS = [[("a", "b")]]


def toy_graph(cycle: bool = False) -> nx.DiGraph:
    #     s
    #    / \
    #   1   1
    #  /     \
    # a --0-> b (--1-> c --1-> b, if cycle)
    #  \     /
    #   1   1
    #    \ /
    #     t
    G = nx.DiGraph()
    G.graph["id"] = f"zero_flow_constraint_{cycle}"
    G.add_edge("s", "a", flow=1)
    G.add_edge("a", "t", flow=1)
    G.add_edge("s", "b", flow=1)
    G.add_edge("b", "t", flow=1)
    G.add_edge("a", "b", flow=0)
    if cycle:
        G.add_edge("b", "c", flow=1)
        G.add_edge("c", "b", flow=1)
    return G


def node_weighted_toy_graph() -> nx.DiGraph:
    # Node flows: s 2, a 1, b 1, t 2; the paths s-a-t and s-b-t of weight 1 explain them exactly,
    # but a path containing the subsequence [a, b] and of weight >= 1 makes a or b discordant.
    G = nx.DiGraph()
    G.graph["id"] = "node_weighted_toy"
    for node, flow in [("s", 2), ("a", 1), ("b", 1), ("t", 2)]:
        G.add_node(node, flow=flow)
    G.add_edges_from([("s", "a"), ("s", "b"), ("a", "b"), ("a", "t"), ("b", "t")])
    return G


def covering_weights(paths, weights, constraint):
    """The weights of the solution paths (lists of nodes) that contain all edges of the constraint."""
    return [w for path, w in zip(paths, weights) if set(constraint) <= set(zip(path[:-1], path[1:]))]


def test_min_flow_decomp_infeasible():
    mfd_model = fp.MinFlowDecomp(toy_graph(), flow_attr="flow", weight_type=int, subpath_constraints=CONSTRAINTS, solver_options=SOLVER_OPTIONS)
    assert not mfd_model.solve()

    kfd_model = fp.kFlowDecomp(toy_graph(), flow_attr="flow", k=3, weight_type=int, subpath_constraints=CONSTRAINTS, solver_options=SOLVER_OPTIONS)
    kfd_model.solve()
    assert not kfd_model.is_solved()
    assert kfd_model.solver.get_model_status() == "kInfeasible"


def test_min_weight_zero_allows_zero_weight_paths():
    # With subpath_constraints_min_weight=0, a path of weight 0 can cover a subpath constraint (the old behavior)
    kfd_model = fp.kFlowDecomp(
        toy_graph(), flow_attr="flow", k=3, weight_type=int, subpath_constraints=CONSTRAINTS,
        subpath_constraints_min_weight=0, solver_options=SOLVER_OPTIONS,
    )
    kfd_model.solve()
    assert kfd_model.is_solved()
    assert kfd_model.is_valid_solution()
    solution = kfd_model.get_solution()
    assert covering_weights(solution["paths"], solution["weights"], CONSTRAINTS[0]) == [0]

    # The same solution is not valid if the covering path must have weight >= 1
    kfd_model.subpath_constraints_min_weight = 1
    assert not kfd_model.is_valid_solution()


def test_verify_subpath_constraints_min_weight():
    model = fp.kLeastAbsErrors(toy_graph(), flow_attr="flow", k=3, weight_type=int, subpath_constraints=CONSTRAINTS, solver_options=SOLVER_OPTIONS)
    paths = [["s", "a", "b", "t"], ["s", "a", "t"], ["s", "b", "t"]]
    assert not model._verify_subpath_constraints_min_weight(paths, [0, 1, 1], int)
    assert model._verify_subpath_constraints_min_weight(paths, [1, 1, 1], int)
    # With float weights, the default minimum weight is 1e-4
    assert model._verify_subpath_constraints_min_weight(paths, [1e-3, 1, 1], float)
    assert not model._verify_subpath_constraints_min_weight(paths, [1e-5, 1, 1], float)
    assert not model._verify_subpath_constraints_min_weight(paths, [0.0, 1, 1], float)


@pytest.mark.parametrize("cls, k, optimum", [(fp.kLeastAbsErrors, 2, 3), (fp.kMinPathError, 3, 1)], ids=["kLeastAbsErrors", "kMinPathError"])
def test_error_models(cls, k, optimum):
    # With weight-0 covering paths, the optimum would be 0 (kMinPathError) or 2 (kLeastAbsErrors)
    model = cls(toy_graph(), flow_attr="flow", k=k, weight_type=int, subpath_constraints=CONSTRAINTS, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_objective_value() == optimum
    solution = model.get_solution()
    # (another covering path may have weight 0)
    assert max(covering_weights(solution["paths"], solution["weights"], CONSTRAINTS[0])) >= 1


@pytest.mark.parametrize("cls, optimum", [(fp.kFlowDecomp, None), (fp.kLeastAbsErrors, 3), (fp.kMinPathError, 2)], ids=["kFlowDecomp", "kLeastAbsErrors", "kMinPathError"])
def test_given_weights(cls, optimum):
    # The path of given weight 0 cannot cover the constraint. (Symmetry breaking and safety are off, since they
    # are a different issue with given weights.)
    model = cls(
        toy_graph(), flow_attr="flow", k=3, weight_type=int, subpath_constraints=CONSTRAINTS,
        solution_weights_superset=[1, 1, 0],
        optimization_options={
            "optimize_with_greedy": False,
            "optimize_with_flow_safe_paths": False,
            "optimize_with_subpath_constraints_as_safe_sequences": False,
            "optimize_with_symmetry_breaking_lexicographic_paths": False,
        },
        solver_options=SOLVER_OPTIONS,
    )
    model.solve()
    if optimum is None:
        assert not model.is_solved()
        return
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_objective_value() == optimum


def test_float_weights():
    for min_weight in [None, 0.5]:
        model = fp.kFlowDecomp(
            toy_graph(), flow_attr="flow", k=3, weight_type=float, subpath_constraints=CONSTRAINTS,
            subpath_constraints_min_weight=min_weight, solver_options=SOLVER_OPTIONS,
        )
        model.solve()
        assert not model.is_solved()
    # With float weights, the default minimum weight is 100 times the solver tolerance (1e-6 by default)
    assert model._get_subpath_constraints_min_weight(float) == 0.5
    model.subpath_constraints_min_weight = None
    assert model._get_subpath_constraints_min_weight(float) == pytest.approx(1e-4)

    # A path of weight >= the minimum weight covers the constraint, and pays the errors
    model = fp.kMinPathError(toy_graph(), flow_attr="flow", k=3, weight_type=float, subpath_constraints=CONSTRAINTS, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_objective_value() == pytest.approx(1e-4, rel=1e-2)


def test_k_min_discordant_nodes():
    # Solutions with a path of weight 0 containing [a, b] would have 0 discordant nodes.
    # (With discordance_tolerance=0 and int weights, a node is discordant if and only if its weight differs from its flow.)
    for cls in [fp.kMinDiscordantNodes, fp.kMinDiscordantNodesCycles]:
        model = cls(
            node_weighted_toy_graph(), flow_attr="flow", k=3, weight_type=int, discordance_tolerance=0,
            subsequence_constraints=[["a", "b"]], solver_options=SOLVER_OPTIONS,
        )
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        assert model.get_objective_value() == 1


def test_cyclic_flow_decomposition_infeasible():
    G = toy_graph(cycle=True)
    mfd_model = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=int, subset_constraints=CONSTRAINTS, solver_options=SOLVER_OPTIONS)
    assert not mfd_model.solve()

    kfd_model = fp.kFlowDecompCycles(G, flow_attr="flow", k=3, weight_type=int, subset_constraints=CONSTRAINTS, solver_options=SOLVER_OPTIONS)
    kfd_model.solve()
    assert not kfd_model.is_solved()

    # With subset_constraints_min_weight=0, a walk of weight 0 covers the constraint
    kfd_model = fp.kFlowDecompCycles(G, flow_attr="flow", k=3, weight_type=int, subset_constraints=CONSTRAINTS, subset_constraints_min_weight=0, solver_options=SOLVER_OPTIONS)
    kfd_model.solve()
    assert kfd_model.is_solved()
    assert kfd_model.is_valid_solution()
    kfd_model.subset_constraints_min_weight = 1
    assert not kfd_model.is_valid_solution()


@pytest.mark.parametrize("cls, k, optimum", [(fp.kLeastAbsErrorsCycles, 2, 3), (fp.kMinPathErrorCycles, 3, 1)], ids=["kLeastAbsErrorsCycles", "kMinPathErrorCycles"])
def test_cyclic_error_models(cls, k, optimum):
    model = cls(toy_graph(cycle=True), flow_attr="flow", k=k, weight_type=int, subset_constraints=CONSTRAINTS, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_objective_value() == optimum
    solution = model.get_solution()
    # one covering walk of weight >= 1 is enough: another one, of weight 0, does not change the value of the solution
    assert max(covering_weights(solution["walks"], solution["weights"], CONSTRAINTS[0])) >= 1

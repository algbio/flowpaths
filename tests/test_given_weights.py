"""
Regression tests for models whose path weights are given in advance: `solution_weights_superset` of kFlowDecomp,
kLeastAbsErrors and kMinPathError, and the option `given_weights` of kFlowDecompCycles.

Paths with different given weights are not interchangeable. So, the safe paths must not be fixed to specific paths,
and the lexicographic symmetry breaking must order only paths with equal given weights. The optimum must equal the
optimum of the model without given weights, but whose path weights are fixed to the given ones.
"""

import itertools
import random
import networkx as nx
import pytest
import flowpaths as fp

SOLVER_OPTIONS = {"external_solver": "highs", "time_limit": 60}
MODELS = [fp.kFlowDecomp, fp.kLeastAbsErrors, fp.kMinPathError]

# The reference models fix the path weights, so their paths are not interchangeable: no safety, no symmetry breaking
NO_OPTIMIZATIONS = {
    # (the zero-error certificate would solve the model without an ILP, which this test modifies)
    "optimize_with_exact_flow_certificate": False,
    "optimize_with_smallk_loss_dp": False,
    "optimize_with_greedy": False,
    "optimize_with_flow_safe_paths": False,
    "optimize_with_safe_paths": False,
    "optimize_with_safe_sequences": False,
    "optimize_with_safe_zero_edges": False,
    "optimize_with_subpath_constraints_as_safe_sequences": False,
    "optimize_with_symmetry_breaking_lexicographic_paths": False,
    # (the given-weights safety fixes paths of the model without the weight constraints that this test adds)
    "optimize_with_given_weights_safety": False,
}


def paths_graph(flows, graph_id="paths"):
    """Parallel s-t paths s -> x_j -> t with flow flows[j], added in this order."""
    G = nx.DiGraph()
    G.graph["id"] = graph_id
    for j, flow in enumerate(flows):
        G.add_edge("s", f"x{j}", flow=flow)
        G.add_edge(f"x{j}", "t", flow=flow)
    return G


def random_instance(seed: int, noise: bool):
    """A DAG that is the union of 2-3 random weighted paths, and a superset of their weights with some repeated weights."""
    rnd = random.Random(seed)
    n = rnd.randint(4, 7)
    G = nx.DiGraph()
    G.graph["id"] = f"random_{seed}"
    weights = []
    for _ in range(rnd.randint(2, 3)):
        path = [0] + sorted(rnd.sample(range(1, n - 1), rnd.randint(1, n - 2))) + [n - 1]
        weight = rnd.randint(1, 4)
        weights.append(weight)
        for u, v in zip(path[:-1], path[1:]):
            if G.has_edge(str(u), str(v)):
                G[str(u)][str(v)]["flow"] += weight
            else:
                G.add_edge(str(u), str(v), flow=weight)
    if noise:
        for u, v in G.edges():
            G[u][v]["flow"] = max(0, G[u][v]["flow"] + rnd.choice([-1, 0, 0, 1]))
    superset = weights + [rnd.choice(weights), rnd.randint(1, 4)]
    rnd.shuffle(superset)
    return G, superset


def given_weights_model(cls, G, weights, optimization_options=None):
    return cls(
        G,
        flow_attr="flow",
        k=len(weights),
        weight_type=int,
        solution_weights_superset=weights,
        optimization_options=optimization_options or {},
        solver_options=SOLVER_OPTIONS,
    )


def objective(model):
    if isinstance(model, fp.kFlowDecomp):
        # With given weights, kFlowDecomp minimizes the number of non-empty paths
        return len(model.get_solution(remove_empty_paths=True)["paths"])
    return model.get_objective_value()


def reference_objective(cls, G, weights):
    """The optimum of the model without given weights, but with the path weights fixed to `weights` (empty paths allowed)."""
    # The weights are fixed, so we cannot use the upper bound on the path weights of optimize_with_tight_weight_bounds
    # (which holds for some optimal solution, when the weights are free)
    model = cls(
        G,
        flow_attr="flow",
        k=len(weights),
        weight_type=int,
        optimization_options={**NO_OPTIMIZATIONS, "allow_empty_paths": True, "optimize_with_tight_weight_bounds": False},
        solver_options=SOLVER_OPTIONS,
    )
    for i, weight in enumerate(weights):
        if weight > model.w_max:
            # A path heavier than the upper bound of the weight variables (the maximum flow, for kFlowDecomp) must be empty
            model.solver.add_constraint(
                model.solver.quicksum(model.edge_vars[(model.G_model.source, v, i)] for v in model.G_model.successors(model.G_model.source)) == 0,
                name=f"empty_path_i={i}",
            )
        else:
            model.solver.add_constraint(model.path_weights_vars[i] == weight, name=f"fixed_weight_i={i}")
    if cls is fp.kFlowDecomp:
        model.solver.set_objective(
            model.solver.quicksum(
                model.edge_vars[(model.G_model.source, v, i)] for v in model.G_model.successors(model.G_model.source) for i in range(model.k)
            ),
            sense="minimize",
        )
    model.solve()
    if not model.is_solved():
        return None
    return round(model.solver.get_objective_value())


@pytest.mark.parametrize("cls", MODELS, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("weights", [[2, 5], [5, 2]])
@pytest.mark.parametrize("symmetry_breaking", [True, False])
def test_two_paths(cls, weights, symmetry_breaking):
    G = paths_graph([2, 5])
    model = given_weights_model(cls, G, weights, {"optimize_with_symmetry_breaking_lexicographic_paths": symmetry_breaking})
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert sorted(model.get_solution(remove_empty_paths=True)["weights"]) == [2, 5]
    assert objective(model) == reference_objective(cls, G, weights)
    assert objective(model) == (2 if cls is fp.kFlowDecomp else 0)


@pytest.mark.parametrize("cls", MODELS, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("seed", range(12))
def test_random_same_optimum_as_fixed_weights(cls, seed):
    G, superset = random_instance(seed, noise=cls is not fp.kFlowDecomp)
    reference = reference_objective(cls, G, superset)
    for optimization_options in [{}, {"optimize_with_safety_as_subpath_constraints": True}]:
        model = given_weights_model(cls, G, superset, optimization_options)
        model.solve()
        if reference is None:
            assert not model.is_solved()
            continue
        assert model.is_solved()
        assert model.is_valid_solution()
        assert objective(model) == pytest.approx(reference)


@pytest.mark.parametrize("weights", [[2, 5], [5, 2]])
def test_kflowdecomp_external_safe_paths_not_fixed(weights):
    G = paths_graph([2, 5])
    user_safe_paths = [[("s", "x0"), ("x0", "t")]]
    model = given_weights_model(fp.kFlowDecomp, G, weights, {"external_safe_paths": user_safe_paths})
    # The user's safe paths are kept (and merged with the flow-safe paths), but they are not fixed to paths with given weights
    assert user_safe_paths[0] in model.external_safe_paths
    assert len(model.external_safe_paths) > len(user_safe_paths)
    assert model.paths_to_fix == []
    assert len(model.edges_set_to_one) == 0
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()


def test_kflowdecomp_greedy_ignores_given_weights():
    # The greedy decomposition (weights 5 and 2) must not be returned when its weights are not in the superset
    G = paths_graph([2, 5])
    model = given_weights_model(fp.kFlowDecomp, G, [3, 4])
    model.solve()
    assert not model.is_solved()

    model = given_weights_model(fp.kFlowDecomp, G, [1, 1, 5, 2])
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert sorted(model.get_solution(remove_empty_paths=True)["weights"]) == [2, 5]


def test_given_weights_do_not_modify_user_options():
    optimization_options = {"optimize_with_safe_sequences": True}
    for cls in [fp.kLeastAbsErrors, fp.kMinPathError]:
        given_weights_model(cls, paths_graph([2, 5]), [2, 5], optimization_options)
        assert optimization_options == {"optimize_with_safe_sequences": True}


# The keys of the given-weights optimization of MinFlowDecomp and MinFlowDecompCycles (the first one is the current key)
MFD_GIVEN_WEIGHTS = {"optimize_with_guessed_weights": True, "optimize_with_given_weights": True}


@pytest.mark.parametrize("flows", [[5, 2], [4, 2, 1], [1, 4, 2]])
def test_min_flow_decomp_given_weights(flows):
    G = paths_graph(flows)
    mfd_model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=MFD_GIVEN_WEIGHTS, solver_options=SOLVER_OPTIONS)
    mfd_model.solve()
    # The given-weights model (weights = flow values) has a solution
    assert mfd_model._given_weights_model is not None and mfd_model._given_weights_model.is_solved()
    assert mfd_model.is_solved()
    assert mfd_model.is_valid_solution()
    assert sorted(mfd_model.get_solution()["weights"]) == sorted(flows)


@pytest.mark.parametrize("flows", [[5, 2], [4, 2, 1], [1, 4, 2]])
def test_min_flow_decomp_cycles_given_weights(flows):
    G = paths_graph(flows)
    mfd_model = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=int, optimization_options=MFD_GIVEN_WEIGHTS, solver_options=SOLVER_OPTIONS)
    mfd_model.solve()
    assert mfd_model._given_weights_model is not None and mfd_model._given_weights_model.is_solved()
    assert mfd_model.is_solved()
    assert mfd_model.is_valid_solution()
    assert sorted(mfd_model.get_solution()["weights"]) == sorted(flows)


@pytest.mark.parametrize("weights", list(itertools.permutations([1, 2, 4])))
def test_kflowdecomp_cycles_given_weights(weights):
    G = paths_graph([1, 2, 4])
    optimization_options = {
        "optimize_with_safe_sequences": False,
        "optimize_with_max_safe_antichain_as_subset_constraints": True,
        "allow_empty_walks": True,
        "given_weights": list(weights),
    }
    model = fp.kFlowDecompCycles(G, flow_attr="flow", k=3, weight_type=int, optimization_options=optimization_options, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert sorted(model.get_solution()["weights"]) == [1, 2, 4]
    # The safe walks are subset constraints, and no edge is fixed to zero
    assert len(model.subset_constraints) == 3
    assert len(model.edges_set_to_zero) == 0


@pytest.fixture(autouse=True)
def _without_affine_decomposition(monkeypatch):
    # These tests inspect the loop over k of MinFlowDecomp, which the route-exchange decomposition (default on for
    # small integer instances, solved before the loop) would bypass; it is tested in test_affine_decomposition.py
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_affine_decomposition", False)

"""
Tests for the optimization `optimize_with_symmetry_breaking_weight_order` (default off): the paths not fixed by the
safety optimizations are ordered by weight. The optimum must be the same with and without it, also with subpath
constraints and without the safety optimizations; it must not be applied with given path weights, and it replaces
the lexicographic symmetry breaking if both are set.
"""

import random
import networkx as nx
import pytest
import flowpaths as fp

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
WEIGHT_ORDER = {"optimize_with_symmetry_breaking_weight_order": True}
NO_SAFETY = {
    "optimize_with_greedy": False,
    "optimize_with_flow_safe_paths": False,
    "optimize_with_safe_paths": False,
    "optimize_with_safe_sequences": False,
    "optimize_with_safe_zero_edges": False,
    "optimize_with_subpath_constraints_as_safe_sequences": False,
}
MODELS = [fp.kFlowDecomp, fp.kLeastAbsErrors, fp.kMinPathError]


def planted_dag(seed: int, noise: bool):
    """A DAG that is the union of 2-4 random weighted paths from 0 to n-1 (with edge and node flows), and a subpath of one of them."""
    rnd = random.Random(seed)
    n = rnd.randint(5, 8)
    G = nx.DiGraph()
    G.graph["id"] = f"planted_dag_{seed}"
    paths = []
    for _ in range(rnd.randint(2, 4)):
        path = [0] + sorted(rnd.sample(range(1, n - 1), rnd.randint(1, n - 2))) + [n - 1]
        weight = rnd.randint(1, 9)
        paths.append(path)
        for u, v in zip(path[:-1], path[1:]):
            G.add_edge(str(u), str(v))
            G[str(u)][str(v)]["flow"] = G[str(u)][str(v)].get("flow", 0) + weight
        for v in path:
            G.nodes[str(v)]["flow"] = G.nodes[str(v)].get("flow", 0) + weight
    if noise:
        for u, v in G.edges():
            G[u][v]["flow"] = max(0, G[u][v]["flow"] + rnd.choice([-2, -1, 0, 0, 1, 3]))
        for v in G.nodes():
            G.nodes[v]["flow"] = max(0, G.nodes[v]["flow"] + rnd.choice([-2, -1, 0, 0, 1, 3]))
    path = rnd.choice(paths)
    start = rnd.randint(0, len(path) - 2)
    subpath = [(str(u), str(v)) for u, v in zip(path[start:start + 3], path[start + 1:start + 3])]
    return G, subpath, len(paths)


def objective(model):
    model.solve()
    if not model.is_solved():
        return None
    assert model.is_valid_solution()
    if isinstance(model, fp.kFlowDecomp):
        return model.k
    return model.get_objective_value()


def check_sorted_free_weights(model):
    """The weights of the paths not fixed by safety are non-decreasing."""
    if model.external_solution_paths is not None:
        return
    assert "optimize_with_symmetry_breaking_weight_order" in model.solve_statistics["optimizations_applied"]
    weights = model.solver.get_values(model.path_weights_vars)
    n_fixed = min(len(model.paths_to_fix), model.k)
    free_weights = [weights[i] for i in range(n_fixed, model.k)]
    assert all(w1 <= w2 + 1e-6 for w1, w2 in zip(free_weights[:-1], free_weights[1:]))


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("model_type", MODELS + [fp.kMinDiscordantNodes])
@pytest.mark.parametrize("safety", [True, False])
@pytest.mark.parametrize("subpath", [False, True])
def test_same_optimum(model_type, safety, subpath, seed):
    G, subpath_constraint, num_planted_paths = planted_dag(seed, noise=model_type is not fp.kFlowDecomp)
    base_options = {} if safety else dict(NO_SAFETY)
    if model_type is fp.kMinDiscordantNodes:
        kwargs = {"subsequence_constraints": [[subpath_constraint[0][0], subpath_constraint[0][1]]]} if subpath else {}
    else:
        kwargs = {"subpath_constraints": [subpath_constraint]} if subpath else {}
    ks = [num_planted_paths] if model_type is fp.kFlowDecomp else [2, 3]
    for k in ks:
        objectives = []
        for options in [base_options, {**base_options, **WEIGHT_ORDER}]:
            model = model_type(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options, solver_options=SOLVER_OPTIONS, **kwargs)
            objectives.append(objective(model))
            if objectives[-1] is not None and options is not base_options:
                check_sorted_free_weights(model)
        assert objectives[0] == pytest.approx(objectives[1])


@pytest.mark.parametrize("seed", range(6))
def test_min_flow_decomp(seed):
    G, _, _ = planted_dag(seed, noise=False)
    num_paths = []
    for options in [{}, dict(WEIGHT_ORDER), {**NO_SAFETY, **WEIGHT_ORDER}]:
        model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=options, solver_options=SOLVER_OPTIONS)
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        num_paths.append(len(model.get_solution()["paths"]))
    assert len(set(num_paths)) == 1


@pytest.mark.parametrize("model_type", MODELS)
def test_not_applied_with_given_weights(model_type):
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=5)
    G.add_edge("a", "t", flow=5)
    G.add_edge("s", "b", flow=2)
    G.add_edge("b", "t", flow=2)
    # The given weights are in decreasing order, so ordering the layers by weight would be infeasible
    model = model_type(G, flow_attr="flow", k=2, weight_type=int, solution_weights_superset=[5, 2], optimization_options=WEIGHT_ORDER, solver_options=SOLVER_OPTIONS)
    assert "optimize_with_symmetry_breaking_weight_order" not in model.solve_statistics["optimizations_applied"]
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert sorted(model.get_solution(remove_empty_paths=True)["weights"]) == [2, 5]


@pytest.mark.parametrize("model_type", MODELS)
def test_replaces_lexicographic_symmetry_breaking(model_type):
    G, _, num_planted_paths = planted_dag(3, noise=model_type is not fp.kFlowDecomp)
    options = {**NO_SAFETY, **WEIGHT_ORDER, "optimize_with_symmetry_breaking_lexicographic_paths": True}
    model = model_type(G, flow_attr="flow", k=num_planted_paths, weight_type=int, optimization_options=options, solver_options=SOLVER_OPTIONS)
    assert "optimize_with_symmetry_breaking_weight_order" in model.solve_statistics["optimizations_applied"]
    assert "optimize_with_symmetry_breaking_lexicographic_paths" not in model.solve_statistics["optimizations_applied"]
    assert not hasattr(model, "symmetry_tied_vars")
    assert objective(model) is not None


def test_path_cover_models_keep_lexicographic_symmetry_breaking():
    # Models without path weights ignore the weight order, and keep the lexicographic order
    G, _, _ = planted_dag(1, noise=False)
    options = {**WEIGHT_ORDER, "optimize_with_symmetry_breaking_lexicographic_paths": True, "optimize_with_safe_sequences": False}
    model = fp.kPathCover(G, k=3, optimization_options=options, solver_options=SOLVER_OPTIONS)
    assert "optimize_with_symmetry_breaking_lexicographic_paths" in model.solve_statistics["optimizations_applied"]
    assert "optimize_with_symmetry_breaking_weight_order" not in model.solve_statistics["optimizations_applied"]

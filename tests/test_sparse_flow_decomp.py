import random
import itertools
import numpy as np
import networkx as nx
import pytest
import flowpaths as fp

weight_type = [int, float]

settings_flags = {
    "early_stopping": [True, False],
}

params = list(itertools.product(
    weight_type,
    *settings_flags.values()
    ))

# Relative squared reconstruction error tolerated on exact flows (rounding of int weights)
relative_tolerance = 1e-3


def reconstruction_loss(graph, solution):
    """Squared reconstruction error recomputed from the solution paths, independently of the model."""
    reconstructed = {e: 0 for e in graph.edges()}
    for path, weight in zip(solution["paths"], solution["weights"]):
        for e in zip(path[:-1], path[1:]):
            reconstructed[e] += weight
    return sum((graph.edges[e]["flow"] - reconstructed[e]) ** 2 for e in graph.edges())


def run_test(graph, test_index, params, exact_flow):
    print("*******************************************")
    print(f"Testing graph {test_index}: {fp.utils.fpid(graph)}")
    print("*******************************************")

    flow_norm2 = sum(graph.edges[e]["flow"] ** 2 for e in graph.edges())
    first_float_objective = None

    for settings in params:
        print("Testing settings:", settings)
        optimization_options = {key: setting for key, setting in zip(settings_flags.keys(), settings[1:])}

        print("-------------------------------------------")
        print("Solving with optimization options:", {key for key in optimization_options if optimization_options[key]})

        sfd_model = fp.SparseFlowDecomp(
            graph,
            flow_attr="flow",
            weight_type=settings[0],
            optimization_options=optimization_options,
        )
        sfd_model.solve()
        print(sfd_model.solve_statistics)

        # Checks
        assert sfd_model.is_solved(), "Model should be solved"
        assert sfd_model.is_valid_solution(), f"The solution is not a valid path decomposition. Solution: {sfd_model.get_solution()}"
        status = sfd_model.solve_statistics["status"]
        assert status in ["optimal", "early_stopping"], f"BPCG should converge within the default iteration limit, got status {status}"

        solution = sfd_model.get_solution()
        assert all(isinstance(w, settings[0]) for w in solution["weights"]), "Path weights should have the requested weight_type"
        assert len(solution["paths"]) == len(solution["weights"]), "There should be one weight per path"
        loss = sfd_model.get_objective_value()
        assert loss == pytest.approx(reconstruction_loss(graph, solution), rel=1e-6, abs=1e-6), \
            "The reported loss should match the reconstruction error of the solution paths"
        if status == "early_stopping":
            assert loss == 0, "Early stopping certifies that the integer decomposition reproduces the flow exactly"

        if exact_flow:
            assert loss <= relative_tolerance * flow_norm2, f"The flow should be (almost) exactly reconstructed, loss {loss}"
            if settings[0] == int and loss == 0:
                # Any exact integer decomposition has at least as many paths as a minimum one
                mfd_model = fp.MinFlowDecomp(
                    graph,
                    flow_attr="flow",
                    weight_type=int,
                    solver_options={"external_solver": "highs"},
                )
                mfd_model.solve()
                assert mfd_model.is_solved(), "MinFlowDecomp model should be solved"
                assert len(solution["paths"]) >= len(mfd_model.get_solution()["paths"]), \
                    "An exact decomposition cannot have fewer paths than a minimum flow decomposition"

        # Without early stopping, float runs converge to the same optimum of the convex problem
        if settings[0] == float and status == "optimal":
            objective = sfd_model.solve_statistics["objective"]
            if first_float_objective is None:
                first_float_objective = objective
            else:
                assert objective == pytest.approx(first_float_objective, rel=1e-4, abs=1e-6), \
                    f"The objective value should be the same for all settings. settings: {settings}"


graphs = fp.graphutils.read_graphs("./tests/test_graphs_flow_conservation.graph")
@pytest.mark.parametrize("graph, idx", [(g, i) for i, g in enumerate(graphs)])
def test_flow_conservation(graph, idx):
    run_test(graph, idx, params, exact_flow=True)


graphs_errors = fp.graphutils.read_graphs("./tests/test_graphs_errors.graph")
@pytest.mark.parametrize("graph, idx", [(g, i) for i, g in enumerate(graphs_errors)])
def test_errors(graph, idx):
    run_test(graph, idx, params, exact_flow=False)


def example_graph():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 6), ("s", "b", 7), ("a", "b", 2), ("a", "c", 4),
                    ("b", "c", 9), ("c", "d", 6), ("c", "t", 7), ("d", "t", 6)]:
        G.add_edge(u, v, flow=f)
    return G


def random_instance(seed, n=15, p=0.3, k=4, noise=0):
    """Random DAG with a flow made of k random weighted s-t paths, optionally perturbed."""
    rng = random.Random(seed)
    G = nx.DiGraph()
    nodes = [str(i) for i in range(n)]
    nx.add_path(G, nodes)
    G.add_edges_from((nodes[i], nodes[j]) for i in range(n) for j in range(i + 2, n) if rng.random() < p)
    flow = dict.fromkeys(G.edges(), 0)
    for _ in range(k):
        w, u = rng.randint(1, 50), nodes[0]
        while u != nodes[-1]:
            v = rng.choice(list(G.successors(u)))
            flow[(u, v)] += w
            u = v
    for e, f in flow.items():
        G.edges[e]["flow"] = max(0, f + rng.randint(-noise, noise)) if f > 0 else 0
    return G


@pytest.mark.parametrize("weight_type", [int, float])
def test_example_exact(weight_type):
    model = fp.SparseFlowDecomp(example_graph(), "flow", weight_type=weight_type)
    assert model.solve()
    sol = model.get_solution()
    assert model.is_valid_solution()
    assert sol["loss"] == pytest.approx(0, abs=1e-6)
    assert all(isinstance(w, weight_type) for w in sol["weights"])


def test_random_exact_flows():
    recovered = 0
    for seed in range(50):
        model = fp.SparseFlowDecomp(random_instance(seed), "flow", weight_type=int)
        model.solve()
        assert model.is_valid_solution()
        recovered += model.get_objective_value() == 0
    assert recovered >= 45


def test_random_inexact_flows_reach_optimality():
    for seed in range(5):
        model = fp.SparseFlowDecomp(random_instance(seed, noise=3), "flow")
        model.solve()
        assert model.is_valid_solution()
        assert model.solve_statistics["status"] == "optimal"
        assert model.solve_statistics["fw_gap"] <= fp.SparseFlowDecomp.epsilon


def test_exact_step_size_matches_line_search():
    rng = np.random.default_rng(0)
    model = fp.SparseFlowDecomp(random_instance(0, noise=3), "flow")
    m = len(model._r)
    gammas = np.linspace(0, 1, 100001)
    for _ in range(20):
        x, d = rng.random(m), rng.normal(size=m)
        gamma = model._step_size(x, d, 1.0)
        brute = gammas[np.argmin([model._loss(x - g * d) for g in gammas])]
        assert gamma == pytest.approx(brute, abs=1e-4)


def test_invalid_inputs():
    G = example_graph()
    G.edges["a", "c"]["flow"] = -1
    with pytest.raises(ValueError):
        fp.SparseFlowDecomp(G, "flow")
    with pytest.raises(ValueError):
        fp.SparseFlowDecomp(example_graph(), "missing")
    with pytest.raises(ValueError):
        fp.SparseFlowDecomp(nx.DiGraph([("a", "b"), ("b", "a")]), "flow")


def test_solver_limits():
    """Test that max_iterations and time_limit stop the solver early while still returning a valid solution."""
    model = fp.SparseFlowDecomp(
        random_instance(0, noise=3),
        "flow",
        solver_options={"max_iterations": 1},
    )
    model.solve()
    assert model.is_solved(), "Model should be solved"
    assert model.is_valid_solution(), "Solution should be valid"
    assert model.solve_statistics["status"] == "max_iterations"
    assert model.solve_statistics["iterations"] == 1

    model = fp.SparseFlowDecomp(
        random_instance(0, noise=3),
        "flow",
        solver_options={"time_limit": 0},
    )
    model.solve()
    assert model.is_solved(), "Model should be solved"
    assert model.is_valid_solution(), "Solution should be valid"
    assert model.solve_statistics["status"] == "time_limit"
    assert model.solve_statistics["iterations"] == 0


def test_not_solved_and_invalid_weight_type():
    """Test that accessing the solution before solving raises, and that weight_type is validated."""
    model = fp.SparseFlowDecomp(example_graph(), "flow")
    assert not model.is_solved()
    with pytest.raises(Exception):
        model.get_solution()
    with pytest.raises(Exception):
        model.get_objective_value()
    with pytest.raises(ValueError, match="weight_type must be either int or float"):
        fp.SparseFlowDecomp(example_graph(), "flow", weight_type=str)


def test_all_zero_flow():
    G = example_graph()
    for e in G.edges():
        G.edges[e]["flow"] = 0
    with pytest.raises(ValueError, match="All flow values are zero"):
        fp.SparseFlowDecomp(G, "flow")


def test_multiple_sources_sinks_and_isolated_nodes():
    """Test a graph with two sources, two sinks and an isolated node (which carries no flow)."""
    G = nx.DiGraph()
    for u, v, f in [("s1", "a", 3), ("s2", "a", 4), ("a", "t1", 5), ("a", "t2", 2)]:
        G.add_edge(u, v, flow=f)
    G.add_node("isolated")
    model = fp.SparseFlowDecomp(G, "flow", weight_type=int)
    model.solve()
    assert model.is_valid_solution(), "Solution should be valid"
    solution = model.get_solution()
    assert solution["loss"] == 0, "The flow should be exactly reconstructed"
    assert all(path[0] in ["s1", "s2"] and path[-1] in ["t1", "t2"] for path in solution["paths"])

import networkx as nx

import flowpaths as fp


def small_dag():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 7), ("a", "b", 3), ("a", "c", 4), ("b", "t", 3), ("c", "t", 5), ("s", "c", 1)]:
        G.add_edge(u, v, flow=f)
    return G


def test_given_weights_safety_runs_within_the_model_time_limit():
    # The R_agg budget is at most a quarter of the model's time limit, and the time it takes is subtracted from the
    # solver's time limit (it used to run with its own 30 s budget, outside the time limit).
    model = fp.kLeastAbsErrors(
        small_dag(), flow_attr="flow", k=2, weight_type=int,
        optimization_options={"optimize_with_given_weights_safety": True},
        solver_options={"time_limit": 4},
    )
    assert model._given_weights_safety_budget() == 1.0
    assert model.solver.time_limit <= 4
    model.solve()
    assert model.is_solved()


def test_given_weights_safety_budget_without_time_limit():
    model = fp.kLeastAbsErrors(
        small_dag(), flow_attr="flow", k=2, weight_type=int,
        optimization_options={"optimize_with_given_weights_safety": True},
    )
    assert model._given_weights_safety_budget() == model.given_weights_safety_time_limit


def test_given_weights_safety_with_safe_lists_pool_only():
    """MinFlowDecomp can compute the pool of safe lists without a solver (internal option safe_lists_pool_only, for
    its lower bound; here enabled by the auto mode with coverage propagation). With given-weights safety on and a
    finite time limit, the R_agg time accounting must not touch the absent solver. Before the fix: AttributeError
    'NoneType' object has no attribute 'set_time_limit'."""
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 0), ("a", "v", 0), ("s", "b", 1), ("b", "v", 1), ("v", "t", 1)]:
        G.add_edge(u, v, flow=f)
    m = fp.MinFlowDecomp(G, "flow", weight_type=int,
                         optimization_options={"mode": "auto", "optimize_with_given_weights_safety": True,
                                               "optimize_with_coverage_propagation": True},
                         solver_options={"threads": 1, "time_limit": 10})
    assert m.solve() and m.is_valid_solution()
    assert len(m.get_solution()["paths"]) == 1

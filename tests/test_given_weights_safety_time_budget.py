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

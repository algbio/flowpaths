"""
Regression tests for time limits:

- MinGenSet must try k + 1 elements only if k elements are proven infeasible; after a time-out it has no solution
  (otherwise MinFlowDecomp would use an invalid, too large, lower bound);
- MinGenSet spends its time limit over all the k it tries;
- MinFlowDecomp must never pass a non-positive time limit to a solver (Gurobi raises an error, and HiGHS rejects it
  and then solves without a time limit), but stop instead;
- tiny time limits must not crash, and must never give a non-minimum solution labelled solved.
"""
import time
import pytest
import networkx as nx
import flowpaths as fp
import flowpaths.utils.solverwrapper as sw


def fake_min_gen_set_time_limit(monkeypatch, k_time_limit):
    # Makes the MinGenSet model with k_time_limit elements report a time-out; returns the list of the k tried
    original_create_solver = fp.MinGenSet._create_solver
    tried_k = []

    def create_solver(self, k, **kwargs):
        original_create_solver(self, k, **kwargs)
        tried_k.append(k)
        if k == k_time_limit:
            self.solver.get_model_status = lambda raw=False: "kTimeLimit"

    monkeypatch.setattr(fp.MinGenSet, "_create_solver", create_solver)
    return tried_k


def record_solver_time_limits(monkeypatch):
    # Records the time limit passed to every SolverWrapper
    original_init = sw.SolverWrapper.__init__
    time_limits = []

    def init(self, **kwargs):
        time_limits.append(kwargs.get("time_limit", sw.SolverWrapper.time_limit))
        original_init(self, **kwargs)

    monkeypatch.setattr(sw.SolverWrapper, "__init__", init)
    return time_limits


def two_bubbles_dag():
    # Optimum: 3 paths of weights 1, 2, 4 (s-x1-m-x2-t, s-x1-m-y2-t, s-y1-m-y2-t); the min generating set is also of size 3
    G = nx.DiGraph()
    for u, v, f in [("s", "x1", 3), ("x1", "m", 3), ("s", "y1", 4), ("y1", "m", 4),
                    ("m", "x2", 1), ("x2", "t", 1), ("m", "y2", 6), ("y2", "t", 6)]:
        G.add_edge(u, v, flow=f)
    return G


def test_min_gen_set_no_solution_after_time_limit(monkeypatch):
    # The minimum generating set of {1, 2, 3} with sum 7 has 3 elements (e.g. {1, 2, 4}).
    # If the model with 3 elements times out, we must not return a generating set with 4 elements.
    tried_k = fake_min_gen_set_time_limit(monkeypatch, k_time_limit=3)
    model = fp.MinGenSet(numbers=[1, 2, 3, 4, 5, 6], total=7, weight_type=int, lowerbound=3)
    assert not model.solve()
    assert not model.is_solved()
    assert tried_k == [3]


def test_min_gen_set_symmetry_breaking_orders_all_elements():
    model = fp.MinGenSet(numbers=[1, 2, 3], total=7, weight_type=int, lowerbound=3, solver_options={"external_solver": "highs"})
    assert model.solve()
    assert model.get_solution() == [1, 2, 4]
    # k - 1 ordering constraints on the k = 3 elements
    model._create_solver(k=3)
    assert sum(1 for name in model.solver.solver.getLp().row_names_ if name.startswith("b_")) == 2


def test_min_gen_set_time_limit_is_for_the_whole_solve(monkeypatch):
    # Every k gets only the remaining time, not the full time limit
    time_limits = record_solver_time_limits(monkeypatch)
    model = fp.MinGenSet(numbers=[1, 2, 3, 4, 5, 6], total=7, weight_type=int, lowerbound=1, solver_options={"time_limit": 10})
    assert model.solve()
    assert len(model.get_solution()) == 3
    assert len(time_limits) == 3
    assert all(0 < time_limit <= 10 for time_limit in time_limits)
    assert time_limits == sorted(time_limits, reverse=True)
    assert time_limits[-1] < 10


def test_mfd_min_gen_set_time_limit_gives_no_lower_bound(monkeypatch):
    # (Bug E11) If MinGenSet times out with 3 elements (its minimum), MinFlowDecomp must not use a larger generating set as
    # lower bound (nor stop), but continue with the other lower bounds
    tried_k = fake_min_gen_set_time_limit(monkeypatch, k_time_limit=3)
    model = fp.MinFlowDecomp(two_bubbles_dag(), flow_attr="flow", weight_type=int, optimization_options={"use_min_gen_set_lowerbound": True})
    assert model.solve()
    assert tried_k[-1] == 3
    assert model.get_lowerbound_k() <= 3
    solution = model.get_solution()
    assert len(solution["paths"]) == 3
    assert all(weight > 0 for weight in solution["weights"])


def test_mfd_min_gen_set_not_solved_does_not_exit(monkeypatch):
    # MinFlowDecomp used to call exit(0) when MinGenSet was not solved
    monkeypatch.setattr(fp.MinGenSet, "solve", lambda self: False)
    model = fp.MinFlowDecomp(two_bubbles_dag(), flow_attr="flow", weight_type=int, optimization_options={"use_min_gen_set_lowerbound": True})
    assert model.solve()
    assert model.get_objective_value() == 3


mfd_graphs = [
    (fp.graphutils.read_graphs("./tests/test_graphs_flow_conservation.graph")[4], 10),
    (fp.graphutils.read_graphs("./tests/acyclic_graphs/gt15.kmer21.(612000.618000).V89.E128.acyc.graph")[0], 15),
]

lowerbound_options = [
    {"use_min_gen_set_lowerbound": True},
    {"use_min_gen_set_lowerbound": True, "use_min_gen_set_lowerbound_partition_constraints": True},
    {"use_min_gen_set_lowerbound": True, "optimize_with_guessed_weights": True},
    {"use_subgraph_scanning_lowerbound": True},
]


@pytest.mark.parametrize("time_limit", [1e-4, 0.01, 0.05])
@pytest.mark.parametrize("optimization_options", lowerbound_options)
@pytest.mark.parametrize("graph, optimum", mfd_graphs)
def test_mfd_tiny_time_limits(monkeypatch, graph, optimum, optimization_options, time_limit):
    time_limits = record_solver_time_limits(monkeypatch)
    start_time = time.perf_counter()
    model = fp.MinFlowDecomp(
        graph,
        flow_attr="flow",
        weight_type=int,
        optimization_options=dict(optimization_options),
        solver_options={"time_limit": time_limit},
    )
    if model.solve():
        solution = model.get_solution()
        assert len(solution["paths"]) == optimum
        assert all(weight > 0 for weight in solution["weights"])
        assert model.is_valid_solution()
    assert all(limit > 0 for limit in time_limits), f"non-positive time limit passed to the solver: {time_limits}"
    # Once the time budget is exhausted, we stop, so the total time stays bounded (it includes building the models)
    assert time.perf_counter() - start_time < 30


def test_mfd_runtime_bounded_after_time_budget_is_exhausted():
    # The subgraph scanning exhausts the time budget of 1 s. Afterwards, MinFlowDecomp used to pass negative time limits to
    # the next ILPs, which HiGHS rejects, solving then without a time limit (for more than 5 minutes on this graph).
    graph = fp.graphutils.read_graphs("./tests/acyclic_graphs/gt15.kmer21.(288000.294000).V390.E560.acyc.graph")[0]
    all_optimizations_off = {
        "optimize_with_greedy": False,
        "optimize_with_flow_safe_paths": False,
        "optimize_with_safe_sequences": False,
        "optimize_with_safe_zero_edges": False,
        "optimize_with_symmetry_breaking_lexicographic_paths": False,
        "optimize_with_lp_tightening_constraints": False,
    }
    start_time = time.perf_counter()
    model = fp.MinFlowDecomp(
        graph,
        flow_attr="flow",
        weight_type=int,
        optimization_options={**all_optimizations_off, "use_subgraph_scanning_lowerbound": True},
        solver_options={"time_limit": 1},
    )
    if model.solve():
        assert model.get_objective_value() == 15
    assert time.perf_counter() - start_time < 30


@pytest.mark.parametrize("time_limit", [1e-4, 0.01, 0.05])
def test_mfd_cycles_tiny_time_limits(monkeypatch, time_limit):
    time_limits = record_solver_time_limits(monkeypatch)
    graph, optimum = mfd_graphs[0]
    model = fp.MinFlowDecompCycles(
        graph,
        flow_attr="flow",
        weight_type=int,
        optimization_options={"use_min_gen_set_lowerbound": True, "optimize_with_guessed_weights": True},
        solver_options={"time_limit": time_limit},
    )
    if model.solve():
        solution = model.get_solution()
        assert len(solution["walks"]) == optimum
        assert all(weight > 0 for weight in solution["weights"])
    assert all(limit > 0 for limit in time_limits), f"non-positive time limit passed to the solver: {time_limits}"


@pytest.mark.parametrize("model_type", [fp.MinPathCover, fp.MinPathCoverCycles])
def test_min_path_cover_tiny_time_limit(monkeypatch, model_type):
    time_limits = record_solver_time_limits(monkeypatch)
    graph, _ = mfd_graphs[1]
    model = model_type(graph, cover_type="edge", solver_options={"time_limit": 1e-4})
    model.solve()
    assert all(limit > 0 for limit in time_limits), f"non-positive time limit passed to the solver: {time_limits}"


@pytest.fixture(autouse=True)
def _without_affine_decomposition(monkeypatch):
    # These tests inspect the loop over k of MinFlowDecomp, which the route-exchange decomposition (default on for
    # small integer instances, solved before the loop) would bypass; it is tested in test_affine_decomposition.py
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_affine_decomposition", False)

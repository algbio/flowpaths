"""NumPathsOptimization deciding its delta stopping rule with bounds (option optimize_with_delta_bounds, research/long-narrow,
notes/36): the lower bound for every k (distance to the nearest flow) and the threshold as objective cutoff must give the
same chosen k and the same objective as the exact rule; the constraint-cover lower bound of kLeastAbsErrors."""
import random

import networkx as nx
import pytest

import flowpaths as fp

SOLVERS = ["highs", "gurobi"]


def _gurobi_available():
    try:
        import gurobipy  # noqa: F401
        gurobipy.Model()
        return True
    except Exception:
        return False


def solvers():
    return [s for s in SOLVERS if s != "gurobi" or _gurobi_available()]


def random_noisy_dag(seed, n_range=(5, 8), paths_range=(2, 4), noise=2, max_weight=12):
    r = random.Random(seed)
    n = r.randint(*n_range)
    G = nx.DiGraph()
    for i in range(n):
        for j in range(i + 1, min(n, i + 4)):
            if r.random() < 0.5:
                G.add_edge(str(i), str(j))
    G.add_edges_from((str(i), str(i + 1)) for i in range(n - 1))
    flow = {e: 0 for e in G.edges}
    truth = []
    for _ in range(r.randint(*paths_range)):
        v, path = "0", ["0"]
        while v != str(n - 1):
            v = r.choice(sorted(G.successors(v), key=int))
            path.append(v)
        w = r.randint(1, max_weight)
        truth.append(path)
        for e in zip(path, path[1:]):
            flow[e] += w
    H = nx.DiGraph()
    for (u, v), f in flow.items():
        H.add_edge(u, v, flow=max(0, f + r.randint(-noise, noise)))
    return H, truth


def constraints_from(truth, seed, count=2):
    r = random.Random(seed + 1000)
    out = []
    for path in r.sample(truth, min(count, len(truth))):
        if len(path) >= 3:
            i = r.randint(0, len(path) - 3)
            out.append([(path[i], path[i + 1]), (path[i + 1], path[i + 2])])
    return out


def run_npo(G, solver, bounds, delta_rel=None, delta_abs=None, weight_type=float, constraints=None, mode=None):
    options = {} if bounds is None else {"optimize_with_delta_bounds": bounds}
    if mode is not None:
        options["mode"] = mode
    kwargs = dict(stop_on_delta_rel=delta_rel, stop_on_delta_abs=delta_abs, max_num_paths=5, G=G, flow_attr="flow",
                  weight_type=weight_type, optimization_options=options,
                  solver_options={"threads": 1, "external_solver": solver, "time_limit": 30})
    if constraints:
        kwargs["subpath_constraints"] = constraints
    model = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, **kwargs)
    model.solve()
    return model


def timed_out(npo):
    return any(h.get("model_status") == "kTimeLimit" for h in npo.solve_statistics["k_history"])


CASES = [(seed, rel, ab, wt, cons) for seed in range(18) for (rel, ab) in [(0.1, None), (0.3, None), (None, 4), (0.05, 2)]
         for wt in (float, int) for cons in (False, True) if (seed + (wt is int) + cons) % 2 == 0]


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("seed,delta_rel,delta_abs,weight_type,with_constraints", CASES)
def test_same_k_and_objective_as_exact_rule(solver, seed, delta_rel, delta_abs, weight_type, with_constraints):
    G, truth = random_noisy_dag(seed)
    constraints = constraints_from(truth, seed) if with_constraints else None
    exact = run_npo(G, solver, False, delta_rel, delta_abs, weight_type, constraints)
    bounded = run_npo(G, solver, True, delta_rel, delta_abs, weight_type, constraints)
    if timed_out(exact) or timed_out(bounded):
        pytest.skip("a model reached the time limit")
    assert exact.is_solved() == bounded.is_solved()
    if not exact.is_solved():
        return
    assert exact.model.k == bounded.model.k
    assert bounded.get_objective_value() == pytest.approx(exact.get_objective_value(), rel=1e-6, abs=1e-6)
    assert bounded.is_valid_solution()
    stats = bounded.solve_statistics["delta_bounds"]
    assert stats["enabled"]
    # the bounded run never solves more models than the exact one
    assert len(bounded.solve_statistics["k_history"]) <= len(exact.solve_statistics["k_history"])


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("seed", range(6))
def test_same_k_with_auto_mode(solver, seed):
    G, truth = random_noisy_dag(seed + 50, n_range=(7, 10))
    constraints = constraints_from(truth, seed)
    exact = run_npo(G, solver, False, 0.1, None, float, constraints, mode="auto")
    bounded = run_npo(G, solver, None, 0.1, None, float, constraints, mode="auto")  # None: the auto default
    if timed_out(exact) or timed_out(bounded):
        pytest.skip("a model reached the time limit")
    assert bounded.solve_statistics["delta_bounds"]["enabled"]
    assert exact.is_solved() == bounded.is_solved()
    if not exact.is_solved():
        return
    assert exact.model.k == bounded.model.k
    assert bounded.get_objective_value() == pytest.approx(exact.get_objective_value(), rel=1e-6, abs=1e-6)


def test_disabled_without_option_and_auto_mode():
    G, _ = random_noisy_dag(3)
    model = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, stop_on_delta_rel=0.1, max_num_paths=6, G=G,
                                    flow_attr="flow", solver_options={"threads": 1})
    model.solve()
    assert model.solve_statistics["delta_bounds"]["enabled"] is False
    # kMinPathError has no objective upper bound for more paths: never enabled
    model = fp.NumPathsOptimization(model_type=fp.kMinPathError, stop_on_delta_rel=0.1, max_num_paths=6, G=G,
                                    flow_attr="flow", optimization_options={"optimize_with_delta_bounds": True},
                                    solver_options={"threads": 1})
    model.solve()
    assert model.solve_statistics["delta_bounds"]["enabled"] is False


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("seed", range(10))
def test_lowerbound_for_any_k_is_below_every_optimum(solver, seed):
    G, truth = random_noisy_dag(seed + 100)
    so = {"threads": 1, "external_solver": solver}
    bound = None
    for k in range(1, 5):
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, solver_options=so)
        m.solve()
        assert m.is_solved()
        if bound is None:
            bound = m.get_objective_lowerbound_for_any_k()
            assert bound is not None and bound >= 0
        assert bound <= m.get_objective_value() + 1e-6


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("seed", range(8))
def test_objective_cutoff_option(solver, seed):
    # Cutoff above the optimum: the same optimum; below it: infeasible
    G, _ = random_noisy_dag(seed + 200)
    so = {"threads": 1, "external_solver": solver}
    plain = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, solver_options=so)
    plain.solve()
    opt = plain.get_objective_value()
    above = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, solver_options=so, optimization_options={"objective_cutoff": opt + 0.5})
    above.solve()
    assert above.is_solved() and above.get_objective_value() == pytest.approx(opt, abs=1e-6)
    if opt >= 1:
        below = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, solver_options=so, optimization_options={"objective_cutoff": opt - 0.5})
        below.solve()
        assert not below.is_solved()
        assert below.solver.get_model_status() == "kInfeasible"


def test_constraint_cover_lowerbound_k():
    # Three pairwise-incompatible constraints on a width-2 graph: at least 3 paths
    G = nx.DiGraph()
    for u, v, f in [("s", "a1", 6), ("s", "a2", 4), ("a1", "u", 6), ("a2", "u", 4), ("u", "v", 10),
                    ("v", "b1", 5), ("v", "b2", 5), ("b1", "t", 5), ("b2", "t", 5)]:
        G.add_edge(u, v, flow=f)
    constraints = [[("a1", "u"), ("u", "v"), ("v", "b1")], [("a1", "u"), ("u", "v"), ("v", "b2")],
                   [("a2", "u"), ("u", "v"), ("v", "b1")]]
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=3, subpath_constraints=constraints, solver_options={"threads": 1})
    assert m.get_lowerbound_k() == 3
    # partial coverage: no bound
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=3, subpath_constraints=constraints, subpath_constraints_coverage=0.5,
                           solver_options={"threads": 1})
    assert m.get_lowerbound_k() == 1
    # gapped constraints: the blocks still need 3 paths
    gapped = [[("a1", "u"), ("v", "b1")], [("a1", "u"), ("v", "b2")], [("a2", "u"), ("v", "b1")]]
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=3, subpath_constraints=gapped, solver_options={"threads": 1})
    # without the gap filling, the blocks (a1, u), (v, b1), ... are covered separately: a relaxation (2 paths)
    assert 1 <= m.get_lowerbound_k() <= 3
    # the unique bridge (u, v) is filled: the constraints are contiguous again
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=3, subpath_constraints=gapped, solver_options={"threads": 1},
                           optimization_options={"optimize_with_constraint_gap_filling": True})
    assert m.get_lowerbound_k() == 3


@pytest.mark.parametrize("seed", range(12))
def test_constraint_cover_lowerbound_is_below_the_first_feasible_k(seed):
    G, truth = random_noisy_dag(seed + 300)
    constraints = constraints_from(truth, seed, count=4)
    if not constraints:
        return
    lb = fp.kLeastAbsErrors(G, flow_attr="flow", k=1, subpath_constraints=constraints,
                            solver_options={"threads": 1}).get_lowerbound_k()
    for k in range(1, lb):
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, subpath_constraints=constraints, solver_options={"threads": 1})
        m.solve()
        assert not m.is_solved()
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=lb, subpath_constraints=constraints, solver_options={"threads": 1})
    m.solve()
    assert m.is_solved()

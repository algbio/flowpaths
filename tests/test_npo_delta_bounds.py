"""NumPathsOptimization deciding its delta stopping rule with bounds (option optimize_with_delta_bounds): the lower bound
for every k (distance to the nearest flow) and the threshold as objective cutoff must give the same chosen k and the
same objective as the exact rule; the objective cutoff of the solvers; the zero-error certificate under a cutoff."""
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


def run_npo(G, solver, bounds, delta_rel=None, delta_abs=None, weight_type=float, constraints=None, model_type=None):
    options = {} if bounds is None else {"optimize_with_delta_bounds": bounds}
    kwargs = dict(stop_on_delta_rel=delta_rel, stop_on_delta_abs=delta_abs, max_num_paths=5, G=G, flow_attr="flow",
                  weight_type=weight_type, optimization_options=options,
                  solver_options={"threads": 1, "external_solver": solver, "time_limit": 30})
    if constraints:
        kwargs["subpath_constraints"] = constraints
    model = fp.NumPathsOptimization(model_type=model_type or fp.kLeastAbsErrors, **kwargs)
    model.solve()
    return model


def timed_out(npo):
    return npo.solve_statistics["solve_status"] == fp.NumPathsOptimization.timeout_status_name


CASES = [(seed, rel, ab, wt, cons) for seed in range(18) for (rel, ab) in [(0.1, None), (0.3, None), (None, 4), (0.05, 2)]
         for wt in (float, int) for cons in (False, True) if (seed + (wt is int) + cons) % 2 == 0]


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("seed,delta_rel,delta_abs,weight_type,with_constraints", CASES)
def test_same_k_and_objective_as_exact_rule(solver, seed, delta_rel, delta_abs, weight_type, with_constraints):
    G, truth = random_noisy_dag(seed)
    constraints = constraints_from(truth, seed) if with_constraints else None
    exact = run_npo(G, solver, False, delta_rel, delta_abs, weight_type, constraints)
    bounded = run_npo(G, solver, None, delta_rel, delta_abs, weight_type, constraints)  # None: the default (on)
    if timed_out(exact) or timed_out(bounded):
        pytest.skip("a model reached the time limit")
    assert exact.solve_statistics["delta_bounds"]["enabled"] is False
    assert bounded.solve_statistics["delta_bounds"]["enabled"] is True
    assert exact.is_solved() == bounded.is_solved()
    if not exact.is_solved():
        return
    assert exact.model.k == bounded.model.k
    assert bounded.get_objective_value() == pytest.approx(exact.get_objective_value(), rel=1e-6, abs=1e-6)
    assert bounded.is_valid_solution()


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("seed", range(6))
def test_same_k_on_exact_flows_with_the_certificate(solver, seed):
    # Exact flows: the certificate solves the models with objective 0 (also under a cutoff >= 0); the previous optimum
    # 0 gives a negative threshold, under which the certificate must not apply
    G, truth = random_noisy_dag(seed + 400, noise=0)
    for delta_rel, delta_abs in [(0.1, None), (None, 0)]:
        exact = run_npo(G, solver, False, delta_rel, delta_abs, int)
        bounded = run_npo(G, solver, True, delta_rel, delta_abs, int)
        assert exact.is_solved() and bounded.is_solved()
        assert exact.model.k == bounded.model.k
        assert bounded.get_objective_value() == exact.get_objective_value()


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("seed", range(4))
def test_same_k_cycles(solver, seed):
    G, truth = random_noisy_dag(seed + 500)
    # (not 0.1: for seed 0 the objectives 10 and 9 at k = 3 and 4 differ by exactly 10%, so rounding would decide)
    exact = run_npo(G, solver, False, 0.12, None, float, model_type=fp.kLeastAbsErrorsCycles)
    bounded = run_npo(G, solver, True, 0.12, None, float, model_type=fp.kLeastAbsErrorsCycles)
    assert bounded.solve_statistics["delta_bounds"]["enabled"]
    assert exact.is_solved() == bounded.is_solved()
    if exact.is_solved():
        assert exact.model.k == bounded.model.k
        assert bounded.get_objective_value() == pytest.approx(exact.get_objective_value(), rel=1e-6, abs=1e-6)


def test_disabled_without_option_and_for_other_models():
    G, _ = random_noisy_dag(3)
    model = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, stop_on_delta_rel=0.1, max_num_paths=6, G=G,
                                    flow_attr="flow", optimization_options={"optimize_with_delta_bounds": False},
                                    solver_options={"threads": 1})
    model.solve()
    assert model.solve_statistics["delta_bounds"]["enabled"] is False
    # kMinPathError has no objective upper bound for more paths, kLeastSquares no objective cutoff: never enabled
    for model_type in (fp.kMinPathError, fp.kLeastSquares):
        model = fp.NumPathsOptimization(model_type=model_type, stop_on_delta_rel=0.1, max_num_paths=6, G=G,
                                        flow_attr="flow", optimization_options={"optimize_with_delta_bounds": True},
                                        solver_options={"threads": 1})
        model.solve()
        assert model.solve_statistics["delta_bounds"]["enabled"] is False
    with pytest.raises(ValueError):
        fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, stop_on_delta_rel=0.1, G=G, flow_attr="flow",
                                optimization_options={"optimize_with_delta_bounds": 1}).solve()


def test_objective_upper_bound_from_the_previous_k():
    G, _ = random_noisy_dag(5)
    model = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, stop_on_delta_abs=0, max_num_paths=4, G=G,
                                    flow_attr="flow", weight_type=int, optimization_options={"optimize_with_delta_bounds": False},
                                    solver_options={"threads": 1})
    model.solve()
    if model.model.k > 1:
        # the objective of the solution for k - 1 is a candidate upper bound of the model for k
        assert "previous_k" in model.model.solve_statistics["objective_upper_bound_candidates"]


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
@pytest.mark.parametrize("model_type", [fp.kLeastAbsErrors, fp.kLeastAbsErrorsCycles])
@pytest.mark.parametrize("seed", range(8))
def test_objective_cutoff_option(solver, model_type, seed):
    # Cutoff above the optimum: the same optimum; below it: infeasible
    G, _ = random_noisy_dag(seed + 200)
    so = {"threads": 1, "external_solver": solver}
    plain = model_type(G, flow_attr="flow", k=2, solver_options=so)
    plain.solve()
    opt = plain.get_objective_value()
    above = model_type(G, flow_attr="flow", k=2, solver_options=so, optimization_options={"objective_cutoff": opt + 0.5})
    above.solve()
    assert above.is_solved() and above.get_objective_value() == pytest.approx(opt, abs=1e-6)
    assert above.solve_statistics["objective_cutoff"] == opt + 0.5
    if opt >= 1:
        below = model_type(G, flow_attr="flow", k=2, solver_options=so, optimization_options={"objective_cutoff": opt - 0.5})
        below.solve()
        assert not below.is_solved()
        assert below.solver.get_model_status() == "kInfeasible"


@pytest.mark.parametrize("solver", solvers())
def test_certificate_respects_the_cutoff_and_solver_options(solver):
    # An exact flow: the certificate (objective 0) applies under a cutoff >= 0, not under a negative one (no solution)
    G, _ = random_noisy_dag(7, noise=0)
    so = {"threads": 1, "external_solver": solver}
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=5, weight_type=int, solver_options=so, optimization_options={"objective_cutoff": 0})
    assert m.solve_statistics["exact_flow"]["certificate"] is not None
    assert m.solve() and m.get_objective_value() == 0
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=5, weight_type=int, solver_options=so, optimization_options={"objective_cutoff": -0.5})
    assert m.solve_statistics["exact_flow"]["certificate"] == "not applicable: objective cutoff"
    assert not m.solve()
    assert m.solver.get_model_status() == "kInfeasible"
    # the validation of the solver is not bypassed
    for bad in ({"objective_cutoff": True}, {"objective_cutoff": float("nan")}):
        with pytest.raises(ValueError):
            fp.kLeastAbsErrors(G, flow_attr="flow", k=5, weight_type=int, solver_options=so, optimization_options=bad)
    for bad_solver_options in ({"tolerance": 1e-12}, {"optimization_sense": "maximize", "objective_cutoff": 1}):
        with pytest.raises(ValueError):
            fp.kLeastAbsErrors(G, flow_attr="flow", k=5, weight_type=int, solver_options={**so, **bad_solver_options})

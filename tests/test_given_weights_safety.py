"""
The given-weights safety R_agg of kLeastAbsErrors and kLeastSquares (option optimize_with_given_weights_safety, see
flowpaths/utils/givenweightssafety.py): brute force on tiny instances (every safe path lies in a positive-weight path of
every solution of objective at most U, a certificate is optimal); the same optimum with the option on, off and default,
both solvers, with subpath constraints (full and partial coverage, minimum weight 0), additional edges and contraction;
the model check of the restricted-master solutions (E60); the default rule, the size gate (r15) and the deferral (r23; kLeastAbsErrors with Gurobi, kLeastSquares with
every solver).
"""
import itertools
import math

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import givenweightssafety as gws

from test_npo_delta_bounds import random_noisy_dag, constraints_from, solvers

ON = {"optimize_with_given_weights_safety": True, "given_weights_safety_min_size": 0,
      "given_weights_safety_deferral_time": 0, "optimize_with_smallk_loss_dp": False}
OFF = {"optimize_with_given_weights_safety": False, "optimize_with_smallk_loss_dp": False}


@pytest.fixture(autouse=True)
def without_local_search(monkeypatch):
    """The local search replaces R_agg in its default rule: off here, so that the rule of R_agg itself is tested."""
    monkeypatch.setattr(fp.kLeastAbsErrors, "optimize_with_loss_local_search", False)
    monkeypatch.setattr(fp.kLeastSquares, "optimize_with_loss_local_search", False)


def make(model, G, k, options, solver="highs", **kwargs):
    cls = fp.kLeastAbsErrors if model == "lae" else fp.kLeastSquares
    return cls(G, flow_attr="flow", k=k, weight_type=int, optimization_options=dict(options),
               solver_options={"external_solver": solver, "threads": 1, "time_limit": 60}, **kwargs)


def solve(model, G, k, options, solver="highs", **kwargs):
    m = make(model, G, k, options, solver, **kwargs)
    m.solve()
    return m


def milp_objective(m):
    # (kLeastSquares with HiGHS: the piecewise-linear objective that is minimized; two of its optima can have different
    # exact objectives)
    assert m.is_solved()
    if isinstance(m, fp.kLeastSquares) and not m.exact:
        return round(m.solver.get_objective_value(), 5)
    return round(m.get_objective_value(), 5)


# ---------------------------------------------------------------------------------------------- brute force
def x_objective(m, phi, used):
    """The objective of the model for the explained flows `phi` (edges of m.G) and the set of used edges."""
    value = 0.0
    for e in m.G.edges():
        if e in m.edges_to_ignore or e in m.additional_edges or e[0] == m.G.source or e[1] == m.G.sink:
            continue
        f, c = m.G.edges[e]["flow"], m.edge_error_scaling.get(e, 1)
        r = f - phi.get(e, 0)
        if isinstance(m, fp.kLeastAbsErrors):
            value += c * math.ceil(abs(r) - 1e-9)
        elif m.exact:
            value += c * r * r
        else:
            a = m._get_residual_breakpoints(e[0], e[1], m._get_residual_range(e[0], e[1]))
            value += c * max([0.0] + [2 * b * r - b * b for b in a])
    if len(m.additional_edges) > 0:
        value += m.additional_edges_lambda * sum(1 for e in m.additional_edges if e in used)
    return value


def covers(m, path_edges, constraint):
    if m.subpath_constraints_coverage_length is None:
        need = len(constraint) * m.subpath_constraints_coverage
        have = sum(1 for e in constraint if e in path_edges)
    else:
        need = sum(m.G.edges[e].get(m.length_attr, 1) for e in constraint) * m.subpath_constraints_coverage_length
        have = sum(m.G.edges[e].get(m.length_attr, 1) for e in constraint if e in path_edges)
    return have >= need - 1e-9


def brute_force_solutions(m):
    """All solutions of the model (k source-to-sink paths, integer weights within the model's bound): (objective,
    paths as edge lists, weights)."""
    G = m.G
    paths = [list(zip(p[:-1], p[1:])) for p in nx.all_simple_paths(G, G.source, G.sink)]
    wub = int(math.floor(m._objective_bound_weight_ub() + 1e-9))
    min_weight = m._get_subpath_constraints_min_weight(int)
    constraints = m.subpath_constraints[:m.num_input_subpath_constraints]
    for combo in itertools.combinations_with_replacement(range(len(paths)), m.k):
        edge_sets = [set(paths[i]) for i in combo]
        for weights in itertools.product(range(wub + 1), repeat=m.k):
            if any(not any(w >= min_weight and covers(m, E, R) for E, w in zip(edge_sets, weights)) for R in constraints):
                continue
            phi = {}
            for E, w in zip(edge_sets, weights):
                for e in E:
                    phi[e] = phi.get(e, 0) + w
            used = set().union(*edge_sets)
            yield x_objective(m, phi, used), [paths[i] for i in combo], list(weights)


def check_brute_force(m):
    st = m.solve_statistics
    U = st["given_weights_safety_upper_bound"]
    safe = m.given_weights_safety_paths
    best = math.inf
    for value, paths, weights in brute_force_solutions(m):
        best = min(best, value)
        if value > U + 1e-6 * max(1.0, abs(U)):
            continue
        for P in safe:
            assert any(w > 0 and gws.is_subpath(P, path) for path, w in zip(paths, weights)), \
                f"safe path {P} avoided by a solution of value {value} <= U = {U}: {paths} {weights}"
    assert best <= U + 1e-6 * max(1.0, abs(U))
    if st["given_weights_safety_certified"]:
        assert best >= U - 1e-6 * max(1.0, abs(U))
    return best


def tiny(seed):
    return random_noisy_dag(seed, n_range=(4, 6), paths_range=(2, 3), noise=1, max_weight=4)


BRUTE_CASES = [(model, seed) for model in ("lae", "ls") for seed in range(14)]


@pytest.mark.parametrize("model,seed", BRUTE_CASES)
def test_brute_force_safe_paths(model, seed):
    G, truth = tiny(seed)
    checked = 0
    for k in (2, 3):
        if k == 3 and seed % 3 != 0:
            continue
        m = make(model, G, k, ON)
        if m.solve_statistics.get("given_weights_safety_status") is None:
            continue
        best = check_brute_force(m)
        m.solve()
        assert milp_objective(m) == pytest.approx(best, abs=1e-5) or not isinstance(m, fp.kLeastAbsErrors)
        checked += 1
    assert checked > 0 or seed % 2 == 1


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("coverage", ["full", "partial", "min_weight_0"])
def test_brute_force_with_subpath_constraints(seed, coverage):
    G, truth = tiny(seed + 100)
    constraints = constraints_from(truth, seed, count=2)
    if not constraints:
        pytest.skip("no constraint")
    kwargs = {"subpath_constraints": constraints}
    if coverage == "partial":
        kwargs["subpath_constraints_coverage"] = 0.5
    elif coverage == "min_weight_0":
        kwargs["subpath_constraints_min_weight"] = 0
    m = make("lae", G, 2, ON, **kwargs)
    if m.solve_statistics.get("given_weights_safety_status") is None:
        pytest.skip(m.solve_statistics.get("given_weights_safety"))
    best = check_brute_force(m)
    m.solve()
    assert milp_objective(m) == pytest.approx(best, abs=1e-5)


ENGINE_CASES = [(model, seed, slack) for model in ("lae", "ls") for seed in range(14) for slack in (0, 1, 3)]


@pytest.mark.parametrize("model,seed,slack", ENGINE_CASES)
def test_brute_force_engine_with_larger_upper_bounds(model, seed, slack):
    # Every U >= OPT gives safe paths for the solutions of objective <= U; with U above the optimum the certificate
    # does not apply, so the TopDown search runs
    G, truth = tiny(seed)
    m = make(model, G, 2, ON)
    instance = m._given_weights_safety_instance()
    if isinstance(instance, str):
        pytest.skip(instance)
    U = instance["U"] + slack
    instance["U"] = U
    engine = gws.ModelGivenWeightsSafety(D=m.G_model, k=m.k, known_safe_lists=[], solver_options={"threads": 1}, **instance)
    safe = [[e for edge in P for e in m.contraction.get_expansion(edge)] for P in engine.compute()]
    best = math.inf
    for value, paths, weights in brute_force_solutions(m):
        best = min(best, value)
        if value > U + 1e-6 * max(1.0, abs(U)):
            continue
        for P in safe:
            assert any(w > 0 and gws.is_subpath(P, path) for path, w in zip(paths, weights)), \
                f"safe path {P} avoided by a solution of value {value} <= U = {U}"
    if engine.certificate is not None:
        assert best >= engine.U - 1e-6 * max(1.0, abs(engine.U))


def test_engine_with_larger_upper_bounds_finds_safe_paths():
    # the brute-force test above is not vacuous
    found = 0
    for seed in range(8):
        G, _ = tiny(seed)
        m = make("lae", G, 2, ON)
        instance = m._given_weights_safety_instance()
        instance["U"] += 1
        found += len(gws.ModelGivenWeightsSafety(D=m.G_model, k=2, **instance).compute()) > 0
    assert found >= 4


def test_some_safe_paths_and_certificates():
    # the brute-force tests are not vacuous
    found = certified = 0
    for seed in range(14):
        G, _ = tiny(seed)
        for model in ("lae", "ls"):
            m = make(model, G, 2, ON)
            found += len(m.given_weights_safety_paths) > 0
            certified += bool(m.solve_statistics.get("given_weights_safety_certified"))
    assert found >= 3
    assert certified >= 1


# ---------------------------------------------------------------------------------------------- same optimum
SAME_CASES = [(model, seed, variant) for model in ("lae", "ls") for seed in range(8)
              for variant in ("plain", "constraints", "partial", "no_contraction", "additional")
              if not (model == "ls" and variant == "additional")]


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("model,seed,variant", SAME_CASES)
def test_same_optimum_on_off_default(solver, model, seed, variant):
    G, truth = random_noisy_dag(seed + 200, n_range=(6, 9), noise=2, max_weight=10)
    kwargs, extra = {}, {}
    if variant in ("constraints", "partial"):
        kwargs["subpath_constraints"] = constraints_from(truth, seed)
        if variant == "partial":
            kwargs["subpath_constraints_coverage"] = 0.5
    if variant == "no_contraction":
        extra["optimize_with_unitig_contraction"] = False
    if variant == "additional":
        nodes = sorted(G.nodes, key=int)
        kwargs["additional_edges"] = [(nodes[0], nodes[-1])] if not G.has_edge(nodes[0], nodes[-1]) else []
        if not kwargs["additional_edges"]:
            pytest.skip("no additional edge")
    k = 3
    values = {}
    for name, options in (("off", OFF), ("on", ON), ("default", {})):
        m = solve(model, G, k, {**options, **extra}, solver, **kwargs)
        values[name] = milp_objective(m)
    assert values["on"] == pytest.approx(values["off"], abs=1e-4)
    assert values["default"] == pytest.approx(values["off"], abs=1e-4)


# ---------------------------------------------------------------------------------------------- E60 and the model check
def test_model_check_rejects_constraint_violations():
    # partial coverage: R_agg gets no constraints, so the restricted master may violate them; the model evaluates them
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 9), ("a", "b", 9), ("b", "t", 9), ("s", "c", 1), ("c", "b", 1), ("a", "d", 1), ("d", "t", 1)]:
        G.add_edge(u, v, flow=f)
    constraint = [("s", "c"), ("c", "b"), ("b", "t")]
    m = make("lae", G, 1, {**ON, "optimize_with_unitig_contraction": False}, subpath_constraints=[constraint],
             subpath_constraints_coverage=0.6)
    assert gws.model_subpath_constraints(m) == []
    value = gws.model_solution_value(m)
    D = m.G_model
    heavy = [D.source, "s", "a", "b", "t", D.sink]
    light = [D.source, "s", "c", "b", "t", D.sink]
    assert value([heavy], [9]) is None           # covers 1 of the 3 constraint edges < 0.6
    assert value([light], [3]) is not None
    assert value([light], [0])[1] == [1]        # the model's repair: a covering path gets the minimum weight
    m.solve()
    off = solve("lae", G, 1, OFF, subpath_constraints=[constraint], subpath_constraints_coverage=0.6)
    assert m.get_objective_value() == pytest.approx(off.get_objective_value())
    assert m.solve_statistics["given_weights_safety_upper_bound"] >= off.get_objective_value() - 1e-6


def test_min_weight_zero_has_no_constraint_rows():
    G, truth = tiny(3)
    constraints = constraints_from(truth, 3, count=2)
    m = make("lae", G, 2, ON, subpath_constraints=constraints, subpath_constraints_min_weight=0)
    instance = m._given_weights_safety_instance()
    engine = gws.ModelGivenWeightsSafety(D=m.G_model, k=2, **instance)
    assert engine.min_weight == 0 and len(engine.subpath_constraints) > 0
    rows_without = gws._num_rows_cols(gws._Relaxation(engine).solver)
    engine = gws.ModelGivenWeightsSafety(D=m.G_model, k=2, **{**instance, "min_weight": 1})
    rows_with = gws._num_rows_cols(gws._Relaxation(engine).solver)
    assert rows_without[0] < rows_with[0] and rows_without[1] < rows_with[1]


# ---------------------------------------------------------------------------------------------- options and gates
def test_default_rule():
    G, _ = random_noisy_dag(5, n_range=(7, 9), noise=2, max_weight=10)
    without = {"optimize_with_flow_trusted_edges": False}
    m = make("lae", G, 3, {"given_weights_safety_min_size": 0, **without})
    assert m.solve_statistics["given_weights_safety"].startswith("on: plain greedy U")
    m = make("ls", G, 3, dict(without))
    assert m.solve_statistics["given_weights_safety"].startswith("on: plain greedy U")
    # with the flow-trusted edges: only the gap, and a longer deferral
    for kind in ("lae", "ls"):
        m = fp.__dict__["kLeastAbsErrors" if kind == "lae" else "kLeastSquares"](
            G, flow_attr="flow", k=3, weight_type=int, optimization_options={"given_weights_safety_min_size": 0},
            solver_options={} if kind == "lae" else {"external_solver": "highs"})  # (off in kLeastSquares with CP-SAT)
        assert m.given_weights_safety_deferral_time == 5
        assert m.solve_statistics["given_weights_safety"].startswith("on: plain greedy U")
        assert "deferred" in m.solve_statistics["given_weights_safety"]
    # float weights
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=3, weight_type=float, optimization_options={"given_weights_safety_min_size": 0})
    assert m.solve_statistics["given_weights_safety"] == "off: requires integer weights (weight_type=int)"
    # kMinPathError: not supported
    m = fp.kMinPathError(G, flow_attr="flow", k=3, weight_type=int, optimization_options={"optimize_with_given_weights_safety": True})
    assert m.solve_statistics.get("given_weights_safety", "off: not supported by this model").startswith("off")


def test_default_rule_off_when_most_edges_trusted():
    # one heavy path explained exactly except one light edge: the plain greedy U is small, so T(U) is most edges
    G = nx.DiGraph()
    for u, v, f in [("a", "b", 50), ("b", "c", 50), ("c", "d", 50), ("d", "e", 50), ("b", "x", 1), ("x", "d", 0)]:
        G.add_edge(u, v, flow=f)
    options = {"given_weights_safety_min_size": 0, "optimize_with_exact_flow_certificate": False, "optimize_with_smallk_loss_dp": False}
    m = make("lae", G, 1, {**options, "optimize_with_flow_trusted_edges": False})
    assert m.solve_statistics["given_weights_safety"].startswith("off: |T(U)|/m")


def test_default_rule_off_without_gap():
    G = nx.DiGraph()
    for u, v, f in [("a", "b", 3), ("b", "c", 3), ("a", "c", 2)]:
        G.add_edge(u, v, flow=f)
    m = make("lae", G, 2, {"given_weights_safety_min_size": 0, "optimize_with_exact_flow_certificate": False, "optimize_with_smallk_loss_dp": False})
    assert m.solve_statistics["given_weights_safety"].startswith("off: plain greedy U = 0")


def test_size_gate():
    G, _ = tiny(1)
    m = make("lae", G, 2, {"optimize_with_given_weights_safety": True, "optimize_with_smallk_loss_dp": False})
    assert m.given_weights_safety_min_size == 100
    assert m.solve_statistics["given_weights_safety"].startswith("off: small model")
    m = make("ls", G, 2, {"optimize_with_given_weights_safety": True, "given_weights_safety_deferral_time": 0})
    assert m.given_weights_safety_min_size == 0
    assert "given_weights_safety_status" in m.solve_statistics


def test_invalid_options():
    G, _ = tiny(1)
    for options in ({"optimize_with_given_weights_safety": 1}, {"given_weights_safety_min_size": -1},
                    {"given_weights_safety_deferral_time": True}, {"given_weights_safety_time_limit": "x"}):
        with pytest.raises(ValueError):
            make("lae", G, 2, options)


def test_time_is_subtracted_from_the_solver_time_limit():
    G, _ = random_noisy_dag(7, n_range=(7, 9), noise=2, max_weight=10)
    m = make("lae", G, 3, ON)
    assert m.solve_statistics["given_weights_safety_time"] > 0
    assert m.solver.time_limit < 60


def test_certificate_fixes_the_layers():
    for seed in range(14):
        G, _ = tiny(seed)
        m = make("lae", G, 2, ON)
        if m.solve_statistics.get("given_weights_safety_certified"):
            assert m.paths_to_fix == m._given_weights_safety_certificate
            assert len(m.paths_to_fix) == 2
            m.solve()
            assert milp_objective(m) == pytest.approx(m.solve_statistics["given_weights_safety_upper_bound"])
            return
    pytest.fail("no certified instance")


# ---------------------------------------------------------------------------------------------- deferral (r23)
def test_deferral_defaults():
    # kLeastAbsErrors: only with Gurobi (with HiGHS it lost an instance); kLeastSquares: with every solver
    G, _ = random_noisy_dag(7, n_range=(7, 9), noise=2, max_weight=10)
    expected = {("lae", "highs"): 0, ("ls", "highs"): 2.0, ("lae", "gurobi"): 2.0, ("ls", "gurobi"): 2.0}
    for (model, solver), value in expected.items():
        if solver not in solvers():
            continue
        options = {"optimize_with_given_weights_safety": True, "given_weights_safety_min_size": 0}
        # (with the flow trust, 5 s for all)
        assert make(model, G, 3, options, solver).given_weights_safety_deferral_time == 5
        m = make(model, G, 3, {**options, "optimize_with_flow_trusted_edges": False}, solver)
        assert m.given_weights_safety_deferral_time == value, (model, solver)
        decision = m.solve_statistics["given_weights_safety"]
        if value > 0:
            assert "deferred" in decision and "given_weights_safety_status" not in m.solve_statistics
        else:
            assert "deferred" not in decision and "given_weights_safety_status" in m.solve_statistics
        # a given value is kept
        m = make(model, G, 3, {"optimize_with_given_weights_safety": True, "given_weights_safety_min_size": 0,
                               "given_weights_safety_deferral_time": 0, "optimize_with_smallk_loss_dp": False}, solver)
        assert m.given_weights_safety_deferral_time == 0
        assert "given_weights_safety_status" in m.solve_statistics


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("model", ["lae", "ls"])
def test_deferral_solved_in_the_first_phase(solver, model):
    G, _ = random_noisy_dag(7, n_range=(7, 9), noise=2, max_weight=10)
    options = {**ON, "given_weights_safety_deferral_time": 5}
    m = solve(model, G, 3, options, solver)
    phase = m.solve_statistics["given_weights_safety_deferral"]
    assert phase["rebuilt"] is False
    assert "given_weights_safety_status" not in m.solve_statistics
    assert milp_objective(m) == milp_objective(solve(model, G, 3, OFF, solver))


def force_first_phase_timeout(monkeypatch):
    """Makes the first solve stop at its time limit (after finding an incumbent, if any); returns the original solve."""
    import flowpaths.abstractpathmodeldag as pathmodel
    original = pathmodel.AbstractPathModelDAG.solve
    calls = []

    def first_phase_times_out(self):
        calls.append(self)
        if len(calls) == 1:
            self.solver.set_time_limit(1e-3)
            original(self)
            if self.solver.get_model_status() == "kTimeLimit":
                return False
            # (solved within the tiny limit: pretend it timed out, keeping the incumbent)
            self.solver.get_model_status = lambda raw=False: "kTimeLimit"
            self._store_incumbent_solution()
            self._is_solved = False
            return False
        return original(self)

    monkeypatch.setattr(pathmodel.AbstractPathModelDAG, "solve", first_phase_times_out)
    return original


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("model", ["lae", "ls"])
@pytest.mark.parametrize("seed", range(4))
def test_deferral_rebuild(solver, model, seed, monkeypatch):
    # on vs off: the same optimum (kLeastSquares with HiGHS: the same piecewise-linear optimum)
    import flowpaths.abstractpathmodeldag as pathmodel
    original = force_first_phase_timeout(monkeypatch)
    starts = []
    G, truth = random_noisy_dag(seed + 300, n_range=(7, 9), noise=2, max_weight=10)
    kwargs = {"subpath_constraints": constraints_from(truth, seed)} if seed % 2 else {}
    m = make(model, G, 3, {**ON, "given_weights_safety_deferral_time": 1}, solver, **kwargs)
    first = m
    assert m.solve()
    assert m is first
    phase = m.solve_statistics["given_weights_safety_deferral"]
    assert phase["rebuilt"] is True
    assert m.solve_statistics.get("given_weights_safety_status") is not None
    if "incumbent_objective" in phase:
        # the incumbent (evaluated with the least-squares objective, also for the PWL approximation) bounds U; if it
        # is U, it is a MIP start (otherwise a better heuristic solution may fix the layers, e.g. a certificate)
        assert m.solve_statistics["objective_upper_bound"] <= phase["incumbent_objective"] + 1e-9
        if m.solve_statistics["objective_upper_bound_source"] == "given_solution":
            starts.append(phase["start_set"])
        if model == "ls" and not m.exact:
            assert m.solve_statistics["pwl_objective_value"] <= phase["incumbent_objective"] + 1e-6
    monkeypatch.setattr(pathmodel.AbstractPathModelDAG, "solve", original)
    assert milp_objective(m) == milp_objective(solve(model, G, 3, OFF, solver, **kwargs))
    assert all(starts)


@pytest.mark.parametrize("model", ["lae", "ls"])
def test_deferral_rebuilt_model_gets_the_remaining_time(model, monkeypatch):
    # the time of the rebuilding (here slowed down by 0.5 s) is subtracted from the time limit of the rebuilt model
    import time
    from flowpaths.utils import objectivebound
    force_first_phase_timeout(monkeypatch)
    original_bound = objectivebound.ObjectiveBoundTrustedEdgesMixin._apply_objective_bound_trusted_edges
    builds = []

    def slow_bound(self):
        builds.append(self)
        if len(builds) == 2:
            time.sleep(0.5)
        return original_bound(self)

    monkeypatch.setattr(objectivebound.ObjectiveBoundTrustedEdgesMixin, "_apply_objective_bound_trusted_edges", slow_bound)
    G, _ = random_noisy_dag(301, n_range=(7, 9), noise=2, max_weight=10)
    m = make(model, G, 3, {**ON, "given_weights_safety_deferral_time": 1})
    m.solve()
    phase = m.solve_statistics["given_weights_safety_deferral"]
    assert phase["rebuilt"] is True and len(builds) == 2
    assert phase["rebuild_time"] >= 0.5
    assert m.solver.time_limit <= 60 - phase["time"] - phase["rebuild_time"] + 1e-6
    assert m.solver.time_limit == pytest.approx(phase["rebuilt_time_limit"])
    assert m.solver.time_limit > 50


@pytest.mark.parametrize("seed", range(4))
def test_given_solution_becomes_the_heuristic_solution(seed):
    # the internal option used by the deferral: the incumbent becomes U and the heuristic solution of R_agg
    G, _ = random_noisy_dag(seed + 400, n_range=(7, 9), noise=2, max_weight=10)
    off = solve("lae", G, 3, OFF)
    walks, weights = off._objective_bound_solution_walks_and_weights()
    m = make("lae", G, 3, {**ON, "objective_bound_heuristics": [],
                           "objective_upper_bound_solution": ([list(w) for w in walks], list(weights))})
    st = m.solve_statistics
    assert st["objective_upper_bound_source"] == "given_solution"
    assert st["objective_upper_bound"] == pytest.approx(off.get_objective_value())
    assert st["given_weights_safety_upper_bound"] == pytest.approx(off.get_objective_value())
    assert gws.objective_bound_heuristic(m, st["objective_upper_bound"]) is not None
    m.solve()
    assert milp_objective(m) == milp_objective(off)


@pytest.mark.parametrize("seed", range(3))
def test_highs_completes_the_least_squares_mip_start(seed):
    # the start of the deferral sets only the path, product and weight variables; HiGHS completes it on the
    # piecewise-linear model of kLeastSquares (residuals, tangents): with no branching, no heuristics and no presolve,
    # the incumbent is the start, with its piecewise-linear objective
    from flowpaths.utils import warmstart
    # (without the sparse upper bound of kLeastSquares, which would give a start of its own to the model without start)
    no_safety = {**OFF, "optimize_with_safe_sequences": False, "optimize_with_safe_paths": False,
                 "optimize_with_safe_zero_edges": False, "optimize_with_sparse_upper_bound": False}
    G, _ = random_noisy_dag(seed + 300, n_range=(9, 12), noise=2, max_weight=10)
    off = solve("ls", G, 4, OFF)
    walks, weights = off._objective_bound_solution_walks_and_weights()
    values = []
    for with_start in (True, False):
        m = make("ls", G, 4, no_safety)
        if with_start:
            assert warmstart.set_mip_start_from_smaller_solution(m, [list(w) for w in walks], list(weights))
        for option, value in (("mip_max_nodes", 0), ("presolve", "off"), ("mip_heuristic_effort", 0.0)):
            m.solver.solver.setOptionValue(option, value)
        m.solve()
        values.append(m.solver.solver.getInfo().objective_function_value)
    assert values[0] == pytest.approx(off.solver.get_objective_value(), abs=1e-6)
    assert not values[1] < 1e30  # (without the start, no incumbent: the test is not vacuous)

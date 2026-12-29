"""Exact small-k loss dynamic programs (flowpaths/utils/smallkloss.py, utils/smallklossdispatch.py, option
optimize_with_smallk_loss_dp): the algorithms against path/weight enumeration; through the public API of kLeastAbsErrors
(k = 1, 2) and kLeastSquares (k = 1, exact objective) the same optimum as the (M)ILP and as brute force, with both
solvers; the default gate; the cases left to the (M)ILP; fallbacks; the interface of a model solved without an (M)ILP."""
from collections import Counter
from fractions import Fraction
import itertools
import math
import random
import time

import networkx as nx
import numpy as np
import pytest

import flowpaths as fp
from flowpaths.utils import smallklossdispatch
from flowpaths.utils.smallkloss import solve_l1, solve_one_squared

@pytest.fixture(autouse=True)
def _extended_mode(monkeypatch):
    """These tests are about optimizations that are only in the mode "extended" with CP-SAT and Gurobi."""
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")


KEY = "optimize_with_smallk_loss_dp"


def _gurobi_available():
    try:
        import gurobipy  # noqa: F401
        gurobipy.Model()
        return True
    except Exception:
        return False


SOLVERS = [s for s in ("highs", "gurobi") if s != "gurobi" or _gurobi_available()]
needs_gurobi = pytest.mark.skipif(not _gurobi_available(), reason="Gurobi not available")


# ------------------------------------------------------------------------------------------------ oracles
def graph(seed, fractional=False):
    rng = random.Random(seed)
    g = nx.DiGraph()
    for u in range(5):
        for v in range(u + 1, 5):
            if rng.random() < .5:
                g.add_edge(str(u), str(v), flow=rng.randrange(6) + (rng.choice([0, .25, .5]) if fractional else 0))
    if not g.number_of_edges():
        g.add_edge("0", "4", flow=2)
    return g


def all_paths(g):
    sources = [v for v in g if not g.in_degree(v) and g.out_degree(v)]
    sinks = [v for v in g if not g.out_degree(v) and g.in_degree(v)]
    return [p for s in sources for t in sinks for p in nx.all_simple_paths(g, s, t)]


def replay(g, paths, weights, squared=False, ignored=(), scaling=None):
    scaling = scaling or {}
    explained = Counter()
    for path, weight in zip(paths, weights):
        assert weight >= 0 and len(path) > 1
        assert not g.in_degree(path[0]) and not g.out_degree(path[-1])
        for e in zip(path, path[1:]):
            assert g.has_edge(*e)
            explained[e] += weight
    return sum(scaling.get(e, 1) * abs(g.edges[e]["flow"] - explained[e]) ** (2 if squared else 1)
               for e in g.edges if e not in ignored)


def brute_force(g, k, squared=False, ignored=(), scaling=None):
    cap = math.ceil(max(d["flow"] for _, _, d in g.edges(data=True)))
    return min(replay(g, ps, ws, squared, ignored, scaling)
               for ps in itertools.combinations_with_replacement(all_paths(g), k)
               for ws in itertools.product(range(cap + 1), repeat=k))


def model(g, solver="highs", squared=False, enabled=True, **kw):
    cls = fp.kLeastSquares if squared else fp.kLeastAbsErrors
    opts = {KEY: enabled, **kw.pop("optimization_options", {})}
    solver_options = {"external_solver": solver, "threads": 1, "time_limit": kw.pop("time_limit", 60),
                      **kw.pop("solver_options", {})}
    return cls(g, "flow", kw.pop("k", 1), weight_type=kw.pop("weight_type", int),
               optimization_options=opts, solver_options=solver_options, **kw)


def status(m):
    return m.solve_statistics.get("smallk_loss_dp", {}).get("status")


# ------------------------------------------------------------------------------------------------ the algorithms
@pytest.mark.parametrize("seed", range(60))
@pytest.mark.parametrize("fractional", [False, True])
def test_integer_paths_and_weights_exhaustive(seed, fractional):
    g = graph(seed, fractional)
    ignored = [list(g.edges)[-1]] if seed % 4 == 0 else []
    scaling = {list(g.edges)[0]: .5} if seed % 3 == 0 else {}
    for k in (1, 2):
        expected = brute_force(g, k, ignored=ignored, scaling=scaling)
        actual = solve_l1(g, k, ignored=ignored, scaling=scaling, batch_size=7)
        assert actual.objective == pytest.approx(expected, abs=1e-8)
        assert replay(g, actual.paths, actual.weights, ignored=ignored, scaling=scaling) == pytest.approx(expected, abs=1e-8)
    expected = brute_force(g, 1, squared=True, ignored=ignored)
    actual = solve_one_squared(g, ignored=ignored)
    assert actual.objective == pytest.approx(expected, abs=1e-8)
    assert replay(g, actual.paths, actual.weights, squared=True, ignored=ignored) == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("seed", range(30))
def test_real_squared_path_enumeration(seed):
    g = graph(seed, True)
    expected = math.inf
    for path in all_paths(g):
        mean = sum(g.edges[e]["flow"] for e in zip(path, path[1:])) / (len(path) - 1)
        expected = min(expected, replay(g, [path], [mean], squared=True))
    actual = solve_one_squared(g, integer_weights=False)
    assert actual.objective == pytest.approx(expected, abs=1e-8)
    assert replay(g, actual.paths, actual.weights, squared=True) == pytest.approx(expected, abs=1e-8)


def test_scope_and_deadlines():
    g = graph(12)
    for solve in (solve_l1, solve_one_squared):
        with pytest.raises(TimeoutError):
            solve(g, deadline=time.perf_counter() - 1)
        cyclic = nx.DiGraph([("a", "b"), ("b", "a")])
        nx.set_edge_attributes(cyclic, 1, "flow")
        with pytest.raises(ValueError):
            solve(cyclic)
    with pytest.raises(ValueError):
        solve_one_squared(g, scaling={next(iter(g.edges)): .5})
    with pytest.raises(ValueError):
        solve_l1(g, 3)


def test_overlap_and_zero_weight_padding():
    g = nx.DiGraph()
    for u, v, f in [("s", "a", 4), ("s", "b", 7), ("a", "c", 4), ("b", "c", 7), ("c", "t", 11)]:
        g.add_edge(u, v, flow=f)
    answer = solve_l1(g, 2)
    assert answer.objective == 0 and sorted(answer.weights) == [4, 7]
    assert replay(g, answer.paths, answer.weights) == 0
    chain = nx.DiGraph()
    chain.add_edge("s", "t", flow=5)
    answer = solve_l1(chain, 2)
    assert answer.objective == 0 and sum(answer.weights) == 5


@pytest.mark.parametrize("seed", range(30))
def test_negative_residuals_and_convex_bound(seed):
    g = graph(3000 + seed)
    for _, _, data in g.edges(data=True):
        data["flow"] -= 3
    upper = max(0, math.ceil(max(d["flow"] for _, _, d in g.edges(data=True))))
    expected = min(replay(g, paths, weights)
                   for paths in itertools.combinations_with_replacement(all_paths(g), 2)
                   for weights in itertools.product(range(upper + 1), repeat=2))
    for prune in (True, False):
        answer = solve_l1(g, 2, prune_weight_pairs=prune)
        assert answer.objective == expected
        assert replay(g, answer.paths, answer.weights) == expected


def test_mandatory_overlap_bound_can_avoid_product_graph():
    g = nx.DiGraph()
    for i, f in enumerate([7, 11, 17]):
        g.add_edge(str(i), str(i + 1), flow=f)
    answer = solve_l1(g, 2)
    assert answer.objective == 10
    assert answer.statistics["mandatory_overlap_edges"] == 3
    assert answer.statistics["evaluated_candidates"] == 0
    assert replay(g, answer.paths, answer.weights) == 10


def test_ignored_iterator_survives_component_factorization():
    g = nx.DiGraph()
    for u, v, f in [("a", "b", 10), ("c", "d", 3), ("e", "f", 2)]:
        g.add_edge(u, v, flow=f)
    answer = solve_l1(g, 2, ignored=iter([("a", "b")]))
    assert answer.objective == 0
    assert replay(g, answer.paths, answer.weights, ignored=[("a", "b")]) == 0


@pytest.mark.parametrize("offset", [10**9, 10**18])
@pytest.mark.parametrize("fraction", [0, .25])
def test_squared_comparisons_do_not_cancel(offset, fraction):
    g = nx.DiGraph()
    values = [Fraction(offset) + Fraction(fraction), Fraction(offset), Fraction(offset + 2)]
    for i, value in enumerate(values):
        g.add_edge(str(i), str(i + 1), flow=value)
    for integer in (False, True):
        answer = solve_one_squared(g, integer_weights=integer)
        if integer:
            expected = min((sum((f - w) ** 2 for f in values), w) for w in range(offset - 1, offset + 4))
            assert answer.objective == expected[0] and answer.weights == [expected[1]]
        else:
            mean = sum(values) / len(values)
            assert answer.objective == sum((f - mean) ** 2 for f in values)


@pytest.mark.parametrize("seed", range(10))
def test_rational_signed_l1_grid_oracle(seed):
    rng = random.Random(seed)
    g = nx.DiGraph()
    for edge in [("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")]:
        g.add_edge(*edge, flow=Fraction(rng.randrange(-4, 9), 4))
    g.add_edge("negative", "constant", flow=-10**18)
    scaling = {edge: Fraction(rng.randrange(1, 4), 3) for edge in g.edges}
    paths = all_paths(g)
    weights = [Fraction(i, 4) for i in range(9)]
    expected = min(sum(scaling[e] * abs(g.edges[e]["flow"] - sum(w for p, w in zip(ps, ws) if e in list(zip(p, p[1:]))))
                       for e in g.edges)
                   for ps in itertools.combinations_with_replacement(paths, 2)
                   for ws in itertools.product(weights, repeat=2))
    for split in [False, True]:
        assert solve_l1(g, 2, integer_weights=False, scaling=scaling, split_components=split).objective == expected


def test_integer_weights_need_the_ceiling_of_fractional_observations():
    # best: weight 3 = ceil(2.6) on s-a-t (0.4 + 0.4 + 4); the floor 2 gives 5.2, the other path 5.2
    g = nx.DiGraph()
    for u, v, f in [("s", "a", 2.6), ("a", "t", 2.6), ("x", "y", 4)]:
        g.add_edge(u, v, flow=f)
    assert brute_force(g, 1) == pytest.approx(4.8)
    assert solve_l1(g, 1).objective == pytest.approx(4.8)
    assert solve_l1(g, 2).objective == pytest.approx(brute_force(g, 2))


def test_huge_zero_cost_coefficient_never_casts_to_int64():
    g = nx.DiGraph()
    g.add_edge("s", "t", flow=0)
    answer = solve_l1(g, 2, scaling={("s", "t"): 10**30})
    assert answer.objective == 0 and answer.weights == [0, 0]


def test_batch_memory_bound(monkeypatch):
    from flowpaths.utils import smallkloss as module
    g = graph(1, fractional=True)
    reference = module.solve_l1(g, 2)
    calls = []
    original = module._fixed_l1

    def checked(nodes, outgoing, f, c, weights, k, **kwargs):
        states = len(kwargs["product"][0]) if kwargs.get("product") else len(nodes)
        calls.append(max(states, len(f)) * len(weights))
        return original(nodes, outgoing, f, c, weights, k, **kwargs)
    monkeypatch.setattr(module, "MAX_BATCH_CELLS", 50)
    monkeypatch.setattr(module, "_fixed_l1", checked)
    actual = module.solve_l1(g, 2, batch_size=100000, prune_weight_pairs=True)
    assert calls and max(calls) <= 50
    assert actual.objective == reference.objective


# ------------------------------------------------------------------------------------------------ public API: exactness
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("k", [1, 2])
def test_klae_on_off_default_same_optimum_as_brute_force(solver, seed, k):
    g = graph(100 + seed)
    ignored = [list(g.edges)[-1]] if seed % 3 == 0 else []
    scaling = {list(g.edges)[0]: 0} if seed % 4 == 0 else {}
    expected = brute_force(g, k, ignored=ignored, scaling=scaling)
    for enabled in (False, True, None):
        m = model(g, solver, enabled=enabled, k=k, elements_to_ignore=ignored, error_scaling=scaling)
        assert m.solve() and m.is_valid_solution()
        assert m.get_objective_value() == pytest.approx(expected, abs=1e-6)
        assert m.solver.get_model_status() == "kOptimal"
        assert (status(m) == "optimal") == (enabled is not False)
        assert (KEY in m.solve_statistics["optimizations_applied"]) == (enabled is not False)
        assert m.get_solution() == m.get_solution()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("k", [1, 2])
def test_klae_fractional_and_float_weights_match_milp(solver, seed, k):
    # outside the default regime: forced on, against the (M)ILP
    g = graph(200 + seed, fractional=True)
    scaling = {list(g.edges)[0]: .5} if seed % 2 == 0 else {}
    for weight_type in (int, float):
        native = model(g, solver, enabled=False, k=k, weight_type=weight_type, error_scaling=scaling)
        dp = model(g, solver, enabled=True, k=k, weight_type=weight_type, error_scaling=scaling)
        assert status(dp) == "optimal"
        assert native.solve() and dp.solve() and native.is_valid_solution() and dp.is_valid_solution()
        assert dp.get_objective_value() == pytest.approx(native.get_objective_value(), abs=1e-5)
        if weight_type is int:
            assert dp.get_objective_value() == pytest.approx(brute_force(g, k, scaling=scaling), abs=1e-6)


@needs_gurobi
@pytest.mark.parametrize("seed", range(15))
def test_kls_exact_same_optimum_as_miqp_and_brute_force(seed):
    g = graph(300 + seed)
    ignored = [list(g.edges)[-1]] if seed % 3 == 0 else []
    expected = brute_force(g, 1, squared=True, ignored=ignored)
    for enabled in (False, True, None):
        m = model(g, "gurobi", squared=True, enabled=enabled, elements_to_ignore=ignored)
        assert m.solve() and m.is_valid_solution()
        assert m.get_objective_value() == pytest.approx(expected, abs=1e-6)
        assert (status(m) == "optimal") == (enabled is not False)
        if enabled is not False:
            assert m.solve_statistics["least_squares_method"] == "one_path_length_dp"
            assert m.solve_statistics["true_objective_value"] == pytest.approx(expected, abs=1e-6)


@needs_gurobi
@pytest.mark.parametrize("seed", range(8))
def test_kls_float_weights_forced_matches_miqp(seed):
    g = graph(400 + seed, fractional=True)
    native = model(g, "gurobi", squared=True, enabled=False, weight_type=float)
    dp = model(g, "gurobi", squared=True, enabled=True, weight_type=float)
    assert status(dp) == "optimal"
    assert native.solve() and dp.solve() and dp.is_valid_solution()
    assert dp.get_objective_value() == pytest.approx(native.get_objective_value(), abs=1e-4)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("node_origin", [False, True])
@pytest.mark.parametrize("weight_type", [int, float])
def test_node_origin_and_real_weights(solver, node_origin, weight_type):
    g = nx.DiGraph()
    if node_origin:
        g.add_edge("a", "b")
        g.add_edge("b", "c")
        nx.set_node_attributes(g, {"a": 2.25, "b": 5.5, "c": 3.25}, "flow")
    else:
        g.add_edge("a", "b", flow=2.25)
        g.add_edge("b", "c", flow=5.5)
        g.add_edge("d", "e", flow=3.25)
        g.add_node("isolated")
    for squared in (False, True):
        for k in ((1,) if squared else (1, 2)):
            opts = dict(flow_attr_origin="node" if node_origin else "edge", weight_type=weight_type, k=k)
            native = model(g, solver, squared, False, **opts)
            dp = model(g, solver, squared, True, **opts)
            assert native.solve() and dp.solve()
            assert native.is_valid_solution() and dp.is_valid_solution()
            assert dp.get_objective_value() == pytest.approx(native.get_objective_value(), abs=1e-5)
            if squared and solver == "highs":
                assert dp.solve_statistics["smallk_loss_dp"]["reason"] == "piecewise-linear objective"
            else:
                assert status(dp) == "optimal"
                assert dp.get_solution()["paths"] == [list(p) for p in dp.get_solution()["paths"]]


# ------------------------------------------------------------------------------------------------ default gate
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_default_scope(solver, squared, k):
    g = nx.DiGraph()
    g.add_edge("s", "a", flow=2)
    g.add_edge("a", "t", flow=7)
    cls = fp.kLeastSquares if squared else fp.kLeastAbsErrors
    expected = (k <= 2) if not squared else (k == 1 and solver == "gurobi")
    m = cls(g, "flow", k, weight_type=int, solver_options={"external_solver": solver, "threads": 1, "time_limit": 60})
    assert (status(m) == "optimal") == expected
    assert m.solve_statistics["smallk_loss_dp"]["decision"].startswith("default: " + ("on" if expected else "off"))
    off = model(g, solver, squared, False, k=k)
    assert KEY not in off.solve_statistics["optimizations_applied"]
    assert m.solve() and off.solve()
    assert m.get_objective_value() == pytest.approx(off.get_objective_value(), abs=1e-5)


@pytest.mark.parametrize("change", ["real_weights", "fractional_flow", "fractional_scaling", "constraints",
                                    "given_weights"])
def test_default_off_outside_the_measured_regime(change):
    g = nx.DiGraph()
    g.add_edge("s", "a", flow=2)
    g.add_edge("a", "t", flow=7)
    kw = {}
    if change == "fractional_flow":
        g.edges["s", "a"]["flow"] = 2.25
    if change == "fractional_scaling":
        kw["error_scaling"] = {("s", "a"): .5}
    if change == "constraints":
        kw["subpath_constraints"] = [[("s", "a")]]
        kw["subpath_constraints_min_weight"] = 2
    if change == "given_weights":
        kw["solution_weights_superset"] = [2, 7]
    m = fp.kLeastAbsErrors(g, "flow", 1, weight_type=float if change == "real_weights" else int,
                           solver_options={"threads": 1, "time_limit": 60}, **kw)
    assert KEY not in m.solve_statistics["optimizations_applied"]
    assert m.solve_statistics["smallk_loss_dp"]["decision"].startswith("default: off")
    assert m.solve()


# ------------------------------------------------------------------------------------------------ left to the (M)ILP
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("extra,reason", [
    ({"k": 3}, "path count"),
    ({"cover_every_edge": True}, "coverage constraints"),
    ({"solution_weights_superset": [2, 3]}, "given weights"),
    ({"additional_starts": ["b"]}, "additional edges or boundaries"),
    ({"additional_ends": ["b"]}, "additional edges or boundaries"),
    ({"additional_edges": [("a", "c")]}, "additional edges or boundaries"),
    ({"objective_upper_bound": 10}, "objective upper bound"),
    ({"trusted_edges_for_safety": [("a", "b")]}, "trusted edges"),
    ({"optimization_options": {"objective_cutoff": 10}}, "objective cutoff"),
    ({"solver_options": {"objective_cutoff": 10}}, "objective cutoff"),
    ({"optimization_options": {"optimize_with_heuristic_mip_start": True}}, "heuristic MIP start requested"),
    ({"subpath_constraints": [[("a", "b")]], "k": 2, "weight_type": float}, "two constrained paths need integer weights"),
])
def test_ineligible_is_native(solver, extra, reason):
    g = nx.DiGraph()
    g.add_edge("a", "b", flow=2)
    g.add_edge("b", "c", flow=5)
    dp = model(g, solver, **dict(extra))
    native = model(g, solver, enabled=False, **dict(extra))
    assert dp.solve_statistics["smallk_loss_dp"]["status"] == "ineligible"
    assert dp.solve_statistics["smallk_loss_dp"]["reason"] == reason
    assert KEY not in dp.solve_statistics["optimizations_applied"]
    assert dp.solve() == native.solve()
    if dp.solver.get_model_status() == "kOptimal":
        assert dp.get_objective_value() == pytest.approx(native.get_objective_value(), abs=1e-6)


def test_subclass_is_not_the_original_model():
    custom = type("kLeastAbsErrors", (fp.kLeastAbsErrors,), {})
    g = nx.DiGraph()
    g.add_edge("s", "a", flow=2)
    g.add_edge("a", "t", flow=7)
    m = custom(g, "flow", 1, weight_type=int, optimization_options={KEY: True}, solver_options={"threads": 1})
    assert m.solve_statistics["smallk_loss_dp"]["reason"] == "subclass"
    assert m.solve() and m.get_objective_value() == 5


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("squared", [False, True])
def test_objective_cutoff_preserved(solver, squared):
    g = nx.DiGraph()
    g.add_edge("s", "a", flow=2)
    g.add_edge("a", "t", flow=7)
    answers = []
    for enabled in (False, True):
        m = model(g, solver, squared, enabled, solver_options={"objective_cutoff": 1})
        success = m.solve()
        assert KEY not in m.solve_statistics["optimizations_applied"]
        answers.append((success, m.solver.get_model_status()))
    assert answers[0] == answers[1] and not answers[0][0]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("invalid", [{"tolerance": 0}, {"external_solver": "invalid"}, {"threads": 0}])
def test_native_solver_validation_preserved(solver, invalid):
    g = nx.DiGraph()
    g.add_edge("s", "a", flow=2)
    g.add_edge("a", "t", flow=7)
    errors = []
    for enabled in (False, True):
        try:
            model(g, solver, False, enabled, solver_options=invalid).solve()
        except Exception as error:
            errors.append(type(error))
        else:
            errors.append(None)
    assert errors[0] is errors[1]


# ------------------------------------------------------------------------------------------------ fallbacks, options
def test_explicit_optout_and_preprocessing_failures(monkeypatch):
    g = graph(8)

    def fail(*args, **kw):
        raise AssertionError("must not enter the DP")
    with monkeypatch.context() as patch:
        patch.setattr(smallklossdispatch.smallkloss, "solve_l1", fail)
        assert model(g, enabled=False).solve()
        zero = model(g, optimization_options={"smallk_loss_dp_time_limit": 0})
        assert zero.solve_statistics["smallk_loss_dp"]["status"] == "skipped"
        assert zero.solve()
    expected = model(g, enabled=False)
    assert expected.solve()
    for error in (TimeoutError("expired"), ValueError("resource limit")):
        def abort(*args, **kwargs):
            raise error
        with monkeypatch.context() as patch:
            patch.setattr(smallklossdispatch.smallkloss, "solve_l1", abort)
            fallback = model(g)
            assert fallback.solve_statistics["smallk_loss_dp"]["status"] == "fallback"
            assert KEY not in fallback.solve_statistics["optimizations_applied"]
            assert fallback.solve()
            assert fallback.get_objective_value() == expected.get_objective_value()


def test_late_result_falls_back(monkeypatch):
    g = graph(8)
    solve = smallklossdispatch.smallkloss.solve_l1
    clock = smallklossdispatch.time.perf_counter

    def late(*args, **kw):
        answer = solve(*args, **kw)
        monkeypatch.setattr(smallklossdispatch.time, "perf_counter", lambda: clock() + 1e6)
        return answer
    monkeypatch.setattr(smallklossdispatch.smallkloss, "solve_l1", late)
    m = model(g)
    assert m.solve_statistics["smallk_loss_dp"]["status"] == "fallback"
    assert m.solve_statistics["smallk_loss_dp"]["reason"] == "late result"


def test_budget_is_a_share_of_the_time_limit():
    g = graph(8)
    m = model(g, time_limit=20)
    assert m.solve_statistics["smallk_loss_dp"]["budget"] == pytest.approx(2.0)
    m = model(g, optimization_options={"smallk_loss_dp_time_limit": 0.5})
    assert m.solve_statistics["smallk_loss_dp"]["budget"] == pytest.approx(0.5)


@pytest.mark.parametrize("cap", [-1, float("inf"), float("nan"), True, "5"])
def test_bad_time_limit(cap):
    with pytest.raises(ValueError, match="smallk_loss_dp_time_limit"):
        model(graph(1), optimization_options={"smallk_loss_dp_time_limit": cap})


@pytest.mark.parametrize("value", [1, "yes"])
def test_bad_option(value):
    with pytest.raises(ValueError, match=KEY):
        model(graph(1), enabled=value)


@needs_gurobi
def test_unrepresentable_real_weight_uses_native_fallback(monkeypatch):
    # the exact optimum has weight 2^49 + 1/3: its float loses more than 1e-6 of loss
    g = nx.DiGraph()
    for i, value in enumerate([2**49, 2**49, 2**49 + 1]):
        g.add_edge(str(i), str(i + 1), flow=value)

    def assert_fallback(self):
        assert self.solve_statistics["smallk_loss_dp"]["status"] == "fallback"
        assert self.solve_statistics["smallk_loss_dp"]["reason"] == "real weight not representable within tolerance"
        raise RuntimeError("native fallback reached")
    monkeypatch.setattr(fp.kLeastSquares, "create_solver_and_paths", assert_fallback)
    with pytest.raises(RuntimeError, match="native fallback reached"):
        model(g, "gurobi", squared=True, weight_type=float,
              optimization_options={"optimize_with_exact_flow_certificate": False})


@needs_gurobi
def test_squared_large_offset():
    g = nx.DiGraph()
    for i, value in enumerate([10**9, 10**9, 10**9 + 2]):
        g.add_edge(str(i), str(i + 1), flow=value)
    m = model(g, "gurobi", squared=True)
    assert m.solve() and m.is_valid_solution()
    assert m.get_solution()["weights"] == [10**9 + 1]
    assert m.get_objective_value() == 3
    assert status(m) == "optimal"


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
@pytest.mark.parametrize("weight_type", [int, float])
def test_numpy_scalar_observations(solver, dtype, weight_type):
    # (the reference is the model on Python numbers: on main the (M)ILP with NumPy scalar flow values and float weights
    # can return a wrong optimum, 7 instead of 5 here; pre-existing, not of the DP)
    reference = nx.DiGraph()
    reference.add_edge("s", "a", flow=2)
    reference.add_edge("a", "t", flow=7)
    native = model(reference, solver, False, False, weight_type=weight_type)
    assert native.solve()
    g = nx.DiGraph()
    g.add_edge("s", "a", flow=dtype(2))
    g.add_edge("a", "t", flow=dtype(7))
    m = model(g, solver, False, True, weight_type=weight_type)
    assert status(m) == "optimal"
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(native.get_objective_value(), abs=1e-6) == 5


# ------------------------------------------------------------------------------------------------ interface
@pytest.mark.parametrize("solver", SOLVERS)
def test_interface_without_milp(solver):
    g = graph(5)
    m = model(g, solver, k=2)
    assert status(m) == "optimal"
    stats = m.solve_statistics["smallk_loss_dp"]
    assert stats["algorithm"] in ("2_path_l1_arrangement_dp", "component_two_path_l1_dp")
    assert m.solve() and m.is_solved() and m.is_valid_solution()
    assert m.solve_statistics["milp_solver_status_for_num_paths_2"] == "kOptimal"
    # no (M)ILP: the dictionaries of variables keyed by edges are empty, not missing
    for name in ("edge_vars", "edge_vars_sol", "edge_position_vars", "pi_vars", "gamma_vars", "edge_selected_vars",
                 "edge_used_vars", "additional_edges_used_vars"):
        assert getattr(m, name) == {}
    assert len(m.edge_errors_vars) > 0
    sol = m.get_solution()
    assert len(sol["paths"]) == len(sol["weights"]) <= 2
    assert set(sol["edge_errors"]) == {e for e in g.edges}


@pytest.mark.parametrize("solver", SOLVERS)
def test_numpathsoptimization_same_answer(solver):
    for seed in range(4):
        g = graph(500 + seed)
        answers = []
        for enabled in (False, None):
            npo = fp.NumPathsOptimization(
                model_type=fp.kLeastAbsErrors, stop_on_delta_abs=1, max_num_paths=8,
                G=g, flow_attr="flow", weight_type=int,
                optimization_options={KEY: enabled}, solver_options={"external_solver": solver, "threads": 1})
            solved = npo.solve()
            answers.append(npo.model.get_objective_value() if solved else None)
        assert (answers[0] is None) == (answers[1] is None)
        if answers[0] is not None:
            assert answers[0] == pytest.approx(answers[1], abs=1e-6)

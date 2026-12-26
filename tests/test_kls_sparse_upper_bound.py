"""
The sparse upper bound of kLeastSquares (optimization option `optimize_with_sparse_upper_bound`, see
flowpaths/utils/sparseupperbound.py): a feasible solution built from the output of SparseFlowDecomp, whose objective
value U is used as an upper bound (objective-bound trusted edges, given-weights safety, MIP start, objective cutoff,
final solution of the piecewise-linear approximation).

- U is the objective of a valid solution of the instance, recomputed here from its paths and weights only;
- the optimum is unchanged with the option on (exact model with Gurobi: the least-squares optimum; piecewise-linear
  model with HiGHS: the optimum of the approximation, and its breakpoints);
- instances with constraints, ignored edges, error scaling, additional starts / ends / edges get a valid bound or none.
"""
import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import sparseupperbound as sub

OPTION = "optimize_with_sparse_upper_bound"


def random_dag(rng, n=8, p=0.4, max_flow=12):
    while True:
        G = nx.DiGraph()
        for i, j in itertools.combinations(range(n), 2):
            if rng.random() < p:
                G.add_edge(str(i), str(j), flow=rng.randint(0, max_flow))
        if G.number_of_edges() >= 5 and sum(d["flow"] for _, _, d in G.edges(data=True)) > 0:
            return G


def build(G, k, option, solver="gurobi", weight_type=int, **kwargs):
    options = dict(kwargs.pop("optimization_options", {}))
    if option is not None:
        options[OPTION] = option
    return fp.kLeastSquares(
        G, flow_attr="flow", k=k, weight_type=weight_type, optimization_options=options,
        solver_options={"external_solver": solver, "threads": 1, "time_limit": 60, "tolerance": 1e-6}, **kwargs)


def independent_objective(G, paths, weights, ignored=(), scaling=None, additional_edges=()):
    """The least-squares objective of the paths and weights, from the input graph only."""
    load = {e: 0 for e in G.edges()}
    for path, weight in zip(paths, weights):
        for e in zip(path[:-1], path[1:]):
            assert e in load, f"{e} is not an edge of the graph"
            load[e] += weight
    return sum((scaling or {}).get(e, 1) * (G.edges[e]["flow"] - load[e]) ** 2
               for e in G.edges() if e not in set(ignored) and e not in set(additional_edges))


def check_bound_solution(G, model, result, k, weight_type=int, ignored=(), scaling=None, constraints=(), coverage=1.0,
                         min_weight=None, starts=(), ends=()):
    """`result` (the sparse upper bound of `model`) is a feasible solution of the instance of objective result["value"]."""
    paths, weights = result["walks"], result["weights"]
    assert len(paths) == k and len(weights) == k
    for path, weight in zip(paths, weights):
        assert len(path) >= 2
        assert all(G.has_edge(u, v) for u, v in zip(path[:-1], path[1:]))
        assert G.in_degree(path[0]) == 0 or path[0] in starts
        assert G.out_degree(path[-1]) == 0 or path[-1] in ends
        assert isinstance(weight, weight_type) and 0 <= weight <= model.w_max + 1e-9
    if min_weight is None:
        min_weight = 1 if weight_type is int else 1e-4
    for constraint in constraints:
        needed = coverage * len(constraint)
        assert any(
            weight >= min_weight - 1e-9
            and sum(1 for e in constraint if e in set(zip(path[:-1], path[1:]))) >= needed - 1e-9
            for path, weight in zip(paths, weights)), f"constraint {constraint} is not covered"
    assert result["value"] == pytest.approx(independent_objective(G, paths, weights, ignored, scaling), rel=1e-9, abs=1e-9)


def solved_objective(model):
    assert model.solve()
    assert model.is_valid_solution()
    return model.get_objective_value()


# ---------------------------------------------------------------------------------------------- the function
def random_constraints(rng, G, number=2):
    """Subpaths (2 or 3 edges) of random source-to-sink paths, also through edges of flow 0."""
    stG = fp.stDAG(G)
    constraints = []
    for _ in range(50):
        path = [stG.source]
        while path[-1] != stG.sink:
            path.append(rng.choice(list(stG.successors(path[-1]))))
        inner = list(zip(path[1:-2], path[2:-1]))
        if len(inner) >= 2:
            start = rng.randrange(len(inner) - 1)
            constraints.append(inner[start:start + rng.randint(2, 3)])
        if len(constraints) == number:
            break
    assert len(constraints) == number
    return constraints


def bound_of(model):
    return sub.sparse_least_squares_upper_bound(model, other_solutions=model._objective_bound_heuristic_walk_sets)


def test_scaled_sparse_flow_decomp_matches_the_plain_one():
    # With unit scales, the scaled SparseFlowDecomp is the plain one
    G = random_dag(random.Random(3))
    plain = fp.SparseFlowDecomp(G, flow_attr="flow", weight_type=float)
    scaled = sub._scaled_sparse_flow_decomp_class()(G, "flow", {e: 1.0 for e in G.edges()}, solver_options={})
    plain.solve()
    scaled.solve()
    assert plain.get_solution()["paths"] == scaled.get_solution()["paths"]
    assert plain.get_solution()["weights"] == pytest.approx(scaled.get_solution()["weights"])


@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("seed", range(10))
def test_function_gives_a_feasible_solution(seed, weight_type):
    rng = random.Random(900 + seed)
    G = random_dag(rng)
    k = rng.randint(2, 4)
    model = build(G, k, None, weight_type=weight_type)
    result = bound_of(model)
    assert result is not None
    check_bound_solution(G, model, result, k, weight_type=weight_type)
    optimum = solved_objective(model)
    assert result["value"] >= optimum - 1e-6 * max(1.0, optimum)
    # the pool of SparseFlowDecomp alone (at least two selection variants), and with the paths of the greedy heuristics
    alone = sub.sparse_least_squares_upper_bound(model)
    assert alone is not None and sum(1 for name in alone["candidates"] if name.startswith("sparse:")) >= 2
    assert all(name.startswith("sparse:") for name in alone["candidates"])
    check_bound_solution(G, model, alone, k, weight_type=weight_type)
    assert result["value"] <= alone["value"] + 1e-9
    assert result["value"] == min(value for value in result["candidates"].values() if value is not None)
    for variant in sub.VARIANTS:
        single = sub.sparse_least_squares_upper_bound(model, variants=(variant,), other_solutions=model._objective_bound_heuristic_walk_sets)
        if single is not None:
            check_bound_solution(G, model, single, k, weight_type=weight_type)
            assert single["value"] >= optimum - 1e-6 * max(1.0, optimum)


@pytest.mark.parametrize("seed", range(10))
def test_function_with_ignored_edges_scaling_and_constraints(seed):
    rng = random.Random(950 + seed)
    G = random_dag(rng)
    k = rng.randint(2, 4)
    edges = list(G.edges())
    ignored = rng.sample(edges, 2)
    scaling = {e: rng.choice([0, 0.25, 0.5]) for e in rng.sample(edges, 3)}
    constraints = random_constraints(rng, G)
    for coverage in (1.0, 0.5):
        model = build(G, k, None, elements_to_ignore=ignored, error_scaling=scaling, subpath_constraints=constraints,
                      subpath_constraints_coverage=coverage)
        result = bound_of(model)
        feasible = model.solve()
        if not feasible:
            assert result is None
            continue
        if result is not None:
            check_bound_solution(G, model, result, k, ignored=ignored, scaling=scaling, constraints=constraints, coverage=coverage)
            optimum = model.get_objective_value()
            assert result["value"] >= optimum - 1e-6 * max(1.0, optimum)


def test_function_a_path_of_ignored_edges_only():
    # A source-to-sink path without any edge with an error term has the incidence vector 0 in SparseFlowDecomp with
    # scaled errors: it is not a vertex of the method, and the instance still gets a valid bound
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 9), ("a", "t", 9), ("s", "b", 7), ("b", "t", 6), ("s", "c", 4), ("c", "t", 5), ("a", "b", 2)]:
        G.add_edge(u, v, flow=f)
    ignored = [("s", "a"), ("a", "t")]
    model = build(G, 2, None, elements_to_ignore=ignored)
    result = bound_of(model)
    assert result is not None
    check_bound_solution(G, model, result, 2, ignored=ignored)
    assert result["value"] >= solved_objective(model) - 1e-9
    # no edge with an error term, given weights: no bound
    assert bound_of(build(G, 2, None, elements_to_ignore=list(G.edges()))) is None
    assert bound_of(build(G, None, None, solution_weights_superset=[1, 2, 4])) is None


def test_integer_refit():
    # One path: the best integer weight. More paths: within the bounds, and not worse than rounding the continuous fit
    rng = random.Random(5)
    import numpy as np
    for _ in range(30):
        m, n = rng.randint(1, 4), 6
        incidence = np.array([[float(rng.random() < 0.6) for _ in range(n)] for _ in range(m)])
        flow = np.array([float(rng.randint(0, 20)) for _ in range(n)])
        fit = sub._Fit(incidence, flow)
        lb, ub = np.array([float(rng.randint(0, 2)) for _ in range(m)]), np.full(m, 15.0)
        support = list(range(m))
        continuous = fit.continuous(support, np.zeros(m), lb, ub)
        assert np.all(continuous >= lb - 1e-9) and np.all(continuous <= ub + 1e-9)
        integer = fit.integer(support, continuous, lb, ub)
        assert np.all(integer >= lb) and np.all(integer <= ub) and np.all(integer == np.round(integer))
        assert fit.value(integer) <= fit.value(np.minimum(ub, np.maximum(lb, np.round(continuous)))) + 1e-9
        assert fit.value(continuous) <= fit.value(integer) + 1e-6
        if m <= 2:
            best = min(fit.value(np.array(w, dtype=float)) for w in itertools.product(range(16), repeat=m)
                       if all(w[i] >= lb[i] for i in range(m)))
            if m == 1:
                assert fit.value(integer) == pytest.approx(best)
            assert fit.value(integer) >= best - 1e-9


# ---------------------------------------------------------------------------------------------- the option
ALL_USES = list(getattr(fp.kLeastSquares, "sparse_upper_bound_uses", ()))


def test_option_values():
    G = random_dag(random.Random(0))
    # the default: all the uses with HiGHS, none with Gurobi
    assert fp.kLeastSquares.optimize_with_sparse_upper_bound is None
    assert build(G, 3, None, solver="highs")._sparse_upper_bound_uses == fp.kLeastSquares.sparse_upper_bound_uses
    # with Gurobi only for the trusted edges, and only with the flow trust (see flowpaths/utils/flowtrust.py)
    assert build(G, 3, None, solver="gurobi")._sparse_upper_bound_uses == ("objective_bound",)
    assert build(G, 3, None, solver="gurobi", optimization_options={"optimize_with_flow_trusted_edges": False})._sparse_upper_bound_uses == ()
    assert build(G, 3, True, solver="gurobi")._sparse_upper_bound_uses == fp.kLeastSquares.sparse_upper_bound_default_uses
    assert build(G, 3, False, solver="highs")._sparse_upper_bound_uses == ()
    assert build(G, 3, True, solver="highs")._sparse_upper_bound_uses == fp.kLeastSquares.sparse_upper_bound_default_uses
    assert build(G, 3, ["cutoff", "mip_start"], solver="highs")._sparse_upper_bound_uses == ("mip_start", "cutoff")
    for value in ["yes", 1, ["cutoff", "other"], {"mip_start": True, "x": 1}]:
        with pytest.raises(ValueError):
            build(G, 3, value, solver="highs")
    # off: nothing is computed
    assert "sparse_upper_bound" not in build(G, 3, False, solver="highs").solve_statistics


# ---------------------------------------------------------------------------------------------- U is valid
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("seed", range(12))
def test_bound_is_the_objective_of_a_valid_solution(seed, weight_type):
    rng = random.Random(seed)
    G = random_dag(rng)
    k = rng.randint(2, 4)
    off = build(G, k, False, weight_type=weight_type)
    optimum = solved_objective(off)
    on = build(G, k, True, weight_type=weight_type)
    result = on._sparse_upper_bound_result
    assert result, "a plain instance gets a bound"
    check_bound_solution(G, on, result, k, weight_type=weight_type)
    assert on.solve_statistics["sparse_upper_bound"] == result["value"]
    assert result["value"] >= optimum - 1e-6 * max(1.0, optimum)
    # every variant is the value of a feasible solution too
    assert all(value is None or value >= optimum - 1e-6 * max(1.0, optimum) for value in result["candidates"].values())
    assert result["value"] == min(value for value in result["candidates"].values() if value is not None)
    assert sum(1 for name in result["candidates"] if name.startswith("sparse:")) >= 2


# ---------------------------------------------------------------------------------------------- optimum unchanged
@pytest.mark.parametrize("seed", range(10))
def test_exact_optimum_unchanged(seed):
    rng = random.Random(100 + seed)
    G = random_dag(rng)
    k = rng.randint(2, 4)
    optimum = solved_objective(build(G, k, False))
    for option in [True, ALL_USES] + [[use] for use in ALL_USES]:
        model = build(G, k, option)
        assert solved_objective(model) == pytest.approx(optimum, rel=1e-6, abs=1e-6), option
        assert model.solve_statistics.get("sparse_upper_bound_cutoff_fallback") is None


@pytest.mark.parametrize("seed", range(10))
def test_piecewise_linear_optimum_and_breakpoints_unchanged(seed):
    rng = random.Random(200 + seed)
    G = random_dag(rng)
    k = rng.randint(2, 4)
    exact_optimum = solved_objective(build(G, k, False))
    off = build(G, k, False, solver="highs")
    true_off = solved_objective(off)
    for option in [True, ALL_USES] + [[use] for use in ALL_USES]:
        on = build(G, k, option, solver="highs")
        # the tangent grid is the one of the model without the option
        assert on.solve_statistics["pwl_tangents"] == off.solve_statistics["pwl_tangents"]
        assert on.objective_upper_bound is None
        for e in off.edge_indexes_basic:
            assert on._get_residual_range(*e) == off._get_residual_range(*e)
            assert on._get_residual_breakpoints(*e, on._get_residual_range(*e)) == off._get_residual_breakpoints(*e, off._get_residual_range(*e))
        true_on = solved_objective(on)
        # the optimum of the approximation (a lower bound of the least-squares optimum) is unchanged
        assert on.solve_statistics["pwl_objective_value"] == pytest.approx(
            off.solve_statistics["pwl_objective_value"], rel=1e-5, abs=1e-5), option
        assert on.solve_statistics["pwl_objective_value"] <= exact_optimum + 1e-5 * max(1.0, exact_optimum)
        # the returned solutions are compared by their true objective, recomputed from the paths
        solution = on.get_solution(remove_empty_paths=False)
        assert true_on == pytest.approx(independent_objective(G, solution["paths"], solution["weights"]))
        assert true_on >= exact_optimum - 1e-6 * max(1.0, exact_optimum)
        if "final_solution" in on._sparse_upper_bound_uses and on._sparse_upper_bound_result:
            assert true_on <= on._sparse_upper_bound_result["value"] + 1e-9
    assert true_off >= exact_optimum - 1e-6 * max(1.0, exact_optimum)


def test_final_solution_replaces_a_worse_solution_of_the_approximation():
    # The solver minimizes the approximation: its solution can have a larger least-squares objective than a heuristic
    # solution. Coarse breakpoints make this happen on a small graph.
    found = set()
    for seed in range(40):
        rng = random.Random(300 + seed)
        G = random_dag(rng, max_flow=40)
        k = rng.randint(2, 3)
        kwargs = dict(solver="highs", least_squares_breakpoints=[])
        plain = build(G, k, ["mip_start"], **kwargs)
        true_plain = solved_objective(plain)
        model = build(G, k, ["mip_start", "final_solution"], **kwargs)
        value = solved_objective(model)
        bound = model._sparse_upper_bound_result["value"]
        assert value <= min(true_plain, bound) + 1e-9
        solution = model.get_solution(remove_empty_paths=False)
        assert value == pytest.approx(independent_objective(G, solution["paths"], solution["weights"]))
        assert model.solve_statistics["pwl_objective_value"] <= value + 1e-6
        source = model.solve_statistics.get("sparse_upper_bound_final_solution")
        if source:
            found.add(source)
            assert source in ("heuristic", "solver_refit")
            if source == "heuristic":
                assert value == pytest.approx(bound)
            else:
                # the paths of the solver, with other weights
                assert value < bound
                solver_paths = model.get_solution_paths() if hasattr(model, "get_solution_paths") else None
                if solver_paths is not None:
                    assert sorted(map(tuple, solution["paths"])) == sorted(map(tuple, solver_paths))
            assert model.solve_statistics["solver_solution_true_objective_value"] > value
            assert model.solve_statistics["true_objective_value"] == pytest.approx(value)
            edge_errors = solution["edge_errors"]
            assert sum(error ** 2 for error in edge_errors.values()) == pytest.approx(value)
    assert found == {"heuristic", "solver_refit"}, f"sources seen: {found}"


# ---------------------------------------------------------------------------------------------- other features
@pytest.mark.parametrize("seed", range(10))
def test_ignored_edges_and_error_scaling(seed):
    rng = random.Random(400 + seed)
    G = random_dag(rng)
    k = rng.randint(2, 3)
    edges = list(G.edges())
    ignored = rng.sample(edges, 2)
    scaling = {e: rng.choice([0, 0.25, 0.5]) for e in rng.sample(edges, 3)}
    kwargs = dict(elements_to_ignore=ignored, error_scaling=scaling)
    optimum = solved_objective(build(G, k, False, **kwargs))
    on = build(G, k, ALL_USES, **kwargs)
    result = on._sparse_upper_bound_result
    if result:
        check_bound_solution(G, on, result, k, ignored=ignored, scaling=scaling)
        assert result["value"] >= optimum - 1e-6 * max(1.0, optimum)
    assert solved_objective(on) == pytest.approx(optimum, rel=1e-6, abs=1e-6)
    solution = on.get_solution(remove_empty_paths=False)
    assert independent_objective(G, solution["paths"], solution["weights"], ignored, scaling) == pytest.approx(optimum, rel=1e-6, abs=1e-6)


def test_a_path_of_ignored_edges_only():
    # A source-to-sink path without any edge with an error term has the incidence vector 0 in SparseFlowDecomp with
    # scaled errors: it is not a vertex of the method, and the instance still gets a valid bound
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 9), ("a", "t", 9), ("s", "b", 7), ("b", "t", 6), ("s", "c", 4), ("c", "t", 5), ("a", "b", 2)]:
        G.add_edge(u, v, flow=f)
    ignored = [("s", "a"), ("a", "t")]
    optimum = solved_objective(build(G, 2, False, elements_to_ignore=ignored))
    on = build(G, 2, ALL_USES, elements_to_ignore=ignored)
    result = on._sparse_upper_bound_result
    assert result
    check_bound_solution(G, on, result, 2, ignored=ignored)
    assert result["value"] >= optimum - 1e-9
    assert solved_objective(on) == pytest.approx(optimum)
    # all edges ignored: no bound, same optimum (0)
    everything = list(G.edges())
    on = build(G, 2, ALL_USES, elements_to_ignore=everything)
    assert not on._sparse_upper_bound_result
    assert solved_objective(on) == 0


@pytest.mark.parametrize("coverage", [1.0, 0.5])
@pytest.mark.parametrize("seed", range(10))
def test_subpath_constraints(seed, coverage):
    rng = random.Random(500 + seed)
    G = random_dag(rng)
    k = rng.randint(2, 4)
    constraints = random_constraints(rng, G)
    kwargs = dict(subpath_constraints=constraints, subpath_constraints_coverage=coverage)
    off = build(G, k, False, **kwargs)
    feasible = off.solve()
    on = build(G, k, ALL_USES, **kwargs)
    result = on._sparse_upper_bound_result
    if not feasible:
        assert not result, "an infeasible instance gets no bound"
        assert not on.solve()
        return
    optimum = off.get_objective_value()
    if result:
        check_bound_solution(G, on, result, k, constraints=constraints, coverage=coverage)
        assert result["value"] >= optimum - 1e-6 * max(1.0, optimum)
    assert solved_objective(on) == pytest.approx(optimum, rel=1e-6, abs=1e-6)
    # also with the approximation: the same optimum of the approximation, and valid solutions
    off_pwl, on_pwl = build(G, k, False, solver="highs", **kwargs), build(G, k, ALL_USES, solver="highs", **kwargs)
    solved_objective(off_pwl), solved_objective(on_pwl)
    assert on_pwl.solve_statistics["pwl_objective_value"] == pytest.approx(off_pwl.solve_statistics["pwl_objective_value"], rel=1e-5, abs=1e-5)
    assert on_pwl.solve_statistics["pwl_tangents"] == off_pwl.solve_statistics["pwl_tangents"]


@pytest.mark.parametrize("seed", range(8))
def test_additional_starts_ends_and_edges(seed):
    rng = random.Random(600 + seed)
    G = random_dag(rng)
    k = rng.randint(2, 3)
    nodes = sorted(G.nodes(), key=int)
    starts, ends = rng.sample(nodes, 2), rng.sample(nodes, 2)
    non_edges = [(u, v) for u, v in itertools.combinations(nodes, 2) if not G.has_edge(u, v)]
    additional_edges = rng.sample(non_edges, min(2, len(non_edges)))
    for kwargs in (dict(additional_starts=starts, additional_ends=ends),
                   dict(additional_edges=additional_edges, additional_edges_lambda=3.0),
                   dict(additional_starts=starts, additional_ends=ends, additional_edges=additional_edges)):
        optimum = solved_objective(build(G, k, False, **kwargs))
        on = build(G, k, ALL_USES, **kwargs)
        result = on._sparse_upper_bound_result
        if result:
            # (the paths of the bound use no additional edge: they are paths of G)
            check_bound_solution(G, on, result, k, starts=kwargs.get("additional_starts", ()), ends=kwargs.get("additional_ends", ()))
            assert result["value"] >= optimum - 1e-6 * max(1.0, optimum)
        assert solved_objective(on) == pytest.approx(optimum, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("seed", range(6))
def test_node_flows_cover_every_edge_and_given_weights(seed):
    rng = random.Random(700 + seed)
    G = random_dag(rng)
    k = rng.randint(2, 3)
    # flows on the nodes
    H = nx.DiGraph()
    H.add_edges_from(G.edges())
    for node in H.nodes():
        H.nodes[node]["flow"] = rng.randint(0, 12)
    optimum = solved_objective(build(H, k, False, flow_attr_origin="node"))
    on = build(H, k, ALL_USES, flow_attr_origin="node")
    if on._sparse_upper_bound_result:
        assert on._sparse_upper_bound_result["value"] >= optimum - 1e-6 * max(1.0, optimum)
    assert solved_objective(on) == pytest.approx(optimum, rel=1e-6, abs=1e-6)
    # every edge must be covered: a bound only if its paths cover every edge
    width = fp.stDAG(G).get_width()
    off = build(G, width + 1, False, cover_every_edge=True)
    optimum = solved_objective(off)
    on = build(G, width + 1, ALL_USES, cover_every_edge=True)
    result = on._sparse_upper_bound_result
    if result:
        used = {e for path in result["walks"] for e in zip(path[:-1], path[1:])}
        assert used == set(G.edges())
        assert result["value"] >= optimum - 1e-6 * max(1.0, optimum)
    assert solved_objective(on) == pytest.approx(optimum, rel=1e-6, abs=1e-6)
    # given weights: no bound
    weights = [1, 2, 4, 8]
    optimum = solved_objective(build(G, None, False, solution_weights_superset=weights))
    on = build(G, None, ALL_USES, solution_weights_superset=weights)
    assert not on._sparse_upper_bound_result and on.solve_statistics.get("sparse_upper_bound") is None
    assert solved_objective(on) == pytest.approx(optimum, rel=1e-6, abs=1e-6)


def test_all_zero_flow_and_single_path_get_no_invalid_bound():
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=0)
    G.add_edge("b", "c", flow=0)
    for solver in ("highs", "gurobi"):
        model = build(G, 2, ALL_USES, solver=solver)
        assert solved_objective(model) == 0
    G["a"]["b"]["flow"], G["b"]["c"]["flow"] = 5, 3
    for solver in ("highs", "gurobi"):
        model = build(G, 2, ALL_USES, solver=solver)
        assert solved_objective(model) == pytest.approx(2)


def test_final_solution_does_no_work_on_a_zero_error_solution(monkeypatch):
    # A solution of the solver with zero error cannot be improved: with the use "final_solution" alone, no bound is computed
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=4)
    G.add_edge("b", "c", flow=4)
    G.add_edge("a", "c", flow=3)
    calls = []
    real = sub.sparse_least_squares_upper_bound
    monkeypatch.setattr(sub, "sparse_least_squares_upper_bound", lambda *args, **kwargs: calls.append(1) or real(*args, **kwargs))
    model = build(G, 2, ["final_solution"], solver="highs")
    assert solved_objective(model) == 0
    assert calls == [] and not model.solve_statistics.get("sparse_upper_bound_final_solution")
    G["a"]["c"]["flow"] = 3
    G.add_edge("c", "d", flow=5)
    model = build(G, 2, ["final_solution"], solver="highs")
    assert solved_objective(model) > 0
    assert calls == [1]


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_an_objective_cutoff_of_the_solver_is_kept(solver):
    # A cutoff given to the solver (solver option "objective_cutoff") below the optimum leaves the model without
    # solution, with or without the sparse upper bound (which must not replace it by its own cutoff)
    G = random_dag(random.Random(11))
    optimum = solved_objective(build(G, 2, False, solver=solver))
    assert optimum > 1
    for cutoff, expected in ((optimum / 2, False), (2 * optimum + 1, True)):
        answers = []
        for option in (False, True, ["cutoff"]):
            model = fp.kLeastSquares(
                G, flow_attr="flow", k=2, weight_type=int, optimization_options={OPTION: option},
                solver_options={"external_solver": solver, "threads": 1, "time_limit": 60, "tolerance": 1e-6, "objective_cutoff": cutoff})
            answers.append(model.solve())
            assert model.solver.objective_cutoff == cutoff
            assert not model.solve_statistics.get("sparse_upper_bound_cutoff_fallback")
            if option is not False:
                assert model.solve_statistics["sparse_upper_bound_cutoff"] == "not set (the solver has an objective cutoff)"
            if answers[-1]:
                if solver == "gurobi":
                    assert model.get_objective_value() == pytest.approx(optimum)
                else:
                    assert model.get_objective_value() >= optimum - 1e-6
        assert answers == [expected] * 3, (cutoff, answers)


def test_a_start_given_to_the_solver_is_not_replaced():
    # With no branching, no heuristics and no presolve, the incumbent of HiGHS is the completed start: it must be the
    # start given by the caller, not the one of the sparse upper bound
    from flowpaths.utils import warmstart
    G = random_dag(random.Random(12))
    off = build(G, 2, False, solver="highs")
    assert off.solve()
    # a feasible solution that is not optimal: one path with weight 1
    path = off.get_solution_paths()[0]
    values = {}
    for given in (True, False):
        model = build(G, 2, ["mip_start"], solver="highs")
        if given:
            assert warmstart.set_mip_start_from_smaller_solution(model, [list(path)], [1])
        for option, value in (("mip_max_nodes", 0), ("presolve", "off"), ("mip_heuristic_effort", 0.0)):
            model.solver.solver.setOptionValue(option, value)
        model.solve()
        values[given] = model.solver.solver.getInfo().objective_function_value
        expected = "not set (the solver already has a start)" if given else "set"
        assert model.solve_statistics["sparse_upper_bound_mip_start"] == expected
    # (the start of the bound is better than the given one: the two incumbents differ)
    assert values[False] < values[True] < 1e30


# ---------------------------------------------------------------------------------------------- fallback, deferral, NPO
@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_cutoff_fallback_on_an_invalid_bound(solver, monkeypatch):
    # A bound below the optimum (never produced: forced here) makes the model infeasible with the cutoff; the model is
    # then solved again without the sparse upper bound
    G = random_dag(random.Random(11))
    optimum = solved_objective(build(G, 2, False, solver=solver))
    assert optimum > 1
    real = sub.sparse_least_squares_upper_bound

    def too_small(model, **kwargs):
        result = real(model, **kwargs)
        return dict(result, value=0.25 * optimum)

    monkeypatch.setattr(sub, "sparse_least_squares_upper_bound", too_small)
    model = build(G, 2, ["cutoff"], solver=solver)
    assert model.solve_statistics["sparse_upper_bound_cutoff"] < optimum
    assert solved_objective(model) == pytest.approx(optimum, rel=1e-5, abs=1e-5)
    assert model.solve_statistics["sparse_upper_bound_cutoff_fallback"] is True


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_with_the_deferred_given_weights_safety(solver):
    # The given-weights safety is deferred to after a first solve: a tiny deferral time forces the rebuilt model, which
    # gets the sparse upper bound of the first one
    G = random_dag(random.Random(21), n=10, p=0.5, max_flow=30)
    k = 4
    optimum = solved_objective(build(G, k, False))
    options = {"optimize_with_given_weights_safety": True, "given_weights_safety_deferral_time": 1e-4}
    off = build(G, k, False, solver=solver, optimization_options=options)
    true_off = solved_objective(off)
    on = build(G, k, ALL_USES, solver=solver, optimization_options=options)
    bound = on._sparse_upper_bound_result["value"]
    true_on = solved_objective(on)
    assert on.solve_statistics["sparse_upper_bound"] == bound
    if solver == "gurobi":
        assert true_on == pytest.approx(optimum, rel=1e-6, abs=1e-6) and true_off == pytest.approx(optimum, rel=1e-6, abs=1e-6)
    else:
        assert on.solve_statistics["pwl_objective_value"] == pytest.approx(off.solve_statistics["pwl_objective_value"], rel=1e-5, abs=1e-5)
        assert true_on <= bound + 1e-9
    if on.solve_statistics.get("given_weights_safety_deferral", {}).get("rebuilt"):
        # (the rebuilt model does not compute the bound again)
        assert on.solve_statistics["sparse_upper_bound_reused"] is True


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("seed", range(4))
def test_num_paths_optimization(seed, solver):
    G = random_dag(random.Random(800 + seed))
    results = []
    for option in (False, True):
        model = fp.NumPathsOptimization(
            model_type=fp.kLeastSquares, stop_on_delta_rel=0.05, max_num_paths=6, G=G, flow_attr="flow", weight_type=int,
            optimization_options={OPTION: option},
            solver_options={"external_solver": solver, "threads": 1, "time_limit": 60, "tolerance": 1e-6})
        assert model.solve()
        solution = model.get_solution()
        results.append((len(solution["paths"]), independent_objective(G, solution["paths"], solution["weights"]),
                        model.model.solve_statistics.get("pwl_objective_value")))
    if solver == "gurobi":
        assert results[0][:2] == pytest.approx(results[1][:2])
    else:
        # the objective of the approximation at the selected number of paths is a lower bound of both true objectives
        assert all(lower <= objective + 1e-6 for _, objective, lower in results)


def test_num_paths_optimization_stops_where_the_exact_model_does():
    # The stopping rule of NumPathsOptimization compares the objectives at consecutive k. With HiGHS these are the
    # least-squares objectives of the solutions of the approximation (232 and 220 here), with the option the best
    # known ones (231 and 215, the optima), so that the rule can stop at another k: on this graph, at the k of the
    # exact model. The breakpoints of the approximation, and its optimum, are the same at every k.
    G = nx.DiGraph()
    G.add_weighted_edges_from([("s", "a", 5), ("a", "v", 19), ("s", "b", 3), ("b", "v", 9), ("v", "t", 4)], weight="flow")

    def answer(solver, option, exact):
        model = fp.NumPathsOptimization(
            model_type=fp.kLeastSquares, stop_on_delta_abs=13, max_num_paths=4, G=G, flow_attr="flow", weight_type=int,
            # (the approximation has several optimal solutions: without the flow trust, those above are found)
            exact=exact, optimization_options={OPTION: option, "optimize_with_given_weights_safety": False,
                                               "optimize_with_flow_trusted_edges": False, "optimize_with_flow_intervals": False},
            solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-6})
        assert model.solve()
        solution = model.get_solution()
        return model.model.k, independent_objective(G, solution["paths"], solution["weights"])

    assert answer("gurobi", False, True) == (2, 215)
    assert answer("gurobi", True, True) == (2, 215)
    assert answer("highs", False, False) == (1, 232)
    assert answer("highs", True, False) == (2, 215)
    for k in (1, 2, 3):
        off = build(G, k, False, solver="highs", optimization_options={"optimize_with_given_weights_safety": False})
        on = build(G, k, True, solver="highs", optimization_options={"optimize_with_given_weights_safety": False})
        for e in off.edge_indexes_basic:
            assert on._get_residual_range(*e) == off._get_residual_range(*e)
            assert on._get_residual_breakpoints(*e, on._get_residual_range(*e)) == off._get_residual_breakpoints(*e, off._get_residual_range(*e))
        assert off.solve() and on.solve()
        assert on.solve_statistics["pwl_objective_value"] == pytest.approx(off.solve_statistics["pwl_objective_value"], abs=1e-5)

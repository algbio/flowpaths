"""
The sparse upper bound of kLeastSquares (see flowpaths/utils/sparseupperbound.py): a feasible solution built from the
output of SparseFlowDecomp, whose objective value U is an upper bound on the optimum.

- U is the objective of a valid solution of the instance, recomputed here from its paths and weights only;
- instances with constraints, ignored edges and error scaling get a valid bound or none.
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

"""
Tests of the auto mode for the least-squares models (kLeastSquares, kLeastSquaresCycles), and of the optimizations
it enables for them:

- the objective-bound trusted edges T(U) = {e : c_e f_e^2 > U}, against brute force: every solution of objective at
  most U covers every edge of T(U) with a path (walk) of positive weight;
- the unitig contraction of kLeastSquares: same optimum (exact with Gurobi, piecewise-linear objective with HiGHS);
- the component split and DP of kLeastSquares: same optimum (the models of the components receive the breakpoints of
  the whole graph, so that the piecewise-linear approximation is the same);
- the auto mode: the rules that fire, explicit user options win, the report, the models of the components reuse the
  decisions, and the same optimum as with the static defaults.

With HiGHS, the piecewise-linear (PWL) model is solved; its optimal objective value (`solve_statistics
["pwl_objective_value"]`) is what the exact optimizations preserve (the true squared error of the returned solution
can differ between optimal solutions of the approximation).
"""
import itertools
import math
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import automode

from test_least_squares import tiny_dag, tiny_cyclic_graph, st_paths, path_edges, edge_flows, gurobi  # noqa: F401
from test_contraction import random_graph, perturbed, random_subpaths, node_weighted

HIGHS = {"external_solver": "highs"}
GUROBI = {"external_solver": "gurobi", "threads": 1}
REL = 1e-6


def _close(a, b, rel=REL):
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def _optimum(model):
    """The optimum that the exact optimizations preserve: the PWL objective with HiGHS, the exact one with Gurobi."""
    assert model.is_solved()
    assert model.is_valid_solution()
    stats = model.solve_statistics
    return stats["pwl_objective_value"] if stats["approximate"] else model.get_objective_value()


# --------------------------------------------------------------------------------------
# T(U) against brute force
# --------------------------------------------------------------------------------------

def _dag_solutions(G, k, max_weight, scaling=None):
    """All solutions (paths, weights) of k paths with integer weights in [0, max_weight], with their objective."""
    scaling = scaling or {}
    paths = st_paths(G)
    flows = edge_flows(G)
    for combo in itertools.combinations_with_replacement(range(len(paths)), k):
        for weights in itertools.product(range(max_weight + 1), repeat=k):
            phi = {e: 0 for e in flows}
            for i, w in zip(combo, weights):
                for e in path_edges(paths[i]):
                    phi[e] += w
            objective = sum(scaling.get(e, 1) * (f - phi[e]) ** 2 for e, f in flows.items())
            covered = {e for i, w in zip(combo, weights) if w > 0 for e in path_edges(paths[i])}
            yield objective, covered


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("scaled", [False, True])
def test_trusted_edges_ls_brute_force_dag(k, scaled):
    G = tiny_dag()
    scaling = {("s", "a"): 0.25, ("c", "t"): 0.5} if scaled else {}
    model = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, error_scaling=scaling, solver_options=HIGHS)
    solutions = list(_dag_solutions(G, k, max_weight=7, scaling=scaling))
    opt = min(objective for objective, _ in solutions)
    U = model.solve_statistics["objective_upper_bound"]
    assert U is not None and U >= opt - 1e-9
    # T(U) of the model is {e : c_e f_e^2 > U}
    expected = {e for e, f in edge_flows(G).items() if scaling.get(e, 1) * f * f > U * (1 + 1e-9)}
    assert model.objective_bound_trusted_edges == expected
    # Soundness, for the heuristic U and for larger and smaller (still >= OPT) bounds
    for bound in sorted({U, opt, (opt + U) / 2, 2 * U}):
        trusted = model._objective_bound_trusted_edges_for(bound)
        for objective, covered in solutions:
            if objective <= bound:
                assert trusted <= covered, (bound, objective, trusted - covered)
    model.solve()
    assert model.is_solved()


def test_trusted_edges_ls_brute_force_cycles():
    # Walks s-a-b-(a-b)^j-t (j <= 2) and s-c-t, integer weights
    G = tiny_cyclic_graph()
    flows = edge_flows(G)
    walks = [[("s", "a")] + [("a", "b"), ("b", "a")] * j + [("a", "b"), ("b", "t")] for j in range(3)]
    walks.append([("s", "c"), ("c", "t")])
    model = fp.kLeastSquaresCycles(G, flow_attr="flow", k=2, weight_type=int, solver_options=HIGHS)
    U = model.solve_statistics["objective_upper_bound"]
    assert U is not None
    for bound in (U, 2 * U, U / 2):
        trusted = model._objective_bound_trusted_edges_for(bound)
        assert trusted == {e for e, f in flows.items() if f * f > bound * (1 + 1e-9)}
        for combo in itertools.combinations_with_replacement(range(len(walks)), 2):
            for weights in itertools.product(range(10), repeat=2):
                phi = {e: 0 for e in flows}
                for i, w in zip(combo, weights):
                    for e in walks[i]:
                        phi[e] += w
                objective = sum((f - phi[e]) ** 2 for e, f in flows.items())
                if objective <= bound:
                    covered = {e for i, w in zip(combo, weights) if w > 0 for e in walks[i]}
                    assert trusted <= covered
    model.solve()
    assert model.is_solved()


def test_least_squares_features():
    # U of the auto-mode features is the squared error of the greedy decomposition, and |T(U)|/m uses c_e f_e^2 > U
    G = tiny_dag()
    features = automode.compute_features(G, "kls", "flow", int, k=2)
    assert features["ub"] is not None and features["ub"] >= 0 and features["lb"] == 0
    trusted = sum(1 for f in edge_flows(G).values() if f * f > features["ub"])
    assert features["trusted_by_u_fraction"] == pytest.approx(trusted / features["m"])
    klae = automode.compute_features(G, "klae", "flow", int, k=2)
    assert features["components"] == klae["components"] and features["unitig_kept_fraction"] == klae["unitig_kept_fraction"]


# --------------------------------------------------------------------------------------
# Unitig contraction and component split of kLeastSquares
# --------------------------------------------------------------------------------------

def _two_components(seed):
    G1, p1, _ = random_graph(seed, n=6, num_paths=2)
    G2, p2, _ = random_graph(seed + 50, n=6, num_paths=2)
    G2 = nx.relabel_nodes(G2, {v: "B" + v for v in G2.nodes()})
    G = nx.union(perturbed(G1, seed), perturbed(G2, seed + 1))
    return G, len(p1) + len(p2), p1 + [["B" + v for v in p] for p in p2]


def _ls_cases(seed):
    G, paths, weights = random_graph(seed, n=7, num_paths=3)
    Gn = perturbed(G, seed)
    k = len(paths)
    rnd = random.Random(seed)
    constraints = random_subpaths(paths, seed, num=1)
    ignored = rnd.sample(sorted(G.edges()), 1)
    scaling = {e: rnd.choice([0, 0.5, 1]) for e in rnd.sample(sorted(G.edges()), 3)}
    order = list(nx.topological_sort(G))
    additional = [(order[a], order[b]) for a, b in itertools.combinations(range(len(order)), 2)
                  if not G.has_edge(order[a], order[b])][:1]
    GNn = node_weighted(G, paths, weights, seed, noise=2)
    return {
        "plain": (Gn, dict(k=k)),
        "float": (Gn, dict(k=k, weight_type=float)),
        "constraints_scaling_ignored": (Gn, dict(k=k, subpath_constraints=constraints, error_scaling=scaling, elements_to_ignore=ignored)),
        "additional_edges": (Gn, dict(k=k, additional_edges=additional, additional_edges_lambda=2.5)),
        "cover_every_edge": (Gn, dict(k=k, cover_every_edge=True)),
        "given_weights": (Gn, dict(k=k, solution_weights_superset=list(weights) + [2])),
        "nodes": (GNn, dict(k=k, flow_attr_origin="node")),
    }


def _solve_ls(G, kwargs, options, solver_options):
    kwargs = dict(kwargs)
    kwargs.setdefault("weight_type", int)
    model = fp.kLeastSquares(G, flow_attr="flow", optimization_options=options, solver_options=solver_options, **kwargs)
    model.solve()
    return model


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("case", list(_ls_cases(0)))
def test_contraction_same_optimum_highs(case, seed):
    G, kwargs = _ls_cases(seed)[case]
    base = _solve_ls(G, kwargs, {}, HIGHS)
    contracted = _solve_ls(G, kwargs, {"optimize_with_unitig_contraction": True}, HIGHS)
    assert "optimize_with_unitig_contraction" in contracted.solve_statistics["optimizations_applied"]
    assert contracted.solve_statistics["contracted_edge_number"] <= contracted.solve_statistics["original_edge_number"]
    assert _close(_optimum(base), _optimum(contracted)), (case, _optimum(base), _optimum(contracted))


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("case", list(_ls_cases(0)))
def test_contraction_same_optimum_gurobi(gurobi, case, seed):
    G, kwargs = _ls_cases(seed)[case]
    base = _solve_ls(G, kwargs, {}, GUROBI)
    contracted = _solve_ls(G, kwargs, {"optimize_with_unitig_contraction": True}, GUROBI)
    assert _close(_optimum(base), _optimum(contracted)), (case, _optimum(base), _optimum(contracted))


def test_contraction_groups_residuals():
    # A chain of 3 edges with the same flow value has one residual (and one tangent set); a chain edge with another
    # flow value keeps its own
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 5), ("a", "b", 5), ("b", "c", 5), ("c", "t", 4), ("s", "t", 3)]:
        G.add_edge(u, v, flow=f)
    model = _solve_ls(G, dict(k=2), {"optimize_with_unitig_contraction": True}, HIGHS)
    assert len(model.residual_vars) == 3
    base = _solve_ls(G, dict(k=2), {}, HIGHS)
    assert len(base.residual_vars) == 5
    assert _close(_optimum(base), _optimum(model))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_component_dp_same_optimum(solver, seed, request):
    if solver == "gurobi":
        request.getfixturevalue("gurobi")
    so = HIGHS if solver == "highs" else GUROBI
    G, k, paths = _two_components(seed)
    for kk in (k - 1, k):
        base = _solve_ls(G, dict(k=kk), {"optimize_with_component_split": False}, so)
        dp = _solve_ls(G, dict(k=kk), {"optimize_with_component_dp": True}, so)
        assert dp.solve_statistics["component_split_mode"] == "dp"
        assert len(dp.get_solution(remove_empty_paths=False)["paths"]) == kk
        assert _close(_optimum(base), _optimum(dp)), (kk, _optimum(base), _optimum(dp))
        # the true objective of the merged solution is the sum of those of the parts
        assert dp.solve_statistics["true_objective_value"] == pytest.approx(dp._get_least_squares_objective(
            dp.get_solution(remove_empty_paths=False)["paths"], dp.get_solution(remove_empty_paths=False)["weights"]))
        if solver == "highs":
            assert dp.solve_statistics["pwl_objective_value"] <= dp.get_objective_value() + 1e-6


def test_component_split_forced_with_cover_every_edge():
    G, k, _ = _two_components(3)
    width = fp.stDAG(G).get_width()
    base = _solve_ls(G, dict(k=width, cover_every_edge=True), {"optimize_with_component_split": False}, HIGHS)
    split = _solve_ls(G, dict(k=width, cover_every_edge=True), {}, HIGHS)
    assert split.solve_statistics["component_split_mode"] == "forced"
    assert _close(_optimum(base), _optimum(split))


def test_component_split_not_used_with_given_upper_bound_or_weights():
    G, k, _ = _two_components(1)
    m = fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, objective_upper_bound=1e9,
                         optimization_options={"optimize_with_component_dp": True}, solver_options=HIGHS)
    assert m._component_split is None
    m = fp.kLeastSquares(G, flow_attr="flow", k=2, weight_type=int, solution_weights_superset=[3, 4],
                         optimization_options={"optimize_with_component_dp": True}, solver_options=HIGHS)
    assert m._component_split is None


# --------------------------------------------------------------------------------------
# Auto mode
# --------------------------------------------------------------------------------------

def _rules(model):
    return {r["rule"]: r for r in model.solve_statistics["auto_mode"]["rules"]}


def _chain_graph():
    # Two components, each a bubble whose branches are long chains: the unitig contraction keeps few edges
    G = nx.DiGraph()
    for c, (f1, f2) in enumerate([(7, 3), (5, 4)]):
        for branch, f in (("x", f1), ("y", f2)):
            chain = [f"c{c}s"] + [f"c{c}{branch}{j}" for j in range(4)] + [f"c{c}t"]
            for j, (u, v) in enumerate(zip(chain[:-1], chain[1:])):
                G.add_edge(u, v, flow=f + (1 if j == 2 else 0))
    return G


def _synthetic_decisions(model, **features):
    f = automode.compute_features(tiny_dag(), model, "flow", int, k=2)
    f.update(features)
    options, report = automode.resolve_options(model, f, {"mode": "auto"})
    return options, {r["rule"]: r for r in report["rules"]}


def test_auto_rules_kls_synthetic():
    options, rules = _synthetic_decisions("kls", unitig_kept_fraction=0.5, components=3)
    assert options["optimize_with_unitig_contraction"] is True and rules["unitig_contraction"]["fired"]
    assert options["optimize_with_product_flow_conservation"] is True
    assert options["optimize_with_objective_bound_trusted_edges"] is True
    # R_agg with an upper bound above the lower bound 0 (and |T(U)|/m <= 0.5)
    options, rules = _synthetic_decisions("kls", ub=10.0, gap=10.0, trusted_by_u_fraction=0.2)
    assert options["optimize_with_given_weights_safety"] is True and rules["given_weights_safety"]["fired"]
    # not for kLeastSquares: the component rules (the DP lost graphs), tight weight bounds (not read by the model)
    for name in ("component_split", "component_dp", "tight_weight_bounds", "mfdw"):
        assert name not in rules
    # the least-squares threshold of the contraction, and the other models' one
    options, rules = _synthetic_decisions("kls", unitig_kept_fraction=0.7)
    assert options["optimize_with_unitig_contraction"] is False and "too little" in rules["unitig_contraction"]["reason"]
    options, _ = _synthetic_decisions("klae", unitig_kept_fraction=0.7)
    assert options["optimize_with_unitig_contraction"] is True
    # kLeastSquaresCycles: no contraction, no components, no tight weight bounds
    options, rules = _synthetic_decisions("kls_cycles", unitig_kept_fraction=0.5, components=3)
    assert set(rules) == {"objective_bound_trust", "product_flow_conservation"}


def test_auto_mode_kls_rules_and_report():
    G = _chain_graph()
    m = fp.kLeastSquares(G, flow_attr="flow", k=3, weight_type=int, optimization_options={"mode": "auto"}, solver_options=HIGHS)
    m.solve()
    assert m.is_solved()
    report = m.solve_statistics["auto_mode"]
    assert report["model"] == "kls" and report["features"]["components"] == 2
    assert report["features"]["unitig_kept_fraction"] <= automode.LS_UNITIG_KEPT_FRACTION_MAX
    rules = _rules(m)
    assert rules["unitig_contraction"]["fired"] and rules["product_flow_conservation"]["fired"]
    assert rules["objective_bound_trust"]["fired"]
    assert "given_weights_safety" in rules
    for name in ("component_split", "component_dp", "tight_weight_bounds"):
        assert name not in rules
    applied = m.solve_statistics["optimizations_applied"]
    assert "optimize_with_unitig_contraction" in applied and "optimize_with_product_flow_conservation" in applied
    assert m.solve_statistics.get("component_split_mode") is None


def test_auto_mode_kls_components_reuse_the_decisions():
    # With cover_every_edge and k = width the allocation is forced, so the static default splits the graph: the
    # models of the components receive the resolved options (no "mode", no report of their own)
    G = _chain_graph()
    width = fp.stDAG(G).get_width()
    m = fp.kLeastSquares(G, flow_attr="flow", k=width, weight_type=int, cover_every_edge=True,
                         optimization_options={"mode": "auto"}, solver_options=HIGHS)
    m.solve()
    assert m.is_solved() and m.solve_statistics["component_split_mode"] == "forced"
    assert m.solve_statistics["auto_mode"]["model"] == "kls"
    assert len(m._component_split.submodels) == 2
    for submodel in m._component_split.submodels.values():
        assert "mode" not in submodel.optimization_options
        assert submodel._auto_mode_report is None
        assert submodel.optimization_options.get("optimize_with_product_flow_conservation") is True
        assert submodel.optimization_options.get("optimize_with_unitig_contraction") is True
    base = _solve_ls(G, dict(k=width, cover_every_edge=True), {"optimize_with_component_split": False}, HIGHS)
    assert _close(_optimum(base), _optimum(m))


def test_auto_mode_kls_user_options_win():
    G = _chain_graph()
    options = {"mode": "auto", "optimize_with_unitig_contraction": False,
               "optimize_with_product_flow_conservation": False, "optimize_with_objective_bound_trusted_edges": False}
    m = fp.kLeastSquares(G, flow_attr="flow", k=3, weight_type=int, optimization_options=options, solver_options=HIGHS)
    m.solve()
    rules = _rules(m)
    for name in ("unitig_contraction", "product_flow_conservation", "objective_bound_trust"):
        assert "overridden" in rules[name]["reason"] and not rules[name]["fired"]
    applied = m.solve_statistics["optimizations_applied"]
    assert "optimize_with_unitig_contraction" not in applied
    assert "optimize_with_product_flow_conservation" not in applied
    assert m.solve_statistics["objective_upper_bound"] is None


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_auto_mode_kls_same_optimum(solver, seed, request):
    if solver == "gurobi":
        request.getfixturevalue("gurobi")
    so = HIGHS if solver == "highs" else GUROBI
    G, k, _ = _two_components(10 + seed)
    for kwargs in (dict(k=k), dict(k=k - 1, error_scaling={next(iter(G.edges())): 0.5})):
        default = _solve_ls(G, kwargs, {}, so)
        auto = _solve_ls(G, kwargs, {"mode": "auto"}, so)
        assert "auto_mode" in auto.solve_statistics
        assert _close(_optimum(default), _optimum(auto)), (_optimum(default), _optimum(auto))


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_auto_mode_kls_cycles(solver, request):
    if solver == "gurobi":
        request.getfixturevalue("gurobi")
    so = HIGHS if solver == "highs" else GUROBI
    G = tiny_cyclic_graph()
    results = {}
    for mode in ("default", "auto"):
        m = fp.kLeastSquaresCycles(G, flow_attr="flow", k=2, weight_type=int, optimization_options={"mode": mode}, solver_options=so)
        m.solve()
        results[mode] = _optimum(m)
    rules = _rules(m)
    assert m.solve_statistics["auto_mode"]["model"] == "kls_cycles"
    assert rules["product_flow_conservation"]["fired"] and rules["objective_bound_trust"]["fired"]
    for name in ("unitig_contraction", "tight_weight_bounds", "component_split", "component_dp", "given_weights_safety"):
        assert name not in rules
    assert _close(results["default"], results["auto"])


def test_numpathsoptimization_kls_auto():
    # the loop over k passes the resolved options to the models of every k
    G, k, _ = _two_components(4)
    npo = fp.NumPathsOptimization(model_type=fp.kLeastSquares, stop_on_delta_abs=0, min_num_paths=1, max_num_paths=k,
                                  G=G, flow_attr="flow", weight_type=int, optimization_options={"mode": "auto"},
                                  solver_options=HIGHS)
    npo.solve()
    # (with stop_on_delta_abs=0 the loop runs up to max_num_paths; every k is solved)
    assert [h["k"] for h in npo.solve_statistics["k_history"]] == list(range(1, k + 1))
    assert all(h["solved"] for h in npo.solve_statistics["k_history"])

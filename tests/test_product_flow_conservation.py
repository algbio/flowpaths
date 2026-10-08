"""
Tests for the core option `optimize_with_product_flow_conservation` (research/robust-fd): for every path i, the products
w_i * x(e, i) are conserved at the internal nodes and sum to w_i on the edges out of the source. It is implied by every
integer solution, so the optimum must not change, for the DAG models with path weights, also with subpath constraints,
ignored edges, contraction and safety.
"""
import pytest

import flowpaths as fp
from test_tight_weight_bounds import planted_dag

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
ON = {"optimize_with_product_flow_conservation": True}


def objective(model):
    model.solve()
    if not model.is_solved():
        return None
    assert model.is_valid_solution()
    return round(model.get_objective_value(), 6)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("extra", [{}, {"optimize_with_unitig_contraction": True}, {"optimize_with_safe_sequences": False}])
def test_pfc_invariance(seed, extra):
    G, subpath = planted_dag(seed, noise=(seed % 2 == 1))
    k = max(1, G.number_of_edges() // 4)
    constraints = [subpath] if seed % 3 == 0 else []
    for noise_model in ["klae", "kmpe"] + ([] if seed % 2 == 1 else ["kfd", "mfd"]):
        vals = []
        for opts in [dict(extra), {**extra, **ON}]:
            if noise_model == "klae":
                m = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, subpath_constraints=constraints, optimization_options=opts,
                                       solver_options=SOLVER_OPTIONS)
            elif noise_model == "kmpe":
                m = fp.kMinPathError(G, flow_attr="flow", k=k, subpath_constraints=constraints, optimization_options=opts,
                                     solver_options=SOLVER_OPTIONS)
            elif noise_model == "kfd":
                m = fp.kFlowDecomp(G, flow_attr="flow", k=k + 1, subpath_constraints=constraints,
                                   optimization_options={**opts, "optimize_with_greedy": False}, solver_options=SOLVER_OPTIONS)
            else:
                m = fp.MinFlowDecomp(G, flow_attr="flow", subpath_constraints=constraints,
                                     optimization_options={**opts, "optimize_with_greedy": False}, solver_options=SOLVER_OPTIONS)
            vals.append(objective(m))
            if opts.get("optimize_with_product_flow_conservation") and noise_model != "mfd" and hasattr(m, "solve_statistics"):
                assert "optimize_with_product_flow_conservation" in m.solve_statistics["optimizations_applied"]
        assert vals[0] == vals[1], (seed, extra, noise_model, vals)


@pytest.mark.parametrize("seed", range(6))
def test_pfc_ignored_edges(seed):
    G, _ = planted_dag(100 + seed, noise=True)
    ignored = [list(G.edges())[seed % G.number_of_edges()]]
    vals = []
    for opts in [{}, ON]:
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, elements_to_ignore=ignored, optimization_options=opts,
                               solver_options=SOLVER_OPTIONS)
        vals.append(objective(m))
    assert vals[0] == vals[1]


# ---------------------------------------------------------------------------------------------- research/pfc-ext
# The rows of every declared product family (flowpaths/utils/productflowconservation.py): the weights, the slacks of
# kMinPathError(Cycles), the scenarios of kInexactFlowDecomp; on DAGs and on graphs with cycles (walks).
import itertools

from flowpaths.utils import productflowconservation as pfc
from test_tight_weight_bounds import planted_cyclic

WEIGHTS_ONLY = {**ON, "product_flow_conservation_families": ["weights"]}
PFC_VARIANTS = [{}, WEIGHTS_ONLY, ON]


def _solvers():
    solvers = ["highs"]
    try:
        import gurobipy  # noqa: F401
        gurobipy.Model().dispose()
        solvers.append("gurobi")
    except Exception:
        pass
    return solvers


SOLVERS = _solvers()


def _so(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 60}


def _families(model):
    return set(model.solve_statistics.get("product_flow_conservation_families", "").split(",")) - {""}


def _optima(build, expected_families=None):
    """
    The optimum of build(options) for every option set in PFC_VARIANTS; checks the declared families. (With HiGHS, the
    least-squares models minimize a piecewise-linear outer approximation: its optimum must not change either.)
    """
    vals = []
    for opts in PFC_VARIANTS:
        m = build(opts)
        vals.append(objective(m))
        if vals[-1] is not None and "pwl_objective_value" in m.solve_statistics:
            # (get_objective_value() is the true squared error of the returned solution, which can differ between
            # optimal solutions of the approximation)
            vals[-1] = round(m.solve_statistics["pwl_objective_value"], 5)
        if opts.get("optimize_with_product_flow_conservation") and expected_families is not None and vals[-1] is not None:
            want = {"weights"} if opts is WEIGHTS_ONLY else set(expected_families)
            assert _families(m) == want, (_families(m), want)
    return vals


DAG_MODELS = {
    "klae": (lambda G, k, c, o, so: fp.kLeastAbsErrors(G, flow_attr="flow", k=k, subpath_constraints=c, optimization_options=o, solver_options=so), {"weights"}),
    "kmpe": (lambda G, k, c, o, so: fp.kMinPathError(G, flow_attr="flow", k=k, subpath_constraints=c, optimization_options=o, solver_options=so), {"weights", "slacks"}),
    "kls": (lambda G, k, c, o, so: fp.kLeastSquares(G, flow_attr="flow", k=k, subpath_constraints=c, optimization_options=o, solver_options=so), {"weights"}),
    "kmdn": (lambda G, k, c, o, so: fp.kMinDiscordantNodes(G, flow_attr="flow", k=k, weight_type=int, subsequence_constraints=[[e[0] for e in cc] + [cc[-1][1]] for cc in c], optimization_options=o, solver_options=so), {"weights"}),
}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("model", list(DAG_MODELS))
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("extra", [{}, {"optimize_with_unitig_contraction": True}, {"optimize_with_safe_sequences": False, "optimize_with_safe_zero_edges": False}])
def test_pfc_families_dag(seed, model, solver, extra):
    G, subpath = planted_dag(200 + seed, noise=True)
    k = max(1, G.number_of_edges() // 4)
    constraints = [subpath] if seed % 2 == 0 else []
    build, families = DAG_MODELS[model]
    vals = _optima(lambda o: build(G, k, constraints, {**extra, **o}, _so(solver)), families)
    assert vals[0] == vals[1] == vals[2], (seed, model, solver, extra, vals)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(8))
def test_pfc_kmpe_given_weights_superset(seed, solver):
    # solution_weights_superset: the paths may be empty (source row <=), the weights are given (no weight family)
    G, _ = planted_dag(300 + seed, noise=True)
    k = max(1, G.number_of_edges() // 4)
    weights = sorted({G.edges[e]["flow"] for e in G.edges() if G.edges[e]["flow"] > 0})[:k + 2]
    vals = _optima(lambda o: fp.kMinPathError(G, flow_attr="flow", k=k, solution_weights_superset=weights,
                                              optimization_options=o, solver_options=_so(solver)))
    # float weights: equal up to the solver tolerance (1e-6; with RENS off, E63, HiGHS returns 1.999999 for 2 on seed 6)
    assert vals[1] == pytest.approx(vals[0], rel=1e-6, abs=1e-5) and vals[2] == pytest.approx(vals[0], rel=1e-6, abs=1e-5), (seed, vals)
    m = fp.kMinPathError(G, flow_attr="flow", k=k, solution_weights_superset=weights, optimization_options=ON,
                         solver_options=_so(solver))
    m.solve()
    assert _families(m) == {"slacks"}


@pytest.mark.parametrize("seed", range(6))
def test_pfc_kmpe_path_length_factors(seed):
    G, _ = planted_dag(400 + seed, noise=True)
    for u, v in G.edges():
        G.edges[u, v]["length"] = 1 + (hash((u, v, seed)) % 3)
    k = max(1, G.number_of_edges() // 4)
    vals = _optima(lambda o: fp.kMinPathError(G, flow_attr="flow", k=k, weight_type=int, length_attr="length",
                                              path_length_ranges=[[0, 3], [4, 100]], path_length_factors=[1.0, 2.0],
                                              optimization_options=o, solver_options=SOLVER_OPTIONS), {"weights", "slacks"})
    assert vals[0] == vals[1] == vals[2], (seed, vals)


@pytest.mark.parametrize("seed", range(4))
def test_pfc_empty_paths_allowed(seed):
    # With allow_empty_paths, an empty path may keep a positive weight: the source row is <=, never ==
    G, _ = planted_dag(500 + seed, noise=True)
    k = max(2, G.number_of_edges() // 3)
    vals = _optima(lambda o: fp.kLeastAbsErrors(G, flow_attr="flow", k=k, optimization_options={**o, "allow_empty_paths": True},
                                                solver_options=SOLVER_OPTIONS), {"weights"})
    assert vals[0] == vals[1] == vals[2]


CYCLIC_MODELS = {
    "kfdc": (lambda G, k, c, o, so: fp.kFlowDecompCycles(G, flow_attr="flow", k=k, subset_constraints=c, optimization_options=o, solver_options=so), {"weights"}),
    "mfdc": (lambda G, k, c, o, so: fp.MinFlowDecompCycles(G, flow_attr="flow", subset_constraints=c, optimization_options=o, solver_options=so), None),
    "klaec": (lambda G, k, c, o, so: fp.kLeastAbsErrorsCycles(G, flow_attr="flow", k=k, subset_constraints=c, optimization_options=o, solver_options=so), {"weights"}),
    "kmpec": (lambda G, k, c, o, so: fp.kMinPathErrorCycles(G, flow_attr="flow", k=k, subset_constraints=c, optimization_options=o, solver_options=so), {"weights", "slacks"}),
    "klsc": (lambda G, k, c, o, so: fp.kLeastSquaresCycles(G, flow_attr="flow", k=k, subset_constraints=c, optimization_options=o, solver_options=so), {"weights"}),
}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("model", list(CYCLIC_MODELS))
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("extra", [{}, {"optimize_with_unitig_contraction": True}, {"optimize_with_safe_sequences": False}])
def test_pfc_families_cyclic(seed, model, solver, extra):
    exact = model in ("kfdc", "mfdc")
    G, subset = planted_cyclic(600 + seed, noise=not exact)
    k = 2 if exact else 3
    constraints = [subset] if seed % 2 == 0 else []
    build, families = CYCLIC_MODELS[model]
    if model == "kfdc":
        # k = the number of planted walks (feasible), plus one
        k = 3
    vals = _optima(lambda o: build(G, k, constraints, {**extra, **o}, _so(solver)), families)
    assert vals[0] == vals[1] == vals[2], (seed, model, solver, extra, vals)


def test_pfc_walk_multiplicities_are_conserved():
    # One walk going around a cycle 3 times: the products of the cycle edges are 3 * w, those of the other edges w.
    import networkx as nx
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 5), ("a", "b", 15), ("b", "a", 10), ("b", "t", 5)]:
        G.add_edge(u, v, flow=f)
    for solver in SOLVERS:
        for cls in (fp.kFlowDecompCycles, fp.kMinPathErrorCycles, fp.kLeastAbsErrorsCycles):
            m = cls(G, flow_attr="flow", k=1, optimization_options={**ON, "optimize_with_safe_sequences": False},
                    solver_options=_so(solver))
            m.solve()
            assert m.is_solved() and m.is_valid_solution()
            assert round(m.get_objective_value(), 6) == 0 if cls is not fp.kFlowDecompCycles else True
            assert "optimize_with_product_flow_conservation" in m.solve_statistics["optimizations_applied"]


def test_pfc_families_option_validation():
    G, _ = planted_dag(1, noise=True)
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(G, flow_attr="flow", k=2, optimization_options={**ON, "product_flow_conservation_families": "weights"})
    m = fp.kMinPathError(G, flow_attr="flow", k=2, optimization_options={**ON, "product_flow_conservation_families": ["slacks"]},
                         solver_options=SOLVER_OPTIONS)
    m.solve()
    assert _families(m) == {"slacks"}
    m = fp.kMinPathError(G, flow_attr="flow", k=2, optimization_options={**ON, "product_flow_conservation_families": []},
                         solver_options=SOLVER_OPTIONS)
    m.solve()
    assert "optimize_with_product_flow_conservation" not in m.solve_statistics["optimizations_applied"]


def test_pfc_family_kind():
    assert pfc.family_kind("weights") == "weights"
    assert pfc.family_kind("weights:s1") == "weights"
    assert pfc.family_kind("slacks") == "slacks"


def test_pfc_kinexact_scenarios_are_families():
    from flowpaths.kinexactflowdecomp import kInexactFlowDecomp
    for seed in range(4):
        G, _ = planted_dag(700 + seed, noise=False)
        for u, v in G.edges():
            f = G.edges[u, v]["flow"]
            G.edges[u, v].update(lb0=max(0, f - 1), ub0=f + 1, lb1=max(0, f - 2), ub1=f + 2)
        vals = []
        for opts in PFC_VARIANTS:
            m = kInexactFlowDecomp(G, k=3, scenarios=[("lb0", "ub0"), ("lb1", "ub1")], optimization_options=opts,
                                   solver_options=SOLVER_OPTIONS)
            m.solve()
            vals.append(round(m.get_objective_value(), 6) if m.is_solved() else None)
            if opts is ON and m.is_solved():
                assert _families(m) == {"weights", "weights:s1"}
        assert vals[0] == vals[1] == vals[2], (seed, vals)

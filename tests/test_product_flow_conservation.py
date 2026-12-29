"""
Tests for the option `optimize_with_product_flow_conservation` (flowpaths/utils/productflowconservation.py): for every
path (walk) i and every declared product family (the weights, the slacks of kMinPathError(Cycles)), the products
c_i * x(e, i) are conserved at the internal nodes and sum to c_i on the edges out of the source. The rows are implied by
every integer solution, so the optimum must not change (on vs off, both solvers), on DAGs and on graphs with cycles, also
with subpath (subset) constraints, ignored edges, safety on/off, given weights, path length factors and empty paths.
Also: the default rule of every model (when the option is not given).
"""
import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import productflowconservation as pfc
from test_tight_weight_bounds import planted_dag, planted_cyclic

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
ON = {"optimize_with_product_flow_conservation": True}
OFF = {"optimize_with_product_flow_conservation": False}
WEIGHTS_ONLY = {**ON, "product_flow_conservation_families": ["weights"]}
PFC_VARIANTS = [OFF, WEIGHTS_ONLY, ON]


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


def objective(model):
    model.solve()
    if not model.is_solved():
        return None
    assert model.is_valid_solution()
    return round(model.get_objective_value(), 6)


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
        if expected_families is not None and vals[-1] is not None:
            if opts is OFF:
                assert "optimize_with_product_flow_conservation" not in m.solve_statistics["optimizations_applied"]
            else:
                want = {"weights"} if opts is WEIGHTS_ONLY else set(expected_families)
                assert _families(m) == want, (_families(m), want)
    return vals


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("extra", [{}, {"optimize_with_safe_sequences": False}])
def test_pfc_invariance(seed, extra):
    G, subpath = planted_dag(seed, noise=(seed % 2 == 1))
    k = max(1, G.number_of_edges() // 4)
    constraints = [subpath] if seed % 3 == 0 else []
    for noise_model in ["klae", "kmpe"] + ([] if seed % 2 == 1 else ["kfd", "mfd"]):
        vals = []
        for opts in [{**extra, **OFF}, {**extra, **ON}]:
            if noise_model == "klae":
                m = fp.kLeastAbsErrors(G, flow_attr="flow", weight_type=float, k=k, subpath_constraints=constraints, optimization_options=opts,
                                       solver_options=SOLVER_OPTIONS)
            elif noise_model == "kmpe":
                m = fp.kMinPathError(G, flow_attr="flow", weight_type=float, k=k, subpath_constraints=constraints, optimization_options=opts,
                                     solver_options=SOLVER_OPTIONS)
            elif noise_model == "kfd":
                m = fp.kFlowDecomp(G, flow_attr="flow", weight_type=float, k=k + 1, subpath_constraints=constraints,
                                   optimization_options={**opts, "optimize_with_greedy": False}, solver_options=SOLVER_OPTIONS)
            else:
                m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float, subpath_constraints=constraints,
                                     optimization_options={**opts, "optimize_with_greedy": False}, solver_options=SOLVER_OPTIONS)
            vals.append(objective(m))
            if opts.get("optimize_with_product_flow_conservation") and noise_model != "mfd":
                assert "optimize_with_product_flow_conservation" in m.solve_statistics["optimizations_applied"]
        assert vals[0] == vals[1], (seed, extra, noise_model, vals)


@pytest.mark.parametrize("seed", range(6))
def test_pfc_ignored_edges(seed):
    G, _ = planted_dag(100 + seed, noise=True)
    ignored = [list(G.edges())[seed % G.number_of_edges()]]
    vals = []
    for opts in [OFF, ON]:
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, elements_to_ignore=ignored, optimization_options=opts,
                               solver_options=SOLVER_OPTIONS)
        vals.append(objective(m))
    assert vals[0] == vals[1]


DAG_MODELS = {
    "klae": (lambda G, k, c, o, so: fp.kLeastAbsErrors(G, flow_attr="flow", weight_type=float, k=k, subpath_constraints=c, optimization_options=o, solver_options=so), {"weights"}),
    "kmpe": (lambda G, k, c, o, so: fp.kMinPathError(G, flow_attr="flow", weight_type=float, k=k, subpath_constraints=c, optimization_options=o, solver_options=so), {"weights", "slacks"}),
    "kls": (lambda G, k, c, o, so: fp.kLeastSquares(G, flow_attr="flow", weight_type=float, k=k, subpath_constraints=c, optimization_options=o, solver_options=so), {"weights"}),
    "kmdn": (lambda G, k, c, o, so: fp.kMinDiscordantNodes(G, flow_attr="flow", k=k, weight_type=int, subsequence_constraints=[[e[0] for e in cc] + [cc[-1][1]] for cc in c], optimization_options=o, solver_options=so), {"weights"}),
}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("model", list(DAG_MODELS))
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("extra", [{}, {"optimize_with_safe_sequences": False, "optimize_with_safe_zero_edges": False}])
def test_pfc_families_dag(seed, model, solver, extra):
    G, subpath = planted_dag(200 + seed, noise=True)
    k = max(1, G.number_of_edges() // 4)
    constraints = [subpath] if seed % 2 == 0 else []
    build, families = DAG_MODELS[model]
    vals = _optima(lambda o: build(G, k, constraints, {**extra, **o}, _so(solver)), families)
    assert vals[0] == vals[1] == vals[2], (seed, model, solver, extra, vals)


def _brute_force_klae(G, k, weights_range):
    """The optimum of kLeastAbsErrors (integer weights in weights_range) over all multisets of k source-to-sink paths."""
    import itertools
    sources = [v for v in G.nodes() if G.in_degree(v) == 0]
    sinks = [v for v in G.nodes() if G.out_degree(v) == 0]
    paths = [p for s in sources for t in sinks for p in nx.all_simple_paths(G, s, t)]
    edges = list(G.edges())
    best = None
    for combo in itertools.combinations_with_replacement(range(len(paths)), k):
        for ws in itertools.product(weights_range, repeat=k):
            explained = {e: 0 for e in edges}
            for j, w in zip(combo, ws):
                for e in zip(paths[j][:-1], paths[j][1:]):
                    explained[e] += w
            err = sum(abs(G.edges[e]["flow"] - explained[e]) for e in edges)
            best = err if best is None or err < best else best
    return best


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(4))
def test_pfc_klae_brute_force(seed, solver):
    # Small graphs: the optimum with and without the rows is the brute-force optimum (integer weights)
    import random
    rnd = random.Random(seed)
    G = nx.DiGraph()
    for u, v in [("s", "a"), ("s", "b"), ("a", "b"), ("a", "c"), ("b", "c"), ("c", "t"), ("b", "t")]:
        G.add_edge(u, v, flow=rnd.randint(0, 6))
    wmax = max(G.edges[e]["flow"] for e in G.edges())
    expected = _brute_force_klae(G, 2, range(0, wmax + 1))
    for opts in [OFF, ON]:
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, weight_type=int, optimization_options=opts, solver_options=_so(solver))
        assert objective(m) == expected, (seed, solver, opts)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(8))
def test_pfc_kmpe_given_weights_superset(seed, solver):
    # solution_weights_superset: the paths may be empty (source row <=), the weights are given (no weight family)
    G, _ = planted_dag(300 + seed, noise=True)
    k = max(1, G.number_of_edges() // 4)
    weights = sorted({G.edges[e]["flow"] for e in G.edges() if G.edges[e]["flow"] > 0})[:k + 2]
    vals = _optima(lambda o: fp.kMinPathError(G, flow_attr="flow", k=k, solution_weights_superset=weights,
                                              optimization_options=o, solver_options=_so(solver)))
    # the rows do not change feasibility (with k paths that may be empty, some seeds are infeasible: None everywhere)
    assert (vals[0] is None) == (vals[1] is None) == (vals[2] is None), (seed, vals)
    # float weights: equal up to the solver tolerance (pytest >= 9.2 rejects approx(None))
    if vals[0] is not None:
        assert vals[1] == pytest.approx(vals[0], rel=1e-6, abs=1e-5) and vals[2] == pytest.approx(vals[0], rel=1e-6, abs=1e-5), (seed, vals)
    m = fp.kMinPathError(G, flow_attr="flow", k=k, solution_weights_superset=weights, optimization_options=ON,
                         solver_options=_so(solver))
    m.solve()
    assert _families(m) == {"slacks"}


@pytest.mark.parametrize("seed", range(6))
def test_pfc_kmpe_path_length_factors(seed):
    G, _ = planted_dag(400 + seed, noise=True)
    for i, (u, v) in enumerate(sorted(G.edges())):
        G.edges[u, v]["length"] = 1 + (i + seed) % 3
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
    vals = _optima(lambda o: fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=float, optimization_options={**o, "allow_empty_paths": True},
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
@pytest.mark.parametrize("extra", [{}, {"optimize_with_safe_sequences": False}])
def test_pfc_families_cyclic(seed, model, solver, extra):
    exact = model in ("kfdc", "mfdc")
    G, subset = planted_cyclic(600 + seed, noise=not exact)
    k = 3 if model != "mfdc" else None
    constraints = [subset] if seed % 2 == 0 else []
    build, families = CYCLIC_MODELS[model]
    vals = _optima(lambda o: build(G, k, constraints, {**extra, **o}, _so(solver)), families)
    assert vals[0] == vals[1] == vals[2], (seed, model, solver, extra, vals)


def test_pfc_walk_multiplicities_are_conserved():
    # One walk going around a cycle 3 times: the products of the cycle edges are 3 * w, those of the other edges w.
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 5), ("a", "b", 15), ("b", "a", 10), ("b", "t", 5)]:
        G.add_edge(u, v, flow=f)
    for solver in SOLVERS:
        for cls in (fp.kFlowDecompCycles, fp.kMinPathErrorCycles, fp.kLeastAbsErrorsCycles):
            m = cls(G, flow_attr="flow", k=1, optimization_options={**ON, "optimize_with_safe_sequences": False},
                    solver_options=_so(solver))
            m.solve()
            assert m.is_solved() and m.is_valid_solution()
            if cls is not fp.kFlowDecompCycles:
                assert round(m.get_objective_value(), 6) == 0
            assert "optimize_with_product_flow_conservation" in m.solve_statistics["optimizations_applied"]


def test_pfc_walk_auxiliary_products_bound():
    # The ignored edge (g, h) is used 4 times by the only walk (s h a g h a g h b g h b g h t), so its auxiliary product
    # is 4 * 5 = 20, more than the bound 10 of the walk weight: the auxiliary products of the walks are bounded by the
    # weight bound times the multiplicity bound of the edge (with the weight bound alone, kFlowDecompCycles would be
    # infeasible).
    G = nx.DiGraph()
    for u, v, f in [("s", "h", 5), ("h", "a", 10), ("a", "g", 0), ("h", "b", 10), ("b", "g", 0), ("g", "h", 0), ("h", "t", 5)]:
        G.add_edge(u, v, flow=f)
    ignored = [("a", "g"), ("b", "g"), ("g", "h")]
    for solver in SOLVERS:
        for cls in (fp.kFlowDecompCycles, fp.kLeastAbsErrorsCycles, fp.kMinPathErrorCycles):
            for extra in [{}, {"optimize_with_safe_sequences": False}]:
                vals = []
                for opts in [OFF, ON]:
                    m = cls(G, flow_attr="flow", k=1, elements_to_ignore=ignored, optimization_options={**extra, **opts},
                            solver_options=_so(solver))
                    vals.append(objective(m))
                assert vals[0] is not None and vals[0] == vals[1], (solver, cls.__name__, extra, vals)


def test_pfc_families_option_validation():
    G, _ = planted_dag(1, noise=True)
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(G, flow_attr="flow", k=2, optimization_options={**ON, "product_flow_conservation_families": "weights"})
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(G, flow_attr="flow", k=2, optimization_options={"optimize_with_product_flow_conservation": "yes"})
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


def test_pfc_options_are_registered():
    from flowpaths.utils import optimizationoptions
    assert {"optimize_with_product_flow_conservation", "product_flow_conservation_families"} <= optimizationoptions.OPTIMIZATION_OPTIONS


# ---------------------------------------------------------------------------------------------- the default rule
def _applied(model):
    model.solve()
    assert model.is_solved()
    return "optimize_with_product_flow_conservation" in model.solve_statistics["optimizations_applied"]


def _node_flows(G):
    H = G.copy()
    for v in H.nodes():
        H.nodes[v]["flow"] = max(sum(H.edges[e]["flow"] for e in H.in_edges(v)), sum(H.edges[e]["flow"] for e in H.out_edges(v)))
    return H


@pytest.mark.parametrize("solver", SOLVERS)
def test_pfc_default_rule(solver):
    so = _so(solver)
    G, _ = planted_dag(7, noise=True)
    E, _ = planted_dag(8, noise=False)
    C, _ = planted_cyclic(601, noise=True)
    CE, _ = planted_cyclic(600, noise=False)
    default_on = [
        fp.kLeastAbsErrors(G, flow_attr="flow", k=2, weight_type=float, solver_options=so),
        fp.kLeastSquares(G, flow_attr="flow", k=2, weight_type=float, solver_options=so),
        fp.kLeastAbsErrorsCycles(C, flow_attr="flow", k=2, weight_type=float, solver_options=so),
        fp.kLeastSquaresCycles(C, flow_attr="flow", k=2, weight_type=float, solver_options=so),
    ]
    default_off = [
        fp.kFlowDecomp(E, flow_attr="flow", k=4, optimization_options={"optimize_with_greedy": False}, solver_options=so),
        fp.kFlowDecompCycles(CE, flow_attr="flow", k=3, solver_options=so),
        fp.kMinPathErrorCycles(C, flow_attr="flow", k=4, solver_options=so),
        fp.kMinDiscordantNodes(_node_flows(G), flow_attr="flow", k=2, weight_type=int, solver_options=so),
        fp.kMinDiscordantNodesCycles(_node_flows(C), flow_attr="flow", k=2, weight_type=int, solver_options=so),
    ]
    for m in default_on:
        assert m.optimize_with_product_flow_conservation is None
        assert _applied(m), type(m).__name__
        assert m.solve_statistics["product_flow_conservation"].startswith("default: ")
    for m in default_off:
        assert not _applied(m), type(m).__name__
        assert m.solve_statistics["product_flow_conservation"].startswith("default: ")
    # MinFlowDecomp(Cycles): the kFlowDecomp(Cycles) models it solves keep it off
    for m in [fp.MinFlowDecomp(E, flow_attr="flow", optimization_options={"optimize_with_greedy": False}, solver_options=so),
              fp.MinFlowDecompCycles(CE, flow_attr="flow", solver_options=so)]:
        m.solve()
        assert m.is_solved()
        assert "optimize_with_product_flow_conservation" not in m.solve_statistics.get("optimizations_applied", set())
    # A given value always overrides the default
    assert not _applied(fp.kLeastAbsErrors(G, flow_attr="flow", k=2, optimization_options=OFF, solver_options=so))
    assert not _applied(fp.kLeastSquaresCycles(C, flow_attr="flow", k=2, optimization_options=OFF, solver_options=so))
    assert _applied(fp.kFlowDecompCycles(CE, flow_attr="flow", k=3, optimization_options=ON, solver_options=so))
    assert _applied(fp.kMinDiscordantNodes(_node_flows(G), flow_attr="flow", k=2, weight_type=int, optimization_options=ON, solver_options=so))
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, weight_type=float, optimization_options=ON, solver_options=so)
    assert _applied(m) and m.solve_statistics["product_flow_conservation"] == "given: on"


@pytest.mark.parametrize("solver", SOLVERS)
def test_pfc_default_rule_kmpe_k_greater_than_width(solver, monkeypatch):
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")  # (in the mode "auto", always on with Gurobi)
    # kMinPathError: on only if k > width, the width of the edges with non-zero flow that are not ignored
    so = _so(solver)
    for seed in range(4):
        G, _ = planted_dag(800 + seed, noise=True)
        stG = fp.stDAG(G)
        width = stG.get_width(edges_to_ignore=list(stG.source_sink_edges | stG.get_zero_flow_edges("flow")))
        for k, expected in [(width, False), (width + 1, True)]:
            m = fp.kMinPathError(G, flow_attr="flow", k=k, solver_options=so)
            assert _applied(m) == expected, (seed, k, width, m.solve_statistics["product_flow_conservation"])
            assert m.solve_statistics["product_flow_conservation"] == \
                f"default: kMinPathError: k = {k} {'>' if expected else '<='} width = {width}"
            if expected:
                assert _families(m) == {"weights", "slacks"}
        # k = None: k is the width (with the subpath constraints, none here), so off
        assert not _applied(fp.kMinPathError(G, flow_attr="flow", k=None, solver_options=so))
        # a given value overrides the rule
        assert _applied(fp.kMinPathError(G, flow_attr="flow", k=width, optimization_options=ON, solver_options=so))
        assert not _applied(fp.kMinPathError(G, flow_attr="flow", k=width + 1, optimization_options=OFF, solver_options=so))


def _row_names(model):
    if model.solver.external_solver == "highs":
        return set(model.solver.solver.getLp().row_names_)
    model.solver.solver.update()
    return {c.ConstrName for c in model.solver.solver.getConstrs()}


@pytest.mark.parametrize("solver", SOLVERS)
def test_pfc_rows(solver):
    # The rows of every family: one per internal node and layer, and one for the edges out of the source per layer
    G, _ = planted_dag(3, noise=True)
    C, _ = planted_cyclic(602, noise=True)
    for m, families in [(fp.kMinPathError(G, flow_attr="flow", weight_type=float, k=3, optimization_options=ON, solver_options=_so(solver)), ["weights", "slacks"]),
                        (fp.kLeastAbsErrors(G, flow_attr="flow", weight_type=float, k=2, optimization_options=ON, solver_options=_so(solver)), ["weights"]),
                        (fp.kMinPathErrorCycles(C, flow_attr="flow", weight_type=float, k=2, optimization_options=ON, solver_options=_so(solver)), ["weights", "slacks"])]:
        m.solve()
        names = _row_names(m)
        for fam in families:
            for i in range(m.k):
                assert f"pfc_{fam}_src_i={i}" in names, (type(m).__name__, fam, i)
                for v in m.G_model.nodes():
                    if v not in (m.G_model.source, m.G_model.sink):
                        assert f"pfc_{fam}_v={v}_i={i}" in names, (type(m).__name__, fam, v, i)
        m = type(m)(G if not isinstance(m, fp.kMinPathErrorCycles) else C, flow_attr="flow", weight_type=float, k=2, optimization_options=OFF,
                    solver_options=_so(solver))
        m.solve()
        assert not any(n.startswith("pfc_") for n in _row_names(m))

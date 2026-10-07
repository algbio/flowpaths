"""
Tests of the partially used subpath constraints (`subpath_constraints_used`, `subpath_constraints_used_length`,
flowpaths/utils/subpathused.py, notes/40; Bedaux's "p-used" and "p-used-by-length").

- exactness by brute force on tiny DAGs (kLeastAbsErrors with integer weights: every multiset of k s-t paths and every
  weight vector), by number and by length, with chimeric (uncoverable) and gapped constraints;
- the subset oracle: the optimum equals the best all-used optimum over the subsets of constraints meeting the
  requirement (kMinPathError, kLeastSquares, MinPathCover, kPathCover, MinFlowDecomp, kFlowDecomp);
- p = 1 (and a requirement that no constraint can miss) gives the default model;
- every optimization on and off gives the same optimum (both solvers), the auto mode included;
- the soundness gates (safe lists, trusted edges, lower bounds, minimum-flow covers, component split, constraint-flow
  check) and E60 (the R_agg restricted master with constraints that R_agg does not contain).
"""
import itertools
import math
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import subpathused

try:
    import gurobipy  # noqa: F401
    gurobipy.Model().dispose()
    SOLVERS = ["highs", "gurobi"]
except Exception:  # pragma: no cover
    SOLVERS = ["highs"]


def _so(solver, time_limit=60):
    return {"external_solver": solver, "threads": 1, "time_limit": time_limit}


# ------------------------------------------------------------------------------------------------ instances
def random_instance(seed, n_layers=4, width=2, max_flow=5, n_constraints=5, conserving=False, chimeric_rate=0.25):
    """A small layered DAG (edge flows, edge lengths), and constraints: subpaths of random s-t paths (contiguous or with
    a gap) and chimeric pairs of edges that no path contains."""
    rng = random.Random(seed)
    G = nx.DiGraph()
    layers = [["s"]] + [[f"v{i}_{j}" for j in range(rng.randint(1, width))] for i in range(n_layers)] + [["t"]]
    for a, b in zip(layers[:-1], layers[1:]):
        for u in a:
            for v in b:
                if rng.random() < 0.7 or len(b) == 1:
                    G.add_edge(u, v)
        for v in b:
            if G.in_degree(v) == 0:
                G.add_edge(rng.choice(a), v)
        for u in a:
            if G.out_degree(u) == 0:
                G.add_edge(u, rng.choice(b))
    paths = _source_sink_paths(G)
    true_paths = paths
    if conserving:
        for e in G.edges():
            G.edges[e]["flow"] = 0
        true_paths = rng.sample(paths, min(len(paths), rng.randint(2, 3)))
        for P in true_paths:
            w = rng.randint(1, max_flow)
            for e in zip(P[:-1], P[1:]):
                G.edges[e]["flow"] += w
    else:
        for e in G.edges():
            G.edges[e]["flow"] = rng.randint(0, max_flow)
    for e in G.edges():
        G.edges[e]["length"] = rng.randint(1, 4)
    edge_paths = [list(zip(P[:-1], P[1:])) for P in paths]
    true_edge_paths = [list(zip(P[:-1], P[1:])) for P in true_paths]
    constraints = []
    while len(constraints) < n_constraints:
        r = rng.random()
        P = rng.choice(true_edge_paths)
        if r < 0.75 - chimeric_rate and len(P) >= 2:
            i = rng.randrange(len(P) - 1)
            constraints.append(P[i:i + rng.randint(2, min(3, len(P) - i))])
        elif r < 1 - chimeric_rate and len(P) >= 3:
            i = rng.randrange(len(P) - 2)
            constraints.append([P[i], P[i + 2]])  # a gap
        else:
            # chimeric: two edges that are on no common path (if any)
            edges = list(G.edges())
            for _ in range(20):
                a, b = rng.sample(edges, 2)
                if not any(a in Q and b in Q for Q in edge_paths):
                    constraints.append(sorted([a, b], key=lambda e: list(nx.topological_sort(G)).index(e[0])))
                    break
            else:
                constraints.append([rng.choice(P)])
    return G, constraints, paths


def _requirement(G, constraints, used, used_length):
    weights = subpathused.constraint_weights(G, constraints, "length", by_length=used_length is not None)
    return weights, subpathused.requirement(weights, used, used_length)[0]


def _feasible_subsets(G, constraints, used, used_length):
    """The minimal subsets of constraints meeting the requirement (enough: the all-used optimum is monotone)."""
    weights, required = _requirement(G, constraints, used, used_length)
    tol = 1e-9 * max(1.0, sum(weights))
    result = []
    n = len(constraints)
    for size in range(0, n + 1):
        for S in itertools.combinations(range(n), size):
            if sum(weights[j] for j in S) >= required - tol:
                if not any(set(T) <= set(S) for T in result):
                    result.append(S)
    return result


def _source_sink_paths(G):
    """The paths from a source (in-degree 0) to a sink (out-degree 0): the s-t paths of the stDAG of G."""
    sources = [v for v in G if G.in_degree(v) == 0]
    sinks = [v for v in G if G.out_degree(v) == 0]
    return [P for a in sources for b in sinks for P in (nx.all_simple_paths(G, a, b) if a != b else [[a]])]


def brute_klae(G, k, constraints, used=1.0, used_length=None, max_weight=None):
    """kLeastAbsErrors with integer weights by brute force: every multiset of k s-t paths and every weight vector in
    0..max flow; a constraint is used if a path of weight >= 1 contains all its edges."""
    paths = [list(zip(P[:-1], P[1:])) for P in _source_sink_paths(G)]
    flows = {e: G.edges[e]["flow"] for e in G.edges()}
    W = max(flows.values()) if max_weight is None else max_weight
    weights_c, required = _requirement(G, constraints, used, used_length)
    tol = 1e-9 * max(1.0, sum(weights_c))
    best = None
    for combo in itertools.combinations_with_replacement(range(len(paths)), k):
        sets = [set(paths[i]) for i in combo]
        for w in itertools.product(range(W + 1), repeat=k):
            reached = 0.0
            for j, R in enumerate(constraints):
                if any(w[i] >= 1 and all(e in sets[i] for e in R) for i in range(k)):
                    reached += weights_c[j]
            if reached < required - tol:
                continue
            obj = sum(abs(f - sum(w[i] for i in range(k) if e in sets[i])) for e, f in flows.items())
            if best is None or obj < best:
                best = obj
    return best


def _klae(G, k, constraints, solver, used=1.0, used_length=None, options=None, **kw):
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, subpath_constraints=constraints,
                           subpath_constraints_used=used, subpath_constraints_used_length=used_length,
                           length_attr="length", optimization_options=options, solver_options=_so(solver), **kw)
    m.solve()
    return m


# Every optimization option (on, alone or in groups) that could interact with the constraints
LEX = {"safe_lists_selection": "incompatible_lex"}
CONFIGS = {
    "defaults": {},
    "auto": {"mode": "auto"},
    "no_safety": {"optimize_with_safe_sequences": False, "optimize_with_safe_zero_edges": False,
                  "optimize_with_subpath_constraints_as_safe_sequences": False},
    "safe_paths": {"optimize_with_safe_paths": True, "optimize_with_safe_sequences": False},
    "safety_as_constraints": {"optimize_with_safety_as_subpath_constraints": True},
    "lex": dict(LEX),
    "largest_antichain": {"safe_lists_selection": "largest_antichain"},
    "incompatible_weight": {"safe_lists_selection": "incompatible_weight"},
    "symmetry": {"optimize_with_symmetry_breaking_lexicographic_paths": True},
    "weight_order": {"optimize_with_symmetry_breaking_weight_order": True},
    "cut_order": {"optimize_with_symmetry_breaking_cut_order": True},
    "lp_tightening": {"optimize_with_lp_tightening_constraints": True},
    "unitigs": {"optimize_with_unitig_contraction": True},
    "y_to_v": {"optimize_with_y_to_v_contraction": True},
    "no_tight_bounds": {"optimize_with_tight_weight_bounds": False},
    "gap_filling": {"optimize_with_constraint_gap_filling": True},
    "pfc": {"optimize_with_product_flow_conservation": True},
    "r_agg": {"optimize_with_given_weights_safety": True},
    "r_agg_deferred": {"optimize_with_given_weights_safety": True, "given_weights_safety_deferral_time": 0.01},
    "producers": {"optimize_with_k_cover_safety": True, "optimize_with_safe_lists_extension": True,
                  "optimize_with_cover_safety": True},
    "propagation": {**LEX, "optimize_with_coverage_propagation": True, "optimize_with_private_edge_bounds": True},
    "c134": {**LEX, "optimize_with_disaggregated_subpath_constraints": True, "optimize_with_subpath_witness_pruning": True,
             "optimize_with_partial_coverage_mandatory_edges": True, "optimize_with_coverage_propagation": True},
    "witnesses": {**LEX, "optimize_with_coverage_propagation": True, "optimize_with_safety_items_as_witnesses": True,
                  "optimize_with_witness_order_symmetry_breaking": True,
                  "optimize_with_disaggregated_subpath_constraints": True},
    "objective_bound_off": {"optimize_with_objective_bound_trusted_edges": False},
    "trusted_sequences": {"optimize_with_objective_bound_trusted_sequences": True},
    "incumbent_U": {"objective_bound_incumbent_time": 0.05},
    "mip_start": {"optimize_with_heuristic_mip_start": True, "optimize_with_anchored_heuristic_start": True,
                  "optimize_with_cover_weights": True},
    "restarts": {"optimize_with_safety_restarts": True, "safety_restarts_phase_time": 0.05},
    "component": {"optimize_with_component_split": True, "optimize_with_component_dp": True},
    "binary_used": {"subpath_constraints_used_binary": True},
    "no_forcing": {"optimize_with_forced_used_constraints": False},
    "clique": {"optimize_with_constraint_clique_cuts": True},
    "tightened": {"optimize_with_constraint_clique_cuts": True, "optimize_with_disaggregated_subpath_constraints": True,
                  "optimize_with_symmetry_breaking_weight_order": True},
    "everything": {**LEX, "optimize_with_unitig_contraction": True, "optimize_with_constraint_gap_filling": True,
                   "optimize_with_product_flow_conservation": True, "optimize_with_given_weights_safety": True,
                   "optimize_with_k_cover_safety": True, "optimize_with_safe_lists_extension": True,
                   "optimize_with_cover_safety": True, "optimize_with_coverage_propagation": True,
                   "optimize_with_disaggregated_subpath_constraints": True,
                   "optimize_with_subpath_witness_pruning": True,
                   "optimize_with_objective_bound_trusted_sequences": True, "optimize_with_heuristic_mip_start": True,
                   "optimize_with_component_split": True, "optimize_with_component_dp": True},
}

CASES = [(seed, k, used, used_length) for seed in range(10) for (k, used, used_length) in
         [(2, 0.6, None), (3, 0.5, None), (2, 1.0, 0.6)]]
# Flows made of a few weighted paths, constraints on them, and some chimeric ones
CASES_CONSERVING = [(seed, k, used, used_length) for seed in range(100, 108) for (k, used, used_length) in
                    [(2, 0.6, None), (3, 0.8, None), (3, 1.0, 0.7)]]


def _instance(seed):
    if seed >= 100:
        return random_instance(seed, conserving=True, n_constraints=6, max_flow=4, n_layers=5, chimeric_rate=0.15)
    return random_instance(seed)


# ------------------------------------------------------------------------------------------------ brute force
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed,k,used,used_length", CASES + CASES_CONSERVING)
def test_klae_brute_force(solver, seed, k, used, used_length):
    G, cons, _ = _instance(seed)
    ref = brute_klae(G, k, cons, used, used_length)
    m = _klae(G, k, cons, solver, used, used_length)
    if ref is None:
        assert not m.is_solved()
        return
    assert m.is_solved()
    assert m.get_objective_value() == pytest.approx(ref)
    assert m.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("config", sorted(CONFIGS))
def test_klae_every_optimization_same_optimum(solver, config):
    for seed, k, used, used_length in CASES[::2] + CASES_CONSERVING[::2]:
        G, cons, _ = _instance(seed)
        ref = brute_klae(G, k, cons, used, used_length)
        m = _klae(G, k, cons, solver, used, used_length, options=dict(CONFIGS[config]))
        if ref is None:
            assert not m.is_solved(), (seed, config)
            continue
        assert m.is_solved(), (seed, config)
        assert m.get_objective_value() == pytest.approx(ref), (seed, k, used, used_length, config)
        assert m.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(8))
def test_p_equal_1_is_all_used(solver, seed):
    G, cons, _ = random_instance(seed)
    for k in (2, 3):
        a = _klae(G, k, cons, solver)
        b = _klae(G, k, cons, solver, used=1.0)
        c = _klae(G, k, cons, solver, used=1.0, used_length=1.0)
        assert a.is_solved() == b.is_solved() == c.is_solved()
        assert not subpathused.is_relaxed(b) and not subpathused.is_relaxed(c)
        if a.is_solved():
            assert a.get_objective_value() == pytest.approx(b.get_objective_value())
            assert a.get_objective_value() == pytest.approx(c.get_objective_value())
            assert a.solve_statistics["optimizations_applied"] == b.solve_statistics["optimizations_applied"]


def test_requirement_that_no_constraint_can_miss_is_all_used():
    # ceil(0.95 * 10) = 10: every constraint must be used, the default model
    assert subpathused.requirement([1.0] * 10, 0.95) == (10.0, False)
    assert subpathused.requirement([1.0] * 10, 0.9) == (9.0, True)
    # by length: leaving out the lightest (1 of 10) misses 0.95
    req, relaxed = subpathused.requirement([1.0] + [9.0] * 1, None if False else 1.0, 0.95)
    assert not relaxed
    req, relaxed = subpathused.requirement([1.0, 99.0], 1.0, 0.95)
    assert relaxed and req == pytest.approx(95.0)


# ------------------------------------------------------------------------------------------------ subset oracle
def _subset_oracle(make, G, cons, used, used_length, objective):
    """The best all-used optimum over the minimal subsets meeting the requirement (None if every one is infeasible)."""
    best = None
    for S in _feasible_subsets(G, cons, used, used_length):
        m = make([cons[j] for j in S])
        m.solve()
        if m.is_solved():
            v = objective(m)
            best = v if best is None else min(best, v)
    return best


MODEL_MAKERS = {
    "kmpe": lambda G, k, cons, solver, opts, **u: fp.kMinPathError(
        G, flow_attr="flow", k=k, weight_type=int, subpath_constraints=cons, length_attr="length",
        optimization_options=opts, solver_options=_so(solver), **u),
    "kls": lambda G, k, cons, solver, opts, **u: fp.kLeastSquares(
        G, flow_attr="flow", k=k, weight_type=int, subpath_constraints=cons, length_attr="length",
        optimization_options=opts, solver_options=_so(solver), **u),
    "klae_float": lambda G, k, cons, solver, opts, **u: fp.kLeastAbsErrors(
        G, flow_attr="flow", k=k, weight_type=float, subpath_constraints=cons, length_attr="length",
        optimization_options=opts, solver_options=_so(solver), **u),
}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("model", sorted(MODEL_MAKERS))
@pytest.mark.parametrize("config", ["defaults", "auto", "everything"])
def test_error_models_subset_oracle(solver, model, config):
    make = MODEL_MAKERS[model]
    for seed, k, used, used_length in CASES[:12]:
        G, cons, _ = random_instance(seed)
        ref = _subset_oracle(lambda S: make(G, k, S, solver, {}), G, cons, used, used_length,
                             lambda m: m.get_objective_value())
        m = make(G, k, cons, solver, dict(CONFIGS[config]), subpath_constraints_used=used,
                 subpath_constraints_used_length=used_length)
        m.solve()
        if ref is None:
            assert not m.is_solved(), (model, seed)
            continue
        assert m.is_solved(), (model, seed, config)
        assert m.get_objective_value() == pytest.approx(ref, rel=1e-6, abs=1e-5), (model, seed, k, used, config)
        assert m.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("config", ["defaults", "auto", "mfc", "no_speedups"])
def test_min_path_cover_subset_oracle(solver, config):
    opts = {"defaults": {}, "auto": {"mode": "auto"},
            "mfc": {"optimize_with_min_flow_cover": True, "use_safe_lists_lowerbound": True,
                    "optimize_with_constraint_gap_filling": True},
            "no_speedups": {"optimize_with_used_constraints_cover_bound": False,
                            "optimize_with_forced_used_constraints": False}}[config]
    for seed, _, used, used_length in CASES:
        G, cons, _ = random_instance(seed, n_constraints=6)
        ref = _subset_oracle(lambda S: fp.MinPathCover(G, subpath_constraints=S, solver_options=_so(solver)),
                             G, cons, used, used_length, lambda m: m.get_objective_value())
        m = fp.MinPathCover(G, subpath_constraints=cons, subpath_constraints_used=used,
                            subpath_constraints_used_length=used_length, length_attr="length",
                            optimization_options=dict(opts), solver_options=_so(solver))
        m.solve()
        if ref is None:
            assert not m.is_solved()
            continue
        assert m.is_solved()
        assert m.get_objective_value() == ref, (seed, used, used_length, config)
        assert m.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS)
def test_kpathcover_unused_constraint_edges_are_covered(solver):
    # With full coverage, kPathCover skips the cover rows of the constraint edges (covered by the constraints); with a
    # constraint that may be left out its edges must still be covered
    G = nx.DiGraph()
    G.add_edges_from([("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")])
    cons = [[("s", "a"), ("a", "t")], [("s", "b"), ("b", "t")]]
    for k in (2, 3):
        for opts in ({}, {"optimize_with_unitig_contraction": True}, {"mode": "auto"}):
            m = fp.kPathCover(G, k=k, subpath_constraints=cons, subpath_constraints_used=0.5, optimization_options=opts,
                              solver_options=_so(solver))
            m.solve()
            assert m.is_solved() and m.is_valid_solution()
            used_edges = {e for P in m.get_solution()["paths"] for e in zip(P[:-1], P[1:])}
            assert set(G.edges()) <= used_edges


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("config", ["defaults", "auto", "bounds", "no_forcing"])
def test_min_flow_decomp_subset_oracle(solver, config):
    opts = {"defaults": {}, "auto": {"mode": "auto"}, "no_forcing": {"optimize_with_forced_used_constraints": False},
            "bounds": {"use_constrained_width_lowerbound": True, "use_safe_lists_lowerbound": True,
                       "safe_lists_lowerbound_first": True, "check_constraint_flow_feasibility": True,
                       "optimize_with_fdsc_safe_paths": True, "optimize_with_fdsc_heuristic": True,
                       "use_subgraph_scanning_lowerbound": True, "optimize_with_given_weights": True,
                       "optimize_with_restricted_weights_probe": True, "optimize_with_component_split": True,
                       "optimize_with_coverage_propagation": True, **LEX}}[config]
    checked = 0
    for seed in range(14):
        G, cons, _ = random_instance(seed, conserving=True, n_constraints=4)
        for used, used_length in ((0.5, None), (1.0, 0.5)):
            ref = _subset_oracle(lambda S: fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=S,
                                                             solver_options=_so(solver)),
                                 G, cons, used, used_length, lambda m: m.get_objective_value())
            m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=cons,
                                 subpath_constraints_used=used, subpath_constraints_used_length=used_length,
                                 length_attr="length", optimization_options=dict(opts), solver_options=_so(solver))
            m.solve()
            if ref is None:
                assert not m.is_solved()
                continue
            checked += 1
            assert m.is_solved(), (seed, used, config)
            assert m.get_objective_value() == ref, (seed, used, used_length, config)
            assert m.is_valid_solution()
    assert checked > 10


# ------------------------------------------------------------------------------------------------ node-weighted, NPO
def _node_instance(seed):
    rng = random.Random(seed)
    G = nx.DiGraph()
    n = 9
    for v in range(n):
        G.add_node(f"n{v}", flow=rng.randint(1, 8), length=rng.randint(1, 30))
    for u in range(n):
        for v in range(u + 1, min(n, u + 4)):
            if rng.random() < 0.5:
                G.add_edge(f"n{u}", f"n{v}")
    for v in range(n - 1):
        if G.out_degree(f"n{v}") == 0:
            G.add_edge(f"n{v}", f"n{v + 1}")
    paths = []
    sources = [v for v in G if G.in_degree(v) == 0]
    sinks = [v for v in G if G.out_degree(v) == 0]
    for s in sources:
        for t in sinks:
            paths += list(nx.all_simple_paths(G, s, t))
    cons = []
    for _ in range(5):
        P = rng.choice(paths)
        i = rng.randrange(len(P))
        cons.append(P[i:i + rng.randint(2, 3)] if i < len(P) - 1 else [P[i]])
    # a chimeric node pair
    cons.append([sources[0], sinks[-1]] if not nx.has_path(G, sources[0], sinks[-1]) else [f"n{n - 1}", f"n0"][::-1])
    cons = [c for c in cons if all(nx.has_path(G, a, b) for a, b in zip(c[:-1], c[1:]))]
    return G, cons


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(6))
def test_node_weighted_by_length(solver, seed):
    G, cons = _node_instance(seed)
    so = _so(solver)
    lengths = [sum(G.nodes[v]["length"] for v in c) for c in cons]
    for used_length in (0.5, 0.8):
        best = None
        total = sum(lengths)
        for size in range(len(cons) + 1):
            for S in itertools.combinations(range(len(cons)), size):
                if sum(lengths[j] for j in S) < used_length * total - 1e-9:
                    continue
                ref = fp.kLeastAbsErrors(G, flow_attr="flow", flow_attr_origin="node", k=2, weight_type=int,
                                         subpath_constraints=[cons[j] for j in S], solver_options=so)
                ref.solve()
                if ref.is_solved():
                    best = ref.get_objective_value() if best is None else min(best, ref.get_objective_value())
        for opts in ({}, {"mode": "auto"}):
            m = fp.kLeastAbsErrors(G, flow_attr="flow", flow_attr_origin="node", k=2, weight_type=int,
                                   subpath_constraints=cons, subpath_constraints_used_length=used_length,
                                   length_attr="length", optimization_options=opts, solver_options=so)
            m.solve()
            assert m.is_solved() == (best is not None)
            if best is not None:
                assert m.get_objective_value() == pytest.approx(best), (seed, used_length, opts)
                assert m.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(5))
def test_min_path_cover_node_by_length(solver, seed):
    G, cons = _node_instance(seed)
    lengths = [sum(G.nodes[v]["length"] for v in c) for c in cons]
    total = sum(lengths)
    best = None
    for size in range(len(cons) + 1):
        for S in itertools.combinations(range(len(cons)), size):
            if sum(lengths[j] for j in S) < 0.7 * total - 1e-9:
                continue
            ref = fp.MinPathCover(G, cover_type="node", subpath_constraints=[cons[j] for j in S], solver_options=_so(solver))
            ref.solve()
            best = ref.get_objective_value() if best is None else min(best, ref.get_objective_value())
    m = fp.MinPathCover(G, cover_type="node", subpath_constraints=cons, subpath_constraints_used_length=0.7,
                        length_attr="length", solver_options=_so(solver))
    m.solve()
    assert m.get_objective_value() == best


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(5))
def test_numpaths_optimization_passes_the_options(solver, seed):
    G, cons, _ = random_instance(seed)
    for opts in ({}, {"mode": "auto"}):
        npo = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, stop_on_delta_rel=0.3, min_num_paths=1,
                                      max_num_paths=4, G=G, flow_attr="flow", weight_type=int, subpath_constraints=cons,
                                      subpath_constraints_used=0.6, length_attr="length", optimization_options=opts,
                                      solver_options=_so(solver))
        npo.solve()
        if not npo.is_solved():
            assert all(brute_klae(G, k, cons, 0.6) is None for k in range(1, 5))
            continue
        k = len(npo.get_solution(remove_empty_paths=False)["paths"])
        ref = brute_klae(G, k, cons, 0.6)
        assert npo.get_objective_value() == pytest.approx(ref)


# ------------------------------------------------------------------------------------------------ soundness gates
def test_gates_constraints_not_safe():
    G, cons, _ = random_instance(3)
    m = _klae(G, 3, cons, "highs", used=0.5, options={"safe_lists_selection": "incompatible_lex",
                                                       "optimize_with_objective_bound_trusted_edges": False})
    assert subpathused.is_relaxed(m)
    assert "optimize_with_subpath_constraints_as_safe_sequences" not in m.solve_statistics["optimizations_applied"]
    # the constraint edges are not trusted (no trusted edges at all here)
    assert len(m.optimization_options["trusted_edges_for_safety"]) == 0
    assert m.get_lowerbound_k() == 1
    a = _klae(G, 3, cons, "highs")
    assert len(a.optimization_options["trusted_edges_for_safety"]) > 0


@pytest.mark.parametrize("solver", SOLVERS)
def test_min_path_cover_unused_constraint_edges_need_cover_rows(solver):
    # Both constraints together cover every edge; with one of them optional its edges still need a path (2, not 1)
    G = nx.DiGraph()
    G.add_edges_from([("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")])
    cons = [[("s", "a"), ("a", "t")], [("s", "b"), ("b", "t")]]
    for opts in ({}, {"mode": "auto"}, {"optimize_with_unitig_contraction": True}):
        m = fp.MinPathCover(G, subpath_constraints=cons, subpath_constraints_used=0.5, optimization_options=opts,
                            solver_options=_so(solver))
        m.solve()
        assert m.get_objective_value() == 2 and m.is_valid_solution()
        k1 = fp.kPathCover(G, k=1, subpath_constraints=cons, subpath_constraints_used=0.5, optimization_options=opts,
                           solver_options=_so(solver))
        k1.solve()
        assert not k1.is_solved()


def _two_components():
    # Two disjoint copies of a two-path graph; the constraints of the second copy are chimeric
    G = nx.DiGraph()
    for c in ("x", "y"):
        for u, v, f in [("s", "a", 3), ("s", "b", 2), ("a", "m", 3), ("b", "m", 2), ("m", "c", 3), ("m", "d", 2),
                        ("c", "t", 3), ("d", "t", 2)]:
            G.add_edge(c + u, c + v, flow=f)
    cons = [[("xa", "xm"), ("xm", "xc")], [("xb", "xm"), ("xm", "xd")],
            [("ya", "ym"), ("ym", "yd")], [("yb", "ym"), ("ym", "yc")]]
    return G, cons


@pytest.mark.parametrize("solver", SOLVERS)
def test_component_split_is_not_applied(solver):
    # p = 0.5: the two good constraints of the first copy suffice; per component the second copy would need one of
    # its chimeric constraints
    G, cons = _two_components()
    for opts in ({"optimize_with_component_split": True}, {"optimize_with_component_dp": True}, {"mode": "auto"}):
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=4, weight_type=int, subpath_constraints=cons,
                               subpath_constraints_used=0.5, optimization_options=opts, solver_options=_so(solver))
        m.solve()
        assert m.is_solved() and m.get_objective_value() == 0 and m.is_valid_solution()
        m = fp.kMinPathError(G, flow_attr="flow", k=4, weight_type=int, subpath_constraints=cons,
                             subpath_constraints_used=0.5, optimization_options=opts, solver_options=_so(solver))
        m.solve()
        assert m.is_solved() and m.get_objective_value() == 0 and m.is_valid_solution()
        mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=cons,
                               subpath_constraints_used=0.5, optimization_options=opts, solver_options=_so(solver))
        mfd.solve()
        assert mfd.get_objective_value() == 4 and mfd.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS)
def test_min_flow_decomp_subgraph_scanning(solver):
    # (tests/test_subgraph_scanning_constraints.py) the constraints force 4 paths in the first window; with p = 0.5 one
    # can be left out: 2 paths, and the subgraph scanning lower bound must not use the constraints
    G = nx.DiGraph()
    for u, v in [("s", "x1"), ("s", "y1"), ("x1", "m"), ("y1", "m"), ("m", "x2"), ("m", "y2"), ("x2", "v"), ("y2", "v")]:
        G.add_edge(u, v, flow=2)
    chain = ["v"] + [f"c{i}" for i in range(20)] + ["t"]
    for u, v in zip(chain[:-1], chain[1:]):
        G.add_edge(u, v, flow=4)
    cons = [[("x1", "m"), ("m", "y2")], [("y1", "m"), ("m", "y2")]]
    for opts in ({"use_subgraph_scanning_lowerbound": True}, {"use_subgraph_scanning_lowerbound": True, "optimize_with_greedy": False},
                 {"use_subgraph_scanning_lowerbound": True, "optimize_with_given_weights": True,
                  "use_subgraph_scanning_weights_in_given_weights_optimization": True}):
        m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=cons, subpath_constraints_used=0.5,
                             optimization_options=opts, solver_options=_so(solver))
        # (a too large lower bound would be masked by the removal of the zero-weight paths of a larger k)
        assert m._get_lowerbound_with_subgraph_scanning() == 2
        assert m.solve() and m.get_objective_value() == 2 and m.is_valid_solution()
        a = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=cons,
                             optimization_options=opts, solver_options=_so(solver))
        assert a.solve() and a.get_objective_value() == 4


def test_relaxed_feature_turns_off_rules():
    G, cons, _ = random_instance(4)
    m = fp.MinPathCover(G, subpath_constraints=cons, subpath_constraints_used=0.5, optimization_options={"mode": "auto"},
                        solver_options=_so("highs"))
    rules = {r["rule"]: r for r in m._auto_mode_report["rules"]}
    assert m._auto_mode_report["features"]["constraints_relaxed"]
    assert not rules["min_flow_cover"]["fired"] or not m._auto_mode_report["features"]["has_constraints"]
    m2 = _klae(G, 2, cons, "highs", used=0.5, options={"mode": "auto"})
    f = m2._auto_mode_report["features"]
    assert f["constraints_relaxed"] and not f["contiguous_full_constraints"]
    rules = {r["rule"]: r for r in m2._auto_mode_report["rules"]}
    assert not rules["component_split"]["fired"]


@pytest.mark.parametrize("solver", SOLVERS)
def test_min_flow_decomp_constraint_flow_check_not_applied(solver):
    # The constraint-flow check proves "no decomposition satisfies every constraint"; with a chimeric constraint the
    # all-used model is infeasible, the partially used one is not
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 2), ("s", "b", 3), ("a", "c", 2), ("b", "c", 3), ("c", "d", 4), ("c", "e", 1),
                    ("d", "t", 4), ("e", "t", 1)]:
        G.add_edge(u, v, flow=f)
    cons = [[("s", "a"), ("a", "c"), ("c", "d")], [("s", "b"), ("b", "c"), ("c", "e")],
            [("s", "a"), ("a", "c"), ("c", "e")]]
    a = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=cons, solver_options=_so(solver))
    a.solve()
    assert not a.is_solved()
    b = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=cons, subpath_constraints_used=0.6,
                         optimization_options={"mode": "auto"}, solver_options=_so(solver))
    b.solve()
    assert b.is_solved() and b.get_objective_value() == 3 and b.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(10))
def test_e60_partial_coverage_r_agg(solver, seed):
    # R_agg gets no constraints with partial coverage; its restricted master heuristic must not give an upper bound
    # violating them (E60). Same optimum with and without R_agg.
    G, cons, _ = random_instance(seed)
    for kw in ({"subpath_constraints_coverage": 0.6}, {"subpath_constraints_used": 0.5}):
        for model in ("klae", "kmpe"):
            def make(opts):
                cls = fp.kLeastAbsErrors if model == "klae" else fp.kMinPathError
                m = cls(G, flow_attr="flow", k=2, weight_type=int, subpath_constraints=cons, length_attr="length",
                        optimization_options=opts, solver_options=_so(solver), **kw)
                m.solve()
                return m
            a, b = make({}), make({"optimize_with_given_weights_safety": True})
            assert a.is_solved() == b.is_solved()
            if a.is_solved():
                assert a.get_objective_value() == pytest.approx(b.get_objective_value()), (seed, kw, model)


def test_validation():
    G, cons, _ = random_instance(0)
    with pytest.raises(ValueError):
        _klae(G, 2, cons, "highs", used=0)
    with pytest.raises(ValueError):
        _klae(G, 2, cons, "highs", used=1.5)
    with pytest.raises(ValueError):
        _klae(G, 2, cons, "highs", used=0.5, used_length=0.5)
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(G, flow_attr="flow", k=2, subpath_constraints=cons, subpath_constraints_used_length=0.5)


# ------------------------------------------------------------------------------------------------ speed-ups
def test_forced_flags():
    D = fp.stDAG(nx.DiGraph([("a", "b"), ("b", "c"), ("c", "d"), ("a", "x"), ("x", "d"), ("b", "y"), ("y", "c")]))
    cons = [[("a", "b"), ("b", "c")], [("a", "x"), ("x", "d")], [("b", "y"), ("y", "c")]]
    # every path through (b, c) uses (a, b); no path through (a, x) is forced to anything else than (x, d)
    assert subpathused.forced_flags(D, cons, {("b", "c")}) == [True, False, False]
    assert subpathused.forced_flags(D, cons, {("a", "x")}) == [False, True, False]
    assert subpathused.forced_flags(D, cons, set()) == [False, False, False]


@pytest.mark.parametrize("solver", SOLVERS)
def test_forced_constraints_become_hard(solver):
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 4), ("a", "b", 4), ("b", "t", 4), ("s", "c", 2), ("c", "d", 2), ("d", "t", 2),
                    ("a", "d", 0), ("c", "b", 0)]:
        G.add_edge(u, v, flow=f)
    # the first two are on every path through (a, b) / (c, d) (forced in a cover of all edges); the last two chimeric
    cons = [[("s", "a"), ("a", "b"), ("b", "t")], [("s", "c"), ("c", "d"), ("d", "t")],
            [("a", "b"), ("c", "d")], [("a", "d"), ("c", "b")]]
    m = fp.kPathCover(G, k=4, subpath_constraints=cons, subpath_constraints_used=0.5, solver_options=_so(solver))
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    st = m.solve_statistics
    assert st["subpath_constraints_forced"] == 2 and st.get("subpath_constraints_freed") == 2
    # kFlowDecomp: positive flow edges are used by positive-weight paths
    f = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int, subpath_constraints=cons, subpath_constraints_used=0.5,
                       optimization_options={"optimize_with_greedy": False}, solver_options=_so(solver))
    f.solve()
    assert f.is_solved() and f.is_valid_solution() and f.solve_statistics["subpath_constraints_forced"] >= 2
    # kLeastAbsErrors: the edges whose flow exceeds U
    a = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, weight_type=int, subpath_constraints=cons,
                           subpath_constraints_used=0.5, solver_options=_so(solver))
    a.solve()
    assert a.is_solved() and a.get_objective_value() == 0 and a.solve_statistics["subpath_constraints_forced"] >= 2


@pytest.mark.parametrize("solver", SOLVERS)
def test_min_path_cover_greedy_bound(solver):
    G, cons = _two_components()
    # in the second copy all four combinations: all-used needs 4 paths there
    cons = cons[:2] + [[("y" + a, "ym"), ("ym", "y" + b)] for a in "ab" for b in "cd"]
    for opts in ({}, {"mode": "auto"}):
        m = fp.MinPathCover(G, subpath_constraints=cons, subpath_constraints_used=0.5, optimization_options=opts,
                            solver_options=_so(solver))
        m.solve()
        assert m.get_objective_value() == 4 and m.is_valid_solution()
        assert m.solve_statistics.get("used_cover_bound_optimal") == 1
        a = fp.MinPathCover(G, subpath_constraints=cons, optimization_options=opts, solver_options=_so(solver))
        a.solve()
        assert a.get_objective_value() == 6


def test_incompatibility_cliques():
    # two bubbles in series: the four constraints top-top, top-bottom, bottom-top, bottom-bottom are pairwise
    # incompatible except when they agree in one bubble
    G = nx.DiGraph([("s", "a"), ("s", "b"), ("a", "m"), ("b", "m"), ("m", "c"), ("m", "d"), ("c", "t"), ("d", "t")])
    D = fp.stDAG(G)
    cons = [[("s", "a"), ("m", "c")], [("s", "a"), ("m", "d")], [("s", "b"), ("m", "c")], [("s", "b"), ("m", "d")],
            [("s", "b"), ("b", "m"), ("m", "c")]]
    cliques = subpathused.incompatibility_cliques(D, cons)
    for c in cliques:
        assert len(c) >= 3
        for a in c:
            for b in c:
                if a < b:
                    assert not any(set(cons[a]) | set(cons[b]) <= set(zip(P[:-1], P[1:]))
                                   for P in nx.all_simple_paths(D, D.source, D.sink))
    assert [0, 3, 4] in cliques or [0, 3, 2] in cliques or any({0, 3} <= set(c) for c in cliques)


def test_relaxed_defaults():
    G, cons, _ = random_instance(3)
    m = _klae(G, 3, cons, "highs", used=0.5)
    assert m.optimize_with_disaggregated_subpath_constraints and m.optimize_with_symmetry_breaking_weight_order
    m = _klae(G, 3, cons, "highs", used=0.5, options={"optimize_with_symmetry_breaking_weight_order": False})
    assert not m.optimize_with_symmetry_breaking_weight_order
    a = _klae(G, 3, cons, "highs")
    assert not a.optimize_with_disaggregated_subpath_constraints and not a.optimize_with_symmetry_breaking_weight_order

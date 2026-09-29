"""
Tests of the U-trusted sequences (budgeted flow-safe sequences; flowpaths/utils/trustedsequences.py, option
`optimize_with_objective_bound_trusted_sequences` of kLeastAbsErrors; notes/14_flow_safe_sequences.md §5):

- the proposition, by brute force on small random DAGs with noisy flows, ignored edges and error scalings: if
  exc_f(S) > U / c_min, then every solution (any number of weighted paths) avoiding S costs more than U (an LP with one
  variable per s-t path not containing S);
- the completeness fact: every U-trusted sequence lies in a positive-weight path of every solution of cost <= U;
- special cases: single edges (T(U)), conserving flows with U = 0 (the flow-safe sequences), the pivot form, the
  infinite capacity of the unobserved edges;
- the model: the optimum of kLeastAbsErrors is the same with and without the option (HiGHS, Gurobi), with the seed modes,
  subpath constraints, ignored edges, contraction and NumPathsOptimization; options and registry.
"""

import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import trustedsequences as ts
from flowpaths.utils import flowtigs
from flowpaths.research import flowsafesequences as fss

from test_contraction import random_graph

try:
    import gurobipy  # noqa: F401
    HAVE_GUROBI = True
except Exception:  # pragma: no cover
    HAVE_GUROBI = False

SO = {"external_solver": "highs", "threads": 1, "time_limit": 60}
ON = {"optimize_with_objective_bound_trusted_sequences": True}
ON_ALL = {"optimize_with_objective_bound_trusted_sequences": True, "objective_bound_trusted_sequences_seeds": "all"}


# ------------------------------------------------------------------------------------------ helpers
def noisy_graph(seed, noise=3, fraction=0.3, zero=0.05):
    """A random DAG with a conserving flow (test_contraction.random_graph), perturbed on a fraction of the edges."""
    G, paths, weights = random_graph(seed)
    rnd = random.Random(1000 + seed)
    for e in G.edges():
        r = rnd.random()
        if r < fraction:
            G.edges[e]["flow"] = max(0, G.edges[e]["flow"] + rnd.randint(-noise, noise))
        elif r < fraction + zero:
            G.edges[e]["flow"] = 0
    return G, paths, weights


def st_paths(stG):
    return [list(zip(p[:-1], p[1:])) for p in nx.all_simple_paths(stG, stG.source, stG.sink)]


def relaxed_cost(paths, allowed, flows, scaling):
    """min sum_e c_e |f_e - g_e| over the non-negative combinations of the paths with indices in `allowed`, and the weights."""
    import highspy
    from flowpaths.utils.solverwrapper import SolverWrapper
    # HiGHS' scheduler is process-wide: reset it around this direct use (see SolverWrapper._prepare_highs_scheduler)
    highspy.Highs.resetGlobalScheduler(True)
    SolverWrapper._highs_scheduler_threads = None
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    # the HiGHS scheduler is process-wide: use the thread count of the models (see SolverWrapper._prepare_highs_scheduler)
    h.setOptionValue("threads", 1)
    h.setOptionValue("primal_feasibility_tolerance", 1e-9)
    h.setOptionValue("dual_feasibility_tolerance", 1e-9)
    xs = [h.addVariable(lb=0) for _ in allowed]
    sets = [set(paths[i]) for i in allowed]
    obj = 0
    for e, fe in flows.items():
        err = h.addVariable(lb=0)
        terms = [xs[j] for j in range(len(allowed)) if e in sets[j]]
        if terms:
            g = sum(terms[1:], terms[0])
            h.addConstr(err + g >= fe)
            h.addConstr(err - g >= -fe)
        else:
            h.addConstr(err >= fe)
        obj = obj + scaling.get(e, 1.0) * err
    h.minimize(obj)
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    values = h.getSolution().col_value
    result = h.getInfo().objective_function_value, [values[j] for j in range(len(allowed))]
    highspy.Highs.resetGlobalScheduler(True)
    return result


def chains(stG, max_len):
    edges = list(stG.edges())
    reach = {v: nx.descendants(stG, v) | {v} for v in stG.nodes()}
    result = []

    def rec(seq):
        result.append(list(seq))
        if len(seq) < max_len:
            for e in edges:
                if e not in seq and e[0] in reach[seq[-1][1]]:
                    rec(seq + [e])
    for e in edges:
        rec([e])
    return result


def solve(G, k, options, solver="highs", **kwargs):
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, optimization_options=dict(options),
                           solver_options=dict(SO, external_solver=solver), **kwargs)
    m.solve()
    assert m.is_solved()
    assert m.is_valid_solution()
    return m


# ------------------------------------------------------------------------------------------ the proposition
@pytest.mark.parametrize("seed", range(40))
def test_proposition_bruteforce(seed):
    rnd = random.Random(seed)
    G, _, _ = noisy_graph(seed)
    stG = fp.stDAG(G)
    paths = st_paths(stG)
    if len(paths) > 150:
        pytest.skip("too many paths")
    ignored = {e for e in G.edges() if rnd.random() < 0.1}
    scaling = {e: (0.5 if rnd.random() < 0.15 else 1.0) for e in G.edges()}
    flows = {e: G.edges[e]["flow"] for e in G.edges() if e not in ignored}
    c = {e: scaling[e] for e in flows}
    c_min = min(c.values())
    opt, weights = relaxed_cost(paths, list(range(len(paths))), flows, c)
    H = [(paths[i], w) for i, w in enumerate(weights) if w > 1e-7]
    all_chains = chains(stG, 3)
    checked = 0
    for U in (opt, opt + 2.5):
        bs = ts.BudgetedSequences(stG, flows, U / c_min * (1 + 1e-9) + 1e-9)
        for seq in all_chains:
            if not bs.is_trusted(seq):
                continue
            checked += 1
            allowed = [i for i, p in enumerate(paths) if not fss.is_subsequence(seq, p)]
            avoid = relaxed_cost(paths, allowed, flows, c)[0] if allowed else float("inf")
            assert avoid > U - 1e-6, (seq, U, avoid)
            if U == opt:
                # completeness along a solution of cost <= U
                assert any(fss.is_subsequence(seq, p) for p, _ in H)
                candidates = ts.candidates_from_solution(bs, seq, H)
                extended, _ = bs.extend(seq, candidates)
                assert extended is not None and bs.is_trusted(extended)
                assert all(e in extended for e in seq)
                assert any(fss.is_subsequence(extended, p) for p, _ in H)


def test_single_edges_are_trusted_edges():
    G, _, _ = noisy_graph(3)
    stG = fp.stDAG(G)
    flows = {e: G.edges[e]["flow"] for e in G.edges()}
    U = 4.0
    bs = ts.BudgetedSequences(stG, flows, U)
    for e in stG.edges():
        if e in flows:
            assert bs.excess([e]) == pytest.approx(flows[e])
            assert bs.is_trusted([e]) == (flows[e] > U)
        else:
            assert bs.excess([e]) == float("-inf")


@pytest.mark.parametrize("seed", range(25))
def test_conserving_flow_with_zero_budget_is_flow_safe_excess(seed):
    # With a conserving flow, all edges observed and a unique source and sink, the pivot form of exc_f equals the
    # sequence excess of the flow-safe sequences, for every pivot
    G, _, _ = random_graph(seed)
    if len([v for v in G.nodes() if G.in_degree(v) == 0]) != 1 or len([v for v in G.nodes() if G.out_degree(v) == 0]) != 1:
        pytest.skip("not a single source and sink")
    stG = fp.stDAG(G)
    flows = {e: G.edges[e]["flow"] for e in G.edges()}
    exact, _, reason = flowtigs.back_arc_flows(stG, flows)
    assert reason is None
    exact = {e: v for e, v in exact.items() if e != (stG.sink, stG.source)}
    reference = fss.FlowSafeSequences(stG, exact)
    bs = ts.BudgetedSequences(stG, flows, 0.0)
    for seq in chains(stG, 3):
        if not any(e in flows for e in seq) or any(flows.get(e, 1) == 0 for e in seq):
            continue
        expected = reference.excess(seq)
        got = bs.excess(seq)
        if expected == float("-inf"):
            continue
        assert got == pytest.approx(expected, abs=1e-6), seq


def test_pivot_form_on_a_noisy_path():
    # s -> a -> b -> c -> t with noisy flows: the only path contains every chain, and the best pivot is the heaviest edge
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=7)
    G.add_edge("b", "c", flow=12)
    stG = fp.stDAG(G)
    bs = ts.BudgetedSequences(stG, {("a", "b"): 7, ("b", "c"): 12}, 6.0)
    assert bs.excess([("a", "b"), ("b", "c")]) == pytest.approx(12)
    assert bs.is_trusted([("a", "b"), ("b", "c")])
    fwd, bwd = bs.leaks([("a", "b"), ("b", "c")])
    assert fwd == [0.0] and bwd == [0.0]


def test_unobserved_edges_have_infinite_capacity():
    # x -> a -> b -> d -> y, with a leak a -> c -> z leaving the gap [a, d]; (d, y) is ignored, so the pivot is (x, a)
    G = nx.DiGraph()
    for u, v, f in [("x", "a", 20), ("a", "b", 20), ("b", "d", 20), ("a", "c", 1), ("c", "z", 1), ("d", "y", 20)]:
        G.add_edge(u, v, flow=f)
    stG = fp.stDAG(G)
    seq = [("x", "a"), ("d", "y")]
    flows = {e: G.edges[e]["flow"] for e in G.edges() if e != ("d", "y")}
    assert ts.BudgetedSequences(stG, flows, 5.0).excess(seq) == pytest.approx(19)
    del flows[("c", "z")]
    assert ts.BudgetedSequences(stG, flows, 5.0).excess(seq) == pytest.approx(19)
    del flows[("a", "c")]
    assert ts.BudgetedSequences(stG, flows, 5.0).excess(seq) == float("-inf")
    # with (d, y) observed, the pivot (d, y) has no backward leak
    flows[("d", "y")] = 20
    assert ts.BudgetedSequences(stG, flows, 5.0).excess(seq) == pytest.approx(20)
    # c a sink of G: its helper edge (c, t) is unobserved, so the cut must be (a, c)
    G.remove_edge("c", "z")
    stG = fp.stDAG(G)
    flows = {e: G.edges[e]["flow"] for e in G.edges() if e != ("d", "y")}
    assert ts.BudgetedSequences(stG, flows, 5.0).excess(seq) == pytest.approx(19)
    flows.pop(("a", "c"))
    assert ts.BudgetedSequences(stG, flows, 5.0).excess(seq) == float("-inf")


# ------------------------------------------------------------------------------------------ the model
def _k(G):
    return fp.stDAG(G).get_width()


@pytest.mark.parametrize("seed", range(30))
def test_klae_same_optimum(seed):
    G, paths, _ = noisy_graph(seed, noise=1, fraction=0.2, zero=0.0)
    k = max(1, min(len(paths), _k(G)))
    off = solve(G, k, {})
    for options in (ON, ON_ALL):
        on = solve(G, k, options)
        assert on.get_objective_value() == pytest.approx(off.get_objective_value(), abs=1e-6)


def test_klae_sequences_grow_and_fix_more():
    grown, more_ones = 0, 0
    for seed in range(40):
        G, paths, _ = noisy_graph(seed, noise=1, fraction=0.15, zero=0.0)
        k = max(1, min(len(paths), _k(G)))
        base = dict(optimize_with_unitig_contraction=False)
        off = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, optimization_options=base, solver_options=SO)
        on = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, optimization_options=dict(base, **ON_ALL),
                                solver_options=SO)
        stats = on.solve_statistics
        assert stats.get("objective_bound_trusted_sequences_status") in (None, "done", "skipped: no objective upper bound")
        grown += stats.get("objective_bound_trusted_sequences_extended", 0) or 0
        more_ones += (stats.get("edge_variables=1") or 0) > (off.solve_statistics.get("edge_variables=1") or 0)
    assert grown > 0
    assert more_ones > 0


@pytest.mark.skipif(not HAVE_GUROBI, reason="Gurobi not available")
@pytest.mark.parametrize("seed", range(15))
def test_klae_same_optimum_gurobi(seed):
    G, paths, _ = noisy_graph(seed, noise=1, fraction=0.2, zero=0.0)
    k = max(1, min(len(paths), _k(G)))
    off = solve(G, k, {}, solver="highs")
    on = solve(G, k, ON_ALL, solver="gurobi")
    assert on.get_objective_value() == pytest.approx(off.get_objective_value(), abs=1e-6)


@pytest.mark.parametrize("seed", range(12))
def test_klae_same_optimum_with_constraints_ignored_edges_and_contraction(seed):
    G, paths, _ = noisy_graph(seed, noise=2, fraction=0.3)
    rnd = random.Random(seed)
    k = max(1, min(len(paths), _k(G)))
    edges = list(G.edges())
    ignored = [e for e in edges if rnd.random() < 0.1]
    path = paths[0]
    constraints = [list(zip(path[:-1], path[1:]))[:2]]
    kwargs = dict(elements_to_ignore=ignored, subpath_constraints=constraints)
    off = solve(G, k, {}, **kwargs)
    for options in (dict(ON_ALL, optimize_with_unitig_contraction=True),
                    dict(ON, optimize_with_y_to_v_contraction=True),
                    dict(ON_ALL, optimize_with_safe_sequences=False),
                    dict(ON_ALL, mode="auto")):
        on = solve(G, k, options, **kwargs)
        assert on.get_objective_value() == pytest.approx(off.get_objective_value(), abs=1e-6)


@pytest.mark.parametrize("seed", range(6))
def test_num_paths_optimization_same_result(seed):
    G, _, _ = noisy_graph(seed, noise=1, fraction=0.2, zero=0.0)
    results = []
    for options in ({}, ON_ALL):
        npo = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, stop_on_delta_abs=0, G=G, flow_attr="flow",
                                      weight_type=int, optimization_options=dict(options), solver_options=SO)
        npo.solve()
        assert npo.is_solved()
        results.append((round(npo.get_objective_value(), 6), len(npo.get_solution(remove_empty_paths=True)["paths"])))
    assert results[0] == results[1]


def test_safety_restarts_same_optimum():
    G, paths, _ = noisy_graph(7, noise=2, fraction=0.4)
    k = max(1, _k(G))
    off = solve(G, k, {})
    on = solve(G, k, dict(ON_ALL, optimize_with_safety_restarts=True, safety_restarts_phase_time=0.01))
    assert on.get_objective_value() == pytest.approx(off.get_objective_value(), abs=1e-6)


def test_rebuilt_model_extends_along_the_incumbent():
    G, paths, _ = noisy_graph(5, noise=1, fraction=0.2, zero=0.0)
    k = max(1, min(len(paths), _k(G)))
    reference = solve(G, k, {})
    walks = reference.get_solution_paths()
    weights = reference.get_solution(remove_empty_paths=False)["weights"]
    model = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, solver_options=SO,
                               optimization_options=dict(ON_ALL, objective_bound_heuristics=[]))
    rebuilt = model._objective_bound_rebuilt_model(reference.get_objective_value(), (walks, weights))
    stats = rebuilt.solve_statistics
    assert stats["objective_upper_bound_source"] == "incumbent"
    if stats.get("objective_bound_trusted_sequences_status") == "done":
        assert stats["objective_bound_trusted_sequences_along_solution"]
        assert stats["objective_bound_trusted_sequences_seeds_not_in_solution"] == 0
    rebuilt.solve()
    assert rebuilt.get_objective_value() == pytest.approx(reference.get_objective_value(), abs=1e-6)


def test_least_squares_not_supported():
    G, paths, _ = noisy_graph(2)
    m = fp.kLeastSquares(G, flow_attr="flow", k=max(1, _k(G)), optimization_options=dict(ON), solver_options=SO)
    status = m.solve_statistics.get("objective_bound_trusted_sequences_status")
    assert status is None or status.startswith("skipped")
    assert "optimize_with_objective_bound_trusted_sequences" not in m.solve_statistics["optimizations_applied"]


@pytest.mark.parametrize("options", [
    {"optimize_with_objective_bound_trusted_sequences": True, "objective_bound_trusted_sequences_seeds": "some"},
    {"optimize_with_objective_bound_trusted_sequences": True, "objective_bound_trusted_sequences_time_limit": 0},
    {"optimize_with_objective_bound_trusted_sequences": True, "objective_bound_trusted_sequences_time_limit": True},
])
def test_invalid_options(options):
    G, _, _ = noisy_graph(1)
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(G, flow_attr="flow", k=2, optimization_options=options, solver_options=SO)


def test_options_registered():
    from flowpaths.utils import optimizationoptions as oo
    for key in ("optimize_with_objective_bound_trusted_sequences", "objective_bound_trusted_sequences_seeds",
                "objective_bound_trusted_sequences_time_limit"):
        assert key in oo.OPTIMIZATION_OPTIONS
    assert "objective_upper_bound_solution" in oo.INTERNAL_OPTIMIZATION_OPTIONS

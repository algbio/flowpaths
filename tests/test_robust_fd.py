"""
Tests of kInexactFlowDecomp and of the robust flow decomposition prototype (flowpaths/research/robustflowdecomp.py):
optima against brute force and against the monolithic MIPs of the paper, and invariance under the optimizations.
"""
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.research import robustflowdecomp as R

ALL_OFF = {
    "optimize_with_safe_paths": False,
    "optimize_with_safe_sequences": False,
    "optimize_with_safe_zero_edges": False,
    "optimize_with_subpath_constraints_as_safe_sequences": False,
    "optimize_with_tight_weight_bounds": False,
    "optimize_with_inexact_flow_safe_paths": False,
    "optimize_with_weight_sum_lowerbound": False,
}
ALL_ON = {
    "optimize_with_safe_paths": True,
    "optimize_with_safety_from_largest_antichain": True,
    "optimize_with_symmetry_breaking_weight_order": True,
    "optimize_with_unitig_contraction": True,
    "optimize_with_product_flow_conservation": True,
}
SOLVER = {"threads": 1, "time_limit": 60}


def random_instance(seed, n=6, p=0.45, num_scenarios=2, num_paths=3, max_w=3, shared=False):
    rng = random.Random(seed)
    while True:
        G = nx.DiGraph()
        nodes = [str(i) for i in range(n)]
        G.add_nodes_from(nodes)
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < p:
                    G.add_edge(nodes[i], nodes[j])
        G.remove_nodes_from([v for v in list(G.nodes()) if G.degree(v) == 0])
        if G.number_of_edges() < 3:
            continue
        paths = R._st_paths(G)
        if not (2 <= len(paths) <= 7):
            continue
        scenarios = []
        pool = rng.sample(paths, min(num_paths, len(paths)))
        for s in range(num_scenarios):
            f = {e: 0 for e in G.edges()}
            for j in range(num_paths):
                # shared: the same paths in all scenarios (with other weights), as in multi-sample data
                P = pool[j % len(pool)] if shared else rng.choice(paths)
                w = rng.randint(0 if shared else 1, max_w)
                for e in zip(P[:-1], P[1:]):
                    f[e] += w
            for e in G.edges():
                G.edges[e][f"lb{s}"] = max(0, f[e] - rng.randint(0, 1))
                G.edges[e][f"ub{s}"] = f[e] + rng.randint(0, 2)
            scenarios.append((f"lb{s}", f"ub{s}"))
        if any(G.edges[e][lb] > 0 for e in G.edges() for (lb, ub) in scenarios):
            return G, scenarios


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize("mode", ["strict", "LA", "MA"])
def test_robust_against_brute_force(seed, mode):
    G, scenarios = random_instance(seed, shared=(seed % 2 == 1))
    expected, _ = R.brute_force(G, scenarios, mode=mode, k_max=4)
    for options, ccg in [(ALL_OFF, False), ({}, False), (ALL_ON, False), ({}, True)]:
        if ccg and mode != "LA":
            continue
        r = R.RobustFlowDecomp(G, scenarios, mode=mode, k_max=4, use_ccg=ccg, optimization_options=options,
                               solver_options=SOLVER).solve()
        assert r["status"] in ("optimal", "infeasible")
        assert r["objective"] == pytest.approx(expected), (seed, mode, options, ccg)


@pytest.mark.parametrize("seed", range(6))
def test_reference_mip_matches(seed):
    G, scenarios = random_instance(100 + seed)
    for mode in ["LA", "MA"]:
        r = R.RobustFlowDecomp(G, scenarios, mode=mode, k_max=4, solver_options=SOLVER).solve()
        st, obj, _ = R.reference_mip(G, scenarios, 4, mode=mode, solver_options=SOLVER)
        assert (st == "infeasible") == (r["status"] == "infeasible")
        if st == "optimal":
            assert obj == pytest.approx(r["objective"])


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("k", [2, 3, 4])
def test_fixed_k_invariance(seed, k):
    G, scenarios = random_instance(200 + seed, n=8, p=0.4, num_scenarios=3, num_paths=4, shared=(seed % 2 == 0))
    values = []
    for options in [ALL_OFF, {}, ALL_ON, {"optimize_with_symmetry_breaking_weight_order": True}]:
        m = fp.kInexactFlowDecomp(G, k=k, scenarios=scenarios, optimization_options=dict(options), solver_options=SOLVER)
        m.solve()
        if m.is_solved():
            assert m.is_valid_solution()
            values.append(m.get_objective_value())
        else:
            assert m.solver.get_model_status() == "kInfeasible"
            values.append(None)
    assert all(v == values[0] for v in values), values


def test_inexact_safe_paths_are_safe():
    # every inexact flow-safe path is a subpath of a path of positive weight in every brute-force decomposition
    for seed in range(20):
        G, scenarios = random_instance(300 + seed, num_scenarios=1)
        stG = fp.stDAG(G)
        lb = {e: G.edges[e]["lb0"] for e in G.edges()}
        ub = {e: G.edges[e]["ub0"] for e in G.edges()}
        safe = fp.kinexactflowdecomp.inexact_flow_safe_paths(stG, lb, ub, stop_nodes={stG.source, stG.sink})
        paths = R._st_paths(G)
        import itertools
        w_ub = max(ub.values())
        on = {e: [i for i, p in enumerate(paths) if e in set(zip(p[:-1], p[1:]))] for e in lb}
        for ws in itertools.product(range(w_ub + 1), repeat=len(paths)):
            if not all(lb[e] <= sum(ws[i] for i in on[e]) <= ub[e] for e in lb):
                continue
            for sp in safe:
                assert any(ws[i] > 0 and any(list(zip(p[:-1], p[1:]))[j:j + len(sp)] == [tuple(e) for e in sp]
                                             for j in range(len(p))) for i, p in enumerate(paths)), (seed, sp, ws)


def test_ma_le_la_le_strict():
    for seed in range(8):
        G, scenarios = random_instance(400 + seed, num_scenarios=3)
        vals = {mode: R.RobustFlowDecomp(G, scenarios, mode=mode, k_max=5, solver_options=SOLVER).solve()["objective"]
                for mode in ["MA", "LA", "strict"]}
        assert vals["MA"] <= vals["LA"] + 1e-9 <= vals["strict"] + 2e-9

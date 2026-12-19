"""
The catfish heuristic in MinFlowDecomp (optimize_with_catfish; flowpaths/utils/catfishheuristic.py, a simplified
Python version of Catfish, Shao and Kingsford, TCBB 2019):

- the heuristic always returns a valid flow decomposition (random DAGs, several sources and sinks, parallel structure),
  with at least as many paths as a minimum flow decomposition (brute force on tiny graphs);
- MinFlowDecomp has the same optimum with the option on, off and at its default (with and without MFDW, the greedy and
  the component split), with HiGHS and Gurobi, and the brute-force optimum on tiny graphs;
- the loop over k returns catfish's decomposition when it reaches its number of paths;
- the gates (subpath constraints, ignored edges, weight type, greedy at the lower bound, non-integer or non-conserved
  flows, time limit) and the options.
"""

import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import catfishheuristic as ch

from test_contraction import random_graph, random_subpaths, gurobi_available

HIGHS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "time_limit": 60}
SOLVERS = [HIGHS] + ([GUROBI] if gurobi_available() else [])
CF = {"optimize_with_catfish": True}


def mfd(G, opts, so=HIGHS, **kw):
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=opts, solver_options=so, **kw)
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    return m


def st_paths(G):
    sources = [v for v in G.nodes() if G.in_degree(v) == 0]
    sinks = [v for v in G.nodes() if G.out_degree(v) == 0]
    return [tuple(P) for s in sources for t in sinks for P in nx.all_simple_paths(G, s, t)] + \
        [(v,) for v in sources if v in sinks]


def brute_force_mfd(G):
    """The minimum number of positive integer-weighted source-sink paths decomposing the flow (tiny graphs)."""
    flows = {e: G.edges[e]["flow"] for e in G.edges()}
    if all(f == 0 for f in flows.values()):
        return 0
    paths = [P for P in st_paths(G) if len(P) > 1 and all(flows[e] > 0 for e in zip(P[:-1], P[1:]))]
    F = max(flows.values())
    for k in range(1, len(paths) + 1):
        for fam in itertools.combinations(paths, k):
            edge_sets = [set(zip(P[:-1], P[1:])) for P in fam]
            # weights up to F, pruned by the flow of the first edge of each path
            ranges = [range(1, min(flows[e] for e in es) + 1) for es in edge_sets]
            for w in itertools.product(*ranges):
                if all(sum(wi for wi, es in zip(w, edge_sets) if e in es) == f for e, f in flows.items()):
                    return k
    return None


def random_flow(seed, n=None, num_paths=None, max_weight=10):
    G, paths, weights = random_graph(seed, n=n, num_paths=num_paths, max_weight=max_weight)
    return G, paths, weights


@pytest.mark.parametrize("seed", range(60))
def test_heuristic_is_a_valid_decomposition(seed):
    rnd = random.Random(seed)
    G, paths, weights = random_flow(seed, n=rnd.randint(4, 16), num_paths=rnd.randint(2, 8), max_weight=rnd.choice([3, 10, 100]))
    for variants in [(True,), (False,), (True, False)]:
        m = ch.CatfishModel(G, "flow", variants=variants)
        assert m.solve()
        assert m.is_valid_solution()
        sol = m.get_solution()
        assert len(sol["paths"]) <= len(paths)  # (identical paths are merged; the planted decomposition is one)
        assert all(w > 0 and isinstance(w, int) for w in sol["weights"])
        assert m.get_weights() == sorted(set(sol["weights"]))


@pytest.mark.parametrize("seed", range(40))
def test_heuristic_at_least_brute_force(seed):
    rnd = random.Random(1000 + seed)
    G, _, _ = random_flow(1000 + seed, n=rnd.randint(3, 6), num_paths=rnd.randint(2, 4), max_weight=4)
    if len(st_paths(G)) > 9:
        pytest.skip("too many paths for the brute force")
    opt = brute_force_mfd(G)
    m = ch.CatfishModel(G, "flow")
    assert m.solve() and m.is_valid_solution()
    assert len(m.get_solution()["paths"]) >= opt
    for so in SOLVERS:
        for opts in [CF, {}, {**CF, "optimize_with_mfdw": True}, {**CF, "optimize_with_mfdw": False},
                     {**CF, "optimize_with_greedy": False}]:
            assert mfd(G, opts, so).get_objective_value() == opt, (opts, so["external_solver"])


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_mfd_same_optimum(seed, so):
    rnd = random.Random(seed)
    G, _, _ = random_flow(seed, n=rnd.randint(6, 14), num_paths=rnd.randint(3, 7), max_weight=rnd.choice([5, 20]))
    base = mfd(G, {"optimize_with_greedy": False, "optimize_with_catfish": False, "optimize_with_mfdw": False},
               so).get_objective_value()
    for opts in [{}, CF, {**CF, "optimize_with_greedy": False}, {**CF, "optimize_with_mfdw": True},
                 {**CF, "optimize_with_mfdw": False}, {**CF, "optimize_with_component_split": False},
                 {"optimize_with_catfish": False}]:
        m = mfd(G, opts, so)
        assert m.get_objective_value() == base, opts
        if m._catfish_model is not None:
            assert len(m._catfish_model.get_solution()["paths"]) >= base


def two_bubbles_needing_catfish():
    """A graph where the greedy decomposition is not optimal but the catfish heuristic is: the loop over k must return
    catfish's decomposition (no ILP at its k) when the lower bound is below it."""
    for seed in range(400):
        rnd = random.Random(seed)
        G, _, _ = random_flow(seed, n=rnd.randint(6, 12), num_paths=rnd.randint(4, 7), max_weight=30)
        stG = fp.stDAG(G)
        greedy = len(stG.decompose_using_max_bottleneck("flow")[0])
        m = ch.CatfishModel(G, "flow")
        m.solve()
        k_cf = len(m.get_solution()["paths"])
        opt = mfd(G, {"optimize_with_greedy": False}).get_objective_value()
        if k_cf < greedy and k_cf == opt:
            return G, k_cf
    return None, None


def test_loop_returns_catfish_decomposition():
    G, k_cf = two_bubbles_needing_catfish()
    assert G is not None
    m = mfd(G, {**CF, "optimize_with_mfdw": False, "optimize_with_greedy": True})
    assert m.get_objective_value() == k_cf
    assert m._bounds_statistics["catfish_num_paths"] == k_cf
    if k_cf > m.get_lowerbound_k():
        assert m.solve_statistics["upper_bound_accepted"] == "catfish"
        assert isinstance(m.fd_model, ch.CatfishModel)
    # MFDW runs only below catfish's number of paths
    m2 = mfd(G, {**CF, "optimize_with_mfdw": True})
    assert m2.get_objective_value() == k_cf
    if "mfdw_status" in m2._bounds_statistics and m2._mfdw_model is not None:
        assert len(m2._mfdw_model.get_solution()["paths"]) < k_cf


def test_catfish_weights_join_mfdw_weights():
    # Whenever MFDW runs after a catfish decomposition, its weights are the default ones and catfish's
    from flowpaths.utils import mfdbounds
    checked = 0
    for seed in range(200):
        rnd = random.Random(seed)
        G, _, _ = random_flow(seed, n=rnd.randint(6, 12), num_paths=rnd.randint(4, 7), max_weight=30)
        m = mfd(G, {**CF, "optimize_with_mfdw": True, "use_split_weights_lowerbound": False,
                         "use_mandatory_free_lowerbound": False})
        if m._catfish_model is None or "mfdw_num_weights" not in m.solve_statistics:
            continue
        flows = {e: G.edges[e]["flow"] for e in G.edges()}
        expected = set(mfdbounds.get_mfdw_default_weights(flows)) | set(m._catfish_model.get_weights())
        assert m.solve_statistics["mfdw_num_weights"] == len(expected)
        checked += 1
        if checked >= 3 and len(expected) > len(mfdbounds.get_mfdw_default_weights(flows)):
            break
    assert checked >= 3


def test_gates():
    G, paths, _ = random_flow(3, n=8, num_paths=4)
    cons = random_subpaths(paths, 3, num=1)
    m = mfd(G, CF, subpath_constraints=cons)
    assert m._catfish_model is None
    assert m.solve_statistics["catfish"] == "off: subpath constraints"
    edge = next(iter(G.edges()))
    m = mfd(G, {**CF, "optimize_with_greedy": False}, elements_to_ignore=[edge])
    assert m._catfish_model is None
    assert m.solve_statistics["catfish"] == "off: ignored edges"
    m = mfd(G, {"optimize_with_catfish": False, "optimize_with_greedy": False})
    assert m.solve_statistics["catfish"] == "off: optimize_with_catfish = False"
    with pytest.raises(ValueError):
        mfd(G, {"optimize_with_catfish": "yes"})
    # non-integer flows: the model is not built
    H = G.copy()
    for u, v in H.edges():
        H[u][v]["flow"] = H[u][v]["flow"] + 0.5
    with pytest.raises(ValueError):
        ch.CatfishModel(H, "flow")
    # flow not conserved
    H = G.copy()
    u, v = next(e for e in H.edges() if H.in_degree(e[0]) > 0)
    H[u][v]["flow"] += 1
    with pytest.raises(ValueError):
        ch.CatfishModel(H, "flow")


def test_time_limit():
    G, _, _ = random_flow(5, n=14, num_paths=8, max_weight=50)
    m = ch.CatfishModel(G, "flow", time_limit=0)
    assert not m.solve()
    assert m.solve_statistics["catfish_status"] == "timeout"
    value = mfd(G, {**CF, "catfish_time_limit": 0, "optimize_with_greedy": False}).get_objective_value()
    assert value == mfd(G, {"optimize_with_greedy": False}).get_objective_value()


def test_node_weighted_graph():
    G, paths, weights = random_flow(7, n=8, num_paths=3)
    from test_contraction import node_weighted
    H = node_weighted(G, paths, weights, 7)
    m = fp.MinFlowDecomp(H, flow_attr="flow", flow_attr_origin="node", weight_type=int, optimization_options=CF,
                         solver_options=HIGHS)
    m.solve()
    assert m.is_solved() and m.is_valid_solution()


def test_options_registered():
    from flowpaths.utils import optimizationoptions as oo
    for key in ["optimize_with_catfish", "catfish_time_limit"]:
        assert key in oo.OPTIMIZATION_OPTIONS


def test_default_gate_weight_type_and_greedy():
    G, k_cf = two_bubbles_needing_catfish()
    # float weights: off by default, on when forced (integer flow values)
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float, solver_options=HIGHS)
    assert m.solve() and m.is_valid_solution() and m.get_objective_value() == k_cf
    assert m.solve_statistics["catfish"] == "off: weight_type is not int"
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float, solver_options=HIGHS, optimization_options=CF)
    assert m.solve() and m.is_valid_solution() and m.get_objective_value() == k_cf
    assert m.solve_statistics["catfish"] == "on"
    # default with integer weights: on (the greedy is above the lower bound here)
    m = mfd(G, {})
    assert m.solve_statistics["catfish"] == "on"
    # a graph whose greedy meets the lower bound: off
    H = nx.DiGraph()
    H.add_edge("s", "a", flow=3)
    H.add_edge("a", "t", flow=3)
    m = mfd(H, {})
    assert m.solve_statistics["catfish"].startswith("off: the greedy decomposition")


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_float_weights_same_optimum(seed, so):
    rnd = random.Random(500 + seed)
    G, _, _ = random_flow(500 + seed, n=rnd.randint(6, 12), num_paths=rnd.randint(3, 6), max_weight=15)
    values = []
    for opts in [{"optimize_with_catfish": False, "optimize_with_mfdw": False, "optimize_with_greedy": False}, CF,
                 {**CF, "optimize_with_mfdw": True}]:
        m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float, optimization_options=opts, solver_options=so)
        assert m.solve() and m.is_valid_solution()
        values.append(m.get_objective_value())
    assert len(set(values)) == 1


@pytest.fixture(autouse=True)
def _without_affine_decomposition(monkeypatch):
    # These tests inspect the loop over k of MinFlowDecomp, which the route-exchange decomposition (default on for
    # small integer instances, solved before the loop) would bypass; it is tested in test_affine_decomposition.py
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_affine_decomposition", False)

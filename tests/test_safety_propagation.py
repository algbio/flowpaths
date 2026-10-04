"""
Tests of the safety propagation after the anchors (flowpaths/utils/safetypropagation.py, notes/21): A (Rule 1, Rule 2,
cones), B (private edges: weights, capacity exclusions, subset sums, error lower bounds), C1, C3, C4, C5 and the item
witnesses. Exactness: the same optimum with and without each option (HiGHS and Gurobi), brute force on tiny DAGs
(with and without subpath constraints, full and partial coverage), LB <= OPT, and "k infeasible" only when the ILP
without the options is infeasible.
"""
import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import safetypropagation as sp

try:
    import gurobipy  # noqa: F401
    gurobipy.Model().dispose()
    SOLVERS = ["highs", "gurobi"]
except Exception:  # pragma: no cover
    SOLVERS = ["highs"]

A = {"optimize_with_coverage_propagation": True}
AB = {**A, "optimize_with_private_edge_bounds": True}
LEX = {"safe_lists_selection": "incompatible_lex"}
C134 = {"optimize_with_disaggregated_subpath_constraints": True, "optimize_with_subpath_witness_pruning": True,
        "optimize_with_partial_coverage_mandatory_edges": True}
W5 = {"optimize_with_safety_items_as_witnesses": True, "optimize_with_witness_order_symmetry_breaking": True}
CONFIGS = {
    "off": {},
    "A": {**LEX, **A},
    "AB": {**LEX, **AB},
    "AB_antichain": dict(AB),
    "AB_ac_weights": {**LEX, **AB, "optimize_with_antichain_weights": True, "optimize_with_flow_safe_sequences": True},
    "C134": {**LEX, **C134},
    "AC5W": {**LEX, **A, **W5, "optimize_with_disaggregated_subpath_constraints": True},
    "all": {**LEX, **AB, **C134, **W5},
    "auto_all": {"mode": "auto", **AB, **C134, **W5},
}


def _graph(edges):
    G = nx.DiGraph()
    for u, v, f in edges:
        G.add_edge(u, v, flow=f)
    return G


def _so(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 60}


# ------------------------------------------------------------------------------------------------ worked examples
EX_ERR = [("s", "a", 10), ("a", "b", 6), ("b", "d", 7), ("a", "c", 4), ("c", "d", 3), ("d", "t", 10)]
EX_MFD = [("s", "a", 6), ("s", "b", 4), ("a", "c", 6), ("b", "c", 4), ("c", "d", 7), ("c", "e", 3), ("d", "t", 7),
          ("e", "t", 3)]


@pytest.mark.parametrize("solver", SOLVERS)
def test_error_lower_bounds_md_example(solver):
    G = _graph(EX_ERR)
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, weight_type=int, trusted_edges_for_safety=list(G.edges()),
                           optimization_options={**LEX, **AB}, solver_options=_so(solver))
    m.solve()
    assert m.solve_statistics["propagation_lower_bound"] == pytest.approx(2.0)
    assert m.get_objective_value() == pytest.approx(2.0)
    m = fp.kMinPathError(G, flow_attr="flow", k=2, weight_type=float, optimization_options={**LEX, **AB},
                         solver_options=_so(solver))
    m.solve()
    assert m.solve_statistics["propagation_lower_bound"] == pytest.approx(1.0)
    assert m.get_objective_value() == pytest.approx(1.0)


@pytest.mark.parametrize("solver", SOLVERS)
def test_private_edges_prove_k_infeasible(solver):
    # Without the flow-safe paths, the two dominator sequences anchor k = 2 layers; their private edges fix the weights
    # 6 and 4, and the shared edge c -> d (flow 7) is no subset sum of {6, 4}: k = 2 is infeasible (md 3.4, 2.6)
    G = _graph(EX_MFD)
    opts = {**LEX, **AB, "optimize_with_flow_safe_paths": False, "optimize_with_greedy": False}
    m = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int, optimization_options=opts, solver_options=_so(solver))
    st = m.solve_statistics
    assert st["propagation_status"] == "infeasible"
    assert st["propagation_proved_infeasible"] == 1
    assert not m.solve()
    plain = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int, optimization_options={"optimize_with_greedy": False},
                           solver_options=_so(solver))
    assert not plain.solve()
    mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=opts, solver_options=_so(solver))
    assert mfd.solve()
    assert len(mfd.get_solution()["paths"]) == 3
    if mfd.get_lowerbound_k() <= 2:
        assert 2 in mfd.solve_statistics.get("propagation_skipped_k", [])
    assert mfd.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS)
def test_rule1_with_subpath_constraints_beyond_the_width(solver):
    # a1, a2 -> u -> v -> b1, b2 (width 2); the four constraints a_i u v b_j are pairwise incompatible. The antichain
    # selection anchors two of them; Rule 1 anchors the other two at k = 4, and proves k = 3 infeasible.
    edges = [("a1", "u", 2), ("a2", "u", 2), ("u", "v", 4), ("v", "b1", 2), ("v", "b2", 2)]
    G = _graph(edges)
    cons = [[(a, "u"), ("u", "v"), ("v", b)] for a in ("a1", "a2") for b in ("b1", "b2")]
    for k, feasible in ((3, False), (4, True)):
        results = {}
        for name, opts in (("off", {}), ("A", dict(A))):
            m = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, subpath_constraints=cons,
                               optimization_options={"optimize_with_greedy": False, **opts}, solver_options=_so(solver))
            results[name] = m.solve()
            if name == "A":
                st = m.solve_statistics
                if k == 4:
                    assert st["propagation_rule1"] == 2
                    assert st["propagation_anchors_final"] == 4
                else:
                    assert st["propagation_status"] == "infeasible"
        assert results["off"] == results["A"] == feasible


def test_engine_rules_on_bitsets():
    # a chain s -> x -> {p, q} -> y -> t with two anchors: the item {(y, t)} is shared, the item {(x, p)} unique
    G = fp.stDAG(_graph([("x", "p", 1), ("x", "q", 1), ("p", "y", 1), ("q", "y", 1)]))
    reach = sp.Reach(G)
    a1 = reach.mask([("x", "p")])
    a2 = reach.mask([("x", "q")])
    item = reach.mask([("p", "y")])
    res = sp.propagate(reach, [a1, a2], [item], k=2)
    assert res.rule2 == 1 and res.req[0] == a1 | item
    res = sp.propagate(reach, [a1], [item, a2], k=1)
    assert res.infeasible
    res = sp.propagate(reach, [a1], [a2], k=2)
    assert res.rule1 == 1 and res.p == 2


# ------------------------------------------------------------------------------------------------ random instances
def _random_instance(rng, noise=0, maxw=6):
    while True:
        L = rng.randint(3, 5)
        layers = [[f"{l}_{x}" for x in range(rng.randint(1, 3))] for l in range(L)]
        paths = []
        for _ in range(rng.randint(2, 5)):
            p, l = [], 0
            while l <= L - 1:
                p.append(rng.choice(layers[l]))
                l += 1 if (rng.random() < 0.8 or l + 2 > L - 1) else 2
            paths.append(p)
        flow = {}
        for p in paths:
            w = rng.randint(1, maxw)
            for e in zip(p[:-1], p[1:]):
                flow[e] = flow.get(e, 0) + w
        for _ in range(rng.randint(0, 2)):
            l = rng.randrange(L - 1)
            flow.setdefault((rng.choice(layers[l]), rng.choice(layers[l + 1])), 0)
        G = nx.DiGraph()
        for e, f in flow.items():
            G.add_edge(*e, flow=max(0, f + (rng.randint(-noise, noise) if noise else 0)))
        if G.number_of_edges() >= 3:
            return G, paths


def _random_constraints(rng, G, paths, n):
    cons = []
    for _ in range(n):
        p = rng.choice(paths)
        es = list(zip(p[:-1], p[1:]))
        a = rng.randrange(len(es))
        b = rng.randrange(a, len(es))
        sel = es[a:b + 1]
        if len(sel) > 2 and rng.random() < 0.5:
            sel = [sel[0], sel[-1]]
        cons.append(sel)
    return cons


def _solve(kind, G, k, opts, solver, cons, cov):
    kw = dict(subpath_constraints=cons, subpath_constraints_coverage=cov) if cons else {}
    opts = {"optimize_with_greedy": False, **opts} if kind in ("kfd", "mfd") else dict(opts)
    if kind == "kfd":
        m = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, optimization_options=opts, solver_options=_so(solver), **kw)
        return ("feasible" if m.solve() else "infeasible"), m
    if kind == "mfd":
        m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=opts, solver_options=_so(solver), **kw)
        return (len(m.get_solution()["paths"]) if m.solve() else None), m
    if kind == "klae":
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, optimization_options=opts,
                               solver_options=_so(solver), cover_every_edge=bool(k % 2), **kw)
        return (round(m.get_objective_value(), 5) if m.solve() else None), m
    m = fp.kMinPathError(G, flow_attr="flow", k=k, weight_type=int, optimization_options=opts, solver_options=_so(solver), **kw)
    return (round(m.get_objective_value(), 5) if m.solve() else None), m


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(8))
def test_random_same_optimum(solver, seed):
    rng = random.Random(1000 + seed)
    noise = rng.choice([0, 0, 1])
    G, paths = _random_instance(rng, noise=noise)
    cons = _random_constraints(rng, G, paths, rng.randint(0, 3)) if rng.random() < 0.6 else []
    cov = rng.choice([1, 0.6, 0.75])
    w = fp.stDAG(G).get_width()
    kinds = ["klae", "kmpe"] if noise else ["kfd", "mfd", "klae", "kmpe"]
    for kind in kinds:
        for k in ([None] if kind == "mfd" else sorted({max(1, w - 1), w, w + 1})):
            results = {}
            for name, opts in CONFIGS.items():
                value, m = _solve(kind, G, k, opts, solver, cons, cov)
                results[name] = value
                st = m.solve_statistics
                # (with the component DP, the statistics are summed over the models of every component and number of
                # paths, so the sum is not a lower bound)
                if kind in ("klae", "kmpe") and value is not None and st.get("propagation_lower_bound") is not None \
                        and st.get("component_split_mode") != "dp":
                    assert st["propagation_lower_bound"] <= value + 1e-6
                if value is not None and kind != "kfd":
                    assert m.is_valid_solution()
            assert len(set(results.values())) == 1, (kind, k, cons, cov, results, list(G.edges(data="flow")))


# ------------------------------------------------------------------------------------------------ brute force
def _st_paths(G):
    sources = [v for v in G.nodes if G.in_degree(v) == 0]
    sinks = [v for v in G.nodes if G.out_degree(v) == 0]
    return [p for s in sources for t in sinks for p in nx.all_simple_paths(G, s, t)] + \
        [[v] for v in sources if v in sinks]


def _covers(path, cons, cov):
    edges = set(zip(path[:-1], path[1:]))
    return sum(1 for e in cons if e in edges) >= cov * len(cons) - 1e-9


def _brute_kfd(G, k, cons, cov, maxw):
    paths = _st_paths(G)
    flow = {e: G.edges[e]["flow"] for e in G.edges}
    for combo in itertools.combinations_with_replacement(range(len(paths)), k):
        for weights in itertools.product(range(maxw + 1), repeat=k):
            explained = dict.fromkeys(flow, 0)
            for p, w in zip(combo, weights):
                for e in zip(paths[p][:-1], paths[p][1:]):
                    explained[e] += w
            if explained != flow:
                continue
            if all(any(w >= 1 and _covers(paths[p], c, cov) for p, w in zip(combo, weights)) for c in cons):
                return True
    return False


@pytest.mark.parametrize("seed", range(10))
def test_brute_force_kfd(seed):
    rng = random.Random(500 + seed)
    G, paths = _random_instance(rng, maxw=3)
    cons = _random_constraints(rng, G, paths, rng.randint(0, 2)) if seed % 2 else []
    cov = 1 if seed % 4 < 2 else 0.6
    maxw = max(f for _, _, f in G.edges(data="flow"))
    w = fp.stDAG(G).get_width()
    for k in sorted({max(1, w - 1), w, w + 1}):
        if k > 3:
            continue
        truth = _brute_kfd(G, k, cons, cov, maxw)
        for name in ("off", "AB", "all"):
            value, _ = _solve("kfd", G, k, CONFIGS[name], "highs", cons, cov)
            assert (value == "feasible") == truth, (name, k, cons, cov, list(G.edges(data="flow")))


def _brute_klae(G, k, maxw):
    """kLAE with cover_every_edge: min sum |f - explained| over k paths covering every edge."""
    paths = _st_paths(G)
    flow = {e: G.edges[e]["flow"] for e in G.edges}
    best = None
    for combo in itertools.combinations_with_replacement(range(len(paths)), k):
        covered = set(e for p in combo for e in zip(paths[p][:-1], paths[p][1:]))
        if len(covered) != len(flow):
            continue
        for weights in itertools.product(range(maxw + 1), repeat=k):
            explained = dict.fromkeys(flow, 0)
            for p, w in zip(combo, weights):
                for e in zip(paths[p][:-1], paths[p][1:]):
                    explained[e] += w
            cost = sum(abs(flow[e] - explained[e]) for e in flow)
            if best is None or cost < best:
                best = cost
    return best


@pytest.mark.parametrize("seed", range(6))
def test_brute_force_klae_cover_every_edge(seed):
    rng = random.Random(700 + seed)
    G, _ = _random_instance(rng, noise=1, maxw=3)
    maxw = max(f for _, _, f in G.edges(data="flow"))
    w = fp.stDAG(G).get_width()
    for k in sorted({w, w + 1}):
        if k > 3:
            continue
        truth = _brute_klae(G, k, maxw)
        for name in ("off", "AB", "all"):
            m = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, cover_every_edge=True,
                                   optimization_options=dict(CONFIGS[name]), solver_options=_so("highs"))
            assert m.solve()
            assert m.get_objective_value() == pytest.approx(truth), (name, k)
            lb = m.solve_statistics.get("propagation_lower_bound")
            if lb is not None:
                assert lb <= truth + 1e-9


# ------------------------------------------------------------------------------------------------ C4, C5 and options
def test_mandatory_edges():
    # a -> b -> c -> d with a detour b -> x -> c: with coverage 2/3 of [(a,b),(b,c),(c,d)], (a,b) and (c,d) are mandatory
    G = _graph([("a", "b", 2), ("b", "c", 1), ("b", "x", 1), ("x", "c", 1), ("c", "d", 2)])
    cons = [[("a", "b"), ("b", "c"), ("c", "d")]]
    m = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int, subpath_constraints=cons,
                       subpath_constraints_coverage=0.6,
                       optimization_options={"optimize_with_greedy": False,
                                             "optimize_with_partial_coverage_mandatory_edges": True})
    assert sorted(sp.mandatory_edges(m, 0)) == [("a", "b"), ("c", "d")]
    assert m.solve()


def test_witness_order_not_with_lex_or_weight_order():
    G, paths = _random_instance(random.Random(3))
    cons = _random_constraints(random.Random(4), G, paths, 2)
    for extra, status in (({"optimize_with_symmetry_breaking_lexicographic_paths": True}, "lexicographic order"),
                          ({"optimize_with_symmetry_breaking_weight_order": True}, "weight order")):
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=4, weight_type=int, subpath_constraints=cons,
                               optimization_options={"optimize_with_witness_order_symmetry_breaking": True, **extra})
        assert status in m.solve_statistics["witness_order_status"]


def test_options_registered():
    from flowpaths.utils import optimizationoptions
    for key in sp.OPTION_KEYS:
        assert key in optimizationoptions.OPTIMIZATION_OPTIONS

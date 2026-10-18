"""
The candidate-path pool and its exact selection for MFD (flowpaths/utils/poolselection.py; MinFlowDecomp
optimize_with_pool_selection; flowpaths-paper notes/61):

- the selection ILP over a candidate set equals the brute-force minimum over that set (infeasible <-> infeasible);
- with an empty pool and j free paths it decides exact MFD (feasible iff OPT <= j, then OPT paths); with all
  source-to-sink paths as candidates its optimum is OPT; with candidates C + j free paths it equals the brute-force
  minimum over C plus at most j other paths;
- pool_decomposition (sources, selection, improvement moves) returns valid decompositions with at least OPT paths, and
  stops at a given lower bound;
- MinFlowDecomp has the same optimum with the option on and off (and in the auto mode), with HiGHS and Gurobi;
- the auto rule, the gates and the options.
"""
import itertools
import random
from fractions import Fraction

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import poolselection as ps

from test_contraction import gurobi_available

HIGHS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "time_limit": 60}
SOLVERS = [HIGHS] + ([GUROBI] if gurobi_available() else [])
CHEAP = {"sources": ("greedy", "greedy_variants", "catfish", "random"), "select_pool": True, "random_seeds": 3}


def random_flow(rng, n_min=4, n_max=7, k_max=4, w_max=5):
    """A random DAG on 0..n-1 whose flow is a sum of random 0 -> n-1 paths with random weights."""
    n = rng.randint(n_min, n_max)
    E = {(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.45} | {(i, i + 1) for i in range(n - 1)}
    succ = {i: sorted(j for (a, j) in E if a == i) for i in range(n)}
    flow = {e: 0 for e in E}
    for _ in range(rng.randint(1, k_max)):
        p, v = [0], 0
        while v != n - 1:
            v = rng.choice(succ[v])
            p.append(v)
        w = rng.randint(1, w_max)
        for e in zip(p, p[1:]):
            flow[e] += w
    G = nx.DiGraph()
    G.add_nodes_from(str(i) for i in range(n))
    for (u, v), f in flow.items():
        G.add_edge(str(u), str(v), flow=f)
    return G


def layered_flow(rng):
    """A layered DAG (source s, 3-4 layers of 2-3 nodes, sink t) whose flow is a sum of 3-7 random paths (weights
    1-9): paths cross often, so the positive-flow subgraph has many source-to-sink paths."""
    layers = [["s"]] + [[f"{i}_{j}" for j in range(rng.randint(2, 3))] for i in range(rng.randint(3, 4))] + [["t"]]
    flow = {}
    for _ in range(rng.randint(3, 7)):
        p = [rng.choice(layer) for layer in layers]
        if rng.random() < 0.3:
            del p[rng.randint(1, len(p) - 2)]
        w = rng.randint(1, 9)
        for e in zip(p, p[1:]):
            flow[e] = flow.get(e, 0) + w
    G = nx.DiGraph()
    for (u, v), f in flow.items():
        G.add_edge(u, v, flow=f)
    return G


def flows_of(G):
    return {(u, v): d["flow"] for u, v, d in G.edges(data=True)}


def positive_paths(G):
    flows = flows_of(G)
    srcs = [v for v in G if G.in_degree(v) == 0]
    snks = [v for v in G if G.out_degree(v) == 0]
    return sorted({tuple(p) for s in srcs for t in snks for p in nx.all_simple_paths(G, s, t)
                   if all(flows[e] > 0 for e in zip(p, p[1:]))})


def _positive_integer_solution(A, b, caps):
    """Is there an integer w with 1 <= w_i <= caps[i] and A w = b? (exact elimination over the rationals, the free
    variables enumerated)"""
    m, k = len(A), len(caps)
    M = [[Fraction(x) for x in row] + [Fraction(bi)] for row, bi in zip(A, b)]
    piv, r = [], 0
    for c in range(k):
        p = next((i for i in range(r, m) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        M[r] = [x / M[r][c] for x in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
        if r == m:
            break
    if any(M[i][k] != 0 for i in range(r, m)):
        return False
    free = [c for c in range(k) if c not in piv]
    for vals in itertools.product(*[range(1, caps[c] + 1) for c in free]):
        a = dict(zip(free, vals))
        if all((v := M[i][k] - sum(M[i][f] * a[f] for f in free)).denominator == 1 and 1 <= v <= caps[c]
               for i, c in enumerate(piv)):
            return True
    return False


def brute_min(G, paths, fixed=None, max_extra=None):
    """The minimum number of the given paths with positive integer weights explaining the flow, or None (subsets in
    increasing size; with `fixed` and `max_extra`: at most `max_extra` paths outside `fixed`)."""
    pos = [e for e in G.edges() if G.edges[e]["flow"] > 0]
    if not pos:
        return 0
    pe = [(p, set(zip(p, p[1:]))) for p in paths]
    b = [G.edges[e]["flow"] for e in pos]
    for k in range(1, len(pe) + 1):
        for S in itertools.combinations(range(len(pe)), k):
            if fixed is not None and sum(1 for i in S if pe[i][0] not in fixed) > max_extra:
                continue
            if set().union(*(pe[i][1] for i in S)) != set(pos):
                continue
            A = [[1 if e in pe[i][1] else 0 for i in S] for e in pos]
            caps = [min(G.edges[e]["flow"] for e in pe[i][1]) for i in S]
            if _positive_integer_solution(A, b, caps):
                return k
    return None


def assert_decomposition(G, paths, weights):
    acc = {e: 0 for e in G.edges()}
    for p, w in zip(paths, weights):
        assert w >= 1 and int(w) == w
        assert G.in_degree(p[0]) == 0 and G.out_degree(p[-1]) == 0
        for e in zip(p, p[1:]):
            acc[e] += w
    assert all(acc[e] == G.edges[e]["flow"] for e in G.edges())


def instances(seed, n):
    """Layered (70%) or random DAG flows with at most 12 positive source-to-sink paths; at least a third of them with
    the greedy decomposition above the optimum."""
    from flowpaths import stdag
    rng = random.Random(seed)
    out, above = [], 0
    while len(out) < n:
        G = layered_flow(rng) if rng.random() < 0.7 else random_flow(rng)
        P = positive_paths(G)
        if len(P) > 12:
            continue
        greedy = len(stdag.stDAG(G).decompose_using_max_bottleneck("flow")[0])
        is_above = greedy > brute_min(G, P)
        if not is_above and above < (len(out) + 1) // 3:
            continue
        above += is_above
        out.append((G, P, rng.random()))
    return out


@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_selection_equals_brute_force(so):
    rng = random.Random(7)
    for G, P, _ in instances(1, 25):
        flows = flows_of(G)
        C = [p for p in P if rng.random() < 0.6]
        pool = ps.PathPool(G, flows)
        for p in C:
            pool.add(list(p), "c")
        res = ps.solve_selection(pool, flows, so, 30)
        assert res["num_paths"] == brute_min(G, C)
        if res["paths"] is not None:
            assert_decomposition(G, res["paths"], res["weights"])
        # all paths: the optimum is OPT
        full = ps.PathPool(G, flows)
        for p in P:
            full.add(list(p), "all")
        opt = brute_min(G, P)
        assert ps.solve_selection(full, flows, so, 30)["num_paths"] == opt
        assert ps.solve_selection(full, flows, so, 30, lowerbound=opt)["num_paths"] == opt
        # empty pool + j free paths: exact MFD (feasible iff OPT <= j)
        empty = ps.PathPool(G, flows)
        for j in (1, 2, 3):
            res = ps.solve_selection(empty, flows, so, 30, free_paths=j)
            assert res["num_paths"] == (opt if opt <= j else None)
            if res["paths"] is not None:
                assert_decomposition(G, res["paths"], res["weights"])
        # C + j free paths: the minimum over C plus at most j other paths
        for j in (1, 2):
            exp = brute_min(G, P, fixed=set(C), max_extra=j)
            res = ps.solve_selection(pool, flows, so, 30, free_paths=j)
            assert res["num_paths"] == exp
            if res["paths"] is not None:
                assert_decomposition(G, res["paths"], res["weights"])


@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_pool_decomposition_valid_and_bounded(so):
    for G, P, _ in instances(2, 15):
        flows = flows_of(G)
        opt = brute_min(G, P)
        for lb in (None, opt):
            best, pool, _ = ps.pool_decomposition(G, "flow", flows, so, 10, CHEAP, lb, {})
            assert best is not None
            assert_decomposition(G, best["paths"], best["weights"])
            assert len(best["paths"]) >= opt
            assert all(tuple(p) in pool.index for p in best["paths"])


@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_mfd_same_optimum_with_pool_selection(so):
    for G, P, _ in instances(3, 15):
        opt = brute_min(G, P)
        for opts in ({"optimize_with_pool_selection": True, "optimize_with_greedy": False},
                     {"optimize_with_pool_selection": True, "optimize_with_mfdw": True, "optimize_with_catfish": True},
                     {"mode": "auto"}, {"mode": "auto", "optimize_with_pool_selection": False}):
            m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=opts, solver_options=so)
            m.solve()
            assert m.is_solved() and m.is_valid_solution()
            sol = m.get_solution()
            assert len(sol["paths"]) == opt
            assert_decomposition(G, sol["paths"], sol["weights"])


def test_loop_returns_the_pool_decomposition():
    # a graph where the greedy needs more paths than the optimum: the pool's decomposition is the incumbent
    rng = random.Random(11)
    found = 0
    for _ in range(200):
        G = layered_flow(rng)
        m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=HIGHS,
                             optimization_options={"optimize_with_pool_selection": True, "use_safe_lists_lowerbound": False})
        m.solve()
        assert m.is_solved() and m.is_valid_solution()
        stats = m._bounds_statistics
        if stats.get("pool_selection_status") == "ok" and m._pool_model is not None:
            k = len(m._pool_model.get_solution()["paths"])
            assert len(m.get_solution()["paths"]) <= k
            found += 1
    assert found > 0


def test_gates_and_options():
    from flowpaths.utils import optimizationoptions as oo
    for key in ("optimize_with_pool_selection", "pool_selection_time_limit", "pool_selection_time_fraction",
                "pool_selection_options"):
        assert key in oo.OPTIMIZATION_OPTIONS
    rng = random.Random(5)
    G = random_flow(rng, 6, 8, 5, 9)
    # subpath constraints: skipped
    some_path = list(positive_paths(G)[0])
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=[list(zip(some_path, some_path[1:]))[:1]],
                         optimization_options={"optimize_with_pool_selection": True}, solver_options=HIGHS)
    m.solve()
    assert m.is_solved()
    assert m._bounds_statistics.get("pool_selection_status", "").startswith("skipped")
    # no time: skipped
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=HIGHS,
                         optimization_options={"optimize_with_pool_selection": True, "pool_selection_time_limit": 0,
                                               "use_safe_lists_lowerbound": False, "optimize_with_greedy": False})
    m.solve()
    assert m.is_solved()
    st = m._bounds_statistics.get("pool_selection_status")
    assert st is None or st.startswith("skipped")


def test_auto_rule():
    from flowpaths.utils import automode
    names = [r.name for r in automode.AUTO_RULES]
    assert "pool_selection" in names and names.index("pool_selection") == names.index("catfish") + 1
    rule = automode.AUTO_RULES[names.index("pool_selection")]
    base = {"has_constraints": False, "weight_type": "int", "gap": 3, "ub": 8, "lb": 5}
    assert rule.decide(base)[0] == {"optimize_with_pool_selection": True}
    assert rule.decide(dict(base, gap=0, ub=5))[0] == {"optimize_with_pool_selection": False}
    assert rule.decide(dict(base, has_constraints=True))[0] == {"optimize_with_pool_selection": False}
    assert rule.decide(dict(base, weight_type="float"))[0] == {"optimize_with_pool_selection": False}


@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_group_redecomposition_move(so):
    # a decomposition with a path split into two copies: the paths through one of its edges are re-decomposed with
    # fewer paths, and the result is still a decomposition of the flow
    from flowpaths import stdag
    checked = 0
    for G, P, _ in instances(4, 15):
        paths, weights = stdag.stDAG(G).decompose_using_max_bottleneck("flow")
        paths, weights = [list(p) for p in paths], list(weights)
        i = max(range(len(paths)), key=lambda t: weights[t])
        if weights[i] < 2:
            continue
        w = weights[i]
        split = {"paths": paths + [list(paths[i])], "weights": weights[:i] + [w // 2] + weights[i + 1:] + [w - w // 2]}
        assert_decomposition(G, split["paths"], split["weights"])
        out = ps.redecompose_groups(G, "flow", split, so, deadline=__import__("time").perf_counter() + 30)
        assert_decomposition(G, out["paths"], out["weights"])
        assert len(out["paths"]) <= len(paths)
        checked += 1
    assert checked > 5

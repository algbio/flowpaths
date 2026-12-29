"""
Tests of the selection of the safe lists fixed to distinct paths (walks) (flowpaths/utils/safeselection.py, options
`safe_lists_selection`, `safe_lists_selection_time_limit`) and of the safe-lists lower bound of MinFlowDecomp
(`use_safe_lists_lowerbound`):

- the bitset compatibility test equals "some s-t path contains both lists" (brute force on small DAGs; with cycles it
  is implied by "some walk contains both");
- the number of edges fixed to 0 in a layer equals the one fixed by the models;
- the exact selections are optimal (brute force), pairwise incompatible, never worse than the antichain, on both
  branches (poset of contiguous paths, clique search; also the MIP fallback);
- the models: the same optimum with every selection method (MFD with and without subpath constraints and the lower
  bound, kLAE, kMPE, MinPathsMinDiscordantNodes, MFD with cycles), HiGHS and Gurobi;
- the default of every model, the alias `largest_antichain`, the option validation and registration;
- the lower bound: sound, and above the width on examples with flow-safe paths and with subpath constraints.
"""

import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import safeselection as ss


def _gurobi_available():
    try:
        import gurobipy  # noqa: F401
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


HIGHS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "time_limit": 60}
SOLVERS = [HIGHS] + ([GUROBI] if _gurobi_available() else [])
EXACT = ["incompatible_count", "incompatible_weight", "incompatible_lex"]
ALL_METHODS = ["antichain", "largest_antichain"] + EXACT


def random_graph(seed, n=None, num_paths=None):
    """A DAG that is the union of random weighted paths from 0 to n-1 (edge and node flows); returns (G, paths)."""
    rnd = random.Random(seed)
    n = n or rnd.randint(7, 11)
    num_paths = num_paths or rnd.randint(3, 6)
    G = nx.DiGraph()
    G.graph["id"] = f"rg{seed}"
    paths = []
    for _ in range(num_paths):
        path = [0] + sorted(rnd.sample(range(1, n - 1), rnd.randint(1, min(5, n - 2)))) + [n - 1]
        w = rnd.randint(1, 12)
        paths.append([str(v) for v in path])
        for u, v in zip(path[:-1], path[1:]):
            G.add_edge(str(u), str(v))
            G[str(u)][str(v)]["flow"] = G[str(u)][str(v)].get("flow", 0) + w
        for v in path:
            G.nodes[str(v)]["flow"] = G.nodes[str(v)].get("flow", 0) + w
    return G, paths


def random_cyclic_graph(seed):
    """A graph that is the union of 2-4 weighted walks from 0 to n-1, some around cycles; returns (G, walks)."""
    rnd = random.Random(seed)
    n = rnd.randint(5, 8)
    G = nx.DiGraph()
    G.graph["id"] = f"rc{seed}"
    back_edges = [(j, i) for j in range(1, n - 1) for i in range(1, j + 1) if rnd.random() < 0.25] or [(n - 2, 1)]
    walks = []
    for _ in range(rnd.randint(2, 4)):
        w = rnd.randint(1, 9)
        walk, v, steps = [0], 0, 0
        while v != n - 1:
            back = [e for e in back_edges if e[0] == v]
            if back and rnd.random() < 0.3 and steps < 10:
                v = rnd.choice(back)[1]
            else:
                v = rnd.randint(v + 1, min(n - 1, v + 3))
            walk.append(v)
            steps += 1
        walks.append([str(x) for x in walk])
        for a, b in zip(walk[:-1], walk[1:]):
            G.add_edge(str(a), str(b))
            G[str(a)][str(b)]["flow"] = G[str(a)][str(b)].get("flow", 0) + w
    return G, walks


def st_paths(stG):
    return [list(zip(p[:-1], p[1:])) for p in nx.all_simple_paths(stG, stG.source, stG.sink)]


def random_lists(stG, seed, num=12, contiguous=False):
    """Random lists of edges: subsequences (or subpaths) of s-t paths, and some random edge sets (non-chains)."""
    rnd = random.Random(seed)
    paths = st_paths(stG)
    edges = list(stG.edges())
    lists = []
    for _ in range(num):
        p = rnd.choice(paths)
        if contiguous:
            a = rnd.randrange(len(p))
            b = rnd.randint(a + 1, len(p))
            lists.append(p[a:b])
        elif rnd.random() < 0.85:
            r = rnd.randint(1, min(4, len(p)))
            lists.append([p[i] for i in sorted(rnd.sample(range(len(p)), r))])
        else:
            lists.append(rnd.sample(edges, min(2, len(edges))))
    return lists


def brute_compatible(paths, A, B):
    return any(set(A) <= set(p) and set(B) <= set(p) for p in paths)


def chain_lists(cp):
    return [i for i in range(len(cp.lists)) if cp.compatible(i, i)]


def brute_best(cp, weights):
    n = len(cp.lists)
    best = 0
    for r in range(n, 0, -1):
        for subset in itertools.combinations(range(n), r):
            if all(not cp.compatible(a, b) for a, b in itertools.combinations(subset, 2)):
                best = max(best, sum(weights[a] for a in subset))
    return best


# ------------------------------------------------------------------------------------------------ compatibility
@pytest.mark.parametrize("seed", range(30))
def test_compatibility_bruteforce(seed):
    G, _ = random_graph(seed)
    stG = fp.stDAG(G)
    lists = random_lists(stG, seed)
    cp = ss.ListCompatibility(stG, lists)
    paths = st_paths(stG)
    for i, j in itertools.product(range(len(lists)), repeat=2):
        chain_i = brute_compatible(paths, lists[i], lists[i])
        chain_j = brute_compatible(paths, lists[j], lists[j])
        if chain_i and chain_j:
            assert cp.compatible(i, j) == brute_compatible(paths, lists[i], lists[j]), (lists[i], lists[j])
        # a list that is not a chain is incompatible with everything (in particular with itself)
        if not chain_i:
            assert not cp.compatible(i, i)


@pytest.mark.parametrize("seed", range(20))
def test_compatibility_cycles_is_sound(seed):
    # With cycles: if some walk contains both lists (as edge sets), the test says compatible
    G, walks = random_cyclic_graph(seed)
    stG = fp.stDiGraph(G)
    rnd = random.Random(seed)
    walk_edges = [[(stG.source, w[0])] + list(zip(w[:-1], w[1:])) + [(w[-1], stG.sink)] for w in walks]
    lists = []
    for _ in range(10):
        w = rnd.choice(walk_edges)
        r = rnd.randint(1, min(4, len(w)))
        lists.append([w[i] for i in sorted(rnd.sample(range(len(w)), r))])
    cp = ss.ListCompatibility(stG, lists)
    for i, j in itertools.product(range(len(lists)), repeat=2):
        if any(set(lists[i]) | set(lists[j]) <= set(w) for w in walk_edges):
            assert cp.compatible(i, j)


# ------------------------------------------------------------------------------------------------ exact selection
@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("contiguous", [False, True])
def test_exact_selection_is_optimal(seed, contiguous):
    G, _ = random_graph(seed)
    stG = fp.stDAG(G)
    lists = random_lists(stG, seed, num=10, contiguous=contiguous)
    cp0 = ss.ListCompatibility(stG, lists)
    lists = [lists[i] for i in chain_lists(cp0)]  # the safe lists of the models are chains
    cp = ss.ListCompatibility(stG, lists)
    lengths = [len(l) for l in lists]
    fixed = [cp.ones(i) + cp.zeros(i) for i in range(len(lists))]
    for method, weights in [("incompatible_count", [1] * len(lists)), ("incompatible_weight", fixed)]:
        stats = {}
        selected = ss.select(cp, method, lengths, True, [], time_limit=None, stats=stats)
        assert all(not cp.compatible(a, b) for a, b in itertools.combinations(selected, 2))
        assert sum(weights[i] for i in selected) == brute_best(cp, weights), (method, stats)
        assert stats["safe_lists_selection_status"] == "optimal"
        if contiguous:
            assert stats["safe_lists_selection_algorithm"] == "poset"
    # lexicographic: the maximum count, and among those the maximum number of fixed variables
    selected = ss.select(cp, "incompatible_lex", lengths, True, [], time_limit=None)
    assert len(selected) == brute_best(cp, [1] * len(lists))
    big = sum(fixed) + 1
    assert sum(big + fixed[i] for i in selected) == brute_best(cp, [big + f for f in fixed])


def test_max_weight_clique_matches_networkx():
    for seed in range(30):
        rnd = random.Random(seed)
        n = rnd.randint(1, 18)
        H = nx.gnp_random_graph(n, rnd.uniform(0.2, 0.9), seed=seed)
        weights = [rnd.randint(1, 9) for _ in range(n)]
        adj = [sum(1 << j for j in H.neighbors(i)) for i in range(n)]
        for i in range(n):
            H.nodes[i]["w"] = weights[i]
        _, best = nx.max_weight_clique(H, weight="w")
        for solve in (ss.max_weight_clique, ss.max_weight_clique_ilp):
            clique, optimal = solve(adj, weights)
            assert optimal
            assert all(H.has_edge(a, b) for a, b in itertools.combinations(clique, 2))
            assert sum(weights[v] for v in clique) == best, solve.__name__


def test_time_limit_keeps_initial():
    # with no time, the result is (at least) the initial (antichain) set
    G, _ = random_graph(3)
    stG = fp.stDAG(G)
    lists = random_lists(stG, 3, num=10)
    cp = ss.ListCompatibility(stG, lists)
    initial = [chain_lists(cp)[0]]
    selected = ss.select(cp, "incompatible_count", [len(l) for l in lists], True, initial, time_limit=0.0)
    assert len(selected) >= 1


def test_select_from_pool_skips_empty_lists():
    G, _ = random_graph(4)
    stG = fp.stDAG(G)
    lists = [[]] + random_lists(stG, 4, num=6, contiguous=True) + [[]]
    selected = ss.select_from_pool(stG, lists, [], "incompatible_lex", True)
    assert selected and all(lists[i] for i in selected)


@pytest.mark.parametrize("seed", range(10))
def test_zeros_match_model(seed):
    # the zeros counted by the selection are the edges the model fixes to 0 in the layer of the list
    G, _ = random_graph(seed)
    k = fp.stDAG(G).get_width() + 1
    m = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS,
                       optimization_options={"optimize_with_greedy": False})
    cp = ss.ListCompatibility(m.G_model, m.paths_to_fix)
    for i in range(min(k, len(m.paths_to_fix))):
        assert cp.zeros(i) == sum(1 for (u, v, j) in m.edges_set_to_zero if j == i)


@pytest.mark.parametrize("seed", range(8))
def test_zeros_match_walk_model(seed):
    G, _ = random_cyclic_graph(seed)
    m = fp.kFlowDecompCycles(G, flow_attr="flow", k=4, weight_type=int, solver_options=HIGHS,
                             optimization_options={"safe_lists_selection": "incompatible_lex"})
    cp = ss.ListCompatibility(m.G_model, m.walks_to_fix)
    for i in range(min(4, len(m.walks_to_fix))):
        assert cp.zeros(i) == sum(1 for (u, v, j) in m.edges_set_to_zero if j == i)


def test_exact_at_least_antichain_on_models():
    larger = 0
    for seed in range(20):
        G, _ = random_graph(seed, n=12, num_paths=6)
        k = fp.stDAG(G).get_width()
        counts = {}
        for method in ALL_METHODS:
            m = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS,
                               optimization_options={"optimize_with_greedy": False, "safe_lists_selection": method})
            counts[method] = len(m.paths_to_fix)
            cp = ss.ListCompatibility(m.G_model, m.paths_to_fix)
            assert all(not cp.compatible(a, b) for a, b in itertools.combinations(range(len(m.paths_to_fix)), 2))
        assert counts["incompatible_count"] >= counts["largest_antichain"]
        assert counts["incompatible_count"] >= counts["antichain"]
        assert counts["incompatible_lex"] == counts["incompatible_count"]
        larger += counts["incompatible_lex"] > counts["antichain"]
    assert larger >= 1


# ------------------------------------------------------------------------------------------------ same optimum
def mfd_value(G, opts, so, **kw):
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=opts, solver_options=so, **kw)
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    return len(m.get_solution()["paths"]), m


@pytest.mark.parametrize("seed", range(15))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_mfd_same_optimum(seed, so):
    G, _ = random_graph(100 + seed)
    base, _ = mfd_value(G, {"optimize_with_greedy": False, "safe_lists_selection": "antichain",
                            "use_safe_lists_lowerbound": False}, so)
    for method in [None] + ALL_METHODS:
        for extra in [{}, {"use_safe_lists_lowerbound": False}]:
            opts = {"optimize_with_greedy": False, **extra}
            if method is not None:
                opts["safe_lists_selection"] = method
            value, _ = mfd_value(G, opts, so)
            assert value == base, (method, extra)


def random_subpaths(paths, seed, num=3):
    rnd = random.Random(seed)
    constraints = []
    for _ in range(num):
        p = rnd.choice(paths)
        if len(p) < 3:
            continue
        a = rnd.randrange(len(p) - 2)
        b = rnd.randint(a + 2, min(len(p), a + 4))
        constraints.append(list(zip(p[a:b - 1], p[a + 1:b])))
    return constraints


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_mfd_subpath_constraints_same_optimum(seed, so):
    G, paths = random_graph(200 + seed)
    constraints = random_subpaths(paths, seed)
    base, _ = mfd_value(G, {"optimize_with_greedy": False, "optimize_with_safe_sequences": False,
                            "optimize_with_flow_safe_paths": False,
                            "optimize_with_subpath_constraints_as_safe_sequences": False,
                            "use_safe_lists_lowerbound": False}, so, subpath_constraints=constraints)
    for method in [None] + ALL_METHODS:
        for extra in [{}, {"use_safe_lists_lowerbound": False}]:
            opts = {"optimize_with_greedy": False, **extra}
            if method is not None:
                opts["safe_lists_selection"] = method
            value, _ = mfd_value(G, opts, so, subpath_constraints=constraints)
            assert value == base, (method, extra)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_klae_kmpe_same_optimum(seed, so):
    G, paths = random_graph(300 + seed)
    rnd = random.Random(seed)
    for u, v in G.edges():
        G[u][v]["flow"] = max(0, G[u][v]["flow"] + rnd.randint(-2, 2))
    k = max(1, fp.stDAG(G).get_width())
    constraints = random_subpaths(paths, seed, num=2)
    for cls, kw in [(fp.kLeastAbsErrors, {}), (fp.kMinPathError, {}),
                    (fp.kLeastAbsErrors, {"subpath_constraints": constraints})]:
        values = []
        for method in [None, "antichain"] + EXACT:
            opts = {} if method is None else {"safe_lists_selection": method}
            m = cls(G, flow_attr="flow", k=k, weight_type=int, optimization_options=opts, solver_options=so, **kw)
            m.solve()
            assert m.is_solved()
            values.append(round(m.get_objective_value(), 6))
        assert len(set(values)) == 1, (cls.__name__, values)


def _dn_milp(model):
    # the optimum of the MILPs and the number of paths (see tests/test_constraint_closure.py)
    if not model._is_componentized:
        return round(model.model.get_objective_value(), 6), model.model.k
    return (round(sum(m.model.get_objective_value() for m in model._component_models), 6),
            sum(m.model.k for m in model._component_models))


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_discordant_nodes_same_optimum(seed, so):
    G, paths = random_graph(400 + seed)
    rnd = random.Random(seed)
    for v in G.nodes():
        G.nodes[v]["flow"] = max(1, G.nodes[v]["flow"] + rnd.randint(-3, 3))
    constraints = [p[1:4] for p in paths[:2] if len(p) >= 5]
    values = []
    for method in [None, "antichain", "incompatible_lex"]:
        opts = {} if method is None else {"safe_lists_selection": method}
        m = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=constraints,
                                          optimization_options=opts, solver_options=so)
        assert m.solve()
        assert m.is_valid_solution()
        values.append(_dn_milp(m))
    assert len(set(values)) == 1, values


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_cycles_same_optimum(seed, so):
    G, _ = random_cyclic_graph(seed)
    values = []
    for method in [None] + ALL_METHODS:
        opts = {} if method is None else {"safe_lists_selection": method}
        m = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=int, optimization_options=opts, solver_options=so)
        m.solve()
        assert m.is_solved() and m.is_valid_solution()
        values.append(len(m.get_solution()["walks"]))
    assert len(set(values)) == 1, values
    for method in ["antichain", "incompatible_lex"]:
        m = fp.kFlowDecompCycles(G, flow_attr="flow", k=values[0], weight_type=int, solver_options=so,
                                 optimization_options={"safe_lists_selection": method})
        m.solve()
        assert m.is_solved() and m.is_valid_solution()


# ------------------------------------------------------------------------------------------------ defaults, options
def test_defaults_per_model():
    G, _ = random_graph(5, n=10)
    k = fp.stDAG(G).get_width()
    no_greedy = {"optimize_with_greedy": False}
    no_certificate = {"optimize_with_exact_flow_certificate": False}
    lex = "default of {}: incompatible_lex"
    for model, name in [
        (fp.kFlowDecomp(G, flow_attr="flow", k=k, optimization_options=no_greedy), "kFlowDecomp"),
        (fp.kLeastAbsErrors(G, flow_attr="flow", k=k, optimization_options=no_certificate), "kLeastAbsErrors"),
        (fp.kMinPathError(G, flow_attr="flow", k=k, optimization_options=no_certificate), "kMinPathError"),
        (fp.kMinDiscordantNodes(G, flow_attr="flow", k=k), "kMinDiscordantNodes"),
    ]:
        assert model.safe_lists_selection == "incompatible_lex"
        assert model.solve_statistics["safe_lists_selection"] == lex.format(name)
        if model.paths_to_fix:
            assert "safe_lists_selection_incompatible_lex" in model.solve_statistics["optimizations_applied"]
            assert model.solve_statistics["safe_lists_selection_status"] == "optimal"
    for model in [fp.kLeastSquares(G, flow_attr="flow", k=k), fp.kPathCover(G, k=k)]:
        assert model.safe_lists_selection == "antichain"
        assert "safe_lists_selection_incompatible_lex" not in model.solve_statistics["optimizations_applied"]
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float, optimization_options=no_greedy)
    m.solve()
    assert m.solve_statistics["safe_lists_selection"] == "default of kFlowDecomp: incompatible_lex"
    # walks: MinFlowDecompCycles passes incompatible_lex to its kFlowDecompCycles models; the others keep antichain
    C, _ = random_cyclic_graph(2)
    m = fp.MinFlowDecompCycles(C, flow_attr="flow")
    m.solve()
    assert m.solve_statistics["safe_lists_selection"] == "given: incompatible_lex"
    assert fp.kFlowDecompCycles(C, flow_attr="flow", k=3).safe_lists_selection == "antichain"
    assert fp.kLeastAbsErrorsCycles(C, flow_attr="flow", k=3).safe_lists_selection == "antichain"
    # a given selection is kept
    m = fp.MinFlowDecompCycles(C, flow_attr="flow", optimization_options={"safe_lists_selection": "antichain"})
    m.solve()
    assert m.solve_statistics["safe_lists_selection"] == "given: antichain"


def test_largest_antichain_alias():
    G, _ = random_graph(5, n=12)
    k = fp.stDAG(G).get_width()
    a = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS,
                       optimization_options={"optimize_with_greedy": False, "optimize_with_safety_from_largest_antichain": True})
    b = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS,
                       optimization_options={"optimize_with_greedy": False, "safe_lists_selection": "largest_antichain"})
    assert a.safe_lists_selection == b.safe_lists_selection == "largest_antichain"
    strip = lambda m: [[e for e in p if e[0] != m.G_model.source and e[1] != m.G_model.sink] for p in m.paths_to_fix]
    assert strip(a) == strip(b)
    assert "optimize_with_safety_from_largest_antichain" in b.solve_statistics["optimizations_applied"]
    # the explicit selection wins over the older option
    c = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS,
                       optimization_options={"optimize_with_greedy": False, "optimize_with_safety_from_largest_antichain": True,
                                             "safe_lists_selection": "incompatible_count"})
    assert c.safe_lists_selection == "incompatible_count"
    assert "safe_lists_selection_incompatible_count" in c.solve_statistics["optimizations_applied"]
    assert "optimize_with_safety_from_largest_antichain" not in c.solve_statistics["optimizations_applied"]
    with pytest.raises(ValueError):
        fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS,
                       optimization_options={"safe_lists_selection": "maximum"})


def test_options_registered():
    from flowpaths.utils import optimizationoptions
    for key in ("safe_lists_selection", "safe_lists_selection_time_limit", "use_safe_lists_lowerbound"):
        assert key in optimizationoptions.OPTIMIZATION_OPTIONS


# ------------------------------------------------------------------------------------------------ lower bound
def graph_from(flows: dict, name="g") -> nx.DiGraph:
    G = nx.DiGraph()
    G.graph["id"] = name
    for (u, v), f in flows.items():
        G.add_edge(str(u), str(v), flow=f)
    return G


# Width 3, the other lower bounds of MinFlowDecomp give 3, the optimum is 4: four pairwise-incompatible flow-safe paths
FLOW_SAFE_PATHS_EXAMPLE = {(0, 1): 24, (0, 2): 19, (0, 5): 8, (1, 2): 24, (2, 5): 43, (5, 6): 15, (5, 7): 36, (6, 7): 15}


@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_lower_bound_flow_safe_paths(so):
    G = graph_from(FLOW_SAFE_PATHS_EXAMPLE)
    assert fp.stDAG(G).get_width() == 3
    no_split = {"use_split_weights_lowerbound": False, "optimize_with_split_weights": False,
                "use_mandatory_free_lowerbound": False, "optimize_with_anchored_split": False}
    off, m_off = mfd_value(G, {"optimize_with_greedy": False, "use_safe_lists_lowerbound": False, **no_split}, so)
    assert off == 4 and "safe_lists_lowerbound" not in m_off.solve_statistics
    value, m = mfd_value(G, {"optimize_with_greedy": False, "use_safe_lists_lowerbound": True, **no_split}, so)
    assert value == 4
    assert m.solve_statistics["safe_lists_lowerbound"] == 4
    assert m.solve_statistics["safe_lists_lowerbound_improved"] == 1
    assert m.get_lowerbound_k() == 4


def test_lower_bound_subpath_constraints():
    # width 2: a1, a2 -> u -> v -> b1, b2; the four constraints a_i u v b_j are pairwise incompatible, so k >= 4
    flows = {("s", "a1"): 4, ("s", "a2"): 4, ("a1", "u"): 4, ("a2", "u"): 4, ("u", "v"): 8, ("v", "b1"): 4,
             ("v", "b2"): 4, ("b1", "t"): 4, ("b2", "t"): 4}
    G = graph_from(flows)
    constraints = [[(a, "u"), ("u", "v"), ("v", b)] for a in ("a1", "a2") for b in ("b1", "b2")]
    plain = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=HIGHS, subpath_constraints=constraints)
    assert plain.get_lowerbound_k() == 2
    value, m = mfd_value(G, {}, HIGHS, subpath_constraints=constraints)
    assert value == 4 and m.solve_statistics["safe_lists_lowerbound"] == 4
    # with the antichain selection, the lists fixed are pairwise incompatible too, but fewer can be found
    value, m = mfd_value(G, {"safe_lists_selection": "antichain"}, HIGHS, subpath_constraints=constraints)
    assert value == 4


@pytest.mark.parametrize("seed", range(25))
def test_lower_bound_is_sound(seed):
    # the bound never exceeds the optimum (with and without subpath constraints)
    G, paths = random_graph(500 + seed)
    constraints = random_subpaths(paths, seed) if seed % 2 else []
    value, m = mfd_value(G, {"optimize_with_greedy": False}, HIGHS, subpath_constraints=constraints)
    assert m.solve_statistics.get("safe_lists_lowerbound", 0) <= value
    value_off, _ = mfd_value(G, {"optimize_with_greedy": False, "use_safe_lists_lowerbound": False}, HIGHS,
                             subpath_constraints=constraints)
    assert value == value_off


@pytest.fixture(autouse=True)
def _without_affine_decomposition(monkeypatch):
    # These tests inspect the loop over k of MinFlowDecomp, which the route-exchange decomposition (default on for
    # small integer instances, solved before the loop) would bypass; it is tested in test_affine_decomposition.py
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_affine_decomposition", False)

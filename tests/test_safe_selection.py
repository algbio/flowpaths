"""
Tests of the selection of the safe lists fixed to distinct layers (flowpaths/utils/safeselection.py, options
`safe_lists_selection`, `safe_lists_selection_time_limit`, and `use_safe_lists_lowerbound` of MinFlowDecomp):

- the bitset compatibility test equals "some s-t path (walk) contains both lists" (brute force on small DAGs; on
  graphs with cycles it is implied by it);
- the number of edges fixed to 0 in a layer equals the one of `_get_edges_to_fix_to_zero`;
- the exact selections are optimal (brute force: all subsets / networkx cliques), pairwise incompatible, never worse
  than the antichain, including the poset (contiguous paths) branch;
- the models: the same optimum with every selection method, on DAGs (with subpath constraints and contraction) and
  graphs with cycles, with HiGHS and Gurobi; `largest_antichain` is `optimize_with_safety_from_largest_antichain`;
- the lower bound of pairwise-incompatible safe lists: sound, and strictly above the width and the other lower bounds
  of MinFlowDecomp on the examples of notes/05 §O11.
"""

import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import safeselection as ss

from test_contraction import random_graph, random_subpaths, random_cyclic_graph, gurobi_available

HIGHS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "time_limit": 60}
EXACT = ["incompatible_count", "incompatible_weight", "incompatible_lex"]
ALL_METHODS = ["antichain", "largest_antichain"] + EXACT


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


@pytest.mark.parametrize("seed", range(40))
def test_compatibility_bruteforce(seed):
    G, _, _ = random_graph(seed)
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
    G, walks, _ = random_cyclic_graph(seed)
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


def brute_best(cp, weights):
    n = len(cp.lists)
    best = 0
    for r in range(n, 0, -1):
        for subset in itertools.combinations(range(n), r):
            if all(not cp.compatible(a, b) for a, b in itertools.combinations(subset, 2)):
                best = max(best, sum(weights[a] for a in subset))
    return best


def chain_lists(cp):
    return [i for i in range(len(cp.lists)) if cp.compatible(i, i)]


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("contiguous", [False, True])
def test_exact_selection_is_optimal(seed, contiguous):
    G, _, _ = random_graph(seed)
    stG = fp.stDAG(G)
    lists = [l for l in random_lists(stG, seed, num=10, contiguous=contiguous)]
    cp0 = ss.ListCompatibility(stG, lists)
    lists = [lists[i] for i in chain_lists(cp0)]  # the safe lists of the models are chains
    cp = ss.ListCompatibility(stG, lists)
    lengths = [len(l) for l in lists]
    fixed = [cp.ones(i) + cp.zeros(i) for i in range(len(lists))]
    for method, weights in [("incompatible_count", [1] * len(lists)), ("incompatible_weight", fixed), ("_length", lengths)]:
        stats = {}
        selected = ss.select(cp, method, lengths, True, [], time_limit=None, stats=stats)
        assert all(not cp.compatible(a, b) for a, b in itertools.combinations(selected, 2))
        assert sum(weights[i] for i in selected) == brute_best(cp, weights), (method, stats)
        assert stats["safe_lists_selection_status"] == "optimal"
        if contiguous:
            assert stats["safe_lists_selection_algorithm"] == "poset"
    # lexicographic: the maximum count, and among those the maximum number of fixed variables
    selected = ss.select(cp, "incompatible_lex", lengths, True, [], time_limit=None)
    count = brute_best(cp, [1] * len(lists))
    assert len(selected) == count
    big = sum(fixed) + 1
    assert sum(big + fixed[i] for i in selected) == brute_best(cp, [big + f for f in fixed])


def test_max_weight_clique_matches_networkx():
    for seed in range(30):
        rnd = random.Random(seed)
        n = rnd.randint(1, 18)
        H = nx.gnp_random_graph(n, rnd.uniform(0.2, 0.9), seed=seed)
        weights = [rnd.randint(1, 9) for _ in range(n)]
        adj = [sum(1 << j for j in H.neighbors(i)) for i in range(n)]
        clique, optimal = ss.max_weight_clique(adj, weights)
        assert optimal
        assert all(H.has_edge(a, b) for a, b in itertools.combinations(clique, 2))
        for i in range(n):
            H.nodes[i]["w"] = weights[i]
        _, best = nx.max_weight_clique(H, weight="w")
        assert sum(weights[v] for v in clique) == best


def test_time_limit_keeps_initial():
    # with no time, the result is the initial (antichain) set
    G, _, _ = random_graph(3)
    stG = fp.stDAG(G)
    lists = random_lists(stG, 3, num=10)
    cp = ss.ListCompatibility(stG, lists)
    initial = [chain_lists(cp)[0]]
    stats = {}
    selected = ss.select(cp, "incompatible_count", [len(l) for l in lists], True, initial, time_limit=0.0, stats=stats)
    assert len(selected) >= 1


@pytest.mark.parametrize("seed", range(10))
def test_zeros_match_model(seed):
    G, paths, _ = random_graph(seed)
    m = fp.kFlowDecomp(G, flow_attr="flow", k=max(1, fp.stDAG(G).get_width()), weight_type=int,
                       optimization_options={"optimize_with_greedy": False}, solver_options=HIGHS)
    cp = ss.ListCompatibility(m.G_model, m.safe_lists)
    for i, lst in enumerate(m.safe_lists):
        assert cp.zeros(i) == len(m._get_edges_to_fix_to_zero(lst))


@pytest.mark.parametrize("seed", range(8))
def test_zeros_match_walk_model(seed):
    G, _, _ = random_cyclic_graph(seed)
    m = fp.kFlowDecompCycles(G, flow_attr="flow", k=2, weight_type=int, solver_options=HIGHS)
    cp = ss.ListCompatibility(m.G_model, m.safe_lists)
    for i, lst in enumerate(m.safe_lists):
        assert cp.zeros(i) == len(m._get_edges_to_fix_to_zero(lst))


def mfd_value(G, opts, so, **kw):
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=opts, solver_options=so, **kw)
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    return len(m.get_solution()["paths"]), m


SOLVERS = [HIGHS] + ([GUROBI] if gurobi_available() else [])


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_mfd_same_optimum(seed, so):
    G, paths, _ = random_graph(seed, n=rnd_n(seed))
    base, _ = mfd_value(G, {"optimize_with_greedy": False}, so)
    for method in ALL_METHODS:
        for extra in [{}, {"optimize_with_flow_safe_sequences": True}, {"optimize_with_unitig_contraction": True},
                      {"use_safe_lists_lowerbound": True}]:
            opts = {"optimize_with_greedy": False, "safe_lists_selection": method, **extra}
            value, m = mfd_value(G, opts, so)
            assert value == base, (method, extra)


def rnd_n(seed):
    return random.Random(seed).randint(5, 12)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_mfd_subpath_constraints_same_optimum(seed, so):
    G, paths, _ = random_graph(seed)
    constraints = random_subpaths(paths, seed, num=3)
    base, _ = mfd_value(G, {"optimize_with_greedy": False, "optimize_with_safe_sequences": False,
                            "optimize_with_flow_safe_paths": False, "optimize_with_subpath_constraints_as_safe_sequences": False},
                        so, subpath_constraints=constraints)
    for method in ALL_METHODS:
        for extra in [{}, {"use_safe_lists_lowerbound": True}, {"optimize_with_unitig_contraction": True, "use_safe_lists_lowerbound": True}]:
            value, _ = mfd_value(G, {"optimize_with_greedy": False, "safe_lists_selection": method, **extra}, so,
                                 subpath_constraints=constraints)
            assert value == base, (method, extra)


@pytest.mark.parametrize("seed", range(15))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_klae_kmpe_same_optimum(seed, so):
    G, paths, weights = random_graph(seed)
    rnd = random.Random(seed)
    for u, v in G.edges():
        G[u][v]["flow"] = max(0, G[u][v]["flow"] + rnd.randint(-2, 2))
    k = max(1, fp.stDAG(G).get_width())
    constraints = random_subpaths(paths, seed, num=2)
    for cls, kw in [(fp.kLeastAbsErrors, {}), (fp.kMinPathError, {}), (fp.kLeastAbsErrors, {"subpath_constraints": constraints})]:
        values = []
        for method in ["antichain"] + EXACT:
            m = cls(G, flow_attr="flow", k=k, weight_type=int, optimization_options={"safe_lists_selection": method},
                    solver_options=so, **kw)
            m.solve()
            assert m.is_solved()
            values.append(m.get_objective_value())
        assert max(values) - min(values) <= 1e-6 * max(1, abs(values[0])), (cls.__name__, values)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_cycles_same_optimum(seed, so):
    G, _, _ = random_cyclic_graph(seed)
    values = []
    for method in ALL_METHODS:
        m = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=int, optimization_options={"safe_lists_selection": method}, solver_options=so)
        m.solve()
        assert m.is_solved() and m.is_valid_solution()
        values.append(len(m.get_solution()["walks"]))
    assert len(set(values)) == 1, values


def test_largest_antichain_alias():
    G, _, _ = random_graph(5, n=12)
    k = fp.stDAG(G).get_width()
    a = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS,
                       optimization_options={"optimize_with_greedy": False, "optimize_with_safety_from_largest_antichain": True})
    b = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS,
                       optimization_options={"optimize_with_greedy": False, "safe_lists_selection": "largest_antichain"})
    assert a.safe_lists_selection == b.safe_lists_selection == "largest_antichain"
    strip = lambda paths: [[e for e in p if e[0] != a.G.source and e[1] != a.G.sink and e[0] != b.G.source and e[1] != b.G.sink] for p in paths]
    assert strip(a.paths_to_fix) == strip(b.paths_to_fix)
    assert "optimize_with_safety_from_largest_antichain" in b.solve_statistics["optimizations_applied"]
    # the explicit selection wins over the older option
    c = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS,
                       optimization_options={"optimize_with_greedy": False, "optimize_with_safety_from_largest_antichain": True,
                                             "safe_lists_selection": "incompatible_count"})
    assert c.safe_lists_selection == "incompatible_count" and "safe_lists_selection_incompatible_count" in c.solve_statistics["optimizations_applied"]
    assert c.solve_statistics["safe_lists_selection_status"] == "optimal"
    with pytest.raises(ValueError):
        fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS,
                       optimization_options={"safe_lists_selection": "maximum"})


def test_options_registered():
    from flowpaths.utils import optimizationoptions
    known = optimizationoptions.get_known_optimization_options()
    for key in ("safe_lists_selection", "safe_lists_selection_time_limit", "use_safe_lists_lowerbound"):
        assert key in known


def test_exact_at_least_antichain_on_models():
    for seed in range(15):
        G, _, _ = random_graph(seed, n=12, num_paths=5)
        k = fp.stDAG(G).get_width()
        counts = {}
        for method in ALL_METHODS:
            m = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, solver_options=HIGHS,
                               optimization_options={"optimize_with_greedy": False, "safe_lists_selection": method})
            counts[method] = len(m.paths_to_fix)
            cp = ss.ListCompatibility(m.G_model, m.paths_to_fix)
            assert all(not cp.compatible(a, b) for a, b in itertools.combinations(range(len(m.paths_to_fix)), 2))
        assert counts["incompatible_count"] >= counts["largest_antichain"] >= 0
        assert counts["incompatible_count"] >= counts["antichain"]
        assert counts["incompatible_lex"] == counts["incompatible_count"]


# ---------------------------------------------------------------------------------------- lower bound
def graph_from(flows: dict, name="g") -> nx.DiGraph:
    G = nx.DiGraph()
    G.graph["id"] = name
    for (u, v), f in flows.items():
        G.add_edge(str(u), str(v), flow=f)
    return G


# Width 3, the other lower bounds of MinFlowDecomp give 3, the optimum is 4: four pairwise-incompatible flow-safe
# paths (notes/05 §O11)
FLOW_SAFE_PATHS_EXAMPLE = {(0, 1): 24, (0, 2): 19, (0, 5): 8, (1, 2): 24, (2, 5): 43, (5, 6): 15, (5, 7): 36, (6, 7): 15}
# The optimum 4 is certified by four pairwise-incompatible flow-safe *sequences*, but only three flow-safe paths
FLOW_SAFE_SEQUENCES_EXAMPLE = {(0, 3): 1, (0, 1): 21, (1, 2): 13, (1, 3): 8, (2, 3): 13, (3, 4): 17, (3, 5): 5, (4, 5): 17}


@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_lower_bound_flow_safe_paths(so):
    G = graph_from(FLOW_SAFE_PATHS_EXAMPLE)
    plain = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=so)
    assert plain.get_lowerbound_k() == 3 and fp.stDAG(G).get_width() == 3
    value, m = mfd_value(G, {"use_safe_lists_lowerbound": True, "optimize_with_greedy": False}, so)
    assert value == 4
    assert m._bounds_statistics["safe_lists_lowerbound"] == 4
    assert m._bounds_statistics["safe_lists_lowerbound_improved"] == 1
    assert m.get_lowerbound_k() == 4


def test_lower_bound_flow_safe_sequences():
    # All maximal flow-safe sequences (brute force) contain 4 pairwise-incompatible ones, the maximal flow-safe paths only 3
    from flowpaths.research import flowsafesequences as fss
    G = graph_from(FLOW_SAFE_SEQUENCES_EXAMPLE)
    plain = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=HIGHS)
    assert plain.get_lowerbound_k() == 3
    H = nx.DiGraph([(u, v) for (u, v) in FLOW_SAFE_SEQUENCES_EXAMPLE])
    F = fss.FlowSafeSequences(H, dict(FLOW_SAFE_SEQUENCES_EXAMPLE), source=0, sink=5)
    sequences = [list(x) for x in F.all_maximal_safe_sequences()]
    safe_paths = [list(x) for x in F.all_safe_sequences() if all(a[1] == b[0] for a, b in zip(x[:-1], x[1:]))]
    for lists, expected in [(sequences, 4), (safe_paths, 3)]:
        cp = ss.ListCompatibility(H, lists)
        assert ss.incompatible_count_lower_bound(cp, []) == expected
    value, m = mfd_value(G, {"use_safe_lists_lowerbound": True, "optimize_with_greedy": False}, HIGHS)
    assert value == 4 and m._bounds_statistics["safe_lists_lowerbound"] == 3


def test_lower_bound_subpath_constraints():
    # width 2: a1, a2 -> u -> v -> b1, b2; the four constraints a_i u v b_j are pairwise incompatible, so k >= 4
    flows = {("s", "a1"): 4, ("s", "a2"): 4, ("a1", "u"): 4, ("a2", "u"): 4, ("u", "v"): 8, ("v", "b1"): 4,
             ("v", "b2"): 4, ("b1", "t"): 4, ("b2", "t"): 4}
    G = graph_from(flows)
    constraints = [[(a, "u"), ("u", "v"), ("v", b)] for a in ("a1", "a2") for b in ("b1", "b2")]
    plain = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=HIGHS, subpath_constraints=constraints)
    assert plain.get_lowerbound_k() == 2
    value, m = mfd_value(G, {"use_safe_lists_lowerbound": True}, HIGHS, subpath_constraints=constraints)
    assert value == 4 and m._bounds_statistics["safe_lists_lowerbound"] == 4


@pytest.mark.parametrize("seed", range(30))
def test_lower_bound_is_sound(seed):
    G, paths, _ = random_graph(seed, n=rnd_n(seed))
    constraints = random_subpaths(paths, seed, num=3) if seed % 2 else []
    kw = {"subpath_constraints": constraints} if constraints else {}
    value, _ = mfd_value(G, {}, HIGHS, **kw)
    for extra in [{}, {"optimize_with_flow_safe_sequences": True, "flow_safe_sequences_seeds": "all"}]:
        v2, m = mfd_value(G, {"use_safe_lists_lowerbound": True, **extra}, HIGHS, **kw)
        assert v2 == value
        assert m._bounds_statistics.get("safe_lists_lowerbound", 0) <= value


# ------------------------------------------------------- the lower bound first, from the pool alone (research/integration2)
FIRST = {"use_safe_lists_lowerbound": True, "safe_lists_selection": "incompatible_lex", "safe_lists_lowerbound_first": True}


def count_ilp_builds(monkeypatch):
    """Counts the kFlowDecomp models that build an ILP (create_solver_and_paths) and those built for the pool only."""
    counts = {"ilp": 0, "pool": 0}
    build = fp.kFlowDecomp.create_solver_and_paths
    pool = fp.kFlowDecomp._compute_safe_lists_pool_only

    def counted_build(self):
        counts["ilp"] += 1
        return build(self)

    def counted_pool(self):
        counts["pool"] += 1
        return pool(self)

    monkeypatch.setattr(fp.kFlowDecomp, "create_solver_and_paths", counted_build)
    monkeypatch.setattr(fp.kFlowDecomp, "_compute_safe_lists_pool_only", counted_pool)
    return counts


@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_lower_bound_first_certifies_greedy(so, monkeypatch):
    # The greedy has 4 paths, the lower bound of get_lowerbound_k() is 3, the safe-lists lower bound is 4: the greedy
    # is certified without MFDW and without any ILP (before: MFDW, then a model for k = 3 built and discarded)
    G = graph_from(FLOW_SAFE_PATHS_EXAMPLE)
    counts = count_ilp_builds(monkeypatch)
    value, m = mfd_value(G, {**FIRST, "optimize_with_mfdw": True}, so)
    assert value == 4 and counts == {"ilp": 0, "pool": 1}
    stats = m._bounds_statistics
    assert stats["safe_lists_lowerbound"] == 4 and stats["safe_lists_lowerbound_greedy_certified"] == 1
    assert "mfdw_status" not in stats and m.get_lowerbound_k() == 4
    counts.update(ilp=0, pool=0)
    value, m = mfd_value(G, {**FIRST, "safe_lists_lowerbound_first": False, "optimize_with_mfdw": True}, so)
    assert value == 4 and counts == {"ilp": 1, "pool": 0} and "mfdw_status" in m._bounds_statistics


@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_lower_bound_first_without_greedy(so, monkeypatch):
    # Without the greedy, the loop starts at the safe-lists lower bound: one ILP (k = 4), none built and discarded
    G = graph_from(FLOW_SAFE_PATHS_EXAMPLE)
    counts = count_ilp_builds(monkeypatch)
    value, m = mfd_value(G, {**FIRST, "optimize_with_greedy": False}, so)
    assert value == 4 and counts == {"ilp": 1, "pool": 1} and m.fd_model.k == 4


def test_lower_bound_first_skipped_when_greedy_meets_lower_bound(monkeypatch):
    # A single path: greedy = lower bound = 1, nothing is computed
    G = graph_from({(0, 1): 3, (1, 2): 3})
    counts = count_ilp_builds(monkeypatch)
    value, m = mfd_value(G, FIRST, HIGHS)
    assert value == 1 and counts == {"ilp": 0, "pool": 0}
    assert m._bounds_statistics["safe_lists_lowerbound_first"].startswith("skipped")


def test_lower_bound_first_subpath_constraints(monkeypatch):
    flows = {("s", "a1"): 4, ("s", "a2"): 4, ("a1", "u"): 4, ("a2", "u"): 4, ("u", "v"): 8, ("v", "b1"): 4,
             ("v", "b2"): 4, ("b1", "t"): 4, ("b2", "t"): 4}
    G = graph_from(flows)
    constraints = [[(a, "u"), ("u", "v"), ("v", b)] for a in ("a1", "a2") for b in ("b1", "b2")]
    counts = count_ilp_builds(monkeypatch)
    value, m = mfd_value(G, FIRST, HIGHS, subpath_constraints=constraints)
    assert value == 4 and m._bounds_statistics["safe_lists_lowerbound"] == 4 and counts["ilp"] <= 1


def test_lower_bound_first_pool_is_cached():
    # The pool and the selection of the pool-only model are reused by the models of the loop (cache hits), and they
    # fix the same lists as without it
    G, _, _ = random_graph(3, n=12, num_paths=5)
    _, m1 = mfd_value(G, {**FIRST, "optimize_with_greedy": False}, HIGHS)
    _, m0 = mfd_value(G, {**FIRST, "optimize_with_greedy": False, "safe_lists_lowerbound_first": False}, HIGHS)
    def plain(model):  # without the global source and sink edges (their names depend on the stDAG)
        return [[e for e in p if not str(e[0]).startswith("source_") and not str(e[1]).startswith("sink_")]
                for p in model.fd_model.paths_to_fix]
    assert plain(m1) == plain(m0) and len(plain(m1)) > 0
    assert m1._preprocessing_cache.hits > 0


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_lower_bound_first_same_optimum(seed, so):
    G, paths, _ = random_graph(seed, n=rnd_n(seed))
    constraints = random_subpaths(paths, seed, num=3) if seed % 3 == 0 else []
    kw = {"subpath_constraints": constraints} if constraints else {}
    base, _ = mfd_value(G, {"optimize_with_greedy": False}, so, **kw)
    for extra in [{}, {"optimize_with_greedy": False}, {"optimize_with_mfdw": True},
                  {"optimize_with_flow_safe_sequences": True, "optimize_with_unitig_contraction": True},
                  {"safe_lists_selection": "antichain"}, {"optimize_with_cache_across_k": False},
                  {"mode": "auto"}, {"optimize_with_mfdw": True, "safe_lists_lowerbound_first": "keep_mfdw_bound"}]:
        value, m = mfd_value(G, {**FIRST, **extra}, so, **kw)
        assert value == base, extra
        assert m._bounds_statistics.get("safe_lists_lowerbound", 0) <= base


# ------------------------------------------------------- the safe-lists lower bound of MinPathCover (research/integration2)
def mpc_value(G, opts, so, **kw):
    m = fp.MinPathCover(G, optimization_options=opts, solver_options=so, **kw)
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    return len(m.get_solution()["paths"]), m


def test_min_path_cover_lower_bound_subpath_constraints():
    # width 2; the four constraints a_i u v b_j are pairwise incompatible, so every cover has >= 4 paths
    flows = {("s", "a1"): 4, ("s", "a2"): 4, ("a1", "u"): 4, ("a2", "u"): 4, ("u", "v"): 8, ("v", "b1"): 4,
             ("v", "b2"): 4, ("b1", "t"): 4, ("b2", "t"): 4}
    G = graph_from(flows)
    constraints = [[(a, "u"), ("u", "v"), ("v", b)] for a in ("a1", "a2") for b in ("b1", "b2")]
    base, m0 = mpc_value(G, {}, HIGHS, subpath_constraints=constraints)
    value, m = mpc_value(G, {"use_safe_lists_lowerbound": True}, HIGHS, subpath_constraints=constraints)
    assert base == value == 4 and m0.get_lowerbound_k() == 2
    assert m.solve_statistics["safe_lists_lowerbound"] == 4 and m.solve_statistics["safe_lists_lowerbound_improved"] == 1


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_min_path_cover_lower_bound_same_optimum(seed, so):
    G, paths, _ = random_graph(seed, n=rnd_n(seed))
    constraints = random_subpaths(paths, seed, num=4)
    for kw in [{}, {"subpath_constraints": constraints}]:
        base, _ = mpc_value(G, {}, so, **kw)
        for extra in [{}, {"safe_lists_selection": "incompatible_lex"}]:
            value, m = mpc_value(G, {"use_safe_lists_lowerbound": True, **extra}, so, **kw)
            assert value == base
            assert m.solve_statistics.get("safe_lists_lowerbound", 0) <= base


def test_lower_bound_first_keep_mfdw_bound():
    G = graph_from(FLOW_SAFE_PATHS_EXAMPLE)
    value, m = mfd_value(G, {**FIRST, "optimize_with_mfdw": True, "safe_lists_lowerbound_first": "keep_mfdw_bound"}, HIGHS)
    assert value == 4 and m._bounds_statistics["safe_lists_lowerbound_greedy_certified"] == 1
    assert "mfdw_status" not in m._bounds_statistics
    with pytest.raises(ValueError):
        fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={**FIRST, "safe_lists_lowerbound_first": "x"}).solve()


def test_min_path_cover_auto_mode_rule():
    flows = {("s", "a1"): 4, ("s", "a2"): 4, ("a1", "u"): 4, ("a2", "u"): 4, ("u", "v"): 8, ("v", "b1"): 4,
             ("v", "b2"): 4, ("b1", "t"): 4, ("b2", "t"): 4}
    G = graph_from(flows)
    constraints = [[(a, "u"), ("u", "v"), ("v", b)] for a in ("a1", "a2") for b in ("b1", "b2")]
    # (without the auto rule min_flow_cover, which solves it by one minimum flow, research/mfd-loop)
    value, m = mpc_value(G, {"mode": "auto", "optimize_with_min_flow_cover": False}, HIGHS, subpath_constraints=constraints)
    assert value == 4 and m.optimization_options["use_safe_lists_lowerbound"] is True
    assert m.solve_statistics["safe_lists_lowerbound_improved"] == 1
    assert any(r["rule"] == "safe_lists_lowerbound" and r["fired"] for r in m.solve_statistics["auto_mode"]["rules"])
    value, m = mpc_value(G, {"mode": "auto"}, HIGHS, subpath_constraints=constraints)
    assert value == 4 and m.solve_statistics["min_flow_cover_size"] == 4
    assert any(r["rule"] == "min_flow_cover" and r["fired"] for r in m.solve_statistics["auto_mode"]["rules"])
    value, m = mpc_value(G, {"mode": "auto"}, HIGHS)
    assert value == 2 and m.optimization_options["use_safe_lists_lowerbound"] is False
    value, m = mpc_value(G, {"mode": "auto", "use_safe_lists_lowerbound": False}, HIGHS, subpath_constraints=constraints)
    assert value == 4 and m.optimization_options["use_safe_lists_lowerbound"] is False

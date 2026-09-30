"""
Tests of the flow-safe sequences (research prototype, flowpaths/research/flowsafesequences.py, option
`optimize_with_flow_safe_sequences`):

- the sequence-excess theorem, by brute force on small random DAGs: for every chain S of positive edges, the minimum
  number of unit paths containing S over all decompositions into unit-weight paths equals max(0, exc(S)), and equals
  the minimum of the literal AND-Quant of Zheng, Ma, Kingsford;
- contiguous sequences: the excess is the excess of Khan et al.;
- the exponential family (chain of bubbles = knapsack) and the counterexample to completeness for k-bounded
  decompositions (notes/14_flow_safe_sequences.md);
- the model hook: every list of the pool (with the extended flow-safe sequences) lies in some path of every unit
  decomposition; the extended lists are maximal flow-safe sequences; the MinFlowDecomp optimum is unchanged (brute
  force on small graphs, on/off on larger ones); the hook is skipped with ignored edges.
"""

import itertools
import math
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import flowtigs
from flowpaths.research import flowsafesequences as fss

from test_contraction import random_graph
from test_flowtigs import small_graph, unit_decompositions, edges_of, brute_force_min_walks

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
ON = {"optimize_with_flow_safe_sequences": True}
ON_ALL = {"optimize_with_flow_safe_sequences": True, "flow_safe_sequences_seeds": "all"}


def st_flows(G):
    stG = fp.stDAG(G)
    exact = {e: G.edges[e]["flow"] for e in G.edges()}
    flows, _, reason = flowtigs.back_arc_flows(stG, exact)
    assert reason is None
    flows = {e: v for e, v in flows.items() if e != (stG.sink, stG.source)}
    return stG, flows


def st_path(stG, walk_nodes):
    return ((stG.source, walk_nodes[0]),) + edges_of(walk_nodes) + ((walk_nodes[-1], stG.sink),)


def chains(stG, flows, max_len=5):
    """All chains of positive edges of length <= max_len (subsequences of positive s-t paths)."""
    H = nx.DiGraph([e for e, v in flows.items() if v > 0])
    result = set()
    for p in nx.all_simple_paths(H, stG.source, stG.sink):
        edges = list(zip(p[:-1], p[1:]))
        for r in range(1, min(max_len, len(edges)) + 1):
            result.update(itertools.combinations(edges, r))
    return sorted(result, key=lambda c: (len(c), str(c)))


@pytest.mark.parametrize("seed", range(80))
def test_theorem_bruteforce(seed):
    G = small_graph(seed, cyclic=False)[0] if seed < 40 else rich_graph(seed)
    decompositions, complete = unit_decompositions(G, limit=20000)
    if not complete:
        pytest.skip("too many decompositions")
    stG, flows = st_flows(G)
    F = fss.FlowSafeSequences(stG, flows)
    paths_per_decomposition = [[st_path(stG, w) for w in d] for d in decompositions]
    for c in chains(stG, flows):
        exc = F.excess(list(c))
        brute = min(sum(1 for P in d if fss.is_subsequence(c, P)) for d in paths_per_decomposition)
        assert abs(max(0, exc) - brute) < 1e-9, (c, exc, brute)
        lo, hi = fss.and_quant(stG, flows, list(c))
        assert abs(lo - brute) < 1e-9, (c, lo, brute)
        assert F.is_safe(c) == (brute > 0)


@pytest.mark.parametrize("seed", range(20))
def test_contiguous_is_khan_excess(seed):
    G, _, _ = random_graph(seed)
    stG, flows = st_flows(G)
    F = fss.FlowSafeSequences(stG, flows)
    for (path, w) in F.greedy_decomposition():
        for a in range(len(path)):
            for b in range(a + 1, min(len(path), a + 6) + 1):
                sub = path[a:b]
                khan = flows[sub[0]] - sum(F.fout[e[0]] - flows[e] for e in sub[1:])
                assert abs(F.excess(sub) - khan) < 1e-7


def bubble_chain(heavy: list, light: list):
    """A chain of bubbles c_i -> c_{i+1} with two parallel routes, through h_i (flow heavy[i]) and l_i (light[i])."""
    G = nx.DiGraph()
    for i, (h, l) in enumerate(zip(heavy, light)):
        G.add_edge(f"c{i}", f"h{i}", flow=h)
        G.add_edge(f"h{i}", f"c{i + 1}", flow=h)
        G.add_edge(f"c{i}", f"l{i}", flow=l)
        G.add_edge(f"l{i}", f"c{i + 1}", flow=l)
    return G


def test_exponentially_many_maximal_sequences():
    # L bubbles, heavy W = 2, light 1: a set of heavy edges is safe iff it has at most r = 2 bubbles (W/1 + 1 > r);
    # every maximal flow-safe sequence takes one heavy edge in exactly r bubbles (plus the free ones): C(L, r) of them
    L, W = 6, 2
    G = bubble_chain([W] * L, [1] * L)
    stG, flows = st_flows(G)
    F = fss.FlowSafeSequences(stG, flows)
    maximal = F.all_maximal_safe_sequences()
    heavy_sets = {frozenset(int(e[0][1:]) for e in s if e[0].startswith("c") and e[1].startswith("h")) for s in maximal}
    assert {s for s in heavy_sets if len(s) == W} == {frozenset(c) for c in itertools.combinations(range(L), W)}
    # knapsack: with weights light[i], a set of bubbles is safe iff the sum of their light flows < total flow
    light = [1, 2, 3, 1]
    total = 5
    G = bubble_chain([total - x for x in light], light)
    stG, flows = st_flows(G)
    F = fss.FlowSafeSequences(stG, flows)
    for r in range(1, len(light) + 1):
        for chosen in itertools.combinations(range(len(light)), r):
            seq = [(f"c{i}", f"h{i}") for i in chosen]
            assert F.is_safe(seq) == (sum(light[i] for i in chosen) < total)
            assert abs(F.min_good_flow(seq) - max(0, total - sum(light[i] for i in chosen))) < 1e-9


def test_not_complete_for_k_bounded():
    # two bubbles, top 1 / bottom 2: every 2-path decomposition has the path top-top (weight 1), but the 3-path
    # decomposition top-bottom, bottom-top, bottom-bottom does not
    G = bubble_chain([1, 1], [2, 2])
    stG, flows = st_flows(G)
    F = fss.FlowSafeSequences(stG, flows)
    assert not F.is_safe([("c0", "h0"), ("c1", "h1")])
    assert F.excess([("c0", "h0"), ("c1", "h1")]) == 1 - 2


def test_gapped_example():
    # a -> b, a -> c (1 each), b -> x (1), c -> d (1), d -> x (1): the gapped ((a,c), (d,x)) has min good flow 1,
    # ((a,b), (d,x)) is not a chain
    G = nx.DiGraph()
    for u, v, f in [("a", "b", 1), ("a", "c", 1), ("b", "x", 1), ("c", "d", 1), ("d", "x", 1)]:
        G.add_edge(u, v, flow=f)
    stG, flows = st_flows(G)
    F = fss.FlowSafeSequences(stG, flows)
    assert F.mu("c", "d") == 0 and F.mu("a", "x") == 0
    assert abs(F.excess([("a", "c"), ("d", "x")]) - 1) < 1e-12
    assert F.excess([("a", "b"), ("d", "x")]) == float("-inf")
    # ((s, a), (d, x)): gap [a, d] = {a, c, d}, a leaks 1 through (a, b)
    assert abs(F.mu("a", "d") - 1) < 1e-12
    assert abs(F.excess([(stG.source, "a"), ("d", "x")]) - 1) < 1e-12


def rich_graph(seed: int):
    """3-6 walks (weights 1-2) from S0/S1 to T0/T1 through random subsets of v0..v5: more ambiguity than small_graph."""
    rnd = random.Random(1000 + seed)
    n = rnd.randint(4, 6)
    G = nx.DiGraph()
    for _ in range(rnd.randint(3, 6)):
        middle = sorted(rnd.sample(range(n), rnd.randint(1, n)))
        walk = [f"S{rnd.randrange(2)}"] + [f"v{i}" for i in middle] + [f"T{rnd.randrange(2)}"]
        w = rnd.randint(1, 2)
        for u, v in zip(walk[:-1], walk[1:]):
            if G.has_edge(u, v):
                G[u][v]["flow"] += w
            else:
                G.add_edge(u, v, flow=w)
    return G


def model_lists_as_st_edges(model, lists):
    return [[e for me in L for e in model.contraction.get_expansion(me)] for L in lists]


@pytest.mark.parametrize("seed", range(100))
def test_hook_soundness_bruteforce(seed):
    G = small_graph(seed, cyclic=False)[0] if seed < 40 else rich_graph(seed)
    decompositions, complete = unit_decompositions(G, limit=20000)
    if not complete:
        pytest.skip("too many decompositions")
    model = fp.kFlowDecomp(G, flow_attr="flow", k=max(1, fp.stDAG(G).get_width()), weight_type=int,
                           optimization_options={**ON_ALL, "optimize_with_greedy": False}, solver_options=SOLVER_OPTIONS)
    stG = model.G
    extended = fss.flow_safe_sequence_lists(model, [list(L) for L in model.safe_lists])
    lists = model_lists_as_st_edges(model, list(model.safe_lists) + extended)
    for d in decompositions:
        paths = [st_path(stG, w) for w in d]
        for L in lists:
            assert any(fss.is_subsequence(tuple(L), P) for P in paths), (L, d)
    # the extended lists are maximal flow-safe sequences (up to the helper edges implied at the ends)
    flows, _, _ = flowtigs.back_arc_flows(stG, {e: G.edges[e]["flow"] for e in G.edges()})
    F = fss.FlowSafeSequences(stG, {e: v for e, v in flows.items() if e != (stG.sink, stG.source)})
    for L in model_lists_as_st_edges(model, extended):
        assert F.is_safe(L)


@pytest.mark.parametrize("seed", range(25))
def test_extend_gives_maximal(seed):
    G, _, _ = random_graph(seed)
    stG, flows = st_flows(G)
    F = fss.FlowSafeSequences(stG, flows)
    for (path, w) in F.greedy_decomposition()[:3]:
        seq, exc = F.extend([path[len(path) // 2]])
        assert seq is not None and exc > F.tol
        assert F.is_maximal(seq)
        assert abs(F.excess(seq) - exc) < 1e-7


@pytest.mark.parametrize("seed", range(60))
def test_mfd_optimum_bruteforce(seed):
    G = small_graph(seed, cyclic=False)[0] if seed < 30 else rich_graph(seed)
    expected = brute_force_min_walks(G)
    for options in [ON, ON_ALL, {**ON_ALL, "optimize_with_greedy": False},
                    {**ON_ALL, "optimize_with_unitig_contraction": True}]:
        m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=dict(options),
                             solver_options=SOLVER_OPTIONS)
        m.solve()
        assert m.is_solved() and m.is_valid_solution()
        assert len(m.get_solution()["paths"]) == expected, options


@pytest.mark.parametrize("seed", range(25))
def test_mfd_same_optimum_on_off_larger(seed):
    G, _, _ = random_graph(seed)
    values = []
    for options in [{}, ON, ON_ALL, {**ON_ALL, "optimize_with_greedy": False}]:
        m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=dict(options),
                             solver_options=SOLVER_OPTIONS)
        m.solve()
        assert m.is_solved() and m.is_valid_solution()
        values.append(len(m.get_solution()["paths"]))
    assert len(set(values)) == 1


def test_skipped_with_ignored_edges():
    G, _, _ = random_graph(3)
    edge = next(iter(G.edges()))
    m = fp.kFlowDecomp(G, flow_attr="flow", k=3, elements_to_ignore=[edge],
                       optimization_options={**ON, "optimize_with_greedy": False}, solver_options=SOLVER_OPTIONS)
    assert str(m.solve_statistics.get("flow_safe_sequences_status", "")).startswith("skipped")


def test_invalid_seeds_option():
    G, _, _ = random_graph(3)
    with pytest.raises(ValueError):
        fp.kFlowDecomp(G, flow_attr="flow", k=3, optimization_options={**ON, "flow_safe_sequences_seeds": "x"},
                       solver_options=SOLVER_OPTIONS)


@pytest.mark.parametrize("seed", range(60))
def test_maximal_enumeration_matches_bruteforce(seed):
    G = small_graph(seed, cyclic=False)[0] if seed < 30 else rich_graph(seed)
    stG, flows = st_flows(G)
    F = fss.FlowSafeSequences(stG, flows)
    brute = set(F.all_maximal_safe_sequences())
    found = set()
    for (path, _) in F.greedy_decomposition():
        sequences, complete = F.maximal_safe_subsequences(path)
        assert complete
        found.update(s for s in sequences if F.is_maximal(s))
    assert found == brute


@pytest.mark.parametrize("seed", range(30))
def test_flowtig_pairs_are_flow_safe_sequences(seed):
    # a back-arc flowtig A (t,s) B (B from s, A to t) gives the flow-safe sequence B.A, and its excess is a lower
    # bound on exc(B.A) (the flowtig counts as leakage at s all the flow not starting with B)
    G, _, _ = random_graph(seed)
    stG, flows = st_flows(G)
    F = fss.FlowSafeSequences(stG, flows)
    result = flowtigs.maximal_flowtigs(stG, {e: G.edges[e]["flow"] for e in G.edges()}, back_arc=True)
    checked = 0
    for A, B, excess in result["pairs"]:
        if set(A) & set(B):
            continue
        B = ((stG.source, B[0][0]),) + tuple(B) if B[0][0] != stG.source else tuple(B)
        A = tuple(A) + ((A[-1][1], stG.sink),) if A[-1][1] != stG.sink else tuple(A)
        assert excess > 0 and F.excess(list(B) + list(A)) >= excess - 1e-6 * max(1, excess)
        checked += 1


def test_flow_safe_sequence_missed_by_flowtigs():
    # two disjoint paths a -> b and c -> d (flow 1): "the path starting at a ends at b" is flow-safe (exc = 1), but the
    # flowtig (b, t)(t, s)(s, a) has excess 1 - (f_out(s) - f(s, a)) = 0: a closed walk can join b -> t to s -> c
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    G.add_edge("c", "d", flow=1)
    stG, flows = st_flows(G)
    F = fss.FlowSafeSequences(stG, flows)
    seq = [(stG.source, "a"), ("b", stG.sink)]
    assert abs(F.excess(seq) - 1) < 1e-12
    result = flowtigs.maximal_flowtigs(stG, {e: G.edges[e]["flow"] for e in G.edges()}, back_arc=True)
    assert all(not (A[-1] == ("b", stG.sink) and B[0] == (stG.source, "a")) for A, B, _ in result["pairs"])


@pytest.mark.parametrize("seed", range(20))
def test_dominator_sequences_have_zero_leakage(seed):
    # the dominator sequence of x has exc = f(x) = the minimum flow of its edges (pivot form, zero leakage)
    from flowpaths.utils import safetypathcoverscycles
    G, _, _ = random_graph(seed)
    stG, flows = st_flows(G)
    F = fss.FlowSafeSequences(stG, flows)
    for s in safetypathcoverscycles.maximal_safe_sequences_via_dominators(G=stG, X={e for e, v in flows.items() if v > 0}):
        s = [tuple(e) for e in s]
        assert abs(F.excess(s) - min(flows[e] for e in s)) < 1e-7


@pytest.mark.parametrize("seed", range(30))
def test_antichain_selection_with_fss_never_fixes_fewer_layers(seed):
    """E39i (research/integration2): with the flow-safe sequences, the antichain selection counts the lists first, so
    it never fixes fewer layers than without them (the pool with them contains the pool without them)."""
    from test_contraction import random_graph
    G, _, _ = random_graph(seed, n=12, num_paths=6)
    k = fp.stDAG(G).get_width()
    counts = {}
    for fss in (False, True):
        m = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, solver_options={"threads": 1},
                           optimization_options={"optimize_with_greedy": False, "safe_lists_selection": "antichain",
                                                 "optimize_with_flow_safe_sequences": fss})
        counts[fss] = len(m.paths_to_fix)
    assert counts[True] >= counts[False]

"""
Tests for the near-linear safety preprocessing (arc dominators via networkx.immediate_dominators on the node-split graph).

The new `maximal_safe_sequences_via_dominators` and `safe_sequences` must return exactly the same lists (same
sequences, in the same order) as the previous implementations, which ran one O(m) bridge search per edge.
"""

import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import dominators
from flowpaths.utils import safetypathcovers as spc
from flowpaths.utils import safetypathcoverscycles as spcc


def random_dag(rng, n, p):
    G = nx.DiGraph()
    G.graph["id"] = f"dag_{n}_{p}"
    G.add_nodes_from(str(i) for i in range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                G.add_edge(str(i), str(j))
    return G


def random_digraph(rng, n, p):
    G = nx.DiGraph()
    G.graph["id"] = f"digraph_{n}_{p}"
    G.add_nodes_from(str(i) for i in range(n))
    for i in range(n):
        for j in range(n):
            if i != j and rng.random() < p:
                G.add_edge(str(i), str(j))
    return G


def boundary_nodes_for_reachability(G, rng, extra):
    """Additional starts/ends making every node reachable from the global source and reaching the global sink."""
    C = nx.condensation(G)
    starts, ends = set(), set()
    for c in C.nodes():
        members = sorted(C.nodes[c]["members"])
        if C.in_degree(c) == 0:
            starts.add(rng.choice(members))
        if C.out_degree(c) == 0:
            ends.add(rng.choice(members))
    nodes = sorted(G.nodes())
    for _ in range(extra):
        starts.add(rng.choice(nodes))
        ends.add(rng.choice(nodes))
    return sorted(starts), sorted(ends)


def trusted_subsets(G, rng):
    """Several trusted sets, as passed by the models (sets, and an EdgeView)."""
    edges = list(G.edges())
    base_edges = [e for e in edges if e[0] != G.source and e[1] != G.sink]
    yield set(edges)
    yield set(base_edges)
    yield G.edges()
    for q in [0.05, 0.2, 0.5, 0.8]:
        yield set(e for e in edges if rng.random() < q)
    if edges:
        yield {rng.choice(edges)}


def random_graph_cases(num_cases, cyclic, seed):
    rng = random.Random(seed)
    for case in range(num_cases):
        n = rng.randint(1, 18)
        p = rng.choice([0.08, 0.15, 0.25, 0.4])
        if cyclic:
            H = random_digraph(rng, n, p / 2)
            starts, ends = boundary_nodes_for_reachability(H, rng, extra=rng.randint(0, 2))
            G = fp.stDiGraph(H, additional_starts=starts, additional_ends=ends)
        else:
            H = random_dag(rng, n, p)
            extra = rng.randint(0, 2)
            nodes = sorted(H.nodes())
            starts = rng.sample(nodes, min(extra, len(nodes)))
            ends = rng.sample(nodes, min(extra, len(nodes)))
            G = fp.stDAG(H, additional_starts=starts, additional_ends=ends)
        yield rng, G


def assert_same_maximal_safe_sequences(G, X):
    old = spcc._maximal_safe_sequences_via_dominators_reference(G, X)
    new = spcc.maximal_safe_sequences_via_dominators(G, X)
    new_bridges = spcc.maximal_safe_sequences_via_dominators(G, X, use_bridges=True)
    assert new == old
    assert new_bridges == old


@pytest.mark.parametrize("cyclic", [False, True])
def test_arc_immediate_dominators_equal_bridges(cyclic):
    for _, G in random_graph_cases(150, cyclic, seed=11 + cyclic):
        s_old, t_old = spcc._arc_immediate_dominators_via_bridges(G)
        s_new, t_new = spcc._arc_immediate_dominators(G)
        assert list(s_new.items()) == list(s_old.items())
        assert list(t_new.items()) == list(t_old.items())


@pytest.mark.parametrize("cyclic", [False, True])
def test_maximal_safe_sequences_equal_old(cyclic):
    for rng, G in random_graph_cases(150, cyclic, seed=21 + cyclic):
        for X in trusted_subsets(G, rng):
            assert_same_maximal_safe_sequences(G, X)


def test_maximal_safe_sequences_structured_graphs():
    # Graphs where the output is long: bubbles joined by single edges (quadratic output), long chains,
    # a chain with shortcuts from the source (quadratic T_t unitary paths in the old core selection).
    graphs = []
    B = nx.DiGraph()
    B.graph["id"] = "bubbles_bridges"
    for i in range(30):
        B.add_edge(f"v{i}", f"a{i}")
        B.add_edge(f"v{i}", f"b{i}")
        B.add_edge(f"a{i}", f"w{i}")
        B.add_edge(f"b{i}", f"w{i}")
        B.add_edge(f"w{i}", f"v{i+1}")
    graphs.append(fp.stDAG(B))
    C = nx.DiGraph()
    C.graph["id"] = "chain"
    nx.add_path(C, [f"c{i}" for i in range(200)])
    graphs.append(fp.stDAG(C))
    graphs.append(fp.stDAG(C, additional_starts=[f"c{i}" for i in range(0, 200, 3)]))
    graphs.append(fp.stDAG(C, additional_ends=[f"c{i}" for i in range(0, 200, 5)]))
    D = C.copy()
    D.add_edge("c150", "c20")
    D.add_edge("c60", "c40")
    graphs.append(fp.stDiGraph(D, additional_starts=["c30"], additional_ends=["c170"]))
    rng = random.Random(5)
    for G in graphs:
        for X in trusted_subsets(G, rng):
            assert_same_maximal_safe_sequences(G, X)


def random_path(rng, G):
    """A random path of G (a list of edges), of at least one edge."""
    u = rng.choice([x for x in G.nodes() if G.out_degree(x) > 0])
    path = []
    for _ in range(rng.randint(1, 6)):
        succ = list(G.successors(u))
        if not succ:
            break
        v = rng.choice(succ)
        path.append((u, v))
        u = v
    return path


def test_safe_sequences_equal_old():
    for rng, G in random_graph_cases(200, cyclic=False, seed=31):
        edges = list(G.edges())
        constraints = [random_path(rng, G) for _ in range(rng.randint(1, 6))]
        single_edges = rng.sample(edges, min(len(edges), 8))
        for items in [constraints, single_edges, constraints + single_edges, G.base_graph.edges()]:
            for no_duplicates in [False, True]:
                old = spc._safe_sequences_via_bridges(G, items, no_duplicates=no_duplicates, threads=2)
                new = spc.safe_sequences(G, items, no_duplicates=no_duplicates)
                if no_duplicates:
                    assert sorted(new) == sorted(old)
                else:
                    assert new == old
        assert spc.safe_sequences(G, None) == []
        assert spc.safe_sequences(G, []) == []
        assert spc.safe_sequences_of_base_edges(G) == spc._safe_sequences_via_bridges(G, G.base_graph.edges())


def test_safe_sequences_invalid_input():
    for _, G in random_graph_cases(3, cyclic=False, seed=41):
        with pytest.raises(ValueError):
            spc.safe_sequences(G, [[]])
        with pytest.raises(ValueError):
            spc.safe_sequences(G, ["not an edge"])


@pytest.mark.parametrize("cyclic", [False, True])
def test_immediate_dominators_equal_networkx(cyclic):
    rng = random.Random(51 + cyclic)
    for _ in range(300):
        n = rng.randint(1, 25)
        H = random_digraph(rng, n, rng.choice([0.05, 0.1, 0.2, 0.4])) if cyclic else random_dag(rng, n, 0.2)
        nodes = sorted(H.nodes(), key=int)
        succ = [[int(v) for v in H.successors(u)] for u in nodes]
        root = rng.randrange(n)
        idom, preorder = dominators.immediate_dominators(succ, root)
        expected = nx.immediate_dominators(H, str(root))
        for x in range(n):
            if str(x) in expected:
                assert idom[x] == int(expected[str(x)])
            else:
                assert idom[x] == -1
        position = {x: i for i, x in enumerate(preorder)}
        assert set(position) == {int(x) for x in expected}
        assert all(position[idom[x]] < position[x] for x in preorder[1:])


def test_immediate_dominators_long_graph():
    # Deeper than Python's recursion limit
    n = 20000
    succ = [[i + 1] for i in range(n - 1)] + [[]]
    idom, preorder = dominators.immediate_dominators(succ, 0)
    assert idom == [0] + list(range(n - 1))
    assert preorder == list(range(n))


def test_unreachable_nodes_raise():
    # A cycle not reachable from the global source: both implementations fail
    H = nx.DiGraph()
    H.graph["id"] = "unreachable_cycle"
    H.add_edge("a", "b")
    H.add_edge("c", "d")
    H.add_edge("d", "c")
    G = fp.stDiGraph(H)
    X = set(G.edges())
    with pytest.raises(ValueError):
        spcc.maximal_safe_sequences_via_dominators(G, X)
    with pytest.raises(Exception):
        spcc._maximal_safe_sequences_via_dominators_reference(G, X)


def brute_force_extensions(G, X):
    """extension(e) for e in X, as edge sets, by enumerating all simple source-u and v-sink paths."""
    def paths_edges(a, b):
        if a == b:
            return [set()]
        return [set(zip(p[:-1], p[1:])) for p in nx.all_simple_paths(G, a, b)]

    ext = dict()
    for (u, v) in X:
        left = paths_edges(G.source, u)
        right = paths_edges(v, G.sink)
        ext[(u, v)] = frozenset(set.intersection(*left) | {(u, v)} | set.intersection(*right))
    return ext


@pytest.mark.parametrize("cyclic", [False, True])
def test_characterization_brute_force(cyclic):
    # The output is the set of maximal (under inclusion) extensions of the trusted edges, without duplicates,
    # and each sequence is ordered along every source-sink path through its core (checked on DAGs).
    for rng, G in random_graph_cases(80, cyclic, seed=61 + cyclic):
        if G.number_of_edges() > 40:
            continue
        for X in trusted_subsets(G, rng):
            X = set(X)
            if not X:
                continue
            ext = brute_force_extensions(G, X)
            values = set(ext.values())
            maximal = {S for S in values if not any(S < T for T in values)}
            out = spcc.maximal_safe_sequences_via_dominators(G, X)
            assert len(out) == len(set(frozenset(s) for s in out))
            assert {frozenset(s) for s in out} == maximal
            if not cyclic:
                for seq in out:
                    order = {x: i for i, x in enumerate(nx.topological_sort(G))}
                    assert all(order[a[1]] <= order[b[0]] for a, b in zip(seq[:-1], seq[1:]))

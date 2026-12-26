"""Widths, incompatible sequences, strongly connected components and safe sequences of graphs with cycles (`stDiGraph`)."""
import pathlib
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import safetypathcoverscycles

CYCLIC_GRAPHS = pathlib.Path(__file__).parent / "cyclic_graphs"


def _graph(edges):
    return nx.DiGraph([tuple(edge) for edge in edges.split()])


def test_width_and_incompatible_sequences_two_cycles():
    graph = fp.stDiGraph(_graph("st sa at sc cd dc dt se ef fg ge gt fd"))
    assert graph.get_width() == 5
    assert graph.get_width(edges_to_ignore=[("f", "d")]) == 4
    assert graph.get_width(edges_to_ignore=[("f", "d"), ("s", "t")]) == 3
    assert graph.get_width(edges_to_ignore=[("f", "d"), ("s", "t"), ("c", "d")]) == 3
    sequences = [
        [("d", "c"), ("c", "d"), ("d", "t")],
        [("s", "c")],
        [("a", "t")],
        [("s", "a")],
        [("g", "e"), ("e", "f")],
    ]
    assert len(graph.get_longest_incompatible_sequences(sequences)) == 3


def test_width_and_incompatible_sequences_self_loop():
    graph = fp.stDiGraph(_graph("sa at aa sb bc cb bt ct ba ca"))
    assert graph.get_width() == 5
    assert graph.get_width(edges_to_ignore=[("s", "a"), ("a", "t")]) == 4
    assert len(graph.get_longest_incompatible_sequences([[("s", "a"), ("a", "a"), ("a", "t")]])) == 1
    sequences = [
        [("s", "a"), ("a", "a"), ("a", "t")],
        [("b", "a"), ("a", "t")],
        [("b", "a"), ("a", "a"), ("a", "t")],
        [("c", "a"), ("a", "t")],
        [("b", "c"), ("c", "b")],
    ]
    assert len(graph.get_longest_incompatible_sequences(sequences)) == 3


def test_strongly_connected_components():
    graph = fp.graphutils.read_graphs(str(CYCLIC_GRAPHS / "gt4.kmer15.(0.10000).V1096.E1622.mincyc100.e1.0.graph"))[0]
    # the numbers of edges inside the components that have some
    sizes = [size for size in (graph.subgraph(c).number_of_edges() for c in nx.strongly_connected_components(graph)) if size > 0]
    st_graph = fp.stDiGraph(graph)
    assert st_graph.get_number_of_nontrivial_SCCs() == len(sizes) > 0
    assert st_graph.get_size_of_largest_SCC() == max(sizes)


def _is_safe(G, source, sink, sequence, X):
    # Safe for the walk covers of X: some edge e of X is such that every source-sink walk through e has all edges of the sequence
    def on_a_walk(H, edge):
        return nx.has_path(H, source, edge[0]) and nx.has_path(H, edge[1], sink)

    def without(edge):
        H = G.copy()
        H.remove_edge(*edge)
        return H
    return any(not any(edge != other and on_a_walk(without(other), edge) for other in sequence) for edge in X)


SAFETY_GRAPHS = {
    "two cycles": "sa at sb ba ah ht bc cd ch dh de ec ef fg ge st",
    "nested cycles": "su ut uv vu vw wv wz zw zv",
    "self-loop": "sa aa ab af ah bc cd db ct se ef fg gh hf gt",
}


@pytest.mark.parametrize("name", SAFETY_GRAPHS)
def test_safe_sequences_via_dominators(name):
    graph = fp.stDiGraph(_graph(SAFETY_GRAPHS[name]))
    G = nx.DiGraph(graph.edges())
    edges = sorted(_graph(SAFETY_GRAPHS[name]).edges())
    generator = random.Random(name)
    for X in [edges] + [generator.sample(edges, len(edges) // 2) for _ in range(5)]:
        sequences = safetypathcoverscycles.maximal_safe_sequences_via_dominators(graph, set(X))
        assert all(_is_safe(G, graph.source, graph.sink, sequence, X) for sequence in sequences)
        # every edge to be covered is a safe sequence, so it is contained in a maximal one
        assert set(X) <= {edge for sequence in sequences for edge in sequence}

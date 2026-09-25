import gzip
import pathlib

import networkx as nx
import pytest

import flowpaths as fp

DATASET = pathlib.Path(__file__).parent.parent / "benchmarks" / "datasets" / "esa2025" / "Mouse.PacBio_reads_5_perwidth.flow_corrected.grp.gz"
# Small graphs of this dataset, of various widths; Graphs 48, 113, 341 and 15511 have edges with flow value 0
REAL_GRAPH_IDS = ["Graph 22", "Graph 48", "Graph 113", "Graph 126", "Graph 341", "Graph 2102", "Graph 15511"]
REAL_GRAPHS_WITH_ZERO_FLOW_EDGES = ["Graph 48", "Graph 113", "Graph 341", "Graph 15511"]
SOLVER_OPTIONS = {"time_limit": 60}


def read_real_graphs(graph_ids: list) -> dict:
    # The dataset is a gzipped file of graphs, each starting with a header line "# Graph <number>"
    with gzip.open(DATASET, "rt") as f:
        lines = f.readlines()
    blocks = []
    for line in lines:
        if line.lstrip().startswith("#"):
            if not blocks or not blocks[-1][-1].lstrip().startswith("#"):
                blocks.append([])
        elif not blocks:
            continue
        blocks[-1].append(line)
    graphs = {}
    for block in blocks:
        graph_id = block[0].lstrip("#").strip()
        if graph_id in graph_ids:
            graphs[graph_id] = fp.graphutils.read_graph(block)
    assert set(graphs) == set(graph_ids)
    return graphs


@pytest.fixture(scope="module")
def real_graphs():
    return read_real_graphs(REAL_GRAPH_IDS)


def toy_zero_flow_edge():
    # The edge (b, c) has flow 0, so no path of a decomposition can use it, but a path cover can
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 1), ("s", "b", 3), ("s", "c", 3), ("a", "b", 1), ("b", "c", 0),
                    ("b", "d", 4), ("c", "d", 2), ("c", "t", 1), ("d", "t", 6)]:
        G.add_edge(u, v, flow=f)
    # A second flow on the same graph, in which (b, c) has positive flow
    for u, v, f in [("s", "a", 1), ("s", "b", 3), ("s", "c", 3), ("a", "b", 1), ("b", "c", 1),
                    ("b", "d", 3), ("c", "d", 2), ("c", "t", 2), ("d", "t", 5)]:
        G.edges[u, v]["flow2"] = f
    return G


def toy_positive_flow():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 10), ("s", "b", 5), ("a", "c", 6), ("a", "d", 4),
                    ("b", "c", 3), ("b", "d", 2), ("c", "t", 9), ("d", "t", 6)]:
        G.add_edge(u, v, flow=f)
    return G


def width_of_positive_edges(st: fp.stDAG, flow_attr: str = "flow") -> int:
    return st.get_width(edges_to_ignore=[e for e in st.edges() if st.edges[e].get(flow_attr, 0) <= 0])


def min_flow_decomposition_size(G: nx.DiGraph, lowerbound: int, flow_attr: str = "flow") -> int:
    # Smallest k for which a decomposition with k integer-weighted paths exists, searching from a valid lower bound
    k = max(1, lowerbound)
    while True:
        kfd = fp.kFlowDecomp(G, flow_attr=flow_attr, k=k, weight_type=int, solver_options=SOLVER_OPTIONS)
        kfd.solve()
        if kfd.is_solved():
            assert kfd.is_valid_solution()
            return k
        assert kfd.solver.get_model_status() == "kInfeasible"
        k += 1


def test_flow_width_toy_zero_flow_edge():
    G = toy_zero_flow_edge()
    st = fp.stDAG(G)
    assert width_of_positive_edges(st) == 3
    assert st.get_flow_width("flow") == 4
    assert min_flow_decomposition_size(G, lowerbound=1) == 4


def test_flow_width_is_cached_per_flow_attr_and_edges_to_ignore():
    G = toy_zero_flow_edge()
    st = fp.stDAG(G)
    assert st.get_flow_width("flow") == 4
    # Another flow attribute
    assert st.get_flow_width("flow2") == 3
    width2 = width_of_positive_edges(st, "flow2")
    assert width2 <= 3 <= min_flow_decomposition_size(G, lowerbound=width2, flow_attr="flow2")
    # Ignored edges are not constrained: the ignored zero-flow edge (b, c) can now be used by any number of paths
    assert st.get_flow_width("flow", edges_to_ignore=[("b", "c")]) == 3
    assert st.get_flow_width("flow", edges_to_ignore={("b", "c")}) == 3
    # The stored values are not overwritten by the other calls
    assert st.get_flow_width("flow") == 4
    assert st.get_flow_width("flow", edges_to_ignore=[]) == 4


def test_flow_width_ignored_edges_are_not_capacity_constrained():
    # The edge (a, b) has flow 1, so without ignoring it at most one path can use it
    G = nx.DiGraph()
    for u, v, f in [("x", "a", 1), ("y", "a", 1), ("a", "b", 2), ("b", "c", 1), ("b", "d", 1)]:
        G.add_edge(u, v, flow=f)
    st = fp.stDAG(G)
    assert st.get_flow_width("flow") == 2
    G.edges["a", "b"]["flow"] = 1  # the flow is not conserved anymore, and there are no such paths
    st = fp.stDAG(G)
    assert st.get_flow_width("flow") is None
    # Ignoring (a, b), it can be used by both paths
    assert st.get_flow_width("flow", edges_to_ignore=[("a", "b")]) == 2
    # Ignoring all edges, nothing needs to be covered
    assert st.get_flow_width("flow", edges_to_ignore=list(G.edges())) == 0


@pytest.mark.parametrize("make_graph", [toy_zero_flow_edge, toy_positive_flow])
def test_flow_width_between_width_and_mfd_toys(make_graph):
    G = make_graph()
    st = fp.stDAG(G)
    width = width_of_positive_edges(st)
    flow_width = st.get_flow_width("flow")
    assert isinstance(flow_width, int)
    assert width <= flow_width <= min_flow_decomposition_size(G, lowerbound=width)


@pytest.mark.parametrize("graph_id", REAL_GRAPH_IDS)
def test_flow_width_between_width_and_mfd_real_graphs(real_graphs, graph_id):
    G = real_graphs[graph_id]
    st = fp.stDAG(G)
    width = width_of_positive_edges(st)
    flow_width = st.get_flow_width("flow")
    assert isinstance(flow_width, int)
    assert width <= flow_width <= min_flow_decomposition_size(G, lowerbound=width)


@pytest.mark.parametrize("graph_id", REAL_GRAPHS_WITH_ZERO_FLOW_EDGES)
def test_flow_width_with_zero_flow_edges_real_graphs(real_graphs, graph_id):
    G = real_graphs[graph_id]
    zero_flow_edges = [e for e in G.edges() if G.edges[e]["flow"] == 0]
    assert len(zero_flow_edges) > 0
    flow_width = fp.stDAG(G).get_flow_width("flow")
    assert flow_width is not None
    # The zero-flow edges cannot be used by the paths, so removing them does not change the flow-width
    H = G.copy()
    H.remove_edges_from(zero_flow_edges)
    H.remove_nodes_from([v for v in list(H.nodes()) if H.degree(v) == 0])
    assert fp.stDAG(H).get_flow_width("flow") == flow_width

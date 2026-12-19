"""MinFlowDecomp on graphs with several weakly connected components (optimize_with_component_split): the same number of
paths as without the split, a valid decomposition, edge- and node-weighted graphs, ignored elements, components with
zero flow, and the cases where the graph must not be split."""
import random

import networkx as nx
import pytest

import flowpaths as fp

OFF = {"optimize_with_component_split": False}


def component(rnd, tag, n=7, paths=3, zero=False):
    """A DAG on nodes tag0..tag{n-1} with the flow of `paths` random paths (all weights 0 if zero)."""
    G = nx.DiGraph()
    for _ in range(paths):
        nodes = [0] + sorted(rnd.sample(range(1, n - 1), rnd.randint(0, n - 2))) + [n - 1]
        w = 0 if zero else rnd.randint(1, 9)
        for a, b in zip(nodes, nodes[1:]):
            u, v = f"{tag}{a}", f"{tag}{b}"
            if G.has_edge(u, v):
                G[u][v]["flow"] += w
            else:
                G.add_edge(u, v, flow=w)
    return G


def random_graph(seed, num_components=3, zero_component=False):
    rnd = random.Random(seed)
    G = nx.DiGraph()
    for c in range(num_components):
        G = nx.union(G, component(rnd, f"c{c}_", zero=zero_component and c == 0))
    return G, rnd


def node_weighted(G):
    """The node-weighted graph whose expanded graph has these flows: node flow = flow through the node."""
    H = nx.DiGraph()
    for v in G.nodes():
        through = max(sum(G[u][v]["flow"] for u in G.predecessors(v)), sum(G[v][w]["flow"] for w in G.successors(v)))
        H.add_node(v, flow=through)
    H.add_edges_from(G.edges())
    return H


def check(G, **kw):
    split = fp.MinFlowDecomp(G, flow_attr="flow", **kw)
    assert split.solve()
    whole = fp.MinFlowDecomp(G, flow_attr="flow", optimization_options=OFF, **kw)
    assert whole.solve()
    assert split.get_objective_value() == whole.get_objective_value()
    assert split.is_valid_solution()
    assert all(w > 0 for w in split.get_solution()["weights"])
    return split


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("weight_type", [int, float])
def test_edge_weighted(seed, weight_type):
    G, _ = random_graph(seed)
    m = check(G, weight_type=weight_type)
    assert m.solve_statistics["component_split_num_components"] == 3


@pytest.mark.parametrize("seed", range(10))
def test_zero_flow_component_and_ignored_edges(seed):
    G, rnd = random_graph(seed, zero_component=True)
    ignored = rnd.sample(sorted(G.edges()), 2)
    m = check(G, weight_type=int, elements_to_ignore=ignored)
    assert m.solve_statistics["component_split_num_components"] <= 2


@pytest.mark.parametrize("seed", range(10))
def test_node_weighted(seed):
    G, _ = random_graph(seed, num_components=2)
    H = node_weighted(G)
    m = check(H, weight_type=int, flow_attr_origin="node")
    assert m.solve_statistics["component_split_num_components"] == 2
    nodes = set(H.nodes())
    assert all(set(p) <= nodes for p in m.get_solution()["paths"])


def test_not_split_with_subpath_constraints():
    G, _ = random_graph(0)
    u, v = next(iter(G.edges()))
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=[[(u, v)]])
    assert m.solve() and m.is_valid_solution()
    assert "component_split_num_components" not in m.solve_statistics


def test_not_split_when_a_component_without_ignored_edges_breaks_conservation():
    # Component c0 has an ignored edge, so the whole graph is not checked for flow conservation; component c1 has no
    # ignored edge and is not conserved: kFlowDecomp on c1 alone would raise, so the graph is not split.
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=2)
    G.add_edge("b", "c", flow=2)
    G.add_edge("x", "y", flow=3)
    G.add_edge("y", "z", flow=1)
    G.add_edge("y", "w", flow=1)
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, elements_to_ignore=[("a", "b")])
    m.solve()
    assert "component_split_num_components" not in m.solve_statistics


@pytest.fixture(autouse=True)
def _without_affine_decomposition(monkeypatch):
    # These tests inspect the loop over k of MinFlowDecomp, which the route-exchange decomposition (default on for
    # small integer instances, solved before the loop) would bypass; it is tested in test_affine_decomposition.py
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_affine_decomposition", False)

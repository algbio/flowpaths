import networkx as nx
import pytest

import flowpaths as fp


def diamond():
    G = nx.DiGraph()
    G.add_edges_from([("a", "b"), ("b", "c"), ("a", "d"), ("d", "c")])
    return G


def two_components():
    G = nx.DiGraph()
    G.add_edges_from([("a", "b"), ("b", "c"), ("a", "d"), ("d", "c"), ("x", "y")])
    return G


def cyclic():
    G = nx.DiGraph()
    G.add_edges_from([("a", "b"), ("b", "c"), ("c", "b"), ("c", "d")])
    return G


def assert_is_walk_in(G, walk):
    assert all(v in G.nodes() for v in walk), f"{walk} has nodes not in the input graph"
    assert all(G.has_edge(u, v) for u, v in zip(walk[:-1], walk[1:])), f"{walk} is not a walk in the input graph"


def covered_edges(walks):
    return {(u, v) for w in walks for u, v in zip(w[:-1], w[1:])}


def covered_nodes(walks):
    return {v for w in walks for v in w}


@pytest.mark.parametrize("make_graph", [diamond, two_components])
def test_min_path_cover_edge_paths_are_in_the_input_graph(make_graph):
    G = make_graph()
    model = fp.MinPathCover(G)
    model.solve()
    assert model.is_solved()
    paths = model.get_solution()["paths"]
    for path in paths:
        assert_is_walk_in(G, path)
    assert covered_edges(paths) == set(G.edges())
    k_model = fp.kPathCover(G, k=len(paths))
    k_model.solve()
    assert k_model.is_solved()
    assert len(k_model.get_solution()["paths"]) == len(paths) == model.get_objective_value()


@pytest.mark.parametrize("make_graph", [diamond, two_components])
def test_min_path_cover_node_paths_are_in_the_input_graph(make_graph):
    G = make_graph()
    model = fp.MinPathCover(G, cover_type="node")
    model.solve()
    assert model.is_solved()
    paths = model.get_solution()["paths"]
    for path in paths:
        assert_is_walk_in(G, path)
    assert covered_nodes(paths) == set(G.nodes())
    # A diamond needs only 2 paths to cover its nodes; the second component needs one more.
    assert len(paths) == (2 if make_graph is diamond else 3)


def test_k_path_cover_node_cover():
    # This used to raise TypeError (int + str when naming the internal node attribute).
    G = diamond()
    model = fp.kPathCover(G, k=2, cover_type="node")
    model.solve()
    assert model.is_solved()
    paths = model.get_solution()["paths"]
    for path in paths:
        assert_is_walk_in(G, path)
    assert covered_nodes(paths) == set(G.nodes())


def test_min_path_cover_node_cover_with_ignored_node_and_constraint():
    G = diamond()
    model = fp.MinPathCover(G, cover_type="node", elements_to_ignore=["d"])
    model.solve()
    assert model.is_solved()
    paths = model.get_solution()["paths"]
    assert len(paths) == 1
    assert_is_walk_in(G, paths[0])

    model = fp.MinPathCover(G, cover_type="node", elements_to_ignore=["d"], subpath_constraints=[["a", "d"]])
    model.solve()
    assert model.is_solved()
    paths = model.get_solution()["paths"]
    assert len(paths) == 2
    for path in paths:
        assert_is_walk_in(G, path)
    assert any(path[:2] == ["a", "d"] for path in paths)


def test_min_path_cover_edge_with_constraint_and_additional_start():
    G = diamond()
    G.add_edge("b", "e")
    model = fp.MinPathCover(G, subpath_constraints=[[("a", "b"), ("b", "c")]], additional_starts=["b"])
    model.solve()
    assert model.is_solved()
    paths = model.get_solution()["paths"]
    for path in paths:
        assert_is_walk_in(G, path)
    assert covered_edges(paths) == set(G.edges())
    assert any(path[:3] == ["a", "b", "c"] for path in paths)
    # a-b-c, a-d-c, and b-e (starting at the additional start b)
    assert len(paths) == 3


@pytest.mark.parametrize("cover_type", ["edge", "node"])
def test_min_path_cover_cycles_walks_are_in_the_input_graph(cover_type):
    G = cyclic()
    model = fp.MinPathCoverCycles(G, cover_type=cover_type)
    model.solve()
    assert model.is_solved()
    walks = model.get_solution()["walks"]
    for walk in walks:
        assert_is_walk_in(G, walk)
    if cover_type == "edge":
        assert covered_edges(walks) == set(G.edges())
    else:
        assert covered_nodes(walks) == set(G.nodes())
    assert len(walks) == 1


@pytest.mark.parametrize("model_class", [fp.MinPathsMinDiscordantNodes, fp.MinPathsMinDiscordantNodesCycles])
def test_min_paths_min_discordant_nodes_with_additional_start(model_class):
    # The path cover giving the lower bound (and the seed) is built on the node-expanded graph, where the
    # additional start is a.0; it used to receive "a" and raise ValueError.
    G = nx.DiGraph()
    for v, f in [("s", 1), ("a", 2), ("t", 2)]:
        G.add_node(v, flow=f)
    G.add_edges_from([("s", "a"), ("a", "t")])
    model = model_class(
        G=G,
        flow_attr="flow",
        weight_type=int,
        discordance_tolerance=0.0,
        max_num_paths=4,
        additional_starts=["a"],
    )
    model.solve()
    assert model.is_solved()
    key = "paths" if "paths" in model.get_solution() else "walks"
    assert sorted(map(tuple, model.get_solution()[key])) == [("a", "t"), ("s", "a", "t")]

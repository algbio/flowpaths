"""MinPathCover / kPathCover without subpath constraints (with them: tests/test_constrained_min_flow_cover.py): one minimum flow (optimize_with_min_flow_cover) instead of the
ILP. Its paths must be a valid cover of the same (minimum) size as the ILP's, on random DAGs, with edge and node covers,
ignored elements and additional starts / ends."""
import random

import networkx as nx
import pytest

import flowpaths as fp

OFF = {"optimize_with_min_flow_cover": False}


def random_dag(seed, n=12, p=0.25):
    rnd = random.Random(seed)
    G = nx.DiGraph()
    names = [f"v{i}" for i in range(n)]
    G.add_nodes_from(names)
    for i in range(n):
        for j in range(i + 1, n):
            if rnd.random() < p:
                G.add_edge(names[i], names[j])
    G.remove_nodes_from([v for v in list(G.nodes()) if G.degree(v) == 0])
    return G, rnd


def covered(G, paths, cover_type, ignore):
    if cover_type == "edge":
        used = {(p[i], p[i + 1]) for p in paths for i in range(len(p) - 1)}
        return all(e in used for e in G.edges() if e not in ignore)
    used = {v for p in paths for v in p}
    return all(v in used for v in G.nodes() if v not in ignore)


def is_path(G, p):
    return len(p) >= 1 and all(G.has_edge(p[i], p[i + 1]) for i in range(len(p) - 1))


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("cover_type", ["edge", "node"])
def test_min_path_cover_equals_ilp(seed, cover_type):
    G, rnd = random_dag(seed)
    if G.number_of_edges() == 0:
        pytest.skip("empty graph")
    if cover_type == "edge":
        ignore = rnd.sample(sorted(G.edges()), k=min(2, G.number_of_edges()) * (seed % 2))
    else:
        ignore = rnd.sample(sorted(G.nodes()), k=min(2, G.number_of_nodes()) * (seed % 2))
    starts = rnd.sample(sorted(G.nodes()), k=1) if seed % 3 == 0 else []
    ends = rnd.sample(sorted(G.nodes()), k=1) if seed % 3 == 1 else []
    kw = dict(cover_type=cover_type, elements_to_ignore=ignore, additional_starts=starts, additional_ends=ends)

    fast = fp.MinPathCover(G, **kw)
    assert fast.solve()
    ilp = fp.MinPathCover(G, optimization_options=OFF, **kw)
    assert ilp.solve()

    assert fast.get_objective_value() == ilp.get_objective_value()
    sol = fast.get_solution()
    assert len(sol["paths"]) == fast.get_objective_value()
    fast.model.get_solution()
    assert fast.model.is_valid_solution()
    assert all(is_path(G, p) for p in sol["paths"])
    assert covered(G, sol["paths"], cover_type, set(ignore))
    if fast.get_objective_value() > 0:
        assert "min_flow_cover_size" in fast.solve_statistics


@pytest.mark.parametrize("seed", range(10))
def test_kpathcover_more_paths_than_width(seed):
    G, _ = random_dag(seed)
    if G.number_of_edges() == 0:
        pytest.skip("empty graph")
    width = fp.MinPathCover(G).get_lowerbound_k()
    m = fp.kPathCover(G, k=width + 2)
    assert m.solve()
    assert len(m.get_solution()["paths"]) == width + 2
    assert m.is_valid_solution()
    assert m.solve_statistics["min_flow_cover_size"] == width


def test_kpathcover_too_few_paths_uses_the_ilp():
    G = nx.DiGraph([("a", "b"), ("a", "c"), ("a", "d")])
    m = fp.kPathCover(G, k=2)
    assert "min_flow_cover_size" not in m.solve_statistics
    assert not m.solve()


def test_with_subpath_constraints():
    # contiguous constraints: the minimum flow too (see tests/test_constrained_min_flow_cover.py); gapped ones: the ILP
    G = nx.DiGraph([("a", "b"), ("b", "c"), ("a", "c"), ("b", "x"), ("x", "c")])
    m = fp.MinPathCover(G, subpath_constraints=[[("a", "b"), ("b", "c")]])
    assert m.solve() and m.get_objective_value() == 3
    assert m.solve_statistics["min_flow_cover_size"] == 3
    m = fp.MinPathCover(G, subpath_constraints=[[("a", "b"), ("x", "c")], [("a", "c")]],
                        optimization_options={"optimize_with_constraint_gap_filling": False})
    assert m.solve() and m.get_objective_value() == 3
    assert "min_flow_cover_size" not in m.solve_statistics

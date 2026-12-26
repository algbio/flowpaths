"""
The lower bounds on the number of paths (walks) from the width counted the edges of the global source and sink as edges
to cover. With additional starts / ends, or with ignored edges, this can exceed the minimum:
MinPathsMinDiscordantNodes returned 3 paths instead of 2 (same objective), and MinPathCoverCycles 2 walks instead of 1. MinPathCoverCycles
also raised a ValueError if walks can start only at additional starts. Checked against brute force over all sets of paths
(walks with at most 2 traversals of an edge, for the covers).
"""
import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp

ONE_THREAD = {"threads": 1}


def walks_from_to(G, starts, ends, max_traversals):
    def extend(walk, counts):
        if walk[-1] in ends:
            yield tuple(walk)
        for v in G.successors(walk[-1]):
            if counts.get((walk[-1], v), 0) < max_traversals:
                e = (walk[-1], v)
                yield from extend(walk + [v], {**counts, e: counts.get(e, 0) + 1})
    for s in starts:
        yield from extend([s], {})


def min_cover(G, required, additional_starts=(), additional_ends=(), max_traversals=1):
    """The minimum number of paths covering the required nodes and edges, or None."""
    starts = [v for v in G if G.in_degree(v) == 0 or v in additional_starts]
    ends = {v for v in G if G.out_degree(v) == 0 or v in additional_ends}
    covered = {frozenset(required & (set(w) | set(zip(w, w[1:])))) for w in walks_from_to(G, starts, ends, max_traversals)}
    covered = [c for c in covered if not any(c < d for d in covered)]
    return next((k for k in range(1, len(required) + 1)
                 if any(frozenset().union(*c) == required for c in itertools.combinations(covered, k))), None)


def test_discordant_nodes_with_additional_start_and_end():
    G = nx.DiGraph([("v1", "v2"), ("v0", "v2")])
    for v, f in dict(v0=2, v1=1, v2=3).items():
        G.nodes[v]["flow"] = f
    model = fp.MinPathsMinDiscordantNodes(G, "flow", weight_type=int, additional_starts=["v0"], additional_ends=["v1"],
                                          solver_options=ONE_THREAD)
    assert model.solve()
    assert len(model.get_solution()["paths"]) == 2 and model.get_objective_value() == 0


def random_graph(rnd, cyclic):
    nodes = [f"v{i}" for i in range(rnd.randint(3, 5))]
    G = nx.DiGraph()
    nx.add_path(G, nodes)
    for _ in range(rnd.randint(1, 3)):
        u, v = rnd.sample(nodes, 2) if cyclic else sorted(rnd.sample(nodes, 2))
        if v != nodes[0] and u != nodes[-1]:  # the first node stays a source, and the last one a sink
            G.add_edge(u, v)
    return G


@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("seed", range(30))
def test_min_paths_min_discordant_nodes_random(seed, cyclic):
    # With tolerance 1 the intervals are [0, 100], so no node is discordant in a cover by paths of weight 1: the optimum
    # is 0, with the minimum number of paths covering all nodes and edges
    rnd = random.Random(seed)
    G = random_graph(rnd, cyclic)
    nx.set_node_attributes(G, 50, "flow")
    starts = rnd.sample(sorted(G), rnd.randint(1, 2))
    ends = rnd.sample(sorted(G), rnd.randint(1, 2))
    best = min_cover(G, set(G.nodes()) | set(G.edges()), starts, ends, max_traversals=2 if cyclic else 1)
    cls = fp.MinPathsMinDiscordantNodesCycles if cyclic else fp.MinPathsMinDiscordantNodes
    model = cls(G, "flow", weight_type=int, discordance_tolerance=1, additional_starts=starts, additional_ends=ends,
                solver_options=ONE_THREAD)
    assert model.get_lowerbound_k() <= best
    assert model.solve() and model.get_objective_value() == 0
    solution = model.get_solution(False)
    assert len(solution["walks" if cyclic else "paths"]) == best


@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("seed", range(30))
def test_min_path_cover_random(seed, cyclic):
    rnd = random.Random(seed)
    G = random_graph(rnd, cyclic)
    ignored = rnd.sample(sorted(G.edges()), rnd.randint(0, G.number_of_edges() - 1))
    starts, ends = rnd.sample(sorted(G), rnd.randint(0, 1)), rnd.sample(sorted(G), rnd.randint(0, 1))
    best = min_cover(G, set(G.edges()) - set(ignored), starts, ends, max_traversals=2 if cyclic else 1)
    model = (fp.MinPathCoverCycles if cyclic else fp.MinPathCover)(
        G, cover_type="edge", elements_to_ignore=ignored, additional_starts=starts, additional_ends=ends,
        solver_options=ONE_THREAD)
    assert model.get_lowerbound_k() <= best
    assert model.solve() and model.get_objective_value() == best


def test_cover_with_ignored_source_edge():
    G = nx.DiGraph([("a", "c"), ("b", "c"), ("c", "d"), ("d", "c"), ("c", "t")])
    model = fp.MinPathCoverCycles(G, cover_type="edge", elements_to_ignore=[("a", "c")], solver_options=ONE_THREAD)
    assert model.solve() and model.get_objective_value() == 1


def test_cover_with_additional_starts_only():
    G = nx.DiGraph([("a", "b"), ("b", "a"), ("b", "t")])
    model = fp.MinPathCoverCycles(G, cover_type="edge", additional_starts=["a"], solver_options=ONE_THREAD)
    assert model.solve() and model.get_objective_value() == 1


def test_cover_tries_one_walk_per_constraint(monkeypatch):
    # Two edges and three constraints (one repeated): k = 1, ..., 5 are tried
    tried = []
    original = fp.kPathCoverCycles.solve

    def solve(self):
        tried.append(self.k)
        original(self)
        self._is_solved = False
        monkeypatch.setattr(self.solver, "get_model_status", lambda: "kInfeasible")
        return False

    monkeypatch.setattr(fp.kPathCoverCycles, "solve", solve)
    G = nx.DiGraph([("a", "b"), ("b", "c")])
    model = fp.MinPathCoverCycles(G, cover_type="edge", subset_constraints=[[("a", "b")], [("b", "c")], [("a", "b"), ("b", "c")]],
                                  solver_options=ONE_THREAD)
    assert not model.solve() and tried == [1, 2, 3, 4, 5]

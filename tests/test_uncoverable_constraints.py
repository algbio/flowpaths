"""
A subpath constraint on no source-sink path makes every k infeasible: `has_uncoverable_subpath_constraint()` detects it
structurally, and NumPathsOptimization stops at once (flowpaths-paper notes/52; before, it tried every k up to its time
limit). Checked against an enumeration of the source-sink paths on random DAGs.
"""
import random
import time

import networkx as nx
import pytest

import flowpaths as fp


def random_dag(seed):
    rng = random.Random(seed)
    while True:
        n = rng.randint(5, 8)
        G = nx.DiGraph()
        G.add_nodes_from(str(i) for i in range(n))
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.3:
                    G.add_edge(str(i), str(j))
        G.remove_nodes_from([v for v in list(G.nodes()) if G.degree(v) == 0])
        if G.number_of_nodes() >= 4:
            break
    for v in G.nodes():
        G.nodes[v]["flow"] = rng.randint(1, 9)
    for e in G.edges():
        G.edges[e]["flow"] = rng.randint(1, 9)
    return G, rng


def st_paths(G):
    sources = [v for v in G.nodes() if G.in_degree(v) == 0]
    sinks = [v for v in G.nodes() if G.out_degree(v) == 0]
    return [p for s in sources for t in sinks for p in nx.all_simple_paths(G, s, t)] + \
        [[v] for v in G.nodes() if G.in_degree(v) == 0 and G.out_degree(v) == 0]


def covered(path, constraint, node_weighted):
    if node_weighted:  # node-mode constraints: the nodes in this order (contiguity not required)
        idx = [path.index(v) if v in path else -1 for v in constraint]
        return all(i >= 0 for i in idx) and idx == sorted(idx)
    edges = {(path[i], path[i + 1]) for i in range(len(path) - 1)}
    return all(e in edges for e in constraint)


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("node_weighted", [True, False])
def test_uncoverable_matches_enumeration(seed, node_weighted):
    G, rng = random_dag(seed)
    paths = st_paths(G)
    nodes = sorted(G.nodes(), key=int)
    for _ in range(6):
        if node_weighted:
            c = rng.sample(nodes, rng.randint(1, 3))  # any order
            c_sorted = sorted(c, key=int)
        else:
            edges = sorted(G.edges(), key=lambda e: (int(e[0]), int(e[1])))
            c = sorted(rng.sample(edges, min(len(edges), rng.randint(1, 2))), key=lambda e: (int(e[0]), int(e[1])))
        expected = not any(covered(p, sorted(c, key=int) if node_weighted else c, node_weighted) for p in paths)
        m = fp.kLeastAbsErrors(G, "flow", k=2, flow_attr_origin="node" if node_weighted else "edge",
                               subpath_constraints=[c], solver_options={"threads": 1})
        assert m.has_uncoverable_subpath_constraint() == expected, (seed, c)
        if expected:
            npo = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, G=G, flow_attr="flow",
                                          flow_attr_origin="node" if node_weighted else "edge",
                                          subpath_constraints=[c], stop_on_delta_rel=0.1, time_limit=30,
                                          solver_options={"threads": 1})
            t = time.time()
            assert not npo.solve()
            assert time.time() - t < 5
        else:
            m.solve()
            assert m.is_solved()


def test_annotated_npo_stops():
    G = nx.DiGraph()
    for v, f in {"s": 5, "a": 3, "b": 2, "t": 5, "x": 1}.items():
        G.add_node(v, flow=f)
    G.add_edges_from([("s", "a"), ("s", "b"), ("a", "t"), ("b", "t"), ("x", "t")])
    npo = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, G=G, flow_attr="flow", flow_attr_origin="node",
                                  annotated_paths=[["s", "a", "t"]], subpath_constraints=[["x", "a"]],
                                  subpath_constraints_min_weight=0, min_num_paths=0, stop_on_delta_rel=0.3,
                                  time_limit=30, solver_options={"threads": 1})
    t = time.time()
    assert not npo.solve()
    assert time.time() - t < 5

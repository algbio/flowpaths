import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp


def path_graph():
    # Intervals with tolerance 0.1: s, t in [3.6, 4.4], a in [4.5, 5.5]. With weight 4 only a is discordant.
    G = nx.DiGraph()
    for v, f in [("s", 4), ("a", 5), ("t", 4)]:
        G.add_node(v, flow=f)
    G.add_edges_from([("s", "a"), ("a", "t")])
    return G


@pytest.mark.parametrize("model_class", [fp.kMinDiscordantNodes, fp.kMinDiscordantNodesCycles])
def test_integer_weights_with_fractional_interval_ends(model_class):
    # With a strict margin of 1 around the interval ends, the totals 4 (at a) and 5 (at s, t) were neither
    # concordant nor discordant, so weights 4 and 5 were excluded and the reported optimum was 3 (weight 2).
    model = model_class(path_graph(), flow_attr="flow", k=1, weight_type=int, discordance_tolerance=0.1)
    model.solve()
    assert model.is_solved()
    assert model.get_objective_value() == 1
    assert model.get_solution()["weights"] == [4]


def brute_force_min_discordant(G, k, tolerance, max_weight):
    sources = [v for v in G.nodes() if G.in_degree(v) == 0]
    sinks = [v for v in G.nodes() if G.out_degree(v) == 0]
    paths = [p for s in sources for t in sinks for p in nx.all_simple_paths(G, s, t)]
    best = None
    for chosen in itertools.combinations_with_replacement(range(len(paths)), k):
        # the model requires every edge (hence every node) to be covered by some path
        covered = {e for i in chosen for e in zip(paths[i][:-1], paths[i][1:])}
        if covered != set(G.edges()):
            continue
        for weights in itertools.product(range(max_weight + 1), repeat=k):
            explained = {v: 0 for v in G.nodes()}
            for i, w in zip(chosen, weights):
                for v in paths[i]:
                    explained[v] += w
            discordant = sum(
                1
                for v in G.nodes()
                if not ((1 - tolerance) * G.nodes[v]["flow"] - 1e-9 <= explained[v] <= (1 + tolerance) * G.nodes[v]["flow"] + 1e-9)
            )
            best = discordant if best is None else min(best, discordant)
    return best


@pytest.mark.parametrize("seed", range(12))
def test_integer_weights_against_brute_force(seed):
    rnd = random.Random(seed)
    G = nx.DiGraph()
    nodes = ["s", "a", "b", "c", "t"]
    for v in nodes:
        G.add_node(v, flow=rnd.randint(1, 7))
    G.add_edges_from([("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t"), ("a", "t")])
    # covering the 6 edges needs 3 paths: s-a-c-t, s-b-c-t, s-a-t
    k = rnd.choice([3, 4])
    tolerance = rnd.choice([0.1, 0.15, 0.25])
    # larger weights make every node they traverse discordant (above)
    expected = brute_force_min_discordant(G, k, tolerance, max_weight=10)
    model = fp.kMinDiscordantNodes(G, flow_attr="flow", k=k, weight_type=int, discordance_tolerance=tolerance)
    model.solve()
    assert model.is_solved()
    assert model.get_objective_value() == expected

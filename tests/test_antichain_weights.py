"""
Tests of the antichain-determined path weights (`optimize_with_antichain_weights`, flowpaths/utils/antichains.py):

- the structure of the maximum antichains (width, leftmost / rightmost, the edges in some maximum antichain, the exact
  test "all maximum antichains have the same values") against brute force on small random DAGs, with zero-flow and
  ignored edges and non-conserved flows;
- the claim (k = width: the weights are the values of every maximum antichain) on ground-truth decompositions;
- the fixed weights, the pairing and the certificate never cut off an optimum: the same MinFlowDecomp optimum and the
  same kFlowDecomp feasibility with the option on and off, also with ignored and zero-flow edges, subpath constraints,
  contraction, and with the weights only determined (lexicographic symmetry breaking).
"""

import itertools
import random
from collections import Counter

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import antichains

from test_contraction import random_graph, random_subpaths

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
AC = {"optimize_with_antichain_weights": True}
AC_NO_PAIRING = {"optimize_with_antichain_weights": True, "antichain_weights_pairing": False}
AC_PAIRING = {"optimize_with_antichain_weights": True, "antichain_weights_pairing": True}
AC_CUTS = {"optimize_with_antichain_weights": True, "optimize_with_exact_cut_weights": True}
NO_GREEDY = {"optimize_with_greedy": False}


def with_zero_edges(G: nx.DiGraph, seed: int, num: int = 3) -> nx.DiGraph:
    """Adds up to `num` zero-flow edges (forward in a topological order, so the graph stays acyclic)."""
    rnd = random.Random(seed)
    H = G.copy()
    nodes = list(nx.topological_sort(H))
    for _ in range(rnd.randint(1, num)):
        i, j = sorted(rnd.sample(range(len(nodes)), 2))
        # (not into a source, nor out of a sink, which would change the source-to-sink paths)
        if not H.has_edge(nodes[i], nodes[j]) and H.in_degree(nodes[j]) > 0 and H.out_degree(nodes[i]) > 0:
            H.add_edge(nodes[i], nodes[j], flow=0)
    return H


def dense_graph(seed: int):
    """Many paths on few nodes, so that the minimum number of paths often exceeds the width."""
    return random_graph(seed, n=random.Random(seed).randint(4, 6), num_paths=random.Random(seed + 1).randint(4, 6), max_weight=7)


def series_splits(seed: int) -> nx.DiGraph:
    """
    Splits in series: a flow T enters node m0, splits into 2-3 parallel chains with random positive values summing to T,
    merges into m1, and so on (always decomposable; the values of the splits often differ, so that the certificate
    applies), with a random edge between two consecutive splits (keeping the flow conserved: it takes 1 unit of flow).
    """
    rnd = random.Random(seed)
    total = rnd.randint(5, 12)
    G = nx.DiGraph()
    G.graph["id"] = f"splits{seed}"
    G.add_edge("src", "m0", flow=total)
    num_splits = rnd.randint(2, 3)
    for i in range(num_splits):
        parts = rnd.randint(2, 3)
        cuts = sorted(rnd.sample(range(1, total), parts - 1))
        values = [b - a for a, b in zip([0] + cuts, cuts + [total])]
        for j, value in enumerate(values):
            G.add_edge(f"m{i}", f"c{i}_{j}", flow=value)
            G.add_edge(f"c{i}_{j}", f"m{i + 1}", flow=value)
    G.add_edge(f"m{num_splits}", "snk", flow=total)
    return G


def brute_force_maximum_antichains(stG, exact: dict) -> list:
    D = [e for e, value in exact.items() if value > 0]
    Z = {e for e, value in exact.items() if value == 0}
    H = nx.DiGraph()
    H.add_nodes_from(stG.nodes())
    H.add_edges_from(e for e in stG.edges() if e not in Z)
    reach = {u: nx.descendants(H, u) | {u} for u in H.nodes()}

    def comparable(a, b):
        return b[0] in reach[a[1]] or a[0] in reach[b[1]]

    for r in range(len(D), 0, -1):
        found = [A for A in itertools.combinations(D, r) if all(not comparable(a, b) for a, b in itertools.combinations(A, 2))]
        if found:
            return found
    return []


# ------------------------------------------------------------------------------------------ the structure (brute force)

@pytest.mark.parametrize("seed", range(150))
def test_structure_against_brute_force(seed):
    rnd = random.Random(seed)
    G, _, _ = (dense_graph if seed % 2 else random_graph)(seed)
    G = with_zero_edges(G, seed)
    stG = fp.stDAG(G)
    ignored = {e for e in G.edges() if rnd.random() < 0.15}
    flows = {e: G.edges[e]["flow"] for e in G.edges()}
    if seed % 3 == 0:
        # non-conserved flows (as with ignored edges), to get inconsistent instances
        for e in flows:
            if flows[e] > 0 and rnd.random() < 0.25:
                flows[e] = max(1, flows[e] + rnd.randint(-2, 2))
    exact = {e: flows[e] for e in G.edges() if e not in ignored}
    if sum(1 for value in exact.values() if value > 0) > 15:
        pytest.skip("too many edges for brute force")
    structure = antichains.compute_antichain_structure(stG, exact, 0.0, 1e-9)
    maximum = brute_force_maximum_antichains(stG, exact)
    if structure is None:
        assert not maximum
        return
    maximum_sets = [set(A) for A in maximum]
    assert structure.width == len(maximum[0])
    assert set(structure.leftmost) in maximum_sets and set(structure.rightmost) in maximum_sets
    assert structure.antichain_edges == set(itertools.chain(*maximum))
    multisets = {tuple(sorted(exact[e] for e in A)) for A in maximum}
    assert structure.consistent_multisets == (len(multisets) == 1)
    assert structure.left_right_differ == (Counter(exact[e] for e in structure.leftmost) != Counter(exact[e] for e in structure.rightmost))
    # the maximum-weight antichain with unit weights is a maximum antichain
    value, antichain = antichains.max_weight_antichain(stG, exact, {}, 0.0)
    assert value == structure.width and set(antichain) in maximum_sets


# ------------------------------------------------------------------------------------------ the claim (ground truth)

@pytest.mark.parametrize("seed", range(80))
def test_claim_on_ground_truth(seed):
    G, paths, weights = (dense_graph if seed % 2 else random_graph)(seed)
    G = with_zero_edges(G, seed)
    stG = fp.stDAG(G)
    exact = {e: G.edges[e]["flow"] for e in G.edges()}
    structure = antichains.compute_antichain_structure(stG, exact, 0.0, 1e-9)
    edge_sets = [set(zip(p[:-1], p[1:])) for p in paths]
    # every edge of D lies on a path; the ground truth has len(paths) >= width paths
    assert structure.width <= len(paths)
    if structure.width == len(paths):
        assert structure.consistent
        assert Counter(structure.values) == Counter(weights)
        for e in structure.antichain_edges:
            on = [i for i, edges in enumerate(edge_sets) if e in edges]
            assert len(on) == 1 and weights[on[0]] == exact[e]


# ------------------------------------------------------------------------------------------ on/off: the same optimum

def cases(seed: int):
    G, paths, weights = (dense_graph if seed % 2 else random_graph)(seed)
    rnd = random.Random(seed)
    result = [("plain", G, {})]
    result.append(("zero_edges", with_zero_edges(G, seed), {}))
    result.append(("subpaths", G, {"subpath_constraints": random_subpaths(paths, seed)}))
    ignored = [e for e in sorted(G.edges()) if rnd.random() < 0.2]
    H = G.copy()
    for e in ignored:
        H.edges[e]["flow"] += rnd.randint(0, 5)  # the flow of an ignored edge is arbitrary
    result.append(("ignored", H, {"elements_to_ignore": ignored}))
    result.append(("splits", series_splits(seed), {}))
    return result


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("extra", [{}, {"optimize_with_unitig_contraction": True}, {"optimize_with_y_to_v_contraction": True},
                                   {"optimize_with_symmetry_breaking_lexicographic_paths": True},
                                   {"optimize_with_safe_sequences": False, "optimize_with_flow_safe_paths": False}],
                         ids=["base", "unitigs", "y_to_v", "lex", "no_safety"])
def test_min_flow_decomp_same_optimum(seed, extra):
    for name, G, kwargs in cases(seed):
        objectives = {}
        for config, options in [("off", {}), ("ac", AC), ("ac_pairing", AC_PAIRING), ("ac_cuts", AC_CUTS)]:
            model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={**NO_GREEDY, **extra, **options},
                                     solver_options=SOLVER_OPTIONS, **kwargs)
            model.solve()
            assert model.is_solved(), (name, config)
            assert model.is_valid_solution(), (name, config)
            objectives[config] = model.get_objective_value()
        assert len(set(objectives.values())) == 1, (name, objectives)


@pytest.mark.parametrize("seed", range(40))
def test_kflowdecomp_same_feasibility_at_width(seed):
    # At k = width (where the weights are fixed) and k = width + 1, with the option on and off
    for name, G, kwargs in cases(seed):
        ignored = set(kwargs.get("elements_to_ignore", []))
        stG = fp.stDAG(G)
        exact = {e: G.edges[e]["flow"] for e in G.edges() if e not in ignored}
        width = antichains.compute_antichain_structure(stG, exact, 0.0, 1e-9).width
        for k in [width, width + 1]:
            results = dict()
            for config, options in [("off", {}), ("ac", AC), ("ac_pairing", AC_PAIRING),
                                    ("ac_lex", {**AC_PAIRING, "optimize_with_symmetry_breaking_lexicographic_paths": True})]:
                model = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, optimization_options={**NO_GREEDY, **options},
                                       solver_options=SOLVER_OPTIONS, **kwargs)
                model.solve()
                results[config] = model.is_solved()
                if model.is_solved():
                    assert model.is_valid_solution()
                    if k == width and options:
                        # the weights are the values of a maximum antichain
                        weights = [w for w in model.get_solution(remove_empty_paths=False)["weights"]]
                        structure = antichains.compute_antichain_structure(stG, exact, 0.0, 1e-9)
                        assert Counter(weights) == Counter(structure.values)
            assert len(set(results.values())) == 1, (name, k, results)


@pytest.mark.parametrize("seed", range(60))
def test_certificate_is_a_valid_lower_bound(seed):
    # The certificate raises the lower bound only if no decomposition into width paths exists
    G = series_splits(seed) if seed % 2 else dense_graph(seed)[0]
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={**NO_GREEDY, **AC},
                             solver_options=SOLVER_OPTIONS)
    lowerbound = model.get_lowerbound_k()
    model.solve()
    assert model.is_solved() and model.is_valid_solution()
    assert model.get_objective_value() >= lowerbound
    stats = model.solve_statistics
    if stats.get("antichain_lowerbound_raised"):
        width = stats["antichain_width"]
        kfd = fp.kFlowDecomp(G, flow_attr="flow", k=width, weight_type=int, optimization_options=NO_GREEDY,
                             solver_options=SOLVER_OPTIONS)
        kfd.solve()
        assert not kfd.is_solved()


def test_certificate_raises_the_bound():
    # Two splits in series, 9 = 1 + 4 + 4 and 9 = 2 + 3 + 4: width 3, and the other lower bounds are 3 (the largest
    # value of each split is the same, so the weighted cut does not see it)
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=9)
    for i, f in enumerate([1, 4, 4]):
        G.add_edge("a", f"b{i}", flow=f)
        G.add_edge(f"b{i}", "d", flow=f)
    for i, f in enumerate([2, 3, 4]):
        G.add_edge("d", f"e{i}", flow=f)
        G.add_edge(f"e{i}", "t", flow=f)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={**NO_GREEDY, **AC},
                             solver_options=SOLVER_OPTIONS)
    model.solve()
    stats = model.solve_statistics
    assert stats["antichain_width"] == 3 and stats["antichain_lowerbound_before"] == 3
    assert stats["antichain_lowerbound_raised"] and stats["antichain_left_right_differ"]
    assert model.get_objective_value() == 4 and model.is_valid_solution()


def test_given_weights_and_pairing_statistics():
    # Two bubbles with the same values: k = width = 2, the weights are given, and the second bubble is paired with the
    # first (equal weight implies same path)
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 4), ("a", "b", 1), ("a", "c", 3), ("b", "d", 1), ("c", "d", 3), ("d", "e", 1), ("d", "g", 3),
                    ("e", "t", 1), ("g", "t", 3)]:
        G.add_edge(u, v, flow=f)
    model = fp.kFlowDecomp(G, flow_attr="flow", k=2, weight_type=int,
                           optimization_options={**NO_GREEDY, **AC_PAIRING, "optimize_with_safe_sequences": False,
                                                 "optimize_with_flow_safe_paths": False},
                           solver_options=SOLVER_OPTIONS)
    stats = model.solve_statistics
    assert stats["antichain_weights"] == "given"
    assert stats["antichain_pairing_one_fixings"] > 0
    assert "optimize_with_antichain_weights" in stats["optimizations_applied"]
    model.solve()
    assert model.is_solved() and model.is_valid_solution()
    assert sorted(model.get_solution()["weights"]) == [1, 3]


def test_option_is_registered():
    from flowpaths.utils import optimizationoptions
    known = optimizationoptions.get_known_optimization_options()
    assert {"optimize_with_antichain_weights", "antichain_weights_pairing"} <= known


@pytest.mark.parametrize("seed", range(40))
def test_value_assignment_same_feasibility(seed, monkeypatch):
    # The assignment of values to the layers (used when the antichain edges cannot be assigned to the fixed layers),
    # forced on every instance: the same feasibility at k = width and k = width + 1
    from flowpaths.utils import safetycuts
    count = Counter()
    for name, G, kwargs in cases(seed):
        ignored = set(kwargs.get("elements_to_ignore", []))
        stG = fp.stDAG(G)
        exact = {e: G.edges[e]["flow"] for e in G.edges() if e not in ignored}
        width = antichains.compute_antichain_structure(stG, exact, 0.0, 1e-9).width
        for k in [width, width + 1]:
            results = dict()
            for config, force in [("off", False), ("ac", False), ("ac_values", True)]:
                monkeypatch.setattr(safetycuts.SafetyCutsMixin, "_antichain_force_value_assignment", force)
                options = {} if config == "off" else AC_PAIRING
                model = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, optimization_options={**NO_GREEDY, **options},
                                       solver_options=SOLVER_OPTIONS, **kwargs)
                count[model.solve_statistics.get("antichain_weights")] += 1
                model.solve()
                results[config] = model.is_solved()
                if model.is_solved():
                    assert model.is_valid_solution()
            assert len(set(results.values())) == 1, (name, k, results)
    monkeypatch.setattr(safetycuts.SafetyCutsMixin, "_antichain_force_value_assignment", False)
    assert count["given_values"] + count["infeasible"] + count[None] > 0

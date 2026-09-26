"""
Tests of the graph contractions (flowpaths/utils/contraction.py): the unitig contraction
(`optimize_with_unitig_contraction`) and the Y-to-V contraction (`optimize_with_y_to_v_contraction`).

- Structural tests: the source-to-sink paths of the contracted graph, expanded, are exactly those of the original
  graph; the terms of the edges are distributed as documented; no parallel edges are created.
- Model tests: with contraction on and off, every model has the same optimal objective value and a valid solution,
  also with subpath constraints (coverage 1, fractional coverage, coverage by length), node weights, error scaling,
  ignored edges, additional edges, additional start/end nodes, path length factors, given weights, and bubbles
  producing parallel chains.
"""

import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import contraction

SOLVER_OPTIONS = {"threads": 1, "time_limit": 60}
CONTRACTIONS = {
    "unitigs": {"optimize_with_unitig_contraction": True},
    "y_to_v": {"optimize_with_y_to_v_contraction": True},
}


# ------------------------------------------------------------------------------------------
# Random graphs
# ------------------------------------------------------------------------------------------

def random_graph(seed: int, n: int = None, num_paths: int = None, subdivide: float = 0.4, max_weight: int = 10):
    """
    A random DAG, union of random weighted paths from a source S0/S1 to a sink T0/T1 through the nodes v0..v(n-1)
    (in this order), where some edges are subdivided into chains of 1-3 nodes x*. The flow of every edge is the sum of
    the weights of the paths through it, so it is conserved. Every edge also gets a random length.

    Returns the graph, the paths (lists of nodes) and their weights.
    """
    rnd = random.Random(seed)
    n = n or rnd.randint(4, 10)
    num_paths = num_paths or rnd.randint(2, 4)
    nodes = [f"v{i}" for i in range(n)]
    num_sources, num_sinks = rnd.randint(1, 2), rnd.randint(1, 2)
    paths, weights = [], []
    for _ in range(num_paths):
        middle = sorted(rnd.sample(range(n), rnd.randint(1, max(1, n // 2))))
        paths.append([f"S{rnd.randrange(num_sources)}"] + [nodes[i] for i in middle] + [f"T{rnd.randrange(num_sinks)}"])
        weights.append(rnd.randint(1, max_weight))

    edges = sorted({edge for path in paths for edge in zip(path[:-1], path[1:])})
    subdivisions = dict()
    counter = 0
    for edge in edges:
        if rnd.random() < subdivide:
            internal = [f"x{counter + j}" for j in range(rnd.randint(1, 3))]
            counter += len(internal)
            subdivisions[edge] = [edge[0]] + internal + [edge[1]]
    subdivided_paths = []
    for path in paths:
        subdivided = [path[0]]
        for edge in zip(path[:-1], path[1:]):
            subdivided += subdivisions.get(edge, list(edge))[1:]
        subdivided_paths.append(subdivided)

    G = nx.DiGraph()
    G.graph["id"] = f"random_graph_{seed}"
    for path, weight in zip(subdivided_paths, weights):
        for u, v in zip(path[:-1], path[1:]):
            if G.has_edge(u, v):
                G[u][v]["flow"] += weight
            else:
                G.add_edge(u, v, flow=weight)
    for u, v in G.edges():
        G[u][v]["length"] = rnd.randint(1, 5)
    return G, subdivided_paths, weights


def perturbed(G: nx.DiGraph, seed: int, amount: int = 3) -> nx.DiGraph:
    rnd = random.Random(seed)
    H = G.copy()
    for u, v in H.edges():
        H[u][v]["flow"] = max(0, H[u][v]["flow"] + rnd.randint(-amount, amount))
    return H


def random_subpaths(paths: list, seed: int, num: int = 2, max_length: int = 4) -> list:
    rnd = random.Random(seed)
    constraints = []
    for _ in range(num):
        path = rnd.choice(paths)
        a = rnd.randint(0, len(path) - 2)
        b = rnd.randint(a + 1, min(len(path) - 1, a + max_length))
        constraints.append(list(zip(path[a:b], path[a + 1:b + 1])))
    return constraints


def node_weighted(G: nx.DiGraph, paths: list, weights: list, seed: int, noise: int = 0) -> nx.DiGraph:
    rnd = random.Random(seed)
    H = nx.DiGraph()
    H.graph["id"] = G.graph["id"] + "_nodes"
    H.add_edges_from(G.edges())
    for v in H.nodes():
        H.nodes[v]["flow"] = max(0, sum(w for path, w in zip(paths, weights) if v in path) + rnd.randint(-noise, noise))
        H.nodes[v]["length"] = rnd.randint(1, 4)
    return H


def bubbles_graph() -> nx.DiGraph:
    # Two bubbles with parallel chains (alternative exons), a chain parallel to an edge, and a long chain.
    #   s -> a -> {b1 -> b2, c1 -> c2, d} -> e -> f -> g -> h -> t, a -> e
    G = nx.DiGraph()
    G.graph["id"] = "bubbles"
    for path, weight in [
        (["s", "a", "b1", "b2", "e", "f", "g", "h", "t"], 5),
        (["s", "a", "c1", "c2", "e", "f", "g", "h", "t"], 3),
        (["s", "a", "d", "e", "f", "g", "h", "t"], 2),
        (["s", "a", "e", "f", "g", "h", "t"], 7),
    ]:
        for u, v in zip(path[:-1], path[1:]):
            G.add_edge(u, v, flow=G[u][v]["flow"] + weight if G.has_edge(u, v) else weight)
    for u, v in G.edges():
        G[u][v]["length"] = len(u) + len(v)
    return G


def simple_paths_graph() -> nx.DiGraph:
    # Two disjoint simple paths: both are chains from the global source to the global sink
    G = nx.DiGraph()
    G.graph["id"] = "two_simple_paths"
    nx.add_path(G, ["a1", "a2", "a3", "a4"], flow=4)
    nx.add_path(G, ["b1", "b2", "b3"], flow=6)
    return G


# ------------------------------------------------------------------------------------------
# Structural tests
# ------------------------------------------------------------------------------------------

def all_st_paths(G) -> set:
    return {tuple(path) for path in nx.all_simple_paths(G, G.source, G.sink)}


def check_contraction_structure(stG, C: contraction.GraphContraction):
    H = C.graph
    assert type(H) is type(stG)
    # no edge from the global source to the global sink, no self-loops
    assert not H.has_edge(H.source, H.sink)
    assert nx.number_of_selfloops(H) == 0
    # every model edge stands for a path of stG
    for edge in H.edges():
        expansion = C.get_expansion(edge)
        assert len(expansion) >= 1
        assert all(stG.has_edge(*e) for e in expansion)
        assert all(a[1] == b[0] for a, b in zip(expansion[:-1], expansion[1:]))
        assert C._rename_node(edge[0]) == expansion[0][0] and C._rename_node(edge[1]) == expansion[-1][1]
        assert set(C.get_terms(edge)) <= set(e for group_edge in C._groups[edge] for e in C.get_expansion(group_edge))
    # the source-to-sink paths correspond one-to-one, via expansion
    expanded = [tuple(C.expand_path(list(path))) for path in all_st_paths(H)]
    assert len(expanded) == len(set(expanded))
    assert set(expanded) == all_st_paths(stG)
    # contracting the expanded paths gives back the paths of H
    for path in all_st_paths(H):
        assert tuple(C.contract_path(C.expand_path(list(path)))) == path
    # every edge of stG is in some expansion
    assert {e for edge in H.edges() for e in C.get_expansion(edge)} == set(stG.edges())


@pytest.mark.parametrize("seed", range(12))
def test_unitig_contraction_structure(seed):
    G, _, _ = random_graph(seed)
    stG = fp.stDAG(G)
    C = contraction.GraphContraction.unitigs(stG)
    check_contraction_structure(stG, C)
    # the terms partition the edges, and every edge is in exactly one expansion
    terms = [e for edge in C.graph.edges() for e in C.get_terms(edge)]
    assert sorted(terms) == sorted(stG.edges())
    assert all(C.get_model_edge(e) is not None for e in stG.edges())
    # no node of the contracted graph has in-degree and out-degree 1, except the kept internal nodes
    # of chains parallel to other edges (whose two model edges are in the same group)
    for v in C.graph.nodes():
        if C.graph.in_degree(v) == 1 and C.graph.out_degree(v) == 1:
            (a,), (b,) = C.graph.in_edges(v), C.graph.out_edges(v)
            assert C._groups[a] == C._groups[b]
    assert C.graph.number_of_edges() <= stG.number_of_edges()


@pytest.mark.parametrize("seed", range(12))
def test_y_to_v_contraction_structure(seed):
    G, _, _ = random_graph(seed)
    stG = fp.stDAG(G)
    edges_with_terms = set(stG.edges()) - set(stG.source_sink_edges)
    C = contraction.GraphContraction.y_to_v(stG, edges_with_terms)
    check_contraction_structure(stG, C)
    # every model edge carries the equality of at most one edge, which is contained only in it
    for edge in C.graph.edges():
        terms = C.get_terms(edge)
        assert len(terms) <= 1
        assert all(C.get_model_edge(e) == edge for e in terms)
    # the carried flow values are conserved in the contracted graph (so the dropped equalities are implied),
    # at every node where all incident model edges carry an equality
    flow = {edge: stG.edges[C.get_terms(edge)[0]]["flow"] for edge in C.graph.edges() if len(C.get_terms(edge)) == 1}
    for v in C.graph.nodes():
        in_edges, out_edges = list(C.graph.in_edges(v)), list(C.graph.out_edges(v))
        if v in (C.graph.source, C.graph.sink) or not all(e in flow for e in in_edges + out_edges):
            continue
        assert sum(flow[e] for e in in_edges) == sum(flow[e] for e in out_edges)
    assert C.graph.number_of_edges() <= stG.number_of_edges()


def test_parallel_chains_keep_a_node():
    stG = fp.stDAG(bubbles_graph())
    C = contraction.GraphContraction.unitigs(stG)
    check_contraction_structure(stG, C)
    H = C.graph
    # The chains a-b1-b2-e, a-c1-c2-e, a-d-e and the edge a-e are parallel: only one chain becomes the edge (a, e)
    # (here, the edge a-e itself stays), the others keep their first internal node
    assert H.has_edge("a", "e") and C.get_expansion(("a", "e")) == (("a", "e"),)
    assert H.has_edge("a", "b1") and H.has_edge("b1", "e")
    assert C.get_expansion(("b1", "e")) == (("b1", "b2"), ("b2", "e"))
    # The first model edge of a split chain carries the terms of the whole chain
    assert C.get_terms(("a", "b1")) == (("a", "b1"), ("b1", "b2"), ("b2", "e")) and C.get_terms(("b1", "e")) == ()
    # The chain e-f-g-h-t and the sink edge become one edge
    assert H.has_edge("e", H.sink) and len(C.get_expansion(("e", H.sink))) == 5
    # The trusted edges are mapped to both model edges of a split chain
    assert C.map_trusted_edges({("b2", "e")}) == {("a", "b1"), ("b1", "e")}


def test_chains_from_source_to_sink():
    stG = fp.stDAG(simple_paths_graph())
    for C in [contraction.GraphContraction.unitigs(stG),
              contraction.GraphContraction.y_to_v(stG, set(stG.edges()) - set(stG.source_sink_edges))]:
        check_contraction_structure(stG, C)
        # Each simple path keeps one node, since the graph has no edge from the global source to the global sink
        assert C.graph.number_of_edges() == 4


def test_identity_contraction():
    stG = fp.stDAG(bubbles_graph())
    C = contraction.GraphContraction.identity(stG)
    assert C.graph is stG and C.is_identity
    edge = ("a", "d")
    assert C.get_expansion(edge) == (edge,) and C.get_terms(edge) == (edge,) and C.get_model_edge(edge) == edge
    assert C.map_edge_sequence([edge]) == [edge]
    assert C.map_edge_multiset([edge, edge]) == [(edge, 2, 2)]


def test_undominated_error_lines():
    # With scaling 1, only the largest and the smallest values are needed
    assert contraction.undominated_error_lines([(5, 1), (3, 1), (7, 1), (5, 1)]) == ([(7, 1)], [(3, 1)])
    assert contraction.undominated_error_lines([(4, 0.5)]) == ([(4, 0.5)], [(4, 0.5)])
    # A line with a larger value and a smaller slope is not dominated
    decreasing, increasing = contraction.undominated_error_lines([(10, 0.5), (6, 1), (2, 1)])
    assert set(decreasing) == {(10, 0.5), (6, 1)} and increasing == [(2, 1)]
    # Brute force check of the equivalence on a grid
    rnd = random.Random(0)
    for _ in range(200):
        terms = [(rnd.randint(0, 10), rnd.choice([0.25, 0.5, 1])) for _ in range(rnd.randint(1, 5))]
        decreasing, increasing = contraction.undominated_error_lines(terms)
        for x in [i / 4 for i in range(0, 60)]:
            full = max(c * abs(f - x) for f, c in terms)
            kept = max([c * (f - x) for f, c in decreasing] + [c * (x - f) for f, c in increasing])
            assert abs(full - kept) < 1e-9


def test_group_by_value():
    groups = contraction.group_by_value([(5, 1, "a"), (3, 0.5, "b"), (5, 0.5, "c")])
    assert groups == [(5, 1.5, ["a", "c"]), (3, 0.5, ["b"])]


# ------------------------------------------------------------------------------------------
# Model tests: same optimum, valid solutions, with contraction on and off
# ------------------------------------------------------------------------------------------

def solve_and_check(make_model, contraction_names=("unitigs", "y_to_v"), expect_contracted=None):
    """Solves the model without contraction and with each contraction, and checks the objectives and solutions."""
    model = make_model({})
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    objective = model.get_objective_value()
    for name in contraction_names:
        contracted_model = make_model(dict(CONTRACTIONS[name]))
        contracted_model.solve()
        assert contracted_model.is_solved(), name
        assert contracted_model.is_valid_solution(), name
        assert contracted_model.get_objective_value() == pytest.approx(objective, abs=1e-6), name
        solution = contracted_model.get_solution()
        paths_key = next(key for key in ["_paths_internal", "_walks_internal", "paths", "walks"] if key in solution)
        # (with given weights, some paths may be empty)
        assert all(len(path) != 1 for path in solution[paths_key])
        if expect_contracted is not None and expect_contracted.get(name):
            statistics = contracted_model.solve_statistics
            if "contracted_edge_number" in statistics:
                assert statistics["contracted_edge_number"] < statistics["original_edge_number"]
    return objective


def model_cases(seed: int):
    G, paths, weights = random_graph(seed)
    Gn = perturbed(G, seed)
    k = len(paths)
    constraints = random_subpaths(paths, seed, num=2)
    rnd = random.Random(seed)
    ignored = rnd.sample(sorted(G.edges()), 2)
    scaling = {e: rnd.choice([0, 0.5, 1]) for e in rnd.sample(sorted(G.edges()), 4)}
    order = list(nx.topological_sort(G))
    additional_edges = []
    for a, b in itertools.combinations(range(len(order)), 2):
        if len(additional_edges) < 2 and rnd.random() < 0.2 and not G.has_edge(order[a], order[b]):
            additional_edges.append((order[a], order[b]))
    start, end = rnd.choice(order[1:-1]), rnd.choice(order[1:-1])
    GN = node_weighted(G, paths, weights, seed)
    GNn = node_weighted(G, paths, weights, seed, noise=2)
    node_constraints = [[path[i] for i in range(1, min(len(path) - 1, 4))] for path in paths[:1]]
    node_constraints = [c for c in node_constraints if len(c) > 0]
    so = SOLVER_OPTIONS

    return {
        # exact flow decompositions
        "kfd": lambda o: fp.kFlowDecomp(G, "flow", k=k, weight_type=int, optimization_options=dict(o, optimize_with_greedy=False), solver_options=so),
        "kfd_float": lambda o: fp.kFlowDecomp(G, "flow", k=k, weight_type=float, optimization_options=dict(o, optimize_with_greedy=False), solver_options=so),
        "kfd_ignored": lambda o: fp.kFlowDecomp(G, "flow", k=k, weight_type=int, elements_to_ignore=ignored, optimization_options=dict(o, optimize_with_greedy=False), solver_options=so),
        "kfd_given_weights": lambda o: fp.kFlowDecomp(G, "flow", k=k + 2, weight_type=int, solution_weights_superset=weights + [1, 2], optimization_options=dict(o, optimize_with_greedy=False), solver_options=so),
        "mfd": lambda o: fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options=o, solver_options=so),
        "mfd_subpaths": lambda o: fp.MinFlowDecomp(G, "flow", weight_type=int, subpath_constraints=constraints, optimization_options=o, solver_options=so),
        "mfd_subpaths_fraction": lambda o: fp.MinFlowDecomp(G, "flow", weight_type=int, subpath_constraints=constraints, subpath_constraints_coverage=0.5, optimization_options=o, solver_options=so),
        "mfd_subpaths_length": lambda o: fp.MinFlowDecomp(G, "flow", weight_type=int, subpath_constraints=constraints, subpath_constraints_coverage_length=0.6, length_attr="length", optimization_options=o, solver_options=so),
        "mfd_given_weights": lambda o: fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options=dict(o, optimize_with_given_weights=True), solver_options=so),
        "mfd_safety_as_subpaths": lambda o: fp.MinFlowDecomp(G, "flow", weight_type=int, subpath_constraints=constraints, optimization_options=dict(o, optimize_with_safety_as_subpath_constraints=True), solver_options=so),
        "mfd_safe_paths": lambda o: fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options=dict(o, optimize_with_safe_paths=True, optimize_with_safe_sequences=False), solver_options=so),
        "mfd_nodes": lambda o: fp.MinFlowDecomp(GN, "flow", flow_attr_origin="node", weight_type=int, optimization_options=o, solver_options=so),
        "mfd_nodes_subpaths": lambda o: fp.MinFlowDecomp(GN, "flow", flow_attr_origin="node", weight_type=int, subpath_constraints=node_constraints, optimization_options=o, solver_options=so),
        # least absolute errors
        "klae": lambda o: fp.kLeastAbsErrors(Gn, "flow", k=k, weight_type=int, optimization_options=o, solver_options=so),
        "klae_float": lambda o: fp.kLeastAbsErrors(Gn, "flow", k=k, weight_type=float, optimization_options=o, solver_options=so),
        "klae_subpaths_scaling_ignored": lambda o: fp.kLeastAbsErrors(Gn, "flow", k=k, weight_type=int, subpath_constraints=constraints, error_scaling=scaling, elements_to_ignore=ignored, optimization_options=o, solver_options=so),
        "klae_subpaths_length": lambda o: fp.kLeastAbsErrors(Gn, "flow", k=k, weight_type=int, subpath_constraints=constraints, subpath_constraints_coverage_length=0.5, length_attr="length", optimization_options=o, solver_options=so),
        "klae_additional": lambda o: fp.kLeastAbsErrors(Gn, "flow", k=k, weight_type=int, additional_edges=additional_edges, additional_edges_lambda=2.5, additional_starts=[start], additional_ends=[end], optimization_options=o, solver_options=so),
        "klae_cover_every_edge": lambda o: fp.kLeastAbsErrors(Gn, "flow", k=k, weight_type=int, cover_every_edge=True, trusted_edges_for_safety=list(Gn.edges()), optimization_options=o, solver_options=so),
        "klae_given_weights": lambda o: fp.kLeastAbsErrors(Gn, "flow", k=k, weight_type=int, solution_weights_superset=weights + [3], subpath_constraints=constraints, optimization_options=o, solver_options=so),
        "klae_nodes": lambda o: fp.kLeastAbsErrors(GNn, "flow", k=k, flow_attr_origin="node", weight_type=int, subpath_constraints=node_constraints, optimization_options=o, solver_options=so),
        # min path error
        "kmpe": lambda o: fp.kMinPathError(Gn, "flow", k=k, weight_type=int, optimization_options=o, solver_options=so),
        "kmpe_subpaths_scaling_ignored": lambda o: fp.kMinPathError(Gn, "flow", k=k, weight_type=int, subpath_constraints=constraints, error_scaling=scaling, elements_to_ignore=ignored, optimization_options=o, solver_options=so),
        "kmpe_additional": lambda o: fp.kMinPathError(Gn, "flow", k=k, weight_type=int, additional_edges=additional_edges, additional_edges_lambda=2.5, additional_starts=[start], additional_ends=[end], optimization_options=o, solver_options=so),
        "kmpe_path_length_factors": lambda o: fp.kMinPathError(Gn, "flow", k=k, weight_type=int, path_length_ranges=[[0, 6], [7, 12], [13, 10000]], path_length_factors=[1.0, 1.5, 2.0], optimization_options=o, solver_options=so),
        "kmpe_path_length_factors_length": lambda o: fp.kMinPathError(Gn, "flow", k=k, weight_type=int, length_attr="length", path_length_ranges=[[0, 15], [16, 30], [31, 10000]], path_length_factors=[1.0, 1.5, 2.0], optimization_options=o, solver_options=so),
        "kmpe_given_weights": lambda o: fp.kMinPathError(Gn, "flow", k=k, weight_type=int, solution_weights_superset=weights + [3], optimization_options=o, solver_options=so),
        "kmpe_safety_as_subpaths": lambda o: fp.kMinPathError(Gn, "flow", k=k, weight_type=int, subpath_constraints=constraints, optimization_options=dict(o, optimize_with_safety_as_subpath_constraints=True), solver_options=so),
        "kmpe_nodes_length": lambda o: fp.kMinPathError(GNn, "flow", k=k, flow_attr_origin="node", weight_type=int, length_attr="length", subpath_constraints=node_constraints, subpath_constraints_coverage_length=0.7, optimization_options=o, solver_options=so),
        # discordant nodes
        "kmdn": lambda o: fp.kMinDiscordantNodes(GNn, "flow", k=k, weight_type=int, subsequence_constraints=node_constraints, optimization_options=o, solver_options=so),
        "kmdn_float_start": lambda o: fp.kMinDiscordantNodes(GNn, "flow", k=k, weight_type=float, additional_starts=[start], optimization_options=o, solver_options=so),
        # other options of the models on DAGs
        "kfd_lex_symmetry_breaking": lambda o: fp.kFlowDecomp(G, "flow", k=k, weight_type=int, optimization_options=dict(o, optimize_with_greedy=False, optimize_with_symmetry_breaking_lexicographic_paths=True), solver_options=so),
        "klae_lp_tightening_antichain": lambda o: fp.kLeastAbsErrors(Gn, "flow", k=k, weight_type=int, cover_every_edge=True, trusted_edges_for_safety=list(Gn.edges()), optimization_options=dict(o, optimize_with_lp_tightening_constraints=True, optimize_with_safety_from_largest_antichain=True), solver_options=so),
        "kmpe_num_paths_optimization": lambda o: fp.NumPathsOptimization(model_type=fp.kMinPathError, stop_on_first_feasible=True, min_num_paths=k, max_num_paths=k + 1, G=Gn, flow_attr="flow", weight_type=int, optimization_options=o, solver_options=so),
        "mpmdn": lambda o: fp.MinPathsMinDiscordantNodes(GNn, "flow", weight_type=int, optimization_options=o, solver_options=so),
        # path covers
        "mpc": lambda o: fp.MinPathCover(G, optimization_options=o, solver_options=so),
        "mpc_subpaths_ignored": lambda o: fp.MinPathCover(G, subpath_constraints=constraints, elements_to_ignore=ignored, optimization_options=o, solver_options=so),
        "mpc_nodes": lambda o: fp.MinPathCover(G, cover_type="node", optimization_options=o, solver_options=so),
    }


MODEL_CASE_NAMES = list(model_cases(0).keys())


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("case", MODEL_CASE_NAMES)
def test_models_same_optimum_random_graphs(case, seed):
    solve_and_check(model_cases(seed)[case])


def gurobi_available() -> bool:
    try:
        import gurobipy
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not gurobi_available(), reason="Gurobi is not available")
@pytest.mark.parametrize("seed", [0, 1])
def test_models_with_gurobi(seed):
    # With Gurobi, kMinDiscordantNodes uses indicator constraints and a MIP start from a path cover
    G, paths, weights = random_graph(seed)
    GNn = node_weighted(G, paths, weights, seed, noise=2)
    so = dict(SOLVER_OPTIONS, external_solver="gurobi", threads=1)
    constraints = random_subpaths(paths, seed, num=1)
    for make in [
        lambda o: fp.MinPathsMinDiscordantNodes(GNn, "flow", weight_type=int, optimization_options=o, solver_options=so),
        lambda o: fp.kLeastAbsErrors(perturbed(G, seed), "flow", k=len(paths), weight_type=int, subpath_constraints=constraints, optimization_options=o, solver_options=so),
        lambda o: fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options=o, solver_options=so),
    ]:
        solve_and_check(make)


def test_models_on_bubbles_with_parallel_chains():
    G = bubbles_graph()
    Gn = perturbed(G, 1)
    constraints = [[("a", "b1"), ("b1", "b2")], [("c2", "e"), ("e", "f"), ("f", "g")]]
    so = SOLVER_OPTIONS
    for make in [
        lambda o: fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options=o, solver_options=so),
        lambda o: fp.MinFlowDecomp(G, "flow", weight_type=int, subpath_constraints=constraints, optimization_options=o, solver_options=so),
        lambda o: fp.kLeastAbsErrors(Gn, "flow", k=3, weight_type=int, subpath_constraints=constraints, optimization_options=o, solver_options=so),
        # kMinPathError needs at least as many paths as the width, since every edge with positive flow must be covered
        lambda o: fp.kMinPathError(Gn, "flow", k=4, weight_type=int, subpath_constraints=constraints, subpath_constraints_coverage=0.5, optimization_options=o, solver_options=so),
        lambda o: fp.kMinPathError(Gn, "flow", k=4, weight_type=int, length_attr="length", subpath_constraints=constraints, subpath_constraints_coverage_length=0.5, optimization_options=o, solver_options=so),
        lambda o: fp.MinPathCover(G, subpath_constraints=constraints, optimization_options=o, solver_options=so),
    ]:
        solve_and_check(make, expect_contracted={"unitigs": True})


def test_models_on_simple_paths():
    G = simple_paths_graph()
    so = SOLVER_OPTIONS
    for make in [
        lambda o: fp.kFlowDecomp(G, "flow", k=2, weight_type=int, optimization_options=dict(o, optimize_with_greedy=False), solver_options=so),
        lambda o: fp.kLeastAbsErrors(G, "flow", k=1, weight_type=int, optimization_options=o, solver_options=so),
        lambda o: fp.kMinPathError(G, "flow", k=2, weight_type=int, optimization_options=o, solver_options=so),
        lambda o: fp.MinPathCover(G, optimization_options=o, solver_options=so),
    ]:
        solve_and_check(make)


def test_unequal_flows_on_a_chain_are_infeasible():
    # With an ignored edge the flow need not be conserved, so a chain can have different flow values:
    # then there is no flow decomposition, with and without contraction.
    G = nx.DiGraph()
    G.graph["id"] = "unequal_chain"
    G.add_edge("a", "b", flow=5)
    G.add_edge("b", "c", flow=6)
    G.add_edge("a", "c", flow=1)
    for options in [{}, CONTRACTIONS["unitigs"]]:
        model = fp.kFlowDecomp(G, "flow", k=2, weight_type=int, elements_to_ignore=[("a", "c")],
                               optimization_options=dict(options, optimize_with_greedy=False), solver_options=SOLVER_OPTIONS)
        model.solve()
        assert not model.is_solved()


def test_contraction_statistics_and_solution_fields():
    G = bubbles_graph()
    Gn = perturbed(G, 3)
    model = fp.kLeastAbsErrors(Gn, "flow", k=3, weight_type=int, error_scaling={("f", "g"): 0.5},
                               optimization_options=CONTRACTIONS["unitigs"], solver_options=SOLVER_OPTIONS)
    model.solve()
    statistics = model.solve_statistics
    assert "optimize_with_unitig_contraction" in statistics["optimizations_applied"]
    assert statistics["contracted_edge_number"] < statistics["original_edge_number"] == fp.stDAG(Gn).number_of_edges()
    # The edge errors are given for every edge with an error term, as without contraction
    solution = model.get_solution()
    reference = fp.kLeastAbsErrors(Gn, "flow", k=3, weight_type=int, error_scaling={("f", "g"): 0.5}, solver_options=SOLVER_OPTIONS)
    reference.solve()
    assert set(solution["edge_errors"]) == set(reference.get_solution()["edge_errors"])
    # Every error is the absolute difference between the flow value and the flow of the solution paths
    explained = {e: 0 for e in Gn.edges()}
    for path, weight in zip(solution["paths"], solution["weights"]):
        for e in zip(path[:-1], path[1:]):
            explained[e] += weight
    for e, error in solution["edge_errors"].items():
        assert error == pytest.approx(abs(Gn.edges[e]["flow"] - explained[e]), abs=1e-6)


def test_options_off_by_default():
    G = bubbles_graph()
    model = fp.kMinPathError(G, "flow", k=4, weight_type=int, solver_options=SOLVER_OPTIONS)
    assert model.contraction.is_identity and model.G_model is model.G
    # The Y-to-V contraction is applied only to exact flow decompositions
    model = fp.kMinPathError(G, "flow", k=4, weight_type=int, optimization_options=CONTRACTIONS["y_to_v"], solver_options=SOLVER_OPTIONS)
    assert model.contraction.is_identity
    model = fp.kFlowDecomp(G, "flow", k=4, weight_type=int, optimization_options=dict(CONTRACTIONS["y_to_v"], optimize_with_greedy=False), solver_options=SOLVER_OPTIONS)
    assert model.contraction.method == "y_to_v"
    # With subpath constraints, the Y-to-V contraction is not applied (and the unitig contraction only if requested)
    model = fp.kFlowDecomp(G, "flow", k=4, weight_type=int, subpath_constraints=[[("a", "d")]],
                           optimization_options=dict(CONTRACTIONS["y_to_v"], optimize_with_greedy=False), solver_options=SOLVER_OPTIONS)
    assert model.contraction.is_identity
    model = fp.kFlowDecomp(G, "flow", k=4, weight_type=int, subpath_constraints=[[("a", "d")]],
                           optimization_options=dict(CONTRACTIONS["y_to_v"], optimize_with_unitig_contraction=True, optimize_with_greedy=False),
                           solver_options=SOLVER_OPTIONS)
    assert model.contraction.method == "unitigs"


# ------------------------------------------------------------------------------------------
# Graphs with cycles
# ------------------------------------------------------------------------------------------

def random_cyclic_graph(seed: int):
    """
    A random graph with cycles: the union of random weighted walks, obtained from random paths (as in random_graph)
    by inserting, at random nodes, detours around cycles (made of new nodes, or going back to an earlier node), 
    traversed once or twice.
    """
    rnd = random.Random(1000 + seed)
    _, paths, weights = random_graph(seed, subdivide=0.3)
    walks = []
    counter = 0
    for path in paths:
        walk = list(path)
        if rnd.random() < 0.8 and len(walk) > 3:
            position = rnd.randint(1, len(walk) - 2)
            node = walk[position]
            if rnd.random() < 0.5:
                cycle = [node] + [f"c{counter + j}" for j in range(rnd.randint(1, 3))] + [node]
                counter += len(cycle)
            else:
                # go back to an earlier internal node of the walk
                back = rnd.randint(1, position)
                cycle = walk[back:position + 1] + [f"c{counter}"] + [walk[back]]
                counter += 1
                node = walk[position]
            detour = cycle[1:] * rnd.randint(1, 2)
            if cycle[0] != node:
                # the detour starts at walk[position] and returns to walk[back], so we continue from there
                walk = walk[:position + 1] + [f"c{counter - 1}", cycle[0]] + walk[walk.index(cycle[0]) + 1:]
            else:
                walk = walk[:position + 1] + detour + walk[position + 1:]
        walks.append(walk)

    G = nx.DiGraph()
    G.graph["id"] = f"random_cyclic_graph_{seed}"
    for walk, weight in zip(walks, weights):
        for u, v in zip(walk[:-1], walk[1:]):
            if G.has_edge(u, v):
                G[u][v]["flow"] += weight
            else:
                G.add_edge(u, v, flow=weight)
    return G, walks, weights


@pytest.mark.parametrize("seed", range(12))
def test_unitig_contraction_structure_cycles(seed):
    G, walks, _ = random_cyclic_graph(seed)
    stG = fp.stDiGraph(G)
    C = contraction.GraphContraction.unitigs(stG)
    H = C.graph
    assert type(H) is fp.stDiGraph
    assert not H.has_edge(H.source, H.sink) and nx.number_of_selfloops(H) == 0
    for edge in H.edges():
        expansion = C.get_expansion(edge)
        assert all(stG.has_edge(*e) for e in expansion)
        assert all(a[1] == b[0] for a, b in zip(expansion[:-1], expansion[1:]))
        # all the edges of a unitig are in the same strongly connected component, or none is
        assert len({stG.is_scc_edge(*e) for e in C.get_unitig_edges(edge)}) == 1
        assert H.is_scc_edge(*edge) == stG.is_scc_edge(*expansion[0])
    assert sorted(e for edge in H.edges() for e in C.get_terms(edge)) == sorted(stG.edges())
    # the walks of the input, contracted and expanded back, are the same
    for walk in walks:
        full_walk = [stG.source] + walk + [stG.sink]
        contracted = C.contract_path(full_walk)
        assert all(H.has_edge(u, v) for u, v in zip(contracted[:-1], contracted[1:]))
        assert C.expand_path(contracted) == full_walk


def cyclic_model_cases(seed: int):
    G, walks, weights = random_cyclic_graph(seed)
    Gn = perturbed(G, seed, amount=2)
    k = len(walks)
    rnd = random.Random(seed)
    walk = rnd.choice(walks)
    subset = [list(dict.fromkeys(zip(walk[:-1], walk[1:])))[:3]]
    scaling = {e: rnd.choice([0, 0.5, 1]) for e in rnd.sample(sorted(G.edges()), 3)}
    ignored = rnd.sample(sorted(G.edges()), 1)
    nodes = sorted(G.nodes())
    additional_edges = [(u, v) for u, v in (rnd.sample(nodes, 2) for _ in range(3)) if not G.has_edge(u, v)][:2]
    # node-weighted versions (walks through a node several times count several times)
    GN = nx.DiGraph()
    GN.graph["id"] = G.graph["id"] + "_nodes"
    GN.add_edges_from(G.edges())
    for v in GN.nodes():
        GN.nodes[v]["flow"] = sum(w * walk.count(v) for walk, w in zip(walks, weights))
    GNn = GN.copy()
    for v in GNn.nodes():
        GNn.nodes[v]["flow"] = max(0, GNn.nodes[v]["flow"] + rnd.randint(-2, 2))
    so = SOLVER_OPTIONS
    return {
        "kfdc": lambda o: fp.kFlowDecompCycles(G, "flow", k=k, weight_type=int, optimization_options=o, solver_options=so),
        "mfdc": lambda o: fp.MinFlowDecompCycles(G, "flow", weight_type=int, optimization_options=o, solver_options=so),
        "mfdc_subsets": lambda o: fp.MinFlowDecompCycles(G, "flow", weight_type=int, subset_constraints=subset, optimization_options=o, solver_options=so),
        "mfdc_subsets_fraction": lambda o: fp.MinFlowDecompCycles(G, "flow", weight_type=int, subset_constraints=subset, subset_constraints_coverage=0.5, optimization_options=o, solver_options=so),
        "mfdc_given_weights": lambda o: fp.MinFlowDecompCycles(G, "flow", weight_type=int, optimization_options=dict(o, optimize_with_given_weights=True), solver_options=so),
        "klaec": lambda o: fp.kLeastAbsErrorsCycles(Gn, "flow", k=k, weight_type=int, subset_constraints=subset, error_scaling=scaling, optimization_options=o, solver_options=so),
        "kmpec": lambda o: fp.kMinPathErrorCycles(Gn, "flow", k=k, weight_type=int, subset_constraints=subset, error_scaling=scaling, elements_to_ignore=ignored, optimization_options=o, solver_options=so),
        "klaec_additional": lambda o: fp.kLeastAbsErrorsCycles(Gn, "flow", k=k, weight_type=int, additional_edges=additional_edges, additional_edges_lambda=1.5, elements_to_ignore=ignored, optimization_options=o, solver_options=so),
        "kmpec_additional": lambda o: fp.kMinPathErrorCycles(Gn, "flow", k=k, weight_type=int, additional_edges=additional_edges, additional_edges_lambda=1.5, optimization_options=o, solver_options=so),
        "mpcc": lambda o: fp.MinPathCoverCycles(G, optimization_options=o, solver_options=so),
        "mpcc_subsets": lambda o: fp.MinPathCoverCycles(G, subset_constraints=subset, optimization_options=o, solver_options=so),
        "mfdc_nodes": lambda o: fp.MinFlowDecompCycles(GN, "flow", flow_attr_origin="node", weight_type=int, optimization_options=o, solver_options=so),
        "kmdnc": lambda o: fp.kMinDiscordantNodesCycles(GNn, "flow", k=k, weight_type=int, optimization_options=o, solver_options=so),
    }


CYCLIC_MODEL_CASE_NAMES = list(cyclic_model_cases(0).keys())


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("case", CYCLIC_MODEL_CASE_NAMES)
def test_cyclic_models_same_optimum_random_graphs(case, seed):
    solve_and_check(cyclic_model_cases(seed)[case], contraction_names=("unitigs",))


# ------------------------------------------------------------------------------------------
# Composition with the component split (flowpaths/utils/componentsplit.py)
# ------------------------------------------------------------------------------------------

def test_mfd_component_split_and_unitig_contraction_with_subpath_constraints():
    # A graph with three weakly connected components (two random graphs and the bubbles graph, relabeled),
    # with subpath constraints in two of them
    parts = [random_graph(3), random_graph(4), (bubbles_graph(), None, None)]
    G = nx.DiGraph()
    G.graph["id"] = "three_components"
    constraints = []
    for index, (H, paths, _) in enumerate(parts):
        mapping = {v: f"c{index}_{v}" for v in H.nodes()}
        G.add_edges_from((mapping[u], mapping[v], data) for u, v, data in H.edges(data=True))
        if paths is not None:
            constraints += [[(mapping[u], mapping[v]) for (u, v) in c] for c in random_subpaths(paths, index, num=1)]
    assert nx.number_weakly_connected_components(G) == 3

    objectives = []
    for options in [
        {"optimize_with_component_split": False},
        {"optimize_with_component_split": True, "optimize_with_unitig_contraction": True},
        {"optimize_with_component_split": True, "optimize_with_y_to_v_contraction": True, "optimize_with_unitig_contraction": True},
    ]:
        # Without the greedy, every component is solved with (M)ILPs
        options = dict(options, optimize_with_greedy=False)
        model = fp.MinFlowDecomp(G, "flow", weight_type=int, subpath_constraints=constraints,
                                 optimization_options=options, solver_options=SOLVER_OPTIONS)
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        objectives.append(model.get_objective_value())
        if options["optimize_with_component_split"]:
            # every component is solved separately, on its contracted graph
            component_models = model._component_models
            assert len(component_models) == 3
            for component_model in component_models:
                statistics = component_model.solve_statistics
                assert "optimize_with_unitig_contraction" in statistics["optimizations_applied"] \
                    or "optimize_with_y_to_v_contraction" in statistics["optimizations_applied"]
                assert statistics["contracted_edge_number"] < statistics["original_edge_number"]
    assert objectives[0] == objectives[1] == objectives[2]

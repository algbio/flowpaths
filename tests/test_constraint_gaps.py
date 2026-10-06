"""
Filling the gaps of subpath constraints with unique bridges (flowpaths/utils/constraintgaps.py,
`optimize_with_constraint_gap_filling`, auto rule `constraint_gap_filling`):

- `fill_unique_gaps` on hand-made DAGs: a unique bridge is filled, two bridges / no bridge / reversed order are kept;
- exactness by enumeration on random DAGs: an s-t path contains all edges of a constraint iff it contains all edges of
  the filled constraint;
- the models (kLeastAbsErrors, kMinPathError, MinFlowDecomp, MinPathCover; node-weighted graphs, whose node-path
  constraints are gapped) have the same optimum with and without the filling (HiGHS and Gurobi);
- the auto mode fires the rule only with gaps, and MinPathCover then uses the minimum flow cover.
"""

import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import constraintgaps as cg

from test_contraction import random_graph, node_weighted, gurobi_available

HIGHS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "time_limit": 60}
SOLVERS = [HIGHS] + ([GUROBI] if gurobi_available() else [])
ON = {"optimize_with_constraint_gap_filling": True}
OFF = {"optimize_with_constraint_gap_filling": False}


def diamond():
    # a -> b -> c -> d, b -> x -> c (two b-c paths), c -> e -> f (unique c-f path), g isolated from a
    G = nx.DiGraph()
    G.add_edges_from([("a", "b"), ("b", "c"), ("c", "d"), ("b", "x"), ("x", "c"), ("c", "e"), ("e", "f"), ("g", "d")])
    return G


def test_fill_unique_gaps_hand_made():
    G = diamond()
    # gap c -> f has the unique bridge c-e-f
    filled, st = cg.fill_unique_gaps(G, [[("b", "c"), ("e", "f")]])
    assert filled == [[("b", "c"), ("c", "e"), ("e", "f")]]
    assert st["gaps"] == 1 and st["gaps_filled"] == 1 and st["constraints_contiguous"] == 1
    # gap b -> c: two bridges (b-c, b-x-c): kept
    filled, st = cg.fill_unique_gaps(G, [[("a", "b"), ("c", "d")]])
    assert filled == [[("a", "b"), ("c", "d")]] and st["gaps_filled"] == 0 and st["constraints_contiguous"] == 0
    # no bridge (g does not reach from b), and reversed order: kept
    filled, st = cg.fill_unique_gaps(G, [[("a", "b"), ("g", "d")], [("e", "f"), ("a", "b")]])
    assert filled == [[("a", "b"), ("g", "d")], [("e", "f"), ("a", "b")]] and st["gaps_filled"] == 0
    # contiguous constraints are returned unchanged
    filled, st = cg.fill_unique_gaps(G, [[("a", "b"), ("b", "c")]])
    assert filled == [[("a", "b"), ("b", "c")]] and st["gaps"] == 0
    # the search limit: a bridge needing more nodes than allowed is not filled
    filled, st = cg.fill_unique_gaps(G, [[("b", "c"), ("e", "f")]], max_nodes_per_gap=1)
    assert st["gaps_filled"] == 0


def _contains_all(P_edges, R):
    return all(e in P_edges for e in R)


@pytest.mark.parametrize("seed", range(25))
def test_filling_is_exact_by_enumeration(seed):
    rnd = random.Random(seed)
    G, paths, _ = random_graph(seed, subdivide=0.5)
    D = fp.stDAG(G)
    # gapped constraints: random windows of the generating paths with some edges dropped
    constraints = []
    for _ in range(4):
        P = rnd.choice(paths)
        edges = list(zip(P[:-1], P[1:]))
        a = rnd.randrange(len(edges))
        b = rnd.randint(a + 1, len(edges))
        window = edges[a:b]
        kept = [e for i, e in enumerate(window) if i in (0, len(window) - 1) or rnd.random() < 0.5]
        constraints.append(kept)
    filled, st = cg.fill_unique_gaps(D, constraints)
    st_paths = [set(zip(P[:-1], P[1:])) for P in nx.all_simple_paths(D, D.source, D.sink)]
    for R, F in zip(constraints, filled):
        assert set(R) <= set(F)
        for P in st_paths:
            assert _contains_all(P, R) == _contains_all(P, F)


def _instance(seed, noise=2):
    G, paths, weights = random_graph(seed, subdivide=0.3)
    GN = node_weighted(G, paths, weights, seed, noise=noise)
    rnd = random.Random(seed)
    # node-path constraints (gapped after the node expansion): windows of the generating paths, without S*/T*
    cons = []
    for _ in range(rnd.randint(1, 3)):
        P = [v for v in rnd.choice(paths) if v in GN]
        a = rnd.randrange(len(P))
        cons.append(P[a:a + rnd.randint(1, 4)])
    return GN, paths, weights, cons


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_models_same_optimum(seed, so):
    GN, paths, weights, cons = _instance(seed)
    k = len(paths)
    for cls in (fp.kLeastAbsErrors, fp.kMinPathError):
        objs = []
        for opts in (OFF, ON):
            m = cls(GN, "flow", k=k, flow_attr_origin="node", weight_type=int, subpath_constraints=cons,
                    optimization_options=dict(opts), solver_options=so)
            m.solve()
            assert m.is_solved()
            assert m.is_valid_solution()
            objs.append(m.get_objective_value())
            if opts is ON and len(cons) and any(len(c) > 1 for c in cons):
                assert m.solve_statistics.get("constraint_gap_filling_gaps", 0) > 0
        assert objs[0] == pytest.approx(objs[1], rel=1e-6, abs=1e-6)
    # MinPathCover (node cover, node-path constraints) and MinFlowDecomp (exact node flows)
    sizes = []
    for opts in (OFF, ON):
        m = fp.MinPathCover(GN, cover_type="node", subpath_constraints=cons, optimization_options=dict(opts),
                            solver_options=so)
        m.solve()
        assert m.is_solved()
        sizes.append(len(m.get_solution()["paths"]))
    assert sizes[0] == sizes[1]
    GE, _, _, _ = _instance(seed, noise=0)
    ks = []
    for opts in (OFF, ON):
        m = fp.MinFlowDecomp(GE, "flow", flow_attr_origin="node", weight_type=int, subpath_constraints=cons,
                             optimization_options=dict(opts), solver_options=so)
        m.solve()
        ks.append(len(m.get_solution()["paths"]) if m.is_solved() else None)
        if m.is_solved():
            assert m.is_valid_solution()
    assert ks[0] == ks[1]


@pytest.mark.parametrize("seed", range(4))
def test_auto_rule_and_min_flow_cover(seed):
    GN, paths, weights, cons = _instance(seed)
    ne = fp.NodeExpandedDiGraph(GN, node_flow_attr="flow")
    gapped = ne.get_expanded_subpath_constraints(cons)
    has_gaps = cg.has_gaps(gapped)
    # kLeastAbsErrors on the node-expanded graph with the gapped constraints
    m = fp.kLeastAbsErrors(ne, "flow", k=len(paths), elements_to_ignore=ne.edges_to_ignore, subpath_constraints=gapped,
                           optimization_options={"mode": "auto"}, solver_options=HIGHS)
    rule = next(r for r in m.solve_statistics["auto_mode"]["rules"] if r["rule"] == "constraint_gap_filling")
    assert rule["fired"] == has_gaps
    # without constraints the rule does not fire
    m0 = fp.kLeastAbsErrors(ne, "flow", k=len(paths), elements_to_ignore=ne.edges_to_ignore,
                            optimization_options={"mode": "auto"}, solver_options=HIGHS)
    assert not next(r for r in m0.solve_statistics["auto_mode"]["rules"] if r["rule"] == "constraint_gap_filling")["fired"]
    # MinPathCover with the gapped constraints: auto = the ILP (static defaults), and the min flow cover is used when
    # the filled constraints are contiguous
    sizes = []
    for opts in ({}, {"mode": "auto"}):
        mpc = fp.MinPathCover(ne, subpath_constraints=gapped, elements_to_ignore=ne.edges_to_ignore,
                              optimization_options=dict(opts), solver_options=HIGHS)
        mpc.solve()
        assert mpc.is_solved()
        sizes.append(len(mpc.get_solution()["paths"]))
        if opts:
            filled, _ = cg.fill_unique_gaps(fp.stDAG(ne), gapped)
            if not cg.has_gaps(filled):
                assert "min_flow_cover_size" in mpc.solve_statistics
    assert sizes[0] == sizes[1]


# ----------------------------------------------------------------------------------------------------------------------
# The depth gate of the objective-bound trusted edges (rule objective_bound_trust for kLeastAbsErrors) and the greedy U
# of the features on node-expanded graphs
# ----------------------------------------------------------------------------------------------------------------------

def bubble_chain(num_bubbles: int, weights=(7, 3), noise: int = 0, seed: int = 0) -> nx.DiGraph:
    """A node-weighted chain of bubbles a_i -> {b_i, c_i} -> a_{i+1}; two haplotypes of the given weights."""
    rnd = random.Random(seed)
    G = nx.DiGraph()
    G.graph["id"] = f"bubbles_{num_bubbles}"
    w1, w2 = weights
    for i in range(num_bubbles):
        a, b, c, a2 = f"a{i}", f"b{i}", f"c{i}", f"a{i + 1}"
        G.add_edges_from([(a, b), (a, c), (b, a2), (c, a2)])
    for v in G.nodes():
        base = w1 + w2 if v.startswith("a") else (w1 if v.startswith("b") else w2)
        G.nodes[v]["flow"] = max(1, base + rnd.randint(-noise, noise))
    return G


def _rule(model, name):
    return next(r for r in model.solve_statistics["auto_mode"]["rules"] if r["rule"] == name)


def test_greedy_u_feature_crosses_ignored_edges():
    from flowpaths.utils import automode
    G = bubble_chain(5, noise=0)
    ne = fp.NodeExpandedDiGraph(G, node_flow_attr="flow")
    f = automode.compute_features(fp.stDAG(ne), "klae", flow_attr="flow", k=2, edges_to_ignore=ne.edges_to_ignore)
    # exact flows: the greedy decomposition into 2 paths explains everything (the ignored edges between the expanded
    # nodes are crossed), so U = 0 and every edge is trusted
    assert f["ub"] == pytest.approx(0)
    assert f["trusted_by_u_fraction"] > 0


@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_objective_bound_trust_depth_gate(so):
    from flowpaths.utils import automode
    deep = bubble_chain(130, noise=2, seed=1)    # longest path of the node expansion: 2 * 3 * 130 - 1 > 500 edges
    shallow = bubble_chain(10, noise=2, seed=1)
    for G, deep_graph in ((deep, True), (shallow, False)):
        ne = fp.NodeExpandedDiGraph(G, node_flow_attr="flow")
        m = fp.kLeastAbsErrors(ne, "flow", k=2, elements_to_ignore=ne.edges_to_ignore,
                               optimization_options={"mode": "auto"}, solver_options=so)
        feats = m.solve_statistics["auto_mode"]["features"]
        assert (feats["longest_path_edges"] >= automode.OBJECTIVE_BOUND_TRUST_MAX_DEPTH) == deep_graph
        rule = _rule(m, "objective_bound_trust")
        assert rule["fired"] == (not (deep_graph and feats["trusted_by_u_fraction"] == 0))
        if deep_graph:
            # (the deep chain of 130 noisy bubbles is hard for kLAE; the decision is what is tested here)
            assert m.solve_statistics.get("objective_bound_time") is None
            continue
        m.solve()
        assert m.is_solved()
        # the same optimum with the trusted edges forced on
        m2 = fp.kLeastAbsErrors(ne, "flow", k=2, elements_to_ignore=ne.edges_to_ignore,
                                optimization_options={"mode": "auto", "optimize_with_objective_bound_trusted_edges": True},
                                solver_options=so)
        m2.solve()
        assert m.get_objective_value() == pytest.approx(m2.get_objective_value(), rel=1e-6, abs=1e-6)

"""
MinPathCover / kPathCover with subpath constraints by one minimum flow (optimize_with_min_flow_cover,
flowpaths/utils/constrainedcovers.py):

- `edge_min_cover` equals brute force on tiny DAGs (required edges, contiguous constraints), and its paths form a cover;
- `MinPathCover` and `kPathCover` give the same optimum / feasibility with the option on (default) and off (the ILPs),
  with HiGHS and Gurobi, with edge and node covers, ignored elements, additional starts and ends, constraints with
  gaps filled by the constraint gap filling; and the brute-force optimum on tiny graphs;
- gapped constraints (not fillable) and partial coverage keep the ILP.
"""

import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import constrainedcovers as cc

from test_contraction import random_graph, random_subpaths, gurobi_available

HIGHS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "time_limit": 60}
SOLVERS = [HIGHS] + ([GUROBI] if gurobi_available() else [])
OFF = {"optimize_with_min_flow_cover": False}


def st_edge_paths(D):
    return [list(zip(P[:-1], P[1:])) for P in nx.all_simple_paths(D, D.source, D.sink)]


def contains(P, R):
    n = len(R)
    return any(list(P[i:i + n]) == list(R) for i in range(len(P) - n + 1))


def brute_min_cover(D, required, constraints, limit=12):
    paths = st_edge_paths(D)
    if len(paths) > limit:
        return "skip"
    items = [[e] for e in required] + [list(R) for R in constraints]
    for k in range(0, len(paths) + 1):
        for fam in itertools.combinations(paths, k):
            if all(any(contains(P, R) for P in fam) for R in items):
                return k
    return None


def random_instance(seed):
    rnd = random.Random(seed)
    G, paths, _ = random_graph(seed, n=rnd.randint(3, 7), num_paths=rnd.randint(2, 4), subdivide=0.2)
    D = fp.stDAG(G)
    inner = [e for e in D.edges() if e not in D.source_sink_edges]
    required = rnd.sample(inner, rnd.randint(0, len(inner)))
    constraints = random_subpaths(paths, seed, num=rnd.randint(0, 3))
    return G, D, required, constraints


@pytest.mark.parametrize("seed", range(150))
def test_edge_min_cover_bruteforce(seed):
    G, D, required, constraints = random_instance(seed)
    expected = brute_min_cover(D, required, constraints)
    if expected == "skip":
        pytest.skip("too many paths")
    size, paths = cc.edge_min_cover(D, required, constraints)
    assert size == expected
    assert len(paths) == size
    for P in paths:
        assert P[0][0] == D.source and P[-1][1] == D.sink and cc.is_contiguous_edge_path(P)
    for e in required:
        assert any(e in P for P in paths)
    for R in constraints:
        assert any(contains(P, R) for P in paths)


def test_gapped_constraints_raise():
    D = fp.stDAG(nx.DiGraph([("a", "b"), ("b", "c"), ("c", "d")]))
    with pytest.raises(ValueError):
        cc.edge_min_cover(D, [], [[("a", "b"), ("c", "d")]])
    reason, result = cc.kpathcover_min_flow_cover(D, D.source_sink_edges, [[("a", "b"), ("c", "d")]], True)
    assert result is None and reason == "off (gapped subpath constraints)"
    reason, result = cc.kpathcover_min_flow_cover(D, D.source_sink_edges, [[("a", "b"), ("b", "c")]], False)
    assert result is None and reason.startswith("off (partial coverage")


def mpc(G, opts, so, **kw):
    m = fp.MinPathCover(G, optimization_options=opts, solver_options=so, **kw)
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    return m


def satisfies_constraints(paths, constraints):
    for R in constraints:
        nodes = [R[0][0]] + [v for _, v in R]
        if not any(contains(P, nodes) for P in paths):
            return False
    return True


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_minpathcover_same_as_ilp(seed, so):
    rnd = random.Random(seed)
    G, paths, _ = random_graph(seed, n=rnd.randint(4, 12), num_paths=rnd.randint(2, 6))
    constraints = random_subpaths(paths, seed, num=rnd.randint(1, 5))
    ignore = rnd.sample(sorted(G.edges()), rnd.randint(0, 2)) if seed % 3 == 0 else []
    kw = {"subpath_constraints": constraints, "elements_to_ignore": ignore}
    ilp = mpc(G, OFF, so, **kw)
    flow = mpc(G, {}, so, **kw)
    opt = ilp.get_objective_value()
    assert flow.get_objective_value() == opt
    assert flow.solve_statistics["min_flow_cover"] == "default: on"
    assert flow.solve_statistics["min_flow_cover_size"] == opt
    assert flow.get_proven_lowerbound_k() == opt
    assert len(flow.get_solution()["paths"]) == opt
    assert satisfies_constraints(flow.get_solution()["paths"], constraints)
    assert ilp.solve_statistics.get("min_flow_cover") == "given: off"
    # kPathCover: feasible iff k >= the minimum (k < minimum: the ILP proves it)
    for k in [opt - 1, opt, opt + 1]:
        if k < 1:
            continue
        a = fp.kPathCover(G, k=k, optimization_options=OFF, solver_options=so, **kw)
        b = fp.kPathCover(G, k=k, solver_options=so, **kw)
        assert a.solve() == b.solve() == (k >= opt)
        if b.is_solved():
            assert b.solve_statistics["min_flow_cover"] == "default: on"
            assert len(b.get_solution()["paths"]) == k and b.is_valid_solution()
            assert satisfies_constraints(b.get_solution()["paths"], constraints)
        else:
            assert b.solve_statistics["min_flow_cover"].startswith("default: off (the minimum cover has")


@pytest.mark.parametrize("seed", range(60))
def test_minpathcover_bruteforce(seed):
    G, D, _, constraints = random_instance(seed)
    inner = [e for e in D.edges() if e not in D.source_sink_edges]
    expected = brute_min_cover(D, inner, constraints)
    if expected == "skip":
        pytest.skip("too many paths")
    m = mpc(G, {}, HIGHS, subpath_constraints=constraints)
    assert m.get_objective_value() == expected
    if constraints:
        assert m.solve_statistics["min_flow_cover"] == "default: on"


@pytest.mark.parametrize("seed", range(15))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_minpathcover_node_cover(seed, so):
    # node constraints are expanded to gapped edge lists; the gap filling makes them contiguous (unique bridges)
    rnd = random.Random(seed)
    G, paths, _ = random_graph(seed, n=rnd.randint(4, 10), num_paths=rnd.randint(2, 5))
    constraints = [[R[0][0]] + [v for _, v in R] for R in random_subpaths(paths, seed, num=rnd.randint(1, 3))]
    kw = {"cover_type": "node", "subpath_constraints": constraints}
    ilp = mpc(G, OFF, so, **kw)
    flow = mpc(G, {}, so, **kw)
    # (a gap between consecutive nodes u, v of a constraint is filled only if the edge (u, v) is the only u-v path)
    unique = all(sum(1 for _ in nx.all_simple_paths(G, u, v)) == 1 for R in constraints for u, v in zip(R, R[1:]))
    assert flow.solve_statistics["min_flow_cover"] == ("default: on" if unique else "default: off (gapped subpath constraints)")
    assert flow.get_objective_value() == ilp.get_objective_value()
    sol = flow.get_solution()["paths"]
    assert {v for P in sol for v in P} == set(G.nodes())
    if unique:
        assert all(any(contains(P, R) for P in sol) for R in constraints)
    # without the gap filling the expanded constraints are gapped: the ILP
    nogap = mpc(G, {"optimize_with_constraint_gap_filling": False}, so, **kw)
    assert nogap.get_objective_value() == ilp.get_objective_value()
    if any(len(R) > 1 for R in constraints):
        assert nogap.solve_statistics["min_flow_cover"] == "default: off (gapped subpath constraints)"
    return unique


def test_node_cover_mostly_uses_the_min_flow():
    assert sum(bool(test_minpathcover_node_cover(seed, HIGHS)) for seed in range(15)) >= 5


@pytest.mark.parametrize("seed", range(10))
def test_minpathcover_additional_starts_ends(seed):
    rnd = random.Random(seed)
    G, paths, _ = random_graph(seed, n=rnd.randint(5, 10), num_paths=rnd.randint(2, 5))
    inner = sorted(v for v in G.nodes() if G.in_degree(v) > 0 and G.out_degree(v) > 0)
    kw = {"additional_starts": rnd.sample(inner, min(2, len(inner))),
          "additional_ends": rnd.sample(inner, min(2, len(inner))),
          "subpath_constraints": random_subpaths(paths, seed, num=2)}
    for so in SOLVERS:
        flow = mpc(G, {}, so, **kw)
        assert flow.solve_statistics["min_flow_cover"] == "default: on"
        assert flow.get_objective_value() == mpc(G, OFF, so, **kw).get_objective_value()
        assert satisfies_constraints(flow.get_solution()["paths"], kw["subpath_constraints"])


@pytest.mark.parametrize("seed", range(20))
def test_gaps_with_unique_bridges_are_filled_first(seed):
    # a constraint with its inner edges removed: when the gap has a unique bridge, gap filling makes it contiguous
    rnd = random.Random(seed)
    G, paths, _ = random_graph(seed, n=rnd.randint(5, 10), num_paths=rnd.randint(2, 5))
    long_paths = [P for P in paths if len(P) >= 4]
    if not long_paths:
        pytest.skip("no long path")
    P = rnd.choice(long_paths)
    gapped = [[(P[0], P[1]), (P[-2], P[-1])]] + random_subpaths(paths, seed, num=1)
    for so in SOLVERS:
        flow = mpc(G, {}, so, subpath_constraints=gapped)
        ilp = mpc(G, OFF, so, subpath_constraints=gapped)
        assert flow.get_objective_value() == ilp.get_objective_value()
        unique = sum(1 for _ in nx.all_simple_paths(G, P[1], P[-2])) == 1
        if unique:
            assert flow.solve_statistics["min_flow_cover"] == "default: on"
        else:
            assert flow.solve_statistics.get("min_flow_cover") in (None, "default: off (gapped subpath constraints)")


def test_partial_coverage_and_gapped_keep_the_ilp():
    # a -> b -> c -> d, b -> x -> c: the gap (a, b) .. (c, d) has two bridges b-c
    G = nx.DiGraph([("a", "b"), ("b", "c"), ("c", "d"), ("b", "x"), ("x", "c")])
    gapped = [[("a", "b"), ("c", "d")]]
    m = fp.kPathCover(G, k=2, subpath_constraints=gapped, solver_options=HIGHS)
    assert m.solve_statistics["min_flow_cover"] == "default: off (gapped subpath constraints)"
    assert m.solve()
    m.get_solution()
    assert m.is_valid_solution()
    m = fp.kPathCover(G, k=2, subpath_constraints=[[("a", "b"), ("b", "c"), ("c", "d")]],
                      subpath_constraints_coverage=0.5, solver_options=HIGHS)
    assert m.solve_statistics["min_flow_cover"].startswith("default: off (partial coverage")
    assert m.solve()
    assert mpc(G, {}, HIGHS, subpath_constraints=gapped).get_objective_value() == 2


def test_length_coverage():
    G = nx.DiGraph()
    for u, v in [("a", "b"), ("b", "c"), ("a", "c"), ("c", "d")]:
        G.add_edge(u, v, length=1)
    R = [[("a", "b"), ("b", "c")], [("a", "c"), ("c", "d")]]
    kw = dict(subpath_constraints=R, subpath_constraints_coverage_length=1, length_attr="length")
    m = mpc(G, {}, HIGHS, **kw)
    assert m.solve_statistics["min_flow_cover"] == "default: on" and m.get_objective_value() == 2
    G["b"]["c"]["length"] = 0  # a zero-length edge need not be covered: not full coverage, the ILP
    m = mpc(G, {}, HIGHS, **kw)
    assert m.solve_statistics["min_flow_cover"].startswith("default: off (partial coverage")
    assert m.get_objective_value() == mpc(G, OFF, HIGHS, **kw).get_objective_value()


def test_more_pairwise_incompatible_constraints_than_edges():
    # every in-out pair at the middle node is a constraint: 16 pairwise-incompatible constraints, 8 edges (+ s/t ones)
    ins, outs = [f"i{j}" for j in range(4)], [f"o{j}" for j in range(4)]
    G = nx.DiGraph([(u, "m") for u in ins] + [("m", w) for w in outs])
    R = [[(u, "m"), ("m", w)] for u in ins for w in outs]
    m = mpc(G, {}, HIGHS, subpath_constraints=R)
    assert m.get_objective_value() == 16
    assert satisfies_constraints(m.get_solution()["paths"], R)


def test_diverging_items_are_not_chained():
    # X = (a,b)(b,c)(c,e) and Y = (b,c)(c,f)(f,g) share (b,c) but diverge at c: incompatible, two paths
    G = nx.DiGraph([("a", "b"), ("b", "c"), ("c", "e"), ("c", "f"), ("f", "g")])
    R = [[("a", "b"), ("b", "c"), ("c", "e")], [("b", "c"), ("c", "f"), ("f", "g")]]
    D = fp.stDAG(G)
    size, paths = cc.edge_min_cover(D, [], R)
    assert size == 2 and all(any(contains(P, X) for P in paths) for X in R)
    assert mpc(G, {}, HIGHS, subpath_constraints=R).get_objective_value() == 2


def test_vertex_version_merge_order_example():
    # notes/23 §2.4: a->b->c, c->d, c->e, y->c; items abc, bcd, ce and the vertex y: optimum 2 (abcd, yce); merging the
    # one-vertex overlap abc|ce first (as a wrong merge order of RTM's reduction would) gives 3
    H = nx.DiGraph([("a", "b"), ("b", "c"), ("c", "d"), ("c", "e"), ("y", "c")])
    H.add_edges_from([("s", "a"), ("s", "y"), ("d", "t"), ("e", "t")])
    size, paths = cc.min_cover(H, "s", "t", [("a", "b", "c"), ("b", "c", "d"), ("c", "e"), ("y",)])
    assert size == 2
    assert sorted(paths) == [("s", "a", "b", "c", "d", "t"), ("s", "y", "c", "e", "t")]


def test_minpathcover_builds_one_model_when_the_cover_is_above_the_width(monkeypatch):
    # node constraints i_j -> m -> o_w (gaps with unique bridges): the minimum cover (16) is far above the width (4);
    # MinPathCover starts at 16 with the cover it computed (one kPathCover model, no ILP)
    ins, outs = [f"i{j}" for j in range(4)], [f"o{j}" for j in range(4)]
    G = nx.DiGraph([(u, "m") for u in ins] + [("m", w) for w in outs])
    R = [[u, "m", w] for u in ins for w in outs]
    calls = []
    original = fp.kPathCover._apply_min_flow_cover

    def counting(self):
        calls.append(self.k)
        return original(self)

    monkeypatch.setattr(fp.kPathCover, "_apply_min_flow_cover", counting)
    m = mpc(G, {}, HIGHS, cover_type="node", subpath_constraints=R)
    assert m.get_objective_value() == 16 and calls == [16]
    assert m.solve_statistics["min_flow_cover"] == "default: on"

"""
The polynomial minimum path cover with subpath constraints (flowpaths/utils/constrainedcovers.py) in the models:

- `edge_min_cover` / `edge_constrained_width` equal brute force on tiny DAGs (required edges, contiguous constraints,
  optional edges), and the decoded cover is a valid cover;
- `MinPathCover` and `kPathCover` with `optimize_with_min_flow_cover` give the same optimum / feasibility as their ILPs
  (HiGHS and Gurobi), with edge and node covers, ignored elements, additional starts and ends; gapped constraints and
  partial coverage keep the ILP;
- `MinFlowDecomp` with `use_constrained_width_lowerbound` (alias `optimize_with_constrained_cover_skip`): same optimum,
  the brute-force optimum on tiny graphs with constraints, and the lower bound equals the kPathCover ILP check;
- `edge_cover_safe_paths` with a deadline returns a subset of the safe paths; the research module re-exports the API.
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
MF = {"optimize_with_min_flow_cover": True}


def st_edge_paths(D):
    return [list(zip(P[:-1], P[1:])) for P in nx.all_simple_paths(D, D.source, D.sink)]


def brute_min_cover(D, required, constraints, allowed=None, limit=12):
    allowed = set(D.edges()) if allowed is None else set(allowed)
    paths = [P for P in st_edge_paths(D) if all(e in allowed for e in P)]
    if len(paths) > limit:
        return "skip"
    items = [[e] for e in required] + [list(R) for R in constraints]

    def contains(P, R):
        n = len(R)
        return any(P[i:i + n] == R for i in range(len(P) - n + 1))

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
    assert size == expected == cc.edge_constrained_width(D, required, constraints)
    assert len(paths) == size
    for P in paths:
        assert P[0][0] == D.source and P[-1][1] == D.sink and cc.is_contiguous_edge_path(P)
    for e in required:
        assert any(e in P for P in paths)
    for R in constraints:
        assert any(any(P[i:i + len(R)] == list(R) for i in range(len(P))) for P in paths)


@pytest.mark.parametrize("seed", range(40))
def test_edge_min_cover_optional_edges(seed):
    G, D, required, constraints = random_instance(seed)
    rnd = random.Random(seed)
    used = set(required) | {e for R in constraints for e in R}
    allowed = [e for e in D.edges() if e in used or e in D.source_sink_edges or rnd.random() < 0.6]
    expected = brute_min_cover(D, required, constraints, allowed)
    if expected == "skip":
        pytest.skip("too many paths")
    assert cc.edge_constrained_width(D, required, constraints, allowed) == expected


def test_gapped_constraints_raise():
    D = fp.stDAG(nx.DiGraph([("a", "b"), ("b", "c"), ("c", "d")]))
    with pytest.raises(ValueError):
        cc.edge_min_cover(D, [], [[("a", "b"), ("c", "d")]])
    assert cc.contiguous_blocks([("a", "b"), ("c", "d"), ("d", "e")]) == [[("a", "b")], [("c", "d"), ("d", "e")]]
    assert cc.contiguous_blocks([("a", "b"), ("b", "c")], {("a", "b")}) == [[("a", "b")]]


def mpc_value(G, opts, so, **kw):
    m = fp.MinPathCover(G, optimization_options=opts, solver_options=so, **kw)
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    return m


def satisfies_constraints(paths, constraints):
    for R in constraints:
        nodes = [R[0][0]] + [v for _, v in R]
        if not any(any(list(P[i:i + len(nodes)]) == nodes for i in range(len(P))) for P in paths):
            return False
    return True


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_minpathcover_same_as_ilp(seed, so):
    rnd = random.Random(seed)
    G, paths, _ = random_graph(seed, n=rnd.randint(4, 12), num_paths=rnd.randint(2, 6))
    constraints = random_subpaths(paths, seed, num=rnd.randint(0, 5))
    ignore = rnd.sample(list(G.edges()), rnd.randint(0, 2)) if seed % 3 == 0 else []
    kw = {"subpath_constraints": constraints, "elements_to_ignore": ignore}
    ilp = mpc_value(G, {}, so, **kw)
    flow = mpc_value(G, MF, so, **kw)
    assert flow.get_objective_value() == ilp.get_objective_value()
    assert flow.solve_statistics["min_flow_cover_size"] == ilp.get_objective_value()
    assert satisfies_constraints(flow.get_solution()["paths"], constraints)
    auto = mpc_value(G, {"mode": "auto", **MF}, so, **kw)
    assert auto.get_objective_value() == ilp.get_objective_value()
    # kPathCover: feasible iff k >= the minimum
    opt = ilp.get_objective_value()
    for k in [opt - 1, opt, opt + 1]:
        if k < 1:
            continue
        a = fp.kPathCover(G, k=k, solver_options=so, **kw)
        b = fp.kPathCover(G, k=k, optimization_options=MF, solver_options=so, **kw)
        assert a.solve() == b.solve() == (k >= opt)
        assert b.solver.get_model_status() == a.solver.get_model_status()
        if b.is_solved():
            assert len(b.get_solution()["paths"]) == k and b.is_valid_solution()
            assert satisfies_constraints(b.get_solution()["paths"], constraints)


@pytest.mark.parametrize("seed", range(15))
def test_minpathcover_node_cover(seed):
    rnd = random.Random(seed)
    G, paths, _ = random_graph(seed, n=rnd.randint(4, 10), num_paths=rnd.randint(2, 5))
    constraints = random_subpaths(paths, seed, num=rnd.randint(0, 3))
    kw = {"cover_type": "node", "subpath_constraints": constraints}
    ilp = mpc_value(G, {}, HIGHS, **kw)
    flow = mpc_value(G, MF, HIGHS, **kw)
    assert flow.get_objective_value() == ilp.get_objective_value()
    covered = {v for P in flow.get_solution()["paths"] for v in P}
    assert covered == set(G.nodes())


@pytest.mark.parametrize("seed", range(10))
def test_minpathcover_additional_starts_ends(seed):
    rnd = random.Random(seed)
    G, paths, _ = random_graph(seed, n=rnd.randint(5, 10), num_paths=rnd.randint(2, 5))
    inner = [v for v in G.nodes() if G.in_degree(v) > 0 and G.out_degree(v) > 0]
    kw = {"additional_starts": rnd.sample(inner, min(2, len(inner))), "additional_ends": rnd.sample(inner, min(2, len(inner))),
          "subpath_constraints": random_subpaths(paths, seed, num=2)}
    assert mpc_value(G, MF, HIGHS, **kw).get_objective_value() == mpc_value(G, {}, HIGHS, **kw).get_objective_value()


def test_gapped_and_partial_coverage_keep_the_ilp():
    G, paths, _ = random_graph(4, n=8, num_paths=4)
    constraints = random_subpaths(paths, 4, num=2)
    gapped = [constraints[0] + constraints[1]] if constraints[0][-1][1] != constraints[1][0][0] else [constraints[0]]
    for kw in [{"subpath_constraints": gapped}, {"subpath_constraints": constraints, "subpath_constraints_coverage": 0.5}]:
        m = fp.kPathCover(G, k=4, optimization_options=MF, solver_options=HIGHS, **kw)
        if kw.get("subpath_constraints_coverage", 1) < 1 or not cc.is_contiguous_edge_path(gapped[0]):
            assert m._min_flow_cover is None
        ilp = mpc_value(G, {}, HIGHS, **kw)
        assert mpc_value(G, MF, HIGHS, **kw).get_objective_value() == ilp.get_objective_value()


def test_constrained_width_of_stdag_uses_the_min_flow():
    G, paths, _ = random_graph(9, n=10, num_paths=5)
    constraints = random_subpaths(paths, 9, num=4)
    D = fp.stDAG(G)
    inner = [e for e in D.edges() if e not in D.source_sink_edges]
    assert D.get_width(subpath_constraints=constraints) == cc.edge_constrained_width(D, inner, constraints)


# ----------------------------------------------------------------------------------------------- MinFlowDecomp
def mfd(G, opts, so=HIGHS, **kw):
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=opts, solver_options=so, **kw)
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    return m


def brute_force_mfd(G, constraints):
    D = fp.stDAG(G)
    flows = {e: G.edges[e]["flow"] for e in G.edges()}
    paths = [P for P in nx.all_simple_paths(D, D.source, D.sink)]
    paths = [list(zip(P[1:-2], P[2:-1])) for P in paths]
    paths = [P for P in paths if all(flows[e] > 0 for e in P)]
    if len(paths) > 9:
        return "skip"
    for k in range(1, len(paths) + 1):
        for fam in itertools.combinations(paths, k):
            if not all(any(any(P[i:i + len(R)] == list(R) for i in range(len(P))) for P in fam) for R in constraints):
                continue
            ranges = [range(1, min(flows[e] for e in P) + 1) for P in fam]
            for w in itertools.product(*ranges):
                if all(sum(wi for wi, P in zip(w, fam) if e in P) == f for e, f in flows.items()):
                    return k
    return None


@pytest.mark.parametrize("seed", range(40))
def test_mfd_constrained_width_bruteforce(seed):
    rnd = random.Random(500 + seed)
    G, paths, _ = random_graph(500 + seed, n=rnd.randint(3, 6), num_paths=rnd.randint(2, 4), max_weight=4)
    constraints = random_subpaths(paths, seed, num=rnd.randint(1, 3))
    expected = brute_force_mfd(G, constraints)
    if expected == "skip":
        pytest.skip("too many paths")
    for so in SOLVERS:
        for opts in [{"use_constrained_width_lowerbound": True}, {"optimize_with_constrained_cover_skip": True},
                     {"mode": "auto", "use_constrained_width_lowerbound": True}]:
            m = mfd(G, opts, so, subpath_constraints=constraints)
            assert m.get_objective_value() == expected, (opts, so["external_solver"])
            assert m._bounds_statistics["constrained_width_lowerbound"] <= expected


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_mfd_constrained_width_same_optimum_and_ilp_bound(seed, so):
    rnd = random.Random(seed)
    G, paths, _ = random_graph(seed, n=rnd.randint(5, 12), num_paths=rnd.randint(3, 6))
    constraints = random_subpaths(paths, seed, num=rnd.randint(2, 6))
    base = mfd(G, {"optimize_with_greedy": False}, so, subpath_constraints=constraints).get_objective_value()
    m = mfd(G, {"use_constrained_width_lowerbound": True, "optimize_with_greedy": False}, so, subpath_constraints=constraints)
    assert m.get_objective_value() == base
    cw = m._bounds_statistics["constrained_width_lowerbound"]
    # the kPathCover ILP (positive-flow edges, constraints) is feasible exactly from cw on
    zero = [e for e in G.edges() if G.edges[e]["flow"] == 0]
    for k in [cw - 1, cw]:
        if k < 1:
            continue
        kc = fp.kPathCover(G, k=k, subpath_constraints=constraints, elements_to_ignore=zero, solver_options=so)
        assert kc.solve() == (k >= cw)


def test_mfd_partial_coverage_uses_the_ilp_check():
    G, paths, _ = random_graph(2, n=8, num_paths=4)
    constraints = random_subpaths(paths, 2, num=3)
    base = mfd(G, {}, subpath_constraints=constraints, subpath_constraints_coverage=0.5).get_objective_value()
    m = mfd(G, {"use_constrained_width_lowerbound": True}, subpath_constraints=constraints, subpath_constraints_coverage=0.5)
    assert m.get_objective_value() == base
    assert "kPathCover" in m._bounds_statistics["constrained_width_status"]


def test_alias_registered():
    from flowpaths.utils import optimizationoptions as oo
    assert oo.OPTIMIZATION_OPTION_ALIASES["optimize_with_constrained_cover_skip"] == "use_constrained_width_lowerbound"
    for key in ["use_constrained_width_lowerbound", "optimize_with_min_flow_cover", "cover_safety_engine"]:
        assert key in oo.OPTIMIZATION_OPTIONS


# ----------------------------------------------------------------------------------------------- safe paths
@pytest.mark.parametrize("seed", range(20))
def test_safe_paths_deadline_is_sound(seed):
    G, D, required, constraints = random_instance(seed)
    k = cc.edge_constrained_width(D, required, constraints)
    if not k:
        pytest.skip("empty")
    full = cc.edge_cover_safe_paths(D, k, required, constraints)
    partial, st = cc.edge_cover_safe_paths(D, k, required, constraints, deadline=0, return_stats=True)
    assert st["status"] == "timeout"
    for P in partial:
        assert any(cc.is_subpath(P, Q) for Q in full)
    assert cc.edge_cover_safe_paths(D, k - 1, required, constraints) is None if k >= 1 else True


def test_research_module_reexports():
    from flowpaths.research import mpcsc
    assert mpcsc.edge_cover_safe_paths is cc.edge_cover_safe_paths
    assert mpcsc.CoverInstance is cc.CoverInstance
    assert callable(mpcsc.rtm_mpcsc) and callable(mpcsc.brute_safe_paths)

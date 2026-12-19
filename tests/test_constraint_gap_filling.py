"""
Filling the gaps of subpath constraints with unique bridges (flowpaths/utils/constraintgaps.py, option
`optimize_with_constraint_gap_filling` of AbstractPathModelDAG, default True):

- `fill_unique_gaps` on a hand-made DAG: a unique bridge is filled; two bridges, no bridge, reversed order are kept;
- exactness by enumeration on random DAGs: an s-t path contains all edges of a constraint iff it contains all edges of
  the filled constraint;
- the models (kLeastAbsErrors, kMinPathError, kLeastSquares, MinPathCover, MinFlowDecomp; node-weighted graphs, whose
  node-path constraints are gapped after the node expansion) have the same optimum with the filling off, on and by
  default (HiGHS and Gurobi);
- the gates (partial coverage, zero-length elements with coverage by length) and the decision in solve_statistics.
"""

import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import constraintgaps as cg


def gurobi_available() -> bool:
    try:
        import gurobipy
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


HIGHS = {"external_solver": "highs", "threads": 1, "time_limit": 60, "tolerance": 1e-6}
GUROBI = {"external_solver": "gurobi", "threads": 1, "time_limit": 60, "tolerance": 1e-6}
SOLVERS = [HIGHS] + ([GUROBI] if gurobi_available() else [])
ON = {"optimize_with_constraint_gap_filling": True}
OFF = {"optimize_with_constraint_gap_filling": False}
DEFAULT = {}


def random_graph(seed: int, subdivide: float = 0.4, max_weight: int = 10):
    """A random DAG, union of random weighted paths S*-...-T* through v0..v(n-1) (in this order), some edges
    subdivided into chains x*; edge flows are the sums of the path weights. Returns the graph, the paths, the weights."""
    rnd = random.Random(seed)
    n = rnd.randint(4, 10)
    num_paths = rnd.randint(2, 4)
    nodes = [f"v{i}" for i in range(n)]
    num_sources, num_sinks = rnd.randint(1, 2), rnd.randint(1, 2)
    paths, weights = [], []
    for _ in range(num_paths):
        middle = sorted(rnd.sample(range(n), rnd.randint(1, max(1, n // 2))))
        paths.append([f"S{rnd.randrange(num_sources)}"] + [nodes[i] for i in middle] + [f"T{rnd.randrange(num_sinks)}"])
        weights.append(rnd.randint(1, max_weight))
    edges = sorted({e for P in paths for e in zip(P[:-1], P[1:])})
    subdivisions, counter = {}, 0
    for e in edges:
        if rnd.random() < subdivide:
            internal = [f"x{counter + j}" for j in range(rnd.randint(1, 3))]
            counter += len(internal)
            subdivisions[e] = [e[0]] + internal + [e[1]]
    subdivided = []
    for P in paths:
        Q = [P[0]]
        for e in zip(P[:-1], P[1:]):
            Q += subdivisions.get(e, list(e))[1:]
        subdivided.append(Q)
    G = nx.DiGraph()
    G.graph["id"] = f"gap_random_{seed}"
    for P, w in zip(subdivided, weights):
        for u, v in zip(P[:-1], P[1:]):
            if G.has_edge(u, v):
                G[u][v]["flow"] += w
            else:
                G.add_edge(u, v, flow=w)
    for u, v in G.edges():
        G[u][v]["length"] = rnd.randint(1, 5)
    return G, subdivided, weights


def node_weighted(G, paths, weights, seed, noise=0):
    rnd = random.Random(seed)
    H = nx.DiGraph()
    H.graph["id"] = G.graph["id"] + "_nodes"
    H.add_edges_from(G.edges())
    for v in H.nodes():
        H.nodes[v]["flow"] = max(0, sum(w for P, w in zip(paths, weights) if v in P) + rnd.randint(-noise, noise))
    return H


def diamond():
    # a -> b -> c -> d, b -> x -> c (two b-c paths), c -> e -> f (unique c-f path), g -> d (g not reachable from a)
    G = nx.DiGraph()
    G.add_edges_from([("a", "b"), ("b", "c"), ("c", "d"), ("b", "x"), ("x", "c"), ("c", "e"), ("e", "f"), ("g", "d")])
    return G


def test_fill_unique_gaps_hand_made():
    G = diamond()
    filled, st = cg.fill_unique_gaps(G, [[("b", "c"), ("e", "f")]])
    assert filled == [[("b", "c"), ("c", "e"), ("e", "f")]]
    assert st["gaps"] == 1 and st["gaps_filled"] == 1 and st["constraints_contiguous"] == 1
    filled, st = cg.fill_unique_gaps(G, [[("a", "b"), ("c", "d")]])
    assert filled == [[("a", "b"), ("c", "d")]] and st["gaps_filled"] == 0 and st["constraints_contiguous"] == 0
    filled, st = cg.fill_unique_gaps(G, [[("a", "b"), ("g", "d")], [("e", "f"), ("a", "b")]])
    assert filled == [[("a", "b"), ("g", "d")], [("e", "f"), ("a", "b")]] and st["gaps_filled"] == 0
    filled, st = cg.fill_unique_gaps(G, [[("a", "b"), ("b", "c")]])
    assert filled == [[("a", "b"), ("b", "c")]] and st["gaps"] == 0
    filled, st = cg.fill_unique_gaps(G, [[("b", "c"), ("e", "f")]], max_nodes_per_gap=1)
    assert st["gaps_filled"] == 0
    # two gaps in one constraint, the same gap in two constraints (cached), the input is not changed
    R = [[("a", "b"), ("c", "e"), ("f", "f2")], [("b", "c"), ("e", "f")]]
    G.add_edge("f", "f2")
    filled, st = cg.fill_unique_gaps(G, R)
    assert filled == [[("a", "b"), ("c", "e"), ("e", "f"), ("f", "f2")], [("b", "c"), ("c", "e"), ("e", "f")]]
    assert st["gaps"] == 3 and st["gaps_filled"] == 2 and st["constraints_contiguous"] == 1
    assert R[0] == [("a", "b"), ("c", "e"), ("f", "f2")]


@pytest.mark.parametrize("seed", range(25))
def test_filling_is_exact_by_enumeration(seed):
    rnd = random.Random(seed)
    G, paths, _ = random_graph(seed, subdivide=0.5)
    D = fp.stDAG(G)
    constraints = []
    for _ in range(4):
        P = rnd.choice(paths)
        edges = list(zip(P[:-1], P[1:]))
        a = rnd.randrange(len(edges))
        b = rnd.randint(a + 1, len(edges))
        window = edges[a:b]
        constraints.append([e for i, e in enumerate(window) if i in (0, len(window) - 1) or rnd.random() < 0.5])
    filled, _ = cg.fill_unique_gaps(D, constraints)
    st_paths = [set(zip(P[:-1], P[1:])) for P in nx.all_simple_paths(D, D.source, D.sink)]
    for R, F in zip(constraints, filled):
        assert set(R) <= set(F)
        for P in st_paths:
            assert all(e in P for e in R) == all(e in P for e in F)


def _instance(seed, noise=2):
    G, paths, weights = random_graph(seed, subdivide=0.3)
    GN = node_weighted(G, paths, weights, seed, noise=noise)
    rnd = random.Random(seed)
    # node-path constraints (gapped after the node expansion): windows of the generating paths
    cons = []
    for _ in range(rnd.randint(1, 3)):
        P = rnd.choice(paths)
        a = rnd.randrange(len(P))
        cons.append(P[a:a + rnd.randint(2, 4)])
    return GN, paths, weights, cons


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_models_same_optimum(seed, so):
    GN, paths, weights, cons = _instance(seed)
    k = len(paths)
    for cls, wt in ((fp.kLeastAbsErrors, int), (fp.kMinPathError, int), (fp.kLeastSquares, float)):
        objs = []
        for opts in (OFF, ON, DEFAULT):
            m = cls(GN, "flow", k=k, flow_attr_origin="node", weight_type=wt, subpath_constraints=cons,
                    optimization_options=dict(opts), solver_options=so)
            m.solve()
            assert m.is_solved() and m.is_valid_solution()
            # with HiGHS, kLeastSquares minimizes a piecewise-linear approximation of the squares: its optimum is
            # unique, but the exact objective of the returned solution may differ between optimal solutions
            objs.append(m.solver.get_objective_value() if cls is fp.kLeastSquares else m.get_objective_value())
            stats = m.solve_statistics["constraint_gap_filling"]
            if opts is OFF:
                assert stats["decision"] == "given: off"
            else:
                # node-path constraints with >= 2 nodes have a gap at every connecting edge, each with a unique bridge
                assert stats["decision"].endswith(": on") and stats["gaps"] > 0
                assert stats["gaps_filled"] == stats["gaps"] and stats["constraints_contiguous"] == len(cons)
                assert "optimize_with_constraint_gap_filling" in m.solve_statistics["optimizations_applied"]
        assert objs[0] == pytest.approx(objs[1], rel=1e-5, abs=1e-5)
        assert objs[0] == pytest.approx(objs[2], rel=1e-5, abs=1e-5)
    sizes = []
    for opts in (OFF, ON, DEFAULT):
        m = fp.MinPathCover(GN, cover_type="node", subpath_constraints=cons, optimization_options=dict(opts),
                            solver_options=so)
        m.solve()
        assert m.is_solved()
        sizes.append(len(m.get_solution()["paths"]))
    assert sizes[0] == sizes[1] == sizes[2]
    GE, _, _, _ = _instance(seed, noise=0)
    ks = []
    for opts in (OFF, ON, DEFAULT):
        m = fp.MinFlowDecomp(GE, "flow", flow_attr_origin="node", weight_type=int, subpath_constraints=cons,
                             optimization_options=dict(opts | {"optimize_with_greedy": False}), solver_options=so)
        m.solve()
        ks.append(len(m.get_solution()["paths"]) if m.is_solved() else None)
        if m.is_solved():
            assert m.is_valid_solution()
    assert ks[0] == ks[1] == ks[2]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_edge_constraints_same_optimum(seed, so):
    # gapped edge constraints, some gaps with a unique bridge, some without
    rnd = random.Random(100 + seed)
    G, paths, _ = random_graph(100 + seed, subdivide=0.5)
    for u, v in G.edges():
        G[u][v]["flow"] = max(0, G[u][v]["flow"] + rnd.randint(-2, 2))
    cons = []
    for _ in range(3):
        P = rnd.choice(paths)
        edges = list(zip(P[:-1], P[1:]))
        a = rnd.randrange(len(edges))
        window = edges[a:a + rnd.randint(1, 6)]
        cons.append([e for i, e in enumerate(window) if i in (0, len(window) - 1) or rnd.random() < 0.4])
    for cls in (fp.kLeastAbsErrors, fp.kMinPathError):
        objs = []
        for opts in (OFF, ON):
            m = cls(G, "flow", k=len(paths), weight_type=int, subpath_constraints=cons,
                    optimization_options=dict(opts), solver_options=so)
            m.solve()
            assert m.is_solved() and m.is_valid_solution()
            objs.append(m.get_objective_value())
        assert objs[0] == pytest.approx(objs[1], rel=1e-5, abs=1e-5)


def chain_with_bubble():
    # s -> a -> b -> c -> t with a bubble b -> y -> c; the constraint [(s, a), (c, t)] has the gap a -> c whose
    # bridges are a-b-c and a-b-y-c (two), and [(s, a), (b, y)] has the unique bridge a-b
    G = nx.DiGraph()
    for u, v, f, length in [("s", "a", 4, 1), ("a", "b", 4, 1), ("b", "c", 3, 0), ("b", "y", 1, 1), ("y", "c", 1, 1),
                            ("c", "t", 4, 1)]:
        G.add_edge(u, v, flow=f, length=length)
    return G


def _stats(**kwargs):
    m = fp.kLeastAbsErrors(chain_with_bubble(), "flow", k=2, weight_type=int, **kwargs)
    return m, m.solve_statistics["constraint_gap_filling"]


def test_gates_and_decision():
    m, st = _stats(subpath_constraints=[[("s", "a"), ("b", "y")]])
    assert st["decision"] == "default: on" and st["gaps_filled"] == 1
    assert m.subpath_constraints == [[("s", "a"), ("a", "b"), ("b", "y")]]
    _, st = _stats(subpath_constraints=[[("s", "a"), ("c", "t")]])
    assert st["decision"] == "default: on" and st["gaps"] == 1 and st["gaps_filled"] == 0
    _, st = _stats(subpath_constraints=[[("s", "a"), ("b", "y")]], optimization_options=ON)
    assert st["decision"] == "given: on"
    _, st = _stats(subpath_constraints=[[("s", "a"), ("b", "y")]], optimization_options=OFF)
    assert st["decision"] == "given: off"
    _, st = _stats(subpath_constraints=[[("s", "a"), ("a", "b")]])
    assert st["decision"] == "default: off (no gaps in the subpath constraints)"
    _, st = _stats(subpath_constraints=[[("s", "a"), ("b", "y")]], subpath_constraints_coverage=0.5)
    assert st["decision"] == "default: off (partial coverage of the subpath constraints)"
    # coverage by length 1: on if every constraint edge has positive length, off if some has length 0
    _, st = _stats(subpath_constraints=[[("s", "a"), ("b", "y")]], subpath_constraints_coverage_length=1,
                   length_attr="length")
    assert st["decision"] == "default: on"
    _, st = _stats(subpath_constraints=[[("s", "a"), ("b", "c"), ("c", "t")], [("s", "a"), ("b", "y")]],
                   subpath_constraints_coverage_length=1, length_attr="length")
    assert st["decision"] == "default: off (partial coverage of the subpath constraints)"
    _, st = _stats(subpath_constraints=[[("s", "a"), ("b", "y")]], subpath_constraints_coverage_length=0.5,
                   length_attr="length")
    assert st["decision"] == "default: off (partial coverage of the subpath constraints)"
    m = fp.kLeastAbsErrors(chain_with_bubble(), "flow", k=2, weight_type=int)
    assert "constraint_gap_filling" not in m.solve_statistics


@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_zero_length_element_not_forced(so):
    # (s,a) has length 0: with coverage by length 1, a path through b covers every positive-length element of
    # [(s,a), (v,t)], so the optimum is 0 (filling would be wrong only if the zero-length edge were forced). The
    # safety options are off: on main they force the zero-length element too (pre-existing, not of this option).
    G = nx.DiGraph()
    for u, v, f, length in [("s", "a", 0, 0), ("a", "v", 0, 1), ("s", "b", 1, 1), ("b", "v", 1, 1), ("v", "t", 1, 1)]:
        G.add_edge(u, v, flow=f, length=length)
    m = fp.kLeastAbsErrors(G, "flow", k=1, weight_type=int, subpath_constraints=[[("s", "a"), ("v", "t")]],
                           subpath_constraints_coverage_length=1, length_attr="length",
                           optimization_options=dict(ON, optimize_with_safe_sequences=False,
                                                     optimize_with_safe_zero_edges=False,
                                                     optimize_with_subpath_constraints_as_safe_sequences=False),
                           solver_options=so)
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(0, abs=2e-6)
    assert m.solve_statistics["constraint_gap_filling"]["decision"].startswith("given: off (partial coverage")

"""Tests of the viral-theses round (notes/38): replication of two TU Delft BSc theses (Elerte, Bedaux) on viral contig
variation graphs, and the auto-mode changes it led to.

E59: MinPathCover(cover_type="node", optimization_options={"mode": "auto"}) computed its constraint features on the
user's node lists instead of the internal edge lists (IndexError for one-character node ids, wrong features otherwise).
"""
import random

import networkx as nx
import pytest

import flowpaths as fp

SOLVERS = ["highs", "gurobi"]


def _have(solver):
    if solver == "gurobi":
        try:
            import gurobipy  # noqa: F401
            gurobipy.Model()
        except Exception:
            return False
    return True


def random_node_dag(seed, n=14, p=0.25, n_cons=4):
    """A random node-weighted DAG with single-character-like node ids ("0", "1", ...) and node-path constraints."""
    rng = random.Random(seed)
    G = nx.DiGraph()
    for v in range(n):
        G.add_node(str(v), flow=rng.randint(1, 20), length=rng.randint(1, 5))
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < p:
                G.add_edge(str(u), str(v))
    for v in range(n - 1):   # keep it connected along a backbone
        if G.out_degree(str(v)) == 0:
            G.add_edge(str(v), str(v + 1))
    cons = []
    for _ in range(n_cons):
        v = str(rng.randrange(n - 1))
        path = [v]
        while G.out_degree(path[-1]) > 0 and len(path) < 4:
            path.append(rng.choice(sorted(G.successors(path[-1]))))
        if len(path) >= 2:
            cons.append(path)
    return G, cons


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(12))
def test_e59_min_path_cover_node_cover_auto(solver, seed):
    if not _have(solver):
        pytest.skip(f"{solver} not available")
    G, cons = random_node_dag(seed)
    so = {"external_solver": solver, "threads": 1}
    ref = fp.MinPathCover(G, cover_type="node", subpath_constraints=cons, solver_options=so)
    ref.solve()
    auto = fp.MinPathCover(G, cover_type="node", subpath_constraints=cons, solver_options=so,
                           optimization_options={"mode": "auto"})
    auto.solve()
    assert ref.is_solved() and auto.is_solved()
    assert len(auto.get_solution()["paths"]) == len(ref.get_solution()["paths"])
    feats = auto.solve_statistics["auto_mode"]["features"]
    assert feats["num_constraints"] == len(cons)


# ---------------------------------------------------------------------------------------------------------------------
# given_weights_safety_deferral_time (auto rule given_weights_safety_deferral): R_agg only after a short plain solve
def random_noisy_dag(seed, n=16, p=0.3):
    rng = random.Random(seed)
    G = nx.DiGraph()
    nodes = [str(v) for v in range(n)]
    for u in range(n):
        for v in range(u + 1, min(n, u + 5)):
            if rng.random() < p or v == u + 1:
                G.add_edge(nodes[u], nodes[v])
    # a flow from 3 random paths, then noise
    flow = {e: 0 for e in G.edges}
    for _ in range(4):
        w = rng.randint(3, 40)
        v = nodes[0]
        while G.out_degree(v) > 0:
            u, v = v, rng.choice(sorted(G.successors(v)))
            flow[(u, v)] += w
    for e in G.edges:
        G.edges[e]["flow"] = max(0, flow[e] + rng.randint(-3, 3))
    return G


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("deferral", [1e-6, 2.0])
def test_given_weights_safety_deferral_same_optimum(solver, seed, deferral):
    if not _have(solver):
        pytest.skip(f"{solver} not available")
    G = random_noisy_dag(seed)
    so = {"external_solver": solver, "threads": 1, "time_limit": 60}
    ref = fp.kLeastAbsErrors(G, flow_attr="flow", k=3, weight_type=int, solver_options=so)
    ref.solve()
    opts = {"mode": "auto", "given_weights_safety_min_size": 0, "given_weights_safety_deferral_time": deferral}
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=3, weight_type=int, solver_options=so, optimization_options=opts)
    m.solve()
    assert ref.is_solved() and m.is_solved()
    assert abs(m.get_objective_value() - ref.get_objective_value()) <= 1e-6 * max(1, abs(ref.get_objective_value()))
    assert m.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS)
def test_given_weights_safety_deferral_rebuild_path(solver):
    """With a tiny first phase, some model is rebuilt with R_agg; the optimum is unchanged and R_agg ran."""
    if not _have(solver):
        pytest.skip(f"{solver} not available")
    rebuilt = 0
    for seed in range(12):
        G = random_noisy_dag(100 + seed, n=18)
        so = {"external_solver": solver, "threads": 1, "time_limit": 60}
        ref = fp.kLeastAbsErrors(G, flow_attr="flow", k=3, weight_type=int, solver_options=so)
        ref.solve()
        if not ref.is_solved():
            continue
        opts = {"mode": "auto", "given_weights_safety_min_size": 0, "given_weights_safety_deferral_time": 1e-6}
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=3, weight_type=int, solver_options=so, optimization_options=opts)
        m.solve()
        assert m.is_solved()
        assert abs(m.get_objective_value() - ref.get_objective_value()) <= 1e-6 * max(1, abs(ref.get_objective_value()))
        phase = m.solve_statistics.get("given_weights_safety_deferral")
        if phase and phase.get("rebuilt"):
            rebuilt += 1
            assert m.solve_statistics.get("given_weights_safety_status") not in (None, "deferred")
    assert rebuilt > 0


def test_given_weights_safety_deferral_option_validation():
    G = random_noisy_dag(0)
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(G, flow_attr="flow", k=2, weight_type=int,
                           optimization_options={"given_weights_safety_deferral_time": -1})


def test_given_weights_safety_deferral_auto_rule_reported():
    G = random_noisy_dag(3)
    for solver, expected in (("highs", 0), ("gurobi", 2.0)):
        if not _have(solver):
            continue
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=3, weight_type=int, optimization_options={"mode": "auto"},
                               solver_options={"threads": 1, "external_solver": solver})
        rules = {r["rule"]: r for r in m.solve_statistics["auto_mode"]["rules"]}
        assert "given_weights_safety_deferral" in rules
        assert m.given_weights_safety_deferral_time == expected


# ---------------------------------------------------------------------------------------------------------------------
# utils.critical_subpath_constraints (notes/38 §B): the constraints that alone force an extra path
def _mpc_size(G, cons, solver="highs"):
    m = fp.MinPathCover(G, cover_type="node", subpath_constraints=cons,
                        solver_options={"external_solver": solver, "threads": 1})
    m.solve()
    return len(m.get_solution()["paths"]) if m.is_solved() else None


def _random_bubble_dag(seed, n_bubbles=5):
    """A chain of bubbles (as a viral variation graph) with contig-like constraints, some chimeric."""
    rng = random.Random(seed)
    G = nx.DiGraph()
    prev = ["s0"]
    G.add_node("s0")
    columns = [["s0"]]
    for b in range(n_bubbles):
        width = rng.randint(1, 3)
        col = [f"b{b}_{i}" for i in range(width)]
        for v in col:
            for u in prev:
                G.add_edge(u, v)
        join = f"j{b}"
        for v in col:
            G.add_edge(v, join)
        prev = [join]
        columns.append(col)
        columns.append([join])
    cons = []
    for _ in range(rng.randint(3, 8)):
        start = rng.randrange(0, len(columns) - 2)
        length = rng.randint(2, 5)
        path = [rng.choice(columns[start])]
        for c in columns[start + 1:start + length]:
            nxt = [v for v in c if G.has_edge(path[-1], v)]
            if not nxt:
                break
            path.append(rng.choice(nxt))
        if len(path) >= 2:
            cons.append(path)
    return G, cons


@pytest.mark.parametrize("seed", range(40))
def test_critical_subpath_constraints_brute_force(seed):
    G, cons = _random_bubble_dag(seed)
    res = fp.utils.critical_subpath_constraints(G, cons, cover_type="node")
    k = _mpc_size(G, cons)
    assert res["k_before"] == k
    brute = [j for j in range(len(cons)) if _mpc_size(G, cons[:j] + cons[j + 1:]) < k]
    assert res["critical"] == brute
    if brute:
        assert res["k_after"] == _mpc_size(G, [c for j, c in enumerate(cons) if j not in set(brute)])


def test_critical_subpath_constraints_chimeric_contig():
    # two haplotypes a-x1-b-y1-c and a-x2-b-y2-c; contigs follow them, one chimeric contig x1-b-y2 forces a third path
    G = nx.DiGraph([("a", "x1"), ("a", "x2"), ("x1", "b"), ("x2", "b"), ("b", "y1"), ("b", "y2"), ("y1", "c"), ("y2", "c")])
    cons = [["a", "x1", "b", "y1"], ["a", "x2", "b", "y2"], ["x1", "b", "y2"]]
    res = fp.utils.critical_subpath_constraints(G, cons)
    assert res["k_before"] == 3 and res["critical"] == [2] and res["k_after"] == 2


def test_critical_subpath_constraints_edge_cover():
    G = nx.DiGraph([("a", "x1"), ("a", "x2"), ("x1", "b"), ("x2", "b"), ("b", "y1"), ("b", "y2"), ("y1", "c"), ("y2", "c")])
    cons = [[("a", "x1"), ("x1", "b"), ("b", "y1")], [("a", "x2"), ("x2", "b"), ("b", "y2")], [("x1", "b"), ("b", "y2")]]
    res = fp.utils.critical_subpath_constraints(G, cons, cover_type="edge")
    assert res["critical"] == [2] and res["k_before"] == 3 and res["k_after"] == 2


# ---------------------------------------------------------------------------------------------------------------------
# subpath_constraints_drop_critical (MinPathCover, kLeastAbsErrors, kMinPathError): off by default, not exact
def _chimeric_example():
    G = nx.DiGraph([("a", "x1"), ("a", "x2"), ("x1", "b"), ("x2", "b"), ("b", "y1"), ("b", "y2"), ("y1", "c"), ("y2", "c")])
    w = {"a": 30, "x1": 20, "x2": 10, "b": 30, "y1": 20, "y2": 10, "c": 30}
    for v, f in w.items():
        G.nodes[v]["flow"] = f
    cons = [["a", "x1", "b", "y1"], ["a", "x2", "b", "y2"], ["x1", "b", "y2"]]
    return G, cons


@pytest.mark.parametrize("solver", SOLVERS)
def test_drop_critical_option_models(solver):
    if not _have(solver):
        pytest.skip(f"{solver} not available")
    G, cons = _chimeric_example()
    so = {"external_solver": solver, "threads": 1}
    mpc = fp.MinPathCover(G, cover_type="node", subpath_constraints=cons, solver_options=so)
    mpc.solve()
    assert len(mpc.get_solution()["paths"]) == 3
    mpc = fp.MinPathCover(G, cover_type="node", subpath_constraints=cons, solver_options=so,
                          subpath_constraints_drop_critical=True)
    mpc.solve()
    assert len(mpc.get_solution()["paths"]) == 2
    assert mpc.solve_statistics["subpath_constraints_dropped"]["dropped"] == [2]
    for cls in (fp.kLeastAbsErrors, fp.kMinPathError):
        a = cls(G, flow_attr="flow", k=2, flow_attr_origin="node", weight_type=int, subpath_constraints=cons[:2],
                solver_options=so)
        a.solve()
        b = cls(G, flow_attr="flow", k=2, flow_attr_origin="node", weight_type=int, subpath_constraints=cons,
                solver_options=so, subpath_constraints_drop_critical=True)
        b.solve()
        assert a.is_solved() and b.is_solved()
        assert abs(a.get_objective_value() - b.get_objective_value()) < 1e-6
        assert b.get_objective_value() == 0
        assert b.solve_statistics["subpath_constraints_dropped"]["dropped"] == [2]
        c = cls(G, flow_attr="flow", k=2, flow_attr_origin="node", weight_type=int, subpath_constraints=cons,
                solver_options=so)
        c.solve()
        assert not c.is_solved() or "subpath_constraints_dropped" not in c.solve_statistics


def test_drop_critical_option_support_gate_and_validation():
    G, cons = _chimeric_example()
    # the chimeric contig x1-b-y2 has support min(20, 30, 10) = 10 = 1/3 of the largest flow 30
    kept, info = fp.utils.criticalconstraints.drop_critical_subpath_constraints(G, cons, flow_attr="flow", max_support=0.3)
    assert info["dropped"] == [] and len(kept) == 3
    kept, info = fp.utils.criticalconstraints.drop_critical_subpath_constraints(G, cons, flow_attr="flow", max_support=0.34)
    assert info["dropped"] == [2] and kept == cons[:2]
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(G, flow_attr="flow", k=2, flow_attr_origin="node", subpath_constraints=cons,
                           subpath_constraints_drop_critical={"threshold": 0.1})


@pytest.mark.parametrize("seed", range(15))
def test_drop_critical_option_edge_mode_equals_manual(seed):
    """Edge-weighted input (the node expansion done by the user, as in the Huizenga-thesis call)."""
    G, cons = _random_bubble_dag(seed)
    for v in G.nodes:
        G.nodes[v]["flow"] = 1 + (hash(v) % 7)
    ne = fp.NodeExpandedDiGraph(G, node_flow_attr="flow")
    econs = ne.get_expanded_subpath_constraints(cons)
    res = fp.utils.critical_subpath_constraints(G, cons, cover_type="node", max_rounds=5)
    m = fp.MinPathCover(ne, subpath_constraints=econs, elements_to_ignore=ne.edges_to_ignore,
                        subpath_constraints_drop_critical=True, solver_options={"threads": 1})
    m.solve()
    assert m.solve_statistics["subpath_constraints_dropped"]["dropped"] == res["critical"]
    assert len(m.get_solution()["paths"]) == res["k_after"]


def test_drop_critical_option_numpathsoptimization():
    G, cons = _chimeric_example()
    npo = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, stop_on_delta_rel=0.3, G=G, flow_attr="flow",
                                  flow_attr_origin="node", weight_type=int, subpath_constraints=cons,
                                  subpath_constraints_drop_critical=True, solver_options={"threads": 1})
    npo.solve()
    assert npo.is_solved()
    assert npo.get_objective_value() == 0
    assert len(npo.get_solution(remove_empty_paths=True)["paths"]) == 2

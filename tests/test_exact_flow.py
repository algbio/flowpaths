"""Error models on exact flows (flowpaths/utils/exactflow.py, research/exact-flow-shortcut, notes/39): the zero-error
certificate (heuristics and the MFD / kFD step) and the product flow conservation gate are exact: the same optimum
with and without them, on random small exact and noisy instances, with both solvers; a certified model has the
interface of a solved model and its solution passes the validity checks of the model."""
import math
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import exactflow

SOLVERS = ["highs", "gurobi"]


def _gurobi_available():
    try:
        import gurobipy  # noqa: F401
        gurobipy.Model()
        return True
    except Exception:
        return False


def solvers():
    return [s for s in SOLVERS if s != "gurobi" or _gurobi_available()]


# These comparisons exercise the exact-flow certificate independently of small-k loss DP.
ALL_ON = {"optimize_with_exact_flow_certificate": True, "exact_flow_mfd_time_limit": 5, "exact_flow_pfc_gate": True,
          "optimize_with_smallk_loss_dp": False}
MODELS = {"klae": fp.kLeastAbsErrors, "kls": fp.kLeastSquares, "kmpe": fp.kMinPathError}


def random_dag_with_paths(seed, n_range=(6, 9), paths_range=(2, 4), max_weight=9, weight_type=int):
    r = random.Random(seed)
    n = r.randint(*n_range)
    G = nx.DiGraph()
    for i in range(n):
        for j in range(i + 1, min(n, i + 4)):
            if r.random() < 0.5:
                G.add_edge(str(i), str(j))
    G.add_edges_from((str(i), str(i + 1)) for i in range(n - 1))
    flow = {e: 0 for e in G.edges}
    truth = []
    for _ in range(r.randint(*paths_range)):
        v, path = "0", ["0"]
        while v != str(n - 1):
            v = r.choice(sorted(G.successors(v), key=int))
            path.append(v)
        w = r.randint(1, max_weight) if weight_type == int else round(r.uniform(0.5, max_weight), 3)
        truth.append((path, w))
        for e in zip(path, path[1:]):
            flow[e] += w
    H = nx.DiGraph()
    for (u, v), f in flow.items():
        H.add_edge(u, v, flow=f)
    return H, truth


def add_noise(G, seed, amount=1):
    r = random.Random(seed + 77)
    H = G.copy()
    for e in H.edges():
        if H.edges[e]["flow"] > 0 and r.random() < 0.5:
            H.edges[e]["flow"] = max(0, H.edges[e]["flow"] + r.choice([-amount, amount]))
    return H


def constraint_of(truth, seed):
    r = random.Random(seed + 1000)
    path, _ = r.choice(truth)
    if len(path) < 3:
        return []
    i = r.randint(0, len(path) - 3)
    return [[(path[i], path[i + 1]), (path[i + 1], path[i + 2])]]


def solve(model, G, k, options, solver, **kwargs):
    m = MODELS[model](G, flow_attr="flow", k=k, optimization_options=dict(options),
                      solver_options={"external_solver": solver, "threads": 1, "time_limit": 60}, **kwargs)
    m.solve()
    return m


def same_optimum(model, solver, a, b):
    """b (with the options) has the same optimum as a (without); for kLS with HiGHS (the piecewise-linear
    approximation) the certificate can be strictly better than the approximate solution."""
    if not a.is_solved():
        # (e.g. kMinPathError with fewer paths than needed to cover the edges with positive flow: infeasible)
        assert not b.is_solved()
        assert a.solver.get_model_status() == b.solver.get_model_status()
        return
    assert b.is_solved()
    va, vb = a.get_objective_value(), b.get_objective_value()
    tol = 1e-6 * max(1.0, abs(va)) + 1e-3
    if model == "kls" and solver == "highs":
        if (b.solve_statistics.get("exact_flow") or {}).get("certificate") is not None:
            assert vb <= va + tol
        else:
            # both solve the same piecewise-linear approximation to optimality: its optimum is the same, the true
            # objective of the solutions can differ
            pa, pb = a.solve_statistics["pwl_objective_value"], b.solve_statistics["pwl_objective_value"]
            assert abs(pa - pb) <= 1e-6 * max(1.0, abs(pa)) + 1e-3, (pa, pb)
    else:
        assert abs(va - vb) <= tol, (va, vb)
    assert a.is_valid_solution() and b.is_valid_solution()


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("model", list(MODELS))
@pytest.mark.parametrize("seed", range(12))
def test_same_optimum_random(model, solver, seed):
    r = random.Random(seed)
    weight_type = int if seed % 3 else float
    G, truth = random_dag_with_paths(seed, weight_type=weight_type)
    if seed % 4 == 3:
        G = add_noise(G, seed, 1 if weight_type == int else 0.25)
    constraints = constraint_of(truth, seed) if seed % 2 == 0 else []
    for k in (1, 2, 3, 4):
        for base in ({}, {"mode": "auto"}):
            kwargs = dict(weight_type=weight_type, subpath_constraints=constraints)
            a = solve(model, G, k, base, solver, **kwargs)
            b = solve(model, G, k, {**base, **ALL_ON}, solver, **kwargs)
            same_optimum(model, solver, a, b)
            stats = b.solve_statistics.get("exact_flow") or {}
            if stats.get("certificate") is not None:
                assert b.get_objective_value() <= 1e-6
                assert b.solver.get_model_status() == "kOptimal"


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("seed", range(8))
def test_node_weighted_with_node_constraints(solver, seed):
    # Node-weighted DAG (node expansion: the connecting edges are ignored, i.e. free), node-path constraints with gaps
    r = random.Random(seed)
    G, truth = random_dag_with_paths(seed + 50)
    N = nx.DiGraph()
    for u, v in G.edges():
        N.add_edge(u, v)
    node_flow = {v: 0 for v in N.nodes()}
    for path, w in truth:
        for v in path:
            node_flow[v] += w
    for v in N.nodes():
        N.nodes[v]["flow"] = node_flow[v]
    path, _ = r.choice(truth)
    constraints = [path[: min(len(path), 3)]] if seed % 2 == 0 else []
    for model in ("klae", "kmpe"):
        for k in (2, len(truth)):
            kwargs = dict(flow_attr="flow", k=k, flow_attr_origin="node", weight_type=int, subpath_constraints=constraints,
                          solver_options={"external_solver": solver, "threads": 1, "time_limit": 60})
            a = MODELS[model](N, optimization_options={"mode": "auto"}, **kwargs)
            a.solve()
            b = MODELS[model](N, optimization_options={"mode": "auto", **ALL_ON}, **kwargs)
            b.solve()
            same_optimum(model, solver, a, b)
            if k == len(truth):
                # the truth itself is a decomposition with k paths: the optimum is 0
                assert abs(b.get_objective_value()) <= 1e-9
                assert (b.solve_statistics["exact_flow"]["certificate"] is not None)
                # the paths are reported in the node names of the input graph
                for p in b.get_solution()["paths"]:
                    assert all(v in N.nodes() for v in p)


def test_certified_model_interface():
    G, truth = random_dag_with_paths(3)
    k = len(truth) + 1
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, optimization_options={"optimize_with_exact_flow_certificate": True})
    assert m.is_solved()  # solved at construction
    assert m.solve()
    sol = m.get_solution()
    assert set(sol) == {"paths", "weights", "edge_errors"}
    assert all(e == 0 for e in sol["edge_errors"].values())
    assert m.get_objective_value() == 0
    assert m.is_valid_solution()
    assert m.solver.get_model_status() == "kOptimal"
    assert m.solver.get_objective_value() == 0
    st = m.solve_statistics
    assert st["exact_flow"]["certificate"] in ("greedy", "catfish")
    assert st["exact_flow"]["case"] == "zero"
    assert "optimize_with_exact_flow_certificate" in st["optimizations_applied"]
    assert st[f"milp_solver_status_for_num_paths_{k}"] == "kOptimal"
    full = m.get_solution(remove_empty_paths=False)
    assert len(full["paths"]) == k and len(full["weights"]) == k
    # explained flow equals the flow
    explained = {e: 0 for e in G.edges()}
    for p, w in zip(full["paths"], full["weights"]):
        for e in zip(p, p[1:]):
            explained[e] += w
    assert all(explained[e] == G.edges[e]["flow"] for e in G.edges())
    # an upper bound for more paths (NumPathsOptimization)
    assert m.get_objective_upper_bound_for_more_paths() == 0


@pytest.mark.parametrize("model", list(MODELS))
def test_certificate_interface_all_models(model):
    G, truth = random_dag_with_paths(5)
    m = MODELS[model](G, flow_attr="flow", k=len(truth), weight_type=int,
                      optimization_options={"optimize_with_exact_flow_certificate": True})
    assert m.solve() and m.is_solved()
    assert m.get_objective_value() == 0
    assert m.is_valid_solution()
    sol = m.get_solution()
    assert len(sol["paths"]) == len(sol["weights"])
    if model == "kmpe":
        assert all(s == 0 for s in sol["slacks"])


def test_not_a_flow_gives_no_certificate_and_keeps_pfc():
    G, truth = random_dag_with_paths(4)
    G = add_noise(G, 4)
    from flowpaths.utils import graphutils
    if graphutils.check_flow_conservation(G, "flow"):
        pytest.skip("the noise kept flow conservation")
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=5, weight_type=int,
                           optimization_options={"mode": "auto", **ALL_ON})
    st = m.solve_statistics["exact_flow"]
    assert st["is_flow"] is False and st["certificate"] is None and st["pfc_gate"] is False
    assert m.optimize_with_product_flow_conservation  # rule 10 of the auto mode, not gated


def test_pfc_gate_on_exact_flow():
    G, truth = random_dag_with_paths(6)
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=1, weight_type=int,
                           optimization_options={"mode": "auto", "exact_flow_pfc_gate": True})
    assert m.solve_statistics["exact_flow"]["pfc_gate"] is True
    assert not m.optimize_with_product_flow_conservation
    m.solve()
    a = fp.kLeastAbsErrors(G, flow_attr="flow", k=1, weight_type=int,
                           optimization_options={"mode": "auto", "exact_flow_pfc_gate": False})
    a.solve()
    assert a.optimize_with_product_flow_conservation
    assert abs(a.get_objective_value() - m.get_objective_value()) <= 1e-6


@pytest.mark.parametrize("method", ["mfd", "kfd"])
@pytest.mark.parametrize("solver", solvers())
def test_mfd_step(method, solver):
    # A flow whose greedy decomposition has more paths than its minimum decomposition: the MFD step certifies k = MFD
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 6), ("s", "b", 7), ("a", "c", 2), ("a", "d", 4), ("b", "c", 3), ("b", "d", 4),
                    ("c", "t", 5), ("d", "t", 8)]:
        G.add_edge(u, v, flow=f)
    mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int)
    mfd.solve()
    opt = len(mfd.get_solution()["paths"])
    for k in range(1, opt + 2):
        options = {"exact_flow_mfd_time_limit": 10, "exact_flow_mfd_method": method}
        b = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options,
                               solver_options={"external_solver": solver, "threads": 1})
        b.solve()
        a = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int,
                               solver_options={"external_solver": solver, "threads": 1})
        a.solve()
        same_optimum("klae", solver, a, b)
        st = b.solve_statistics["exact_flow"]
        if k >= opt:
            assert st["certificate"] == method and b.get_objective_value() == 0
        else:
            assert st["certificate"] is None and b.get_objective_value() > 0
            assert st["case"] == "positive"


def test_mfd_max_k_option():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 6), ("s", "b", 7), ("a", "c", 2), ("a", "d", 4), ("b", "c", 3), ("b", "d", 4),
                    ("c", "t", 5), ("d", "t", 8)]:
        G.add_edge(u, v, flow=f)
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={"exact_flow_max_k": 2})
    assert not m.solve()
    assert m.solve_statistics.get("exact_flow_max_k_exceeded")
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={"exact_flow_max_k": 10})
    assert m.solve()


@pytest.mark.parametrize("solver", solvers())
def test_zero_weight_constraint_is_positive_case(solver):
    # A subpath constraint through an edge of flow 0: no exact decomposition satisfies it (Theorem 1), the optimum is
    # positive, and the certificate must not fire
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 3), ("a", "t", 3), ("s", "b", 0), ("b", "t", 0)]:
        G.add_edge(u, v, flow=f)
    constraints = [[("s", "b"), ("b", "t")]]
    for model in ("klae", "kmpe"):
        kwargs = dict(k=2, weight_type=int, subpath_constraints=constraints)
        a = solve(model, G, kwargs.pop("k"), {}, solver, **kwargs)
        b = solve(model, G, 2, ALL_ON, solver, **kwargs)
        same_optimum(model, solver, a, b)
        assert b.solve_statistics["exact_flow"]["certificate"] is None
        assert b.get_objective_value() > 0


@pytest.mark.parametrize("solver", solvers())
def test_additional_edges_ignored_edges_cover_every_edge(solver):
    G, truth = random_dag_with_paths(9)
    nodes = sorted(G.nodes(), key=int)
    candidates = [(u, v) for u in nodes for v in nodes if int(u) < int(v) and not G.has_edge(u, v)]
    additional = candidates[:2]
    zero_edges = [e for e in G.edges() if G.edges[e]["flow"] == 0]
    for kwargs in (dict(additional_edges=additional), dict(elements_to_ignore=[next(iter(G.edges()))]),
                   dict(cover_every_edge=True)):
        for k in (1, len(truth), len(truth) + 1):
            a = solve("klae", G, k, {"mode": "auto"}, solver, weight_type=int, **kwargs)
            b = solve("klae", G, k, {"mode": "auto", **ALL_ON}, solver, weight_type=int, **kwargs)
            same_optimum("klae", solver, a, b)
            if kwargs.get("cover_every_edge") and len(zero_edges) > 0:
                # an exact decomposition with the padding does not cover the zero-flow edges: no certificate
                st = b.solve_statistics.get("exact_flow") or {}
                if st.get("certificate") is not None:
                    used = {e for p in b.get_solution(remove_empty_paths=False)["paths"] for e in zip(p, p[1:])}
                    assert all(e in used for e in G.edges())


def test_partial_coverage_and_length_coverage():
    G, truth = random_dag_with_paths(11)
    path, _ = truth[0]
    constraints = [list(zip(path[:-1], path[1:]))]
    for kwargs in (dict(subpath_constraints_coverage=0.5), dict(subpath_constraints_coverage_length=0.6, length_attr="len")):
        for k in (1, len(truth)):
            a = solve("klae", G, k, {}, "highs", weight_type=int, subpath_constraints=constraints, **kwargs)
            b = solve("klae", G, k, ALL_ON, "highs", weight_type=int, subpath_constraints=constraints, **kwargs)
            same_optimum("klae", "highs", a, b)


def test_numpathsoptimization_with_certificate():
    G, truth = random_dag_with_paths(13)
    results = []
    for options in ({}, ALL_ON):
        npo = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, stop_on_delta_rel=0.1, max_num_paths=6,
                                      G=G, flow_attr="flow", weight_type=int, optimization_options=dict(options))
        npo.solve()
        results.append((npo.is_solved(), npo.model.k if npo.is_solved() else None,
                        npo.model.get_objective_value() if npo.is_solved() else None))
    assert results[0] == results[1]


def test_component_split_with_certificate():
    G1, t1 = random_dag_with_paths(14)
    G2, t2 = random_dag_with_paths(15)
    G = nx.union(G1, G2, rename=("a", "b"))
    k = len(t1) + len(t2)
    for options in ({"mode": "auto"}, {"mode": "auto", **ALL_ON}):
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, optimization_options=dict(options))
        m.solve()
        assert m.is_solved() and m.get_objective_value() == 0 and m.is_valid_solution()
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=k - 1, weight_type=int, optimization_options={"mode": "auto", **ALL_ON})
    m.solve()
    a = fp.kLeastAbsErrors(G, flow_attr="flow", k=k - 1, weight_type=int, optimization_options={"mode": "auto"})
    a.solve()
    assert abs(m.get_objective_value() - a.get_objective_value()) <= 1e-6


def test_given_weights_not_applicable():
    G, truth = random_dag_with_paths(16)
    W = [w for _, w in truth] + [0]
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=len(W), weight_type=int, solution_weights_superset=W,
                           optimization_options={"optimize_with_exact_flow_certificate": True})
    assert "not applicable" in m.solve_statistics["exact_flow"]["certificate"]
    m.solve()
    assert m.is_solved()


def test_option_validation():
    G, truth = random_dag_with_paths(17)
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(G, flow_attr="flow", k=2, optimization_options={"exact_flow_mfd_time_limit": -1})
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(G, flow_attr="flow", k=2, optimization_options={"exact_flow_mfd_method": "ilp"})


def test_flow_status_with_free_edges():
    # an ignored inner edge is free: the flow values of the other edges are a flow only through it
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 5), ("a", "b", 0), ("b", "t", 5)]:
        G.add_edge(u, v, flow=f)
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=1, weight_type=int, elements_to_ignore=[("a", "b")],
                           optimization_options={"optimize_with_exact_flow_certificate": True})
    assert m.solve_statistics["exact_flow"]["is_flow"] is True
    assert m.solve() and m.get_objective_value() == 0
    # not a flow: an imbalance that no free edge can absorb
    H = nx.DiGraph()
    for u, v, f in [("s", "a", 5), ("a", "b", 3), ("b", "t", 5)]:
        H.add_edge(u, v, flow=f)
    status_model = fp.kLeastAbsErrors(H, flow_attr="flow", k=1, weight_type=int,
                                      optimization_options={"optimize_with_exact_flow_certificate": True})
    assert status_model.solve_statistics["exact_flow"]["is_flow"] is False


def test_auto_rules():
    G, truth = random_dag_with_paths(18)
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=len(truth), weight_type=int,
                           optimization_options={"mode": "auto", "optimize_with_smallk_loss_dp": False})
    rules = {r["rule"]: r for r in m.solve_statistics["auto_mode"]["rules"]}
    assert rules["exact_flow_certificate"]["fired"] and rules["exact_flow_pfc_gate"]["fired"]
    assert m.solve_statistics["exact_flow"]["certificate"] is not None
    # with subpath constraints the gate does not fire; kMinPathError has the certificate but no gate rule
    cons = constraint_of(truth, 18)
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=1, weight_type=int, subpath_constraints=cons,
                           optimization_options={"mode": "auto"})
    rules = {r["rule"]: r for r in m.solve_statistics["auto_mode"]["rules"]}
    assert not rules["exact_flow_pfc_gate"]["fired"] or len(cons) == 0
    m = fp.kMinPathError(G, flow_attr="flow", k=len(truth), weight_type=int, optimization_options={"mode": "auto"})
    rules = {r["rule"]: r for r in m.solve_statistics["auto_mode"]["rules"]}
    assert rules["exact_flow_certificate"]["fired"] and "exact_flow_pfc_gate" not in rules
    # explicit options win
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=len(truth), weight_type=int,
                           optimization_options={"mode": "auto", "optimize_with_exact_flow_certificate": False})
    assert (m.solve_statistics.get("exact_flow") or {}).get("certificate") is None

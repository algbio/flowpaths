"""Options of research/long-narrow (notes/36) besides the delta bounds of NumPathsOptimization
(tests/test_npo_delta_bounds.py): integer weights for integral flows (MinFlowDecomp) and the anchored-cover heuristic
MIP start of kLeastAbsErrors. Exactness: the same optimum with and without, both solvers, random small cases."""
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import automode, coverweights

from test_npo_delta_bounds import constraints_from, random_noisy_dag, solvers


def random_flow(seed, n_range=(5, 9), paths_range=(2, 5), max_weight=9, as_float=True):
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
        truth.append(path)
        w = r.randint(1, max_weight)
        for e in zip(path, path[1:]):
            flow[e] += w
    H = nx.DiGraph()
    for (u, v), f in flow.items():
        if f > 0:
            H.add_edge(u, v, flow=float(f) if as_float else f)
    return H, truth


def test_flows_are_integral():
    G, _ = random_flow(1)
    assert automode.flows_are_integral(G, "flow")
    u, v = next(iter(G.edges()))
    G.edges[u, v]["flow"] += 0.5
    assert not automode.flows_are_integral(G, "flow")
    assert automode.flows_are_integral(G, "flow", edges_to_ignore=[(u, v)])
    G.edges[u, v]["flow"] = 3.0 + 1e-12
    assert automode.flows_are_integral(G, "flow")


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("with_constraints", [False, True])
def test_mfd_integer_weights_same_number_of_paths(solver, seed, with_constraints):
    G, truth = random_flow(seed)
    constraints = constraints_from(truth, seed) if with_constraints else []
    so = {"threads": 1, "external_solver": solver}
    plain = fp.MinFlowDecomp(G, flow_attr="flow", subpath_constraints=constraints, solver_options=so,
                             optimization_options={"mode": "auto"})
    plain.solve()
    conv = fp.MinFlowDecomp(G, flow_attr="flow", subpath_constraints=constraints, solver_options=so,
                            optimization_options={"mode": "auto", "optimize_with_integer_weights_for_integral_flows": True})
    conv.solve()
    assert plain.weight_type is float and conv.weight_type is int
    assert plain.is_solved() and conv.is_solved()
    assert len(plain.get_solution()["paths"]) == len(conv.get_solution()["paths"])
    assert conv.is_valid_solution()
    rule = next(r for r in conv.solve_statistics["auto_mode"]["rules"] if r["rule"] == "integer_weights_for_integral_flows")
    assert "overridden by the user" in rule["reason"]


def test_mfd_integer_weights_rule_fires_when_enabled_in_auto(monkeypatch):
    monkeypatch.setattr(automode, "INTEGER_WEIGHTS_IN_AUTO_MODE", True)
    G, _ = random_flow(5)
    m = fp.MinFlowDecomp(G, flow_attr="flow", optimization_options={"mode": "auto"}, solver_options={"threads": 1})
    assert m.weight_type is int
    rule = next(r for r in m.solve_statistics["auto_mode"]["rules"] if r["rule"] == "integer_weights_for_integral_flows")
    assert rule["fired"]
    m.solve()
    assert m.is_solved() and m.is_valid_solution()


def test_mfd_integer_weights_not_converted():
    G, _ = random_flow(3)
    # fractional flows: unchanged
    H = nx.DiGraph()
    for u, v, f in G.edges(data="flow"):
        H.add_edge(u, v, flow=f / 2)
    m = fp.MinFlowDecomp(H, flow_attr="flow", optimization_options={"optimize_with_integer_weights_for_integral_flows": True})
    assert m.weight_type is float
    # off in the auto mode by default (not proven exact for real weights)
    m = fp.MinFlowDecomp(G, flow_attr="flow", optimization_options={"mode": "auto"})
    assert m.weight_type is float
    rule = next(r for r in m.solve_statistics["auto_mode"]["rules"] if r["rule"] == "integer_weights_for_integral_flows")
    assert not rule["fired"]
    # weight_type int given: unchanged
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={"mode": "auto"})
    assert m.weight_type is int


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize("weight_type", [float, int])
def test_anchored_heuristic_start_same_optimum(solver, seed, weight_type):
    G, truth = random_noisy_dag(seed + 400, n_range=(6, 10))
    constraints = constraints_from(truth, seed, count=3)
    if not constraints:
        pytest.skip("no constraint")
    so = {"threads": 1, "external_solver": solver, "time_limit": 60}
    k = max(2, len(truth))
    common = dict(flow_attr="flow", k=k, weight_type=weight_type, subpath_constraints=constraints, solver_options=so)
    plain = fp.kLeastAbsErrors(G, optimization_options={"mode": "auto"}, **common)
    plain.solve()
    started = fp.kLeastAbsErrors(G, optimization_options={
        "mode": "auto", "optimize_with_heuristic_mip_start": True, "optimize_with_anchored_heuristic_start": True,
        "optimize_with_objective_bound_trusted_edges": False}, **common)
    started.solve()
    assert plain.is_solved() == started.is_solved()
    if not plain.is_solved():
        return
    assert started.get_objective_value() == pytest.approx(plain.get_objective_value(), rel=1e-6, abs=1e-6)
    status = started.solve_statistics.get("heuristic_mip_start", "")
    assert "anchored" in status or status == "no heuristic solution"
    value = started.solve_statistics.get("heuristic_mip_start_objective")
    if value is not None:
        assert value >= plain.get_objective_value() - 1e-6


@pytest.mark.parametrize("seed", range(10))
def test_anchored_heuristic_is_feasible(seed):
    G, truth = random_noisy_dag(seed + 500, n_range=(6, 10))
    constraints = constraints_from(truth, seed, count=3)
    if not constraints:
        pytest.skip("no constraint")
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=max(2, len(truth)), subpath_constraints=constraints,
                           solver_options={"threads": 1}, optimization_options={"mode": "auto"})
    h = coverweights.anchored_paths_heuristic(m)
    if h is None:
        return
    value, walks, weights, _ = h
    assert len(walks) == m.k
    # the heuristic value is the objective of a feasible solution: re-evaluated, and at least the optimum
    assert m._objective_bound_evaluate(walks, weights) == pytest.approx(value)
    m.solve()
    assert value >= m.get_objective_value() - 1e-6


@pytest.mark.parametrize("seed", range(300))
def test_dag_min_path_cover_of_edges_equals_network_simplex(seed):
    from flowpaths.utils import graphutils
    r = random.Random(seed)
    n = r.randint(2, 14)
    G = nx.DiGraph()
    for i in range(n):
        for j in range(i + 1, n):
            if r.random() < r.choice([0.15, 0.3, 0.6]):
                G.add_edge(str(i), str(j), flow=r.randint(0, 3))
    if G.number_of_edges() == 0:
        G.add_edge("0", "1", flow=1)
    D = fp.stDAG(G)
    for subset in range(3):
        if subset == 0:
            required = list(D.edges())
        else:
            required = [e for e in D.edges() if r.random() < 0.5]
        if not required:
            continue
        expected = D.compute_max_edge_antichain(get_antichain=False, weight_function={e: 1 for e in required})
        assert graphutils.dag_min_path_cover_of_edges(D, D.source, D.sink, required) == expected
    # get_width (with and without ignored edges) uses it
    ignored = [e for e in G.edges() if r.random() < 0.3]
    expected = D.compute_max_edge_antichain(get_antichain=False,
                                            weight_function={e: 1 for e in D.edges() if e not in set(ignored)})
    assert D.get_width(edges_to_ignore=ignored) == expected


@pytest.mark.parametrize("seed", range(60))
def test_zero_edges_of_gapped_lists_unchanged(seed):
    # _get_edges_to_fix_to_zero with the local scan of the gaps gives the edges of the full scan (the former code)
    r = random.Random(seed)
    G, truth = random_noisy_dag(seed + 700, n_range=(6, 12))
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, solver_options={"threads": 1})
    Gm = m.G_model
    for _ in range(5):
        path = r.choice(truth)
        edges = list(zip(path, path[1:]))
        picked = sorted(r.sample(range(len(edges)), r.randint(1, len(edges))))
        lst = [edges[i] for i in picked]
        protected = set(lst)
        first, last = lst[0][0], lst[-1][1]
        for (u, v) in Gm.edges:
            if u in Gm.reachable_nodes_from[last] or v in Gm.nodes_reaching[first]:
                protected.add((u, v))
        for a, b in zip(lst, lst[1:]):
            if a[1] != b[0]:
                for (u, v) in Gm.edges:
                    if u in Gm.reachable_nodes_from[a[1]] and v in Gm.nodes_reaching[b[0]]:
                        protected.add((u, v))
        expected = [(u, v) for (u, v) in Gm.edges if (u, v) not in protected]
        assert m._get_edges_to_fix_to_zero(lst) == expected


@pytest.mark.parametrize("solver", solvers())
@pytest.mark.parametrize("seed", range(20))
def test_mfd_probe_with_constraints_and_float_weights_same_number_of_paths(solver, seed):
    # The restricted-weight probe (notes/17) with subpath constraints (layered engine) and float weights: a decomposition
    # found at k of the loop is optimal (k - 1 was proven infeasible), so the number of paths is unchanged (notes/36 §4.3)
    G, truth = random_flow(seed + 900, paths_range=(3, 6))
    constraints = constraints_from(truth, seed, count=3)
    so = {"threads": 1, "external_solver": solver}
    plain = fp.MinFlowDecomp(G, flow_attr="flow", subpath_constraints=constraints, solver_options=so,
                             optimization_options={"mode": "auto"})
    plain.solve()
    probe = fp.MinFlowDecomp(G, flow_attr="flow", subpath_constraints=constraints, solver_options=so,
                             optimization_options={"mode": "auto", "optimize_with_restricted_weights_probe": True})
    probe.solve()
    assert plain.weight_type is float and probe.weight_type is float
    assert plain.is_solved() and probe.is_solved()
    assert len(plain.get_solution()["paths"]) == len(probe.get_solution()["paths"])
    assert probe.is_valid_solution()

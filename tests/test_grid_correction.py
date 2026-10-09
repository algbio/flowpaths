"""Tests for the grid correction of MinErrorFlow (`grid_unit`) and the two-stage CorrectedMinFlowDecomp.

- Integrality: every corrected value is q * y with y a non-negative integer, and the values form a flow (l1, l2,
  integer and fractional q, both solvers).
- q = 1 with integer weights is the plain integer correction; a tiny q gives (nearly) the plain continuous correction.
- Brute force on small DAGs: the optimum over the integer flows y (all integer combinations of the source-to-sink
  paths) of sum |q y - f| (l1) or sum (q y - f)^2 (l2) equals the error of the grid correction.
- Integer flow values with fractional weights: the l1 error is the exact sum of |x - f| (not of its ceilings).
- grid_unit="auto": the scan is recorded, the chosen q is one of its values, an exact flow gives q = 1 and error 0; the
  bounded scan (default) picks the q of the full scan.
- CorrectedMinFlowDecomp: the path weights (q times those of the decomposition of y) explain the corrected flow exactly,
  edge- and node-weighted, with a fixed or automatic unit, or without a grid; the preset variant.
"""
import itertools
import math
import random

import networkx as nx
import pytest

import flowpaths as fp

HIGHS = {"external_solver": "highs", "threads": 1}
GUROBI = {"external_solver": "gurobi", "threads": 1}


def _gurobi_available():
    try:
        import gurobipy as gp
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        env.dispose()
        return True
    except Exception:
        return False


SOLVERS = [HIGHS] + ([GUROBI] if _gurobi_available() else [])


def random_dag(seed, n=7, p=0.45, wmax=40):
    rng = random.Random(seed)
    G = nx.DiGraph()
    nodes = [f"v{i}" for i in range(n)]
    for i in range(n - 1):
        G.add_edge(nodes[i], nodes[i + 1], flow=rng.randint(0, wmax))
    for i, j in itertools.combinations(range(n), 2):
        if j > i + 1 and rng.random() < p:
            G.add_edge(nodes[i], nodes[j], flow=rng.randint(0, wmax))
    return G


def is_flow(G, values):
    for v in G.nodes():
        if G.in_degree(v) and G.out_degree(v):
            inflow = sum(values[e] for e in G.in_edges(v))
            outflow = sum(values[e] for e in G.out_edges(v))
            if abs(inflow - outflow) > 1e-6:
                return False
    return True


def brute_force(G, q, norm, ymax):
    """Minimum error over the integer flows y with path weights in 0..ymax (all source-to-sink paths of G)."""
    sources = [v for v in G if G.in_degree(v) == 0]
    sinks = [v for v in G if G.out_degree(v) == 0]
    paths = [p for s in sources for t in sinks for p in nx.all_simple_paths(G, s, t)]
    edges = list(G.edges())
    best = math.inf
    for ws in itertools.product(range(ymax + 1), repeat=len(paths)):
        y = dict.fromkeys(edges, 0)
        for p, w in zip(paths, ws):
            for e in zip(p[:-1], p[1:]):
                y[e] += w
        err = 0.0
        for e in edges:
            d = q * y[e] - G.edges[e]["flow"]
            err += abs(d) if norm == "l1" else d * d
        best = min(best, err)
    return best


@pytest.mark.parametrize("so", SOLVERS)
@pytest.mark.parametrize("norm", ["l1", "l2"])
@pytest.mark.parametrize("q", [3, 2.5, 7])
@pytest.mark.parametrize("seed", range(4))
def test_integrality_and_flow(so, norm, q, seed):
    G = random_dag(seed)
    m = fp.MinErrorFlow(G, "flow", error_norm=norm, grid_unit=q, solver_options=so)
    assert m.solve()
    sol = m.get_solution()
    assert sol["grid_unit"] == q
    H, Y = sol["graph"], sol["grid_graph"]
    values = {e: H.edges[e]["flow"] for e in H.edges()}
    for e in H.edges():
        y = Y.edges[e]["flow"]
        assert y >= 0 and float(y).is_integer()
        assert values[e] == pytest.approx(q * y)
        if float(q).is_integer():
            assert isinstance(values[e], int)
    assert is_flow(H, values)
    err = sum(abs(values[e] - G.edges[e]["flow"]) if norm == "l1" else (values[e] - G.edges[e]["flow"]) ** 2
              for e in G.edges())
    assert sol["error"] == pytest.approx(err, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("so", SOLVERS)
@pytest.mark.parametrize("norm", ["l1", "l2"])
@pytest.mark.parametrize("seed", range(4))
def test_unit_one_is_the_plain_integer_correction(so, norm, seed):
    G = random_dag(seed)
    plain = fp.MinErrorFlow(G, "flow", weight_type=int, error_norm=norm, solver_options=so)
    assert plain.solve()
    grid = fp.MinErrorFlow(G, "flow", error_norm=norm, grid_unit=1, solver_options=so)
    assert grid.solve()
    assert grid.get_objective_value() == pytest.approx(plain.get_objective_value(), abs=1e-6)


@pytest.mark.parametrize("so", SOLVERS)
@pytest.mark.parametrize("norm", ["l1", "l2"])
@pytest.mark.parametrize("seed", range(3))
def test_tiny_unit_is_the_plain_continuous_correction(so, norm, seed):
    G = random_dag(seed, wmax=20)
    plain = fp.MinErrorFlow(G, "flow", weight_type=float, error_norm=norm, solver_options=so)
    assert plain.solve()
    q = 1e-3
    grid = fp.MinErrorFlow(G, "flow", error_norm=norm, grid_unit=q, solver_options=so)
    assert grid.solve()
    e_plain, e_grid = plain.get_objective_value(), grid.get_objective_value()
    m = G.number_of_edges()
    # the grid optimum is at least the continuous one, and rounding the continuous optimum to the grid costs little
    assert e_grid >= e_plain - 1e-6
    bound = m * q if norm == "l1" else 2 * q * math.sqrt(m * e_plain) * m + m * m * q * q
    assert e_grid <= e_plain + bound + 1e-6


@pytest.mark.parametrize("so", SOLVERS)
@pytest.mark.parametrize("norm", ["l1", "l2"])
@pytest.mark.parametrize("q", [2, 3.5, 6])
@pytest.mark.parametrize("seed", range(5))
def test_brute_force(so, norm, q, seed):
    G = random_dag(100 + seed, n=5, p=0.4, wmax=15)
    paths = sum(1 for _ in nx.all_simple_paths(G, "v0", "v4"))
    if paths > 4:
        pytest.skip("too many paths for the brute force")
    m = fp.MinErrorFlow(G, "flow", error_norm=norm, grid_unit=q, solver_options=so)
    assert m.solve()
    assert m.get_objective_value() == pytest.approx(brute_force(G, q, norm, ymax=12), rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("so", SOLVERS)
def test_fractional_weights_integer_values_l1(so):
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=2.5)
    G.add_edge("a", "t", flow=2.5)
    G.add_edge("s", "b", flow=1.25)
    G.add_edge("b", "t", flow=0.75)
    m = fp.MinErrorFlow(G, "flow", weight_type=int, solver_options=so)
    assert m.solve()
    # path s-a-t: 2 or 3 (error 1.0); path s-b-t: 1 (error 0.25 + 0.25)
    assert m.get_objective_value() == pytest.approx(1.5)


@pytest.mark.parametrize("so", SOLVERS)
def test_auto_scan(so):
    G = random_dag(7, n=9, wmax=60)
    m = fp.MinErrorFlow(G, "flow", grid_unit="auto", grid_auto_options={"scan": "full"},
                        solver_options=dict(so, time_limit=60))
    assert m.solve()
    st = m.solve_statistics
    scan = st["grid_auto_scan"]
    assert scan and m.grid_unit_value in [r["q"] for r in scan]
    assert all(float(r["q"]).is_integer() and r["q"] >= 1 for r in scan)
    assert [r["q"] for r in scan] == sorted({r["q"] for r in scan})
    assert st["grid_unit"] == m.get_solution()["grid_unit"]
    # the rule: the chosen q is followed by one with no fewer paths, and the counts drop before it
    i = [r["q"] for r in scan].index(m.grid_unit_value)
    counts = [r["num_paths"] for r in scan]
    assert counts[i] is not None
    if i + 1 < len(scan) and counts[i + 1] is not None:
        assert counts[i + 1] >= counts[i]
    assert all(counts[j + 1] is None or counts[j] is None or counts[j + 1] < counts[j] for j in range(i))


def noisy_paths_dag(seed, n=12, num_paths=6, noise=0.3):
    """A DAG with the flow of random weighted paths, each edge value perturbed by up to +-noise (relative)."""
    rng = random.Random(seed)
    G = nx.DiGraph()
    nodes = list(range(n))
    for _ in range(num_paths):
        inner = sorted(rng.sample(nodes[1:-1], rng.randint(1, 4)))
        path, w = [0] + inner + [n - 1], rng.randint(5, 200)
        for u, v in zip(path[:-1], path[1:]):
            G.add_edge(f"v{u}", f"v{v}", flow=G.edges[f"v{u}", f"v{v}"]["flow"] + w if G.has_edge(f"v{u}", f"v{v}") else w)
    for e in G.edges():
        f = G.edges[e]["flow"]
        G.edges[e]["flow"] = max(0, round(f * (1 + rng.uniform(-noise, noise))))
    return G


@pytest.mark.parametrize("so", SOLVERS)
@pytest.mark.parametrize("norm", ["l1", "l2"])
@pytest.mark.parametrize("rel_drop", [0.0, 0.2])
def test_auto_scan_bounds_same_q(so, norm, rel_drop):
    """The bounded scan (the default) picks the q of the full scan (one MFD per q) when everything is solved; the
    comparisons it decides are recorded, and the counts it computes are those of the full scan."""
    decided_by = set()
    for seed in range(12):
        G = noisy_paths_dag(seed) if seed % 2 else random_dag(seed, n=9, wmax=60)
        units = {}
        for scan in ("full", "bounds"):
            m = fp.MinErrorFlow(G, "flow", error_norm=norm, grid_unit="auto",
                                grid_auto_options={"scan": scan, "rel_drop": rel_drop}, solver_options=dict(so, time_limit=60))
            assert m.solve()
            units[scan] = (m.grid_unit_value, m.solve_statistics["grid_auto_scan"])
        assert units["bounds"][0] == units["full"][0], seed
        full = {r["q"]: r["num_paths"] for r in units["full"][1]}
        for r in units["bounds"][1]:
            if r.get("num_paths") is not None and r["q"] in full:
                assert r["num_paths"] == full[r["q"]]
            if r.get("lb") is not None and full.get(r["q"]) is not None:
                assert r["lb"] <= full[r["q"]] <= r["ub"]
            if "decided_by" in r:
                decided_by.add(r["decided_by"].split(" (")[0])
    assert "bounds" in decided_by


@pytest.mark.parametrize("so", SOLVERS)
def test_auto_scan_bounds_corrected_mfd(so):
    """CorrectedMinFlowDecomp with the bounded scan: the decomposition of the chosen q is computed when the scan
    decided by bounds alone, and it explains the corrected flow."""
    G = noisy_paths_dag(3)
    m = fp.CorrectedMinFlowDecomp(G, "flow", grid_unit="auto", solver_options=dict(so, time_limit=60))
    assert m.solve()
    sol = m.get_solution()
    load = {}
    for path, w in zip(sol["paths"], sol["weights"]):
        for e in zip(path[:-1], path[1:]):
            load[e] = load.get(e, 0) + w
    H = sol["corrected_graph"]
    assert all(abs(load.get(e, 0) - H.edges[e]["flow"]) < 1e-6 for e in H.edges())


@pytest.mark.parametrize("so", SOLVERS)
def test_auto_never_picks_a_zero_flow(so):
    G = nx.DiGraph()
    for u, v, w in [("s", "a", 9), ("a", "t", 11), ("s", "b", 2), ("b", "t", 1)]:
        G.add_edge(u, v, flow=w)
    m = fp.MinErrorFlow(G, "flow", grid_unit="auto", solver_options=so)
    assert m.solve()
    H = m.get_solution()["graph"]
    assert any(H.edges[e]["flow"] > 0 for e in H.edges())


@pytest.mark.parametrize("so", SOLVERS)
def test_auto_exact_flow(so):
    G = nx.DiGraph()
    for u, v, w in [("s", "a", 5), ("s", "b", 3), ("a", "t", 5), ("b", "t", 3)]:
        G.add_edge(u, v, flow=w)
    m = fp.MinErrorFlow(G, "flow", grid_unit="auto", solver_options=so)
    assert m.solve()
    assert m.grid_unit_value == 1 and m.get_objective_value() == 0


def test_invalid_options():
    G = random_dag(0)
    for bad in (0, -1, "x", float("inf"), True):
        with pytest.raises(ValueError):
            fp.MinErrorFlow(G, "flow", grid_unit=bad)
    with pytest.raises(ValueError):
        fp.MinErrorFlow(G, "flow", grid_unit=2, error_norm="l2_normalized")
    with pytest.raises(ValueError):
        fp.MinErrorFlow(G, "flow", grid_unit=2, few_flow_values_epsilon=0.1)
    with pytest.raises(ValueError):
        fp.MinErrorFlow(G, "flow", grid_unit="auto", grid_auto_options={"tau": (1,)})
    with pytest.raises(ValueError):
        fp.MinErrorFlow(G, "flow", grid_unit="auto", grid_auto_options={"scan": "fast"})


def explained(G, paths, weights, origin="edge"):
    load = {}
    for p, w in zip(paths, weights):
        elements = p if origin == "node" else list(zip(p[:-1], p[1:]))
        for x in elements:
            load[x] = load.get(x, 0) + w
    return load


@pytest.mark.parametrize("so", SOLVERS)
@pytest.mark.parametrize("unit", ["auto", 4, None])
@pytest.mark.parametrize("norm", ["l1", "l2"])
def test_corrected_mfd_edges(so, unit, norm):
    G = random_dag(11, n=8, wmax=50)
    m = fp.CorrectedMinFlowDecomp(G, "flow", error_norm=norm, grid_unit=unit, solver_options=dict(so, time_limit=60))
    assert m.solve()
    sol = m.get_solution()
    H = sol["corrected_graph"]
    load = explained(G, sol["paths"], sol["weights"])
    for e in H.edges():
        assert load.get(e, 0) == pytest.approx(H.edges[e]["flow"])
    if unit is not None:
        q = sol["grid_unit"]
        assert all(float(w / q).is_integer() for w in sol["weights"])
    assert m.solve_statistics["correction_time"] >= 0 and m.solve_statistics["decomposition_time"] >= 0


@pytest.mark.parametrize("so", SOLVERS)
def test_corrected_mfd_nodes_with_constraints(so):
    G = nx.DiGraph()
    weights = {"a": 21, "b": 9, "c": 13, "d": 30, "e": 2}
    for v, w in weights.items():
        G.add_node(v, flow=w)
    G.add_edges_from([("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"), ("d", "e"), ("a", "d")])
    m = fp.CorrectedMinFlowDecomp(G, "flow", flow_attr_origin="node", grid_unit=3, subpath_constraints=[["a", "b"]],
                                  solver_options=so)
    assert m.solve()
    sol = m.get_solution()
    H = sol["corrected_graph"]
    load = explained(G, sol["paths"], sol["weights"], origin="node")
    for v in H.nodes():
        assert load.get(v, 0) == pytest.approx(H.nodes[v]["flow"])
        assert H.nodes[v]["flow"] % 3 == 0
    assert any(p[:2] == ["a", "b"] or ("a" in p and "b" in p and p.index("b") == p.index("a") + 1) for p in sol["paths"])


def test_preset_variant():
    preset = fp.presets.get("noisy_rnaseq_flows", "CorrectedMinFlowDecomp")
    assert preset.model_class is fp.CorrectedMinFlowDecomp and preset.npo_kwargs is None
    G = random_dag(3, n=8, wmax=50)
    out = fp.presets.run(preset, G, solver_options={"threads": 1, "time_limit": 30})
    assert out["solved"] and out["paths"]

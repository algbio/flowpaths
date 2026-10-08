"""
Tests of the coverage decay option of kMinPathError (`coverage_decay`, `coverage_decay_anchor`; notes/41,
flowpaths/utils/coveragedecay.py):

- off (the default) builds exactly the model without the option;
- on with every factor 1 has the same optimum as without the option;
- on with factors < 1, the optimum equals a brute force over the paths, the integer weights and the slacks, for both
  anchors, on edge- and node-weighted graphs;
- it composes with the subpath constraints, the auto mode, the component split and NumPathsOptimization (MIP starts);
- both solvers.
"""

import itertools
import math
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import coveragedecay

SOLVERS = ["highs"]
try:
    import gurobipy  # noqa: F401
    gurobipy.Model().dispose()
    SOLVERS.append("gurobi")
except Exception:
    pass


def sopts(solver):
    return {"external_solver": solver, "threads": 1}


def random_edge_dag(seed, n=6, p=0.45, max_flow=6):
    rng = random.Random(seed)
    G = nx.DiGraph()
    nodes = [f"n{i}" for i in range(n)]
    G.add_nodes_from(nodes)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                G.add_edge(nodes[i], nodes[j], flow=rng.randint(0, max_flow))
    G.remove_nodes_from([v for v in list(G) if G.degree(v) == 0])
    G.graph["id"] = f"cd_{seed}"
    return G


def random_node_dag(seed, n=6, p=0.45, max_flow=6):
    rng = random.Random(seed)
    G = nx.DiGraph()
    nodes = [f"v{i}" for i in range(n)]
    for v in nodes:
        G.add_node(v, flow=rng.randint(0, max_flow))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                G.add_edge(nodes[i], nodes[j])
    G.remove_nodes_from([v for v in list(G) if G.degree(v) == 0])
    G.graph["id"] = f"cdn_{seed}"
    return G


def st_paths(G):
    sources = [v for v in G if G.in_degree(v) == 0]
    sinks = [v for v in G if G.out_degree(v) == 0]
    out = []
    for s in sources:
        for t in sinks:
            out.extend(nx.all_simple_paths(G, s, t) if s != t else [])
    return [list(p) for p in out]


def gains_of(path_elements, factors, anchor):
    """g of every element of a path (list of elements, in order)."""
    return coveragedecay.path_gains(path_elements, factors, anchor)


def brute_force(G, k, factors, anchor, node_weighted, weight_ub):
    """The minimum sum of integer slacks over k s-t paths (with repetition) and integer weights in [0, weight_ub]."""
    paths = st_paths(G)
    if node_weighted:
        elements_of = [list(p) for p in paths]
        flow = {v: G.nodes[v]["flow"] for v in G}
    else:
        elements_of = [list(zip(p, p[1:])) for p in paths]
        flow = {e: G.edges[e]["flow"] for e in G.edges()}
    gains = [dict(zip(els, gains_of(els, factors, anchor))) for els in elements_of]
    best = None
    for combo in itertools.combinations_with_replacement(range(len(paths)), k):
        covered = set().union(*(set(elements_of[c]) for c in combo))
        if any(flow[e] > 0 and e not in covered for e in flow):
            continue
        for ws in itertools.product(range(weight_ub + 1), repeat=k):
            # required slack on every element, and which paths cover it
            need = {}
            for e in covered:
                explained = sum(w * gains[c][e] for c, w in zip(combo, ws) if e in gains[c])
                d = abs(flow[e] - explained)
                need[e] = math.ceil(d - 1e-7)
            # minimum integer slacks: brute force over slack vectors (small)
            top = max(need.values(), default=0)
            local = None
            for rs in itertools.product(range(top + 1), repeat=k):
                if local is not None and sum(rs) >= local:
                    continue
                ok = all(sum(r for c, r in zip(combo, rs) if e in gains[c]) >= need[e] for e in need)
                if ok:
                    local = sum(rs)
            if local is not None and (best is None or local < best):
                best = local
    return best


def model(G, k, solver, node_weighted, **kw):
    return fp.kMinPathError(G, "flow", k=k, flow_attr_origin="node" if node_weighted else "edge", weight_type=int,
                            solver_options=sopts(solver), **kw)


# ---------------------------------------------------------------- off = the model without the option
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("opts", [None, {"mode": "auto"}])
def test_off_builds_the_same_model(solver, opts, tmp_path):
    G = random_node_dag(3, n=8)
    a = model(G, 3, solver, True, optimization_options=opts)
    b = model(G, 3, solver, True, optimization_options=opts, coverage_decay=None, coverage_decay_anchor="sink")
    fa, fb = tmp_path / "a.lp", tmp_path / "b.lp"
    a.solver.write_model(str(fa))
    b.solver.write_model(str(fb))
    import re
    norm = lambda text: re.sub(r"(source|sink)_\d+", r"\1", text)
    if opts is None:
        assert norm(fa.read_text()) == norm(fb.read_text())
    else:
        # The auto mode can pick another equivalent set of safety fixings in two builds of the same model (the global
        # source / sink names contain id(self), which changes some str orders; also without the option, on dev/all):
        # the same variables and the same number of rows
        names = lambda m: sorted(re.sub(r"(source|sink)_\d+", r"\1", n) for n in m.solver.get_all_variable_names())
        assert names(a) == names(b)
        rows = lambda text: sum(1 for line in re.split(r"(?im)^\s*bounds\s*$", text)[0].splitlines() if ":" in line)
        assert rows(fa.read_text()) == rows(fb.read_text())
    assert a.coverage_decay is None and a.coverage_decay_vars == {}
    assert "coverage_decay" not in a.solve_statistics["optimizations_applied"]


# ---------------------------------------------------------------- g = 1: the same optimum
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("opts", [None, {"mode": "auto"}])
@pytest.mark.parametrize("seed", range(8))
def test_unit_factors_same_optimum(solver, opts, seed):
    for node_weighted, G in ((True, random_node_dag(seed, n=8)), (False, random_edge_dag(seed, n=8))):
        k = 3
        a = model(G, k, solver, node_weighted, optimization_options=opts)
        a.solve()
        b = model(G, k, solver, node_weighted, optimization_options=opts, coverage_decay=1.0)
        b.solve()
        assert a.is_solved() == b.is_solved()
        if a.is_solved():
            assert abs(a.get_objective_value() - b.get_objective_value()) < 1e-6
            assert b.is_valid_solution()


# ---------------------------------------------------------------- brute force
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("anchor", ["sink", "source"])
@pytest.mark.parametrize("node_weighted", [True, False])
@pytest.mark.parametrize("seed", range(6))
def test_brute_force(solver, anchor, node_weighted, seed):
    rng = random.Random(100 + seed)
    G = random_node_dag(seed, n=5, max_flow=5) if node_weighted else random_edge_dag(seed, n=5, max_flow=5)
    elements = list(G.nodes()) if node_weighted else list(G.edges())
    factors = {e: rng.choice([0.5, 0.75, 1.0]) for e in elements}
    k = 2
    m = model(G, k, solver, node_weighted, coverage_decay=factors, coverage_decay_anchor=anchor)
    m.solve()
    # the brute force bound: max flow / smallest gain (the bound of the model), capped
    paths = st_paths(G)
    els = [list(p) for p in paths] if node_weighted else [list(zip(p, p[1:])) for p in paths]
    gmin = min((g for e in els for g in gains_of(e, factors, anchor)), default=1.0)
    fmax = max((G.nodes[v]["flow"] for v in G) if node_weighted else (G.edges[e]["flow"] for e in G.edges()))
    ub = min(math.ceil(fmax / gmin - 1e-9), 14)
    best = brute_force(G, k, {e: f for e, f in factors.items()}, anchor, node_weighted, ub)
    if best is None:
        assert not m.is_solved()
        return
    assert m.is_solved()
    assert m.is_valid_solution()
    assert abs(m.get_objective_value() - best) < 1e-6, (m.get_solution(), best)


def test_weight_bound_is_divided_by_the_smallest_gain():
    G = nx.DiGraph()
    G.add_node("a", flow=10)
    G.add_node("b", flow=10)
    G.add_edge("a", "b")
    m = fp.kMinPathError(G, "flow", k=1, flow_attr_origin="node", weight_type=int, coverage_decay={"a": 0.5},
                         optimization_options={"optimize_with_tight_weight_bounds": True})
    m.solve()
    # path a -> b, anchor sink: g(b) = 1, g(a) = 0.5; the optimum w = 13 or 14 (|10 - w| vs |10 - w/2|): slack 4
    assert m.solve_statistics["coverage_decay_min_gain"] == 0.5
    assert m.path_weights_ub >= 20
    assert abs(m.get_objective_value() - 4) < 1e-6
    w = m.get_solution()["weights"][0]
    assert max(abs(10 - w), abs(10 - w / 2)) <= 4 + 1e-9


# ---------------------------------------------------------------- composition
def intron_like_graph():
    """Two isoforms of a '+' strand gene with a 5' coverage gradient (rho = 0.5 per intron)."""
    G = nx.DiGraph()
    flows = {"rs": 20, "i1": 10, "i2": 20, "i3": 10, "i4": 20, "pa": 40, "pb": 40}
    for v, f in flows.items():
        G.add_node(v, flow=f, type="terminal" if v in ("rs", "pa", "pb") else "intron")
    G.add_edges_from([("rs", "i1"), ("i1", "i2"), ("i2", "pa"), ("rs", "i3"), ("i3", "i4"), ("i4", "pb")])
    return G


@pytest.mark.parametrize("solver", SOLVERS)
def test_gradient_recovers_full_length_abundance(solver):
    G = intron_like_graph()
    introns = [v for v in G if G.nodes[v]["type"] == "intron"]
    m = fp.kMinPathError(G, "flow", k=2, flow_attr_origin="node", weight_type=int, solver_options=sopts(solver),
                         coverage_decay={v: 0.5 for v in introns}, subpath_constraints=[["i1", "i2"]],
                         optimization_options={"mode": "auto"})
    m.solve()
    assert m.is_valid_solution()
    sol = m.get_solution()
    # the flows are exactly the gradient of two paths of weight 40 (rs = 0.25 * 40 + 0.25 * 40)
    assert sorted(sol["weights"]) == [40, 40]
    assert m.get_objective_value() == 0


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(4))
def test_component_split_same_optimum(solver, seed):
    rng = random.Random(seed)
    G = nx.union(random_node_dag(seed, n=6), random_node_dag(seed + 50, n=6), rename=("x", "y"))
    G.graph["id"] = f"cd_union_{seed}"
    factors = {v: rng.choice([0.5, 0.8, 1.0]) for v in G}
    res = []
    for split in (False, True):
        m = fp.kMinPathError(G, "flow", k=4, flow_attr_origin="node", weight_type=int, solver_options=sopts(solver),
                             coverage_decay=factors, optimization_options={"optimize_with_component_split": split,
                                                                           "optimize_with_component_dp": split})
        m.solve()
        res.append(m.get_objective_value() if m.is_solved() else None)
        if m.is_solved():
            assert m.is_valid_solution()
    assert (res[0] is None) == (res[1] is None)
    if res[0] is not None:
        assert abs(res[0] - res[1]) < 1e-6


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(4))
def test_numpathsoptimization_and_auto(solver, seed):
    G = random_node_dag(seed, n=9, p=0.4)
    paths = st_paths(G)
    if not paths:
        return
    cons = [paths[0][:2]] if len(paths[0]) >= 2 else []
    factors = {v: 0.7 for v in G}
    npo = fp.NumPathsOptimization(model_type=fp.kMinPathError, stop_on_delta_rel=0.1, G=G, flow_attr="flow",
                                  flow_attr_origin="node", weight_type=int, subpath_constraints=cons,
                                  coverage_decay=factors, optimization_options={"mode": "auto"},
                                  solver_options=sopts(solver), time_limit=60)
    npo.solve()
    assert npo.is_solved()
    k = len(npo.get_solution(remove_empty_paths=False)["paths"])
    # the same k with the plain model built directly is valid and has the same optimum as without auto
    a = fp.kMinPathError(G, "flow", k=k, flow_attr_origin="node", weight_type=int, subpath_constraints=cons,
                         coverage_decay=factors, solver_options=sopts(solver))
    a.solve()
    b = fp.kMinPathError(G, "flow", k=k, flow_attr_origin="node", weight_type=int, subpath_constraints=cons,
                         coverage_decay=factors, optimization_options={"mode": "auto"}, solver_options=sopts(solver))
    b.solve()
    assert a.is_valid_solution() and b.is_valid_solution()
    assert abs(a.get_objective_value() - b.get_objective_value()) < 1e-6


def test_mip_start_values_are_consistent():
    """The MIP start of NumPathsOptimization fills the decayed products (warmstart + coveragedecay.start_values)."""
    G = intron_like_graph()
    m1 = fp.kMinPathError(G, "flow", k=2, flow_attr_origin="node", weight_type=int, coverage_decay=0.8)
    m1.solve()
    m2 = fp.kMinPathError(G, "flow", k=3, flow_attr_origin="node", weight_type=int, coverage_decay=0.8)
    from flowpaths.utils import warmstart
    assert warmstart.set_mip_start_from_previous_model(m1, m2)
    m2.solve()
    assert m2.is_solved() and m2.get_objective_value() <= m1.get_objective_value() + 1e-6


def test_invalid_options():
    G = intron_like_graph()
    for bad in (0, 1.5, -0.1, {"i1": 0}, {"nope": 0.5}, True, "x"):
        with pytest.raises(ValueError):
            fp.kMinPathError(G, "flow", k=2, flow_attr_origin="node", coverage_decay=bad)
    with pytest.raises(ValueError):
        fp.kMinPathError(G, "flow", k=2, flow_attr_origin="node", coverage_decay=0.5, coverage_decay_anchor="up")
    with pytest.raises(ValueError):
        fp.kMinPathError(G, "flow", flow_attr_origin="node", coverage_decay=0.5, solution_weights_superset=[40, 40])


def test_gated_options():
    G = intron_like_graph()
    m = fp.kMinPathError(G, "flow", k=2, flow_attr_origin="node", weight_type=int, coverage_decay=0.8,
                         optimization_options={"optimize_with_unitig_contraction": True,
                                               "optimize_with_given_weights_safety": True})
    assert m.optimization_options["optimize_with_given_weights_safety"] is False
    assert m._given_weights_safety_instance() == "coverage_decay is not supported"
    m.solve()
    assert m.is_valid_solution()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("anchor", ["sink", "source"])
@pytest.mark.parametrize("seed", range(6))
def test_brute_force_edge_factors_on_node_weighted_graph(solver, anchor, seed):
    """Node weights, factors on the edges (the internal exons of an intron graph)."""
    rng = random.Random(200 + seed)
    G = random_node_dag(seed + 30, n=5, max_flow=5)
    factors = {e: rng.choice([0.5, 0.75, 1.0]) for e in G.edges()}
    k = 2
    m = model(G, k, solver, True, coverage_decay=factors, coverage_decay_anchor=anchor)
    m.solve()
    paths = st_paths(G)
    flow = {v: G.nodes[v]["flow"] for v in G}

    def node_gains(p):
        # g(v) = product of the factors of the path edges between v and the anchor end
        edges = list(zip(p, p[1:]))
        g = {}
        for j, v in enumerate(p):
            after = edges[j:] if anchor == "sink" else edges[:j]
            g[v] = math.prod(factors[e] for e in after)
        return g

    gains = [node_gains(p) for p in paths]
    gmin = min((x for g in gains for x in g.values()), default=1.0)
    ub = min(math.ceil(max(flow.values()) / gmin - 1e-9), 14)
    best = None
    for combo in itertools.combinations_with_replacement(range(len(paths)), k):
        covered = set().union(*(set(paths[c]) for c in combo))
        if any(flow[v] > 0 and v not in covered for v in flow):
            continue
        for ws in itertools.product(range(ub + 1), repeat=k):
            need = {v: math.ceil(abs(flow[v] - sum(w * gains[c][v] for c, w in zip(combo, ws) if v in gains[c])) - 1e-7)
                    for v in covered}
            top = max(need.values(), default=0)
            for rs in itertools.product(range(top + 1), repeat=k):
                if best is not None and sum(rs) >= best:
                    continue
                if all(sum(r for c, r in zip(combo, rs) if v in gains[c]) >= need[v] for v in need):
                    best = sum(rs)
    if best is None:
        assert not m.is_solved()
        return
    assert m.is_solved() and m.is_valid_solution()
    assert abs(m.get_objective_value() - best) < 1e-6


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("anchor", ["sink", "source"])
@pytest.mark.parametrize("seed", range(10))
def test_unitig_contraction_same_optimum(solver, anchor, seed):
    """The unitig contraction (chains of a node-expanded graph) with term coefficients = no contraction."""
    rng = random.Random(300 + seed)
    G = random_node_dag(seed + 60, n=9, p=0.3, max_flow=9)
    factors = {v: rng.choice([0.5, 0.8, 1.0]) for v in G}
    factors.update({e: rng.choice([0.6, 0.9, 1.0]) for e in G.edges()})
    res = []
    for contract in (False, True):
        m = fp.kMinPathError(G, "flow", k=3, flow_attr_origin="node", weight_type=int, solver_options=sopts(solver),
                             coverage_decay=factors, coverage_decay_anchor=anchor,
                             optimization_options={"optimize_with_unitig_contraction": contract})
        m.solve()
        if contract and m.is_solved():
            assert "optimize_with_unitig_contraction" in m.solve_statistics["optimizations_applied"]
        res.append(m.get_objective_value() if m.is_solved() else None)
        if m.is_solved():
            assert m.is_valid_solution()
    assert (res[0] is None) == (res[1] is None)
    if res[0] is not None:
        assert abs(res[0] - res[1]) < 1e-6


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(4))
def test_exact_flow_certificate_not_used_with_decay(solver, seed):
    # On an exact flow, a decomposition of f has zero plain error but not zero error under the decay: the zero-error
    # certificate (auto rule 24, utils/exactflow.py) must not fire, and the optimum must equal the brute force
    rng = random.Random(500 + seed)
    G = random_edge_dag(seed, n=5, max_flow=5)
    factors = {e: rng.choice([0.5, 0.75]) for e in G.edges()}
    k = 3
    m = model(G, k, solver, False, optimization_options={"mode": "auto", "optimize_with_exact_flow_certificate": True},
              coverage_decay=factors, coverage_decay_anchor="sink")
    m.solve()
    assert "optimize_with_exact_flow_certificate" not in m.solve_statistics.get("optimizations_applied", set())
    paths = st_paths(G)
    els = [list(zip(p, p[1:])) for p in paths]
    gmin = min((g for e in els for g in gains_of(e, factors, "sink")), default=1.0)
    fmax = max(G.edges[e]["flow"] for e in G.edges())
    ub = min(math.ceil(fmax / gmin - 1e-9), 14)
    best = brute_force(G, k, factors, "sink", False, ub)
    if best is None:
        assert not m.is_solved()
        return
    assert m.is_solved()
    assert abs(m.get_objective_value() - best) < 1e-6

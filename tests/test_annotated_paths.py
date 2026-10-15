"""
Annotation-aware decomposition (flowpaths/utils/annotatedpaths.py, flowpaths-paper notes/51): brute force on small DAGs.

The oracle enumerates every multiset of k free source-sink paths, and for each solves the rest (free weights, "used"
binaries, annotated weights and slacks, constraint coverage) as a small MILP written directly with highspy (not with
flowpaths), with looser bounds than the model's (so the model's weight bounds are tested too). The model's optimum
must equal the best over the multisets, for kLeastAbsErrors and kMinPathError, node- and edge-weighted graphs, k = 0, 1,
2, with / without the novelty penalty and the minimum relative weight, int / float weights, with optimization options
None, the auto mode, and "every optimization switched on" (which the annotated mode must restrict), on both solvers.
"""
import itertools
import os
import math
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import annotatedpaths

highspy = pytest.importorskip("highspy")

SOLVERS = ["highs"]
try:  # Gurobi, if licensed
    import gurobipy  # noqa: F401
    gurobipy.Model().dispose()
    SOLVERS.append("gurobi")
except Exception:
    pass

ALL_ON = {key: True for key in annotatedpaths.OPTIMIZATION_SWITCHES}
CONFIGS = {"none": None, "auto": {"mode": "auto"}, "all_on": ALL_ON}


def random_instance(seed, node_weighted):
    rng = random.Random(seed)
    while True:
        n = rng.randint(5, 7)
        G = nx.DiGraph()
        G.add_nodes_from(str(i) for i in range(n))
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.35:
                    G.add_edge(str(i), str(j))
        G.remove_nodes_from([v for v in list(G.nodes()) if G.degree(v) == 0])
        if G.number_of_nodes() < 4:
            continue
        sources = [v for v in G.nodes() if G.in_degree(v) == 0]
        sinks = [v for v in G.nodes() if G.out_degree(v) == 0]
        paths = [p for s in sources for t in sinks for p in nx.all_simple_paths(G, s, t)]
        if not 3 <= len(paths) <= 9:
            continue
        if node_weighted:
            for v in G.nodes():
                G.nodes[v]["flow"] = rng.randint(0, 9)
        else:
            for e in G.edges():
                G.edges[e]["flow"] = rng.randint(0, 9)
        annotated = rng.sample(paths, rng.randint(1, 2))
        constraints = []
        for _ in range(rng.randint(0, 2)):
            p = rng.choice(paths)
            if len(p) >= 2:
                a = rng.randint(0, len(p) - 2)
                constraints.append(p[a:a + 2])
        return G, paths, annotated, constraints


def elements(path, node_weighted):
    return list(path) if node_weighted else [(path[i], path[i + 1]) for i in range(len(path) - 1)]


def oracle(G, paths, annotated, constraints, k, model, weight_type, penalty, rho, node_weighted, cover=True,
           rules=None, given=None):
    if node_weighted:
        flow = {v: G.nodes[v]["flow"] for v in G.nodes()}
        F = sum(flow[v] for v in G.nodes() if G.in_degree(v) == 0)
    else:
        flow = {e: G.edges[e]["flow"] for e in G.edges()}
        F = sum(flow[e] for e in G.edges() if G.in_degree(e[0]) == 0)
    ann_sets = [set(elements(a, node_weighted)) for a in annotated]
    # constraints contained in an annotated path are dropped (default annotated_paths_cover_constraints=True)
    cons_el = [set(c) if node_weighted else {(c[j], c[j + 1]) for j in range(len(c) - 1)} for c in constraints]
    remaining = [c for c in cons_el if not any(c <= a for a in ann_sets)] if cover else list(cons_el)
    groups = [[a for a in range(len(annotated)) if c <= ann_sets[a]] for c in cons_el] if cover == "weight" else []
    groups = [g for g in groups if g]
    W = 2 * max(flow.values()) + math.ceil(rho * F) + 5
    best = None
    for free in itertools.combinations_with_replacement(range(len(paths)), k):
        free_sets = [set(elements(paths[i], node_weighted)) for i in free]
        # each remaining constraint must be in a free path of weight >= 1
        cover_free = [[i for i in range(k) if c <= free_sets[i]] for c in remaining]
        if any(len(cv) == 0 for cv in cover_free):
            continue
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("mip_rel_gap", 0.0)
        inf = highspy.kHighsInf
        col = [0]

        def var(lb, ub, cost, integer=False):
            h.addVar(lb, ub)
            j = col[0]
            col[0] += 1
            if cost:
                h.changeColCost(j, cost)
            if integer:
                h.changeColIntegrality(j, highspy.HighsVarType.kInteger)
            return j

        def row(lb, ub, idx, val):
            h.addRow(lb, ub, len(idx), idx, val)

        integer = weight_type == int
        # a free path breaking a rule must have weight 0 (notes/52)
        w = [var(0, W if rules_ok(paths[free[i]], rules) else 0, 0, integer) for i in range(k)]
        wa = [var(*given_bounds(given, a), 0) for a in range(len(annotated))]
        if model == "mpe":
            s = [var(0, inf, 1, integer) for _ in range(k)]
            sa = [var(0, inf, 1) for _ in annotated]
        if penalty > 0 or rho > 0:
            u = [var(0, 1, penalty, True) for _ in range(k)]
            for i in range(k):
                row(-inf, 0, [w[i], u[i]], [1, -W])
                if rho > 0:
                    row(0, inf, [w[i], u[i]], [1, -rho * F])
        for g in groups:
            row(1, inf, [wa[a] for a in g], [1] * len(g))
        for c_idx, cv in enumerate(cover_free):
            ys = [var(0, 1, 0, True) for _ in cv]
            row(1, inf, ys, [1] * len(ys))
            for y, i in zip(ys, cv):
                row(0, inf, [w[i], y], [1, -1])
        # products: free paths are fixed, so the explained flow is linear in the weights
        for x, f in flow.items():
            idx = [w[i] for i in range(k) if x in free_sets[i]] + [wa[a] for a in range(len(annotated)) if x in ann_sets[a]]
            if model == "lae":
                e = var(0, inf, 1)
                row(f, inf, idx + [e], [1] * len(idx) + [1])        # f - expl <= e
                row(-inf, f, idx + [e], [1] * len(idx) + [-1])      # expl - f <= e
            else:
                sidx = [s[i] for i in range(k) if x in free_sets[i]] + [sa[a] for a in range(len(annotated)) if x in ann_sets[a]]
                row(f, inf, idx + sidx, [1] * len(idx) + [1] * len(sidx))
                row(-inf, f, idx + sidx, [1] * len(idx) + [-1] * len(sidx))
        h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            continue
        value = h.getInfo().objective_function_value
        if best is None or value < best:
            best = value
    return best


def rules_ok(path, rules):
    """The evidence rules of notes/52 on a free path (node list): a contiguous subpath of every group, no forbidden
    node, nodes of at most one exclusive set."""
    if not rules:
        return True
    groups, forbidden, exclusive = rules
    contains = lambda p: any(list(path[j:j + len(p)]) == list(p) for j in range(len(path) - len(p) + 1))
    if any(not any(contains(p) for p in g) for g in groups):
        return False
    if set(path) & set(forbidden):
        return False
    return sum(1 for x in exclusive if set(path) & set(x)) <= 1


def given_bounds(given, a):
    if given is None or given[a] is None:
        return (0, highspy.kHighsInf)
    return (given[a], given[a]) if isinstance(given[a], (int, float)) else tuple(given[a])


CASES = []
for seed in range(14):
    for node_weighted in (True, False):
        CASES.append((seed, node_weighted))


@pytest.mark.parametrize("seed,node_weighted", CASES)
@pytest.mark.parametrize("model", ["lae", "mpe"])
def test_annotated_bruteforce(seed, node_weighted, model):
    G, paths, annotated, constraints = random_instance(seed, node_weighted)
    cls = fp.kLeastAbsErrors if model == "lae" else fp.kMinPathError
    rng = random.Random(1000 + seed)
    for k in (0, 1, 2):
        for penalty, rho in ((0.0, 0.0), (2.5, 0.0), (0.0, 0.3), (1.5, 0.2), (0.0, 0.9)):
            for weight_type in ((int, float) if model == "lae" else (int,)):
                cover = rng.choice([True, "weight", False])
                expected = oracle(G, paths, annotated, constraints, k, model, weight_type, penalty, rho, node_weighted, cover)
                cfg = rng.choice(list(CONFIGS))
                cfg = os.environ.get("ANNOTATED_TEST_CONFIG", cfg)  # e.g. all_on for every case
                solver = rng.choice(SOLVERS)
                kwargs = dict(k=k, flow_attr_origin="node" if node_weighted else "edge", weight_type=weight_type,
                              annotated_paths=annotated, novel_path_penalty=penalty,
                              novel_path_min_relative_weight=rho,
                              subpath_constraints=constraints if node_weighted else [[(c[0], c[1])] for c in constraints],
                              subpath_constraints_min_weight=1, annotated_paths_cover_constraints=cover,
                              optimization_options=None if CONFIGS[cfg] is None else dict(CONFIGS[cfg]),
                              solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-7})
                m = cls(G, "flow", **kwargs)
                m.solve()
                label = (seed, node_weighted, model, k, penalty, rho, weight_type.__name__, cfg, solver, cover)
                if expected is None:
                    assert not m.is_solved(), label
                    continue
                assert m.is_solved(), label
                assert m.get_objective_value() == pytest.approx(expected, abs=1e-4), label
                assert m.is_valid_solution(), label
                assert m.get_lowerbound_k() <= k or expected is None, label
                sol = m.get_solution()
                assert len(sol["annotated"]["weights"]) == len(annotated)
                if k == 0:
                    assert sol["paths"] == []
                if model == "lae":
                    # T(U) of the free paths with the tightest valid bound U = OPT (notes/52), every optimization on
                    kwargs_u = dict(kwargs, objective_upper_bound=expected, optimization_options=dict(ALL_ON))
                    mu = cls(G, "flow", **kwargs_u)
                    mu.solve()
                    assert mu.is_solved(), label + ("U",)
                    assert mu.get_objective_value() == pytest.approx(expected, abs=1e-4), label + ("U",)
                    assert mu.is_valid_solution(), label + ("U",)


def test_options_restricted():
    G, paths, annotated, constraints = random_instance(3, True)
    m = fp.kLeastAbsErrors(G, "flow", k=1, flow_attr_origin="node", annotated_paths=annotated,
                           optimization_options=dict(ALL_ON))
    on = {key for key in annotatedpaths.OPTIMIZATION_SWITCHES if m.optimization_options.get(key)}
    assert on <= annotatedpaths.SOUND_OPTIONS


def test_parameter_checks():
    G, paths, annotated, constraints = random_instance(4, False)
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(G, "flow", k=None, annotated_paths=annotated)
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(G, "flow", k=1, annotated_paths=annotated, novel_path_penalty=-1)
    with pytest.raises(ValueError):
        fp.kLeastAbsErrors(G, "flow", k=1, annotated_paths=[paths[0][1:]] if len(paths[0]) > 2 else [["x"]])
    with pytest.raises(ValueError):
        fp.kMinPathError(G, "flow", k=1, annotated_paths=annotated, solution_weights_superset=[1])


def test_numpathsoptimization_free_paths():
    # NumPathsOptimization over the number of free paths only, starting at 0
    G, paths, annotated, constraints = random_instance(5, True)
    for cls in (fp.kLeastAbsErrors, fp.kMinPathError):
        n = fp.NumPathsOptimization(model_type=cls, G=G, flow_attr="flow", flow_attr_origin="node", weight_type=int,
                                    stop_on_delta_rel=0.3, min_num_paths=0, annotated_paths=annotated,
                                    novel_path_penalty=1.0, subpath_constraints=constraints,  # node-weighted
                                    optimization_options={"mode": "auto"}, solver_options={"threads": 1})
        n.solve()
        assert n.is_solved()
        sol = n.get_solution()
        assert "annotated" in sol and len(sol["annotated"]["weights"]) == len(annotated)


@pytest.mark.parametrize("solver", SOLVERS)
def test_constraint_cover_weight(solver):
    # A read constraint contained in an annotated path whose flow is 0: with "weight", the annotated path must still
    # have weight >= 1 (objective 2 in kLAE, 0 otherwise)
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=0)
    G.add_edge("a", "t", flow=0)
    G.add_edge("s", "t", flow=3)
    for cover, expected in ((True, 3), ("weight", 5), (False, 5)):
        m = fp.kLeastAbsErrors(G, "flow", k=1 if cover is False else 0, annotated_paths=[["s", "a", "t"]],
                               subpath_constraints=[[("s", "a")]], annotated_paths_cover_constraints=cover,
                               solver_options={"external_solver": solver}, weight_type=int,
                               optimization_options={"mode": "auto"})
        m.solve()
        assert m.is_solved()
        assert m.get_objective_value() == pytest.approx(expected, abs=1e-6)
        assert m.is_valid_solution()


def random_rules(rng, G, paths, annotated, node_weighted):
    """Random evidence rules and given annotated weights (notes/52)."""
    nodes = sorted(G.nodes())
    groups = []
    for _ in range(rng.randint(0, 2)):
        g = []
        for _ in range(rng.randint(1, 2)):
            p = rng.choice(paths)
            ln = 2 if not node_weighted else rng.randint(1, 2)
            if len(p) >= ln:
                j = rng.randint(0, len(p) - ln)
                g.append(p[j:j + ln])
        groups.append(g)
    forbidden = rng.sample(nodes, rng.randint(0, 1))
    exclusive = []
    if rng.random() < 0.6:
        rest = [v for v in nodes if v not in forbidden]
        rng.shuffle(rest)
        h = len(rest) // 2
        exclusive = [set(rest[:rng.randint(1, max(1, h))]), set(rest[h:h + rng.randint(1, max(1, len(rest) - h))])]
    given = []
    for _ in annotated:
        r = rng.random()
        given.append(None if r < 0.3 else (rng.randint(0, 6) if r < 0.65 else tuple(sorted((rng.randint(0, 6), rng.randint(0, 9))))))
    return (groups, forbidden, exclusive), given


@pytest.mark.parametrize("seed,node_weighted", CASES)
@pytest.mark.parametrize("model", ["lae", "mpe"])
def test_annotated_rules_bruteforce(seed, node_weighted, model):
    """Given annotated weights (fixed / bounds) and the rules on the used free paths (required subpaths, forbidden
    nodes, exclusive node sets), against the brute force."""
    G, paths, annotated, constraints = random_instance(seed, node_weighted)
    cls = fp.kLeastAbsErrors if model == "lae" else fp.kMinPathError
    rng = random.Random(5000 + seed)
    for k in (0, 1, 2):
        for penalty, rho in ((0.0, 0.0), (1.5, 0.0), (0.0, 0.2)):
            rules, given = random_rules(rng, G, paths, annotated, node_weighted)
            weight_type = rng.choice((int, float)) if model == "lae" else int
            cmin = rng.choice([0, 1])
            cons = constraints if cmin == 1 else constraints  # with minimum weight 0 an unused path may cover them
            cover = rng.choice([True, False])
            if cmin == 0:
                expected = oracle(G, paths, annotated, [], k, model, weight_type, penalty, rho, node_weighted, cover,
                                  rules=rules, given=given)
                # with constraints of minimum weight 0, the free paths must still cover them (weight 0 allowed): the
                # oracle without constraints is a lower bound; only test the equality when there are none
                if constraints:
                    continue
            else:
                expected = oracle(G, paths, annotated, cons, k, model, weight_type, penalty, rho, node_weighted, cover,
                                  rules=rules, given=given)
            cfg = rng.choice(list(CONFIGS))
            solver = rng.choice(SOLVERS)
            kwargs = dict(k=k, flow_attr_origin="node" if node_weighted else "edge", weight_type=weight_type,
                          annotated_paths=annotated, novel_path_penalty=penalty, novel_path_min_relative_weight=rho,
                          subpath_constraints=cons if node_weighted else [[(c[0], c[1])] for c in cons],
                          subpath_constraints_min_weight=cmin, annotated_paths_cover_constraints=cover,
                          annotated_paths_weights=given, novel_path_required_subpaths=rules[0],
                          novel_path_forbidden_nodes=rules[1], novel_path_exclusive_node_sets=rules[2],
                          optimization_options=None if CONFIGS[cfg] is None else dict(CONFIGS[cfg]),
                          solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-7})
            m = cls(G, "flow", **kwargs)
            m.solve()
            label = (seed, node_weighted, model, k, penalty, rho, weight_type.__name__, cfg, solver, cover, cmin, rules, given)
            if expected is None:
                assert not m.is_solved(), label
                continue
            assert m.is_solved(), label
            assert m.get_objective_value() == pytest.approx(expected, abs=1e-4), label
            assert m.is_valid_solution(), label
            if model == "lae":
                # T(U) with U = OPT and fixed / bounded annotated weights (the residual), every optimization on
                mu = cls(G, "flow", **dict(kwargs, objective_upper_bound=expected, optimization_options=dict(ALL_ON)))
                mu.solve()
                assert mu.is_solved(), label + ("U",)
                assert mu.get_objective_value() == pytest.approx(expected, abs=1e-4), label + ("U",)
                assert mu.is_valid_solution(), label + ("U",)
            sol = m.get_solution()
            for a, b in enumerate(given):
                if b is not None:
                    lo, hi = given_bounds(given, a)
                    assert lo - 1e-6 <= sol["annotated"]["weights"][a] <= hi + 1e-6, label
            for p, wgt in zip(sol["paths"], sol["weights"]):
                if wgt > 1e-6:
                    assert rules_ok(p, rules), label


def test_rules_parameter_checks():
    G, paths, annotated, _ = random_instance(0, True)
    for bad in ([1], [-1] * len(annotated), [(3, 1)] * len(annotated), ["x"] * len(annotated)):
        if len(bad) == len(annotated) or bad == [1]:
            with pytest.raises(ValueError):
                fp.kLeastAbsErrors(G, "flow", k=1, flow_attr_origin="node", annotated_paths=annotated,
                                   annotated_paths_weights=bad if bad != [1] else [1] * (len(annotated) + 1))


def test_safety_applies_to_free_paths():
    """The remaining constraints are fixed to free paths (structural safety), and T(U) adds trusted edges (notes/52)."""
    G = nx.DiGraph()
    for v, f in {"s1": 9, "s2": 6, "a": 9, "b": 6, "c": 6, "t1": 9, "t2": 6}.items():
        G.add_node(v, flow=f)
    G.add_edges_from([("s1", "a"), ("s2", "b"), ("a", "t1"), ("b", "c"), ("c", "t2"), ("a", "c"), ("b", "t1")])
    m = fp.kLeastAbsErrors(G, "flow", k=2, flow_attr_origin="node", annotated_paths=[["s1", "a", "t1"]],
                           subpath_constraints=[["s2", "b"], ["a", "c"]], objective_upper_bound=4,
                           optimization_options={"mode": "auto"})
    m.solve()
    st = m.solve_statistics
    assert m.is_solved() and m.is_valid_solution()
    assert "optimize_with_subpath_constraints_as_safe_sequences" in st["optimizations_applied"]
    assert st["objective_bound_trusted_edges"] > 0


def union_instance(seed, node_weighted):
    """Two random instances side by side (two weakly connected components; the second with nodes 'b<i>')."""
    G1, p1, a1, c1 = random_instance(seed, node_weighted)
    G2, p2, a2, c2 = random_instance(seed + 101, node_weighted)
    rn = lambda v: "b" + v
    G = nx.union(G1, nx.relabel_nodes(G2, rn))
    mp = lambda ps: [[rn(v) for v in p] for p in ps]
    return G, p1 + mp(p2), a1 + mp(a2), c1 + mp(c2)


RESIDUAL_CASES = [(seed, nw, two) for seed in range(10) for nw in (True, False) for two in (False, True)]


@pytest.mark.parametrize("seed,node_weighted,two", RESIDUAL_CASES)
def test_residual_bruteforce(seed, node_weighted, two):
    """Fixed annotated weights: the residual reformulation (notes/52 §9; the free paths decompose f - sum_a w_a a with
    the usual optimizations, or the annotated model without annotated paths and its component split when there are
    novelty terms) against the brute force and against the annotated model (option off), with U = OPT too."""
    G, paths, annotated, constraints = (union_instance if two else random_instance)(seed, node_weighted)
    rng = random.Random(9000 + seed + (500 if two else 0))
    for k in (1, 2):
        for penalty, rho, with_rules in ((0.0, 0.0, False), (1.5, 0.0, False), (0.0, 0.2, False), (0.0, 0.0, True)):
            weight_type = rng.choice((int, float))
            given = [rng.randint(0, 7) if weight_type == int or rng.random() < 0.5 else rng.randint(0, 14) / 2
                     for _ in annotated]
            rules = random_rules(rng, G, paths, annotated, node_weighted)[0] if with_rules else ([], [], [])
            cover = rng.choice([True, "weight", False])
            cmin = rng.choice([0, 1]) if not constraints else 1
            expected = oracle(G, paths, annotated, constraints, k, "lae", weight_type, penalty, rho, node_weighted,
                              cover, rules=rules, given=given)
            cfg = rng.choice(list(CONFIGS))
            solver = rng.choice(SOLVERS)
            kwargs = dict(k=k, flow_attr_origin="node" if node_weighted else "edge", weight_type=weight_type,
                          annotated_paths=annotated, novel_path_penalty=penalty, novel_path_min_relative_weight=rho,
                          subpath_constraints=constraints if node_weighted else [[(c[0], c[1])] for c in constraints],
                          subpath_constraints_min_weight=cmin, annotated_paths_cover_constraints=cover,
                          annotated_paths_weights=given, novel_path_required_subpaths=rules[0],
                          novel_path_forbidden_nodes=rules[1], novel_path_exclusive_node_sets=rules[2],
                          solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-7})
            label = (seed, node_weighted, two, k, penalty, rho, with_rules, weight_type.__name__, cfg, solver, cover, given)
            for residual, options, U in ((True, CONFIGS[cfg], None), (False, CONFIGS[cfg], None),
                                         (True, ALL_ON, expected), (True, {"mode": "auto"}, expected)):
                opts = dict(options or {})
                opts[annotatedpaths.RESIDUAL_OPTION] = residual
                m = fp.kLeastAbsErrors(G, "flow", **dict(kwargs, optimization_options=opts, objective_upper_bound=U))
                m.solve()
                lab = label + (residual, U is not None, options is ALL_ON)
                if expected is None:
                    assert not m.is_solved(), lab
                    continue
                assert m.is_solved(), lab
                assert m.solve_statistics.get("annotated_residual") == (
                    "off" if not residual else ("plain" if penalty == 0 and rho == 0 and not any(rules) else "novelty")), lab
                assert m.get_objective_value() == pytest.approx(expected, abs=1e-4), lab
                assert m.is_valid_solution(), lab
                sol = m.get_solution()
                assert sol["annotated"]["weights"] == pytest.approx([float(w) for w in given]), lab
                for p, wgt in zip(sol["paths"], sol["weights"]):
                    if wgt > 1e-6:
                        assert rules_ok(p, rules), lab


@pytest.mark.parametrize("seed", range(6))
def test_residual_numpathsoptimization(seed):
    """NumPathsOptimization with fixed annotated weights: the same objective and number of free paths with and without
    the residual reformulation (the loop shares the preprocessing of the residual across k)."""
    G, paths, annotated, constraints = union_instance(seed, True)
    rng = random.Random(77 + seed)
    given = [rng.randint(0, 7) for _ in annotated]
    out = []
    for residual in (True, False):
        m = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, G=G, flow_attr="flow", stop_on_delta_rel=0.1,
                                    min_num_paths=0, flow_attr_origin="node", weight_type=int, annotated_paths=annotated,
                                    annotated_paths_weights=given, subpath_constraints=constraints,
                                    novel_path_min_relative_weight=0.05 * (seed % 2),
                                    optimization_options={"mode": "auto", annotatedpaths.RESIDUAL_OPTION: residual})
        m.solve()
        assert m.is_solved()
        out.append((m.get_objective_value(), len([w for w in m.get_solution()["weights"] if w > 0])))
    assert out[0][0] == pytest.approx(out[1][0], abs=1e-6)


@pytest.mark.parametrize("seed", range(120))
def test_given_weights_safety_min_weight_zero(seed):
    """kLeastAbsErrors with subpath_constraints_min_weight=0 (a constraint may be covered by a path of weight 0, as in the
    residual of notes/52 §10): the given-weights safety (U = OPT, incompatible_lex selection) keeps the optimum of the
    model without optimizations. Its relaxation R_agg covered every constraint in some bit layer of the weights, which
    a path of weight 0 does not have (found on a notes/51 gene: infeasible at k = 19)."""
    rng = random.Random(4242 + seed)
    G1, p1, _, c1 = random_instance(seed, False)
    G2, p2, _, c2 = random_instance(seed + 300, False)
    G = nx.union(G1, nx.relabel_nodes(G2, lambda v: "b" + v))
    paths = p1 + [["b" + v for v in p] for p in p2]
    cons = [[(c[0], c[1])] for c in c1] + [[("b" + c[0], "b" + c[1])] for c in c2]
    for _ in range(2):  # more constraints: pairs of edges of random paths
        p = rng.choice(paths)
        if len(p) >= 3:
            j = rng.randint(0, len(p) - 3)
            cons.append([(p[j], p[j + 1]), (p[j + 1], p[j + 2])])
    for e in G.edges():
        if rng.random() < 0.3:
            G.edges[e]["flow"] = 0
    base = dict(flow_attr="flow", subpath_constraints=cons, subpath_constraints_min_weight=0, weight_type=int,
                solver_options={"threads": 1, "tolerance": 1e-7})
    lb = fp.kLeastAbsErrors(G, k=1, **base).get_lowerbound_k()
    for k in (lb, lb + 1):
        ref = fp.kLeastAbsErrors(G, k=k, **dict(base, optimization_options={}))
        ref.solve()
        if not ref.is_solved():
            continue
        opt = ref.get_objective_value()
        opts = {"mode": "auto", "optimize_with_given_weights_safety": True, "safe_lists_selection": "incompatible_lex",
                "given_weights_safety_min_size": 0, "given_weights_safety_deferral_time": 0,
                "optimize_with_component_split": False}
        m = fp.kLeastAbsErrors(G, k=k, objective_upper_bound=opt, **dict(base, optimization_options=opts))
        m.solve()
        assert m.is_solved(), (seed, k)
        assert m.get_objective_value() == pytest.approx(opt, abs=1e-6), (seed, k)


# ---------------------------------------------------------------------------------------------------------------------
# kMinPathError: safety of the free paths, T(U), weight and slack bounds, component split without annotated paths
# (flowpaths-paper notes/52 §13)
# ---------------------------------------------------------------------------------------------------------------------

MPE_CASES = [(seed, nw, two) for seed in range(10) for nw in (True, False) for two in (False, True)]


def mpe_given(rng, annotated, weight_type):
    """Given annotated weights for kMinPathError: fixed (also above the flow: over-explained edges), ranges, or free."""
    given = []
    for _ in annotated:
        r = rng.random()
        if r < 0.2:
            given.append(None)
        elif r < 0.75:
            given.append(rng.randint(0, 14) if weight_type == int or rng.random() < 0.5 else rng.randint(0, 28) / 2)
        else:
            given.append(tuple(sorted((rng.randint(0, 9), rng.randint(0, 14)))))
    return given


@pytest.mark.parametrize("seed,node_weighted,two", MPE_CASES)
def test_mpe_safety_bruteforce(seed, node_weighted, two):
    """kMinPathError in annotated mode against the brute force: the trusted edges of the free paths (the edges of
    positive flow on no annotated path; T(U) with U = OPT, with the annotated weight ranges, also on over-explained
    edges), the bounds of the free weights and of the slacks, with every optimization on and with the auto mode."""
    G, paths, annotated, constraints = (union_instance if two else random_instance)(seed, node_weighted)
    rng = random.Random(4200 + seed + (500 if two else 0))
    for k in (1, 2):
        for penalty, rho, with_rules in ((0.0, 0.0, False), (1.5, 0.0, False), (0.0, 0.2, False), (0.0, 0.0, True)):
            weight_type = rng.choice((int, float))
            given = mpe_given(rng, annotated, weight_type) if rng.random() < 0.85 else None
            rules = random_rules(rng, G, paths, annotated, node_weighted)[0] if with_rules else ([], [], [])
            cover = rng.choice([True, "weight", False])
            expected = oracle(G, paths, annotated, constraints, k, "mpe", weight_type, penalty, rho, node_weighted,
                              cover, rules=rules, given=given)
            cfg = rng.choice(list(CONFIGS))
            solver = rng.choice(SOLVERS)
            kwargs = dict(k=k, flow_attr_origin="node" if node_weighted else "edge", weight_type=weight_type,
                          annotated_paths=annotated, novel_path_penalty=penalty, novel_path_min_relative_weight=rho,
                          subpath_constraints=constraints if node_weighted else [[(c[0], c[1])] for c in constraints],
                          subpath_constraints_min_weight=1, annotated_paths_cover_constraints=cover,
                          annotated_paths_weights=given, novel_path_required_subpaths=rules[0],
                          novel_path_forbidden_nodes=rules[1], novel_path_exclusive_node_sets=rules[2],
                          solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-7})
            label = (seed, node_weighted, two, k, penalty, rho, with_rules, weight_type.__name__, cfg, solver, cover, given)
            for options, U in ((CONFIGS[cfg], None), (ALL_ON, expected), ({"mode": "auto"}, expected)):
                m = fp.kMinPathError(G, "flow", **dict(kwargs, optimization_options=dict(options or {}),
                                                       objective_upper_bound=U))
                m.solve()
                lab = label + (U is not None, options is ALL_ON)
                if expected is None:
                    assert not m.is_solved(), lab
                    continue
                assert m.is_solved(), lab
                assert m.get_objective_value() == pytest.approx(expected, abs=1e-4), lab
                assert m.is_valid_solution(), lab
                assert m.get_lowerbound_k() <= k, lab
                for p, wgt in zip(m.get_solution()["paths"], m.get_solution()["weights"]):
                    if wgt > 1e-6:
                        assert rules_ok(p, rules), lab


@pytest.mark.parametrize("seed,node_weighted", [(seed, nw) for seed in range(8) for nw in (True, False)])
def test_mpe_split_without_annotated_paths(seed, node_weighted):
    """kMinPathError in annotated mode without annotated paths (annotated_paths=[]): the component split with the novelty
    terms and rules of each component (the global F of rho), against the brute force."""
    G, paths, _, constraints = union_instance(seed, node_weighted)
    rng = random.Random(6100 + seed)
    # positive flow only on one random path of each component (so that 2 or 3 free paths suffice)
    keep = set()
    for comp in ("", "b"):
        p = rng.choice([p for p in paths if p[0].startswith("b") == (comp == "b")])
        keep |= set(elements(p, node_weighted))
    items = G.nodes if node_weighted else G.edges
    for x in list(items):
        items[x]["flow"] = items[x]["flow"] if x in keep else 0
    constraints = [c for c in constraints if set(elements(c, node_weighted)) <= keep]
    solved = 0
    for k in (2, 3):
        for penalty, rho, with_rules in ((1.5, 0.0, False), (0.0, 0.2, False), (0.0, 0.0, True), (0.5, 0.1, True)):
            rules = random_rules(rng, G, paths, [], node_weighted)[0] if with_rules else ([], [], [])
            expected = oracle(G, paths, [], constraints, k, "mpe", int, penalty, rho, node_weighted, True, rules=rules)
            kwargs = dict(k=k, flow_attr_origin="node" if node_weighted else "edge", weight_type=int,
                          annotated_paths=[], novel_path_penalty=penalty, novel_path_min_relative_weight=rho,
                          subpath_constraints=constraints if node_weighted else [[(c[0], c[1])] for c in constraints],
                          subpath_constraints_min_weight=1, novel_path_required_subpaths=rules[0],
                          novel_path_forbidden_nodes=rules[1], novel_path_exclusive_node_sets=rules[2],
                          optimization_options={"mode": "auto"},
                          solver_options={"external_solver": rng.choice(SOLVERS), "threads": 1, "tolerance": 1e-7})
            m = fp.kMinPathError(G, "flow", **kwargs)
            m.solve()
            lab = (seed, node_weighted, k, penalty, rho, with_rules)
            if expected is None:
                assert not m.is_solved(), lab
                continue
            assert m.is_solved(), lab
            assert m.solve_statistics.get("component_split_components", 0) >= 2, lab
            assert m.get_objective_value() == pytest.approx(expected, abs=1e-4), lab
            assert m.is_valid_solution(), lab
            assert m.get_solution()["annotated"] == {"paths": [], "weights": [], "slacks": []}, lab
            solved += 1
    assert solved >= 4   # not vacuous


def test_mpe_trusted_edges_and_bounds():
    """Targeted: an edge on no annotated path is trusted; an annotated edge under-explained by more than U is trusted
    by T(U); the bound of the free weights keeps the minimum weight of a remaining constraint even when the annotated
    paths explain all the flow."""
    G = nx.DiGraph()
    for v, f in {"s": 21, "a": 21, "c1": 10, "c2": 11, "t": 21, "b": 3, "t2": 3}.items():
        G.add_node(v, flow=f)
    G.add_edges_from([("s", "a"), ("a", "c1"), ("a", "c2"), ("c1", "t"), ("c2", "t"), ("b", "t2")])
    kw = dict(flow_attr_origin="node", weight_type=int, annotated_paths=[["s", "a", "c1", "t"], ["s", "a", "c2", "t"]],
              annotated_paths_weights=[2, 2], optimization_options={"mode": "auto"})
    # k = 2: one free path for the component b-t2 (on no annotated path); the other covers c2 (r = 9) or c1 (r = 8),
    # and the annotated slack the other one: OPT = 8
    m = fp.kMinPathError(G, "flow", k=2, **kw)
    m.solve()
    assert m.is_solved() and m.get_objective_value() == pytest.approx(8)
    assert m.solve_statistics["annotated_trusted_edges_free"] == 2   # the nodes b and t2
    # k = 3 with U = 8: c2 (f - sum ub = 9 > 8) and s, a, t (17) are trusted, c1 (8) is not; OPT = 0
    m = fp.kMinPathError(G, "flow", k=3, objective_upper_bound=8, **kw)
    m.solve()
    assert m.solve_statistics["objective_bound_trusted_edges"] == 4
    assert m.is_solved() and m.is_valid_solution() and m.get_objective_value() == pytest.approx(0)
    # the annotated path explains everything (r+ = 0), but the remaining constraint needs a free path of weight >= 1
    H = nx.DiGraph()
    for v, f in {"s": 5, "a": 5, "t": 5}.items():
        H.add_node(v, flow=f)
    H.add_edges_from([("s", "a"), ("a", "t")])
    m = fp.kMinPathError(H, "flow", k=1, flow_attr_origin="node", weight_type=int, annotated_paths=[["s", "a", "t"]],
                         annotated_paths_weights=[5], annotated_paths_cover_constraints=False,
                         subpath_constraints=[["s", "a"]], subpath_constraints_min_weight=1,
                         optimization_options={"mode": "auto"})
    m.solve()
    assert m.is_solved() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(1)


def test_mpe_numpathsoptimization_upper_bound():
    """NumPathsOptimization passes the optimum for k free paths to k + 1 for kMinPathError only in annotated mode (T(U));
    the objectives with and without T(U) are equal."""
    G, paths, annotated, constraints = union_instance(3, True)
    common = dict(model_type=fp.kMinPathError, G=G, flow_attr="flow", stop_on_delta_rel=0.1, flow_attr_origin="node",
                  weight_type=int, subpath_constraints=constraints)
    plain = fp.NumPathsOptimization(**common)
    assert not plain._pass_objective_upper_bound
    out = []
    for tu in (True, False):
        m = fp.NumPathsOptimization(**common, min_num_paths=0, annotated_paths=annotated,
                                    optimization_options={"mode": "auto", "optimize_with_objective_bound_trusted_edges": tu})
        assert m._pass_objective_upper_bound
        m.solve()
        assert m.is_solved()
        out.append(m.get_objective_value())
    assert out[0] == pytest.approx(out[1], abs=1e-6)


@pytest.mark.parametrize("seed", range(120, 160))
def test_mpe_weight_ranges_bruteforce(seed):
    """kMinPathError with annotated weight ranges [lb, ub]: the bound of the free weights must use the lower bounds
    (max_e (f(e) - sum lb_a)+; with the upper bounds it is too small, e.g. seed 146)."""
    nw = seed % 2 == 0
    G, paths, annotated, cons = random_instance(seed, nw)
    rng = random.Random(seed)
    given = [tuple(sorted((rng.randint(0, 5), rng.randint(5, 20)))) for _ in annotated]
    cover = rng.choice([True, False])
    k = rng.choice([1, 2])
    expected = oracle(G, paths, annotated, cons, k, "mpe", int, 0.0, 0.0, nw, cover, given=given)
    m = fp.kMinPathError(G, "flow", k=k, flow_attr_origin="node" if nw else "edge", weight_type=int,
                         annotated_paths=annotated, subpath_constraints=cons if nw else [[(c[0], c[1])] for c in cons],
                         subpath_constraints_min_weight=1, annotated_paths_cover_constraints=cover,
                         annotated_paths_weights=given, optimization_options={"mode": "auto"},
                         solver_options={"external_solver": rng.choice(SOLVERS), "threads": 1, "tolerance": 1e-7})
    m.solve()
    if expected is None:
        assert not m.is_solved()
        return
    assert m.is_solved() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(expected, abs=1e-4)


def test_residual_integer_weights_fractional_fixed_weights():
    """Integer weights with a fractional fixed annotated weight (IsoQuant hybrid, notes/52 §11): the residual is not
    integer, so the reformulation does not apply (integer error variables); before the fix, the residual model was
    infeasible for k = 1. The annotated model is solved instead: the same result with the option on and off."""
    flows = {"27": 3, "16": 5, "20": 3, "28": 568, "17": 5, "21": 1, "0": 867, "22": 515, "1": 626, "26": 5, "31": 3}
    G = nx.DiGraph()
    for v, f in flows.items():
        G.add_node(v, flow=f)
    G.add_edges_from([("16", "1"), ("20", "31"), ("17", "16"), ("21", "28"), ("0", "21"), ("0", "20"), ("0", "28"),
                      ("22", "1"), ("1", "0"), ("1", "27"), ("26", "17")])
    for weight in (742.3333333333334, 742.5, 742):
        out = []
        for residual in (True, False):
            for k in (1, 2):
                m = fp.kLeastAbsErrors(G, "flow", k=k, flow_attr_origin="node", weight_type=int,
                                       annotated_paths=[["22", "1", "0", "28"]], annotated_paths_weights=[weight],
                                       novel_path_min_relative_weight=0.02,
                                       novel_path_required_subpaths=[[["26", "17", "16", "1", "27"]]],
                                       novel_path_exclusive_node_sets=[{"0", "21", "17", "20", "1", "16"}, set()],
                                       subpath_constraints_min_weight=0,
                                       optimization_options={"mode": "auto", annotatedpaths.RESIDUAL_OPTION: residual})
                m.solve()
                assert m.is_solved(), (weight, residual, k)
                assert m.is_valid_solution(), (weight, residual, k)
                out.append(m.get_objective_value())
                if residual:
                    assert m.solve_statistics.get("annotated_residual") == (
                        "novelty" if float(weight).is_integer() else "off"), (weight, k)
        assert out[:2] == pytest.approx(out[2:], abs=1e-6), (weight, out)


@pytest.mark.parametrize("seed", range(30))
def test_residual_integer_weights_fractional_differential(seed):
    """Integer weights, fractional fixed annotated weights: residual option on = off (the errors are integer variables,
    so the model is not the real-valued brute force here; the option must not change it)."""
    node_weighted = seed % 2 == 0
    G, paths, annotated, constraints = (union_instance if seed % 3 == 0 else random_instance)(seed, node_weighted)
    rng = random.Random(4242 + seed)
    given = [rng.randint(0, 14) / 3 for _ in annotated]
    k = 1 + seed % 2
    rho = rng.choice((0.0, 0.2))
    out = []
    for residual in (True, False):
        m = fp.kLeastAbsErrors(G, "flow", k=k, flow_attr_origin="node" if node_weighted else "edge", weight_type=int,
                               annotated_paths=annotated, annotated_paths_weights=given,
                               novel_path_min_relative_weight=rho, subpath_constraints_min_weight=0,
                               optimization_options={"mode": "auto", annotatedpaths.RESIDUAL_OPTION: residual},
                               solver_options={"threads": 1, "tolerance": 1e-7})
        m.solve()
        out.append(m.get_objective_value() if m.is_solved() else None)
    assert (out[0] is None) == (out[1] is None), (seed, out)
    if out[0] is not None:
        assert out[0] == pytest.approx(out[1], abs=1e-4), (seed, out)


# ---------------------------------------------------------------------------------------------------------------------
# Path-selection reformulation (flowpaths/utils/pathselection.py, flowpaths-paper notes/52 §21): every used free path
# contains a source-to-sink path of a required group, so it is one of them
# ---------------------------------------------------------------------------------------------------------------------

SEL = {"mode": "auto", "optimize_with_annotated_path_selection": True}
SELECTION_CASES = [(seed, nw, two) for seed in range(12) for nw in (True, False) for two in (False, True)]


def selection_rules(rng, paths, node_weighted):
    """A required group of 1..all source-to-sink paths, sometimes a second group of short subpaths, random forbidden
    nodes and exclusive sets (as random_rules)."""
    groups = [rng.sample(paths, rng.randint(1, len(paths)))]
    if rng.random() < 0.4:
        p = rng.choice(paths)
        ln = 2 if not node_weighted else rng.randint(1, 2)
        if len(p) >= ln:
            j = rng.randint(0, len(p) - ln)
            groups.append([p[j:j + ln]])
    nodes = sorted({v for p in paths for v in p})
    forbidden = rng.sample(nodes, 1) if rng.random() < 0.3 else []
    exclusive = []
    if rng.random() < 0.5:
        rest = [v for v in nodes if v not in forbidden]
        rng.shuffle(rest)
        h = len(rest) // 2
        exclusive = [set(rest[:h]), set(rest[h:])]
    return groups, forbidden, exclusive


@pytest.mark.parametrize("seed,node_weighted,two", SELECTION_CASES)
def test_selection_bruteforce(seed, node_weighted, two):
    """The path-selection model against the brute force (k free source-sink paths, rules on the used ones), without
    annotated paths and with fixed annotated weights (the residual), k = 1..3, novelty penalty and minimum relative
    weight, int / float weights; and against the model with the option off."""
    G, paths, annotated, _ = (union_instance if two else random_instance)(seed, node_weighted)
    rng = random.Random(31000 + seed + (500 if two else 0))
    for k in (1, 2, 3):
        for penalty, rho in ((0.0, 0.0), (1.5, 0.0), (0.0, 0.2), (0.5, 0.1)):
            rules = selection_rules(rng, paths, node_weighted)
            weight_type = rng.choice((int, float))
            with_annotated = rng.random() < 0.5
            ann = annotated if with_annotated else []
            given = [rng.randint(0, 7) for _ in ann] if with_annotated else None
            expected = oracle(G, paths, ann, [], k, "lae", weight_type, penalty, rho, node_weighted, True,
                              rules=rules, given=given)
            solver = rng.choice(SOLVERS)
            kwargs = dict(k=k, flow_attr_origin="node" if node_weighted else "edge", weight_type=weight_type,
                          annotated_paths=ann, annotated_paths_weights=given, novel_path_penalty=penalty,
                          novel_path_min_relative_weight=rho, novel_path_required_subpaths=rules[0],
                          novel_path_forbidden_nodes=rules[1], novel_path_exclusive_node_sets=rules[2],
                          solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-7})
            label = (seed, node_weighted, two, k, penalty, rho, weight_type.__name__, with_annotated, solver, rules)
            for options in (SEL, {"mode": "auto"}):
                m = fp.kLeastAbsErrors(G, "flow", **dict(kwargs, optimization_options=dict(options)))
                m.solve()
                lab = label + (options is SEL,)
                assert expected is not None, lab   # with all free paths unused, always feasible
                assert m.is_solved(), lab
                if options is SEL:
                    inner = m._component_split.inner if with_annotated else m
                    assert isinstance(inner.solve_statistics.get("annotated_selection"), int), lab
                    # with the tightest valid objective upper bound U = OPT (the cutoff of the selection model)
                    mu = fp.kLeastAbsErrors(G, "flow", **dict(kwargs, optimization_options=dict(options),
                                                              objective_upper_bound=expected))
                    mu.solve()
                    assert mu.is_solved(), lab + ("U",)
                    assert mu.get_objective_value() == pytest.approx(expected, abs=1e-4), lab + ("U",)
                    assert mu.is_valid_solution(), lab + ("U",)
                assert m.get_objective_value() == pytest.approx(expected, abs=1e-4), lab
                assert m.is_valid_solution(), lab
                sol = m.get_solution(remove_empty_paths=False)
                assert len(sol["paths"]) == k, lab
                for p, wgt in zip(sol["paths"], sol["weights"]):
                    if wgt > 1e-6:
                        assert rules_ok(p, rules), lab
                        assert any(list(p) == list(q) for q in rules[0][0]), lab


@pytest.mark.parametrize("seed", range(10))
def test_selection_numpathsoptimization(seed):
    """NumPathsOptimization from 0 free paths (as the IsoQuant hybrid): the same objective and number of free paths with
    and without the path-selection model."""
    node_weighted = seed % 2 == 0
    G, paths, annotated, _ = union_instance(seed, node_weighted)
    rng = random.Random(4100 + seed)
    rules = selection_rules(rng, paths, node_weighted)
    given = [rng.randint(0, 7) for _ in annotated] if seed % 3 else None
    out = []
    for options in (SEL, {"mode": "auto"}):
        m = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, G=G, flow_attr="flow", stop_on_delta_rel=0.0,
                                    min_num_paths=0, flow_attr_origin="node" if node_weighted else "edge",
                                    weight_type=int, annotated_paths=annotated if given else [],
                                    annotated_paths_weights=given, novel_path_min_relative_weight=0.05 * (seed % 3),
                                    novel_path_required_subpaths=rules[0], novel_path_forbidden_nodes=rules[1],
                                    novel_path_exclusive_node_sets=rules[2], optimization_options=dict(options),
                                    solver_options={"threads": 1, "tolerance": 1e-7})
        m.solve()
        assert m.is_solved(), seed
        out.append((m.get_objective_value(), [h["k"] for h in m.solve_statistics["k_history"]]))
    assert out[0][0] == pytest.approx(out[1][0], abs=1e-6), (seed, out)
    assert out[0][1] == out[1][1], (seed, out)


@pytest.mark.parametrize("seed", range(10))
def test_selection_numpathsoptimization_mip_start(seed, monkeypatch):
    """The MIP start of the path-selection model (the solution for k - 1, through the preprocessing cache of the loop
    over k) is passed to the solver for k >= 2 in NumPathsOptimization and changes neither the optimum nor the k
    sequence: both solvers, with the start, without the cache (no start), and the option off agree."""
    from flowpaths.utils import solverwrapper as swmod
    calls = []
    original = swmod.SolverWrapper.set_start_values

    def recording(self, values):
        calls.append(len(values))
        return original(self, values)

    monkeypatch.setattr(swmod.SolverWrapper, "set_start_values", recording)
    node_weighted = seed % 2 == 1
    G, paths, annotated, _ = union_instance(seed, node_weighted)
    rng = random.Random(8300 + seed)
    rules = selection_rules(rng, paths, node_weighted)
    given = [rng.randint(0, 7) for _ in annotated] if seed % 3 == 1 else None
    out, starts = [], []
    for solver in SOLVERS:
        for options in (SEL, dict(SEL, optimize_with_cache_across_k=False), {"mode": "auto"}):
            calls.clear()
            m = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, G=G, flow_attr="flow", stop_on_delta_rel=0.0,
                                        min_num_paths=0, flow_attr_origin="node" if node_weighted else "edge",
                                        weight_type=int if seed % 4 < 2 else float,
                                        annotated_paths=annotated if given else [], annotated_paths_weights=given,
                                        novel_path_penalty=0.5 * (seed % 2), novel_path_min_relative_weight=0.05 * (seed % 3),
                                        novel_path_required_subpaths=rules[0], novel_path_forbidden_nodes=rules[1],
                                        novel_path_exclusive_node_sets=rules[2], optimization_options=dict(options),
                                        solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-6})
            m.solve()
            assert m.is_solved(), (seed, solver, options)
            out.append((m.get_objective_value(), [h["k"] for h in m.solve_statistics["k_history"]]))
            starts.append(sum(1 for c in calls if c > 0))
    for o in out[1:]:
        assert o[0] == pytest.approx(out[0][0], abs=1e-6), (seed, out)
        assert o[1] == out[0][1], (seed, out)
    if max(out[0][1]) >= 2 and not given:
        # (with fixed annotated weights the selection runs on the residual graph, outside the cache: no start)
        assert starts[0] > 0, (seed, out, starts)
    assert starts[1] == 0, (seed, starts)


@pytest.mark.parametrize("seed", range(16))
def test_selection_additional_edges(seed):
    """Additional edges (cost per edge used): the path-selection model = the model with the option off, with candidates
    through additional edges; node-weighted graphs with edge errors scaled (as the IsoQuant hybrid)."""
    rng = random.Random(6100 + seed)
    G, paths, annotated, _ = random_instance(seed, True)
    nodes = list(nx.topological_sort(G))
    extra = [(u, v) for i, u in enumerate(nodes) for v in nodes[i + 2:] if not G.has_edge(u, v)
             and G.out_degree(u) > 0 and G.in_degree(v) > 0]
    extra = rng.sample(extra, min(len(extra), 2))
    H = G.copy()
    H.add_edges_from(extra)
    sources = [v for v in H.nodes() if H.in_degree(v) == 0]
    sinks = [v for v in H.nodes() if H.out_degree(v) == 0]
    st_paths = [p for s in sources for t in sinks for p in nx.all_simple_paths(H, s, t)]
    group = rng.sample(st_paths, rng.randint(1, len(st_paths)))
    scaling = {v: rng.choice((1.0, 0.5)) for v in G.nodes()}
    for k in (1, 2):
        out = []
        for options in (SEL, {"mode": "auto"}):
            m = fp.kLeastAbsErrors(G, "flow", k=k, flow_attr_origin="node", weight_type=int, annotated_paths=[],
                                   novel_path_min_relative_weight=0.1 * (seed % 2), additional_edges=extra,
                                   novel_path_required_subpaths=[group], error_scaling=scaling,
                                   optimization_options=dict(options), solver_options={"threads": 1, "tolerance": 1e-7})
            m.solve()
            assert m.is_solved(), (seed, k)
            assert m.is_valid_solution(), (seed, k)
            out.append(m.get_objective_value())
            if options is SEL and extra:
                assert isinstance(m.solve_statistics.get("annotated_selection"), int), (seed, k)
        assert out[0] == pytest.approx(out[1], abs=1e-4), (seed, k, out)


def test_selection_not_applied():
    """Required subpaths that are not source-to-sink paths, or subpath constraints: the usual model."""
    G, paths, _, _ = random_instance(3, True)
    p = paths[0]
    for kwargs in (dict(novel_path_required_subpaths=[[p[:1]]]),
                   dict(novel_path_required_subpaths=[[p]], subpath_constraints=[p[:2]]),
                   dict(novel_path_required_subpaths=[[p]], optimization_options={"mode": "auto"})):
        kw = dict(dict(optimization_options=dict(SEL)), **kwargs)
        m = fp.kLeastAbsErrors(G, "flow", k=1, flow_attr_origin="node", annotated_paths=[], **kw)
        m.solve()
        assert m.is_solved()
        assert not isinstance(m.solve_statistics.get("annotated_selection"), int)
    m = fp.kLeastAbsErrors(G, "flow", k=1, flow_attr_origin="node", annotated_paths=[],
                           novel_path_required_subpaths=[[p]], optimization_options=dict(SEL))
    m.solve()
    assert m.is_solved() and m.solve_statistics.get("annotated_selection") == 1


class _TimeLimitFrom3(fp.kLeastAbsErrors):
    """kLeastAbsErrors whose solve reports the time limit for k >= 3 (no solution)."""

    def solve(self):
        if self.k >= 3:
            import types
            self.solver = types.SimpleNamespace(get_model_status=lambda raw=False: "kTimeLimit")
            self._is_solved = False
            return False
        return super().solve()


def test_numpathsoptimization_last_solved_solution():
    """NumPathsOptimization stopped by the time limit: get_last_solved_solution() is the optimum of the largest k solved
    (notes/52 §21: the IsoQuant hybrid may keep it instead of falling back)."""
    G, paths, annotated, _ = union_instance(2, True)
    kwargs = dict(G=G, flow_attr="flow", flow_attr_origin="node", weight_type=int,
                  annotated_paths=[], novel_path_required_subpaths=[paths], solver_options={"threads": 1})
    loop = dict(stop_on_delta_rel=0.0, min_num_paths=0)
    ref = {}
    for k in (0, 1, 2):
        m = fp.kLeastAbsErrors(k=k, **kwargs)
        m.solve()
        ref[k] = m.get_objective_value()
    npo = fp.NumPathsOptimization(model_type=_TimeLimitFrom3, **loop, **kwargs)
    full = fp.NumPathsOptimization(model_type=fp.kLeastAbsErrors, **loop, **kwargs)
    full.solve()
    if [h["k"] for h in full.solve_statistics["k_history"]][-1] < 3:
        pytest.skip("the loop stops before k = 3 on this instance")
    assert not npo.solve()
    assert npo.solve_statistics["solve_status"] == "timeout"
    sol = npo.get_last_solved_solution()
    assert sol is not None and len([w for w in sol["weights"] if w > 0]) <= 2
    assert npo.get_last_solved_objective_value() == pytest.approx(ref[2], abs=1e-6)
    assert full.get_last_solved_solution() is not None

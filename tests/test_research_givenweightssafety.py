"""
Soundness tests for the experimental `flowpaths.research.GivenWeightsSafety` (branch
research/given-weights-safety).

- (iv) the excess-flow avoidance claim, by brute force over all unit-path decompositions;
- R_agg safety computed by the module == R_agg safety by brute force over all class flows (tiny DAGs);
- every reported safe path lies inside a positive-weight path of *every* optimal X-solution, by brute force
  over all X-solutions (tiny DAGs), with and without subpath constraints;
- (i)-(iii) on toys and real graphs, through the flowpaths models: X with the fixings has the same optimum
  as plain X, and every safe path lies in a positive-weight path of the plain optimal solution;
- R-safe paths are contained in the maximal X-safe paths (btad640 run directly on X).

HiGHS is used with its default thread count (HiGHS fails if one process mixes thread counts).
"""

import gzip
import itertools
import os
import random
from collections import Counter, defaultdict

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.research import (
    GivenWeightsSafety,
    XSafetyReferenceLAE,
    enforce_positive_weight_subpath_coverage,
    is_subpath,
    lae_objective,
    path_excess,
)
from flowpaths.research.givenweightssafety import _maximal_paths, nodes_to_edges
from flowpaths.utils import safetyflowdecomp as sfd

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = os.path.join(HERE, "..", "benchmarks", "datasets", "esa2025")
RAW = os.path.join(DATASETS, "Mouse.PacBio_reads_5_perwidth.grp.gz")
CORRECTED = os.path.join(DATASETS, "Mouse.PacBio_reads_5_perwidth.flow_corrected.grp.gz")


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------

def random_st_dag(rng, n_inner, p):
    """Random DAG with a unique source 's' and sink 't' (every node on some s-t path)."""
    order = ["s"] + [f"v{i}" for i in range(n_inner)] + ["t"]
    G = nx.DiGraph()
    G.add_nodes_from(order)
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            if (i, j) != (0, len(order) - 1) and rng.random() < p:
                G.add_edge(order[i], order[j])
    for i in range(1, len(order) - 1):  # make every inner node reachable and co-reachable
        if G.in_degree(order[i]) == 0:
            G.add_edge(order[rng.randrange(0, i)], order[i])
        if G.out_degree(order[i]) == 0:
            G.add_edge(order[i], order[rng.randrange(i + 1, len(order))])
    if G.has_edge("s", "t"):
        G.remove_edge("s", "t")
    keep = nx.descendants(G, "s") & nx.ancestors(G, "t")
    G.remove_nodes_from([v for v in list(G.nodes()) if v not in keep | {"s", "t"}])
    return G


def st_paths(G):
    return [tuple(nodes_to_edges(p)) for p in nx.all_simple_paths(G, "s", "t")]


def all_subpaths(paths):
    out = set()
    for P in paths:
        for i in range(len(P)):
            for j in range(i + 1, len(P) + 1):
                out.add(P[i:j])
    return out


def flow_of(multiset_paths):
    y = Counter()
    for P in multiset_paths:
        for e in P:
            y[e] += 1
    return y


def load(path):
    graphs = []
    with gzip.open(path, "rt") as fh:
        lines = fh.readlines()
    i = 0
    while i < len(lines):
        while i < len(lines) and not lines[i].lstrip().startswith("#"):
            i += 1
        if i >= len(lines):
            break
        start = i
        while i < len(lines) and lines[i].lstrip().startswith("#"):
            i += 1
        j = i
        while j < len(lines) and not lines[j].lstrip().startswith("#"):
            j += 1
        graphs.append(fp.graphutils.read_graph(lines[start:j]))
        i = j
    return graphs


def real_graphs(path, ids):
    if not os.path.exists(path):
        pytest.skip(f"dataset {path} not available")
    return {G.graph["id"]: G for G in load(path) if G.graph["id"] in ids}


def contained_in_positive_path(P, paths_nodes, weights):
    return any(w > 0 and is_subpath(P, nodes_to_edges(Q)) for Q, w in zip(paths_nodes, weights))


def random_integer_flow_graph(rng, n_inner=4, p=0.45, k=3, t=7):
    """A random DAG with an integer flow that is a superposition of <= k random weighted s-t paths."""
    while True:
        G = random_st_dag(rng, n_inner, p)
        paths = st_paths(G)
        if 2 <= len(paths) <= 7 and G.number_of_edges() <= 12:
            break
    flow = Counter()
    for _ in range(rng.randint(1, k)):
        P = rng.choice(paths)
        w = rng.randint(1, t)
        for e in P:
            flow[e] += w
    for e in G.edges():
        G.edges[e]["flow"] = flow.get(e, 0)
    return G, paths


# --------------------------------------------------------------------------------------------------
# (iv) the excess-flow avoidance claim
# --------------------------------------------------------------------------------------------------

def decompositions(y, paths):
    """All multisets of s-t paths (from `paths`) whose superposition is exactly y."""
    y = {e: v for e, v in y.items() if v > 0}
    out = []

    def rec(i, rem, chosen):
        if all(v == 0 for v in rem.values()):
            out.append(list(chosen))
            return
        if i == len(paths):
            return
        P = paths[i]
        m = min(rem.get(e, 0) for e in P)
        for mult in range(m, -1, -1):
            if mult:
                for e in P:
                    rem[e] -= mult
            rec(i + 1, rem, chosen + [P] * mult)
            if mult:
                for e in P:
                    rem[e] += mult

    rec(0, dict(y), [])
    return out


@pytest.mark.parametrize("seed", range(40))
def test_excess_avoidance_claim_bruteforce(seed):
    rng = random.Random(1000 + seed)
    G = random_st_dag(rng, rng.randint(2, 5), 0.5)
    paths = st_paths(G)
    if not paths:
        return
    units = [rng.choice(paths) for _ in range(rng.randint(1, 5))]
    y = flow_of(units)
    decs = decompositions(y, paths)
    assert decs, "the flow must have at least one decomposition"
    for P in all_subpaths(paths):
        counts = [sum(1 for Q in d if is_subpath(P, Q)) for d in decs]
        ex = path_excess(list(P), dict(y))
        # some decomposition avoids P  <=>  excess(P) <= 0
        assert (min(counts) == 0) == (ex <= 0), (P, ex, counts)
        # and in fact the minimum number of paths containing P is max(0, excess)
        assert min(counts) == max(0, ex), (P, ex, counts)


# --------------------------------------------------------------------------------------------------
# brute force R_agg safety and X safety on tiny instances
# --------------------------------------------------------------------------------------------------

def brute_force_R_safe(G, paths, k, L, model, f, U, constraints):
    """Maximal R_agg-safe paths by enumerating all class flows (multisets of <= k unit paths per class)."""
    per_class = []
    for size in range(k + 1):
        per_class += list(itertools.combinations_with_replacement(range(len(paths)), size))
    edges = list(G.edges())
    ys = set()
    for combo in itertools.product(per_class, repeat=L):
        Y = [flow_of([paths[i] for i in c]) for c in combo]
        phi = {e: sum((2 ** j) * Y[j][e] for j in range(L)) for e in edges}
        if model == "fd":
            if any(phi[e] != f[e] for e in edges):
                continue
        else:
            if sum(abs(f[e] - phi[e]) for e in edges) > U + 1e-9:
                continue
        if any(not any(all(Y[j][e] >= 1 for e in R) for j in range(L)) for R in constraints):
            continue
        ys.add(tuple(tuple(Y[j][e] for e in edges) for j in range(L)))
    assert ys, "R_agg must be feasible"
    cands = all_subpaths(paths)
    safe = []
    for P in cands:
        ok = True
        for Yt in ys:
            Yd = [dict(zip(edges, Yt[j])) for j in range(L)]
            if all(path_excess(list(P), Yd[j]) <= 0 for j in range(L)):
                ok = False
                break
        if ok:
            safe.append(P)
    return _maximal_paths(safe), len(ys)


def brute_force_X_optima(G, paths, k, t, model, constraints):
    """All optimal X-solutions (multisets of <= k positive (path, weight) pairs); constraints need a positive cover."""
    edges = list(G.edges())
    f = {e: G.edges[e]["flow"] for e in edges}
    pairs = [(P, w) for P in paths for w in range(1, t + 1)]
    best, optima = None, []
    sizes = range(1, k + 1)
    for size in sizes:
        for combo in itertools.combinations_with_replacement(range(len(pairs)), size):
            sol = [pairs[i] for i in combo]
            phi = Counter()
            for P, w in sol:
                for e in P:
                    phi[e] += w
            if model == "fd":
                if any(phi[e] != f[e] for e in edges):
                    continue
                obj = 0
            else:
                obj = sum(abs(f[e] - phi[e]) for e in edges)
            if any(not any(GivenWeightsSafety._sequence_in_path(R, P) for P, _w in sol) for R in constraints):
                continue
            if best is None or obj < best - 1e-9:
                best, optima = obj, [sol]
            elif abs(obj - best) <= 1e-9:
                optima.append(sol)
    return best, optima


def _toy_instances(model, with_constraints):
    rng = random.Random(7 if model == "lae" else 11)
    out = []
    while len(out) < 6:
        G, paths = random_integer_flow_graph(rng, n_inner=rng.randint(2, 4), p=0.5, k=2, t=3)
        if model == "lae":  # perturb the flow so that it is not an exact superposition
            for e in G.edges():
                G.edges[e]["flow"] = max(0, G.edges[e]["flow"] + rng.choice([-1, 0, 0, 1]))
        if max(G.edges[e]["flow"] for e in G.edges()) == 0:
            continue
        constraints = []
        if with_constraints:
            P = rng.choice(paths)
            i = rng.randrange(len(P))
            constraints = [list(P[i:i + 2])]
        out.append((G, paths, constraints))
    return out


@pytest.mark.parametrize("model", ["lae", "fd"])
@pytest.mark.parametrize("with_constraints", [False, True])
def test_bruteforce_R_and_X_safety_on_toys(model, with_constraints):
    k = 2
    for G, paths, constraints in _toy_instances(model, with_constraints):
        t = max(G.edges[e]["flow"] for e in G.edges())
        if model == "fd" and t == 0:
            continue
        opt, optima = brute_force_X_optima(G, paths, k, max(1, t), model, constraints)
        if opt is None:  # FD instance with no k-decomposition satisfying the constraints
            continue
        U = opt if model == "lae" else None
        gws = GivenWeightsSafety(G, "flow", k=k, model=model, U=U, subpath_constraints=constraints, time_budget=60)
        safe = gws.compute()
        assert not gws.stats["timed_out"]
        # soundness w.r.t. X: every safe path is in a positive-weight path of every optimal X-solution
        for sol in optima:
            for P in safe:
                assert any(is_subpath(P, Q) for Q, _w in sol), (P, sol)
        # completeness w.r.t. R_agg: the module finds exactly the maximal R_agg-safe paths
        f = {e: G.edges[e]["flow"] for e in G.edges()}
        L = gws.L
        if L <= 3:
            R_safe, _ = brute_force_R_safe(G, paths, k, L, model, f, opt if model == "lae" else 0, constraints)
            constraint_blocks = [tuple(R) for R in constraints]
            expected = _maximal_paths(list(R_safe) + constraint_blocks)
            assert sorted(map(tuple, safe)) == sorted(expected), (safe, expected)


def _crossing_instances(model, n, seed):
    """Harder toys: series of 'bubbles' (paths can recombine), flow from 3 weighted paths, k = MFD (fd) or 3 (lae)."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        G = nx.DiGraph()
        layers = [["s"]] + [[f"x{i}_{j}" for j in range(rng.randint(1, 3))] for i in range(rng.randint(2, 3))] + [["t"]]
        for A, B in zip(layers, layers[1:]):
            for u in A:
                for v in B:
                    if rng.random() < 0.7 or len(B) == 1 or len(A) == 1:
                        G.add_edge(u, v)
        if not nx.has_path(G, "s", "t"):
            continue
        keep = nx.descendants(G, "s") & nx.ancestors(G, "t")
        G.remove_nodes_from([v for v in list(G.nodes()) if v not in keep | {"s", "t"}])
        paths = st_paths(G)
        if not (3 <= len(paths) <= 8):
            continue
        flow = Counter()
        for _ in range(3):
            P = rng.choice(paths)
            w = rng.randint(1, 3)
            for e in P:
                flow[e] += w
        for e in G.edges():
            G.edges[e]["flow"] = flow.get(e, 0)
            if model == "lae":
                G.edges[e]["flow"] = max(0, G.edges[e]["flow"] + rng.choice([-1, 0, 0, 1]))
        if any(G.edges[e]["flow"] == 0 for e in G.edges()) and model == "fd":
            G.remove_edges_from([e for e in list(G.edges()) if G.edges[e]["flow"] == 0])
            G.remove_nodes_from([v for v in list(G.nodes()) if G.degree(v) == 0])
            if not nx.has_path(G, "s", "t") or any(G.in_degree(v) == 0 and v != "s" for v in G) \
                    or any(G.out_degree(v) == 0 and v != "t" for v in G):
                continue
            paths = st_paths(G)
        out.append((G, paths))
    return out


@pytest.mark.parametrize("model", ["lae", "fd"])
def test_bruteforce_X_safety_crossing_toys(model):
    """Every safe path lies in a positive-weight path of every optimal X-solution (harder toys, k up to 3)."""
    n_nontrivial = 0
    for G, paths in _crossing_instances(model, 6, 21 if model == "lae" else 22):
        t = max(G.edges[e]["flow"] for e in G.edges())
        if model == "fd":
            k = None
            for kk in range(1, 4):
                opt, optima = brute_force_X_optima(G, paths, kk, t, "fd", [])
                if opt is not None:
                    k = kk
                    break
            if k is None:
                continue
            gws = GivenWeightsSafety(G, "flow", k=k, model="fd", time_budget=60)
        else:
            k = 3
            opt, optima = brute_force_X_optima(G, paths, k, t, "lae", [])
            gws = GivenWeightsSafety(G, "flow", k=k, model="lae", time_budget=60)
        safe = gws.compute()
        assert not gws.stats["timed_out"]
        for sol in optima:
            for P in safe:
                assert any(is_subpath(P, Q) for Q, _w in sol), (P, sol)
        if gws.stats["ilp_calls"] > 0 and gws.stats["safe_paths_total_length"] > gws.stats["precheck_total_length"]:
            n_nontrivial += 1
    if model == "lae":  # for exact FD these random toys are usually settled by FD-safety alone
        assert n_nontrivial >= 1, "no instance exercised the group tests beyond the pre-checks"


def test_fd_rsafety_beats_fd_safety_on_crossing():
    """a->c (1), b->c (2), c->d (1), c->e (2): with k = 2 the only FD is a-c-d (1), b-c-e (2).
    FD-safety misses a-c-d; R_agg finds it, because rerouting needs 3 units of weight 1 (> k)."""
    G = nx.DiGraph()
    for u, v, f in [("a", "c", 1), ("b", "c", 2), ("c", "d", 1), ("c", "e", 2)]:
        G.add_edge(u, v, flow=f)
    fd_safe = [tuple(P) for P in sfd.compute_flow_decomp_safe_paths(G, "flow")]
    assert (("a", "c"), ("c", "d")) not in fd_safe
    safe2 = [tuple(P) for P in GivenWeightsSafety(G, "flow", k=2, model="fd").compute()]
    assert (("a", "c"), ("c", "d")) in safe2
    safe3 = [tuple(P) for P in GivenWeightsSafety(G, "flow", k=3, model="fd").compute()]
    assert (("a", "c"), ("c", "d")) not in safe3  # with 3 paths, a-c-e, b-c-d, b-c-e is also an FD


def test_x_reference_matches_bruteforce_on_toys():
    """XSafetyReferenceLAE (btad640 on kLAE's ILP) returns exactly the maximal X-safe paths (brute force)."""
    for G, paths, constraints in _toy_instances("lae", False)[:4]:
        t = max(G.edges[e]["flow"] for e in G.edges())
        opt, optima = brute_force_X_optima(G, paths, 2, t, "lae", [])
        cands = all_subpaths([P for P, _w in optima[0]])
        expected = _maximal_paths([P for P in cands if all(any(is_subpath(P, Q) for Q, _w in sol) for sol in optima)])
        sol0 = optima[0]
        ref = XSafetyReferenceLAE(G, "flow", 2, opt, [[e[0] for e in P] + [P[-1][1]] for P, _w in sol0],
                                  [w for _P, w in sol0], time_budget=60)
        got = ref.compute()
        assert not ref.stats["timed_out"]
        assert sorted(map(tuple, got)) == sorted(expected), (got, expected)


def test_bruteforce_lae_with_heuristic_U():
    """U = None (heuristic upper bound) is sound too: safe paths lie in every optimal X-solution."""
    rng = random.Random(5)
    done = 0
    while done < 8:
        G, paths = random_integer_flow_graph(rng, n_inner=rng.randint(2, 4), p=0.5, k=3, t=4)
        for e in G.edges():
            G.edges[e]["flow"] = max(0, G.edges[e]["flow"] + rng.choice([-2, -1, 0, 1, 2]))
        if max(G.edges[e]["flow"] for e in G.edges()) == 0:
            continue
        k = 2
        t = max(G.edges[e]["flow"] for e in G.edges())
        opt, optima = brute_force_X_optima(G, paths, k, t, "lae", [])
        gws = GivenWeightsSafety(G, "flow", k=k, model="lae", time_budget=60)
        safe = gws.compute()
        assert gws.stats["U"] >= opt - 1e-9
        for sol in optima:
            for P in safe:
                assert any(is_subpath(P, Q) for Q, _w in sol)
        done += 1


def test_group_test_modes_agree():
    rng = random.Random(3)
    for _ in range(5):
        G, paths = random_integer_flow_graph(rng, n_inner=4, p=0.5, k=3, t=5)
        res = []
        for mode in ["first", "max"]:
            gws = GivenWeightsSafety(G, "flow", k=3, model="fd", group_test=mode, time_budget=60,
                                     optimization_options={"use_prechecks": False, "use_solution_pool": False})
            res.append(sorted(map(tuple, gws.compute())))
        assert res[0] == res[1]


def test_prechecks_and_pool_do_not_change_the_result():
    rng = random.Random(4)
    for _ in range(5):
        G, paths = random_integer_flow_graph(rng, n_inner=4, p=0.5, k=3, t=5)
        for e in G.edges():
            G.edges[e]["flow"] = max(0, G.edges[e]["flow"] + rng.choice([-1, 0, 1]))
        res = []
        for opts in [{}, {"use_prechecks": False, "use_solution_pool": False}]:
            gws = GivenWeightsSafety(G, "flow", k=3, model="lae", time_budget=60, optimization_options=opts)
            res.append(sorted(map(tuple, gws.compute())))
        assert res[0] == res[1]


# --------------------------------------------------------------------------------------------------
# the zero-weight coverage workaround and input checks
# --------------------------------------------------------------------------------------------------

def test_positive_weight_coverage_workaround():
    """On main, a zero-weight path could cover a subpath constraint (bug E6); the workaround forbids it. With E6 fixed,
    the plain model already forbids it, and the workaround is redundant."""
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=10)
    G.add_edge("b", "d", flow=10)
    G.add_edge("a", "c", flow=0)
    G.add_edge("c", "d", flow=0)
    constraints = [[("a", "c")]]
    opts = {"optimize_with_symmetry_breaking_lexicographic_paths": False}
    plain = fp.kLeastAbsErrors(G, "flow", k=2, weight_type=int, subpath_constraints=constraints,
                               optimization_options=dict(opts))
    plain.solve()
    assert plain.get_objective_value() == 2  # E6 fixed: the path covering the constraint has weight >= 1
    fixed = fp.kLeastAbsErrors(G, "flow", k=2, weight_type=int, subpath_constraints=constraints,
                               optimization_options=dict(opts))
    assert enforce_positive_weight_subpath_coverage(fixed) > 0
    fixed.solve()
    assert fixed.get_objective_value() == 2  # weight >= 1 on a->c->d
    # the greedy heuristic cannot cover a constraint on zero-flow edges, so U must be given (U = OPT here)
    gws = GivenWeightsSafety(G, "flow", k=2, model="lae", U=2, subpath_constraints=constraints)
    safe = gws.compute()
    sol = fixed.get_solution()
    for P in safe:
        assert contained_in_positive_path(P, sol["paths"], sol["weights"])
    assert any(is_subpath([("a", "c")], P) for P in safe)


def test_heuristic_U_needs_constraint_cover():
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=10)
    G.add_edge("b", "d", flow=10)
    G.add_edge("a", "c", flow=5)
    G.add_edge("c", "d", flow=5)
    with pytest.raises(ValueError):
        GivenWeightsSafety(G, "flow", k=1, model="lae", subpath_constraints=[[("a", "c")]]).compute()
    # with a valid U given it works (OPT = 20: the single path a-c-d with weight 5)
    gws = GivenWeightsSafety(G, "flow", k=1, model="lae", U=20, subpath_constraints=[[("a", "c")]])
    safe = gws.compute()
    assert any(is_subpath([("a", "c")], P) for P in safe)


def test_input_checks():
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1.5)
    with pytest.raises(ValueError):
        GivenWeightsSafety(G, "flow", k=1, model="fd")
    with pytest.raises(ValueError):
        GivenWeightsSafety(G, "flow", k=1, model="mpe")
    C = nx.DiGraph()
    C.add_edge("a", "b", flow=1)
    C.add_edge("b", "a", flow=1)
    with pytest.raises(ValueError):
        GivenWeightsSafety(C, "flow", k=1)


def test_fd_handover_merges_flow_safe_paths():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 7), ("s", "b", 5), ("a", "c", 4), ("a", "d", 3), ("b", "c", 2), ("b", "d", 3),
                    ("c", "t", 6), ("d", "t", 6)]:
        G.add_edge(u, v, flow=f)
    gws = GivenWeightsSafety(G, "flow", k=4, model="fd")
    opts = gws.get_optimization_options()
    assert opts["optimize_with_flow_safe_paths"] is False
    fd_safe = sfd.compute_flow_decomp_safe_paths(G, "flow")
    for P in fd_safe:
        assert any(is_subpath(P, Q) for Q in opts["external_safe_paths"])
    m = gws.get_x_model()
    m.solve()
    assert m.is_solved() and m.is_valid_solution()


# --------------------------------------------------------------------------------------------------
# (i)-(iii) through the flowpaths models, on real graphs
# --------------------------------------------------------------------------------------------------

LAE_IDS = ["Graph 20", "Graph 22", "Graph 30", "Graph 48", "Graph 182"]
FD_IDS = ["Graph 7", "Graph 22", "Graph 30", "Graph 100", "Graph 126"]


def _check_handover(gws, plain_model):
    plain_model.solve()
    assert plain_model.is_solved()
    safe = gws.compute()
    assert len(safe) > 0
    sol = plain_model.get_solution()
    # (ii) every safe path is inside a positive-weight path of the plain optimal solution
    for P in safe:
        assert contained_in_positive_path(P, sol["paths"], sol["weights"]), P
    fixed = gws.get_x_model()
    fixed.solve()
    assert fixed.is_solved()
    assert fixed.solve_statistics.get("edge_variables=1", 0) >= 0
    return plain_model, fixed, safe


@pytest.mark.parametrize("gid", LAE_IDS)
def test_lae_real_graphs_handover(gid):
    G = real_graphs(RAW, [gid])[gid]
    k = fp.stDAG(G).get_width()
    gws = GivenWeightsSafety(G, "flow", k=k, model="lae", time_budget=60)
    plain = fp.kLeastAbsErrors(G, "flow", k=k, weight_type=int)
    plain, fixed, safe = _check_handover(gws, plain)
    # (i) same optimum with the fixings
    assert abs(fixed.get_objective_value() - plain.get_objective_value()) < 1e-6
    assert gws.stats["U"] >= plain.get_objective_value() - 1e-6


@pytest.mark.parametrize("gid", ["Graph 22", "Graph 30", "Graph 100", "Graph 182"])
def test_lae_real_graphs_with_subpath_constraints(gid):
    """(iii): constraints synthesised from the heuristic solution's paths (as ground-truth-like paths)."""
    G = real_graphs(RAW, [gid])[gid]
    k = fp.stDAG(G).get_width()
    probe = GivenWeightsSafety(G, "flow", k=k, model="lae")
    heur = probe._compute_heuristic_solution()
    paths, ws = heur[2], heur[3]
    rng = random.Random(gid)
    constraints = []
    for P, w in sorted(zip(paths, ws), key=lambda pw: -pw[1])[:2]:
        if w > 0 and len(P) >= 2:
            i = rng.randrange(0, len(P) - 1)
            constraints.append(list(P[i:i + 3]))
    gws = GivenWeightsSafety(G, "flow", k=k, model="lae", subpath_constraints=constraints, time_budget=60)
    plain = fp.kLeastAbsErrors(G, "flow", k=k, weight_type=int, subpath_constraints=constraints)
    enforce_positive_weight_subpath_coverage(plain)
    plain, fixed, safe = _check_handover(gws, plain)
    assert abs(fixed.get_objective_value() - plain.get_objective_value()) < 1e-6
    for R in constraints:
        assert any(is_subpath(R, P) for P in safe)


def _mfd_size(G):
    mfd = fp.MinFlowDecomp(G, "flow", weight_type=int)
    mfd.solve()
    assert mfd.is_solved()
    return len(mfd.get_solution()["paths"])


@pytest.mark.parametrize("gid", FD_IDS)
def test_fd_real_graphs_handover(gid):
    G = real_graphs(CORRECTED, [gid])[gid]
    if any(d["flow"] == 0 for _, _, d in G.edges(data=True)):
        pytest.skip("zero-flow edges (MFD lower bound bug on main)")
    k = _mfd_size(G)
    gws = GivenWeightsSafety(G, "flow", k=k, model="fd", time_budget=60)
    plain = fp.kFlowDecomp(G, "flow", k=k, weight_type=int)
    plain, fixed, safe = _check_handover(gws, plain)
    assert fixed.is_valid_solution()
    # FD-safe paths are always contained in R_agg-safe paths
    for P in sfd.compute_flow_decomp_safe_paths(G, "flow"):
        assert any(is_subpath(P, Q) for Q in safe)


@pytest.mark.parametrize("gid", ["Graph 22", "Graph 30"])
def test_fd_real_graphs_with_subpath_constraints(gid):
    G = real_graphs(CORRECTED, [gid])[gid]
    paths, weights = fp.stDAG(G).decompose_using_max_bottleneck("flow")
    constraints = [nodes_to_edges(paths[0])[:3]]
    k = len(paths)
    gws = GivenWeightsSafety(G, "flow", k=k, model="fd", subpath_constraints=constraints, time_budget=60)
    plain = fp.kFlowDecomp(G, "flow", k=k, weight_type=int, subpath_constraints=constraints,
                           optimization_options={"optimize_with_greedy": False})
    enforce_positive_weight_subpath_coverage(plain)
    plain, fixed, safe = _check_handover(gws, plain)
    assert fixed.is_valid_solution()


@pytest.mark.parametrize("gid", ["Graph 22"])
def test_R_safe_within_X_safe_reference(gid):
    """Every R_agg-safe path is contained in a maximal X-safe path (btad640 directly on kLAE's ILP)."""
    G = real_graphs(RAW, [gid])[gid]
    k = fp.stDAG(G).get_width()
    plain = fp.kLeastAbsErrors(G, "flow", k=k, weight_type=int)
    plain.solve()
    opt = plain.get_objective_value()
    sol = plain.get_solution()
    gws = GivenWeightsSafety(G, "flow", k=k, model="lae", U=opt, time_budget=60)
    rsafe = gws.compute()
    ref = XSafetyReferenceLAE(G, "flow", k, opt, sol["paths"], sol["weights"], time_budget=120)
    xsafe = ref.compute()
    assert not ref.stats["timed_out"]
    for P in rsafe:
        assert any(is_subpath(P, Q) for Q in xsafe), P


def test_gurobi_backend_if_available():
    try:
        import gurobipy  # noqa: F401
        gurobipy.Model(env=gurobipy.Env(params={"OutputFlag": 0}))
    except Exception:
        pytest.skip("gurobi not available")
    rng = random.Random(9)
    for _ in range(3):
        G, paths = random_integer_flow_graph(rng, n_inner=4, p=0.5, k=3, t=5)
        res = []
        for solver in ["highs", "gurobi"]:
            opts = {"external_solver": solver} if solver == "gurobi" else {}
            if solver == "gurobi":
                opts["threads"] = 1
            gws = GivenWeightsSafety(G, "flow", k=3, model="fd", solver_options=opts, time_budget=60)
            res.append(sorted(map(tuple, gws.compute())))
        assert res[0] == res[1]

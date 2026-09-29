"""
Soundness tests for the given-weights safety (R_agg) of kLeastAbsErrors, kMinPathError, kLeastSquares and
kMinDiscordantNodes (option `optimize_with_given_weights_safety`, see `flowpaths/utils/givenweightssafety.py`).

On random small DAGs, all optimal solutions of X (k paths of the model's stDAG, integer weights up to the weight bound)
are enumerated by brute force, and we check that:
- every R_agg-safe path lies in a positive-weight path of every optimal solution (with the heuristic U, and with U = OPT);
- the model with the option has the optimal objective value (plain X and X with the fixings have the same optimum);
- a certified solution (U = LB) is optimal.
"""

import itertools
import math
import random
from collections import defaultdict

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import givenweightssafety as gws
from flowpaths.research.givenweightssafety import is_subpath

try:
    import gurobipy  # noqa: F401
    HAVE_GUROBI = True
except Exception:  # pragma: no cover
    HAVE_GUROBI = False

SO = {"threads": 1, "time_limit": 60}


def random_st_dag(rng, n_inner, p):
    order = ["s"] + [f"v{i}" for i in range(n_inner)] + ["t"]
    G = nx.DiGraph()
    G.add_nodes_from(order)
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            if (i, j) != (0, len(order) - 1) and rng.random() < p:
                G.add_edge(order[i], order[j])
    for i in range(1, len(order) - 1):
        if G.in_degree(order[i]) == 0:
            G.add_edge(order[rng.randrange(0, i)], order[i])
        if G.out_degree(order[i]) == 0:
            G.add_edge(order[i], order[rng.randrange(i + 1, len(order))])
    if G.has_edge("s", "t"):
        G.remove_edge("s", "t")
    keep = nx.descendants(G, "s") & nx.ancestors(G, "t")
    G.remove_nodes_from([v for v in list(G.nodes()) if v not in keep | {"s", "t"}])
    return G, order


def edges_of(nodes):
    return [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)]


# --------------------------------------------------------------------------------------------------
# brute force over the solutions of X (on the model's stDAG m.G)
# --------------------------------------------------------------------------------------------------

def brute_force(m, kind, constraints, t):
    """All (objective, paths, weights) of X, paths as tuples of edges of m.G without source/sink edges."""
    D = m.G
    paths = []
    for nodes in nx.all_simple_paths(D, D.source, D.sink):
        paths.append(tuple(e for e in edges_of(nodes) if e[0] != D.source and e[1] != D.sink))
    additional = set(getattr(m, "additional_edges", None) or [])
    lam = getattr(m, "additional_edges_lambda", 0) or 0
    counted = [e for e in D.edges() if e not in m.edges_to_ignore and e not in additional]
    flow = {e: D.edges[e][m.flow_attr] for e in counted}
    scale = {e: getattr(m, "edge_error_scaling", {}).get(e, 1) for e in counted}
    if kind == "ls" and not m.exact:
        bps = {e: m._get_residual_breakpoints(e[0], e[1], m._get_residual_range(e[0], e[1])) for e in counted}
    if kind == "dn":
        interval = {e: m._get_discordance_thresholds(flow[e])[:2] for e in counted}
        must_cover = [e for e in D.edges() if e[0] != D.source and e[1] != D.sink]
    min_weight = 1
    k = m.k
    out = []
    for combo in itertools.combinations_with_replacement(range(len(paths)), k):
        sets = [set(paths[i]) for i in combo]
        used = set().union(*sets)
        if kind == "dn" and any(e not in used for e in must_cover):
            continue
        penalty = lam * sum(1 for e in additional if e in used)
        for weights in itertools.product(range(t + 1), repeat=k):
            # the constraints are sequences (with gaps for discordant nodes): in a DAG, containing their edges suffices
            ok = all(any(w >= min_weight and all(e in sets[pos] for e in R) for pos, w in enumerate(weights))
                     for R in constraints)
            if not ok:
                continue
            phi = defaultdict(int)
            for S_, w in zip(sets, weights):
                for e in S_:
                    phi[e] += w
            if kind == "lae":
                val = sum(scale[e] * math.ceil(abs(flow[e] - phi[e]) - 1e-9) for e in counted)
            elif kind == "ls":
                if m.exact:
                    val = sum(scale[e] * (flow[e] - phi[e]) ** 2 for e in counted)
                else:
                    val = sum(scale[e] * max([0.0] + [2 * a * (flow[e] - phi[e]) - a * a for a in bps[e]]) for e in counted)
            elif kind == "dn":
                val = sum(0 if interval[e][0] <= phi[e] <= interval[e][1] else 1 for e in counted)
            else:  # mpe: min integer slacks with sum_{i ∋ e} rho_i >= c |f - phi|
                need = {e: scale[e] * abs(flow[e] - phi[e]) for e in counted}
                if any(need[e] > 1e-9 and e not in used for e in counted):
                    continue
                bound = int(math.ceil(max(need.values(), default=0) - 1e-9))
                best = None
                for rho in itertools.product(range(bound + 1), repeat=k):
                    if best is not None and sum(rho) >= best:
                        continue
                    sig = defaultdict(int)
                    for S_, r in zip(sets, rho):
                        for e in S_:
                            sig[e] += r
                    if all(sig[e] >= need[e] - 1e-9 for e in counted):
                        best = sum(rho)
                if best is None:
                    continue
                val = best
            out.append((val + penalty, [paths[i] for i in combo], list(weights)))
    return out


def check_safe_in_all_optima(safe_paths, solutions):
    OPT = min(v for v, _, _ in solutions)
    optima = [(P, w) for v, P, w in solutions if v <= OPT + 1e-7 * max(1, abs(OPT))]
    for S_ in safe_paths:
        S_ = tuple(S_)
        for P, w in optima:
            assert any(wi >= 1 and is_subpath(S_, Pi) for Pi, wi in zip(P, w)), (S_, P, w)
    return OPT, len(optima)


# --------------------------------------------------------------------------------------------------
# random instances
# --------------------------------------------------------------------------------------------------

def make_instance(seed, kind):
    rng = random.Random(seed)
    while True:
        G, order = random_st_dag(rng, rng.choice([3, 4, 5]) if kind != "dn" else rng.choice([3, 4]), 0.45)
        # kMinDiscordantNodes covers every edge: at most 3 paths must suffice
        if kind != "dn" or fp.stDAG(G).get_width() <= 3:
            break
    fmax = 3
    for (u, v) in G.edges():
        G.edges[u, v]["flow"] = rng.randint(0, fmax)
    if kind == "mpe":
        # kMPE needs k paths covering all positive-flow edges: the positive edges lie on two random paths
        support_paths = [edges_of(rng.choice(list(nx.all_simple_paths(G, "s", "t")))) for _ in range(2)]
        support = {e for P in support_paths for e in P}
        for (u, v) in G.edges():
            G.edges[u, v]["flow"] = rng.randint(1, fmax) if (u, v) in support else 0
    k = 2 if kind == "mpe" else rng.choice([2, 3])
    if kind == "dn":
        k = max(k, fp.stDAG(G).get_width())
    extra = {}
    constraints = []
    if kind != "dn":
        if rng.random() < 0.5:
            extra["error_scaling"] = {e: 0.5 for e in G.edges() if rng.random() < 0.3}
        if rng.random() < 0.5:
            path = edges_of(rng.choice(list(nx.all_simple_paths(G, "s", "t")))) if kind != "mpe" else rng.choice(support_paths)
            if len(path) >= 2:
                i = rng.randrange(len(path) - 1)
                constraints = [path[i:i + 2]]
                extra["subpath_constraints"] = constraints
        if kind in ("lae", "mpe") and rng.random() < 0.4:
            nodes = [v for v in order if v in G]
            cand = [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:] if not G.has_edge(a, b) and (a, b) != ("s", "t")]
            if cand:
                extra["additional_edges"] = [rng.choice(cand)]
                extra["additional_edges_lambda"] = 1.0
    else:
        H = nx.DiGraph()
        for v in G.nodes():
            H.add_node(v, flow=rng.randint(0, fmax))
        H.add_edges_from(G.edges())
        G = H
        if rng.random() < 0.5:
            path = rng.choice(list(nx.all_simple_paths(G, "s", "t")))
            i = rng.randrange(len(path) - 1)
            extra["subsequence_constraints"] = [path[i:i + 2]]
        extra["discordance_tolerance"] = rng.choice([0.0, 0.2])
    contraction = rng.random() < 0.5 and kind != "ls"
    return G, k, extra, contraction


def build(kind, G, k, extra, options, solver_options):
    if kind == "lae":
        return fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options,
                                  solver_options=solver_options, **extra)
    if kind == "mpe":
        return fp.kMinPathError(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options,
                                solver_options=solver_options, **extra)
    if kind == "ls":
        return fp.kLeastSquares(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options,
                                solver_options=solver_options, **extra)
    return fp.kMinDiscordantNodes(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options,
                                  solver_options=solver_options, **extra)


CASES = [(kind, seed, "highs") for kind in ("lae", "mpe", "ls", "dn") for seed in range(20)]
if HAVE_GUROBI:
    CASES += [("ls", seed, "gurobi") for seed in range(6)] + [("dn", seed, "gurobi") for seed in range(4)]


@pytest.mark.parametrize("kind,seed,solver", CASES)
def test_rag_safe_paths_in_every_optimal_solution(kind, seed, solver):
    G, k, extra, contraction = make_instance(seed, kind)
    so = {**SO, "external_solver": solver}
    options = {"optimize_with_given_weights_safety": True, "optimize_with_unitig_contraction": contraction,
               "optimize_with_component_split": False}
    m = build(kind, G, k, extra, options, so)
    status = m.solve_statistics.get("given_weights_safety_status", "")
    m.solve()
    assert m.is_solved()
    constraints = [list(R) for R in m.subpath_constraints[:m.num_input_subpath_constraints]]
    t = max(1, int(math.ceil(m.max_flow_value)))
    solutions = brute_force(m, kind, constraints, t)
    OPT, _ = check_safe_in_all_optima(m.given_weights_safety_paths, solutions)
    # plain X and X with the fixings have the same optimum (the brute-force one)
    value = m.get_objective_value() if kind != "ls" or m.exact else m.solver.get_objective_value()
    assert value == pytest.approx(OPT, abs=1e-5, rel=1e-5), (status, value, OPT)
    plain = build(kind, G, k, extra, {"optimize_with_component_split": False}, so)
    plain.solve()
    plain_value = plain.get_objective_value() if kind != "ls" or plain.exact else plain.solver.get_objective_value()
    assert plain_value == pytest.approx(value, abs=1e-5, rel=1e-5)

    # the engine with U = OPT (the tightest sound budget), without heuristic
    instance = m._given_weights_safety_instance()
    if isinstance(instance, dict):
        # any U >= OPT is sound (also a looser one)
        for U in (OPT, OPT + 1):
            engine = gws.ModelGivenWeightsSafety(D=m.G_model, k=m.k, solver_options=so, time_limit=60,
                                                 **dict(instance, U=U, heuristic=None))
            safe = engine.compute()
            if engine.certificate is not None:
                # the engine found an optimal solution by itself: its paths are those of an optimal solution
                D = m.G
                cert = sorted(tuple(e for e in edges_of(m.contraction.expand_path(P)) if e[0] != D.source and e[1] != D.sink)
                              for P in engine.certificate)
                assert any(v <= OPT + 1e-7 * max(1, OPT) and sorted(P) == cert for v, P, _w in solutions)
            expanded = [[e for edge in P for e in m.contraction.get_expansion(edge)] for P in safe]
            check_safe_in_all_optima(expanded, solutions)
            if engine.lower_bound is not None:
                assert engine.lower_bound <= OPT + 1e-6 * max(1, OPT)


def test_rag_off_by_default_and_skipped_for_float_weights():
    G, _ = random_st_dag(random.Random(3), 4, 0.5)
    for (u, v) in G.edges():
        G.edges[u, v]["flow"] = 2
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, weight_type=int)
    assert "given_weights_safety_status" not in m.solve_statistics
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, weight_type=float,
                           optimization_options={"optimize_with_given_weights_safety": True})
    assert m.solve_statistics["given_weights_safety_status"].startswith("skipped")


@pytest.mark.parametrize("kind", ["lae", "mpe", "ls", "dn"])
def test_rag_plain_vs_fixed_larger_random(kind):
    """Larger random DAGs (no brute force): the option does not change the optimum."""
    rng = random.Random(100)
    for rep in range(3):
        G, _ = random_st_dag(rng, 7, 0.3)
        if kind == "dn":
            H = nx.DiGraph()
            for v in G.nodes():
                H.add_node(v, flow=rng.randint(1, 10))
            H.add_edges_from(G.edges())
            G = H
        else:
            for (u, v) in G.edges():
                G.edges[u, v]["flow"] = rng.randint(0, 10)
        k = fp.stDAG(G).get_width() if kind in ("mpe", "dn") else min(3, fp.stDAG(G).get_width())
        values = []
        for on in (False, True):
            # plain HiGHS is slow on these symmetric instances: the plain reference is solved with Gurobi, if available
            so = dict(SO, external_solver="gurobi") if (not on and HAVE_GUROBI and kind != "ls") else dict(SO)
            m = build(kind, G, k, {} if kind != "dn" else {"discordance_tolerance": 0.1},
                      {"optimize_with_given_weights_safety": on}, so)
            m.solve()
            if not m.is_solved():
                pytest.skip("not solved within the time limit")
            values.append(m.get_objective_value() if kind != "ls" else m.solver.get_objective_value())
        assert values[0] == pytest.approx(values[1], abs=1e-5, rel=1e-5)


@pytest.mark.parametrize("kind", ["lae", "mpe", "ls"])
def test_rag_min_size_gate(kind):
    """given_weights_safety_min_size: R_agg is skipped on the models with (model edges) x k below it; same optimum."""
    rng = random.Random(7)
    G, _ = random_st_dag(rng, 6, 0.35)
    for (u, v) in G.edges():
        G.edges[u, v]["flow"] = rng.randint(0, 10)
    k = fp.stDAG(G).get_width() if kind == "mpe" else min(3, fp.stDAG(G).get_width())
    values = []
    for size in (0, 10 ** 6):
        m = build(kind, G, k, {}, {"optimize_with_given_weights_safety": True, "given_weights_safety_min_size": size}, dict(SO))
        status = m.solve_statistics["given_weights_safety_status"]
        assert status.startswith("skipped: small model") == (size > 0), status
        m.solve()
        assert m.is_solved()
        values.append(m.get_objective_value() if kind != "ls" else m.solver.get_objective_value())
    assert values[0] == pytest.approx(values[1], abs=1e-5, rel=1e-5)

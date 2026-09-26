"""
Tests for the lower bounds of MinFlowDecomp and MinFlowDecompCycles computed as minimum flows (flow-width,
weighted cut, and both combined; see flowpaths/utils/mfdbounds.py), and for the MFDW upper bound (option
"optimize_with_mfdw").

The bounds must never exceed the optimum, computed with the plain search over k (kFlowDecomp(Cycles) with all
optimizations off, for k = 1, 2, ...), and the optima must not change when the options are switched on or off.
"""

import itertools
import math
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import mfdbounds

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
NEW_BOUNDS_OFF = {"use_flow_width_lowerbound": False, "use_weighted_cut_lowerbound": False}
PLAIN_DAG = {
    "optimize_with_greedy": False,
    "optimize_with_flow_safe_paths": False,
    "optimize_with_safe_paths": False,
    "optimize_with_safe_sequences": False,
    "optimize_with_safe_zero_edges": False,
    "optimize_with_subpath_constraints_as_safe_sequences": False,
}
PLAIN_CYCLIC = {"optimize_with_safe_sequences": False}
BOUND_OPTIONS = {
    "flow_width": dict(use_flow_width=True, use_weighted_cut=False),
    "weighted_cut": dict(use_flow_width=False, use_weighted_cut=True),
    "weighted_flow_width": dict(use_flow_width=True, use_weighted_cut=True),
}


# ----------------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------------

def plain_mfd_size(G, weight_type, cyclic=False, **kwargs):
    """Smallest k for which kFlowDecomp(Cycles), with all optimizations off, has a solution."""
    for k in range(1, G.number_of_edges() + 1):
        if cyclic:
            model = fp.kFlowDecompCycles(G, flow_attr="flow", k=k, weight_type=weight_type,
                                         optimization_options=dict(PLAIN_CYCLIC), solver_options=SOLVER_OPTIONS, **kwargs)
        else:
            model = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=weight_type,
                                   optimization_options=dict(PLAIN_DAG), solver_options=SOLVER_OPTIONS, **kwargs)
        model.solve()
        if model.is_solved():
            assert model.is_valid_solution()
            return k
        assert model.solver.get_model_status() == "kInfeasible"
    raise AssertionError("no decomposition found")


def add_path(G, path, weight):
    for u, v in zip(path[:-1], path[1:]):
        if G.has_edge(u, v):
            G[u][v]["flow"] += weight
        else:
            G.add_edge(u, v, flow=weight)


def random_planted_dag(seed):
    """A DAG with sources s0, s1 and sinks t0, t1, whose flow is the sum of random weighted paths (returned too)."""
    rnd = random.Random(seed)
    n = rnd.randint(5, 9)
    G = nx.DiGraph()
    G.graph["id"] = f"planted_{seed}"
    small_weights = rnd.random() < 0.5
    paths, weights = [], []
    for _ in range(rnd.randint(3, 6) if small_weights else rnd.randint(2, 4)):
        inner = sorted(rnd.sample(range(1, n), rnd.randint(1, min(4, n - 1))))
        path = [f"s{rnd.randint(0, 1)}"] + [str(x) for x in inner] + [f"t{rnd.randint(0, 1)}"]
        weight = rnd.randint(1, 2) if small_weights else rnd.randint(1, 20)
        paths.append(path)
        weights.append(weight)
        add_path(G, path, weight)
    return G, paths, weights


def funnel_with_central_edge(scale=2):
    """A funnel with a central edge (u, v) of flow 1 (Grigorjew et al., arXiv 2409.20278, Figure 3 and Lemma 17).

    Every path cover with 4 paths (the width) uses (u, v) twice, so the flow-width is 5; with scale >= 2 the
    weighted cut {(x_i, u)} + {(s, v)} gives 3 + ceil((3 * scale - 1) / scale) = 7, the optimum."""
    G = nx.DiGraph()
    G.graph["id"] = f"funnel_{scale}"
    a = scale
    for u, v, f in [("s", "x1", a), ("s", "x2", a), ("s", "x3", a), ("x1", "u", a), ("x2", "u", a), ("x3", "u", a),
                    ("u", "t", 3 * a - 1), ("u", "v", 1), ("s", "v", 3 * a - 1),
                    ("v", "y1", a), ("v", "y2", a), ("v", "y3", a), ("y1", "t", a), ("y2", "t", a), ("y3", "t", a)]:
        G.add_edge(u, v, flow=f)
    return G


def min_flow_bound(stG, name, weight_type, edges_to_ignore=None):
    return mfdbounds.compute_min_flow_lowerbound(
        stG, "flow", edges_to_ignore=edges_to_ignore, weight_type=weight_type, **BOUND_OPTIONS[name])


def st_paths(stG):
    return list(nx.all_simple_paths(stG, stG.source, stG.sink))


# ----------------------------------------------------------------------------------------------------------------------
# The bounds as defined
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(12))
def test_flow_width_equals_stdag_flow_width(seed):
    # The flow-width computed with the (lower-bound-free) min flow of mfdbounds equals stDAG.get_flow_width,
    # also with zero-flow edges and ignored edges (which are unconstrained in both)
    G, _, _ = random_planted_dag(seed)
    rnd = random.Random(seed)
    nodes = [v for v in G.nodes() if v[0] not in "st"]
    if len(nodes) >= 2:
        a, b = sorted(rnd.sample(nodes, 2), key=int)
        if not G.has_edge(a, b):
            G.add_edge(a, b, flow=0)
    ignored = rnd.sample(list(G.edges()), 1) if seed % 2 == 1 else []
    stG = fp.stDAG(G)
    assert min_flow_bound(stG, "flow_width", int, ignored) == stG.get_flow_width("flow", edges_to_ignore=ignored)


@pytest.mark.parametrize("seed", range(12))
def test_widest_paths_and_weighted_cut_by_enumeration(seed):
    # alpha(e) is the largest bottleneck of an s-t path through e, and the weighted-cut bound is the largest
    # sum of ceil(f(e) / alpha(e)) over the edge antichains (Vatinlen et al. 2008, Proposition 14, for the best cut)
    G, _, _ = random_planted_dag(seed)
    stG = fp.stDAG(G)
    flows = mfdbounds.get_constrained_flows(stG, "flow")
    alpha = mfdbounds.get_widest_path_bottlenecks(stG, flows)
    paths = st_paths(stG)
    for e in flows:
        through = [p for p in paths if any((p[i], p[i + 1]) == e for i in range(len(p) - 1))]
        assert alpha[e] == max(min(flows[(p[i], p[i + 1])] for i in range(len(p) - 1) if (p[i], p[i + 1]) in flows)
                               for p in through)

    edges = list(flows)
    comparable = {(e1, e2) for p in paths for e1, e2 in itertools.combinations(list(zip(p[:-1], p[1:])), 2)}
    comparable |= {(e2, e1) for e1, e2 in comparable}

    def max_weight_antichain(start, chosen):
        # the largest weight of an antichain extending `chosen` with edges from edges[start:]
        best = sum(math.ceil(flows[e] / alpha[e]) for e in chosen)
        for j in range(start, len(edges)):
            if all((edges[j], e) not in comparable for e in chosen):
                best = max(best, max_weight_antichain(j + 1, chosen + [edges[j]]))
        return best

    assert min_flow_bound(stG, "weighted_cut", int) == max_weight_antichain(0, [])


def test_ceil_ratio_tolerance_with_float_weights():
    # 1.1 / 0.1 = 11.000000000000002 in floating point, but the bound must be 11
    e = ("a", "b")
    _, lower, _ = mfdbounds.get_min_flow_bounds({e: 1.1}, float, use_flow_width=False, use_weighted_cut=True, alpha={e: 0.1})
    assert lower[e] == 11
    _, lower, _ = mfdbounds.get_min_flow_bounds({e: 1.15}, float, use_flow_width=False, use_weighted_cut=True, alpha={e: 0.1})
    assert lower[e] == 12
    # integers are rounded up exactly
    _, lower, upper = mfdbounds.get_min_flow_bounds({e: 7.0}, int, use_flow_width=True, use_weighted_cut=True, alpha={e: 2.0})
    assert lower[e] == 4 and upper[e] == 7


def test_flow_width_only_with_integer_weights():
    e = ("a", "b")
    assert mfdbounds.get_min_flow_bounds({e: 3}, float, use_flow_width=True, use_weighted_cut=False) is None
    name, _, upper = mfdbounds.get_min_flow_bounds({e: 3, ("b", "c"): 0}, float, use_flow_width=True,
                                                   use_weighted_cut=True, alpha={e: 1})
    # with float weights, only the weighted cut applies, whose only upper bounds are on the edges of flow 0
    assert name == "weighted_cut" and upper == {("b", "c"): 0}
    # with integer weights and non-integer flow values there is no decomposition, and no bound
    assert mfdbounds.get_min_flow_bounds({e: 2.5}, int, use_flow_width=True, use_weighted_cut=False) is None


def test_funnel_bounds():
    G = funnel_with_central_edge(scale=2)
    stG = fp.stDAG(G)
    assert stG.get_width(edges_to_ignore=stG.get_zero_flow_edges("flow")) == 4
    assert min_flow_bound(stG, "flow_width", int) == 5
    assert min_flow_bound(stG, "weighted_cut", int) == 7
    assert min_flow_bound(stG, "weighted_cut", float) == 7
    assert min_flow_bound(stG, "weighted_flow_width", int) == 7
    assert plain_mfd_size(G, int) == 7
    assert plain_mfd_size(G, float) == 7

    G1 = funnel_with_central_edge(scale=1)
    assert min_flow_bound(fp.stDAG(G1), "flow_width", int) == 5
    assert plain_mfd_size(G1, int) == 5


# ----------------------------------------------------------------------------------------------------------------------
# Validity on random DAGs, and unchanged optima
# ----------------------------------------------------------------------------------------------------------------------

def random_variant(seed):
    """A random planted DAG, with zero-flow edges, ignored edges, subpath constraints or fractional weights."""
    G, paths, weights = random_planted_dag(seed)
    rnd = random.Random(1000 + seed)
    variant = seed % 5
    kwargs = {}
    weight_type = rnd.choice([int, float])
    if variant == 1:
        nodes = sorted((v for v in G.nodes() if v[0] not in "st"), key=int)
        for _ in range(2):
            if len(nodes) >= 2:
                a, b = sorted(rnd.sample(nodes, 2), key=int)
                if not G.has_edge(a, b):
                    G.add_edge(a, b, flow=0)
    elif variant == 2 and G.number_of_edges() >= 4:
        ignored = rnd.sample(list(G.edges()), 2)
        for e in ignored:
            G.edges[e]["flow"] = rnd.randint(0, 30)
        kwargs["elements_to_ignore"] = ignored
    elif variant == 3:
        constraints = [[(p[i], p[i + 1]), (p[i + 1], p[i + 2])] for p in paths[:2] if len(p) >= 3 for i in [0]]
        kwargs["subpath_constraints"] = constraints
    elif variant == 4:
        weight_type = float
        for u, v in G.edges():
            G[u][v]["flow"] *= 0.25
    return G, weight_type, kwargs


@pytest.mark.parametrize("seed", range(40))
def test_bounds_are_valid_and_optima_unchanged_on_random_dags(seed):
    G, weight_type, kwargs = random_variant(seed)
    optimum = plain_mfd_size(G, weight_type, **kwargs)

    stG = fp.stDAG(G)
    for name in BOUND_OPTIONS:
        bound = min_flow_bound(stG, name, weight_type, kwargs.get("elements_to_ignore"))
        assert bound is None or bound <= optimum, (name, bound, optimum)

    for options in [{}, NEW_BOUNDS_OFF, {"use_flow_width_lowerbound": False}, {"use_weighted_cut_lowerbound": False},
                    {"optimize_with_mfdw": True}, {**PLAIN_DAG, "optimize_with_mfdw": True},
                    {"use_subgraph_scanning_lowerbound": True}]:
        model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=weight_type, optimization_options=options,
                                 solver_options=SOLVER_OPTIONS, **kwargs)
        assert model.get_lowerbound_k() <= optimum, options
        assert model.solve(), options
        assert model.is_valid_solution(), options
        assert model.get_objective_value() == optimum, options


def planted_node_weighted_dag(seed):
    # Node-weighted DAG whose paths may start/end at additional start/end nodes (nodes 2 and 5)
    rnd = random.Random(seed)
    G = nx.DiGraph()
    G.add_edges_from([("a", "b"), ("b", "c"), ("c", "d"), ("a", "e"), ("e", "c"), ("b", "f"), ("f", "d"), ("e", "f")])
    flows = {v: 0 for v in G.nodes()}
    paths = [["a", "b", "c", "d"], ["a", "e", "c", "d"], ["a", "b", "f", "d"], ["a", "e", "f", "d"],
             ["b", "c", "d"], ["a", "e", "f"], ["e", "c"]]
    for path in rnd.sample(paths, rnd.randint(2, 4)):
        weight = rnd.randint(1, 6)
        for v in path:
            flows[v] += weight
    for v, f in flows.items():
        G.nodes[v]["flow"] = f
    return G


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("weight_type", [int, float])
def test_node_weighted_with_additional_starts_and_ends(seed, weight_type):
    G = planted_node_weighted_dag(seed)
    kwargs = dict(flow_attr_origin="node", additional_starts=["b", "e"], additional_ends=["f", "c"])
    reference = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=weight_type,
                                 optimization_options={**PLAIN_DAG, **NEW_BOUNDS_OFF}, solver_options=SOLVER_OPTIONS, **kwargs)
    assert reference.solve()
    optimum = reference.get_objective_value()
    for options in [{}, {"optimize_with_mfdw": True}]:
        model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=weight_type, optimization_options=options,
                                 solver_options=SOLVER_OPTIONS, **kwargs)
        assert model.get_lowerbound_k() <= optimum
        assert model.solve() and model.is_valid_solution()
        assert model.get_objective_value() == optimum


def test_bounds_statistics():
    G = funnel_with_central_edge(scale=2)
    for weight_type, name in [(int, "weighted_flow_width"), (float, "weighted_cut")]:
        model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=weight_type, solver_options=SOLVER_OPTIONS)
        assert model.get_lowerbound_k() == 7
        assert model.solve()
        assert model.solve_statistics[f"{name}_lowerbound"] == 7
    # the width and the log2 bound give only 4
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=NEW_BOUNDS_OFF,
                             solver_options=SOLVER_OPTIONS)
    assert model.get_lowerbound_k() == 4


# ----------------------------------------------------------------------------------------------------------------------
# MFDW
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(20))
def test_mfdw_solutions_are_valid_decompositions(seed):
    G, paths, weights = random_planted_dag(seed)
    optimum = plain_mfd_size(G, int)
    model = mfdbounds.MFDWModel(G, "flow", solver_options=SOLVER_OPTIONS)
    assert model.solve()
    assert model.is_valid_solution()
    solution = model.get_solution()
    assert all(w > 0 and isinstance(w, int) for w in solution["weights"])
    assert len(set(map(tuple, solution["paths"]))) == len(solution["paths"])
    assert len(solution["paths"]) >= optimum
    # With the planted weights, the planted decomposition is an MFDW solution (SEA 2024, Lemma 8)
    with_planted = mfdbounds.MFDWModel(G, "flow", weights=weights, solver_options=SOLVER_OPTIONS)
    assert with_planted.solve() and with_planted.is_valid_solution()
    assert optimum <= len(with_planted.get_solution()["paths"]) <= len(paths)


def gap_instance():
    # The lower bounds give 3 (log2 of 5 distinct values, and the weighted cut), the optimum and MFDW are 4
    G = nx.DiGraph()
    for u, v, f in [("1", "2", 8), ("2", "3", 7), ("2", "4", 5), ("2", "t", 2), ("3", "t", 7), ("4", "t", 5),
                    ("s", "1", 8), ("s", "2", 6)]:
        G.add_edge(u, v, flow=f)
    return G


def test_mfdw_certifies_without_search():
    G = funnel_with_central_edge(scale=2)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                             optimization_options={"optimize_with_mfdw": True, "optimize_with_greedy": False})
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 7
    assert isinstance(model.fd_model, mfdbounds.MFDWModel)
    assert model.solve_statistics["mfdw_num_paths"] == 7


def test_mfdw_upper_bound_stops_search():
    G = gap_instance()
    assert plain_mfd_size(G, int) == 4
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                             optimization_options={"optimize_with_mfdw": True, "optimize_with_greedy": False})
    assert model.get_lowerbound_k() == 3
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 4
    # k = 3 was proven infeasible, and the MFDW solution was used for k = 4
    assert isinstance(model.fd_model, mfdbounds.MFDWModel)


def test_mfdw_only_searches_below_the_greedy():
    # With the greedy on, MFDW looks only for decompositions with fewer paths than the greedy (here 4 = optimum,
    # so there is none), and the greedy solution is accepted at k = 4
    G = gap_instance()
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                             optimization_options={"optimize_with_mfdw": True})
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 4
    assert model.solve_statistics["greedy_num_paths"] == 4
    assert model.solve_statistics["mfdw_status"] == "kInfeasible"
    assert model._mfdw_model is None


def test_mfdw_skipped_when_greedy_meets_lower_bound():
    G = funnel_with_central_edge(scale=2)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                             optimization_options={"optimize_with_mfdw": True})
    assert model.solve() and model.get_objective_value() == 7
    assert model.solve_statistics["greedy_num_paths"] == 7
    assert "mfdw_status" not in model.solve_statistics


def test_mfdw_upperbound_constraint():
    G, _, _ = random_planted_dag(3)
    optimum = plain_mfd_size(G, int)
    below = mfdbounds.MFDWModel(G, "flow", upperbound=optimum - 1, solver_options=SOLVER_OPTIONS)
    assert not below.solve()
    at = mfdbounds.MFDWModel(G, "flow", upperbound=optimum + 5, solver_options=SOLVER_OPTIONS)
    assert at.solve() and at.is_valid_solution()
    assert optimum <= len(at.get_solution()["paths"]) <= optimum + 5


def test_mfdw_with_ignored_edges_and_zero_flow_edges():
    G = gap_instance()
    G.add_edge("1", "4", flow=0)
    G.add_edge("s", "4", flow=100)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                             elements_to_ignore=[("s", "4")], optimization_options={"optimize_with_mfdw": True})
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == plain_mfd_size(G, int, elements_to_ignore=[("s", "4")])
    assert all(("1", "4") not in zip(p[:-1], p[1:]) for p in model.get_solution()["paths"])


def test_mfdw_not_used_with_subpath_constraints():
    G = gap_instance()
    constraints = [[("s", "1"), ("1", "2"), ("2", "t")]]
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=constraints,
                             solver_options=SOLVER_OPTIONS, optimization_options={"optimize_with_mfdw": True})
    assert model.solve() and model.is_valid_solution()
    assert model._mfdw_model is None
    assert "mfdw_status" not in model.solve_statistics
    assert model.get_objective_value() == plain_mfd_size(G, int, subpath_constraints=constraints)


def test_mfdw_not_used_with_fractional_flows():
    G = gap_instance()
    for u, v in G.edges():
        G[u][v]["flow"] *= 0.5
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float, solver_options=SOLVER_OPTIONS,
                             optimization_options={"optimize_with_mfdw": True})
    assert model.solve() and model.is_valid_solution()
    assert model._mfdw_model is None
    assert model.get_objective_value() == 4


# ----------------------------------------------------------------------------------------------------------------------
# Graphs with cycles
# ----------------------------------------------------------------------------------------------------------------------

def random_planted_cyclic(seed):
    rnd = random.Random(seed)
    n = rnd.randint(4, 7)
    D = nx.DiGraph()
    D.add_edges_from((str(i), str(i + 1)) for i in range(n - 1))
    for _ in range(rnd.randint(1, n)):
        a, b = rnd.sample(range(1, n - 1), 2)
        D.add_edge(str(max(a, b)), str(min(a, b)))
    for _ in range(rnd.randint(0, 2)):
        a, b = sorted(rnd.sample(range(n), 2))
        D.add_edge(str(a), str(b))
    D.remove_edges_from([e for e in list(D.edges()) if e[1] == "0" or e[0] == str(n - 1)])
    G = nx.DiGraph()
    G.graph["id"] = f"cyclic_{seed}"
    walks = 0
    for _ in range(200):
        if walks == rnd.randint(2, 4):
            break
        v, walk = "0", ["0"]
        while v != str(n - 1) and len(walk) < 14:
            v = rnd.choice(list(D.successors(v)))
            walk.append(v)
        if v == str(n - 1):
            add_path(G, walk, rnd.choice([1, 2, 5, 10]))
            walks += 1
    return G


def funnel_with_cycles():
    # The funnel with central edge, where the nodes u and v are on cycles (u <-> u2, v <-> v2): the edges between
    # the strongly connected components still give the weighted-cut bound 7
    G = funnel_with_central_edge(scale=2)
    for a, b, f in [("u", "u2", 3), ("u2", "u", 3), ("v", "v2", 2), ("v2", "v", 2)]:
        G.add_edge(a, b, flow=f)
    return G


@pytest.mark.parametrize("seed", range(20))
def test_cyclic_bounds_valid_and_optima_unchanged(seed):
    G = random_planted_cyclic(seed)
    weight_type = [int, float][seed % 2]
    kwargs = {}
    if seed % 3 == 2 and G.number_of_edges() > 4:
        kwargs["elements_to_ignore"] = random.Random(seed).sample(list(G.edges()), 1)
    optimum = plain_mfd_size(G, weight_type, cyclic=True, **kwargs)
    stG = fp.stDiGraph(G)
    for name in BOUND_OPTIONS:
        bound = min_flow_bound(stG, name, weight_type, kwargs.get("elements_to_ignore"))
        assert bound is None or bound <= optimum, (name, bound, optimum)
    for options in [{}, NEW_BOUNDS_OFF]:
        model = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=weight_type, optimization_options=options,
                                       solver_options=SOLVER_OPTIONS, **kwargs)
        assert model.get_lowerbound_k() <= optimum
        assert model.solve() and model.is_valid_solution()
        assert model.get_objective_value() == optimum


@pytest.mark.parametrize("weight_type", [int, float])
def test_cyclic_funnel_bounds(weight_type):
    G = funnel_with_cycles()
    stG = fp.stDiGraph(G)
    assert stG.get_width(edges_to_ignore=stG.get_zero_flow_edges("flow")) == 4
    assert min_flow_bound(stG, "weighted_cut", weight_type) == 7
    model = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=weight_type, solver_options=SOLVER_OPTIONS)
    assert model.get_lowerbound_k() == 7
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 7 == plain_mfd_size(G, weight_type, cyclic=True)


def test_cyclic_circulations_do_not_weaken_condensation_bound():
    # A cycle a <-> b with large flows: the min flow on the graph covers it with a circulation (value 1 from the
    # edges s -> a and b -> t), and on the condensation the component edge needs one walk; both are valid
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 2), ("a", "b", 5), ("b", "a", 3), ("b", "t", 2)]:
        G.add_edge(u, v, flow=f)
    optimum = plain_mfd_size(G, int, cyclic=True)
    stG = fp.stDiGraph(G)
    for name in BOUND_OPTIONS:
        assert 1 <= min_flow_bound(stG, name, int) <= optimum


@pytest.mark.parametrize("weight_type", [int, float])
def test_cyclic_node_weighted_additional_starts_and_ends(weight_type):
    # Walks a-b-c-d (weight 1), a-b-c-b-e-d (3), c-b-e-d (2, from the additional start c) and a-b (1, to the
    # additional end b); the node flows count the visits
    G = nx.DiGraph()
    G.add_edges_from([("a", "b"), ("b", "c"), ("c", "b"), ("c", "d"), ("b", "e"), ("e", "d")])
    for v, f in {"a": 5, "b": 10, "c": 6, "d": 6, "e": 5}.items():
        G.nodes[v]["flow"] = f
    kwargs = dict(flow_attr_origin="node", additional_starts=["c"], additional_ends=["b"])
    reference = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=weight_type,
                                       optimization_options={**PLAIN_CYCLIC, **NEW_BOUNDS_OFF},
                                       solver_options=SOLVER_OPTIONS, **kwargs)
    assert reference.solve()
    optimum = reference.get_objective_value()
    assert optimum <= 4
    model = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=weight_type, solver_options=SOLVER_OPTIONS, **kwargs)
    assert model.get_lowerbound_k() <= optimum
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == optimum


# ----------------------------------------------------------------------------------------------------------------------
# With the component split (optimize_with_component_split): the bounds and MFDW are applied per component
# ----------------------------------------------------------------------------------------------------------------------

def disjoint_union(*graphs):
    U = nx.DiGraph()
    U.graph["id"] = "union"
    for j, G in enumerate(graphs):
        U.update(nx.relabel_nodes(G, {v: f"c{j}_{v}" for v in G.nodes()}))
    return U


@pytest.mark.parametrize("weight_type", [int, float])
def test_bounds_per_component(weight_type):
    # Two funnels (weighted cut 7 = optimum each, width 4 each) and a gap instance (optimum 4)
    U = disjoint_union(funnel_with_central_edge(2), funnel_with_central_edge(2), gap_instance())
    model = fp.MinFlowDecomp(U, flow_attr="flow", weight_type=weight_type, solver_options=SOLVER_OPTIONS)
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 7 + 7 + 4
    assert model.solve_statistics["component_split_components"] == 3
    component_lowerbounds = sorted(m.get_lowerbound_k() for m in model._component_models)
    assert component_lowerbounds == [3, 7, 7]
    # without the new bounds, the funnels start from their width 4
    off = fp.MinFlowDecomp(U, flow_attr="flow", weight_type=weight_type, solver_options=SOLVER_OPTIONS,
                           optimization_options=NEW_BOUNDS_OFF)
    assert off.solve() and off.get_objective_value() == 18
    assert sorted(m.get_lowerbound_k() for m in off._component_models) == [3, 4, 4]


def test_mfdw_per_component():
    U = disjoint_union(funnel_with_central_edge(2), gap_instance())
    model = fp.MinFlowDecomp(U, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                             optimization_options={"optimize_with_mfdw": True, "optimize_with_greedy": False})
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 11
    assert all(isinstance(m.fd_model, mfdbounds.MFDWModel) for m in model._component_models)


def test_cyclic_bounds_per_component():
    U = disjoint_union(funnel_with_cycles(), funnel_with_cycles())
    model = fp.MinFlowDecompCycles(U, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS)
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 14
    assert [m.get_lowerbound_k() for m in model._component_models] == [7, 7]

"""
Tests for the MFDW upper bound of MinFlowDecomp (option "optimize_with_mfdw", MFDWModel of flowpaths/utils/mfdbounds.py)
and for the upper bounds of the loop over k (a registered decomposition is accepted when k reaches its number of paths).

The optima must not change when the option is on, off or at its default, with HiGHS and Gurobi; the optimum is also
computed with the plain search over k (kFlowDecomp with all optimizations off, for k = 1, 2, ...).
"""

import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import mfdbounds

@pytest.fixture(autouse=True)
def _extended_mode(monkeypatch):
    """These tests are about optimizations that are only in the mode "extended" with CP-SAT and Gurobi."""
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")


SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
SOLVERS = ["highs", "gurobi"]
PLAIN_DAG = {
    "optimize_with_greedy": False,
    "optimize_with_flow_safe_paths": False,
    "optimize_with_safe_paths": False,
    "optimize_with_safe_sequences": False,
    "optimize_with_safe_zero_edges": False,
    "optimize_with_subpath_constraints_as_safe_sequences": False,
}


@pytest.fixture(autouse=True)
def without_catfish(monkeypatch):
    # These tests isolate MFDW: the catfish heuristic (an upper bound found before MFDW), the restricted-weight probe
    # (MFDW with k paths in the loop), the split weights and the anchored split, default on with the same gate, are off here; they are
    # tested with MFDW in test_catfish.py, test_restricted_weights.py and test_split_weights.py
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_catfish", False)
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_restricted_weights_probe", False)
    monkeypatch.setattr(fp.MinFlowDecomp, "use_split_weights_lowerbound", False)
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_split_weights", False)
    monkeypatch.setattr(fp.MinFlowDecomp, "use_mandatory_free_lowerbound", False)
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_anchored_split", False)
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_affine_decomposition", False)


def solver_options(solver):
    return {**SOLVER_OPTIONS, "external_solver": solver}


def plain_mfd_size(G, weight_type, **kwargs):
    """Smallest k for which kFlowDecomp, with all optimizations off, has a solution."""
    for k in range(1, G.number_of_edges() + 1):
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


def funnel_with_central_edge(scale=2):
    """Funnel of Grigorjew et al. (arXiv 2409.20278, Figure 3): the weighted cut 7 is the optimum, the width is 4."""
    G = nx.DiGraph()
    G.graph["id"] = f"funnel_{scale}"
    a = scale
    for u, v, f in [("s", "x1", a), ("s", "x2", a), ("s", "x3", a), ("x1", "u", a), ("x2", "u", a), ("x3", "u", a),
                    ("u", "t", 3 * a - 1), ("u", "v", 1), ("s", "v", 3 * a - 1),
                    ("v", "y1", a), ("v", "y2", a), ("v", "y3", a), ("y1", "t", a), ("y2", "t", a), ("y3", "t", a)]:
        G.add_edge(u, v, flow=f)
    return G


def gap_instance():
    # The lower bounds give 3 (log2 of 5 distinct values, and the weighted cut), the optimum, the greedy and MFDW are 4
    G = nx.DiGraph()
    G.graph["id"] = "gap"
    for u, v, f in [("1", "2", 8), ("2", "3", 7), ("2", "4", 5), ("2", "t", 2), ("3", "t", 7), ("4", "t", 5),
                    ("s", "1", 8), ("s", "2", 6)]:
        G.add_edge(u, v, flow=f)
    return G


def greedy_gap_instance():
    """A planted DAG on which the greedy decomposition has 6 paths, and the lower bound, the optimum and MFDW 5."""
    G, _, _ = random_planted_dag(18)
    return G


def disjoint_union(*graphs):
    U = nx.DiGraph()
    U.graph["id"] = "union"
    for j, G in enumerate(graphs):
        U.update(nx.relabel_nodes(G, {v: f"c{j}_{v}" for v in G.nodes()}))
    return U


# ----------------------------------------------------------------------------------------------------------------------
# MFDWModel
# ----------------------------------------------------------------------------------------------------------------------

def test_default_weights():
    assert mfdbounds.get_mfdw_default_weights({("a", "b"): 5, ("b", "c"): 12, ("c", "d"): 0}) == [1, 2, 4, 5, 8, 12]
    assert mfdbounds.get_mfdw_default_weights({("a", "b"): 0}) == []


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(20))
def test_mfdw_solutions_are_valid_decompositions(seed, solver):
    G, paths, weights = random_planted_dag(seed)
    optimum = plain_mfd_size(G, int)
    model = mfdbounds.MFDWModel(G, "flow", solver_options=solver_options(solver))
    assert model.solve()
    assert model.is_valid_solution()
    solution = model.get_solution()
    assert all(w > 0 and isinstance(w, int) for w in solution["weights"])
    assert len(set(map(tuple, solution["paths"]))) == len(solution["paths"])
    assert len(solution["paths"]) >= optimum
    # With the planted weights, the planted decomposition is an MFDW solution (SEA 2024, Lemma 8)
    with_planted = mfdbounds.MFDWModel(G, "flow", weights=weights, solver_options=solver_options(solver))
    assert with_planted.solve() and with_planted.is_valid_solution()
    assert optimum <= len(with_planted.get_solution()["paths"]) <= len(paths)


@pytest.mark.parametrize("solver", SOLVERS)
def test_mfdw_upperbound_and_lowerbound_constraints(solver):
    G, _, _ = random_planted_dag(3)
    optimum = plain_mfd_size(G, int)
    below = mfdbounds.MFDWModel(G, "flow", upperbound=optimum - 1, solver_options=solver_options(solver))
    assert not below.solve()
    assert below.solve_statistics["mfdw_status"] == "kInfeasible"
    at = mfdbounds.MFDWModel(G, "flow", upperbound=optimum + 5, solver_options=solver_options(solver))
    assert at.solve() and at.is_valid_solution()
    assert optimum <= len(at.get_solution()["paths"]) <= optimum + 5
    # the lower bound is a valid constraint (here equal to the optimum, which the default weights reach)
    with_lb = mfdbounds.MFDWModel(G, "flow", lowerbound=len(at.get_solution()["paths"]), solver_options=solver_options(solver))
    assert with_lb.solve() and len(with_lb.get_solution()["paths"]) == len(at.get_solution()["paths"])


def test_mfdw_rejects_fractional_flows_and_bad_weights():
    G = gap_instance()
    with pytest.raises(ValueError):
        mfdbounds.MFDWModel(G, "flow", weights=[0, 1])
    G["1"]["2"]["flow"] = 8.5
    with pytest.raises(ValueError):
        mfdbounds.MFDWModel(G, "flow")


def test_mfdw_weight_smaller_than_all_weights_is_infeasible():
    # an edge of flow 1 with W = {2}: no solution, without calling the solver
    G = gap_instance()
    G.add_edge("1", "t", flow=1)
    G["s"]["1"]["flow"] = 9
    model = mfdbounds.MFDWModel(G, "flow", weights=[2], solver_options=SOLVER_OPTIONS)
    assert not model.solve()
    assert model.solve_statistics["mfdw_status"] == "kInfeasible"


def test_mfdw_build_time_limit_is_not_infeasible():
    # A time limit reached while building the model (C7) is a time limit, never an infeasibility
    model = mfdbounds.MFDWModel(gap_instance(), "flow", solver_options={**SOLVER_OPTIONS, "time_limit": 0})
    assert not model.solve()
    assert model.solve_statistics["mfdw_status"] == "kTimeLimit"
    assert model.solve_statistics["mfdw_build_timeout"]


# ----------------------------------------------------------------------------------------------------------------------
# MinFlowDecomp with optimize_with_mfdw
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("solver", SOLVERS)
def test_mfdw_certifies_without_search(solver):
    G = funnel_with_central_edge(scale=2)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=solver_options(solver),
                             optimization_options={"optimize_with_mfdw": True, "optimize_with_greedy": False})
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 7
    assert isinstance(model.fd_model, mfdbounds.MFDWModel)
    assert model.solve_statistics["mfdw_num_paths"] == 7
    assert model.solve_statistics["upper_bound_accepted"] == "mfdw"


@pytest.mark.parametrize("solver", SOLVERS)
def test_mfdw_upper_bound_stops_search(solver):
    G = gap_instance()
    assert plain_mfd_size(G, int) == 4
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=solver_options(solver),
                             optimization_options={"optimize_with_greedy": False})
    assert model.get_lowerbound_k() == 3
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 4
    # k = 3 was proven infeasible, and the MFDW solution was used for k = 4 (default: on, no greedy)
    assert isinstance(model.fd_model, mfdbounds.MFDWModel)
    assert model.solve_statistics["mfdw"].startswith("on")


@pytest.mark.parametrize("solver", SOLVERS)
def test_mfdw_only_searches_below_the_greedy(solver):
    # With the greedy on, MFDW looks only for decompositions with fewer paths than the greedy (here 4 = optimum,
    # so there is none), and the greedy solution is accepted at k = 4
    G = gap_instance()
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=solver_options(solver))
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 4
    assert model.solve_statistics["greedy_num_paths"] == 4
    assert model.solve_statistics["mfdw_status"] == "kInfeasible"
    assert model._mfdw_model is None
    assert "upper_bound_accepted" not in model.solve_statistics


@pytest.mark.parametrize("solver", SOLVERS)
def test_mfdw_below_the_greedy(solver):
    G = greedy_gap_instance()
    optimum = plain_mfd_size(G, int)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=solver_options(solver))
    lowerbound = model.get_lowerbound_k()
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == optimum
    assert lowerbound == optimum == 5
    assert model.solve_statistics["greedy_num_paths"] == 6
    # MFDW found the optimum below the greedy, accepted at k = 5 without a kFlowDecomp model
    assert model.solve_statistics["mfdw_num_paths"] == 5
    assert isinstance(model.fd_model, mfdbounds.MFDWModel)
    assert model.solve_statistics["upper_bound_accepted"] == "mfdw"
    # without MFDW, the kFlowDecomp model at k = 5 is solved
    off = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=solver_options(solver),
                           optimization_options={"optimize_with_mfdw": False})
    assert off.solve() and off.get_objective_value() == 5
    assert isinstance(off.fd_model, fp.kFlowDecomp)


@pytest.mark.parametrize("solver", SOLVERS)
def test_mfdw_skipped_when_greedy_meets_lower_bound(solver):
    G = funnel_with_central_edge(scale=2)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=solver_options(solver))
    assert model.solve() and model.get_objective_value() == 7
    assert model.solve_statistics["greedy_num_paths"] == 7
    assert "mfdw_status" not in model.solve_statistics
    assert model.solve_statistics["mfdw"].startswith("off: a known decomposition")


def test_mfdw_with_ignored_edges_and_zero_flow_edges():
    G = gap_instance()
    G.add_edge("1", "4", flow=0)
    G.add_edge("s", "4", flow=100)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                             elements_to_ignore=[("s", "4")])
    assert model.solve() and model.is_valid_solution()
    assert model.solve_statistics["mfdw"].startswith("on")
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
    assert model.solve_statistics["mfdw"] == "off: subpath constraints"
    assert model.get_objective_value() == plain_mfd_size(G, int, subpath_constraints=constraints)


def test_mfdw_gates_on_weight_type_and_flows():
    G = gap_instance()
    no_greedy = {"optimize_with_greedy": False}
    # default: float weights off; True: on (integer flows)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float, solver_options=SOLVER_OPTIONS,
                             optimization_options=no_greedy)
    assert model.solve() and model.get_objective_value() == 4
    assert model.solve_statistics["mfdw"] == "off: weight_type is not int"
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float, solver_options=SOLVER_OPTIONS,
                             optimization_options={**no_greedy, "optimize_with_mfdw": True})
    assert model.solve() and model.is_valid_solution() and model.get_objective_value() == 4
    assert isinstance(model.fd_model, mfdbounds.MFDWModel)
    # False: off
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                             optimization_options={**no_greedy, "optimize_with_mfdw": False})
    assert model.solve() and model.get_objective_value() == 4
    assert model.solve_statistics["mfdw"] == "off: optimize_with_mfdw = False"
    assert "mfdw_status" not in model.solve_statistics
    # fractional flows: off even when forced
    H = gap_instance()
    for u, v in H.edges():
        H[u][v]["flow"] *= 0.5
    model = fp.MinFlowDecomp(H, flow_attr="flow", weight_type=float, solver_options=SOLVER_OPTIONS,
                             optimization_options={"optimize_with_mfdw": True})
    assert model.solve() and model.is_valid_solution()
    assert model._mfdw_model is None
    assert model.solve_statistics["mfdw"] == "off: non-integer flow values"
    assert model.get_objective_value() == 4
    with pytest.raises(ValueError):
        fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                         optimization_options={"optimize_with_mfdw": "yes"}).solve()


def test_mfdw_time_limit_zero_does_not_change_the_optimum():
    G = gap_instance()
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                             optimization_options={"optimize_with_greedy": False, "mfdw_time_limit": 0})
    assert model.solve() and model.is_valid_solution() and model.get_objective_value() == 4
    assert model.solve_statistics["mfdw_status"] == "kTimeLimit"
    assert not isinstance(model.fd_model, mfdbounds.MFDWModel)


def test_mfdw_per_component():
    U = disjoint_union(funnel_with_central_edge(2), gap_instance())
    model = fp.MinFlowDecomp(U, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                             optimization_options={"optimize_with_greedy": False})
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 11
    assert all(isinstance(m.fd_model, mfdbounds.MFDWModel) for m in model._component_models)


def planted_node_weighted_dag(seed):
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
                                 optimization_options={**PLAIN_DAG, "optimize_with_mfdw": False},
                                 solver_options=SOLVER_OPTIONS, **kwargs)
    assert reference.solve()
    optimum = reference.get_objective_value()
    for options in [{}, {"optimize_with_mfdw": True}, {"optimize_with_mfdw": True, "optimize_with_greedy": False}]:
        model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=weight_type, optimization_options=options,
                                 solver_options=SOLVER_OPTIONS, **kwargs)
        assert model.solve() and model.is_valid_solution()
        assert model.get_objective_value() == optimum
        for path in model.get_solution()["paths"]:
            assert all(G.has_edge(u, v) for u, v in zip(path[:-1], path[1:]))


# ----------------------------------------------------------------------------------------------------------------------
# Exactness: on / off / default give the same optimum, HiGHS and Gurobi
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(30))
def test_same_optimum_on_off_default(seed, solver):
    G, weight_type, kwargs = random_variant(seed)
    optimum = plain_mfd_size(G, weight_type, **kwargs)
    for options in [{}, {"optimize_with_mfdw": False}, {"optimize_with_mfdw": True},
                    {"optimize_with_greedy": False}, {"optimize_with_mfdw": True, "optimize_with_greedy": False},
                    {**PLAIN_DAG, "optimize_with_mfdw": True}]:
        model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=weight_type, optimization_options=options,
                                 solver_options=solver_options(solver), **kwargs)
        assert model.solve(), options
        assert model.is_valid_solution(), options
        assert model.get_objective_value() == optimum, (options, model.solve_statistics.get("mfdw"))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(15))
def test_mfdw_accepted_decompositions_are_optimal(seed, solver):
    # Integer planted DAGs without the greedy: whenever the MFDW decomposition is accepted, it has the optimum size
    G, _, _ = random_planted_dag(100 + seed)
    optimum = plain_mfd_size(G, int)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=solver_options(solver),
                             optimization_options={"optimize_with_greedy": False})
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == optimum
    assert model.solve_statistics["mfdw_num_paths"] >= optimum
    if isinstance(model.fd_model, mfdbounds.MFDWModel):
        assert model.solve_statistics["mfdw_num_paths"] == optimum


def test_mfdw_merges_paths_of_the_same_weight():
    # one path of flow 6 with W = {3}: two paths of weight 3 on the same route, merged into one path of weight 6
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=6)
    G.add_edge("b", "c", flow=6)
    model = mfdbounds.MFDWModel(G, "flow", weights=[3], solver_options=SOLVER_OPTIONS)
    assert model.solve() and model.is_valid_solution()
    assert model.get_solution() == {"paths": [["a", "b", "c"]], "weights": [6]}

"""
The restricted-weight probe of MinFlowDecomp (optimize_with_restricted_weights_probe, flowpaths/utils/restrictedweights.py):
at every k of the loop, MFDW with exactly k paths and weights in a small set W; a solution is optimal.

- the candidate sets;
- with W = the weights of an optimal decomposition, the probe certifies the optimum at k = OPT, and never finds a
  decomposition below it;
- MinFlowDecomp has the same optimum with the probe on, off and at its default (with and without the greedy, MFDW and
  catfish; int and float weights; ignored edges, zero-flow edges, components), with HiGHS and Gurobi;
- the gates, the skips (MFDW already decided, no time) and the options.
"""

import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import mfdbounds, optimizationoptions
from flowpaths.utils import restrictedweights as rw

from test_contraction import random_graph, random_subpaths, gurobi_available

HIGHS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
GUROBI = {"external_solver": "gurobi", "threads": 1, "time_limit": 60}
SOLVERS = [HIGHS] + ([GUROBI] if gurobi_available() else [])
NO_GREEDY = {"optimize_with_greedy": False}
# The probe alone (no upper bound before the loop, no split weights), with all the time it needs
NO_SPLIT = {"use_split_weights_lowerbound": False, "optimize_with_split_weights": False}
PROBE = {"optimize_with_restricted_weights_probe": True, "restricted_weights_time_fraction": 1.0,
         "optimize_with_mfdw": False, "optimize_with_catfish": False, **NO_SPLIT}
OFF = {"optimize_with_restricted_weights_probe": False, "optimize_with_mfdw": False, "optimize_with_catfish": False,
       **NO_SPLIT}


def mfd(G, options, so=HIGHS, weight_type=int, **kwargs):
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=weight_type, optimization_options=options,
                             solver_options=so, **kwargs)
    model.solve()
    assert model.is_solved() and model.is_valid_solution(), options
    assert all(w > 0 for w in model.get_solution()["weights"])
    return model


def cases(seed):
    """A random graph, and variants with ignored edges, zero-flow edges, and two components."""
    rnd = random.Random(seed)
    G, paths, weights = random_graph(seed, n=rnd.randint(6, 14), num_paths=rnd.randint(3, 7), max_weight=rnd.choice([5, 20]))
    yield "plain", G, {}
    H = G.copy()
    nodes = list(nx.topological_sort(H))
    a, b = nodes[1], nodes[-2]
    if not H.has_edge(a, b):
        H.add_edge(a, b, flow=0)
        yield "zero_edge", H, {}
    e = rnd.choice(list(G.edges()))
    H = G.copy()
    H.edges[e]["flow"] = rnd.randint(0, 25)
    yield "ignored", H, {"elements_to_ignore": [e]}
    G2, _, _ = random_graph(seed + 7, n=6, num_paths=3, max_weight=9)
    U = nx.union(G, nx.relabel_nodes(G2, {v: f"b{v}" for v in G2.nodes()}))
    yield "components", U, {}


def test_candidate_weights():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 7), ("a", "b", 3), ("a", "c", 4), ("b", "d", 3), ("c", "d", 4), ("d", "t", 7), ("s", "t", 2)]:
        G.add_edge(u, v, flow=f)
    stG = fp.stDAG(G)
    flows = mfdbounds.get_constrained_flows(stG, "flow", [])
    assert rw.candidate_weights(stG, flows, "flows") == [2, 3, 4, 7]
    assert rw.candidate_weights(stG, flows, "flows_pow2") == [1, 2, 3, 4, 7]
    # in/out differences at a (7-3, 7-4), and at d
    assert rw.candidate_weights(stG, flows, "flows_diffs") == [2, 3, 4, 7]
    flows = mfdbounds.get_constrained_flows(stG, "flow", [("s", "t")])
    assert rw.candidate_weights(stG, flows, "flows") == [3, 4, 7]
    assert rw.candidate_weights(stG, flows, [5, 1, 5, 0]) == [1, 5]
    with pytest.raises(ValueError):
        rw.candidate_weights(stG, flows, "nonsense")
    # differences that are not flow values
    H = nx.DiGraph()
    for u, v, f in [("s", "a", 9), ("a", "b", 5), ("a", "c", 3), ("a", "d", 1), ("b", "t", 5), ("c", "t", 3), ("d", "t", 1)]:
        H.add_edge(u, v, flow=f)
    stH = fp.stDAG(H)
    flows = mfdbounds.get_constrained_flows(stH, "flow", [])
    assert rw.candidate_weights(stH, flows, "flows_diffs") == [1, 3, 4, 5, 6, 8, 9]
    assert rw._stages("flows, flows_diffs") == ["flows", "flows_diffs"]
    assert rw._stages([3, 1]) == [[3, 1]]
    assert rw._stages(["flows", [3, 1]]) == ["flows", [3, 1]]


@pytest.mark.parametrize("seed", range(40))
def test_probe_with_optimal_weights_certifies(seed):
    # With W = the weights of an optimal decomposition, the probe at k = OPT is feasible and certifies the optimum; it
    # never finds a decomposition below the optimum
    rnd = random.Random(seed)
    G, _, _ = random_graph(seed, n=rnd.randint(6, 14), num_paths=rnd.randint(3, 7), max_weight=rnd.choice([5, 20]))
    plain = mfd(G, {**NO_GREEDY, **OFF})
    optimum = plain.get_objective_value()
    W = sorted(set(plain.get_solution()["weights"]))
    model = mfd(G, {**NO_GREEDY, **PROBE, "restricted_weights_set": W, "optimize_with_component_split": False})
    assert model.get_objective_value() == optimum
    statuses = model.solve_statistics.get("restricted_weights_probe_status", [])
    for k, name, status, _ in statuses:
        assert name == "list"
        assert (status == "solved") == (k == optimum), statuses
    if any(k == optimum for k, _, _, _ in statuses):
        assert model.solve_statistics["restricted_weights_probe_certified"] == optimum
        assert isinstance(model.fd_model, mfdbounds.MFDWModel)


def test_probe_certifies_with_the_default_sets():
    # A seed where the default sets certify the optimum (no greedy, no MFDW, no catfish)
    certified = 0
    for seed in range(40):
        rnd = random.Random(seed)
        G, _, _ = random_graph(seed, n=rnd.randint(6, 14), num_paths=rnd.randint(3, 7), max_weight=20)
        model = mfd(G, {**NO_GREEDY, **PROBE})
        assert model.get_objective_value() == mfd(G, {**NO_GREEDY, **OFF}).get_objective_value()
        if "restricted_weights_probe_certified" in model.solve_statistics:
            certified += 1
            assert model.solve_statistics["restricted_weights_probe_certified_set"] in ("flows", "flows_diffs")
    assert certified >= 3


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("so", SOLVERS, ids=lambda s: s["external_solver"])
def test_same_optimum_on_off_default(seed, so):
    for name, G, kwargs in cases(seed):
        values = {}
        for config, options in [("off", {**NO_GREEDY, **OFF}), ("default", {}), ("no_greedy", NO_GREEDY),
                                ("probe", {**NO_GREEDY, **PROBE}), ("probe_greedy", PROBE),
                                ("probe_mfdw_catfish", {**NO_GREEDY, "optimize_with_restricted_weights_probe": True}),
                                ("probe_pow2", {**NO_GREEDY, **PROBE, "restricted_weights_set": "flows_pow2"})]:
            values[config] = mfd(G, options, so, **kwargs).get_objective_value()
        assert len(set(values.values())) == 1, (name, values)


@pytest.mark.parametrize("seed", range(8))
def test_float_weights_same_optimum(seed):
    for name, G, kwargs in cases(seed):
        values = set()
        for options in [{**NO_GREEDY, **OFF}, {**NO_GREEDY, **PROBE}, {}]:
            values.add(mfd(G, options, weight_type=float, **kwargs).get_objective_value())
        assert len(values) == 1, (seed, name, values)


def test_gates():
    G, paths, _ = random_graph(3, n=10, num_paths=5, max_weight=20)
    model = mfd(G, {**NO_GREEDY, **PROBE})
    assert model.solve_statistics["restricted_weights_probe"] == "on"
    model = mfd(G, NO_GREEDY)
    assert model.solve_statistics["restricted_weights_probe"] == "on"
    model = mfd(G, {**NO_GREEDY, "optimize_with_restricted_weights_probe": False})
    assert model.solve_statistics["restricted_weights_probe"] == "off: optimize_with_restricted_weights_probe = False"
    assert "restricted_weights_probe_calls" not in model.solve_statistics
    model = mfd(G, NO_GREEDY, weight_type=float)
    assert model.solve_statistics["restricted_weights_probe"] == "off: weight_type is not int"
    model = mfd(G, {**NO_GREEDY, **PROBE}, weight_type=float)
    assert model.solve_statistics["restricted_weights_probe"] == "on"
    constraints = random_subpaths(paths, 3, num=1)
    model = mfd(G, {**NO_GREEDY, **PROBE}, subpath_constraints=constraints)
    assert model.solve_statistics["restricted_weights_probe"] == "off: subpath constraints"
    H = G.copy()
    for u, v in H.edges():
        H[u][v]["flow"] *= 0.5
    model = mfd(H, {**NO_GREEDY, **PROBE}, weight_type=float)
    assert model.solve_statistics["restricted_weights_probe"] == "off: non-integer flow values"
    # the greedy meets the lower bound
    P = nx.DiGraph()
    P.add_edge("s", "a", flow=3)
    P.add_edge("a", "t", flow=3)
    model = mfd(P, {})
    assert model.solve_statistics["restricted_weights_probe"].startswith("off: the greedy decomposition")
    with pytest.raises(ValueError):
        mfd(G, {"optimize_with_restricted_weights_probe": "yes"})
    with pytest.raises(ValueError):
        mfd(G, {**NO_GREEDY, **PROBE, "restricted_weights_set": "nonsense"})


def test_skips():
    found_mfdw_skip = False
    # (the last ones: MFDW needs more paths than the optimum, so the search reaches the probe)
    for seed in [*range(30), 166, 442, 447]:
        rnd = random.Random(seed)
        G, _, _ = random_graph(seed, n=rnd.randint(6, 14), num_paths=rnd.randint(3, 7), max_weight=20)
        # no time for the probe: skipped, same optimum
        model = mfd(G, {**NO_GREEDY, **PROBE, "restricted_weights_time_fraction": 0})
        assert "restricted_weights_probe_calls" not in model.solve_statistics
        for _, _, reason in model.solve_statistics.get("restricted_weights_probe_skipped", []):
            assert reason == "no_time"
        # after MFDW (optimal or infeasible over a superset of W): skipped
        model = mfd(G, {**NO_GREEDY, **NO_SPLIT, "optimize_with_restricted_weights_probe": True, "optimize_with_catfish": False})
        skipped = model.solve_statistics.get("restricted_weights_probe_skipped", [])
        if skipped:
            assert all(reason.startswith("mfdw_") for _, _, reason in skipped)
            found_mfdw_skip = True
        if model.solve_statistics.get("mfdw_optimal"):
            # only the sets that are not within MFDW's weights (the flows are) are tried
            for _, name, _, _ in model.solve_statistics.get("restricted_weights_probe_status", []):
                assert name == "flows_diffs"
    assert found_mfdw_skip


def test_mfdw_decides():
    G, _, _ = random_graph(5, n=10, num_paths=5, max_weight=20)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=HIGHS)
    assert not model._mfdw_decides(3, [1])
    model._mfdw_run = ({1, 2, 4}, 5)
    model._bounds_statistics["mfdw_status"] = "kInfeasible"
    assert model._mfdw_decides(5, [1, 2])
    assert not model._mfdw_decides(6, [1, 2])
    assert not model._mfdw_decides(5, [1, 3])
    model._bounds_statistics["mfdw_status"] = "kTimeLimit"
    assert not model._mfdw_decides(5, [1, 2])
    model._bounds_statistics["mfdw_optimal"] = True
    assert model._mfdw_decides(9, [1, 2])


def test_options_are_registered():
    for key in ["optimize_with_restricted_weights_probe", "restricted_weights_set", "restricted_weights_time_fraction",
                "restricted_weights_time_limit"]:
        assert key in optimizationoptions.OPTIMIZATION_OPTIONS


def test_set_time_limit():
    from flowpaths.utils import solverwrapper as sw
    for so in SOLVERS:
        solver = sw.SolverWrapper(**so)
        solver.set_time_limit(3.5)
        assert solver.time_limit == 3.5
        with pytest.raises(ValueError):
            solver.set_time_limit(0)


@pytest.fixture(autouse=True)
def _without_affine_decomposition(monkeypatch):
    # These tests inspect the loop over k of MinFlowDecomp, which the route-exchange decomposition (default on for
    # small integer instances, solved before the loop) would bypass; it is tested in test_affine_decomposition.py
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_affine_decomposition", False)

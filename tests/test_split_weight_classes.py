"""
Tests of the cut scan (use_split_cut_scan_lowerbound) and the saturated weight classes
(optimize_with_split_weight_classes) of MinFlowDecomp, flowpaths/utils/splitcutscan.py and splitclasses.py: independent
exhaustive path enumeration, the hard-instance gate, time limits, and the same optimum on vs off with HiGHS and Gurobi.
"""
from functools import lru_cache
from types import SimpleNamespace
import random
import time

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import splitclasses, splitcutscan
from flowpaths.utils.splitweights import one_crossing_cuts
from flowpaths.utils.splitfreecover import _anchor_free_cover

@pytest.fixture(autouse=True)
def _extended_mode(monkeypatch):
    """These tests are about optimizations that are only in the mode "extended" with CP-SAT and Gurobi."""
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")


def optimum(G):
    edges=list(G.edges)
    sources=[v for v in G if not G.in_degree(v)];sinks=[v for v in G if not G.out_degree(v)]
    paths=[tuple(edges.index(e) for e in zip(p,p[1:])) for s in sources for t in sinks for p in nx.all_simple_paths(G,s,t)]
    @lru_cache(None)
    def visit(residual):
        if not any(residual):return 0
        positive=[e for e,f in enumerate(residual) if f]
        choices={e:[p for p in paths if e in p and all(residual[a] for a in p)] for e in positive}
        pivot=min(positive,key=lambda e:len(choices[e]));answer=10**6
        for p in choices[pivot]:
            for w in range(1,min(residual[e] for e in p)+1):
                new=list(residual)
                for e in p:new[e]-=w
                answer=min(answer,1+visit(tuple(new)))
        return answer
    return visit(tuple(G.edges[e]['flow'] for e in edges))


def serial(A,B):
    assert sum(A)==sum(B)
    G=nx.DiGraph()
    for label,values,u,v in [('a',A,'s','m'),('b',B,'m','t')]:
        for i,w in enumerate(values):
            G.add_edge(u,label+str(i),flow=w);G.add_edge(label+str(i),v,flow=w)
    return G


def tiny_graphs():
    rng=random.Random(20261122);graphs=[]
    for _ in range(60):
        G=nx.DiGraph()
        for __ in range(rng.randint(2,5)):
            p=[0]+[v for v in range(1,4) if rng.random()<.5]+[4];w=rng.randint(1,2)
            for e in zip(p,p[1:]):G.add_edge(*e,flow=G.get_edge_data(*e,default={}).get('flow',0)+w)
        graphs.append(nx.relabel_nodes(G,str))
    for _ in range(60):
        F=rng.randint(5,10)
        def parts():
            cuts=[0]+sorted(rng.sample(range(1,F),rng.randint(1,min(3,F-1))))+[F]
            return [b-a for a,b in zip(cuts,cuts[1:])]
        graphs.append(serial(parts(),parts()))
    graphs.extend([serial([4,7,10],[5,5,11]),serial([4,7,10,20],[5,5,14,17]),serial([4,4],[2,2,2,2])])
    return graphs


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("prune", [False, True])
def test_native_classes_against_exhaustive_paths(solver, prune):
    tested = excluded = 0
    for G in tiny_graphs():
        data = splitclasses._problem(G, "flow", float("inf"))
        opt = optimum(G)
        for name, values, edges in one_crossing_cuts(data["H"], data["positive"], with_edges=True):
            C = [e for e in edges if e in data["positive"]]
            _, W, Q = _anchor_free_cover(data["H"], data["positive"], C, with_antichain=True)
            if not W or W % 2 or W > 10:
                continue
            k = len(C) + W // 2
            result = splitclasses.solve_saturated_classes(G, "flow", C, Q, k,
                solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-6, "time_limit": 3}, prune=prune)
            expected = opt <= k <= data["total"]
            assert result["status"] == ("feasible" if expected else "infeasible"), (k, opt, result)
            if expected:
                explained = {e: 0 for e in G.edges}
                for w, path in result["paths"]:
                    assert w > 0 and isinstance(w, int)
                    for e in zip(path, path[1:]):
                        explained[e] += w
                assert explained == {e: G.edges[e]["flow"] for e in G.edges}
            tested += 1
            excluded += not expected
    assert tested >= 75 and excluded >= 3


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_normal_entry_matches_exhaustive_paths(solver):
    for G in tiny_graphs()[::4]:
        opt = optimum(G)
        for option in ("use_split_cut_scan_lowerbound", "optimize_with_split_weight_classes"):
            model = fp.MinFlowDecomp(G, "flow", weight_type=int,
                optimization_options={option: True},
                solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-6, "time_limit": 5})
            assert model.solve() and model.is_valid_solution()
            assert len(model.get_solution()["paths"]) == opt


def saturated_example():
    G = serial([4, 7, 10, 20], [5, 5, 14, 17])
    C = list(G.out_edges("s"))
    Q = [("m", "b0"), ("m", "b1")]
    return G, C, Q, 5


@pytest.mark.parametrize("zero_structure", [False, True])
def test_pair_certificate_and_zero_support(zero_structure):
    G, C, Q, k = saturated_example()
    if zero_structure:
        G.add_node("isolated")
        G.add_edge("zero_a", "zero_b", flow=0)
        G.add_edge("s", "zero_c", flow=0)
        G.add_edge("zero_c", "t", flow=0)
    result = splitclasses.solve_saturated_classes(G, "flow", C, Q, k,
        solver_options={"external_solver": "highs", "threads": 1, "tolerance": 1e-6})
    assert result["status"] == "infeasible"
    # An independent sparse-subset proof: each 5-carrier is 1 or5; anchor20
    # must split because every downstream edge is <=17; no pair sums to20.
    sums = {0}
    for w in [4, 7, 10, 20]:
        sums |= {s + w for s in sums}
    domain = {5 - s for s in sums if 0 < 5 - s <= 19}
    assert domain == {1, 5} and 20 not in {x + y for x in domain for y in domain}


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_auxiliary_cutoff_cannot_exclude_a_feasible_four_path_instance(solver):
    graph = serial([4, 4], [2, 2, 2, 2])
    cut = list(graph.out_edges("s"))
    antichain = list(graph.out_edges("m"))
    options = {"external_solver": solver, "threads": 1, "time_limit": 10}
    unrestricted = splitclasses.solve_saturated_classes(graph, "flow", cut, antichain, 4, solver_options=options)
    assert unrestricted["status"] == "feasible"
    limited = splitclasses.solve_saturated_classes(graph, "flow", cut, antichain, 4,
                                                    solver_options={**options, "objective_cutoff": -1})
    assert limited["status"] in ("unknown", "feasible")


@pytest.mark.parametrize("mutation", ["bad_cut", "comparable_q", "nonmandatory", "fractional", "nonconserved"])
def test_reject_invalid_premises(mutation):
    G, C, Q, k = saturated_example()
    if mutation == "bad_cut": C[-1] = ("m", "b3")
    if mutation == "comparable_q": Q[1] = ("b0", "t")
    if mutation == "nonmandatory": Q = [("s", "a0"), ("s", "a1")]
    if mutation == "fractional": G.edges[C[0]]["flow"] = 4.5
    if mutation == "nonconserved": G.edges[C[0]]["flow"] = 5
    with pytest.raises(ValueError):
        splitclasses.solve_saturated_classes(G, "flow", C, Q, k)


def test_expired_and_resource_caps_are_unknown():
    G, C, Q, k = saturated_example()
    assert splitclasses.solve_saturated_classes(G, "flow", C, Q, k, deadline=0)["status"] == "unknown"
    G = serial([4, 4], [2, 2, 2, 2]); C = list(G.out_edges("s")); Q = list(G.out_edges("m"))
    assert splitclasses.solve_saturated_classes(G, "flow", C, Q, 4, max_values=0)["status"] == "unknown"
    assert splitclasses.solve_saturated_classes(G, "flow", C, Q, 4, max_columns=1)["status"] == "unknown"


@pytest.mark.parametrize("name,value", [("split_cut_scan_time_limit", -1), ("split_cut_scan_time_limit", float("nan")),
    ("split_weight_classes_time_limit", float("inf")), ("split_cut_scan_max_extra", 0),
    ("split_weight_classes_max_values", 3.5), ("split_weight_classes_max_columns", True),
    ("optimize_with_split_weight_classes", 1), ("use_split_cut_scan_lowerbound", "yes")])
def test_invalid_options(name, value):
    G, _, _, _ = saturated_example()
    with pytest.raises(ValueError, match=name):
        fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options={name: value}).solve()


@pytest.mark.parametrize("scope", ["float_weights", "ignored", "constraints"])
def test_dispatch_scope_guard(scope):
    G, C, Q, k = saturated_example()
    model = SimpleNamespace(G=G, flow_attr="flow", weight_type=float if scope == "float_weights" else int,
        subpath_constraints=[["s", "a0", "m"]] if scope == "constraints" else [],
        edges_to_ignore=[C[0]] if scope == "ignored" else [], _bounds_statistics={},
        optimization_options={"use_split_cut_scan_lowerbound": True}, _incumbent_upper_bound=lambda: None)
    assert splitcutscan.mfd_lower_bound(model, 4) == 4
    assert model._bounds_statistics["split_cut_scan_scope"] == "out of scope"


@pytest.mark.parametrize("build_cost,expected_limit", [(5, 5), (11, None)])
def test_real_inner_build_deducts_native_budget(monkeypatch, build_cost, expected_limit):
    G = serial([4, 4], [2, 2, 2, 2]); C = list(G.out_edges("s")); Q = list(G.out_edges("m"))
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(splitclasses, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    real = splitclasses.SolverWrapper
    observed = []
    class ChargingWrapper(real):
        def __init__(self, **options):
            super().__init__(**options)
            clock.now += build_cost
        def optimize(self):
            observed.append(self.time_limit)
        def get_model_status(self):
            return "kInfeasible"
        def has_feasible_solution(self):
            return False
    monkeypatch.setattr(splitclasses, "SolverWrapper", ChargingWrapper)
    result = splitclasses.solve_saturated_classes(G, "flow", C, Q, 4,
        solver_options={"external_solver": "highs", "threads": 1, "time_limit": 10})
    if expected_limit is None:
        assert not observed and result["status"] == "unknown"
    else:
        assert observed == [expected_limit]


def test_off_defaults_do_not_prepare(monkeypatch):
    G, _, _, _ = saturated_example()
    monkeypatch.setattr(splitcutscan, "_prepare", lambda *args: pytest.fail("default prepared new stage"))
    model = fp.MinFlowDecomp(G, "flow", weight_type=int,
        solver_options={"external_solver": "highs", "threads": 1, "time_limit": 10})
    assert model.solve() and len(model.get_solution()["paths"]) == 6
    assert model.solve_statistics["hard_mfd"]["use_split_cut_scan_lowerbound"].startswith("off: width")


def test_deadline_preprocessing_never_starts_native(monkeypatch):
    G, C, Q, k = saturated_example()
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(splitclasses, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    original = splitclasses._problem
    def slow_problem(*args):
        result = original(*args)
        clock.now += 11
        return result
    monkeypatch.setattr(splitclasses, "_problem", slow_problem)
    monkeypatch.setattr(splitclasses, "SolverWrapper", lambda **kw: pytest.fail("native model after preprocessing deadline"))
    result = splitclasses.solve_saturated_classes(G, "flow", C, Q, k, solver_options={"time_limit": 10})
    assert result["status"] == "unknown"


def test_class_timeout_preserves_fresh_fallback_budget(monkeypatch):
    from flowpaths.utils import splitfreecover, splitweights
    import importlib
    module = importlib.import_module("flowpaths.minflowdecomp")
    clock = SimpleNamespace(now=100.0)
    timer = SimpleNamespace(perf_counter=lambda: clock.now)
    monkeypatch.setattr(splitcutscan, "time", timer)
    monkeypatch.setattr(splitclasses, "time", timer)
    monkeypatch.setattr(module, "time", timer)
    monkeypatch.setattr(splitfreecover, "time", timer)
    G = serial([4, 4], [2, 2, 2, 2])
    model = fp.MinFlowDecomp(G, "flow", weight_type=int,
        optimization_options={"optimize_with_split_weight_classes": True}, solver_options={"time_limit": 20})
    model.solve_time_start = 100.0
    monkeypatch.setattr(model, "_incumbent_upper_bound", lambda: None)
    data = splitclasses._problem(G, "flow", 105)
    C = list(G.out_edges("s")); Q = list(G.out_edges("m"))
    data.update(lower=4, candidates=[dict(name="test", anchor=C, antichain=Q, t=2, W=4)])
    model._split_cut_scan_data = data
    def timeout(data, prepared, options, deadline, max_columns):
        assert deadline == 105
        clock.now = 105
        return dict(status="unknown", reason="time limit")
    monkeypatch.setattr(splitclasses, "_solve_prepared", timeout)
    observed = []
    def fallback(parent, k):
        observed.append(parent.time_limit - parent.solve_time_elapsed)
        return None, None
    monkeypatch.setattr(splitfreecover, "mfd_decide_k", fallback)
    monkeypatch.setattr(splitweights, "mfd_decide_k", fallback)
    assert model._decide_split_k(4, True, True, True) == (None, None)
    assert observed == [15, 15]


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("name,optimum_count,stage", [
    ("sim-v20-p18-l15-w5000-18.graph", 18, "scan"),
    ("sim-v20-p16-l13-w5000-14.graph", 16, "classes"),
])
def test_focused_raw_graph_regression(solver, name, optimum_count, stage):
    from pathlib import Path
    path = Path(__file__).parent / "data" / "saturated_classes" / name
    rows = [line.split() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    G = nx.DiGraph()
    G.add_nodes_from(map(str, range(int(rows[0][0]))))
    G.add_edges_from((u, v, {"flow": int(f)}) for u, v, f in rows[1:])
    model = fp.MinFlowDecomp(G, "flow", weight_type=int,
        optimization_options={"use_split_cut_scan_lowerbound": True,
                              "optimize_with_split_weight_classes": stage == "classes"},
        solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-6, "time_limit": 10})
    assert model.solve() and model.is_valid_solution(), model.solve_statistics
    assert len(model.get_solution()["paths"]) == optimum_count
    if stage == "scan":
        proofs = model.solve_statistics["split_cut_scan_pair_exclusions"]
        assert any(p["cut"].startswith("level") and p["k"] == 17 for p in proofs)
    else:
        assert any(p["status"] == "infeasible" and p["k"] == 15
                   for p in model.solve_statistics["split_weight_class_decisions"])


@pytest.fixture(autouse=True)
def _without_affine_decomposition(monkeypatch):
    # the route-exchange decomposition (before the loop) would solve the small instances without these stages
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_affine_decomposition", False)


def raw_graph(name):
    from pathlib import Path
    path = Path(__file__).parent / "data" / "saturated_classes" / name
    rows = [line.split() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    G = nx.DiGraph()
    G.add_nodes_from(map(str, range(int(rows[0][0]))))
    G.add_edges_from((u, v, {"flow": int(f)}) for u, v, f in rows[1:])
    return G


def test_hard_instance_gate():
    G = raw_graph("sim-v20-p18-l15-w5000-18.graph")  # width 14, greedy 34, lower bound 15
    highs = {"external_solver": "highs"}  # (off by default with CP-SAT)

    def decisions(**options):
        model = fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options=options, solver_options=highs)
        model.get_lowerbound_k()
        model._hard_mfd_applies("optimize_with_split_weight_classes",
                                model.optimization_options.get("optimize_with_split_weight_classes"))
        return model._bounds_statistics["hard_mfd"]
    assert decisions() == {"use_split_cut_scan_lowerbound": "on", "optimize_with_split_weight_classes": "on"}
    assert decisions(use_split_cut_scan_lowerbound=False)["use_split_cut_scan_lowerbound"].endswith("= False")
    assert decisions(hard_mfd_min_width=15)["optimize_with_split_weight_classes"] == "off: width 14 < 15"
    assert decisions(hard_mfd_min_gap=20)["optimize_with_split_weight_classes"] == "off: greedy gap 19 < 20"
    assert decisions(hard_mfd_max_edges=10)["optimize_with_split_weight_classes"] == "off: more than 10 edges"
    model = fp.MinFlowDecomp(G, "flow", weight_type=float, solver_options=highs)
    model.get_lowerbound_k()
    assert model._bounds_statistics["hard_mfd"]["use_split_cut_scan_lowerbound"] == "off: weight_type is not int"
    model = fp.MinFlowDecomp(G, "flow", weight_type=int, solver_options=highs, subpath_constraints=[[("0", "1")]] if G.has_edge("0", "1")
                             else [[next(iter(G.edges))]])
    model.get_lowerbound_k()
    assert model._bounds_statistics["hard_mfd"]["use_split_cut_scan_lowerbound"] == "off: subpath constraints"


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_default_on_hard_raw_graph(solver):
    # default (None): the gate applies; the cut scan certifies OPT 18 (it times out at 60 s without it)
    model = fp.MinFlowDecomp(raw_graph("sim-v20-p18-l15-w5000-18.graph"), "flow", weight_type=int,
                             solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-6,
                                             "time_limit": 30})
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 18
    assert model.solve_statistics["split_cut_scan_lowerbound"] == 18


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
def test_same_optimum_on_off_default(solver):
    from test_contraction import random_graph
    graphs = [random_graph(seed, max_weight=12)[0] for seed in range(25)] + tiny_graphs()[::6]
    for G in graphs:
        objectives = []
        for option in (True, False, None):
            model = fp.MinFlowDecomp(G, "flow", weight_type=int,
                optimization_options={"use_split_cut_scan_lowerbound": option,
                                      "optimize_with_split_weight_classes": option,
                                      "optimize_with_catfish": False, "optimize_with_mfdw": False},
                solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-6, "time_limit": 20})
            assert model.solve() and model.is_valid_solution()
            objectives.append(model.get_objective_value())
        assert len(set(objectives)) == 1, objectives


@pytest.mark.parametrize("params,expected", [({"Cutoff": -1}, "unknown"), ({}, "infeasible")])
def test_native_infeasibility_under_cutoff_is_unknown(monkeypatch, params, expected):
    # research-branch fix ac81c57: the auxiliary objective is zero, so an infeasible verdict under an objective cutoff
    # may exclude a feasible k; it must stay unknown
    G = serial([4, 4], [2, 2, 2, 2]); C = list(G.out_edges("s")); Q = list(G.out_edges("m"))
    real = splitclasses.SolverWrapper

    class InfeasibleWrapper(real):
        def optimize(self):
            pass

        def get_model_status(self):
            return "kInfeasible"

        def has_feasible_solution(self):
            return False
    monkeypatch.setattr(splitclasses, "SolverWrapper", InfeasibleWrapper)
    result = splitclasses.solve_saturated_classes(G, "flow", C, Q, 4,
        solver_options={"external_solver": "highs", "threads": 1, "time_limit": 10, "gurobi_params": params})
    assert result["status"] == expected

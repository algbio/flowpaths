"""Exact small witnesses for the October 2026 correctness audit."""
import math
import os

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import subpathused


SOLVERS = os.environ.get("AUDIT_SOLVERS", "highs").split(",")


def options(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 10, "tolerance": 1e-6}


def diamond():
    G = nx.DiGraph()
    for u, v, f, length in [("s", "a", 0, 0), ("a", "v", 0, 1),
                             ("s", "b", 1, 1), ("b", "v", 1, 1), ("v", "t", 1, 1)]:
        G.add_edge(u, v, flow=f, length=length)
    return G


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("kind", ["default", "auto", "all"])
@pytest.mark.parametrize("zero_only", [False, True])
def test_zero_length_elements_do_not_imply_edge_coverage(solver, weight_type, kind, zero_only):
    G = diamond()
    cfg = {} if kind == "default" else {"mode": "auto"}
    if kind == "all":
        cfg.update({key: True for key in ["optimize_with_constraint_gap_filling", "optimize_with_given_weights_safety",
                    "optimize_with_k_cover_safety", "optimize_with_cover_safety", "optimize_with_safe_lists_extension",
                    "optimize_with_coverage_propagation", "optimize_with_private_edge_bounds",
                    "optimize_with_constraint_clique_cuts", "optimize_with_disaggregated_subpath_constraints"]})
    constraint = [("s", "a")] if zero_only else [("s", "a"), ("v", "t")]
    m = fp.kLeastAbsErrors(G, "flow", k=1, weight_type=weight_type,
                           subpath_constraints=[constraint], subpath_constraints_coverage_length=1,
                           length_attr="length", optimization_options=cfg, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(0, abs=2e-6)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("all_zero", [False, True])
def test_optional_zero_length_constraints_at_fraction_one(solver, all_zero):
    G = diamond()
    constraints = [[("s", "a")], [("v", "t")]]
    if all_zero:
        G.edges["v", "t"]["length"] = 0
    m = fp.kLeastAbsErrors(G, "flow", k=1, weight_type=int, subpath_constraints=constraints,
                           subpath_constraints_used_length=1, length_attr="length",
                           optimization_options={"mode": "auto"}, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(0, abs=2e-6)
    assert subpathused.requirement([0, 1], used_length=1) == (1, True)
    assert subpathused.requirement([0, 0], used_length=1) == (0, True)


@pytest.mark.parametrize("solver", SOLVERS)
def test_zero_length_min_flow_cover_and_constraint_flow_gates(solver):
    G = diamond()
    constraints = [[("s", "a"), ("v", "t")]]
    common = dict(subpath_constraints=constraints, subpath_constraints_coverage_length=1,
                  length_attr="length", solver_options=options(solver))
    cover = fp.kPathCover(G, k=1, elements_to_ignore=[("s", "a"), ("a", "v")],
                          optimization_options={"mode": "auto", "optimize_with_min_flow_cover": True}, **common)
    assert cover.solve() and cover.is_valid_solution()
    mfd = fp.MinFlowDecomp(G, "flow", weight_type=int,
                           optimization_options={"mode": "auto", "check_constraint_flow_feasibility": True,
                                                 "use_constrained_width_lowerbound": True}, **common)
    assert mfd.solve() and mfd.is_valid_solution()
    assert len(mfd.get_solution()["paths"]) == 1


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("factor", [0.1, 0.5, 1, 2])
@pytest.mark.parametrize("given", [False, True])
def test_mpe_slack_bounds_with_length_factors(solver, factor, given):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    G.add_edge("b", "c", flow=3)
    kwargs = {"solution_weights_superset": [2]} if given else {}
    m = fp.kMinPathError(G, "flow", k=1, weight_type=int,
                         path_length_ranges=[(0, 100)], path_length_factors=[factor],
                         solver_options=options(solver), **kwargs)
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(math.ceil(1 / factor - 1e-9))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("tight", [False, True])
def test_mpe_slack_bound_for_large_constraint_minimum(solver, cyclic, tight):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    cls = fp.kMinPathErrorCycles if cyclic else fp.kMinPathError
    kwargs = {"subset_constraints": [[("a", "b")]], "subset_constraints_min_weight": 10} if cyclic else {
        "subpath_constraints": [[("a", "b")]], "subpath_constraints_min_weight": 10}
    m = cls(G, "flow", k=1, weight_type=int, solver_options=options(solver),
            optimization_options={"optimize_with_tight_weight_bounds": tight}, **kwargs)
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(9)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cyclic", [False, True])
def test_least_squares_keeps_large_constraint_minimum(solver, cyclic):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1.5)
    cls = fp.kLeastSquaresCycles if cyclic else fp.kLeastSquares
    constraints = {"subset_constraints": [[("a", "b")]], "subset_constraints_min_weight": 10} if cyclic else {
        "subpath_constraints": [[("a", "b")]], "subpath_constraints_min_weight": 10}
    m = cls(G, "flow", k=1, weight_type=int, solver_options=options(solver), **constraints)
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(8.5**2)


@pytest.mark.parametrize("solver", SOLVERS)
def test_mpe_annotation_with_large_novel_minimum(solver):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    m = fp.kMinPathError(G, "flow", k=1, weight_type=int,
                         annotated_paths=[["a", "b"]], annotated_paths_weights=[10],
                         annotated_paths_cover_constraints=False, subpath_constraints=[[("a", "b")]],
                         subpath_constraints_min_weight=10, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(19)


@pytest.mark.parametrize("solver", SOLVERS)
def test_mpe_decay_with_length_factor(solver):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    G.add_edge("b", "c", flow=3)
    # Gains .01,.1: independent enumeration over integer w gives min s=7.
    expected = min(math.ceil(max(abs(1 - .01*w), abs(3 - .1*w)) / .1 - 1e-9) for w in range(301))
    m = fp.kMinPathError(G, "flow", k=1, weight_type=int, coverage_decay=.1,
                         path_length_ranges=[(0, 100)], path_length_factors=[.1],
                         solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(expected)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("tight", [False, True])
def test_fractional_observation_decay_keeps_integer_weight(solver, tight):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=.5)
    m = fp.kMinPathError(G, "flow", k=1, weight_type=int, coverage_decay=.1,
                         optimization_options={"optimize_with_tight_weight_bounds": tight},
                         solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(0, abs=2e-6)
    assert m.get_solution()["weights"] == [5]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("value", [0.5, 1.5, 2.25])
def test_fractional_lae_errors_with_integer_weights(solver, cyclic, value):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=value)
    cls = fp.kLeastAbsErrorsCycles if cyclic else fp.kLeastAbsErrors
    m = cls(G, "flow", k=1, weight_type=int, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(min(value % 1, 1 - value % 1), abs=2e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_given_lae_weights_can_overexplain_shared_edge(solver):
    G = nx.DiGraph()
    G.add_edges_from([("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")], flow=1.5)
    m = fp.kLeastAbsErrors(G, "flow", k=2, weight_type=int, solution_weights_superset=[10, 10],
                           subpath_constraints=[[("s", "a")], [("s", "b")]], solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(4 * 8.5 + 18.5)


@pytest.mark.parametrize("solver", SOLVERS)
def test_fractional_lae_ragg_does_not_round_lower_bound(solver):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1.25)
    m = fp.kLeastAbsErrors(G, "flow", k=1, weight_type=int,
                           optimization_options={"optimize_with_given_weights_safety": True,
                                                 "given_weights_safety_deferral_time": 0},
                           solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(.25)
    assert not m._given_weights_safety_instance()["objective_integral"]
    assert m.solve_statistics["given_weights_safety_lower_bound"] <= .25 + 1e-6


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("values,annotation", [((1.5, 2.5), 0.25), ((0.5, 1.5), 1.25)])
@pytest.mark.parametrize("selection", [False, True])
def test_fractional_annotation_residual_and_selection(solver, values, annotation, selection):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=values[0])
    G.add_edge("b", "c", flow=values[1])
    expected = min(sum(abs(f - annotation - w) for f in values) for w in range(5))
    out = []
    for residual in [False, True]:
        m = fp.kLeastAbsErrors(G, "flow", k=1, weight_type=int,
                               annotated_paths=[["a", "b", "c"]], annotated_paths_weights=[annotation],
                               novel_path_required_subpaths=[[["a", "b", "c"]]],
                               optimization_options={"mode": "auto", "optimize_with_annotated_residual": residual,
                                                     "optimize_with_annotated_path_selection": selection},
                               solver_options=options(solver))
        assert m.solve() and m.is_valid_solution()
        out.append(m.get_objective_value())
    assert out == pytest.approx([expected, expected], abs=2e-6)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
def test_ignored_cyclic_bridge_can_repeat(solver, weight_type):
    G = nx.DiGraph()
    G.add_edges_from([("s", "h"), ("h", "a"), ("a", "b"), ("b", "h"),
                      ("a", "c"), ("c", "h"), ("h", "t")], flow=1)
    ignored = [e for e in G.edges if e not in [("a", "b"), ("a", "c")]]
    m = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=weight_type,
                             elements_to_ignore=ignored, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert len(m.get_solution()["walks"]) == 1


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("contract", [{"walk_multiplicity_cap": 3}, {"walk_positive_weight_floor": .5}])
def test_explicit_cyclic_contract_keeps_fractional_exact_walk(solver, contract):
    G = nx.DiGraph()
    for u, v, flow in [("s", "a", 0), ("a", "b", 1), ("b", "a", 1),
                       ("a", "c", 1.5), ("c", "a", 1.5), ("a", "t", 0)]:
        G.add_edge(u, v, flow=flow)
    m = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=float,
                             elements_to_ignore=[("s", "a"), ("a", "t")],
                             optimization_options=contract, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_solution()["weights"] == pytest.approx([.5])
    assert m.solve_statistics["walk_domain_completeness_certified"]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cls", [fp.kLeastAbsErrorsCycles, fp.kLeastSquaresCycles, fp.kMinPathErrorCycles])
def test_noisy_integer_walk_may_overexplain_observed_corridor(solver, cls):
    G = nx.DiGraph()
    G.add_edges_from([("s", "h"), ("h", "a"), ("a", "b"), ("b", "h"),
                      ("a", "c"), ("c", "h"), ("h", "t")], flow=1)
    counted = {("h", "a"), ("a", "b"), ("a", "c")}
    m = cls(G, "flow", k=1, weight_type=int,
            subset_constraints=[[("a", "b"), ("a", "c")]],
            elements_to_ignore=list(set(G.edges) - counted),
            optimization_options={"walk_multiplicity_cap": 2}, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(1, abs=2e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_zero_weight_subset_witness_keeps_support(solver):
    G = nx.DiGraph()
    G.add_edges_from([("s", "h"), ("h", "a"), ("a", "b"), ("b", "h"),
                      ("a", "c"), ("c", "h"), ("h", "t")], flow=0)
    m = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=int,
                             subset_constraints=[[("a", "b"), ("a", "c")]], subset_constraints_min_weight=0,
                             solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_solution()["weights"] == [0]


@pytest.mark.parametrize("solver", SOLVERS)
def test_zero_explicit_cap_forbids_acyclic_edges(solver):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    m = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=int,
                             optimization_options={"walk_multiplicity_cap": 0}, solver_options=options(solver))
    assert not m.solve()
    assert m.solver.get_model_status() == m.solver.infeasible_status


@pytest.mark.parametrize("solver", SOLVERS)
def test_exact_ignored_walk_keeps_large_given_weight_without_tight_bounds(solver):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=0)
    m = fp.kFlowDecompCycles(G, "flow", k=1, weight_type=int, elements_to_ignore=[("a", "b")],
                             optimization_options={"given_weights": [10], "optimize_with_tight_weight_bounds": False},
                             solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_solution()["weights"] == [10]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cls", [fp.kFlowDecomp, fp.kFlowDecompCycles, fp.kLeastAbsErrors,
                                  fp.kLeastAbsErrorsCycles, fp.kMinPathError, fp.kMinPathErrorCycles,
                                  fp.kLeastSquares, fp.kLeastSquaresCycles])
def test_all_ignored_edges_allow_positive_constraint_witness(solver, cls):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=0)
    cyclic = cls.__name__.endswith("Cycles")
    constraints = {"subset_constraints": [[("a", "b")]], "subset_constraints_min_weight": 3} if cyclic else {
        "subpath_constraints": [[("a", "b")]], "subpath_constraints_min_weight": 3}
    m = cls(G, "flow", k=1, weight_type=int, elements_to_ignore=[("a", "b")],
            solver_options=options(solver), **constraints)
    assert m.solve() and m.is_valid_solution()
    assert m.get_solution()["weights"][0] >= 3


def probe_graph():
    G = nx.DiGraph()
    for path, weight in [(["S1", "v1", "v2", "v5", "T0"], 4),
                         (["S1", "v0", "v2", "T0"], 3), (["S0", "v2", "T0"], 2)]:
        for edge in zip(path, path[1:]):
            G.add_edge(*edge, flow=G.edges[edge]["flow"] + weight if G.has_edge(*edge) else weight)
    return G


@pytest.mark.parametrize("solver", SOLVERS)
def test_prebuild_probe_avoids_layered_constructor(solver, monkeypatch):
    from flowpaths.utils import restrictedweights

    def no_build(*args, **kwargs):
        pytest.fail("A compact certificate should precede the layered constructor")

    original = restrictedweights.candidate_weights

    def cheap_first(*args, **kwargs):
        assert args[4] == "flows", "The unused second candidate tier should remain deferred"
        return original(*args, **kwargs)

    m = fp.MinFlowDecomp(probe_graph(), "flow", weight_type=int,
                         optimization_options={"optimize_with_restricted_weights_probe": True,
                                               "restricted_weights_prebuild": True,
                                               "restricted_weights_lazy_candidates": True},
                         solver_options=options(solver))
    monkeypatch.setattr(m, "_new_kflowdecomp_model", no_build)
    monkeypatch.setattr(restrictedweights, "candidate_weights", cheap_first)
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == 3
    assert m.solve_statistics["restricted_weights_prebuild_solved"] == 3


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("failure", ["infeasible", "budget", "size"])
def test_failed_prebuild_probe_keeps_full_model(solver, failure):
    cfg = {"optimize_with_restricted_weights_probe": True, "restricted_weights_prebuild": True,
           "restricted_weights_set": [99] if failure == "infeasible" else "flows"}
    if failure == "budget":
        cfg["restricted_weights_time_fraction"] = 0
    if failure == "size":
        cfg["restricted_weights_max_candidates"] = 1
    m = fp.MinFlowDecomp(probe_graph(), "flow", weight_type=int,
                         optimization_options=cfg, solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == 3
    assert m.solve_statistics["layered_models_built"] >= 1


@pytest.mark.parametrize("solver", SOLVERS)
def test_mfdw_build_consumes_native_solver_budget(solver, monkeypatch):
    from flowpaths.utils import mfdbounds, solverwrapper
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=1)
    model = mfdbounds.MFDWModel(G, "flow", weights=[1], solver_options={**options(solver), "time_limit": 1})
    original_add = solverwrapper.SolverWrapper.add_variables
    original_optimize = solverwrapper.SolverWrapper.optimize
    limits = []

    def simulated_build(self, *args, **kwargs):
        result = original_add(self, *args, **kwargs)
        model._budget_started -= .75  # deterministic elapsed-build witness, no sleep
        return result

    def record_limit(self):
        limits.append(self.time_limit)
        return original_optimize(self)

    monkeypatch.setattr(solverwrapper.SolverWrapper, "add_variables", simulated_build)
    monkeypatch.setattr(solverwrapper.SolverWrapper, "optimize", record_limit)
    assert model.solve() and model.is_valid_solution()
    assert limits and 0 < limits[0] <= .25
    assert model.solve_statistics["mfdw_build_time"] >= .75


@pytest.mark.parametrize("solver", SOLVERS)
def test_mfdw_build_timeout_is_unknown_and_keeps_exact_fallback(solver, monkeypatch):
    from flowpaths.utils import solverwrapper
    original = solverwrapper.SolverWrapper.add_variables

    def bounded_build(self, *args, **kwargs):
        if kwargs.get("name_prefix") == "mfdw_x":
            raise solverwrapper.ModelBuildTimeLimitError("simulated compact build deadline")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(solverwrapper.SolverWrapper, "add_variables", bounded_build)
    model = fp.MinFlowDecomp(probe_graph(), "flow", weight_type=int,
                             optimization_options={"optimize_with_restricted_weights_probe": True,
                                                   "restricted_weights_prebuild": True},
                             solver_options=options(solver))
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 3
    assert model.solve_statistics["layered_models_built"] >= 1
    assert all(entry[3] == "kTimeLimit" for entry in model.solve_statistics["restricted_weights_probe_status"])


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("prebuild", [False, True])
def test_outer_loop_budget_includes_full_build_and_finalization(solver, prebuild, monkeypatch):
    model = fp.MinFlowDecomp(probe_graph(), "flow", weight_type=int,
                             optimization_options={"optimize_with_greedy": False,
                                                   "optimize_with_restricted_weights_probe": prebuild,
                                                   "restricted_weights_prebuild": prebuild,
                                                   "restricted_weights_set": [99]},
                             solver_options={**options(solver), "time_limit": 1})
    original_build = model._new_kflowdecomp_model
    limits = []

    def simulated_build(*args, **kwargs):
        child = original_build(*args, **kwargs)
        model.solve_time_start -= .5
        original_finalize = child._finalize_product_flow_conservation
        original_optimize = child.solver.optimize

        def simulated_finalize():
            original_finalize()
            child._solve_deadline -= .25

        def record_limit():
            limits.append(child.solver.time_limit)
            return original_optimize()

        child._finalize_product_flow_conservation = simulated_finalize
        child.solver.optimize = record_limit
        return child

    monkeypatch.setattr(model, "_new_kflowdecomp_model", simulated_build)
    assert model.solve() and model.is_valid_solution()
    assert limits and 0 < limits[0] <= .25

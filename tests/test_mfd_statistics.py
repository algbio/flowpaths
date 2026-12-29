"""
MinFlowDecomp always fills the same statistics keys (MinFlowDecomp.MFD_STATISTICS_KEYS), whatever answered: the
kFlowDecomp model at k, the affine decomposition, the component split, given weights, an upper-bound provider (MFDW,
catfish, FDSC heuristic, junction MFDW rescue), the restricted-weights probe or a split stage (weight classes, anchored
split, split weights); also when not solved. `fd_model` is the answering model, with `get_solution()`.
"""

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import splitcutscan, splitfreecover, splitweights, restrictedweights

from test_contraction import random_graph, random_subpaths

@pytest.fixture(autouse=True)
def _extended_mode(monkeypatch):
    """These tests are about optimizations that are only in the mode "extended" with CP-SAT and Gurobi."""
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")


SO = {"external_solver": "highs", "threads": 1, "time_limit": 60}  # (with CP-SAT, most of these methods are off by default)
OFF_ALL = {
    "optimize_with_affine_decomposition": False,
    "optimize_with_component_split": False,
    "optimize_with_mfdw": False,
    "optimize_with_catfish": False,
    "optimize_with_fdsc_heuristic": False,
    "optimize_with_restricted_weights_probe": False,
    "optimize_with_split_weights": False,
    "optimize_with_anchored_split": False,
    "optimize_with_split_weight_classes": False,
    "optimize_with_junction_refinement": False,
    "optimize_with_junction_mfdw_rescue": False,
}


def check_keys(model, method=None, solved=True):
    stats = model.solve_statistics
    for key in fp.MinFlowDecomp.MFD_STATISTICS_KEYS:
        assert key in stats, (key, stats)
    assert isinstance(stats["optimizations_applied"], set)
    assert stats["mfd_solve_time"] >= 0
    if not solved:
        assert stats["mfd_method"] is None and stats["mfd_k"] is None and stats["mfd_model"] is None
        return
    solution = model.get_solution()
    assert stats["mfd_k"] == len(solution["paths"]) == stats["mfd_lowerbound_k"] == stats["mfd_upperbound_k"]
    assert stats["mfd_k"] == model.get_objective_value()
    if method is not None:
        assert stats["mfd_method"] == method, stats["mfd_method"]
    if stats["mfd_method"] != "component_split":
        assert stats["mfd_model"] == type(model.fd_model).__name__
        assert len(model.fd_model.get_solution(remove_empty_paths=True)["paths"]) >= stats["mfd_k"]
        # the attributes guaranteed for fd_model, whatever its class
        assert model.fd_model.is_solved() and model.fd_model.is_valid_solution()
        assert isinstance(model.fd_model.solve_statistics, dict)
    else:
        assert model.fd_model is None
    if stats["mfd_method"] in fp.MinFlowDecomp._METHOD_OPTIONS:
        assert fp.MinFlowDecomp._METHOD_OPTIONS[stats["mfd_method"]] in stats["optimizations_applied"]
    assert model.is_valid_solution()


def solve(G, options, **kwargs):
    model = fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options=options, solver_options=SO, **kwargs)
    assert model.solve()
    return model


def greedy_gap_graph():
    # A graph on which the greedy decomposition has more paths than the lower bound (MFDW / catfish are gated on it)
    for seed in range(200):
        G, paths, _ = random_graph(seed, n=10, num_paths=5, max_weight=20)
        model = fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options=OFF_ALL, solver_options=SO)
        greedy = model._greedy_num_paths()
        if greedy is not None and greedy > model.get_lowerbound_k():
            return G
    pytest.skip("no graph with a greedy gap")


def test_kflowdecomp_answers():
    G, _, _ = random_graph(1)
    model = solve(G, dict(OFF_ALL, optimize_with_greedy=False))
    check_keys(model, "kFlowDecomp")
    assert model.solve_statistics["mfd_model"] == "kFlowDecomp"
    # the optimizations applied by the kFlowDecomp model
    assert model.solve_statistics["optimizations_applied"] == model.fd_model.solve_statistics["optimizations_applied"]
    assert len(model.solve_statistics["optimizations_applied"]) > 0


def test_affine_decomposition_answers():
    for seed in range(30):
        G, _, _ = random_graph(seed)
        model = solve(G, {})
        if model.solve_statistics["mfd_method"] == "affine_decomposition":
            check_keys(model, "affine_decomposition")
            return
    pytest.fail("the affine decomposition never answered")


def test_component_split_answers():
    G1, _, _ = random_graph(2)
    G2, _, _ = random_graph(3)
    G = nx.union(G1, nx.relabel_nodes(G2, lambda v: f"b_{v}"))
    model = solve(G, dict(OFF_ALL, optimize_with_component_split=True))
    check_keys(model, "component_split")


def test_given_weights_answers():
    G, _, _ = random_graph(4)
    model = solve(G, dict(OFF_ALL, optimize_with_given_weights=True, optimize_with_greedy=False))
    check_keys(model, "given_weights")


@pytest.mark.parametrize("method,option", [("mfdw", "optimize_with_mfdw"), ("catfish", "optimize_with_catfish")])
def test_upper_bound_providers_answer(method, option):
    G = greedy_gap_graph()
    model = solve(G, dict(OFF_ALL, **{option: True}))
    check_keys(model, method)


def test_fdsc_heuristic_answers():
    for seed in range(30):
        G, paths, _ = random_graph(seed)
        model = solve(G, dict(OFF_ALL, optimize_with_fdsc_heuristic=True), subpath_constraints=random_subpaths(paths, seed))
        check_keys(model)
        if model.solve_statistics["mfd_method"] == "fdsc_heuristic":
            return
    pytest.fail("the FDSC heuristic never answered")


def optimal_kfd(G):
    reference = solve(G, OFF_ALL)
    return reference.fd_model


def test_junction_rescue_incumbent_answers(monkeypatch):
    G, _, _ = random_graph(5)
    witness = optimal_kfd(G)
    monkeypatch.setattr(fp.MinFlowDecomp, "_upper_bound_providers", ("_test_provider",), raising=False)
    monkeypatch.setattr(fp.MinFlowDecomp, "_test_provider",
                        lambda self: self._add_incumbent("junction_mfdw_rescue", witness), raising=False)
    model = solve(G, OFF_ALL)
    check_keys(model, "junction_mfdw_rescue")


def test_restricted_weights_probe_answers(monkeypatch):
    G, _, _ = random_graph(6)
    witness = optimal_kfd(G)
    monkeypatch.setattr(fp.MinFlowDecomp, "_restricted_weights_probe_applies", lambda self: True)
    monkeypatch.setattr(restrictedweights, "run_probe", lambda mfd, fd_model, k: witness)
    model = solve(G, dict(OFF_ALL, optimize_with_greedy=False))
    check_keys(model, "restricted_weights_probe")


@pytest.mark.parametrize("stage,module", [("split_weight_classes", splitcutscan), ("anchored_split", splitfreecover),
                                          ("split_weights", splitweights)])
def test_split_stages_answer(monkeypatch, stage, module):
    G, _, _ = random_graph(7)
    witness = optimal_kfd(G)
    monkeypatch.setattr(fp.MinFlowDecomp, "_split_weights_apply", lambda self, key, option: key == "optimize_with_" + stage)
    monkeypatch.setattr(fp.MinFlowDecomp, "_hard_mfd_applies", lambda self, key, option: key == "optimize_with_" + stage)
    monkeypatch.setattr(fp.MinFlowDecomp, "_incumbent_upper_bound", lambda self: None)
    for other in (splitcutscan, splitfreecover, splitweights):
        monkeypatch.setattr(other, "mfd_decide_k", lambda mfd, k: (None, None))
    monkeypatch.setattr(module, "mfd_decide_k", lambda mfd, k: ("solved", witness))
    model = solve(G, dict(OFF_ALL, optimize_with_greedy=False))
    check_keys(model, stage)


def test_not_solved_has_the_keys(monkeypatch):
    G, _, _ = random_graph(8, n=10, num_paths=5)
    model = fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options=dict(OFF_ALL, optimize_with_greedy=False),
                             solver_options=SO)
    lowerbound = model.get_lowerbound_k()
    # k = lower bound is infeasible, k = lower bound + 1 stops without a solution
    import flowpaths.kflowdecomp as kfd
    from flowpaths.utils import solverwrapper as sw
    original_status = sw.SolverWrapper.get_model_status

    def fake_solve(self):
        self.solver._fake_status = sw.SolverWrapper.infeasible_status if self.k == lowerbound else "kTimeLimit"
        return False

    monkeypatch.setattr(kfd.kFlowDecomp, "solve", fake_solve)
    monkeypatch.setattr(kfd.kFlowDecomp, "is_solved", lambda self: False)
    monkeypatch.setattr(sw.SolverWrapper, "get_model_status",
                        lambda self, *a, **kw: getattr(self, "_fake_status", None) or original_status(self, *a, **kw))
    assert not model.solve()
    check_keys(model, solved=False)
    assert model.solve_statistics["mfd_lowerbound_k"] == lowerbound + 1
    assert model.solve_statistics["mfd_upperbound_k"] is None or model.solve_statistics["mfd_upperbound_k"] >= lowerbound + 1

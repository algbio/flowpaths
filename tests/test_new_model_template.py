"""
The template of docs/adding-a-model.md (examples/new_model_template.py): a new model that only derives from
AbstractPathModelDAG and declares the hooks of the core inherits the optimizations of the core, and they do not change
its optimum.
"""
import importlib.util
import pathlib

import pytest
import flowpaths as fp
from test_contraction import random_graph

_spec = importlib.util.spec_from_file_location(
    "new_model_template", pathlib.Path(__file__).parent.parent / "examples" / "new_model_template.py")
template = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(template)
kMaxMinWeightFlowDecomp = template.kMaxMinWeightFlowDecomp

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
ALL_OFF = {
    "optimize_with_safe_paths": False, "optimize_with_safe_sequences": False, "optimize_with_safe_zero_edges": False,
    "optimize_with_flow_safe_paths": False, "optimize_with_symmetry_breaking_lexicographic_paths": False,
    "optimize_with_tight_weight_bounds": False,
}
ALL_ON = {
    "optimize_with_safety_excess_cuts": True, "optimize_with_exact_cut_weights": True, "optimize_with_flowtigs": True,
    "optimize_with_unitig_contraction": True, "optimize_with_symmetry_breaking_lexicographic_paths": False,
    "optimize_with_symmetry_breaking_weight_order": True,
}


def solve(G, k, options):
    model = kMaxMinWeightFlowDecomp(G, flow_attr="flow", k=k, optimization_options=options, solver_options=SOLVER_OPTIONS)
    model.solve()
    return model


@pytest.mark.parametrize("seed", range(12))
def test_template_inherits_the_optimizations_and_keeps_the_optimum(seed):
    G, paths, weights = random_graph(seed, max_weight=8)
    mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float, solver_options=SOLVER_OPTIONS)
    mfd.solve()
    k = mfd.get_objective_value()
    for kk in [k, k + 1]:
        off, default, on = solve(G, kk, ALL_OFF), solve(G, kk, {}), solve(G, kk, ALL_ON)
        assert off.is_solved() and default.is_solved() and on.is_solved()
        for model in (off, default, on):
            assert model.is_valid_solution()
        assert default.get_objective_value() == pytest.approx(off.get_objective_value(), abs=1e-5)
        assert on.get_objective_value() == pytest.approx(off.get_objective_value(), abs=1e-5)

        # The optimizations inherited from the core, through the hooks of the template
        assert "optimize_with_safe_sequences" in default.solve_statistics["optimizations_applied"]
        assert "optimize_with_safe_sequences" not in off.solve_statistics["optimizations_applied"]
        applied = on.solve_statistics["optimizations_applied"]
        assert "optimize_with_symmetry_breaking_weight_order" in applied or kk == len(on.paths_to_fix or [])
        assert "safety_excess_walks" in on.solve_statistics            # _exact_flow_edges() -> excess-flow cuts
        assert "exact_cut_max_positive_edges" in on.solve_statistics   # _exact_flow_edges() -> weight-determining cuts
        # The products are known to the core (the default hooks of the safety cuts)
        assert len(on._edge_weight_product_vars()) > 0 and len(on._path_weight_terms()) == kk


def test_template_gets_contraction_and_tight_product_bounds():
    # A long chain is contracted into one edge; the bounds of the products are the flow values
    import networkx as nx
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 7), ("a", "b", 7), ("b", "c", 7), ("c", "t", 7), ("s", "x", 3), ("x", "t", 3)]:
        G.add_edge(u, v, flow=f)
    model = solve(G, 2, {"optimize_with_unitig_contraction": True})
    assert model.is_solved() and model.get_objective_value() == pytest.approx(3)
    assert "optimize_with_unitig_contraction" in model.solve_statistics["optimizations_applied"]
    assert model.G_model.number_of_edges() < model.G.number_of_edges()
    exact_bounds = {model._get_weight_product_ub(edge, model.w_max) for edge in model.G_model.edges()
                    if model._model_edge_exact_flow_values(edge)}
    assert exact_bounds == {7, 3}


class _OnceInvalid(kMaxMinWeightFlowDecomp):
    """The first solution is reported invalid (as a numerically invalid solution of the solver would be)."""
    checks = 0

    def is_valid_solution(self, tolerance: float = 1e-3) -> bool:
        type(self).checks += 1
        if type(self).checks == 1:
            return False
        return super().is_valid_solution(tolerance)


def test_template_gets_path_polishing():
    G, _, _ = random_graph(3, max_weight=8)
    reference = solve(G, 4, {})
    _OnceInvalid.checks = 0
    model = _OnceInvalid(G, flow_attr="flow", k=4, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved()
    assert model.solve_statistics["path_polishing"] == "refit"
    assert model.is_valid_solution()
    assert model.get_objective_value() == pytest.approx(reference.get_objective_value(), abs=1e-5)

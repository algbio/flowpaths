"""Subpath constraints with full coverage by length (subpath_constraints_coverage_length = 1, or
subpath_constraints_used_length = 1) and zero-length elements: only the positive-length elements are forced, so the
optimizations that assume every named edge is covered (safe sequences, trusted edges, gap filling, min-flow covers,
constraint-flow checks, auto-mode rules) must not apply. The expected optima are derived by hand on a 5-edge graph."""
import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import subpathused


def gurobi_available() -> bool:
    try:
        import gurobipy
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])


def options(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 10, "tolerance": 1e-6}


def diamond():
    # s->a->v and s->b->v, then v->t; (s,a) has length 0. A path through b of weight 1 has error 0, and it covers
    # every positive-length element of the constraint [(s,a), (v,t)]; any path through a has error at least 4 (k = 1).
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


ALL_SAFETY = {key: True for key in [
    "optimize_with_constraint_gap_filling", "optimize_with_given_weights_safety", "optimize_with_k_cover_safety",
    "optimize_with_cover_safety", "optimize_with_safe_lists_extension", "optimize_with_coverage_propagation",
    "optimize_with_private_edge_bounds", "optimize_with_constraint_clique_cuts",
    "optimize_with_disaggregated_subpath_constraints"]}


def _make(model, G, cfg, solver, weight_type):
    common = dict(subpath_constraints=[[("s", "a"), ("v", "t")]], subpath_constraints_coverage_length=1,
                  length_attr="length", optimization_options=dict(cfg), solver_options=options(solver))
    if model in ("kLeastAbsErrors", "kMinPathError", "kLeastSquares"):
        return getattr(fp, model)(G, "flow", k=1, weight_type=weight_type, **common)
    if model == "kFlowDecomp":
        return fp.kFlowDecomp(G, "flow", k=1, weight_type=weight_type, **common)
    if model == "MinFlowDecomp":
        return fp.MinFlowDecomp(G, "flow", weight_type=weight_type, **common)
    # path covers: the zero-flow branch through a is ignored, so one path s,b,v,t covers everything
    ignored = [("s", "a"), ("a", "v")]
    if model == "kPathCover":
        return fp.kPathCover(G, k=1, elements_to_ignore=ignored, **common)
    return fp.MinPathCover(G, elements_to_ignore=ignored, **common)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("cfg", [{}, {"mode": "auto"}, {"mode": "auto", **ALL_SAFETY},
                                 {"optimize_with_safety_as_subpath_constraints": True}],
                         ids=["default", "auto", "all", "safety_as_constraints"])
@pytest.mark.parametrize("model", ["kLeastAbsErrors", "kMinPathError", "kLeastSquares", "kFlowDecomp",
                                   "MinFlowDecomp", "kPathCover", "MinPathCover"])
def test_zero_length_element_every_model(solver, weight_type, cfg, model):
    """Every model and configuration: the single path s,b,v,t (weight 1) covers all positive-length elements of
    [(s,a), (v,t)] and explains the flow exactly, so the error models have optimum 0, the decomposition models one
    path, and the covers one path. Forcing (s,a) (the bug) gives error >= 4, infeasibility, or two paths."""
    if weight_type is float and model in ("kPathCover", "MinPathCover"):
        pytest.skip("covers have no weights")
    m = _make(model, diamond(), cfg, solver, weight_type)
    assert m.solve() and m.is_valid_solution()
    if model in ("kLeastAbsErrors", "kMinPathError", "kLeastSquares"):
        assert m.get_objective_value() == pytest.approx(0, abs=2e-6)
    else:
        assert len([w for w in m.get_solution().get("weights", [1]) if w > 1e-6]) == 1 \
            and len(m.get_solution()["paths"]) == 1

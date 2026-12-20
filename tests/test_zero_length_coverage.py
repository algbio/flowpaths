"""
C1 (port of dev/all 118bc57): subpath constraints with full coverage by length (subpath_constraints_coverage_length
= 1) and zero-length elements: only the positive-length elements are forced, so the optimizations that assume every
named edge is covered (subpath constraints as safe sequences, constraint edges as trusted edges, gap filling, the
FDSC heuristic, the exact-flow certificate, given-weights safety) must not apply. The expected optima are derived by
hand on a 5-edge graph. (dev/all's auto mode, subpath_constraints_used_length and its extra safety options are not
on this branch.)
"""
import networkx as nx
import pytest

import flowpaths as fp

from test_contraction import gurobi_available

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


ALL_ON = {
    "optimize_with_safe_paths": False, "optimize_with_safe_sequences": True,
    "optimize_with_subpath_constraints_as_safe_sequences": True, "optimize_with_safe_zero_edges": True,
    "optimize_with_constraint_gap_filling": True, "optimize_with_given_weights_safety": True,
    "optimize_with_exact_flow_certificate": True, "optimize_with_objective_bound_trusted_edges": True,
    "optimize_with_unitig_contraction": True,
}
CONFIGS = {
    "default": {},
    "all": ALL_ON,
    "safety_as_constraints": {"optimize_with_safety_as_subpath_constraints": True},
    "no_contraction": {"optimize_with_unitig_contraction": False},
}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("kind", list(CONFIGS))
@pytest.mark.parametrize("zero_only", [False, True])
def test_zero_length_elements_do_not_imply_edge_coverage(solver, weight_type, kind, zero_only):
    constraint = [("s", "a")] if zero_only else [("s", "a"), ("v", "t")]
    m = fp.kLeastAbsErrors(diamond(), "flow", k=1, weight_type=weight_type,
                           subpath_constraints=[constraint], subpath_constraints_coverage_length=1,
                           length_attr="length", optimization_options=dict(CONFIGS[kind]),
                           solver_options=options(solver))
    assert m.solve() and m.is_valid_solution()
    assert m.get_objective_value() == pytest.approx(0, abs=2e-6)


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
@pytest.mark.parametrize("kind", list(CONFIGS))
@pytest.mark.parametrize("model", ["kLeastAbsErrors", "kMinPathError", "kLeastSquares", "kFlowDecomp",
                                   "MinFlowDecomp", "kPathCover", "MinPathCover"])
def test_zero_length_element_every_model(solver, weight_type, kind, model):
    """Every model and configuration: the single path s,b,v,t (weight 1) covers all positive-length elements of
    [(s,a), (v,t)] and explains the flow exactly, so the error models have optimum 0, the decomposition models one
    path, and the covers one path. Forcing (s,a) (the bug) gives error >= 4, infeasibility, or two paths."""
    if weight_type is float and model in ("kPathCover", "MinPathCover"):
        pytest.skip("covers have no weights")
    cfg = dict(CONFIGS[kind])
    if model not in ("kLeastAbsErrors", "kLeastSquares"):
        cfg.pop("optimize_with_given_weights_safety", None)
    if model in ("kPathCover", "MinPathCover", "kFlowDecomp", "MinFlowDecomp"):
        cfg.pop("optimize_with_exact_flow_certificate", None)
        cfg.pop("optimize_with_objective_bound_trusted_edges", None)
    m = _make(model, diamond(), cfg, solver, weight_type)
    assert m.solve()
    m.get_solution()  # (kPathCover.is_valid_solution() needs the solution first, as on main)
    assert m.is_valid_solution()
    if model in ("kLeastAbsErrors", "kMinPathError", "kLeastSquares"):
        assert m.get_objective_value() == pytest.approx(0, abs=2e-6)
    else:
        assert len([w for w in m.get_solution().get("weights", [1]) if w > 1e-6]) == 1 \
            and len(m.get_solution()["paths"]) == 1

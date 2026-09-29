"""
Tests for the core option `optimize_with_product_flow_conservation` (research/robust-fd): for every path i, the products
w_i * x(e, i) are conserved at the internal nodes and sum to w_i on the edges out of the source. It is implied by every
integer solution, so the optimum must not change, for the DAG models with path weights, also with subpath constraints,
ignored edges, contraction and safety.
"""
import pytest

import flowpaths as fp
from test_tight_weight_bounds import planted_dag

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
ON = {"optimize_with_product_flow_conservation": True}


def objective(model):
    model.solve()
    if not model.is_solved():
        return None
    assert model.is_valid_solution()
    return round(model.get_objective_value(), 6)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("extra", [{}, {"optimize_with_unitig_contraction": True}, {"optimize_with_safe_sequences": False}])
def test_pfc_invariance(seed, extra):
    G, subpath = planted_dag(seed, noise=(seed % 2 == 1))
    k = max(1, G.number_of_edges() // 4)
    constraints = [subpath] if seed % 3 == 0 else []
    for noise_model in ["klae", "kmpe"] + ([] if seed % 2 == 1 else ["kfd", "mfd"]):
        vals = []
        for opts in [dict(extra), {**extra, **ON}]:
            if noise_model == "klae":
                m = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, subpath_constraints=constraints, optimization_options=opts,
                                       solver_options=SOLVER_OPTIONS)
            elif noise_model == "kmpe":
                m = fp.kMinPathError(G, flow_attr="flow", k=k, subpath_constraints=constraints, optimization_options=opts,
                                     solver_options=SOLVER_OPTIONS)
            elif noise_model == "kfd":
                m = fp.kFlowDecomp(G, flow_attr="flow", k=k + 1, subpath_constraints=constraints,
                                   optimization_options={**opts, "optimize_with_greedy": False}, solver_options=SOLVER_OPTIONS)
            else:
                m = fp.MinFlowDecomp(G, flow_attr="flow", subpath_constraints=constraints,
                                     optimization_options={**opts, "optimize_with_greedy": False}, solver_options=SOLVER_OPTIONS)
            vals.append(objective(m))
            if opts.get("optimize_with_product_flow_conservation") and noise_model != "mfd" and hasattr(m, "solve_statistics"):
                assert "optimize_with_product_flow_conservation" in m.solve_statistics["optimizations_applied"]
        assert vals[0] == vals[1], (seed, extra, noise_model, vals)


@pytest.mark.parametrize("seed", range(6))
def test_pfc_ignored_edges(seed):
    G, _ = planted_dag(100 + seed, noise=True)
    ignored = [list(G.edges())[seed % G.number_of_edges()]]
    vals = []
    for opts in [{}, ON]:
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, elements_to_ignore=ignored, optimization_options=opts,
                               solver_options=SOLVER_OPTIONS)
        vals.append(objective(m))
    assert vals[0] == vals[1]

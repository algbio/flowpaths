"""The piecewise-linear least-squares models give HiGHS no column bound beyond the 32-bit range.

HiGHS 1.15.1 casts the bounds of the integer and implied-integer columns to 32 bits in its root reduced-cost fixing
(HighsRedcostFixing::addRootRedcost). A finite bound above 2^31 - 1 overflows, and the loop over the lurking bounds never
ends: HiGHS ignores its time limit. The upper bound of the squared-residual variables was the square of the residual
range, so it overflowed as soon as the range exceeded 46341. With the product caps of kLeastSquaresCycles (multiplicity
times weight bound, C6) this happened on small graphs: the golden test 028_recomb_perf_sc_gt5 (klspwl, default options)
did not return within 4 h, and solves in 0.1 s now. The squared residuals now have no upper bound (the bound was
redundant: each one is minimized and only has lower-bounding tangents). The walk weights of kLeastSquaresCycles are now
bounded by the maximum flow value, as in kLeastSquares, instead of k times it."""
import json
import math
import subprocess
import sys

import networkx as nx
import pytest

import flowpaths as fp


def gurobi_available() -> bool:
    try:
        import gurobipy
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])
INT32_MAX = 2 ** 31 - 1

# tests_real/instances_constraints/028_recomb_perf_sc_gt5.kmer63.(2745000.2750000).V16.E25.mincyc10.perf.graph:
# a perfect flow (optimum 0) with 5 subset constraints, k = 5
EDGES_028 = [
    ("5041", "5048", 68), ("5048", "5087", 34), ("5048", "5111", 34), ("5087", "5102", 68), ("5111", "5119", 136),
    ("5102", "5111", 102), ("5119", "5124", 102), ("5119", "5290", 34), ("5124", "5132", 68), ("5124", "5290", 34),
    ("5290", "5187", 68), ("5132", "5187", 34), ("5132", "5102", 34), ("5187", "5216", 102), ("5216", "5087", 34),
    ("5216", "5041", 34), ("5216", "1", 34), ("14667", "1", 177), ("19606", "1", 80), ("24545", "1", 18), ("0", "1", 18),
    ("0", "5041", 34), ("0", "14667", 177), ("0", "19606", 80), ("0", "24545", 18)]
CONSTRAINTS_028 = [[("0", "1")], [("5216", "1")], [("0", "14667")], [("0", "19606")], [("0", "24545")]]


def graph_028(factor=1):
    G = nx.DiGraph()
    for u, v, f in EDGES_028:
        G.add_edge(u, v, flow=float(factor * f))
    return G


def large_flow_dag():
    # residual ranges of about -2 * 10^5: squares about 4 * 10^10
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 100000), ("s", "b", 70000), ("a", "b", 30000), ("a", "t", 70000), ("b", "t", 100001)]:
        G.add_edge(u, v, flow=f)
    return G


def highs_options():
    return {"external_solver": "highs", "threads": 1, "time_limit": 20, "tolerance": 1e-6}


def assert_bounds_fit_32_bits(model):
    lp = model.solver.solver.getLp()
    bounds = [b for b in list(lp.col_lower_) + list(lp.col_upper_) if math.isfinite(b)]
    # the test is meaningful: some residual range exceeds 46341 (its square exceeds 2^31)
    assert min(lp.col_lower_) < -46341
    assert max(abs(b) for b in bounds) <= INT32_MAX


@pytest.mark.parametrize("case", ["dag", "cycles_028"])
def test_pwl_model_column_bounds_fit_32_bits(case):
    # (the intervals of the flow trust would make the residual ranges small)
    options = {"optimize_with_flow_intervals": False}
    if case == "dag":
        m = fp.kLeastSquares(large_flow_dag(), flow_attr="flow", k=2, weight_type=int, solver_options=highs_options(),
                             optimization_options=options)
    else:
        # (flow values times 10: the residual ranges are linear in them)
        m = fp.kLeastSquaresCycles(graph_028(10), flow_attr="flow", k=5, weight_type=int, subset_constraints=CONSTRAINTS_028,
                                   solver_options=highs_options(), optimization_options=options)
    assert m.solve_statistics["least_squares_method"] == "pwl"
    assert_bounds_fit_32_bits(m)


CHILD = """
import json, sys
sys.path[:0] = {path!r}
import networkx as nx
import flowpaths as fp
G = nx.DiGraph()
for u, v, f in {edges!r}:
    G.add_edge(u, v, flow=float(f))
m = fp.kLeastSquaresCycles(G, flow_attr="flow", k=5, weight_type=int, subset_constraints={constraints!r},
                           solver_options={options!r})
m.solve()
print(json.dumps({{"solved": m.is_solved(), "valid": m.is_solved() and m.is_valid_solution(),
                  "pwl": m.solve_statistics.get("pwl_objective_value")}}))
"""


def test_least_squares_cycles_pwl_highs_returns_within_time_limit():
    """The golden hang itself, in a child process: before the fix, HiGHS never returned (killed after the timeout)."""
    code = CHILD.format(path=sys.path, edges=EDGES_028, constraints=CONSTRAINTS_028, options=highs_options())
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        pytest.fail("kLeastSquaresCycles with HiGHS did not return within 180 s (time limit 20 s)")
    assert out.returncode == 0, out.stderr[-2000:]
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result == {"solved": True, "valid": True, "pwl": pytest.approx(0, abs=1e-6)}


@pytest.mark.parametrize("solver", SOLVERS)
def test_least_squares_cycles_weight_bound_is_ceil_of_max_flow(solver):
    """All flows 4.6, a cycle a,b,a. Every walk uses s,a and a,t once, and a,b and b,a equally often, so the objective is
    2 (4.6 - X)^2 + 2 (4.6 - Y)^2 for integers X (sum of the weights) and Y (explained flow on the cycle): optimum 0.64
    at X = Y = 5. With k = 1 this needs the walk s,a,b,a,t of weight 5 = ceil(4.6) (a weight bound of 4 gives 1.44).
    The weight bound is ceil(max flow value), also for k = 2 (not k times it)."""
    G = nx.DiGraph()
    for u, v in [("s", "a"), ("a", "b"), ("b", "a"), ("a", "t")]:
        G.add_edge(u, v, flow=4.6)
    for k in (1, 2):
        m = fp.kLeastSquaresCycles(G, flow_attr="flow", k=k, weight_type=int,
                                   solver_options={**highs_options(), "external_solver": solver})
        assert m.w_max == 5
        assert m.solve() and m.is_valid_solution()
        assert m.get_objective_value() == pytest.approx(0.64, abs=1e-6)
        if k == 1:
            assert m.get_solution()["weights"] == [5]

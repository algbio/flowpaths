"""NumPy scalar flow values (np.int64 / np.float32 / np.float64 ...) must give the same optima as Python numbers.

Regression: SolverWrapper.add_variables accepted only int / float scalar bounds; a NumPy scalar bound (e.g. the path
weight upper bound = max edge flow) reached the non-iterable fallback and silently became the default bound 1, so
kLeastAbsErrors(k=1, float weights) on s-a 2, a-t 7 returned 7 instead of 5.
"""
import random

import networkx as nx
import numpy as np
import pytest

import flowpaths as fp
from flowpaths.utils import solverwrapper

SOLVERS = ["highs", "gurobi"]
CONVERTERS = {"int64": np.int64, "int32": np.int32, "float32": np.float32, "float64": np.float64}


def _solver_options(solver):
    try:
        import gurobipy  # noqa: F401
    except ImportError:
        if solver == "gurobi":
            pytest.skip("gurobipy not available")
    return {"external_solver": solver, "threads": 1}


def _random_dag(seed, n=7, extra=5):
    """A random s-t DAG with integer edge values (not necessarily a flow), all representable exactly in float32."""
    rng = random.Random(seed)
    nodes = list(range(n))
    g = nx.DiGraph()
    for i in range(n - 1):
        g.add_edge(i, i + 1, flow=rng.randint(1, 9))
    for _ in range(extra):
        u, v = sorted(rng.sample(nodes, 2))
        if not g.has_edge(u, v):
            g.add_edge(u, v, flow=rng.randint(1, 9))
    return g


def _random_flow(seed, n=7, paths=3):
    """A random s-t DAG carrying a sum of `paths` weighted paths (a flow)."""
    rng = random.Random(seed)
    g = nx.DiGraph()
    for _ in range(paths):
        w = rng.randint(1, 9)
        path = [0] + sorted(rng.sample(range(1, n - 1), rng.randint(1, n - 2))) + [n - 1]
        for u, v in zip(path, path[1:]):
            if g.has_edge(u, v):
                g.edges[u, v]["flow"] += w
            else:
                g.add_edge(u, v, flow=w)
    return g


def _converted(g, conv):
    h = nx.DiGraph()
    for u, v, d in g.edges(data=True):
        h.add_edge(str(u), str(v), flow=conv(d["flow"]))
    return h


def test_minimal_example_klae_float_weights():
    for solver in SOLVERS:
        for conv in CONVERTERS.values():
            g = nx.DiGraph()
            g.add_edge("s", "a", flow=conv(2))
            g.add_edge("a", "t", flow=conv(7))
            m = fp.kLeastAbsErrors(g, flow_attr="flow", k=1, weight_type=float,
                                   solver_options=_solver_options(solver),
                                   optimization_options={"optimize_with_smallk_loss_dp": False})
            assert m.solve() and m.is_valid_solution()
            assert m.get_objective_value() == pytest.approx(5)


def test_add_variables_numpy_scalar_bounds():
    for solver in SOLVERS:
        for conv in CONVERTERS.values():
            sw = solverwrapper.SolverWrapper(**_solver_options(solver))
            x = sw.add_variables([0, 1], name_prefix="x", lb=conv(2), ub=conv(7), var_type="continuous")
            sw.set_objective(sw.quicksum([x[0], x[1]]), sense="maximize")
            sw.optimize()
            assert sw.get_objective_value() == pytest.approx(14)


def test_add_variables_rejects_non_numeric_bound():
    sw = solverwrapper.SolverWrapper(**_solver_options("highs"))
    with pytest.raises(TypeError):
        sw.add_variables([0], name_prefix="x", lb=0, ub=object(), var_type="continuous")


def _models(weight_type):
    """(name, constructor(graph, solver_options), graph builder) for the loss / decomposition models."""
    common = lambda so: dict(flow_attr="flow", solver_options=so)  # noqa: E731
    return [
        ("kLAE_k1", lambda g, so: fp.kLeastAbsErrors(g, k=1, weight_type=weight_type, **common(so)), _random_dag),
        ("kLAE_k2", lambda g, so: fp.kLeastAbsErrors(g, k=2, weight_type=weight_type, **common(so)), _random_dag),
        ("kLAE_k2_noDP", lambda g, so: fp.kLeastAbsErrors(
            g, k=2, weight_type=weight_type, optimization_options={"optimize_with_smallk_loss_dp": False},
            **common(so)), _random_dag),
        ("kLAE_k3", lambda g, so: fp.kLeastAbsErrors(g, k=3, weight_type=weight_type, **common(so)), _random_dag),
        # kMPE on these non-flow values can be infeasible (also with Python numbers, v0.2.12 included): flows, k = 3
        ("kMPE_k3", lambda g, so: fp.kMinPathError(g, k=3, weight_type=weight_type, **common(so)), _random_flow),
        ("kLAEcyc_k2", lambda g, so: fp.kLeastAbsErrorsCycles(g, k=2, weight_type=weight_type, **common(so)),
         _random_dag),
        ("kMPEcyc_k3", lambda g, so: fp.kMinPathErrorCycles(g, k=3, weight_type=weight_type, **common(so)),
         _random_flow),
        ("kFD_k3", lambda g, so: fp.kFlowDecomp(g, k=3, weight_type=weight_type, **common(so)), _random_flow),
        ("MFD", lambda g, so: fp.MinFlowDecomp(g, weight_type=weight_type, **common(so)), _random_flow),
        ("MFDcyc", lambda g, so: fp.MinFlowDecompCycles(g, weight_type=weight_type, **common(so)), _random_flow),
    ]


def _optimum(m):
    assert m.solve() and m.is_valid_solution()
    if hasattr(m, "get_objective_value"):
        return m.get_objective_value()
    return len(m.get_solution()["weights"])


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("model_index", range(10))
def test_numpy_vs_python_same_optimum(solver, weight_type, model_index):
    name, make, build = _models(weight_type)[model_index]
    so = _solver_options(solver)
    for seed in range(3):
        g = build(100 + seed)
        reference = _optimum(make(_converted(g, lambda x: x), so))
        for conv_name, conv in CONVERTERS.items():
            value = _optimum(make(_converted(g, conv), so))
            assert value == pytest.approx(reference, abs=1e-6), (name, conv_name, seed)


@pytest.mark.parametrize("solver", SOLVERS)
def test_numpy_vs_python_least_squares(solver):
    so = _solver_options(solver)
    for weight_type in (int, float):
        for k in (1, 2):
            for seed in range(3):
                g = _random_dag(200 + seed, n=6, extra=3)
                ref = fp.kLeastSquares(_converted(g, lambda x: x), flow_attr="flow", k=k, weight_type=weight_type, solver_options=so)
                reference = _optimum(ref)
                for conv in CONVERTERS.values():
                    m = fp.kLeastSquares(_converted(g, conv), flow_attr="flow", k=k, weight_type=weight_type,
                                         solver_options=so)
                    assert _optimum(m) == pytest.approx(reference, rel=1e-4, abs=1e-4)


def test_numpy_float_error_scaling_and_input_untouched():
    g = nx.DiGraph()
    original = np.float32(2.0)
    g.add_edge("s", "a", flow=original)
    g.add_edge("a", "t", flow=np.int64(7))
    scaling = {("s", "a"): np.float32(0.5)}
    values = []
    for solver in SOLVERS:
        for flows in (g, nx.DiGraph([("s", "a", {"flow": 2}), ("a", "t", {"flow": 7})])):
            m = fp.kLeastAbsErrors(flows, flow_attr="flow", k=1, weight_type=float,
                                   error_scaling={("s", "a"): float(scaling[("s", "a")])} if flows is not g else scaling,
                                   solver_options=_solver_options(solver),
                                   optimization_options={"optimize_with_smallk_loss_dp": False})
            values.append(_optimum(m))
    assert values == pytest.approx([values[0]] * len(values))
    assert g.edges["s", "a"]["flow"] is original


@pytest.mark.parametrize("solver", SOLVERS)
def test_numpy_flows_same_smallk_dp_decision(solver):
    stats = []
    for conv in [int] + list(CONVERTERS.values()):
        g = nx.DiGraph()
        for u, v, f in [("s", "a", 2), ("a", "t", 7), ("s", "b", 3), ("b", "t", 3)]:
            g.add_edge(u, v, flow=conv(f))
        m = fp.kLeastAbsErrors(g, flow_attr="flow", k=2, weight_type=int, solver_options=_solver_options(solver))
        assert m.solve() and m.is_valid_solution()
        s = m.solve_statistics["smallk_loss_dp"]
        stats.append((m.get_objective_value(), s["decision"], s.get("status"), s.get("algorithm")))
    assert stats == [stats[0]] * len(stats)
    assert stats[0][0] == pytest.approx(5)


def test_node_weighted_numpy_inputs():
    for solver in SOLVERS:
        values = []
        for conv in [int] + list(CONVERTERS.values()):
            h = nx.DiGraph()
            for node, f in [("s", 5), ("a", 2), ("b", 9), ("t", 5)]:
                h.add_node(node, flow=conv(f))
            h.add_edges_from([("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")])
            row = []
            for model in (fp.kLeastAbsErrors, fp.kMinPathError, fp.kLeastAbsErrorsCycles):
                m = model(h, flow_attr="flow", k=2, flow_attr_origin="node", weight_type=float,
                          solver_options=_solver_options(solver))
                row.append(_optimum(m))
            values.append(row)
        assert values == [pytest.approx(values[0])] * len(values)


def test_native_scalar_types_and_precision():
    from decimal import Decimal
    from fractions import Fraction
    from flowpaths.utils import nativenumbers
    extended = np.longdouble(1) + np.finfo(np.longdouble).eps
    for value in [2**100 + 1, Fraction(1, 3), Decimal("1.0000000000000000000001"), extended, 3, 2.5]:
        assert nativenumbers.native_scalar(value) is value
    assert nativenumbers.native_scalar(np.uint64(2**64 - 1)) == 2**64 - 1
    assert type(nativenumbers.native_scalar(np.uint64(2**64 - 1))) is int
    for dtype in (np.float16, np.float32, np.float64):
        converted = nativenumbers.native_scalar(dtype(.25))
        assert type(converted) is float and converted == .25
    d = {"a": np.int64(1)}
    assert nativenumbers.native_dict(d) == {"a": 1} and type(nativenumbers.native_dict(d)["a"]) is int
    assert type(d["a"]) is np.int64  # the caller's dict is not modified
    plain = {"a": 1}
    assert nativenumbers.native_dict(plain) is plain and nativenumbers.native_dict(None) is None


def test_internal_graph_native_and_caller_graph_untouched():
    g = nx.DiGraph()
    original = np.float32(2.25)
    g.add_edge("s", "a", flow=original)
    g.add_edge("a", "t", flow=np.int64(7))
    m = fp.kLeastAbsErrors(g, flow_attr="flow", k=1, weight_type=float, solver_options=_solver_options("highs"))
    assert m.solve() and m.is_valid_solution()
    assert g.edges["s", "a"]["flow"] is original and type(g.edges["a", "t"]["flow"]) is np.int64
    assert type(m.G.edges["s", "a"]["flow"]) is float and type(m.G.edges["a", "t"]["flow"]) is int


@pytest.mark.parametrize("solver", SOLVERS)
def test_fix_variable_numpy_float(solver):
    sw = solverwrapper.SolverWrapper(**_solver_options(solver))
    x = sw.add_variables([0], name_prefix="x", lb=0, ub=10, var_type="continuous")
    sw.fix_variable(x[0], np.float32(2.5))
    sw.set_objective(sw.quicksum([x[0]]), sense="maximize")
    sw.optimize()
    assert sw.get_objective_value() == pytest.approx(2.5)

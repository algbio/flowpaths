"""
The MinFlowDecomp precheck (`safetypropagation.mfd_k_is_infeasible`, run before the kFlowDecomp model of each k when
an opt-in propagation is on) is not run at k >= the number of paths of the greedy decomposition: the kFlowDecomp model
of such k accepts the greedy decomposition, so k is feasible and the precheck could not skip it (notes/57 §6, gate G1;
it removed the precheck's cost on easy graphs, e.g. 4.2 s -> 0 on a Catfish-subpaths graph whose flow-safe sequences
are expensive). Result-neutral by construction; the optima with the propagation on are compared with the plain model
in tests/test_safety_propagation.py (test_random_same_optimum, test_brute_force_kfd).
"""
import random

import networkx as nx
import pytest

import flowpaths as fp

try:
    import gurobipy  # noqa: F401
    SOLVERS = ["highs", "gurobi"]
except Exception:  # pragma: no cover
    SOLVERS = ["highs"]

A = {"optimize_with_coverage_propagation": True}
AB = {**A, "optimize_with_private_edge_bounds": True}


def _graph(edges):
    G = nx.DiGraph()
    for u, v, f in edges:
        G.add_edge(u, v, flow=f)
    return G


def _so(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 60, "tolerance": 1e-6}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("opts", [A, AB], ids=["A", "AB"])
def test_no_precheck_at_the_greedy_number_of_paths(solver, opts):
    # Two s-t paths with distinct weights: width = greedy = optimum = 2, so the loop starts at k = 2 = the greedy's
    # number of paths and the precheck pool (a kFlowDecomp model with all its safe lists) is never built
    G = _graph([("s", "a", 5), ("a", "t", 5), ("s", "b", 3), ("b", "t", 3)])
    mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=dict(opts),
                           solver_options=_so(solver))
    assert mfd.solve()
    assert len(mfd.get_solution()["paths"]) == 2
    assert mfd.is_valid_solution()
    st = mfd.solve_statistics
    assert st.get("propagation_precheck_greedy_skips", 0) >= 1
    assert "propagation_precheck_time" not in st
    assert getattr(mfd, "_propagation_pool_model", None) is None


@pytest.mark.parametrize("solver", SOLVERS)
def test_precheck_still_runs_below_the_greedy_number_of_paths(solver):
    # md example (tests/test_safety_propagation.py): optimum 3 paths, k = 2 infeasible by the private edges (B). Without
    # the greedy, the gate does not apply and the precheck skips k = 2 as before; with the greedy (3 paths here, or
    # more), k = 2 < greedy is still prechecked.
    G = _graph([("s", "a", 6), ("s", "b", 4), ("a", "c", 6), ("b", "c", 4), ("c", "d", 7), ("c", "e", 3),
                ("d", "t", 7), ("e", "t", 3)])
    for greedy in (False, True):
        opts = {**AB, "safe_lists_selection": "incompatible_lex", "optimize_with_flow_safe_paths": False,
                "optimize_with_greedy": greedy}
        mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=opts,
                               solver_options=_so(solver))
        assert mfd.solve()
        assert len(mfd.get_solution()["paths"]) == 3
        assert mfd.is_valid_solution()
        st = mfd.solve_statistics
        if mfd.get_lowerbound_k() <= 2:
            assert 2 in st.get("propagation_skipped_k", [])
        if not greedy:
            assert "propagation_precheck_greedy_skips" not in st


def _random_dag_flow(rng):
    n = rng.randint(5, 8)
    G = nx.DiGraph()
    paths = []
    for _ in range(rng.randint(2, 5)):
        inner = sorted(rng.sample(range(1, n - 1), rng.randint(1, min(3, n - 2))))
        paths.append(([0] + inner + [n - 1], rng.randint(1, 9)))
    for p, w in paths:
        p = [f"v{x}" for x in p]
        for u, v in zip(p[:-1], p[1:]):
            if G.has_edge(u, v):
                G.edges[u, v]["flow"] += w
            else:
                G.add_edge(u, v, flow=w)
    return G


@pytest.mark.parametrize("seed", range(12))
def test_gate_is_result_neutral(seed):
    # Same optimum with the propagation (and its gated precheck) as without it, with and without subpath constraints
    rng = random.Random(5700 + seed)
    G = _random_dag_flow(rng)
    cons = []
    if rng.random() < 0.5:
        e = rng.choice(list(G.edges))
        cons = [[e]]
    values = {}
    for name, opts in (("off", {}), ("A", A), ("AB", AB), ("auto_AB", {"mode": "auto", **AB})):
        mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=cons,
                               optimization_options=dict(opts), solver_options=_so("highs"))
        assert mfd.solve()
        assert mfd.is_valid_solution()
        values[name] = len(mfd.get_solution()["paths"])
    assert len(set(values.values())) == 1, values

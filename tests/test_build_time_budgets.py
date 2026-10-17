"""Time budgets: model construction is charged to the same budget as the native solve (MFDW, MinGenSet, the
given-weights stage of MinFlowDecompCycles), the absolute deadline of the outer k-loop reaches the feasibility
builds and the rows added right before optimize(), and a construction timeout is reported as a time limit
(never as infeasibility). Elapsed time is simulated deterministically (no sleeps)."""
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


def options(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 10, "tolerance": 1e-6}


def solver_options(solver):
    return dict(external_solver=solver, threads=1, tolerance=1e-6, time_limit=15)


def probe_graph():
    G = nx.DiGraph()
    for path, weight in [(["S1", "v1", "v2", "v5", "T0"], 4),
                         (["S1", "v0", "v2", "T0"], 3), (["S0", "v2", "T0"], 2)]:
        for edge in zip(path, path[1:]):
            G.add_edge(*edge, flow=G.edges[edge]["flow"] + weight if G.has_edge(*edge) else weight)
    return G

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
                             optimization_options={"optimize_with_restricted_weights_probe": True},
                             solver_options=options(solver))
    assert model.solve() and model.is_valid_solution()
    assert model.get_objective_value() == 3
    assert model.solve_statistics["layered_models_built"] >= 1
    assert all(entry[3] == "kTimeLimit" for entry in model.solve_statistics["restricted_weights_probe_status"])

@pytest.mark.parametrize("solver", SOLVERS)
def test_outer_loop_budget_includes_full_build_and_finalization(solver, monkeypatch):
    model = fp.MinFlowDecomp(probe_graph(), "flow", weight_type=int,
                             optimization_options={"optimize_with_greedy": False,
                                                   "optimize_with_restricted_weights_probe": False,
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

@pytest.mark.parametrize("solver", SOLVERS)
def test_generating_set_build_uses_shared_deadline(solver, monkeypatch):
    import time
    from flowpaths.mingenset import MinGenSet
    from flowpaths.utils.solverwrapper import SolverWrapper
    model = MinGenSet([1], total=1, weight_type=int,
                      solver_options=dict(solver_options(solver), time_limit=1))
    original_build, original_optimize = model._create_solver, SolverWrapper.optimize
    original_clock = time.perf_counter
    offset = [0.0]
    limits = []
    monkeypatch.setattr(time, 'perf_counter', lambda: original_clock()+offset[0])
    def elapsed_build(*args, **kwargs):
        original_build(*args, **kwargs)
        offset[0] += .75
    def record_limit(native):
        limits.append(native.time_limit)
        return original_optimize(native)
    monkeypatch.setattr(model, '_create_solver', elapsed_build)
    monkeypatch.setattr(SolverWrapper, 'optimize', record_limit)
    assert model.solve()
    assert limits and 0 < limits[0] <= .25

@pytest.mark.parametrize("solver", SOLVERS)
def test_cyclic_given_weights_build_uses_outer_deadline(solver, monkeypatch):
    from flowpaths import kflowdecompcycles
    graph = nx.DiGraph()
    graph.add_edge('a', 'b', flow=1)
    model = fp.MinFlowDecompCycles(graph, "flow",
        optimization_options=dict(optimize_with_given_weights=True),
        solver_options=dict(solver_options(solver), time_limit=1))
    original_build = kflowdecompcycles.kFlowDecompCycles
    limits = []
    def elapsed_build(*args, **kwargs):
        child = original_build(*args, **kwargs)
        model.solve_time_start -= .75
        original_optimize = child.solver.optimize
        def record_limit():
            limits.append(child.solver.time_limit)
            return original_optimize()
        child.solver.optimize = record_limit
        return child
    monkeypatch.setattr(kflowdecompcycles, 'kFlowDecompCycles', elapsed_build)
    assert model.solve() and model.is_valid_solution()
    assert limits and 0 < limits[0] <= .25


@pytest.mark.parametrize("solver", SOLVERS)
def test_cyclic_outer_loop_budget_reaches_the_native_solve(solver, monkeypatch):
    """MinFlowDecompCycles (time limit 1 s): building a child of the k-loop takes .75 s (simulated), so at most
    .25 s may reach its native solve."""
    from flowpaths import kflowdecompcycles
    graph = nx.DiGraph()
    for u, v, f in [("s", "a", 3), ("a", "b", 4), ("b", "a", 4), ("a", "t", 3)]:
        graph.add_edge(u, v, flow=f)
    model = fp.MinFlowDecompCycles(graph, "flow", weight_type=int,
                                   optimization_options={"optimize_with_given_weights": False,
                                                         "optimize_with_greedy": False},
                                   solver_options=dict(solver_options(solver), time_limit=1))
    original_build = kflowdecompcycles.kFlowDecompCycles
    limits = []

    def elapsed_build(*args, **kwargs):
        child = original_build(*args, **kwargs)
        model.solve_time_start -= .75
        original_optimize = child.solver.optimize

        def record_limit():
            limits.append(child.solver.time_limit)
            return original_optimize()
        child.solver.optimize = record_limit
        return child
    monkeypatch.setattr(kflowdecompcycles, "kFlowDecompCycles", elapsed_build)
    model.solve()
    assert limits and 0 < limits[0] <= .25


@pytest.mark.parametrize("solver", SOLVERS)
def test_path_cover_outer_loop_budget_reaches_the_native_solve(solver, monkeypatch):
    """MinPathCover (time limit 1 s): building a kPathCover child takes .75 s (simulated)."""
    model = fp.MinPathCover(probe_graph(), optimization_options={"optimize_with_greedy": False},
                            solver_options=dict(solver_options(solver), time_limit=1))
    original_build = model._new_kpathcover_model
    limits = []

    def elapsed_build(*args, **kwargs):
        child = original_build(*args, **kwargs)
        model.solve_time_start -= .75
        if getattr(child, "solver", None) is not None:
            original_optimize = child.solver.optimize

            def record_limit():
                limits.append(child.solver.time_limit)
                return original_optimize()
            child.solver.optimize = record_limit
        return child
    monkeypatch.setattr(model, "_new_kpathcover_model", elapsed_build)
    model.solve()
    assert limits and 0 < limits[0] <= .25

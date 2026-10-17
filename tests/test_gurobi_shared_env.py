"""
The Gurobi models share one started environment per process (SolverWrapper.gurobi_share_env, research/integration2):
the parameters are set on each model, a model with gurobi_params (or gurobi_share_env=False) gets its own environment,
and the optima are the same as with one environment per model.
"""
import random

import pytest

import flowpaths as fp
from flowpaths.utils import solverwrapper as sw

from test_contraction import random_graph, gurobi_available

pytestmark = pytest.mark.skipif(not gurobi_available(), reason="Gurobi not available")


def test_shared_env_and_model_parameters():
    # Distinct model tolerances, both within the repository's validation policy.
    a = sw.SolverWrapper(external_solver="gurobi", time_limit=5, threads=1, tolerance=1e-5)
    b = sw.SolverWrapper(external_solver="gurobi", time_limit=7, threads=2)
    assert a.env is b.env
    assert a.solver.Params.TimeLimit == 5 and b.solver.Params.TimeLimit == 7
    assert a.solver.Params.Threads == 1 and b.solver.Params.Threads == 2
    assert a.solver.Params.MIPGap == pytest.approx(1e-5) and b.solver.Params.MIPGap == pytest.approx(1e-6)
    a.set_time_limit(3)
    assert a.solver.Params.TimeLimit == 3 and b.solver.Params.TimeLimit == 7
    c = sw.SolverWrapper(external_solver="gurobi", gurobi_params={"MIPFocus": 1})
    d = sw.SolverWrapper(external_solver="gurobi", gurobi_share_env=False)
    assert c.env is not a.env and d.env is not a.env and c.solver.Params.MIPFocus == 1


def test_shared_env_cutoff_and_target():
    a = sw.SolverWrapper(external_solver="gurobi", objective_cutoff=10.0, objective_target=2.0)
    assert a.solver.Params.Cutoff == 10.0 and a.solver.Params.BestObjStop == 2.0
    b = sw.SolverWrapper(external_solver="gurobi")
    assert b.solver.Params.Cutoff != 10.0


@pytest.mark.parametrize("seed", range(8))
def test_shared_env_same_optimum(seed):
    G, _, _ = random_graph(seed, n=random.Random(seed).randint(6, 11))
    values = []
    for share in (True, False):
        so = {"external_solver": "gurobi", "threads": 1, "time_limit": 60, "gurobi_share_env": share}
        m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=so,
                             optimization_options={"optimize_with_greedy": False})
        m.solve()
        k = fp.stDAG(G).get_width()
        e = fp.kLeastAbsErrors(G, flow_attr="flow", k=k, weight_type=int, solver_options=so,
                               optimization_options={"mode": "auto"})
        e.solve()
        values.append((len(m.get_solution()["paths"]), e.get_objective_value()))
    assert values[0] == values[1]


def test_shared_env_is_not_reused_in_a_forked_child():
    # A Gurobi environment must not be used in a forked child process: the shared environments are keyed by process id
    import multiprocessing as mp
    import os
    pytest.importorskip("gurobipy")
    if "fork" not in mp.get_all_start_methods():
        pytest.skip("fork not available")

    parent = sw.SolverWrapper(external_solver="gurobi", time_limit=5, threads=1)
    assert parent.env is sw.SolverWrapper._gurobi_shared_envs[(os.getpid(), False)] or \
        any(key[0] == os.getpid() for key in sw.SolverWrapper._gurobi_shared_envs)

    def child(queue):
        wrapper = sw.SolverWrapper(external_solver="gurobi", time_limit=5, threads=1)
        own = [env for key, env in sw.SolverWrapper._gurobi_shared_envs.items() if key[0] == os.getpid()]
        queue.put(len(own) == 1 and wrapper.env is own[0] and wrapper.env is not parent.env)

    context = mp.get_context("fork")
    queue = context.Queue()
    process = context.Process(target=child, args=(queue,))
    process.start()
    process.join(60)
    assert queue.get(timeout=5)

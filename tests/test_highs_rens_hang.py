"""E63: with an incumbent (for example one found by HiGHS itself after a restart), the RENS heuristic of HiGHS 1.15.1 can
run forever, ignoring the time limit. SolverWrapper turns RENS off by default (solver option `highs_run_rens`).

The fixture is the kLeastAbsErrors MILP (NumPathsOptimization, delta 0.3, read-subpath constraints) of an IsoQuant Mouse
R9.4 gene graph (chrX.12.ENSMUSG00000083535). With RENS on, HiGHS 1.15.1 does not return on it (8.8 h with time_limit
20 in the original run); with RENS off it returns in a few seconds. The solve runs in a subprocess, on the HiGHS object
created by SolverWrapper, so that a regression fails instead of hanging.
"""
import os
import subprocess
import sys
import textwrap

import pytest

from flowpaths.utils import solverwrapper as sw

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "data", "highs_rens_hang_nostart.mps.gz")


def test_rens_off_by_default():
    solver = sw.SolverWrapper(external_solver="highs", time_limit=5)
    assert solver.solver.getOptionValue("mip_heuristic_run_rens")[1] is False
    x = solver.add_variables(["a", "b"], name_prefix="x", lb=0, ub=3, var_type="integer")
    solver.add_constraint(x["a"] + x["b"] >= 2, name="c")
    solver.set_objective(x["a"] + 2 * x["b"], sense="minimize")
    solver.optimize()
    assert solver.get_model_status() == "kOptimal"
    assert solver.get_objective_value() == pytest.approx(2)


def test_rens_can_be_turned_on():
    solver = sw.SolverWrapper(external_solver="highs", time_limit=5, highs_run_rens=True)
    assert solver.solver.getOptionValue("mip_heuristic_run_rens")[1] is True


@pytest.mark.skipif(not os.path.exists(MODEL), reason="fixture missing")
def test_dumped_model_respects_the_time_limit(tmp_path):
    root = os.path.dirname(HERE)
    script = textwrap.dedent(f"""
        import gzip, shutil, sys, time
        sys.path.insert(0, r"{root}")
        from flowpaths.utils import solverwrapper as sw
        path = r"{tmp_path}/model.mps"
        with gzip.open(r"{MODEL}", "rb") as f_in, open(path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        h = sw.SolverWrapper(external_solver="highs", threads=1, time_limit=12.3).solver
        h.setOptionValue("output_flag", False)
        h.readModel(path)
        t = time.perf_counter()
        h.run()
        print("STATUS", h.getModelStatus().name, round(time.perf_counter() - t, 1))
    """)
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=90, cwd=str(tmp_path))
    assert "STATUS" in result.stdout, result.stderr[-2000:]
    status, seconds = result.stdout.split("STATUS")[1].split()
    assert status in ("kTimeLimit", "kOptimal")
    assert float(seconds) < 30

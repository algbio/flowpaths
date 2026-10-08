"""E63: with an incumbent (from a MIP start, or found by HiGHS itself), the RENS heuristic of HiGHS 1.15.1 can run forever
(ignoring the time limit and cancelSolve()); SolverWrapper turns RENS off by default. The model is the kLeastAbsErrors MILP (k = 5, read-subpath constraints, NumPathsOptimization) of the IsoQuant
Mouse R9.4 graph chr8.5.ENSMUSG00000110447 (notes/35), dumped with its partial MIP start (auto rule 19). SolverWrapper turns
RENS off when it passes a MIP start to HiGHS. The solve runs in a subprocess, so that a regression fails instead of hanging.
"""
import os
import subprocess
import sys
import textwrap

import pytest

import flowpaths as fp
from flowpaths.utils import solverwrapper as sw

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "data", "highs_rens_hang_kLAE.mps.gz")
MODEL_NOSTART = os.path.join(HERE, "data", "highs_rens_hang_nostart.mps.gz")
START = os.path.join(HERE, "data", "highs_rens_hang_kLAE_start.npz")


def test_rens_off_by_default():
    solver = sw.SolverWrapper(external_solver="highs", time_limit=5)
    x = solver.add_variables(["a", "b"], name_prefix="x", lb=0, ub=3, var_type="integer")
    solver.add_constraint(x["a"] + x["b"] >= 2, name="c")
    solver.set_objective(x["a"] + 2 * x["b"], sense="minimize")
    assert solver.solver.getOptionValue("mip_heuristic_run_rens")[1] is False
    solver.set_start_values({x["a"]: 2, x["b"]: 0})
    solver.optimize()
    assert solver.get_model_status() == "kOptimal"
    assert solver.get_objective_value() == pytest.approx(2)


def test_rens_can_be_turned_on():
    solver = sw.SolverWrapper(external_solver="highs", time_limit=5, highs_options={"mip_heuristic_run_rens": True})
    assert solver.solver.getOptionValue("mip_heuristic_run_rens")[1] is True


@pytest.mark.skipif(not os.path.exists(MODEL), reason="fixture missing")
def test_dumped_model_respects_the_time_limit(tmp_path):
    # Plain highspy with its default options (with them, HiGHS 1.15.1 runs forever on this model and start if RENS is on),
    # plus the option that SolverWrapper sets with a MIP start
    rens = sw.SolverWrapper.highs_run_rens
    script = textwrap.dedent(f"""
        import gzip, shutil, time, numpy as np, highspy
        path = r"{tmp_path}/model.mps"
        with gzip.open(r"{MODEL}", "rb") as f_in, open(path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("time_limit", 8.4)  # (the hang depends on the time limit: with 5 s RENS gets no time)
        h.readModel(path)
        start = np.load(r"{START}")
        h.setSolution(len(start["idx"]), start["idx"].astype(np.int32), start["val"].astype(np.float64))
        h.setOptionValue("mip_heuristic_run_rens", {rens})
        t = time.perf_counter()
        h.run()
        print("STATUS", h.getModelStatus().name, round(time.perf_counter() - t, 1))
    """)
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=90, cwd=str(tmp_path))
    assert "STATUS" in result.stdout, result.stderr[-2000:]
    status, seconds = result.stdout.split("STATUS")[1].split()
    assert status in ("kTimeLimit", "kOptimal")
    assert float(seconds) < 30


@pytest.mark.skipif(not os.path.exists(MODEL_NOSTART), reason="fixture missing")
def test_dumped_model_without_start_respects_the_time_limit(tmp_path):
    # kLAE (NumPathsOptimization, delta 0.3, all read constraints) on M9full chrX.12.ENSMUSG00000083535: no MIP start, the
    # incumbent is HiGHS' own (after a restart); with RENS on, HiGHS 1.15.1 does not return
    rens = sw.SolverWrapper.highs_run_rens
    script = textwrap.dedent(f"""
        import gzip, shutil, time, highspy
        path = r"{tmp_path}/model.mps"
        with gzip.open(r"{MODEL_NOSTART}", "rb") as f_in, open(path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("time_limit", 12.3)
        h.readModel(path)
        h.setOptionValue("mip_heuristic_run_rens", {rens})
        t = time.perf_counter()
        h.run()
        print("STATUS", h.getModelStatus().name, round(time.perf_counter() - t, 1))
    """)
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=90, cwd=str(tmp_path))
    assert "STATUS" in result.stdout, result.stderr[-2000:]
    status, seconds = result.stdout.split("STATUS")[1].split()
    assert status in ("kTimeLimit", "kOptimal")
    assert float(seconds) < 30

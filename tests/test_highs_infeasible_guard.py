"""highs_confirm_infeasible: HiGHS 1.15.1's MIP presolve can declare a feasible model infeasible, and flowpaths takes an
infeasible status as a proof (the loops over k skip that k, lower bounds, safety tests). SolverWrapper re-solves such a
model once with presolve off, within the time left, and reports infeasible only if this second solve confirms it.

The real instance (data/highs_presolve_false_infeasible.lp.gz) is the fit MIP of an IsoQuant joint-reads frame (ONT R9.4
truncated, no annotation, frame f2a2e64256803bfd): HiGHS 1.15.1 with presolve on returns kInfeasible (in 0.01 s, every
seed and tolerance tried), presolve off and Gurobi 13.0.3 return the optimum 33950.
"""
import gzip
import os
import shutil
import time

import highspy
import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import solverwrapper as sw

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_MODEL = os.path.join(HERE, "data", "highs_presolve_false_infeasible.lp.gz")


def mock_false_presolve_infeasible(monkeypatch, delay: float = 0.0):
    """Every HiGHS run with presolve on (after solving for real, and `delay` seconds) reports kInfeasible; the runs with
    presolve off are unchanged."""
    real_optimize = sw.HighsCustom.optimize
    real_status = sw.HighsCustom.getModelStatus

    def optimize(self):
        result = real_optimize(self)
        self._mock_false_infeasible = self.getOptionValue("presolve")[1] != "off"
        if self._mock_false_infeasible and delay > 0:
            time.sleep(delay)
        return result

    def getModelStatus(self):
        if getattr(self, "_mock_false_infeasible", False):
            return highspy.HighsModelStatus.kInfeasible
        return real_status(self)

    monkeypatch.setattr(sw.HighsCustom, "optimize", optimize)
    monkeypatch.setattr(sw.HighsCustom, "getModelStatus", getModelStatus)


def tiny_model(rhs: int, **options):
    """min x0 + 2 x1, x0 + x1 = rhs, x binary: optimum 1 for rhs = 1, infeasible for rhs = 3."""
    solver = sw.SolverWrapper(threads=1, **options)
    x = solver.add_variables(range(2), name_prefix="x", lb=0, ub=1, var_type="integer")
    solver.add_constraint(x[0] + x[1] == rhs, name="sum")
    solver.set_objective(x[0] + 2 * x[1], sense="minimize")
    return solver


def test_false_presolve_infeasible_is_overturned(monkeypatch):
    mock_false_presolve_infeasible(monkeypatch)
    solver = tiny_model(1)
    solver.optimize()
    assert solver.get_model_status() == "kOptimal"
    assert solver.get_objective_value() == pytest.approx(1)
    assert solver.statistics["highs_infeasible_rechecks"] == 1
    assert solver.statistics["highs_infeasible_overturned"] == 1
    # the options of the model are restored
    assert solver.solver.getOptionValue("presolve")[1] == "choose"


def test_genuinely_infeasible_model_stays_infeasible():
    solver = tiny_model(3)
    solver.optimize()
    assert solver.get_model_status() == "kInfeasible"
    assert solver.statistics["highs_infeasible_rechecks"] == 1
    assert solver.statistics["highs_infeasible_confirmed"] == 1
    assert solver.statistics["highs_infeasible_overturned"] == 0


def test_option_off_keeps_the_presolve_verdict(monkeypatch):
    mock_false_presolve_infeasible(monkeypatch)
    solver = tiny_model(1, highs_confirm_infeasible=False)
    solver.optimize()
    assert solver.get_model_status() == "kInfeasible"
    assert solver.statistics["highs_infeasible_rechecks"] == 0


def test_no_time_left_gives_time_limit(monkeypatch):
    # the presolve run uses the whole time limit: the verdict cannot be confirmed, and is not reported as infeasible
    mock_false_presolve_infeasible(monkeypatch, delay=0.2)
    solver = tiny_model(1, time_limit=0.1)
    solver.optimize()
    assert solver.get_model_status() == "kTimeLimit"
    assert solver.statistics["highs_infeasible_unconfirmed"] == 1
    assert solver.statistics["highs_infeasible_recheck_time"] == 0.0


def test_min_flow_decomp_with_false_infeasible_verdicts(monkeypatch):
    # every kFlowDecomp model of the loop over k is (falsely) infeasible with presolve on: without the confirmation the
    # loop skips the optimal k
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 5), ("s", "b", 3), ("a", "c", 4), ("a", "d", 1), ("b", "c", 1), ("b", "d", 2),
                    ("c", "t", 5), ("d", "t", 3)]:
        G.add_edge(u, v, flow=f)
    options = {"optimize_with_greedy": False, "use_flow_width_lowerbound": False, "use_weighted_cut_lowerbound": False}
    expected = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=options,
                                solver_options={"threads": 1})
    expected.solve()
    mock_false_presolve_infeasible(monkeypatch)
    guarded = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=options,
                               solver_options={"threads": 1})
    guarded.solve()
    assert guarded.is_solved() and guarded.is_valid_solution()
    assert len(guarded.get_solution()["paths"]) == len(expected.get_solution()["paths"])
    assert guarded.fd_model.solver.statistics["highs_infeasible_overturned"] == 1
    unguarded = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=options,
                                 solver_options={"threads": 1, "highs_confirm_infeasible": False})
    unguarded.solve()
    assert not unguarded.is_solved()


@pytest.mark.skipif(not os.path.exists(REAL_MODEL), reason="fixture missing")
def test_real_false_presolve_infeasible_model(tmp_path):
    path = str(tmp_path / "model.lp")
    with gzip.open(REAL_MODEL, "rb") as f_in, open(path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    solver = sw.SolverWrapper(threads=1, time_limit=60)
    solver.solver.readModel(path)
    solver.optimize()
    assert solver.get_model_status() == "kOptimal"
    assert solver.get_objective_value() == pytest.approx(33950)
    # (with HiGHS 1.15.1, the presolve run is kInfeasible: the result comes from the re-solve without presolve)
    if highspy.Highs().version() == "1.15.1":
        assert solver.statistics["highs_infeasible_overturned"] == 1

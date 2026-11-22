"""A standalone public kFD call charges construction to its solve budget."""
import os
from types import SimpleNamespace

import networkx as nx
import pytest
import flowpaths as fp
from flowpaths.utils import solverwrapper, timebudget


@pytest.mark.parametrize('solver', os.environ.get('QUOTIENT_SOLVERS','highs').split(','))
@pytest.mark.parametrize('quotient', [False, True])
@pytest.mark.parametrize('outer_deadline', [False, True])
def test_standalone_build_and_outer_deadline_share_budget(solver, quotient, outer_deadline, monkeypatch):
    clock = SimpleNamespace(now=100.)
    monkeypatch.setattr(timebudget, 'time', SimpleNamespace(perf_counter=lambda:clock.now))
    original_add = solverwrapper.SolverWrapper.add_variables
    original_optimize = solverwrapper.SolverWrapper.optimize
    consumed = []
    limits = []
    def build(self, *args, **kwargs):
        result = original_add(self, *args, **kwargs)
        if not consumed:
            consumed.append(True)
            clock.now += .75
        return result
    def optimize(self):
        limits.append(self.time_limit)
        return original_optimize(self)
    monkeypatch.setattr(solverwrapper.SolverWrapper,'add_variables',build)
    monkeypatch.setattr(solverwrapper.SolverWrapper,'optimize',optimize)
    G = nx.DiGraph()
    G.add_edge('s','t',flow=1)
    m = fp.kFlowDecomp(G,'flow',k=2,weight_type=int,solution_weights_superset=[1,1],
        optimization_options={'optimize_with_given_weight_quotient':quotient},
        solver_options={'external_solver':solver,'threads':1,'time_limit':1,'tolerance':1e-6})
    if outer_deadline:
        m._solve_deadline = clock.now+.1
    assert m._time_budget_start == 100.
    assert m.solve() and m.is_valid_solution()
    assert limits and 0 < limits[-1] <= (.100001 if outer_deadline else .250001)

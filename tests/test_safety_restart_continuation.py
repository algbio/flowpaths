"""Preserve an existing Gurobi search; retain useful starts and rebuild starts."""
from types import SimpleNamespace

import pytest

from flowpaths.utils.safetyrestarts import SafetyRestartsMixin


class RestartModel(SafetyRestartsMixin):
    def __init__(self, backend='gurobi', native=10, external=None, rebuild=False):
        self.solver = SimpleNamespace(external_solver=backend, time_limit=10,
                                      set_time_limit=lambda limit: None,
                                      get_model_status=lambda: 'kTimeLimit')
        self.safety_restarts_max_rounds = 1
        self.safety_restarts_phase_time = 1
        self.solve_statistics = {'optimizations_applied': set()}
        self.native, self.external, self.rebuild = native, external, rebuild
        self.calls, self.starts = 0, []

    def _solve_once(self):
        self.calls += 1
        return self.calls == 2

    def _safety_restarts_best_known(self):
        return None if self.external is None else (self.external, ['external'], [1])

    def _safety_restarts_incumbent(self):
        return None if self.native is None else (self.native, ['native'], [1])

    def _safety_restarts_upper_bound(self):
        return 100

    def _safety_restarts_improves_safety(self, value):
        return self.rebuild

    def _safety_restarts_set_start(self, incumbent):
        self.starts.append(incumbent)
        return incumbent is not None


@pytest.mark.parametrize('external', [None, 10, 11])
def test_gurobi_continuation_keeps_native_incumbent_and_search(external):
    model = RestartModel(external=external)
    assert model._solve_with_safety_restarts()
    assert model.calls == 2 and model.starts == []
    assert model.solve_statistics['safety_restarts_rounds'] == 0


@pytest.mark.parametrize('backend,native,external', [('gurobi', 10, 9), ('gurobi', None, 9), ('highs', 10, None)])
def test_new_information_or_other_backend_retains_start(backend, native, external):
    model = RestartModel(backend=backend, native=native, external=external)
    assert model._solve_with_safety_restarts()
    assert len(model.starts) == 1
    assert model.starts[0][0] == (external if external is not None else native)


def test_rebuilt_gurobi_model_still_gets_start():
    original = RestartModel(rebuild=True)
    rebuilt = RestartModel()
    rebuilt.calls = 1
    rebuilt._finalize_safety_cuts = lambda: None
    original._safety_restarts_rebuild = lambda value, incumbent: rebuilt
    assert original._solve_with_safety_restarts()
    assert rebuilt.starts == [(10, ['native'], [1])]
    assert original.solve_statistics['safety_restarts_rounds'] == 1

"""
Iterated safety restarts (`optimize_with_safety_restarts`, see `notes/11_beyond_fixing_safety.md` §4), implemented once
for all models on DAGs ([`AbstractPathModelDAG`](abstract-path-model.md)) and with cycles
([`AbstractWalkModelDiGraph`](abstract-walk-model.md)), which inherit `SafetyRestartsMixin`.

Some safety optimizations depend on an upper bound $U \\geq OPT$ on the optimum: the objective-bound trusted edges
$T(U)$ (`flowpaths/utils/objectivebound.py`) of kLeastAbsErrors, kLeastSquares and their versions with cycles. A smaller
$U$ gives more trusted edges, thus longer safe sequences, more fixed layers and more variables fixed to 0. The restarts:

1. solve for at most `safety_restarts_phase_time` seconds;
2. if the model is not solved, and the solver found an incumbent of objective value $U' < U$ which is feasible for the
   full model, and $T(U')$ has new edges: rebuild the model with $U'$ (recomputing the safety), pass the incumbent as a
   MIP start, and go to 1;
3. otherwise (solved, $U$ does not decrease, no new trusted edges, `safety_restarts_max_rounds` rebuilds done), continue
   with the current model within the remaining time. Gurobi retains its existing search tree when no model
   attributes change, so its own incumbent is not reapplied as a MIP start. A genuinely better external incumbent
   may still be supplied; rebuilt models always receive the available start.

The time limit of the model (solver option `"time_limit"`) applies to the whole process. **Exactness**: every rebuilt
model uses as $U'$ the objective value of a solution feasible for the full model, so $U' \\geq OPT$, and the claim of
`objectivebound.py` applies; the optimum is the same. The incumbent covers $T(U')$ (otherwise its objective would exceed
$U'$), so it satisfies the safety fixings of the rebuilt model, up to the order of the layers (the MIP start assigns its
paths to the fixed layers, see `flowpaths/utils/warmstart.py`). With cycles, the rebuilt model gets no MIP start (the
starts of `warmstart.py` are implemented only for paths in DAGs).

This generalizes the single "incumbent phase" of `objective_bound_incumbent_time` (which is not used when the restarts are
enabled). A model gets the restarts by implementing the hooks below (`ObjectiveBoundTrustedEdgesMixin` implements them
for its models):

- `_safety_restarts_supported()`: the model uses an objective upper bound for its safety;
- `_safety_restarts_upper_bound()`: the current $U$ (or `None`);
- `_safety_restarts_incumbent()`: `(value, paths, weights)` of the incumbent of the solver, if it is feasible for the full
  model (`None` otherwise);
- `_safety_restarts_improves_safety(value)`: whether $U' = $ `value` gives new safety;
- `_safety_restarts_rebuild(value, incumbent)`: a new model of the same class, with $U' = $ `value` (the objective value
  of `incumbent = (value, paths, weights or None)`);
- optionally `_safety_restarts_best_known()` (e.g. a heuristic solution) and `_safety_restarts_keep_incumbent(incumbent)`
  (to store the best solution found as the incumbent of the model, if it is not solved).
"""

import time

from .logging import logger

# Defaults of the optimization options
optimize_with_safety_restarts = False
safety_restarts_phase_time = 10
safety_restarts_max_rounds = 5


class SafetyRestartsMixin:

    # ------------------------------------------------------------------ hooks implemented by the models
    def _safety_restarts_supported(self) -> bool:
        return False

    def _safety_restarts_upper_bound(self):
        return None

    def _safety_restarts_incumbent(self):
        return None

    def _safety_restarts_improves_safety(self, value) -> bool:
        return False

    def _safety_restarts_rebuild(self, value, incumbent=None):
        raise NotImplementedError

    def _safety_restarts_best_known(self):
        return None

    def _safety_restarts_keep_incumbent(self, incumbent):
        return None

    def _safety_restarts_set_start(self, incumbent) -> bool:
        """Passes `incumbent = (value, paths, weights)` as a MIP start (paths in DAGs only)."""
        if incumbent is None or incumbent[2] is None:
            return False
        import flowpaths.abstractpathmodeldag as pathmodel
        if not isinstance(self, pathmodel.AbstractPathModelDAG):
            return False
        from . import warmstart
        applied_before = "optimize_with_mip_start_from_previous_k" in self.solve_statistics["optimizations_applied"]
        paths, weights = incumbent[1], incumbent[2]
        # Empty paths (weight 0) are dropped; warmstart adds copies of a path with weight 0 instead
        kept = [(path, weight) for path, weight in zip(paths, weights) if len(path) > 0]
        if len(kept) == 0:
            return False
        ok = warmstart.set_mip_start_from_smaller_solution(self, [p for p, _ in kept], [w for _, w in kept])
        if not applied_before:
            self.solve_statistics["optimizations_applied"].discard("optimize_with_mip_start_from_previous_k")
        return ok

    # ------------------------------------------------------------------ options
    def _init_safety_restarts_options(self, optimization_options: dict):
        optimization_options = optimization_options or {}
        self.optimize_with_safety_restarts = optimization_options.get("optimize_with_safety_restarts", optimize_with_safety_restarts)
        self.safety_restarts_phase_time = optimization_options.get("safety_restarts_phase_time", safety_restarts_phase_time)
        self.safety_restarts_max_rounds = optimization_options.get("safety_restarts_max_rounds", safety_restarts_max_rounds)
        if isinstance(self.safety_restarts_phase_time, bool) or not isinstance(self.safety_restarts_phase_time, (int, float)) \
                or not self.safety_restarts_phase_time > 0:
            logger.error(f"{__name__}: safety_restarts_phase_time must be a positive number, not {self.safety_restarts_phase_time!r}")
            raise ValueError(f"safety_restarts_phase_time must be a positive number, not {self.safety_restarts_phase_time!r}")
        if isinstance(self.safety_restarts_max_rounds, bool) or not isinstance(self.safety_restarts_max_rounds, int) \
                or self.safety_restarts_max_rounds < 0:
            logger.error(f"{__name__}: safety_restarts_max_rounds must be a non-negative integer, not {self.safety_restarts_max_rounds!r}")
            raise ValueError(f"safety_restarts_max_rounds must be a non-negative integer, not {self.safety_restarts_max_rounds!r}")
        self._safety_restarts_done = False

    def _safety_restarts_apply(self) -> bool:
        return (
            getattr(self, "optimize_with_safety_restarts", False)
            and not getattr(self, "_safety_restarts_done", True)
            and getattr(self, "solver", None) is not None
            and self._safety_restarts_supported()
        )

    # ------------------------------------------------------------------ the loop
    def _solve_with_safety_restarts(self) -> bool:
        """The restart loop (see the module documentation). `_solve_once()` solves a model once, within its time limit."""
        from . import solverwrapper as sw
        start_time = time.perf_counter()
        # The current time limit of the solver (e.g. the remaining time of a component, see componentsplit.py)
        total_time = float(getattr(self.solver, "time_limit", sw.SolverWrapper.time_limit))
        model = self
        model._safety_restarts_done = True
        best = self._safety_restarts_best_known()
        history = []
        rounds = 0
        continue_current = False
        solved = False
        while True:
            remaining = total_time - (time.perf_counter() - start_time)
            if remaining <= 0:
                break
            last_phase = continue_current or rounds >= self.safety_restarts_max_rounds
            limit = remaining if last_phase else min(float(self.safety_restarts_phase_time), remaining)
            model.solver.set_time_limit(max(limit, 1e-3))
            phase_start = time.perf_counter()
            solved = model._solve_once()
            model.solver.set_time_limit(total_time)
            status = model.solver.get_model_status()
            phase = {"round": rounds, "upper_bound": model._safety_restarts_upper_bound(), "time_limit": limit,
                     "time": time.perf_counter() - phase_start, "status": status}
            history.append(phase)
            if solved or status != "kTimeLimit" or last_phase:
                break
            incumbent = model._safety_restarts_incumbent()
            if incumbent is not None:
                phase["incumbent_objective"] = incumbent[0]
                if best is None or incumbent[0] < best[0]:
                    best = incumbent
            upper_bound = model._safety_restarts_upper_bound()
            if best is None or (upper_bound is not None and best[0] >= upper_bound) \
                    or not model._safety_restarts_improves_safety(best[0]):
                # U does not decrease, or it gives no new safety: continue with the current model
                continue_current = True
                # Assigning Start (even to the current incumbent) invalidates Gurobi's retained search tree.
                # Preserve it when the solver already has an equally good solution. Other backends keep their
                # existing behavior; a better external solution can still justify a new start on Gurobi.
                if not (getattr(model.solver, "external_solver", None) == "gurobi"
                        and incumbent is not None and best is not None and best[0] >= incumbent[0]):
                    model._safety_restarts_set_start(best)
                continue
            rebuild_start = time.perf_counter()
            new_model = model._safety_restarts_rebuild(best[0], best)
            new_model._safety_restarts_done = True
            new_model._finalize_safety_cuts()
            phase["rebuild_time"] = time.perf_counter() - rebuild_start
            phase["start_set"] = new_model._safety_restarts_set_start(best)
            model = new_model
            rounds += 1

        if not solved and best is not None:
            model._safety_restarts_keep_incumbent(best)
        if model is not self:
            self.__dict__.clear()
            self.__dict__.update(model.__dict__)
        self.solve_statistics["safety_restarts"] = history
        self.solve_statistics["safety_restarts_rounds"] = rounds
        self.solve_statistics["safety_restarts_total_time"] = time.perf_counter() - start_time
        if rounds > 0:
            self.solve_statistics["optimizations_applied"].add("optimize_with_safety_restarts")
        logger.debug(f"{__name__}: {rounds} safety restarts; solved = {solved}")
        return solved

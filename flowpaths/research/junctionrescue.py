"""Opt-in research schedule: original MFDW, refinement, one small-gap rescue.

This subclass does not change AUTO. The ordinary initial MFDW runs unchanged.
Only a validated strict improvement of the best incumbent, leaving a small
positive gap, can trigger one bounded refined-domain MFDW pass. It supplies
only a primal upper bound; infeasibility and timeout never raise a lower bound.
The original whole-solve deadline and a fraction of remaining time cover
preparation, construction, native solving and witness validation.
"""
import copy
import math
from numbers import Integral, Real
import time

from flowpaths.minflowdecomp import MinFlowDecomp
from flowpaths.utils import mfdbounds
from flowpaths.utils.solverwrapper import ModelBuildTimeLimitError


def _signature(lower, upper, weights):
    return lower, upper, tuple(sorted(set(weights)))


class JunctionRescueMFD(MinFlowDecomp):
    def __init__(self, *args, junction_mfdw_rescue_time_limit=10.0,
                 junction_mfdw_rescue_max_gap=1, **kwargs):
        cap, gap = junction_mfdw_rescue_time_limit, junction_mfdw_rescue_max_gap
        if not isinstance(cap, Real) or isinstance(cap, bool) or not math.isfinite(cap) or cap < 0:
            raise ValueError("junction_mfdw_rescue_time_limit must be finite and nonnegative")
        if not isinstance(gap, Integral) or isinstance(gap, bool) or gap < 1:
            raise ValueError("junction_mfdw_rescue_max_gap must be a positive integer")
        self._junction_rescue_cap = cap
        self._junction_rescue_gap = gap
        self._junction_original_attempts = []
        self._junction_rescue_used = False
        super().__init__(*args, **kwargs)

    def _run_mfdw(self, lowerbound, upperbound, weights, key):
        # Record the actual first-stage problem; None means the default values.
        actual = weights
        if actual is None:
            flows = mfdbounds.get_constrained_flows(self._st_graph(), self.flow_attr, self.edges_to_ignore)
            actual = mfdbounds.get_mfdw_default_weights(flows)
        self._junction_original_attempts.append(_signature(lowerbound, upperbound, actual))
        return super()._run_mfdw(lowerbound, upperbound, weights, key)

    def _refine_catfish_incumbent(self):
        previous = self._incumbent_upper_bound()
        super()._refine_catfish_incumbent()
        self._try_junction_rescue(previous)

    def _try_junction_rescue(self, previous):
        start = time.perf_counter()
        stats = self._bounds_statistics

        def finish(status):
            stats["junction_rescue_status"] = status
            stats["junction_rescue_seconds"] = time.perf_counter() - start

        if self._junction_rescue_used or not self._junction_original_attempts or self._junction_rescue_cap == 0:
            finish("disabled, already tried, or no initial MFDW")
            return
        if (self.weight_type is not int or self.flow_attr_origin != "edge" or self.subpath_constraints
                or self.edges_to_ignore or self._catfish_model is None
                or self.optimization_options.get("catfish_mfdw_weights", self.catfish_mfdw_weights) != "union"):
            finish("out of scope")
            return
        current, lower = self._incumbent_upper_bound(), self.get_lowerbound_k()
        stats.update(junction_rescue_previous_upper=previous, junction_rescue_upper=current, junction_rescue_lower=lower)
        if current is None or current <= lower:
            finish("already certified")
            return
        if previous is None or current >= previous:
            finish("no strict incumbent improvement")
            return
        if current - lower > self._junction_rescue_gap:
            finish("gap too large")
            return
        remaining = self.time_limit - self.solve_time_elapsed
        budget = min(self._junction_rescue_cap, 0.2 * max(0, remaining))
        deadline = min(start + budget, self.solve_time_start + self.time_limit)
        if budget <= 0:
            finish("time limit")
            return
        # Preserve the original MFDW's valid, possibly weaker constraint bound.
        lowers = [x[0] for x in self._junction_original_attempts if x[0] is not None]
        constraint_lower = min([lower] + lowers)
        flows = mfdbounds.get_constrained_flows(self._st_graph(), self.flow_attr, self.edges_to_ignore)
        values = set(mfdbounds.get_mfdw_default_weights(flows)) | set(self._catfish_model.get_weights())
        if self._heuristic_model is not None:
            values.update(self._heuristic_model.get_weights())
        weights = sorted(values)
        signature = _signature(constraint_lower, current - 1, weights)
        if signature in self._junction_original_attempts:
            finish("unchanged domain and bounds")
            return
        left = deadline - time.perf_counter()
        if left <= 0:
            finish("time limit")
            return
        self._junction_rescue_used = True
        stats.update(junction_rescue_constraint_lower=constraint_lower,
                     junction_rescue_constraint_upper=current - 1,
                     junction_rescue_weights=weights, junction_rescue_budget=budget)
        options = copy.deepcopy(self.solver_options)
        options["time_limit"] = left
        options["build_time_limit"] = min(options.get("build_time_limit", float("inf")), left)
        try:
            model = mfdbounds.MFDWModel(self.G, self.flow_attr, edges_to_ignore=self.edges_to_ignore,
                weights=weights, lowerbound=constraint_lower, upperbound=current - 1, solver_options=options)
            if time.perf_counter() >= deadline:
                finish("time limit")
                return
            model.solve()
            # Acceptance aliases the child's statistics and then appends parent
            # statistics. Snapshot here to avoid making a self-referential dict.
            stats["junction_rescue_native"] = dict(model.solve_statistics)
            if time.perf_counter() >= deadline:
                finish("time limit")
                return
            if model.is_solved() and model.is_valid_solution():
                count = len(model.get_solution()["paths"])
                if time.perf_counter() >= deadline:
                    finish("time limit")
                    return
                if count < current:
                    self._mfdw_model = model
                    stats["junction_rescue_paths"] = count
                    finish("improved")
                    return
            finish("no improved primal")
        except ModelBuildTimeLimitError:
            finish("time limit")

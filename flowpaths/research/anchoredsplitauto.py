"""Opt-in adaptive policy for the hard Catfish MFD experiment; no default changes.

The cheap bound uses unrestricted physical-anchor subset sums. If the largest
mandatory-free antichain has W edges and its anchor has t edges, every positive
integer decomposition has at least t + ceil(W/2) paths. At an unresolved gap of
one, W=2(k-t), and 3<=k-t<=5, use an anchored, covered and labeled exact compact
model for the remaining wall budget. Other cases retain ordinary AUTO.

This gate was chosen from historical results. It is a development policy, not
an independently validated universal replacement for AUTO. It deliberately
excludes subpath constraints, ignored edges, noninteger weights and nonconserved
flows. Native timeouts never raise a lower bound.
"""
import copy
import math
import numbers
import time

import networkx as nx

from flowpaths.minflowdecomp import MinFlowDecomp
from flowpaths.utils import splitweights
from flowpaths.utils.splitfreecover import _anchor_free_cover
from flowpaths.utils.solverwrapper import ModelBuildTimeLimitError


class AnchoredSplitAutoMFD(MinFlowDecomp):
    """Experimental MinFlowDecomp; invoke explicitly, usually with mode='auto'.

    Preprocessing has a cooperative cap of min(1 second, 2% of remaining time)
    by default: cut generation and matching can overrun before the next check.
    The native compact stage uses the remaining time, unless explicitly capped
    here or by split_weights_mfdw_time_limit. Existing manual split-off switches
    and an explicit split_weights_max_extra are respected.

    An additional probe is disabled by default. Set anchored_split_probe_time_limit
    to a positive finite cap to try nonsaturated gap-one instances with at least
    half of the free layers forced. This probe also receives at most25% of the
    remaining time. Its selection is an empirical scheduling rule.

    Saturated decisions may optionally add guarded pairing rows before native
    optimization. Set anchored_split_static_pair_time_limit to a positive cap;
    this preprocessing also receives at most one second and5% of the native-stage budget.
    """

    def __init__(self, *args, anchored_split_preprocessing_time_limit=1.0,
                 anchored_split_max_extra=5, anchored_split_time_limit=None,
                 anchored_split_probe_time_limit=0.0,
                 anchored_split_static_pair_time_limit=0.0, **kwargs):
        for name, cap in (("anchored_split_preprocessing_time_limit", anchored_split_preprocessing_time_limit),
                          ("anchored_split_time_limit", anchored_split_time_limit),
                          ("anchored_split_probe_time_limit", anchored_split_probe_time_limit),
                          ("anchored_split_static_pair_time_limit", anchored_split_static_pair_time_limit)):
            if cap is None and name == "anchored_split_time_limit":
                continue
            if (isinstance(cap, bool) or not isinstance(cap, numbers.Real)
                    or not math.isfinite(cap) or cap < 0):
                raise ValueError(f"{name} must be a finite nonnegative number")
        if (isinstance(anchored_split_max_extra, bool)
                or not isinstance(anchored_split_max_extra, numbers.Integral)
                or anchored_split_max_extra < 0):
            raise ValueError("anchored_split_max_extra must be a nonnegative integer")
        self._anchored_prepared = False
        self._anchored_data = None
        self.anchored_split_preprocessing_time_limit = anchored_split_preprocessing_time_limit
        self.anchored_split_max_extra = anchored_split_max_extra
        self.anchored_split_time_limit = anchored_split_time_limit
        self.anchored_split_probe_time_limit = anchored_split_probe_time_limit
        self.anchored_split_static_pair_time_limit = anchored_split_static_pair_time_limit
        super().__init__(*args, **kwargs)

    def _prepare_anchored_split(self, lowerbound):
        if self._anchored_prepared:
            return self._anchored_data
        self._anchored_prepared = True
        stats = self._bounds_statistics
        if (self.weight_type is not int or self.subpath_constraints or self.edges_to_ignore
                or self.G.is_multigraph() or not nx.is_directed_acyclic_graph(self.G)):
            stats["anchored_auto_scope"] = "skipped"
            return None
        flows = {}
        for u, v, data in self.G.edges(data=True):
            f = data.get(self.flow_attr)
            if f is None or f < 0 or int(f) != f:
                stats["anchored_auto_scope"] = "noninteger flow"
                return None
            flows[u, v] = int(f)
        if any(self.G.in_degree(v) and self.G.out_degree(v)
               and sum(flows[e] for e in self.G.in_edges(v)) != sum(flows[e] for e in self.G.out_edges(v))
               for v in self.G):
            stats["anchored_auto_scope"] = "nonconserved flow"
            return None
        upperbound = self._incumbent_upper_bound()
        if upperbound is not None and upperbound <= lowerbound:
            stats["anchored_auto_scope"] = "already certified"
            return None
        start = time.perf_counter()
        remaining = self.time_limit - self.solve_time_elapsed
        budget = min(self.anchored_split_preprocessing_time_limit, 0.02 * remaining)
        if budget <= 0:
            stats["anchored_auto_scope"] = "no time"
            return None
        deadline = start + budget
        stG = self._st_graph()
        cuts = splitweights.one_crossing_cuts(stG, flows, with_edges=True)
        width = max((sum(V.values()) for _, V, _ in cuts), default=0)
        best = None
        for name, V, cut in cuts:
            if time.perf_counter() >= deadline:
                break
            if sum(V.values()) != width:
                continue
            anchor = [e for e in cut if flows.get(e, 0) > 0]
            forced, required, _ = _anchor_free_cover(stG, flows, anchor, deadline=deadline)
            # Strict improvement retains the generator's first anchor on ties.
            if best is None or required > best["required_free"]:
                best = dict(name=name, V=V, anchor=anchor, width=width,
                            required_free=required, mandatory_edges=len(forced), stG=stG)
        self._anchored_data = best
        stats["anchored_auto_preprocess_time"] = time.perf_counter() - start
        stats["anchored_auto_scope"] = "prepared" if best else "no anchor within budget"
        if best:
            stats.update(anchored_auto_anchor=best["name"], anchored_auto_width=width,
                         anchored_auto_required_free=best["required_free"],
                         anchored_auto_mandatory_edges=best["mandatory_edges"])
        return best

    def get_lowerbound_k(self):
        lowerbound = super().get_lowerbound_k()
        if not self.optimization_options.get("use_split_weights_lowerbound", True):
            return lowerbound
        data = self._prepare_anchored_split(lowerbound)
        if data:
            bound = data["width"] + (data["required_free"] + 1) // 2
            self._bounds_statistics["anchored_auto_lowerbound"] = bound
            self._lowerbound_k = max(lowerbound, bound)
        return self._lowerbound_k

    def _decide_split_k(self, k):
        options = self.optimization_options
        if not options.get("optimize_with_split_weights", True):
            return super()._decide_split_k(k)
        data = self._prepare_anchored_split(self.get_lowerbound_k())
        upper = self._incumbent_upper_bound()
        max_extra = min(self.anchored_split_max_extra, options.get("split_weights_max_extra", float("inf")))
        j = k - data["width"] if data else -1
        common_gate = data and 3 <= j <= max_extra and upper == k + 1
        saturated = common_gate and data["required_free"] == 2 * j
        probe = (common_gate and self.anchored_split_probe_time_limit > 0
                 and j <= data["required_free"] < 2 * j)
        if not (saturated or probe):
            return super()._decide_split_k(k)
        start = time.perf_counter()
        remaining = self.time_limit - self.solve_time_elapsed
        caps = [remaining]
        if probe:
            caps.extend([self.anchored_split_probe_time_limit, 0.25 * remaining])
        for cap in (self.anchored_split_time_limit, options.get("split_weights_mfdw_time_limit")):
            if cap is not None:
                caps.append(cap)
        budget = min(caps)
        if budget <= 0:
            return None, None
        deadline = start + budget
        so = self._loop_solver_options()
        so["time_limit"] = budget
        so["build_time_limit"] = min(so.get("build_time_limit", float("inf")), budget)
        extra = {}
        if saturated and self.anchored_split_static_pair_time_limit > 0:
            extra["static_pair_time_limit"] = min(self.anchored_split_static_pair_time_limit, 1.0, 0.05 * budget)
        model = splitweights.SplitMFDWModel(
            self.G, self.flow_attr, data["V"], k, stG=data["stG"], anchor_cut=data["anchor"],
            solver_options=so, decision_only=True, singleton_subset_covers=True, label_mandatory_free=True, **extra)
        # Anchor validation occurs in the constructor and belongs to this stage's budget.
        left = deadline - time.perf_counter()
        status = "kTimeLimit"
        if left > 0:
            model.solver_options["time_limit"] = left
            model.solver_options["build_time_limit"] = min(so["build_time_limit"], left)
            try:
                model.solve()
                status = model.solve_statistics.get("split_model_status", status)
            except ModelBuildTimeLimitError:
                status = "kTimeLimit"
        self._bounds_statistics.setdefault("anchored_auto_decisions", []).append(
            dict(k=k, j=j, anchor=data["name"], status=status, budget=budget,
                 stage="probe" if probe else "saturated",
                 time=time.perf_counter() - start, model_stats=copy.deepcopy(model.solve_statistics)))
        if model.is_solved() and model.is_valid_solution():
            return "solved", model
        if status == "kInfeasible":
            return "infeasible", None
        return None, None

import time

import networkx as nx

import flowpaths.utils as utils
from flowpaths.minerrorflow import MinErrorFlow, prune_zero_flow
from flowpaths.minflowdecomp import MinFlowDecomp


class CorrectedMinFlowDecomp:
    """
    Two-stage decomposition of noisy weights: correct the weights to a flow with `MinErrorFlow` (by default the grid
    correction with `grid_unit="auto"`), then decompose the corrected flow with `MinFlowDecomp`.

    With a grid unit $q$, the corrected values are $q \\cdot y_e$ with $y_e$ integer; the decomposition is computed on
    the integers $y$ (the zero-flow elements removed), and the weights of its paths are multiplied by $q$. Since every
    flow decomposition of $y$ gives one of $q \\cdot y$ with the same paths, this is a minimum flow decomposition of the
    corrected flow, with small integer values.
    """

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        flow_attr_origin: str = "edge",
        error_norm: str = "l1",
        grid_unit="auto",
        weight_type: type = int,
        subpath_constraints: list = None,
        elements_to_ignore: list = [],
        error_scaling: dict = {},
        additional_starts: list = [],
        additional_ends: list = [],
        grid_auto_options: dict = None,
        correction_kwargs: dict = None,
        optimization_options: dict = None,
        solver_options: dict = None,
    ):
        """
        Parameters
        ----------

        - `G`, `flow_attr`, `flow_attr_origin`, `elements_to_ignore`, `error_scaling`, `additional_starts`,
          `additional_ends`, `subpath_constraints`: as in `MinErrorFlow` and `MinFlowDecomp` (the subpath constraints
          are passed to both: the correction keeps their elements positive, the decomposition satisfies them).
        - `error_norm: str`, optional

            The norm of the correction, `"l1"` (default) or `"l2"` (see `MinErrorFlow`).

        - `grid_unit`, `grid_auto_options`: the grid correction of `MinErrorFlow`. Default `"auto"` (the unit is
          chosen from the data, see `MinErrorFlow`); a number $q > 0$ fixes it; `None` is the plain correction
          (then `weight_type` is the type of the corrected values and of the path weights).

        - `weight_type: type`, optional

            `int` (default) or `float`; used only with `grid_unit=None` (with a grid the decomposition is always on
            integers).

        - `correction_kwargs: dict`, optional

            Other keyword arguments of `MinErrorFlow` (e.g. `sparsity_lambda`, `candidate_edges`).

        - `optimization_options: dict`, optional

            The `optimization_options` of `MinFlowDecomp` (default `{"mode": "auto"}`). With `grid_unit="auto"`, they
            are also used by the scan of the grid units (unless `grid_auto_options` sets `mfd_optimization_options`).

        - `solver_options: dict`, optional

            The solver options of both stages. Its `time_limit` is the time limit of the whole pipeline: the
            decomposition gets the time left by the correction.
        """
        if error_norm not in ("l1", "l2"):
            utils.logger.error(f"{__name__}: error_norm must be 'l1' or 'l2', not {error_norm!r}")
            raise ValueError(f"error_norm must be 'l1' or 'l2', not {error_norm!r}")
        if weight_type not in (int, float):
            raise ValueError(f"weight_type must be int or float, not {weight_type}")
        self.G = G
        self.flow_attr = flow_attr
        self.flow_attr_origin = flow_attr_origin
        self.error_norm = error_norm
        self.grid_unit = grid_unit
        self.weight_type = weight_type
        self.subpath_constraints = list(subpath_constraints or [])
        self.elements_to_ignore = list(elements_to_ignore)
        self.error_scaling = dict(error_scaling)
        self.additional_starts = list(additional_starts)
        self.additional_ends = list(additional_ends)
        self.optimization_options = dict({"mode": "auto"} if optimization_options is None else optimization_options)
        self.grid_auto_options = dict(grid_auto_options or {})
        if grid_unit == "auto":
            self.grid_auto_options.setdefault("mfd_optimization_options", dict(self.optimization_options))
        self.correction_kwargs = dict(correction_kwargs or {})
        self.solver_options = dict(solver_options or {})
        self.correction_model = None
        self.decomposition_model = None
        self.solve_statistics = {}
        self._solution = None
        self._is_solved = None

    def solve(self) -> bool:
        """Runs the correction and the decomposition. Returns `True` if both were solved."""
        start = time.perf_counter()
        time_limit = self.solver_options.get("time_limit", float("inf"))
        time_limit = float("inf") if time_limit is None else time_limit
        remaining = lambda: time_limit - (time.perf_counter() - start)
        stats = self.solve_statistics
        self._is_solved = False
        self.correction_model = MinErrorFlow(
            self.G, self.flow_attr, flow_attr_origin=self.flow_attr_origin, weight_type=self.weight_type,
            elements_to_ignore=self.elements_to_ignore, error_scaling=self.error_scaling,
            additional_starts=self.additional_starts, additional_ends=self.additional_ends,
            solver_options=dict(self.solver_options), error_norm=self.error_norm,
            subpath_constraints=self.subpath_constraints or None, grid_unit=self.grid_unit,
            grid_auto_options=self.grid_auto_options if self.grid_unit == "auto" else None,
            **self.correction_kwargs)
        corrected = self.correction_model.solve()
        cstats = self.correction_model.solve_statistics
        # with grid_unit="auto", the scan's decompositions are decomposition time
        scan_mfd_time = cstats.get("grid_mfd_time", 0.0)
        stats["correction_time"] = time.perf_counter() - start - scan_mfd_time
        stats["decomposition_time"] = scan_mfd_time
        stats["grid_unit"] = getattr(self.correction_model, "grid_unit_value", None)
        for key in ("grid_auto_scan", "grid_auto_mean_error", "grid_auto_tau"):
            if key in cstats:
                stats[key] = cstats[key]
        if not corrected:
            stats["status"] = "correction_not_solved"
            return False
        solution = self.correction_model.get_solution()
        q = solution.get("grid_unit")
        mfd = getattr(self.correction_model, "_grid_auto_mfd", None)
        stats["decomposition_reused_from_scan"] = mfd is not None
        if mfd is None:
            graph = solution["grid_graph"] if q is not None else solution["graph"]
            H = prune_zero_flow(graph, self.flow_attr, self.flow_attr_origin)
            present = (lambda x: x in H) if self.flow_attr_origin == "node" else (lambda x: H.has_edge(*x))
            so = dict(self.solver_options)
            if time_limit != float("inf"):
                if remaining() <= 0:
                    stats["status"] = "decomposition_not_solved"
                    return False
                so["time_limit"] = remaining()
            t0 = time.perf_counter()
            try:
                mfd = MinFlowDecomp(
                    H, self.flow_attr, flow_attr_origin=self.flow_attr_origin,
                    weight_type=int if q is not None else self.weight_type,
                    subpath_constraints=self.subpath_constraints,
                    elements_to_ignore=[x for x in self.elements_to_ignore if present(x)],
                    additional_starts=[v for v in self.additional_starts if v in H],
                    additional_ends=[v for v in self.additional_ends if v in H],
                    optimization_options=dict(self.optimization_options), solver_options=so)
                ok = mfd.solve()
            except Exception as exc:  # e.g. the time limit reached while building the model
                utils.logger.warning(f"{__name__}: MinFlowDecomp of the corrected flow failed: {exc}")
                ok = False
            stats["decomposition_time"] += time.perf_counter() - t0
            if not ok:
                stats["status"] = "decomposition_not_solved"
                return False
        self.decomposition_model = mfd
        decomposition = mfd.get_solution()
        paths, weights = [], []
        for path, w in zip(decomposition["paths"], decomposition["weights"]):
            if q is not None:
                w = int(round(w)) * int(q) if float(q).is_integer() else q * w
            paths.append(list(path))
            weights.append(w)
        self._solution = {"paths": paths, "weights": weights, "grid_unit": q,
                          "corrected_graph": solution["graph"], "correction": solution}
        stats["status"] = "solved"
        stats["num_paths"] = sum(1 for w in weights if w > 0)
        self._is_solved = True
        return True

    def is_solved(self) -> bool:
        """Whether both stages were solved."""
        return bool(self._is_solved)

    def get_solution(self, remove_empty_paths: bool = True) -> dict:
        """
        The solution: a dict with `paths`, `weights` (in the units of the input weights: $q$ times the weights of the
        decomposition of $y$), `grid_unit` ($q$, or `None`), `corrected_graph` (the corrected flow, values $q \\cdot y$)
        and `correction` (the solution of `MinErrorFlow`). With `remove_empty_paths`, paths of weight 0 are dropped.
        """
        if not self._is_solved:
            raise Exception("Model not solved. Call solve() first; if it returned False, see solve_statistics['status'].")
        if not remove_empty_paths:
            return self._solution
        keep = [i for i, w in enumerate(self._solution["weights"]) if w > 0 and len(self._solution["paths"][i]) > 0]
        return dict(self._solution, paths=[self._solution["paths"][i] for i in keep],
                    weights=[self._solution["weights"][i] for i in keep])

import math
import time
import numbers
import networkx as nx
import flowpaths.utils as utils
import flowpaths.stdag as stdag
import flowpaths.kleastsquares as kls
import flowpaths.minerrorflow as mef
import flowpaths.numpathsoptimization as npo


class SparsestLeastSquares(npo.NumPathsOptimization):
    # The relative slack added to the budget, for the solver tolerances (at least SolverWrapper.tolerance)
    budget_relative_slack = 1e-6

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        weight_type: type = float,
        epsilon_abs: float | None = None,
        epsilon_rel: float = 0.0,
        objective_budget: float | None = None,
        min_num_paths: int = 1,
        max_num_paths: int | None = None,
        time_limit: float = float("inf"),
        optimize_fit: bool = True,
        **kwargs,
    ):
        """
        This class finds the **sparsest least-squares decomposition at a near-optimal fit**: the smallest $k$ such that
        there are $k$ weighted paths whose [k-Least Squares](k-least-squares.md) objective (the sum over the edges of
        $c_e (f_e - \\sum_{i : e \\in P_i} w_i)^2$) is at most a budget $B$, together with the best such decomposition
        for this $k$.

        The budget is relative to the lower bound $L^*$ = the least squared error of **any** flow, i.e. the value of the
        convex QP [MinErrorFlow](minimum-error-flow.md) with `error_norm="l2"` (the projection of the weights onto the cone of
        flows, which is the relaxation optimized by the Frank-Wolfe methods of Besançon, ECAI 2025, up to a rescaling).
        Since a $k$-path decomposition is a flow, $L^*$ is a lower bound for k-Least Squares at every $k$ (also with subpath
        constraints). The budget is
        $$
        B = (1 + \\delta) L^* + \\varepsilon,
        $$
        where $\\delta$ = `epsilon_rel` and $\\varepsilon$ = `epsilon_abs`, unless `objective_budget` is given.

        !!! info "The default $\\varepsilon$ (integer weights)"

            With `weight_type=int`, the explained flow is an integer flow, so the least squared error of an **integer**
            flow, $L^*_{int}$ = [MinErrorFlow](minimum-error-flow.md) with `error_norm="l2"` and `weight_type=int`, is also a
            lower bound at every $k$, and $L^*_{int} \\geq L^*$. The default is $\\varepsilon = L^*_{int} - L^*$ (the integrality
            gap, the analogue of the rounding of FW-C), so that with $\\delta = 0$ the budget is $L^*_{int}$: the sparsest
            decomposition among the integer decompositions of optimal fit. This budget is attainable without subpath
            constraints, because every integer flow in a DAG is the sum of at most $|E| - |V| + 2$ integer-weighted paths.
            With `weight_type=float`, the default is $\\varepsilon = 0$ (the budget $L^*$ is attainable in the same way).

        The class is a [NumPathsOptimization](numpathsoptimization.md) over [k-Least Squares](k-least-squares.md): for
        $k$ = `min_num_paths`, `min_num_paths` + 1, ..., the k-Least Squares model is solved with the solver option
        `objective_cutoff` $= B$ (so that it is infeasible if its optimum is larger than $B$) and with
        `objective_upper_bound` $= B$ (which enables its exact reductions: the edges with $c_e f_e^2 > B$ must be covered,
        and $|f_e - \\phi_e| \\leq \\sqrt{B / c_e}$; they keep every solution of objective at most $B$). The loop stops at the
        first feasible $k$. The initial $k$ is at least the minimum number of paths covering the edges with $c_e f_e^2 > B$.

        Parameters
        ----------
        - `G: nx.DiGraph`

            The input directed acyclic graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html).

        - `flow_attr: str`

            The attribute name from where to get the flow values (or weights) on the edges (or nodes).

        - `weight_type: type`, optional

            `int` or `float` (default), the type of the path weights.

        - `epsilon_abs: float`, optional

            The absolute slack $\\varepsilon \\geq 0$ of the budget. Default `None`: $L^*_{int} - L^*$ for integer weights, and $0$ for float weights.

        - `epsilon_rel: float`, optional

            The relative slack $\\delta \\geq 0$ of the budget. Default is `0`.

        - `objective_budget: float`, optional

            If given, the budget $B$ itself (then `epsilon_abs` and `epsilon_rel` are not used).

        - `min_num_paths: int`, optional

            The smallest $k$ to try (the lower bound above is also applied). Default is `1`.

        - `max_num_paths: int`, optional

            The largest $k$ to try. Default: $|E| - |V| + 2$ of the graph with a global source and a global sink (every
            flow is the sum of at most this many paths), plus the number of subpath constraints.

        - `time_limit: float`, optional

            The time limit (in seconds) of the whole loop. Default is `float("inf")`.

        - `optimize_fit: bool`, optional

            If `True` (default), the returned decomposition has the least objective value among the decompositions with the
            smallest $k$. If `False`, the solver stops at the first decomposition within the budget (solver option
            `objective_target` $= B$), which is faster; the smallest $k$ is the same.

        - `**kwargs`

            The other parameters of [k-Least Squares](k-least-squares.md) (for example `flow_attr_origin`,
            `subpath_constraints`, `elements_to_ignore`, `error_scaling`, `additional_starts`, `additional_ends`,
            `additional_edges`, `optimization_options`, `solver_options`, `exact`, `least_squares_breakpoints`),
            except `k` and `objective_upper_bound`.

        !!! warning "The piecewise-linear approximation (HiGHS)"

            With HiGHS, k-Least Squares minimizes a piecewise-linear under-estimate of the squared errors (see
            `least_squares_breakpoints`), so the budget is applied to this under-estimate: the returned decomposition
            may have a true objective value larger than $B$ (reported in `solve_statistics["budget_satisfied"]`), and
            the returned $k$ is then a lower bound on the smallest $k$ within the budget. With Gurobi (`exact`), the
            model is the exact MIQP. With integer weights, `least_squares_breakpoints="integer"` makes the approximation exact.

        After `solve()`, `solve_statistics` also contains `"L_star"`, `"L_star_int"` (integer weights with the default
        `epsilon_abs`, `None` otherwise), `"objective_budget"`,
        `"lowerbound_k_forced_edges"`, `"lower_bound_time"`, `"true_objective_value"` and `"budget_satisfied"`.

        Raises
        ------
        - `ValueError`: if the graph has cycles, if `k` or `objective_upper_bound` is passed, if a slack is negative,
          or if the lower bound QP is not solved.
        """
        for key in ("k", "objective_upper_bound"):
            if key in kwargs:
                utils.logger.error(f"{__name__}: do not pass `{key}`, it is set by SparsestLeastSquares")
                raise ValueError(f"Do not pass `{key}` to SparsestLeastSquares: it is set internally.")
        if not nx.is_directed_acyclic_graph(G):
            utils.logger.error(f"{__name__}: the graph must be acyclic")
            raise ValueError("SparsestLeastSquares supports only acyclic graphs.")
        for name, value in (("epsilon_abs", epsilon_abs), ("epsilon_rel", epsilon_rel), ("objective_budget", objective_budget)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, numbers.Real)
                                      or not math.isfinite(value) or value < 0):
                utils.logger.error(f"{__name__}: {name} must be a finite number >= 0, not {value!r}")
                raise ValueError(f"{name} must be a finite number >= 0, not {value!r}")

        self.G_input = G
        self.flow_attr = flow_attr
        self.weight_type = weight_type
        solver_options = dict(kwargs.get("solver_options", None) or {})
        lower_bound_start = time.perf_counter()
        self.L_star = self._least_squared_error_of_a_flow(G, flow_attr, float, kwargs, solver_options)
        self.L_star_int = None
        # L*_int is needed only for the default epsilon_abs
        if weight_type == int and objective_budget is None and epsilon_abs is None:
            self.L_star_int = self._least_squared_error_of_a_flow(G, flow_attr, int, kwargs, solver_options)
        lower_bound_time = time.perf_counter() - lower_bound_start

        if objective_budget is not None:
            budget = float(objective_budget)
        else:
            if epsilon_abs is None:
                epsilon_abs = max(0.0, self.L_star_int - self.L_star) if weight_type == int else 0.0
            budget = (1 + epsilon_rel) * self.L_star + epsilon_abs
        self.objective_budget = budget
        tolerance = max(SparsestLeastSquares.budget_relative_slack, solver_options.get("tolerance", 1e-6))
        self._budget_with_slack = budget + tolerance * max(1.0, budget)

        model_kwargs = dict(kwargs)
        model_solver_options = dict(solver_options)
        model_solver_options["objective_cutoff"] = self._budget_with_slack
        if not optimize_fit:
            model_solver_options["objective_target"] = self._budget_with_slack
        self.optimize_fit = optimize_fit
        model_kwargs["solver_options"] = model_solver_options
        model_kwargs["objective_upper_bound"] = self._budget_with_slack
        model_kwargs["weight_type"] = weight_type

        self.lowerbound_k_forced_edges = self._forced_edges_lower_bound(G, flow_attr, kwargs)
        if max_num_paths is None:
            st = stdag.stDAG(G, additional_starts=kwargs.get("additional_starts", []), additional_ends=kwargs.get("additional_ends", []))
            max_num_paths = st.number_of_edges() - st.number_of_nodes() + 2 + len(kwargs.get("subpath_constraints", []) or [])
        min_num_paths = max(min_num_paths, self.lowerbound_k_forced_edges)
        self._lower_bound_statistics = {
            "L_star": self.L_star,
            "L_star_int": self.L_star_int,
            "objective_budget": budget,
            "lowerbound_k_forced_edges": self.lowerbound_k_forced_edges,
            "lower_bound_time": lower_bound_time,
        }

        super().__init__(
            model_type=kls.kLeastSquares,
            stop_on_first_feasible=True,
            min_num_paths=min_num_paths,
            max_num_paths=max(max_num_paths, min_num_paths),
            time_limit=time_limit,
            G=G,
            flow_attr=flow_attr,
            **{key: value for key, value in model_kwargs.items() if key not in ("G", "flow_attr")},
        )

    @staticmethod
    def _least_squared_error_of_a_flow(G, flow_attr, weight_type, kwargs, solver_options) -> float:
        """
        The least (scaled) squared error of a flow (continuous or integer), with the error scaling, ignored elements and
        additional start/end nodes of the k-Least Squares model. The additional edges (penalized, and not in G) are added
        to the graph as ignored edges: this is a relaxation, because their penalty is non-negative.
        """
        flow_attr_origin = kwargs.get("flow_attr_origin", "edge")
        graph = G
        elements_to_ignore = list(kwargs.get("elements_to_ignore", []) or [])
        additional_edges = list(kwargs.get("additional_edges", []) or [])
        if additional_edges:
            graph = G.copy()
            for (u, v) in additional_edges:
                if not graph.has_edge(u, v):
                    graph.add_edge(u, v)
                    elements_to_ignore.append((u, v))
        options = {key: value for key, value in solver_options.items() if key not in ("objective_cutoff", "objective_target")}
        model = mef.MinErrorFlow(
            graph,
            flow_attr=flow_attr,
            flow_attr_origin=flow_attr_origin,
            weight_type=weight_type,
            elements_to_ignore=elements_to_ignore,
            error_scaling=kwargs.get("error_scaling", {}) or {},
            additional_starts=kwargs.get("additional_starts", []) or [],
            additional_ends=kwargs.get("additional_ends", []) or [],
            solver_options=options,
            error_norm="l2",
        )
        model.solve()
        if not model.is_solved():
            utils.logger.error(f"{__name__}: the L2 minimum error flow (weight_type={weight_type.__name__}) was not solved")
            raise ValueError(f"SparsestLeastSquares: the L2 minimum error flow (weight_type={weight_type.__name__}) was not solved.")
        solution = model.get_solution()
        return max(0.0, float(solution["objective_value"]))

    def _forced_edges_lower_bound(self, G, flow_attr, kwargs) -> int:
        """
        The minimum number of paths covering the edges e with c_e f_e^2 > B (each of them has a positive explained flow in
        every solution of objective at most B). Computed for edge weights only (1 otherwise).
        """
        if kwargs.get("flow_attr_origin", "edge") != "edge":
            return 1
        ignored = set(kwargs.get("elements_to_ignore", []) or [])
        error_scaling = kwargs.get("error_scaling", {}) or {}
        forced = {(u, v) for u, v, data in G.edges(data=True)
                  if (u, v) not in ignored and error_scaling.get((u, v), 1) * data.get(flow_attr, 0) ** 2 > self._budget_with_slack}
        if not forced:
            return 1
        st = stdag.stDAG(G, additional_starts=kwargs.get("additional_starts", []) or [], additional_ends=kwargs.get("additional_ends", []) or [])
        return max(1, st.get_width(edges_to_ignore=[e for e in st.edges() if e not in forced]))

    def solve(self) -> bool:
        """
        Solves the problem (see [NumPathsOptimization](numpathsoptimization.md)). Returns `True` if a decomposition within
        the budget was found (with the piecewise-linear approximation: within the budget for the approximation).
        """
        solved = super().solve()
        if self.solve_statistics is None:
            self.solve_statistics = {}
        self.solve_statistics.update(self._lower_bound_statistics)
        if solved:
            true_objective_value = self.model.get_objective_value()
            self.solve_statistics["true_objective_value"] = true_objective_value
            self.solve_statistics["num_paths"] = self.model.k
            self.solve_statistics["budget_satisfied"] = true_objective_value <= self._budget_with_slack
            if not self.solve_statistics["budget_satisfied"]:
                utils.logger.warning(f"{__name__}: the decomposition has objective {true_objective_value} > budget {self.objective_budget} (piecewise-linear approximation)")
        return solved

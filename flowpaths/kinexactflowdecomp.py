import math
import time
import networkx as nx
import flowpaths.stdag as stdag
import flowpaths.abstractpathmodeldag as pathmodel
import flowpaths.kflowdecomp as kflowdecomp
from flowpaths.utils import weighttype
import flowpaths.utils as utils
import flowpaths.utils.solverwrapper as sw
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import cpsatbackend
from flowpaths.utils import solverchoice
from flowpaths.utils import inexactflow
from flowpaths.utils import optimizationoptions
from flowpaths.utils import weightorder

INF = float("inf")


class kInexactFlowDecomp(pathmodel.AbstractPathModelDAG):
    """
    A class to decompose an *inexact flow* (an interval `[lb, ub]` on every edge) of a directed acyclic graph into a
    given number `k` of weighted paths (Williams, Reynolds and Mumey, BIBM 2019).
    """
    # The safe lists fixed to distinct paths are chosen by the exact selection "incompatible_lex" (as kFlowDecomp)
    safe_lists_selection_default = "incompatible_lex"
    # The model supports the unitig contraction: the edges of a chain carry the same paths, so the chain gets the
    # interval [max lb, min ub] (see flowpaths/utils/contraction.py)
    supports_contraction = True
    # storing some defaults (see the documentation of the optimizations in flowpaths/utils/inexactflow.py)
    optimize_with_greedy = True
    optimize_with_flow_safe_paths = True
    optimize_with_exact_flow_delegation = True
    optimize_with_weight_sum_lowerbound = True
    # The product flow conservation rows are valid inequalities here too (exact). Default rule
    # (_product_flow_conservation_default): on iff at least this many of the k paths have no safe list fixed to them
    product_flow_conservation_min_free_paths = 2
    # The order rules on the path weights (see flowpaths/utils/weightorder.py). None: applied with integer weights and
    # the solvers with which they were measured to help
    optimize_with_weight_order_rules = None
    weight_order_rules_default_solvers = ("highs", "gurobi", "cpsat")

    # The type that weight_type="auto" means if all input values are integers: int, or float (then "auto" always means
    # float). See flowpaths/utils/weighttype.py.
    auto_weight_type_on_integer_data = int
    # The solver chosen by external_solver="auto" for integer weights (see flowpaths/utils/solverchoice.py)
    automatic_solver = "cpsat"

    def __init__(
        self,
        G: nx.DiGraph,
        lowerbound_attr: str,
        upperbound_attr: str,
        k: int,
        flow_attr_origin: str = "edge",
        weight_type: type | str = "auto",
        minimize_total_weight: bool = False,
        subpath_constraints: list = [],
        subpath_constraints_coverage: float = 1.0,
        subpath_constraints_coverage_length: float = None,
        subpath_constraints_min_weight: float = None,
        length_attr: str = None,
        elements_to_ignore: list = [],
        optimization_options: dict = {},
        solver_options: dict = {},
    ):
        """
        Initialize the k-Inexact Flow Decomposition model for a given number of paths `k`.

        Parameters
        ----------
        - `G : nx.DiGraph`

            The input directed acyclic graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html).

        - `lowerbound_attr : str`, `upperbound_attr : str`

            The attribute names from where to get the lower bound $\\ell(e)$ and the upper bound $u(e)$ of the interval of
            every edge (or node, if `flow_attr_origin` is `"node"`). The bounds must satisfy $0 \\leq \\ell(e) \\leq u(e)$;
            the upper bound can be `float("inf")` (an unbounded interval).

        - `k: int`

            The number of paths to decompose in. Paths may get weight 0 (so a solution exists for every `k` at least the
            minimum number of paths, see [Minimum Inexact Flow Decomposition](minimum-inexact-flow-decomposition.md)).

        - `flow_attr_origin : str`, optional

            The origin of the interval attributes. Default is `"edge"`. Options:

            - `"edge"`: the intervals are on the edges of the graph.
            - `"node"`: the intervals are on the nodes of the graph. See [the documentation](node-expanded-digraph.md) on how node-weighted graphs are handled.

        - `weight_type : type | str`, optional

            The type of the weights: `int`, `float`, or `"auto"` (the default), which means `int` if all input values are
            integers (also as floats, such as `5.0`), and `float` otherwise. See [weight type](weight-type.md). An infinite
            upper bound does not count. With `int`, an interval $[\\ell, u]$ is the same as
            $[\\lceil \\ell \\rceil, \\lfloor u \\rfloor]$.

        - `minimize_total_weight : bool`, optional

            If `True`, among the decompositions into `k` paths, one with minimum total weight $\\sum_i w_i$ is returned
            (the tie-breaking objective of the paper). Default is `False`: any decomposition into `k` paths (a
            feasibility problem).

        - `subpath_constraints`, `subpath_constraints_coverage`, `subpath_constraints_coverage_length`,
          `subpath_constraints_min_weight`, `length_attr`

            As in [k-Flow Decomposition](k-flow-decomposition.md) (see [subpath constraints](subpath-constraints.md)).

        - `elements_to_ignore : list`, optional

            List of edges (or nodes, if `flow_attr_origin` is `"node"`) without an interval, i.e. with the interval
            $[0, \\infty)$. Default is an empty list. See [ignoring edges documentation](ignoring-edges.md)

        - `optimization_options : dict`, optional

            Dictionary with the optimization options. Default is an empty dict. See the [model page](k-inexact-flow-decomposition.md#3-optimizations)
            and the [optimization options documentation](solver-options-optimizations.md).

        - `solver_options : dict`, optional

            Dictionary with the solver options. Default is an empty dict. See [solver options documentation](solver-options-optimizations.md).

        Raises
        ----------
        - ValueError: If `weight_type` is not int, float or `"auto"`, or `k` is not a positive integer.
        - ValueError: If some edge (node) that is not ignored lacks one of the interval attributes, or has a negative,
          infinite lower bound, or an empty interval (lower bound larger than upper bound).
        - ValueError: If `flow_attr_origin` is not "node" or "edge", or the graph is not acyclic.
        """

        utils.logger.info(f"{__name__}: START initializing with graph id = {utils.fpid(G)}, k = {k}")

        # Handling node-weighted graphs (as kFlowDecomp)
        self.flow_attr_origin = flow_attr_origin
        self.G_internal, subpath_constraints_internal, edges_to_ignore_internal = internal_graph(
            G, flow_attr_origin, lowerbound_attr, length_attr, subpath_constraints, elements_to_ignore)

        weight_type, self.weight_type_reason = weighttype.resolve_weight_type(
            weight_type, self.G_internal, lowerbound_attr, edges_to_ignore_internal, upperbound_attr=upperbound_attr,
            min_weight=subpath_constraints_min_weight, model=self)
        if weight_type not in [int, float]:
            utils.logger.error(f"weight_type must be either int or float, not {weight_type}")
            raise ValueError(f"weight_type must be either int or float, not {weight_type}")
        solver_options = solverchoice.resolve_solver(
            self, solver_options, weight_type,
            {(u, v, attr): data.get(attr) for u, v, data in self.G_internal.edges(data=True) if (u, v) not in edges_to_ignore_internal
             for attr in (lowerbound_attr, upperbound_attr) if data.get(attr) != float("inf")},
            k=k, coefficients=[*([d.get(length_attr) for _, _, d in self.G_internal.edges(data=True)] if length_attr is not None else []),
                          subpath_constraints_coverage, subpath_constraints_coverage_length, subpath_constraints_min_weight])
        cpsatbackend.check_weight_type(weight_type, solver_options, type(self).__name__)
        self.weight_type = weight_type

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            utils.logger.error(f"{__name__}: k must be a positive integer, not {k}")
            raise ValueError(f"k must be a positive integer, not {k}")
        self.k = k
        self.original_k = k

        self.lowerbound_attr = lowerbound_attr
        self.upperbound_attr = upperbound_attr
        self.minimize_total_weight = bool(minimize_total_weight)
        self.input_subpath_constraints = subpath_constraints_internal
        self.subpath_constraints_coverage = subpath_constraints_coverage
        self.subpath_constraints_coverage_length = subpath_constraints_coverage_length
        self.subpath_constraints_min_weight = subpath_constraints_min_weight
        self.length_attr = length_attr
        self.edges_to_ignore_internal = set(edges_to_ignore_internal)
        self.solver_options = dict(solver_options or {})

        options = optimizationoptions.process_optimization_options(optimization_options, caller=type(self).__name__)
        self.optimization_options = options
        weightorder.check_options(options)
        instance = self.optimization_options.get("inexact_flow_instance", None)
        options.pop("inexact_flow_instance", None)
        if instance is None:
            instance = inexactflow.prepare_instance(
                self.G_internal, lowerbound_attr, upperbound_attr, edges_to_ignore_internal, weight_type,
                subpath_constraints_internal, options, self.solver_options, length_attr=length_attr,
                compute_decompositions=not self.minimize_total_weight, k=k)
        self.instance = instance

        self.solve_statistics = weighttype.model_statistics(self)
        self.solve_statistics["inexact_preprocessing"] = dict(instance.statistics)
        self._solution = None
        self._lowerbound_k = None
        self._delegate = None
        self._infeasible = False
        self._timed_out = False
        self._model_pi_vars = {}
        self.path_weights_vars = {}
        self._shortcut_weights = None

        if instance.status == inexactflow.TIME_LIMIT:
            self._init_time_limit()
            return
        if not instance.is_feasible():
            self._init_infeasible()
            return

        G_work = instance.G_work
        self._applied = set()
        if instance.statistics.get("interval_tightening", {}).get("edges_tightened", 0) > 0:
            self._applied.add("optimize_with_interval_tightening")
        if len(instance.pruned_edges) > 0:
            self._applied.add("optimize_with_zero_edge_pruning")

        # All lower bounds are 0 (and no constraint): k paths of weight 0
        if len(subpath_constraints_internal) == 0 and instance.all_lower_bounds_zero():
            path = self._any_source_sink_path(G_work)
            self._init_with_solution([list(path) for _ in range(self.k)], [0] * self.k, "all_lower_bounds_zero", options)
            return

        # Exact flows (lb = ub everywhere): a flow decomposition, with all the optimizations of kFlowDecomp
        delegation = options.get("optimize_with_exact_flow_delegation", kInexactFlowDecomp.optimize_with_exact_flow_delegation)
        if instance.degenerate and delegation:
            self._init_delegate(options)
            return
        self.solve_statistics["exact_flow_delegation"] = {
            "decision": f"{'given' if 'optimize_with_exact_flow_delegation' in options else 'default'}: "
                        f"{'off (not an exact flow)' if delegation else 'off'}"}

        # A heuristic decomposition with at most k paths is a solution (feasibility only)
        use_greedy = options.get("optimize_with_greedy", kInexactFlowDecomp.optimize_with_greedy)
        if use_greedy and not self.minimize_total_weight:
            for method, paths, weights in instance.decompositions:
                if len(paths) <= self.k and self._covers_constraints(paths, weights):
                    paths = [list(p) for p in paths] + [list(paths[0]) for _ in range(self.k - len(paths))]
                    weights = list(weights) + [0] * (self.k - len(weights))
                    self._init_with_solution(paths, weights, method, options)
                    self._applied.add("optimize_with_greedy")
                    self.solve_statistics["optimizations_applied"] |= self._applied
                    return

        # The (M)ILP
        self.G = stdag.stDAG(G_work)
        model_options = dict(options)
        model_options["trusted_edges_for_safety"] = instance.mandatory_edges()
        if len(instance.safe_paths) > 0:
            model_options["external_safe_paths"] = list(model_options.get("external_safe_paths", None) or []) + instance.safe_paths
            self._applied.add("optimize_with_flow_safe_paths")

        super().__init__(
            G=self.G,
            k=self.k,
            subpath_constraints=subpath_constraints_internal,
            subpath_constraints_coverage=subpath_constraints_coverage,
            subpath_constraints_coverage_length=subpath_constraints_coverage_length,
            subpath_constraints_min_weight=subpath_constraints_min_weight,
            length_attr=length_attr,
            optimization_options=model_options,
            solver_options=self.solver_options,
            solve_statistics=self.solve_statistics,
        )
        self.solve_statistics["optimizations_applied"] |= self._applied
        self.solve_statistics["kifd_method"] = "kInexactFlowDecomp"

        self.create_solver_and_paths()
        self._encode_inexact_flow_decomposition()

        utils.logger.info(f"{__name__}: END initialized with graph id = {utils.fpid(G)}, k = {self.k}")

    # ------------------------------------------------------------------ the cases without an (M)ILP
    def _init_infeasible(self):
        self._infeasible = True
        self._is_solved = False
        self.solver = None
        self.G = None
        self.solve_statistics["optimizations_applied"] = set()
        self.solve_statistics["solve_status"] = "infeasible"
        self.solve_statistics["infeasible_reason"] = self.instance.infeasible_reason

    def _init_time_limit(self):
        # The feasibility LP of the intervals reached the time limit: nothing is known (solve() returns False)
        self._init_infeasible()
        self._infeasible = False
        self._timed_out = True
        self.solve_statistics["solve_status"] = "time_limit"
        self.solve_statistics.pop("infeasible_reason", None)

    def _init_with_solution(self, paths: list, weights: list, method: str, options: dict):
        # A solution found without the (M)ILP, installed as external solution of the parent class
        self.G = stdag.stDAG(self.instance.G_work)
        model_options = dict(options)
        model_options["external_solution_paths"] = paths
        super().__init__(G=self.G, k=self.k, subpath_constraints=self.input_subpath_constraints,
                         subpath_constraints_coverage=self.subpath_constraints_coverage,
                         subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
                         subpath_constraints_min_weight=self.subpath_constraints_min_weight,
                         length_attr=self.length_attr, optimization_options=model_options,
                         solver_options=self.solver_options, solve_statistics=self.solve_statistics)
        self.solver = None
        self._shortcut_weights = [self.weight_type(w) for w in weights]
        self.solve_statistics["kifd_method"] = method
        self.solve_statistics["optimizations_applied"] |= self._applied

    def _init_delegate(self, options: dict):
        # lb = ub on every edge of G_work: decompose the flow lb with kFlowDecomp
        G_flow = nx.DiGraph()
        G_flow.add_nodes_from(self.instance.G_work.nodes())
        G_flow.graph.update(self.instance.G_work.graph)
        for u, v, data in self.instance.G_work.edges(data=True):
            G_flow.add_edge(u, v, flow=data[inexactflow.LB_ATTR])
        delegate_options = {key: value for key, value in options.items()
                            if key not in kInexactFlowDecomp._inexact_option_keys}
        self._delegate = kflowdecomp.kFlowDecomp(
            G=G_flow, flow_attr="flow", k=self.k, weight_type=self.weight_type,
            subpath_constraints=self.input_subpath_constraints,
            subpath_constraints_coverage=self.subpath_constraints_coverage,
            subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
            subpath_constraints_min_weight=self.subpath_constraints_min_weight,
            length_attr=self.length_attr, optimization_options=delegate_options, solver_options=self.solver_options)
        self.G = self._delegate.G
        self.solver = getattr(self._delegate, "solver", None)
        self._is_solved = self._delegate.is_solved()
        self.solve_statistics["exact_flow_delegation"] = {
            "decision": f"{'given' if 'optimize_with_exact_flow_delegation' in options else 'default'}: on"}
        self.solve_statistics["kifd_method"] = "kFlowDecomp"
        self.solve_statistics["optimizations_applied"] = set(self._applied) | {"optimize_with_exact_flow_delegation"}

    # The options of this model that kFlowDecomp does not read (not passed to it with the exact-flow delegation)
    _inexact_option_keys = frozenset({
        "optimize_with_interval_tightening", "optimize_with_zero_edge_pruning", "optimize_with_exact_flow_delegation",
        "optimize_with_weight_sum_lowerbound", "optimize_with_catfish", "catfish_time_limit",
        "use_weighted_cut_lowerbound", "use_flow_width_lowerbound", "inexact_flow_instance",
    })

    @staticmethod
    def _any_source_sink_path(G: nx.DiGraph) -> list:
        node = next(v for v in nx.topological_sort(G) if G.in_degree(v) == 0)
        path = [node]
        while G.out_degree(path[-1]) > 0:
            path.append(next(iter(G.successors(path[-1]))))
        return path

    def _covers_constraints(self, paths: list, weights: list) -> bool:
        if len(self.input_subpath_constraints) == 0:
            return True
        return inexactflow.covers_subpath_constraints(
            paths, weights, self.input_subpath_constraints, self.subpath_constraints_coverage,
            self.subpath_constraints_coverage_length, self.length_attr, self.G_internal, self._min_weight())

    def _min_weight(self) -> float:
        if self.subpath_constraints_min_weight is not None:
            return self.subpath_constraints_min_weight
        if self.weight_type == int:
            return 1
        return pathmodel.AbstractPathModelDAG.subpath_constraints_min_weight_tolerance_factor * \
            self.solver_options.get("tolerance", sw.SolverWrapper.tolerance)

    # ------------------------------------------------------------------ the (M)ILP
    def _get_model_edge_interval(self, edge) -> tuple:
        """
        The interval of an edge of the model graph: `[max lb, min ub]` over the edges of `self.G` attached to it (see
        `_contract_graph()`); `[0, inf)` for the source and sink edges.
        """
        lb, ub = 0, INF
        for original_edge in self.contraction.get_terms(edge):
            data = self.G.edges[original_edge]
            if inexactflow.LB_ATTR in data:
                lb = max(lb, data[inexactflow.LB_ATTR])
                ub = min(ub, data[inexactflow.UB_ATTR])
        return lb, ub

    def _encode_inexact_flow_decomposition(self):

        if self.is_solved():
            return

        intervals = {edge: self._get_model_edge_interval(edge) for edge in self.G_model.edges()}
        max_lb = max((lb for lb, _ in intervals.values()), default=0)
        finite_ubs = [ub for _, ub in intervals.values() if ub != INF]
        # The path weights are at most the largest lower bound (raised to the minimum weight of a path covering a
        # subpath constraint): lowering the weight of a path until one of its edges reaches its lower bound (or the
        # path its minimum weight) keeps a solution, and does not change the paths (Lemma 1 of the paper; with
        # minimize_total_weight, every optimal solution satisfies it). Without the tight bounds: the largest finite
        # upper bound (at least max_lb).
        default_ub = max([max_lb] + finite_ubs)
        self.w_max = self._get_path_weights_ub(max_lb, self.weight_type, default_ub)
        var_type = "integer" if self.weight_type == int else "continuous"

        self.path_weights_vars = self.solver.add_variables(
            self.path_indexes, name_prefix="w", lb=0, ub=self.w_max, var_type=var_type)

        # A path covering a subpath constraint must have weight at least subpath_constraints_min_weight
        self._encode_subpath_constraints_min_weight(self.weight_type, path_weights_vars=self.path_weights_vars)

        # The edges whose interval constrains the paths: lb > 0, or ub below the largest possible sum k * w_max
        self._constrained_model_edges = [
            edge for edge, (lb, ub) in intervals.items() if lb > 0 or ub < self.k * self.w_max]
        pi_ubs = {}
        for (u, v) in self._constrained_model_edges:
            _, ub = intervals[(u, v)]
            bound = min(ub, self.w_max) if self.optimize_with_tight_weight_bounds else self.w_max
            for i in range(self.k):
                pi_ubs[(u, v, i)] = bound
        self.pi_ubs = pi_ubs
        self._model_pi_vars = self.solver.add_variables(
            list(pi_ubs.keys()), name_prefix="pi", lb=0, ub=pi_ubs, var_type=var_type)

        for (u, v) in self._constrained_model_edges:
            lb, ub = intervals[(u, v)]
            for i in range(self.k):
                self._encode_weight_product(
                    u, v, i,
                    product_var=self._model_pi_vars[(u, v, i)],
                    weight_var=self.path_weights_vars[i],
                    weight_ub=self.w_max,
                    name=f"10_u={u}_v={v}_i={i}",
                    product_ub=self.pi_ubs[(u, v, i)],
                )
            explained = self.solver.quicksum(self._model_pi_vars[(u, v, i)] for i in range(self.k))
            if lb > 0:
                self.solver.add_constraint(explained >= lb, name=f"lb_u={u}_v={v}")
            if ub < self.k * self.w_max:
                self.solver.add_constraint(explained <= ub, name=f"ub_u={u}_v={v}")

        # The total weight is the value of the flow explained by the paths, so it is at least the minimum value of a
        # flow within the intervals (a valid inequality)
        use_weight_sum_lowerbound = self.optimization_options.get(
            "optimize_with_weight_sum_lowerbound", kInexactFlowDecomp.optimize_with_weight_sum_lowerbound)
        min_value = self.instance.min_flow_value or 0
        if use_weight_sum_lowerbound and min_value > 0:
            self.solver.add_constraint(
                self.solver.quicksum(self.path_weights_vars[i] for i in range(self.k)) >= min_value,
                name="weight_sum_lowerbound")
            self.solve_statistics["optimizations_applied"].add("optimize_with_weight_sum_lowerbound")

        if self.minimize_total_weight:
            self.solver.set_objective(
                self.solver.quicksum(self.path_weights_vars[i] for i in range(self.k)), sense="minimize")

        # The layers are interchangeable, except for the fixed safe lists: order them by weight
        weightorder.apply(self, self.optimization_options, {
            edge: intervals[edge] for edge in self._constrained_model_edges})

    def _product_flow_conservation_default(self) -> tuple:
        """
        The default of `optimize_with_product_flow_conservation` (see `flowpaths/utils/productflowconservation.py`): on
        iff at least `product_flow_conservation_min_free_paths` (2) of the `k` paths are *free*, i.e. have no safe list
        fixed to them (`k` minus the number of safe lists fixed to distinct paths, `paths_to_fix`).

        A path with a safe list fixed has most of its edge variables fixed (the list, and the edges that no path
        through it can use), so its products are nearly determined by its weight and the rows add little; they pay off
        on the free paths. On the development half of the benchmark of `docs/solver-options-optimizations.md`
        (Section 2.2c; 162 instances, 60 s, two runs), the time ratio with / without the rows was 1.05-1.07 (Gurobi)
        and 0.99-1.02 (HiGHS) on the 85 instances without a free path (and the rows cost 17-20% more model building
        time), 1.04-1.06 / 0.95-1.04 with one free path, 0.89-0.93 / 0.99-1.04 with two, and 0.68-0.71 / 0.91-0.99
        with three or more (shifted geometric means). The effect on one instance is reproducible for a solver, but
        not correlated between the two solvers.
        """
        fixed = len(getattr(self, "paths_to_fix", None) or [])
        free = self.k - fixed
        threshold = kInexactFlowDecomp.product_flow_conservation_min_free_paths
        on = free >= threshold
        return on, (f"kInexactFlowDecomp: {'on' if on else 'off'} ({max(free, 0)} of the k = {self.k} paths have no "
                    f"safe list fixed, {'at least' if on else 'fewer than'} {threshold})")

    # ------------------------------------------------------------------ solving and solutions
    def solve(self) -> bool:
        """
        Solves the model. Returns `True` if a decomposition into `k` paths was found (and, with
        `minimize_total_weight`, proven optimal), `False` otherwise (see `get_model_status()`).
        """
        start = time.perf_counter()
        if self._infeasible or self._timed_out:
            self._is_solved = False
            return False
        if self._delegate is not None:
            solved = self._delegate.solve() if not self._delegate.is_solved() else True
            self._is_solved = solved
            for key, value in self._delegate.solve_statistics.items():
                if key == "optimizations_applied":
                    self.solve_statistics[key] = set(self.solve_statistics.get(key, set())) | set(value)
                else:
                    self.solve_statistics[key] = value
            self.solver = getattr(self._delegate, "solver", None)
            self.solve_statistics["kifd_solve_time"] = time.perf_counter() - start
            return solved
        solved = super().solve()
        self.solve_statistics["kifd_solve_time"] = time.perf_counter() - start
        return solved

    def get_model_status(self, raw: bool = False):
        """
        `sw.SolverWrapper.infeasible_status` ("kInfeasible") if the model was proven infeasible (also by the
        preprocessing), `"kTimeLimit"` if the feasibility LP of the preprocessing (fractional intervals with float
        weights) reached the time limit, `"kOptimal"` if solved without a solver, otherwise the status of the solver.
        With `raw=True` and Gurobi, the native code (as `sw.SolverWrapper.get_model_status`): 3 (infeasible), 9 (time
        limit) and 2 (optimal) for the answers found without a solver; with CP-SAT, the names of its own statuses
        ("INFEASIBLE", "UNKNOWN", "OPTIMAL").
        """
        external_solver = self.solver_options.get("external_solver", sw.SolverWrapper.external_solver)
        infeasible, timed_out, optimal = {"gurobi": (3, 9, 2), "cpsat": ("INFEASIBLE", "UNKNOWN", "OPTIMAL")}.get(
            external_solver if raw else None, (sw.SolverWrapper.infeasible_status, "kTimeLimit", "kOptimal"))
        if self._infeasible:
            return infeasible
        if self._timed_out:
            return timed_out
        solver = self.solver if self._delegate is None else getattr(self._delegate, "solver", None)
        if solver is None:
            if not self.is_solved():
                return None
            return optimal
        return solver.get_model_status(raw=raw)

    def get_solution(self, remove_empty_paths: bool = False):
        """
        Retrieves the solution: a dict with the `k` paths (key `"paths"`, lists of nodes) and their weights (key
        `"weights"`). With `remove_empty_paths`, the paths of weight 0 are removed, except, with
        `subpath_constraints_min_weight=0`, those needed as the only witness of a subpath constraint.

        Raises
        ------
        - `exception` If model is not solved.
        """
        if self._solution is None:
            self.check_is_solved()
            if self._delegate is not None:
                solution = self._delegate.get_solution()
                paths, weights = solution["paths"], list(solution["weights"])
            else:
                paths = self.get_solution_paths()
                if self._shortcut_weights is not None:
                    weights = list(self._shortcut_weights)
                else:
                    values = self.solver.get_values(self.path_weights_vars)
                    weights = [round(values[i]) if self.weight_type == int else float(values[i]) for i in range(self.k)]
            if self.flow_attr_origin == "node":
                self._solution = {"_paths_internal": paths, "paths": self.G_internal.get_condensed_paths(paths),
                                  "weights": weights}
            else:
                self._solution = {"paths": paths, "weights": weights}
        if remove_empty_paths:
            keep = [i for i, w in enumerate(self._solution["weights"]) if w > 0 and len(self._solution["paths"][i]) > 0]
            if len(self.input_subpath_constraints) > 0 and self._min_weight() == 0:
                # With subpath_constraints_min_weight=0 a path of weight 0 can be the only witness of a subpath
                # constraint: keep the paths of weight 0 that are needed to cover the constraints (as MinInexactFlowDecomp)
                internal = self._solution.get("_paths_internal", self._solution["paths"])
                weights = self._solution["weights"]
                zero = [i for i, w in enumerate(weights) if w == 0 and len(self._solution["paths"][i]) > 0]
                kept = sorted(keep + zero)
                for i in zero:
                    trial = [j for j in kept if j != i]
                    if self._covers_constraints([internal[j] for j in trial], [weights[j] for j in trial]):
                        kept = trial
                keep = kept
            result = {"paths": [self._solution["paths"][i] for i in keep],
                      "weights": [self._solution["weights"][i] for i in keep]}
            if "_paths_internal" in self._solution:
                result["_paths_internal"] = [self._solution["_paths_internal"][i] for i in keep]
            return result
        return self._solution

    def is_valid_solution(self, tolerance: float = 0.001) -> bool:
        """
        Checks the solution against the input: every path is a source-to-sink path of the (node-expanded) input graph,
        the weights are non-negative (integers with `weight_type=int`), the sum of the weights of the paths through
        every edge (node) that is not ignored lies in its interval (up to `tolerance` times the number of paths through
        it), and every subpath constraint is covered by a path of weight at least `subpath_constraints_min_weight`.

        Raises
        ------
        - ValueError: If the model is not solved.
        """
        if self._solution is None and self.is_solved():
            self.get_solution()
        if self._solution is None:
            utils.logger.error(f"{__name__}: Solution is not available. Call get_solution() first.")
            raise ValueError("Solution is not available. Call get_solution() first.")
        return check_inexact_solution(self, self._solution.get("_paths_internal", self._solution["paths"]),
                                      self._solution["weights"], tolerance)

    def get_objective_value(self):
        """The total weight of the paths with `minimize_total_weight`, otherwise the number of paths `k`."""
        self.check_is_solved()
        if self.minimize_total_weight:
            return sum(self.get_solution()["weights"])
        return self.k

    def get_lowerbound_k(self):
        """
        A lower bound on the number of paths of positive weight of every solution (see
        `flowpaths.utils.inexactflow.lower_bound`); `None` if the intervals admit no solution.
        """
        if self._lowerbound_k is not None:
            return self._lowerbound_k
        if not self.instance.is_feasible():
            return None
        self._lowerbound_k = inexactflow.lower_bound(
            self.instance, self.optimization_options, self.solver_options.get("tolerance", sw.SolverWrapper.tolerance))
        self.solve_statistics["inexact_preprocessing"]["lowerbound"] = self.instance.statistics.get("lowerbound")
        return self._lowerbound_k


def internal_graph(G: nx.DiGraph, flow_attr_origin: str, lowerbound_attr: str, length_attr: str,
                   subpath_constraints: list, elements_to_ignore: list) -> tuple:
    """
    `(G_internal, subpath_constraints_internal, edges_to_ignore_internal)`: the input graph, or its node expansion if
    `flow_attr_origin` is `"node"` (as in `kFlowDecomp`), with the subpath constraints and the ignored edges on it.
    """
    if flow_attr_origin == "node":
        if G.number_of_nodes() == 0:
            utils.logger.error(f"{__name__}: The input graph G has no nodes. Please provide a graph with at least one node.")
            raise ValueError(f"The input graph G has no nodes. Please provide a graph with at least one node.")
        G_internal = nedg.NodeExpandedDiGraph(G, node_flow_attr=lowerbound_attr, node_length_attr=length_attr)
        subpath_constraints_internal = G_internal.get_expanded_subpath_constraints(subpath_constraints)
        edges_to_ignore_internal = list(G_internal.edges_to_ignore)
        if not all(isinstance(element_to_ignore, str) for element_to_ignore in elements_to_ignore):
            utils.logger.error(f"elements_to_ignore must be a list of nodes (i.e strings), not {elements_to_ignore}")
            raise ValueError(f"elements_to_ignore must be a list of nodes (i.e strings), not {elements_to_ignore}")
        edges_to_ignore_internal += [G_internal.get_expanded_edge(node) for node in elements_to_ignore]
        edges_to_ignore_internal = list(set(edges_to_ignore_internal))
    elif flow_attr_origin == "edge":
        if G.number_of_edges() == 0:
            utils.logger.error(f"{__name__}: The input graph G has no edges. Please provide a graph with at least one edge.")
            raise ValueError(f"The input graph G has no edges. Please provide a graph with at least one edge.")
        G_internal = G
        subpath_constraints_internal = subpath_constraints
        if not all(isinstance(edge, tuple) and len(edge) == 2 for edge in elements_to_ignore):
            utils.logger.error(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
            raise ValueError(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
        edges_to_ignore_internal = list(elements_to_ignore)
    else:
        utils.logger.error(f"flow_attr_origin must be either 'node' or 'edge', not {flow_attr_origin}")
        raise ValueError(f"flow_attr_origin must be either 'node' or 'edge', not {flow_attr_origin}")
    if not nx.is_directed_acyclic_graph(G_internal):
        utils.logger.error(f"{__name__}: The input graph must be a directed acyclic graph.")
        raise ValueError("The input graph must be a directed acyclic graph.")
    return G_internal, subpath_constraints_internal, edges_to_ignore_internal


def check_inexact_solution(model, paths: list, weights: list, tolerance: float = 0.001) -> bool:
    """
    The check of `kInexactFlowDecomp.is_valid_solution()` and `MinInexactFlowDecomp.is_valid_solution()`: `model` has
    `G_internal`, `lowerbound_attr`, `upperbound_attr`, `edges_to_ignore_internal`, `weight_type`,
    `input_subpath_constraints` and the subpath constraint parameters; `paths` are lists of nodes of `G_internal`.
    """
    G = model.G_internal
    if len(paths) != len(weights):
        return False
    explained = {e: 0 for e in G.edges()}
    count = {e: 0 for e in G.edges()}
    for path, weight in zip(paths, weights):
        if weight < 0 or (model.weight_type == int and weight != int(weight)):
            utils.logger.error(f"{__name__}: invalid path weight {weight}")
            return False
        if len(path) == 0:
            if weight != 0:
                return False
            continue
        if G.in_degree(path[0]) != 0 or G.out_degree(path[-1]) != 0:
            utils.logger.error(f"{__name__}: the path {path} is not a source-to-sink path")
            return False
        for e in zip(path[:-1], path[1:]):
            if e not in explained:
                utils.logger.error(f"{__name__}: the path {path} uses a missing edge {e}")
                return False
            explained[e] += weight
            count[e] += 1
    for u, v, data in G.edges(data=True):
        if (u, v) in model.edges_to_ignore_internal:
            continue
        lb, ub = data[model.lowerbound_attr], data[model.upperbound_attr]
        slack = tolerance * max(1, count[(u, v)])
        if explained[(u, v)] < lb - slack or explained[(u, v)] > ub + slack:
            utils.logger.error(f"{__name__}: edge ({u}, {v}) explains {explained[(u, v)]}, not in [{lb}, {ub}]")
            return False
    # Every subpath constraint must be covered by a path of weight at least the minimum weight
    if len(model.input_subpath_constraints) > 0:
        min_weight = model._min_weight()
        solver_tolerance = model.solver_options.get("tolerance", sw.SolverWrapper.tolerance)
        if not inexactflow.covers_subpath_constraints(
                [p for p in paths if len(p) > 0], [w for p, w in zip(paths, weights) if len(p) > 0],
                model.input_subpath_constraints, model.subpath_constraints_coverage - tolerance
                if model.subpath_constraints_coverage_length is None else model.subpath_constraints_coverage,
                None if model.subpath_constraints_coverage_length is None else model.subpath_constraints_coverage_length - tolerance,
                model.length_attr, G, min_weight * (1 - tolerance) - solver_tolerance):
            utils.logger.error(f"{__name__}: a subpath constraint is not covered by a path of weight at least {min_weight}")
            return False
    return True

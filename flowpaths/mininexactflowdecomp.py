import copy
import time
import networkx as nx
import flowpaths.abstractpathmodeldag as pathmodel
import flowpaths.kinexactflowdecomp as kifd
import flowpaths.minflowdecomp as minflowdecomp
from flowpaths.utils import weighttype
import flowpaths.utils as utils
import flowpaths.utils.solverwrapper as sw
from flowpaths.utils import cpsatbackend
from flowpaths.utils import solverchoice
from flowpaths.utils import inexactflow
from flowpaths.utils import optimizationoptions


class MinInexactFlowDecomp(pathmodel.AbstractPathModelDAG):
    """
    A class to decompose an *inexact flow* (an interval `[lb, ub]` on every edge) of a directed acyclic graph into a
    minimum number of weighted paths (the Inexact Flow Decomposition problem of Williams, Reynolds and Mumey, BIBM 2019).
    """
    # Default optimization parameters (see the model page and flowpaths/utils/inexactflow.py)
    optimize_with_component_split = True
    use_safe_lists_lowerbound = True
    optimize_with_exact_flow_delegation = True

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
        Initialize the Minimum Inexact Flow Decomposition model, minimizing the number of paths.

        Parameters
        ----------
        The parameters are those of [kInexactFlowDecomp](k-inexact-flow-decomposition.md), without `k`:

        - `G`, `lowerbound_attr`, `upperbound_attr`, `flow_attr_origin`, `weight_type` (default `"auto"`),
          `subpath_constraints`, `subpath_constraints_coverage`, `subpath_constraints_coverage_length`,
          `subpath_constraints_min_weight`, `length_attr`, `elements_to_ignore`, `optimization_options`, `solver_options`.

        - `minimize_total_weight : bool`, optional

            If `True`, among the decompositions with the minimum number of paths, one with minimum total weight is
            returned (the full objective of the paper). Default is `False`.

        Raises
        ------
        `ValueError` as [kInexactFlowDecomp](k-inexact-flow-decomposition.md).
        """
        self.flow_attr_origin = flow_attr_origin
        self.G_internal, self.input_subpath_constraints, edges_to_ignore_internal = kifd.internal_graph(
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
            coefficients=[*([d.get(length_attr) for _, _, d in self.G_internal.edges(data=True)] if length_attr is not None else []),
                          subpath_constraints_coverage, subpath_constraints_coverage_length, subpath_constraints_min_weight])
        cpsatbackend.check_weight_type(weight_type, solver_options, type(self).__name__)
        self.G = self.G_internal
        self.weight_type = weight_type
        self.lowerbound_attr = lowerbound_attr
        self.upperbound_attr = upperbound_attr
        self.minimize_total_weight = bool(minimize_total_weight)
        self.subpath_constraints_coverage = subpath_constraints_coverage
        self.subpath_constraints_coverage_length = subpath_constraints_coverage_length
        self.subpath_constraints_min_weight = subpath_constraints_min_weight
        self.length_attr = length_attr
        self.edges_to_ignore_internal = set(edges_to_ignore_internal)
        self.optimization_options = optimizationoptions.process_optimization_options(
            optimization_options, caller=type(self).__name__)
        self.optimization_options.pop("inexact_flow_instance", None)
        self.solver_options = dict(solver_options or {})
        self.time_limit = self.solver_options.get("time_limit", sw.SolverWrapper.time_limit)

        self.solve_statistics = weighttype.model_statistics(self)
        self._solution = None
        self._is_solved = False
        self._lowerbound_k = None
        self._proven_lowerbound_k = None
        self._upperbound_k = None
        self.instance = None
        self.fd_model = None
        self._component_models = None
        self._answer_method = None
        self.solve_time_start = None
        # Validates the input now (the intervals are read again by solve())
        self._get_instance()
        utils.logger.info(f"{__name__}: initialized with graph id = {utils.fpid(G)}")

    def _get_instance(self) -> inexactflow.InexactFlowInstance:
        if self.instance is None:
            self.instance = inexactflow.prepare_instance(
                self.G_internal, self.lowerbound_attr, self.upperbound_attr, self.edges_to_ignore_internal,
                self.weight_type, self.input_subpath_constraints, self.optimization_options, self.solver_options,
                length_attr=self.length_attr, compute_decompositions=False)
        return self.instance

    @property
    def solve_time_elapsed(self):
        return time.perf_counter() - self.solve_time_start if self.solve_time_start is not None else 0

    def _remaining_solver_options(self) -> dict:
        options = copy.deepcopy(self.solver_options)
        if "time_limit" in options:
            options["time_limit"] = self.time_limit - self.solve_time_elapsed
        return options

    # The keys that solve() always sets in solve_statistics (None when not known): "mifd_method" (which method
    # answered: "kInexactFlowDecomp", a heuristic decomposition accepted at k ("greedy_<flow>", "catfish_<flow>"),
    # "exact_flow_delegation" (MinFlowDecomp), "component_split", "all_lower_bounds_zero"; None if not solved),
    # "mifd_k", "mifd_lowerbound_k", "mifd_upperbound_k", "optimizations_applied", "mifd_solve_time", and
    # "inexact_preprocessing" (the decisions and statistics of flowpaths/utils/inexactflow.py).
    MIFD_STATISTICS_KEYS = ("mifd_method", "mifd_k", "mifd_lowerbound_k", "mifd_upperbound_k",
                            "optimizations_applied", "mifd_solve_time", "inexact_preprocessing")

    def solve(self) -> bool:
        """
        Searches the minimum number of paths: from a lower bound, solves a `kInexactFlowDecomp` model for every `k`
        until one is feasible; a heuristic decomposition (an upper bound) is accepted as soon as `k` reaches its number
        of paths. Returns `True` if a minimum decomposition was found, `False` if there is none (the intervals admit no
        flow, or the subpath constraints cannot be satisfied) or the time limit was reached.
        """
        self.solve_time_start = time.perf_counter()
        self._answer_method = None
        self._applied = set()
        self._bounds_statistics = {}
        solved = self._solve_search()
        stats = self.solve_statistics
        stats["mifd_method"] = self._answer_method if solved else None
        if solved:
            stats["mifd_k"] = len(self._solution["paths"])
            stats["mifd_lowerbound_k"] = stats["mifd_upperbound_k"] = stats["mifd_k"]
            if self._answer_method in ("exact_flow_delegation", "component_split"):
                self._applied.add("optimize_with_" + self._answer_method)
            elif self._answer_method not in ("kInexactFlowDecomp", "all_lower_bounds_zero"):
                self._applied.add("optimize_with_greedy" if self._answer_method.startswith("greedy")
                                  else "optimize_with_catfish")
        else:
            stats["mifd_k"] = None
            stats["mifd_lowerbound_k"] = self._proven_lowerbound_k if self._proven_lowerbound_k is not None else self._lowerbound_k
            stats["mifd_upperbound_k"] = self._upperbound_k
        applied = set(self._applied)
        if self.fd_model is not None:
            applied |= set(self.fd_model.solve_statistics.get("optimizations_applied", set()))
        for model in self._component_models or []:
            applied |= set(model.solve_statistics.get("optimizations_applied", set()))
        stats["optimizations_applied"] = applied
        stats["inexact_preprocessing"] = dict(self.instance.statistics) if self.instance is not None else None
        stats.update(self._bounds_statistics)
        stats["mifd_solve_time"] = time.perf_counter() - self.solve_time_start
        return solved

    def _solve_search(self) -> bool:
        instance = self._get_instance()
        if instance.statistics.get("interval_tightening", {}).get("edges_tightened", 0) > 0:
            self._applied.add("optimize_with_interval_tightening")
        if len(instance.pruned_edges) > 0:
            self._applied.add("optimize_with_zero_edge_pruning")
        if instance.status == inexactflow.TIME_LIMIT:
            self.solve_statistics["solve_status"] = "time_limit"
            return False
        if not instance.is_feasible():
            self.solve_statistics["solve_status"] = "infeasible"
            return False

        # No mandatory edge and no constraint: the empty decomposition
        if len(self.input_subpath_constraints) == 0 and instance.all_lower_bounds_zero():
            self._lowerbound_k = 0
            self._answer_method = "all_lower_bounds_zero"
            return self._accept_solution({"paths": [], "weights": []})

        # Exact flows (lb = ub everywhere): MinFlowDecomp, with all its optimizations
        if instance.degenerate and self.optimization_options.get(
                "optimize_with_exact_flow_delegation", MinInexactFlowDecomp.optimize_with_exact_flow_delegation):
            return self._solve_with_exact_flow_delegation()

        # Every path lies in one weakly connected component
        components = self._get_components_to_split()
        if components is not None:
            return self._solve_with_component_split(components)

        return self._solve_loop()

    # ------------------------------------------------------------------ methods
    def _solve_with_exact_flow_delegation(self) -> bool:
        G_flow = nx.DiGraph()
        G_flow.add_nodes_from(self.instance.G_work.nodes())
        G_flow.graph.update(self.instance.G_work.graph)
        for u, v, data in self.instance.G_work.edges(data=True):
            G_flow.add_edge(u, v, **{key: value for key, value in data.items()
                                     if key not in (inexactflow.LB_ATTR, inexactflow.UB_ATTR)})
            G_flow.edges[u, v]["flow"] = data[inexactflow.LB_ATTR]
        options = {key: value for key, value in self.optimization_options.items()
                   if key not in kifd.kInexactFlowDecomp._inexact_option_keys}
        model = minflowdecomp.MinFlowDecomp(
            G=G_flow, flow_attr="flow", weight_type=self.weight_type,
            subpath_constraints=self.input_subpath_constraints,
            subpath_constraints_coverage=self.subpath_constraints_coverage,
            subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
            subpath_constraints_min_weight=self.subpath_constraints_min_weight,
            length_attr=self.length_attr, optimization_options=options, solver_options=self._remaining_solver_options())
        self.solve_statistics["exact_flow_delegation"] = {"decision": "on"}
        if not model.solve():
            self._lowerbound_k = model.solve_statistics.get("mfd_lowerbound_k")
            self._upperbound_k = model.solve_statistics.get("mfd_upperbound_k")
            return False
        self.fd_model = model
        self._answer_method = "exact_flow_delegation"
        self._bounds_statistics["mfd_method"] = model.solve_statistics.get("mfd_method")
        return self._accept_solution(model.get_solution())

    def _get_components_to_split(self):
        """
        The weakly connected components of the model graph that need paths (a mandatory edge, or a subpath
        constraint), as a list of `(graph, constraints)`, if the graph is split (`optimize_with_component_split`), else
        `None`. Every source-to-sink path lies in one component, so a minimum decomposition is the union of minimum
        decompositions of the components (and, with `minimize_total_weight`, of minimum total weight, since the total
        weight is a sum over the components). Not split if there is one component, or a subpath constraint has edges
        in two components.
        """
        given = "optimize_with_component_split" in self.optimization_options
        prefix = "given" if given else "default"
        if not self.optimization_options.get("optimize_with_component_split", MinInexactFlowDecomp.optimize_with_component_split):
            self.solve_statistics["component_split"] = {"decision": f"{prefix}: off"}
            return None
        G = self.instance.G_work
        node_sets = list(nx.weakly_connected_components(G))
        if len(node_sets) < 2:
            self.solve_statistics["component_split"] = {"decision": f"{prefix}: off (one component)"}
            return None
        component_of = {v: c for c, nodes in enumerate(node_sets) for v in nodes}
        constraints = [[] for _ in node_sets]
        for constraint in self.input_subpath_constraints:
            parts = {component_of.get(u) for (u, v) in constraint} | {component_of.get(v) for (u, v) in constraint}
            if len(parts) != 1 or None in parts:
                self.solve_statistics["component_split"] = {"decision": f"{prefix}: off (a constraint spans components)"}
                return None
            constraints[parts.pop()].append(constraint)
        components = []
        for c, nodes in enumerate(node_sets):
            H = G.subgraph(nodes).copy()
            needs_paths = len(constraints[c]) > 0 or any(d[inexactflow.LB_ATTR] > 0 for _, _, d in H.edges(data=True))
            if needs_paths:
                components.append((H, constraints[c]))
        self.solve_statistics["component_split"] = {"decision": f"{prefix}: on", "num_components": len(node_sets),
                                                    "num_components_with_paths": len(components)}
        return components

    def _solve_with_component_split(self, components: list) -> bool:
        options = dict(self.optimization_options)
        options["optimize_with_component_split"] = False
        self._component_models = []
        paths, weights = [], []
        for H, constraints in components:
            solver_options = self._remaining_solver_options()
            if solver_options.get("time_limit", 1) <= 0:
                utils.logger.info(f"{__name__}: time limit reached before solving all components")
                return False
            model = MinInexactFlowDecomp(
                G=H, lowerbound_attr=inexactflow.LB_ATTR, upperbound_attr=inexactflow.UB_ATTR,
                weight_type=self.weight_type, minimize_total_weight=self.minimize_total_weight,
                subpath_constraints=constraints, subpath_constraints_coverage=self.subpath_constraints_coverage,
                subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
                subpath_constraints_min_weight=self.subpath_constraints_min_weight, length_attr=self.length_attr,
                optimization_options=options, solver_options=solver_options)
            self._component_models.append(model)
            if not model.solve():
                return False
            paths += model.get_solution()["paths"]
            weights += model.get_solution()["weights"]
        self._answer_method = "component_split"
        return self._accept_solution({"paths": paths, "weights": weights})

    def _incumbent(self):
        """The heuristic decomposition with fewest paths satisfying the subpath constraints, as `(method, paths,
        weights)`, or `None`."""
        for method, paths, weights in self.instance.decompositions:
            if len(self.input_subpath_constraints) == 0 or inexactflow.covers_subpath_constraints(
                    paths, weights, self.input_subpath_constraints, self.subpath_constraints_coverage,
                    self.subpath_constraints_coverage_length, self.length_attr, self.G_internal, self._min_weight()):
                return method, paths, weights
        return None

    def _min_weight(self) -> float:
        return kifd.kInexactFlowDecomp._min_weight(self)

    def _solve_loop(self) -> bool:
        instance = self.instance
        # The heuristic decompositions (upper bounds), within the time limit of solve()
        inexactflow.compute_heuristic_decompositions(
            instance, self.optimization_options, self.time_limit - self.solve_time_elapsed,
            tolerance=self.solver_options.get("tolerance", sw.SolverWrapper.tolerance))
        lowerbound = max(1, self.get_lowerbound_k())
        incumbent = self._incumbent()
        # A minimum decomposition has at most |E| paths without constraints (the paths of positive weight of a flow
        # decomposition), and at most one more per subpath constraint (one covering path per constraint)
        upper = instance.G_work.number_of_edges() + len(self.input_subpath_constraints)
        if incumbent is not None:
            upper = min(upper, len(incumbent[1]))
            self._bounds_statistics["heuristic_upperbound"] = {"method": incumbent[0], "num_paths": len(incumbent[1])}
        self._upperbound_k = upper if incumbent is not None else None
        use_safe_lists_lowerbound = self.optimization_options.get(
            "use_safe_lists_lowerbound", MinInexactFlowDecomp.use_safe_lists_lowerbound)
        safe_lists_lowerbound = 0
        k_optimization_options = dict(self.optimization_options)
        k_optimization_options["inexact_flow_instance"] = instance
        # (every k' < k is excluded in the loop below, see flowpaths/utils/weightorder.py)
        k_optimization_options["no_solution_with_fewer_paths"] = True
        options = k_optimization_options
        for k in range(lowerbound, upper + 1):
            if k < safe_lists_lowerbound:
                continue
            # every k' < k was proven infeasible (or is below a lower bound)
            self._proven_lowerbound_k = k
            if incumbent is not None and len(incumbent[1]) <= k and not self.minimize_total_weight:
                self._answer_method = incumbent[0]
                self._bounds_statistics["upper_bound_accepted"] = incumbent[0]
                return self._accept_solution({"paths": incumbent[1], "weights": incumbent[2]})
            solver_options = self._remaining_solver_options()
            if solver_options.get("time_limit", 1) <= 0:
                utils.logger.info(f"{__name__}: time limit reached before k = {k}")
                return False
            model = kifd.kInexactFlowDecomp(
                G=self.G_internal, lowerbound_attr=self.lowerbound_attr, upperbound_attr=self.upperbound_attr, k=k,
                weight_type=self.weight_type, minimize_total_weight=self.minimize_total_weight,
                subpath_constraints=self.input_subpath_constraints,
                subpath_constraints_coverage=self.subpath_constraints_coverage,
                subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
                subpath_constraints_min_weight=self.subpath_constraints_min_weight, length_attr=self.length_attr,
                elements_to_ignore=list(self.edges_to_ignore_internal), optimization_options=options,
                solver_options=solver_options)
            # The safe lists fixed to distinct paths are pairwise incompatible, and each lies in a path of positive
            # weight of every solution (for every number of paths), so their number is a lower bound
            if use_safe_lists_lowerbound and not model.is_solved():
                bound = len(getattr(model, "paths_to_fix", None) or [])
                self._bounds_statistics["safe_lists_lowerbound"] = max(
                    bound, self._bounds_statistics.get("safe_lists_lowerbound", 0))
                if bound > k:
                    safe_lists_lowerbound = max(safe_lists_lowerbound, bound)
                    self._bounds_statistics["safe_lists_lowerbound_improved"] = 1
                    self._applied.add("use_safe_lists_lowerbound")
                    continue
            if not model.is_solved():
                model.solve()
            if model.is_solved():
                self.fd_model = model
                self._answer_method = model.solve_statistics.get("kifd_method", "kInexactFlowDecomp")
                if self._answer_method == "kFlowDecomp":
                    self._answer_method = "kInexactFlowDecomp"
                return self._accept_solution(model.get_solution())
            if model.get_model_status() != sw.SolverWrapper.infeasible_status:
                # stopped for another reason (e.g. the time limit): nothing can be concluded
                return False
        return False

    def _keeps_zero_weight_witnesses(self) -> bool:
        # With subpath_constraints_min_weight = 0 a path of weight 0 can be the only witness of a subpath constraint
        # (as in MinFlowDecomp). The search starts at a lower bound on the number of paths of positive weight, so at the
        # minimum every path of weight 0 of the solution is such a witness (otherwise k - 1 paths would suffice).
        return len(self.input_subpath_constraints) > 0 and self.subpath_constraints_min_weight == 0

    def _accept_solution(self, solution: dict) -> bool:
        # (solutions in the space of G_internal; zero-weight paths removed, except the witnesses of subpath constraints
        # of minimum weight 0)
        all_paths = solution.get("_paths_internal", solution["paths"])
        witnesses = self._keeps_zero_weight_witnesses()
        keep = [i for i, w in enumerate(solution["weights"]) if w > 0 or (witnesses and len(all_paths[i]) > 0)]
        paths = [solution.get("_paths_internal", solution["paths"])[i] for i in keep]
        # (the heuristic decompositions can have integer weights also if weight_type is float)
        weights = [round(solution["weights"][i]) if self.weight_type == int else float(solution["weights"][i]) for i in keep]
        if self.flow_attr_origin == "node":
            self._solution = {"_paths_internal": paths, "paths": self.G_internal.get_condensed_paths(paths),
                              "weights": weights}
        else:
            self._solution = {"paths": paths, "weights": weights}
        self.set_solved()
        return True

    # ------------------------------------------------------------------ results
    def get_solution(self):
        """
        Retrieves the solution: a dict with the paths (key `"paths"`) and their weights (key `"weights"`), all positive,
        except, with `subpath_constraints_min_weight=0`, paths of weight 0 that are the only witness of a subpath
        constraint.

        Raises
        -------
        - `exception` If model is not solved.
        """
        self.check_is_solved()
        return self._solution

    def get_objective_value(self):
        """The number of paths of the solution."""
        self.check_is_solved()
        return len(self._solution["paths"])

    def is_valid_solution(self, tolerance: float = 0.001) -> bool:
        """Checks the solution against the input (see `kInexactFlowDecomp.is_valid_solution()`)."""
        self.check_is_solved()
        return kifd.check_inexact_solution(self, self._solution.get("_paths_internal", self._solution["paths"]),
                                           self._solution["weights"], tolerance)

    def get_lowerbound_k(self):
        """
        A lower bound on the minimum number of paths (see `flowpaths.utils.inexactflow.lower_bound`); `None` if the
        intervals admit no solution.
        """
        if self._lowerbound_k is not None:
            return self._lowerbound_k
        instance = self._get_instance()
        if not instance.is_feasible():
            return None
        self._lowerbound_k = inexactflow.lower_bound(
            instance, self.optimization_options, self.solver_options.get("tolerance", sw.SolverWrapper.tolerance))
        return self._lowerbound_k

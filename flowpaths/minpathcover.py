import time
import copy
import networkx as nx
import flowpaths.abstractpathmodeldag as pathmodel
import flowpaths.utils as utils
import flowpaths.utils.solverwrapper as sw
import flowpaths.stdag as stdag
import flowpaths.kpathcover as kpathcover
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import subpathused
from copy import deepcopy
from flowpaths.utils import automode
from flowpaths.utils import constrainedcovers
from flowpaths.utils import constraintgaps

class MinPathCover(pathmodel.AbstractPathModelDAG):
    # Pairwise-incompatible safe lists of the first kPathCover model as a lower bound on k (see solve())
    use_safe_lists_lowerbound = False
    # One minimum flow instead of the ILPs over k, when the subpath constraints are contiguous with full coverage
    # (see solve() and flowpaths/utils/constrainedcovers.py)
    optimize_with_min_flow_cover = False

    def __init__(
        self,
        G: nx.DiGraph,
        cover_type: str = "edge",
        subpath_constraints: list = [],
        subpath_constraints_coverage: float = 1.0,
        subpath_constraints_coverage_length: float = None,
        subpath_constraints_drop_critical: bool | dict = False,
        subpath_constraints_used: float = 1.0,
        subpath_constraints_used_length: float = None,
        length_attr: str = None,
        elements_to_ignore: list = [],
        additional_starts: list = [],
        additional_ends: list = [],
        optimization_options: dict = {},
        solver_options: dict = {},
    ):
        """
        This class finds a minimum number of paths covering the edges of a directed acyclic graph (DAG) -- and generalizations of this problem, see the parameters below.

        Parameters
        ----------
        - `G: nx.DiGraph`
            
            The input directed acyclic graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html).

        - `cover_type: str`, optional

            The elements of the graph to cover. Default is `"edge"`. Options:
            
            - `"edge"`: cover the edges of the graph. This is the default.
            - `"node"`: cover the nodes of the graph.

        - `subpath_constraints: list`, optional
            
            List of subpath constraints. Default is an empty list. 
            Each subpath constraint is a list of edges that must be covered by some solution path, according 
            to the `subpath_constraints_coverage` or `subpath_constraints_coverage_length` parameters (see below).

        - `subpath_constraints_coverage: float`, optional
            
            Coverage fraction of the subpath constraints that must be covered by some solution paths. 
            
            Defaults to `1.0`, meaning that 100% of the edges (or nodes, if `flow_attr_origin` is `"node"`) of 
            the constraint need to be covered by some solution path). 
            See [subpath constraints documentation](subpath-constraints.md#3-relaxing-the-constraint-coverage)

        - `subpath_constraints_drop_critical: bool | dict`, optional

            Not exact: changes the input. If set, the subpath constraints that alone force an extra path (the minimum
            path cover with the constraints drops without them; e.g. misassembled contigs of a viral contig variation
            graph) are dropped before the model is built, round by round, see
            [`flowpaths.utils.criticalconstraints`](utils.md). `True`, or a dict with `max_support` (drop a critical
            constraint only if the smallest flow value of its elements is below this fraction of the largest flow
            value) and `max_rounds` (default 5). The dropped constraints are in `solve_statistics["subpath_constraints_dropped"]`.
            Default `False`.

        - `subpath_constraints_coverage_length: float`, optional
            
            Coverage length of the subpath constraints. Default is `None`. If set, this overrides `subpath_constraints_coverage`, 
            and the coverage constraint is expressed in terms of the subpath constraint length. 
            `subpath_constraints_coverage_length` is then the fraction of the total length of the constraint (specified via `length_attr`) needs to appear in some solution path.
            See [subpath constraints documentation](subpath-constraints.md#3-relaxing-the-constraint-coverage)

        - `subpath_constraints_used: float`, optional

            The fraction of the subpath constraints (by number) that must be *used*: each covered, with the required
            coverage, by some solution path of weight at least `subpath_constraints_min_weight` ("p-used", Bedaux 2026).
            Default `1.0` (every constraint). With a smaller value the solver chooses which constraints to leave out (e.g.
            misassembled contigs); the optimizations that assume that every constraint holds are then not applied. See
            [subpath constraints documentation](subpath-constraints.md#4-using-only-a-fraction-of-the-constraints).

        - `subpath_constraints_used_length: float`, optional

            The same, by length: the used constraints must make up at least this fraction of the total length of the
            constraints (the length of a constraint is the sum of the lengths `length_attr` of its edges, or of its nodes
            for node-weighted graphs; missing lengths are 1). Default `None`. If set, `length_attr` must be set, and
            `subpath_constraints_used` cannot be set.

        - `length_attr: str`, optional
            
            The attribute name from where to get the edge lengths (or node length, if `flow_attr_origin` is `"node"`). Defaults to `None`.
            
            - If set, then the subpath lengths (above) are in terms of the edge/node lengths specified in the `length_attr` field of each edge/node.
            - If set, and an edge/node has a missing edge length, then it gets length 1.

        - `elements_to_ignore: list`, optional

            List of graph elements to ignore when adding constrains on flow explanation by the weighted paths.
            These elements are either edges or nodes, depending on the `cover_type` parameter.
            Default is an empty list. See [ignoring edges documentation](ignoring-edges.md)

        - `additional_starts: list`, optional
            
            List of additional start nodes of the paths. Default is an empty list. See [additional start/end nodes documentation](additional-start-end-nodes.md).

        - `additional_ends: list`, optional
            
            List of additional end nodes of the paths. Default is an empty list. See [additional start/end nodes documentation](additional-start-end-nodes.md).

        - `optimization_options: dict`, optional
            
            Dictionary with the optimization options. Default is `None`. See [optimization options documentation](solver-options-optimizations.md).

        - `solver_options: dict`, optional
            
            Dictionary with the solver options. Default is `None`. See [solver options documentation](solver-options-optimizations.md).

        """

        # notes/38: drop the subpath constraints that alone force an extra path (not exact; off by default)
        from flowpaths.utils import criticalconstraints
        subpath_constraints, self._subpath_constraints_dropped = criticalconstraints.apply_drop_option(
            subpath_constraints_drop_critical, G, subpath_constraints,
            "node" if cover_type == "node" else "edge", None, elements_to_ignore, __name__)
        # Handling node-weighted graphs
        self.cover_type = cover_type
        if self.cover_type == "node":
            if G.number_of_nodes() == 0:
                utils.logger.error(f"{__name__}: The input graph G has no nodes. Please provide a graph with at least one node.")
                raise ValueError(f"The input graph G has no nodes. Please provide a graph with at least one node.")
            # NodeExpandedDiGraph needs to have flow_attr on edges, otherwise it will add the edges to edges_to_ignore
            G_with_flow_attr = deepcopy(G)
            node_flow_attr = str(id(G_with_flow_attr)) + "_flow_attr"
            for node in G_with_flow_attr.nodes():
                G_with_flow_attr.nodes[node][node_flow_attr] = 0 # any dummy value
            # (the node lengths, for subpath_constraints_coverage_length and subpath_constraints_used_length: E61)
            self.G_internal = nedg.NodeExpandedDiGraph(G_with_flow_attr, node_flow_attr=node_flow_attr, node_length_attr=length_attr)
            subpath_constraints_internal = self.G_internal.get_expanded_subpath_constraints(subpath_constraints)
            
            edges_to_ignore_internal = self.G_internal.edges_to_ignore
            if not all(isinstance(node, str) for node in elements_to_ignore):
                utils.logger.error(f"elements_to_ignore must be a list of nodes, i.e. strings, not {elements_to_ignore}")
                raise ValueError(f"elements_to_ignore must be a list of nodes, i.e. strings, not {elements_to_ignore}")
            edges_to_ignore_internal += [self.G_internal.get_expanded_edge(node) for node in elements_to_ignore]
            
            additional_starts_internal = self.G_internal.get_expanded_additional_starts(additional_starts)
            additional_ends_internal = self.G_internal.get_expanded_additional_ends(additional_ends)
        elif self.cover_type == "edge":
            if G.number_of_edges() == 0:
                utils.logger.error(f"{__name__}: The input graph G has no edges. Please provide a graph with at least one edge.")
                raise ValueError(f"The input graph G has no edges. Please provide a graph with at least one edge.")
            self.G_internal = G
            subpath_constraints_internal = subpath_constraints
            
            if not all(isinstance(edge, tuple) and len(edge) == 2 for edge in elements_to_ignore):
                utils.logger.error(f"elements_to_ignore must be a list of edges, i.e. tuples of nodes, not {elements_to_ignore}")
                raise ValueError(f"elements_to_ignore must be a list of edges, i.e. tuples of nodes, not {elements_to_ignore}")
            edges_to_ignore_internal = elements_to_ignore

            additional_starts_internal = additional_starts
            additional_ends_internal = additional_ends
        else:
            utils.logger.error(f"cover_type must be either 'node' or 'edge', not {self.cover_type}")
            raise ValueError(f"cover_type must be either 'node' or 'edge', not {self.cover_type}")

        self.G = stdag.stDAG(self.G_internal, additional_starts=additional_starts_internal, additional_ends=additional_ends_internal)
        self.subpath_constraints = subpath_constraints_internal
        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)

        self.subpath_constraints_coverage = subpath_constraints_coverage
        self.subpath_constraints_coverage_length = subpath_constraints_coverage_length
        self.length_attr = length_attr
        # Partially used subpath constraints (see flowpaths/utils/subpathused.py)
        self.subpath_constraints_used = subpath_constraints_used
        self.subpath_constraints_used_length = subpath_constraints_used_length
        self._constraints_relaxed = subpathused.relaxed_for(
            self.G, self.subpath_constraints, length_attr, subpath_constraints_used, subpath_constraints_used_length, __name__)
        
        self.additional_starts = additional_starts
        self.additional_ends = additional_ends

        # kPathCover receives the inputs as given by the user: it does its own node expansion and
        # source/sink augmentation, and then returns paths in the original graph.
        self._G_input = G
        self._subpath_constraints_input = subpath_constraints
        self._elements_to_ignore_input = elements_to_ignore

        self._solution = None
        self._lowerbound_k = None
        self._is_solved = None
        self.model = None
        
        self.solve_statistics = {}
        if self._subpath_constraints_dropped is not None:
            self.solve_statistics["subpath_constraints_dropped"] = self._subpath_constraints_dropped
        self.optimization_options = dict(optimization_options or {})
        # The auto mode (see utils/automode.py): the rules for "mpc" read only the constraint features
        self._auto_mode_report = None
        if automode.get_mode(self.optimization_options) == "auto":
            full_coverage = subpathused.full_coverage(self.G, self.subpath_constraints, subpath_constraints_coverage, subpath_constraints_coverage_length, length_attr)
            relaxed = self._constraints_relaxed
            # The features read the internal constraints (edge lists of self.G): with cover_type="node" the user's
            # constraints are node lists (E59)
            features = {"model": "mpc", "has_constraints": len(self.subpath_constraints) > 0,
                        "num_constraints": len(self.subpath_constraints),
                        "full_coverage": full_coverage,
                        "constraints_relaxed": relaxed,
                        "contiguous_full_constraints": len(self.subpath_constraints) > 0 and full_coverage and not relaxed and all(
                            constrainedcovers.is_contiguous_edge_path(R) for R in self.subpath_constraints)}
            # The gaps of the (internal) constraints, and whether they are contiguous once the gaps with a unique bridge
            # are filled (rule constraint_gap_filling; then the minimum flow cover applies)
            features["constraint_gaps"] = constraintgaps.count_gaps(self.subpath_constraints)
            features["contiguous_after_gap_filling"] = features["contiguous_full_constraints"]
            if features["constraint_gaps"] > 0 and full_coverage:
                filled, _ = constraintgaps.fill_unique_gaps(self.G, self.subpath_constraints)
                features["contiguous_after_gap_filling"] = all(
                    constrainedcovers.is_contiguous_edge_path(R) for R in filled)
            self.optimization_options, self._auto_mode_report = automode.resolve_options("mpc", features, self.optimization_options)
        automode.record_report(self)
        self.solver_options = solver_options
        self.time_limit = self.solver_options.get("time_limit", sw.SolverWrapper.time_limit)
        self.solve_time_start = None

        utils.logger.info(f"{__name__}: initialized with graph id = {utils.fpid(G)}")

    def _used_constraints_cover_bound(self):
        """
        Partially used constraints (flowpaths/utils/subpathused.py), `optimize_with_used_constraints_cover_bound`
        (default True; exact): a cover meeting the requirement by dropping critical constraints greedily (minimum flows,
        `subpathused.greedy_cover`) on the constraints with their unique-bridge gaps filled, within a share of the time
        limit. Returns `(size, node paths, time)` (the format of `kPathCover._min_flow_cover`) or `None`.
        """
        if not self._constraints_relaxed or not self.optimization_options.get(
                "optimize_with_used_constraints_cover_bound", subpathused.optimize_with_used_constraints_cover_bound):
            return None
        if not (subpathused.full_coverage(self.G, self.subpath_constraints, self.subpath_constraints_coverage, self.subpath_constraints_coverage_length, self.length_attr)):
            return None
        start = time.perf_counter()
        budget = min(subpathused.used_constraints_cover_bound_time_limit,
                     subpathused.used_constraints_cover_bound_time_fraction * self.time_limit)
        D = self.G
        weights = subpathused.constraint_weights(D, self.subpath_constraints, self.length_attr,
                                                 by_length=self.subpath_constraints_used_length is not None)
        required, _ = subpathused.requirement(weights, self.subpath_constraints_used, self.subpath_constraints_used_length)
        filled, _ = constraintgaps.fill_unique_gaps(D, self.subpath_constraints)
        required_edges = [e for e in D.edges() if e not in self.edges_to_ignore]
        try:
            result = subpathused.greedy_cover(D, required_edges, filled, weights, required,
                                              lower_bound=self.get_lowerbound_k(), deadline=start + budget)
        except ValueError as e:
            utils.logger.info(f"{__name__}: greedy cover not used: {e}")
            return None
        self._bounds_statistics = dict(getattr(self, "_bounds_statistics", None) or {})
        if result is None:
            self._bounds_statistics["used_cover_bound_status"] = "skipped: gaps without a unique bridge"
            return None
        size, paths, kept, stats = result
        elapsed = time.perf_counter() - start
        self._bounds_statistics.update({"used_cover_bound": size, "used_cover_bound_time": elapsed,
                                        "used_cover_bound_dropped": stats["dropped"],
                                        "used_cover_bound_calls": stats["cover_calls"]})
        node_paths = [[u for (u, _) in P][1:] for P in paths]
        return size, node_paths, elapsed

    def solve(self) -> bool:

        """Solves the model. Returns `True` if a minimum path cover was found (see `is_solved()`)."""
        self.solve_time_start = time.perf_counter()
        self._incumbent_k = None
        self._proven_lowerbound_k = None
        self._bounds_statistics = {}
        # Partially used constraints: a cover meeting the requirement (an upper bound); the ILPs only below it
        cover_bound = self._used_constraints_cover_bound()
        
        # With use_safe_lists_lowerbound, the loop skips the values of k below the number of pairwise-incompatible safe
        # lists of the first kPathCover model: every list of its pool (safe sequences of the edges to cover, subpath
        # constraints with full coverage) lies in a path of every cover satisfying the constraints, so every cover has
        # at least this many paths; it can exceed the width only through the subpath constraints.
        use_safe_lists_lowerbound = self.optimization_options.get("use_safe_lists_lowerbound", MinPathCover.use_safe_lists_lowerbound)
        safe_lists_lowerbound = None
        for i in range(self.get_lowerbound_k(), self.G.number_of_edges()):
            if safe_lists_lowerbound is not None and i < safe_lists_lowerbound:
                continue
            utils.logger.info(f"{__name__}: iteration with k = {i}")
            if cover_bound is not None and i >= cover_bound[0]:
                # every smaller k is infeasible: the greedy cover is minimum
                model = self._new_kpathcover_model(
                    cover_bound[0], {**self.optimization_options, "optimize_with_min_flow_cover": True,
                                     "min_flow_cover": cover_bound}, copy.deepcopy(self.solver_options))
                model.solve()
                if not model.is_solved():  # pragma: no cover - defensive (the cover meets the requirement)
                    utils.logger.error(f"{__name__}: the greedy cover was not accepted")
                    cover_bound = None
                else:
                    self._bounds_statistics["used_cover_bound_optimal"] = 1
                    return self._accept_cover_model(model)

            i_solver_options = copy.deepcopy(self.solver_options)
            if "time_limit" in i_solver_options:
                i_solver_options["time_limit"] = self.time_limit - self.solve_time_elapsed
                # We never pass a non-positive time limit to the solver; if the time budget is exhausted, we stop.
                if i_solver_options["time_limit"] <= 0:
                    utils.logger.info(f"{__name__}: time limit reached before iteration with k = {i}")
                    # every k < i is infeasible (or below a valid lower bound): i is a lower bound (E57)
                    self._proven_lowerbound_k = i
                    return False

            model = self._new_kpathcover_model(i, self.optimization_options, i_solver_options)
            # With optimize_with_min_flow_cover, the kPathCover model computes a minimum cover by one minimum flow, if
            # the constraints are contiguous with full coverage (otherwise it builds its ILP, and the loop goes on):
            # its size is the minimum, so the loop ends here
            if getattr(model, "_min_flow_cover", None) is not None:
                size = model._min_flow_cover[0]
                if size > i:
                    model = self._new_kpathcover_model(size, {**self.optimization_options, "min_flow_cover": model._min_flow_cover},
                                                       i_solver_options)
                model.solve()
                self._bounds_statistics.update({"min_flow_cover_size": size, "min_flow_cover_time": model._min_flow_cover[2]})
                self._lowerbound_k = size
            elif use_safe_lists_lowerbound and safe_lists_lowerbound is None and not model.is_solved():
                start_time = time.perf_counter()
                safe_lists_lowerbound = model.get_safe_lists_lower_bound()
                self._bounds_statistics.update({"safe_lists_lowerbound": safe_lists_lowerbound,
                                                "safe_lists_lowerbound_time": time.perf_counter() - start_time})
                if safe_lists_lowerbound > i:
                    utils.logger.info(f"{__name__}: the safe-lists lower bound {safe_lists_lowerbound} exceeds k = {i}")
                    self._lowerbound_k = safe_lists_lowerbound
                    self._bounds_statistics["safe_lists_lowerbound_improved"] = 1
                    continue
            if not model.is_solved():
                model._solve_deadline = self.solve_time_start + self.time_limit
                try:
                    model.solve()
                except sw.ModelBuildTimeLimitError:
                    model.solver.did_timeout = True
                    self._bounds_statistics["build_time_limit_reached_k"] = i
                    self.solve_statistics.update(self._bounds_statistics)
                    return False

            if model.is_solved():
                return self._accept_cover_model(model)
            elif model.solver.get_model_status() != sw.SolverWrapper.infeasible_status:
                # If the model is not solved and the status is not infeasible,
                # it means that the solver stopped because of an unexpected termination,
                # thus we cannot conclude that the model is infeasible.
                # In this case, we stop the search.
                # If the solver found a cover with k = i before the time limit, it is kept (see get_incumbent_k()).
                if model.has_incumbent_solution():
                    self._incumbent_k = i
                    self.solve_statistics["mpc_incumbent_k"] = i
                # every k < i is infeasible (or below a valid lower bound): i is a lower bound (E57)
                self._proven_lowerbound_k = i
                return False
            
        return False
    
    def _accept_cover_model(self, model) -> bool:
        # The solution of a solved kPathCover model is the minimum path cover
        self._solution = model.get_solution()
        self.set_solved()
        self.solve_statistics = model.solve_statistics
        self.solve_statistics.update(getattr(self, "_bounds_statistics", None) or {})
        automode.record_report(self)
        self.solve_statistics["mpc_solve_time"] = time.perf_counter() - self.solve_time_start
        if self._subpath_constraints_dropped is not None:
            self.solve_statistics["subpath_constraints_dropped"] = self._subpath_constraints_dropped
        self.model = model
        return True

    def _new_kpathcover_model(self, k: int, optimization_options: dict, solver_options: dict):
        # The kPathCover model with k paths of the loop over k
        return kpathcover.kPathCover(
            G=self._G_input,
            k=k,
            cover_type=self.cover_type,
            subpath_constraints=self._subpath_constraints_input,
            subpath_constraints_coverage=self.subpath_constraints_coverage,
            subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
            subpath_constraints_used=self.subpath_constraints_used,
            subpath_constraints_used_length=self.subpath_constraints_used_length,
            length_attr=self.length_attr,
            elements_to_ignore=self._elements_to_ignore_input,
            additional_starts=self.additional_starts,
            additional_ends=self.additional_ends,
            optimization_options=optimization_options,
            solver_options=solver_options,
        )

    @property
    def solve_time_elapsed(self):
        """
        Returns the elapsed time since the start of the solve process.

        Returns
        -------
        - `float`
        
            The elapsed time in seconds.
        """
        return time.perf_counter() - self.solve_time_start if self.solve_time_start is not None else 0

    def get_solution(self):
        """
        Get the solution of the Min Path Cover model, as dict with unique key `"paths"`.
        """
        self.check_is_solved()
        return self._solution
    
    def get_proven_lowerbound_k(self):
        """
        If `solve()` stopped without a solution (e.g. at the time limit), the value k of its last iteration: every
        smaller number of paths was proven infeasible (or is below a valid lower bound), so k is a lower bound on the
        minimum (E57). `None` if the loop did not stop early.
        """
        return getattr(self, "_proven_lowerbound_k", None)

    def get_incumbent_k(self):
        """
        If `solve()` stopped at the time limit, and the solver had found a feasible cover with the number k of paths of
        the last iteration (an upper bound on the minimum), returns this k; otherwise returns `None`.
        """
        return getattr(self, "_incumbent_k", None)

    def get_objective_value(self):

        """The number of paths of the solution (the objective of the model)."""
        self.check_is_solved()

        # Number of paths
        return len(self._solution["paths"])

    def is_valid_solution(self) -> bool:
        """Whether the solution satisfies the constraints of the model (e.g. it explains the flow of every edge that is
        not ignored), up to a numerical tolerance.
        """
        return self.model.is_valid_solution()
    
    def get_lowerbound_k(self):

        """A lower bound on the number of paths (walks) of every solution (e.g. the width of the edges that must be
        covered), computed once and cached. `NumPathsOptimization` starts its loop over k from it.
        """
        if self._lowerbound_k is None:
            stG = stdag.stDAG(self.G)
            self._lowerbound_k = stG.get_width(edges_to_ignore=self.edges_to_ignore)

        return self._lowerbound_k

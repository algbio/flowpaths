import time
import networkx as nx
import flowpaths.stdigraph as stdigraph
import flowpaths.kflowdecompcycles as kflowdecompcycles
import flowpaths.abstractwalkmodeldigraph as walkmodel
import flowpaths.utils.solverwrapper as sw
import flowpaths.utils.graphutils as gu
import flowpaths.mingenset as mgs
import flowpaths.utils as utils
from flowpaths.utils import automode
from flowpaths.utils import optimizationoptions
from flowpaths.utils import mfdbounds
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import componentsplit
from flowpaths.utils import preprocessingcache
import copy
import math

class MinFlowDecompCycles(walkmodel.AbstractWalkModelDiGraph):
    """
    A class to decompose a network flow if a general directed graph into a minimum number of weighted s-t walks.
    """

    # Default optimization parameters
    use_min_gen_set_lowerbound = False
    optimize_with_given_weights = False
    optimize_with_given_weights_num_free_walks = 0
    add_min_gen_set_to_given_weights = False
    use_flow_width_lowerbound = True
    use_weighted_cut_lowerbound = True
    optimize_with_component_split = True

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        flow_attr_origin: str = "edge",
        weight_type: type = int,
        subset_constraints: list = [],
        subset_constraints_coverage: float = 1.0,
        subset_constraints_min_weight: float = None,
        elements_to_ignore: list = [],
        additional_starts: list = [],
        additional_ends: list = [],
        optimization_options: dict = {},
        solver_options: dict = {},
    ):
        """
        Parameters
        ----------
        - `G : nx.DiGraph`
            
            The input directed graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html), possibly with cycles.

        - `flow_attr : str`
            
            The attribute name from where to get the flow values on the edges.

        - `flow_attr_origin : str`, optional

            The origin of the flow attribute. Default is `"edge"`. Options:
            
            - `"edge"`: the flow attribute is assumed to be on the edges of the graph.
            - `"node"`: the flow attribute is assumed to be on the nodes of the graph. See [the documentation](node-expanded-digraph.md) on how node-weighted graphs are handled.

        - `weight_type : type`, optional
            
            The type of weights (`int` or `float`). Default is `int`.

        - `subset_constraints : list`, optional
            
            List of subset constraints. Default is an empty list. 
            Each subset constraint is a list of edges that must be covered by some solution walks, in any order, according 
            to the `subset_constraints_coverage` parameter (see below).

        - `subset_constraints_coverage: float`, optional
            
            Coverage fraction of the subset constraints that must be covered by some solution walk. 

            Defaults to `1.0`, meaning that 100% of the edges (or nodes, if `flow_attr_origin` is `"node"`) of
            the constraint need to be covered by some solution walk).
            See [subset constraints documentation](subset-constraints.md#3-relaxing-the-constraint-coverage)

        - `subset_constraints_min_weight: float`, optional

            The minimum weight of a solution walk covering a subset constraint (so that a walk of weight 0 cannot cover it).
            Default is `None`, meaning 1 if `weight_type` is `int`, and 100 times the solver tolerance (1e-4 by default) if `weight_type` is `float`.

        - `elements_to_ignore : list`, optional

            List of edges (or nodes, if `flow_attr_origin` is `"node"`) to ignore when adding constrains on flow explanation by the weighted walks. 
            Default is an empty list. See [ignoring edges documentation](ignoring-edges.md)

        - `additional_starts: list`, optional
            
            List of additional start nodes of the walks. Default is an empty list. See [additional start/end nodes documentation](additional-start-end-nodes.md).

        - `additional_ends: list`, optional

            List of additional end nodes of the walks. Default is an empty list. See [additional start/end nodes documentation](additional-start-end-nodes.md).

        - `optimization_options : dict`, optional
            
            Dictionary with the optimization options. Default is an empty dict. See [optimization options documentation](solver-options-optimizations.md).

        - `solver_options : dict`, optional
            
            Dictionary with the solver options. Default is `{}`. See [solver options documentation](solver-options-optimizations.md).

        Raises
        ------
        `ValueError`

        - If `weight_type` is not `int` or `float`.
        - If some edge does not have the flow attribute specified as `flow_attr`.
        - If the graph does not satisfy flow conservation on nodes different from source or sink.
        - If the graph contains edges with negative (<0) flow values.
        - If `flow_attr_origin` is not "node" or "edge".
        """

        # Handling node-weighted graphs
        self.flow_attr_origin = flow_attr_origin
        if self.flow_attr_origin == "node":
            if G.number_of_nodes() == 0:
                utils.logger.error(f"{__name__}: The input graph G has no nodes. Please provide a graph with at least one node.")
                raise ValueError(f"The input graph G has no nodes. Please provide a graph with at least one node.")
            # As in kFlowDecompCycles, the additional starts and ends are passed to the walk models (and to the
            # width computation) as expanded nodes, so the expanded graph itself does not need them.
            self.G_internal = nedg.NodeExpandedDiGraph(
                G=G,
                node_flow_attr=flow_attr
            )
            subset_constraints_internal = self.G_internal.get_expanded_subpath_constraints(subset_constraints)
            additional_starts_internal = self.G_internal.get_expanded_additional_starts(additional_starts)
            additional_ends_internal = self.G_internal.get_expanded_additional_ends(additional_ends)
            
            edges_to_ignore_internal = self.G_internal.edges_to_ignore
            if not all(isinstance(element_to_ignore, str) for element_to_ignore in elements_to_ignore):
                utils.logger.error(f"elements_to_ignore must be a list of nodes (i.e strings), not {elements_to_ignore}")
                raise ValueError(f"elements_to_ignore must be a list of nodes (i.e strings), not {elements_to_ignore}")
            edges_to_ignore_internal += [self.G_internal.get_expanded_edge(node) for node in elements_to_ignore]
            edges_to_ignore_internal = list(set(edges_to_ignore_internal))

        elif self.flow_attr_origin == "edge":
            if G.number_of_edges() == 0:
                utils.logger.error(f"{__name__}: The input graph G has no edges. Please provide a graph with at least one edge.")
                raise ValueError(f"The input graph G has no edges. Please provide a graph with at least one edge.")
            if len(additional_starts) + len(additional_ends) > 0:
                utils.logger.error(f"additional_starts and additional_ends are not supported when flow_attr_origin is 'edge'.")
                raise ValueError(f"additional_starts and additional_ends are not supported when flow_attr_origin is 'edge'.")
            self.G_internal = G
            subset_constraints_internal = subset_constraints
            if not all(isinstance(edge, tuple) and len(edge) == 2 for edge in elements_to_ignore):
                utils.logger.error(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
                raise ValueError(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
            edges_to_ignore_internal = elements_to_ignore
            additional_starts_internal = additional_starts
            additional_ends_internal = additional_ends

        else:
            utils.logger.error(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")
            raise ValueError(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")

        self.G = self.G_internal
        self.subset_constraints = subset_constraints_internal
        self.edges_to_ignore = edges_to_ignore_internal
        self.additional_starts = additional_starts_internal
        self.additional_ends = additional_ends_internal

        self.flow_attr = flow_attr
        self.weight_type = weight_type
        self.subset_constraints_coverage = subset_constraints_coverage
        self.subset_constraints_min_weight = subset_constraints_min_weight
        self.optimization_options = optimizationoptions.process_optimization_options(optimization_options, caller=type(self).__name__)
        # A copy of the options. With the auto mode (optimization_options={"mode": "auto"}, see utils/automode.py), the
        # options that the user did not set are chosen from features of the graph; the models created internally receive
        # the resolved options (without "mode")
        self.optimization_options = automode.apply_auto_mode(
            self, self.G, self.optimization_options, flow_attr=self.flow_attr, weight_type=self.weight_type, k=None,
            constraints=self.subset_constraints,
            edges_to_ignore=self.edges_to_ignore, error_scaling=None, given_weights=None)
        self.solver_options = solver_options
        self.time_limit = self.solver_options.get("time_limit", sw.SolverWrapper.time_limit)
        self.solve_time_start = None
        self.solve_time_ilp_total = 0

        self.solve_statistics = {}
        automode.record_report(self)
        self._solution = None
        self._lowerbound_k = None
        self._is_solved = False

        # Get the max flow value on an edge
        self.w_max = max((self.G.edges[edge][self.flow_attr]
                          for edge in self.G.edges 
                          if self.flow_attr in self.G.edges[edge]
                          and edge not in self.edges_to_ignore), default=0)

        # Internal variables
        self._generating_set = None
        self._given_weights_model = None
        self._mingenset_model = None
        self._source_flow = None
        # Statistics of the lower bounds, added to solve_statistics
        self._bounds_statistics = {}
        self._component_models = None
        self._preprocessing_cache = None

        utils.logger.info(f"{__name__}: initialized with graph id = {utils.fpid(G)}")

    def solve(self) -> bool:
        """
        Attempts to solve the flow decomposition problem using a model with varying number of walks.

        This method iterates over a range of possible walk numbers, creating and solving a flow decomposition model for each count.
        If a solution is found, it stores the solution and relevant statistics, and returns True. If no solution is found after
        iterating through all possible walk numbers, it returns False.

        Returns:
            bool: True if a solution is found, False otherwise.

        Note:
            This overloads the `solve()` method from `AbstractWalkModelDiGraph` class.
        """
        self.solve_time_start = time.perf_counter()
        self._component_models = None
        # The kFlowDecompCycles models for the different k share the preprocessing not depending on k
        self._preprocessing_cache = preprocessingcache.new_cache_if_enabled(self.optimization_options)
        utils.logger.info(f"{__name__}: starting to solve the MinFlowDecompCycles model for graph id = {utils.fpid(self.G)}")

        # A minimum flow decomposition is the union of minimum flow decompositions of the weakly connected components
        if self.optimization_options.get("optimize_with_component_split", MinFlowDecompCycles.optimize_with_component_split):
            component_split_plan = self._get_component_split_plan()
            if component_split_plan is not None:
                return self._solve_with_component_split(component_split_plan)

        if self.optimization_options.get("optimize_with_given_weights", MinFlowDecompCycles.optimize_with_given_weights):            
            try:
                self._solve_with_given_weights()
            except sw.ModelBuildTimeLimitError:
                self._bounds_statistics["given_weights_build_time_limit_reached"] = True
                self.solve_statistics.update(self._bounds_statistics)
                return False

        # Constraints may require more walks than edges. Use a bound that also
        # preserves zero-weight witnesses and any declared positive-weight floor.
        # Still try an explicitly overlarge lower bound once: the historical API
        # permits zero padding and removes unnecessary zero-weight walks.
        lowerbound = self.get_lowerbound_k()
        for i in range(lowerbound, max(lowerbound, self._walk_count_upper_bound()) + 1):
            utils.logger.info(f"{__name__}: solving with k = {i}")
            fd_model = None
            # Checking if we have already found a solution with the same number of walks
            # via the min gen set and given weights approach
            if self._given_weights_model is not None and self._given_weights_model.is_solved():
                if len(self._given_weights_model.get_solution(remove_empty_walks=True)["walks"]) == i:
                    fd_model = self._given_weights_model

            if fd_model is None:
                fd_solver_options = copy.deepcopy(self.solver_options)
                fd_solver_options["time_limit"] = self.time_limit - self.solve_time_elapsed
                # We never pass a non-positive time limit to the solver; if the time budget is exhausted, we stop.
                if fd_solver_options["time_limit"] <= 0:
                    utils.logger.info(f"{__name__}: time limit reached before solving with k = {i}")
                    return False
                # The model must also be built within the remaining time (a model with large k and many edges can
                # take longer to build than the whole time limit, bug E48)
                if fd_solver_options["time_limit"] != float("inf"):
                    fd_solver_options["build_time_limit"] = fd_solver_options["time_limit"]
                try:
                    fd_model = kflowdecompcycles.kFlowDecompCycles(
                        G=self.G,
                        flow_attr=self.flow_attr,
                        k=i,
                        weight_type=self.weight_type,
                        subset_constraints=self.subset_constraints,
                        subset_constraints_coverage=self.subset_constraints_coverage,
                        subset_constraints_min_weight=self.subset_constraints_min_weight,
                        elements_to_ignore=self.edges_to_ignore,
                        additional_starts=self.additional_starts,
                        additional_ends=self.additional_ends,
                        optimization_options=self._get_optimization_options_with_cache(),
                        solver_options=fd_solver_options,
                    )
                except sw.ModelBuildTimeLimitError:
                    utils.logger.info(f"{__name__}: time limit reached while building the model with k = {i}")
                    self._bounds_statistics["build_time_limit_reached_k"] = i
                    self.solve_statistics.update(self._bounds_statistics)
                    return False
                fd_model._solve_deadline = self.solve_time_start + self.time_limit
                try:
                    fd_model.solve()
                except sw.ModelBuildTimeLimitError:
                    fd_model.solver.did_timeout = True
                    self._bounds_statistics["build_time_limit_reached_k"] = i
                    self.solve_statistics.update(self._bounds_statistics)
                    return False

            self.solve_statistics = fd_model.solve_statistics
            automode.record_report(self)
            self.solve_statistics.update(self._bounds_statistics)
            self.solve_time_ilp_total += self.solve_statistics.get("solve_time_ilp", 0)
            self.solve_statistics["solve_time"] = self.solve_time_elapsed
            self.solve_statistics["solve_time_ilp"] = self.solve_time_ilp_total
            self.solve_statistics["min_gen_set_solve_time"] = self._mingenset_model.solve_statistics.get("total_solve_time", 0) if self._mingenset_model is not None else 0

            # If the previous run exceeded the time limit, 
            # we still stop the search, even if we might have managed to solve it
            if self.solve_time_elapsed > self.time_limit:
                return False

            if fd_model.is_solved():
                self._solution = self._remove_zero_weight_walks(fd_model.get_solution(remove_empty_walks=True))
                if self.flow_attr_origin == "node":
                    # If the flow_attr_origin is "node", we need to convert the solution walks from the expanded graph to walks in the original graph.
                    self._solution["_walks_internal"] = self._solution["walks"]
                    self._solution["walks"] = self.G_internal.get_condensed_paths(self._solution["walks"])
                self.set_solved()
                self.fd_model = fd_model
                return True
            elif fd_model.solver.get_model_status() == sw.SolverWrapper.infeasible_status:
                utils.logger.info(f"{__name__}: model is infeasible for k = {i}")
            else:
                # If the model is not solved and the status is not infeasible,
                # it means that the solver stopped because of an unexpected termination,
                # thus we cannot conclude that the model is infeasible.
                # In this case, we stop the search.
                return False

        return False

    def _walk_count_upper_bound(self) -> int:
        """A finite search bound for any feasible exact walk family.

        Keep at most one witness per subset constraint. Every other necessary
        walk has positive weight and uses a counted edge. With positive weights
        >= eta there are at most sum(f)/eta such walks. Without a floor, conic
        Caratheodory reduces their counted traversal vectors to at most |Eobj|
        original walks with real weights, preserving their finite traversal caps.
        """
        counted = [edge for edge in self.G.edges if edge not in self.edges_to_ignore]
        floor = self.optimization_options.get("walk_positive_weight_floor")
        if floor is not None and (not math.isfinite(floor) or floor <= 0):
            raise ValueError("walk_positive_weight_floor must be finite and positive")
        if self.weight_type is int:
            floor = max(1, math.ceil(floor or 0))
        if floor is not None:
            mass = sum(self.G.edges[e][self.flow_attr] for e in counted)
            source_edges = [e for node in self.G if self.G.in_degree(node) == 0 for e in self.G.out_edges(node)]
            if not self.additional_starts and all(e in counted for e in source_edges):
                mass = min(mass, sum(self.G.edges[e][self.flow_attr] for e in source_edges))
            positive_bound = math.ceil(mass / floor)
            # Integer weights (floor 1): after reserving the witnesses, the residual integral flow (the sum of the
            # other walks, on all edges) decomposes into at most |E| simple paths and cycles with integer weights
            # (each one zeroes an edge). Every cycle shares a vertex with a path or an already merged cycle (the
            # walks are connected and start at a source); merging a cycle C of weight c into a walk W of weight p
            # gives W + C^(q+1) of weight r and W + C^q of weight p - r (q = c // p, r = c % p; only W + C^q if
            # r = 0), so the number of walks never exceeds |E|. All weights stay integers >= 1, so every walk
            # traverses an observed edge at most its flow value times (the default traversal bounds), and closed
            # subwalks on ignored edges can be removed as in get_walk_multiplicity_bounds. Merged walks may exceed
            # explicit caps (walk_multiplicity_cap) in graphs with cycles; in a DAG, the greedy path decomposition
            # respects them. (Without this bound the loop ran up to the total flow on infeasible inputs.)
            if self.weight_type is int and floor == 1 and (
                    self.optimization_options.get("walk_multiplicity_cap") is None
                    or nx.is_directed_acyclic_graph(self.G)):
                positive_bound = min(positive_bound, self.G.number_of_edges())
        else:
            positive_bound = len(counted)
        return max(1, positive_bound + len(self.subset_constraints))

    def _get_optimization_options_with_cache(self) -> dict:
        # The optimization options of the kFlowDecompCycles models of the loop over k, with the cache they share
        if self._preprocessing_cache is None:
            return self.optimization_options
        return {**self.optimization_options, "preprocessing_cache": self._preprocessing_cache}

    def _get_component_split_plan(self):
        """
        Returns the plan for solving the weakly connected components of the internal graph separately
        (see `componentsplit.plan_flow_decomposition_split`), or `None` if the graph is not split.
        """
        # The models on the components are built on edge-weighted graphs, which do not support additional start or
        # end nodes, so we do not split in this case.
        if len(self.additional_starts) + len(self.additional_ends) > 0:
            return None
        if isinstance(self.optimization_options.get("walk_multiplicity_cap"), dict):
            # Validate the whole mapping before component projection, so an
            # unknown edge or missing SCC edge is never silently discarded.
            st = preprocessingcache.cached_st_graph(
                self._preprocessing_cache, "stdigraph", lambda: stdigraph.stDiGraph(self.G))
            self.get_walk_multiplicity_bounds(
                dict.fromkeys(st.edges(), 0), self.weight_type, 1,
                optimization_options=self.optimization_options, G=st)
        return componentsplit.plan_flow_decomposition_split(
            G=self.G,
            flow_attr=self.flow_attr,
            edges_to_ignore=self.edges_to_ignore,
            constraints=self.subset_constraints,
            cyclic=True,
            constraint_min_weight=componentsplit.constraint_min_weight(self.weight_type, self.subset_constraints_min_weight, self.solver_options),
        )

    def _solve_with_component_split(self, plan: dict) -> bool:
        """
        Solves a `MinFlowDecompCycles` model (with all the optimizations and lower bounds) on every weakly connected
        component needing walks, within the remaining time budget, and merges their solutions
        (see `componentsplit.solve_flow_decomposition_on_components`, shared with `MinFlowDecomp`).
        """
        def make_component_model(component, optimization_options, solver_options):
            return MinFlowDecompCycles(
                G=component["graph"],
                flow_attr=self.flow_attr,
                flow_attr_origin="edge",
                weight_type=self.weight_type,
                subset_constraints=component["constraints"],
                subset_constraints_coverage=self.subset_constraints_coverage,
                subset_constraints_min_weight=self.subset_constraints_min_weight,
                elements_to_ignore=component["edges_to_ignore"],
                optimization_options=optimization_options,
                solver_options=solver_options,
            )

        # Without the options referring to the whole graph (e.g. the lower bound "lowerbound_k")
        component_optimization_options = componentsplit.component_optimization_options(self.optimization_options)
        # With float weights, the walk multiplicity bounds of the models depend on the smallest positive flow value of
        # their graph: the models of the components use the value of the whole graph, as without the split
        component_optimization_options["walk_multiplicity_min_weight"] = self.get_walk_multiplicity_min_weight(
            self.G, self.flow_attr, self.edges_to_ignore, self.optimization_options, self.solver_options)
        return componentsplit.solve_flow_decomposition_on_components(
            self, plan, make_component_model, component_optimization_options=component_optimization_options,
            sequences_key="walks", time_statistic_key="solve_time")

    def _get_source_flow(self):
        if self._source_flow is None:
            # Every walk starts in a source (i.e., a node with in-degree 0) and traverses exactly one of its out-going edges, once.
            # (The excess out_flow - in_flow of all nodes is not correct if some edges are ignored, e.g. for node-weighted graphs.)
            self._source_flow = 0
            for v in self.G.nodes():
                if self.G.in_degree(v) == 0:
                    for _, _, data in self.G.out_edges(v, data=True):
                        self._source_flow += data.get(self.flow_attr, 0)
            utils.logger.debug(f"{__name__}: source_flow = {self._source_flow}")
            return self._source_flow
        else:
            return self._source_flow

    def _get_lowerbound_with_min_gen_set(self) -> int:

        min_gen_set_start_time = time.perf_counter()
        edges_to_ignore = set(self.edges_to_ignore)

        # The walk weights sum up to the flow out of the sources only if all walks start in a source, and no edge
        # exiting a source is ignored. Otherwise, the total flow is not known, and we do not use this lower bound.
        if len(self.additional_starts) > 0:
            utils.logger.info(f"{__name__}: not using the min gen set lower bound, because walks can start in additional_starts")
            return None
        for u in self.G.nodes():
            if self.G.in_degree(u) == 0:
                for e in self.G.out_edges(u):
                    if e in edges_to_ignore or self.flow_attr not in self.G.edges[e]:
                        utils.logger.info(f"{__name__}: not using the min gen set lower bound, because the edge {e} exiting a source is ignored")
                        return None

        # The walk weights must generate only the flow values of the edges that are not ignored
        all_weights = list(set({self.G.edges[e][self.flow_attr] for e in self.G.edges() if e not in edges_to_ignore and self.flow_attr in self.G.edges[e]}))
        # Get the source_flow as the sum of the flow values on all the edges exiting the source nodes
        source_flow = self._get_source_flow()
        current_lowerbound_k = self._lowerbound_k if self._lowerbound_k is not None else 1
        min_gen_set_lowerbound = None

        mingenset_solver_options = copy.deepcopy(self.solver_options)
        if "time_limit" in mingenset_solver_options:
            mingenset_solver_options["time_limit"] = self.time_limit - self.solve_time_elapsed
            if mingenset_solver_options["time_limit"] <= 0:
                utils.logger.info(f"{__name__}: time limit reached, not computing the min gen set lower bound")
                return None

        self._mingenset_model = mgs.MinGenSet(
            numbers = all_weights, 
            total = source_flow, 
            weight_type = self.weight_type,
            max_multiplicity=self.w_max,
            lowerbound = current_lowerbound_k,
            remove_complement_values=True,
            remove_sums_of_two=True,
            solver_options = mingenset_solver_options,
            )
        self._mingenset_model.solve()
    
        # If we solved the min gen set problem, we store it and the model, and return the number of elements in the generating set
        if self._mingenset_model.is_solved():        
            self._generating_set = self._mingenset_model.get_solution()
            min_gen_set_lowerbound = len(self._generating_set)
            utils.logger.info(f"{__name__}: found a min gen set solution with {min_gen_set_lowerbound} elements ({self._generating_set})")
            self._mingenset_model.solve_statistics["total_solve_time"] = time.perf_counter() - min_gen_set_start_time
        else:
            utils.logger.error(f"{__name__}: did NOT find a min gen set solution")
            self._mingenset_model = None

        return min_gen_set_lowerbound

    def _solve_with_given_weights(self) -> bool:

        given_weights_start_time = time.perf_counter()

        all_weights = set({self.G.edges[e][self.flow_attr] for e in self.G.edges() if self.flow_attr in self.G.edges[e]})
        all_weights_list = list(all_weights)
        
        # We call this so that the generating set is computed and stored in the class, if this optimization is activated
        _ = self.get_lowerbound_k()

        if self._generating_set is not None:
            if self.optimization_options.get("add_min_gen_set_to_given_weights", MinFlowDecompCycles.add_min_gen_set_to_given_weights):
                all_weights.update(self._generating_set)
            all_weights_list = list(all_weights)

        given_weights_optimization_options = copy.deepcopy(self.optimization_options)
        given_weights_optimization_options["optimize_with_safe_sequences"] = False
        given_weights_optimization_options["optimize_with_safety_as_subset_constraints"] = False
        given_weights_optimization_options["optimize_with_max_safe_antichain_as_subset_constraints"] = True
        given_weights_optimization_options["allow_empty_walks"] = True
        given_weights_optimization_options["given_weights"] = all_weights_list
        utils.logger.info(f"{__name__}: Solving with given weights = {sorted(given_weights_optimization_options['given_weights'])}")

        given_weights_kfd_solver_options = copy.deepcopy(self.solver_options)
        if "time_limit" in given_weights_kfd_solver_options:
            given_weights_kfd_solver_options["time_limit"] = self.time_limit - self.solve_time_elapsed
            if given_weights_kfd_solver_options["time_limit"] <= 0:
                utils.logger.info(f"{__name__}: time limit reached, not solving with given weights")
                return
            given_weights_kfd_solver_options["build_time_limit"] = min(
                given_weights_kfd_solver_options.get("build_time_limit", float("inf")),
                given_weights_kfd_solver_options["time_limit"])

        given_weights_kfd_solver = kflowdecompcycles.kFlowDecompCycles(
            G=self.G,
            k = len(given_weights_optimization_options["given_weights"]) + self.optimization_options.get("optimize_with_given_weights_num_free_walks", MinFlowDecompCycles.optimize_with_given_weights_num_free_walks),
            flow_attr=self.flow_attr,
            weight_type=self.weight_type,
            subset_constraints=self.subset_constraints,
            subset_constraints_coverage=self.subset_constraints_coverage,
            subset_constraints_min_weight=self.subset_constraints_min_weight,
            elements_to_ignore=self.edges_to_ignore,
            additional_starts=self.additional_starts,
            additional_ends=self.additional_ends,
            optimization_options=given_weights_optimization_options,
            solver_options=given_weights_kfd_solver_options,
            )
        given_weights_kfd_solver._solve_deadline = self.solve_time_start + self.time_limit
        given_weights_kfd_solver.solve()

        if given_weights_kfd_solver.is_solved():
            self._given_weights_model = given_weights_kfd_solver
            sol = self._given_weights_model.get_solution(remove_empty_walks=True)
            utils.logger.info(f"{__name__}: found an MFD solution with given weights in {len(sol['walks'])} walks weights {sol['weights']}")
            self._given_weights_model.solve_statistics["given_weights_solve_time"] = time.perf_counter() - given_weights_start_time
        else:
            utils.logger.info(f"{__name__}: did NOT found an MFD solution with given weights")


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
        Retrieves the solution for the flow decomposition problem.

        Returns
        -------
        - `solution: dict`

            A dictionary containing the solution walks (key `"walks"`) and their corresponding weights (key `"weights"`).

        Raises
        -------
        - `exception` If model is not solved.
        """
        self.check_is_solved()
        return self._solution
    
    def get_objective_value(self):

        """The number of walks of the solution (the objective of the model)."""
        self.check_is_solved()

        # Number of walks
        return len(self._solution["walks"])

    def is_valid_solution(self) -> bool:

        """Whether the solution satisfies the constraints of the model (e.g. it explains the flow of every edge that is
        not ignored), up to a numerical tolerance.
        """
        if self._component_models is not None:
            return self.is_solved() and all(model.is_valid_solution() for model in self._component_models)
        return self.fd_model.is_valid_solution()
    
    def get_lowerbound_k(self):

        """A lower bound on the number of paths (walks) of every solution (e.g. the width of the edges that must be
        covered), computed once and cached. `NumPathsOptimization` starts its loop over k from it.
        """
        utils.logger.info(f"{__name__}: computing lowerbound_k")

        if self._lowerbound_k != None:
            return self._lowerbound_k
        
        # Walks may also start (end) at the additional starts (ends), so the width is computed with them.
        # (The kFlowDecompCycles models of the loop over k reuse this stDiGraph, see utils/preprocessingcache.py)
        stDiGraph = preprocessingcache.cached_st_graph(
            self._preprocessing_cache, "stdigraph",
            lambda: stdigraph.stDiGraph(self.G, additional_starts=self.additional_starts, additional_ends=self.additional_ends))

        # Checking if we have been given some lowerbound to start with
        self._lowerbound_k = self.optimization_options.get("lowerbound_k", 1)

        # Only the edges that are not ignored and have non-zero flow must be covered by the walks of positive weight
        # (in particular, not the global source/sink edges, so zero-flow sources/sinks need not be covered).
        edges_to_ignore = set(self.edges_to_ignore) | stDiGraph.get_zero_flow_edges(self.flow_attr)
        self._lowerbound_k = max(self._lowerbound_k, stDiGraph.get_width(edges_to_ignore=edges_to_ignore))

        # The flow-width (integer weights), the weighted-cut bound, or both combined, as one minimum flow on the graph
        # and one on its condensation (see flowpaths.utils.mfdbounds for why they are lower bounds on the number of
        # walks, also with ignored edges, additional starts/ends and subset constraints)
        use_flow_width = self.optimization_options.get("use_flow_width_lowerbound", MinFlowDecompCycles.use_flow_width_lowerbound)
        use_weighted_cut = self.optimization_options.get("use_weighted_cut_lowerbound", MinFlowDecompCycles.use_weighted_cut_lowerbound)
        if use_flow_width or use_weighted_cut:
            min_flow_lowerbound = mfdbounds.compute_min_flow_lowerbound(
                stDiGraph,
                flow_attr=self.flow_attr,
                edges_to_ignore=self.edges_to_ignore,
                weight_type=self.weight_type,
                use_flow_width=use_flow_width,
                use_weighted_cut=use_weighted_cut,
                tolerance=self.solver_options.get("tolerance", sw.SolverWrapper.tolerance),
                statistics=self._bounds_statistics,
            )
            if min_flow_lowerbound is not None:
                self._lowerbound_k = max(self._lowerbound_k, min_flow_lowerbound)

        # The min gen set bound assumes that every walk starts at a source, so the flow out of the sources
        # is the sum of the walk weights; this does not hold with additional starts or ends.
        has_additional_starts_or_ends = len(self.additional_starts) + len(self.additional_ends) > 0
        if self.optimization_options.get("use_min_gen_set_lowerbound", MinFlowDecompCycles.use_min_gen_set_lowerbound) and not has_additional_starts_or_ends:
            mingenset_lowerbound = self._get_lowerbound_with_min_gen_set()
            if mingenset_lowerbound is not None:
                self._lowerbound_k = max(self._lowerbound_k, mingenset_lowerbound)

        return self._lowerbound_k

    def _remove_zero_weight_walks(self, solution: dict) -> dict:
        # Zero-weight walks can be the only witnesses of explicitly zero-minimum
        # subset constraints. Removing them changes the feasible solution.
        if self.subset_constraints and self.subset_constraints_min_weight == 0:
            return solution
        # A minimum flow decomposition never needs walks of weight 0. They can appear only if the search
        # started from an invalid lower bound on the number of walks; in this case, we remove them.
        non_zero_indices = [i for i, weight in enumerate(solution["weights"]) if weight > 0]
        if len(non_zero_indices) < len(solution["weights"]):
            utils.logger.warning(f"{__name__}: removed {len(solution['weights']) - len(non_zero_indices)} zero-weight walks from the solution of graph id = {utils.fpid(self.G)}")
        return {
            "walks": [solution["walks"][i] for i in non_zero_indices],
            "weights": [solution["weights"][i] for i in non_zero_indices],
        }

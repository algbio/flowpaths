import networkx as nx
import flowpaths.stdigraph as stdigraph
import flowpaths.abstractwalkmodeldigraph as walkmodel
import flowpaths.utils as utils
from flowpaths.utils import automode
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import contraction
from flowpaths.utils import componentsplit
from flowpaths.utils import preprocessingcache
from flowpaths.utils import objectivebound
from flowpaths.utils import exactflow
import copy
import math
import numpy as np
import time

class kLeastAbsErrorsCycles(objectivebound.ObjectiveBoundWalksMixin, walkmodel.AbstractWalkModelDiGraph):
    # The model supports the unitig contraction (see flowpaths/utils/contraction.py)
    supports_contraction = True
    # A linear objective to minimize: the optimization option "objective_cutoff" applies (see NumPathsOptimization)
    supports_objective_cutoff = True

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        k: int = None,
        flow_attr_origin: str = "edge",
        weight_type: type = float,
        subset_constraints: list = [],
        subset_constraints_coverage: float = 1.0,
        subset_constraints_min_weight: float = None,
        elements_to_ignore: list = [],
        error_scaling: dict = {},
        additional_starts: list = [],
        additional_ends: list = [],
        additional_edges: list = [],
        additional_edges_lambda: float | None = None,
        optimization_options: dict = None,
        solver_options: dict = {},
        trusted_edges_for_safety: list = None,
        trusted_edges_for_safety_percentile: float = None,
        objective_upper_bound: float = None,
    ):
        """
        This class implements the k-LeastAbsoluteErrors problem, namely it looks for a decomposition of a weighted general directed graph, possibly with cycles, into 
        $k$ weighted walks, minimizing the absolute errors on the edges. The error on an edge 
        is defined as the absolute value of the difference between the weight of the edge and the sum of the weights of 
        the walks that go through it.

        Parameters
        ----------
        - `G: nx.DiGraph`
            
            The input directed graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html), which can have cycles.

        - `flow_attr: str`
            
            The attribute name from where to get the flow values on the edges.

        - `k: int`
            
            The number of walks to decompose in.

            !!! note "Unknown $k$"
                If you do not have a good guess for $k$, you can pass `k=None` and the model will set $k$ to the condensation width of the graph (i.e. the minimum number of $s$-$t$ walks needed to cover all the edges of the graph with non-zero flow, except those in `edges_to_ignore`).

        - `flow_attr_origin: str`, optional

            The origin of the flow attribute. Default is `"edge"`. Options:
            
            - `"edge"`: the flow attribute is assumed to be on the edges of the graph.
            - `"node"`: the flow attribute is assumed to be on the nodes of the graph. See [the documentation](node-expanded-digraph.md) on how node-weighted graphs are handled.

        - `weight_type: int | float`, optional
            
            The type of the walk weights (`int` or `float`). Absolute-error variables are continuous.

         - `subset_constraints: list`, optional
            
            List of subset constraints. Default is an empty list. 
            Each subset constraint is a list of edges that must be covered by some solution walk, in any order, according 
            to the `subset_constraints_coverage` parameter (see below).

        - `subset_constraints_coverage: float`, optional
            
            Coverage fraction of the subset constraints that must be covered by some solution walk. 
            
            Defaults to `1.0`, meaning that 100% of the edges (or nodes, if `flow_attr_origin` is `"node"`) of 
            the constraint need to be covered by some solution walk). 
            See [subset constraints documentation](subset-constraints.md#3-relaxing-the-constraint-coverage)
        
        - `subset_constraints_min_weight: float`, optional

            The minimum weight of a solution walk covering a subset constraint (so that a walk of weight 0 cannot cover it).
            Default is `None`, meaning 1 if `weight_type` is `int`, and 100 times the solver tolerance (1e-4 by default) if `weight_type` is `float`.

        - `elements_to_ignore: list`, optional

            List of edges (or nodes, if `flow_attr_origin` is `"node"`) to ignore when adding constrains on flow explanation by the weighted walks. 
            Default is an empty list. See [ignoring edges documentation](ignoring-edges.md)

        - `error_scaling: dict`, optional

            Dictionary `edge: factor` (or `node: factor`, if `flow_attr_origin` is `"node"`)) storing the error scale factor (in [0,1]) of every edge, which scale the allowed difference between edge/node weight and walk weights.
            Default is an empty dict. If an edge/node has a missing error scale factor, it is assumed to be 1. The factors are used to scale the 
            difference between the flow value of the edge/node and the sum of the weights of the walks going through the edge/node. See [ignoring edges documentation](ignoring-edges.md)
        
        - `additional_starts: list`, optional
            
            List of additional start nodes of the walks. Default is an empty list.

        - `additional_ends: list`, optional
            
            List of additional end nodes of the walks. Default is an empty list.

        - `additional_edges: list`, optional

            List of additional edges that can be used in the solution, but are not in the original graph. Default is an empty list.
            See [additional edges and usage penalty documentation](additional-edges-penalty.md).

        - `additional_edges_lambda: float | None`, optional

            Multiplicative penalty weight for selecting additional edges in the objective.
            If `None` (default), it is set automatically to:
            `max(1.0, 0.1 * (Q90(flow values) / graph_width))`,
            where `Q90` is the 90th percentile of edge flows (or node flows when `flow_attr_origin="node"`).
            See [additional edges and usage penalty documentation](additional-edges-penalty.md).

        - `optimization_options: dict`, optional

            Dictionary with the optimization options. Default is `None`. See [optimization options documentation](solver-options-optimizations.md).

        - `solver_options: dict`, optional

            Dictionary with the solver options. Default is `{}`. See [solver options documentation](solver-options-optimizations.md).

        - `trusted_edges_for_safety: list`, optional

            List of edges that are trusted to appear in an optimal solution. Default is `None`. 
            If set, the model can apply the safety optimizations for these edges, so it can be significantly faster.
            See [optimizations documentation](solver-options-optimizations.md#2-optimizations)

        - `trusted_edges_for_safety_percentile: float`, optional

            If set to a value different than `None`, this will be used to select edges to trust for safety (i.e. they are guaranteed to appear in any optimal solution). 
            Edges whose weight (`flow_attr`) is greater than or equal to the percentile value will be trusted for safety. Default is `None`. This is ignored if `trusted_edges_for_safety` is set.

        - `objective_upper_bound: float`, optional

            An upper bound $U$ on the optimal objective value, for example the objective value of a feasible solution. Default is `None`.
            Every edge $e$ (not ignored) with $c_e \\cdot f_e > U$, where $c_e$ is its error scaling factor and $f_e$ its flow value,
            is covered by a walk of positive weight in every optimal solution (otherwise its error alone would be $c_e f_e > U$),
            so these edges are trusted for safety. If the model also finds a better upper bound (see the optimization option
            `optimize_with_objective_bound_trusted_edges` in the [optimizations documentation](solver-options-optimizations.md#2-optimizations)),
            the smallest one is used.

            !!! warning "Global optimality"
                If $U$ is smaller than the optimum, the model can return a suboptimal solution, or no solution.

        Raises
        ------
        - `ValueError`
            
            - If `weight_type` is not `int` or `float`.
            - If the edge error scaling factor is not in [0,1].
            - If the flow attribute `flow_attr` is not specified in some edge.
            - If the graph contains edges with negative flow values.
            - ValueError: If `flow_attr_origin` is not "node" or "edge".
            - If `objective_upper_bound` is not a non-negative number.
        """

        # Validates objective_upper_bound, and stores the arguments (to rebuild the model, see the incumbent phase in solve())
        self._init_objective_bound(objective_upper_bound, locals())

        # Validate additional_edges_lambda early; if None, compute graph-dependent default later.
        if additional_edges_lambda is not None:
            if not isinstance(additional_edges_lambda, (int, float)):
                utils.logger.error(f"{__name__}: additional_edges_lambda must be numeric, not {type(additional_edges_lambda)}")
                raise ValueError(f"additional_edges_lambda must be numeric, not {type(additional_edges_lambda)}")
            if additional_edges_lambda < 0:
                utils.logger.error(f"{__name__}: additional_edges_lambda must be non-negative, not {additional_edges_lambda}")
                raise ValueError(f"additional_edges_lambda must be non-negative, not {additional_edges_lambda}")
            self.additional_edges_lambda = float(additional_edges_lambda)
        else:
            self.additional_edges_lambda = None

        # Handle additional edges
        self.additional_edges = set(additional_edges or [])
        for edge in self.additional_edges:
            if not isinstance(edge, tuple) or len(edge) != 2:
                utils.logger.error(f"{__name__}: additional_edges must be a list of edges (i.e. tuples of nodes), not {additional_edges}")
                raise ValueError(f"additional_edges must be a list of edges (i.e. tuples of nodes), not {additional_edges}")
            if edge[0] not in G.nodes() or edge[1] not in G.nodes():
                utils.logger.error(f"{__name__}: additional edge {edge} has endpoint(s) not in the input graph")
                raise ValueError(f"additional edge {edge} has endpoint(s) not in the input graph")
            if G.has_edge(edge[0], edge[1]):
                utils.logger.error(f"{__name__}: additional edge {edge} is already in the original graph")
                raise ValueError(f"additional edge {edge} is already in the original graph")
    
        # Handling node-weighted graphs
        self.flow_attr_origin = flow_attr_origin
        if self.flow_attr_origin == "node":
            if G.number_of_nodes() == 0:
                utils.logger.error(f"{__name__}: The input graph G has no nodes. Please provide a graph with at least one node.")
                raise ValueError(f"The input graph G has no nodes. Please provide a graph with at least one node.")
            self.G_internal = nedg.NodeExpandedDiGraph(G, node_flow_attr=flow_attr)
            subset_constraints_internal = self.G_internal.get_expanded_subpath_constraints(subset_constraints)
            additional_starts_internal = self.G_internal.get_expanded_additional_starts(additional_starts)
            additional_ends_internal = self.G_internal.get_expanded_additional_ends(additional_ends)

            if not all(isinstance(element_to_ignore, str) for element_to_ignore in elements_to_ignore):
                utils.logger.error(f"elements_to_ignore must be a list of nodes (i.e strings), not {elements_to_ignore}")
                raise ValueError(f"elements_to_ignore must be a list of nodes (i.e strings), not {elements_to_ignore}")
            edges_to_ignore_internal = self.G_internal.edges_to_ignore
            edges_to_ignore_internal += [self.G_internal.get_expanded_edge(node) for node in elements_to_ignore]
            edges_to_ignore_internal = list(set(edges_to_ignore_internal))
            trusted_edges_for_safety_internal = [self.G_internal.get_expanded_edge(edge) for edge in trusted_edges_for_safety] if trusted_edges_for_safety else []
            additional_edges_internal = set([self.G_internal.get_expanded_edge(edge, check_in_graph=False) for edge in self.additional_edges])

            error_scaling_internal = {self.G_internal.get_expanded_edge(node): error_scaling[node] for node in error_scaling}

        elif self.flow_attr_origin == "edge":
            if G.number_of_edges() == 0:
                utils.logger.error(f"{__name__}: The input graph G has no edges. Please provide a graph with at least one edge.")
                raise ValueError(f"The input graph G has no edges. Please provide a graph with at least one edge.")
            self.G_internal = copy.deepcopy(G)
            subset_constraints_internal = subset_constraints
            if not all(isinstance(edge, tuple) and len(edge) == 2 for edge in elements_to_ignore):
                utils.logger.error(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
                raise ValueError(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
            edges_to_ignore_internal = elements_to_ignore
            additional_starts_internal = additional_starts
            additional_ends_internal = additional_ends
            trusted_edges_for_safety_internal = trusted_edges_for_safety or []
            additional_edges_internal = self.additional_edges
            error_scaling_internal = error_scaling
        else:
            utils.logger.error(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")
            raise ValueError(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")

        self.flow_attr = flow_attr

        if self.additional_edges_lambda is None and len(self.additional_edges) == 0:
            # No additional edges: the penalty term is empty, so its weight is irrelevant; the default needs the
            # width of the graph (one min-cost flow, ~0.5 s on graphs with thousands of edges), not computed
            self.additional_edges_lambda = 1.0
        elif self.additional_edges_lambda is None:
            self.additional_edges_lambda = utils.auto_additional_edges_lambda(
                G,
                flow_attr=self.flow_attr,
                flow_attr_origin=self.flow_attr_origin,
            )
            utils.logger.info(f"{__name__}: additional_edges_lambda set automatically to {self.additional_edges_lambda}")

        # Add additional edges with default flow_attr 0
        self.G_internal.add_edges_from(additional_edges_internal, **{self.flow_attr: 0})

        # With the cache shared by the models of a loop over k (see utils/preprocessingcache.py), the stDiGraph is built once
        self.G = preprocessingcache.cached_st_graph(
            preprocessingcache.get_cache(optimization_options), "stdigraph",
            lambda: stdigraph.stDiGraph(self.G_internal, additional_starts=additional_starts_internal, additional_ends=additional_ends_internal))
        self.subset_constraints = subset_constraints_internal
        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)
        self.trusted_edges_for_safety = set(trusted_edges_for_safety_internal)
        self.additional_edges = additional_edges_internal

        if len(self.trusted_edges_for_safety) == 0 and trusted_edges_for_safety_percentile is not None:            
            # Select edges where the flow_attr value is >= trusted_edges_for_safety_percentile (using self.G)
            flow_values = [self.G.edges[edge][flow_attr] for edge in self.G.edges() if flow_attr in self.G.edges[edge]]
            percentile = np.percentile(flow_values, trusted_edges_for_safety_percentile) if flow_values else 0
            self.trusted_edges_for_safety = set(edge for edge in self.G.edges() if flow_attr in self.G.edges[edge] and self.G.edges[edge][flow_attr] >= percentile)
            utils.logger.info(f"{__name__}: trusted_edges_for_safety set using using percentile {trusted_edges_for_safety_percentile} = {percentile} to {self.trusted_edges_for_safety}")

        self.edge_error_scaling = error_scaling_internal
        # If the error scaling factor is 0, we ignore the edge
        self.edges_to_ignore |= {edge for edge, factor in self.edge_error_scaling.items() if factor == 0}

        # Remove ignored and additional edges from trusted_edges_for_safety
        self.trusted_edges_for_safety -= self.edges_to_ignore
        self.trusted_edges_for_safety -= self.additional_edges

        # Checking that every entry in self.error_scaling is between 0 and 1
        for key, value in error_scaling.items():
            if value < 0 or value > 1:
                utils.logger.error(f"{__name__}: Error scaling factor for {key} must be between 0 and 1.")
                raise ValueError(f"Error scaling factor for {key} must be between 0 and 1.")

        if weight_type not in [int, float]:
            utils.logger.error(f"{__name__}: weight_type must be either int or float, not {weight_type}")
            raise ValueError(f"weight_type must be either int or float, not {weight_type}")
        self.weight_type = weight_type

        self.k = k
        # If k is not specified, we set k to the edge width of the graph
        # (zero-flow edges, such as the additional edges, need not be covered by any walk)
        if self.k is None:
            utils.logger.debug(f"{__name__}: k is None; computing k as graph width with current constraints and ignored/additional/zero-flow edges")
            self.k = max(1, self.G.get_width(
                edges_to_ignore=list(set(self.edges_to_ignore).union(self.additional_edges).union(self.G.get_zero_flow_edges(self.flow_attr))),
                subset_constraints=self.subset_constraints if len(self.subset_constraints) > 0 else None,
                subset_constraints_coverage=subset_constraints_coverage,
                solver_options=solver_options,
                # If the constrained width is not found within the time limit: the best cover found, or the width
                # without the constraints (E27, see stDAG.get_width / stDiGraph.get_width)
                on_timeout="fallback",
            ))
        # A copy of the options. With the auto mode (optimization_options={"mode": "auto"}, see utils/automode.py), the
        # options that the user did not set are chosen from features of the graph; the models created internally receive
        # the resolved options (without "mode")
        self.optimization_options = automode.apply_auto_mode(
            self, self.G, optimization_options, flow_attr=self.flow_attr, weight_type=self.weight_type, k=self.k,
            constraints=self.subset_constraints,
            edges_to_ignore=self.edges_to_ignore, error_scaling=self.edge_error_scaling, given_weights=None,
            solver=(solver_options or {}).get("external_solver", "highs"))

        self.subset_constraints_coverage = subset_constraints_coverage

        # The maximum flow value of an edge that is not ignored
        self.max_flow_value = self.G.get_max_flow_value_and_check_non_negative_flow(
            flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore
        )
        self.max_flow_value = max(0, self.max_flow_value)
        self.w_max = self.k * (math.ceil(self.max_flow_value) if self.weight_type == int else self.max_flow_value)

        self.pi_vars = {}
        self.path_weights_vars = {}
        self.edge_errors_vars = {}
        self.additional_edges_used_vars = {}

        self.path_weights_sol = None
        self.edge_errors_sol = None
        self._solution = None
        self._lowerbound_k = None

        self.solve_statistics = {}
        automode.record_report(self)
        self.solve_time_start = time.perf_counter()
        
        # If we get subset constraints, and the coverage fraction is 1
        # then we know their edges must appear in the solution, so we add their edges to the trusted edges for safety
        self.optimization_options["trusted_edges_for_safety"] = self.trusted_edges_for_safety or set()
        if self.subset_constraints is not None:
            if self.subset_constraints_coverage == 1.0:
                for constraint in self.subset_constraints:
                    self.optimization_options["trusted_edges_for_safety"].update(constraint)
        self.optimization_options["trusted_edges_for_safety"].difference_update(self.additional_edges)

        # Error models on exact flows (see utils/exactflow.py): the product flow conservation gate (the zero-error
        # certificate is implemented on DAGs only)
        exactflow.init_options(self, self.optimization_options)
        exactflow.apply_pfc_gate(self, self.optimization_options, type(self).optimize_with_product_flow_conservation)
        exactflow.note_certificate_not_implemented(self)

        # Call the constructor of the parent class AbstractWalkModelDiGraph
        super().__init__(
            G=self.G,
            k=self.k,
            # max_edge_repetition=self.w_max,
            max_edge_repetition_dict=self.get_walk_multiplicity_bounds(
                # (with the cache shared by the models of a loop over k, see utils/preprocessingcache.py, computed once)
                preprocessingcache.cached(
                    preprocessingcache.cache_for_st_graph(optimization_options, self.G), "edge_max_reachable_value",
                    lambda: self.G.compute_edge_max_reachable_value(flow_attr=self.flow_attr), anchor=self.G),
                ignored_edges=self.edges_to_ignore,
                optimization_options=self.optimization_options, G=self.G,
                weight_type=self.weight_type,
                min_weight=self.get_walk_multiplicity_min_weight(
                    self.G, self.flow_attr, self.edges_to_ignore, self.optimization_options, solver_options
                ),
            ),
            subset_constraints=self.subset_constraints,
            subset_constraints_coverage=self.subset_constraints_coverage,
            subset_constraints_min_weight=subset_constraints_min_weight,
            optimization_options=self.optimization_options,
            solver_options=solver_options,
            solve_statistics=self.solve_statistics
        )

        # Solve the weakly connected components of the graph separately, if possible (see utils/componentsplit.py)
        if componentsplit.setup_component_split(self):
            return

        # Adds to the trusted edges those forced by an upper bound on the objective value (see ObjectiveBoundTrustedEdgesMixin).
        # This is done after the component split (whose models compute their own upper bounds, for their own k),
        # and before the safety optimizations are applied in create_solver_and_walks()
        self._apply_objective_bound_trusted_edges()

        # This method is called from the super class AbstractWalkModelDiGraph
        self.create_solver_and_walks()

        # This method is called from the current class 
        self._encode_leastabserrors_decomposition()

        # This method is called from the current class to add the objective function
        self._encode_objective()

        utils.logger.info(f"{__name__}: initialized with graph id = {utils.fpid(G)}, k = {self.k}")

    def _encode_leastabserrors_decomposition(self):

        # Upper bound on the walk weights: with optimize_with_tight_weight_bounds, the maximum flow value of an edge
        # (every optimal solution satisfies it, see AbstractWalkModelDiGraph._get_walk_weights_ub), otherwise self.w_max
        self.path_weights_ub = self._get_walk_weights_ub(
            max_flow_value=self.max_flow_value, weight_type=self.weight_type, default_ub=self.w_max
        )

        # pi vars: pi_vars[(u,v,i)] = edge_vars[(u,v,i)] * self.path_weights_vars[(i)], where edge_vars[(u,v,i)]
        # (the number of times walk i uses the edge (u,v)) can be up to self.edge_upper_bounds[(u,v)]
        self.pi_vars = self.solver.add_variables(
            self.edge_indexes,
            name_prefix="pi",
            lb=0,
            ub={(u, v, i): self.edge_upper_bounds_model[(u, v)] * self.path_weights_ub for (u, v, i) in self.edge_indexes},
            var_type="integer" if self.weight_type == int else "continuous",
        )
        self.path_weights_vars = self.solver.add_variables(
            self.path_indexes,
            name_prefix="weights",
            lb=0,
            ub=self.path_weights_ub,
            var_type="integer" if self.weight_type == int else "continuous",
        )

        # A walk covering a subset constraint must have weight at least subset_constraints_min_weight
        self._encode_subset_constraints_min_weight(self.weight_type, path_weights_vars=self.path_weights_vars)

        self.edge_indexes_basic = [(u,v) for (u,v) in self.G.edges() if (u,v) not in self.edges_to_ignore and (u,v) not in self.additional_edges]
        # The error variables, one for every edge of the model graph and every distinct flow value of the edges of self.G 
        # attached to it (see _contract_graph()), keyed by a representative edge; without contraction, one per edge
        self._edge_error_groups, self._edge_error_representative = contraction.get_edge_error_groups(
            self.contraction, self.flow_attr, self.edges_to_ignore, self.additional_edges, self.edge_error_scaling)
        edge_error_groups_of_model_edge = {}
        for group in self._edge_error_groups:
            edge_error_groups_of_model_edge.setdefault(group[0], []).append(group)
        
        # The error on an edge (u,v) is at most max(f(u,v), explained flow - f(u,v)), where the explained flow of its edge
        # (a, b) of the model graph, sum(pi_vars[(a,b,i)] for i), is at most self.k * self.edge_upper_bounds_model[(a,b)] * self.path_weights_ub
        self.edge_errors_vars = self.solver.add_variables(
            [representative for (_, _, _, representative) in self._edge_error_groups],
            name_prefix="ee",
            lb=0,
            ub={
                representative: max(f_u_v, self.k * self.edge_upper_bounds_model[model_edge] * self.path_weights_ub - f_u_v)
                for (model_edge, f_u_v, _, representative) in self._edge_error_groups
            },
            var_type="continuous",
        )

        for u, v in self.G_model.edges():
            error_groups = edge_error_groups_of_model_edge.get((u, v), [])
            if len(error_groups) == 0:
                continue

            # We encode that edge_vars[(u,v,i)] * self.path_weights_vars[(i)] = self.pi_vars[(u,v,i)],
            # assuming self.path_weights_ub is a bound for self.path_weights_vars[(i)]
            for i in range(self.k):
                self._encode_weight_product(
                    u, v, i,
                    product_var=self.pi_vars[(u, v, i)],
                    weight_var=self.path_weights_vars[(i)],
                    weight_ub=self.path_weights_ub,
                    name=f"u={u}_v={v}_i={i}_10",
                )

            # Encoding the error on the edge (u, v) as the difference between 
            # the flow value of the edge and the sum of the weights of the walks that go through it (pi variables)
            # If we minimize the sum of edge_errors_vars, then we are minimizing the sum of the absolute errors.
            # With contraction, the edges of self.G attached to (u, v) with the same flow value share their error variable.
            for index, (_, f_u_v, _, representative) in enumerate(error_groups):
                suffix = "" if index == 0 else f"_{index}"
                self.solver.add_constraint(
                    f_u_v - sum(self.pi_vars[(u, v, i)] for i in range(self.k)) <= self.edge_errors_vars[representative],
                    name=f"u={u}_v={v}_i={i}_9aa{suffix}",
                )

                self.solver.add_constraint(
                    self.solver.quicksum(self.pi_vars[(u, v, i)] for i in range(self.k)) - f_u_v <= self.edge_errors_vars[representative],
                    name=f"u={u}_v={v}_i={i}_9ab{suffix}",
                )

    def _encode_objective(self):

        # One variable for all the additional edges attached to the same edge of the model graph (see _contract_graph()),
        # keyed by a representative edge, whose coefficient in the objective is their number
        self._additional_edge_groups, self._additional_edge_representative = contraction.get_additional_edge_groups(
            self.contraction, self.additional_edges)
        self.additional_edges_used_vars = {}
        if len(self.additional_edges) > 0:
            self.additional_edges_used_vars = self.solver.add_variables(
                [representative for (_, representative, _) in self._additional_edge_groups],
                name_prefix="edge_used",
                lb=0,
                ub=1,
                var_type="binary",
            )

            # Link edge usage to integer edge variables in each layer.
            # If any edge_vars[(u,v,i)] > 0, then edge_used[(u,v)] must be 1.
            for (u, v), representative, _ in self._additional_edge_groups:
                ub_edge = self.edge_upper_bounds_model[(u, v)]
                for i in range(self.k):
                    self.solver.add_constraint(
                        self.edge_vars[(u, v, i)] <= ub_edge * self.additional_edges_used_vars[representative],
                        name=f"edge_used_link_u={u}_v={v}_i={i}",
                    )

        self.solver.set_objective(
            self.solver.quicksum(
                self.edge_errors_vars[representative] * factor if factor != 1 else self.edge_errors_vars[representative]
                for (_, _, factor, representative) in self._edge_error_groups)
            + self.additional_edges_lambda
            * self.solver.quicksum(
                self.additional_edges_used_vars[representative] * count if count != 1 else self.additional_edges_used_vars[representative]
                for (_, representative, count) in self._additional_edge_groups
            ),
            sense="minimize"
        )

    def _remove_empty_walks(self, solution):
        """
        Removes empty walks from the solution. Empty walks are those with 0 or 1 nodes.

        Parameters
        ----------
        - `solution: dict`
            
            The solution dictionary containing walks and weights.

        Returns
        -------
        - `solution: dict`

            The solution dictionary with empty walks removed.

        """
        solution_copy = copy.deepcopy(solution)
        non_empty_walks = []
        non_empty_weights = []
        for walk, weight in zip(solution["walks"], solution["weights"]):
            if len(walk) > 1:
                non_empty_walks.append(walk)
                non_empty_weights.append(weight)

        solution_copy["walks"] = non_empty_walks
        solution_copy["weights"] = non_empty_weights
        return solution_copy

    def _component_split_adapter(self):
        # Hook of the component split (see flowpaths/utils/componentsplit.py, called from the constructor)
        return componentsplit.kLeastAbsErrorsCyclesAdapter()

    def get_solution(self, remove_empty_walks=True):
        """
        Retrieves the solution for the flow decomposition problem.

        If the solution has already been computed and cached as `self.solution`, it returns the cached solution.
        Otherwise, it checks if the problem has been solved, computes the solution walks, weights, slacks
        and caches the solution.


        Returns
        -------
        - `solution: dict`

            A dictionary containing the solution walks (key `"walks"`) and their corresponding weights (key `"weights"`), and the edge errors (key `"edge_errors"`).

        Raises
        -------
        - `exception` If model is not solved.
        """

        if self._solution is not None:
            return self._remove_empty_walks(self._solution) if remove_empty_walks else self._solution

        self.check_is_solved()

        weights_sol_dict = self.solver.get_values(self.path_weights_vars)

        utils.logger.debug(f"{__name__}: weights_sol_dict = {weights_sol_dict}")

        self.path_weights_sol = [
            (
                round(weights_sol_dict[i])
                if self.weight_type == int
                else float(weights_sol_dict[i])
            )
            for i in range(self.k)
        ]
        # Evaluate the mathematical absolute errors of the decoded weights. Integer
        # weights do not make fractional observations integral, and solver residual
        # variables can under-report by the feasibility tolerance.
        explained = {e: 0.0 for e in self.edge_indexes_basic}
        for path, weight in zip(self.get_solution_walks(), self.path_weights_sol):
            for edge in zip(path, path[1:]):
                if edge in explained:
                    explained[edge] += weight
        self.edge_errors_sol = {edge: abs(self.G.edges[edge][self.flow_attr] - explained[edge])
                                for edge in self.edge_indexes_basic}

        if self.flow_attr_origin == "edge":
            self._solution = {
                "walks": self.get_solution_walks(),
                "weights": self.path_weights_sol,
                "edge_errors": self.edge_errors_sol # This is a dictionary with keys (u,v) and values the error on the edge (u,v)
            }
        elif self.flow_attr_origin == "node":
            self._solution = {
                "_walks_internal": self.get_solution_walks(),
                "walks": self.G_internal.get_condensed_paths(self.get_solution_walks()),
                "weights": self.path_weights_sol,
                "edge_errors": self.edge_errors_sol # This is a dictionary with keys (u,v) and values the error on the edge (u,v)
            }

        return self._remove_empty_walks(self._solution) if remove_empty_walks else self._solution

    def is_valid_solution(self, tolerance=0.001):
        """
        Checks if the solution is valid by comparing the flow from walks with the flow attribute in the graph edges.

        Raises
        ------
        - ValueError: If the solution is not available (i.e., self.solution is None).

        Returns
        -------
        - bool: True if the solution is valid, False otherwise.

        Notes
        -------
        - `get_solution()` must be called before this method.
        - The solution is considered valid if the flow from walks is equal
            (up to `TOLERANCE * num_edge_walks_on_edges[(u, v)]`) to the flow value of the graph edges.
        """

        if getattr(self, "_component_split", None) is not None:
            return self._component_split.is_valid_solution()

        if self._solution is None:
            self.get_solution()

        solution_walks = self._solution.get("_walks_internal", self._solution["walks"])
        solution_weights = self._solution["weights"]
        solution_errors = self._solution["edge_errors"]
        solution_walks_of_edges = [
            [(walk[i], walk[i + 1]) for i in range(len(walk) - 1)]
            for walk in solution_walks
        ]

        weight_from_walks = {(u, v): 0 for (u, v) in self.G.edges()}
        num_edge_walks_on_edges = {e: 0 for e in self.G.edges()}
        for weight, walk in zip(solution_weights, solution_walks_of_edges):
            for e in walk:
                weight_from_walks[e] += weight
                num_edge_walks_on_edges[e] += 1

        for u, v, data in self.G.edges(data=True):
            if self.flow_attr in data and (u,v) not in self.edges_to_ignore and (u, v) not in self.additional_edges:
                if (
                    abs(data[self.flow_attr] - weight_from_walks[(u, v)])
                    > tolerance * max(1,num_edge_walks_on_edges[(u, v)]) + solution_errors[(u, v)]
                ):
                    utils.logger.debug(
                        f"{__name__}: Invalid solution for edge ({u}, {v}): "
                        f"flow value {data[self.flow_attr]} != weight from walks {weight_from_walks[(u, v)]} "
                        f"+ error {solution_errors[(u, v)]} (tolerance: {tolerance * max(1,num_edge_walks_on_edges[(u, v)])})"
                    )
                    return False

        # Every subset constraint must be covered by a walk of weight at least subset_constraints_min_weight
        if not self._verify_subset_constraints_min_weight(solution_walks, solution_weights, self.weight_type, tolerance):
            return False

        obj_tolerance = tolerance * self.k
        if self.additional_edges_lambda > 0 and len(self.additional_edges) > 0:
            obj_tolerance += self.additional_edges_lambda * len(self.additional_edges) * tolerance

        if abs(self.get_objective_value() - self.solver.get_objective_value()) > obj_tolerance:
            utils.logger.debug(
                f"{__name__}: Invalid solution: objective value {self.get_objective_value()} != solver objective value {self.solver.get_objective_value()} (tolerance: {obj_tolerance})"
            )
            return False

        return True

    def get_objective_value(self):

        """The objective value of the solution (see the definition of the model above)."""
        if getattr(self, "_component_split", None) is not None:
            return self._component_split.get_objective_value()

        self.check_is_solved()

        # Sum of scaled edge errors
        edge_errors = self.get_solution()["edge_errors"]
        edge_errors_obj = sum(
            edge_errors[(u, v)] * self.edge_error_scaling.get((u, v), 1)
            for (u, v) in self.edge_indexes_basic
        )

        additional_edges_obj = 0
        if self.additional_edges_lambda > 0 and len(self.additional_edges) > 0:
            additional_edges_used_sol = self.solver.get_values(self.additional_edges_used_vars)
            additional_edges_obj = self.additional_edges_lambda * sum(
                additional_edges_used_sol[self._additional_edge_representative[(u, v)]]
                for (u, v) in self.additional_edges
            )

        return edge_errors_obj + additional_edges_obj
    
    def get_lowerbound_k(self):

        """A lower bound on the number of paths (walks) of every solution (e.g. the width of the edges that must be
        covered), computed once and cached. `NumPathsOptimization` starts its loop over k from it.
        """
        return 1

    # Hooks of ObjectiveBoundTrustedEdgesMixin

    # The bounds of the variables, as in _encode_leastabserrors_decomposition()
    def _objective_bound_weight_ub(self) -> float:
        return self._get_walk_weights_ub(max_flow_value=self.max_flow_value, weight_type=self.weight_type, default_ub=self.w_max)

    def _objective_bound_product_ub(self, edge) -> float:
        return self.edge_upper_bounds[edge] * self._objective_bound_weight_ub()

    def _objective_bound_error_ub(self, edge) -> float:
        flow_value = self.G.edges[edge][self.flow_attr]
        return max(flow_value, self.k * self.edge_upper_bounds[edge] * self._objective_bound_weight_ub() - flow_value)

    def _objective_bound_solution_walks_and_weights(self):
        self.get_solution(remove_empty_walks=False)
        return self.get_solution_walks(), list(self.path_weights_sol)

    def _objective_bound_incumbent_walks_and_weights(self):
        weights = self.solver.get_values(self.path_weights_vars)
        return self.get_incumbent_solution_walks(), [weights[i] for i in range(self.k)]

    def get_incumbent_solution_walks(self) -> list:
        # An incumbent can also be a heuristic solution, stored by ObjectiveBoundTrustedEdgesMixin
        """The walks of the incumbent (a feasible, not necessarily optimal solution) stored when the solver stopped at
        the time limit (see `has_incumbent_solution()`), as walks of the model's graph (with `flow_attr_origin="node"`,
        of its node-expanded graph).
        """
        stored = self._objective_bound_stored_incumbent_walks()
        if stored is not None:
            return [list(walk) for walk in stored]
        return super().get_incumbent_solution_walks()

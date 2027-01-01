import math
import networkx as nx
import flowpaths.stdigraph as stdigraph
import flowpaths.abstractwalkmodeldigraph as walkmodel
from flowpaths.utils import weighttype
import flowpaths.utils as utils
from flowpaths.utils import nativenumbers
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import contraction
from flowpaths.utils import productflowconservation
from flowpaths.utils import walkmultiplicity
from flowpaths.utils import cpsatbackend
from flowpaths.utils import solverchoice
from flowpaths.utils import slacksearch
import copy
import numpy as np
import time

class kMinPathErrorCycles(walkmodel.AbstractWalkModelDiGraph):
    # The model supports the unitig contraction (see flowpaths/utils/contraction.py)
    supports_contraction = True

    # The type that weight_type="auto" means if all input values are integers. Here float (so "auto" always means float):
    # integer weights make this model slower and its optimum worse. See flowpaths/utils/weighttype.py and docs/weight-type.md.
    auto_weight_type_on_integer_data = float
    # The solver chosen by external_solver="auto" for integer weights (see flowpaths/utils/solverchoice.py)
    automatic_solver = "cpsat"
    # The option optimize_with_slack_local_search (see flowpaths/utils/slacksearch.py), as in kMinPathError
    slack_local_search_start_time = 0.0
    slack_local_search_time_limit = 1.0
    # (only in the mode "extended"; not with Gurobi and HiGHS: no clear gain)
    slack_local_search_default = (("cpsat", int),)
    slack_local_search_on_walks = True
    # "start": the known solution is only a start of the solver ("cutoff": also a bound on the objective value, "refutation": only better solutions are searched)
    slack_local_search_use = "start"

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        k: int = None,
        flow_attr_origin: str = "edge",
        weight_type: type | str = "auto",
        subset_constraints: list = [],
        subset_constraints_coverage: float = 1.0,
        subset_constraints_min_weight: float = None,
        elements_to_ignore: list = [],
        elements_to_ignore_percentile: float = None,
        error_scaling: dict = {},
        additional_starts: list = [],
        additional_ends: list = [],
        additional_edges: list = [],
        additional_edges_lambda: float | None = None,
        optimization_options: dict = None,
        solver_options: dict = {},
        trusted_edges_for_safety_percentile: float = None,
    ):
        """
        This class implements the k-MinPathError problem on general directed graphs, possibly with cycles. Given an edge-weighted directed graph, this model looks
        for $k$ walks, with associated weights and slacks, such that for every edge $(u,v)$, the absolute difference between the flow value of $(u,v)$ and the sum
        of the weights of the walks going through $(u,v)$ is at most the sum of the slacks of the walks going through $(u,v)$. Weights and slacks are counted
        as many times as the walk passes through $(u,v)$. The objective is to minimize the sum of the slacks.

        Parameters
        ----------
        - `G: nx.DiGraph`
            
            The input directed graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html), which can have cycles.

        - `flow_attr: str`
            
            The attribute name from where to get the flow values on the edges.

        - `k: int`
            
            The number of walks to decompose in.

            !!! note "Unknown $k$"
                If you do not have a good guess for $k$, you can pass `k=None` and the model will set $k$ to the condensation width of the graph (i.e. the minimum number of $s$-$t$ walks needed to cover all the edges of the graph with non-zero flow, except those in `elements_to_ignore`).

        - `flow_attr_origin: str`, optional

            The origin of the flow attribute. Default is `"edge"`. Options:
            
            - `"edge"`: the flow attribute is assumed to be on the edges of the graph.
            - `"node"`: the flow attribute is assumed to be on the nodes of the graph. See [the documentation](node-expanded-digraph.md) on how node-weighted graphs are handled.

        - `weight_type : type | str`, optional

            The type of the weights: `int`, `float`, or `"auto"` (the default), which means `float` in this model, also if
            all input values are integers, because integer weights can increase the minimum error. See [weight type](weight-type.md).

         - `subset_constraints: list`, optional
            
            List of subset constraints. Default is an empty list. 
            Each subset constraint is a list of edges that must be covered by some solution walk, in any order, according 
            to the `subset_constraints_coverage` parameter (see below).

        - `subset_constraints_coverage: float`, optional

            Coverage fraction of the subset constraints that must be covered by some solution walk. 
            
            Defaults to `1.0`, meaning that 100% of the edges (or nodes, if `flow_attr_origin` is `"node"`) of 
            the constraint need to be covered by some solution walk. 
            See [subset constraints documentation](subset-constraints.md)
        
        - `subset_constraints_min_weight: float`, optional

            The minimum weight of a solution walk covering a subset constraint (so that a walk of weight 0 cannot cover it).
            Default is `None`, meaning 1 if `weight_type` is `int`, and 100 times the solver tolerance (1e-4 by default) if `weight_type` is `float`.

        - `elements_to_ignore: list`, optional

            List of edges (or nodes, if `flow_attr_origin` is `"node"`) to ignore when adding constraints on flow explanation by the weighted walks. 
            Default is an empty list. See [ignoring edges documentation](ignoring-edges.md)

        - `elements_to_ignore_percentile: float`, optional

            If provided, ignores elements automatically based on a percentile threshold of their flow values (`flow_attr`).
            Elements (edges, or nodes if `flow_attr_origin` is `"node"`) whose flow is below this percentile
            are ignored when enforcing the error constraints. Must be in the range `[0, 100]`.
            This is mutually exclusive with `elements_to_ignore` (setting both raises a `ValueError`).
            See [ignoring edges documentation](ignoring-edges.md).

        - `error_scaling: dict`, optional

            Dictionary `edge: factor` (or `node: factor`, if `flow_attr_origin` is `"node"`) with the error scale factor (in [0,1]) of every edge/node, which multiplies
            the difference between the flow value of the edge/node and the sum of the weights of the walks going through it.
            Default is an empty dict. If an edge/node has a missing error scale factor, it is assumed to be 1. See [ignoring edges documentation](ignoring-edges.md)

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

        - `trusted_edges_for_safety_percentile: float`, optional

            If set, the edges whose weight is at least this percentile of all edge weights are trusted to appear in an optimal solution, and the model
            applies the safety optimizations only for these edges. Default is `None`, meaning all edges of non-zero weight that are not ignored.

        Raises
        ------
        - `ValueError`
            
            - If `weight_type` is not `int`, `float` or `"auto"`.
            - If the edge error scaling factor is not in [0,1].
            - If the flow attribute `flow_attr` is not specified in some edge.
            - If the graph contains edges with negative flow values.
            - ValueError: If `flow_attr_origin` is not "node" or "edge".
            - If `elements_to_ignore_percentile` is set and is not in `[0, 100]`.
            - If `elements_to_ignore_percentile` is set together with `elements_to_ignore`.
            - If `additional_edges_lambda` is provided and is not numeric or is negative.
        """

        # Validate additional_edges_lambda early before any graph processing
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
            additional_edges_internal = set([self.G_internal.get_expanded_edge(edge, check_in_graph=False) for edge in self.additional_edges])

            error_scaling_internal = {self.G_internal.get_expanded_edge(node): nativenumbers.native_scalar(error_scaling[node]) for node in error_scaling}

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
            additional_edges_internal = self.additional_edges
            error_scaling_internal = nativenumbers.native_dict(error_scaling)
        else:
            utils.logger.error(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")
            raise ValueError(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")

        self.flow_attr = flow_attr

        if self.additional_edges_lambda is None:
            self.additional_edges_lambda = utils.auto_additional_edges_lambda(
                G,
                flow_attr=self.flow_attr,
                flow_attr_origin=self.flow_attr_origin,
            )
            utils.logger.info(f"{__name__}: additional_edges_lambda set automatically to {self.additional_edges_lambda}")

        # Add additional edges with default flow_attr 0
        self.G_internal.add_edges_from(additional_edges_internal, **{self.flow_attr: 0})

        self.G = stdigraph.stDiGraph(self.G_internal, additional_starts=additional_starts_internal, additional_ends=additional_ends_internal)
        self.subset_constraints = subset_constraints_internal
        self.additional_edges = additional_edges_internal

        if elements_to_ignore_percentile is not None:
            if elements_to_ignore_percentile < 0 or elements_to_ignore_percentile > 100:
                utils.logger.error(f"{__name__}: elements_to_ignore_percentile must be between 0 and 100, not {elements_to_ignore_percentile}")
                raise ValueError(f"elements_to_ignore_percentile must be between 0 and 100, not {elements_to_ignore_percentile}")
            if len(elements_to_ignore) > 0:
                utils.logger.critical(f"{__name__}: you cannot set elements_to_ignore when elements_to_ignore_percentile is set.")
                raise ValueError(f"you cannot set elements_to_ignore when elements_to_ignore_percentile is set.")

            # Select edges where the flow_attr value is >= elements_to_ignore_percentile (using self.G)
            flow_values = [self.G.edges[edge][flow_attr] for edge in self.G.edges() if flow_attr in self.G.edges[edge]]
            percentile = np.percentile(flow_values, elements_to_ignore_percentile) if flow_values else 0
            edges_to_ignore_internal = [edge for edge in self.G.edges() if flow_attr in self.G.edges[edge] and self.G.edges[edge][flow_attr] < percentile]

        utils.logger.debug(f"{__name__}: edges_to_ignore_internal set to {edges_to_ignore_internal}")

        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)
        self.edge_error_scaling = error_scaling_internal
        # If the error scaling factor is 0, we ignore the edge
        self.edges_to_ignore |= {edge for edge, factor in self.edge_error_scaling.items() if factor == 0}

        # Checking that every entry in self.error_scaling is between 0 and 1
        for key, value in error_scaling.items():
            if value < 0 or value > 1:
                utils.logger.error(f"{__name__}: Error scaling factor for {key} must be between 0 and 1.")
                raise ValueError(f"Error scaling factor for {key} must be between 0 and 1.")

        weight_type, self.weight_type_reason = weighttype.resolve_weight_type(
            weight_type, self.G, flow_attr, self.edges_to_ignore, min_weight=subset_constraints_min_weight,
            model=self)
        if weight_type not in [int, float]:
            utils.logger.error(f"{__name__}: weight_type must be either int or float, not {weight_type}")
            raise ValueError(f"weight_type must be either int or float, not {weight_type}")
        solver_options = solverchoice.resolve_solver(
            self, solver_options, weight_type, {(u, v): f for (u, v, f) in self.G.edges(data=flow_attr) if (u, v) not in self.edges_to_ignore and (u, v) not in self.additional_edges},
            k=k, coefficients=[subset_constraints_coverage, subset_constraints_min_weight, additional_edges_lambda, *self.edge_error_scaling.values()])
        cpsatbackend.check_weight_type(weight_type, solver_options, type(self).__name__)
        self.weight_type = weight_type

        self.k = k
        # If k is not specified, we set k to the edge width of the graph
        # (zero-flow edges, such as the additional edges, need not be covered by any walk)
        if self.k is None:
            utils.logger.debug(f"{__name__}: k is None; computing k as graph width with current constraints and ignored/additional/zero-flow edges")
            self.k = max(1, self.G.get_width(
                edges_to_ignore=set(self.edges_to_ignore).union(self.additional_edges).union(self.G.get_zero_flow_edges(self.flow_attr)),
                subset_constraints=self.subset_constraints if len(self.subset_constraints) > 0 else None,
                subset_constraints_coverage=subset_constraints_coverage,
                solver_options=solver_options,
            ))
            utils.logger.info(f"{__name__}: k received as None, we set it to {self.k} (edge width of the graph)")
        self.optimization_options = dict(optimization_options or {})
        self.subset_constraints_coverage = subset_constraints_coverage
        
        # The maximum flow value of an edge that is not ignored
        self.max_flow_value = self.G.get_max_flow_value_and_check_non_negative_flow(
            flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore
        )
        self.max_flow_value = max(0, self.max_flow_value)
        self.w_max = self.k * (math.ceil(self.max_flow_value) if self.weight_type is int else self.max_flow_value)

        self._model_pi_vars = {}
        self.path_weights_vars = {}
        self.path_slacks_vars = {}
        self._model_additional_edges_used_vars = {}

        self.path_weights_sol = None
        self.path_slacks_sol = None
        self.path_slacks_scaled_sol = None
        self._solution = None
        self._lowerbound_k = None

        self.solve_statistics = weighttype.model_statistics(self)
        self.solve_time_start = time.perf_counter()

        if trusted_edges_for_safety_percentile is not None:
            if trusted_edges_for_safety_percentile < 0 or trusted_edges_for_safety_percentile > 100:
                utils.logger.error(f"{__name__}: trusted_edges_for_safety_percentile must be between 0 and 100.")
                raise ValueError(f"trusted_edges_for_safety_percentile must be between 0 and 100.")

            # Select edges where the flow_attr value is >= trusted_edges_for_safety_percentile (using self.G)
            flow_values = [self.G.edges[edge][flow_attr] for edge in self.G.edges() if flow_attr in self.G.edges[edge]]
            percentile = np.percentile(flow_values, trusted_edges_for_safety_percentile) if flow_values else 0
            self.trusted_edges_for_safety = list(edge for edge in self.G.edges() if flow_attr in self.G.edges[edge] and self.G.edges[edge][flow_attr] >= percentile)
            # Remove from trusted_edges_for_safety the edges in edges_to_ignore
            self.trusted_edges_for_safety = set(
                edge for edge in self.trusted_edges_for_safety
                if edge not in self.edges_to_ignore and edge not in self.additional_edges
            )
            utils.logger.info(f"{__name__}: trusted_edges_for_safety set using using percentile {trusted_edges_for_safety_percentile} = {percentile} to {self.trusted_edges_for_safety}")
        else:
            # We trust for safety all edges with non-zero flow and which are not in edges_to_ignore
            self.trusted_edges_for_safety = self.G.get_non_zero_flow_edges(
                flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore
            ).difference(self.edges_to_ignore).difference(self.additional_edges)

        self.optimization_options["trusted_edges_for_safety"] = self.trusted_edges_for_safety
        
        # If we get subset constraints, and the coverage fraction is 1
        # then we know their edges must appear in the solution, so we add their edges to the trusted edges for safety
        if self.subset_constraints is not None:
            if self.subset_constraints_coverage == 1.0:
                for constraint in self.subset_constraints:
                    # Convert to set if it's a list
                    self.optimization_options["trusted_edges_for_safety"].update(constraint)
        self.optimization_options["trusted_edges_for_safety"].difference_update(self.additional_edges)

        # Call the constructor of the parent class AbstractWalkModelDiGraph
        super().__init__(
            G=self.G,
            k=self.k,
            # max_edge_repetition=self.w_max,
            max_edge_repetition_dict=self._get_traversal_limits(solver_options, subset_constraints_min_weight),
            subset_constraints=self.subset_constraints,
            subset_constraints_coverage=self.subset_constraints_coverage,
            subset_constraints_min_weight=subset_constraints_min_weight,
            optimization_options=self.optimization_options,
            solver_options=solver_options,
            solve_statistics=self.solve_statistics
        )

        slacksearch.init_options(self)

        # This method is called from the super class AbstractWalkModelDiGraph
        self.create_solver_and_walks()

        # This method is called from the current class 
        self._encode_minpatherror_decomposition()

        # This method is called from the current class to add the objective function
        self._encode_objective()

        utils.logger.info(f"{__name__}: initialized with graph id = {utils.fpid(G)}, k = {self.k}")

    def _get_error_term_flow_values(self) -> dict:
        """The flow values of the edges with an error term."""
        return {
            (u, v): data[self.flow_attr] for (u, v, data) in self.G.edges(data=True)
            if (u, v) not in self.edges_to_ignore and (u, v) not in self.additional_edges
        }

    def _get_traversal_limits(self, solver_options: dict, subset_constraints_min_weight: float) -> dict:
        """
        The upper bounds on the number of times a walk traverses each edge.

        With integer weights (and slacks) and error scaling factors 0 and 1, some optimal solution satisfies them: a
        walk of weight w and slack at most w needs an edge of flow value f at most ceil(f / w) times, and the other
        traversals are bounded by those of the needed edges; but one walk per strongly connected component may be needed
        for its slack, and then traverses the edges `self._slack_traversals` more times. See
        `flowpaths/utils/walkmultiplicity.py`. With other error scaling factors this is not proven, and the limits are at
        least those of the versions up to 0.4.0 (`self._proven_traversal_limits` is `False`).

        With float weights the slacks can be arbitrarily small, with more and more traversals, so there is no such
        limit: the limits are part of the definition of the problem. They are the largest flow value reachable from or
        to the edge, as in all previous versions, divided by the smallest walk weight considered.
        """
        flow_values = self._get_error_term_flow_values()
        min_weight = self.get_walk_multiplicity_min_weight(
            self.G, self.flow_attr, self.edges_to_ignore, self.optimization_options, solver_options)
        self._proven_traversal_limits = self.weight_type == int and all(
            self.edge_error_scaling.get(edge, 1) == 1 for edge in flow_values)
        self._slack_traversals = {}
        if self.weight_type != int:
            return self.get_walk_multiplicity_bounds(
                self.G.compute_edge_max_reachable_value(flow_attr=self.flow_attr),
                weight_type=self.weight_type, min_weight=min_weight, ignored_edges=self.edges_to_ignore)

        constraint_min_weight = 0
        if len(self.subset_constraints) > 0:
            constraint_min_weight = 1 if subset_constraints_min_weight is None else subset_constraints_min_weight
        self._slack_traversals = walkmultiplicity.slack_walk_extra_traversals(
            self.G, self.k, flow_values, additional_edges=self.additional_edges,
            constraint_edges={edge for constraint in self.subset_constraints for edge in constraint},
            constraint_min_weight=constraint_min_weight)
        return self.get_error_model_traversal_limits(
            self.G, flow_values, weight_type=self.weight_type, flow_attr=self.flow_attr, ignored_edges=self.edges_to_ignore,
            extra=self._slack_traversals, keep_reachable_limits=not self._proven_traversal_limits, min_weight=min_weight)

    def _get_walk_product_limits(self, value_ub: float, family: str) -> dict:
        """
        The upper bounds on the products (number of traversals of an edge) x (walk weight, or slack), satisfied by some
        optimal solution. For a walk that needs the edge, (w + slack) * (traversals - 1) < f, so both products are at
        most f + value_ub.
        """
        if not self._proven_traversal_limits:
            return {edge: limit * value_ub for edge, limit in self.edge_upper_bounds_model.items()}
        return self._get_product_limits(
            value_ub, {edge: f + value_ub for edge, f in self._get_error_term_flow_values().items()},
            extra=self._slack_traversals, integer=True, family=family)[0]

    def _encode_minpatherror_decomposition(self):

        # Upper bound on the walk weights: with optimize_with_tight_weight_bounds, the maximum flow value of an edge
        # (some optimal solution satisfies it, see AbstractWalkModelDiGraph._get_walk_weights_ub), otherwise self.w_max.
        self.path_weights_ub = self._get_walk_weights_ub(
            max_flow_value=self.max_flow_value, weight_type=self.weight_type, default_ub=self.w_max
        )

        # Upper bound on the slacks: for fixed walk supports, weights at their required minimum and slack
        # max(F, required weight) on every walk give a feasible slack allocation (every edge with positive flow
        # is used, and |f - sum(w*x)| <= max(F, W) * sum(x)). Thus some optimum on these supports has total slack
        # <= k * max(F, W), independently of traversal counts. (k * F excluded constraint minimum weights above F.)
        self.w_max = self.k * max(0, self.max_flow_value, self.path_weights_ub)
        if self.weight_type == int:
            self.w_max = math.ceil(self.w_max)

        # walk weights 
        self.path_weights_vars = self.solver.add_variables(
            self.path_indexes,
            name_prefix="weights",
            lb=0,
            ub=self.path_weights_ub,
            var_type="integer" if self.weight_type == int else "continuous",
        )

        # A walk covering a subset constraint must have weight at least subset_constraints_min_weight
        self._encode_subset_constraints_min_weight(self.weight_type, path_weights_vars=self.path_weights_vars)
        
        weight_product_ubs = self._get_walk_product_limits(self.path_weights_ub, productflowconservation.WEIGHTS_FAMILY)
        slack_product_ubs = self._get_walk_product_limits(self.w_max, "slacks")

        # We will encode that edge_vars[(u,v,i)] * self.path_weights_vars[(i)] = self._model_pi_vars[(u,v,i)],
        # assuming self.path_weights_ub is a bound for self.path_weights_vars[(i)]; edge_vars[(u,v,i)] (the number of
        # times walk i uses the edge (u,v)) can be up to self.edge_upper_bounds[(u,v)]
        self._model_pi_vars = self.solver.add_variables(
            self.edge_indexes,
            name_prefix="pi",
            lb=0,
            ub={(u, v, i): weight_product_ubs[(u, v)] for (u, v, i) in self.edge_indexes},
            var_type="integer" if self.weight_type == int else "continuous",
        )
        
        # walk slacks
        self.path_slacks_vars = self.solver.add_variables(
            self.path_indexes,
            name_prefix="slack",
            lb=0,
            ub=self.w_max,
            var_type="integer" if self.weight_type == int else "continuous",
        )
        
        # We will encode that edge_vars[(u,v,i)] * self.path_slacks_vars[(i)] = self._model_gamma_vars[(u,v,i)],
        # assuming self.w_max is a bound for self.path_slacks_vars[(i)]
        self._model_gamma_vars = self.solver.add_variables(
            self.edge_indexes,
            name_prefix="gamma",
            lb=0,
            ub={(u, v, i): slack_product_ubs[(u, v)] for (u, v, i) in self.edge_indexes},
            var_type="continuous",
            # gamma = multiplicity * slack in every solution, and with integer weights the slacks are integer variables
            implied_integer=self.weight_type == int,
        )
                
        for u, v in self.G_model.edges():
            # The (flow value, error scaling) pairs of the edges of self.G attached to the edge (u,v) of the model graph
            # (see _contract_graph()) that have an error term; without contraction, only (u,v) itself
            error_terms = [
                (self.G.edges[edge][self.flow_attr], self.edge_error_scaling.get(edge, 1))
                for edge in self.contraction.get_terms((u, v))
                if edge not in self.edges_to_ignore and edge not in self.additional_edges
            ]
            if len(error_terms) == 0:
                continue

            # We encode that edge_vars[(u,v,i)] * self.path_weights_vars[(i)] = self._model_pi_vars[(u,v,i)],
            # assuming self.path_weights_ub is a bound for self.path_weights_vars[(i)]
            for i in range(self.k):
                self._encode_weight_product(
                    u, v, i,
                    product_var=self._model_pi_vars[(u, v, i)],
                    weight_var=self.path_weights_vars[(i)],
                    weight_ub=self.path_weights_ub,
                    name=f"10_u={u}_v={v}_i={i}",
                    product_ub=weight_product_ubs[(u, v)],
                    integer_ub=self.edge_upper_bounds_model[(u, v)],
                )

            # We encode that edge_vars[(u,v,i)] * self.path_slacks_vars[(i)] = self._model_gamma_vars[(u,v,i)],
            # assuming self.w_max is a bound for self.path_slacks_vars[(i)]
            for i in range(self.k):
                self._encode_weight_product(
                    u, v, i,
                    product_var=self._model_gamma_vars[(u, v, i)],
                    weight_var=self.path_slacks_vars[i],
                    weight_ub=self.w_max,
                    name=f"12_u={u}_v={v}_i={i}",
                    product_ub=slack_product_ubs[(u, v)],
                    integer_ub=self.edge_upper_bounds_model[(u, v)],
                    is_path_weight=False,
                    # gamma = slack_i * x(e, i) exactly: the slacks of walk i are a flow of value slack_i (see
                    # flowpaths/utils/productflowconservation.py)
                    product_family="slacks",
                )

            # We encode that 
            #   abs(f_u_v - sum(self._model_pi_vars[(u, v, i)] for i in range(self.k))) 
            #   * edge_error_scale_u_v 
            #   <= sum(self._model_gamma_vars[(u, v, i)] for i in range(self.k))
            # for every edge of self.G attached to (u, v). Since all these rows have the same right-hand side,
            # we keep only the rows whose left-hand side is not dominated by another one (see undominated_error_lines);
            # with error scaling 1, these are the rows of the largest and of the smallest flow value.
            decreasing_terms, increasing_terms = contraction.undominated_error_lines(error_terms)
            for index, (f_u_v, edge_error_scaling_u_v) in enumerate(decreasing_terms):
                self.solver.add_constraint(
                    (f_u_v - self.solver.quicksum(self._model_pi_vars[(u, v, i)] for i in range(self.k)))
                    * edge_error_scaling_u_v
                    <= self.solver.quicksum(self._model_gamma_vars[(u, v, i)] for i in range(self.k)),
                    name=f"9aa_u={u}_v={v}_i={i}" if index == 0 else f"9aa_u={u}_v={v}_i={i}_{index}",
                )
            for index, (f_u_v, edge_error_scaling_u_v) in enumerate(increasing_terms):
                self.solver.add_constraint(
                    (f_u_v - self.solver.quicksum(self._model_pi_vars[(u, v, i)] for i in range(self.k)))
                    * edge_error_scaling_u_v
                    >= -self.solver.quicksum(self._model_gamma_vars[(u, v, i)] for i in range(self.k)),
                    name=f"9ab_u={u}_v={v}_i={i}" if index == 0 else f"9ab_u={u}_v={v}_i={i}_{index}",
                )

    def solve(self) -> bool:
        """
        Solves the model (see [AbstractWalkModelDiGraph.solve](abstract-walk-model.md)).
        """
        # With the option optimize_with_slack_local_search, a search for a good solution gives the solver a start
        # (see flowpaths/utils/slacksearch.py)
        if self._slack_local_search_is_on:
            return slacksearch.solve(self, super().solve)
        return super().solve()

    def _encode_objective(self):

        # One variable for all the additional edges attached to the same edge of the model graph (see _contract_graph()),
        # keyed by a representative edge, whose coefficient in the objective is their number
        self._additional_edge_groups, self._additional_edge_representative = contraction.get_additional_edge_groups(
            self.contraction, self.additional_edges)
        self._model_additional_edges_used_vars = {}
        if len(self.additional_edges) > 0:
            self._model_additional_edges_used_vars = self.solver.add_variables(
                [representative for (_, representative, _) in self._additional_edge_groups],
                name_prefix="edge_used",
                lb=0,
                ub=1,
                var_type="binary",
            )

            # Link integer edge_vars to used binary: if any walk uses this edge, used must be 1.
            for (u, v), representative, _ in self._additional_edge_groups:
                ub_edge = self.edge_upper_bounds_model[(u, v)]
                for i in range(self.k):
                    self.solver.add_constraint(
                        self._model_edge_vars[(u, v, i)] <= ub_edge * self._model_additional_edges_used_vars[representative],
                        name=f"edge_used_link_u={u}_v={v}_i={i}",
                    )

        self.solver.set_objective(
            self.solver.quicksum(self.path_slacks_vars[(i)] for i in range(self.k))
            + self.additional_edges_lambda
            * self.solver.quicksum(
                self._model_additional_edges_used_vars[representative] * count if count != 1 else self._model_additional_edges_used_vars[representative]
                for (_, representative, count) in self._additional_edge_groups
            ),
            sense="minimize"
        )

    def _remove_empty_walks(self, solution):
        """
        Removes empty walks from the solution. Empty walks are those without edges: with 0 or 1 nodes, or with
        0 nodes if the weights are on the nodes.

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
        # With node weights, a walk of a single node is not empty: it is an edge of the node-expanded graph
        internal_walks = solution.get("_walks_internal", solution["walks"])
        non_empty_walks = []
        non_empty_weights = []
        non_empty_slacks = []
        for walk, weight, slack, internal_walk in zip(solution["walks"], solution["weights"], solution["slacks"], internal_walks):
            if len(internal_walk) > 1:
                non_empty_walks.append(walk)
                non_empty_weights.append(weight)
                non_empty_slacks.append(slack)

        solution_copy["walks"] = non_empty_walks
        if "_walks_internal" in solution_copy:
            solution_copy["_walks_internal"] = [walk for walk in internal_walks if len(walk) > 1]
        solution_copy["weights"] = non_empty_weights
        solution_copy["slacks"] = non_empty_slacks
        return solution_copy

    def get_solution(self, remove_empty_walks=True):
        """
        Retrieves the solution for the flow decomposition problem.

        If the solution has already been computed and cached as `self.solution`, it returns the cached solution.
        Otherwise, it checks if the problem has been solved, computes the solution walks, weights, slacks
        and caches the solution.

        !!! warning "Warning"
            Make sure you called `.solve()` before calling this method.

        Returns
        -------
        - `solution: dict`

            A dictionary containing the solution walks (key `"walks"`) and their corresponding weights (key `"weights"`) and slacks (key `"slacks"`).

        Raises
        -------
        - `exception` If model is not solved.
        """

        if self._solution is not None:
            return self._remove_empty_walks(self._solution) if remove_empty_walks else self._solution

        self.check_is_solved()

        weights_sol_dict = self.solver.get_values(self.path_weights_vars)
        self.path_weights_sol = [
            (
                round(weights_sol_dict[i])
                if self.weight_type == int
                else float(weights_sol_dict[i])
            )
            for i in range(self.k)
        ]
        slacks_sol_dict = self.solver.get_values(self.path_slacks_vars)
        self.path_slacks_sol = [
            (
                round(slacks_sol_dict[i])
                if self.weight_type == int
                else float(slacks_sol_dict[i])
            )
            for i in range(self.k)
        ]

        if self.flow_attr_origin == "edge":
            self._solution = {
                "walks": self.get_solution_walks(),
                "weights": self.path_weights_sol,
                "slacks": self.path_slacks_sol
                }
        elif self.flow_attr_origin == "node":
            self._solution = {
                "_walks_internal": self.get_solution_walks(),
                "walks": self.G_internal.get_condensed_paths(self.get_solution_walks()),
                "weights": self.path_weights_sol,
                "slacks": self.path_slacks_sol
                }

        return self._remove_empty_walks(self._solution) if remove_empty_walks else self._solution

    def is_valid_solution(self, tolerance=0.001):
        """
        Checks if the solution is valid, by checking if the weighted walks and their slacks satisfy the constraints of the problem.

        !!! warning "Warning"
            Make sure you called `.solve()` before calling this method.

        Raises
        ------
        - `Exception`: If the model is not solved.

        Returns
        -------
        - `bool`: `True` if the solution is valid, `False` otherwise.

        Notes
        -------
        - The solution is considered valid if, for every edge that is not ignored, the absolute difference between its flow value and
            the sum of the weights of the walks going through it is at most the sum of the slacks of these walks (up to `tolerance` times the
            number of passes of the walks through the edge), if the subset constraints are covered, and if the objective value equals the one of the solver.
        """

        if self._solution is None:
            self.get_solution()

        if tolerance < 0:
            utils.logger.error(f"{__name__}: tolerance must be non-negative, not {tolerance}")
            raise ValueError(f"tolerance must be non-negative, not {tolerance}")

        solution_walks = self._solution.get("_walks_internal", self._solution["walks"])
        solution_weights = self._solution["weights"]
        solution_slacks = self._solution["slacks"]
        # (a walk of one node, from an additional start that is also an additional end, or a node without edges, has no edges)
        solution_walks_of_edges = [
            [(walk[i], walk[i + 1]) for i in range(len(walk) - 1)]
            for walk in solution_walks
        ]

        weight_from_walks = {e: 0 for e in self.G.edges()}
        slack_from_walks = {e: 0 for e in self.G.edges()}
        num_edge_walks_on_edges = {e: 0 for e in self.G.edges()}
        for weight, slack, walk in zip(
            solution_weights, solution_slacks, solution_walks_of_edges
        ):
            for e in walk:
                if e in weight_from_walks:
                    weight_from_walks[e] += weight
                    slack_from_walks[e] += slack
                    num_edge_walks_on_edges[e] += 1

        for u, v, data in self.G.edges(data=True):
            if self.flow_attr in data and (u,v) not in self.edges_to_ignore and (u, v) not in self.additional_edges:
                if (
                    # the error is scaled by the error scaling factor of the edge (1 if missing)
                    abs(data[self.flow_attr] - weight_from_walks[(u, v)]) * self.edge_error_scaling.get((u, v), 1)
                    > tolerance * num_edge_walks_on_edges[(u, v)] + slack_from_walks[(u, v)]
                ):
                    utils.logger.debug(f"{__name__}: Solution: {self._solution}")
                    utils.logger.debug(f"{__name__}: num_edge_walks_on_edges[(u, v)] = {num_edge_walks_on_edges[(u, v)]}")
                    utils.logger.debug(f"{__name__}: slack_from_walks[(u, v)] = {slack_from_walks[(u, v)]}")
                    utils.logger.debug(f"{__name__}: data[self.flow_attr] = {data[self.flow_attr]}")
                    utils.logger.debug(f"{__name__}: weight_from_walks[(u, v)] = {weight_from_walks[(u, v)]}")
                    utils.logger.debug(f"{__name__}: > {tolerance * num_edge_walks_on_edges[(u, v)] + slack_from_walks[(u, v)]}")

                    var_dict = {var: val for var, val in zip(self.solver.get_all_variable_names(), self.solver.get_all_variable_values())}
                    utils.logger.debug(f"{__name__}: Variable dictionary: {var_dict}")

                    return False

        # Every subset constraint must be covered by a walk of weight at least subset_constraints_min_weight
        if not self._verify_subset_constraints_min_weight(solution_walks, solution_weights, self.weight_type, tolerance):
            return False

        obj_tolerance = tolerance * self.k
        if self.additional_edges_lambda > 0 and len(self.additional_edges) > 0:
            obj_tolerance += self.additional_edges_lambda * len(self.additional_edges) * tolerance

        if abs(self.get_objective_value() - self.solver.get_objective_value()) > obj_tolerance:
            utils.logger.info(f"{__name__}: self.get_objective_value() = {self.get_objective_value()} self.solver.get_objective_value() = {self.solver.get_objective_value()}")
            return False
        
        return True

    def get_objective_value(self):

        self.check_is_solved()

        if self._solution is None:
            self.get_solution()

        # sum of slacks
        objective_value = sum(self._solution["slacks"])

        if self.additional_edges_lambda > 0 and len(self.additional_edges) > 0:
            additional_edges_used_sol = self.solver.get_values(self._model_additional_edges_used_vars)
            objective_value += self.additional_edges_lambda * sum(
                additional_edges_used_sol[self._additional_edge_representative[(u, v)]]
                for (u, v) in self.additional_edges
            )

        return objective_value
    
    def get_lowerbound_k(self):

        if self._lowerbound_k != None:
            return self._lowerbound_k

        # Only the edges that are not ignored and have non-zero flow must be covered by some walk
        self._lowerbound_k = self.G.get_width(
            edges_to_ignore=self.edges_to_ignore | self.G.get_zero_flow_edges(self.flow_attr),
            subset_constraints=self.subset_constraints if len(self.subset_constraints) > 0 else None,
            subset_constraints_coverage=self.subset_constraints_coverage,
            solver_options=getattr(self, "solver_options", None),
            # A lower bound suffices here: if the constrained minimum cover is not found (e.g. time limit), use a lower
            # bound on it instead of raising an error (E57)
            on_failure="lower_bound",
        )

        return self._lowerbound_k
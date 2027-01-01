import math
import networkx as nx
import flowpaths.stdag as stdag
import flowpaths.abstractpathmodeldag as pathmodel
from flowpaths.utils import weighttype
from flowpaths.utils import pathcounts
import flowpaths.utils as utils
from flowpaths.utils import nativenumbers
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import contraction
from flowpaths.utils import exactflow
from flowpaths.utils import cpsatbackend
from flowpaths.utils import optimizationmode
from flowpaths.utils import slacksearch
from flowpaths.utils import solverchoice
import copy


class kMinPathError(pathmodel.AbstractPathModelDAG):
    # The safe lists fixed to distinct paths are chosen by the exact selection "incompatible_lex" unless
    # safe_lists_selection is given (see flowpaths/utils/safeselection.py)
    safe_lists_selection_default = "incompatible_lex"
    # The model supports the unitig contraction (see flowpaths/utils/contraction.py)
    supports_contraction = True

    # The type that weight_type="auto" means if all input values are integers. Here float (so "auto" always means float):
    # integer weights make this model slower and its optimum worse. See flowpaths/utils/weighttype.py and docs/weight-type.md.
    auto_weight_type_on_integer_data = float
    # The solver chosen by external_solver="auto" for integer weights (see flowpaths/utils/solverchoice.py)
    automatic_solver = "cpsat"
    # CP-SAT supports real weights in this model, on a grid (see flowpaths/utils/cpsatbackend.py)
    cpsat_real_weights = True
    # ... and external_solver="auto" uses it (it passed a held-out test: 500 of 501 optima equal to those of HiGHS, more solved)
    automatic_real_weights = True
    # Bounds on the number of paths through every edge (option optimize_with_path_count_bounds, see
    # flowpaths/utils/pathcounts.py). None: with these solvers (no gain with Gurobi on held-out instances)
    path_count_bounds_default_solvers = ("highs",)
    path_count_bounds_time_limit = 1.0
    # The option optimize_with_slack_local_search (see flowpaths/utils/slacksearch.py): the seconds of the first solve and of the search (each
    # at most 10% of the time limit)
    slack_local_search_start_time = 1.0
    slack_local_search_time_limit = 0.5
    # Its default: the solvers and weight types for which it was faster (not with Gurobi, nor with HiGHS and integer weights), in
    # the mode "extended"
    slack_local_search_default = (("cpsat", int), ("cpsat", float), ("highs", float))
    slack_local_search_on_walks = False
    # Integer weights: "refutation", the solver only looks for better solutions than the known one
    slack_local_search_use = "refutation"

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        k: int = None,
        flow_attr_origin: str = "edge",
        weight_type: type | str = "auto",
        subpath_constraints: list = [],
        subpath_constraints_coverage: float = 1.0,
        subpath_constraints_coverage_length: float = None,
        subpath_constraints_min_weight: float = None,
        length_attr: str = None,
        elements_to_ignore: list = [],
        error_scaling: dict = {},
        path_length_ranges: list = [],
        path_length_factors: list = [],
        additional_starts: list = [],
        additional_ends: list = [],
        additional_edges: list = [],
        additional_edges_lambda: float | None = None,
        solution_weights_superset: list = None,
        optimization_options: dict = None,
        solver_options: dict = None,
    ):
        """
        This class implements the k-MinPathError model from 
        Dias, Tomescu, [Accurate Flow Decomposition via Robust Integer Linear Programming](https://doi.org/10.1109/TCBB.2024.3433523), IEEE/ACM TCBB 2024 (see [preprint](https://helda.helsinki.fi/server/api/core/bitstreams/96693568-d973-4b43-a68f-bc796bbeb225/content))

        Given an edge-weighted DAG, this model looks for $k$ paths, with associated weights and slacks, such that for every edge $(u,v)$,
        the absolute difference between the flow value of $(u,v)$ and the sum of the weights of the paths going through $(u,v)$ is at most
        the sum of the slacks of the paths going through $(u,v)$. The objective is to minimize the sum of the slacks.

        The paths start in any source node of the graph and end in any sink node of the graph. You can allow for additional 
        start or end nodes by specifying them in the `additional_starts` and `additional_ends` parameters.

        Parameters
        ----------
        - `G: nx.DiGraph`
            
            The input directed acyclic graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html).

        - `flow_attr: str`
            
            The attribute name from where to get the flow values on the edges.

        - `k: int`
            
            The number of paths to decompose in. 

            !!! note "Unknown $k$"
                If you do not have a good guess for $k$, you can pass `k=None` and the model will set $k$ to the edge width of the graph
                (i.e. the minimum number of paths needed to cover all edges with non-zero flow, except those in `elements_to_ignore`).

        - `flow_attr_origin: str`, optional

            The origin of the flow attribute. Default is `"edge"`. Options:
            
            - `"edge"`: the flow attribute is assumed to be on the edges of the graph.
            - `"node"`: the flow attribute is assumed to be on the nodes of the graph. See [the documentation](node-expanded-digraph.md) on how node-weighted graphs are handled.

        - `weight_type : type | str`, optional

            The type of the weights: `int`, `float`, or `"auto"` (the default), which means `float` in this model, also if
            all input values are integers, because integer weights can increase the minimum error. See [weight type](weight-type.md).

         - `subpath_constraints: list`, optional
            
            List of subpath constraints. Default is an empty list. 
            Each subpath constraint is a list of edges that must be covered by some solution path, according 
            to the `subpath_constraints_coverage` or `subpath_constraints_coverage_length` parameters (see below).

        - `subpath_constraints_coverage: float`, optional
            
            Coverage fraction of the subpath constraints that must be covered by some solution paths. 
            
            Defaults to `1.0`, meaning that 100% of the edges (or nodes, if `flow_attr_origin` is `"node"`) of 
            the constraint need to be covered by some solution path. 
            See [subpath constraints documentation](subpath-constraints.md#3-relaxing-the-constraint-coverage)

        - `subpath_constraints_coverage_length: float`, optional
            
            Coverage length of the subpath constraints. Default is `None`. If set, this overrides `subpath_constraints_coverage`, 
            and the coverage constraint is expressed in terms of the subpath constraint length. 
            `subpath_constraints_coverage_length` is then the fraction of the total length of the constraint (specified via `length_attr`, see below) that needs to appear in some solution path.
            See [subpath constraints documentation](subpath-constraints.md#3-relaxing-the-constraint-coverage)

        - `subpath_constraints_min_weight: float`, optional

            The minimum weight of a solution path covering a subpath constraint (so that a path of weight 0 cannot cover it).
            Default is `None`, meaning 1 if `weight_type` is `int`, and 100 times the solver tolerance (1e-4 by default) if `weight_type` is `float`.

        - `length_attr: str`, optional
            
            The attribute name from where to get the edge lengths (or node length, if `flow_attr_origin` is `"node"`). Defaults to `None`.
            
            - If set, then the subpath lengths (above) are in terms of the edge/node lengths specified in the `length_attr` field of each edge/node.
            - If set, and an edge/node has a missing edge length, then it gets length 1.

        - `elements_to_ignore: list`, optional

            List of edges (or nodes, if `flow_attr_origin` is `"node"`) to ignore when adding constraints on flow explanation by the weighted paths. 
            Default is an empty list. See [ignoring edges documentation](ignoring-edges.md)

        - `error_scaling: dict`, optional
            
            Dictionary `edge: factor` (or `node: factor`, if `flow_attr_origin` is `"node"`) with the error scale factor (in [0,1]) of every edge/node, which multiplies
            the difference between the flow value of the edge/node and the sum of the weights of the paths going through it.
            Default is an empty dict. If an edge/node has a missing error scale factor, it is assumed to be 1. See [ignoring edges documentation](ignoring-edges.md)

        - `path_length_ranges: list`, optional
            
            List of ranges for the solution path lengths. Default is an empty list. If this list is not empty, the solution path slacks are scaled by the
            corresponding factor in `path_length_factors` depending on the length of the solution path.

            !!! example "Example"
                If you pass
                ```
                path_length_ranges    = [[0, 15], [16, 18], [19, 20], [21, 30], [31, 100000]]
                path_length_factors   = [ 1.6   ,  1.0    ,  1.3    ,  1.7    ,  1.0        ]    
                ```
                For example, if a path has length in the range [0, 15], its slack will be multiplied by 1.6 when comparing the 
                flow value of the edge to the sum of path slacks, but this multiplier will have no effect on the objective function.
                That is, in the objective function we still minimize the sum of path slacks, not the sum of scaled path slacks.

            The length of every solution path must be in one of the ranges. If some edge lengths (`length_attr`) are not integers, then the ranges must not have
            gaps such as the one between 15 and 16 above, unless no solution path should have such a length.
        
        - `path_length_factors: list`, optional

            List of slack scale factors, based on the path lengths. Default is an empty list. If this list is not empty, the path slacks are scaled by the
            corresponding factor in `path_length_factors` depending on the length of the path. See the above example.

        - `additional_starts: list`, optional
            
            List of additional start nodes of the paths. Default is an empty list. See [additional start/end nodes documentation](additional-start-end-nodes.md).

        - `additional_ends: list`, optional
            
            List of additional end nodes of the paths. Default is an empty list. See [additional start/end nodes documentation](additional-start-end-nodes.md).

        - `additional_edges: list`, optional

            List of additional edges that can be used in the solution, but are not in the original graph. Default is an empty list.
            See [additional edges and usage penalty documentation](additional-edges-penalty.md).

        - `additional_edges_lambda: float | None`, optional

            Multiplicative penalty weight for selecting additional edges in the objective.
            If `None` (default), it is set automatically to:
            `max(1.0, 0.1 * (Q90(flow values) / graph_width))`,
            where `Q90` is the 90th percentile of edge flows (or node flows when `flow_attr_origin="node"`).
            See [additional edges and usage penalty documentation](additional-edges-penalty.md).

        - `solution_weights_superset: list`, optional

            List of allowed weights for the paths. Default is `None`. 
            If set, the model will use the solution path weights only from this set, with the property that **every weight in this list
            appears at most once in the solution weight**. That is, if you want to have more paths with the same weight, add it more times to `solution_weights_superset`.

        - `optimization_options: dict`, optional

            Dictionary with the optimization options. Default is `None`. See [optimization options documentation](solver-options-optimizations.md).

        - `solver_options: dict`, optional

            Dictionary with the solver options. Default is `{}`. See [solver options documentation](solver-options-optimizations.md).

        Raises
        ----------
        - `ValueError`
            
            - If `weight_type` is not int, float or `"auto"`.
            - If some edge does not have the flow attribute specified as `flow_attr`.
            - If `path_length_factors` is not empty and `weight_type` is float.
            - If the number of path length ranges is not equal to the number of error scale factors.
            - If the edge error scaling factor is not between 0 and 1.
            - If the graph contains edges with negative (<0) flow values.  
            - If `additional_edges_lambda` is provided and is not numeric or is negative.
            - ValueError: If `flow_attr_origin` is not "node" or "edge".          
        """

        utils.logger.info(f"{__name__}: START initialized with graph id = {utils.fpid(G)}, k = {k}")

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
            self.G_internal = nedg.NodeExpandedDiGraph(G, node_flow_attr=flow_attr, node_length_attr=length_attr)
            subpath_constraints_internal = self.G_internal.get_expanded_subpath_constraints(subpath_constraints)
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
            subpath_constraints_internal = subpath_constraints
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

        self.G = stdag.stDAG(self.G_internal, additional_starts=additional_starts_internal, additional_ends=additional_ends_internal)
        self.subpath_constraints = subpath_constraints_internal
        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)
        self.additional_edges = additional_edges_internal
        self.edge_error_scaling = error_scaling_internal
        # If the error scaling factor is 0, we ignore the edge
        self.edges_to_ignore |= {edge for edge, factor in self.edge_error_scaling.items() if factor == 0}

        # Checking that every entry in self.error_scaling is between 0 and 1
        for key, value in error_scaling.items():
            if value < 0 or value > 1:
                utils.logger.error(f"{__name__}: Error scaling factor for {key} must be between 0 and 1.")
                raise ValueError(f"Error scaling factor for {key} must be between 0 and 1.")

        weight_type, self.weight_type_reason = weighttype.resolve_weight_type(
            weight_type, self.G, flow_attr, self.edges_to_ignore, given_weights=solution_weights_superset,
            min_weight=subpath_constraints_min_weight, model=self)
        if weight_type not in [int, float]:
            utils.logger.error(f"{__name__}: weight_type must be either int or float, not {weight_type}")
            raise ValueError(f"weight_type must be either int or float, not {weight_type}")
        solver_options = solverchoice.resolve_solver(
            self, solver_options, weight_type, {(u, v): f for (u, v, f) in self.G.edges(data=flow_attr) if (u, v) not in self.edges_to_ignore and (u, v) not in self.additional_edges},
            k=k, coefficients=[*([d.get(length_attr) for _, _, d in self.G.edges(data=True)] if length_attr is not None else []), subpath_constraints_coverage, subpath_constraints_coverage_length, subpath_constraints_min_weight, additional_edges_lambda, *self.edge_error_scaling.values()],
            against=None if len(path_length_factors or []) == 0 else
                "CP-SAT does not support path length factors that are not integers" if any(factor != int(factor) for factor in path_length_factors if math.isfinite(factor)) else
                "CP-SAT does not support path length factors with edge lengths that are not integers" if any(d.get(length_attr, 1) != int(d.get(length_attr, 1)) for _, _, d in self.G.edges(data=True)) else None)
        cpsatbackend.check_weight_type(weight_type, solver_options, type(self).__name__)
        self.weight_type = weight_type

        self.subpath_constraints_coverage = subpath_constraints_coverage
        self.subpath_constraints_coverage_length = subpath_constraints_coverage_length
        self.length_attr = length_attr

        self.k = k
        # If k is not specified, we set k to the edge width of the graph
        # (zero-flow edges, such as the additional edges, need not be covered by any path)
        if self.k is None:
            utils.logger.debug(f"{__name__}: k is None; computing k as graph width with current constraints and ignored/additional/zero-flow edges")
            self.k = max(1, self.G.get_width(
                edges_to_ignore=list(set(self.edges_to_ignore).union(self.additional_edges).union(self.G.get_zero_flow_edges(self.flow_attr))),
                subpath_constraints=self.subpath_constraints if len(self.subpath_constraints) > 0 else None,
                subpath_constraints_coverage=self.subpath_constraints_coverage,
                subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
                length_attr=self.length_attr,
                solver_options=solver_options,
            ))
        self.original_k = self.k
        self.solution_weights_superset = solution_weights_superset
        # We copy the optimization options, since we change some of them below (e.g. for given weights)
        self.optimization_options = dict(optimization_options) if optimization_options else {}

        if self.solution_weights_superset is not None:
            self.k = len(self.solution_weights_superset)
            self.optimization_options["allow_empty_paths"] = True
            self.optimization_options["optimize_with_safe_paths"] = False
            self.optimization_options["optimize_with_safe_sequences"] = False
            self.optimization_options["optimize_with_safe_zero_edges"] = False
            self.optimization_options["optimize_with_subpath_constraints_as_safe_sequences"] = True
            self.optimization_options["optimize_with_safety_as_subpath_constraints"] = True

        # The maximum flow value of an edge that is not ignored
        self.max_flow_value = self.G.get_max_flow_value_and_check_non_negative_flow(
            flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore
        )
        self.max_flow_value = max(0, self.max_flow_value)
        self.w_max = self.k * (math.ceil(self.max_flow_value) if self.weight_type is int else self.max_flow_value)
        self.w_max = max(self.w_max, max(self.solution_weights_superset or [0]))

        self.path_length_ranges = path_length_ranges
        self.path_length_factors = path_length_factors
        if any(not math.isfinite(factor) or factor < 0 for factor in path_length_factors):
            raise ValueError("path_length_factors must be finite and non-negative")
        if len(self.path_length_ranges) != len(self.path_length_factors):
            utils.logger.error(f"{__name__}: The number of path length ranges must be equal to the number of error scale factors.")
            raise ValueError("The number of path length ranges must be equal to the number of error scale factors.")
        if len(self.path_length_factors) > 0 and self.weight_type == float:
            utils.logger.error(f"{__name__}: Error scale factors are only allowed for integer weights.")
            raise ValueError("Error scale factors are only allowed for integer weights.")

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
        step = cpsatbackend.real_step(solver_options)
        if step > 0:
            # Some solution on the grid has an objective value at most this much above the optimum. Proof: round every weight of an
            # optimal solution to a multiple of the step (by at most one step), and increase every slack by the change of
            # its weight, rounded up. Then every error is still paid for (the scaling factors are at most 1).
            self.solve_statistics["cpsat_real_step"] = step
            self.solve_statistics["objective_error_limit"] = 2 * step * self.k

        self.optimization_options["trusted_edges_for_safety"] = self.G.get_non_zero_flow_edges(
            flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore
        ).difference(self.edges_to_ignore).difference(self.additional_edges)
        
        # Call the constructor of the parent class AbstractPathModelDAG
        super().__init__(
            self.G, 
            self.k, 
            subpath_constraints=self.subpath_constraints, 
            subpath_constraints_coverage=self.subpath_constraints_coverage, 
            subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
            subpath_constraints_min_weight=subpath_constraints_min_weight,
            length_attr=self.length_attr,
            # The path lengths are needed for path_length_factors; the edge positions are not used
            encode_edge_position=False,
            encode_path_length=len(self.path_length_factors) > 0,
            given_weights=self.solution_weights_superset,
            optimization_options=self.optimization_options,
            solver_options=solver_options,
            solve_statistics=self.solve_statistics,
        )

        slacksearch.init_options(self)

        # Zero-error certificate on exact flows (see utils/exactflow.py): if found, the model is solved without an (M)ILP
        exactflow.init_options(self, self.optimization_options)
        if exactflow.try_certificate(self):
            return

        # This method is called from the super class AbstractPathModelDAG
        self.create_solver_and_paths()

        # This method is called from the current class 
        if self.solution_weights_superset is None:
            self._encode_minpatherror_decomposition()
        else:
            self._encode_minpatherror_decomposition_with_given_weights()

        # This method is called from the current class to add the objective function
        self._encode_objective()

        pathcounts.apply(self)

        utils.logger.info(f"{__name__}: END initialized with graph id = {utils.fpid(G)}, k = {self.k}")


    def _encode_minpatherror_decomposition(self):

        # Upper bound on the path weights: with optimize_with_tight_weight_bounds, the maximum flow value of an edge
        # (some optimal solution satisfies it, see AbstractPathModelDAG._get_path_weights_ub), otherwise self.w_max.
        self.path_weights_ub = self._get_path_weights_ub(
            max_flow_value=self.max_flow_value, weight_type=self.weight_type, default_ub=self.w_max
        )

        # The bounds of the slacks (self.w_max) and of their (scaled) products, see _sound_slack_bounds
        self.w_max, self._slack_product_ub = self._sound_slack_bounds(self.path_weights_ub)

        # path weights 
        self.path_weights_vars = self.solver.add_variables(
            self.path_indexes,
            name_prefix="weights",
            lb=0,
            ub=self.path_weights_ub,
            var_type="integer" if self.weight_type == int else "continuous",
        )

        # A path covering a subpath constraint must have weight at least subpath_constraints_min_weight
        self._encode_subpath_constraints_min_weight(self.weight_type, path_weights_vars=self.path_weights_vars)
        
        # pi vars from https://arxiv.org/pdf/2201.10923 page 14
        # We will encode that edge_vars[(u,v,i)] * self.path_weights_vars[(i)] = self._model_pi_vars[(u,v,i)],
        # assuming self.path_weights_ub is a bound for self.path_weights_vars[(i)]
        self._model_pi_vars = self.solver.add_variables(
            self.edge_indexes,
            name_prefix="pi",
            lb=0,
            ub=self.path_weights_ub,
            var_type="integer" if self.weight_type == int else "continuous",
        )
        
        # path slacks
        self.path_slacks_vars = self.solver.add_variables(
            self.path_indexes,
            name_prefix="slack",
            lb=0,
            ub=self.w_max,
            var_type="integer" if self.weight_type == int else "continuous",
        )
        
        # gamma vars from https://helda.helsinki.fi/server/api/core/bitstreams/96693568-d973-4b43-a68f-bc796bbeb225/content
        # We will encode that edge_vars[(u,v,i)] * self.path_slacks_vars[(i)] = self._model_gamma_vars[(u,v,i)],
        # assuming self.w_max is a bound for self.path_slacks_vars[(i)]
        self._model_gamma_vars = self.solver.add_variables(
            self.edge_indexes,
            name_prefix="gamma",
            lb=0,
            ub=self._slack_product_ub,
            var_type="continuous",
            implied_integer=self._integer_scaled_slacks(),
        )

        if len(self.path_length_factors) > 0:

            # path_error_scale_vars[(i)] will give the error scale factor for path i
            self.slack_factors_vars = self.solver.add_variables(
                self.path_indexes,
                name_prefix="path_slack_scaled",
                lb=min(self.path_length_factors),
                ub=max(self.path_length_factors),
                var_type="continuous",
                implied_integer=self._integer_scaled_slacks(),
            )

            # Getting the right error scale factor depending on the path length
            # if path_length_vars[(i)] in [ranges[i][0], ranges[i][1]] then slack_factors_vars[(i)] = constants[i].
            for i in range(self.k):
                self.solver.add_piecewise_constant_constraint(
                    x=self.path_length_vars[(i)], 
                    y=self.slack_factors_vars[(i)],
                    ranges = self.path_length_ranges, 
                    constants = self.path_length_factors,
                    name_prefix=f"error_scale_{i}"
                )

            self.scaled_slack_vars = self.solver.add_variables(
                self.path_indexes,
                name_prefix="scaled_slack",
                lb=0,
                ub=self.w_max * max(self.path_length_factors),
                var_type="continuous",
                implied_integer=self._integer_scaled_slacks(),
            )

            # We encode that self.scaled_slack_vars[i] = self.slack_factors_vars[i] * self.path_slacks_vars[i],
            # where the slack is an integer at most self.w_max, and the factor is at most max(self.path_length_factors)
            for i in range(self.k):
                self.solver.add_integer_continuous_product_constraint(
                    integer_var=self.path_slacks_vars[i],
                    integer_ub=self.w_max,
                    continuous_var=self.slack_factors_vars[i],
                    product_var=self.scaled_slack_vars[i],
                    lb=0,
                    ub=max(self.path_length_factors),
                    name=f"scaled_slack_i{i}",
                )
                        
        for u, v in self.G_model.edges():
            # The (flow value, error scaling) pairs of the edges of self.G attached to the edge (u,v) of the model graph
            # (see _contract_graph()) that have an error term; without contraction, only (u,v) itself
            error_terms = self._get_error_terms_of_model_edge((u, v))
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
                )

            # We encode that edge_vars[(u,v,i)] * self.path_slacks_vars[(i)] = self._model_gamma_vars[(u,v,i)],
            # assuming self.w_max is a bound for self.path_slacks_vars[(i)]

            for i in range(self.k):
                # We take either the scaled slack or the regular slack
                slack_var = self.path_slacks_vars[i] if len(self.path_length_factors) == 0 else self.scaled_slack_vars[i]
                self._encode_weight_product(
                    u, v, i,
                    product_var=self._model_gamma_vars[(u, v, i)],
                    weight_var=slack_var,
                    weight_ub=self._slack_product_ub,
                    name=f"12_u={u}_v={v}_i={i}",
                    is_path_weight=False,
                    # gamma = slack_i * x(e, i) exactly: the slacks of path i are a flow of value slack_i (see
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
            self._add_error_rows(u, v, i, error_terms, lambda: self.solver.quicksum(self._model_pi_vars[(u, v, i)] for i in range(self.k)))

    def _integer_scaled_slacks(self) -> bool:
        """
        Whether the length factors of the paths, the scaled slacks (factor * slack) and their products with the edge
        variables (`gamma`) are integers in every solution: in every solution, the factor of a path is one of
        `path_length_factors` (exactly one binary of the piecewise constant constraint is 1), and the others are products
        of it (if any), of the slack, and of a binary edge variable. So this holds with integer weights (then the slacks
        are integer variables) and integral factors; in particular without factors.
        """
        return self.weight_type == int and all(float(factor).is_integer() for factor in self.path_length_factors)

    def _add_error_rows(self, u, v, i, error_terms: list, explained_flow):
        # The rows |f - explained flow| * c <= sum_i gamma(u, v, i), for the undominated (f, c) of error_terms
        # (explained_flow() builds the expression of the explained flow of the model edge (u, v); i only names the rows)
        decreasing_terms, increasing_terms = contraction.undominated_error_lines(error_terms)
        for index, (f_u_v, edge_error_scaling_u_v) in enumerate(decreasing_terms):
            self.solver.add_constraint(
                (f_u_v - explained_flow())
                * edge_error_scaling_u_v
                <= self.solver.quicksum(self._model_gamma_vars[(u, v, i)] for i in range(self.k)),
                name=f"9aa_u={u}_v={v}_i={i}" if index == 0 else f"9aa_u={u}_v={v}_i={i}_{index}",
            )
        for index, (f_u_v, edge_error_scaling_u_v) in enumerate(increasing_terms):
            self.solver.add_constraint(
                (f_u_v - explained_flow())
                * edge_error_scaling_u_v
                >= -self.solver.quicksum(self._model_gamma_vars[(u, v, i)] for i in range(self.k)),
                name=f"9ab_u={u}_v={v}_i={i}" if index == 0 else f"9ab_u={u}_v={v}_i={i}_{index}",
            )

    def _get_error_terms_of_model_edge(self, edge) -> list:
        """
        The pairs (flow value, error scaling factor) of the edges of self.G attached to the edge of the model graph
        (see `_contract_graph()`) that have an error term (they are not ignored, nor additional edges).
        """
        return [
            (self.G.edges[original_edge][self.flow_attr], self.edge_error_scaling.get(original_edge, 1))
            for original_edge in self.contraction.get_terms(edge)
            if original_edge not in self.edges_to_ignore and original_edge not in self.additional_edges
        ]

    def _sound_slack_bounds(self, weight_ub: float) -> tuple:
        """
        Returns the upper bound of the slacks and the upper bound of their products with the path length factors
        (and with the edge variables).

        With fixed paths and path weights at most `weight_ub` = W, every scaled edge error is at most
        E = max_e c_e max(f_e, kW - f_e) (c_e the edge error scaling). Capping each slack at E / a_min (a_min the smallest
        positive path length factor) cannot violate an edge constraint: if a slack with a positive factor a on the edge
        is lowered to the cap, its contribution a * E / a_min is still at least E. A slack with factor zero contributes
        nothing, and can be set to zero. (The old cap k * F made instances infeasible with factors below 1, or with
        constraint minimum weights above F.) Without factors and with W = F, E / a_min <= k * F (never looser).
        """
        error_ub = max((self.edge_error_scaling.get(e, 1) * max(
            self.G.edges[e][self.flow_attr], self.k * weight_ub - self.G.edges[e][self.flow_attr])
            for e in self.G.edges if e not in self.edges_to_ignore and e not in self.additional_edges), default=0)
        factors = self.path_length_factors or [1]
        positive = [factor for factor in factors if factor > 0]
        slack_ub = error_ub / min(positive) if positive else 0
        if self.weight_type == int:
            slack_ub = math.ceil(slack_ub)
        return slack_ub, slack_ub * max(factors)

    def _encode_minpatherror_decomposition_with_given_weights(self):

        # The bounds of the slacks (self.w_max) and of their (scaled) products, see _sound_slack_bounds
        self.w_max, self._slack_product_ub = self._sound_slack_bounds(max(self.solution_weights_superset or [0]))

        # Some checks        
        if len(self.solution_weights_superset) != self.k:
            utils.logger.error(f"{__name__}: solution_weights_superset must have length {self.k}, not {len(self.solution_weights_superset)}")
            raise ValueError(f"solution_weights_superset must have length {self.k}, not {len(self.solution_weights_superset)}")
        if not self.allow_empty_paths:
            utils.logger.error(f"{__name__}: solution_weights_superset is not allowed when allow_empty_paths is False")
            raise ValueError(f"solution_weights_superset is not allowed when allow_empty_paths is False")

        # A path covering a subpath constraint must have weight at least subpath_constraints_min_weight
        self._encode_subpath_constraints_min_weight(self.weight_type, given_weights=self.solution_weights_superset)


        # path slacks
        self.path_slacks_vars = self.solver.add_variables(
            self.path_indexes,
            name_prefix="slack",
            lb=0,
            ub=self.w_max,
            var_type="integer" if self.weight_type == int else "continuous",
        )
        
        # gamma vars from https://helda.helsinki.fi/server/api/core/bitstreams/96693568-d973-4b43-a68f-bc796bbeb225/content
        # We will encode that edge_vars[(u,v,i)] * self.path_slacks_vars[(i)] = self._model_gamma_vars[(u,v,i)],
        # assuming self.w_max is a bound for self.path_slacks_vars[(i)]
        self._model_gamma_vars = self.solver.add_variables(
            self.edge_indexes,
            name_prefix="gamma",
            lb=0,
            ub=self._slack_product_ub,
            var_type="continuous",
            implied_integer=self._integer_scaled_slacks(),
        )

        if len(self.path_length_factors) > 0:

            # path_error_scale_vars[(i)] will give the error scale factor for path i
            self.slack_factors_vars = self.solver.add_variables(
                self.path_indexes,
                name_prefix="path_slack_scaled",
                lb=min(self.path_length_factors),
                ub=max(self.path_length_factors),
                var_type="continuous",
                implied_integer=self._integer_scaled_slacks(),
            )

            # Getting the right error scale factor depending on the path length
            # if path_length_vars[(i)] in [ranges[i][0], ranges[i][1]] then slack_factors_vars[(i)] = constants[i].
            for i in range(self.k):
                self.solver.add_piecewise_constant_constraint(
                    x=self.path_length_vars[(i)], 
                    y=self.slack_factors_vars[(i)],
                    ranges = self.path_length_ranges, 
                    constants = self.path_length_factors,
                    name_prefix=f"error_scale_{i}"
                )

            self.scaled_slack_vars = self.solver.add_variables(
                self.path_indexes,
                name_prefix="scaled_slack",
                lb=0,
                ub=self.w_max * max(self.path_length_factors),
                var_type="continuous",
                implied_integer=self._integer_scaled_slacks(),
            )

            # We encode that self.scaled_slack_vars[i] = self.slack_factors_vars[i] * self.path_slacks_vars[i],
            # where the slack is an integer at most self.w_max, and the factor is at most max(self.path_length_factors)
            for i in range(self.k):
                self.solver.add_integer_continuous_product_constraint(
                    integer_var=self.path_slacks_vars[i],
                    integer_ub=self.w_max,
                    continuous_var=self.slack_factors_vars[i],
                    product_var=self.scaled_slack_vars[i],
                    lb=0,
                    ub=max(self.path_length_factors),
                    name=f"scaled_slack_i{i}",
                )
                        
        for u, v in self.G_model.edges():
            # The (flow value, error scaling) pairs of the edges attached to (u,v) (see _encode_minpatherror_decomposition())
            error_terms = self._get_error_terms_of_model_edge((u, v))
            if len(error_terms) == 0:
                continue

            # We encode that edge_vars[(u,v,i)] * self.path_slacks_vars[(i)] = self._model_gamma_vars[(u,v,i)],
            # assuming self.w_max is a bound for self.path_slacks_vars[(i)]

            for i in range(self.k):
                # We take either the scaled slack or the regular slack
                slack_var = self.path_slacks_vars[i] if len(self.path_length_factors) == 0 else self.scaled_slack_vars[i]

                self.solver.add_binary_continuous_product_constraint(
                    binary_var=self._model_edge_vars[(u, v, i)],
                    continuous_var=slack_var,
                    product_var=self._model_gamma_vars[(u, v, i)],
                    lb=0,
                    ub=self._slack_product_ub,
                    name=f"12_u={u}_v={v}_i={i}",
                )
                # (the slacks of path i are a flow of value slack_i, see flowpaths/utils/productflowconservation.py)
                self._record_product_family_member("slacks", u, v, i, self._model_gamma_vars[(u, v, i)], slack_var, self._slack_product_ub)

            # We encode that 
            #   abs(f_u_v - sum(self._model_pi_vars[(u, v, i)] for i in range(self.k))) 
            #   * edge_error_scale_u_v 
            #   <= sum(self._model_gamma_vars[(u, v, i)] for i in range(self.k))
            # (only the undominated rows, see _encode_minpatherror_decomposition())
            self._add_error_rows(u, v, i, error_terms, lambda: self.solver.quicksum(
                self.solution_weights_superset[i] * self._model_edge_vars[(u, v, i)] for i in range(self.k)))
        
        # We state that at most self.original_k paths can be used
        self.solver.add_constraint(            
            self.solver.quicksum(
                self.solver.quicksum(
                        self._model_edge_vars[(self.G_model.source, v, i)]
                        for v in self.G_model.successors(self.G_model.source)
                ) for i in range(self.k)
            ) <= self.original_k,
            name="max_paths_original_k_paths",
        )

    def solve(self) -> bool:
        """
        Solves the model (see [AbstractPathModelDAG.solve](abstract-path-model.md)).
        """
        # With the option optimize_with_slack_local_search, a search for a good solution interrupts the solver after a short
        # time, and the solver then only looks for better ones (see flowpaths/utils/slacksearch.py)
        if self._slack_local_search_is_on and self.external_solution_paths is None:
            return slacksearch.solve(self, super().solve)
        return super().solve()

    def _encode_objective(self):

        # One variable "used" for all the additional edges attached to the same edge of the model graph (see
        # contraction.get_additional_edge_groups(); without contraction, every additional edge is its own group)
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

            # Each additional edge is counted at most once in objective even if used by many paths.
            for (u, v), representative, _ in self._additional_edge_groups:
                for i in range(self.k):
                    self.solver.add_constraint(
                        self._model_additional_edges_used_vars[representative] >= self._model_edge_vars[(u, v, i)],
                        name=f"edge_used_constraint_u={u}_v={v}_i={i}",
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

    def _remove_empty_paths(self, solution):
        """
        Removes empty paths from the solution. Empty paths are those without edges: with 0 or 1 nodes, or with
        0 nodes if the weights are on the nodes.

        Parameters
        ----------
        - `solution: dict`
            
            The solution dictionary containing paths and weights.

        Returns
        -------
        - `solution: dict`
            
            The solution dictionary with empty paths removed.

        """
        solution_copy = copy.deepcopy(solution)
        # With node weights, a path of a single node is not empty: it is an edge of the node-expanded graph
        internal_paths = solution.get("_paths_internal", solution["paths"])
        non_empty_paths = []
        non_empty_weights = []
        non_empty_slacks = []
        non_empty_scaled_slacks = []
        for path, weight, slack, scaled_slack, internal_path in zip(solution["paths"], solution["weights"], solution["slacks"], solution.get("scaled_slacks", solution["slacks"]), internal_paths):
            if len(internal_path) > 1:
                non_empty_paths.append(path)
                non_empty_weights.append(weight)
                non_empty_slacks.append(slack)
                non_empty_scaled_slacks.append(scaled_slack)

        solution_copy["paths"] = non_empty_paths
        if "_paths_internal" in solution_copy:
            solution_copy["_paths_internal"] = [path for path in internal_paths if len(path) > 1]
        solution_copy["weights"] = non_empty_weights
        solution_copy["slacks"] = non_empty_slacks
        if "scaled_slacks" in solution_copy:
            solution_copy["scaled_slacks"] = non_empty_scaled_slacks

        return solution_copy

    def get_solution(self, remove_empty_paths=True):
        """
        Retrieves the solution for the flow decomposition problem.

        If the solution has already been computed and cached as `self.solution`, it returns the cached solution.
        Otherwise, it checks if the problem has been solved, computes the solution paths, weights, slacks
        and caches the solution.

        !!! warning "Warning"
            Make sure you called `.solve()` before calling this method.

        Returns
        -------
        - `solution: dict`
        
            A dictionary containing the solution paths (key `"paths"`) and their corresponding weights (key `"weights"`) and slacks (key `"slacks"`). 
            If `path_length_factors` is not empty, it also contains the scaled slacks (key `"scaled_slacks"`).

        Raises
        -------
        - `exception` If model is not solved.
        """

        if self._solution is not None:
            return self._remove_empty_paths(self._solution) if remove_empty_paths else self._solution

        self.check_is_solved()

        if self.solution_weights_superset is None:
            weights_sol_dict = self.solver.get_values(self.path_weights_vars)
        else:
            weights_sol_dict = {i: self.solution_weights_superset[i] for i in range(self.k)}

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
                "paths": self.get_solution_paths(),
                "weights": self.path_weights_sol,
                "slacks": self.path_slacks_sol
                }
        elif self.flow_attr_origin == "node":
            self._solution = {
                "_paths_internal": self.get_solution_paths(),
                "paths": self.G_internal.get_condensed_paths(self.get_solution_paths()),
                "weights": self.path_weights_sol,
                "slacks": self.path_slacks_sol
                }

        if len(self.path_length_factors) > 0:
            slacks_scaled_sol_dict = self.solver.get_values(self.scaled_slack_vars)
            self.path_slacks_scaled_sol = [slacks_scaled_sol_dict[i] for i in range(self.k)]

            self._solution["scaled_slacks"] = self.path_slacks_scaled_sol

        return self._remove_empty_paths(self._solution) if remove_empty_paths else self._solution

    def is_valid_solution(self, tolerance=0.001):
        """
        Checks if the solution is valid, by checking if the weighted paths and their slacks satisfy the constraints of the problem.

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
            the sum of the weights of the paths going through it is at most the sum of the slacks of these paths (up to `tolerance` times the
            number of these paths), if the subpath constraints are covered, and if the objective value equals the one of the solver.
        """

        if self._solution is None:
            self.get_solution()

        if tolerance < 0:
            utils.logger.error(f"{__name__}: tolerance must be non-negative, not {tolerance}")
            raise ValueError(f"tolerance must be non-negative, not {tolerance}")

        solution_paths = self._solution.get("_paths_internal", self._solution["paths"])
        solution_weights = self._solution["weights"]
        solution_slacks = self._solution["slacks"]
        if len(self.path_length_factors) > 0:
            solution_slacks = self._solution["scaled_slacks"]
        # (a path of one node, from an additional start that is also an additional end, or a node without edges, has no edges)
        solution_paths_of_edges = [
            [(path[i], path[i + 1]) for i in range(len(path) - 1)]
            for path in solution_paths
        ]

        weight_from_paths = {e: 0 for e in self.G.edges()}
        slack_from_paths = {e: 0 for e in self.G.edges()}
        num_paths_on_edges = {e: 0 for e in self.G.edges()}
        for weight, slack, path in zip(
            solution_weights, solution_slacks, solution_paths_of_edges
        ):
            for e in path:
                if e in weight_from_paths:
                    weight_from_paths[e] += weight
                    slack_from_paths[e] += slack
                    num_paths_on_edges[e] += 1

        for u, v, data in self.G.edges(data=True):
            if self.flow_attr in data and (u,v) not in self.edges_to_ignore and (u, v) not in self.additional_edges:
                if (
                    # the error is scaled by the error scaling factor of the edge (1 if missing)
                    abs(data[self.flow_attr] - weight_from_paths[(u, v)]) * self.edge_error_scaling.get((u, v), 1)
                    > tolerance * num_paths_on_edges[(u, v)] + slack_from_paths[(u, v)]
                ):
                    utils.logger.debug(f"{__name__}: Solution: {self._solution}")
                    utils.logger.debug(f"{__name__}: num_paths_on_edges[(u, v)] = {num_paths_on_edges[(u, v)]}")
                    utils.logger.debug(f"{__name__}: slack_from_paths[(u, v)] = {slack_from_paths[(u, v)]}")
                    utils.logger.debug(f"{__name__}: data[self.flow_attr] = {data[self.flow_attr]}")
                    utils.logger.debug(f"{__name__}: weight_from_paths[(u, v)] = {weight_from_paths[(u, v)]}")
                    utils.logger.debug(f"{__name__}: > {tolerance * num_paths_on_edges[(u, v)] + slack_from_paths[(u, v)]}")
                    
                    var_dict = {var: val for var, val in zip(self.solver.get_all_variable_names(), self.solver.get_all_variable_values())}
                    utils.logger.debug(f"{__name__}: Variable dictionary: {var_dict}")

                    return False

        # Every subpath constraint must be covered by a path of weight at least subpath_constraints_min_weight
        if not self._verify_subpath_constraints_min_weight(solution_paths, solution_weights, self.weight_type, tolerance):
            return False

        obj_tolerance = tolerance * self.k
        if self.additional_edges_lambda > 0 and len(self.additional_edges) > 0:
            obj_tolerance += self.additional_edges_lambda * len(self.additional_edges) * tolerance

        if abs(self.get_objective_value() - self.solver.get_objective_value()) > obj_tolerance:
            utils.logger.info(f"{__name__}: self.get_objective_value() = {self.get_objective_value()} self.solver.get_objective_value() = {self.solver.get_objective_value()}")
            return False
        
        # Checking that the error scale factor is correctly encoded
        if len(self.path_length_factors) > 0:
            path_length_sol = self.solver.get_values(self.path_length_vars)
            slack_sol = self.solver.get_values(self.path_slacks_vars)
            path_slack_scaled_sol = self.solver.get_values(self.slack_factors_vars)
            scaled_slack_sol = self.solver.get_values(self.scaled_slack_vars) 
            
            for i in range(self.k):
                # Checking which interval the path length is in,
                # and then checking if the error scale factor is correctly encoded, 
                for index, interval in enumerate(self.path_length_ranges):
                    if path_length_sol[i] >= interval[0] and path_length_sol[i] <= interval[1]:
                        if abs(path_slack_scaled_sol[i] - self.path_length_factors[index]) > tolerance:
                            utils.logger.debug(f"{__name__}: path_length_sol: {path_length_sol}")
                            utils.logger.debug(f"{__name__}: slack_sol: {slack_sol}")
                            utils.logger.debug(f"{__name__}: path_slack_scaled_sol: {path_slack_scaled_sol}")
                            utils.logger.debug(f"{__name__}: scaled_slack_sol: {scaled_slack_sol}")

                            return False

        if not self.verify_edge_position():
            return False
        
        if not self.verify_path_length():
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
    
    # Hooks of the zero-error certificate (see utils/exactflow.py)
    def _exact_flow_weight_ub(self) -> float:
        return self._get_path_weights_ub(max_flow_value=self.max_flow_value, weight_type=self.weight_type, default_ub=self.w_max)

    def _install_exact_flow_certificate(self, paths: list, weights: list, errors: dict):
        """
        The solution `paths` (k paths of `self.G`) with `weights` and slacks 0 becomes the solution of the model,
        without an (M)ILP. The variables are dicts of their values, read by `exactflow.CertifiedSolver.get_values()`.
        """
        self.external_solution_paths = [list(p) for p in paths]
        self.path_weights_vars = {i: w for i, w in enumerate(weights)}
        zero = 0 if self.weight_type == int else 0.0
        self.path_slacks_vars = {i: zero for i in range(self.k)}
        self._additional_edge_groups, self._additional_edge_representative = contraction.get_additional_edge_groups(
            self.contraction, self.additional_edges)
        self._model_additional_edges_used_vars = {representative: 0 for (_, representative, _) in self._additional_edge_groups}
        # the path lengths, read by verify_path_length()
        s, t = self.G.source, self.G.sink
        self.path_length_vars = {
            i: sum(self.G[u][v].get(self.length_attr, 1) for (u, v) in zip([s] + p, p + [t])) if len(p) > 0 else 0
            for i, p in enumerate(self.external_solution_paths)}
        exactflow.install_solver(self, 0)

    def _product_flow_conservation_default(self) -> tuple:
        # The default of optimize_with_product_flow_conservation (see flowpaths/utils/productflowconservation.py): on
        # only if k > width, the width of the edges that the paths must cover (not ignored, non-zero flow; without the
        # subpath constraints). At k = width the paths are (nearly) forced, and the rows did not pay off, except with
        # CP-SAT (see docs/solver-options-optimizations.md, Section 1.1). The mode "auto" is the same with CP-SAT and Gurobi.
        if cpsatbackend.is_cpsat(self.solver_options):
            return True, "kMinPathError: on with CP-SAT"
        if optimizationmode.effective_mode(self.optimization_options, self.solver_options) == "auto":
            return True, 'kMinPathError: on in the mode "auto"'
        width = self.G.get_width(edges_to_ignore=list(self.edges_to_ignore | self.G.get_zero_flow_edges(self.flow_attr)))
        on = self.original_k > width
        return on, f"kMinPathError: k = {self.original_k} {'>' if on else '<='} width = {width}"

    def _input_subpath_constraints(self) -> list:
        return self.subpath_constraints[:getattr(self, "num_input_subpath_constraints", len(self.subpath_constraints))]

    def get_lowerbound_k(self):

        if self._lowerbound_k != None:
            return self._lowerbound_k

        # Only the edges that are not ignored and have non-zero flow must be covered by some path
        self._lowerbound_k = self.G.get_width(
            edges_to_ignore=self.edges_to_ignore | self.G.get_zero_flow_edges(self.flow_attr),
            # (the input subpath constraints: safe lists appended as constraints are on the model graph)
            subpath_constraints=self._input_subpath_constraints() or None,
            subpath_constraints_coverage=self.subpath_constraints_coverage,
            subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
            length_attr=self.length_attr,
            solver_options=getattr(self, "solver_options", None),
            # A lower bound suffices here: if the constrained minimum cover is not found (e.g. time limit), use a lower
            # bound on it instead of raising an error (E57)
            on_failure="lower_bound",
        )

        return self._lowerbound_k
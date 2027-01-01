import math
import networkx as nx
import flowpaths.stdag as stdag
import flowpaths.abstractpathmodeldag as pathmodel
from flowpaths.utils import weighttype
import flowpaths.utils as utils
from flowpaths.utils import nativenumbers
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import contraction
from flowpaths.utils import cpsatbackend
from flowpaths.utils import solverchoice
from flowpaths.utils import conditionalanchors
from flowpaths.utils import objectivebound
from flowpaths.utils import exactflow
from flowpaths.utils import optimizationmode
from flowpaths.utils import smallklossdispatch
from flowpaths.utils import warmstart
import copy
import time
from flowpaths.utils import solverwrapper as sw


class kLeastAbsErrors(objectivebound.ObjectiveBoundPathsMixin, pathmodel.AbstractPathModelDAG):
    # A linear objective to minimize: the optimization option "objective_cutoff" applies (see NumPathsOptimization)
    supports_objective_cutoff = True
    # The safe lists fixed to distinct paths are chosen by the exact selection "incompatible_lex" unless
    # safe_lists_selection is given (see flowpaths/utils/safeselection.py)
    safe_lists_selection_default = "incompatible_lex"
    # optimize_with_product_flow_conservation is on unless given (see flowpaths/utils/productflowconservation.py):
    # its rows make the explained flow of the LP relaxation a flow
    product_flow_conservation_default = True
    # The model supports the unitig contraction (see flowpaths/utils/contraction.py)
    supports_contraction = True
    # The given-weights safety R_agg (see flowpaths/utils/givenweightssafety.py) is skipped on the models with
    # (model graph edges) x k < 100, which the plain ILP solves in milliseconds
    given_weights_safety_min_size_default = 100
    # With Gurobi, R_agg is deferred to after a first solve of at most this many seconds without it (see
    # ObjectiveBoundPathsMixin._solve_given_weights_safety_deferred; with HiGHS the deferral lost an instance)
    given_weights_safety_deferral_time_gurobi = 2.0
    # A local search gives the upper bound U after a short first solve (see flowpaths/utils/losslocalsearch.py)
    # The solvers with which optimize_with_conditional_anchors is on in the mode "extended" (see flowpaths/utils/conditionalanchors.py)
    conditional_anchors_default_solvers = ("cpsat", "gurobi")
    supports_loss_local_search = True
    optimize_with_loss_local_search = True
    loss_local_search_refutation_solvers = ("cpsat",)

    # The type that weight_type="auto" means if all input values are integers: int, or float (then "auto" always means
    # float). See flowpaths/utils/weighttype.py.
    auto_weight_type_on_integer_data = int
    # The solver chosen by external_solver="auto" for integer weights (see flowpaths/utils/solverchoice.py)
    automatic_solver = "cpsat"
    # Off in the mode "auto" with CP-SAT and Gurobi (see flowpaths/utils/optimizationmode.py)
    options_only_in_extended_mode = ("optimize_with_smallk_loss_dp", "optimize_with_heuristic_mip_start", "optimize_with_loss_local_search", "optimize_with_conditional_anchors")
    # CP-SAT supports real weights in this model, on a grid (see flowpaths/utils/cpsatbackend.py)
    cpsat_real_weights = True

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        k: int | None,
        flow_attr_origin: str = "edge",
        weight_type: type | str = "auto",
        subpath_constraints: list = [],
        subpath_constraints_coverage: float = 1.0,
        subpath_constraints_coverage_length: float = None,
        subpath_constraints_min_weight: float = None,
        length_attr: str = None,
        elements_to_ignore: list = [],
        error_scaling: dict = {},
        additional_starts: list = [],
        additional_ends: list = [],
        additional_edges: list = [],
        additional_edges_lambda: float | None = None,
        solution_weights_superset: list = None,
        optimization_options: dict = None,
        solver_options: dict = {},
        trusted_edges_for_safety: list = None,
        cover_every_edge: bool = False,
        objective_upper_bound: float = None,
    ):
        """
        This class implements the k-LeastAbsoluteErrors problem, namely it looks for a decomposition of a weighted DAG into 
        $k$ weighted paths, minimizing the absolute errors on the edges. The error on an edge 
        is defined as the absolute value of the difference between the weight of the edge and the sum of the weights of 
        the paths that go through it.

        Parameters
        ----------
        - `G: nx.DiGraph`
            
            The input directed acyclic graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html).

        - `flow_attr: str`
            
            The attribute name from where to get the flow values on the edges.

        - `k: int`
            
            The number of paths to decompose in.

            !!! note "Unknown $k$"
                If you do not have a good guess for $k$, you can pass `k=None` and the model will set $k$ to the graph width
                (i.e. the minimum number of paths needed to cover all edges with non-zero flow, or all edges if `cover_every_edge` is `True`, except those in `elements_to_ignore`).
                If `subpath_constraints` are provided, this width is computed under those constraints.

        - `flow_attr_origin: str`, optional

            The origin of the flow attribute. Default is `"edge"`. Options:
            
            - `"edge"`: the flow attribute is assumed to be on the edges of the graph.
            - `"node"`: the flow attribute is assumed to be on the nodes of the graph. See [the documentation](node-expanded-digraph.md) on how node-weighted graphs are handled.

        - `weight_type : type | str`, optional

            The type of the weights: `int`, `float`, or `"auto"` (the default), which means `int` if all input values are
            integers (also as floats, such as `5.0`), and `float` otherwise. See [weight type](weight-type.md).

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
            `subpath_constraints_coverage_length` is then the fraction of the total length of the constraint (specified via `length_attr`) that needs to appear in some solution path.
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
        
        - `additional_starts: list`, optional
            
            List of additional start nodes of the paths. Default is an empty list.

        - `additional_ends: list`, optional
            
            List of additional end nodes of the paths. Default is an empty list.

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

        - `trusted_edges_for_safety: list`, optional

            List of edges that are trusted to appear in an optimal solution. Default is `None`. 
            If set, the model can apply the safety optimizations for these edges, so it can be significantly faster.
            See [optimizations documentation](solver-options-optimizations.md#2-optimizations)

        - `cover_every_edge: bool`, optional

            If set to `True`, every edge must be covered by at least one path in the solution. Default is `False`.

        - `objective_upper_bound: float`, optional

            An upper bound $U$ on the optimal objective value (for example, the objective value of any feasible solution).
            Every edge $e$ with error scaling $c_e$ and flow value $f_e$ such that $c_e f_e > U$ is then covered by every
            optimal solution, so it is trusted for safety. The model also computes such bounds itself, with heuristics
            (option `optimize_with_objective_bound_trusted_edges`, see the
            [optimizations documentation](solver-options-optimizations.md#2-optimizations)), and uses the smallest one.
            [NumPathsOptimization](numpathsoptimization.md) passes the optimum with one path fewer. Default is `None`.

        Raises
        ------
        - `ValueError`
            
            - If `weight_type` is not `int`, `float` or `"auto"`.
            - If the edge error scaling factor is not in [0,1].
            - If the flow attribute `flow_attr` is not specified in some edge.
            - If the graph contains edges with negative flow values.
            - ValueError: If `flow_attr_origin` is not "node" or "edge".
            - If `objective_upper_bound` is not a non-negative number.
        """
    
        # The arguments, to rebuild the model after the deferral of the given-weights safety (see solve())
        self._init_kwargs = {key: value for key, value in locals().items() if key not in ("self", "__class__")}

        utils.logger.info(f"{__name__}: START initialized with graph id = {utils.fpid(G)}, k = {k}")

        # Validates objective_upper_bound (see utils/objectivebound.py)
        self._init_objective_bound(objective_upper_bound)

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

        # handle additional edges
        self.additional_edges = set(additional_edges or [])        
        # check that additional_edges are not in the original graph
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
            trusted_edges_for_safety_internal = [self.G_internal.get_expanded_edge(edge) for edge in trusted_edges_for_safety] if trusted_edges_for_safety else []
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
            trusted_edges_for_safety_internal = trusted_edges_for_safety or []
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

        # Add additional edges to the internal graph
        self.G_internal.add_edges_from(additional_edges_internal, **{self.flow_attr: 0})

        self.G = stdag.stDAG(self.G_internal, additional_starts=additional_starts_internal, additional_ends=additional_ends_internal)
        self.subpath_constraints = subpath_constraints_internal
        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)
        self.trusted_edges_for_safety = trusted_edges_for_safety_internal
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
            k=k, integer_flows=True, coefficients=[*([d.get(length_attr) for _, _, d in self.G.edges(data=True)] if length_attr is not None else []), subpath_constraints_coverage, subpath_constraints_coverage_length, subpath_constraints_min_weight, additional_edges_lambda, *self.edge_error_scaling.values()])
        cpsatbackend.check_weight_type(weight_type, solver_options, type(self).__name__)
        cpsatbackend.check_integer_flows(
            {(u, v): f for (u, v, f) in self.G.edges(data=self.flow_attr)
             if (u, v) not in self.edges_to_ignore and (u, v) not in self.additional_edges},
            solver_options, type(self).__name__)
        self.weight_type = weight_type


        self.k = k
        if self.k is None:
            utils.logger.debug(f"{__name__}: k is None; computing k as graph width with current constraints and ignored/additional/zero-flow edges")
            edges_to_ignore_for_width = set(self.edges_to_ignore).union(self.additional_edges)
            # Zero-flow edges need not be covered by any path, unless every edge must be covered
            if not cover_every_edge:
                edges_to_ignore_for_width |= self.G.get_zero_flow_edges(self.flow_attr)
            self.k = max(1, self.G.get_width(
                edges_to_ignore=list(edges_to_ignore_for_width),
                subpath_constraints=self.subpath_constraints if len(self.subpath_constraints) > 0 else None,
                subpath_constraints_coverage=subpath_constraints_coverage,
                subpath_constraints_coverage_length=subpath_constraints_coverage_length,
                length_attr=length_attr,
                solver_options=solver_options,
            ))
            utils.logger.info(f"{__name__}: k received as None, we set it to {self.k} (graph width)")

        self.original_k = self.k
        self.solution_weights_superset = solution_weights_superset
        # We copy the optimization options, since we change some of them below (e.g. for given weights)
        self.optimization_options = optimizationmode.apply_mode(
            optimization_options, solver_options, type(self).options_only_in_extended_mode)
        self.cover_every_edge = cover_every_edge        

        self.subpath_constraints_coverage = subpath_constraints_coverage
        self.subpath_constraints_coverage_length = subpath_constraints_coverage_length
        self.length_attr = length_attr

        if self.solution_weights_superset is not None:
            self.k = len(self.solution_weights_superset)
            self.optimization_options["allow_empty_paths"] = True
            self.optimization_options["optimize_with_safe_paths"] = False
            self.optimization_options["optimize_with_safe_sequences"] = False
            self.optimization_options["optimize_with_safe_zero_edges"] = False
            if len(self.subpath_constraints) > 0:
                self.optimization_options["optimize_with_subpath_constraints_as_safe_sequences"] = True
                self.optimization_options["optimize_with_safety_as_subpath_constraints"] = True
        
        # The maximum flow value of an edge that is not ignored
        self.max_flow_value = self.G.get_max_flow_value_and_check_non_negative_flow(
            flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore
        )
        self.max_flow_value = max(0, self.max_flow_value)
        self.w_max = self.k * (math.ceil(self.max_flow_value) if self.weight_type == int else self.max_flow_value)
        self.w_max = max(self.w_max, max(self.solution_weights_superset or [0]))

        self._model_pi_vars = {}
        self.path_weights_vars = {}
        self._model_edge_errors_vars = {}

        self.path_weights_sol = None
        self.edge_errors_sol = None
        self._solution = None
        self._lowerbound_k = None

        self.solve_statistics = weighttype.model_statistics(self)
        self.solve_statistics["optimization_mode"] = optimizationmode.effective_mode(self.optimization_options, solver_options)
        
        # If we get subpath constraints, and the coverage fraction is 1
        # then we know their edges must appear in the solution, so we add their edges to the trusted edges for safety
        self.optimization_options["trusted_edges_for_safety"] = set(self.trusted_edges_for_safety or [])
        if self.subpath_constraints is not None:
            # (C1: with coverage by length 1, a zero-length constraint edge need not be covered)
            if self._full_coverage_of_constraints():
                for constraint in self.subpath_constraints:
                    self.optimization_options["trusted_edges_for_safety"].update(constraint)
        self.optimization_options["trusted_edges_for_safety"].difference_update(self.additional_edges)

        # Call the constructor of the parent class AbstractPathModelDAG
        super().__init__(
            self.G, 
            self.k,
            subpath_constraints=self.subpath_constraints, 
            subpath_constraints_coverage=self.subpath_constraints_coverage, 
            subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
            subpath_constraints_min_weight=subpath_constraints_min_weight,
            length_attr=self.length_attr,
            given_weights=self.solution_weights_superset,
            optimization_options=self.optimization_options,
            solver_options=solver_options,
            solve_statistics=self.solve_statistics
        )

        # The MIP start of the best objective-bound heuristic solution (see _set_heuristic_mip_start()): by default only
        # with subpath constraints, with which the solvers find a first feasible solution late
        self.optimize_with_heuristic_mip_start = self.optimization_options.get("optimize_with_heuristic_mip_start", None)
        if self.optimize_with_heuristic_mip_start is not None and not isinstance(self.optimize_with_heuristic_mip_start, bool):
            utils.logger.error(f"{__name__}: optimize_with_heuristic_mip_start must be None, True or False, not {self.optimize_with_heuristic_mip_start!r}")
            raise ValueError(f"optimize_with_heuristic_mip_start must be None, True or False, not {self.optimize_with_heuristic_mip_start!r}")
        if self.optimize_with_heuristic_mip_start is None:
            self.optimize_with_heuristic_mip_start = self.num_input_subpath_constraints > 0
        self._heuristic_mip_start_done = False

        # Zero-error certificate on exact flows (see utils/exactflow.py): if found, the model is solved without an (M)ILP
        exactflow.init_options(self, self.optimization_options)
        # Exact small-k loss dynamic programs (see utils/smallklossdispatch.py): if they apply, the model is solved (or
        # proven infeasible) without an (M)ILP
        if smallklossdispatch.try_solve(self, squared=False, boundary_changes=bool(additional_starts or additional_ends)):
            return
        if exactflow.try_certificate(self):
            return

        # Adds to the trusted edges those forced by an upper bound on the objective value (see utils/objectivebound.py),
        # before the safety optimizations are applied in create_solver_and_paths()
        self._apply_objective_bound_trusted_edges()
        if self._try_nearest_flow_certificate():
            return
        self._init_loss_local_search()

        # This method is called from the super class AbstractPathModelDAG
        self.create_solver_and_paths()

        # This method is called from the current class 
        if self.solution_weights_superset is not None:
            self._encode_leastabserrors_decomposition_with_given_weights()
        else:
            self._encode_leastabserrors_decomposition()

        # This method is called from the current class to add the objective function
        self._encode_objective()

        # Add cover every edge constraints if requested
        if self.cover_every_edge:
            self._encode_cover_every_edge_constraints()

        utils.logger.info(f"{__name__}: END initialized with graph id = {utils.fpid(G)}, k = {self.k}")

    def _encode_leastabserrors_decomposition(self):

        # Upper bound on the path weights: with optimize_with_tight_weight_bounds, the maximum flow value of an edge
        # (every optimal solution satisfies it, see AbstractPathModelDAG._get_path_weights_ub), otherwise self.w_max
        self.path_weights_ub = self._get_path_weights_ub(
            max_flow_value=self.max_flow_value, weight_type=self.weight_type, default_ub=self.w_max
        )

        # pi vars from https://arxiv.org/pdf/2201.10923 page 14
        self._model_pi_vars = self.solver.add_variables(
            self.edge_indexes,
            name_prefix="pi",
            lb=0,
            ub=self.path_weights_ub,
            var_type="integer" if self.weight_type == int else "continuous",
        )
        self.path_weights_vars = self.solver.add_variables(
            self.path_indexes,
            name_prefix="weights",
            lb=0,
            ub=self.path_weights_ub,
            var_type="integer" if self.weight_type == int else "continuous",
        )

        # A path covering a subpath constraint must have weight at least subpath_constraints_min_weight
        self._encode_subpath_constraints_min_weight(self.weight_type, path_weights_vars=self.path_weights_vars)
        conditionalanchors.apply(self)

        self.edge_indexes_basic = [(u,v) for (u,v) in self.G.edges() if (u,v) not in self.edges_to_ignore and (u,v) not in self.additional_edges]
        # The error variables, one for every edge of the model graph and every distinct flow value of the edges attached to it
        self._compute_edge_error_groups()
        
        # The error on an edge (u,v) is at most max(f(u,v), explained flow - f(u,v)), where the explained flow is at most
        # self.k * self.path_weights_ub (also without optimize_with_tight_weight_bounds: the former cap self.w_max = k * F
        # made instances infeasible whose path weights must exceed F, e.g. with a constraint minimum weight above F)
        self._model_edge_errors_vars = self.solver.add_variables(
            [representative for (_, _, _, representative) in self._edge_error_groups],
            name_prefix="ee",
            lb=0,
            ub={
                representative: self._flow_interval_error_ub(
                    representative, f_u_v, max(f_u_v, self.k * self.path_weights_ub - f_u_v))
                # (on a grid, the errors are rounded up)
                + cpsatbackend.real_step(self.solver_options)
                for (_, f_u_v, _, representative) in self._edge_error_groups
            },
            var_type="integer" if self._integer_edge_errors() else "continuous",
        )

        for u, v in self.G_model.edges():
            error_groups = self._edge_error_groups_of_model_edge.get((u, v), [])
            if len(error_groups) == 0:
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
                    product_ub=self._flow_interval_product_ub((u, v), self.path_weights_ub),
                )

            # Encoding the error on the edge (u, v) as the difference between 
            # the flow value of the edge and the sum of the weights of the paths that go through it (pi variables)
            # If we minimize the sum of edge_errors_vars, then we are minimizing the sum of the absolute errors.
            # With contraction, the edges of self.G attached to (u, v) with the same flow value share their error variable.
            for index, (_, f_u_v, _, representative) in enumerate(error_groups):
                suffix = "" if index == 0 else f"_{index}"
                self.solver.add_constraint(
                    f_u_v - sum(self._model_pi_vars[(u, v, i)] for i in range(self.k)) <= self._model_edge_errors_vars[representative],
                    name=f"9aa_u={u}_v={v}_i={i}{suffix}",
                )

                self.solver.add_constraint(
                    self.solver.quicksum(self._model_pi_vars[(u, v, i)] for i in range(self.k)) - f_u_v <= self._model_edge_errors_vars[representative],
                    name=f"9ab_u={u}_v={v}_i={i}{suffix}",
                )

    def _compute_edge_error_groups(self):
        """
        Groups the edges of `self.edge_indexes_basic` (those with an error term) by the edge of the model graph to which
        they are attached (see `_contract_graph()`) and by flow value; the edges of a group share one error variable,
        keyed by the first edge of the group (see `contraction.get_edge_error_groups()`). Without contraction, every
        edge is its own group.

        It sets `self._edge_error_groups` (a list of tuples `(model edge, flow value, sum of the error scaling factors,
        representative)`), `self._edge_error_groups_of_model_edge` (the same, by model edge), and
        `self._edge_error_representative` (the representative of every edge of `self.edge_indexes_basic`).
        """
        self._edge_error_groups, self._edge_error_representative = contraction.get_edge_error_groups(
            self.contraction, self.flow_attr, self.edges_to_ignore, self.additional_edges,
            cpsatbackend.model_numbers(self.edge_error_scaling, self.solver_options))
        self._edge_error_groups_of_model_edge = {}
        for group in self._edge_error_groups:
            self._edge_error_groups_of_model_edge.setdefault(group[0], []).append(group)

    def _encode_leastabserrors_decomposition_with_given_weights(self):

        # Some checks on the solution_weights_superset
        if len(self.solution_weights_superset) != self.k:
            utils.logger.error(f"{__name__}: solution_weights_superset must have length {self.k}, not {len(self.solution_weights_superset)}")
            raise ValueError(f"solution_weights_superset must have length {self.k}, not {len(self.solution_weights_superset)}")
        if not self.allow_empty_paths:
            utils.logger.error(f"{__name__}: solution_weights_superset is not allowed when allow_empty_paths is False")
            raise ValueError(f"solution_weights_superset is not allowed when allow_empty_paths is False")

        # A path covering a subpath constraint must have weight at least subpath_constraints_min_weight
        self._encode_subpath_constraints_min_weight(self.weight_type, given_weights=self.solution_weights_superset)

        self.edge_indexes_basic = [(u,v) for (u,v) in self.G.edges() if (u,v) not in self.edges_to_ignore and (u,v) not in self.additional_edges]
        # The error variables, one for every edge of the model graph and every distinct flow value of the edges attached to it
        self._compute_edge_error_groups()
        
        # The explained flow of an edge is at most the sum of the given weights, so its error is at most
        # max(f, sum(given weights) - f), which can exceed self.w_max (on an edge shared by several paths)
        self._model_edge_errors_vars = self.solver.add_variables(
            [representative for (_, _, _, representative) in self._edge_error_groups],
            name_prefix="ee",
            lb=0,
            ub={representative: max(f_u_v, sum(self.solution_weights_superset) - f_u_v) + cpsatbackend.real_step(self.solver_options)
                for (_, f_u_v, _, representative) in self._edge_error_groups},
            var_type="integer" if self._integer_edge_errors() else "continuous",
        )

        for (u, v), f_u_v, _, representative in self._edge_error_groups:
            # Encoding the error on the edge (u, v) as the difference between 
            # the flow value of the edge and the sum of the weights of the paths that go through it (pi variables)
            # If we minimize the sum of edge_errors_vars, then we are minimizing the sum of the absolute errors.
            suffix = "" if representative == (u, v) else f"_{representative[0]}_{representative[1]}"
            self.solver.add_constraint(
                f_u_v - self.solver.quicksum(self.solution_weights_superset[i] * self._model_edge_vars[(u, v, i)] for i in range(self.k)) <= self._model_edge_errors_vars[representative],
                name=f"9aa_u={u}_v={v}{suffix}",
            )

            self.solver.add_constraint(
                -f_u_v + self.solver.quicksum(self.solution_weights_superset[i] * self._model_edge_vars[(u, v, i)] for i in range(self.k)) <= self._model_edge_errors_vars[representative],
                name=f"9ab_u={u}_v={v}{suffix}",
            )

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

    def _compute_additional_edge_groups(self):
        """
        Groups the additional edges by the edge of the model graph to which they are attached (see `_contract_graph()`);
        the edges of a group share one binary variable "used", keyed by the first edge of the group, whose coefficient
        in the objective is the number of edges of the group, times `additional_edges_lambda` (see
        `contraction.get_additional_edge_groups()`). Without contraction, every additional edge is its own group.
        """
        self._additional_edge_groups, self._additional_edge_representative = contraction.get_additional_edge_groups(
            self.contraction, self.additional_edges)

    def _encode_objective(self):
        # Create binary variables to track if each additional edge is used by at least one path
        # (one variable for all the additional edges attached to the same edge of the model graph)
        self._compute_additional_edge_groups()
        self._model_additional_edges_used_vars = {}
        if len(self.additional_edges) > 0:
            self._model_additional_edges_used_vars = self.solver.add_variables(
                [representative for (_, representative, _) in self._additional_edge_groups],
                name_prefix="edge_used",
                lb=0,
                ub=1,
                var_type="binary",
            )
            
            # Add constraints: edge_used[(u, v)] >= edge_vars[(u, v, i)] for all i
            # This ensures that if any path uses the edge, the binary variable is set to 1
            for (u, v), representative, _ in self._additional_edge_groups:
                for i in range(self.k):
                    self.solver.add_constraint(
                        self._model_additional_edges_used_vars[representative] >= self._model_edge_vars[(u, v, i)],
                        name=f"edge_used_constraint_u={u}_v={v}_i={i}",
                    )

        self.solver.set_objective(
            self.solver.quicksum(
                self._model_edge_errors_vars[representative] * factor if factor != 1 else self._model_edge_errors_vars[representative]
                for (_, _, factor, representative) in self._edge_error_groups)
            + self.additional_edges_lambda
            * self.solver.quicksum(
                    self._model_additional_edges_used_vars[representative] * count if count != 1 else self._model_additional_edges_used_vars[representative]
                    for (_, representative, count) in self._additional_edge_groups
            ), 
            sense="minimize"
        )

    def _encode_cover_every_edge_constraints(self):
        """
        Adds constraints to ensure that every edge (not in edges_to_ignore, and not in additional_edges) is covered by at least one path.
        """
        for u, v in self.G_model.edges():
            # The edge of the model graph must be covered if some edge of self.G attached to it must be covered
            if all(edge in self.edges_to_ignore or edge in self.additional_edges for edge in self.contraction.get_terms((u, v))):
                continue
            
            # At least one path must cover this edge
            self.solver.add_constraint(
                self.solver.quicksum(
                    self._model_edge_vars[(u, v, i)] for i in range(self.k)
                ) >= 1,
                name=f"cover_edge_u={u}_v={v}",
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
        for path, weight, internal_path in zip(solution["paths"], solution["weights"], internal_paths):
            if len(internal_path) > 1:
                non_empty_paths.append(path)
                non_empty_weights.append(weight)

        solution_copy["paths"] = non_empty_paths
        if "_paths_internal" in solution_copy:
            solution_copy["_paths_internal"] = [path for path in internal_paths if len(path) > 1]
        solution_copy["weights"] = non_empty_weights
        return solution_copy

    def get_solution(self, remove_empty_paths=True):
        """
        Retrieves the solution for the flow decomposition problem.

        If the solution has already been computed and cached as `self.solution`, it returns the cached solution.
        Otherwise, it checks if the problem has been solved, computes the solution paths, weights, edge errors
        and caches the solution.


        Returns
        -------
        - `solution: dict`
        
            A dictionary containing the solution paths (key `"paths"`) and their corresponding weights (key `"weights"`), and the edge errors (key `"edge_errors"`).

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
        # The error of every edge is the value of the error variable of its group (see _compute_edge_error_groups())
        edge_errors_vars_sol = self.solver.get_values(self._model_edge_errors_vars)
        self.edge_errors_sol = {}
        for (u,v) in self.edge_indexes_basic:
            error = edge_errors_vars_sol[self._edge_error_representative[(u, v)]]
            self.edge_errors_sol[(u,v)] = round(error) if self._integer_edge_errors() else float(error)

        if self.flow_attr_origin == "edge":
            self._solution = {
                "paths": self.get_solution_paths(),
                "weights": self.path_weights_sol,
                "edge_errors": self.edge_errors_sol # This is a dictionary with keys (u,v) and values the error on the edge (u,v)
            }
        elif self.flow_attr_origin == "node":
            self._solution = {
                "_paths_internal": self.get_solution_paths(),
                "paths": self.G_internal.get_condensed_paths(self.get_solution_paths()),
                "weights": self.path_weights_sol,
                "edge_errors": self.edge_errors_sol # This is a dictionary with keys (u,v) and values the error on the edge (u,v)
            }

        return self._remove_empty_paths(self._solution) if remove_empty_paths else self._solution

    def is_valid_solution(self, tolerance=0.001):
        """
        Checks if the solution is valid by comparing the flow from paths with the flow attribute in the graph edges.

        Raises
        ------
        - `Exception`: If the model is not solved.

        Returns
        -------
        - bool: True if the solution is valid, False otherwise.

        Notes
        -------
        - `solve()` must be called before this method.
        - The solution is considered valid if, for every edge that is not ignored, the absolute difference between its flow value and
            the sum of the weights of the paths going through it is at most the error of the edge in the solution (up to `tolerance` times the
            number of these paths), if the subpath constraints are covered, and if the objective value equals the one of the solver.
        """

        if self._solution is None:
            self.get_solution()

        solution_paths = self._solution.get("_paths_internal", self._solution["paths"])
        solution_weights = self._solution["weights"]
        solution_errors = self._solution["edge_errors"]
        solution_paths_of_edges = [
            [(path[i], path[i + 1]) for i in range(len(path) - 1)]
            for path in solution_paths
        ]

        weight_from_paths = {(u, v): 0 for (u, v) in self.G.edges()}
        num_paths_on_edges = {e: 0 for e in self.G.edges()}
        for weight, path in zip(solution_weights, solution_paths_of_edges):
            for e in path:
                weight_from_paths[e] += weight
                num_paths_on_edges[e] += 1

        for u, v, data in self.G.edges(data=True):
            if self.flow_attr in data and (u,v) not in self.edges_to_ignore and (u, v) not in self.additional_edges:
                if (
                    abs(data[self.flow_attr] - weight_from_paths[(u, v)])
                    > tolerance * max(1,num_paths_on_edges[(u, v)]) + solution_errors[(u, v)]
                ):
                    utils.logger.debug(
                        f"{__name__}: Invalid solution for edge ({u}, {v}): "
                        f"flow value {data[self.flow_attr]} != weight from paths {weight_from_paths[(u, v)]} "
                        f"+ error {solution_errors[(u, v)]} (tolerance: {tolerance * max(1,num_paths_on_edges[(u, v)])})"
                    )
                    return False

        # Every subpath constraint must be covered by a path of weight at least subpath_constraints_min_weight
        if not self._verify_subpath_constraints_min_weight(solution_paths, solution_weights, self.weight_type, tolerance):
            return False

        # Compute expected tolerance accounting for additional edges term
        obj_tolerance = tolerance * self.original_k
        if self.additional_edges_lambda > 0 and len(self.additional_edges) > 0:
            # Add tolerance for the additional edges penalty term
            obj_tolerance += self.additional_edges_lambda * len(self.additional_edges) * tolerance
        
        if abs(self.get_objective_value() - self.solver.get_objective_value()) > obj_tolerance:
            utils.logger.debug(
                f"{__name__}: Invalid solution: objective value {self.get_objective_value()} != solver objective value {self.solver.get_objective_value()} (tolerance: {obj_tolerance})"
            )
            return False

        return True

    def get_objective_value(self):

        self.check_is_solved()

        # sum of scaled edge errors
        edge_errors = self.get_solution()["edge_errors"]
        edge_errors_obj = sum(
            edge_errors[(u, v)] * self.edge_error_scaling.get((u, v), 1)
            for (u, v) in self.edge_indexes_basic
        )

        additional_edges_obj = 0
        if self.additional_edges_lambda > 0 and len(self.additional_edges) > 0:
            additional_edges_used_sol = self.solver.get_values(self._model_additional_edges_used_vars)
            additional_edges_obj = self.additional_edges_lambda * sum(
                additional_edges_used_sol[self._additional_edge_representative[(u, v)]]
                for (u, v) in self.additional_edges
            )

        return edge_errors_obj + additional_edges_obj
    
    def get_lowerbound_k(self):
        """
        A lower bound on the number of paths of a feasible solution, computed once and cached. With `cover_every_edge`,
        every non-ignored, non-additional edge (zero-flow ones included) must be covered, so this is the width of these
        edges (with the subpath constraints); otherwise 1. Used by [NumPathsOptimization](numpathsoptimization.md) to
        start its loop over k at a feasible k.
        """
        if not getattr(self, "cover_every_edge", False):
            return 1
        if self._lowerbound_k is None:
            self._lowerbound_k = max(1, self.G.get_width(
                edges_to_ignore=list(set(self.edges_to_ignore) | set(self.additional_edges)),
                # (the input subpath constraints: safe lists appended as constraints are on the model graph)
                subpath_constraints=self.subpath_constraints[:getattr(self, "num_input_subpath_constraints", len(self.subpath_constraints))] or None,
                subpath_constraints_coverage=self.subpath_constraints_coverage,
                subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
                length_attr=self.length_attr,
                solver_options=getattr(self, "solver_options", None),
                # a lower bound is enough here (E57)
                on_failure="lower_bound",
            ))
        return self._lowerbound_k

    def _product_flow_conservation_default(self) -> tuple:
        # The exact-flow gate (see utils/exactflow.py): on a flow, without subpath constraints, the LP bound of the
        # product flow conservation is 0, so it is off
        on, reason = super()._product_flow_conservation_default()
        if on and exactflow.pfc_gate_turns_off(self):
            return False, f"{type(self).__name__}: off by exact_flow_pfc_gate (the flow values are a flow, no subpath constraints)"
        return on, reason

    def solve(self) -> bool:
        """
        Solves the model (see [AbstractPathModelDAG.solve](abstract-path-model.md)).
        """
        # Before the first solve, if the optimization option "optimize_with_heuristic_mip_start" is true (default: only in the
        # mode "extended", with subpath constraints), the best solution of the heuristics of the objective-bound trusted edges
        # (see utils/objectivebound.py; greedy paths repaired to cover the constraints, with re-fitted weights) is passed to
        # the solver as a MIP start (padded with paths of weight 0). This does not change the optimum. The outcome is in
        # solve_statistics["heuristic_mip_start"].
        # Proven infeasible by a small-k loss dynamic program (see utils/smallklossdispatch.py): no (M)ILP to solve
        if getattr(self, "_smallk_loss_infeasible", False):
            return False
        if getattr(self, "_loss_local_search_deferred", False):
            return self._solve_loss_local_search_deferred()
        if getattr(self, "_given_weights_safety_deferred", False):
            return self._solve_given_weights_safety_deferred()
        self._set_heuristic_mip_start()
        return super().solve()

    def _given_weights_safety_deferral_default(self) -> float:
        if self._flow_trust_is_on():
            return super()._given_weights_safety_deferral_default()
        # With Gurobi only (with HiGHS the deferral lost an instance in the development benchmarks)
        if self.solver_options.get("external_solver", sw.SolverWrapper.external_solver) == "gurobi":
            return kLeastAbsErrors.given_weights_safety_deferral_time_gurobi
        return 0

    def _given_weights_safety_instance(self):
        """
        The instance of the given-weights safety (see `flowpaths/utils/givenweightssafety.py`, kind `"lae"`): the terms
        $(f_e, c_e)$ of the edges attached to every model edge, and the upper bound U of the objective-bound heuristics
        (shared with the trusted edges T(U)), with its heuristic solution.
        """
        from flowpaths.utils import givenweightssafety as gws
        U = self.solve_statistics.get("objective_upper_bound")
        if U is None:
            return "no objective upper bound (see optimize_with_objective_bound_trusted_edges)"
        terms = gws.model_terms(self, lambda e: (self.G.edges[e][self.flow_attr], self.edge_error_scaling.get(e, 1)))
        constraints = gws.model_subpath_constraints(self)
        penalties = gws.model_penalties(self)
        integral = all(c == 1 and gws.is_integral(f) for ts in terms.values() for (f, c) in ts) \
            and all(gws.is_integral(p) for p in penalties.values())
        return dict(
            kind="lae", terms=terms, t=gws.weight_bound(self.max_flow_value, self, constraints), U=U,
            heuristic=gws.objective_bound_heuristic(self, U), penalties=penalties, subpath_constraints=constraints,
            min_weight=self._get_subpath_constraints_min_weight(int), objective_integral=integral,
            weight_ub=self._objective_bound_weight_ub(),
            cover_edges={edge for edge, ts in terms.items() if any(f > 0 for (f, _) in ts)},
        )

    def _set_heuristic_mip_start(self):
        if getattr(self, "_heuristic_mip_start_done", True):
            return
        self._heuristic_mip_start_done = True
        if not self.optimize_with_heuristic_mip_start or self.is_solved() or self.solution_weights_superset is not None:
            return
        solution = getattr(self, "_objective_bound_heuristic_solution", None)
        weights = getattr(self, "_objective_bound_heuristic_weights", None)
        if solution is None or not weights:
            self.solve_statistics["heuristic_mip_start"] = "no heuristic solution"
            return
        value, walks = solution
        try:
            ok = warmstart.set_mip_start_from_smaller_solution(self, [list(w) for w in walks], list(weights))
        except Exception as e:  # a heuristic only
            utils.logger.warning(f"{__name__}: the heuristic MIP start failed: {e}")
            self.solve_statistics["heuristic_mip_start"] = f"error: {type(e).__name__}"
            return
        self.solve_statistics["heuristic_mip_start"] = "set" if ok else "not set (layer fixings, or more than k paths)"
        self.solve_statistics["heuristic_mip_start_objective"] = value
        if ok:
            self.solve_statistics["optimizations_applied"].add("optimize_with_heuristic_mip_start")

    # Hooks of the zero-error certificate (see utils/exactflow.py)
    def _exact_flow_weight_ub(self) -> float:
        return self._get_path_weights_ub(max_flow_value=self.max_flow_value, weight_type=self.weight_type, default_ub=self.w_max)

    def _install_exact_flow_certificate(self, paths: list, weights: list, errors: dict):
        """
        The solution `paths` (k paths of `self.G`) with `weights` and the edge `errors` becomes the solution of the
        model, without an (M)ILP. The variables are dicts of their values, read by `exactflow.CertifiedSolver.get_values()`.
        """
        self.external_solution_paths = [list(p) for p in paths]
        self.path_weights_vars = {i: w for i, w in enumerate(weights)}
        self.edge_indexes_basic = [(u, v) for (u, v) in self.G.edges() if (u, v) not in self.edges_to_ignore and (u, v) not in self.additional_edges]
        self._compute_edge_error_groups()
        self._model_edge_errors_vars = {representative: errors.get(representative, 0) for (_, _, _, representative) in self._edge_error_groups}
        self._compute_additional_edge_groups()
        self._model_additional_edges_used_vars = {representative: 0 for (_, representative, _) in self._additional_edge_groups}
        objective = sum(self.edge_error_scaling.get(e, 1) * errors.get(e, 0) for e in self.edge_indexes_basic)
        exactflow.install_solver(self, objective)

    # Hooks of ObjectiveBoundPathsMixin (see utils/objectivebound.py): the bounds of the variables, as in
    # _encode_leastabserrors_decomposition()
    def _objective_bound_weight_ub(self) -> float:
        return self._get_path_weights_ub(max_flow_value=self.max_flow_value, weight_type=self.weight_type, default_ub=self.w_max)

    def _objective_bound_product_ub(self, edge) -> float:
        return self._objective_bound_weight_ub()

    def _objective_bound_error_ub(self, edge) -> float:
        # The bound of the error variables (see _encode_leastabserrors_decomposition()), with or without tight bounds
        flow_value = self.G.edges[edge][self.flow_attr]
        return max(flow_value, self.k * self._objective_bound_weight_ub() - flow_value)

    def _integer_edge_errors(self) -> bool:
        """
        Whether the edge error variables are integer: with int weights and an integral flow value on every edge with
        an error term, the errors |f - explained flow| are integral, so integer error variables are exact (and the
        model is the same as before). With a fractional flow value they would round the error up (a wrong optimum),
        and make the model infeasible when an error bound max(f, k*W - f) is below 1; then they are continuous.
        """
        if self.weight_type != int:
            return False
        if getattr(self, "_integer_edge_errors_value", None) is None:
            # (CP-SAT has no tolerance that would hide a difference)
            margin = 0 if cpsatbackend.is_cpsat(self.solver_options) else 1e-9
            self._integer_edge_errors_value = all(
                abs(f - round(f)) <= margin
                for (u, v, f) in self.G.edges(data=self.flow_attr)
                if (u, v) not in self.edges_to_ignore and (u, v) not in self.additional_edges and f is not None)
        return self._integer_edge_errors_value

    def _objective_bound_edge_error(self, edge, flow_value: float, explained_flow: float) -> float:
        # With integer error variables (int weights and integral flow values, see _integer_edge_errors()) the error of
        # the model is the absolute error (integral; rounded up against numerical noise)
        error = abs(flow_value - explained_flow)
        if self._integer_edge_errors():
            return math.ceil(error - 1e-9)
        return error

    def _objective_bound_solution_walks_and_weights(self):
        self.get_solution(remove_empty_paths=False)
        return self.get_solution_paths(), list(self.path_weights_sol)

    def _objective_bound_depth_gate_applies(self) -> bool:
        return True

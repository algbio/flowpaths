import math
import networkx as nx
import flowpaths.stdigraph as stdigraph
import flowpaths.abstractwalkmodeldigraph as walkmodel
from flowpaths.utils import weighttype
from flowpaths.utils import cpsatbackend
import flowpaths.utils as utils
from flowpaths.utils import nativenumbers
import flowpaths.utils.leastsquares as lsutils
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import solverwrapper as sw
from flowpaths.utils import conditionalanchors
from flowpaths.utils import objectivebound
from flowpaths.utils import optimizationmode
import copy
import numpy as np
import time

class kLeastSquaresCycles(objectivebound.LeastSquaresObjectiveBoundTrustedEdgesMixin, objectivebound.ObjectiveBoundWalksMixin, walkmodel.AbstractWalkModelDiGraph):
    # optimize_with_product_flow_conservation is on unless given (see flowpaths/utils/productflowconservation.py):
    # its rows make the explained flow of the LP relaxation a flow
    product_flow_conservation_default = True

    # The local search for the upper bound (see flowpaths/utils/walklocalsearch.py)
    # The solvers with which optimize_with_conditional_anchors is on in the mode "extended" (see flowpaths/utils/conditionalanchors.py)
    conditional_anchors_default_solvers = ("cpsat", "gurobi")
    supports_loss_local_search = True
    loss_local_search_squared = True
    optimize_with_loss_local_search = True
    loss_local_search_refutation_solvers = ("cpsat", "gurobi")
    # Off in the mode "auto" with CP-SAT and Gurobi (see flowpaths/utils/optimizationmode.py)
    options_only_in_extended_mode = ("optimize_with_loss_local_search", "optimize_with_conditional_anchors")

    # The final breakpoints depend on the upper bound of the objective value (see _get_explained_flow_upper_values()). With the
    # larger residual ranges before, the tangents are at most the final ones in the final ranges, so the flow trust is valid for the
    # upper bound U of the squares, but not for the cost of a solution with these tangents
    flow_trust_tangents_are_final = False

    # The solver chosen by external_solver="auto" for integer weights (see flowpaths/utils/leastsquares.py)
    automatic_solver = "cpsat"
    # The type that weight_type="auto" means if all input values are integers: int, or float (then "auto" always means
    # float). See flowpaths/utils/weighttype.py.
    auto_weight_type_on_integer_data = int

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
        error_scaling: dict = {},
        additional_starts: list = [],
        additional_ends: list = [],
        additional_edges: list = [],
        additional_edges_lambda: float | None = None,
        optimization_options: dict = None,
        solver_options: dict = {},
        trusted_edges_for_safety: list = None,
        trusted_edges_for_safety_percentile: float = None,
        exact: bool | None = None,
        least_squares_breakpoints=None,
        objective_upper_bound: float | None = None,
    ):
        """
        This class implements the k-Least Squares problem on general directed graphs, possibly with cycles, namely it looks for a decomposition
        of a weighted graph into $k$ weighted walks, minimizing the sum of the squared errors on the edges. The error on an edge
        is defined as the difference between the weight of the edge and the sum of the weights of
        the walks that go through it (counted with multiplicity).

        The objective is quadratic. With Gurobi (`solver_options={"external_solver": "gurobi"}`) the model is solved
        exactly, as a mixed-integer quadratic program (MIQP), and also with CP-SAT, the default solver for integer weights and
        integer flow values. HiGHS (the default solver for real weights) cannot solve MIQPs, so with HiGHS
        the model minimizes a piecewise-linear convex *outer approximation* of the squares (see `least_squares_breakpoints`
        below, and [the documentation](k-least-squares.md#3-solving-with-highs-piecewise-linear-outer-approximation)).
        In this case `solve_statistics["approximate"]` is `True`, and `get_objective_value()` returns the true
        least-squares objective of the returned solution, computed exactly.

        Parameters
        ----------
        - `G: nx.DiGraph`

            The input directed graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html), which can have cycles.

        - `flow_attr: str`

            The attribute name from where to get the flow values on the edges.

        - `k: int`

            The number of walks to decompose in.

            !!! note "Unknown $k$"
                If you do not have a good guess for $k$, you can pass `k=None` and the model will set $k$ to the condensation width of the graph (i.e. the minimum number of $s$-$t$ walks needed to cover all the edges of the graph, except those in `edges_to_ignore`).

        - `flow_attr_origin: str`, optional

            The origin of the flow attribute. Default is `"edge"`. Options:

            - `"edge"`: the flow attribute is assumed to be on the edges of the graph.
            - `"node"`: the flow attribute is assumed to be on the nodes of the graph. See [the documentation](node-expanded-digraph.md) on how node-weighted graphs are handled.

        - `weight_type : type | str`, optional

            The type of the weights: `int`, `float`, or `"auto"` (the default), which means `float` in this model, also if
            all input values are integers: integer weights are slower here, and can increase the minimum error. See
            [weight type](weight-type.md).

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
            Default is an empty list. Ignored edges/nodes contribute no term to the objective. See [ignoring edges documentation](ignoring-edges.md)

        - `error_scaling: dict`, optional

            Dictionary `edge: factor` (or `node: factor`, if `flow_attr_origin` is `"node"`)) storing the error scale factor $c_e$ (in [0,1]) of every edge,
            which multiplies the squared error of the edge/node in the objective.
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

        - `trusted_edges_for_safety: list`, optional

            List of edges that are trusted to appear in an optimal solution. Default is `None`.
            If set, the model can apply the safety optimizations for these edges, so it can be significantly faster.
            See [optimizations documentation](solver-options-optimizations.md#2-optimizations)

        - `trusted_edges_for_safety_percentile: float`, optional

            If set to a value different than `None`, this will be used to select edges to trust for safety (i.e. they are guaranteed to appear in any optimal solution).
            Edges whose weight (`flow_attr`) is greater than or equal to the percentile value will be trusted for safety. Default is `None`. This is ignored if `trusted_edges_for_safety` is set.

        - `exact: bool | None`, optional

            Whether to solve the exact quadratic model. Default is `None`. Options:

            - `None`: exact with Gurobi (MIQP) and CP-SAT, piecewise-linear approximation with HiGHS. If no solver is given: CP-SAT with
              `weight_type=int` and integer flow values, HiGHS otherwise (also if `least_squares_breakpoints` are given).
            - `True`: exact. With integer weights and flow values, CP-SAT is used if no solver is given. Real weights need Gurobi.
              Raises `ValueError` with HiGHS.
            - `False`: piecewise-linear approximation, also with Gurobi (not with CP-SAT).

        - `least_squares_breakpoints`, optional

            The breakpoints (values of the residual $d_e = f_e - \\phi_e$) at which the piecewise-linear approximation places
            the tangent lines of $d_e^2$. Used only when the model is not exact. See [kLeastSquares](k-least-squares.md) for the options
            (`None` / `"geometric"` (default), a ratio $r > 1$, `"integer"`, a list of residuals, or a dict `edge: spec` (or `node: spec`)).

        - `objective_upper_bound: float`, optional

            An upper bound $U \\geq OPT$ on the optimal objective value (for example, the objective value of any feasible solution).
            Default is `None`. If set, every non-ignored edge $e$ with $c_e f_e^2 > U$ is added to the trusted edges for safety
            (leaving it uncovered costs $c_e f_e^2 > U \\geq OPT$), and the residual of every edge is bounded by $|d_e| \\leq \\sqrt{U / c_e}$.
            If $U < OPT$, the model can become infeasible or return a non-optimal solution.
            The model also computes such bounds itself, with heuristics (option `optimize_with_objective_bound_trusted_edges`,
            see the [optimizations documentation](solver-options-optimizations.md#2-optimizations)): the smallest one trusts the
            edges, and, for the exact model only, also bounds the residuals (the piecewise-linear approximation keeps its
            breakpoints).

        Raises
        ------
        - `ValueError`

            - If `weight_type` is not `int`, `float` or `"auto"`.
            - If the edge error scaling factor is not in [0,1].
            - If the flow attribute `flow_attr` is not specified in some edge.
            - If the graph contains edges with negative flow values.
            - ValueError: If `flow_attr_origin` is not "node" or "edge".
            - If `exact=True` and the solver is HiGHS.
            - If `least_squares_breakpoints` or `objective_upper_bound` are invalid.
        """

        # The arguments, to rebuild the model with a better upper bound (see solve())
        self._init_kwargs = {key: value for key, value in locals().items() if key not in ("self", "__class__")}

        # Least-squares specific options
        solver_options = lsutils.choose_solver(self, exact, weight_type, solver_options)
        self.exact = lsutils.resolve_exact(exact, solver_options, __name__)
        lsutils.check_breakpoints_spec(least_squares_breakpoints, __name__)
        if least_squares_breakpoints is not None and self.exact:
            utils.logger.warning(f"{__name__}: least_squares_breakpoints is ignored, because the model is exact (exact={exact})")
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

            error_scaling_internal = {self.G_internal.get_expanded_edge(node): nativenumbers.native_scalar(error_scaling[node]) for node in error_scaling}
            if isinstance(least_squares_breakpoints, dict):
                least_squares_breakpoints_internal = {self.G_internal.get_expanded_edge(node): spec for node, spec in least_squares_breakpoints.items()}
            else:
                least_squares_breakpoints_internal = least_squares_breakpoints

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
            error_scaling_internal = nativenumbers.native_dict(error_scaling)
            least_squares_breakpoints_internal = least_squares_breakpoints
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
        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)
        self.trusted_edges_for_safety = set(trusted_edges_for_safety_internal)
        self.additional_edges = additional_edges_internal
        self.least_squares_breakpoints = least_squares_breakpoints_internal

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

        weight_type, self.weight_type_reason = weighttype.resolve_weight_type(
            weight_type, self.G, flow_attr, self.edges_to_ignore, min_weight=subset_constraints_min_weight,
            model=self)
        if weight_type not in [int, float]:
            utils.logger.error(f"{__name__}: weight_type must be either int or float, not {weight_type}")
            raise ValueError(f"weight_type must be either int or float, not {weight_type}")
        solver_options, self.exact = lsutils.choose_solver_for_integer_weights(
            self, exact, least_squares_breakpoints, weight_type, solver_options,
            {(u, v): f for (u, v, f) in self.G.edges(data=self.flow_attr) if (u, v) not in self.edges_to_ignore and (u, v) not in self.additional_edges},
            k, [subset_constraints_coverage, subset_constraints_min_weight, additional_edges_lambda, *self.edge_error_scaling.values()])
        cpsatbackend.check_weight_type(weight_type, solver_options, type(self).__name__)
        cpsatbackend.check_integer_flows(
            {(u, v): f for (u, v, f) in self.G.edges(data=self.flow_attr)
             if (u, v) not in self.edges_to_ignore and (u, v) not in self.additional_edges},
            solver_options, type(self).__name__)
        self.weight_type = weight_type

        self.k = k
        # If k is not specified, we set k to the edge width of the graph
        if self.k is None:
            # (zero-flow edges, such as the additional edges, need not be covered by any walk)
            utils.logger.debug(f"{__name__}: k is None; computing k as graph width with current constraints and ignored/additional/zero-flow edges")
            self.k = max(1, self.G.get_width(
                edges_to_ignore=list(set(self.edges_to_ignore).union(self.additional_edges).union(self.G.get_zero_flow_edges(self.flow_attr))),
                subset_constraints=self.subset_constraints if len(self.subset_constraints) > 0 else None,
                subset_constraints_coverage=subset_constraints_coverage,
                solver_options=solver_options,
            ))
        # We copy the dict, since we add entries to it below
        self.optimization_options = optimizationmode.apply_mode(
            optimization_options, solver_options, type(self).options_only_in_extended_mode)

        self.subset_constraints_coverage = subset_constraints_coverage

        # The maximum flow value of a non-ignored edge (it is -inf if all edges are ignored)
        self.max_flow_value = max(0.0, float(
            self.G.get_max_flow_value_and_check_non_negative_flow(
                flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore
            )
        ))
        # Upper bound on the walk weights (as in kLeastSquares, the max flow value W suffices, not k * W): if a walk has
        # weight w > W, then every non-ignored edge e that it traverses m >= 1 times has explained flow >= m * w > W >= f_e,
        # i.e. a negative residual. Lowering w to W (ceil(W) for integer weights; at least the required weight below) keeps
        # the explained flow of these edges >= m * W >= f_e, so it does not increase the absolute value of any residual,
        # and changes neither the walks (multiplicities, subset constraints, additional edges) nor the other terms: some
        # optimal solution has all weights <= w_max. This bounds weights only: the products (walk weight) x (edge
        # multiplicity) can be larger (see _encode_leastsquares_decomposition).
        self.w_max = math.ceil(self.max_flow_value) if self.weight_type is int else self.max_flow_value
        # A walk covering a subset constraint has weight at least subset_constraints_min_weight (C4)
        if self.subset_constraints:
            required_weight = subset_constraints_min_weight
            if required_weight is None:
                required_weight = 1 if self.weight_type is int else self.subset_constraints_min_weight_tolerance_factor * (
                    solver_options or {}).get("tolerance", sw.SolverWrapper.tolerance)
            self.w_max = max(self.w_max, math.ceil(required_weight) if self.weight_type is int else required_weight)
        # Upper bound on the explained flow phi_e (sum of the products above, over all walks)
        self.phi_max = self.k * self.w_max

        self._model_pi_vars = {}
        self.path_weights_vars = {}
        self._model_residual_vars = {}
        self._model_squared_residual_vars = {}
        self._model_additional_edges_used_vars = {}

        self.path_weights_sol = None
        self.edge_errors_sol = None
        self._solution = None
        self._lowerbound_k = None

        self.solve_statistics = weighttype.model_statistics(self)
        self.solve_statistics["optimization_mode"] = optimizationmode.effective_mode(self.optimization_options, solver_options)
        self.solve_statistics["approximate"] = not self.exact
        self.solve_statistics["least_squares_method"] = ("integer_squares" if cpsatbackend.is_cpsat(solver_options) else "miqp") if self.exact else "pwl"
        self.solve_time_start = time.perf_counter()

        # The edges contributing to the objective
        self.edge_indexes_basic = [(u,v) for (u,v) in self.G.edges() if (u,v) not in self.edges_to_ignore and (u,v) not in self.additional_edges]

        # If we get subset constraints, and the coverage fraction is 1
        # then we know their edges must appear in the solution, so we add their edges to the trusted edges for safety
        self.optimization_options["trusted_edges_for_safety"] = self.trusted_edges_for_safety or set()
        if self.subset_constraints is not None:
            if self.subset_constraints_coverage == 1.0:
                for constraint in self.subset_constraints:
                    self.optimization_options["trusted_edges_for_safety"].update(constraint)
        # If we get an upper bound U on the optimal objective value, then every edge e with c_e * f_e^2 > U
        # must be covered by every optimal solution (leaving it uncovered costs c_e * f_e^2 > U >= OPT)
        self.edges_forced_by_objective_upper_bound = self._get_edges_forced_by_objective_upper_bound()
        self.optimization_options["trusted_edges_for_safety"].update(self.edges_forced_by_objective_upper_bound)
        self.optimization_options["trusted_edges_for_safety"].difference_update(self.additional_edges)

        # Whether the solutions are restricted by edges that the user declared as trusted (not only by those of the constraints)
        self._has_user_trusted_edges = len(trusted_edges_for_safety_internal) > 0 or trusted_edges_for_safety_percentile is not None

        # Call the constructor of the parent class AbstractWalkModelDiGraph
        super().__init__(
            G=self.G,
            k=self.k,
            # max_edge_repetition=self.w_max,
            max_edge_repetition_dict=self._get_traversal_limits(solver_options),
            subset_constraints=self.subset_constraints,
            subset_constraints_coverage=self.subset_constraints_coverage,
            subset_constraints_min_weight=subset_constraints_min_weight,
            optimization_options=self.optimization_options,
            solver_options=solver_options,
            solve_statistics=self.solve_statistics
        )

        # Adds to the trusted edges those forced by the objective upper bounds of the heuristics; for the exact model it also
        # bounds the residuals (see utils/objectivebound.py). Before the safety optimizations and the residuals are encoded
        # (bounds of the explained flows without an upper bound on the objective value, for the residual ranges until the final ones)
        self._explained_flow_upper_values = {}
        self._set_explained_flow_limits()
        self._apply_least_squares_objective_bound()
        # An upper bound on the objective value also bounds the explained flows, and so the traversals
        self._explained_flow_upper_values = self._get_explained_flow_upper_values()
        if len(self._explained_flow_upper_values) > 0:
            self._set_edge_upper_bounds(self._get_traversal_limits(solver_options, self._explained_flow_upper_values))
        self._apply_flow_interval_multiplicities()
        self._init_loss_local_search()

        # This method is called from the super class AbstractWalkModelDiGraph
        self.create_solver_and_walks()

        # This method is called from the current class
        self._encode_leastsquares_decomposition()

        # This method is called from the current class to add the objective function
        self._encode_objective()

        utils.logger.info(f"{__name__}: initialized with graph id = {utils.fpid(G)}, k = {self.k}")

    def _get_traversal_limits(self, solver_options: dict, upper_values: dict = None) -> dict:
        """
        The upper bounds on the number of times a walk traverses each edge: some optimal solution satisfies them. They
        are those of `kLeastAbsErrorsCycles`, since the cost of an edge increases with its absolute error. (Also the
        piecewise-linear cost: it is convex with minimum at 0, and a removed traversal does not change the sign of the
        residual, see `flowpaths/utils/walkmultiplicity.py`.)
        """
        return self.get_error_model_traversal_limits(
            self.G, {(u, v): self.G[u][v][self.flow_attr] for (u, v) in self.edge_indexes_basic},
            weight_type=self.weight_type, flow_attr=self.flow_attr,
            ignored_edges=self.edges_to_ignore, upper_values=upper_values,
            min_weight=self.get_walk_multiplicity_min_weight(
                self.G, self.flow_attr, self.edges_to_ignore, self.optimization_options, solver_options))

    def _get_explained_flow_upper_values(self) -> dict:
        """
        If U = `objective_upper_bound` is set (exact model only), then the explained flow of an edge of flow value f and
        error scaling c is at most f + sqrt(U / c) in every optimal solution. Not used if the user passed trusted edges:
        they are not checked, and could exclude all the solutions of value at most U.
        """
        if not self.exact or self.objective_upper_bound is None or self._has_user_trusted_edges:
            return {}
        upper_bound = lsutils.objective_upper_bound_with_slack(self.objective_upper_bound)
        return {(u, v): self.G[u][v][self.flow_attr] + math.sqrt(upper_bound / self.edge_error_scaling.get((u, v), 1)) for (u, v) in self.edge_indexes_basic}

    def _get_edges_forced_by_objective_upper_bound(self) -> set:
        """
        Returns the set of non-ignored edges e with c_e * f_e^2 > U, where U = `objective_upper_bound`.
        Every optimal solution covers such an edge e, since leaving it uncovered makes its residual equal to f_e,
        and thus the objective at least c_e * f_e^2 > U >= OPT.
        """
        forced_edges = set()
        if self.objective_upper_bound is None:
            return forced_edges

        upper_bound = lsutils.objective_upper_bound_with_slack(self.objective_upper_bound)
        for (u, v) in self.edge_indexes_basic:
            f_u_v = self.G[u][v][self.flow_attr]
            if self.edge_error_scaling.get((u, v), 1) * f_u_v * f_u_v > upper_bound:
                forced_edges.add((u, v))

        self.solve_statistics["objective_upper_bound_trusted_edges"] = len(forced_edges)
        utils.logger.info(f"{__name__}: objective_upper_bound = {self.objective_upper_bound} forces {len(forced_edges)} edges to be covered; adding them to the trusted edges for safety")
        return forced_edges

    def _get_residual_range(self, u, v) -> tuple:
        """
        Returns the range [lo, hi] of the residual d = f_e - phi_e of edge e = (u,v), where 0 <= phi_e <= phi_max.
        If `objective_upper_bound` = U is set, then additionally |d| <= sqrt(U / c_e) in every optimal solution.
        """
        f_u_v = self.G[u][v][self.flow_attr]
        lo, hi = f_u_v - self._explained_flow_ubs[(u, v)], f_u_v
        if self.objective_upper_bound is not None:
            radius = math.sqrt(lsutils.objective_upper_bound_with_slack(self.objective_upper_bound) / self.edge_error_scaling.get((u, v), 1))
            lo, hi = max(lo, -radius), min(hi, radius)
            if lo > hi:
                utils.logger.error(f"{__name__}: objective_upper_bound = {self.objective_upper_bound} is smaller than the minimum error of edge ({u},{v})")
                raise ValueError(f"objective_upper_bound = {self.objective_upper_bound} is smaller than the minimum possible error of edge ({u},{v}), so it is smaller than the optimum.")
        return lo, hi

    def _get_residual_breakpoints(self, u, v, residual_range) -> list:
        """The breakpoints of the piecewise-linear approximation of the square of the residual of edge (u, v)."""
        spec = self.least_squares_breakpoints
        if isinstance(spec, dict):
            spec = spec.get((u, v), None)
        return lsutils.residual_breakpoints(
            flow=self.G[u][v][self.flow_attr],
            lo=residual_range[0],
            hi=residual_range[1],
            spec=spec,
            min_step=lsutils.geometric_min_step(self.weight_type, self.max_flow_value),
            integer_lattice=self.weight_type == int,
            caller=__name__,
        )

    def _set_explained_flow_limits(self) -> dict:
        products, self._explained_flow_ubs = self._get_product_limits(
            self.w_max, integer=self.weight_type == int, upper=self._explained_flow_upper_values,
            critical_flow={(u, v): self.G[u][v][self.flow_attr] + self.w_max for (u, v) in self.edge_indexes_basic})
        return products

    def _encode_leastsquares_decomposition(self):

        # pi vars: (walk weight) x (multiplicity of e). Some optimal solution satisfies the bounds on these products and on
        # their sums (the explained flows phi_e): see utils/walkmultiplicity.py
        product_ubs = self._set_explained_flow_limits()
        self.phi_max = max((self._explained_flow_ubs[edge] for edge in self.edge_indexes_basic), default=0)
        self._model_pi_vars = self.solver.add_variables(
            [(u, v, i) for (u, v) in self.edge_indexes_basic for i in range(self.k)],
            name_prefix="pi",
            lb=0,
            ub={(u, v, i): self._flow_interval_bound((u, v), product_ubs[(u, v)])
                for (u, v) in self.edge_indexes_basic for i in range(self.k)},
            var_type="integer" if self.weight_type == int else "continuous",
        )
        self.path_weights_vars = self.solver.add_variables(
            self.path_indexes,
            name_prefix="weights",
            lb=0,
            ub=self.w_max,
            var_type="integer" if self.weight_type == int else "continuous",
        )

        # A walk covering a subset constraint must have weight at least subset_constraints_min_weight
        self._encode_subset_constraints_min_weight(self.weight_type, path_weights_vars=self.path_weights_vars)
        conditionalanchors.apply(self)

        for (u, v) in self.edge_indexes_basic:

            # We encode that edge_vars[(u,v,i)] * self.path_weights_vars[(i)] = self._model_pi_vars[(u,v,i)],
            # assuming self.w_max is a bound for self.path_weights_vars[(i)]
            for i in range(self.k):
                self._encode_weight_product(
                    u, v, i,
                    product_var=self._model_pi_vars[(u, v, i)],
                    weight_var=self.path_weights_vars[(i)],
                    weight_ub=self.w_max,
                    name=f"u={u}_v={v}_i={i}_10",
                    product_ub=product_ubs[(u, v)],
                    integer_ub=self.edge_upper_bounds[(u, v)],
                )

        # Encoding the residual on the edge (u, v) as the difference between
        # the flow value of the edge and the sum of the weights of the walks that go through it (pi variables)
        residual_ranges = {(u, v): self._get_residual_range(u, v) for (u, v) in self.edge_indexes_basic}
        self._model_residual_vars = self.solver.add_variables(
            self.edge_indexes_basic,
            name_prefix="res",
            lb={edge: self._flow_interval_residual_range(edge, residual_ranges[edge])[0] for edge in self.edge_indexes_basic},
            ub={edge: self._flow_interval_residual_range(edge, residual_ranges[edge])[1] for edge in self.edge_indexes_basic},
            var_type="integer" if cpsatbackend.is_cpsat(self.solver_options) else "continuous",
        )
        for (u, v) in self.edge_indexes_basic:
            self.solver.add_constraint(
                self._model_residual_vars[(u, v)] + self.solver.quicksum(self._model_pi_vars[(u, v, i)] for i in range(self.k)) == self.G[u][v][self.flow_attr],
                name=f"res_u={u}_v={v}",
            )

        if self.exact:
            self.solve_statistics["pwl_tangents"] = 0
            if cpsatbackend.is_cpsat(self.solver_options):
                # The residuals are integers: their squares are encoded exactly
                ranges = {edge: (math.ceil(low), math.floor(high)) for edge in self.edge_indexes_basic for low, high in [self._flow_interval_residual_range(edge, residual_ranges[edge])]}
                self._model_squared_residual_vars = self.solver.add_variables(
                    self.edge_indexes_basic, name_prefix="sqres", lb=0, ub={edge: max(low * low, high * high) for edge, (low, high) in ranges.items()}, var_type="integer")
                for edge, (low, high) in ranges.items():
                    self.solver.add_exact_square_constraint(
                        self._model_residual_vars[edge], self._model_squared_residual_vars[edge], low, high, f"square_{edge}")
            return

        # Piecewise-linear outer approximation of the squares. No upper bound on the squared residuals (see
        # kLeastSquares._encode_residuals): it is redundant, and the square of a large residual range
        # can exceed 2^31, where HiGHS 1.15.1 never returns from its root reduced-cost fixing
        self._model_squared_residual_vars = self.solver.add_variables(
            self.edge_indexes_basic,
            name_prefix="sqres",
            lb=0,
            ub=float("inf"),
            var_type="continuous",
        )
        num_tangents = 0
        for (u, v) in self.edge_indexes_basic:
            breakpoints = self._get_residual_breakpoints(u, v, residual_ranges[(u, v)])
            num_tangents += self.solver.add_square_outer_approximation_constraints(
                x=self._model_residual_vars[(u, v)],
                t=self._model_squared_residual_vars[(u, v)],
                breakpoints=breakpoints,
                name_prefix=f"pwl_u={u}_v={v}",
            )
        self.solve_statistics["pwl_tangents"] = num_tangents
        utils.logger.debug(f"{__name__}: added {num_tangents} tangent constraints for the piecewise-linear approximation of {len(self.edge_indexes_basic)} squares")

    def _encode_objective(self):

        self._model_additional_edges_used_vars = {}
        if len(self.additional_edges) > 0:
            self._model_additional_edges_used_vars = self.solver.add_variables(
                self.additional_edges,
                name_prefix="edge_used",
                lb=0,
                ub=1,
                var_type="binary",
            )

            # Link edge usage to integer edge variables in each layer.
            # If any edge_vars[(u,v,i)] > 0, then edge_used[(u,v)] must be 1.
            for (u, v) in self.additional_edges:
                ub_edge = self.edge_upper_bounds[(u, v)]
                for i in range(self.k):
                    self.solver.add_constraint(
                        self._model_edge_vars[(u, v, i)] <= ub_edge * self._model_additional_edges_used_vars[(u, v)],
                        name=f"edge_used_link_u={u}_v={v}_i={i}",
                    )

        if self.exact and not cpsatbackend.is_cpsat(self.solver_options):
            # Quadratic objective (MIQP), supported by Gurobi
            errors_objective = self.solver.quicksum(
                self.edge_error_scaling.get((u, v), 1) * self._model_residual_vars[(u, v)] * self._model_residual_vars[(u, v)]
                for (u, v) in self.edge_indexes_basic)
        else:
            # Piecewise-linear outer approximation of the quadratic objective
            errors_objective = self.solver.quicksum(
                self._model_squared_residual_vars[(u, v)] * self.edge_error_scaling.get((u, v), 1) if self.edge_error_scaling.get((u, v), 1) != 1 else self._model_squared_residual_vars[(u, v)]
                for (u, v) in self.edge_indexes_basic)

        self.solver.set_objective(
            errors_objective
            + self.additional_edges_lambda
            * self.solver.quicksum(
                self._model_additional_edges_used_vars[(u, v)]
                for (u, v) in self.additional_edges
            ),
            sense="minimize"
        )

    def solve(self) -> bool:
        """
        Solves the model (see [AbstractWalkModelDiGraph.solve](abstract-walk-model.md)).

        In addition, it stores in `solve_statistics` the same least-squares statistics as
        [kLeastSquares.solve](k-least-squares.md): `"approximate"`, `"true_objective_value"`,
        `"pwl_objective_value"`, `"pwl_relative_gap"` and `"incumbent_true_objective_value"`.

        With the option `"optimize_with_loss_local_search"`, the model is solved in two parts, with a search for a good solution between them (see
        [Solver options and optimizations](solver-options-optimizations.md), Section 2.5k).
        """
        if self._loss_local_search_deferred:
            return self._solve_loss_local_search_deferred()
        solved = super().solve()
        if solved:
            true_objective_value = self.get_objective_value()
            self.solve_statistics["true_objective_value"] = true_objective_value
            if not self.exact:
                pwl_objective_value = self.solver.get_objective_value()
                self.solve_statistics["pwl_objective_value"] = pwl_objective_value
                self.solve_statistics["pwl_relative_gap"] = (
                    max(0.0, true_objective_value - pwl_objective_value) / true_objective_value
                    if true_objective_value > 0 else 0.0
                )
                utils.logger.info(f"{__name__}: piecewise-linear objective value {pwl_objective_value}, true objective value {true_objective_value}")
        elif self.has_incumbent_solution():
            try:
                self.solve_statistics["incumbent_true_objective_value"] = self._get_least_squares_objective(
                    self.get_incumbent_solution_walks(), self._get_rounded_walk_weights()
                )
            except Exception as e:
                utils.logger.warning(f"{__name__}: could not compute the objective value of the incumbent: {e}")
        return solved

    def _get_rounded_walk_weights(self) -> list:
        """Returns the walk weights of the current solver values (rounded, for integer weights)."""
        weights_sol_dict = self.solver.get_values(self.path_weights_vars)
        return [
            (
                round(weights_sol_dict[i])
                if self.weight_type == int
                else float(weights_sol_dict[i])
            )
            for i in range(self.k)
        ]

    def _get_least_squares_objective(self, walks, weights):
        """
        Returns the least-squares objective value of the given (internal) walks and weights, computed exactly:
        the sum over the non-ignored edges of the error scaling factor times the squared error, plus `additional_edges_lambda`
        times the number of additional edges used by some walk.
        """
        explained_flows = self._get_explained_flows(walks, weights)

        # Sum of scaled squared edge errors
        edge_errors_obj = sum(
            self.edge_error_scaling.get((u, v), 1) * (self.G[u][v][self.flow_attr] - explained_flows[(u, v)]) ** 2
            for (u, v) in self.edge_indexes_basic
        )

        additional_edges_obj = 0
        if self.additional_edges_lambda > 0 and len(self.additional_edges) > 0:
            used_edges = {edge for walk in walks for edge in zip(walk[:-1], walk[1:])}
            additional_edges_obj = self.additional_edges_lambda * len(used_edges & set(self.additional_edges))

        return edge_errors_obj + additional_edges_obj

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
        for walk, weight, internal_walk in zip(solution["walks"], solution["weights"], internal_walks):
            if len(internal_walk) > 1:
                non_empty_walks.append(walk)
                non_empty_weights.append(weight)

        solution_copy["walks"] = non_empty_walks
        if "_walks_internal" in solution_copy:
            solution_copy["_walks_internal"] = [walk for walk in internal_walks if len(walk) > 1]
        solution_copy["weights"] = non_empty_weights
        return solution_copy

    def _get_explained_flows(self, walks, weights) -> dict:
        """
        Returns a dict mapping every edge of the (internal) graph to the sum of the weights of the walks going through it,
        where every walk contributes its weight once for every traversal of the edge.
        """
        explained_flows = {(u, v): 0 for (u, v) in self.G.edges()}
        for walk, weight in zip(walks, weights):
            for edge in zip(walk[:-1], walk[1:]):
                explained_flows[edge] += weight
        return explained_flows

    def get_solution(self, remove_empty_walks=True):
        """
        Retrieves the solution for the k-Least Squares problem.

        If the solution has already been computed and cached as `self.solution`, it returns the cached solution.
        Otherwise, it checks if the problem has been solved, computes the solution walks, weights, errors
        and caches the solution.


        Returns
        -------
        - `solution: dict`

            A dictionary containing the solution walks (key `"walks"`) and their corresponding weights (key `"weights"`),
            and the edge errors (key `"edge_errors"`), which are the absolute values $|f_e - \\phi_e|$
            of the residuals of the non-ignored edges (so the objective is the sum of the scaled squares of these errors).

        Raises
        -------
        - `exception` If model is not solved.
        """

        if self._solution is not None:
            return self._remove_empty_walks(self._solution) if remove_empty_walks else self._solution

        self.check_is_solved()

        self.path_weights_sol = self._get_rounded_walk_weights()

        utils.logger.debug(f"{__name__}: path_weights_sol = {self.path_weights_sol}")

        # The errors are computed exactly from the solution walks and weights
        walks_internal = self.get_solution_walks()
        explained_flows = self._get_explained_flows(walks_internal, self.path_weights_sol)
        self.edge_errors_sol = {}
        for (u, v) in self.edge_indexes_basic:
            error = abs(self.G[u][v][self.flow_attr] - explained_flows[(u, v)])
            self.edge_errors_sol[(u, v)] = round(error) if self.weight_type == int and float(error).is_integer() else float(error)

        if self.flow_attr_origin == "edge":
            self._solution = {
                "walks": walks_internal,
                "weights": self.path_weights_sol,
                "edge_errors": self.edge_errors_sol # This is a dictionary with keys (u,v) and values the error on the edge (u,v)
            }
        elif self.flow_attr_origin == "node":
            self._solution = {
                "_walks_internal": walks_internal,
                "walks": self.G_internal.get_condensed_paths(walks_internal),
                "weights": self.path_weights_sol,
                "edge_errors": self.edge_errors_sol # This is a dictionary with keys (u,v) and values the error on the edge (u,v)
            }

        return self._remove_empty_walks(self._solution) if remove_empty_walks else self._solution

    def is_valid_solution(self, tolerance=0.001):
        """
        Checks if the solution is valid, by comparing the flow from walks with the residuals of the model, and
        the objective value of the solution with the one of the solver.

        Raises
        ------
        - ValueError: If the solution is not available (i.e., self.solution is None).

        Returns
        -------
        - bool: True if the solution is valid, False otherwise.

        Notes
        -------
        - `get_solution()` must be called before this method.
        - The solution is considered valid if, for every non-ignored edge, the flow value of the edge minus the flow from walks
            equals (up to `tolerance * num_edge_walks_on_edges[(u, v)]`) the residual value in the solver, and
            if the exact objective value of the solution equals the solver objective value (for the exact model), or
            is at least the solver objective value (for the piecewise-linear approximation, which under-estimates the squares),
            up to a relative `tolerance`.
        """

        if self._solution is None:
            self.get_solution()

        solution_walks = self._solution.get("_walks_internal", self._solution["walks"])
        solution_weights = self._solution["weights"]
        explained_flows = self._get_explained_flows(solution_walks, solution_weights)
        num_edge_walks_on_edges = self._get_explained_flows(solution_walks, [1] * len(solution_walks))
        residuals_sol = self.solver.get_values(self._model_residual_vars)

        for (u, v) in self.edge_indexes_basic:
            residual = self.G[u][v][self.flow_attr] - explained_flows[(u, v)]
            if abs(residual - residuals_sol[(u, v)]) > tolerance * max(1, num_edge_walks_on_edges[(u, v)]):
                utils.logger.debug(
                    f"{__name__}: Invalid solution for edge ({u}, {v}): "
                    f"flow value {self.G[u][v][self.flow_attr]} - weight from walks {explained_flows[(u, v)]} "
                    f"!= residual {residuals_sol[(u, v)]} (tolerance: {tolerance * max(1, num_edge_walks_on_edges[(u, v)])})"
                )
                return False

        # Every subset constraint must be covered by a walk of weight at least subset_constraints_min_weight
        if not self._verify_subset_constraints_min_weight(solution_walks, solution_weights, self.weight_type, tolerance):
            return False

        objective_value = self.get_objective_value()
        solver_objective_value = self.solver.get_objective_value()
        obj_tolerance = tolerance * max(1.0, abs(objective_value))
        if self.additional_edges_lambda > 0 and len(self.additional_edges) > 0:
            obj_tolerance += self.additional_edges_lambda * len(self.additional_edges) * tolerance

        if self.exact and abs(objective_value - solver_objective_value) > obj_tolerance:
            utils.logger.debug(
                f"{__name__}: Invalid solution: objective value {objective_value} != solver objective value {solver_objective_value} (tolerance: {obj_tolerance})"
            )
            return False
        if not self.exact and solver_objective_value > objective_value + obj_tolerance:
            utils.logger.debug(
                f"{__name__}: Invalid solution: the piecewise-linear objective value {solver_objective_value} is larger than the true objective value {objective_value} (tolerance: {obj_tolerance})"
            )
            return False

        return True

    def get_objective_value(self):
        """
        Returns the least-squares objective value of the solution, computed exactly from the solution walks and weights:
        the sum over the non-ignored edges of the error scaling factor times the squared error, plus `additional_edges_lambda`
        times the number of additional edges used by some walk.

        For the piecewise-linear approximation, this is the true objective value of the returned solution
        (and not the objective value of the piecewise-linear model, which is in `solve_statistics["pwl_objective_value"]`).
        """

        self.check_is_solved()

        solution = self.get_solution(remove_empty_walks=False)
        return self._get_least_squares_objective(solution.get("_walks_internal", solution["walks"]), solution["weights"])

    def get_lowerbound_k(self):

        return 1

    # Hooks of ObjectiveBoundWalksMixin (see utils/objectivebound.py), the bounds of the variables as in
    # _encode_leastsquares_decomposition(): weights w_max, products edge_upper_bounds[e] * w_max
    def _objective_bound_product_ub(self, edge) -> float:
        return self.edge_upper_bounds[edge] * self.w_max

    def _install_solution(self, walks: list, weights: list, errors: dict, status: str):
        explained = self._get_explained_flows(walks, weights)
        self._model_residual_vars = {e: self.G.edges[e][self.flow_attr] - explained[e] for e in self.edge_indexes_basic}
        self._install_walks(walks, weights, self._get_least_squares_objective(walks, weights), status)

    def _objective_bound_solution_walks_and_weights(self):
        solution = self.get_solution(remove_empty_walks=False)
        return solution.get("_walks_internal", solution["walks"]), list(solution["weights"])

import math
import time
import networkx as nx
import flowpaths.stdag as stdag
import flowpaths.abstractpathmodeldag as pathmodel
from flowpaths.utils import weighttype
from flowpaths.utils import cpsatbackend
from flowpaths.utils import optimizationmode
import flowpaths.utils as utils
from flowpaths.utils import nativenumbers
import flowpaths.utils.leastsquares as lsutils
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import solverwrapper as sw
from flowpaths.utils import contraction
from flowpaths.utils import conditionalanchors
from flowpaths.utils import objectivebound
from flowpaths.utils import exactflow
from flowpaths.utils import smallklossdispatch
from flowpaths.utils import sparseupperbound
from flowpaths.utils import warmstart
import copy


class kLeastSquares(objectivebound.LeastSquaresObjectiveBoundTrustedEdgesMixin, objectivebound.ObjectiveBoundPathsMixin, pathmodel.AbstractPathModelDAG):
    # optimize_with_product_flow_conservation is on unless given (see flowpaths/utils/productflowconservation.py):
    # its rows make the explained flow of the LP relaxation a flow
    product_flow_conservation_default = True
    # The model supports the unitig contraction (see flowpaths/utils/contraction.py): the path variables and the
    # products live on the contracted graph, and every edge of G keeps its own residual (the edges of a contracted edge
    # with the same flow value, error scaling factor and breakpoints share one). By default, it is applied only if it
    # keeps at most 60% of the edges (above, it was measured not to pay off for this model)
    supports_contraction = True
    unitig_contraction_max_kept_fraction = 0.6
    # The given-weights safety R_agg (see flowpaths/utils/givenweightssafety.py) is deferred to after a first solve of
    # at most this many seconds without it, with every solver (R_agg made the easy instances slower)
    given_weights_safety_deferral_time_default = 2.0
    # A local search gives the upper bound U after a short first solve (see flowpaths/utils/losslocalsearch.py)
    # The solvers with which optimize_with_conditional_anchors is on in the mode "extended" (see flowpaths/utils/conditionalanchors.py)
    conditional_anchors_default_solvers = ("cpsat",)
    supports_loss_local_search = True
    loss_local_search_squared = True
    # (with an earlier start, the instances that HiGHS solves in a few seconds became slower)
    loss_local_search_start_time = 2.0
    loss_local_search_start_time_by_solver = {"highs": 5.0}
    optimize_with_loss_local_search = True
    loss_local_search_refutation_solvers = ("cpsat", "gurobi")
    # The upper bound of a solution built from SparseFlowDecomp (see flowpaths/utils/sparseupperbound.py), and its uses
    # (see _init_sparse_upper_bound()). None (default): all uses with HiGHS; with the other solvers only the use
    # "objective_bound", and only together with the flow-trusted edges (see flowpaths/utils/flowtrust.py): the smaller upper bound
    # trusts many more edges, while without them it was faster on average but slower on many instances
    optimize_with_sparse_upper_bound = None
    sparse_upper_bound_default_solvers = ("highs",)
    sparse_upper_bound_uses = ("objective_bound", "given_weights_safety", "mip_start", "cutoff", "final_solution")
    # The uses of optimize_with_sparse_upper_bound = True: all of them
    sparse_upper_bound_default_uses = sparse_upper_bound_uses

    # The solver chosen by external_solver="auto" for integer weights (see flowpaths/utils/leastsquares.py)
    automatic_solver = "cpsat"
    # Off in the mode "auto" with CP-SAT and Gurobi (see flowpaths/utils/optimizationmode.py)
    options_only_in_extended_mode = ("optimize_with_smallk_loss_dp", "optimize_with_given_weights_safety",
                                     "optimize_with_loss_local_search", "optimize_with_conditional_anchors")
    # The type that weight_type="auto" means if all input values are integers: int, or float (then "auto" always means
    # float). See flowpaths/utils/weighttype.py.
    auto_weight_type_on_integer_data = int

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
        exact: bool | None = None,
        least_squares_breakpoints=None,
        objective_upper_bound: float | None = None,
    ):
        """
        This class implements the k-Least Squares problem, namely it looks for a decomposition of a weighted DAG into
        $k$ weighted paths, minimizing the sum of the squared errors on the edges. The error on an edge
        is defined as the difference between the weight of the edge and the sum of the weights of
        the paths that go through it.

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

            The input directed acyclic graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html).

        - `flow_attr: str`

            The attribute name from where to get the flow values on the edges.

        - `k: int`

            The number of paths to decompose in.

            !!! note "Unknown $k$"
                If you do not have a good guess for $k$, you can pass `k=None` and the model will set $k$ to the graph width.
                If `subpath_constraints` are provided, this width is computed under those constraints.

        - `flow_attr_origin: str`, optional

            The origin of the flow attribute. Default is `"edge"`. Options:

            - `"edge"`: the flow attribute is assumed to be on the edges of the graph.
            - `"node"`: the flow attribute is assumed to be on the nodes of the graph. See [the documentation](node-expanded-digraph.md) on how node-weighted graphs are handled.

        - `weight_type : type | str`, optional

            The type of the weights: `int`, `float`, or `"auto"` (the default), which means `float` in this model, also if
            all input values are integers: integer weights are slower here, and can increase the minimum error. See
            [weight type](weight-type.md).

         - `subpath_constraints: list`, optional

            List of subpath constraints. Default is an empty list.
            Each subpath constraint is a list of edges that must be covered by some solution path, according
            to the `subpath_constraints_coverage` or `subpath_constraints_coverage_length` parameters (see below).

        - `subpath_constraints_coverage: float`, optional

            Coverage fraction of the subpath constraints that must be covered by some solution paths.

            Defaults to `1.0`, meaning that 100% of the edges (or nodes, if `flow_attr_origin` is `"node"`) of
            the constraint need to be covered by some solution path).
            See [subpath constraints documentation](subpath-constraints.md#3-relaxing-the-constraint-coverage)

        - `subpath_constraints_coverage_length: float`, optional

            Coverage length of the subpath constraints. Default is `None`. If set, this overrides `subpath_constraints_coverage`,
            and the coverage constraint is expressed in terms of the subpath constraint length.
            `subpath_constraints_coverage_length` is then the fraction of the total length of the constraint (specified via `length_attr`) needs to appear in some solution path.
            See [subpath constraints documentation](subpath-constraints.md#3-relaxing-the-constraint-coverage)

        - `subpath_constraints_min_weight: float`, optional

            The minimum weight of a solution path covering a subpath constraint (so that a path of weight 0 cannot cover it).
            Default is `None`, meaning 1 if `weight_type` is `int`, and 100 times the solver tolerance (1e-4 by default) if `weight_type` is `float`.

        - `length_attr: str`, optional

            The attribute name from where to get the edge lengths (or node length, if `flow_attr_origin` is `"node"`). Defaults to `None`.

            - If set, then the subpath lengths (above) are in terms of the edge/node lengths specified in the `length_attr` field of each edge/node.
            - If set, and an edge/node has a missing edge length, then it gets length 1.

        - `elements_to_ignore: list`, optional

            List of edges (or nodes, if `flow_attr_origin` is `"node"`) to ignore when adding constrains on flow explanation by the weighted paths.
            Default is an empty list. Ignored edges/nodes contribute no term to the objective. See [ignoring edges documentation](ignoring-edges.md)

        - `error_scaling: dict`, optional

            Dictionary `edge: factor` (or `node: factor`, if `flow_attr_origin` is `"node"`)) storing the error scale factor $c_e$ (in [0,1]) of every edge,
            which multiplies the squared error of the edge/node in the objective.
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
            With fixed weights, the residual of every edge is linear in the path variables (but its square is still quadratic).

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

        - `exact: bool | None`, optional

            Whether to solve the exact quadratic model. Default is `None`. Options:

            - `None`: exact with Gurobi (MIQP) and CP-SAT, piecewise-linear approximation with HiGHS. If no solver is given: CP-SAT with
              `weight_type=int` and integer flow values, HiGHS otherwise (also if `least_squares_breakpoints` are given).
            - `True`: exact. With integer weights and flow values, CP-SAT is used if no solver is given. Real weights need Gurobi.
              Raises `ValueError` with HiGHS.
            - `False`: piecewise-linear approximation, also with Gurobi (not with CP-SAT).

        - `least_squares_breakpoints`, optional

            The breakpoints (values of the residual $d_e = f_e - \\phi_e$, where $\\phi_e$ is the sum of the weights of the paths through $e$)
            at which the piecewise-linear approximation places the tangent lines of $d_e^2$. Used only when the model is not exact.
            The approximation is exact whenever every residual is a breakpoint, and under-estimates $d_e^2$ otherwise. Options:

            - `None` or `"geometric"` (default): an adaptive grid around $f_e$ (i.e. around $d_e = 0$) with geometric spacing:
              the residuals $0$, $f_e$ (edge not covered), the smallest reachable residual, and $\\pm\\delta, \\pm 2\\delta, \\pm 4\\delta, \\dots$,
              where $\\delta = 1$ for integer weights and $\\delta = \\min(1, 2^{-10} \\max_e f_e)$ for float weights.
              The relative under-estimation is at most $1/9$ for $|d_e| \\geq \\delta$.
            - a number $r > 1$: as above, but with ratio $r$ instead of 2 (relative under-estimation at most $((r-1)/(r+1))^2$).
            - `"integer"`: one breakpoint at every integer value of $\\phi_e$ in its reachable range. This is exact for integer weights, but large.
            - a list of numbers: these residual values (plus $0$ and $f_e$) for every edge.
            - a dict `edge: spec` (or `node: spec`, if `flow_attr_origin` is `"node"`), with `spec` any of the above; missing edges/nodes get the default.

        - `objective_upper_bound: float`, optional

            An upper bound $U \\geq OPT$ on the optimal objective value (for example, the objective value of any feasible solution,
            such as the one returned by the piecewise-linear approximation). Default is `None`. If set, this enables two exact reductions:

            - every non-ignored edge $e$ with $c_e f_e^2 > U$ is added to the trusted edges for safety, because leaving it uncovered costs $c_e f_e^2 > U \\geq OPT$;
            - the residual of every edge is bounded by $|d_e| \\leq \\sqrt{U / c_e}$.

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

        # The arguments, to rebuild the model after the deferral of the given-weights safety (see solve())
        self._init_kwargs = {key: value for key, value in locals().items() if key not in ("self", "__class__")}

        utils.logger.info(f"{__name__}: START initialized with graph id = {utils.fpid(G)}, k = {k}")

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
            if isinstance(least_squares_breakpoints, dict):
                least_squares_breakpoints_internal = {self.G_internal.get_expanded_edge(node): spec for node, spec in least_squares_breakpoints.items()}
            else:
                least_squares_breakpoints_internal = least_squares_breakpoints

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

        # Add additional edges to the internal graph
        self.G_internal.add_edges_from(additional_edges_internal, **{self.flow_attr: 0})

        self.G = stdag.stDAG(self.G_internal, additional_starts=additional_starts_internal, additional_ends=additional_ends_internal)
        self.subpath_constraints = subpath_constraints_internal
        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)
        self.trusted_edges_for_safety = trusted_edges_for_safety_internal
        self.additional_edges = additional_edges_internal
        self.edge_error_scaling = error_scaling_internal
        self.least_squares_breakpoints = least_squares_breakpoints_internal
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
        solver_options, self.exact = lsutils.choose_solver_for_integer_weights(
            self, exact, least_squares_breakpoints, weight_type, solver_options,
            {(u, v): f for (u, v, f) in self.G.edges(data=self.flow_attr) if (u, v) not in self.edges_to_ignore and (u, v) not in self.additional_edges},
            k, [*([d.get(length_attr) for _, _, d in self.G.edges(data=True)] if length_attr is not None else []), subpath_constraints_coverage, subpath_constraints_coverage_length, subpath_constraints_min_weight, additional_edges_lambda, *self.edge_error_scaling.values()])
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
        # We copy the dict, since we add entries to it below
        self.optimization_options = optimizationmode.apply_mode(
            optimization_options, solver_options, type(self).options_only_in_extended_mode)
        self.cover_every_edge = cover_every_edge
        self._init_sparse_upper_bound(solver_options)

        self.subpath_constraints_coverage = subpath_constraints_coverage
        self.subpath_constraints_coverage_length = subpath_constraints_coverage_length
        self.length_attr = length_attr

        if self.solution_weights_superset is not None:
            if any(weight < 0 for weight in self.solution_weights_superset):
                utils.logger.error(f"{__name__}: solution_weights_superset must contain only non-negative weights")
                raise ValueError("solution_weights_superset must contain only non-negative weights")
            self.k = len(self.solution_weights_superset)
            self.optimization_options["allow_empty_paths"] = True
            self.optimization_options["optimize_with_safe_paths"] = False
            self.optimization_options["optimize_with_safe_sequences"] = False
            self.optimization_options["optimize_with_safe_zero_edges"] = False
            if len(self.subpath_constraints) > 0:
                self.optimization_options["optimize_with_subpath_constraints_as_safe_sequences"] = True
                self.optimization_options["optimize_with_safety_as_subpath_constraints"] = True

        # The maximum flow value of a non-ignored edge (it is -inf if all edges are ignored)
        self.max_flow_value = max(0.0, float(
            self.G.get_max_flow_value_and_check_non_negative_flow(
                flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore
            )
        ))
        # Upper bound on the path weights. Unlike in kLeastAbsErrors, where this is k * max flow value,
        # for least squares the max flow value W suffices: if a path has weight w > W (or w >= W + 1, for integer weights),
        # then every non-ignored edge e on the path has sum of path weights >= w > W >= f_e, i.e. a negative residual.
        # Replacing w with W (with ceil(W) for integer weights) thus does not increase the absolute value of any residual,
        # and does not change the other terms of the objective (and the constraints), so some optimal solution has all weights <= W.
        self.w_max = math.ceil(self.max_flow_value) if self.weight_type == int else self.max_flow_value
        # A path covering a subpath constraint has weight at least subpath_constraints_min_weight (C4)
        if self.subpath_constraints:
            required_weight = subpath_constraints_min_weight
            if required_weight is None:
                required_weight = 1 if self.weight_type is int else self.subpath_constraints_min_weight_tolerance_factor * (
                    solver_options or {}).get("tolerance", sw.SolverWrapper.tolerance)
            self.w_max = max(self.w_max, math.ceil(required_weight) if self.weight_type is int else required_weight)
        self.w_max = max(self.w_max, max(self.solution_weights_superset or [0]))
        # Upper bound on the explained flow phi_e (sum of the weights of the paths through an edge e)
        if self.solution_weights_superset is None:
            self.phi_max = self.k * self.w_max
        else:
            self.phi_max = sum(sorted(self.solution_weights_superset, reverse=True)[:self.original_k])

        self._model_pi_vars = {}
        self.path_weights_vars = {}
        self._model_residual_vars = {}
        self._model_squared_residual_vars = {}

        self.path_weights_sol = None
        self.edge_errors_sol = None
        self._solution = None
        self._lowerbound_k = None

        self.solve_statistics = weighttype.model_statistics(self)
        self.solve_statistics["optimization_mode"] = optimizationmode.effective_mode(self.optimization_options, solver_options)
        self.solve_statistics["approximate"] = not self.exact
        self.solve_statistics["least_squares_method"] = ("integer_squares" if cpsatbackend.is_cpsat(solver_options) else "miqp") if self.exact else "pwl"

        # The edges contributing to the objective
        self.edge_indexes_basic = [(u,v) for (u,v) in self.G.edges() if (u,v) not in self.edges_to_ignore and (u,v) not in self.additional_edges]

        # If we get subpath constraints, and the coverage fraction is 1
        # then we know their edges must appear in the solution, so we add their edges to the trusted edges for safety
        self.optimization_options["trusted_edges_for_safety"] = set(self.trusted_edges_for_safety or [])
        if self.subpath_constraints is not None:
            # (C1: with coverage by length 1, a zero-length constraint edge need not be covered)
            if self._full_coverage_of_constraints():
                for constraint in self.subpath_constraints:
                    self.optimization_options["trusted_edges_for_safety"].update(constraint)
        # If we get an upper bound U on the optimal objective value, then every edge e with c_e * f_e^2 > U
        # must be covered by every optimal solution (leaving it uncovered costs c_e * f_e^2 > U >= OPT)
        self.edges_forced_by_objective_upper_bound = self._get_edges_forced_by_objective_upper_bound()
        self.optimization_options["trusted_edges_for_safety"].update(self.edges_forced_by_objective_upper_bound)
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

        # Zero-error certificate on exact flows (see utils/exactflow.py): if found, the model is solved without an (M)ILP
        exactflow.init_options(self, self.optimization_options)
        # Exact small-k loss dynamic programs (see utils/smallklossdispatch.py): if they apply, the model is solved (or
        # proven infeasible) without an (M)ILP
        if smallklossdispatch.try_solve(self, squared=True, boundary_changes=bool(additional_starts or additional_ends)):
            return
        if exactflow.try_certificate(self):
            return

        # Adds to the trusted edges those forced by the objective upper bounds of the heuristics; for the exact model it also
        # bounds the residuals (see utils/objectivebound.py). Before the safety optimizations and the residuals are encoded
        self._apply_least_squares_objective_bound()
        if self._try_nearest_flow_certificate():
            self.solve_statistics["approximate"] = False
            return
        self._init_loss_local_search()

        # This method is called from the super class AbstractPathModelDAG
        self.create_solver_and_paths()

        # This method is called from the current class
        if self.solution_weights_superset is not None:
            self._encode_leastsquares_decomposition_with_given_weights()
        else:
            self._encode_leastsquares_decomposition()

        # This method is called from the current class to add the objective function
        self._encode_objective()

        # Add cover every edge constraints if requested
        if self.cover_every_edge:
            self._encode_cover_every_edge_constraints()

        # The sparse upper bound (see _init_sparse_upper_bound()), if no use computed it yet, and its objective cutoff
        self._get_sparse_upper_bound()
        self._apply_sparse_upper_bound_cutoff()

        utils.logger.info(f"{__name__}: END initialized with graph id = {utils.fpid(G)}, k = {self.k}")

    # ------------------------------------------------------------------ sparse upper bound
    def _init_sparse_upper_bound(self, solver_options=None):
        """
        Reads the optimization option `"optimize_with_sparse_upper_bound"`: `None` (default: all uses with HiGHS (see
        `sparse_upper_bound_default_solvers`); with the other solvers `"objective_bound"` if `optimize_with_flow_trusted_edges`
        is on, and none otherwise), `True` (all uses), `False`, or a
        list of uses among `sparse_upper_bound_uses`. The bound U is the least-squares objective of a feasible solution
        built from the output of SparseFlowDecomp (see `flowpaths/utils/sparseupperbound.py`); no bound is used if no
        such solution is obtained. Its uses, all valid for the exact model (U >= OPT) and for the piecewise-linear
        approximation (whose objective under-estimates the squares, so that the same solution has piecewise-linear
        objective at most U, and U is an upper bound on the optimum of the approximation too):

        - `"objective_bound"`: U is one of the upper bounds of the objective-bound trusted edges (see
          `utils/objectivebound.py`), whose smallest one, U*, trusts the edges with c_e f_e^2 > U* (an uncovered edge
          costs exactly c_e f_e^2 also in the approximation, where the residual f_e is a breakpoint), is the upper
          bound of the given-weights safety R_agg, and, **for the exact model only**, bounds the residuals by
          sqrt(U* / c_e). The residuals of the approximation are not bounded with U: a solution of piecewise-linear
          objective at most U can have a residual beyond sqrt(U / c_e), and the breakpoints depend on these bounds.
        - `"given_weights_safety"`: U is the upper bound of R_agg (see `utils/givenweightssafety.py`) if it is smaller
          than the one above (implied by `"objective_bound"`). The budget of R_agg is the objective of the model that
          is solved (the squares, or the same tangents), which is at most U at its optimum.
        - `"mip_start"`: the solution (or a better solution of the other heuristics) is passed to the solver as a MIP
          start before the first solve.
        - `"cutoff"`: the solver discards the solutions of objective larger than U (a row of the piecewise-linear
          objective with HiGHS, the parameter `Cutoff` with Gurobi). The optimal solutions of the model that is solved
          have objective at most U, so none is discarded.
        - `"final_solution"`: for the piecewise-linear approximation only (no effect on the exact model). The solver
          minimizes the approximation, and can return a solution that is worse, in the true objective, than its MIP
          start. The solution of the model becomes the best, by the least-squares objective, of: the solution returned
          by the solver, the same paths with their weights re-fitted by least squares, and the best heuristic solution
          (see `_install_better_heuristic_solution()`).

        The option never changes the breakpoints of the piecewise-linear approximation.
        """
        option = self.optimization_options.get("optimize_with_sparse_upper_bound", kLeastSquares.optimize_with_sparse_upper_bound)
        if option is None:
            external_solver = (solver_options or {}).get("external_solver", sw.SolverWrapper.external_solver)
            option = external_solver in kLeastSquares.sparse_upper_bound_default_solvers
            if not option and self._flow_trust_is_on():
                option = ("objective_bound",)
        if isinstance(option, bool):
            uses = kLeastSquares.sparse_upper_bound_default_uses if option else ()
        elif isinstance(option, (list, tuple, set, frozenset)) and all(use in kLeastSquares.sparse_upper_bound_uses for use in option):
            uses = tuple(use for use in kLeastSquares.sparse_upper_bound_uses if use in option)
        else:
            utils.logger.error(f"{__name__}: optimize_with_sparse_upper_bound must be None, True, False or a list with elements in {kLeastSquares.sparse_upper_bound_uses}, not {option!r}")
            raise ValueError(f"optimize_with_sparse_upper_bound must be None, True, False or a list with elements in {kLeastSquares.sparse_upper_bound_uses}, not {option!r}")
        self._sparse_upper_bound_uses = uses
        # None: not computed yet; False: no bound; else the dictionary of sparseupperbound.sparse_least_squares_upper_bound()
        self._sparse_upper_bound_result = None
        self._sparse_upper_bound_mip_start_done = False
        self._sparse_upper_bound_cutoff = None
        self._heuristic_solution_installed = False

    def _get_sparse_upper_bound(self):
        """The sparse upper bound (see `_init_sparse_upper_bound()`), computed at the first call: a dictionary with keys
        `"value"`, `"walks"` and `"weights"`, or `None` if the option is off or no feasible solution was obtained."""
        if len(self._sparse_upper_bound_uses) == 0 or self.solution_weights_superset is not None:
            return None
        if self._sparse_upper_bound_result is None:
            stats = self.solve_statistics
            given = self.optimization_options.get("sparse_upper_bound_solution", None)
            result = None
            if given is not None:
                # Computed by the model that built this one for the same instance (see the deferral of R_agg)
                if given is not False:
                    value = self._objective_bound_evaluate([list(walk) for walk in given["walks"]], list(given["weights"]))
                    if value is not None:
                        result = dict(given, value=value, weights=list(self._objective_bound_last_evaluated_weights))
                # (the time that model took to compute it)
                stats["sparse_upper_bound_time"] = given.get("time", 0.0) if given is not False else 0.0
                stats["sparse_upper_bound_reused"] = True
            else:
                start_time = time.perf_counter()
                try:
                    result = sparseupperbound.sparse_least_squares_upper_bound(
                        self, other_solutions=getattr(self, "_objective_bound_heuristic_walk_sets", None))
                except Exception as e:  # a heuristic only
                    utils.logger.warning(f"{__name__}: the sparse upper bound failed: {type(e).__name__}: {e}")
                stats["sparse_upper_bound_time"] = time.perf_counter() - start_time
            self._sparse_upper_bound_result = result if result is not None else False
            stats["sparse_upper_bound"] = None if result is None else result["value"]
            stats["sparse_upper_bound_uses"] = list(self._sparse_upper_bound_uses)
            if result is not None:
                stats["sparse_upper_bound_variant"] = result.get("variant")
                stats["sparse_upper_bound_candidates"] = dict(result.get("candidates") or {})
                stats["sparse_upper_bound_pool_size"] = result.get("pool_size")
            utils.logger.info(f"{__name__}: sparse upper bound: {stats['sparse_upper_bound']}")
        return self._sparse_upper_bound_result or None

    def _objective_bound_extra_upper_bounds(self) -> dict:
        # The sparse upper bound joins the upper bounds of the objective-bound trusted edges (use "objective_bound")
        if "objective_bound" not in self._sparse_upper_bound_uses:
            return {}
        result = self._get_sparse_upper_bound()
        if result is None:
            return {}
        self._objective_bound_last_evaluated_weights = list(result["weights"])
        self._objective_bound_record_heuristic_solution(result["value"], [list(walk) for walk in result["walks"]])
        return {"sparse_least_squares": result["value"]}

    def _best_heuristic_solution(self):
        """The best known feasible solution `(value, walks, weights)` among the sparse one and the recorded heuristic
        solution of the objective bound, or `None`."""
        best = None
        result = self._get_sparse_upper_bound()
        if result is not None:
            best = (result["value"], result["walks"], result["weights"])
        recorded = getattr(self, "_objective_bound_heuristic_solution", None)
        weights = getattr(self, "_objective_bound_heuristic_weights", None)
        if recorded is not None and weights and len(weights) == len(recorded[1]) and (best is None or recorded[0] < best[0]):
            best = (recorded[0], recorded[1], weights)
        return best

    def _apply_sparse_upper_bound_cutoff(self):
        """The use `"cutoff"` of the sparse upper bound U: the objective cutoff U (plus the solver tolerance) of the
        main solver. The arguments of the model are frozen, to rebuild it without the cutoff if the solver then reports
        the model infeasible (see `_solve_without_sparse_upper_bound_cutoff()`)."""
        if "cutoff" not in self._sparse_upper_bound_uses or not isinstance(getattr(self, "solver", None), sw.SolverWrapper):
            return
        result = self._get_sparse_upper_bound()
        if result is None:
            return
        if self.solver.objective_cutoff is not None:
            # The solver was given an objective cutoff (solver option "objective_cutoff"): it is kept as it is, since
            # the model must stay without solution when that cutoff is below the optimum
            self.solve_statistics["sparse_upper_bound_cutoff"] = "not set (the solver has an objective cutoff)"
            return
        tolerance = float((self.solver_options or {}).get("tolerance", sw.SolverWrapper.tolerance))
        cutoff = result["value"] + tolerance * max(1.0, abs(result["value"]))
        self.solver.set_objective_cutoff(cutoff)
        self._sparse_upper_bound_cutoff = cutoff
        self.solve_statistics["sparse_upper_bound_cutoff"] = cutoff
        self.solve_statistics["optimizations_applied"].add("optimize_with_sparse_upper_bound")
        self._freeze_init_kwargs()

    def _set_sparse_upper_bound_mip_start(self):
        """The use `"mip_start"` of the sparse upper bound: before the first solve, the best known heuristic solution is
        passed to the solver as a MIP start. The outcome is in `solve_statistics["sparse_upper_bound_mip_start"]`."""
        if self._sparse_upper_bound_mip_start_done:
            return
        self._sparse_upper_bound_mip_start_done = True
        if "mip_start" not in self._sparse_upper_bound_uses or self.is_solved() \
                or not isinstance(getattr(self, "solver", None), sw.SolverWrapper):
            return
        # (the deferral of the given-weights safety gives its incumbent to the model that it rebuilds)
        if getattr(self, "_heuristic_mip_start_done", False):
            self.solve_statistics["sparse_upper_bound_mip_start"] = "not set (the incumbent of the first solve is the start)"
            return
        if getattr(self.solver, "start_values_set", False):
            # (a start given to the solver by the caller, or by another optimization, is not replaced)
            self.solve_statistics["sparse_upper_bound_mip_start"] = "not set (the solver already has a start)"
            return
        best = self._best_heuristic_solution()
        if best is None:
            self.solve_statistics["sparse_upper_bound_mip_start"] = "no heuristic solution"
            return
        value, walks, weights = best
        try:
            ok = warmstart.set_mip_start_from_smaller_solution(self, [list(walk) for walk in walks], list(weights))
        except Exception as e:  # a start only
            utils.logger.warning(f"{__name__}: the MIP start of the sparse upper bound failed: {e}")
            self.solve_statistics["sparse_upper_bound_mip_start"] = f"error: {type(e).__name__}"
            return
        self.solve_statistics["sparse_upper_bound_mip_start"] = "set" if ok else "not set (layer fixings)"
        self.solve_statistics["sparse_upper_bound_mip_start_objective"] = value
        if ok:
            self.solve_statistics["optimizations_applied"].add("optimize_with_sparse_upper_bound")

    def _refit_of_solver_solution(self):
        """The solution of the solver with its weights re-fitted by least squares (see `sparseupperbound.refit_solution()`),
        as `(value, walks, weights)`, or `None`."""
        try:
            return sparseupperbound.refit_solution(self, self.get_solution_paths(), self._get_rounded_path_weights())
        except Exception as e:  # a heuristic only
            utils.logger.warning(f"{__name__}: the refit of the solution of the solver failed: {type(e).__name__}: {e}")
            return None

    def _install_better_heuristic_solution(self, true_objective_value: float) -> float:
        """
        The use `"final_solution"` of the sparse upper bound, for the piecewise-linear approximation, whose optimal
        solution need not have the smallest least-squares objective among the known solutions. Two other solutions are
        compared with the solution returned by the solver (of least-squares objective `true_objective_value`): the best
        heuristic solution, and the paths of the solver with their weights re-fitted by least squares. If the better of
        the two has a smaller least-squares objective, it becomes the solution of the model (`get_solution()`,
        `get_objective_value()`); the variables of the solver keep the values of the solver's solution, whose objective
        is in `solve_statistics["solver_solution_true_objective_value"]`, and
        `solve_statistics["sparse_upper_bound_final_solution"]` is `"heuristic"` or `"solver_refit"`. Returns the
        objective of the solution of the model.
        """
        if "final_solution" not in self._sparse_upper_bound_uses or self.exact or self.solution_weights_superset is not None:
            return true_objective_value
        if true_objective_value <= 0:
            # Nothing is better than a zero error (and no bound is computed just for this)
            return true_objective_value
        best, source = self._best_heuristic_solution(), "heuristic"
        refit = self._refit_of_solver_solution()
        if refit is not None and (best is None or refit[0] < best[0]):
            best, source = refit, "solver_refit"
        if best is None or not best[0] < true_objective_value - 1e-9 * max(1.0, abs(true_objective_value)):
            return true_objective_value
        value, walks, weights = best
        paths = [list(walk) for walk in walks]
        weights = [round(w) if self.weight_type == int else float(w) for w in weights]
        # (evaluated again, with the objective function of the solutions of the model)
        if abs(self._get_least_squares_objective(paths, weights) - value) > 1e-9 * max(1.0, abs(value)):
            return true_objective_value
        explained_flows = self._get_explained_flows(paths, weights)
        self.path_weights_sol = weights
        self.edge_errors_sol = {}
        for (u, v) in self.edge_indexes_basic:
            error = abs(self.G[u][v][self.flow_attr] - explained_flows[(u, v)])
            self.edge_errors_sol[(u, v)] = round(error) if self.weight_type == int and float(error).is_integer() else float(error)
        if self.flow_attr_origin == "edge":
            self._solution = {"paths": paths, "weights": weights, "edge_errors": self.edge_errors_sol}
        else:
            self._solution = {"_paths_internal": paths, "paths": self.G_internal.get_condensed_paths(paths),
                              "weights": weights, "edge_errors": self.edge_errors_sol}
        self._heuristic_solution_installed = True
        self.solve_statistics["solver_solution_true_objective_value"] = true_objective_value
        self.solve_statistics["sparse_upper_bound_final_solution"] = source
        self.solve_statistics["optimizations_applied"].add("optimize_with_sparse_upper_bound")
        utils.logger.info(f"{__name__}: the {source} solution (objective {value}) replaces the solution of the solver (objective {true_objective_value})")
        return value

    def _solve_without_sparse_upper_bound_cutoff(self) -> bool:
        """
        The solver reported the model infeasible with the objective cutoff of the sparse upper bound, which cannot happen
        for a feasible model (its optimum is at most the bound) except for numerical reasons: the model is rebuilt without
        the sparse upper bound, and solved within the remaining time. This model then becomes the rebuilt one.
        """
        utils.logger.warning(f"{__name__}: infeasible with the objective cutoff of the sparse upper bound; solving again without it")
        elapsed = time.perf_counter() - self._sparse_upper_bound_solve_start
        time_limit = float(self.solver_options.get("time_limit", sw.SolverWrapper.time_limit))
        kwargs = dict(self._init_kwargs)
        kwargs["k"] = self.k
        options = dict(kwargs.get("optimization_options") or {})
        options["optimize_with_sparse_upper_bound"] = False
        kwargs["optimization_options"] = options
        if time_limit != float("inf"):
            if time_limit - elapsed <= 0.1:
                return False
            kwargs["solver_options"] = {**(kwargs.get("solver_options") or {}), "time_limit": time_limit - elapsed}
        rebuilt = type(self)(**kwargs)
        solved = rebuilt.solve()
        rebuilt.solve_statistics["sparse_upper_bound_cutoff_fallback"] = True
        self.__dict__.clear()
        self.__dict__.update(rebuilt.__dict__)
        return solved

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
        lo, hi = f_u_v - self.phi_max, f_u_v
        if self.objective_upper_bound is not None:
            radius = math.sqrt(lsutils.objective_upper_bound_with_slack(self.objective_upper_bound) / self.edge_error_scaling.get((u, v), 1))
            lo, hi = max(lo, -radius), min(hi, radius)
            if lo > hi:
                utils.logger.error(f"{__name__}: objective_upper_bound = {self.objective_upper_bound} is smaller than the minimum error of edge ({u},{v})")
                raise ValueError(f"objective_upper_bound = {self.objective_upper_bound} is smaller than the minimum possible error of edge ({u},{v}), so it is smaller than the optimum.")
        return lo, hi

    def _compute_residual_groups(self):
        """
        Groups the edges of `self.edge_indexes_basic` (those with a term in the objective) by the edge of the model graph
        to which they are attached (see `_contract_graph()`), by flow value, by error scaling factor and by breakpoints
        specification: the edges of a group have the same residual in every solution, the same residual range and the
        same breakpoints, so they share one residual variable (and one squared residual variable), keyed by the first
        edge of the group (its *representative*), whose coefficient in the objective is the sum of their error scaling
        factors. Without contraction, every edge is its own group, and the model is the same as without this grouping.

        It sets `self._residual_groups` (a list of tuples `(model edge, representative, sum of the error scaling
        factors)`), `self._residual_model_edges` (the model edges with at least one group) and
        `self._residual_representative` (the representative of every edge of `self.edge_indexes_basic`).
        """
        basic = set(self.edge_indexes_basic)
        spec = self.least_squares_breakpoints
        self._residual_groups, self._residual_representative = [], {}
        self._residual_model_edges = []
        for model_edge in self.G_model.edges():
            by_key = {}
            for edge in self.contraction.get_terms(model_edge):
                if edge not in basic:
                    continue
                factor = self.edge_error_scaling.get(edge, 1)
                edge_spec = spec.get(edge, None) if isinstance(spec, dict) else None
                key = (self.G.edges[edge][self.flow_attr], factor, repr(edge_spec))
                if key not in by_key:
                    by_key[key] = [edge, 0]
                by_key[key][1] += factor
                self._residual_representative[edge] = by_key[key][0]
            if len(by_key) > 0:
                self._residual_model_edges.append(model_edge)
            for representative, factor in by_key.values():
                self._residual_groups.append((model_edge, representative, factor))

    def _encode_leastsquares_decomposition(self):

        self._compute_residual_groups()

        # pi vars from https://arxiv.org/pdf/2201.10923 page 14 (on the edges of the model graph with an objective term)
        self._model_pi_vars = self.solver.add_variables(
            [(u, v, i) for (u, v) in self._residual_model_edges for i in range(self.k)],
            name_prefix="pi",
            lb=0,
            ub=self.w_max,
            var_type="integer" if self.weight_type == int else "continuous",
        )
        self.path_weights_vars = self.solver.add_variables(
            self.path_indexes,
            name_prefix="weights",
            lb=0,
            ub=self.w_max,
            var_type="integer" if self.weight_type == int else "continuous",
        )

        # A path covering a subpath constraint must have weight at least subpath_constraints_min_weight
        self._encode_subpath_constraints_min_weight(self.weight_type, path_weights_vars=self.path_weights_vars)
        conditionalanchors.apply(self)

        for (u, v) in self._residual_model_edges:

            # We encode that edge_vars[(u,v,i)] * self.path_weights_vars[(i)] = self._model_pi_vars[(u,v,i)],
            # assuming self.w_max is a bound for self.path_weights_vars[(i)]
            for i in range(self.k):
                self._encode_weight_product(
                    u, v, i,
                    product_var=self._model_pi_vars[(u, v, i)],
                    weight_var=self.path_weights_vars[(i)],
                    weight_ub=self.w_max,
                    name=f"10_u={u}_v={v}_i={i}",
                    product_ub=self._flow_interval_product_ub((u, v), self.w_max),
                )

        # The explained flow of (u,v) is the sum of the weights of the paths that go through it (pi variables)
        self._encode_residuals(
            lambda u, v: self.solver.quicksum(self._model_pi_vars[(u, v, i)] for i in range(self.k))
        )

    def _encode_leastsquares_decomposition_with_given_weights(self):

        # Some checks on the solution_weights_superset
        if len(self.solution_weights_superset) != self.k:
            utils.logger.error(f"{__name__}: solution_weights_superset must have length {self.k}, not {len(self.solution_weights_superset)}")
            raise ValueError(f"solution_weights_superset must have length {self.k}, not {len(self.solution_weights_superset)}")
        if not self.allow_empty_paths:
            utils.logger.error(f"{__name__}: solution_weights_superset is not allowed when allow_empty_paths is False")
            raise ValueError(f"solution_weights_superset is not allowed when allow_empty_paths is False")

        # A path covering a subpath constraint must have weight at least subpath_constraints_min_weight
        self._encode_subpath_constraints_min_weight(self.weight_type, given_weights=self.solution_weights_superset)

        self._compute_residual_groups()
        # With fixed weights, the explained flow of (u,v) is linear in the edge variables
        self._encode_residuals(
            lambda u, v: self.solver.quicksum(self.solution_weights_superset[i] * self._model_edge_vars[(u, v, i)] for i in range(self.k))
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

    def _encode_residuals(self, explained_flow):
        """
        Encodes, for every group of non-ignored edges (see `_compute_residual_groups()`; without contraction, every
        non-ignored edge e = (u,v)), with representative e and model edge (a,b), the residual variable
        residual_vars[e] = f_e - explained_flow(a, b), and, if the model is not exact,
        the variable squared_residual_vars[e], which is at least the tangent line of residual_vars[e]^2 at every breakpoint.
        """
        representatives = [representative for (_, representative, _) in self._residual_groups]
        residual_ranges = {(u, v): self._get_residual_range(u, v) for (u, v) in representatives}

        # (the intervals of the flow trust are tighter bounds, but the breakpoints do not depend on them)
        bounds = {edge: self._flow_interval_residual_range(edge, residual_ranges[edge]) for edge in representatives}
        self._model_residual_vars = self.solver.add_variables(
            representatives,
            name_prefix="res",
            lb={edge: bounds[edge][0] for edge in representatives},
            ub={edge: bounds[edge][1] for edge in representatives},
            var_type="integer" if cpsatbackend.is_cpsat(self.solver_options) else "continuous",
        )

        for (a, b), (u, v), _ in self._residual_groups:
            # Encoding the error (residual) on the edge (u, v) as the difference between
            # the flow value of the edge and the sum of the weights of the paths that go through it
            # (through its model edge (a, b), which is (u, v) without contraction)
            self.solver.add_constraint(
                self._model_residual_vars[(u, v)] + explained_flow(a, b) == self.G[u][v][self.flow_attr],
                name=f"res_u={u}_v={v}",
            )

        if self.exact:
            self.solve_statistics["pwl_tangents"] = 0
            if cpsatbackend.is_cpsat(self.solver_options):
                # The residuals are integers: their squares are encoded exactly
                ranges = {edge: (math.ceil(low), math.floor(high)) for edge in representatives for low, high in [bounds[edge]]}
                self._model_squared_residual_vars = self.solver.add_variables(
                    representatives, name_prefix="sqres", lb=0, ub={edge: max(low * low, high * high) for edge, (low, high) in ranges.items()}, var_type="integer")
                for edge, (low, high) in ranges.items():
                    self.solver.add_exact_square_constraint(
                        self._model_residual_vars[edge], self._model_squared_residual_vars[edge], low, high, f"square_{edge}")
            return

        # Piecewise-linear outer approximation of the squares. The squared-residual variables have no upper bound: each
        # one has a positive coefficient in the objective (which is minimized) and only lower bounds (its tangents), so a
        # bound (such as the square of an end of the residual range) is redundant. Such a bound can also exceed 2^31 (a
        # residual range beyond 46341), and HiGHS 1.15.1 then never returns from its root reduced-cost fixing, ignoring
        # the time limit, if presolve finds the variable implied integer: the bound overflows its 32-bit cast
        # (HighsRedcostFixing::addRootRedcost), and the loop over the lurking bounds never ends.
        self._model_squared_residual_vars = self.solver.add_variables(
            representatives,
            name_prefix="sqres",
            lb=0,
            ub=float("inf"),
            var_type="continuous",
        )
        num_tangents = 0
        for (u, v) in representatives:
            breakpoints = self._get_residual_breakpoints(u, v, residual_ranges[(u, v)])
            num_tangents += self.solver.add_square_outer_approximation_constraints(
                x=self._model_residual_vars[(u, v)],
                t=self._model_squared_residual_vars[(u, v)],
                breakpoints=breakpoints,
                name_prefix=f"pwl_u={u}_v={v}",
            )
        self.solve_statistics["pwl_tangents"] = num_tangents
        utils.logger.debug(f"{__name__}: added {num_tangents} tangent constraints for the piecewise-linear approximation of {len(representatives)} squares")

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
            integer_lattice=self.weight_type == int and all(float(weight).is_integer() for weight in (self.solution_weights_superset or [])),
            caller=__name__,
        )

    def _given_weights_safety_instance(self):
        """
        The instance of the given-weights safety (see `flowpaths/utils/givenweightssafety.py`, kind `"ls"`): the terms
        $(f_e, c_e)$ of the edges, with the quadratic budget for the exact model, and with the tangents of this model's
        piecewise-linear approximation otherwise (so that R_agg is a relaxation of the model that is solved). The upper
        bound U is that of the objective-bound heuristics (shared with the trusted edges).
        """
        if cpsatbackend.is_cpsat(self.solver_options):
            return "not supported for squares with CP-SAT"
        from flowpaths.utils import givenweightssafety as gws
        U = self.solve_statistics.get("objective_upper_bound")
        heuristic = gws.objective_bound_heuristic(self, U)
        # The sparse upper bound, if smaller (use "given_weights_safety", see _init_sparse_upper_bound())
        if "given_weights_safety" in self._sparse_upper_bound_uses and self.weight_type == int:
            sparse = self._get_sparse_upper_bound()
            if sparse is not None and (U is None or sparse["value"] < U):
                paths = [self.contraction.contract_path([self.G.source] + list(walk) + [self.G.sink]) for walk in sparse["walks"]]
                if all(len(path) >= 2 for path in paths) and len(paths) == self.k:
                    U, heuristic = sparse["value"], (paths, [int(round(w)) for w in sparse["weights"]])
                    self.solve_statistics["given_weights_safety_sparse_upper_bound"] = U
        if U is None:
            return "no objective upper bound (see optimize_with_objective_bound_trusted_edges)"
        basic = set(self.edge_indexes_basic)

        def term(e):
            if e not in basic:
                return None
            f, c = self.G.edges[e][self.flow_attr], self.edge_error_scaling.get(e, 1)
            if self.exact:
                return (f, c, None)
            return (f, c, self._get_residual_breakpoints(e[0], e[1], self._get_residual_range(e[0], e[1])))

        terms = gws.model_terms(self, term)
        constraints = gws.model_subpath_constraints(self)
        return dict(
            kind="ls", terms=terms, t=gws.weight_bound(self.max_flow_value, self, constraints), U=U,
            heuristic=heuristic, penalties=gws.model_penalties(self),
            subpath_constraints=constraints, min_weight=self._get_subpath_constraints_min_weight(int),
            exact_quadratic=self.exact, weight_ub=self.w_max,
            cover_edges={edge for edge, ts in terms.items() if any(term[0] > 0 for term in ts)},
        )

    def _encode_objective(self):
        # Create binary variables to track if each additional edge is used by at least one path
        # (one variable for all the additional edges attached to the same edge of the model graph, see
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

            # Add constraints: edge_used[(u, v)] >= edge_vars[(u, v, i)] for all i
            # This ensures that if any path uses the edge, the binary variable is set to 1
            for (u, v), representative, _ in self._additional_edge_groups:
                for i in range(self.k):
                    self.solver.add_constraint(
                        self._model_additional_edges_used_vars[representative] >= self._model_edge_vars[(u, v, i)],
                        name=f"edge_used_constraint_u={u}_v={v}_i={i}",
                    )

        if self.exact and not cpsatbackend.is_cpsat(self.solver_options):
            # Quadratic objective (MIQP), supported by Gurobi
            errors_objective = self.solver.quicksum(
                factor * self._model_residual_vars[(u, v)] * self._model_residual_vars[(u, v)]
                for (_, (u, v), factor) in self._residual_groups)
        else:
            # Piecewise-linear outer approximation of the quadratic objective
            errors_objective = self.solver.quicksum(
                self._model_squared_residual_vars[(u, v)] * factor if factor != 1 else self._model_squared_residual_vars[(u, v)]
                for (_, (u, v), factor) in self._residual_groups)

        self.solver.set_objective(
            errors_objective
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

    def solve(self) -> bool:
        """
        Solves the model (see [AbstractPathModelDAG.solve](abstract-path-model.md)).

        In addition, it stores in `solve_statistics`:

        - `"approximate"`: `True` if the piecewise-linear approximation was solved (HiGHS, or `exact=False`), `False` for the exact MIQP.
        - `"true_objective_value"`: the least-squares objective value of the returned solution, computed exactly.
        - `"pwl_objective_value"` (approximation only): the objective value of the piecewise-linear model.
          If the model was solved to optimality, this is a lower bound on the optimal least-squares objective value.
        - `"pwl_relative_gap"` (approximation only): `(true_objective_value - pwl_objective_value) / true_objective_value`.
          When the model was solved to optimality, this is at least the relative optimality gap
          `(true_objective_value - OPT) / true_objective_value` of the returned solution, where `OPT` is the optimal least-squares objective value.
        - `"incumbent_true_objective_value"`: if the solver stopped at the time limit with a feasible incumbent,
          the least-squares objective value of this incumbent, computed exactly from its paths and weights.

        If the given-weights safety is deferred (`given_weights_safety_deferral_time`, default 2 s), the model is first
        solved without it, and rebuilt with it only if this first solve does not finish (see
        [Solver options and optimizations](solver-options-optimizations.md), Section 2.5g).
        """
        # Proven infeasible by a small-k loss dynamic program (see utils/smallklossdispatch.py): no (M)ILP to solve
        if getattr(self, "_smallk_loss_infeasible", False):
            return False
        if getattr(self, "_loss_local_search_deferred", False):
            return self._solve_loss_local_search_deferred()
        if getattr(self, "_given_weights_safety_deferred", False):
            return self._solve_given_weights_safety_deferred()
        self._sparse_upper_bound_solve_start = time.perf_counter()
        self._set_sparse_upper_bound_mip_start()
        solved = super().solve()
        if not solved and getattr(self, "_sparse_upper_bound_cutoff", None) is not None and self.external_solution_paths is None \
                and self.solver.get_model_status() in ("kInfeasible", "kUnboundedOrInfeasible"):
            return self._solve_without_sparse_upper_bound_cutoff()
        if solved:
            true_objective_value = self._install_better_heuristic_solution(self.get_objective_value())
            self.solve_statistics["true_objective_value"] = true_objective_value
            # (a solution proven optimal by the certificate of the nearest flow is not one of the approximation)
            if self.solve_statistics["approximate"]:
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
                    self.get_incumbent_solution_paths(), self._get_rounded_path_weights()
                )
            except Exception as e:
                utils.logger.warning(f"{__name__}: could not compute the objective value of the incumbent: {e}")
        return solved

    def _get_rounded_path_weights(self) -> list:
        """Returns the path weights of the current solver values (rounded, for integer weights)."""
        if self.solution_weights_superset is None:
            weights_sol_dict = self.solver.get_values(self.path_weights_vars)
        else:
            weights_sol_dict = {i: self.solution_weights_superset[i] for i in range(self.k)}

        return [
            (
                round(weights_sol_dict[i])
                if self.weight_type == int
                else float(weights_sol_dict[i])
            )
            for i in range(self.k)
        ]

    def _get_least_squares_objective(self, paths, weights):
        """
        Returns the least-squares objective value of the given (internal) paths and weights, computed exactly:
        the sum over the non-ignored edges of the error scaling factor times the squared error, plus `additional_edges_lambda`
        times the number of additional edges used by some path.
        """
        explained_flows = self._get_explained_flows(paths, weights)

        # sum of scaled squared edge errors
        edge_errors_obj = sum(
            self.edge_error_scaling.get((u, v), 1) * (self.G[u][v][self.flow_attr] - explained_flows[(u, v)]) ** 2
            for (u, v) in self.edge_indexes_basic
        )

        additional_edges_obj = 0
        if self.additional_edges_lambda > 0 and len(self.additional_edges) > 0:
            used_edges = {edge for path in paths for edge in zip(path[:-1], path[1:])}
            additional_edges_obj = self.additional_edges_lambda * len(used_edges & set(self.additional_edges))

        return edge_errors_obj + additional_edges_obj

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

    def _get_explained_flows(self, paths, weights) -> dict:
        """
        Returns a dict mapping every edge of the (internal) graph to the sum of the weights of the paths going through it.
        """
        explained_flows = {(u, v): 0 for (u, v) in self.G.edges()}
        for path, weight in zip(paths, weights):
            for edge in zip(path[:-1], path[1:]):
                explained_flows[edge] += weight
        return explained_flows

    def get_solution(self, remove_empty_paths=True):
        """
        Retrieves the solution for the k-Least Squares problem.

        If the solution has already been computed and cached as `self.solution`, it returns the cached solution.
        Otherwise, it checks if the problem has been solved, computes the solution paths, weights, errors
        and caches the solution.


        Returns
        -------
        - `solution: dict`

            A dictionary containing the solution paths (key `"paths"`) and their corresponding weights (key `"weights"`),
            and the edge errors (key `"edge_errors"`), which are the absolute values $|f_e - \\phi_e|$
            of the residuals of the non-ignored edges (so the objective is the sum of the scaled squares of these errors).

        Raises
        -------
        - `exception` If model is not solved.
        """

        if self._solution is not None:
            return self._remove_empty_paths(self._solution) if remove_empty_paths else self._solution

        self.check_is_solved()

        self.path_weights_sol = self._get_rounded_path_weights()

        # The errors are computed exactly from the solution paths and weights
        paths_internal = self.get_solution_paths()
        explained_flows = self._get_explained_flows(paths_internal, self.path_weights_sol)
        self.edge_errors_sol = {}
        for (u, v) in self.edge_indexes_basic:
            error = abs(self.G[u][v][self.flow_attr] - explained_flows[(u, v)])
            self.edge_errors_sol[(u, v)] = round(error) if self.weight_type == int and float(error).is_integer() else float(error)

        if self.flow_attr_origin == "edge":
            self._solution = {
                "paths": paths_internal,
                "weights": self.path_weights_sol,
                "edge_errors": self.edge_errors_sol # This is a dictionary with keys (u,v) and values the error on the edge (u,v)
            }
        elif self.flow_attr_origin == "node":
            self._solution = {
                "_paths_internal": paths_internal,
                "paths": self.G_internal.get_condensed_paths(paths_internal),
                "weights": self.path_weights_sol,
                "edge_errors": self.edge_errors_sol # This is a dictionary with keys (u,v) and values the error on the edge (u,v)
            }

        return self._remove_empty_paths(self._solution) if remove_empty_paths else self._solution

    def is_valid_solution(self, tolerance=0.001):
        """
        Checks if the solution is valid, by comparing the flow from paths with the residuals of the model, and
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
        - The solution is considered valid if, for every non-ignored edge, the flow value of the edge minus the flow from paths
            equals (up to `tolerance * num_paths_on_edges[(u, v)]`) the residual value in the solver, and
            if the exact objective value of the solution equals the solver objective value (for the exact model), or
            is at least the solver objective value (for the piecewise-linear approximation, which under-estimates the squares),
            up to a relative `tolerance`.
        - If a heuristic solution replaced the solution of the solver (the use `"final_solution"` of the optimization
            option `"optimize_with_sparse_upper_bound"`), the residuals are not compared with those of the solver.
        """

        if self._solution is None:
            self.get_solution()

        solution_paths = self._solution.get("_paths_internal", self._solution["paths"])
        solution_weights = self._solution["weights"]
        explained_flows = self._get_explained_flows(solution_paths, solution_weights)
        num_paths_on_edges = self._get_explained_flows(solution_paths, [1] * len(solution_paths))
        residuals_sol = self.solver.get_values(self._model_residual_vars)

        for (u, v) in self.edge_indexes_basic:
            if getattr(self, "_heuristic_solution_installed", False):
                # The solution is a heuristic one of smaller least-squares objective than the solution of the solver
                # (see _install_better_heuristic_solution()): the variables of the solver hold the latter
                break
            residual = self.G[u][v][self.flow_attr] - explained_flows[(u, v)]
            # (the residual variable of its group, see _compute_residual_groups())
            residual_sol = residuals_sol[self._residual_representative[(u, v)]]
            if abs(residual - residual_sol) > tolerance * max(1, num_paths_on_edges[(u, v)]):
                utils.logger.debug(
                    f"{__name__}: Invalid solution for edge ({u}, {v}): "
                    f"flow value {self.G[u][v][self.flow_attr]} - weight from paths {explained_flows[(u, v)]} "
                    f"!= residual {residual_sol} (tolerance: {tolerance * max(1, num_paths_on_edges[(u, v)])})"
                )
                return False

        # Every subpath constraint must be covered by a path of weight at least subpath_constraints_min_weight
        if not self._verify_subpath_constraints_min_weight(solution_paths, solution_weights, self.weight_type, tolerance):
            return False

        objective_value = self.get_objective_value()
        solver_objective_value = self.solver.get_objective_value()
        obj_tolerance = tolerance * max(1.0, abs(objective_value))
        if self.additional_edges_lambda > 0 and len(self.additional_edges) > 0:
            # Add tolerance for the additional edges penalty term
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
        Returns the least-squares objective value of the solution, computed exactly from the solution paths and weights:
        the sum over the non-ignored edges of the error scaling factor times the squared error, plus `additional_edges_lambda`
        times the number of additional edges used by some path.

        For the piecewise-linear approximation, this is the true objective value of the returned solution
        (and not the objective value of the piecewise-linear model, which is in `solve_statistics["pwl_objective_value"]`).
        """

        self.check_is_solved()

        solution = self.get_solution(remove_empty_paths=False)
        return self._get_least_squares_objective(solution.get("_paths_internal", solution["paths"]), solution["weights"])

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

    # Hooks of the zero-error certificate (see utils/exactflow.py)
    def _exact_flow_weight_ub(self) -> float:
        return self.w_max

    def _install_exact_flow_certificate(self, paths: list, weights: list, errors: dict):
        """
        The solution `paths` (k paths of `self.G`) with `weights` becomes the solution of the model, without an (M)ILP.
        The variables are dicts of their values, read by `exactflow.CertifiedSolver.get_values()`.
        """
        self.external_solution_paths = [list(p) for p in paths]
        self.path_weights_vars = {i: w for i, w in enumerate(weights)}
        explained = self._get_explained_flows(self.external_solution_paths, weights)
        self._model_residual_vars = {e: self.G.edges[e][self.flow_attr] - explained[e] for e in self.edge_indexes_basic}
        self._residual_representative = {e: e for e in self.edge_indexes_basic}
        exactflow.install_solver(self, self._get_least_squares_objective(self.external_solution_paths, weights))

    # Hooks of ObjectiveBoundPathsMixin (see utils/objectivebound.py); the bounds of the weights and products are w_max
    def _objective_bound_solution_walks_and_weights(self):
        solution = self.get_solution(remove_empty_paths=False)
        return solution.get("_paths_internal", solution["paths"]), list(solution["weights"])

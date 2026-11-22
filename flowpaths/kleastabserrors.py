import math
import networkx as nx
import flowpaths.stdag as stdag
import flowpaths.abstractpathmodeldag as pathmodel
import flowpaths.utils as utils
from flowpaths.utils import automode
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import contraction
from flowpaths.utils import componentsplit
from flowpaths.utils import timebudget
from flowpaths.utils import preprocessingcache
from flowpaths.utils import objectivebound
from flowpaths.utils import subpathused
from flowpaths.utils import exactflow
from flowpaths.utils import smallklossdispatch, lossnumbers
from flowpaths.utils import solverwrapper as sw
from flowpaths.utils import annotatedpaths
from flowpaths.utils import pathselection
from flowpaths.utils import givenweightquotient
import copy


class kLeastAbsErrors(objectivebound.ObjectiveBoundPathsMixin, pathmodel.AbstractPathModelDAG):
    # The model supports the unitig contraction (see flowpaths/utils/contraction.py)
    supports_contraction = True
    # A linear objective to minimize: the optimization option "objective_cutoff" applies (see NumPathsOptimization)
    supports_objective_cutoff = True
    # The paths not fixed by safety are interchangeable, so they can be ordered by weight (see AbstractPathModelDAG._apply_symmetry_breaking_weight_order)
    supports_symmetry_breaking_weight_order = True

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        k: int | None,
        flow_attr_origin: str = "edge",
        weight_type: type = float,
        subpath_constraints: list = [],
        subpath_constraints_coverage: float = 1.0,
        subpath_constraints_coverage_length: float = None,
        subpath_constraints_drop_critical: bool | dict = False,
        subpath_constraints_used: float = 1.0,
        subpath_constraints_used_length: float = None,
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
        annotated_paths: list = None,
        novel_path_penalty: float = 0.0,
        novel_path_min_relative_weight: float = 0.0,
        annotated_paths_cover_constraints: bool | str = True,
        annotated_constraints_min_weight: float = 1.0,
        annotated_paths_weights: list = None,
        novel_path_required_subpaths: list = None,
        novel_path_forbidden_nodes: list = None,
        novel_path_exclusive_node_sets: list = None,
        novel_path_reference_flow: float = None,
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

        - `weight_type: int | float`, optional
            
            The type of the path weights (`int` or `float`). Absolute-error variables are continuous.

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

        - `subpath_constraints_min_weight: float`, optional

            The minimum weight of a solution path covering a subpath constraint (so that a path of weight 0 cannot cover it).
            Default is `None`, meaning 1 if `weight_type` is `int`, and 100 times the solver tolerance (1e-4 by default) if `weight_type` is `float`.

        - `length_attr: str`, optional
            
            The attribute name from where to get the edge lengths (or node length, if `flow_attr_origin` is `"node"`). Defaults to `None`.
            
            - If set, then the subpath lengths (above) are in terms of the edge/node lengths specified in the `length_attr` field of each edge/node.
            - If set, and an edge/node has a missing edge length, then it gets length 1.
        
        - `elements_to_ignore: list`, optional

            List of edges (or nodes, if `flow_attr_origin` is `"node"`) to ignore when adding constrains on flow explanation by the weighted paths. 
            Default is an empty list. See [ignoring edges documentation](ignoring-edges.md)

        - `error_scaling: dict`, optional
            
            Dictionary `edge: factor` (or `node: factor`, if `flow_attr_origin` is `"node"`)) storing the error scale factor (in [0,1]) of every edge, which scale the allowed difference between edge/node weight and path weights.
            Default is an empty dict. If an edge/node has a missing error scale factor, it is assumed to be 1. The factors are used to scale the 
            difference between the flow value of the edge/node and the sum of the weights of the paths going through the edge/node. See [ignoring edges documentation](ignoring-edges.md)
        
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
            Then every edge (except the ignored ones, and the additional ones) is trusted for safety, since it appears in every solution.

        - `objective_upper_bound: float`, optional

            An upper bound $U$ on the optimal objective value, for example the objective value of a feasible solution. Default is `None`.
            Every edge $e$ (not ignored) with $c_e \\cdot f_e > U$, where $c_e$ is its error scaling factor and $f_e$ its flow value,
            is covered by a path of positive weight in every optimal solution (otherwise its error alone would be $c_e f_e > U$),
            so these edges are trusted for safety. If the model also finds a better upper bound (see the optimization option
            `optimize_with_objective_bound_trusted_edges` in the [optimizations documentation](solver-options-optimizations.md#2-optimizations)),
            the smallest one is used.

            !!! warning "Global optimality"
                If $U$ is smaller than the optimum, the model can return a suboptimal solution, or no solution.

        - `annotated_paths: list`, optional (research option, changes the problem; flowpaths-paper notes/51)

            Source-to-sink paths of `G` (lists of nodes) given in advance, e.g. annotated transcripts. Each gets its own
            weight $w_a \geq 0$ (a continuous variable, no path variables), and the explained flow of an edge is
            $\sum_{a \ni e} w_a + \sum_{i} w_i x_{e,i}$; then `k` is the number of **free** (novel) paths and may be 0.
            The subpath constraints contained in an annotated path are dropped (`annotated_paths_cover_constraints`).
            Only the optimizations that stay sound with the annotated term are applied (see `flowpaths/utils/annotatedpaths.py`).
            The solution has the key `"annotated"`: `{"paths": ..., "weights": ...}` (aligned with the input).

        - `novel_path_penalty: float`, optional

            With `annotated_paths`: a cost $\lambda$ added to the objective for every free path of positive weight. Default 0.

        - `novel_path_min_relative_weight: float`, optional

            With `annotated_paths`: a free path of positive weight has weight at least this fraction of the total flow (the
            sum of the flow values out of the sources of the graph). Default 0.

        - `annotated_paths_cover_constraints: bool | str`, optional

            With `annotated_paths`: drop the subpath constraints contained in some annotated path (default `True`); with
            `"weight"`, also require that the annotated paths containing a dropped constraint have total weight at least
            `annotated_constraints_min_weight` (default 1), like the assignment of a read to the compatible annotated
            transcripts; with `False`, every constraint must be covered by a free path.

        - `annotated_paths_weights: list`, optional

            With `annotated_paths`: per annotated path, `None` (its weight is free), a number (its weight is fixed to it),
            or a pair `(lb, ub)` (its weight is in [lb, ub]); e.g. the abundances estimated by a read assignment.

        - `novel_path_required_subpaths: list`, optional

            With `annotated_paths`: a list of groups of subpaths (lists of nodes); every free path of positive weight
            contains at least one subpath of every group (e.g. the read paths that support a novel transcript).

        - `novel_path_forbidden_nodes: list`, optional

            With `annotated_paths`: no free path of positive weight goes through these nodes.

        - `novel_path_exclusive_node_sets: list`, optional

            With `annotated_paths`: a free path of positive weight goes through nodes of at most one of these sets.
            These three rules restrict only the free paths of positive weight (see `flowpaths/utils/annotatedpaths.py`).

        - `novel_path_reference_flow: float`, optional

            With `annotated_paths`: the flow F of `novel_path_min_relative_weight` (default: the total flow of `G`). Set
            by the residual reformulation and the component split, whose graphs are not the input graph.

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
    
        utils.logger.info(f"{__name__}: START initialized with graph id = {utils.fpid(G)}, k = {k}")
        # E56: the time limit of solver_options is the budget of the whole model, from here (see utils/timebudget.py)
        timebudget.start(self, solver_options)

        # Validates objective_upper_bound, and stores the arguments (to rebuild the model, see the incumbent phase in solve())
        self._init_objective_bound(objective_upper_bound, locals())

        # Annotation-aware decomposition (see flowpaths/utils/annotatedpaths.py, flowpaths-paper notes/51)
        self.annotated_mode = annotated_paths is not None
        self.annotated_k_zero = False
        self.novel_path_penalty = float(novel_path_penalty)
        self.novel_path_min_relative_weight = float(novel_path_min_relative_weight)
        self.annotated_paths_input = None
        if self.annotated_mode:
            annotatedpaths.check_parameters(__name__, annotated_paths, novel_path_penalty, novel_path_min_relative_weight, k)
            annotatedpaths.check_cover_mode(annotated_paths_cover_constraints, annotated_constraints_min_weight)
            if solution_weights_superset is not None:
                raise ValueError("annotated_paths cannot be combined with solution_weights_superset")
            if cover_every_edge:
                raise ValueError("annotated_paths cannot be combined with cover_every_edge")
            self.annotated_paths_input = [list(p) for p in annotated_paths]
            annotatedpaths.check_weights_and_rules(annotated_paths, annotated_paths_weights, novel_path_required_subpaths,
                                                   novel_path_forbidden_nodes, novel_path_exclusive_node_sets)
            self.annotated_paths_weights_input = None if annotated_paths_weights is None else list(annotated_paths_weights)
            # The options as given (the residual reformulation passes them to its model, see annotatedpaths.setup_residual)
            self._annotated_user_optimization_options = dict(optimization_options) if optimization_options else {}
            self.novel_path_reference_flow = novel_path_reference_flow
            # The objective-bound machinery evaluates solutions without the annotated term: not used
            # (except T(U) restricted to the free paths, annotatedpaths.apply_objective_bound_trusted_edges)
            self.annotated_objective_upper_bound = self.objective_upper_bound
            self.objective_upper_bound = None
            if k == 0:
                self.annotated_k_zero = True
                k = 1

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
        
        # notes/38: drop the subpath constraints that alone force an extra path (not exact; off by default)
        from flowpaths.utils import criticalconstraints
        subpath_constraints, self._subpath_constraints_dropped = criticalconstraints.apply_drop_option(
            subpath_constraints_drop_critical, G, subpath_constraints,
            "node" if flow_attr_origin == "node" else "edge", flow_attr, elements_to_ignore, __name__)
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

            error_scaling_internal = {self.G_internal.get_expanded_edge(node): error_scaling[node] for node in error_scaling}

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

        # Add additional edges to the internal graph
        self.G_internal.add_edges_from(additional_edges_internal, **{self.flow_attr: 0})
        lossnumbers.normalize_graph(self.G_internal, self.flow_attr)

        # With the cache shared by the models of a loop over k (see utils/preprocessingcache.py), the stDAG is built once
        self.G = preprocessingcache.cached_st_graph(
            preprocessingcache.get_cache(optimization_options), "stdag",
            lambda: stdag.stDAG(self.G_internal, additional_starts=additional_starts_internal, additional_ends=additional_ends_internal))
        self.subpath_constraints = subpath_constraints_internal
        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)
        self.trusted_edges_for_safety = trusted_edges_for_safety_internal
        self.additional_edges = additional_edges_internal
        if self.annotated_mode:
            annotated_expanded = annotatedpaths.expand_paths(self, G, self.annotated_paths_input, self.flow_attr_origin)
            annotatedpaths.check_source_sink(self, annotated_expanded)
            self.annotated_constraints_dropped = 0
            self.annotated_cover_mode = annotated_paths_cover_constraints
            self.annotated_constraints_min_weight = float(annotated_constraints_min_weight)
            self.annotated_constraint_groups = []
            if annotated_paths_cover_constraints:
                self.subpath_constraints, self.annotated_constraints_dropped, self.annotated_constraint_groups = \
                    annotatedpaths.drop_covered_constraints(self.subpath_constraints, annotated_expanded)
            self.trusted_edges_for_safety = []
        self.edge_error_scaling = {edge: lossnumbers.native_scalar(value)
                                   for edge, value in error_scaling_internal.items()}
        # If the error scaling factor is 0, we ignore the edge
        self.edges_to_ignore |= {edge for edge, factor in self.edge_error_scaling.items() if factor == 0}
        
        # Checking that every entry in self.error_scaling is between 0 and 1
        for key, value in error_scaling.items():
            if value < 0 or value > 1:
                utils.logger.error(f"{__name__}: Error scaling factor for {key} must be between 0 and 1.")
                raise ValueError(f"Error scaling factor for {key} must be between 0 and 1.")

        if weight_type not in [int, float]:
            utils.logger.error(f"{__name__}: weight_type must be either int or float, not {weight_type}")
            raise ValueError(f"weight_type must be either int or float, not {weight_type}")
        self.weight_type = weight_type


        # Partially used subpath constraints (see flowpaths/utils/subpathused.py): whether some may be left out
        self.subpath_constraints_used = subpath_constraints_used
        self.subpath_constraints_used_length = subpath_constraints_used_length
        constraints_relaxed = subpathused.relaxed_for(
            self.G, self.subpath_constraints, length_attr, subpath_constraints_used, subpath_constraints_used_length, __name__)
        constraints_hold = len(self.subpath_constraints) > 0 and not constraints_relaxed and (
            subpathused.full_coverage(self.G, self.subpath_constraints, subpath_constraints_coverage, subpath_constraints_coverage_length, length_attr))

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
                subpath_constraints_used=subpath_constraints_used,
                subpath_constraints_used_length=subpath_constraints_used_length,
                length_attr=length_attr,
                solver_options=timebudget.solver_options(self, solver_options),
                # If the constrained width is not found within the time limit: the best cover found, or the width
                # without the constraints (E27, see stDAG.get_width / stDiGraph.get_width)
                on_timeout="fallback",
            ))
            utils.logger.info(f"{__name__}: k received as None, we set it to {self.k} (graph width)")

        self.original_k = self.k
        self.solution_weights_superset = solution_weights_superset
        # We copy the optimization options, since we change some of them below (e.g. for given weights)
        # A copy of the options. With the auto mode (optimization_options={"mode": "auto"}, see utils/automode.py), the
        # options that the user did not set are chosen from features of the graph; the models created internally receive
        # the resolved options (without "mode")
        self.optimization_options = automode.apply_auto_mode(
            self, self.G, optimization_options, flow_attr=self.flow_attr, weight_type=self.weight_type, k=self.k,
            constraints=self.subpath_constraints,
            full_coverage=subpathused.full_coverage(self.G, self.subpath_constraints, subpath_constraints_coverage, subpath_constraints_coverage_length, length_attr),
            constraints_relaxed=constraints_relaxed,
            smallk_loss_counted_constraints=(subpath_constraints_coverage == 1
                and subpath_constraints_coverage_length is None and subpath_constraints_used == 1
                and subpath_constraints_used_length is None
                and (subpath_constraints_min_weight is None or
                     isinstance(subpath_constraints_min_weight, (int, float)) and subpath_constraints_min_weight == 1)),
            edges_to_ignore=self.edges_to_ignore, error_scaling=self.edge_error_scaling, given_weights=self.solution_weights_superset,
            solver=(solver_options or {}).get("external_solver", sw.SolverWrapper.external_solver))
        if self.annotated_mode:
            # (without annotated paths, the component split stays: see annotatedpaths.can_split)
            annotatedpaths.restrict_options(self.optimization_options,
                                            keep_component_split=len(self.annotated_paths_input) == 0)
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
        if self.annotated_mode:
            annotatedpaths.setup(self, annotated_expanded)
            self.annotated_total_flow = annotatedpaths.total_flow(self) if novel_path_reference_flow is None \
                else float(novel_path_reference_flow)
            annotatedpaths.setup_rules(self, G, novel_path_required_subpaths, novel_path_forbidden_nodes,
                                       novel_path_exclusive_node_sets, self.flow_attr_origin)

        self.pi_vars = {}
        self.path_weights_vars = {}
        self.edge_errors_vars = {}

        self.path_weights_sol = None
        self.edge_errors_sol = None
        self._solution = None
        self._lowerbound_k = None

        self.solve_statistics = {}
        if self._subpath_constraints_dropped is not None:
            self.solve_statistics["subpath_constraints_dropped"] = self._subpath_constraints_dropped
        automode.record_report(self)
        
        # If we get subpath constraints, and the coverage fraction is 1
        # then we know their edges must appear in the solution, so we add their edges to the trusted edges for safety
        # (not if some constraints may be left out, see flowpaths/utils/subpathused.py)
        self.optimization_options["trusted_edges_for_safety"] = set(self.trusted_edges_for_safety or [])
        # (annotated mode: the remaining constraints, not contained in an annotated path, lie in the free paths, so their
        # edges are trusted for the safety of the free paths; see flowpaths/utils/annotatedpaths.py)
        if constraints_hold:
            for constraint in self.subpath_constraints:
                self.optimization_options["trusted_edges_for_safety"].update(constraint)
        # If every edge must be covered, then every edge (except the ignored ones, and the additional ones) appears in every solution
        if self.cover_every_edge:
            self.optimization_options["trusted_edges_for_safety"].update(
                edge for edge in self.G.edges() if edge not in self.edges_to_ignore and edge not in self.additional_edges
            )
        self.optimization_options["trusted_edges_for_safety"].difference_update(self.additional_edges)

        # Error models on exact flows (see utils/exactflow.py): the options, and the product flow conservation gate
        exactflow.init_options(self, self.optimization_options)
        exactflow.apply_pfc_gate(self, self.optimization_options, type(self).optimize_with_product_flow_conservation)

        # Call the constructor of the parent class AbstractPathModelDAG
        super().__init__(
            self.G, 
            self.k,
            subpath_constraints=self.subpath_constraints, 
            subpath_constraints_coverage=self.subpath_constraints_coverage, 
            subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
            subpath_constraints_min_weight=subpath_constraints_min_weight,
            subpath_constraints_used=subpath_constraints_used,
            subpath_constraints_used_length=subpath_constraints_used_length,
            length_attr=self.length_attr,
            given_weights=self.solution_weights_superset,
            optimization_options=self.optimization_options,
            solver_options=solver_options,
            solve_statistics=self.solve_statistics
        )

        # Exact loss DP, before any solver or component models are built.
        if smallklossdispatch.try_solve(self, squared=False,
                                       boundary_changes=bool(additional_starts or additional_ends)):
            return

        # Zero-error certificate on exact flows (see utils/exactflow.py): solved without an (M)ILP
        if not self.annotated_mode and exactflow.try_certificate(self):
            return

        # Annotated mode with fixed annotated weights: the free paths decompose the residual f - sum_a w_a a, as a model
        # of its own with the usual optimizations (see annotatedpaths.setup_residual)
        if self.annotated_mode and annotatedpaths.setup_residual(self):
            return

        # Annotated mode without annotated paths, every used free path one of given source-to-sink paths: the
        # path-selection model (opt-in, see flowpaths/utils/pathselection.py)
        if self.annotated_mode and pathselection.setup_selection(self):
            return

        if givenweightquotient.setup(self):
            return

        # Solve the weakly connected components of the graph separately, if possible (see utils/componentsplit.py)
        if (not self.annotated_mode or annotatedpaths.can_split(self)) and componentsplit.setup_component_split(self):
            return

        # Adds to the trusted edges those forced by an upper bound on the objective value (see ObjectiveBoundTrustedEdgesMixin).
        # This is done after the component split (whose models compute their own upper bounds, for their own k),
        # and before the safety optimizations are applied in create_solver_and_paths()
        if self.annotated_mode:
            annotatedpaths.apply_objective_bound_trusted_edges(self)
        else:
            self._apply_objective_bound_trusted_edges()

        # This method is called from the super class AbstractPathModelDAG
        self.create_solver_and_paths()

        # This method is called from the current class 
        if self.solution_weights_superset is not None:
            self._encode_leastabserrors_decomposition_with_given_weights()
        else:
            self._encode_leastabserrors_decomposition()
            self._apply_symmetry_breaking_weight_order(self.path_weights_vars)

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
        if self.annotated_mode:
            # A bound sound with the annotated term (see annotatedpaths.free_weight_ub)
            self.path_weights_ub = annotatedpaths.free_weight_ub(self)
            annotatedpaths.encode_variables(self)

        # pi vars from https://arxiv.org/pdf/2201.10923 page 14
        self.pi_vars = self.solver.add_variables(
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
        if self.annotated_mode:
            annotatedpaths.encode_novelty(self, self.path_weights_vars, self.path_weights_ub)

        self.edge_indexes_basic = [(u,v) for (u,v) in self.G.edges() if (u,v) not in self.edges_to_ignore and (u,v) not in self.additional_edges]
        # The error variables, one for every edge of the model graph and every distinct flow value of the edges attached to it
        self._compute_edge_error_groups()
        
        # With optimize_with_tight_weight_bounds, the error on an edge (u,v) is at most max(f(u,v), explained flow - f(u,v)), 
        # where the explained flow is at most self.k * self.path_weights_ub
        self.edge_errors_vars = self.solver.add_variables(
            [representative for (_, _, _, representative) in self._edge_error_groups],
            name_prefix="ee",
            lb=0,
            ub={
                (u, v): max(self.G[u][v][self.flow_attr], self.k * self.path_weights_ub - self.G[u][v][self.flow_attr])
                if self.optimize_with_tight_weight_bounds else self.w_max
                for (u, v) in self.edge_indexes_basic
            } if not self.annotated_mode else {
                # the explained flow is at most k * ub + the sum of the bounds of the annotated paths through the edge
                (u, v): max(self.G[u][v][self.flow_attr], self.k * self.path_weights_ub
                            + sum(self.annotated_weight_ub[a] for a in self.annotated_of_edge.get((u, v), ()))
                            - self.G[u][v][self.flow_attr])
                for (u, v) in self.edge_indexes_basic
            },
            var_type="continuous",
        )

        for u, v in self.G_model.edges():
            error_groups = self._edge_error_groups_of_model_edge.get((u, v), [])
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
                    name=f"10_u={u}_v={v}_i={i}",
                )

            # Encoding the error on the edge (u, v) as the difference between 
            # the flow value of the edge and the sum of the weights of the paths that go through it (pi variables)
            # If we minimize the sum of edge_errors_vars, then we are minimizing the sum of the absolute errors.
            # With contraction, the edges of self.G attached to (u, v) with the same flow value share their error variable.
            # With annotated paths, their weights are added to the explained flow (the same on all these edges)
            annotated = annotatedpaths.annotated_sum(self, annotatedpaths.model_edge_terms(self, (u, v))) \
                if self.annotated_mode else 0
            for index, (_, f_u_v, _, representative) in enumerate(error_groups):
                suffix = "" if index == 0 else f"_{index}"
                self.solver.add_constraint(
                    f_u_v - sum(self.pi_vars[(u, v, i)] for i in range(self.k)) - annotated <= self.edge_errors_vars[representative],
                    name=f"9aa_u={u}_v={v}_i={i}{suffix}",
                )

                self.solver.add_constraint(
                    self.solver.quicksum(self.pi_vars[(u, v, i)] for i in range(self.k)) + annotated - f_u_v <= self.edge_errors_vars[representative],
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
            self.contraction, self.flow_attr, self.edges_to_ignore, self.additional_edges, self.edge_error_scaling)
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
        
        self.edge_errors_vars = self.solver.add_variables(
            [representative for (_, _, _, representative) in self._edge_error_groups],
            name_prefix="ee",
            lb=0,
            ub={representative: max(f_u_v, sum(self.solution_weights_superset) - f_u_v)
                for (_, f_u_v, _, representative) in self._edge_error_groups},
            var_type="continuous",
        )

        for (u, v), f_u_v, _, representative in self._edge_error_groups:
            # Encoding the error on the edge (u, v) as the difference between 
            # the flow value of the edge and the sum of the weights of the paths that go through it (pi variables)
            # If we minimize the sum of edge_errors_vars, then we are minimizing the sum of the absolute errors.
            suffix = "" if representative == (u, v) else f"_{representative[0]}_{representative[1]}"
            self.solver.add_constraint(
                f_u_v - self.solver.quicksum(self.solution_weights_superset[i] * self.edge_vars[(u, v, i)] for i in range(self.k)) <= self.edge_errors_vars[representative],
                name=f"9aa_u={u}_v={v}{suffix}",
            )

            self.solver.add_constraint(
                -f_u_v + self.solver.quicksum(self.solution_weights_superset[i] * self.edge_vars[(u, v, i)] for i in range(self.k)) <= self.edge_errors_vars[representative],
                name=f"9ab_u={u}_v={v}{suffix}",
            )

        # We state that at most self.original_k paths can be used
        self.solver.add_constraint(            
            self.solver.quicksum(
                self.solver.quicksum(
                        self.edge_vars[(self.G_model.source, v, i)]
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

        It sets `self._additional_edge_groups` (a list of tuples `(model edge, representative, number of edges)`) and 
        `self._additional_edge_representative` (the representative of every additional edge).
        """
        self._additional_edge_groups, self._additional_edge_representative = contraction.get_additional_edge_groups(
            self.contraction, self.additional_edges)

    def _encode_objective(self):
        # Create binary variables to track if each additional edge is used by at least one path
        # (one variable for all the additional edges attached to the same edge of the model graph)
        self._compute_additional_edge_groups()
        self.additional_edges_used_vars = {}
        if len(self.additional_edges) > 0:
            self.additional_edges_used_vars = self.solver.add_variables(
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
                        self.additional_edges_used_vars[representative] >= self.edge_vars[(u, v, i)],
                        name=f"edge_used_constraint_u={u}_v={v}_i={i}",
                    )

        self.solver.set_objective(
            self.solver.quicksum(
                self.edge_errors_vars[representative] * factor if factor != 1 else self.edge_errors_vars[representative]
                for (_, _, factor, representative) in self._edge_error_groups)
            + self.additional_edges_lambda
            * self.solver.quicksum(
                    self.additional_edges_used_vars[representative] * count if count != 1 else self.additional_edges_used_vars[representative]
                    for (_, representative, count) in self._additional_edge_groups
            )
            + (annotatedpaths.novelty_objective(self) if self.annotated_mode else 0),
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
                    self.edge_vars[(u, v, i)] for i in range(self.k)
                ) >= 1,
                name=f"cover_edge_u={u}_v={v}",
            )

    def _remove_empty_paths(self, solution):
        """
        Removes empty paths from the solution. Empty paths are those with 0 or 1 nodes.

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
        non_empty_paths = []
        non_empty_weights = []
        for path, weight in zip(solution["paths"], solution["weights"]):
            if len(path) > 1:
                non_empty_paths.append(path)
                non_empty_weights.append(weight)

        solution_copy["paths"] = non_empty_paths
        solution_copy["weights"] = non_empty_weights
        return solution_copy

    def _component_split_adapter(self):
        # Hook of the component split (see flowpaths/utils/componentsplit.py, called from the constructor)
        return componentsplit.kLeastAbsErrorsAdapter()

    def solve(self) -> bool:
        if getattr(self, "_smallk_loss_infeasible", False):
            return False
        return super().solve()

    def _install_exact_flow_certificate(self, paths: list, weights: list, errors: dict):
        self._install_loss_solution(paths, weights, errors)

    def _install_loss_solution(self, paths: list, weights: list, errors: dict):
        """
        Installer shared by exact-flow certificates and exact loss DP: the solution `paths` (k paths of
        `self.G`) with `weights` and the edge `errors` becomes the solution of the model, without an (M)ILP. The
        variables are dicts of their values, read by `exactflow.CertifiedSolver.get_values()`.
        """
        self.external_solution_paths = [list(p) for p in paths]
        self.path_weights_vars = {i: w for i, w in enumerate(weights)}
        self.edge_indexes_basic = [(u, v) for (u, v) in self.G.edges() if (u, v) not in self.edges_to_ignore and (u, v) not in self.additional_edges]
        self._compute_edge_error_groups()
        self.edge_errors_vars = {representative: errors.get(representative, 0) for (_, _, _, representative) in self._edge_error_groups}
        self._compute_additional_edge_groups()
        self.additional_edges_used_vars = {representative: 0 for (_, representative, _) in self._additional_edge_groups}
        objective = sum(self.edge_error_scaling.get(e, 1) * errors.get(e, 0) for e in self.edge_indexes_basic)
        exactflow.install_solver(self, objective)

    def get_solution(self, remove_empty_paths=True):
        """
        Retrieves the solution for the flow decomposition problem.

        If the solution has already been computed and cached as `self.solution`, it returns the cached solution.
        Otherwise, it checks if the problem has been solved, computes the solution paths, weights, slacks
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
            if self.annotated_mode and "annotated" not in self._solution:
                # solved on the components (annotated mode without annotated paths, see annotatedpaths.can_split)
                self._solution["annotated"] = {"paths": [], "weights": []}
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
        # Evaluate the mathematical absolute errors of the decoded weights. Integer
        # weights do not make fractional observations integral, and solver residual
        # variables can under-report by the feasibility tolerance.
        explained = {e: 0.0 for e in self.edge_indexes_basic}
        for path, weight in zip(self.get_solution_paths(), self.path_weights_sol):
            for edge in zip(path, path[1:]):
                if edge in explained:
                    explained[edge] += weight
        if self.annotated_mode:
            annotated = annotatedpaths.solution_annotated(self, self.annotated_paths_input)
            for edge, value in annotatedpaths.annotated_flow_of_edges(self, annotated["weights"]).items():
                if edge in explained:
                    explained[edge] += value
        self.edge_errors_sol = {edge: abs(self.G.edges[edge][self.flow_attr] - explained[edge])
                                for edge in self.edge_indexes_basic}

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
        if self.annotated_mode:
            # One dict (not lists aligned with "paths", which the removal of empty paths would filter)
            self._solution["annotated"] = annotatedpaths.solution_annotated(self, self.annotated_paths_input)
            if self.annotated_k_zero:
                self._solution["paths"], self._solution["weights"] = [], []
                self._solution.pop("_paths_internal", None)

        return self._remove_empty_paths(self._solution) if remove_empty_paths else self._solution

    def is_valid_solution(self, tolerance=0.001):
        """
        Checks if the solution is valid by comparing the flow from paths with the flow attribute in the graph edges.

        Raises
        ------
        - ValueError: If the solution is not available (i.e., self.solution is None).

        Returns
        -------
        - bool: True if the solution is valid, False otherwise.

        Notes
        -------
        - `get_solution()` must be called before this method.
        - The solution is considered valid if the flow from paths is equal
            (up to `TOLERANCE * num_paths_on_edges[(u, v)]`) to the flow value of the graph edges.
        """

        if getattr(self, "_component_split", None) is not None:
            return self._component_split.is_valid_solution()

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
        if self.annotated_mode:
            annotated_weights = self._solution["annotated"]["weights"]
            if any(w < self.annotated_weight_lb[a] - tolerance or w > self.annotated_weight_ub[a] + tolerance
                   for a, w in enumerate(annotated_weights)):
                return False
            if not annotatedpaths.check_constraint_cover(self, annotated_weights, tolerance):
                return False
            for e, value in annotatedpaths.annotated_flow_of_edges(self, annotated_weights).items():
                weight_from_paths[e] += value
                num_paths_on_edges[e] += 1
            min_w = self.novel_path_min_relative_weight * self.annotated_total_flow
            if any(tolerance < w < min_w - tolerance for w in solution_weights):
                return False
            if not annotatedpaths.check_rules(self, solution_paths_of_edges, solution_weights, tolerance):
                return False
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
        if self.annotated_mode:
            obj_tolerance += tolerance * (self.num_annotated_paths + len(self.edge_indexes_basic))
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

        """The objective value of the solution (see the definition of the model above)."""
        if getattr(self, "_component_split", None) is not None:
            return self._component_split.get_objective_value()

        self.check_is_solved()

        # sum of scaled edge errors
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
        if self.annotated_mode:
            additional_edges_obj += annotatedpaths.novelty_cost(self, self.get_solution(remove_empty_paths=False)["weights"])
        return edge_errors_obj + additional_edges_obj
    
    def get_lowerbound_k(self):
        """
        A lower bound on the number of paths of a feasible solution. With subpath constraints of full coverage, every
        constraint is a subpath of some path, so k is at least the minimum number of source-sink paths containing all of
        them: one minimum flow over their contiguous blocks (a constraint with gaps is split into its blocks, which only
        relaxes it). With `cover_every_edge`, the cover must also contain every non-ignored, non-additional edge (the
        width of these edges). Otherwise (also with partially used constraints) 1. Used by
        [NumPathsOptimization](numpathsoptimization.md) to start its loop over k.
        """
        if self._lowerbound_k is not None:
            return self._lowerbound_k
        if self.annotated_mode:
            # The free paths alone must cover the remaining constraints; without constraints, 0 free paths
            self._lowerbound_k = annotatedpaths.lowerbound_free_paths(self)
            return self._lowerbound_k
        self._lowerbound_k = 1
        full_coverage = subpathused.constraints_hold_entirely(self)
        constraints = [list(c) for c in (self.subpath_constraints or [])[:getattr(self, "num_input_subpath_constraints", None)]
                       if len(c) > 0]
        # notes/48: with cover_every_edge, every non-ignored, non-additional edge is a required item of the cover
        required = [e for e in self.G.edges() if e not in self.edges_to_ignore and e not in self.additional_edges] \
            if getattr(self, "cover_every_edge", False) else []
        if (full_coverage and len(constraints) > 0) or required:
            if not full_coverage:
                constraints = []
            try:
                from flowpaths.utils import constrainedcovers
                blocks = [block for c in constraints for block in constrainedcovers.contiguous_blocks(c)]
                size, _ = constrainedcovers.edge_min_cover(self.G, required_edges=required, constraints=blocks)
                if size is not None:
                    self._lowerbound_k = max(1, int(size))
            except Exception as e:  # a lower bound only
                utils.logger.debug(f"{__name__}: the constraint cover lower bound failed: {e}")
        return self._lowerbound_k

    def get_objective_upper_bound_for_more_paths(self):
        """With annotated paths: the objective value of the solution (adding free paths of weight 0 keeps it feasible,
        with the same value; the free paths of weight 0 are unrestricted). Otherwise as in ObjectiveBoundTrustedEdgesMixin."""
        if getattr(self, "annotated_mode", False):
            return self.get_objective_value() if self.is_solved() else None
        return super().get_objective_upper_bound_for_more_paths()

    def _objective_bound_is_supported(self) -> bool:
        # With annotated paths, the objective-bound machinery (which evaluates walks and weights without the annotated
        # term) is not used (flowpaths/utils/annotatedpaths.py)
        if getattr(self, "annotated_mode", False):
            return False
        return super()._objective_bound_is_supported()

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

    # Hooks of ObjectiveBoundTrustedEdgesMixin

    # The bounds of the variables, as in _encode_leastabserrors_decomposition()
    def _objective_bound_weight_ub(self) -> float:
        return self._get_path_weights_ub(max_flow_value=self.max_flow_value, weight_type=self.weight_type, default_ub=self.w_max)

    def _objective_bound_product_ub(self, edge) -> float:
        return self._objective_bound_weight_ub()

    def _objective_bound_error_ub(self, edge) -> float:
        if not self.optimize_with_tight_weight_bounds:
            return self.w_max
        flow_value = self.G.edges[edge][self.flow_attr]
        return max(flow_value, self.k * self._objective_bound_weight_ub() - flow_value)

    def _objective_bound_solution_walks_and_weights(self):
        self.get_solution(remove_empty_paths=False)
        return self.get_solution_paths(), list(self.path_weights_sol)

    def _objective_bound_incumbent_walks_and_weights(self):
        weights = self.solver.get_values(self.path_weights_vars)
        return self.get_incumbent_solution_paths(), [weights[i] for i in range(self.k)]

    def get_incumbent_solution_paths(self) -> list:
        # An incumbent can also be a heuristic solution, stored by ObjectiveBoundTrustedEdgesMixin
        """The paths of the incumbent (a feasible, not necessarily optimal solution) stored when the solver stopped at
        the time limit, as paths of the model's graph; this incumbent can also be the solution of a heuristic. To
        report it, use `get_incumbent_solution()`, which gives the paths in the names of the input graph, with weights.
        """
        stored = self._objective_bound_stored_incumbent_walks()
        if stored is not None:
            return [list(walk) for walk in stored]
        return super().get_incumbent_solution_paths()

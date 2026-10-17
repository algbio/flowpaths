import networkx as nx
import flowpaths.stdag as stdag
import flowpaths.abstractpathmodeldag as pathmodel
import flowpaths.utils as utils
from flowpaths.utils import automode
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import contraction
from flowpaths.utils import componentsplit
from flowpaths.utils import subpathused
from flowpaths.utils import timebudget
from flowpaths.utils import preprocessingcache
from flowpaths.utils import exactflow
from flowpaths.utils import annotatedpaths
import copy
import math


class kMinPathError(pathmodel.AbstractPathModelDAG):
    # The model supports the unitig contraction (see flowpaths/utils/contraction.py)
    supports_contraction = True
    # The paths not fixed by safety are interchangeable, so they can be ordered by weight (see AbstractPathModelDAG._apply_symmetry_breaking_weight_order)
    supports_symmetry_breaking_weight_order = True
    # NumPathsOptimization passes the optimum for k paths as `objective_upper_bound` for k + 1 only in annotated mode
    # (T(U) of the free paths, see flowpaths/utils/annotatedpaths.py); without annotated paths the argument is not used
    objective_upper_bound_requires_annotated_paths = True

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        k: int = None,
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
        path_length_ranges: list = [],
        path_length_factors: list = [],
        additional_starts: list = [],
        additional_ends: list = [],
        additional_edges: list = [],
        additional_edges_lambda: float | None = None,
        solution_weights_superset: list = None,
        coverage_decay: float | dict | None = None,
        coverage_decay_anchor: str = "sink",
        optimization_options: dict = None,
        solver_options: dict = None,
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
        objective_upper_bound: float = None,
    ):
        """
        This class implements the k-MinPathError model from 
        Dias, Tomescu, [Accurate Flow Decomposition via Robust Integer Linear Programming](https://doi.org/10.1109/TCBB.2024.3433523), IEEE/ACM TCBB 2024 (see [preprint](https://helda.helsinki.fi/server/api/core/bitstreams/96693568-d973-4b43-a68f-bc796bbeb225/content))

        Given an edge-weighted DAG, this model looks for k paths, with associated weights and slacks, such that for every edge (u,v), 
        the sum of the weights of the paths going through (u,v) minus the flow value of (u,v) is at most 
        the sum of the slacks of the paths going through (u,v). The objective is to minimize the sum of the slacks.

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

        - `weight_type: int | float`, optional
            
            The type of the weights and slacks (`int` or `float`). Default is `float`.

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
            `subpath_constraints_coverage_length` is then the fraction of the total length of the constraint (specified via `length_attr`, see below) needs to appear in some solution path.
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

        - `coverage_decay: float | dict | None`, optional

            The decay of the coverage along the solution paths (e.g. the 5' coverage gradient of long reads, notes/41).
            Default `None`: off (the model is exactly the one without the option, with no extra variables or rows).
            If set, path $i$ explains $w_i \\cdot g_i(e)$ at an edge (or node, if `flow_attr_origin` is `"node"`) $e$,
            instead of $w_i$, where $g_i(e)$ is the product of the decay factors of the elements of path $i$ from $e$
            (included) to the anchor end of the path (see `coverage_decay_anchor`). The weight $w_i$ is then the
            abundance at the anchor end. The factors are:

            - a number $\\rho \\in (0, 1]$: the factor of every edge (or node);
            - a dict `{element: factor}` with factors in $(0, 1]$; the missing elements get factor 1. With
              `flow_attr_origin="node"`, the elements can be nodes or edges.

            For example, for an intron graph whose transcripts are on the '+' strand (3' end at the sinks), with
            `coverage_decay={(u, v): rho for every edge (u, v) between two intron vertices}` and
            `coverage_decay_anchor="sink"`, path $i$ explains $w_i \\rho^d$ at a vertex $v$, where $d$ is the number of
            internal exons of the path between $v$ and its 3' end. With lengths, use the factors $\\rho_{bp}^{\\ell}$.

            The encoding is linear and exact (a flow with gains along every path, see `flowpaths/utils/coveragedecay.py`):
            the products $w_i x_{e,i}$ are replaced by $k|E|$ continuous variables, with $k(|E| + |V|)$ rows. With the
            option, the given-weights safety and the cover-weights MIP start are not applied, the weight bounds are
            divided by the smallest gain, and `solution_weights_superset` is not supported.

        - `coverage_decay_anchor: str`, optional

            `"sink"` (default): the anchor (where $g = 1$ after the last factor) is the sink end of the paths;
            `"source"`: the source end (e.g. intron graphs of '-' strand transcripts, oriented left to right).

        - `optimization_options: dict`, optional

            Dictionary with the optimization options. Default is `None`. See [optimization options documentation](solver-options-optimizations.md).

        - `solver_options: dict`, optional

            Dictionary with the solver options. Default is `{}`. See [solver options documentation](solver-options-optimizations.md).

        - `annotated_paths`, `novel_path_penalty`, `novel_path_min_relative_weight`, `annotated_paths_cover_constraints`,
          `annotated_paths_weights`, `novel_path_required_subpaths`, `novel_path_forbidden_nodes`, `novel_path_exclusive_node_sets`

            Research options (change the problem; flowpaths-paper notes/51), as in [kLeastAbsErrors](k-least-absolute-errors.md):
            source-to-sink paths given in advance, each with its own weight $w_a \geq 0$ and its own slack
            $\rho_a \geq 0$ (continuous; no path variables). The explained flow of an edge is
            $\sum_{a \ni e} w_a + \sum_i w_i x_{e,i}$, its error is at most $\sum_{a \ni e} \rho_a + \sum_i \rho_i x_{e,i}$,
            and the objective adds $\sum_a \rho_a$; `k` is the number of free paths (may be 0). Not combined with
            `coverage_decay`, `path_length_factors` or `solution_weights_superset`.

        - `novel_path_reference_flow: float`, optional

            With `annotated_paths`: the flow F of `novel_path_min_relative_weight` (default: the total flow of `G`). Set
            by the component split, whose graphs are not the input graph.

        - `objective_upper_bound: float`, optional

            With `annotated_paths`: an upper bound U on the optimum (e.g. the optimum with one free path fewer, passed by
            [NumPathsOptimization](numpaths-optimization.md)). The counted edges that the annotated paths alone cannot
            explain within U are then covered by free paths (safety of the free paths; flowpaths-paper notes/52 §13).
            Not used without `annotated_paths`.

        Raises
        ----------
        - `ValueError`
            
            - If `weight_type` is not int or float.
            - If some edge does not have the flow attribute specified as `flow_attr`.
            - If `path_length_factors` is not empty and `weight_type` is float.
            - If the number of path length ranges is not equal to the number of error scale factors.
            - If the edge error scaling factor is not between 0 and 1.
            - If the graph contains edges with negative (<0) flow values.  
            - If `additional_edges_lambda` is provided and is not numeric or is negative.
            - ValueError: If `flow_attr_origin` is not "node" or "edge".          
        """

        utils.logger.info(f"{__name__}: START initialized with graph id = {utils.fpid(G)}, k = {k}")
        # E56: the time limit of solver_options is the budget of the whole model, from here (see utils/timebudget.py)
        timebudget.start(self, solver_options)

        # Annotation-aware decomposition (see flowpaths/utils/annotatedpaths.py, flowpaths-paper notes/51)
        self.annotated_mode = annotated_paths is not None
        self.annotated_k_zero = False
        self.novel_path_penalty = float(novel_path_penalty)
        self.novel_path_min_relative_weight = float(novel_path_min_relative_weight)
        self.annotated_paths_input = None
        if self.annotated_mode:
            annotatedpaths.check_parameters(__name__, annotated_paths, novel_path_penalty, novel_path_min_relative_weight, k)
            annotatedpaths.check_cover_mode(annotated_paths_cover_constraints, annotated_constraints_min_weight)
            if solution_weights_superset is not None or coverage_decay is not None:
                raise ValueError("annotated_paths cannot be combined with solution_weights_superset or coverage_decay")
            self.annotated_paths_input = [list(p) for p in annotated_paths]
            annotatedpaths.check_weights_and_rules(annotated_paths, annotated_paths_weights, novel_path_required_subpaths,
                                                   novel_path_forbidden_nodes, novel_path_exclusive_node_sets)
            self.annotated_paths_weights_input = None if annotated_paths_weights is None else list(annotated_paths_weights)
            if objective_upper_bound is not None and (not isinstance(objective_upper_bound, (int, float))
                                                      or objective_upper_bound < 0):
                raise ValueError("objective_upper_bound must be a non-negative number")
            self.annotated_objective_upper_bound = objective_upper_bound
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

        # notes/41: the coverage decay along the paths (off by default; see utils/coveragedecay.py)
        from flowpaths.utils import coveragedecay
        coverage_decay_input = coveragedecay.resolve_option(__name__, coverage_decay, coverage_decay_anchor, G, flow_attr_origin)
        if coverage_decay_input is not None and solution_weights_superset is not None:
            utils.logger.error(f"{__name__}: coverage_decay is not supported with solution_weights_superset")
            raise ValueError("coverage_decay is not supported with solution_weights_superset")
        self.coverage_decay_anchor = coverage_decay_anchor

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
            additional_edges_internal = set([self.G_internal.get_expanded_edge(edge, check_in_graph=False) for edge in self.additional_edges])

            error_scaling_internal = {self.G_internal.get_expanded_edge(node): error_scaling[node] for node in error_scaling}
            coverage_decay_internal = None if coverage_decay_input is None else \
                {self.G_internal.get_expanded_edge(element): f for element, f in coverage_decay_input.items()}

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
            error_scaling_internal = error_scaling
            coverage_decay_internal = coverage_decay_input
        else:
            utils.logger.error(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")
            raise ValueError(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")

        self.flow_attr = flow_attr
        # The decay factors of the edges of the internal graph that are not 1 ({} = on, every factor 1), or None (off)
        self.coverage_decay = coverage_decay_internal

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

        # With the cache shared by the models of a loop over k (see utils/preprocessingcache.py), the stDAG is built once
        self.G = preprocessingcache.cached_st_graph(
            preprocessingcache.get_cache(optimization_options), "stdag",
            lambda: stdag.stDAG(self.G_internal, additional_starts=additional_starts_internal, additional_ends=additional_ends_internal))
        self.subpath_constraints = subpath_constraints_internal
        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)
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
        self.edge_error_scaling = error_scaling_internal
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

        self.subpath_constraints_coverage = subpath_constraints_coverage
        self.subpath_constraints_coverage_length = subpath_constraints_coverage_length
        self.length_attr = length_attr
        # Partially used subpath constraints (see flowpaths/utils/subpathused.py): whether some may be left out
        self.subpath_constraints_used = subpath_constraints_used
        self.subpath_constraints_used_length = subpath_constraints_used_length
        constraints_relaxed = subpathused.relaxed_for(
            self.G, self.subpath_constraints, length_attr, subpath_constraints_used, subpath_constraints_used_length, __name__)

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
                subpath_constraints_used=subpath_constraints_used,
                subpath_constraints_used_length=subpath_constraints_used_length,
                length_attr=self.length_attr,
                solver_options=timebudget.solver_options(self, solver_options),
                # If the constrained width is not found within the time limit: the best cover found, or the width
                # without the constraints (E27, see stDAG.get_width / stDiGraph.get_width)
                on_timeout="fallback",
            ))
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
            edges_to_ignore=self.edges_to_ignore, error_scaling=self.edge_error_scaling, given_weights=self.solution_weights_superset,
            solver=(solver_options or {}).get("external_solver", "highs"))
        if self.annotated_mode:
            # (without annotated paths, the component split stays: see annotatedpaths.can_split)
            annotatedpaths.restrict_options(self.optimization_options,
                                            keep_component_split=len(self.annotated_paths_input) == 0)

        if self.coverage_decay is not None:
            # notes/41: the options that assume the products w_i x(e, i) as the explained flow are not applied (the
            # unitig contraction is supported: see coveragedecay.term_coefficients)
            for key in ("optimize_with_y_to_v_contraction", "optimize_with_given_weights_safety", "optimize_with_cover_weights"):
                self.optimization_options[key] = False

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
        if self.annotated_mode:
            annotatedpaths.setup(self, annotated_expanded)
            self.annotated_total_flow = annotatedpaths.total_flow(self) if novel_path_reference_flow is None \
                else float(novel_path_reference_flow)
            annotatedpaths.setup_rules(self, G, novel_path_required_subpaths, novel_path_forbidden_nodes,
                                       novel_path_exclusive_node_sets, self.flow_attr_origin)
            if len(path_length_factors) > 0:
                raise ValueError("annotated_paths cannot be combined with path_length_factors")
            # The bound of the slacks (and of their products): a slack never needs to exceed the largest error of an
            # edge, which is at most (k + number of annotated paths) * max(max flow, rho F) (bounds of the weights)
            bound = (self.k + len(annotated_expanded)) * max(float(self.max_flow_value),
                                                             self.novel_path_min_relative_weight * self.annotated_total_flow)
            self.w_max = max(self.w_max, self.weight_type(math.ceil(bound)) if self.weight_type == int else bound)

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

        self.pi_vars = {}
        self.coverage_decay_vars = {}
        self.path_weights_vars = {}
        self.path_slacks_vars = {}
        self.additional_edges_used_vars = {}

        self.path_weights_sol = None
        self.path_slacks_sol = None
        self.path_slacks_scaled_sol = None
        self._solution = None
        self._lowerbound_k = None

        self.solve_statistics = {}
        if self._subpath_constraints_dropped is not None:
            self.solve_statistics["subpath_constraints_dropped"] = self._subpath_constraints_dropped
        automode.record_report(self)

        self.optimization_options["trusted_edges_for_safety"] = self.G.get_non_zero_flow_edges(
            flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore
        ).difference(self.edges_to_ignore).difference(self.additional_edges)
        if self.annotated_mode:
            # an edge with positive flow may be explained by the annotated paths alone; the remaining subpath constraints
            # (not contained in an annotated path) lie in the free paths, so their edges are trusted, and so are the
            # edges of positive flow on no annotated path and those of T(U) (see annotatedpaths.mpe_trusted_edges)
            self.optimization_options["trusted_edges_for_safety"] = annotatedpaths.mpe_trusted_edges(self)
            if len(self.subpath_constraints) > 0 and not constraints_relaxed and (
                    subpathused.full_coverage(self.G, self.subpath_constraints, subpath_constraints_coverage, subpath_constraints_coverage_length, length_attr)):
                for constraint in self.subpath_constraints:
                    self.optimization_options["trusted_edges_for_safety"].update(constraint)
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
            # The path lengths are needed only for path_length_factors; the edge positions are not used
            encode_edge_position=False,
            encode_path_length=len(self.path_length_factors) > 0,
            given_weights=self.solution_weights_superset,
            optimization_options=self.optimization_options,
            solver_options=solver_options,
            solve_statistics=self.solve_statistics,
        )

        # Zero-error certificate on exact flows (see utils/exactflow.py): solved without an (M)ILP
        if not self.annotated_mode and exactflow.try_certificate(self):
            return

        # Solve the weakly connected components of the graph separately, if possible (see utils/componentsplit.py)
        if self.annotated_mode and self.solve_statistics.get("objective_bound_trusted_edges", 0) > 0:
            self.solve_statistics["optimizations_applied"].add("optimize_with_objective_bound_trusted_edges")

        # Solve the weakly connected components of the graph separately, if possible (see utils/componentsplit.py;
        # in annotated mode only without annotated paths, see annotatedpaths.can_split)
        if (not self.annotated_mode or annotatedpaths.can_split(self)) and componentsplit.setup_component_split(self):
            return

        # This method is called from the super class AbstractPathModelDAG
        self.create_solver_and_paths()

        # This method is called from the current class 
        if self.solution_weights_superset is None:
            self._encode_minpatherror_decomposition()
            self._apply_symmetry_breaking_weight_order(self.path_weights_vars)
        else:
            self._encode_minpatherror_decomposition_with_given_weights()

        # This method is called from the current class to add the objective function
        self._encode_objective()

        utils.logger.info(f"{__name__}: END initialized with graph id = {utils.fpid(G)}, k = {self.k}")


    def _encode_minpatherror_decomposition(self):

        # Upper bound on the path weights: with optimize_with_tight_weight_bounds, the maximum flow value of an edge
        # (some optimal solution satisfies it, see AbstractPathModelDAG._get_path_weights_ub), otherwise self.w_max.
        # The slacks keep the upper bound self.w_max.
        if self.coverage_decay is not None:
            self._setup_coverage_decay()
        # With coverage_decay, some optimal solution has w_i * g_min <= max_flow_value (see utils/coveragedecay.py)
        gain = getattr(self, "coverage_decay_gmin", 1.0)
        self.path_weights_ub = self._get_path_weights_ub(
            max_flow_value=self.max_flow_value / gain, weight_type=self.weight_type, default_ub=self.w_max / gain
        )
        if self.weight_type == int and gain != 1.0:
            import math
            self.path_weights_ub = math.ceil(self.path_weights_ub - 1e-9)

        if self.annotated_mode:
            # Bounds sound with the annotated term (see annotatedpaths.mpe_free_weight_ub and mpe_slack_ub; notes/52
            # §13), and the annotated variables
            self.path_weights_ub = annotatedpaths.mpe_free_weight_ub(self)
            self.w_max = annotatedpaths.mpe_slack_ub(self, self.path_weights_ub)
            annotatedpaths.encode_variables(self)
            annotatedpaths.encode_slack_variables(self)

        # A slack is divided by the length factor in its edge constraints.  The old
        # k*F bound need not hold when that factor is below one, or when a constraint
        # requires a path weight above F. The annotated model computes its bound
        # including the fixed or ranged annotation contribution separately.
        if not self.annotated_mode:
            self.w_max, self._slack_product_ub = self._sound_slack_bounds(self.path_weights_ub)
        else:
            self._slack_product_ub = self.w_max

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
        if self.annotated_mode:
            annotatedpaths.encode_novelty(self, self.path_weights_vars, self.path_weights_ub)
        
        # pi vars from https://arxiv.org/pdf/2201.10923 page 14
        # We will encode that edge_vars[(u,v,i)] * self.path_weights_vars[(i)] = self.pi_vars[(u,v,i)],
        # assuming self.path_weights_ub is a bound for self.path_weights_vars[(i)]
        # With coverage_decay, the explained flow of path i on (u,v) is instead the decayed product
        # coverage_decay_vars[(u,v,i)] = w_i * g_i(u,v) * edge_vars[(u,v,i)] (see utils/coveragedecay.py)
        if self.coverage_decay is None:
            self.pi_vars = self.solver.add_variables(
                self.edge_indexes,
                name_prefix="pi",
                lb=0,
                ub=self.path_weights_ub,
                var_type="integer" if self.weight_type == int else "continuous",
            )
            explained = self.pi_vars
        else:
            from flowpaths.utils import coveragedecay
            self.coverage_decay_vars = coveragedecay.encode_decayed_products(
                self, self.path_weights_vars, self.path_weights_ub, self.coverage_decay_phi, self.coverage_decay_gmax,
                self.coverage_decay_anchor)
            explained = self.coverage_decay_vars
        
        # path slacks
        self.path_slacks_vars = self.solver.add_variables(
            self.path_indexes,
            name_prefix="slack",
            lb=0,
            ub=self.w_max,
            var_type="integer" if self.weight_type == int else "continuous",
        )
        if self.annotated_mode and self.annotated_k_zero:
            for i in range(self.k):
                self.solver.add_constraint(self.path_slacks_vars[i] <= 0, name=f"annotated_k0_slack_i={i}")
        
        # gamma vars from https://helda.helsinki.fi/server/api/core/bitstreams/96693568-d973-4b43-a68f-bc796bbeb225/content
        # We will encode that edge_vars[(u,v,i)] * self.path_slacks_vars[(i)] = self.gamma_vars[(u,v,i)],
        # assuming self.w_max is a bound for self.path_slacks_vars[(i)]
        self.gamma_vars = self.solver.add_variables(
            self.edge_indexes,
            name_prefix="gamma",
            lb=0,
            ub=self._slack_product_ub,
            var_type="continuous",
        )

        if len(self.path_length_factors) > 0:

            # path_error_scale_vars[(i)] will give the error scale factor for path i
            self.slack_factors_vars = self.solver.add_variables(
                self.path_indexes,
                name_prefix="path_slack_scaled",
                lb=min(self.path_length_factors),
                ub=max(self.path_length_factors),
                var_type="continuous"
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
            if self.coverage_decay is not None:
                # notes/41: the term of an original edge t is c_t * |f_t - c_t y| <= ..., i.e. the pair (f_t / c_t, s_t c_t)
                coefficients = self.coverage_decay_coefficients[(u, v)]
                error_terms = [(f / c, s * c) for (f, s), c in zip(error_terms, self._get_error_term_edges_of_model_edge((u, v), coefficients))]

            # We encode that edge_vars[(u,v,i)] * self.path_weights_vars[(i)] = self.pi_vars[(u,v,i)],
            # assuming self.path_weights_ub is a bound for self.path_weights_vars[(i)]
            for i in range(self.k if self.coverage_decay is None else 0):
                self._encode_weight_product(
                    u, v, i,
                    product_var=self.pi_vars[(u, v, i)],
                    weight_var=self.path_weights_vars[(i)],
                    weight_ub=self.path_weights_ub,
                    name=f"10_u={u}_v={v}_i={i}",
                )

            # We encode that edge_vars[(u,v,i)] * self.path_slacks_vars[(i)] = self.gamma_vars[(u,v,i)],
            # assuming self.w_max is a bound for self.path_slacks_vars[(i)]

            for i in range(self.k):
                # We take either the scaled slack or the regular slack
                slack_var = self.path_slacks_vars[i] if len(self.path_length_factors) == 0 else self.scaled_slack_vars[i]
                self._encode_weight_product(
                    u, v, i,
                    product_var=self.gamma_vars[(u, v, i)],
                    weight_var=slack_var,
                    weight_ub=self._slack_product_ub,
                    name=f"12_u={u}_v={v}_i={i}",
                    is_path_weight=False,
                    # gamma = slack_i * x(e, i) exactly: the slacks of walk/path i are a flow of value slack_i (see
                    # flowpaths/utils/productflowconservation.py)
                    product_family="slacks",
                )

            # We encode that 
            #   abs(f_u_v - sum(self.pi_vars[(u, v, i)] for i in range(self.k))) 
            #   * edge_error_scale_u_v 
            #   <= sum(self.gamma_vars[(u, v, i)] for i in range(self.k))
            # for every edge of self.G attached to (u, v). Since all these rows have the same right-hand side, 
            # we keep only the rows whose left-hand side is not dominated by another one (see undominated_error_lines);
            # with error scaling 1, these are the rows of the largest and of the smallest flow value.
            decreasing_terms, increasing_terms = contraction.undominated_error_lines(error_terms)
            # With annotated paths: their weights add to the explained flow, their slacks to the right-hand side
            annotated_terms = annotatedpaths.model_edge_terms(self, (u, v)) if self.annotated_mode else []
            annotated_w = annotatedpaths.annotated_sum(self, annotated_terms) if self.annotated_mode else 0
            annotated_s = annotatedpaths.annotated_slack_sum(self, annotated_terms) if self.annotated_mode else 0
            for index, (f_u_v, edge_error_scaling_u_v) in enumerate(decreasing_terms):
                self.solver.add_constraint(
                    (f_u_v - self.solver.quicksum(explained[(u, v, i)] for i in range(self.k)) - annotated_w) 
                    * edge_error_scaling_u_v
                    <= self.solver.quicksum(self.gamma_vars[(u, v, i)] for i in range(self.k)) + annotated_s,
                    name=f"9aa_u={u}_v={v}_i={i}" if index == 0 else f"9aa_u={u}_v={v}_i={i}_{index}",
                )
            for index, (f_u_v, edge_error_scaling_u_v) in enumerate(increasing_terms):
                self.solver.add_constraint(
                    (f_u_v - self.solver.quicksum(explained[(u, v, i)] for i in range(self.k)) - annotated_w) 
                    * edge_error_scaling_u_v
                    >= -self.solver.quicksum(self.gamma_vars[(u, v, i)] for i in range(self.k)) - annotated_s,
                    name=f"9ab_u={u}_v={v}_i={i}" if index == 0 else f"9ab_u={u}_v={v}_i={i}_{index}",
                )

    def _sound_slack_bounds(self, weight_ub: float) -> tuple:
        """Bounds for the ordinary DAG model's slacks and their scaled products.

        With fixed paths and weights bounded by W, every scaled edge error is at
        most E=max_e c_e max(f_e, kW-f_e).  Capping each slack at E/a_min cannot
        violate a row: a changed positive contribution is already at least E.
        Factors zero contribute nothing and their slack can be set to zero.
        """
        error_ub = max((self.edge_error_scaling.get(e, 1) * max(
            self.G.edges[e][self.flow_attr], self.k * weight_ub - self.G.edges[e][self.flow_attr])
            for e in self.G.edges if e not in self.edges_to_ignore and e not in self.additional_edges), default=0)
        factors = self.path_length_factors or [1]
        positive = [factor for factor in factors if factor > 0]
        slack_ub = error_ub / min(positive) if positive else 0
        if self.weight_type == int:
            slack_ub = math.ceil(slack_ub)
        return slack_ub, slack_ub * max([0] + list(factors))

    def _setup_coverage_decay(self):
        """
        notes/41: the decay factors of the edges of the model graph, the largest gain of every edge (for the bounds of
        the decayed products), and the smallest gain of an edge with an error term (for the weight bounds); see
        `flowpaths/utils/coveragedecay.py`.
        """
        from flowpaths.utils import coveragedecay
        if self.contraction.method not in ("identity", "unitigs"):
            utils.logger.error(f"{__name__}: coverage_decay supports only the unitig contraction")
            raise RuntimeError("coverage_decay supports only the unitig contraction")
        # the factors of the edges of self.G (validation) and of the model graph (encoding, MIP starts)
        self.coverage_decay_phi_G = coveragedecay.edge_factors(self.G, self.coverage_decay)
        self.coverage_decay_phi = coveragedecay.model_edge_factors(self.contraction, self.coverage_decay_phi_G)
        self.coverage_decay_gmax, gmin = coveragedecay.gain_bounds(self.G_model, self.coverage_decay_phi, self.coverage_decay_anchor)
        # the coefficient of every error term relative to the decayed product of its model edge
        self.coverage_decay_coefficients = {
            E: coveragedecay.term_coefficients(self.contraction, E, self.coverage_decay_phi_G, self.coverage_decay_anchor)
            for E in self.G_model.edges()}
        self.coverage_decay_gmin = min(
            (gmin[E] * c for E, cs in self.coverage_decay_coefficients.items() for t, c in cs.items()
             if t not in self.edges_to_ignore and t not in self.additional_edges), default=1.0)
        self.solve_statistics["coverage_decay_min_gain"] = self.coverage_decay_gmin
        self.solve_statistics["optimizations_applied"].add("coverage_decay")

    def _given_weights_safety_instance(self):
        """
        The instance of the given-weights safety (see `flowpaths/utils/givenweightssafety.py`, kind `"mpe"`): the terms
        $(f_e, c_e)$ of the edges attached to every model edge. The slacks of the paths form a flow, whose value is the
        objective (without the penalties). The upper bound U comes from a restricted master heuristic.
        """
        from flowpaths.utils import givenweightssafety as gws
        if len(self.path_length_factors) > 0:
            return "path_length_factors are not supported"
        if self.coverage_decay is not None:
            return "coverage_decay is not supported"
        terms = gws.model_terms(self, lambda e: (self.G.edges[e][self.flow_attr], self.edge_error_scaling.get(e, 1)))
        constraints = gws.model_subpath_constraints(self)
        penalties = gws.model_penalties(self)
        required = {edge for edge, ts in terms.items() if any(f > 0 for (f, _) in ts)}
        return dict(
            kind="mpe", terms=terms, t=gws.weight_bound(self.max_flow_value, self, constraints), U=None,
            penalties=penalties, subpath_constraints=constraints,
            min_weight=self._get_subpath_constraints_min_weight(int), required_edges=required,
            weight_ub=self._get_path_weights_ub(max_flow_value=self.max_flow_value, weight_type=self.weight_type, default_ub=self.w_max),
            slack_ub=self.w_max, slack_factor=1.0,
            objective_integral=all(gws.is_integral(p) for p in penalties.values()),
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

    def _get_error_term_edges_of_model_edge(self, edge, coefficients: dict) -> list:
        """The coefficients c_t (see coveragedecay.term_coefficients) of the terms of `_get_error_terms_of_model_edge`, in order."""
        return [coefficients[original_edge] for original_edge in self.contraction.get_terms(edge)
                if original_edge not in self.edges_to_ignore and original_edge not in self.additional_edges]

    def _encode_minpatherror_decomposition_with_given_weights(self):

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
        if self.annotated_mode and self.annotated_k_zero:
            for i in range(self.k):
                self.solver.add_constraint(self.path_slacks_vars[i] <= 0, name=f"annotated_k0_slack_i={i}")
        
        # gamma vars from https://helda.helsinki.fi/server/api/core/bitstreams/96693568-d973-4b43-a68f-bc796bbeb225/content
        # We will encode that edge_vars[(u,v,i)] * self.path_slacks_vars[(i)] = self.gamma_vars[(u,v,i)],
        # assuming self.w_max is a bound for self.path_slacks_vars[(i)]
        self.gamma_vars = self.solver.add_variables(
            self.edge_indexes,
            name_prefix="gamma",
            lb=0,
            ub=self._slack_product_ub,
            var_type="continuous",
        )

        if len(self.path_length_factors) > 0:

            # path_error_scale_vars[(i)] will give the error scale factor for path i
            self.slack_factors_vars = self.solver.add_variables(
                self.path_indexes,
                name_prefix="path_slack_scaled",
                lb=min(self.path_length_factors),
                ub=max(self.path_length_factors),
                var_type="continuous"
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

            # We encode that edge_vars[(u,v,i)] * self.path_slacks_vars[(i)] = self.gamma_vars[(u,v,i)],
            # assuming self.w_max is a bound for self.path_slacks_vars[(i)]

            for i in range(self.k):
                # We take either the scaled slack or the regular slack
                slack_var = self.path_slacks_vars[i] if len(self.path_length_factors) == 0 else self.scaled_slack_vars[i]

                self.solver.add_binary_continuous_product_constraint(
                    binary_var=self.edge_vars[(u, v, i)],
                    continuous_var=slack_var,
                    product_var=self.gamma_vars[(u, v, i)],
                    lb=0,
                    ub=self._slack_product_ub,
                    name=f"12_u={u}_v={v}_i={i}",
                )
                # (the slacks of path i are a flow of value slack_i, see flowpaths/utils/productflowconservation.py)
                self._record_product_family_member("slacks", u, v, i, self.gamma_vars[(u, v, i)], slack_var, self._slack_product_ub)

            # We encode that 
            #   abs(f_u_v - sum(self.pi_vars[(u, v, i)] for i in range(self.k))) 
            #   * edge_error_scale_u_v 
            #   <= sum(self.gamma_vars[(u, v, i)] for i in range(self.k))
            # (only the undominated rows, see _encode_minpatherror_decomposition())
            decreasing_terms, increasing_terms = contraction.undominated_error_lines(error_terms)
            for index, (f_u_v, edge_error_scaling_u_v) in enumerate(decreasing_terms):
                self.solver.add_constraint(
                    (f_u_v - self.solver.quicksum(self.solution_weights_superset[i] * self.edge_vars[(u, v, i)] for i in range(self.k))) 
                    * edge_error_scaling_u_v
                    <= self.solver.quicksum(self.gamma_vars[(u, v, i)] for i in range(self.k)),
                    name=f"9aa_u={u}_v={v}_i={i}" if index == 0 else f"9aa_u={u}_v={v}_i={i}_{index}",
                )
            for index, (f_u_v, edge_error_scaling_u_v) in enumerate(increasing_terms):
                self.solver.add_constraint(
                    (f_u_v - self.solver.quicksum(self.solution_weights_superset[i] * self.edge_vars[(u, v, i)] for i in range(self.k))) 
                    * edge_error_scaling_u_v
                    >= -self.solver.quicksum(self.gamma_vars[(u, v, i)] for i in range(self.k)),
                    name=f"9ab_u={u}_v={v}_i={i}" if index == 0 else f"9ab_u={u}_v={v}_i={i}_{index}",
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

        # One variable for all the additional edges attached to the same edge of the model graph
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

            # Each additional edge is counted at most once in objective even if used by many paths.
            for (u, v), representative, _ in self._additional_edge_groups:
                for i in range(self.k):
                    self.solver.add_constraint(
                        self.additional_edges_used_vars[representative] >= self.edge_vars[(u, v, i)],
                        name=f"edge_used_constraint_u={u}_v={v}_i={i}",
                    )

        self.solver.set_objective(
            self.solver.quicksum(self.path_slacks_vars[(i)] for i in range(self.k))
            + self.additional_edges_lambda
            * self.solver.quicksum(
                self.additional_edges_used_vars[representative] * count if count != 1 else self.additional_edges_used_vars[representative]
                for (_, representative, count) in self._additional_edge_groups
            )
            + (annotatedpaths.annotated_slack_sum(self, list(range(self.num_annotated_paths)))
               + annotatedpaths.novelty_objective(self) if self.annotated_mode else 0),
            sense="minimize"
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
        non_empty_slacks = []
        non_empty_scaled_slacks = []
        for path, weight, slack, scaled_slack in zip(solution["paths"], solution["weights"], solution["slacks"], solution.get("scaled_slacks", solution["slacks"])):
            if len(path) > 1:
                non_empty_paths.append(path)
                non_empty_weights.append(weight)
                non_empty_slacks.append(slack)
                non_empty_scaled_slacks.append(scaled_slack)

        solution_copy["paths"] = non_empty_paths
        solution_copy["weights"] = non_empty_weights
        solution_copy["slacks"] = non_empty_slacks
        if "scaled_slacks" in solution_copy:
            solution_copy["scaled_slacks"] = non_empty_scaled_slacks

        return solution_copy

    def _component_split_adapter(self):
        # Hook of the component split (see flowpaths/utils/componentsplit.py, called from the constructor)
        return componentsplit.kMinPathErrorAdapter()

    def _install_exact_flow_certificate(self, paths: list, weights: list, errors: dict):
        """
        Hook of the zero-error certificate (see `flowpaths/utils/exactflow.py`): the solution `paths` (k paths of
        `self.G`) with `weights` and slacks 0 becomes the solution of the model, without an (M)ILP. The variables are
        dicts of their values, read by `exactflow.CertifiedSolver.get_values()`.
        """
        self.external_solution_paths = [list(p) for p in paths]
        self.path_weights_vars = {i: w for i, w in enumerate(weights)}
        zero = 0 if self.weight_type == int else 0.0
        self.path_slacks_vars = {i: zero for i in range(self.k)}
        self._compute_additional_edge_groups()
        self.additional_edges_used_vars = {representative: 0 for (_, representative, _) in self._additional_edge_groups}
        exactflow.install_solver(self, 0)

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
            if getattr(self, "annotated_mode", False) and "annotated" not in self._solution:
                # solved on the components (annotated mode without annotated paths, see annotatedpaths.can_split)
                self._solution["annotated"] = {"paths": [], "weights": [], "slacks": []}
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
        if self.annotated_mode:
            # One dict (not lists aligned with "paths", which the removal of empty paths would filter)
            self._solution["annotated"] = annotatedpaths.solution_annotated(self, self.annotated_paths_input)
            self._solution["annotated"]["slacks"] = annotatedpaths.solution_annotated_slacks(self)
            if self.annotated_k_zero:
                self._solution["paths"], self._solution["weights"], self._solution["slacks"] = [], [], []
                self._solution.pop("_paths_internal", None)

        if len(self.path_length_factors) > 0:
            slacks_scaled_sol_dict = self.solver.get_values(self.scaled_slack_vars)
            self.path_slacks_scaled_sol = [slacks_scaled_sol_dict[i] for i in range(self.k)]

            self._solution["scaled_slacks"] = self.path_slacks_scaled_sol

        return self._remove_empty_paths(self._solution) if remove_empty_paths else self._solution

    def is_valid_solution(self, tolerance=0.001):
        """
        Checks if the solution is valid by checking of the weighted paths and their slacks satisfy the constraints of the problem. 

        !!! warning "Warning"
            Make sure you called `.solve()` before calling this method.

        Raises
        ------
        - `ValueError`: If the solution is not available.

        Returns
        -------
        - `bool`: `True` if the solution is valid, `False` otherwise.

        Notes
        -------
        - `get_solution()` must be called before this method.
        - The solution is considered valid if the flow from paths is equal
            (up to `tolerance * num_paths_on_edges[(u, v)]`) to the flow value of the graph edges.
        """

        if getattr(self, "_component_split", None) is not None:
            return self._component_split.is_valid_solution()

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
        for path in solution_paths:
            if len(path) == 1:
                utils.logger.error(f"{__name__}: Encountered a solution path with length 1, which is not allowed.")
                raise ValueError("Solution path with length 1 encountered.")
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
            if self.coverage_decay is not None and len(path) > 0:
                # notes/41: path i explains w_i * g_i(e) at e (the gains of the whole source-to-sink path)
                from flowpaths.utils import coveragedecay
                full = [(self.G.source, path[0][0])] + path + [(path[-1][1], self.G.sink)]
                gains = dict(zip(full, coveragedecay.path_gains(full, self.coverage_decay_phi_G, self.coverage_decay_anchor)))
            else:
                gains = {}
            for e in path:
                if e in weight_from_paths:
                    weight_from_paths[e] += weight * gains.get(e, 1.0)
                    slack_from_paths[e] += slack
                    num_paths_on_edges[e] += 1
        if self.annotated_mode:
            annotated = self._solution["annotated"]
            if any(w < self.annotated_weight_lb[a] - tolerance or w > self.annotated_weight_ub[a] + tolerance
                   for a, w in enumerate(annotated["weights"])):
                return False
            if not annotatedpaths.check_constraint_cover(self, annotated["weights"], tolerance):
                return False
            if any(r < -tolerance for r in annotated["slacks"]):
                return False
            for e, value in annotatedpaths.annotated_flow_of_edges(self, annotated["weights"]).items():
                weight_from_paths[e] += value
                num_paths_on_edges[e] += 1
            for e, value in annotatedpaths.annotated_flow_of_edges(self, annotated["slacks"]).items():
                slack_from_paths[e] += value
            min_w = self.novel_path_min_relative_weight * self.annotated_total_flow
            if any(tolerance < w < min_w - tolerance for w in solution_weights):
                return False
            if not annotatedpaths.check_rules(self, solution_paths_of_edges, solution_weights, tolerance):
                return False

        for u, v, data in self.G.edges(data=True):
            if self.flow_attr in data and (u,v) not in self.edges_to_ignore and (u, v) not in self.additional_edges:
                # The slacks must cover the error on the edge, scaled by its error scaling factor
                if (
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

        """The objective value of the solution (see the definition of the model above)."""
        if getattr(self, "_component_split", None) is not None:
            return self._component_split.get_objective_value()

        self.check_is_solved()

        if self._solution is None:
            self.get_solution()

        # sum of slacks
        objective_value = sum(self._solution["slacks"])
        if self.annotated_mode:
            objective_value += sum(self._solution["annotated"]["slacks"])
            objective_value += annotatedpaths.novelty_cost(self, self._solution["weights"])

        if self.additional_edges_lambda > 0 and len(self.additional_edges) > 0:
            additional_edges_used_sol = self.solver.get_values(self.additional_edges_used_vars)
            objective_value += self.additional_edges_lambda * sum(
                additional_edges_used_sol[self._additional_edge_representative[(u, v)]]
                for (u, v) in self.additional_edges
            )

        return objective_value
    
    def get_objective_upper_bound_for_more_paths(self):
        """With annotated paths: the objective value of the solution, an upper bound on the optimum with one more free
        path (a free path of weight 0 and slack 0 is unused and covers nothing). Otherwise None (not used)."""
        if getattr(self, "annotated_mode", False) and self.is_solved():
            return self.get_objective_value()
        return None

    def get_lowerbound_k(self):

        """A lower bound on the number of paths (walks) of every solution (e.g. the width of the edges that must be
        covered), computed once and cached. `NumPathsOptimization` starts its loop over k from it.
        """
        if self._lowerbound_k != None:
            return self._lowerbound_k
        if self.annotated_mode:
            # The free paths must cover the remaining constraints, and the edges of positive flow on no annotated path
            self._lowerbound_k = annotatedpaths.lowerbound_free_paths_mpe(self)
            return self._lowerbound_k

        # Only the edges that are not ignored and have non-zero flow must be covered by some path
        self._lowerbound_k = self.G.get_width(
            edges_to_ignore=self.edges_to_ignore | self.G.get_zero_flow_edges(self.flow_attr),
            subpath_constraints=self.subpath_constraints if len(self.subpath_constraints) > 0 else None,
            subpath_constraints_coverage=self.subpath_constraints_coverage,
            subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
            subpath_constraints_used=self.subpath_constraints_used,
            subpath_constraints_used_length=self.subpath_constraints_used_length,
            length_attr=self.length_attr,
            solver_options=getattr(self, "solver_options", None),
            # E57: if MinPathCover does not finish in time, a lower bound instead of an error
            on_timeout="lower_bound",
        )

        return self._lowerbound_k

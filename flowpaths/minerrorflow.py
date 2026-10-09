import flowpaths.utils.solverwrapper as sw
import flowpaths.stdag as stdag
import flowpaths.utils as utils
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import constraintflow
import networkx as nx
from copy import deepcopy
import time
import math

class MinErrorFlow():
    # The supported error norms (see the `error_norm` parameter)
    error_norms = ("l1", "l2", "l2_normalized")

    def __init__(
            self, 
            G: nx.DiGraph,
            flow_attr: str,
            flow_attr_origin: str = "edge",
            weight_type: type = float,
            sparsity_lambda: float = 0,
            few_flow_values_epsilon: float = None,
            elements_to_ignore: list = [],
            error_scaling: dict = {},
            additional_starts: list = [],
            additional_ends: list = [],
            solver_options: dict = {},
            error_norm: str = "l1",
            candidate_edges = None,
            candidate_edge_unit_cost: float = 1,
            candidate_edge_fixed_cost: float = 0,
            allow_candidate_cycles: bool = False,
            subpath_constraints: list = None,
            subpath_constraints_min_flow: float = 1,
            grid_unit=None,
            grid_auto_options: dict = None,
            ):
        """
        This class implements a method to optimally correct the weights of a directed acyclic graph, so that:

        - The resulting weights become a flow, i.e. they become a non-negative flow, namely they satisfy the flow conservation constraints.
        - The resulting weights are as close as possible to the original weights, i.e. the sum of the absolute difference between an edge weight and the corrected flow value of the edge, for all edges, is minimized.

        Parameters
        ----------

        - `G: networkx.DiGraph`

            The directed graph to be corrected (which does not need to be acyclic).

        - `flow_attr: str`

            The name of the attribute in the edges of the graph that contains the weight of the edge.

        - `flow_attr_origin : str`, optional

            The origin of the flow attribute. Default is `"edge"`. Options:
            
            - `"edge"`: the flow attribute is assumed to be on the edges of the graph.
            - `"node"`: the flow attribute is assumed to be on the nodes of the graph. See [the documentation](node-expanded-digraph.md) on how node-weighted graphs are handled.

        - `weight_type: type`, optional

            The type of the weights of the edges. It can be either `int` or `float`. Default is `float`.

        - `sparsity_lambda: float`, optional

            The sparsity parameter, used to control the trade-off between the sparsity of the solution and the closeness to the original weights. Default is `0`.
            If `sparsity_lambda` is set to `0`, then the solution will be as close as possible to the original weights. If `sparsity_lambda` is set to a positive value, then the solution will be sparser, i.e. it will have less flow going out of the source.
            The higher the value of `sparsity_lambda`, the sparser the solution will be. **You can use a value different than `0` only for acyclic graphs** (also with the candidate edges, see `candidate_edges`). If you set it to a value different than `0` for a cyclic graph, the class will raise an error.

        - `few_flow_values_epsilon: float`, optional
            
            The epsilon value (at least zero) used to control the number of distinct values in the corrected flow. If `few_flow_values_epsilon` is set to `None`, then the solution will be as close as possible to the original weights,
            and there is no bound on the number of distinct values in the corrected flow.
            If `few_flow_values_epsilon` is set to a positive value, then the solution will have fewer distinct flow values in the corrected flow, while ensuring that the objective value of the resulting problem is within $(1+\varepsilon)$ of the optimal solution (with this parameter set to `None`).
            The higher the value of `few_flow_values_epsilon`, the smaller the number of flow values in the corrected flow, but possibly higher the sum of edge errors in the corrected flow. Default is `None`.

            !!! warning "Warning"

                Setting this can be slow on larger graphs.

        - `elements_to_ignore : list`, optional

            List of edges (or nodes, if `flow_attr_origin` is `"node"`) to ignore when adding constrains on flow explanation by the weighted paths. 
            Default is an empty list. See [ignoring edges documentation](ignoring-edges.md)

        - `error_scaling: dict`, optional
            
            Dictionary `edge: factor` (or `node: factor`, if `flow_attr_origin` is `"node"`)) storing the error scale factor (in [0,1]) of every edge, which scale the allowed difference between edge/node weight and path weights.
            Default is an empty dict. If an edge/node has a missing error scale factor, it is assumed to be 1. The factors are used to scale the 
            difference between the flow value of the edge/node and the sum of the weights of the paths going through the edge/node. See [ignoring edges documentation](ignoring-edges.md)

        - `additional_starts: list`, optional

            A list of nodes to be added as additional sources. **This applies only to acyclic graphs.** Flow is allowed to start start at these nodes, meaning that their out going flow can be greater than their incoming flow. Default is `[]`. See also [additional start/end nodes documentation](additional-start-end-nodes.md).

        - `additional_ends: list`, optional

            A list of nodes to be added as additional sinks. **This applies only to acyclic graphs.** Flow is allowed to end at these nodes, meaning that their incoming flow can be greater than their outgoing flow. Default is `[]`. See also [additional start/end nodes documentation](additional-start-end-nodes.md).

        - `solver_options: dict`, optional

            A dictionary containing the options for the solver. The options are passed to the solver wrapper. Default is `{}`. See [solver options documentation](solver-options-optimizations.md).

        - `error_norm: str`, optional

            The norm of the error vector that is minimized. Default is `"l1"`. Options:

            - `"l1"`: the sum of the (scaled) absolute errors $\\sum_e c_e |f(e) - w(e)|$ (an LP, or a MILP with `weight_type=int`).
            - `"l2"`: the sum of the (scaled) squared errors $\\sum_e c_e (f(e) - w(e))^2$, i.e. the (weighted) Euclidean projection
              of the weights onto the cone of flows. With `weight_type=float` this is a convex QP, solved by HiGHS or Gurobi, whose optimum
              is unique (on the edges with $c_e > 0$). With `weight_type=int`, the model first solves the continuous QP (optimum $f^*$), then, with both solvers,
              a MILP in which the flow value of every edge is restricted to the integers of a window $[f^*(e) - W, f^*(e) + W]$ and its
              squared error is the maximum of the tangents of the square at these integers (exact on them). This is a convex piecewise-linear
              cost flow with integer breakpoints, whose linear relaxation has an integral optimum. The window starts at $W = 2$ and is multiplied
              by 4 while the optimum has a flow value at an end of its window (which is not 0 or the upper bound); if no flow value is at an end,
              the optimum is optimal also without the window (by convexity). $W$ never exceeds $m$, the number of edges with an error term,
              which is always enough by the proximity theorem of Hochbaum and Shanthikumar (J. ACM 1990): for a totally unimodular matrix,
              some integer optimum is within distance $m$ (in the max norm) of every continuous optimum. `few_flow_values_epsilon` is not supported with `"l2"`.
            - `"l2_normalized"`: the relaxation of Besançon (*Efficient Sparse Flow Decomposition Methods for RNA Multi-Assembly*, ECAI 2025),
              whose optimum is the point to which his Frank-Wolfe algorithms converge: $\\min \\sum_e c_e (x(e) - \\tau w(e))^2$ over the flows $x$
              of value 1 (i.e. the convex hull of the source-to-sink paths) and $\\tau \\geq 0$; equivalently, the flow $y = x / \\tau$ minimizes
              $\\sum_e c_e (y(e) - w(e))^2 / |y|^2$, where $|y|$ is the flow value. The returned flow is $f = \\alpha x$, with the best scaling
              $\\alpha = \\sum_e c_e x(e) w(e) / \\sum_e c_e x(e)^2$ (as in his code). This is a convex QP, on acyclic graphs only,
              with `weight_type=float` and `sparsity_lambda=0`. Its squared error is at least that of `"l2"`, and is larger in general:
              `"l2"` is the projection onto the cone of flows, which is the lower bound of [k-Least Squares](k-least-squares.md) for every k.

        - `candidate_edges: list | dict`, optional

            Edges **absent from `G`** that the correction may add (e.g. missed splice junctions). Default is `None` (no candidate edges).
            Either a list of pairs `(u, v)`, or a dict `{(u, v): {"unit_cost": c, "fixed_cost": F}}` (both keys optional; a missing key,
            or a value `None` instead of the inner dict, takes the defaults below). `u` and `v` must be distinct nodes of `G`, and `(u, v)`
            must not be an edge of `G`. Every candidate edge `e` gets a flow variable $y_e \\geq 0$ (integer with `weight_type=int`), which
            takes part in flow conservation at `u` and `v` like any edge, and adds $c_e y_e + F_e z_e$ to the objective, where the binary $z_e$
            ("the edge is added") satisfies $y_e \\leq M_e z_e$. Binaries are created only for the candidates with $F_e > 0$ (with $F_e = 0$ for all
            candidates, an LP stays an LP). Candidate edges have no weight, hence no error term, and they cannot be in `elements_to_ignore` or `error_scaling`.

            - The sources and sinks, i.e. where flow may start and end, are those of `G` (plus `additional_starts` / `additional_ends`):
              a candidate edge never changes them. E.g. a candidate edge entering a source `v` of `G` lets flow reach `v` also from `u`,
              and `v` may still start flow, but it does not become a node where flow can end.
            - With `flow_attr_origin="node"`, a candidate `(u, v)` is an edge between the nodes `u` and `v`, without a weight of its own:
              its flow goes out of `u` and into `v`, so it counts in the corrected flow values of `u` and `v` (internally, it is the edge
              `(u.1, v.0)` of the [node-expanded graph](node-expanded-digraph.md)).
            - The bound $M_e$ is $\\min(U, (B - F_e) / c_e)$ (or $U$ if $c_e = 0$, and $0$ if $F_e > B$), where $U$ is the upper bound of the flow
              variables of the input edges, and $B$ is the objective value of the zero flow (which is feasible): all terms of the objective are non-negative,
              so every optimum has $c_e y_e + F_e \\leq B$ if $y_e > 0$. Hence the bound removes no optimal solution, and a candidate with $F_e > B$ is never used.
            - `sparsity_lambda` penalizes the flow value (the flow going out of the global source), which equals the total weight of any decomposition of
              the corrected flow into source-to-sink paths. In an acyclic graph, all flow on a candidate edge lies on such paths, so it is already counted
              (once) in this term: there is no separate sparsity term for the candidate edges (use `candidate_edge_fixed_cost` to penalize the number of added edges).
            - Not supported with `error_norm="l2_normalized"` (whose flow of value 1 is rescaled at the end, so a cost per unit of flow is not defined).
              With `error_norm="l2"`, positive fixed costs make the model a mixed-integer QP, which requires `external_solver="gurobi"`
              (with `weight_type=int` and positive fixed costs, Gurobi then solves the integer QP directly, instead of the window method above,
              which relies on the total unimodularity of the flow constraints).
            - With `few_flow_values_epsilon`, the added candidate edges count in the number of distinct flow values (the others have no flow),
              and their costs count in the objective that must stay within $(1+\\varepsilon)$ of the optimum.

            The candidate edges with positive corrected flow are added to the corrected graph (see `get_solution`).

        - `candidate_edge_unit_cost: float`, optional

            The default cost $c_e \\geq 0$ per unit of flow on a candidate edge. Default is `1`: with `error_norm="l1"` and no fixed cost,
            a candidate edge then costs exactly as an input edge of weight 0 (with error scale factor 1) whose corrected flow is $y_e$,
            i.e. an absent edge is treated as an edge observed with weight 0.

        - `candidate_edge_fixed_cost: float`, optional

            The default cost $F_e \\geq 0$ of adding a candidate edge (paid if its flow is positive). Default is `0` (no binary variables).

        - `allow_candidate_cycles: bool`, optional

            If `G` is acyclic but `G` plus the candidate edges has a cycle, a `ValueError` is raised, unless this is `True` (default `False`).
            If `True`, the model is solved as for a graph with cycles: the corrected flow may then contain a circulation through candidate edges,
            the corrected graph may have cycles, and `sparsity_lambda` must be `0` and `error_norm` must not be `"l2_normalized"`
            (as for graphs with cycles). `additional_starts` / `additional_ends` still apply in this case.

        - `subpath_constraints: list`, optional

            Subpath constraints that a flow decomposition of the corrected flow will have to satisfy (e.g. read paths, for
            `MinFlowDecomp(..., subpath_constraints=...)` on the corrected graph): lists of nodes if `flow_attr_origin="node"`,
            lists of edges otherwise. Every element of every constraint (and, for node lists, every edge between consecutive
            nodes) keeps a corrected flow of at least `subpath_constraints_min_flow`, so that the correction cannot remove
            a constrained element. Without this, the minimum-error correction may set such an element to 0, after which the
            constrained decomposition is infeasible. Moreover (acyclic graphs), an edge used by `p` pairwise-incompatible
            constraints (no path contains two of them; e.g. two reads sharing an intron and then diverging) keeps a
            corrected flow of at least `p * subpath_constraints_min_flow`, since a decomposition needs `p` different paths
            through it (see `flowpaths/utils/constraintflow.py`); an edge counts as used by a node constraint also when it
            is the only way between two consecutive nodes of it. Default `None` (no such requirement).

        - `subpath_constraints_min_flow: float`, optional

            The minimum corrected flow of the constrained elements (default `1`, e.g. one read).

        - `grid_unit: float | str`, optional

            Grid correction (see [the documentation](minimum-error-flow.md#5-grid-correction)): every corrected flow value
            must be a multiple $q \\cdot y_e$ of the grid unit $q > 0$, with $y_e$ a non-negative integer. Default `None`
            (no grid). Options:

            - a number $q > 0$: the correction is solved for $y$ (a network flow problem on the weights divided by $q$,
              with integer flow values, whatever `weight_type`), and the corrected values are $q \\cdot y_e$ (integers
              if $q$ is an integer). With `weight_type=int` and integer weights, `grid_unit=1` is the plain correction.
            - `"auto"`: $q$ is chosen from the data (no ground truth): $q_\\tau = \\tau \\cdot \\bar e$, where $\\bar e$
              is the mean absolute error per weighted element of the plain `"l1"` correction (rounded to an integer
              $\\geq 1$ if the weights are integers), for the factors $\\tau$ of `grid_auto_options["taus"]` in
              increasing order; for each $q_\\tau$, the grid correction is decomposed by `MinFlowDecomp`, and the
              chosen $q$ is the smallest $q_\\tau$ after which the number of paths stops dropping (the next one has
              at least $(1 - \\delta)$ times as many paths, $\\delta$ = `grid_auto_options["rel_drop"]`). If the
              number of paths never stops dropping, the largest $q_\\tau$ whose decomposition was solved. If
              $\\bar e = 0$ (the weights already form a flow), the plain correction (with $q = 1$ for integer weights).

            With a grid, `error_norm` must be `"l1"` or `"l2"`, and `few_flow_values_epsilon` is not supported. The
            solution has the keys `grid_unit` ($q$) and `grid_graph` (the corrected graph with the values $y_e$),
            and with `"auto"` `solve_statistics["grid_auto_scan"]` lists the values tried.

        - `grid_auto_options: dict`, optional

            Options of `grid_unit="auto"` (missing keys take the defaults of `MinErrorFlow.grid_auto_defaults`):
            `taus` (the factors $\\tau$), `rel_drop` ($\\delta$), `mfd_optimization_options` (the `optimization_options`
            of the `MinFlowDecomp` models of the scan), `scan` (`"bounds"`, the default: each comparison of two
            consecutive counts is decided by the MFD lower bound and the greedy decomposition when they suffice, else by
            one MFD and one MFD capped at the deciding number of paths, with the same result as `"full"` when they are
            solved; `"full"`: one MFD per value of $q$). The scan shares the `time_limit` of `solver_options`; each
            decomposition (each comparison, with `"bounds"`) gets at most an equal share of the remaining time, and a
            decomposition that is not solved in it counts as "still dropping".
        """
        self._grid = None
        if grid_unit is not None:
            self._init_grid(G, grid_unit, grid_auto_options, weight_type, dict(
                flow_attr=flow_attr, flow_attr_origin=flow_attr_origin, sparsity_lambda=sparsity_lambda,
                few_flow_values_epsilon=few_flow_values_epsilon, elements_to_ignore=elements_to_ignore,
                error_scaling=error_scaling, additional_starts=additional_starts, additional_ends=additional_ends,
                solver_options=solver_options, error_norm=error_norm, candidate_edges=candidate_edges,
                candidate_edge_unit_cost=candidate_edge_unit_cost, candidate_edge_fixed_cost=candidate_edge_fixed_cost,
                allow_candidate_cycles=allow_candidate_cycles, subpath_constraints=subpath_constraints,
                subpath_constraints_min_flow=subpath_constraints_min_flow))
            return

        # Handling node-weighted graphs
        self.flow_attr_origin = flow_attr_origin
        if self.flow_attr_origin == "node":
            if G.number_of_nodes() == 0:
                utils.logger.error(f"{__name__}: The input graph G has no nodes. Please provide a graph with at least one node.")
                raise ValueError(f"The input graph G has no nodes. Please provide a graph with at least one node.")
            
            self.G_internal = nedg.NodeExpandedDiGraph(G, node_flow_attr=flow_attr)
            additional_starts_internal = self.G_internal.get_expanded_additional_starts(additional_starts)
            additional_ends_internal = self.G_internal.get_expanded_additional_ends(additional_ends)

            edges_to_ignore_internal = self.G_internal.edges_to_ignore
            if not all(isinstance(node, str) for node in elements_to_ignore):
                utils.logger.error(f"elements_to_ignore must be a list of nodes, i.e. strings, not {elements_to_ignore}")
                raise ValueError(f"elements_to_ignore must be a list of nodes, i.e. strings, not {elements_to_ignore}")
            edges_to_ignore_internal += [self.G_internal.get_expanded_edge(node) for node in elements_to_ignore]
            edges_to_ignore_internal = list(set(edges_to_ignore_internal))

            error_scaling_internal = {self.G_internal.get_expanded_edge(node): error_scaling[node] for node in error_scaling}

        elif self.flow_attr_origin == "edge":
            if G.number_of_edges() == 0:
                utils.logger.error(f"{__name__}: The input graph G has no edges. Please provide a graph with at least one edge.")
                raise ValueError(f"The input graph G has no edges. Please provide a graph with at least one edge.")
            
            self.G_internal = G
            additional_starts_internal = additional_starts
            additional_ends_internal = additional_ends

            if not all(isinstance(edge, tuple) and len(edge) == 2 for edge in elements_to_ignore):
                utils.logger.error(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
                raise ValueError(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
            edges_to_ignore_internal = elements_to_ignore

            error_scaling_internal = error_scaling
        else:
            utils.logger.error(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")
            raise ValueError(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")

        if error_norm not in MinErrorFlow.error_norms:
            utils.logger.error(f"{__name__}: error_norm must be one of {MinErrorFlow.error_norms}, not {error_norm!r}")
            raise ValueError(f"error_norm must be one of {MinErrorFlow.error_norms}, not {error_norm!r}")
        if error_norm in ("l2", "l2_normalized") and few_flow_values_epsilon not in (None, 0):
            utils.logger.error(f"{__name__}: few_flow_values_epsilon is not supported with error_norm={error_norm!r}")
            raise ValueError(f"few_flow_values_epsilon is not supported with error_norm={error_norm!r}")
        if error_norm == "l2_normalized" and (weight_type != float or sparsity_lambda != 0):
            utils.logger.error(f"{__name__}: error_norm='l2_normalized' requires weight_type=float and sparsity_lambda=0")
            raise ValueError("error_norm='l2_normalized' requires weight_type=float and sparsity_lambda=0")
        self.error_norm = error_norm

        self.original_graph_copy = deepcopy(self.G_internal)

        # The elements of the subpath constraints, as edges of the internal graph (see subpath_constraints)
        self.subpath_constraints_min_flow = subpath_constraints_min_flow
        self._constrained_internal_edges = set()
        for constraint in (subpath_constraints or []):
            if self.flow_attr_origin == "node":
                elements = list(constraint) + [(u, v) for u, v in zip(constraint, constraint[1:]) if G.has_edge(u, v)]
                self._constrained_internal_edges.update(self.G_internal.get_expanded_edge(x) for x in elements)
            else:
                self._constrained_internal_edges.update(tuple(e) for e in constraint)
        missing = [e for e in self._constrained_internal_edges if not self.G_internal.has_edge(*e)]
        if missing:
            utils.logger.error(f"{__name__}: subpath constraint elements not in the graph: {missing[:5]}")
            raise ValueError(f"subpath constraint elements not in the graph: {missing[:5]}")
        self.sparsity_lambda = sparsity_lambda

        self._set_candidate_edges(
            G, candidate_edges, candidate_edge_unit_cost, candidate_edge_fixed_cost,
            elements_to_ignore, error_scaling, solver_options)

        if nx.is_directed_acyclic_graph(self.G_internal):
            self.is_acyclic = True
            # The sources and sinks are those of the input graph: the candidate edges are not in self.G, they are only
            # added to the flow conservation constraints (see _encode_flow)
            self.G = stdag.stDAG(self.G_internal, additional_starts=additional_starts_internal, additional_ends=additional_ends_internal)
            self.edges_to_ignore = set(edges_to_ignore_internal).union(self.G.source_sink_edges)
            if self.candidate_indexes:
                union = nx.DiGraph(self.G_internal.edges())
                union.add_edges_from(self.candidate_indexes)
                if not nx.is_directed_acyclic_graph(union):
                    cycle = [u for (u, v, *_) in nx.find_cycle(union)]
                    if self.flow_attr_origin == "node":
                        cycle = [u[:-2] for u in cycle if u.endswith(".0")]
                    if not allow_candidate_cycles:
                        utils.logger.error(f"{__name__}: the candidate edges create a cycle in the acyclic input graph: {cycle}")
                        raise ValueError(
                            f"The candidate edges create a cycle in the acyclic input graph (e.g. through the nodes {cycle}). "
                            "Remove such candidate edges, or set allow_candidate_cycles=True (the model is then solved as for a graph with cycles).")
                    self.is_acyclic = False
                    if error_norm == "l2_normalized" or self.sparsity_lambda != 0:
                        utils.logger.error(f"{__name__}: the candidate edges create a cycle: sparsity_lambda must be 0 and error_norm not 'l2_normalized'")
                        raise ValueError(
                            "The candidate edges create a cycle in the input graph (allow_candidate_cycles=True): as for graphs with cycles, "
                            "sparsity_lambda must be 0 and error_norm must not be 'l2_normalized'.")
        else:
            self.G = self.G_internal
            self.is_acyclic = False
            self.edges_to_ignore = set(edges_to_ignore_internal)
            if error_norm == "l2_normalized":
                utils.logger.error(f"{__name__}: error_norm='l2_normalized' is supported only for acyclic graphs")
                raise ValueError("error_norm='l2_normalized' is supported only for acyclic graphs")
            if self.sparsity_lambda != 0:
                utils.logger.error(f"{__name__}: You cannot set sparsity_lambda != 0 for a graph with cycles.")
                raise ValueError(f"You cannot set sparsity_lambda != 0 for a graph with cycles.")
        # The lower bounds of the corrected flow on the edges of the subpath constraints (see subpath_constraints):
        # subpath_constraints_min_flow on every constrained element, and, on a DAG, min_flow times the number of
        # pairwise-incompatible constraints using the edge (they need different paths of a decomposition; see
        # flowpaths/utils/constraintflow.py). Computed on the graph with the candidate edges, which may add paths.
        self._constraint_flow_lower_bounds = {e: self.subpath_constraints_min_flow for e in self._constrained_internal_edges}
        if subpath_constraints and self.is_acyclic:
            union = nx.DiGraph()
            union.add_nodes_from(self.G_internal.nodes())
            union.add_edges_from(self.G_internal.edges())
            union.add_edges_from(self.candidate_indexes)
            if self.flow_attr_origin == "node":
                internal_constraints = self.G_internal.get_expanded_subpath_constraints([list(c) for c in subpath_constraints])
            else:
                internal_constraints = [[tuple(e) for e in c] for c in subpath_constraints]
            for e, lb in constraintflow.edge_flow_lower_bounds(union, internal_constraints, self.subpath_constraints_min_flow).items():
                if self.G.has_edge(*e):
                    self._constraint_flow_lower_bounds[e] = max(self._constraint_flow_lower_bounds.get(e, 0), lb)
        self.edge_error_scaling = error_scaling_internal
        # If the error scaling factor is 0, we ignore the edge
        self.edges_to_ignore |= {edge for edge, factor in self.edge_error_scaling.items() if factor == 0}
        
        # Checking that every entry in self.error_scaling is between 0 and 1
        for key, value in error_scaling.items():
            if value < 0 or value > 1:
                utils.logger.error(f"{__name__}: Error scaling factor for {key} must be between 0 and 1.")
                raise ValueError(f"Error scaling factor for {key} must be between 0 and 1.")

        self.flow_attr = flow_attr
        if weight_type not in [int, float]:
            utils.logger.error(f"{__name__}: weight_type must be either int or float, not {weight_type}")
            raise ValueError(f"weight_type must be either int or float, not {weight_type}")
        self.weight_type = weight_type
        self._integer_flows = weight_type == int
        self.solver_options = solver_options

        # Checking that every entry in self.edge_error_scaling is between 0 and 1
        for key, value in self.edge_error_scaling.items():
            if value < 0 or value > 1:
                utils.logger.error(f"{__name__}: Error scaling factor for {key} must be between 0 and 1.")
                raise ValueError(f"Error scaling factor for {key} must be between 0 and 1.")


        self.different_flow_values_epsilon = few_flow_values_epsilon
        if few_flow_values_epsilon is not None:
            if few_flow_values_epsilon < 0:
                utils.logger.error(f"{__name__}: different_flow_values_epsilon must be greater than or equal to 0, not {few_flow_values_epsilon}")
                raise ValueError(f"different_flow_values_epsilon must be greater than or equal to 0, not {few_flow_values_epsilon}")
            if few_flow_values_epsilon == 0:
                self.different_flow_values_epsilon = None        

        self._solution = None
        self._is_solved = None
        self._few_flow_values_solved = False
        self.solve_statistics = dict()

        self.edge_vars = {}
        self.edge_error_vars = {}
        self.edge_sol = {}

        self.w_max = max(
            [
                self.G[u][v].get(self.flow_attr, 0)
                for (u, v) in self.G.edges() 
            ]
        )
        self.ub = self.w_max * self.G.number_of_edges()
        # The objective value of the zero flow, an upper bound on the optimum (see _candidate_upper_bounds)
        self._candidate_objective_bound = self._zero_flow_objective() if self.candidate_indexes else None
        # The candidate edges get a "used" binary only if they have a positive fixed cost (see _encode_flow)
        self._candidate_indicators_for_all = False
        self._integral_weights = all(
            float(data[self.flow_attr]).is_integer() for u, v, data in self.G.edges(data=True)
            if (u, v) not in self.edges_to_ignore and self.flow_attr in data)

        self._create_solver()

        self._encode_flow()

        if self.error_norm == "l1":
            self._encode_min_sum_errors_objective()
        elif self.error_norm == "l2":
            self._encode_min_sum_squared_errors_objective()
        else:
            self._encode_normalized_squared_errors_objective()

        utils.logger.info(f"{__name__}: initialized with graph id = {utils.fpid(G)}")  

    def _set_candidate_edges(self, G, candidate_edges, default_unit_cost, default_fixed_cost,
                             elements_to_ignore, error_scaling, solver_options):
        """
        Validates the candidate edges and stores them: `self.candidate_indexes` (the candidate edges of the internal graph),
        `self._candidate_original` (internal edge -> edge of `G`), `self.candidate_unit_cost` and `self.candidate_fixed_cost`
        (internal edge -> cost).
        """
        self.candidate_indexes = []
        self._candidate_original = {}
        self.candidate_unit_cost = {}
        self.candidate_fixed_cost = {}
        self.candidate_vars = {}
        self.candidate_used_vars = {}

        def check_cost(value, what):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                utils.logger.error(f"{__name__}: {what} must be a finite number >= 0, not {value!r}")
                raise ValueError(f"{what} must be a finite number >= 0, not {value!r}")
            return value

        check_cost(default_unit_cost, "candidate_edge_unit_cost")
        check_cost(default_fixed_cost, "candidate_edge_fixed_cost")
        if candidate_edges is None:
            return
        if isinstance(candidate_edges, dict):
            items = list(candidate_edges.items())
        elif isinstance(candidate_edges, (list, tuple, set)):
            items = [(tuple(edge) if isinstance(edge, list) else edge, None) for edge in candidate_edges]
        else:
            utils.logger.error(f"{__name__}: candidate_edges must be a list of edges or a dict, not {type(candidate_edges)}")
            raise ValueError(f"candidate_edges must be a list of edges (u, v) or a dict {{(u, v): {{'unit_cost': c, 'fixed_cost': F}}}}, not {type(candidate_edges)}")
        if not items:
            return

        if self.error_norm == "l2_normalized":
            utils.logger.error(f"{__name__}: candidate_edges are not supported with error_norm='l2_normalized'")
            raise ValueError("candidate_edges are not supported with error_norm='l2_normalized' (its unit flow is rescaled at the end, "
                             "so a cost per unit of flow on a candidate edge is not defined).")

        ignored = set(elements_to_ignore) if self.flow_attr_origin == "edge" else set()
        scaled = set(error_scaling) if self.flow_attr_origin == "edge" else set()
        for edge, costs in items:
            if not (isinstance(edge, tuple) and len(edge) == 2):
                utils.logger.error(f"{__name__}: every candidate edge must be a pair (u, v), not {edge!r}")
                raise ValueError(f"Every candidate edge must be a pair (u, v) of nodes, not {edge!r}")
            u, v = edge
            if u not in G.nodes() or v not in G.nodes():
                utils.logger.error(f"{__name__}: the candidate edge {edge} has an endpoint not in the graph")
                raise ValueError(f"The candidate edge {edge} has an endpoint that is not a node of the graph (candidate edges must join nodes of the graph).")
            if u == v:
                utils.logger.error(f"{__name__}: the candidate edge {edge} is a self-loop")
                raise ValueError(f"The candidate edge {edge} is a self-loop, which is not supported.")
            if G.has_edge(u, v):
                utils.logger.error(f"{__name__}: the candidate edge {edge} is already an edge of the graph")
                raise ValueError(f"The candidate edge {edge} is already an edge of the graph (candidate edges must be absent from the graph).")
            if edge in ignored or edge in scaled:
                utils.logger.error(f"{__name__}: the candidate edge {edge} is in elements_to_ignore or error_scaling")
                raise ValueError(f"The candidate edge {edge} is in elements_to_ignore or error_scaling: candidate edges have no weight, "
                                 "set their cost with candidate_edge_unit_cost / candidate_edge_fixed_cost or in the candidate_edges dict.")
            if costs is None:
                costs = {}
            if not isinstance(costs, dict) or not set(costs).issubset({"unit_cost", "fixed_cost"}):
                utils.logger.error(f"{__name__}: invalid costs {costs!r} for the candidate edge {edge}")
                raise ValueError(f"The costs of the candidate edge {edge} must be a dict with keys among 'unit_cost' and 'fixed_cost', not {costs!r}")
            internal = (u + ".1", v + ".0") if self.flow_attr_origin == "node" else (u, v)
            if internal in self._candidate_original:
                utils.logger.error(f"{__name__}: the candidate edge {edge} is given twice")
                raise ValueError(f"The candidate edge {edge} is given twice.")
            self.candidate_indexes.append(internal)
            self._candidate_original[internal] = (u, v)
            self.candidate_unit_cost[internal] = check_cost(costs.get("unit_cost", default_unit_cost), f"The unit cost of the candidate edge {edge}")
            self.candidate_fixed_cost[internal] = check_cost(costs.get("fixed_cost", default_fixed_cost), f"The fixed cost of the candidate edge {edge}")

        if (self.error_norm == "l2" and any(F > 0 for F in self.candidate_fixed_cost.values())
                and solver_options.get("external_solver", sw.SolverWrapper.external_solver) != "gurobi"):
            utils.logger.error(f"{__name__}: error_norm='l2' with positive candidate fixed costs requires external_solver='gurobi'")
            raise ValueError("error_norm='l2' with positive candidate edge fixed costs is a mixed-integer QP, which HiGHS cannot solve: "
                             "use external_solver='gurobi', or fixed costs 0.")

    def _zero_flow_objective(self) -> float:
        # The objective value of the zero flow (feasible for "l1" and "l2"): the sum of the (scaled) errors of the weights
        total = 0.0
        for (u, v, data) in self.G.edges(data=True):
            if (u, v) in self.edges_to_ignore:
                continue
            c = self.edge_error_scaling.get((u, v), 1)
            w = data.get(self.flow_attr, 0)
            total += c * (w * w if self.error_norm == "l2" else abs(w))
        return total

    def _candidate_upper_bounds(self, objective_bound: float) -> dict:
        """
        The upper bound M_e of the flow of every candidate edge e, given an upper bound B on the objective value of some
        optimum of the model (all objective terms are non-negative, so an optimum with y_e > 0 has c_e y_e + F_e <= B):
        M_e = min(U, (B - F_e) / c_e), or U if c_e = 0, or 0 if F_e > B, where U = self.ub is the bound of the other flow variables.
        A small relative margin guards against rounding.
        """
        B = objective_bound * (1 + 1e-6) + 1e-6
        bounds = {}
        for e in self.candidate_indexes:
            slack = B - self.candidate_fixed_cost[e]
            c = self.candidate_unit_cost[e]
            if slack < 0:
                M = 0
            elif c > 0:
                M = min(self.ub, slack / c)
            else:
                M = self.ub
            # (also floored for the continuous QP of the "l2" window method with integer weights, so that it has the same constraints)
            bounds[e] = math.floor(M + 1e-9) if self._integer_flows else M
        return bounds

    def _candidate_cost_expression(self):
        # sum_e c_e y_e + sum_e F_e z_e over the candidate edges (None if there are no candidate edges)
        if not self.candidate_indexes:
            return None
        return self.solver.quicksum(
            [self.candidate_unit_cost[e] * self.candidate_vars[e] for e in self.candidate_indexes if self.candidate_unit_cost[e] > 0]
            + [self.candidate_fixed_cost[e] * self.candidate_used_vars[e] for e in self.candidate_used_vars if self.candidate_fixed_cost[e] > 0])

    def _extra_linear_objective(self):
        # The linear terms added to the error terms: the sparsity term and the costs of the candidate edges (None if none)
        terms = [t for t in (self._sparsity_expression(), self._candidate_cost_expression()) if t is not None]
        if not terms:
            return None
        return terms[0] if len(terms) == 1 else terms[0] + terms[1]

    def _all_flow_vars(self) -> dict:
        # The flow variables of the edges of self.G and of the candidate edges
        all_vars = dict(self.edge_vars.items())
        all_vars.update(self.candidate_vars.items())
        return all_vars

    def _flow_var_ub(self, e) -> float:
        return self._candidate_ub[e] if e in self.candidate_vars else self.ub

    def _create_solver(self):

        self.solver = sw.SolverWrapper(**self.solver_options)

    def _encode_flow(self):

        # Creating the edge variables
        self.edge_indexes = [(u, v) for (u, v) in self.G.edges()]
        self.edge_vars = self.solver.add_variables(
            self.edge_indexes, 
            name_prefix="edge_vars", 
            lb=0, 
            ub=self.ub, 
            var_type="integer" if self.weight_type == int else "continuous",
        )
        # The candidate edges: flow y_e in [0, M_e], and, if needed, a binary z_e with y_e <= M_e z_e
        self.candidate_vars = {}
        self.candidate_used_vars = {}
        self._candidate_ub = {}
        if self.candidate_indexes:
            self._candidate_ub = self._candidate_upper_bounds(self._candidate_objective_bound)
            self.candidate_vars = self.solver.add_variables(
                self.candidate_indexes,
                name_prefix="candidate_edge_vars",
                lb=0,
                ub=self._candidate_ub,
                var_type="integer" if self.weight_type == int else "continuous",
            )
            used_indexes = [e for e in self.candidate_indexes if self._candidate_ub[e] > 0
                            and (self.candidate_fixed_cost[e] > 0 or self._candidate_indicators_for_all)]
            if used_indexes:
                self.candidate_used_vars = self.solver.add_variables(
                    used_indexes, name_prefix="candidate_edge_used_vars", lb=0, ub=1, var_type="binary")
                for e in used_indexes:
                    self.solver.add_constraint(
                        self.candidate_vars[e] <= self._candidate_ub[e] * self.candidate_used_vars[e],
                        name=f"candidate_edge_used_u={e[0]}_v={e[1]}",
                    )
        candidate_in = {}
        candidate_out = {}
        for (u, v) in self.candidate_indexes:
            candidate_out.setdefault(u, []).append((u, v))
            candidate_in.setdefault(v, []).append((u, v))

        if self.error_norm in ("l2", "l2_normalized"):
            # The squared errors are in the objective (see _encode_min_sum_squared_errors_objective)
            self.edge_error_vars = {}
            for u, v, data in self.G.edges(data=True):
                if (u, v) not in self.edges_to_ignore and self.flow_attr not in data:
                    utils.logger.error(f"{__name__}: Flow attribute '{self.flow_attr}' not found in edge data for edge {str((u, v))}, and this edge is not in the edges_to_ignore list.")
                    raise ValueError(f"Flow attribute '{self.flow_attr}' not found in edge data for edge {str((u, v))}, and this edge is not in the edges_to_ignore list.")
        else:
            # Integer error variables only if the flow values and the weights are integers (with fractional weights, e.g.
            # those of a grid correction, the error |x - f| of an integer x is fractional)
            self.edge_error_vars = self.solver.add_variables(
                self.edge_indexes,
                name_prefix="edge_error_vars",
                lb=0,
                ub=self.ub,
                var_type="integer" if self.weight_type == int and self._integral_weights else "continuous",
            )

        # The elements of the subpath constraints keep a positive corrected flow, and the edges used by several
        # pairwise-incompatible constraints keep enough flow for all of them (see subpath_constraints)
        for index, e in enumerate(sorted(self._constraint_flow_lower_bounds, key=str)):
            self.solver.add_constraint(self.edge_vars[e] >= self._constraint_flow_lower_bounds[e],
                                       name=f"subpath_constraint_min_flow_{index}")

        # Adding flow conservation constraints
        for node in self.G.nodes():
            in_degree, out_degree = self.G.in_degree(node), self.G.out_degree(node)
            cand_in, cand_out = candidate_in.get(node, []), candidate_out.get(node, [])
            if in_degree == 0 or out_degree == 0:
                # A source (or sink) of self.G, where flow may start (or end); this happens only for graphs with cycles,
                # since in an stDAG only the global source and sink are such nodes. With candidate edges, a source can
                # still only start flow (in <= out), and a sink can only end flow (in >= out).
                if (in_degree == 0 and out_degree == 0) or (in_degree == 0 and not cand_in) or (out_degree == 0 and not cand_out):
                    continue
                balance = (self.solver.quicksum([self.edge_vars[e] for e in self.G.in_edges(node)] + [self.candidate_vars[e] for e in cand_in])
                           - self.solver.quicksum([self.edge_vars[e] for e in self.G.out_edges(node)] + [self.candidate_vars[e] for e in cand_out]))
                self.solver.add_constraint(
                    balance <= 0 if in_degree == 0 else balance >= 0,
                    name=f"flow_conservation_{node}",
                )
                continue
            # Flow conservation constraint
            self.solver.add_constraint(
                self.solver.quicksum(
                    [self.edge_vars[(u, v)] for (u, v) in self.G.in_edges(node)]
                    + [self.candidate_vars[e] for e in cand_in]
                )
                - self.solver.quicksum(
                    [self.edge_vars[(u, v)] for (u, v) in self.G.out_edges(node)]
                    + [self.candidate_vars[e] for e in cand_out]
                )
                == 0,
                name=f"flow_conservation_{node}",
            )
        
        # Encoding the edge error variables
        for u, v, data in (self.G.edges(data=True) if self.error_norm == "l1" else []):
            if (u, v) in self.edges_to_ignore:
                # Making sure the error of the edges to ignore gets set to 0
                self.solver.add_constraint(
                    self.edge_error_vars[(u, v)] == 0,
                    name=f"edge_error_u={u}_v={v}",
                )
                continue
            
            # If the edge is not in the edges_to_ignore list, we need to check if it has a flow attribute
            if self.flow_attr not in data:
                utils.logger.error(f"{__name__}: Flow attribute '{self.flow_attr}' not found in edge data for edge {str((u, v))}, and this edge is not in the edges_to_ignore list.")
                raise ValueError(f"Flow attribute '{self.flow_attr}' not found in edge data for edge {str((u, v))}, and this edge is not in the edges_to_ignore list.")
            
            # Getting the flow value of the edge            
            f_u_v = data[self.flow_attr]
            
            # Encoding the error on the edge (u, v) as the difference between 
            # the flow value of the edge and the sum of the weights of the paths that go through it (pi variables)
            # If we minimize the sum of edge_error_vars, then we are minimizing the sum of the absolute errors.
            self.solver.add_constraint(
                f_u_v - self.edge_vars[(u, v)] <= self.edge_error_vars[(u, v)],
                name=f"edge_error_u={u}_v={v}",
            )

            self.solver.add_constraint(
                self.edge_vars[(u, v)] - f_u_v <= self.edge_error_vars[(u, v)],
                name=f"edge_error_u={u}_v={v}",
            )

            if self.weight_type == int and f_u_v != math.floor(f_u_v):
                # Integer flow values and a fractional weight f (e.g. a grid correction): |x - f| on the integers is
                # convex with integer breakpoints; its convex hull adds the chord between a = floor(f) and a + 1. With it,
                # the linear relaxation has an integral optimum (a piecewise-linear convex cost flow with integer breakpoints).
                a = math.floor(f_u_v)
                r = f_u_v - a
                self.solver.add_constraint(
                    self.edge_error_vars[(u, v)] >= r + (1 - 2 * r) * (self.edge_vars[(u, v)] - a),
                    name=f"edge_error_chord_u={u}_v={v}",
                )

    def _encode_min_sum_errors_objective(self):
        
        # Objective function: minimize the sum of the edge error variables
        # plus the sparsity of the solution (i.e. sparsity_lambda * sum of the corrected flow going out of the source)
        # plus the costs of the candidate edges
        self.solver.set_objective(self._l1_objective_expression(), sense="minimize")

    def _l1_objective_expression(self):
        expression = self.solver.quicksum(
                self.edge_error_vars[(u, v)] * self.edge_error_scaling.get((u, v), 1)
                for (u, v) in self.G.edges()
                if (u, v) not in self.edges_to_ignore
            ) + (self.sparsity_lambda * self.solver.quicksum(
                self.edge_vars[(u, v)]
                for (u, v) in self.G.out_edges(self.G.source)) if self.sparsity_lambda > 0 else 0
            )
        candidate_cost = self._candidate_cost_expression()
        return expression if candidate_cost is None else expression + candidate_cost

    def _squared_error_terms(self):
        # The pairs (edge, c_e) of the edges with a squared error term in the "l2" objective
        return [((u, v), self.edge_error_scaling.get((u, v), 1)) for (u, v) in self.G.edges()
                if (u, v) not in self.edges_to_ignore and self.edge_error_scaling.get((u, v), 1) > 0]

    def _sparsity_expression(self):
        if self.sparsity_lambda > 0:
            return self.sparsity_lambda * self.solver.quicksum(
                self.edge_vars[(u, v)] for (u, v) in self.G.out_edges(self.G.source))
        return None

    # Initial half-width of the window of integer flow values around the continuous optimum (int weights, "l2")
    l2_initial_window = 2

    def _encode_min_sum_squared_errors_objective(self):
        """
        The "l2" objective: minimize sum_e c_e (x_e - f_e)^2 (+ the sparsity term), as a convex QP for continuous weights,
        and for integer weights as the exact piecewise-linear MILP over a window around the continuous optimum described
        in the documentation of `error_norm` (see also `solve`, which enlarges the window when needed).
        """
        terms = self._squared_error_terms()
        flow = {e: self.G.edges[e][self.flow_attr] for e, _ in terms}
        if self.weight_type == float or self._l2_direct_miqp():
            # A convex QP; with positive candidate fixed costs (binaries) or with integer weights and positive fixed costs,
            # a convex MIQP, solved exactly by Gurobi (HiGHS is rejected in __init__)
            self.solver.set_sum_of_squares_objective(
                [(c, self.edge_vars[e], flow[e]) for e, c in terms],
                linear_expr=self._extra_linear_objective(),
            )
            return

        # Integer weights: first, the continuous QP, in a separate solver
        self._l2_start_time = time.perf_counter()
        integer_state = (self.solver, self.edge_vars, self.candidate_vars, self.candidate_used_vars, self._candidate_ub)
        self.weight_type = float
        self._create_solver()
        self._encode_flow()
        self.solver.set_sum_of_squares_objective(
            [(c, self.edge_vars[e], flow[e]) for e, c in terms], linear_expr=self._extra_linear_objective())
        status = self._optimize_l2_continuous_qp()
        self.solve_statistics["l2_continuous_status"] = status
        self.solve_statistics["l2_continuous_time"] = time.perf_counter() - self._l2_start_time
        if status != "kOptimal":
            # E54/E55: reported by solve() (returns False), within the time limit, instead of raising here
            utils.logger.error(f"{__name__}: the continuous L2 relaxation was not solved (status {status})")
            self._l2_relaxation_failed = status
            self.weight_type = int
            self.solver, self.edge_vars, self.candidate_vars, self.candidate_used_vars, self._candidate_ub = integer_state
            return
        self._l2_x_star = self.solver.get_values(self._all_flow_vars())
        self.solve_statistics["l2_continuous_objective_value"] = self.solver.get_objective_value()
        self.weight_type = int
        self.solver, self.edge_vars, self.candidate_vars, self.candidate_used_vars, self._candidate_ub = integer_state
        # By the proximity theorem, a window of half-width m (the number of error terms, plus the number of candidate edges,
        # whose linear costs are separable convex terms) is always enough
        self._l2_max_window = max(1, len(terms) + len(self.candidate_indexes))
        self._l2_window = min(max(1, MinErrorFlow.l2_initial_window), self._l2_max_window)
        self.solve_statistics["l2_windows"] = []
        self._encode_l2_integer_window()

    # E54: HiGHS' active-set QP solver can cycle on these QPs (millions of iterations without progress, e.g. on an IsoQuant
    # SIRV graph with weights up to 1.5e4, notes/34). The first attempt gets an iteration limit; if it is reached, the QP is
    # solved again with HiGHS' objective scaled by 2^-4 and then 2^-8 (user_objective_scale), which breaks the cycling.
    l2_highs_qp_iteration_factor = 100
    l2_highs_qp_objective_scales = (-4, -8)

    def _optimize_l2_continuous_qp(self) -> str:
        """Solves the continuous QP of the "l2" norm in self.solver; returns the model status."""
        if self.solver.external_solver != "highs":
            self.solver.optimize()
            return self.solver.get_model_status()
        highs = self.solver.solver
        limit = max(10000, MinErrorFlow.l2_highs_qp_iteration_factor * (highs.getNumCol() + highs.getNumRow()))
        highs.setOptionValue("qp_iteration_limit", int(limit))
        attempts = [None] + list(MinErrorFlow.l2_highs_qp_objective_scales)
        status = None
        for i, scale in enumerate(attempts):
            if i > 0:
                remaining = self._l2_remaining_time()
                if remaining <= 0:
                    return "kTimeLimit"
                self.solver.set_time_limit(remaining)
                highs.setOptionValue("user_objective_scale", int(scale))
                if i == len(attempts) - 1:
                    highs.setOptionValue("qp_iteration_limit", 2147483647)
            self.solver.optimize()
            status = self.solver.get_model_status()
            self.solve_statistics["l2_continuous_attempts"] = i + 1
            if status != "kIterationLimit":
                return status
        return status

    def _l2_remaining_time(self) -> float:
        """The time left of the time limit of solver_options, since the start of the l2 encoding (inf if no limit)."""
        tl = self.solver_options.get("time_limit", float("inf")) if isinstance(self.solver_options, dict) else float("inf")
        if tl is None or tl == float("inf"):
            return float("inf")
        return tl - (time.perf_counter() - self._l2_start_time)

    def _l2_direct_miqp(self) -> bool:
        # Integer weights, "l2" and positive candidate fixed costs: the window method relies on total unimodularity,
        # which the fixed-charge binaries break, so the integer QP is solved directly (by Gurobi)
        return self.weight_type == int and self.error_norm == "l2" and any(F > 0 for F in self.candidate_fixed_cost.values())

    def _l2_window_bounds(self, e):
        lo = max(0, math.floor(self._l2_x_star[e]) - self._l2_window)
        hi = min(math.floor(self._flow_var_ub(e)), math.ceil(self._l2_x_star[e]) + self._l2_window)
        return lo, hi

    def _encode_l2_integer_window(self):
        """
        Integer weights, "l2": the flow value of every edge is restricted to the integers of [lo_e, hi_e], a window of half-width
        `self._l2_window` around the continuous optimum x*, and the square of the error of every edge is replaced by the maximum
        of its tangents at the integers of the window, which is exact on these integers. The constraint matrix is a network
        matrix plus the tangent rows of separable terms, so the linear relaxation has an integral optimum (a convex
        piecewise-linear cost flow with integer breakpoints), and the MILP is solved at the root in practice.
        """
        terms = self._squared_error_terms()
        flow = {e: self.G.edges[e][self.flow_attr] for e, _ in terms}
        self.solve_statistics["l2_windows"].append(self._l2_window)
        all_flow_vars = self._all_flow_vars()
        for e in self.edge_indexes + self.candidate_indexes:
            lo, hi = self._l2_window_bounds(e)
            self.solver.add_constraint(all_flow_vars[e] >= lo, name=f"l2_window_lb_{e[0]}_{e[1]}")
            self.solver.add_constraint(all_flow_vars[e] <= hi, name=f"l2_window_ub_{e[0]}_{e[1]}")
        self.squared_error_vars = self.solver.add_variables(
            [e for e, _ in terms], name_prefix="squared_error_vars", lb=0, ub=float("inf"), var_type="continuous")
        num_tangents = 0
        for e, c in terms:
            lo, hi = self._l2_window_bounds(e)
            # Tangent of d^2 at every residual a = f_e - x, for integer x in [lo, hi]: t_e >= 2 a d - a^2, d = f_e - x_e
            for x in range(lo, hi + 1):
                a = flow[e] - x
                self.solver.add_constraint(
                    self.squared_error_vars[e] >= 2 * a * (flow[e] - self.edge_vars[e]) - a * a,
                    name=f"l2_tangent_{e[0]}_{e[1]}_{x}",
                )
                num_tangents += 1
        self.solve_statistics["l2_num_tangents"] = num_tangents
        extra = self._extra_linear_objective()
        objective = self.solver.quicksum(c * self.squared_error_vars[e] for e, c in terms)
        self.solver.set_objective(objective + extra if extra is not None else objective, sense="minimize")

    def _l2_window_is_binding(self) -> bool:
        """
        Whether the optimum of the window model has some flow value at an end of its window that is not a bound of the
        full problem (0, or the upper bound). If not, the optimum is a local, hence (by convexity of the piecewise-linear
        interpolation of the objective) global, optimum of the problem without the window.
        """
        if self._l2_window >= self._l2_max_window:
            return False
        values = self.solver.get_values(self._all_flow_vars())
        for e in self.edge_indexes + self.candidate_indexes:
            lo, hi = self._l2_window_bounds(e)
            x = round(values[e])
            if (x <= lo and lo > 0) or (x >= hi and hi < math.floor(self._flow_var_ub(e))):
                return True
        return False

    def _encode_normalized_squared_errors_objective(self):
        """
        The "l2_normalized" objective (Besançon's relaxation): min sum_e c_e (x_e - tau f_e)^2 over the flows x of value 1 and tau >= 0.
        """
        terms = self._squared_error_terms()
        self.tau_var = self.solver.add_variables(["tau"], name_prefix="tau_var", lb=0, ub=float("inf"), var_type="continuous")["tau"]
        self.solver.add_constraint(
            self.solver.quicksum(self.edge_vars[e] for e in self.G.out_edges(self.G.source)) == 1,
            name="unit_flow_value",
        )
        self.solver.set_sum_of_squares_objective(
            [(c, [(1, self.edge_vars[e]), (-self.G.edges[e][self.flow_attr], self.tau_var)], 0) for e, c in terms])

    def _encode_different_flow_values_and_objective(
            self, 
            edge_subset: list,
            objective_value: float, 
            ub_different_flow_values: int):

        utils.logger.debug(f"{__name__}: ub_diff_flow_values = {ub_different_flow_values}")
        utils.logger.debug(f"{__name__}: objective_value = {objective_value}, ub_diff_flow_values = {ub_different_flow_values}")

        self.all_flow_values_indexes = [i for i in range(ub_different_flow_values)]
        self.flow_value_map_indexes = [(u, v, i) for (u,v) in edge_subset for i in range(ub_different_flow_values)]

        self.all_flow_values_vars = self.solver.add_variables(
            self.all_flow_values_indexes, 
            name_prefix="all_flow_values_vars", 
            lb=0, 
            ub=self.ub, 
            var_type="integer" if self.weight_type == int else "continuous",
        )
        self.all_flow_values_used_indicator_vars = self.solver.add_variables(
            self.all_flow_values_indexes, 
            name_prefix="all_flow_values_used_indicator_vars",
            lb=0, 
            ub=1, 
            var_type="binary",
        )
        # flow_value_map_vars[(u, v, i)] = 1 if the flow value of edge (u, v) is equal to all_flow_values_vars[i], 0 otherwise
        self.flow_value_map_vars = self.solver.add_variables(
            self.flow_value_map_indexes, 
            name_prefix="flow_values_map_vars", 
            lb=0, 
            ub=1, 
            var_type="binary",
        )
        
        # The candidate edges that may be used: each has one of the flow values if it is used (z_e = 1), and flow 0 otherwise
        candidate_subset = [e for e in self.candidate_indexes if e in self.candidate_used_vars]
        if candidate_subset:
            candidate_map_indexes = [(u, v, i) for (u, v) in candidate_subset for i in range(ub_different_flow_values)]
            candidate_map_vars = self.solver.add_variables(
                candidate_map_indexes, name_prefix="candidate_flow_values_map_vars", lb=0, ub=1, var_type="binary")
        for (u, v) in candidate_subset:
            self.solver.add_constraint(
                self.solver.quicksum(candidate_map_vars[(u, v, i)] for i in self.all_flow_values_indexes)
                == self.candidate_used_vars[(u, v)],
                name=f"candidate_flow_value_map_sum_{u}_{v}",
            )
            for i in self.all_flow_values_indexes:
                self.solver.add_constraint(
                    self.candidate_vars[(u, v)] <= self.all_flow_values_vars[i] + self.ub * (1 - candidate_map_vars[(u, v, i)]),
                    name=f"candidate_flow_value_product_sum_{u}_{v}_{i}_a",
                )
                self.solver.add_constraint(
                    self.candidate_vars[(u, v)] >= self.all_flow_values_vars[i] - self.ub * (1 - candidate_map_vars[(u, v, i)]),
                    name=f"candidate_flow_value_product_sum_{u}_{v}_{i}_b",
                )
                self.solver.add_constraint(
                    self.all_flow_values_used_indicator_vars[i] >= candidate_map_vars[(u, v, i)],
                    name=f"candidate_all_flow_values_used_indicator_{u}_{v}_{i}",
                )

        for (u, v) in edge_subset:
            # flow_value_map_vars[(u, v, i)] is 1 for exactly one i, for all (u, v) in G.edges()
            self.solver.add_constraint(
                self.solver.quicksum(
                    self.flow_value_map_vars[(u, v, i)]
                    for i in self.all_flow_values_indexes
                ) == 1,
                name=f"flow_value_map_sum_equal_1_{u}_{v}",
            )
            for i in self.all_flow_values_indexes:
                # self.edge_vars[(u, v)] = sum(flow_value_product_vars[(u, v, i)] for i in all_flow_values_indexes)
                self.solver.add_constraint(
                    self.edge_vars[(u, v)] <= self.all_flow_values_vars[i] + self.ub * (1 - self.flow_value_map_vars[(u, v, i)]),
                    name=f"flow_value_product_sum_{u}_{v}_{i}_a",
                )
                self.solver.add_constraint(
                    self.edge_vars[(u, v)] >= self.all_flow_values_vars[i] - self.ub * (1 - self.flow_value_map_vars[(u, v, i)]),
                    name=f"flow_value_product_sum_{u}_{v}_{i}_b",
                )
                # all_flow_values_used_indicator_vars[i] = 1 if flow_value_map_vars[(u, v, i)] is 1 for some edge (u, v)
                self.solver.add_constraint(
                    self.all_flow_values_used_indicator_vars[i] >= self.flow_value_map_vars[(u, v, i)],
                    name=f"all_flow_values_used_indicator_{u}_{v}_{i}",
                )

        utils.logger.debug(f"{__name__}: adding epsilon constraint, with bound = {(1 + self.different_flow_values_epsilon) * objective_value}")
        # The sum of errors (plus the sparsity term and the costs of the candidate edges) is at most 1+epsilon times the objective value
        self.solver.add_constraint(
            self._l1_objective_expression() <= (1 + self.different_flow_values_epsilon) * objective_value,
            name="epsilon_constraint",
        )

        # We minimize the number of used flow values
        self.solver.set_objective(
            self.solver.quicksum(
                self.all_flow_values_used_indicator_vars[i]
                for i in self.all_flow_values_indexes),
            sense="minimize",
        )

    # ------------------------------------------------------------------------------------------------ grid correction
    #: The defaults of `grid_auto_options` (see `grid_unit="auto"`)
    grid_auto_defaults = {
        # a doubling grid (chosen on held-out-protocol data, flowpaths-paper notes/44: with steps of 1.5 the count
        # "stops dropping" too early, by chance)
        "taus": (1, 2, 4, 8),
        "rel_drop": 0.0,
        "mfd_optimization_options": {"mode": "auto"},
        # "bounds": decide each comparison of the scan with MFD lower / upper bounds when they suffice, else with one
        # MFD and one capped MFD (same rule as "full", cheaper; flowpaths-paper notes/44 Follow-up); "full": one MFD
        # per value of q
        "scan": "bounds",
    }

    def _init_grid(self, G, grid_unit, grid_auto_options, weight_type, kwargs):
        """Grid correction (see `grid_unit`): validates the options; the models are built by `solve()`."""
        if isinstance(grid_unit, str):
            if grid_unit != "auto":
                utils.logger.error(f"{__name__}: grid_unit must be a number > 0 or 'auto', not {grid_unit!r}")
                raise ValueError(f"grid_unit must be a number > 0 or 'auto', not {grid_unit!r}")
        elif isinstance(grid_unit, bool) or not isinstance(grid_unit, (int, float)) or not math.isfinite(grid_unit) or grid_unit <= 0:
            utils.logger.error(f"{__name__}: grid_unit must be a number > 0 or 'auto', not {grid_unit!r}")
            raise ValueError(f"grid_unit must be a number > 0 or 'auto', not {grid_unit!r}")
        if kwargs["error_norm"] not in ("l1", "l2"):
            utils.logger.error(f"{__name__}: grid_unit requires error_norm 'l1' or 'l2', not {kwargs['error_norm']!r}")
            raise ValueError(f"grid_unit requires error_norm 'l1' or 'l2', not {kwargs['error_norm']!r}")
        if kwargs["few_flow_values_epsilon"] not in (None, 0):
            utils.logger.error(f"{__name__}: few_flow_values_epsilon is not supported with grid_unit")
            raise ValueError("few_flow_values_epsilon is not supported with grid_unit")
        if weight_type not in [int, float]:
            utils.logger.error(f"{__name__}: weight_type must be either int or float, not {weight_type}")
            raise ValueError(f"weight_type must be either int or float, not {weight_type}")
        options = dict(MinErrorFlow.grid_auto_defaults)
        unknown = set(grid_auto_options or {}) - set(options)
        if unknown:
            utils.logger.error(f"{__name__}: unknown grid_auto_options {sorted(unknown)}")
            raise ValueError(f"unknown grid_auto_options {sorted(unknown)}; known: {sorted(options)}")
        options.update(grid_auto_options or {})
        if not options["taus"] or any(t <= 0 for t in options["taus"]) or not 0 <= options["rel_drop"] < 1:
            raise ValueError("grid_auto_options: taus must be positive numbers and 0 <= rel_drop < 1")
        if options["scan"] not in ("bounds", "full"):
            raise ValueError(f"grid_auto_options: scan must be 'bounds' or 'full', not {options['scan']!r}")
        flow_attr, origin = kwargs["flow_attr"], kwargs["flow_attr_origin"]
        if origin not in ("node", "edge"):
            utils.logger.error(f"flow_attr_origin must be either 'node' or 'edge', not {origin}")
            raise ValueError(f"flow_attr_origin must be either 'node' or 'edge', not {origin}")
        items = G.nodes(data=True) if origin == "node" else ((u, v, d) for u, v, d in G.edges(data=True))
        values = [data[flow_attr] for *_, data in items if flow_attr in data]
        self._grid = {"G": G, "unit": grid_unit, "options": options, "kwargs": kwargs,
                      "integer_weights": all(float(w).is_integer() for w in values)}
        self.G_input = G
        self.flow_attr = flow_attr
        self.flow_attr_origin = origin
        self.error_norm = kwargs["error_norm"]
        self.weight_type = weight_type
        self.solver_options = kwargs["solver_options"]
        self.solve_statistics = dict()
        self._solution = None
        self._is_solved = None
        self.grid_unit_value = None
        self._grid_inner = None
        self._grid_auto_mfd = None

    def _grid_scale(self, q) -> float:
        # The factor between the objective in x = q * y and the objective of the model in y
        return q if self.error_norm == "l1" else q * q

    def _grid_model(self, q, solver_options) -> "MinErrorFlow":
        """The correction model in y = x / q: the weights divided by q, integer flow values, and the costs scaled so that
        its objective is the objective in x divided by `_grid_scale(q)`."""
        kw = dict(self._grid["kwargs"])
        s = self._grid_scale(q)
        G = self._grid["G"].copy()
        items = G.nodes(data=True) if self.flow_attr_origin == "node" else ((u, v, d) for u, v, d in G.edges(data=True))
        for *_, data in items:
            if self.flow_attr in data:
                data[self.flow_attr] = data[self.flow_attr] / q
        kw["sparsity_lambda"] = kw["sparsity_lambda"] * q / s
        kw["candidate_edge_unit_cost"] = kw["candidate_edge_unit_cost"] * q / s
        kw["candidate_edge_fixed_cost"] = kw["candidate_edge_fixed_cost"] / s
        if isinstance(kw["candidate_edges"], dict):
            scaled = {}
            for e, costs in kw["candidate_edges"].items():
                costs = dict(costs or {})
                if "unit_cost" in costs:
                    costs["unit_cost"] = costs["unit_cost"] * q / s
                if "fixed_cost" in costs:
                    costs["fixed_cost"] = costs["fixed_cost"] / s
                scaled[e] = costs
            kw["candidate_edges"] = scaled
        m = kw["subpath_constraints_min_flow"]
        kw["subpath_constraints_min_flow"] = math.ceil(m / q - 1e-9) if m > 0 else 0
        kw["solver_options"] = solver_options
        return MinErrorFlow(G, weight_type=int, **kw)

    def _grid_mfd(self, Y, solver_options, max_k=None):
        """MinFlowDecomp of the (pruned) grid graph Y (integer values y), as in `grid_unit="auto"`. With `max_k`, it only
        decides whether a decomposition into at most `max_k` paths exists (its loop over k stops above `max_k`; if
        solved, the decomposition is still a minimum one, since the loop goes upwards from a lower bound)."""
        from flowpaths.minflowdecomp import MinFlowDecomp
        kw = self._grid["kwargs"]
        optimization_options = dict(self._grid["options"]["mfd_optimization_options"] or {})
        if max_k is not None:
            optimization_options["exact_flow_max_k"] = max_k
        if self.flow_attr_origin == "node":
            present = lambda x: x in Y
        else:
            present = lambda x: Y.has_edge(*x)
        return MinFlowDecomp(
            Y, self.flow_attr, flow_attr_origin=self.flow_attr_origin, weight_type=int,
            subpath_constraints=list(kw["subpath_constraints"] or []),
            elements_to_ignore=[x for x in kw["elements_to_ignore"] if present(x)],
            additional_starts=[v for v in kw["additional_starts"] if v in Y],
            additional_ends=[v for v in kw["additional_ends"] if v in Y],
            optimization_options=optimization_options,
            solver_options=solver_options)

    def _grid_solve(self) -> bool:
        start = time.perf_counter()
        so = dict(self.solver_options or {})
        time_limit = so.get("time_limit", float("inf"))
        time_limit = float("inf") if time_limit is None else time_limit
        remaining = lambda: time_limit - (time.perf_counter() - start)
        with_limit = lambda t: dict(so, time_limit=max(t, 1e-3)) if time_limit != float("inf") else dict(so)
        stats = self.solve_statistics
        stats["grid_mfd_time"] = 0.0
        self._is_solved = False
        if self._grid["unit"] != "auto":
            q = self._grid["unit"]
            inner = self._grid_model(q, with_limit(remaining()))
            ok = inner.solve()
            stats["grid_correction_time"] = time.perf_counter() - start
            stats["milp_solver_status"] = inner.solve_statistics.get("milp_solver_status")
            if ok:
                self._grid_inner, self.grid_unit_value, self._is_solved = inner, q, True
            stats["grid_unit"] = self.grid_unit_value
            return self._is_solved

        options = self._grid["options"]
        integer = self._grid["integer_weights"]
        kw = dict(self._grid["kwargs"], error_norm="l1", solver_options=with_limit(remaining()))
        plain = MinErrorFlow(self._grid["G"], weight_type=int if integer else float, **kw)
        if not plain.solve():
            stats["grid_correction_time"] = time.perf_counter() - start
            stats["milp_solver_status"] = plain.solve_statistics.get("milp_solver_status")
            return False
        weighted = [e for e in plain.G.edges() if e not in plain.edges_to_ignore and self.flow_attr in plain.G.edges[e]]
        error = plain.get_solution()["error"]
        mean_error = error / len(weighted) if weighted else 0.0
        stats["grid_auto_plain_l1_error"] = error
        stats["grid_auto_mean_error"] = mean_error
        scan = stats["grid_auto_scan"] = []
        correction_time = time.perf_counter() - start
        if mean_error <= 1e-9:
            # The weights already form a flow: the plain correction (q = 1 for integer weights)
            if integer:
                inner = self._grid_model(1, with_limit(remaining()))
                if inner.solve():
                    self._grid_inner, self.grid_unit_value, self._is_solved = inner, 1, True
            else:
                self._grid_inner, self.grid_unit_value, self._is_solved = plain, None, True
            stats["grid_correction_time"] = time.perf_counter() - start
            stats["grid_unit"] = self.grid_unit_value
            return self._is_solved

        candidates = []
        for tau in sorted(options["taus"]):
            q = max(1, round(tau * mean_error)) if integer else tau * mean_error
            if all(q != c[1] for c in candidates):
                candidates.append((tau, q))
        if options["scan"] == "bounds":
            return self._grid_scan_with_bounds(candidates, remaining, with_limit, correction_time)
        # chosen / previous / last_solved / last_corrected: (tau, q, model, MinFlowDecomp or None, number of paths)
        chosen, previous, last_solved, last_corrected = None, None, None, None
        for i, (tau, q) in enumerate(candidates):
            if remaining() <= 0:
                break
            t0 = time.perf_counter()
            inner = self._grid_model(q, with_limit(remaining()))
            ok = inner.solve()
            record = {"tau": tau, "q": q, "corrected": bool(ok), "correction_time": time.perf_counter() - t0}
            correction_time += record["correction_time"]
            scan.append(record)
            if not ok:
                break
            record["error"] = inner.get_solution()["error"] * self._grid_scale(q)
            t0 = time.perf_counter()
            num_paths, mfd = float("inf"), None
            Y = prune_zero_flow(inner.get_solution()["graph"], self.flow_attr, self.flow_attr_origin)
            if Y.number_of_edges() == 0:
                # q is so large that the corrected flow is zero (and so for every larger q): not a candidate
                record["num_paths"], record["mfd_time"], record["zero_flow"] = None, 0.0, True
                break
            if remaining() > 0:
                try:
                    mfd = self._grid_mfd(Y, with_limit(remaining() / (len(candidates) - i)))
                    if mfd.solve():
                        num_paths = sum(1 for w in mfd.get_solution()["weights"] if w > 0)
                    else:
                        mfd = None
                except Exception as exc:  # e.g. a time limit while building the model
                    utils.logger.warning(f"{__name__}: grid_unit='auto': MinFlowDecomp at q = {q} failed: {exc}")
                    mfd = None
            record["mfd_time"] = time.perf_counter() - t0
            record["num_paths"] = num_paths if mfd is not None else None
            stats["grid_mfd_time"] += record["mfd_time"]
            current = (tau, q, inner, mfd, num_paths)
            last_corrected = current
            if mfd is not None:
                last_solved = current
            # stop: the number of paths stops dropping after the previous q (a decomposition not solved in its share
            # of the time counts as still dropping)
            if mfd is not None and previous is not None and previous[3] is not None and num_paths >= (1 - options["rel_drop"]) * previous[4]:
                chosen = previous
                break
            previous = current
        if chosen is None:
            # never stopped dropping: the largest q whose decomposition was solved, else the last corrected one
            chosen = last_solved if last_solved is not None else last_corrected
        stats["grid_correction_time"] = correction_time
        if chosen is None:
            stats["grid_unit"] = None
            return False
        tau, q, inner, mfd = chosen[:4]
        self._grid_inner, self.grid_unit_value, self._grid_auto_mfd, self._is_solved = inner, q, mfd, True
        stats["grid_unit"] = q
        stats["grid_auto_tau"] = tau
        stats["milp_solver_status"] = inner.solve_statistics.get("milp_solver_status")
        return True

    def _grid_scan_with_bounds(self, candidates, remaining, with_limit, correction_time) -> bool:
        """The scan of `grid_unit="auto"` with `grid_auto_options["scan"] = "bounds"`: the same rule as the full scan
        (the smallest q_i with n(q_{i+1}) >= (1 - rel_drop) n(q_i), n = number of paths of an MFD), but each comparison
        is decided as cheaply as possible:

        1. by the lower bound of `MinFlowDecomp` (`get_lowerbound_k()`) and the greedy decomposition (an upper bound):
           stop if lb(q_{i+1}) >= (1 - rel_drop) ub(q_i), drop if ub(q_{i+1}) < (1 - rel_drop) lb(q_i);
        2. else by an MFD of the larger q (the easier one), then, if still undecided, by an MFD of q_i capped at the
           largest number of paths for which the scan stops (if it exceeds it, the count drops); if n(q_i) is known
           (the previous comparison), only the MFD of q_{i+1} capped at the largest number of paths that drops.

        Every decision is the one of the full scan when the decompositions are solved; as there, a decomposition that is
        not solved in its share of the time counts as "still dropping". If the count never stops dropping: the largest
        q whose decomposition is solved (tried from the largest q downwards)."""
        stats = self.solve_statistics
        options = self._grid["options"]
        factor = 1 - options["rel_drop"]
        eps = 1e-9
        scan = stats["grid_auto_scan"]
        # per candidate: record, model, pruned graph Y, lb, ub, n (MFD paths), mfd (solved MinFlowDecomp), failed
        states = []

        def correct(i):
            """The grid correction of candidate i; False if not solved or zero (the scan ends there)."""
            if i < len(states):
                return states[i] is not None
            tau, q = candidates[i]
            if remaining() <= 0:
                states.append(None)
                return False
            t0 = time.perf_counter()
            inner = self._grid_model(q, with_limit(remaining()))
            ok = inner.solve()
            record = {"tau": tau, "q": q, "corrected": bool(ok), "correction_time": time.perf_counter() - t0,
                      "num_paths": None, "mfd_time": 0.0}
            nonlocal correction_time
            correction_time += record["correction_time"]
            scan.append(record)
            if not ok:
                states.append(None)
                return False
            record["error"] = inner.get_solution()["error"] * self._grid_scale(q)
            Y = prune_zero_flow(inner.get_solution()["graph"], self.flow_attr, self.flow_attr_origin)
            if Y.number_of_edges() == 0:
                # q is so large that the corrected flow is zero (and so for every larger q): not a candidate
                record["zero_flow"] = True
                states.append(None)
                return False
            states.append({"record": record, "model": inner, "Y": Y, "lb": None, "ub": None, "n": None, "mfd": None,
                           "failed": False, "index": i})
            return True

        def timed(state, function):
            t0 = time.perf_counter()
            try:
                return function()
            finally:
                elapsed = time.perf_counter() - t0
                state["record"]["mfd_time"] += elapsed
                stats["grid_mfd_time"] += elapsed

        def bounds(state):
            if state["lb"] is not None:
                return
            def compute():
                lb, ub = 1, float("inf")
                try:
                    model = self._grid_mfd(state["Y"], with_limit(remaining()))
                    lb = model.get_lowerbound_k()
                    greedy = model._greedy_num_paths()
                    if greedy is not None:
                        ub = greedy
                except Exception as exc:  # e.g. a time limit while computing a bound
                    utils.logger.warning(f"{__name__}: grid_unit='auto': MFD bounds at q = {state['record']['q']} failed: {exc}")
                return lb, ub
            state["lb"], state["ub"] = timed(state, compute)
            state["record"]["lb"], state["record"]["ub"] = state["lb"], state["ub"]

        def solve(state, parts, max_k=None):
            """MFD of the state (capped at max_k if given): 'solved' (n known), 'exceeded' (n > max_k) or 'unsolved'."""
            if state["failed"] or remaining() <= 0:
                return "unsolved"
            def run():
                try:
                    mfd = self._grid_mfd(state["Y"], with_limit(remaining() / max(1, parts)), max_k=max_k)
                    if mfd.solve():
                        return "solved", mfd
                    # (with the component split, each component is capped at max_k: one above it means more than max_k)
                    models = [mfd] + list(getattr(mfd, "_component_models", None) or [])
                    if max_k is not None and any(m.solve_statistics.get("exact_flow_max_k_exceeded") for m in models):
                        return "exceeded", None
                except Exception as exc:  # e.g. a time limit while building the model
                    utils.logger.warning(f"{__name__}: grid_unit='auto': MinFlowDecomp at q = {state['record']['q']} failed: {exc}")
                return "unsolved", None
            outcome, mfd = timed(state, run)
            if outcome == "solved":
                n = sum(1 for w in mfd.get_solution()["weights"] if w > 0)
                state["n"] = state["lb"] = state["ub"] = n
                state["mfd"] = mfd
                state["record"]["num_paths"] = n
                if max_k is not None and n > max_k:
                    # (e.g. a certificate of the lower bound, or the components capped separately: still a minimum)
                    outcome = "exceeded"
            elif outcome == "exceeded":
                state["lb"] = max(state["lb"] or 1, max_k + 1)
            else:
                state["failed"] = True
            state["record"].setdefault("mfd_runs", []).append({"max_k": max_k, "outcome": outcome})
            return outcome

        def by_bounds(p, c):
            if c["lb"] >= factor * p["ub"] - eps:
                return "stop"
            if c["ub"] < factor * p["lb"] - eps:
                return "drop"
            return None

        def decide(p, c):
            """'stop' if n(c) >= factor * n(p), else 'drop' (also when a needed decomposition is not solved)."""
            bounds(p)
            bounds(c)
            decision = by_bounds(p, c)
            if decision is not None:
                return decision, "bounds"
            # (each comparison gets an equal share of the remaining time, as each decomposition of the full scan)
            parts = len(candidates) - c["index"]
            if p["n"] is not None:
                # drop iff n(c) <= max_k
                max_k = math.ceil(factor * p["n"] - eps) - 1
                outcome = solve(c, parts, max_k=max_k)
                return ("drop" if outcome != "exceeded" else "stop"), f"capped mfd ({outcome})"
            if solve(c, parts) != "solved":
                return "drop", "mfd unsolved"
            decision = by_bounds(p, c)
            if decision is not None:
                return decision, "mfd + bounds"
            # stop iff n(p) <= max_k
            max_k = math.floor(c["n"] / factor + eps)
            outcome = solve(p, parts, max_k=max_k)
            return ("stop" if outcome == "solved" else "drop"), f"mfd + capped mfd ({outcome})"

        if not correct(0):
            stats["grid_correction_time"] = correction_time
            stats["grid_unit"] = None
            return False
        chosen, i = None, 0
        while i + 1 < len(candidates) and correct(i + 1):
            decision, how = decide(states[i], states[i + 1])
            states[i + 1]["record"]["decision"] = decision
            states[i + 1]["record"]["decided_by"] = how
            if decision == "stop":
                chosen = states[i]
                break
            i += 1
        if chosen is None:
            # never stopped dropping: the largest q whose decomposition is solved (from the largest q downwards; one not
            # tried yet gets all the remaining time, since the largest q is the easiest to decompose), else the largest
            # corrected q
            corrected = [s for s in states if s is not None]
            for state in reversed(corrected):
                if state["n"] is not None or solve(state, 1) == "solved":
                    chosen = state
                    break
            if chosen is None:
                chosen = corrected[-1]
        stats["grid_correction_time"] = correction_time
        q, tau = chosen["record"]["q"], chosen["record"]["tau"]
        self._grid_inner, self.grid_unit_value, self._grid_auto_mfd, self._is_solved = chosen["model"], q, chosen["mfd"], True
        stats["grid_unit"] = q
        stats["grid_auto_tau"] = tau
        stats["milp_solver_status"] = chosen["model"].solve_statistics.get("milp_solver_status")
        return True

    def _grid_get_solution(self):
        if self._solution is not None:
            return self._solution
        self._check_is_solved()
        inner_solution = self._grid_inner.get_solution()
        q = self.grid_unit_value
        if q is None:
            self._solution = dict(inner_solution, grid_unit=None, grid_graph=None)
            return self._solution
        s = self._grid_scale(q)
        integral = float(q).is_integer()
        value = (lambda y: int(round(y)) * int(q)) if integral else (lambda y: q * y)
        graph = deepcopy(inner_solution["graph"])
        original = self._grid["G"]
        if self.flow_attr_origin == "node":
            for v, data in graph.nodes(data=True):
                if self.flow_attr in data:
                    data[self.flow_attr] = value(data[self.flow_attr])
        else:
            for u, v, data in graph.edges(data=True):
                if self.flow_attr in data:
                    data[self.flow_attr] = value(data[self.flow_attr])
        added = {e: value(y) for e, y in inner_solution["added_edges"].items()}
        self._solution = {
            "graph": graph,
            "error": inner_solution["error"] * s,
            "objective_value": inner_solution["objective_value"] * s,
            "added_edges": added,
            "candidate_edges_cost": inner_solution["candidate_edges_cost"] * s,
            "grid_unit": q,
            "grid_graph": inner_solution["graph"],
        }
        return self._solution

    def solve(self):
        """
        Solves the problem. Returns `True` if the model was solved, `False` otherwise.
        """
        if self._grid is not None:
            return self._grid_solve()
        utils.logger.info(f"{__name__}: solving with graph id = {utils.fpid(self.G)}")
        start_time = time.perf_counter()
        if getattr(self, "_l2_relaxation_failed", None) is not None:
            # E54: the continuous QP of the "l2" norm was not solved (e.g. time limit): no solution
            self.solve_statistics["milp_solver_status"] = f"l2_continuous_{self._l2_relaxation_failed}"
            self._is_solved = False
            return False
        windows = self.error_norm == "l2" and self.weight_type == int and not self._l2_direct_miqp()
        if windows:
            # E55: the QP and the windows share the time limit of solver_options
            remaining = self._l2_remaining_time()
            if remaining <= 0:
                self.solve_statistics["milp_solver_status"] = "kTimeLimit"
                self._is_solved = False
                return False
            if remaining != float("inf"):
                self.solver.set_time_limit(remaining)
        self.solver.optimize()
        if windows:
            # Enlarge the window of integer flow values until it is not binding (at most the proximity bound)
            while self.solver.get_model_status() == "kOptimal" and self._l2_window_is_binding():
                self._l2_window = min(self._l2_max_window, 4 * self._l2_window)
                utils.logger.info(f"{__name__}: the window is binding, enlarging it to {self._l2_window}")
                remaining = self._l2_remaining_time()
                if remaining <= 0:
                    # the window was still binding: the integer optimum is not certified
                    self.solve_statistics["milp_solve_time"] = time.perf_counter() - start_time
                    self.solve_statistics["milp_solver_status"] = "kTimeLimit"
                    self._is_solved = False
                    return False
                self._create_solver()
                self._encode_flow()
                self._encode_l2_integer_window()
                if remaining != float("inf"):
                    self.solver.set_time_limit(remaining)
                self.solver.optimize()
        self.solve_statistics[f"milp_solve_time"] = (time.perf_counter() - start_time)

        self.solve_statistics[f"milp_solver_status"] = self.solver.get_model_status()

        if self.solver.get_model_status() == "kOptimal":
            if self.different_flow_values_epsilon is None:
                self._is_solved = True
                utils.logger.info(f"{__name__}: model solved with objective value = {self.solver.get_objective_value()}")
                return True
            else:
                # We need to encode the different flow values variant
                objective_value = self.solver.get_objective_value()
                
                # If the objective value is 0, then we can stop here
                # because we cannot get a different solution
                if objective_value == 0:
                    self._is_solved = True
                    utils.logger.info(f"{__name__}: model solved with objective value = {objective_value}. We could not find change the flow values because the objective function was 0.")
                    return True

                self._is_solved = True # START hack to get the corrected flow values
                first_solution = self.get_solution()
                first_edge_sol = dict(self.edge_sol)
                # The solution of the first model must not be returned by get_solution after the second model is solved
                self._solution = None
                self.edge_sol = {}
                self._is_solved = False # END hack to get the corrected flow values

                # Pick 30 random edges of G.edges()
                edge_subset = [e for e in self.original_graph_copy.edges()]
                # edge_subset = edge_subset[:30]        

                # Getting all the different flow values in the corrected flow (of the edges in edge_subset and of the
                # added candidate edges): the first solution is feasible for the second model with this many values
                ub_different_flow_values = len(set(
                    [first_edge_sol[(u, v)] for (u, v) in edge_subset]
                    + list(first_solution["added_edges"].values())
                ))

                utils.logger.info(f"{__name__}: re-solving now by minimizing the number of different flow values within 1 + epsilon tolerance to the objective value, i.e. <=(1+{self.different_flow_values_epsilon})*{objective_value}")
                self._create_solver()
                if self.candidate_indexes:
                    # Every candidate edge gets a "used" binary (a used edge has one of the flow values), and the objective
                    # of the second model is at most (1 + epsilon) * objective_value
                    self._candidate_indicators_for_all = True
                    self._candidate_objective_bound = (1 + self.different_flow_values_epsilon) * objective_value
                self._encode_flow()
                self._encode_different_flow_values_and_objective(
                    edge_subset=edge_subset,
                    objective_value=objective_value,
                    ub_different_flow_values=ub_different_flow_values,
                )
                self.solver.optimize()
                self.solve_statistics[f"milp_solve_time"] += (time.perf_counter() - start_time)
                self.solve_statistics[f"milp_solver_status"] = self.solver.get_model_status()
                
                if self.solver.get_model_status() == "kOptimal":
                    self._is_solved = True
                    self._few_flow_values_solved = True
                    utils.logger.info(f"{__name__}: model solved with objective value = {objective_value}")
                    return True
                else:
                    utils.logger.warning(f"{__name__}: model not solved, status = {self.solver.get_model_status()}")
                
        self._is_solved = False
        return False

    def is_solved(self):
        """
        Returns `True` if the model was solved, `False` otherwise.
        """
        return self._is_solved
    
    def _check_is_solved(self):
        if not self.is_solved():
            raise Exception(
                "Model not solved. If you want to solve it, call the solve method first. \
                  If you already ran the solve method, then the model is infeasible, or you need to increase parameter time_limit."
            )

    def get_solution(self):
        """
        Returns the solution to the problem, if the model was solved, as a dictionary containing the following keys:

        - `graph`: the corrected graph, as a networkx DiGraph.
        - `error`: the error of the solution: with `error_norm="l1"`, the sum of the absolute differences between the original weights and the corrected weights;
          with `"l2"` and `"l2_normalized"`, the sum of their squared differences (in both cases over the non-ignored edges, and without error scaling).
        - `objective_value`: the value of the objective function (with `"l2_normalized"`, that of the relaxation over the flows of value 1, before the rescaling),
          including the sparsity term and the costs of the candidate edges. With `few_flow_values_epsilon`, it is the value of this objective
          for the returned solution (at most $(1+\\varepsilon)$ times the optimum), and the number of distinct flow values of the second model
          is in `solve_statistics["few_flow_values_number"]`.
        - `added_edges`: a dict `{(u, v): flow}` of the candidate edges (see `candidate_edges`) with positive corrected flow
          (greater than the solver tolerance, with `weight_type=float`), which are the edges added to `graph`. Empty if there are no candidate edges.
          If there are candidate edges, the list of the added edges is also stored in `graph.graph["added_edges"]`.
          With `flow_attr_origin="edge"`, an added edge has its flow as attribute `flow_attr`; with `flow_attr_origin="node"`, an added edge
          has no attributes (as the other edges of a node-weighted graph), and its flow is the value in this dict.
        - `candidate_edges_cost`: the total cost $\\sum_e (c_e y_e + F_e)$ of the added edges.
        
        !!! warning "Warning"
            Call the `solve` method first.
        """
        if self._grid is not None:
            return self._grid_get_solution()
        if self._solution is not None:
            return self._solution
        
        self._check_is_solved()

        edge_sol_dict = self.solver.get_values(self.edge_vars)
        for edge in edge_sol_dict.keys():
            self.edge_sol[edge] = (
                round(edge_sol_dict[edge])
                if self.weight_type == int
                else float(edge_sol_dict[edge])
            )

        if self.error_norm == "l2_normalized":
            # The best scaling of the unit flow (see the documentation of error_norm)
            terms = self._squared_error_terms()
            numerator = sum(c * self.edge_sol[e] * self.G.edges[e][self.flow_attr] for e, c in terms)
            denominator = sum(c * self.edge_sol[e] ** 2 for e, c in terms)
            alpha = numerator / denominator if denominator > 0 else 0.0
            self.solve_statistics["l2_normalized_alpha"] = alpha
            for e in self.edge_sol:
                self.edge_sol[e] = alpha * self.edge_sol[e]
        if self.error_norm in ("l2", "l2_normalized"):
            error = sum((self.edge_sol[e] - self.G.edges[e][self.flow_attr]) ** 2 for e, _ in self._squared_error_terms())
        elif self._few_flow_values_solved:
            # The error variables of the second model are only lower bounds on the errors (its objective is the number of
            # flow values), so the error is computed from the flow values
            error = sum(abs(self.edge_sol[(u, v)] - data[self.flow_attr])
                        for (u, v, data) in self.G.edges(data=True) if (u, v) not in self.edges_to_ignore)
        else:
            edge_error_sol_dict = self.solver.get_values(self.edge_error_vars)
            error = sum(edge_error_sol_dict.values())

        corrected_graph = deepcopy(self.original_graph_copy)
        for u, v in corrected_graph.edges():
            if self.flow_attr in corrected_graph[u][v]:
                corrected_graph[u][v][self.flow_attr] = self.edge_sol[(u, v)]

        # The candidate edges with positive flow
        added_edges = {}
        candidate_edges_cost = 0
        if self.candidate_vars:
            candidate_sol = self.solver.get_values(self.candidate_vars)
            for e in self.candidate_indexes:
                value = round(candidate_sol[e]) if self.weight_type == int else float(candidate_sol[e])
                if value > (0 if self.weight_type == int else self.solver.tolerance):
                    added_edges[self._candidate_original[e]] = value
                    candidate_edges_cost += self.candidate_unit_cost[e] * value + self.candidate_fixed_cost[e]

        if self.flow_attr_origin == "node":
            corrected_graph = corrected_graph.get_condensed_graph()
        for (u, v), value in added_edges.items():
            if self.flow_attr_origin == "edge":
                corrected_graph.add_edge(u, v, **{self.flow_attr: value})
            else:
                corrected_graph.add_edge(u, v)
        if self.candidate_indexes:
            corrected_graph.graph["added_edges"] = list(added_edges)

        objective_value = self.solver.get_objective_value()
        if self._few_flow_values_solved:
            # The objective of the second model is the number of flow values: report the value of the correction objective
            self.solve_statistics["few_flow_values_number"] = objective_value
            objective_value = self._l1_objective_value(candidate_edges_cost)

        self._solution = {
            "graph": corrected_graph,
            "error": error,
            "objective_value": objective_value,
            "added_edges": added_edges,
            "candidate_edges_cost": candidate_edges_cost,
        }
        
        return self._solution  
    
    def _l1_objective_value(self, candidate_edges_cost) -> float:
        # The value of the "l1" objective (scaled errors, sparsity term, costs of the added candidate edges) for the flow
        # values of the current solution (self.edge_sol)
        value = sum(self.edge_error_scaling.get((u, v), 1) * abs(self.edge_sol[(u, v)] - data[self.flow_attr])
                    for (u, v, data) in self.G.edges(data=True) if (u, v) not in self.edges_to_ignore)
        if self.sparsity_lambda > 0:
            value += self.sparsity_lambda * sum(self.edge_sol[e] for e in self.G.out_edges(self.G.source))
        return value + candidate_edges_cost

    def get_corrected_graph(self):
        """
        Returns the corrected graph, as a networkx DiGraph. This is a deep copy of the original graph, but having the corrected weights,
        plus the candidate edges with positive corrected flow (see `candidate_edges` and `get_solution`).
        
        !!! warning "Warning"
            Call the `solve` method first.
        """
        solution = self.get_solution()
        return solution["graph"]
    

    def get_objective_value(self):
        """
        Returns the error of the optimum solution (the `error` of `get_solution`).
        
        !!! warning "Warning"
            Call the `solve` method first.
        """

        solution = self.get_solution()
        return solution["error"]
        

def prune_zero_flow(G: nx.DiGraph, flow_attr: str, flow_attr_origin: str = "edge") -> nx.DiGraph:
    """
    A copy of the corrected graph `G` without its elements of zero flow: with `flow_attr_origin="edge"`, the edges whose
    `flow_attr` is 0 (and the nodes left without edges); with `"node"`, the nodes whose `flow_attr` is 0 (with their edges).
    Elements without the attribute are kept. Used before decomposing a corrected flow (e.g. by `CorrectedMinFlowDecomp`).
    """
    H = G.copy()
    if flow_attr_origin == "node":
        H.remove_nodes_from([v for v, data in G.nodes(data=True) if flow_attr in data and data[flow_attr] == 0])
    else:
        H.remove_edges_from([(u, v) for u, v, data in G.edges(data=True) if flow_attr in data and data[flow_attr] == 0])
        H.remove_nodes_from([v for v in list(H.nodes()) if H.degree(v) == 0])
    return H

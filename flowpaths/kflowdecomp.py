import time
import networkx as nx
import flowpaths.stdag as stdag
import flowpaths.utils.graphutils as gu
import flowpaths.abstractpathmodeldag as pathmodel
import flowpaths.utils as utils
from flowpaths.utils import automode
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import preprocessingcache
from flowpaths.utils import restrictedweights
from flowpaths.utils import subpathused
from flowpaths.utils import givenweightquotient
from flowpaths.utils import timebudget

class kFlowDecomp(pathmodel.AbstractPathModelDAG):
    # storing some defaults
    optimize_with_greedy = True
    optimize_with_flow_safe_paths = True
    # The model supports the unitig and Y-to-V contractions (see flowpaths/utils/contraction.py)
    supports_contraction = True
    # The paths not fixed by safety are interchangeable, so they can be ordered by weight (see AbstractPathModelDAG._apply_symmetry_breaking_weight_order)
    supports_symmetry_breaking_weight_order = True

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        k: int,
        flow_attr_origin: str = "edge",
        weight_type: type = float,
        subpath_constraints: list = [],
        subpath_constraints_coverage: float = 1.0,
        subpath_constraints_coverage_length: float = None,
        subpath_constraints_used: float = 1.0,
        subpath_constraints_used_length: float = None,
        subpath_constraints_min_weight: float = None,
        length_attr: str = None,
        elements_to_ignore: list = [],
        solution_weights_superset: list = None,
        optimization_options: dict = {},
        solver_options: dict = {},
    ):
        """
        Initialize the Flow Decomposition model for a given number of paths `k`.

        Parameters
        ----------
        - `G : nx.DiGraph`
            
            The input directed acyclic graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html).

        - `flow_attr : str`
            
            The attribute name from where to get the flow values on the edges.

        - `k: int`
            
            The number of paths to decompose in.

        - `flow_attr_origin : str`, optional

            The origin of the flow attribute. Default is `"edge"`. Options:
            
            - `"edge"`: the flow attribute is assumed to be on the edges of the graph.
            - `"node"`: the flow attribute is assumed to be on the nodes of the graph. See [the documentation](node-expanded-digraph.md) on how node-weighted graphs are handled.

        - `weight_type : type`, optional
            
            The type of weights (`int` or `float`). Default is `float`.

        - `subpath_constraints : list`, optional
            
            List of subpath constraints. Default is an empty list. 
            Each subpath constraint is a list of edges that must be covered by some solution path, according 
            to the `subpath_constraints_coverage` or `subpath_constraints_coverage_length` parameters (see below).

        - `subpath_constraints_coverage : float`, optional
            
            Coverage fraction of the subpath constraints that must be covered by some solution paths. 
            
            Defaults to `1.0`, meaning that 100% of the edges (or nodes, if `flow_attr_origin` is `"node"`) of 
            the constraint need to be covered by some solution path). 
            See [subpath constraints documentation](subpath-constraints.md#3-relaxing-the-constraint-coverage)

        - `subpath_constraints_coverage_length : float`, optional
            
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

        - `subpath_constraints_min_weight : float`, optional

            The minimum weight of a solution path covering a subpath constraint (so that a path of weight 0 cannot cover it).
            Default is `None`, meaning 1 if `weight_type` is `int`, and 100 times the solver tolerance (1e-4 by default) if `weight_type` is `float`.

        - `length_attr : str`, optional
            
            The attribute name from where to get the edge lengths (or node length, if `flow_attr_origin` is `"node"`). Defaults to `None`.
            
            - If set, then the subpath lengths (above) are in terms of the edge/node lengths specified in the `length_attr` field of each edge/node.
            - If set, and an edge/node has a missing edge length, then it gets length 1.

        - `elements_to_ignore : list`, optional

            List of edges (or nodes, if `flow_attr_origin` is `"node"`) to ignore when adding constrains on flow explanation by the weighted paths. Default is an empty list. See [ignoring edges documentation](ignoring-edges.md)

        - `solution_weights_superset: list`, optional

            List of allowed weights for the paths. Default is `None`. 
            If set, the model will use the solution path weights only from this set, with the property that **every weight in this list
            appears at most once in the solution weight**. That is, if you want to have more paths with the same weight, add it more times to `solution_weights_superset`.

        - `optimization_options : dict`, optional
            
            Dictionary with the optimization options. Default is `None`. See [optimization options documentation](solver-options-optimizations.md).
            This class also supports the optimization `"optimize_with_greedy": True` (this is the default value). This
            will use a greedy algorithm to solve the problem, and if the number of paths returned by it equals a lowerbound on the solution size,
            then we know the greedy solution is optimum, and it will use that. The lowerbound used currently is the edge-width of the graph,
            meaning the minimum number of paths needed to cover all edges with non-zero flow (except those in `elements_to_ignore`). This is a correct lowerbound 
            because the paths of positive weight of any flow decomposition must cover all these edges.

        - `solver_options : dict`, optional
            
            Dictionary with the solver options. Default is `None`. See [solver options documentation](solver-options-optimizations.md).


        Raises
        ----------
        - ValueError: If `weight_type` is not int or float.
        - ValueError: If some edge does not have the flow attribute specified as `flow_attr`.
        - ValueError: If the graph does not satisfy flow conservation on nodes different from source or sink.
        - ValueError: If the graph contains edges with negative (<0) flow values.
        - ValueError: If `flow_attr_origin` is not "node" or "edge".
        """

        utils.logger.info(f"{__name__}: START initializing with graph id = {utils.fpid(G)}, k = {k}")
        timebudget.start(self, solver_options)

        # Handling node-weighted graphs
        self.flow_attr_origin = flow_attr_origin
        if self.flow_attr_origin == "node":
            if G.number_of_nodes() == 0:
                utils.logger.error(f"{__name__}: The input graph G has no nodes. Please provide a graph with at least one node.")
                raise ValueError(f"The input graph G has no nodes. Please provide a graph with at least one node.")
            self.G_internal = nedg.NodeExpandedDiGraph(G, node_flow_attr=flow_attr, node_length_attr=length_attr)
            subpath_constraints_internal = self.G_internal.get_expanded_subpath_constraints(subpath_constraints)
            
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
            self.G_internal = G
            subpath_constraints_internal = subpath_constraints
            if not all(isinstance(edge, tuple) and len(edge) == 2 for edge in elements_to_ignore):
                utils.logger.error(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
                raise ValueError(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
            edges_to_ignore_internal = elements_to_ignore
        else:
            utils.logger.error(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")
            raise ValueError(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")

        # With the cache shared by the models of a loop over k (see utils/preprocessingcache.py), the stDAG and the
        # preprocessing that does not depend on k are computed only once
        self.G = preprocessingcache.cached_st_graph(preprocessingcache.get_cache(optimization_options), "stdag", lambda: stdag.stDAG(self.G_internal))
        self._preprocessing_cache = preprocessingcache.cache_for_st_graph(optimization_options, self.G)
        self.subpath_constraints = subpath_constraints_internal
        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)

        if weight_type not in [int, float]:
            utils.logger.error(f"weight_type must be either int or float, not {weight_type}")
            raise ValueError(f"weight_type must be either int or float, not {weight_type}")
        self.weight_type = weight_type

        # Check requirements on input graph:
        # Check flow conservation only if there are no edges to ignore
        satisfies_flow_conservation = preprocessingcache.cached(self._preprocessing_cache, "flow_conservation", lambda: gu.check_flow_conservation(G, flow_attr), anchor=self.G)
        if len(edges_to_ignore_internal) == 0 and not satisfies_flow_conservation:
            utils.logger.error(f"{__name__}: The graph G does not satisfy flow conservation or some edges have missing `flow_attr`. This is an error, unless you passed `edges_to_ignore` to include at least those edges with missing `flow_attr`.")
            raise ValueError("The graph G does not satisfy flow conservation or some edges have missing `flow_attr`. This is an error, unless you passed `edges_to_ignore` to include at least those edges with missing `flow_attr`.")

        # Check that the flow is positive and get max flow value
        self.flow_attr = flow_attr
        self.w_max = self.weight_type(max(0,
            self.G.get_max_flow_value_and_check_non_negative_flow(
                flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore
            )
        ))

        if k <= 0 or not isinstance(k, int):
            utils.logger.error(f"{__name__}: k must be a positive integer, not {k}")
            raise ValueError(f"k must be a positive integer, not {k}")
        self.k = k
        self.original_k = self.k
        
        self.subpath_constraints_coverage = subpath_constraints_coverage
        self.subpath_constraints_coverage_length = subpath_constraints_coverage_length
        self.length_attr = length_attr
        # Partially used subpath constraints (see flowpaths/utils/subpathused.py): whether some may be left out
        self.subpath_constraints_used = subpath_constraints_used
        self.subpath_constraints_used_length = subpath_constraints_used_length
        constraints_relaxed = subpathused.relaxed_for(
            self.G, self.subpath_constraints, length_attr, subpath_constraints_used, subpath_constraints_used_length, __name__)

        self.pi_vars = {}
        self.path_weights_vars = {}

        self.path_weights_sol = None
        self._solution = None
        self._lowerbound_k = None
        
        self.solve_statistics = {}
        # A copy of the options. With the auto mode (optimization_options={"mode": "auto"}, see utils/automode.py), the
        # options that the user did not set are chosen from features of the graph; the models created internally receive
        # the resolved options (without "mode")
        self.optimization_options = automode.apply_auto_mode(
            self, self.G, optimization_options, flow_attr=self.flow_attr, weight_type=self.weight_type, k=self.k,
            constraints=self.subpath_constraints,
            full_coverage=subpathused.full_coverage(self.G, self.subpath_constraints, subpath_constraints_coverage, subpath_constraints_coverage_length, length_attr),
            constraints_relaxed=constraints_relaxed,
            edges_to_ignore=self.edges_to_ignore, error_scaling=None, given_weights=solution_weights_superset)
        automode.record_report(self)

        greedy_solution_paths = None
        # (the minimum weight of a path covering a subpath constraint, for the check of the greedy decomposition)
        from flowpaths.utils import componentsplit
        self._greedy_constraint_min_weight = componentsplit.constraint_min_weight(
            self.weight_type, subpath_constraints_min_weight, solver_options)
        self.optimize_with_greedy = self.optimization_options.get("optimize_with_greedy", kFlowDecomp.optimize_with_greedy)
        self.optimize_with_flow_safe_paths = self.optimization_options.get("optimize_with_flow_safe_paths", kFlowDecomp.optimize_with_flow_safe_paths)
        
        # We can apply the greedy algorithm only if 
        # - there are no edges to ignore (in the original input graph), and 
        # - the graph satisfies flow conservation, and
        # - the path weights are not given (the greedy weights are not necessarily in solution_weights_superset)
        if self.optimize_with_greedy and len(edges_to_ignore_internal) == 0 and satisfies_flow_conservation and solution_weights_superset is None:
            if self._get_solution_with_greedy():
                greedy_solution_paths = self._solution["paths"]
                self.optimization_options["external_solution_paths"] = greedy_solution_paths
        
        # The flow-safe paths of Khan et al. (optimize_with_flow_safe_paths) are computed by the core, for every model
        # declaring exact flow edges (see _exact_flow_edges() and flowpaths/utils/flowtigs.py): they are the maximal paths
        # with positive excess computed from the edges that are not ignored, which is sound also with ignored edges and
        # without flow conservation. (Before, the flow values of the ignored edges were used, which could cut off all
        # solutions; bug E28 in the notes.) With optimize_with_flowtigs, the core also adds the flowtigs through the back
        # arc t -> s.
        
        self.optimization_options["trusted_edges_for_safety"] = self.G.get_non_zero_flow_edges(flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore)

        self.solution_weights_superset = solution_weights_superset
        
        if self.solution_weights_superset is not None:
            self.k = len(self.solution_weights_superset)
            self.optimization_options["allow_empty_paths"] = True
            self.optimization_options["optimize_with_safe_paths"] = False
            self.optimization_options["optimize_with_flow_safe_paths"] = False
            self.optimization_options["optimize_with_flow_safe_sequences"] = False
            self.optimization_options["optimize_with_safe_sequences"] = False
            self.optimization_options["optimize_with_safe_zero_edges"] = False

        # Call the constructor of the parent class AbstractPathModelDAG
        super().__init__(
            G=self.G, 
            k=self.k,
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
            solve_statistics=self.solve_statistics,
        )

        # If already solved with a previous method, we don't create solver, not add paths
        if self.is_solved():
            return

        # Internal (MinFlowDecomp, safe_lists_lowerbound_first): only the pool of safe lists and its selection, no ILP
        if self.optimization_options.get("safe_lists_pool_only", False):
            self._compute_safe_lists_pool_only()
            return

        if givenweightquotient.setup(self):
            return

        # This method is called from the super class AbstractPathModelDAG
        self.create_solver_and_paths()

        # This method is called from the current class to encode the flow decomposition
        if self.solution_weights_superset is None:
            # Forced weights and the weight domain of the restricted-weight probe (see flowpaths/utils/restrictedweights.py)
            restrictedweights.apply_before_encoding(self)
            self._encode_flow_decomposition()
            self._apply_symmetry_breaking_weight_order(self.path_weights_vars)
            restrictedweights.apply_after_encoding(self)
        else:
            self._encode_flow_decomposition_with_given_weights()

        utils.logger.info(f"{__name__}: END initialized with graph id = {utils.fpid(G)}, k = {self.k}")

    def _encode_flow_decomposition(self):
        
        # Encodes the flow decomposition constraints for the given graph.
        # This method sets up the path weight variables and the edge variables encoding
        # the sum of the weights of the paths going through the edge.

        # If already solved, no need to encode further
        if self.is_solved():
            return

        # Upper bounds on the pi vars: with optimize_with_tight_weight_bounds, pi_vars[(u,v,i)] <= f(u,v) for the edges
        # (u,v) that are not ignored, since the pi vars of an edge are non-negative and sum up to its flow value.
        # The products below then encode pi_vars[(u,v,i)] <= f(u,v) * edge_vars[(u,v,i)], which is stronger in the linear 
        # relaxation than pi_vars[(u,v,i)] <= self.w_max * edge_vars[(u,v,i)].
        # On the edges of the model graph (see _contract_graph()), the bound is the smallest flow value of the edges of self.G 
        # attached to the edge (all of them if the model is feasible), and self.w_max if there is none.
        # (core helper, see AbstractSourceSinkModel._get_weight_product_ub())
        self.w_max = self._get_path_weights_ub(self.w_max, self.weight_type, self.w_max)
        model_edge_pi_ubs = {edge: self._get_weight_product_ub(edge, self.w_max) for edge in self.G_model.edges()}
        self.pi_ubs = {(u, v, i): model_edge_pi_ubs[(u, v)] for (u, v, i) in self.edge_indexes}
        if self.optimize_with_tight_weight_bounds:
            self.solve_statistics["optimizations_applied"].add("optimize_with_tight_weight_bounds")

        # pi vars from https://arxiv.org/pdf/2201.10923 page 14
        self.pi_vars = self.solver.add_variables(
            self.edge_indexes,
            name_prefix="pi",
            lb=0,
            ub=self.pi_ubs,
            var_type="integer" if self.weight_type == int else "continuous",
        )
        self.path_weights_vars = self.solver.add_variables(
            self.path_indexes,
            name_prefix="w",
            lb=0,
            ub=self.w_max,
            var_type="integer" if self.weight_type == int else "continuous",
        )

        # A path covering a subpath constraint must have weight at least subpath_constraints_min_weight
        self._encode_subpath_constraints_min_weight(self.weight_type, path_weights_vars=self.path_weights_vars)

        # We encode that for each edge (u,v), the sum of the weights of the paths going through the edge is equal to the flow value of the edge.
        # The model is built on the edges of the model graph self.G_model (see _contract_graph()); 
        # each of them gets the equalities of the edges of self.G attached to it.
        for u, v in self.G_model.edges():
            flow_values = self._model_edge_exact_flow_values((u, v))
            if len(flow_values) == 0:
                continue

            # We encode that edge_vars[(u,v,i)] * self.path_weights_vars[(i)] = self.pi_vars[(u,v,i)],
            # assuming self.w_max is a bound for self.path_weights_vars[(i)] (core helper: it handles the edges fixed
            # by safety, and the weights fixed by the weight-determining cuts, see flowpaths/utils/safetycuts.py)
            for i in range(self.k):
                self._encode_weight_product(
                    u, v, i,
                    product_var=self.pi_vars[(u, v, i)],
                    weight_var=self.path_weights_vars[(i)],
                    weight_ub=self.w_max,
                    name=f"10_u={u}_v={v}_i={i}",
                    product_ub=self.pi_ubs[(u, v, i)],
                )

            # With contraction, the edges attached to (u,v) could have different flow values (with ignored edges, the 
            # flow need not be conserved); then there is no solution, exactly as without contraction.
            for index, f_u_v in enumerate(flow_values):
                self.solver.add_constraint(
                    self.solver.quicksum(self.pi_vars[(u, v, i)] for i in range(self.k)) == f_u_v,
                    name=f"10d_u={u}_v={v}" if index == 0 else f"10d_u={u}_v={v}_{index}",
                )

    # ------------------------------------------------------------------ hooks of the core (see flowpaths/utils/safetycuts.py)
    def _used_constraints_positive_edges(self):
        # Partially used constraints (flowpaths/utils/subpathused.py): the paths through an edge e with an exact flow
        # value explain f_e, so if f_e > k m' (m' = the largest weight below the minimum weight m of a path covering a
        # constraint: ceil(m) - 1 for integer weights, m for real ones), some path of weight >= m uses e
        import math
        m = self._get_subpath_constraints_min_weight(self.weight_type)
        m_below = max(0, math.ceil(m - 1e-9) - 1) if self.weight_type == int else m
        return {e for e, f in self._exact_flow_edges().items() if f > self.k * m_below}

    def _exact_flow_edges(self):
        # Every edge that is not ignored has explained flow equal to its flow value
        return {edge: self.G.edges[edge][self.flow_attr] for edge in self.G.edges() if edge not in self.edges_to_ignore}

    def _path_weight_terms(self):
        if self.solution_weights_superset is not None:
            return {i: self.solution_weights_superset[i] for i in range(self.k)}
        if len(self.path_weights_vars) == 0:
            return None
        return {i: self.path_weights_vars[i] for i in range(self.k)}

    # The bound on the weights is self.w_max (the default of _path_weight_ub()). The products pi_vars = w_i * edge_vars are known to the core (they are encoded with _encode_weight_product()),
    # as are the exact flow values of the model edges (_model_edge_exact_flow_values(), from _exact_flow_edges())

    def _get_y_to_v_contraction_edges_with_terms(self):
        # The Y-to-V contraction is exact if the flow is conserved and every edge has the equality 
        # "explained flow = flow value", that is, if there are no ignored edges (except the global source and 
        # sink edges, which have no equality) and no subpath constraints.
        if len(self.subpath_constraints) > 0 or set(self.edges_to_ignore) != set(self.G.source_sink_edges):
            return None
        return set(self.G.edges()) - set(self.G.source_sink_edges)

    def _encode_flow_decomposition_with_given_weights(self):
        
        # If already solved, no need to encode further
        if self.is_solved():
            return

        # Some checks
        if self.optimization_options.get("optimize_with_safe_paths", False):
            utils.logger.error(f"{__name__}: Cannot optimize with both given weights and safe paths")
            raise ValueError("Cannot optimize with both given weights and safe paths")
        if self.optimization_options.get("optimize_with_safe_sequences", False):
            utils.logger.error(f"{__name__}: Cannot optimize with both given weights and safe sequences")
            raise ValueError("Cannot optimize with both given weights and safe sequences")
        if self.optimization_options.get("optimize_with_safe_zero_edges", False):
            utils.logger.error(f"{__name__}: Cannot optimize with both given weights and safe zero edges")
            raise ValueError("Cannot optimize with both given weights and safe zero edges")
        if self.optimization_options.get("optimize_with_flow_safe_paths", False):
            utils.logger.error(f"{__name__}: Cannot optimize with both given weights and flow safe paths")
            raise ValueError("Cannot optimize with both given weights and flow safe paths")
            
        if len(self.solution_weights_superset) != self.k:
            utils.logger.error(f"Length of given weights ({len(self.solution_weights_superset)}) is different from k ({self.k})")
            raise ValueError(f"Length of given weights ({len(self.solution_weights_superset)}) is different from k ({self.k})")

        # A path covering a subpath constraint must have weight at least subpath_constraints_min_weight
        self._encode_subpath_constraints_min_weight(self.weight_type, given_weights=self.solution_weights_superset)

        # We encode that for each edge (u,v), the sum of the weights of the paths going through the edge is equal to the flow value of the edge.
        # (on the edges of the model graph, see _encode_flow_decomposition())
        for u, v in self.G_model.edges():
            for index, f_u_v in enumerate(self._model_edge_exact_flow_values((u, v))):
                self.solver.add_constraint(
                    self.solver.quicksum(self.solution_weights_superset[i] * self.edge_vars[(u, v, i)] for i in range(self.k)) == f_u_v,
                    name=f"10d_u={u}_v={v}" if index == 0 else f"10d_u={u}_v={v}_{index}",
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

        self.solver.set_objective(
            self.solver.quicksum(
                self.edge_vars[(self.G_model.source, v, i)]
                for v in self.G_model.successors(self.G_model.source)
                for i in range(self.k)
            ),
            sense="minimize",
        )

    def _get_solution_with_greedy(self):
        
        # Attempts to find a solution using a greedy algorithm.
        # This method first decomposes the problem using the maximum bottleneck approach.
        # If the number of paths obtained is less than or equal to the specified limit `k`,
        # it sets the solution and marks the problem as solved. It also records the time
        # taken to solve the problem using the greedy approach.

        # Returns
        # -------
        # - bool: True if a solution is found using the greedy algorithm, False otherwise.
        

        start_time = time.perf_counter()
        (paths, weights) = preprocessingcache.cached(self._preprocessing_cache, "greedy_decomposition", lambda: self.G.decompose_using_max_bottleneck(self.flow_attr), anchor=self.G)
        # (copies, since we add paths below)
        paths, weights = [list(path) for path in paths], list(weights)

        # Check if the greedy decomposition satisfies the subpath constraints (all of them, or enough of them with
        # partially used constraints, see flowpaths/utils/subpathused.py), with paths of at least the minimum weight.
        # (E62: with length_attr set and coverage by number of edges, the edges used to be counted by their lengths.)
        if self.subpath_constraints:
            if not subpathused.solution_satisfies(
                    self.G, self.subpath_constraints, [set(zip(P[:-1], P[1:])) for P in paths], weights,
                    self.subpath_constraints_coverage, self.subpath_constraints_coverage_length, self.length_attr,
                    self._greedy_constraint_min_weight, self.subpath_constraints_used, self.subpath_constraints_used_length,
                    tolerance=1e-9):
                return False
        
        # If all flow values are zero, the greedy finds no path to repeat below, so we leave this case to the ILP.
        if len(paths) == 0:
            return False

        if len(paths) <= self.k:
            # If paths contains strictly less than self.k paths, 
            # then we add arbitrary paths (i.e. we repeat the first path) with 0 weights to reach self.k paths.
            paths += [paths[0] for _ in range(self.k - len(paths))]
            weights += [0 for _ in range(self.k - len(weights))]
            # self._solution = {
            #     "paths": paths,
            #     "weights": weights,
            # }
            if self.flow_attr_origin == "edge":
                self._solution = {
                    "paths": paths,
                    "weights": weights,
                }
            elif self.flow_attr_origin == "node":
                self._solution = {
                    "_paths_internal": paths,
                    "paths": self.G_internal.get_condensed_paths(paths),
                    "weights": weights,
                }
            self.set_solved()
            self.solve_statistics = {}
            automode.record_report(self)
            self.solve_statistics["greedy_solve_time"] = time.perf_counter() - start_time
            return True

        return False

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
        non_empty_paths = []
        non_empty_weights = []
        for path, weight in zip(solution["paths"], solution["weights"]):
            if len(path) > 1:
                non_empty_paths.append(path)
                non_empty_weights.append(weight)
        return {"paths": non_empty_paths, "weights": non_empty_weights}
    


    def get_solution(self, remove_empty_paths=False):
        """
        Retrieves the solution for the flow decomposition problem.

        If the solution has already been computed and cached as `self.solution`, it returns the cached solution.
        Otherwise, it checks if the problem has been solved, computes the solution paths and weights,
        and caches the solution.

        Parameters
        ----------

        - `remove_empty_paths: bool`, optional

            If `True`, removes empty paths from the solution. Default is `False`. These can happen only if passed the optimization option `"allow_empty_paths" : True`.

        Returns
        -------
        - `solution: dict`
        
            A dictionary containing the solution paths (key `"paths"`) and their corresponding weights (key `"weights"`).

        Raises
        ------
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

        if self.flow_attr_origin == "edge":
            self._solution = {
                "paths": self.get_solution_paths(),
                "weights": self.path_weights_sol,
            }
        elif self.flow_attr_origin == "node":
            self._solution = {
                "_paths_internal": self.get_solution_paths(),
                "paths": self.G_internal.get_condensed_paths(self.get_solution_paths()),
                "weights": self.path_weights_sol,
            }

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
        - get_solution() must be called before this method.
        - The solution is considered valid if the flow from paths is equal
            (up to `TOLERANCE * num_paths_on_edges[(u, v)]`) to the flow value of the graph edges, 
            and if every subpath constraint is covered by a solution path of weight at least `subpath_constraints_min_weight`.
        """

        if self._solution is None:
            utils.logger.error(f"{__name__}: Solution is not available. Call get_solution() first.")
            raise ValueError("Solution is not available. Call get_solution() first.")

        solution_paths = self._solution.get("_paths_internal", self._solution["paths"])
        solution_weights = self._solution["weights"]
        solution_paths_of_edges = [
            [(path[i], path[i + 1]) for i in range(len(path) - 1)]
            for path in solution_paths
        ]

        flow_from_paths = {(u, v): 0 for (u, v) in self.G.edges()}
        num_paths_on_edges = {e: 0 for e in self.G.edges()}
        for weight, path in zip(solution_weights, solution_paths_of_edges):
            for e in path:
                flow_from_paths[e] += weight
                num_paths_on_edges[e] += 1

        for u, v, data in self.G.edges(data=True):
            if self.flow_attr in data and (u,v) not in self.edges_to_ignore:
                if (
                    abs(flow_from_paths[(u, v)] - data[self.flow_attr])
                    > tolerance * num_paths_on_edges[(u, v)]
                ):
                    utils.logger.error(f"Flow validation failed for edge ({u}, v): expected {data[self.flow_attr]}, got {flow_from_paths[(u, v)]}")
                    return False

        # Every subpath constraint must be covered by a path of weight at least subpath_constraints_min_weight
        if not self._verify_subpath_constraints_min_weight(solution_paths, solution_weights, self.weight_type, tolerance):
            return False

        return True
    
    def get_objective_value(self):
        
        """The number k of paths (walks) of the model (its objective is feasibility)."""
        self.check_is_solved()

        if self._solution is None:
            self.get_solution()

        return self.k
    
    def get_lowerbound_k(self):

        """A lower bound on the number of paths (walks) of every solution (e.g. the width of the edges that must be
        covered), computed once and cached. `NumPathsOptimization` starts its loop over k from it.
        """
        if self._lowerbound_k != None:
            return self._lowerbound_k

        # Only the edges that are not ignored and have non-zero flow must be covered by the paths of positive weight
        self._lowerbound_k = self.G.get_width(edges_to_ignore=self.edges_to_ignore | self.G.get_zero_flow_edges(self.flow_attr))

        return self._lowerbound_k


import networkx as nx
import flowpaths.stdigraph as stdigraph
import flowpaths.abstractwalkmodeldigraph as walkmodel
from flowpaths.utils import weighttype
import flowpaths.utils as utils
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import cpsatbackend
from flowpaths.utils import optimizationmode
from flowpaths.utils import solverchoice
from flowpaths.utils import weightorder
import copy
import time

class kFlowDecompCycles(walkmodel.AbstractWalkModelDiGraph):
    # The model supports the unitig contraction (see flowpaths/utils/contraction.py)
    supports_contraction = True

    # The type that weight_type="auto" means if all input values are integers: int, or float (then "auto" always means
    # float). See flowpaths/utils/weighttype.py.
    auto_weight_type_on_integer_data = int
    # The solver chosen by external_solver="auto" for integer weights (see flowpaths/utils/solverchoice.py)
    automatic_solver = "cpsat"

    # The order rules on the walk weights (see flowpaths/utils/weightorder.py). None: applied with integer weights and
    # the solvers with which they were measured to help
    optimize_with_weight_order_rules = None
    weight_order_rules_default_solvers = ("gurobi",)
    # Off in the mode "auto" with CP-SAT and Gurobi (see flowpaths/utils/optimizationmode.py)
    options_only_in_extended_mode = ("optimize_with_weight_order_rules",)

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        k: int,
        flow_attr_origin: str = "edge",
        weight_type: type | str = "auto",
        subset_constraints: list = [],
        subset_constraints_coverage: float = 1.0,
        subset_constraints_min_weight: float = None,
        elements_to_ignore: list = [],
        additional_starts: list = [],
        additional_ends: list = [],
        optimization_options: dict = None,
        solver_options: dict = {},
    ):
        """
        This class implements the k-Flow Decomposition problem, namely it looks for a decomposition of a weighted general directed graph, possibly with cycles, into 
        $k$ weighted walks such that the flow on each edge of the graph equals the sum of the weights of the walks going through that edge (multiplied by the number of times the walk goes through it).

        Parameters
        ----------
        - `G: nx.DiGraph`
            
            The input directed graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html), which can have cycles.

        - `flow_attr: str`
            
            The attribute name from where to get the flow values on the edges.

        - `k: int`
            
            The number of walks to decompose in.

        - `flow_attr_origin: str`, optional

            The origin of the flow attribute. Default is `"edge"`. Options:
            
            - `"edge"`: the flow attribute is assumed to be on the edges of the graph.
            - `"node"`: the flow attribute is assumed to be on the nodes of the graph. See [the documentation](node-expanded-digraph.md) on how node-weighted graphs are handled.

        - `weight_type : type | str`, optional

            The type of the weights: `int`, `float`, or `"auto"` (the default), which means `int` if all input values are
            integers (also as floats, such as `5.0`), and `float` otherwise. See [weight type](weight-type.md).

         - `subset_constraints: list`, optional
            
            List of subset constraints. Default is an empty list. 
            Each subset constraint is a list of edges that must be covered by some solution walk (in any order), according 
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
        
        - `additional_starts: list`, optional
            
            List of additional start nodes of the walks. Default is an empty list.

        - `additional_ends: list`, optional

            List of additional end nodes of the walks. Default is an empty list.

        - `optimization_options: dict`, optional

            Dictionary with the optimization options. Default is `None`. See [optimization options documentation](solver-options-optimizations.md).

        - `solver_options: dict`, optional

            Dictionary with the solver options. Default is `{}`. See [solver options documentation](solver-options-optimizations.md).

        Raises
        ------
        - `ValueError`
            
            - If `weight_type` is not `int`, `float` or `"auto"`.
            - If the flow attribute `flow_attr` is not specified in some edge.
            - If the graph contains edges with negative flow values.
            - ValueError: If `flow_attr_origin` is not `node` or `edge`.
        """
        utils.logger.info(f"{__name__}: START initializing with graph id = {utils.fpid(G)}, k = {k}")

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

        elif self.flow_attr_origin == "edge":
            if G.number_of_edges() == 0:
                utils.logger.error(f"{__name__}: The input graph G has no edges. Please provide a graph with at least one edge.")
                raise ValueError(f"The input graph G has no edges. Please provide a graph with at least one edge.")
            self.G_internal = G
            subset_constraints_internal = subset_constraints
            if not all(isinstance(edge, tuple) and len(edge) == 2 for edge in elements_to_ignore):
                utils.logger.error(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
                raise ValueError(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
            edges_to_ignore_internal = elements_to_ignore
            additional_starts_internal = additional_starts
            additional_ends_internal = additional_ends
        else:
            utils.logger.error(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")
            raise ValueError(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")

        self.G = stdigraph.stDiGraph(self.G_internal, additional_starts=additional_starts_internal, additional_ends=additional_ends_internal)
        self.subset_constraints = subset_constraints_internal
        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)
        
        weight_type, self.weight_type_reason = weighttype.resolve_weight_type(
            weight_type, self.G, flow_attr, self.edges_to_ignore, min_weight=subset_constraints_min_weight,
            model=self)
        if weight_type not in [int, float]:
            utils.logger.error(f"{__name__}: weight_type must be either int or float, not {weight_type}")
            raise ValueError(f"weight_type must be either int or float, not {weight_type}")
        solver_options = solverchoice.resolve_solver(
            self, solver_options, weight_type, {(u, v): f for (u, v, f) in self.G.edges(data=flow_attr) if (u, v) not in self.edges_to_ignore},
            k=k, coefficients=[subset_constraints_coverage, subset_constraints_min_weight])
        cpsatbackend.check_weight_type(weight_type, solver_options, type(self).__name__)
        self.weight_type = weight_type


        self.k = k
        # We copy the optimization options, since we change some of them below (e.g. for given weights)
        self.optimization_options = optimizationmode.apply_mode(
            optimization_options, solver_options, type(self).options_only_in_extended_mode)
        weightorder.check_options(self.optimization_options)

        # Walks with given weights (see _encode_given_weights) are not interchangeable, so the safe walks cannot be
        # assigned to specific walks, and we cannot fix to zero the edges incompatible with such an assignment.
        # (The safe walks can be used only as subset constraints, e.g. via optimize_with_max_safe_antichain_as_subset_constraints.)
        if self.optimization_options.get("given_weights", None) is not None:
            self.optimization_options["optimize_with_safe_sequences_fix_zero_edges"] = False

        self.subset_constraints_coverage = subset_constraints_coverage
        
        self.flow_attr = flow_attr
        # The maximum flow value of an edge that is not ignored
        self.max_flow_value = self.G.get_max_flow_value_and_check_non_negative_flow(
            flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore
        )
        self.max_flow_value = max(0, self.max_flow_value)
        self.w_max = self.k * self.weight_type(self.max_flow_value)

        self._model_pi_vars = {}
        self.path_weights_vars = {}

        self.path_weights_sol = None
        self._solution = None
        self._lowerbound_k = None

        self.solve_statistics = weighttype.model_statistics(self)
        self.solve_time_start = time.perf_counter()
        
        self.optimization_options["trusted_edges_for_safety"] = self.G.get_non_zero_flow_edges(flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore)

        # Call the constructor of the parent class AbstractPathModelDAG
        # Build per-edge repetition upper bounds: use the edge flow when the decomposition must explain it,
        # otherwise fall back to self.w_max (e.g., for source/sink helper edges, and for ignored edges,
        # whose flow values do not constrain the walks). With float weights, these are scaled by the smallest walk weight considered.
        self.edge_upper_bounds_dict = self.get_walk_multiplicity_bounds(
            {
                (u, v): (data[self.flow_attr] if self.flow_attr in data and (u, v) not in self.edges_to_ignore else self.w_max)
                for u, v, data in self.G.edges(data=True)
            },
            ignored_edges=self.edges_to_ignore,
            preserve_zero_weight_support=bool(self.subset_constraints) and subset_constraints_min_weight == 0,
            weight_type=self.weight_type,
            min_weight=self.get_walk_multiplicity_min_weight(
                self.G, self.flow_attr, self.edges_to_ignore, self.optimization_options, solver_options
            ),
        )
        super().__init__(
            G=self.G,
            k=self.k,
            # max_edge_repetition=self.w_max,
            max_edge_repetition_dict=self.edge_upper_bounds_dict,
            subset_constraints=self.subset_constraints,
            subset_constraints_coverage=self.subset_constraints_coverage,
            subset_constraints_min_weight=subset_constraints_min_weight,
            optimization_options=self.optimization_options,
            solver_options=solver_options,
            solve_statistics=self.solve_statistics
        )

        utils.logger.debug(f"{__name__}: START create_solver_and_walks()")
        # This method is called from the super class AbstractWalkModelDiGraph
        self.create_solver_and_walks()
        utils.logger.debug(f"{__name__}: END create_solver_and_walks()")

        utils.logger.debug(f"{__name__}: START encoding flow decomposition")
        # This method is called from the current class 
        self._encode_flow_decomposition()
        utils.logger.debug(f"{__name__}: END encoding flow decomposition")

        utils.logger.debug(f"{__name__}: START encoding given weights")
        # This method is called from the current class
        self._encode_given_weights()
        utils.logger.debug(f"{__name__}: END encoding given weights")

        utils.logger.info(f"{__name__}: END initialized with graph id = {utils.fpid(G)}, k = {self.k}")

    def _encode_flow_decomposition(self):

        # Upper bound on the walk weights: with optimize_with_tight_weight_bounds, the maximum flow value of an edge, since 
        # a walk using an edge that is not ignored has weight at most its flow value (see AbstractWalkModelDiGraph._get_walk_weights_ub),
        # otherwise self.w_max; in both cases raised to the largest given weight.
        self.path_weights_ub = self._get_walk_weights_ub(
            max_flow_value=self.max_flow_value, weight_type=self.weight_type, default_ub=self.w_max
        )
        self.path_weights_ub = max(self.path_weights_ub, max(self.optimization_options.get("given_weights", None) or [0]))

        # Upper bounds on the pi vars: with optimize_with_tight_weight_bounds, pi_vars[(u,v,i)] <= f(u,v) for the edges
        # (u,v) that are not ignored, since the pi vars of an edge are non-negative and sum up to its flow value.
        # (on the model graph, the smallest flow value of the edges attached to the model edge, see _contract_graph())
        model_edge_pi_ubs = {
            edge: (min(values) if self.optimize_with_tight_weight_bounds and len(values) > 0 else self.w_max)
            for edge, values in ((edge, self._get_flow_values_of_model_edge(edge)) for edge in self.G_model.edges())
        }
        self.pi_ubs = {(u, v, i): model_edge_pi_ubs[(u, v)] for (u, v, i) in self.edge_indexes}

        # pi vars 
        self._model_pi_vars = self.solver.add_variables(
            self.edge_indexes,
            name_prefix="pi",
            lb=0,
            ub=self.pi_ubs,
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

        # We encode that for each edge (u,v), the sum of the weights of the paths going through the edge is equal to the flow value of the edge.
        # The model is built on the edges of the model graph self.G_model (see _contract_graph());
        # each of them gets the equalities of the edges of self.G attached to it.
        for u, v in self.G_model.edges():
            flow_values = self._get_flow_values_of_model_edge((u, v))
            if len(flow_values) == 0:
                continue
            f_u_v = min(flow_values)

            # We encode that edge_vars[(u,v,i)] * self.path_weights_vars[(i)] = self._model_pi_vars[(u,v,i)],
            # assuming self.path_weights_ub is a bound for self.path_weights_vars[(i)]
            for i in range(self.k):
                encoded_product = self._encode_weight_product(
                    u, v, i,
                    product_var=self._model_pi_vars[(u, v, i)],
                    weight_var=self.path_weights_vars[(i)],
                    weight_ub=self.path_weights_ub,
                    name=f"i={i}_u={u}_v={v}_10",
                    integer_ub=self.edge_upper_bounds_model[(u, v)],
                )
                # (core helper, flowpaths/utils/weightproducts.py: it handles the edges fixed by safety)
                if encoded_product and self.optimize_with_tight_weight_bounds:
                    # pi_vars[(u,v,i)] <= f(u,v) * edge_vars[(u,v,i)]: stronger in the linear relaxation than the product encoding
                    self.solver.add_constraint(
                        self._model_pi_vars[(u, v, i)] <= f_u_v * self._model_edge_vars[(u, v, i)],
                        name=f"i={i}_u={u}_v={v}_10_pi_ub",
                    )

            # With contraction, the edges attached to (u,v) could have different flow values (with ignored edges, the
            # flow need not be conserved); then there is no solution, exactly as without contraction.
            for index, f_u_v in enumerate(flow_values):
                self.solver.add_constraint(
                    self.solver.quicksum(self._model_pi_vars[(u, v, i)] for i in range(self.k)) == f_u_v,
                    name=f"i={i}_u={u}_v={v}_10d" if index == 0 else f"i={i}_u={u}_v={v}_10d_{index}",
                )

        # The layers are interchangeable, except for the fixed safe lists: order them by weight. The equalities above hold in
        # every solution, so each of the flow values of an edge is the weight of the traversals of the edge
        flow_values = {edge: self._get_flow_values_of_model_edge(edge) for edge in self.G_model.edges()}
        weightorder.apply(self, self.optimization_options, {
            edge: (values[0], values[0]) for edge, values in flow_values.items() if len(values) > 0})

    def _get_flow_values_of_model_edge(self, edge) -> list:
        """
        The distinct flow values of the edges of self.G (not ignored) attached to the edge of the model graph
        (see `_contract_graph()`). Without contraction, this is the flow value of the edge itself, unless it is ignored.
        """
        flow_values = []
        for original_edge in self.contraction.get_terms(edge):
            if original_edge in self.edges_to_ignore:
                continue
            f = self.G.edges[original_edge][self.flow_attr]
            if f not in flow_values:
                flow_values.append(f)
        return flow_values

    def _encode_given_weights(self):

        weights = self.optimization_options.get("given_weights", None)
        if weights is None:
            return
        
        if self.optimization_options.get("optimize_with_safe_sequences", False):
            utils.logger.error(f"{__name__}: Cannot optimize with both given weights and safe sequences")
            raise ValueError("Cannot optimize with both given weights and safe sequences")
        if self.optimization_options.get("optimize_with_safety_as_subset_constraints", False):
            utils.logger.error(f"{__name__}: Cannot optimize with both given weights and safety as subset constraints")
            raise ValueError("Cannot optimize with both given weights and safety as subset constraints")

        if len(weights) > self.k:
            utils.logger.error(f"Length of given weights ({len(weights)}) is greater than k ({self.k})")
            raise ValueError(f"Length of given weights ({len(weights)}) is greater than k ({self.k})")

        for i, weight in enumerate(weights):
            self.solver.add_constraint(
                self.path_weights_vars[i] == weight,
                name=f"given_weight_{i}",
            )

        # We minimize the total number of edges of the walks (an edge of the model graph stands for as many edges as its expansion)
        expansion_lengths = {edge: len(self.contraction.get_expansion(edge)) for edge in self.G_model.edges()}
        self.solver.set_objective(
            self.solver.quicksum(
                self._model_edge_vars[(u, v, i)] * expansion_lengths[(u, v)] if expansion_lengths[(u, v)] != 1 else self._model_edge_vars[(u, v, i)]
                for u, v in self.G_model.edges() for i in range(self.k)
            ),
            sense="minimize",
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
        for walk, weight, internal_walk in zip(solution["walks"], solution["weights"], internal_walks):
            if len(internal_walk) > 1:
                non_empty_walks.append(walk)
                non_empty_weights.append(weight)

        solution_copy["walks"] = non_empty_walks
        if "_walks_internal" in solution_copy:
            solution_copy["_walks_internal"] = [walk for walk in internal_walks if len(walk) > 1]
        solution_copy["weights"] = non_empty_weights
        return solution_copy

    def get_solution(self, remove_empty_walks=True):
        """
        Retrieves the solution for the flow decomposition problem.

        If the solution has already been computed and cached as `self.solution`, it returns the cached solution.
        Otherwise, it checks if the problem has been solved, computes the solution walks, weights
        and caches the solution.


        Returns
        -------
        - `solution: dict`
        
            A dictionary containing the solution walks (key `"walks"`) and their corresponding weights (key `"weights"`).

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

        if self.flow_attr_origin == "edge":
            self._solution = {
                "walks": self.get_solution_walks(),
                "weights": self.path_weights_sol,
            }
        elif self.flow_attr_origin == "node":
            self._solution = {
                "_walks_internal": self.get_solution_walks(),
                "walks": self.G_internal.get_condensed_paths(self.get_solution_walks()),
                "weights": self.path_weights_sol,
            }

        return self._remove_empty_walks(self._solution) if remove_empty_walks else self._solution

    def is_valid_solution(self, tolerance=0.001):
        """
        Checks if the solution is valid by comparing the flow from walks with the flow attribute in the graph edges.

        Raises
        ------
        - `Exception`: If the model is not solved.

        Returns
        -------
        - bool: True if the solution is valid, False otherwise.

        Notes
        -------
        - `solve()` must be called before this method.
        - The solution is considered valid if the flow from walks is equal
            (up to `tolerance` times the number of passes of the walks through the edge) to the flow value of every graph edge that is not ignored,
            and if every subset constraint is covered by a solution walk of weight at least `subset_constraints_min_weight`.
        """

        if self._solution is None:
            self.get_solution()

        solution_walks = self._solution.get("_walks_internal", self._solution["walks"])
        solution_weights = self._solution["weights"]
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
            if self.flow_attr in data and (u,v) not in self.edges_to_ignore:
                if (
                    abs(data[self.flow_attr] - weight_from_walks[(u, v)])
                    > tolerance * max(1,num_edge_walks_on_edges[(u, v)])
                ):
                    utils.logger.error(
                        f"{__name__}: Invalid solution for edge ({u}, {v}): "
                        f"flow value {data[self.flow_attr]} != weight from walks {weight_from_walks[(u, v)]} "
                    )
                    return False

        # Every subset constraint must be covered by a walk of weight at least subset_constraints_min_weight
        if not self._verify_subset_constraints_min_weight(solution_walks, solution_weights, self.weight_type, tolerance):
            return False

        return True

    def get_objective_value(self):
        
        self.check_is_solved()

        if self._solution is None:
            self.get_solution()

        return self.k
    
    def get_lowerbound_k(self):

        if self._lowerbound_k != None:
            return self._lowerbound_k

        # Only the edges that are not ignored and have non-zero flow must be covered by the walks of positive weight
        self._lowerbound_k = self.G.get_width(edges_to_ignore=self.edges_to_ignore | self.G.get_zero_flow_edges(self.flow_attr))

        return self._lowerbound_k
    
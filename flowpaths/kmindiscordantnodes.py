import networkx as nx
import flowpaths.stdag as stdag
import flowpaths.abstractpathmodeldag as pathmodel
import flowpaths.utils as utils
import flowpaths.nodeexpandeddigraph as nedg
import math
import copy


def discordance_thresholds(f_u_v, discordance_tolerance: float, weight_type: type):
    """
    Returns `(concordant_lb, concordant_ub, discordant_low_ub, discordant_high_lb)` for an element of flow value `f_u_v`:
    the flow explained by a solution is concordant if it is in `[concordant_lb, concordant_ub]`, discordant (below)
    if it is at most `discordant_low_ub`, and discordant (above) if it is at least `discordant_high_lb`, where
    `[concordant_lb, concordant_ub]` is `[(1 - discordance_tolerance) * f_u_v, (1 + discordance_tolerance) * f_u_v]`.

    With integer weights the explained flow is an integer, so these are rounded to the integers inside the interval,
    and to the nearest integers outside it. (With a strict margin of 1 around a fractional interval end, some
    integer values were neither concordant nor discordant, which excluded them from the solutions.)
    """
    interval_lb = (1 - discordance_tolerance) * f_u_v
    interval_ub = (1 + discordance_tolerance) * f_u_v
    if weight_type == int:
        concordant_lb = math.ceil(interval_lb - 1e-9)
        concordant_ub = math.floor(interval_ub + 1e-9)
        return concordant_lb, concordant_ub, concordant_lb - 1, concordant_ub + 1
    strict_eps = 1e-6
    return interval_lb, interval_ub, interval_lb - strict_eps, interval_ub + strict_eps


class kMinDiscordantNodes(pathmodel.AbstractPathModelDAG):
    # The model supports the unitig contraction (see flowpaths/utils/contraction.py)
    supports_contraction = True
    # A linear objective to minimize (an integer, the number of discordant nodes): the optimization options
    # "objective_cutoff" and "objective_target" apply (see MinPathsMinDiscordantNodes)
    supports_objective_cutoff = True
    # With Gurobi, the discordance indicators are encoded with indicator constraints (otherwise, and with HiGHS, with
    # the smallest big-M constants); optimization option "discordance_gurobi_indicators"
    discordance_gurobi_indicators = True
    # The paths not fixed by safety are interchangeable, so they can be ordered by weight (see AbstractPathModelDAG._apply_symmetry_breaking_weight_order)
    supports_symmetry_breaking_weight_order = True

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        k: int,
        weight_type: type = float,
        discordance_tolerance: float = 0.1,
        subsequence_constraints: list = [],
        subsequence_constraints_min_weight: float = None,
        additional_starts: list = [],
        additional_ends: list = [],
        optimization_options: dict = None,
        solver_options: dict = {},
    ):
        """
        This class implements the k-MinDiscordantNodes problem, namely it looks for a decomposition of a weighted DAG into 
        $k$ weighted paths, minimizing the number of *discordant* nodes. A node is *discordant*
        if the sum of the weights of the solution paths traversing it lies outside the interval

            [(1 - discordance_tolerance) * observed_flow,
             (1 + discordance_tolerance) * observed_flow].

        Additionally, it is required that every node and every edge appear in some solution path.

        Parameters
        ----------
        - `G: nx.DiGraph`
            
            The input directed acyclic graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html).

        - `k: int`
            
            The number of paths to decompose in.

        - `weight_type: int | float`, optional
            
            The type of the weights and slacks (`int` or `float`). Default is `float`.

        - `subsequence_constraints: list`, optional
            
            List of subsequence constraints. Default is an empty list.
            Each constraint is a list of node names that must all be visited (in order) by some solution path.
            Internally, each node is mapped to its expanded edge ``(node.0, node.1)`` via ``NodeExpandedDiGraph``.

        - `subsequence_constraints_min_weight: float`, optional

            The minimum weight of a solution path covering a subsequence constraint (so that a path of weight 0 cannot cover it).
            Default is `None`, meaning 1 if `weight_type` is `int`, and 100 times the solver tolerance (1e-4 by default) if `weight_type` is `float`.
        
        - `additional_starts: list`, optional
            
            List of additional start nodes of the paths. Default is an empty list.

        - `additional_ends: list`, optional
            
            List of additional end nodes of the paths. Default is an empty list.

        - `optimization_options: dict`, optional

            Dictionary with the optimization options. Default is `None`. See [optimization options documentation](solver-options-optimizations.md).

        - `solver_options: dict`, optional

            Dictionary with the solver options. Default is `{}`. See [solver options documentation](solver-options-optimizations.md).

        Raises
        ------
        - `ValueError`
            
            - If `weight_type` is not `int` or `float`.
            - If the edge error scaling factor is not in [0,1].
            - If the flow attribute `flow_attr` is not specified in some edge.
            - If the graph contains edges with negative flow values.
        """
    
        utils.logger.info(f"{__name__}: START initialized with graph id = {utils.fpid(G)}, k = {k}")

        # Handling node-weighted graphs
        if G.number_of_nodes() == 0:
            utils.logger.error(f"{__name__}: The input graph G has no nodes. Please provide a graph with at least one node.")
            raise ValueError(f"The input graph G has no nodes. Please provide a graph with at least one node.")
        self.G_internal = nedg.NodeExpandedDiGraph(G, node_flow_attr=flow_attr)
        subpath_constraints_internal = self.G_internal._get_expanded_subpath_constraints_nodes(subsequence_constraints)
        additional_starts_internal = self.G_internal.get_expanded_additional_starts(additional_starts)
        additional_ends_internal = self.G_internal.get_expanded_additional_ends(additional_ends)

        edges_to_ignore_internal = self.G_internal.edges_to_ignore

        self.G = stdag.stDAG(self.G_internal, additional_starts=additional_starts_internal, additional_ends=additional_ends_internal)
        self.subpath_constraints = subpath_constraints_internal
        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)
        # Add nodes and edges are required to be covered by the solution paths, 
        # thus all edges of the NodeExpanded Digraphs are trusted for safety
        self.trusted_edges_for_safety = self.G_internal.edges()

        if weight_type not in [int, float]:
            utils.logger.error(f"{__name__}: weight_type must be either int or float, not {weight_type}")
            raise ValueError(f"weight_type must be either int or float, not {weight_type}")
        self.weight_type = weight_type


        self.k = k
        self.original_k = k
        # The auto mode (see utils/automode.py, model kind "dn"); MinPathsMinDiscordantNodes passes resolved options
        from flowpaths.utils import automode
        self.optimization_options = automode.apply_auto_mode(
            self, G, optimization_options, flow_attr=flow_attr, constraints=subsequence_constraints,
            solver=(solver_options or {}).get("external_solver", "highs"),
            additional_starts=additional_starts, additional_ends=additional_ends)
        self.discordance_tolerance = discordance_tolerance
        
        self.flow_attr = flow_attr
        max_flow = self.G.get_max_flow_value_and_check_non_negative_flow(
            flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore
        )
        # The maximum flow value of an edge that is not ignored
        self.max_flow_value = max_flow
        w_max_base = (1 + self.discordance_tolerance) * max_flow
        self.w_max = math.ceil(w_max_base) if self.weight_type == int else float(w_max_base)
        self.path_cover_mip_start_paths = self.optimization_options.get("path_cover_mip_start_paths", [])
        self._discordance_margins = dict(self.optimization_options.get("discordance_margins", None) or {})
        self.discordance_gurobi_indicators = bool(self.optimization_options.get(
            "discordance_gurobi_indicators", kMinDiscordantNodes.discordance_gurobi_indicators))

        self.pi_vars = {}
        self.path_weights_vars = {}
        self.discordant_edge_vars = {}
        self.discordant_low_vars = {}
        self.discordant_high_vars = {}

        self.path_weights_sol = None
        self.discordant_edges_sol = None
        self.discordant_nodes_sol = None
        self._solution = None
        self._lowerbound_k = None

        self.solve_statistics = {}
                
        self.optimization_options["trusted_edges_for_safety"] = set(self.trusted_edges_for_safety)

        # Call the constructor of the parent class AbstractPathModelDAG
        super().__init__(
            self.G, 
            self.k,
            subpath_constraints=self.subpath_constraints, 
            subpath_constraints_min_weight=subsequence_constraints_min_weight,
            optimization_options=self.optimization_options,
            solver_options=solver_options,
            solve_statistics=self.solve_statistics
        )

        # This method is called from the super class AbstractPathModelDAG
        self.create_solver_and_paths()

        # This method is called from the current class to encode the problem
        self._encode_discordance_decomposition()
        self._apply_symmetry_breaking_weight_order(self.path_weights_vars)

        # This method is called from the current class to encode that every node and edge is covered by at least one path
        self._encode_cover_every_node_edge_constraints()

        # This method is called from the current class to add the objective function
        self._encode_objective()

        # If available, seed the MILP with a structural path-cover witness.
        self._apply_path_cover_mip_start()

        automode.record_report(self)
        utils.logger.info(f"{__name__}: END initialized with graph id = {utils.fpid(G)}, k = {self.k}")

    def _get_discordance_thresholds(self, f_u_v):
        """The thresholds of `discordance_thresholds()` for this model (its tolerance and weight type)."""
        return discordance_thresholds(f_u_v, self.discordance_tolerance, self.weight_type)

    def _encode_discordance_decomposition(self):

        # The margin between the largest concordant and the smallest discordant (above) explained flow (see _get_discordance_thresholds)
        _, concordant_ub, _, discordant_high_lb = self._get_discordance_thresholds(0)
        strict_eps = discordant_high_lb - concordant_ub

        # Upper bound on the path weights: with optimize_with_tight_weight_bounds, the maximum flow value of an edge
        # (some optimal solution satisfies it, see AbstractPathModelDAG._get_path_weights_ub), otherwise self.w_max.
        # If a path has weight larger than this, lowering it to the maximum flow value keeps its nodes above their lower bounds, 
        # and does not increase the number of discordant nodes. With float weights, an explained flow must not end up in 
        # the interval (interval_ub, interval_ub + strict_eps), which the encoding forbids; since there are at most
        # |E| such intervals of length strict_eps, the weight can be lowered to some value at most the maximum flow value 
        # plus (|E| + 1) * strict_eps.
        self.path_weights_ub = self._get_path_weights_ub(
            max_flow_value=self.max_flow_value,
            weight_type=self.weight_type,
            default_ub=self.w_max,
            margin=0 if self.weight_type == int else (self.G.number_of_edges() + 1) * strict_eps,
        )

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

        # A path covering a subsequence constraint must have weight at least subsequence_constraints_min_weight
        self._encode_subpath_constraints_min_weight(self.weight_type, path_weights_vars=self.path_weights_vars)

        self.edge_indexes_basic = [(u,v) for (u,v) in self.G.edges() if (u,v) not in self.edges_to_ignore]

        self.discordant_low_vars = self.solver.add_variables(
            self.edge_indexes_basic,
            name_prefix="zlow",
            lb=0,
            ub=1,
            var_type="binary",
        )
        self.discordant_high_vars = self.solver.add_variables(
            self.edge_indexes_basic,
            name_prefix="zhigh",
            lb=0,
            ub=1,
            var_type="binary",
        )

        # The model is built on the edges of the model graph self.G_model (see _contract_graph()); every edge of self.G
        # attached to it gets its discordance indicators, tied to the explained flow of the model edge.
        for u, v in self.G_model.edges():
            edges_with_terms = [edge for edge in self.contraction.get_terms((u, v)) if edge not in self.edges_to_ignore]
            if len(edges_with_terms) == 0:
                continue

            total_pi_u_v = self.solver.quicksum(self.pi_vars[(u, v, i)] for i in range(self.k))
            # Upper bound on total_pi_u_v, from which we get the big-M constants below
            max_total_pi_u_v = self.k * self.path_weights_ub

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

            # The discordance indicators of every edge (a, b) of self.G attached to (u, v); without contraction, (a, b) = (u, v)
            for (a, b) in edges_with_terms:
                f_a_b = self.G.edges[(a, b)][self.flow_attr]
                concordant_lb, concordant_ub, discordant_low_ub, discordant_high_lb = self._get_discordance_thresholds(f_a_b)
                # A margin inside the concordance interval of this node (set by MinPathsMinDiscordantNodes when a
                # solution counted the node as concordant only within the tolerances of the solver, see there)
                margin = self._discordance_margins.get(self.G_internal.get_condensed_node((a, b)), 0.0)
                if margin > 0:
                    margin = min(margin, (concordant_ub - concordant_lb) / 4)
                    concordant_lb, concordant_ub = concordant_lb + margin, concordant_ub - margin

                self.solver.add_constraint(
                    self.discordant_low_vars[(a, b)] + self.discordant_high_vars[(a, b)] <= 1,
                    name=f"disc_side_exclusive_u={a}_v={b}",
                )

                if self.solver.external_solver == "gurobi" and self.discordance_gurobi_indicators:
                    self.solver.add_indicator_constraint(
                        self.discordant_low_vars[(a, b)],
                        0,
                        total_pi_u_v >= concordant_lb,
                        name=f"disc_ind_lb0_u={a}_v={b}",
                    )
                    self.solver.add_indicator_constraint(
                        self.discordant_low_vars[(a, b)],
                        1,
                        total_pi_u_v <= discordant_low_ub,
                        name=f"disc_ind_lb1_u={a}_v={b}",
                    )
                    self.solver.add_indicator_constraint(
                        self.discordant_high_vars[(a, b)],
                        0,
                        total_pi_u_v <= concordant_ub,
                        name=f"disc_ind_ub0_u={a}_v={b}",
                    )
                    self.solver.add_indicator_constraint(
                        self.discordant_high_vars[(a, b)],
                        1,
                        total_pi_u_v >= discordant_high_lb,
                        name=f"disc_ind_ub1_u={a}_v={b}",
                    )
                else:
                    # Each big-M constant is the smallest one that deactivates its constraint for all 0 <= total_pi_u_v <= max_total_pi_u_v
                    self.solver.add_constraint(
                        total_pi_u_v >= concordant_lb - max(0, concordant_lb) * self.discordant_low_vars[(a, b)],
                        name=f"disc_lb_u={a}_v={b}",
                    )
                    self.solver.add_constraint(
                        total_pi_u_v <= concordant_ub + max(0, max_total_pi_u_v - concordant_ub) * self.discordant_high_vars[(a, b)],
                        name=f"disc_ub_u={a}_v={b}",
                    )
                    self.solver.add_constraint(
                        total_pi_u_v <= discordant_low_ub + max(0, max_total_pi_u_v - discordant_low_ub) * (1 - self.discordant_low_vars[(a, b)]),
                        name=f"disc_force_low_u={a}_v={b}",
                    )
                    self.solver.add_constraint(
                        total_pi_u_v >= discordant_high_lb - max(0, discordant_high_lb) * (1 - self.discordant_high_vars[(a, b)]),
                        name=f"disc_force_high_u={a}_v={b}",
                    )

    def _given_weights_safety_instance(self):
        """
        The instance of the given-weights safety (see `flowpaths/utils/givenweightssafety.py`, kind `"dn"`): the
        integer concordance interval of every node (expanded edge) attached to every model edge, and a budget on the
        number of discordant nodes. The upper bound U comes from a restricted master heuristic.
        """
        from flowpaths.utils import givenweightssafety as gws

        def term(e):
            lo, hi, _, _ = self._get_discordance_thresholds(self.G.edges[e][self.flow_attr])
            return (int(lo), int(hi))

        terms = gws.model_terms(self, term)
        constraints = gws.model_subpath_constraints(self)
        required = {edge for edge in self.G_model.edges()
                    if not all(e in self.G.source_sink_edges for e in self.contraction.get_terms(edge))}
        return dict(
            kind="dn", terms=terms, t=gws.weight_bound(self.max_flow_value, self, constraints), U=None,
            subpath_constraints=constraints, min_weight=self._get_subpath_constraints_min_weight(int),
            required_edges=required,
            weight_ub=self._get_path_weights_ub(max_flow_value=self.max_flow_value, weight_type=self.weight_type, default_ub=self.w_max),
            objective_integral=True,
        )

    def _encode_cover_every_node_edge_constraints(self):
        """
        Adds constraints to ensure that every node and edge of the input graph is covered by at least one path.
        """
        for u, v in self.G_model.edges():
            # The edge of the model graph must be covered if some edge of self.G attached to it (see _contract_graph()) must be covered
            if all(edge in self.G.source_sink_edges for edge in self.contraction.get_terms((u, v))):
                continue
            
            # At least one path must cover this
            self.solver.add_constraint(
                self.solver.quicksum(
                    self.edge_vars[(u, v, i)] for i in range(self.k)
                ) >= 1,
                name=f"cover_edge_u={u}_v={v}",
            )

    def _encode_objective(self):

        self.solver.set_objective(
            self.solver.quicksum(
                self.discordant_low_vars[(u, v)] + self.discordant_high_vars[(u, v)]
                for (u, v) in self.edge_indexes_basic
            ),
            sense="minimize"
        )

    def _path_satisfies_subpath_constraint(self, path_edges: set, constraint: list) -> bool:
        """Return whether a seeded path satisfies one expanded-graph subpath constraint."""
        if self.subpath_constraints_coverage_length is None:
            covered_edges = sum((edge in path_edges) for edge in constraint)
            required_coverage = len(constraint) * self.subpath_constraints_coverage
            return covered_edges + 1e-9 >= required_coverage

        covered_length = sum(
            self.G[u][v].get(self.length_attr, 1)
            for (u, v) in constraint
            if (u, v) in path_edges
        )
        required_length = (
            sum(self.G[u][v].get(self.length_attr, 1) for (u, v) in constraint)
            * self.subpath_constraints_coverage_length
        )
        return covered_length + 1e-9 >= required_length

    def _get_seed_internal_path(self, condensed_path: list):
        """Map one original-node path to a full source-to-sink path in the expanded st-DAG."""
        if not condensed_path:
            return None

        expanded_path = [self.G.source]
        for node in condensed_path:
            expanded_edge = self.G_internal.get_expanded_edge(node)
            expanded_path.extend([expanded_edge[0], expanded_edge[1]])
        expanded_path.append(self.G.sink)

        for edge in zip(expanded_path[:-1], expanded_path[1:]):
            if not self.G.has_edge(*edge):
                return None

        return expanded_path

    def _order_seed_paths_by_fixed_edges(self, seed_paths, return_source_indices: bool = False):
        """
        Returns `self.k` seed paths, where the i-th contains the edges fixed to 1 in path i of the model and avoids 
        the edges fixed to 0 in it (by the safety optimizations), so that the MIP start is consistent with these fixings: 
        every seed path is assigned to a different model path (a bipartite matching), and the remaining model paths get 
        copies of compatible seed paths. Returns `None` if this is not possible. With `return_source_indices`, also
        returns, for every model path, the index of its seed path if it is the matched one, and `None` for the copies.
        """
        ones = {i: set() for i in range(self.k)}
        zeros = {i: set() for i in range(self.k)}
        for (u, v, i) in self.edges_set_to_one:
            ones[i].add((u, v))
        for (u, v, i) in self.edges_set_to_zero:
            zeros[i].add((u, v))
        # The fixings are on the edges of the model graph (see _contract_graph()), so we compare them with the seed paths in it
        seed_edges = [set(zip(path[:-1], path[1:])) for path in (self.contraction.contract_path(path) for path in seed_paths)]
        compatible = {
            j: [i for i in range(self.k) if ones[i] <= seed_edges[j] and not (zeros[i] & seed_edges[j])]
            for j in range(len(seed_paths))
        }

        bipartite = nx.Graph()
        seed_nodes = [("seed", j) for j in range(len(seed_paths))]
        bipartite.add_nodes_from(seed_nodes)
        bipartite.add_nodes_from(("path", i) for i in range(self.k))
        bipartite.add_edges_from((("seed", j), ("path", i)) for j, paths in compatible.items() for i in paths)
        matching = nx.bipartite.hopcroft_karp_matching(bipartite, top_nodes=seed_nodes)
        if any(node not in matching for node in seed_nodes):
            return None

        ordered = [None] * self.k
        source_indices = [None] * self.k
        for j in range(len(seed_paths)):
            ordered[matching[("seed", j)][1]] = list(seed_paths[j])
            source_indices[matching[("seed", j)][1]] = j
        for i in range(self.k):
            if ordered[i] is None:
                j = next((j for j in range(len(seed_paths)) if i in compatible[j]), None)
                if j is None:
                    return None
                ordered[i] = list(seed_paths[j])
        if return_source_indices:
            return ordered, source_indices
        return ordered

    def _apply_path_cover_mip_start(self):
        """Seed the MILP with a structural path-cover witness when available."""
        if not self.path_cover_mip_start_paths:
            return

        if self.solver.external_solver != "gurobi":
            utils.logger.info(
                f"{__name__}: Structural path-cover witness with {len(self.path_cover_mip_start_paths)} paths is available, but MIP starts are only enabled for Gurobi.",
            )
            return

        if self.k < len(self.path_cover_mip_start_paths):
            utils.logger.info(
                f"{__name__}: Skipping path-cover MIP start because k={self.k} is smaller than witness size {len(self.path_cover_mip_start_paths)}.",
            )
            return

        seeded_paths = []
        for condensed_path in self.path_cover_mip_start_paths:
            expanded_path = self._get_seed_internal_path(condensed_path)
            if expanded_path is None:
                utils.logger.warning(
                    f"{__name__}: Skipping path-cover MIP start because witness path {condensed_path} cannot be embedded in the expanded st-DAG.",
                )
                return
            seeded_paths.append(expanded_path)

        if not seeded_paths:
            return

        seeded_paths = self._order_seed_paths_by_fixed_edges(seeded_paths)
        if seeded_paths is None:
            utils.logger.info(
                f"{__name__}: Skipping path-cover MIP start because its paths cannot be assigned to the paths of the model "
                f"consistently with the edges fixed by the safety optimizations.",
            )
            return

        # The seeded paths have weight 0, except for those covering subsequence constraints,
        # which must have weight at least the minimum weight (see _encode_subpath_constraints_min_weight)
        min_weight = float(self._get_subpath_constraints_min_weight(self.weight_type))
        seeded_weights = []
        for path in seeded_paths:
            model_path = self.contraction.contract_path(path)
            path_edges = set(zip(model_path[:-1], model_path[1:]))
            seeded_weights.append(min_weight if any(self._covers_input_constraint(path_edges, j)
                                                    for j in range(self.num_input_subpath_constraints)) else 0.0)
        self._set_start_values_from_paths(seeded_paths, seeded_weights)
        self.solve_statistics["optimizations_applied"].add("optimize_with_path_cover_mip_start")
        self.solve_statistics["path_cover_mip_start_path_count"] = len(self.path_cover_mip_start_paths)
        utils.logger.info(
            f"{__name__}: Seeded Gurobi with a feasible path-cover MIP start using {len(self.path_cover_mip_start_paths)} structural paths.",
        )

    def _covers_input_constraint(self, model_path_edges: set, j: int) -> bool:
        """Whether a path (its set of edges in the model graph) covers the j-th subpath constraint."""
        terms, required = self._get_subpath_constraint_terms(j)
        return sum(coefficient for (edge, coefficient) in terms if edge in model_path_edges) + 1e-9 >= required

    def set_mip_start_from_solution(self, paths: list, weights: list) -> bool:
        """
        Passes to the solver a MIP start made of the given paths (lists of nodes of `self.G`, with or without its
        global source and sink; at most `self.k` of them) with the given weights, plus paths of weight 0 (copies of
        the first one) up to `self.k`: with the same explained flow, the same nodes are discordant, so this is a
        solution with k paths of the same objective value (the solution for fewer paths, see
        MinPathsMinDiscordantNodes). All variables get a value (paths, weights, products, discordance indicators,
        constraint covers), on both solvers. Returns `True` if a start was set.
        """
        if self.is_solved() or len(paths) == 0 or len(paths) > self.k or len(paths) != len(weights):
            return False
        full_paths = []
        for path in paths:
            if path is None:
                return False
            path = list(path)
            if not path or path[0] != self.G.source:
                path = [self.G.source] + path
            if path[-1] != self.G.sink:
                path = path + [self.G.sink]
            if any(not self.G.has_edge(u, v) for u, v in zip(path[:-1], path[1:])):
                return False
            full_paths.append(path)
        weights = [float(w) for w in weights]
        # weights above the bound of the model are lowered to it: this does not change the discordant nodes when the
        # bound is at least the maximum flow value (see _encode_discordance_decomposition)
        weights = [min(w, float(self.path_weights_ub)) for w in weights]
        # (the paths of weight 0 added up to k are copies of paths compatible with the fixings of their layers)
        result = self._order_seed_paths_by_fixed_edges(full_paths, return_source_indices=True)
        if result is None:
            return False
        ordered, source_indices = result
        ordered_weights = [weights[j] if j is not None else 0.0 for j in source_indices]
        if self._uses_symmetry_breaking_weight_order():
            # the free paths (after the n_fixed paths fixed by safety) have nondecreasing weights in the model
            n_fixed = min(len(getattr(self, "paths_to_fix", None) or []), self.k)
            free = sorted(range(n_fixed, self.k), key=lambda i: ordered_weights[i])
            ordered = ordered[:n_fixed] + [ordered[i] for i in free]
            ordered_weights = ordered_weights[:n_fixed] + [ordered_weights[i] for i in free]
        self._set_start_values_from_paths(ordered, ordered_weights)
        self.solve_statistics["optimizations_applied"].add("optimize_with_mip_start_from_previous_k")
        return True

    def _set_start_values_from_paths(self, seeded_paths: list, seeded_weights: list):
        """The start values of all variables, for `self.k` source-to-sink paths of `self.G` with the given weights."""
        path_edge_sets = [
            set(zip(path[:-1], path[1:]))
            for path in seeded_paths
        ]
        # The same paths in the model graph (see _contract_graph()), on which the variables are defined
        model_paths = [self.contraction.contract_path(path) for path in seeded_paths]
        model_path_edge_sets = [
            set(zip(path[:-1], path[1:]))
            for path in model_paths
        ]

        start_values = {}

        for i, path_edges in enumerate(model_path_edge_sets):
            for (u, v, path_index) in self.edge_indexes:
                if path_index != i:
                    continue
                start_values[self.edge_vars[(u, v, path_index)]] = 1.0 if (u, v) in path_edges else 0.0

        min_weight = float(self._get_subpath_constraints_min_weight(self.weight_type))
        covers = dict()
        for j in range(len(self.subpath_constraints)):
            for i, path_edges in enumerate(model_path_edge_sets):
                covers[(i, j)] = self._covers_input_constraint(path_edges, j) and (
                    j >= self.num_input_subpath_constraints or seeded_weights[i] + 1e-12 >= min_weight)

        for i in self.path_indexes:
            start_values[self.path_weights_vars[i]] = seeded_weights[i]

        for (u, v, i) in self.edge_indexes:
            start_values[self.pi_vars[(u, v, i)]] = seeded_weights[i] if (u, v) in model_path_edge_sets[i] else 0.0

        for (u, v) in self.edge_indexes_basic:
            total_pi_u_v = sum(seeded_weights[i] for i in range(self.k) if (u, v) in path_edge_sets[i])
            if total_pi_u_v == 0 and self.flow_attr not in self.G[u][v]:
                start_values[self.discordant_low_vars[(u, v)]] = 1.0
                start_values[self.discordant_high_vars[(u, v)]] = 0.0
            else:
                # the same thresholds as in the model (integers, with integer weights)
                concordant_lb, concordant_ub, _, _ = self._get_discordance_thresholds(self.G[u][v][self.flow_attr])
                start_values[self.discordant_low_vars[(u, v)]] = 1.0 if total_pi_u_v < concordant_lb - 1e-9 else 0.0
                start_values[self.discordant_high_vars[(u, v)]] = 1.0 if total_pi_u_v > concordant_ub + 1e-9 else 0.0

        if len(self.subpath_constraints) > 0:
            for (i, j), covered in covers.items():
                start_values[self.subpaths_vars[(i, j)]] = 1.0 if covered else 0.0

        self.solver.set_start_values(start_values)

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

    def get_solution(self, remove_empty_paths=True):
        """
        Retrieves the solution for the flow decomposition problem.

        If the solution has already been computed and cached as `self.solution`, it returns the cached solution.
        Otherwise, it checks if the problem has been solved, computes the solution paths, weights, slacks
        and caches the solution.


        Returns
        -------
        - `solution: dict`
        
            A dictionary containing the solution paths (key `"paths"`) and their corresponding
            weights (key `"weights"`), and binary discordance indicators in the
            original graph (key `"discordant_nodes"`, keyed by original nodes).

        Raises
        -------
        - `exception` If model is not solved.
        """

        if self._solution is not None:
            return self._remove_empty_paths(self._solution) if remove_empty_paths else self._solution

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
        discordant_lows = self.solver.get_values(self.discordant_low_vars)
        discordant_highs = self.solver.get_values(self.discordant_high_vars)
        self.discordant_edges_sol = {}
        for (u, v) in self.edge_indexes_basic:
            self.discordant_edges_sol[(u, v)] = int(round(discordant_lows[(u, v)])) + int(round(discordant_highs[(u, v)]))
        self.discordant_nodes_sol = {}
        for expanded_edge, z_value in self.discordant_edges_sol.items():
            condensed_node = self.G_internal.get_condensed_node(expanded_edge)
            if condensed_node is not None:
                self.discordant_nodes_sol[condensed_node] = z_value
            else:
                utils.logger.error(
                    f"{__name__}: Error: expanded edge {expanded_edge} does not correspond to any condensed node. This should not happen."
                )

        self._solution = {
            "_paths_internal": self.get_solution_paths(),
            "paths": self.G_internal.get_condensed_paths(self.get_solution_paths()),
            "weights": self.path_weights_sol,
            "discordant_nodes": self.discordant_nodes_sol,  # Keys are original graph nodes, values are in {0,1}.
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
        - `get_solution()` must be called before this method.
        - The solution is considered valid if the flow from paths is equal
            (up to `TOLERANCE * num_paths_on_edges[(u, v)]`) to the flow value of the graph edges.
        """

        if self._solution is None:
            self.get_solution()

        solution_paths = self._solution.get("_paths_internal", self._solution["paths"])
        solution_weights = self._solution["weights"]
        if self.discordant_edges_sol is None:
            discordant_lows = self.solver.get_values(self.discordant_low_vars)
            discordant_highs = self.solver.get_values(self.discordant_high_vars)
            self.discordant_edges_sol = {}
            for (u, v) in self.edge_indexes_basic:
                self.discordant_edges_sol[(u, v)] = int(round(discordant_lows[(u, v)])) + int(round(discordant_highs[(u, v)]))

        solution_discordance_expanded = self.discordant_edges_sol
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
            if self.flow_attr in data and (u,v) not in self.edges_to_ignore:
                interval_lb = (1 - self.discordance_tolerance) * data[self.flow_attr]
                interval_ub = (1 + self.discordance_tolerance) * data[self.flow_attr]
                inside_interval = interval_lb - tolerance <= weight_from_paths[(u, v)] <= interval_ub + tolerance
                edge_z = int(round(solution_discordance_expanded[(u, v)]))

                if edge_z == 0 and not inside_interval:
                    utils.logger.debug(
                        f"{__name__}: Invalid solution for expanded-graph node item ({u}, {v}): z=0 but "
                        f"weight from paths {weight_from_paths[(u, v)]} is outside "
                        f"[{interval_lb}, {interval_ub}]"
                    )
                    return False
                if edge_z == 1 and inside_interval:
                    utils.logger.debug(
                        f"{__name__}: Invalid solution for expanded-graph node item ({u}, {v}): z=1 but "
                        f"weight from paths {weight_from_paths[(u, v)]} is inside "
                        f"[{interval_lb}, {interval_ub}]"
                    )
                    return False

        # Every subsequence constraint must be covered by a path of weight at least subsequence_constraints_min_weight
        if not self._verify_subpath_constraints_min_weight(solution_paths, solution_weights, self.weight_type, tolerance):
            return False

        if abs(self.get_objective_value() - self.solver.get_objective_value()) > tolerance * self.original_k:
            utils.logger.debug(
                f"{__name__}: Invalid solution: objective value {self.get_objective_value()} != solver objective value {self.solver.get_objective_value()} (tolerance: {tolerance * self.original_k})"
            )
            return False

        return True

    def get_objective_value(self):

        """The objective value of the solution (see the definition of the model above)."""
        self.check_is_solved()

        if self.discordant_edges_sol is None:
            self.get_solution()

        # Number of discordant node items in the node-expanded graph.
        return sum(self.discordant_edges_sol.values())
    
    def get_lowerbound_k(self):

        """A lower bound on the number of paths (walks) of every solution (e.g. the width of the edges that must be
        covered), computed once and cached. `NumPathsOptimization` starts its loop over k from it.
        """
        if self._lowerbound_k != None:
            return self._lowerbound_k

        self._lowerbound_k = self.G.get_width()

        return self._lowerbound_k
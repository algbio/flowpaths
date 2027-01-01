import copy
import time
import math

import networkx as nx

import flowpaths.abstractwalkmodeldigraph as walkmodel
import flowpaths.nodeexpandeddigraph as nedg
import flowpaths.stdigraph as stdigraph
from flowpaths.utils import weighttype
import flowpaths.utils as utils
from flowpaths.utils import cpsatbackend
from flowpaths.utils import solverchoice


class kMinDiscordantNodesCycles(walkmodel.AbstractWalkModelDiGraph):
    # The type that weight_type="auto" means if all input values are integers: int, or float (then "auto" always means
    # float). See flowpaths/utils/weighttype.py.
    auto_weight_type_on_integer_data = int
    # The solver chosen by external_solver="auto" for integer weights (see flowpaths/utils/solverchoice.py)
    automatic_solver = "cpsat"

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        k: int,
        weight_type: type | str = "auto",
        discordance_tolerance: float = 0.1,
        subsequence_constraints: list = [],
        subsequence_constraints_min_weight: float = None,
        additional_starts: list = [],
        additional_ends: list = [],
        optimization_options: dict = None,
        solver_options: dict = {},
    ):
        """
        This class implements the k-MinDiscordantNodes problem on general directed graphs,
        possibly with cycles. It looks for a decomposition of a weighted graph into
        $k$ weighted walks, minimizing the number of *discordant* nodes. A node is
        *discordant* if the sum of the walk-weights traversing it lies outside the interval

            [(1 - discordance_tolerance) * observed_flow,
             (1 + discordance_tolerance) * observed_flow].

        Additionally, it is required that every node and every edge appear in some
        solution walk.

        Parameters
        ----------
        - `G: nx.DiGraph`

            The input directed graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html),
            which can have cycles.

        - `flow_attr: str`

            The attribute name from where to get the flow values on the nodes. Nodes without this attribute are not counted as discordant.

        - `k: int`

            The number of walks to decompose in.

        - `weight_type : type | str`, optional

            The type of the weights: `int`, `float`, or `"auto"` (the default), which means `int` if all input values are
            integers (also as floats, such as `5.0`), and `float` otherwise. See [weight type](weight-type.md).

        - `discordance_tolerance: float`, optional

            The relative difference allowed between the flow value of a node and the sum of the weights of the walks going through it
            (see above). Default is `0.1`, i.e. 10%.

        - `subsequence_constraints: list`, optional

            List of subsequence constraints. Default is an empty list.
            Each constraint is a list of node names that must all be covered by some solution walk.

        - `subsequence_constraints_min_weight: float`, optional

            The minimum weight of a solution walk covering a subsequence constraint (so that a walk of weight 0 cannot cover it).
            Default is `None`, meaning 1 if `weight_type` is `int`, and 100 times the solver tolerance (1e-4 by default) if `weight_type` is `float`.

        - `additional_starts: list`, optional

            List of additional start nodes of the walks. Default is an empty list.

        - `additional_ends: list`, optional

            List of additional end nodes of the walks. Default is an empty list.

        - `optimization_options: dict`, optional

            Dictionary with optimization options. Default is `None`.

        - `solver_options: dict`, optional

            Dictionary with solver options. Default is `{}`.

        Raises
        ------
        - `ValueError`

            - If `weight_type` is not `int`, `float` or `"auto"`.
            - If the flow attribute `flow_attr` is not specified in some edge.
            - If the graph contains edges with negative flow values.
        """

        utils.logger.info(f"{__name__}: START initialized with graph id = {utils.fpid(G)}, k = {k}")

        if G.number_of_nodes() == 0:
            utils.logger.error(f"{__name__}: The input graph G has no nodes. Please provide a graph with at least one node.")
            raise ValueError("The input graph G has no nodes. Please provide a graph with at least one node.")

        self.G_internal = nedg.NodeExpandedDiGraph(G, node_flow_attr=flow_attr)
        subset_constraints_expanded = self.G_internal._get_expanded_subpath_constraints_nodes(subsequence_constraints)
        additional_starts_internal = self.G_internal.get_expanded_additional_starts(additional_starts)
        additional_ends_internal = self.G_internal.get_expanded_additional_ends(additional_ends)

        edges_to_ignore_internal = self.G_internal.edges_to_ignore

        self.G = stdigraph.stDiGraph(
            self.G_internal,
            additional_starts=additional_starts_internal,
            additional_ends=additional_ends_internal,
        )
        self.subset_constraints = subset_constraints_expanded
        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)
        # Nodes/edges are required to be covered, so all expanded-graph edges are safe to trust.
        self.trusted_edges_for_safety = self.G_internal.edges()

        weight_type, self.weight_type_reason = weighttype.resolve_weight_type(
            weight_type, self.G, flow_attr, self.edges_to_ignore, min_weight=subsequence_constraints_min_weight,
            model=self)
        if weight_type not in [int, float]:
            utils.logger.error(f"{__name__}: weight_type must be either int or float, not {weight_type}")
            raise ValueError(f"weight_type must be either int or float, not {weight_type}")
        solver_options = solverchoice.resolve_solver(
            self, solver_options, weight_type, {(u, v): f for (u, v, f) in self.G.edges(data=flow_attr) if (u, v) not in self.edges_to_ignore},
            k=k, coefficients=[discordance_tolerance, subsequence_constraints_min_weight])
        cpsatbackend.check_weight_type(weight_type, solver_options, type(self).__name__)
        self.weight_type = weight_type

        self.k = k
        self.original_k = k
        self.optimization_options = dict(optimization_options or {})
        self.discordance_tolerance = discordance_tolerance

        self.flow_attr = flow_attr
        max_flow = self.G.get_max_flow_value_and_check_non_negative_flow(
            flow_attr=self.flow_attr,
            edges_to_ignore=self.edges_to_ignore,
        )
        # The maximum flow value of an edge that is not ignored
        self.max_flow_value = max_flow
        w_max_base = (1 + self.discordance_tolerance) * max_flow
        self.w_max = math.ceil(w_max_base) if self.weight_type == int else float(w_max_base)

        self._model_pi_vars = {}
        self.path_weights_vars = {}
        self.discordant_edge_vars = {}
        self.discordant_low_vars = {}
        self.discordant_high_vars = {}

        self.path_weights_sol = None
        self.discordant_edges_sol = None
        self.discordant_nodes_sol = None
        self._solution = None
        self._lowerbound_k = None

        self.solve_statistics = weighttype.model_statistics(self)
        self.solve_time_start = time.perf_counter()

        self.optimization_options["trusted_edges_for_safety"] = set(self.trusted_edges_for_safety)

        super().__init__(
            G=self.G,
            k=self.k,
            max_edge_repetition_dict=self._get_traversal_limits(solver_options),
            subset_constraints=self.subset_constraints,
            subset_constraints_coverage=1.0,
            subset_constraints_min_weight=subsequence_constraints_min_weight,
            optimization_options=self.optimization_options,
            solver_options=solver_options,
            solve_statistics=self.solve_statistics,
        )

        # Called from the walk-model parent class.
        self.create_solver_and_walks()

        # Called from this class to encode objective and extra constraints.
        self._encode_discordance_decomposition()
        self._encode_cover_every_node_edge_constraints()
        self._encode_objective()

        utils.logger.info(f"{__name__}: END initialized with graph id = {utils.fpid(G)}, k = {self.k}")

    def _get_discordance_thresholds(self, f_u_v):
        """
        Returns `(concordant_lb, concordant_ub, discordant_low_ub, discordant_high_lb)` for an element of flow value `f_u_v`:
        the flow explained by the solution is concordant if it is in `[concordant_lb, concordant_ub]`, discordant (below) 
        if it is at most `discordant_low_ub`, and discordant (above) if it is at least `discordant_high_lb`, where 
        `[concordant_lb, concordant_ub]` is `[(1 - discordance_tolerance) * f_u_v, (1 + discordance_tolerance) * f_u_v]`. 

        With integer weights the explained flow is an integer, so these are rounded to the integers inside the interval, 
        and to the nearest integers outside it. (With a strict margin of 1 around a fractional interval end, some 
        integer values were neither concordant nor discordant, which excluded them from the solutions.)
        """
        interval_lb = (1 - self.discordance_tolerance) * f_u_v
        interval_ub = (1 + self.discordance_tolerance) * f_u_v
        if self.weight_type == int:
            concordant_lb = math.ceil(interval_lb - 1e-9)
            concordant_ub = math.floor(interval_ub + 1e-9)
            return concordant_lb, concordant_ub, concordant_lb - 1, concordant_ub + 1
        strict_eps = 1e-6
        return interval_lb, interval_ub, interval_lb - strict_eps, interval_ub + strict_eps

    def _get_traversal_limits(self, solver_options: dict) -> dict:
        """
        The upper bounds on the number of times a walk traverses each edge: some optimal solution satisfies them. A walk
        of weight w needs an edge only if it is concordant, and would not be with one traversal less, so if the
        explained flow is less than concordant_lb + w; then it traverses the edge at most ceil(concordant_lb / w) times.
        The other traversals are bounded by those of the needed edges. See `flowpaths/utils/walkmultiplicity.py`.
        """
        concordant_lbs = {(u, v): self._get_discordance_thresholds(data[self.flow_attr])[0]
                          for (u, v, data) in self.G.edges(data=True) if (u, v) not in self.edges_to_ignore}
        return self.get_error_model_traversal_limits(
            self.G, concordant_lbs, weight_type=self.weight_type, flow_attr=self.flow_attr, ignored_edges=self.edges_to_ignore,
            min_weight=self.get_walk_multiplicity_min_weight(
                self.G, self.flow_attr, self.edges_to_ignore, self.optimization_options, solver_options))

    def _get_explained_flow_bounds(self) -> tuple:
        """
        Returns `(product_bounds, total_bounds)`: upper bounds, for every edge, on the products `pi(u, v, i)` = (weight
        of walk i) x (its number of traversals of (u, v)), and on their sum over the k walks. Some optimal solution
        satisfies them (see `flowpaths/utils/walkmultiplicity.py`): the explained flow of an edge that some walk needs
        (see above) is at most its concordant_ub, and less than concordant_lb + (the bound on the weights).

        Without these, the products are bounded by (bound on the traversals) x (bound on the weights), both of the order
        of the maximum flow value F, and the model has coefficients of the order of k * F^2 (10^7 for F = 2000) next to
        unit coefficients. This is beyond the precision of the MILP solvers: the cuts of Gurobi removed the optimal
        solutions (a wrong optimum, "proven" by its bound; with indicator constraints and with big-M rows, also with
        tolerance 1e-9), and HiGHS accepted explained flows several units outside of an interval. (With float weights, a
        changed explained flow could fall between the concordant and the discordant values; this gap is within the
        tolerance of the solvers.)
        """
        needed_flow = {}
        for (u, v, data) in self.G.edges(data=True):
            if (u, v) not in self.edges_to_ignore:
                concordant_lb, concordant_ub, _, _ = self._get_discordance_thresholds(data[self.flow_attr])
                needed_flow[(u, v)] = min(concordant_ub, concordant_lb + self.path_weights_ub)
        return self._get_product_limits(self.path_weights_ub, needed_flow, integer=self.weight_type == int)

    def _encode_discordance_decomposition(self):

        # The margin between the largest concordant and the smallest discordant (above) explained flow (see _get_discordance_thresholds)
        _, concordant_ub, _, discordant_high_lb = self._get_discordance_thresholds(0)
        strict_eps = discordant_high_lb - concordant_ub

        # Upper bound on the walk weights: with optimize_with_tight_weight_bounds, the maximum flow value of an edge
        # (some optimal solution satisfies it, see AbstractWalkModelDiGraph._get_walk_weights_ub), otherwise self.w_max.
        # If a walk has weight larger than this, lowering it to the maximum flow value keeps its nodes above their lower bounds,
        # and does not increase the number of discordant nodes. With float weights, an explained flow must not end up in 
        # the interval (interval_ub, interval_ub + strict_eps), which the encoding forbids; since there are at most
        # |E| such intervals of length at most strict_eps, the weight can be lowered to some value at most the maximum flow value 
        # plus (|E| + 1) * strict_eps.
        self.path_weights_ub = self._get_walk_weights_ub(
            max_flow_value=self.max_flow_value,
            weight_type=self.weight_type,
            default_ub=self.w_max,
            margin=0 if self.weight_type == int else (self.G.number_of_edges() + 1) * strict_eps,
        )

        # pi_vars[(u,v,i)] = edge_vars[(u,v,i)] * self.path_weights_vars[(i)], where edge_vars[(u,v,i)]
        # (the number of times walk i uses the edge (u,v)) can be up to self.edge_upper_bounds[(u,v)]
        product_bounds, total_bounds = self._get_explained_flow_bounds()
        self._model_pi_vars = self.solver.add_variables(
            self.edge_indexes,
            name_prefix="pi",
            lb=0,
            ub={(u, v, i): product_bounds[(u, v)] for (u, v, i) in self.edge_indexes},
            var_type="integer" if self.weight_type == int else "continuous",
        )
        self.path_weights_vars = self.solver.add_variables(
            self.path_indexes,
            name_prefix="weights",
            lb=0,
            ub=self.path_weights_ub,
            var_type="integer" if self.weight_type == int else "continuous",
        )

        # A walk covering a subsequence constraint must have weight at least subsequence_constraints_min_weight
        self._encode_subset_constraints_min_weight(self.weight_type, path_weights_vars=self.path_weights_vars)

        # Expanded-graph edges (originating from the nodes of the original graph) that carry observed node-flow and are evaluated for discordance;
        # Excludes helper source-sink edges, and the edges of the original graph that are ignored for discordance evaluation (e.g. because this model does not use their flow values).
        self.edge_indexes_basic = [(u, v) for (u, v) in self.G.edges() if (u, v) not in self.edges_to_ignore]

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

        for u, v, data in self.G.edges(data=True):
            if (u, v) in self.edges_to_ignore:
                continue

            f_u_v = data[self.flow_attr]
            concordant_lb, concordant_ub, discordant_low_ub, discordant_high_lb = self._get_discordance_thresholds(f_u_v)
            total_pi_u_v = self.solver.quicksum(self._model_pi_vars[(u, v, i)] for i in range(self.k))
            # Upper bound on total_pi_u_v, from which we get the big-M constants below
            max_total_pi_u_v = total_bounds[(u, v)]

            # (core helper, flowpaths/utils/weightproducts.py: it handles the edges fixed by safety)
            for i in range(self.k):
                self._encode_weight_product(
                    u, v, i,
                    product_var=self._model_pi_vars[(u, v, i)],
                    weight_var=self.path_weights_vars[(i)],
                    weight_ub=self.path_weights_ub,
                    name=f"10_u={u}_v={v}_i={i}",
                    product_ub=product_bounds[(u, v)],
                    integer_ub=self.edge_upper_bounds[(u, v)],
                )

            self.solver.add_constraint(
                self.discordant_low_vars[(u, v)] + self.discordant_high_vars[(u, v)] <= 1,
                name=f"disc_side_exclusive_u={u}_v={v}",
            )

            if self.solver.external_solver == "gurobi":
                self.solver.add_indicator_constraint(
                    self.discordant_low_vars[(u, v)],
                    0,
                    total_pi_u_v >= concordant_lb,
                    name=f"disc_ind_lb0_u={u}_v={v}",
                )
                self.solver.add_indicator_constraint(
                    self.discordant_low_vars[(u, v)],
                    1,
                    total_pi_u_v <= discordant_low_ub,
                    name=f"disc_ind_lb1_u={u}_v={v}",
                )
                self.solver.add_indicator_constraint(
                    self.discordant_high_vars[(u, v)],
                    0,
                    total_pi_u_v <= concordant_ub,
                    name=f"disc_ind_ub0_u={u}_v={v}",
                )
                self.solver.add_indicator_constraint(
                    self.discordant_high_vars[(u, v)],
                    1,
                    total_pi_u_v >= discordant_high_lb,
                    name=f"disc_ind_ub1_u={u}_v={v}",
                )
            else:
                # Each big-M constant is the smallest one that deactivates its constraint for all 0 <= total_pi_u_v <= max_total_pi_u_v
                self.solver.add_constraint(
                    total_pi_u_v >= concordant_lb - max(0, concordant_lb) * self.discordant_low_vars[(u, v)],
                    name=f"disc_lb_u={u}_v={v}",
                )
                self.solver.add_constraint(
                    total_pi_u_v <= concordant_ub + max(0, max_total_pi_u_v - concordant_ub) * self.discordant_high_vars[(u, v)],
                    name=f"disc_ub_u={u}_v={v}",
                )
                self.solver.add_constraint(
                    total_pi_u_v <= discordant_low_ub + max(0, max_total_pi_u_v - discordant_low_ub) * (1 - self.discordant_low_vars[(u, v)]),
                    name=f"disc_force_low_u={u}_v={v}",
                )
                self.solver.add_constraint(
                    total_pi_u_v >= discordant_high_lb - max(0, discordant_high_lb) * (1 - self.discordant_high_vars[(u, v)]),
                    name=f"disc_force_high_u={u}_v={v}",
                )

    def _encode_cover_every_node_edge_constraints(self):
        """
        Adds constraints to ensure every expanded-graph edge (except source/sink helper edges)
        is covered by at least one walk.
        """
        for u, v in self.G.edges():
            if (u, v) in self.G.source_sink_edges:
                continue

            self.solver.add_constraint(
                self.solver.quicksum(
                    self._model_edge_vars[(u, v, i)] for i in range(self.k)
                )
                >= 1,
                name=f"cover_edge_u={u}_v={v}",
            )

    def _encode_objective(self):

        self.solver.set_objective(
            self.solver.quicksum(
                self.discordant_low_vars[(u, v)] + self.discordant_high_vars[(u, v)]
                for (u, v) in self.edge_indexes_basic
            ),
            sense="minimize",
        )

    def _remove_empty_walks(self, solution):
        """
        Removes empty walks from the solution. Empty walks are those without edges: with 0 or 1 nodes, or with
        0 nodes if the weights are on the nodes.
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
        Retrieves the solution, as a dictionary containing the solution walks (key `"walks"`) and their corresponding weights (key `"weights"`),
        and the discordant nodes (key `"discordant_nodes"`), as a dictionary with value 1 for the discordant nodes, and 0 for the other nodes.
        """

        if self._solution is not None:
            return self._remove_empty_walks(self._solution) if remove_empty_walks else self._solution

        self.check_is_solved()

        weights_sol_dict = self.solver.get_values(self.path_weights_vars)

        self.path_weights_sol = [
            round(weights_sol_dict[i]) if self.weight_type == int else float(weights_sol_dict[i])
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
            "_walks_internal": self.get_solution_walks(),
            "walks": self.G_internal.get_condensed_paths(self.get_solution_walks()),
            "weights": self.path_weights_sol,
            "discordant_nodes": self.discordant_nodes_sol,
        }

        return self._remove_empty_walks(self._solution) if remove_empty_walks else self._solution

    def is_valid_solution(self, tolerance=0.001):
        """
        Checks if the solution is valid, i.e. if the discordant nodes are exactly those for which the sum of the weights of the walks going
        through the node is outside the interval above (up to `tolerance`), and if the subsequence constraints are covered.
        """

        if self._solution is None:
            self.get_solution()

        solution_walks = self._solution.get("_walks_internal", self._solution["walks"])
        solution_weights = self._solution["weights"]

        if self.discordant_edges_sol is None:
            discordant_lows = self.solver.get_values(self.discordant_low_vars)
            discordant_highs = self.solver.get_values(self.discordant_high_vars)
            self.discordant_edges_sol = {}
            for (u, v) in self.edge_indexes_basic:
                self.discordant_edges_sol[(u, v)] = int(round(discordant_lows[(u, v)])) + int(round(discordant_highs[(u, v)]))

        solution_discordance_expanded = self.discordant_edges_sol
        solution_walks_of_edges = [
            [(walk[i], walk[i + 1]) for i in range(len(walk) - 1)]
            for walk in solution_walks
        ]

        weight_from_walks = {(u, v): 0 for (u, v) in self.G.edges()}
        for weight, walk in zip(solution_weights, solution_walks_of_edges):
            for e in walk:
                weight_from_walks[e] += weight

        for u, v, data in self.G.edges(data=True):
            if self.flow_attr in data and (u, v) not in self.edges_to_ignore:
                interval_lb = (1 - self.discordance_tolerance) * data[self.flow_attr]
                interval_ub = (1 + self.discordance_tolerance) * data[self.flow_attr]
                inside_interval = interval_lb - tolerance <= weight_from_walks[(u, v)] <= interval_ub + tolerance
                edge_z = int(round(solution_discordance_expanded[(u, v)]))

                if edge_z == 0 and not inside_interval:
                    utils.logger.debug(
                        f"{__name__}: Invalid solution for expanded-graph node item ({u}, {v}): z=0 but "
                        f"weight from walks {weight_from_walks[(u, v)]} is outside "
                        f"[{interval_lb}, {interval_ub}]"
                    )
                    return False
                if edge_z == 1 and inside_interval:
                    utils.logger.debug(
                        f"{__name__}: Invalid solution for expanded-graph node item ({u}, {v}): z=1 but "
                        f"weight from walks {weight_from_walks[(u, v)]} is inside "
                        f"[{interval_lb}, {interval_ub}]"
                    )
                    return False

        # Every subsequence constraint must be covered by a walk of weight at least subsequence_constraints_min_weight
        if not self._verify_subset_constraints_min_weight(solution_walks, solution_weights, self.weight_type, tolerance):
            return False

        if abs(self.get_objective_value() - self.solver.get_objective_value()) > tolerance * self.original_k:
            utils.logger.debug(
                f"{__name__}: Invalid solution: objective value {self.get_objective_value()} != solver objective value {self.solver.get_objective_value()} (tolerance: {tolerance * self.original_k})"
            )
            return False

        return True

    def get_objective_value(self):

        self.check_is_solved()

        if self.discordant_edges_sol is None:
            self.get_solution()

        return sum(self.discordant_edges_sol.values())

    def get_lowerbound_k(self):

        if self._lowerbound_k is not None:
            return self._lowerbound_k

        self._lowerbound_k = self.G.get_width(edges_to_ignore=self.edges_to_ignore)

        return self._lowerbound_k
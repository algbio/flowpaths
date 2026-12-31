import flowpaths.stdigraph as stdigraph
from flowpaths.utils import safetypathcoverscycles
from flowpaths.utils import safeselection
from flowpaths.utils import solverwrapper as sw
from flowpaths.utils import optimizationoptions
from flowpaths.utils import weightproducts
from flowpaths.utils import productflowconservation
from flowpaths.utils import contraction
from flowpaths.utils import walkmultiplicity
from flowpaths.utils import weighttype
import flowpaths.utils as utils
import networkx as nx
import time
import copy
import math
from abc import ABC, abstractmethod
from collections import Counter

class AbstractWalkModelDiGraph(weightproducts.WeightProductMixin, productflowconservation.ProductFlowConservationMixin, ABC):
    # storing some defaults
    optimize_with_safe_sequences = True
    optimize_with_safe_sequences_allow_geq_constraints = True
    optimize_with_safe_sequences_fix_via_bounds = False
    optimize_with_safe_sequences_fix_zero_edges = True
    # TODO: optimize_with_subset_constraints_as_safe_sequences = True
    optimize_with_safety_as_subset_constraints = False
    optimize_with_max_safe_antichain_as_subset_constraints = False
    optimize_with_safety_from_largest_antichain = False
    # How the safe walks fixed to distinct walks are chosen (option safe_lists_selection, see
    # flowpaths/utils/safeselection.py): the default of the model, unless given (MinFlowDecompCycles passes
    # "incompatible_lex" to its kFlowDecompCycles models).
    safe_lists_selection_default = safeselection.ANTICHAIN
    safe_lists_selection_time_limit = safeselection.safe_lists_selection_time_limit
    allow_empty_walks = False
    # For float walk weights, the default minimum weight of a walk covering a subset constraint is this multiple of the
    # solver tolerance (a smaller minimum weight is not enforced by the solvers); for int walk weights it is 1
    subset_constraints_min_weight_tolerance_factor = 100
    # The child classes with walk weights bound them by the maximum edge flow, instead of a looser bound (see _get_walk_weights_ub)
    optimize_with_tight_weight_bounds = True
    # Exact (see _contract_graph and flowpaths/utils/contraction.py): the (M)ILP is built on the unitig contraction of the
    # graph, one variable per unitig (chain) instead of one per edge. None (default): only if the contraction keeps at
    # most `unitig_contraction_max_kept_fraction` of the edges; True: whenever it removes some edge; False: never.
    optimize_with_unitig_contraction = None
    unitig_contraction_max_kept_fraction = 0.99
    # Whether the child class supports the contraction, that is, whether it encodes its edge terms via
    # self.contraction.get_terms() on the edges of self.G_model (the other child classes are always built on self.G)
    supports_contraction = False
    # The attributes of the (M)ILP keyed by edges are built on the model graph self.G_model and stored in
    # `_model_<name>` (keyed by model edges); reading `<name>` gives them keyed by the edges of self.G (a read-only
    # view, many-to-one, with the unitig contraction; the dictionary itself otherwise). See contraction.OriginalEdgeKeyed.
    edge_vars = contraction.OriginalEdgeKeyed()
    edge_vars_sol = contraction.OriginalEdgeKeyed()
    edge_position_vars = contraction.OriginalEdgeKeyed()
    pi_vars = contraction.OriginalEdgeKeyed(terms=True)
    gamma_vars = contraction.OriginalEdgeKeyed(terms=True)
    edge_selected_vars = contraction.OriginalEdgeKeyed()
    edge_used_vars = contraction.OriginalEdgeKeyed()
    edge_errors_vars = contraction.OriginalEdgeKeyed(representative="_edge_error_representative")
    residual_vars = contraction.OriginalEdgeKeyed(representative="_residual_representative")
    squared_residual_vars = contraction.OriginalEdgeKeyed(representative="_residual_representative")
    additional_edges_used_vars = contraction.OriginalEdgeKeyed(representative="_additional_edge_representative")


    @staticmethod
    def get_walk_multiplicity_min_weight(G: nx.DiGraph, flow_attr: str, edges_to_ignore, optimization_options: dict, solver_options: dict) -> float:
        """
        Returns the smallest walk weight assumed when bounding, with float weights, the number of times a walk traverses an edge
        (see `get_walk_multiplicity_bounds`): the optimization option `walk_multiplicity_min_weight` if set, otherwise
        min(1, the smallest positive flow value of an edge not in `edges_to_ignore`). This keeps the bounds of integer
        weights on integer-valued flows, and it does not depend on the scale of fractional flows.
        """
        optimization_options = optimization_options or {}
        min_weight = optimization_options.get("walk_multiplicity_min_weight", None)
        if min_weight is not None:
            if min_weight <= 0:
                utils.logger.error(f"{__name__}: walk_multiplicity_min_weight must be positive, not {min_weight}")
                raise ValueError(f"walk_multiplicity_min_weight must be positive, not {min_weight}")
            return float(min_weight)
        edges_to_ignore = set(edges_to_ignore or [])
        tolerance = (solver_options or {}).get("tolerance", sw.SolverWrapper.tolerance)
        positive_flows = [
            data[flow_attr]
            for u, v, data in G.edges(data=True)
            if flow_attr in data and (u, v) not in edges_to_ignore and data[flow_attr] > tolerance
        ]
        return min(1.0, min(positive_flows)) if positive_flows else 1.0

    @staticmethod
    def get_walk_multiplicity_bounds(bounds: dict, weight_type: type, min_weight: float,
                                     ignored_edges=(), preserve_zero_weight_support=False) -> dict:
        """
        Returns the upper bounds on the number of times a walk traverses each edge, from `bounds`, which hold
        for walks of weight at least 1 (for example, the flow values of the edges in an exact decomposition).

        With integer weights these are returned rounded up (and at least 1). With float weights, a walk of weight w traverses an edge
        at most bound / w times, so the bounds are divided by `min_weight`, the smallest walk weight considered
        (see `get_walk_multiplicity_min_weight`). The edges in `ignored_edges` have no observed flow bounding their
        traversals; they get the support-preserving bound below, and `preserve_zero_weight_support` (subset
        constraints of minimum weight 0) raises every bound to the structural bound of a zero-weight witness walk.
        """
        # Every bound is at least 1, since zero-weight walks can traverse any edge (for example, all walks when all flows 
        # are zero); in exact decompositions, walks of positive weight still cannot use edges of zero flow.
        if weight_type == int or min_weight >= 1:
            result = {edge: max(1, math.ceil(bound)) for edge, bound in bounds.items()}
        else:
            # rounding up by 1e-6 so that, e.g., 0.3 / 0.1 gives 3
            result = {edge: max(1.0, float(int(bound / min_weight + 1e-6))) for edge, bound in bounds.items()}
        if preserve_zero_weight_support:
            # Mark one occurrence of each support edge and erase closed subwalks
            # between marks. At most |E|+1 simple connectors plus a marked
            # occurrence per edge suffice, preserving
            # all subset witnesses even when their witnessing weight may be zero.
            result = {edge: max(value, len(bounds) + 2) for edge, value in result.items()}
        ignored = set(ignored_edges) & set(bounds)
        if ignored:
            AbstractWalkModelDiGraph._bound_ignored_traversals(result, ignored)
        return result

    @staticmethod
    def get_error_model_traversal_limits(G: stdigraph.stDiGraph, critical_values: dict, weight_type: type, min_weight: float,
                                         flow_attr: str, ignored_edges=(), extra: dict = None, upper_values: dict = None,
                                         keep_reachable_limits: bool = None) -> dict:
        """
        Returns the upper bounds on the number of times a walk traverses each edge, for the models that minimize an
        error, satisfied by some optimal solution. See `flowpaths/utils/walkmultiplicity.py` for the proofs, and for
        `extra`.

        `critical_values[e]` is such that a walk of weight at least 1 that is critical at `e` traverses it at most
        `ceil(critical_values[e])` times, and `upper_values[e]` bounds the explained flow of `e` in every optimal
        solution.

        With float weights, both are divided by `min_weight`, the smallest walk weight considered (see
        `get_walk_multiplicity_min_weight`). The walks of smaller weight remain allowed; in order not to restrict them
        more than in the versions up to 0.4.0, no limit is below the one used there (the largest flow value reachable
        from or to the edge, divided by `min_weight`). `keep_reachable_limits=True` does the same for integer weights.
        """
        if weight_type == int:
            scale = lambda value: value
        else:
            # (rounding by 1e-6 so that, e.g., 0.3 / 0.1 gives 3)
            scale = lambda value: value / min(1.0, min_weight) - 1e-6
        limits = walkmultiplicity.traversal_limits(
            G,
            critical={edge: math.ceil(scale(value)) for edge, value in critical_values.items()},
            extra=extra,
            upper={edge: math.floor(scale(value) + 2e-6) for edge, value in (upper_values or {}).items()},
        )
        if keep_reachable_limits is None:
            keep_reachable_limits = weight_type != int
        if keep_reachable_limits:
            reachable = AbstractWalkModelDiGraph.get_walk_multiplicity_bounds(
                G.compute_edge_max_reachable_value(flow_attr=flow_attr),
                weight_type=weight_type, min_weight=min_weight, ignored_edges=ignored_edges)
            limits = {edge: max(limit, reachable[edge]) for edge, limit in limits.items()}
        return limits

    def _set_edge_upper_bounds(self, limits: dict):
        """Sets the bounds on the number of traversals (1 for the edges outside the strongly connected components)."""
        self.edge_upper_bounds = {
            edge: int(limits[edge]) if self.G.is_scc_edge(edge[0], edge[1]) else min(1, int(limits[edge]))
            for edge in self.G.edges()
        }

    def _on_model_graph(self, bounds: dict) -> dict:
        """The upper bounds `bounds` of the edges of `self.G`, on the edges of the model graph (the smallest one of a unitig)."""
        if self.contraction.is_identity:
            return bounds
        return {edge: min(bounds[e] for e in self.contraction.get_unitig_edges(edge)) for edge in self.G_model.edges()}

    def _get_product_limits(self, value_ub: float, critical_flow: dict, upper: dict = None, extra: dict = None,
                            integer: bool = False, family: str = productflowconservation.WEIGHTS_FAMILY) -> tuple:
        """
        Returns `(products, totals)`, keyed by the edges of the model graph: the upper bounds on the products of the
        walks (walk weight x number of traversals of the edge) and on their sum over the walks, satisfied by some
        optimal solution. They are linear in the flow values, unlike the product of the bounds of the two factors. See
        `explained_flow_limits()` in `flowpaths/utils/walkmultiplicity.py`. The bounds on the products are also used for
        the auxiliary products of the product flow conservation (of the product family `family`).
        """
        products, totals = walkmultiplicity.explained_flow_limits(
            self.G, self.k, value_ub, self.edge_upper_bounds, critical_flow, upper=upper, extra=extra)
        if integer:
            products = {edge: math.floor(value + 1e-6) for edge, value in products.items()}
            totals = {edge: math.floor(value + 1e-6) for edge, value in totals.items()}
        products, totals = self._on_model_graph(products), self._on_model_graph(totals)
        self._product_limits_model[family] = products
        return products, totals

    @staticmethod
    def _bound_ignored_traversals(result: dict, ignored: set):
        """
        Sets in `result` the traversal bounds of the edges in `ignored`, from the bounds of the other (observed) edges.

        Mark every observed traversal of a walk and one occurrence of each ignored edge of its support (preserving every
        subset witness). Between successive marks, remove the closed subwalks, which use ignored edges only: each
        remaining segment is a simple path. Two successive traversals of an ignored edge e are then separated by a
        mark (a simple path does not traverse e twice, nor return to a marked occurrence of e), and that mark lies on a
        closed walk through e, so in the strongly connected component S of e. Hence e is traversed at most
        N_S + |I_S| times, with N_S the sum of the observed bounds in S and I_S the ignored edges in S. Since the walk
        is conserved at the endpoints of e, e is also traversed at most as many times as the edges leaving its head
        together, and as the edges entering its tail together: these sums are applied until nothing changes (they
        hold for the same walk as the bounds they use). An edge outside the components is traversed at most once.
        """
        graph = nx.DiGraph(list(result))
        component = {}
        for index, nodes in enumerate(nx.strongly_connected_components(graph)):
            for node in nodes:
                component[node] = index
        in_component = {(u, v): component[u] for (u, v) in result if component[u] == component[v]}
        observed_sum, ignored_count = Counter(), Counter()
        for edge, index in in_component.items():
            if edge in ignored:
                ignored_count[index] += 1
            else:
                observed_sum[index] += math.ceil(result[edge])
        # (the bounds used in the sums: 1 outside the components, as the model sets them)
        bound = {edge: math.ceil(value) if edge in in_component else 1 for edge, value in result.items()}
        for edge in ignored:
            if edge in in_component:
                index = in_component[edge]
                bound[edge] = observed_sum[index] + ignored_count[index]
        changed = True
        while changed:
            changed = False
            for (u, v) in ignored:
                if (u, v) not in in_component:
                    continue
                leaving = sum(bound[v, w] for w in graph.successors(v))
                entering = sum(bound[w, u] for w in graph.predecessors(u))
                tighter = max(1, min(bound[u, v], leaving, entering))
                if tighter < bound[u, v]:
                    bound[u, v] = tighter
                    changed = True
        for edge in ignored:
            result[edge] = bound[edge]

    def __init__(
        self,
        G: stdigraph.stDiGraph,
        k: int,
        max_edge_repetition: int = 1,
        max_edge_repetition_dict: dict = None,
        subset_constraints: list = [],
        subset_constraints_coverage: float = 1,
        subset_constraints_min_weight: float = None,
        optimization_options: dict = None,
        solver_options: dict = {},
        solve_statistics: dict = {},
    ):
        """
        Parameters
        ----------

        - `G: stdigraph.stDiGraph`  

            The directed graph to be used, possibly with cycles. Create it using the [`stDiGraph` class](stdigraph.md).

        - `k: int`
            
            The number of s-t walks to be modeled.

        - `max_edge_repetition: int`, optional

            The maximum number of times an edge can be used in a walk. Defaults to 1.

        - `max_edge_repetition_dict: dict`, optional

                A per-edge upper bound mapping that overrides `max_edge_repetition` on a per-edge basis.
                Keys are edges `(u, v)` from `G.edges()` and values are non-negative integers specifying
                the maximum number of times that edge can be used within a single walk (layer).

                Requirements and behavior:

                - If provided, it must contain an entry for every edge in `G` (missing entries raise `ValueError`).
                - Values should be integers ≥ 0; a value of 0 forbids the edge in any walk.
                - When both `max_edge_repetition` and this dict are provided, the dict takes precedence per edge.
                - These bounds are applied per layer i and are used to set the variable upper bounds and related
                    big-M constants in the model.

        - `subset_constraints: list`, optional
            
            A list of lists, where each list is a *set* of edges (not necessarily contiguous). Defaults to an empty list.

            Each set of edges must appear in at least one solution path; if you also pass `subset_constraints_coverage`, 
            then each set of edges must appear in at least `subset_constraints_coverage` fraction of some solution walk, see below.

        - `subset_constraints_coverage: float`, optional
            
            Coverage fraction of the subset constraints that must be covered by some solution walk, in terms of number of edges. 

            - Defaults to 1 (meaning that 100% of the edges of the constraint need to be covered by some solution walk).

        - `subset_constraints_min_weight: float`, optional

            The minimum weight of a solution walk covering a subset constraint, so that zero-weight walks cannot cover subset constraints. 
            Defaults to `None`, meaning 1 for integer walk weights, and `subset_constraints_min_weight_tolerance_factor` (100) times the 
            solver tolerance (that is, 1e-4 with the default tolerance) for float walk weights. A smaller value would not be enforced by the solvers.
            The child classes with walk weights enforce it via `_encode_subset_constraints_min_weight()`.
                
        - `optimization_options: dict`, optional 
            
            Dictionary of optimization options. Defaults to `None`, in which case the default values are used. See the [available optimizations](solver-options-optimizations.md). 
            If you pass any safety optimizations, you must also pass the dict entry `"trusted_edges_for_safety"` (see below). 
            If a child class has already solved the problem and has the solution paths, it can pass them via the dict entry `"external_solution_paths"` to skip the solver creation and encoding of paths (see below).
            
            - `"trusted_edges_for_safety": set`
        
                Set of trusted edges for safety. Defaults to `None`.

                !!! warning "Global optimality"
                    In order for the optimizations to still guarantee a global optimum, you must guarantee that:

                    1. The solution is made up of source-to-sink walks, and
                    2. Every edge in `trusted_edges_for_safety` appears in some solution walk, for all solutions. This naturally holds for several problems, for example [Minimum Flow Decomposition](minimum-flow-decomposition-cycles.md) or [k-Minimum Path Error](k-min-path-error-cycles.md) where in fact, under default settings, **all** edges appear in all solutions.

        - `solver_options: dict`, optional
            
            Dictionary of solver options. Defaults to `{}`, in which case the default values are used. 
            See the [available solver options](solver-options-optimizations.md).

        - `solve_statistics: dict`, optional
            
            Dictionary to store solve statistics. Defaults to `{}`.


        Raises
        ----------

        - ValueError: If `trusted_edges_for_safety` is not provided when optimizing with `optimize_with_safe_sequences`.
        - ValueError: If `max_edge_repetition_dict` is provided but is missing any edge in `G`.
        """

        self.G = G
        if G.number_of_edges() == 0:
            utils.logger.error(f"{__name__}: The input graph G has no edges. Please provide a graph with at least one edge.")
            raise ValueError(f"The input graph G has no edges. Please provide a graph with at least one edge.")
        self.id = self.G.id
        self.k = k
        if k <= 0:
            utils.logger.error(f"{__name__}: k must be positive, got {k}.")
            raise ValueError(f"k must be positive, got {k}.")
        if max_edge_repetition_dict is None:
            self.edge_upper_bounds = {edge: max_edge_repetition for edge in self.G.edges()}
        else:
            self.edge_upper_bounds = dict(max_edge_repetition_dict)
            for edge in self.G.edges():
                if edge not in self.edge_upper_bounds:
                    utils.logger.critical(f"{__name__}: Missing max_edge_repetition in max_edge_repetition_dict for edge {edge}")
                    raise ValueError(f"Missing max_edge_repetition for edge {edge}")
        # We set to 1 in edge_upper_bounds if the edge is not inside an SCC of self.G,
        # because these edges cannot be traversed more than 1 times by any walk
        for edge in self.G.edges():
            value = self.edge_upper_bounds[edge]
            if not math.isfinite(value) or value < 0 or int(value) != value:
                raise ValueError("Edge repetition bounds must be finite non-negative integers")
            self.edge_upper_bounds[edge] = int(value)
            if not self.G.is_scc_edge(edge[0], edge[1]):
                self.edge_upper_bounds[edge] = min(1, self.edge_upper_bounds[edge])

        self.subset_constraints = copy.deepcopy(subset_constraints)
        if self.subset_constraints is not None:
            self._check_valid_subset_constraints()
        # The number of subset constraints given as input (safe lists can be appended to self.subset_constraints,
        # see optimize_with_safety_as_subset_constraints)
        self.num_input_subset_constraints = len(self.subset_constraints)

        self.subset_constraints_coverage = subset_constraints_coverage
        if len(subset_constraints) > 0:
            if self.subset_constraints_coverage <= 0 or self.subset_constraints_coverage > 1:
                utils.logger.error(f"{__name__}: subset_constraints_coverage must be in the range (0, 1]")
                raise ValueError("subset_constraints_coverage must be in the range (0, 1]")

        self.subset_constraints_min_weight = subset_constraints_min_weight
        if self.subset_constraints_min_weight is not None and self.subset_constraints_min_weight < 0:
            utils.logger.error(f"{__name__}: subset_constraints_min_weight must be non-negative, not {self.subset_constraints_min_weight}")
            raise ValueError(f"subset_constraints_min_weight must be non-negative, not {self.subset_constraints_min_weight}")

        self.solve_statistics = solve_statistics if solve_statistics is not None else {}
        self.solve_statistics["optimizations_applied"] = set()
        self._model_edge_vars = {}
        self._model_edge_vars_sol = {}
        # The products weight * edge_vars encoded with _encode_weight_product() (see flowpaths/utils/weightproducts.py)
        self._init_weight_products()
        # {product family: {model edge: upper bound on its products}}, see _get_product_limits()
        self._product_limits_model = {}
        self.subset_vars = {}

        self.solver_options = solver_options
        if self.solver_options is None:
            self.solver_options = {}
        self.threads = self.solver_options.get("threads", sw.SolverWrapper.threads)

        self.edges_set_to_zero = {}
        self.edges_set_to_one = {}

        # optimizations
        optimization_options = optimizationoptions.process_optimization_options(optimization_options, caller=type(self).__name__)
        self.optimize_with_safe_sequences = optimization_options.get("optimize_with_safe_sequences", AbstractWalkModelDiGraph.optimize_with_safe_sequences)
        self.trusted_edges_for_safety = optimization_options.get("trusted_edges_for_safety", None)
        self.allow_empty_walks = optimization_options.get("allow_empty_walks", AbstractWalkModelDiGraph.allow_empty_walks)
        self.optimize_with_safety_as_subset_constraints = optimization_options.get("optimize_with_safety_as_subset_constraints", AbstractWalkModelDiGraph.optimize_with_safety_as_subset_constraints)
        self.optimize_with_max_safe_antichain_as_subset_constraints = optimization_options.get("optimize_with_max_safe_antichain_as_subset_constraints", AbstractWalkModelDiGraph.optimize_with_max_safe_antichain_as_subset_constraints)
        self.optimize_with_safety_from_largest_antichain = optimization_options.get(
            "optimize_with_safety_from_largest_antichain",
            AbstractWalkModelDiGraph.optimize_with_safety_from_largest_antichain,
        )
        # safe_lists_selection ("largest_antichain" is the same as optimize_with_safety_from_largest_antichain)
        self.safe_lists_selection, self.solve_statistics["safe_lists_selection"] = safeselection.resolve_method(
            optimization_options, type(self).safe_lists_selection_default, type(self).__name__)
        self.optimize_with_safety_from_largest_antichain = self.safe_lists_selection == safeselection.LARGEST_ANTICHAIN
        self.safe_lists_selection_time_limit = optimization_options.get("safe_lists_selection_time_limit", AbstractWalkModelDiGraph.safe_lists_selection_time_limit)
        self.optimize_with_safe_sequences_allow_geq_constraints = optimization_options.get("optimize_with_safe_sequences_allow_geq_constraints", AbstractWalkModelDiGraph.optimize_with_safe_sequences_allow_geq_constraints)
        self.optimize_with_safe_sequences_fix_via_bounds = optimization_options.get("optimize_with_safe_sequences_fix_via_bounds", AbstractWalkModelDiGraph.optimize_with_safe_sequences_fix_via_bounds)
        self.optimize_with_safe_sequences_fix_zero_edges = optimization_options.get(
            "optimize_with_safe_sequences_fix_zero_edges",
            AbstractWalkModelDiGraph.optimize_with_safe_sequences_fix_zero_edges,
        )
        self.optimize_with_tight_weight_bounds = optimization_options.get("optimize_with_tight_weight_bounds", AbstractWalkModelDiGraph.optimize_with_tight_weight_bounds)
        # optimize_with_product_flow_conservation (None: the default rule of the model) and product_flow_conservation_families
        # (see flowpaths/utils/productflowconservation.py)
        self._init_product_flow_conservation_options(optimization_options)
        self.optimize_with_unitig_contraction = optimization_options.get("optimize_with_unitig_contraction", type(self).optimize_with_unitig_contraction)
        self._unitig_contraction_given = "optimize_with_unitig_contraction" in optimization_options

        # The graph on which the (M)ILP is built (the model graph): G itself, or its contraction,
        # which is computed in create_solver_and_walks(). See _contract_graph().
        self.contraction = contraction.GraphContraction.identity(self.G)
        self.G_model = self.G
        self.edge_upper_bounds_model = self.edge_upper_bounds

        self._is_solved = False
        self._has_incumbent_solution = False
        self._incumbent_objective_value = None
        self._incumbent_edge_vars_sol = None

        if not hasattr(self, "solve_time_start") or self.solve_time_start is None:
            self.solve_time_start = time.perf_counter()

    def create_solver_and_walks(self):
        """
        Creates a solver instance and encodes the walks in the graph.

        This method initializes the solver with the specified parameters and encodes the walks
        by creating variables for edges and subsets to cover.

        !!! warning "Call this method before encoding other variables and constraints."
        
            Always call this method before encoding other variables and constraints on the walks.

        """
        # (with the objective cutoff of NumPathsOptimization, for the models that support it)
        self.solver = sw.SolverWrapper(**sw.objective_cutoff_solver_options(self))

        # The (M)ILP is built on the model graph self.G_model, which is G or its contraction
        self._contract_graph()

        self._encode_walks()
        
        start_time = time.perf_counter()
        self._apply_safety_optimizations()
        utils.logger.debug(f"{__name__}: Applied safety optimizations in {time.perf_counter() - start_time} seconds.")
        self.solve_statistics["safe_sequences_time"] = time.perf_counter() - start_time

        self._encode_subset_constraints()

        self.solve_statistics["graph_width"] = self.G.get_width()
        self.solve_statistics["edge_number"] = self.G.number_of_edges()
        self.solve_statistics["node_number"] = self.G.number_of_nodes()

    def _contract_graph(self):
        """
        The option `optimize_with_unitig_contraction` (exact): computes the contraction `self.contraction` of `self.G`
        (see `flowpaths/utils/contraction.py`), and the model graph `self.G_model = self.contraction.graph`, on which
        the (M)ILP is built (the unitig contraction if the child class supports it, under the same conditions as in
        AbstractPathModelDAG; otherwise the identity, and the (M)ILP is the same as without contraction). It then maps
        to the model graph the upper bounds on the edge multiplicities, the trusted edges, and the subset constraints.
        The decision is in `solve_statistics["unitig_contraction"]`.

        Every edge of the model graph stands for a path of `self.G` (`self.contraction.get_expansion()`), and every
        walk uses all the edges of a unitig the same number of times. The child classes encode on each edge of the
        model graph the terms of the edges `self.contraction.get_terms()` of `self.G`.
        """
        start_time = time.perf_counter()
        statistics = None
        if self.supports_contraction:
            self.contraction, statistics = contraction.contract_if_useful(
                self.G, self.optimize_with_unitig_contraction, self._unitig_contraction_given,
                type(self).unitig_contraction_max_kept_fraction)
            if not self.contraction.is_identity:
                self.solve_statistics["optimizations_applied"].add("optimize_with_unitig_contraction")
        else:
            self.contraction = contraction.GraphContraction.identity(self.G)
        self.G_model = self.contraction.graph

        # The upper bound on the multiplicity of an edge of the model graph is the smallest one of the edges of its unitig
        self.edge_upper_bounds_model = self._on_model_graph(self.edge_upper_bounds)

        # The trusted edges and the subset constraints, on the model graph
        self._trusted_edges_for_safety_model = self.contraction.map_trusted_edges(self.trusted_edges_for_safety)
        # For every subset constraint given as input, the list of triples (model edge, number of distinct edges of the
        # constraint in the model edge, their total length); see _get_subset_constraint_terms()
        self._subset_constraints_model = [
            self.contraction.map_edge_multiset(list(dict.fromkeys(constraint))) for constraint in self.subset_constraints
        ]

        if statistics is not None:
            statistics["time"] = time.perf_counter() - start_time
            self.solve_statistics["unitig_contraction"] = statistics
            if not self.contraction.is_identity:
                utils.logger.debug(f"{__name__}: unitig contraction from {self.G.number_of_edges()} to {self.G_model.number_of_edges()} edges.")

    def _get_subset_constraint_terms(self, j: int) -> tuple:
        """
        Returns the pair `(terms, required)` for the subset constraint `j`, where `terms` is a list of pairs
        `(model edge, coefficient)`, such that walk `i` covers the subset constraint (with the required coverage)
        if and only if `sum(coefficient * edge_used_vars[(u, v, i)]) >= required`.

        For the constraints given as input, the coefficient of a model edge is the number of distinct edges of the
        constraint that it contains. The safe lists added as subset constraints (with
        `optimize_with_safety_as_subset_constraints` or `optimize_with_max_safe_antichain_as_subset_constraints`)
        are lists of edges of the model graph.
        """
        if j < self.num_input_subset_constraints:
            terms = [(edge, count) for (edge, count, _) in self._subset_constraints_model[j]]
        else:
            terms = [(edge, 1) for edge in dict.fromkeys(self.subset_constraints[j])]
        required = sum(count for (_, count) in terms) * self.solver.number(self.subset_constraints_coverage)
        return terms, required

    def _encode_walks(self):

        # Encodes the paths in the graph by creating variables for edges and subsets to cover.

        # This method initializes the edge and subset variables for the solver and adds constraints
        # to ensure the paths are valid according to the given subset constraints and safe lists.

        self.edge_indexes = [
            (u, v, i) for i in range(self.k) for (u, v) in self.G_model.edges()
        ]
        self.solve_statistics["edge_variables_total"] = len(self.edge_indexes)

        self.path_indexes = [(i) for i in range(self.k)]
        self.vertex_indexes = [
            (v, i) for i in range(self.k) for v in self.G_model.nodes()
        ]

        ################################
        #                              #
        #       Encoding walks         #
        #                              #
        ################################

        # We follow https://arxiv.org/abs/2209.00042

        # Basic

        utils.logger.debug(f"{__name__}: Encoding walks for graph id = {utils.fpid(self.G_model)} with k = {self.k}")

        # Build per-index UBs for edge variables using self.edge_upper_bounds_model[(u,v)] repeated across layers
        edge_ubs = [self.edge_upper_bounds_model[(u, v)] if self.solver.external_solver == "cpsat" else float(self.edge_upper_bounds_model[(u, v)]) for (u, v, i) in self.edge_indexes]
        self._model_edge_vars = self.solver.add_variables(self.edge_indexes, name_prefix="edge", lb=0, ub=edge_ubs, var_type="integer")

        # Note that x[(u,v,i)] can take values bigger than 1 if using the edge (u,v) more times, but by our construction the self.G_model.source is
        # also a source of the graph, so the walk cannot come back to self.G_model.source.
        for i in range(self.k):
            if not self.allow_empty_walks:
                self.solver.add_constraint(
                    self.solver.quicksum(
                        self._model_edge_vars[(self.G_model.source, v, i)]
                        for v in self.G_model.successors(self.G_model.source)
                    )
                    == 1,
                    name=f"17a_i={i}",
                )
            else:
                self.solver.add_constraint(
                    self.solver.quicksum(
                        self._model_edge_vars[(self.G_model.source, v, i)]
                        for v in self.G_model.successors(self.G_model.source)
                    )
                    <= 1,
                    name=f"17a_i={i}",
                )

        for i in range(self.k):
            for v in self.G_model.nodes:  # find all edges u->v->w for v in V\{s,t}
                if v == self.G_model.source or v == self.G_model.sink:
                    continue
                self.solver.add_constraint(
                    self.solver.quicksum(self._model_edge_vars[(u, v, i)] for u in self.G_model.predecessors(v))
                    - self.solver.quicksum(self._model_edge_vars[(v, w, i)] for w in self.G_model.successors(v))
                    == 0,
                    f"17b_v={v}_i={i}",
                )

        # Constraints to make sure the entire walk is strongly connected
        # Every vertex gets a distance d[v,i]
        self.distance_vars = self.solver.add_variables(self.vertex_indexes, name_prefix="distance", lb=0, ub=self.G_model.number_of_nodes(), var_type="integer")
        self._model_edge_selected_vars = self.solver.add_variables(self.edge_indexes, name_prefix="selected_edge", lb=0, ub=1, var_type="binary")

        # Edge selected constraints

        # 19a: If y[(u,v,i)] = 1, then x[(u,v,i)] >= 1
        # Equivalently, y[(u,v,i)] cannot be 1 without x[(u,v,i)] being at least 1
        for i in range(self.k):
            for (u,v) in self.G_model.edges:
                self.solver.add_constraint(
                    self._model_edge_vars[(u, v, i)] >= self._model_edge_selected_vars[(u, v, i)],
                    name=f"21_edge_selected_u={u}_v={v}_i={i}",
                )

        # 19b: If a vertex is selected, then exactly one in-coming edge is selected
        for i in range(self.k):
            for v in self.G_model.nodes:
                if v == self.G_model.source:
                    continue
                incoming_flow_v     = self.solver.quicksum( self._model_edge_vars[(u, v, i)]          for u in self.G_model.predecessors(v) )
                incoming_selected_v = self.solver.quicksum( self._model_edge_selected_vars[(u, v, i)] for u in self.G_model.predecessors(v) )

                # If at least one x[(u,v,i)] is 1, then at least one y[(u,v,i)] is 1
                # Big-M uses per-edge upper bounds for incoming edges to v
                M_v = sum(self.edge_upper_bounds_model[(u, v)] for u in self.G_model.predecessors(v))
                self.solver.add_constraint(
                    incoming_flow_v <= M_v * incoming_selected_v,
                    name=f"22a_vertex_selected_v={v}_i={i}",
                )
                # At most one y[(u,v,i)] = 1
                self.solver.add_constraint(
                    incoming_selected_v <= 1,
                    name=f"22b_vertex_selected_v={v}_i={i}",
                )

        # 18a: d[s,1] = 1
        for i in range(self.k):
            self.solver.add_constraint(
                self.distance_vars[(self.G_model.source, i)] == 1,
                name=f"18a_i={i}",
            )
        # 19c: The distance strictly increases along selected edges
        M = self.G_model.number_of_nodes() + 1
        for i in range(self.k):
            for (u,v) in self.G_model.edges:
                # If edge is selected, distance must increase by at least 1 (or exactly 1, but exact equality not needed)
                # Otherwise, we don't impose anything, which is why we use big M
                self.solver.add_constraint(
                    self.distance_vars[(v, i)] >= self.distance_vars[(u, i)] + 1 - M * (1 - self._model_edge_selected_vars[(u, v, i)]),
                    name=f"19c_distance_order_u={u}_v={v}_i={i}",
                )

    def _encode_subset_constraints(self):

        #################################
        #                               #
        # Encoding subset constraints   #
        #                               #
        #################################

        # Example of a subset constraint: R=[ [(1,3),(3,5)], [(0,1)] ], means that we have 2 subsets to cover, the first one is {(1,3),(3,5)}, the second set is just a single edge {(0,1)}

        if len(self.subset_constraints) == 0:
            return
        else:
            utils.logger.debug(f"{__name__}: Encoding subset constraints for graph id = {utils.fpid(self.G_model)} with k = {self.k}")

        self.subset_indexes = [ (i, j) for i in range(self.k) for j in range(len(self.subset_constraints)) ]

        self.subset_vars = self.solver.add_variables(
            self.subset_indexes, name_prefix="r", lb=0, ub=1, var_type="binary")

        # Model z[(u,v,i)] = min(1, x[(u,v,i)]) with a binary aux var and per-edge UB:
        #   z <= x
        #   x <= U_e * z, where U_e is the per-edge upper bound
        self._model_edge_used_vars = self.solver.add_variables(
            self.edge_indexes, name_prefix="used_edge", lb=0, ub=1, var_type="binary"
        )
        for i in range(self.k):
            for (u, v) in self.G_model.edges:
                # z_ei <= x_ei
                self.solver.add_constraint(
                    self._model_edge_used_vars[(u, v, i)] <= self._model_edge_vars[(u, v, i)],
                    name=f"min1_le_x_u={u}_v={v}_i={i}",
                )
                # x_ei <= U * z_ei
                self.solver.add_constraint(
                    self._model_edge_vars[(u, v, i)] <= self.edge_upper_bounds_model[(u, v)] * self._model_edge_used_vars[(u, v, i)],
                    name=f"x_le_Ue_min1_u={u}_v={v}_i={i}",
                )

        # For every constraint, its (model) edges with their coefficients, and the required coverage
        # (the number of distinct edges of the constraint, times the coverage fraction); see _get_subset_constraint_terms()
        constraints_terms = [self._get_subset_constraint_terms(j) for j in range(len(self.subset_constraints))]
        for i in range(self.k):
            for j, (terms, required) in enumerate(constraints_terms):
                self.solver.add_constraint(
                    self.solver.quicksum(self._model_edge_used_vars[(u, v, i)] * coefficient if coefficient != 1 else self._model_edge_used_vars[(u, v, i)] for ((u, v), coefficient) in terms)
                    >= required
                    * self.subset_vars[(i, j)],
                    name=f"7a_i={i}_j={j}",
                )
        for j in range(len(self.subset_constraints)):
            self.solver.add_constraint(
                self.solver.quicksum(self.subset_vars[(i, j)] for i in range(self.k)) >= 1,
                name=f"7b_j={j}",
            )

    def _get_subset_constraints_min_weight(self, weight_type: type) -> float:
        """
        Returns the minimum weight of a solution walk covering a subset constraint: `subset_constraints_min_weight`, if set, 
        otherwise 1 if `weight_type` is `int`, and `subset_constraints_min_weight_tolerance_factor` times the solver tolerance 
        if `weight_type` is `float`.
        """
        if self.subset_constraints_min_weight is not None:
            return self.subset_constraints_min_weight
        if weight_type == int:
            return 1
        return AbstractWalkModelDiGraph.subset_constraints_min_weight_tolerance_factor * self.solver_options.get("tolerance", sw.SolverWrapper.tolerance)

    def _get_walk_weights_ub(self, max_flow_value: float, weight_type: type, default_ub: float, margin: float = 0) -> float:
        """
        Returns the upper bound on the walk weights used by the child classes with walk weights (the products of an edge 
        variable and a walk weight are bounded by this times the multiplicity bound of the edge).

        If `optimize_with_tight_weight_bounds` is `False`, this is `max(default_ub, m)` (`default_ub` is the child class' own
        bound, e.g. k times the maximum edge flow; `m` as below), rounded up for int weights. Otherwise, it is
        `max(max_flow_value, m) + margin`, rounded up for int weights, where `max_flow_value`
        is the maximum flow value of an edge that is not ignored, and `m` is the minimum weight of a walk covering a subset 
        constraint (see `_get_subset_constraints_min_weight`), if there are subset constraints.

        This is exact for the models where lowering the weight of a walk whose weight exceeds `max_flow_value` does not
        make the solution worse: every edge of such a walk is over-explained (its explained flow is at least the number
        of times the walk uses it, times the walk weight), and it stays so if the walk weight is lowered to `max(max_flow_value, m)`. 
        This holds for kFlowDecompCycles (every walk using an edge that is not ignored has weight at most its flow), 
        kLeastAbsErrorsCycles (lowering the weight strictly decreases the errors, so every optimal solution satisfies the bound), 
        and for kMinPathErrorCycles and kMinDiscordantNodesCycles (the errors do not increase, so some optimal solution satisfies the bound).
        The walks do not change, so this is compatible with the safety optimizations.
        `margin` is for models that need to lower the weights to a value in a slightly larger interval.
        """
        if not self.optimize_with_tight_weight_bounds:
            required = self._get_subset_constraints_min_weight(weight_type) if self.num_input_subset_constraints else 0
            bound = max(default_ub, required)
            return math.ceil(bound) if weight_type is int else bound

        # max_flow_value is -inf if all edges are ignored
        weights_ub = max(0, max_flow_value)
        if self.num_input_subset_constraints > 0:
            weights_ub = max(weights_ub, self._get_subset_constraints_min_weight(weight_type))
        weights_ub += margin
        if weight_type == int:
            weights_ub = math.ceil(weights_ub - 1e-9)
        self.solve_statistics["optimizations_applied"].add("optimize_with_tight_weight_bounds")
        return weights_ub

    def _encode_subset_constraints_min_weight(self, weight_type: type, path_weights_vars: dict):
        """
        Encodes that a solution walk covering a subset constraint has weight at least 
        `_get_subset_constraints_min_weight(weight_type)`, so that zero-weight walks cannot cover subset constraints. 
        For every walk `i` and every subset constraint `j` given as input, it adds

            path_weights_vars[i] >= min_weight * subset_vars[(i, j)]

        Child classes with walk weights must call this method after creating their walk weight variables.
        """
        if len(self.subset_vars) == 0:
            return

        min_weight = self._get_subset_constraints_min_weight(weight_type)
        for i in range(self.k):
            for j in range(self.num_input_subset_constraints):
                self.solver.add_constraint(
                    path_weights_vars[i] >= min_weight * self.subset_vars[(i, j)],
                    name=f"7c_min_weight_i={i}_j={j}",
                )

    def _verify_subset_constraints_min_weight(self, walks: list, weights: list, weight_type: type, tolerance: float = 0.001) -> bool:
        """
        Checks that every subset constraint given as input is covered (with the required coverage) by some solution walk
        of weight at least `_get_subset_constraints_min_weight(weight_type)`, up to a relative `tolerance` and the solver tolerance.

        `walks` are lists of nodes of `self.G` (without the global source and sink), and `weights` are their weights.
        """
        min_weight = self._get_subset_constraints_min_weight(weight_type)
        solver_tolerance = self.solver_options.get("tolerance", sw.SolverWrapper.tolerance)
        walks_edges = [set(zip(walk[:-1], walk[1:])) for walk in walks]

        for constraint in self.subset_constraints[:self.num_input_subset_constraints]:
            constraint_as_set = set(constraint)
            required_edges = len(constraint_as_set) * self.subset_constraints_coverage
            if not any(
                weight >= min_weight * (1 - tolerance) - solver_tolerance
                and len(constraint_as_set & walk_edges) >= required_edges - tolerance
                for walk_edges, weight in zip(walks_edges, weights)
            ):
                utils.logger.error(f"{__name__}: The subset constraint {constraint} is not covered by a solution walk of weight at least {min_weight}.")
                return False

        return True

    def _apply_safety_optimizations(self):

        self.safe_lists = []

        if self.optimize_with_safe_sequences:
            self.solve_statistics["optimizations_applied"].add("optimize_with_safe_sequences")
        if self.optimize_with_safety_as_subset_constraints:
            self.solve_statistics["optimizations_applied"].add("optimize_with_safety_as_subset_constraints")
        if self.optimize_with_max_safe_antichain_as_subset_constraints:
            self.solve_statistics["optimizations_applied"].add("optimize_with_max_safe_antichain_as_subset_constraints")
        if self.optimize_with_safety_from_largest_antichain:
            self.solve_statistics["optimizations_applied"].add("optimize_with_safety_from_largest_antichain")

        if self.optimize_with_safe_sequences or self.optimize_with_safety_as_subset_constraints or self.optimize_with_max_safe_antichain_as_subset_constraints:
            # The safe lists are computed on the model graph self.G_model (which is self.G, or its contraction),
            # from the trusted edges mapped to it (see _contract_graph())
            self.safe_lists += safetypathcoverscycles.maximal_safe_sequences_via_dominators(
                G=self.G_model,
                X=self._trusted_edges_for_safety_model,
            )

        if self.safe_lists is None:
            return

        # In this case, we use all maximal safe sequences as subset constraints
        if self.optimize_with_safety_as_subset_constraints:
            self.subset_constraints += self.safe_lists
            return
        
        self.walks_to_fix = self._get_walks_to_fix_from_safe_lists()
        self.solve_statistics["edge_variables=1"] = 0
        self.solve_statistics["edge_variables>=1"] = 0
        self.solve_statistics["edge_variables=0"] = 0

        # Optionally fix clearly incompatible edges to zero using reachability w.r.t. each safe walk
        if self.optimize_with_safe_sequences_fix_zero_edges:
            self._apply_safety_optimizations_fix_zero_edges()

        # In this case, we use only the maximum antichain of maximal safe sequences as subset constraints
        if self.optimize_with_max_safe_antichain_as_subset_constraints:
            self.subset_constraints += self.walks_to_fix
            return

        # Otherwise, we fix variables using the walks to fix
        if self.optimize_with_safe_sequences:
            self.solve_statistics["optimizations_applied"].add("optimize_with_safe_lists")
            # Iterate over walks to fix (up to k layers) and enforce per-edge multiplicity
            for i in range(min(len(self.walks_to_fix), self.k)):
                walk = self.walks_to_fix[i]
                if not walk:
                    continue

                # Count multiplicities of each edge in this safe walk
                edge_multiplicities = Counter(walk)  # keys are (u,v), values are number of occurrences

                for (u, v), m in edge_multiplicities.items():
                    if self.G_model.is_scc_edge(u, v):
                        # Inside an SCC we allow multiple traversals; enforce lower bound = m
                        if self.optimize_with_safe_sequences_allow_geq_constraints:
                            if self.optimize_with_safe_sequences_fix_via_bounds:
                                # Tighten variable lower bound directly
                                self.solver.queue_set_var_lower_bound(self._model_edge_vars[(u, v, i)], m)
                            else:
                                # Add inequality constraint x >= m
                                self.solver.add_constraint(
                                    self._model_edge_vars[(u, v, i)] >= m,
                                    name=f"safe_list_u={u}_v={v}_i={i}_geq{m}",
                                )
                            self.solve_statistics["edge_variables>=1"] += 1
                        # If allow_geq_constraints is False, fall through without enforcing (original logic only acted when True)
                    else:
                        # Edge not in SCC: x == 1 either via direct fix (bounds) or equality constraint
                        if m != 1:
                            utils.logger.critical(f"{__name__}: Unexpected multiplicity {m} != 1 for non-SCC edge ({u},{v})")
                            raise ValueError(f"Unexpected multiplicity {m} != 1 for non-SCC edge ({u},{v})")
                        if self.optimize_with_safe_sequences_fix_via_bounds:
                            # Since UB=1, fixing is safe and sets both LB & UB to m
                            self.solver.queue_fix_variable(self._model_edge_vars[(u, v, i)], 1)
                        else:
                            self.solver.add_constraint(
                                self._model_edge_vars[(u, v, i)] == 1,
                                name=f"safe_list_u={u}_v={v}_i={i}_eq{m}",
                            )
                        self.edges_set_to_one[(u, v, i)] = True
                        self.solve_statistics["edge_variables=1"] += 1

    def _apply_safety_optimizations_fix_zero_edges(self):
        """
        Prune layer-edge variables to zero using safe-walk reachability while
        preserving edges that can be part of the walk or its connectors.

        For each walk i in `walks_to_fix` we build a protection set of edges that
        must not be fixed to 0 for layer i:

        1) Protect all edges that appear in the walk itself.
        2) Whole-walk reachability: let first_node be the first node of the walk
                and last_node the last node. Protect any edge (u,v) such that
                    - u is reachable (forward) from last_node, OR
                    - v can reach (backward) first_node.
        3) Gap-bridging between consecutive edges: for every pair of consecutive, let
                    - current_last  = end node of the first edge, and
                    - current_start = start node of the next edge.
                Protect any edge (u,v) such that
                    - u is reachable (forward) from current_last, AND
                    - v can reach (backward) current_start.

        All remaining edges (u,v) not in the protection set are fixed to 0 in
        layer i.

        Notes:
        - Requires `self.walks_to_fix` already computed and `self._model_edge_vars` created.
        """
        if not hasattr(self, "walks_to_fix") or self.walks_to_fix is None:
            return

        self.solve_statistics["optimizations_applied"].add("optimize_with_safe_sequences_fix_zero_edges")

        fixed_zero_count = 0
        # Ensure we don't go beyond k layers
        for i in range(min(len(self.walks_to_fix), self.k)):
            walk = self.walks_to_fix[i]
            if not walk:
                continue

            # Build the set of edges that should NOT be fixed to 0 for this layer i
            # Start by protecting all edges in the walk itself
            protected_edges = set((u, v) for (u, v) in walk if self.G_model.has_edge(u, v))

            # Also protect edges that are reachable from the last node of the walk
            # or that can reach the first node of the walk
            first_node = walk[0][0]
            last_node = walk[-1][1]
            for (u, v) in self.G_model.edges:
                if (u in self.G_model.nodes_reachable(last_node)) or (v in self.G_model.nodes_reaching(first_node)):
                    protected_edges.add((u, v))

            # Collect pairs of non-contiguous consecutive edges (gaps)
            gap_pairs = []
            for idx in range(len(walk) - 1):
                end_prev = walk[idx][1]
                start_next = walk[idx + 1][0]
                # We consider all consecutive edges as gap pairs, because there could be a cycle
                # formed between them (this is not the case in DAGs)
                if True or end_prev != start_next:
                    gap_pairs.append((end_prev, start_next))

            # For each gap, add edges that can lie on some path bridging the gap
            for (current_last, current_start) in gap_pairs:
                for (u, v) in self.G_model.edges:
                    if (u in self.G_model.nodes_reachable(current_last)) and (v in self.G_model.nodes_reaching(current_start)):
                    # if (u in reachable_from_last) and (v in can_reach_start):
                        protected_edges.add((u, v))

            # Now fix every other edge to 0 for this layer i
            for (u, v) in self.G_model.edges:
                if (u, v) in protected_edges:
                    continue
                # Queue zero-fix for batch bounds update
                # self.solver.queue_fix_variable(self._model_edge_vars[(u, v, i)], int(0))
                self.solver.add_constraint(
                    self._model_edge_vars[(u, v, i)] == 0,
                    name=f"i={i}_u={u}_v={v}_fix0",
                )
                self.edges_set_to_zero[(u, v, i)] = True
                fixed_zero_count += 1

        # Accumulate into solve statistics
        self.solve_statistics["edge_variables=0"] = self.solve_statistics.get("edge_variables=0", 0) + fixed_zero_count
        utils.logger.debug(f"{__name__}: Fixed {fixed_zero_count} edge variables to 0 via reachability pruning.")

    def _get_walks_to_fix_from_safe_lists(self) -> list:
     
        # Returns the walks to fix based on the safe lists.
        # The method finds the longest safe list for each edge and returns the walks to fix based on the longest safe list.

        # If already computed before, return the cached version
        if hasattr(self, "walks_to_fix") and self.walks_to_fix is not None:
            utils.logger.debug(f"{__name__}: Returning cached walks_to_fix with {len(self.walks_to_fix)} walks.")
            return self.walks_to_fix

        # If we have no safe lists, we return an empty list
        if self.safe_lists is None or len(self.safe_lists) == 0:
            self.walks_to_fix = []
            utils.logger.debug(f"{__name__}: No safe lists available; caching empty walks_to_fix.")
            return self.walks_to_fix

        exact = self.safe_lists_selection in safeselection.EXACT_METHODS
        large_constant = 0
        # the exact selections maximizing the number of lists first start from the antichain with the most lists
        if self.optimize_with_safety_from_largest_antichain or (exact and self.safe_lists_selection != safeselection.INCOMPATIBLE_WEIGHT):
            large_constant = self.G.number_of_edges() * self.G.number_of_edges()

        # The length of a safe list is its number of edges of self.G: with contraction, an edge of the model graph
        # stands for the edges of its expansion. So the safe lists are chosen as without contraction.
        sequence_lengths = None
        if not self.contraction.is_identity:
            sequence_lengths = [sum(len(self.contraction.get_expansion(edge)) for edge in safe_list) for safe_list in self.safe_lists]

        walks_to_fix = self.G_model.get_longest_incompatible_sequences_with_parallel_edges(
            self.safe_lists,
            large_constant=large_constant,
            sequence_lengths=sequence_lengths,
        )
        if exact:
            # An exact choice of pairwise-incompatible safe walks (compatibility on the condensation, see
            # flowpaths/utils/safeselection.py), started from the antichain selection and never worse than it
            start = time.perf_counter()
            position = {id(safe_list): i for i, safe_list in enumerate(self.safe_lists)}
            initial = [position[id(walk)] for walk in walks_to_fix if id(walk) in position]
            selected = safeselection.select_from_pool(
                self.G_model, self.safe_lists, initial, self.safe_lists_selection,
                bool(self.optimize_with_safe_sequences_fix_zero_edges),
                time_limit=self.safe_lists_selection_time_limit, stats=self.solve_statistics,
                lengths=sequence_lengths)
            walks_to_fix = [self.safe_lists[i] for i in selected]
            self.solve_statistics["safe_lists_selection_time"] = time.perf_counter() - start
            self.solve_statistics["optimizations_applied"].add("safe_lists_selection_" + self.safe_lists_selection)
        # Cache the result
        self.walks_to_fix = walks_to_fix

        utils.logger.debug(f"{__name__}: Found {len(walks_to_fix)} walks to fix based on safe lists.")
        # for i, walk in enumerate(walks_to_fix):
        #     utils.logger.debug(f"{__name__}: Safe walk {i}: {walk}")

        return self.walks_to_fix

    def _check_valid_subset_constraints(self):
        """
        Checks if the subset constraints are valid.

        Parameters
        ----------
        - subset_constraints (list): The subset constraints to be checked.

        Returns
        ----------
        - True if the subset constraints are valid, False otherwise.

        The method checks if the subset constraints are valid by ensuring that:

        - `self.subset_constraints` is a list of lists
        - each subset is a non-empty list of tuples of nodes
        - each such tuple of nodes is an edge of the graph `self.G`
        """

        # Check that self.subset_constraints is a list of lists
        if not all(isinstance(subset, list) for subset in self.subset_constraints):
            utils.logger.error(f"{__name__}: subset_constraints must be a list of lists of edges.")
            raise ValueError("subset_constraints must be a list of lists of edges.")

        for subset in self.subset_constraints:
            # Check that each subset has at least one edge
            if len(subset) == 0:
                utils.logger.error(f"{__name__}: subset {subset} must have at least 1 edge.")
                raise ValueError(f"Subset {subset} must have at least 1 edge.")
            # Check that each subset is a list of tuples of two nodes (edges)
            if not all(isinstance(e, tuple) and len(e) == 2 for e in subset):
                utils.logger.error(f"{__name__}: each subset must be a list of edges, where each edge is a tuple of two nodes.")
                raise ValueError("Each subset must be a list of edges, where each edge is a tuple of two nodes.")
            # Check that each edge in the subset is in the graph
            for e in subset:
                if not self.G.has_edge(e[0], e[1]):
                    utils.logger.error(f"{__name__}: subset {subset} contains the edge {e} which is not in the graph.")
                    raise ValueError(f"Subset {subset} contains the edge {e} which is not in the graph.")

    def _product_multiplicity_ub(self, u, v) -> int:
        # The products of the walks are at most the weight times the multiplicity bound of the edge
        # (see flowpaths/utils/productflowconservation.py), on the model graph
        return self.edge_upper_bounds_model[(u, v)]

    def _product_family_ub(self, name: str, u, v):
        # (see _get_product_limits(); the hook of flowpaths/utils/productflowconservation.py)
        return self._product_limits_model.get(name, {}).get((u, v))

    def _encode_edge_multiplicity_product(self, u, v, i, product_var, weight_var, weight_ub, name: str,
                                          product_ub=None, integer_ub=None):
        # edge_vars are multiplicities, at most integer_ub (by default, the bound of the edge): a bit-wise McCormick
        # product (see flowpaths/utils/weightproducts.py)
        self.solver.add_integer_continuous_product_constraint(
            integer_var=self._model_edge_vars[(u, v, i)],
            integer_ub=self.edge_upper_bounds_model[(u, v)] if integer_ub is None else integer_ub,
            continuous_var=weight_var, product_var=product_var, lb=0, ub=weight_ub, name=name, product_ub=product_ub)


    def solve(self) -> bool:
        """
        Solves the optimization model for the current instance.

        Returns
        ----------
        - True if the model is solved successfully, False otherwise.

        The method first checks if an external solution is already provided. If so, it sets the
        solved attribute to True and returns True.

        If not, it optimizes the model using the solver, and records the solve time and solver status
        in the solve_statistics dictionary. If the solver status indicates an optimal solution
        (either 'kOptimal' (highs) or status code 2 (gurobi)), it sets the solved attribute to True and returns True.
        Otherwise, it sets the solved attribute to False and returns False.
        """
        utils.logger.info(f"{__name__}: solving...")

        # The rows of the product flow conservation, if on (see flowpaths/utils/productflowconservation.py)
        self._finalize_product_flow_conservation()

        # self.write_model(f"model-{self.id}.lp")
        start_time = time.perf_counter()
        self.solver.optimize()
        self.solve_statistics[f"solve_time_ilp"] = time.perf_counter() - start_time
        self.solve_statistics[f"solve_time"] = time.perf_counter() - self.solve_time_start
        self.solve_statistics[f"model_status"] = self.solver.get_model_status()
        self.solve_statistics[f"number_of_nontrivial_SCCs"] = self.G.get_number_of_nontrivial_SCCs()
        self.solve_statistics[f"avg_size_of_non_trivial_SCC"] = self.G.get_avg_size_of_non_trivial_SCC()
        self.solve_statistics[f"size_of_largest_SCC"] = self.G.get_size_of_largest_SCC()

        self._has_incumbent_solution = False
        self._incumbent_objective_value = None
        self._incumbent_edge_vars_sol = None

        solver_status = self.solver.get_model_status()
        if solver_status == "kOptimal" or solver_status == 2:
            self._is_solved = True
            utils.logger.info(f"{__name__}: solved successfully. Objective value: {self.get_objective_value()}")
            return True

        # Store best incumbent on timeout (without marking solved).
        if solver_status == "kTimeLimit" and self.solver.has_feasible_solution():
            self._store_incumbent_solution()
            self._is_solved = False
            utils.logger.warning(
                f"{__name__}: solver reached time limit; stored best feasible incumbent. Objective value: {self._incumbent_objective_value}",
            )
            return False

        self._is_solved = False
        return False

    def _install_walks(self, walks: list, weights: list, objective_value: float, status: str = None):
        """
        The given k `walks` (lists of nodes of `self.G`, without its global source and sink) with their `weights` become the solution of the model, if they were
        proven optimal (`status` is `None`), or its incumbent, if the solver stopped with the given `status`. The variables become dicts of their
        values, read by `exactflow.CertifiedSolver.get_values()`; the child classes set those of their errors (or slacks) before.
        """
        from flowpaths.utils import exactflow, warmstart
        counts = [Counter(edges) for edges in warmstart._start_paths_edges(self, walks)]
        self._solution = None
        self._model_edge_vars_sol = {}
        self._model_edge_vars = {(u, v, i): counts[i][(u, v)] for i in range(self.k) for (u, v) in self.G_model.edges()}
        self.path_weights_vars = dict(enumerate(weights))
        exactflow.install_solver(self, objective_value)
        self._is_solved = status is None
        if status is not None:
            self.solver = exactflow.StoppedSolver(self.solver, status)
            self._store_incumbent_solution()

    def _store_incumbent_solution(self):
        """Capture the current solver incumbent into dedicated instance variables."""
        self._incumbent_edge_vars_sol = self.solver.get_values(self._model_edge_vars)
        self._has_incumbent_solution = True
        try:
            self._incumbent_objective_value = self.solver.get_objective_value()
        except Exception:
            self._incumbent_objective_value = None

    def check_is_solved(self):
        if not self.is_solved():
            utils.logger.error(f"{__name__}: Model not solved. If you want to solve it, call the `solve` method first.")
            raise Exception(
                "Model not solved. If you want to solve it, call the `solve` method first. \
                  If you already ran the `solve` method, then the model is infeasible, or you need to increase parameter time_limit."
                + weighttype.infeasibility_hint(self))
        
    def is_solved(self):
        return self._is_solved

    def has_incumbent_solution(self) -> bool:
        return self._has_incumbent_solution

    def get_incumbent_objective_value(self):
        if not self.has_incumbent_solution():
            raise Exception("No incumbent solution stored.")
        return self._incumbent_objective_value
    
    def set_solved(self):
        self._is_solved = True

    def compute_edge_max_reachable_value(self, u, v) -> int:
        """
        Returns an upper bound on how many times edge (u,v) can be used in a single walk layer.

        Subclasses should override this to provide a tighter, problem-specific bound.
        The default falls back to `self.max_edge_repetition`.
        Must return a non-negative integer.
        """
        return int(self.max_edge_repetition)

    @abstractmethod
    def get_solution(self):
        """
        Implement this class in the child class to return the full solution of the model.
        The solution paths are obtained with the get_solution_paths method.
        """
        pass

    @abstractmethod
    def get_lowerbound_k(self):
        """
        Implement this class in the child class to return a lower bound on the number of solution paths to the model.
        If you have no lower bound, you should implement this method to return 1.
        """
        pass

    def get_solution_walks(self) -> list:
        """
        Retrieves the solution walks from the graph, handling cycles with multiplicities.
        
        For each layer i, this reconstructs a single Eulerian walk that uses all edges
        with positive flow, ensuring complete flow decomposition.
        """
        
        if self._model_edge_vars_sol == {}:
            self._model_edge_vars_sol = self.solver.get_values(self._model_edge_vars)
        return self._decode_solution_walks_from_values(self._model_edge_vars_sol)

    def get_incumbent_solution_walks(self) -> list:
        if not self.has_incumbent_solution():
            raise Exception("No incumbent solution stored.")
        return self._decode_solution_walks_from_values(self._incumbent_edge_vars_sol)

    def _decode_solution_walks_from_values(self, edge_values: dict) -> list:
        """Decode one walk per layer from edge multiplicity values."""
        walks = []
        for i in range(self.k):
            residual_graph = self._build_residual_graph_for_layer(i, edge_values)
            if not residual_graph:
                walks.append([])
                continue

            walk = self._reconstruct_eulerian_walk(residual_graph, i)
            if not self.contraction.is_identity and len(walk) > 0:
                # From the model graph to self.G (the global source and sink are removed from the walk)
                walk = self.contraction.expand_path([self.G_model.source] + walk + [self.G_model.sink])[1:-1]
            walks.append(walk)

        return walks

    def _build_residual_graph_for_layer(self, layer_i: int, edge_values: dict) -> dict:
        """
        Builds a residual graph for a specific layer with edge multiplicities.
        
        Returns a dictionary where keys are vertices and values are lists of 
        outgoing neighbors (with repetition for multiple uses).
        """
        residual_graph = {}
        
        # Initialize all vertices
        for vertex in self.G_model.nodes():
            residual_graph[vertex] = []
        
        # Add edges based on solution values
        for (u, v) in self.G_model.edges():
            edge_key = (str(u), str(v), layer_i)
            if edge_key in edge_values:
                multiplicity = round(edge_values[edge_key])
                # Add this edge 'multiplicity' times to the residual graph
                for _ in range(multiplicity):
                    residual_graph[u].append(v)
        
        return residual_graph

    def _reconstruct_eulerian_walk(self, residual_graph: dict, layer_i: int) -> list:
        """
        Reconstructs a complete Eulerian walk using Hierholzer's algorithm.
        """
        # Make a copy since we'll be modifying it
        graph = {v: neighbors[:] for v, neighbors in residual_graph.items()}
        
        # Start from source
        current_vertex = self.G_model.source
        walk = [current_vertex]
        stack = []

        # Find one s-t walk
        while graph[current_vertex]:
            # Follow an unused edge
            next_vertex = graph[current_vertex].pop()
            stack.append(current_vertex)
            current_vertex = next_vertex
            walk.append(current_vertex)
            # utils.logger.debug(f"{__name__}: Current walk: {walk}, stack: {stack}")
        
        # Find vertices from which we can find dangling closed walks
        while stack:
            # utils.logger.debug(f"{__name__}: Current stack: {stack}")
            potential_vertex = stack.pop()            
            if graph[potential_vertex]:
                # Build and insert closed walk from this vertex
                closed_walk_start_idx = walk.index(potential_vertex)
                closed_walk = self._build_closed_walk_from_vertex(graph, potential_vertex, stack)

                # Insert closed walk into walk (excluding duplicate start vertex)
                walk[closed_walk_start_idx + 1:closed_walk_start_idx + 1] = closed_walk[1:]

        # Verify all edges were used
        total_edges_remaining = sum(len(neighbors) for neighbors in graph.values())
        if total_edges_remaining > 0:
            utils.logger.error(f"{__name__}: Layer {layer_i}: {total_edges_remaining} edges not used")

        # Remove source and sink from the walk
        if len(walk) >= 2 and walk[0] == self.G_model.source and walk[-1] == self.G_model.sink:
            return walk[1:-1]
        elif walk == [self.G_model.source]:
            return []
        else:
            utils.logger.error(f"{__name__}: Layer {layer_i}: Walk {walk} does not start with source or end with sink")
            return walk

    def _build_closed_walk_from_vertex(self, graph: dict, start_vertex, stack: list) -> list:
        """
        Builds a closed walk starting from the given vertex, modifying graph and stack.
        """
        closed_walk = [start_vertex]
        current_vertex = start_vertex
        
        while graph[current_vertex]:
            next_vertex = graph[current_vertex].pop()
            stack.append(current_vertex)
            closed_walk.append(next_vertex)
            current_vertex = next_vertex
            
            # Stop if we've completed the cycle
            if current_vertex == start_vertex:
                break
        
        return closed_walk

    @abstractmethod
    def is_valid_solution(self) -> bool:
        """
        Implement this class in the child class to perform a basic check whether the solution is valid.
        
        If you cannot perform such a check, provide an implementation that always returns True.
        """
        pass

    @abstractmethod
    def get_objective_value(self):
        """
        Implement this class in the child class to return the objective value of the model. This is needed to be able to
        compute the safe paths (i.e. those appearing any optimum solution) for any child class.

        A basic objective value is `k` (when we're trying to minimize the number of paths). If your model has a different
        objective, you should implement this method to return the objective value of the model. If your model has no objective value,
        you should implement this method to return None.
        """
        pass
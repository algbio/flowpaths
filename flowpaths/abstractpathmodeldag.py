import flowpaths.stdag as stdag
from flowpaths.utils import safetypathcovers
from flowpaths.utils import safetypathcoverscycles
from flowpaths.utils import solverwrapper as sw
from flowpaths.utils import optimizationoptions
from flowpaths.utils import weightproducts
from flowpaths.utils import productflowconservation
from flowpaths.utils import constraintgaps
from flowpaths.utils import safeselection
from flowpaths.utils import contraction
from flowpaths.utils import cpsatbackend
from flowpaths.utils import weighttype
import flowpaths.utils as utils
import time
import copy
import math
from abc import ABC, abstractmethod

class AbstractPathModelDAG(weightproducts.WeightProductMixin, productflowconservation.ProductFlowConservationMixin, ABC):
    """
    This is an abstract class modelling a path-finding (M)ILP in a DAG. The design of this package is based on the
    following principles:

    - The class is designed to be extended by other classes that model specific path-finding problems in DAGs.
    In this way, they all benefit from the variables it encodes, and the safety optimizations it provides.

    - The class uses our custom [SolverWrapper](solver-wrapper.md) class, which is a wrapper around the solvers HiGHS (open source) and 
    Gurobi (free with academic license). In this way, both solvers can be used interchangeably.

    More in detail, this class encodes `k` s-t paths in the DAG G, where s is the global source of the stDAG 
    and t is the global sink. It also allows for subpath constraints that must appear in at least one of the s-t paths.

    The class creates the following variables:

    - **edge_vars**: `edge_vars[(u, v, i)]` = 1 if path `i` goes through edge `(u, v)`, `0` otherwise
    - **edge_position_vars**: `edge_position_vars[(u, v, i)]` = position of edge `(u, v)` in path `i`, starting from position 0

        - These variables are created only if `encode_edge_position` is set to `True`
        - Note that positions are relative to the globals source `s` of the stDAG, thus the first edge in a path is 
        the edge from `s` to the first vertex in the original graph, and this first edge has position 0
        - If you set `length_attr`, then the positions are relative to the edge lengths, and not the number of edges
        The first edge still gets position 0, and other edges get positions equal to the sum of the lengths of the edges before them in the path
        - If you set `length_attr`, and an edge has missing edge length, then it gets length 1

    - **path_length_vars**: `path_length_vars[(i)]` = length of path `i`

        - These variables are created only if `encode_path_length` is set to `True`
        - Note that the length of a path is the sum of the lengths of the edges in the path
        - If you set `length_attr`, then the lengths are the sum of the lengths of the edges in the path
        - If you set `length_attr`, and an edge has missing edge length, then it gets length 1
        - **NOTE**: the length also includes the edges from global source to the first vertex, and from the last vertex to the global sink. By default, these do not have a length attached, so each gets length 1.
        
    - **solver**: a solver object to solve the (M)ILP, implemented using our [SolverWrapper](solver-wrapper.md) class.

    !!! node "Safety optimizations"
        This class uses the "safety information" (see [https://doi.org/10.48550/arXiv.2411.03871](https://doi.org/10.48550/arXiv.2411.03871)) in the graph to fix some 
        `edge_vars` to 1 or 0. The safety information consists of safe paths, or safe sequences, that are guaranteed to appear in at least 
        one cover (made up of any number of s-t paths) of the edges in `trusted_edges_for_safety`. That is, when implementing a new
        path-finding (M)ILP, you can guarantee that 

        1. The solution is made up of s-t paths
        2. Any solution covers all edges in `trusted_edges_for_safety`, then safety optimizations can be used to fix some `edge_vars` to 1, 
        which can speed up the solving process, while guaranteeing global optimality.
    """
    # storing some defaults
    optimize_with_safe_paths = False
    optimize_with_safe_sequences = True
    optimize_with_safe_zero_edges = True
    optimize_with_subpath_constraints_as_safe_sequences = True
    optimize_with_safety_as_subpath_constraints = False
    optimize_with_safety_from_largest_antichain = False
    # How the safe lists fixed to distinct paths are chosen (option safe_lists_selection, see
    # flowpaths/utils/safeselection.py): the default of the model, unless given. The models for which the exact
    # selection "incompatible_lex" was measured to help override it (kFlowDecomp and thus MinFlowDecomp,
    # kLeastAbsErrors, kMinPathError, kMinDiscordantNodes).
    safe_lists_selection_default = safeselection.ANTICHAIN
    safe_lists_selection_time_limit = safeselection.safe_lists_selection_time_limit
    # Off by default: in our experiments, the lexicographic ordering of the paths did not speed up the solvers,
    # and often slowed them down (e.g., with Gurobi on kLeastAbsErrors and MinFlowDecomp).
    optimize_with_symmetry_breaking_lexicographic_paths = False
    # Off by default: in a DAG, these constraints are implied by the linear relaxation,
    # so they cannot improve its bound (see _apply_lp_tightening_constraints).
    optimize_with_lp_tightening_constraints = False
    # The child classes with path weights bound them by the maximum edge flow, instead of a looser bound (see _get_path_weights_ub)
    optimize_with_tight_weight_bounds = True
    # Exact (see _fill_constraint_gaps and flowpaths/utils/constraintgaps.py): the gaps of the subpath constraints that
    # have a unique bridge in the DAG are filled with the bridge's edges (only with full coverage)
    optimize_with_constraint_gap_filling = True
    # For float path weights, the default minimum weight of a path covering a subpath constraint is this multiple of the
    # solver tolerance (a smaller minimum weight is not enforced by the solvers); for int path weights it is 1
    subpath_constraints_min_weight_tolerance_factor = 100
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

    # Given-weights safety R_agg (see flowpaths/utils/givenweightssafety.py), for the child classes implementing
    # _given_weights_safety_instance(). optimize_with_given_weights_safety = None (default): the rule of the model
    # (_given_weights_safety_default); True / False force it. Its time budget is at most a quarter of the time limit.
    given_weights_safety_time_limit = 30.0
    # R_agg is skipped on the models whose (model graph edges) x k is below this size (0: never skipped)
    given_weights_safety_min_size_default = 0
    # If > 0, the model is first solved without R_agg for at most this many seconds (and at most 10% of its time limit),
    # and rebuilt with R_agg only if that does not solve it (child classes with `_solve_given_weights_safety_deferred`)
    given_weights_safety_deferral_time_default = 0

    def __init__(
        self,
        G: stdag.stDAG,
        k: int,
        subpath_constraints: list = [],
        subpath_constraints_coverage: float = 1,
        subpath_constraints_coverage_length: float = None,
        subpath_constraints_min_weight: float = None,
        encode_edge_position: bool = False,
        encode_path_length: bool = False,
        length_attr: str = None,
        given_weights: list = None,
        optimization_options: dict = None,
        solver_options: dict = {},
        solve_statistics: dict = {},
    ):
        """
        Parameters
        ----------

        - `G: stDAG.stDAG`  
            
            The directed acyclic graph (DAG) to be used. Create it using the [`stDAG` class](stdag.md).

        - `k: int`
            
            The number of paths to be modeled.

        - `subpath_constraints: list`, optional
            
            A list of lists, where each list is a sequence of edges (not necessarily contiguous, i.e. path). Defaults to an empty list.
            
            Each sequence of edges must appear in at least one solution path; if you also pass subpath_constraints_coverage, 
            then each sequence of edges must appear in at least subpath_constraints_coverage fraction of some solution path, see below.
        
        - `subpath_constraints_coverage: float`, optional
            
            Coverage fraction of the subpath constraints that must be covered by some solution paths, in terms of number of edges. 

            - Defaults to 1 (meaning that 100% of the edges of the constraint need to be covered by some solution path).
        
        - `subpath_constraints_coverage_length: float`, optional 
            
            Coverage fraction of the subpath constraints that must be covered by some solution paths, in terms of length of the subpath. Defaults to `None`, meaning that this is not imposed. 

            - If you set this constraint, you cannot set `subpath_constraints_coverage` (and its default value of 1 will be ignored).
            - If you set this constraint, you also need to set `length_attr`. If an edge has missing edge length, it gets length 1.

        - `subpath_constraints_min_weight: float`, optional

            The minimum weight of a solution path covering a subpath constraint, so that zero-weight paths cannot cover subpath constraints. 
            Defaults to `None`, meaning 1 for integer path weights, and `subpath_constraints_min_weight_tolerance_factor` (100) times the 
            solver tolerance (that is, 1e-4 with the default tolerance) for float path weights. A smaller value would not be enforced by the solvers.
            The child classes with path weights enforce it via `_encode_subpath_constraints_min_weight()`.

        - `encode_edge_position: bool`, optional
        
            Whether to encode the position of the edges in the paths. Defaults to `False`.

        - `encode_path_length: bool`, optional
            
            Whether to encode the length of the paths (in terms of number of edges, or sum of lengths of edges, if set via `length_attr`). Defaults to `False`.

        - `length_attr: str`, optional
            
            The attribute name from where to get the edge lengths. Defaults to `None`.
            
            - If set, then the edge positions, or path lengths (above) are in terms of the edge lengths specified in the `length_attr` field of each edge
            - If set, and an edge has a missing edge length, then it gets length 1.
        
        - `given_weights: list`, optional

            The weights of the `k` paths, if these are fixed in advance (for example, via `solution_weights_superset` in the child classes).
            Defaults to `None`, meaning that the paths are interchangeable.

            Paths with different given weights are not interchangeable. Therefore, if this is set, then the safe lists are not fixed to specific paths
            (they can be used only as subpath constraints, see `optimize_with_safety_as_subpath_constraints`), and the symmetry breaking
            orders only paths with equal given weights.
        
        - `optimization_options: dict`, optional 
            
            Dictionary of optimization options. Defaults to `None`, in which case the default values are used. See the [available optimizations](solver-options-optimizations.md). 
            If you pass any safety optimizations, you must also pass the dict entry `"trusted_edges_for_safety"` (see below). 
            If a child class has already solved the problem and has the solution paths, it can pass them via the dict entry `"external_solution_paths"` to skip the solver creation and encoding of paths (see below).
            
            - `"trusted_edges_for_safety": set`
        
                Set of trusted edges for safety. Defaults to `None`.

                !!! warning "Global optimality"
                    In order for the optimizations to still guarantee a global optimum, you must guarantee that:

                    1. The solution is made up of source-to-sink paths, and
                    2. Every edge in `trusted_edges_for_safety` appears in some solution path, for all solutions. This naturally holds for several problems, for example [Minimum Flow Decomposition](minimum-flow-decomposition.md) or [k-Minimum Path Error] where in fact, under default settings, **all** edges appear in all solutions.

            - `"external_solution_paths" : list`
            
                External solution paths, as a list of paths, where every path is a list of nodes. Defaults to `None`.
                If you provide this, this class skip the solver creation and encoding of paths, and just return these paths. 
                This is useful when the child class managed to solve the problem in a different way, 
                and needs to let this class know them, in order to have a consistent API.

        - `solver_options: dict`, optional
            
            Dictionary of solver options. Defaults to `{}`, in which case the default values are used. 
            See the [available solver options](solver-options-optimizations.md).

        - `solve_statistics: dict`, optional
            
            Dictionary to store solve statistics. Defaults to `{}`.


        Raises
        ----------
        - ValueError: If `trusted_edges_for_safety` is not provided when optimizing with `optimize_with_safe_paths` or `optimize_with_safe_sequences`.
        - ValueError: If both `optimize_with_safe_paths` and `optimize_with_safe_sequences` are set to `True`.
        """

        self.G = G
        if G.number_of_edges() == 0:
            utils.logger.error(f"{__name__}: The input graph G has no edges. Please provide a graph with at least one edge.")
            raise ValueError(f"The input graph G has no edges. Please provide a graph with at least one edge.")
        self.id = self.G.id
        self.k = k
        self.length_attr = length_attr
        
        self.given_weights = given_weights
        if self.given_weights is not None and len(self.given_weights) != self.k:
            utils.logger.error(f"{__name__}: given_weights must have length k = {self.k}, not {len(self.given_weights)}")
            raise ValueError(f"given_weights must have length k = {self.k}, not {len(self.given_weights)}")

        self.subpath_constraints = copy.deepcopy(subpath_constraints)
        if self.subpath_constraints is not None:
            self._check_valid_subpath_constraints()
        # The number of subpath constraints given as input (safe lists can be appended to self.subpath_constraints,
        # see optimize_with_safety_as_subpath_constraints)
        self.num_input_subpath_constraints = len(self.subpath_constraints)

        self.subpath_constraints_coverage = subpath_constraints_coverage
        self.subpath_constraints_coverage_length = subpath_constraints_coverage_length
        if len(subpath_constraints) > 0:
            if self.subpath_constraints_coverage <= 0 or self.subpath_constraints_coverage > 1:
                utils.logger.error(f"{__name__}: subpath_constraints_coverage must be in the range (0, 1]")
                raise ValueError("subpath_constraints_coverage must be in the range (0, 1]")
                
            if self.subpath_constraints_coverage_length is not None:
                if self.subpath_constraints_coverage_length <= 0 or self.subpath_constraints_coverage_length > 1:
                    utils.logger.error(f"{__name__}: subpath_constraints_coverage_length must be in the range (0, 1]")
                    raise ValueError("If set, subpath_constraints_coverage_length must be in the range (0, 1]")
                if self.length_attr is None:
                    utils.logger.error(f"{__name__}: If subpath_constraints_coverage_length is set, length_attr must be provided.")
                    raise ValueError("If subpath_constraints_coverage_length is set, length_attr must be provided.")
                if self.subpath_constraints_coverage < 1:
                    utils.logger.error(f"{__name__}: If subpath_constraints_coverage_length is set, you cannot set also subpath_constraints_coverage.")
                    raise ValueError("If subpath_constraints_coverage_length is set, you cannot set also subpath_constraints_coverage.")

        self.subpath_constraints_min_weight = subpath_constraints_min_weight
        if self.subpath_constraints_min_weight is not None and self.subpath_constraints_min_weight < 0:
            utils.logger.error(f"{__name__}: subpath_constraints_min_weight must be non-negative, not {self.subpath_constraints_min_weight}")
            raise ValueError(f"subpath_constraints_min_weight must be non-negative, not {self.subpath_constraints_min_weight}")

        self.solve_statistics = solve_statistics
        self.solve_statistics["optimizations_applied"] = set()
        self._model_edge_vars = {}
        self._model_edge_vars_sol = {}
        # The products weight * edge_vars encoded with _encode_weight_product() (see flowpaths/utils/weightproducts.py)
        self._init_weight_products()
        self.subpaths_vars = {}
        self.encode_edge_position = encode_edge_position
        self.encode_path_length = encode_path_length
        self._model_edge_position_vars = {}

        self.edges_set_to_zero = {}
        self.edges_set_to_one = {}

        self.solver_options = solver_options
        if self.solver_options is None:
            self.solver_options = {}
        self.threads = self.solver_options.get("threads", sw.SolverWrapper.threads)

        # optimizations
        optimization_options = optimizationoptions.process_optimization_options(optimization_options, caller=type(self).__name__)
        self.optimize_with_safe_paths = optimization_options.get("optimize_with_safe_paths", AbstractPathModelDAG.optimize_with_safe_paths)
        self.external_safe_paths = optimization_options.get("external_safe_paths", None)
        self.optimize_with_safe_sequences = optimization_options.get("optimize_with_safe_sequences", AbstractPathModelDAG.optimize_with_safe_sequences)
        self.optimize_with_subpath_constraints_as_safe_sequences = optimization_options.get("optimize_with_subpath_constraints_as_safe_sequences", AbstractPathModelDAG.optimize_with_subpath_constraints_as_safe_sequences)
        self.optimize_with_symmetry_breaking_lexicographic_paths = optimization_options.get("optimize_with_symmetry_breaking_lexicographic_paths", AbstractPathModelDAG.optimize_with_symmetry_breaking_lexicographic_paths)
        self.optimize_with_lp_tightening_constraints = optimization_options.get("optimize_with_lp_tightening_constraints", AbstractPathModelDAG.optimize_with_lp_tightening_constraints)
        self.trusted_edges_for_safety = optimization_options.get("trusted_edges_for_safety", None)
        self.optimize_with_safe_zero_edges = optimization_options.get("optimize_with_safe_zero_edges", AbstractPathModelDAG.optimize_with_safe_zero_edges)
        self.external_solution_paths = optimization_options.get("external_solution_paths", None)
        self.allow_empty_paths = optimization_options.get("allow_empty_paths", False)
        self.optimize_with_safety_as_subpath_constraints = optimization_options.get("optimize_with_safety_as_subpath_constraints", AbstractPathModelDAG.optimize_with_safety_as_subpath_constraints)
        self.optimize_with_safety_from_largest_antichain = optimization_options.get("optimize_with_safety_from_largest_antichain", AbstractPathModelDAG.optimize_with_safety_from_largest_antichain)
        # safe_lists_selection ("largest_antichain" is the same as optimize_with_safety_from_largest_antichain)
        self.safe_lists_selection, self.solve_statistics["safe_lists_selection"] = safeselection.resolve_method(
            optimization_options, type(self).safe_lists_selection_default, type(self).__name__)
        self.optimize_with_safety_from_largest_antichain = self.safe_lists_selection == safeselection.LARGEST_ANTICHAIN
        self.safe_lists_selection_time_limit = optimization_options.get("safe_lists_selection_time_limit", AbstractPathModelDAG.safe_lists_selection_time_limit)
        self.optimize_with_tight_weight_bounds = optimization_options.get("optimize_with_tight_weight_bounds", AbstractPathModelDAG.optimize_with_tight_weight_bounds)
        # optimize_with_product_flow_conservation (None: the default rule of the model) and product_flow_conservation_families
        # (see flowpaths/utils/productflowconservation.py)
        self._init_product_flow_conservation_options(optimization_options)
        self.optimize_with_constraint_gap_filling = optimization_options.get("optimize_with_constraint_gap_filling", AbstractPathModelDAG.optimize_with_constraint_gap_filling)
        self._fill_constraint_gaps(given="optimize_with_constraint_gap_filling" in optimization_options)
        self.optimize_with_unitig_contraction = optimization_options.get("optimize_with_unitig_contraction", type(self).optimize_with_unitig_contraction)
        self._unitig_contraction_given = "optimize_with_unitig_contraction" in optimization_options
        self._init_given_weights_safety_options(optimization_options)

        # The graph on which the (M)ILP is built (the model graph): G itself, or its contraction,
        # which is computed in create_solver_and_paths(). See _contract_graph().
        self.contraction = contraction.GraphContraction.identity(self.G)
        self.G_model = self.G
        
        self._is_solved = False
        self._has_incumbent_solution = False
        self._incumbent_objective_value = None
        self._incumbent_edge_vars_sol = None
        if self.external_solution_paths is not None:
            self._is_solved = True

    def _full_coverage_of_constraints(self) -> bool:
        """
        Whether every edge of every subpath constraint must be on the covering path: coverage 1 and no coverage by
        length, or coverage by length 1 and every constraint edge of positive length (a zero-length edge need not be
        covered).
        """
        if self.subpath_constraints_coverage_length is None:
            return self.subpath_constraints_coverage == 1
        if self.subpath_constraints_coverage_length != 1:
            return False
        return all(self.G[u][v].get(self.length_attr, 1) > 0 for constraint in self.subpath_constraints for (u, v) in constraint)

    def _fill_constraint_gaps(self, given: bool = False):
        """
        The option `optimize_with_constraint_gap_filling` (default True; exact): every gap of a subpath constraint
        (consecutive edges (a, x), (y, b) with x != y) such that the DAG has exactly one x-y path is filled with the
        edges of that path, which every path containing the constraint uses (see flowpaths/utils/constraintgaps.py).
        Applied only with full coverage of the constraints (with partial coverage, more edges would change the
        fraction to cover), when some constraint has a gap, and when no external solution is given. The decision and
        the statistics are in `solve_statistics["constraint_gap_filling"]`.
        """
        prefix = "given" if given else "default"
        if not self.optimize_with_constraint_gap_filling:
            reason = "off"
        elif self.external_solution_paths is not None:
            reason = "off (external solution)"
        elif len(self.subpath_constraints) == 0:
            reason = "off (no subpath constraints)"
        elif not constraintgaps.has_gaps(self.subpath_constraints):
            reason = "off (no gaps in the subpath constraints)"
        elif not self._full_coverage_of_constraints():
            reason = "off (partial coverage of the subpath constraints)"
        else:
            reason = "on"
        statistics = {"decision": f"{prefix}: {reason}"}
        if reason == "on":
            self.subpath_constraints, gap_stats = constraintgaps.fill_unique_gaps(self.G, self.subpath_constraints)
            statistics.update(gap_stats)
            if gap_stats["gaps_filled"] > 0:
                self.solve_statistics["optimizations_applied"].add("optimize_with_constraint_gap_filling")
            utils.logger.debug(
                f"{__name__}: constraint gap filling: {gap_stats['gaps_filled']} of {gap_stats['gaps']} gaps filled, "
                f"{gap_stats['constraints_contiguous']} of {len(self.subpath_constraints)} constraints contiguous, "
                f"{gap_stats['time']:.3f}s")
        if len(self.subpath_constraints) > 0:
            self.solve_statistics["constraint_gap_filling"] = statistics

    def create_solver_and_paths(self):
        """
        Creates a solver instance and encodes the paths in the graph.

        This method initializes the solver with the specified parameters and encodes the paths
        by creating variables for edges and subpaths.

        If external solution paths are provided, it skips the solver creation.

        !!! warning "Call this method before encoding other variables and constraints."
        
            Always call this method before encoding other variables and constraints on the paths.

        """
        if self.external_solution_paths is not None:
            return

        # (with the objective cutoff of NumPathsOptimization, for the models that support it)
        self.solver = sw.SolverWrapper(**sw.objective_cutoff_solver_options(self))

        # The (M)ILP is built on the model graph self.G_model, which is G or its contraction
        self._contract_graph()

        # The safe lists are computed before encoding the paths and the subpath constraints, because
        # with `optimize_with_safety_as_subpath_constraints` they are added to the subpath constraints.
        start_time = time.perf_counter()
        self._compute_safe_lists()
        safe_lists_time = time.perf_counter() - start_time

        self._encode_paths()
        self._encode_subpath_constraints()
        self._encode_edge_position_variables()

        start_time = time.perf_counter()
        self._apply_safety_optimizations()
        self.solve_statistics["safety_optimizations_time"] = safe_lists_time + time.perf_counter() - start_time
        utils.logger.debug(f"{__name__}: Applied safety optimizations in {self.solve_statistics['safety_optimizations_time']} seconds.")

        self._apply_symmetry_breaking_lexicographic_paths()

        self.solve_statistics["graph_width"] = self.G.get_width()
        self.solve_statistics["edge_number"] = self.G.number_of_edges()
        self.solve_statistics["node_number"] = self.G.number_of_nodes()

    def _contract_graph(self):
        """
        The option `optimize_with_unitig_contraction` (exact): computes the contraction `self.contraction` of `self.G`
        (see `flowpaths/utils/contraction.py`), and the model graph `self.G_model = self.contraction.graph`, on which
        the (M)ILP is built. It then maps to the model graph the trusted edges, the external safe paths and the
        subpath constraints.

        This is the unitig contraction if the child class supports it (`supports_contraction`), the option is not
        False, the contraction removes some edge and, with the default None, it keeps at most
        `unitig_contraction_max_kept_fraction` of the edges; otherwise it is the identity, and the (M)ILP is the same
        as without contraction. The decision is in `solve_statistics["unitig_contraction"]`.

        Every edge of the model graph stands for a path of `self.G` (`self.contraction.get_expansion()`); the child
        classes encode on each edge of the model graph the terms of the edges `self.contraction.get_terms()` of `self.G`.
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

        # The trusted edges, the external safe paths and the subpath constraints, on the model graph
        self._trusted_edges_for_safety_model = self.contraction.map_trusted_edges(self.trusted_edges_for_safety)
        self._external_safe_paths_model = None
        if self.external_safe_paths is not None:
            self._external_safe_paths_model = [self.contraction.map_edge_sequence(path) for path in self.external_safe_paths]
            self._external_safe_paths_model = [path for path in self._external_safe_paths_model if len(path) > 0]
        # For every subpath constraint given as input, the list of triples (model edge, number of edges of the
        # constraint in the model edge, total length of these edges); see _get_subpath_constraint_terms()
        self._subpath_constraints_model = [
            self.contraction.map_edge_multiset(constraint, self.length_attr, self.solver.number) for constraint in self.subpath_constraints
        ]

        if statistics is not None:
            statistics["time"] = time.perf_counter() - start_time
            self.solve_statistics["unitig_contraction"] = statistics
            if not self.contraction.is_identity:
                utils.logger.debug(f"{__name__}: unitig contraction from {self.G.number_of_edges()} to {self.G_model.number_of_edges()} edges.")

    def _get_model_edge_length(self, edge) -> float:
        """The length of an edge of the model graph: the sum of the lengths (`length_attr`, or 1 if missing) of the edges of `self.G` for which it stands."""
        return self.contraction.get_edge_length(edge, self.length_attr, self.solver.number)

    def _get_subpath_constraint_terms(self, j: int) -> tuple:
        """
        Returns the pair `(terms, required)` for the subpath constraint `j`, where `terms` is a list of pairs
        `(model edge, coefficient)`, such that path `i` covers the subpath constraint (with the required coverage)
        if and only if `sum(coefficient * edge_vars[(u, v, i)]) >= required`.

        For the constraints given as input, the coefficient of a model edge is the number of edges of the constraint
        that it contains (or their total length, with `subpath_constraints_coverage_length`). The safe lists added as
        subpath constraints (with `optimize_with_safety_as_subpath_constraints`) are lists of edges of the model graph.
        """
        if j < self.num_input_subpath_constraints:
            triples = self._subpath_constraints_model[j]
        else:
            triples = [(edge, 1, self._get_model_edge_length(edge)) for edge in self.subpath_constraints[j]]

        if self.subpath_constraints_coverage_length is None:
            # By default, the length of the constraints is its number of edges,
            # and the fraction of edges that we need to cover is self.subpath_constraints_coverage
            terms = [(edge, count) for (edge, count, _) in triples]
            required = sum(count for (_, count, _) in triples) * self.solver.number(self.subpath_constraints_coverage)
        else:
            # If however we specified that the coverage fraction is in terms of edge lengths,
            # then the constraint length is the sum of the lengths of the edges (each edge without a length gets length 1),
            # and the fraction of this length that we need to cover is self.subpath_constraints_coverage_length
            terms = [(edge, length) for (edge, _, length) in triples]
            required = sum(length for (_, _, length) in triples) * self.solver.number(self.subpath_constraints_coverage_length)

        return terms, required

    def _get_input_subpath_constraints_model(self) -> list:
        """The subpath constraints given as input, as lists of edges of the model graph (see `_contract_graph()`)."""
        if self.contraction.is_identity:
            return self.subpath_constraints[:self.num_input_subpath_constraints]
        return [[edge for (edge, _, _) in triples] for triples in self._subpath_constraints_model]

    def _safe_list_lengths(self, safe_lists: list) -> list:
        # The length of a safe list is its number of edges of self.G: with contraction, an edge of the model graph
        # stands for the edges of its expansion. So the safe lists are chosen as without contraction.
        if self.contraction.is_identity:
            return [len(safe_list) for safe_list in safe_lists]
        return [sum(len(self.contraction.get_expansion(edge)) for edge in safe_list) for safe_list in safe_lists]

    def _encode_paths(self):
        
        # Encodes the paths in the graph by creating variables for edges and subpaths.

        # This method initializes the edge and subpath variables for the solver and adds constraints
        # to ensure the paths are valid according to the given subpath constraints and safe lists.
        
        self.edge_indexes = [
            (u, v, i) for i in range(self.k) for (u, v) in self.G_model.edges()
        ]
        self.path_indexes = [(i) for i in range(self.k)]
        if len(self.subpath_constraints) > 0:
            self.subpath_indexes = [
                (i, j) for i in range(self.k) for j in range(len(self.subpath_constraints))
            ]


        ################################
        #                              #
        #       Encoding paths         #
        #                              #
        ################################

        # The identifiers of the constraints come from https://arxiv.org/pdf/2201.10923 page 14-15

        self._model_edge_vars = self.solver.add_variables(self.edge_indexes, name_prefix="edge", lb=0, ub=1, var_type="binary")

        for i in range(self.k):
            
            if not self.allow_empty_paths:
                self.solver.add_constraint(
                    self.solver.quicksum(
                        self._model_edge_vars[(self.G_model.source, v, i)]
                        for v in self.G_model.successors(self.G_model.source)
                    )
                    == 1,
                    name=f"10a_i={i}",
                )
            else:
                self.solver.add_constraint(
                    self.solver.quicksum(
                        self._model_edge_vars[(self.G_model.source, v, i)]
                        for v in self.G_model.successors(self.G_model.source)
                    )
                    <= 1,
                    name=f"10a_i={i}",
                )
            # Not needed, follows from the others
            # self.solver.add_constraint(
            #     self.solver.quicksum(
            #         self._model_edge_vars[(u, self.G_model.sink, i)]
            #         for u in self.G_model.predecessors(self.G_model.sink)
            #     )
            #     == 1,
            #     name=f"10b_i={i}",
            # )

        for i in range(self.k):
            for v in self.G_model.nodes:  # find all edges u->v->w for v in V\{s,t}
                if v == self.G_model.source or v == self.G_model.sink:
                    continue
                self.solver.add_constraint(
                    self.solver.quicksum(self._model_edge_vars[(u, v, i)] for u in self.G_model.predecessors(v))
                    - self.solver.quicksum(self._model_edge_vars[(v, w, i)] for w in self.G_model.successors(v))
                    == 0,
                    f"10c_v={v}_i={i}",
                )

        self._apply_lp_tightening_constraints()

    def _apply_lp_tightening_constraints(self):
        """
        Add LP-tightening constraints that preserve integer-feasible solutions while
        improving the linear relaxation.

        The added constraints are:

        1) For each internal node v and path i:
           - sum_in(v, i) <= 1
           - sum_out(v, i) <= 1
        2) For each path i, explicit source/sink flow balance:
           - sum_out(source, i) == sum_in(sink, i)

        In a DAG, these constraints are implied by the linear relaxation of the path constraints:
        a fractional source-to-sink flow of value (at most) 1 in a DAG decomposes into paths of total weight (at most) 1,
        so the flow through every node is at most 1; and sum_out(source, i) == sum_in(sink, i) is the sum of the
        flow conservation constraints. Thus they are disabled by default.
        """

        if not self.optimize_with_lp_tightening_constraints:
            return

        for i in range(self.k):
            source_out_i = self.solver.quicksum(
                self._model_edge_vars[(self.G_model.source, v, i)]
                for v in self.G_model.successors(self.G_model.source)
            )
            sink_in_i = self.solver.quicksum(
                self._model_edge_vars[(u, self.G_model.sink, i)]
                for u in self.G_model.predecessors(self.G_model.sink)
            )
            self.solver.add_constraint(
                source_out_i == sink_in_i,
                name=f"lp_tight_source_sink_balance_i={i}",
            )

            for v in self.G_model.nodes:
                if v == self.G_model.source or v == self.G_model.sink:
                    continue

                self.solver.add_constraint(
                    self.solver.quicksum(self._model_edge_vars[(u, v, i)] for u in self.G_model.predecessors(v)) <= 1,
                    name=f"lp_tight_in_deg_v={v}_i={i}",
                )
                self.solver.add_constraint(
                    self.solver.quicksum(self._model_edge_vars[(v, w, i)] for w in self.G_model.successors(v)) <= 1,
                    name=f"lp_tight_out_deg_v={v}_i={i}",
                )

        self.solve_statistics["optimizations_applied"].add("optimize_with_lp_tightening_constraints")

    def _encode_subpath_constraints(self):

        ################################
        #                              #
        # Encoding subpath constraints #
        #                              #
        ################################

        # Example of a subpath constraint: R=[ [(1,3),(3,5)], [(0,1)] ], means that we have 2 paths to cover, the first one is 1-3-5. the second path is just a single edge 0-1

        if len(self.subpath_constraints) > 0:
            self.subpaths_vars = self.solver.add_variables(
                self.subpath_indexes, name_prefix="r", lb=0, ub=1, var_type="binary")
        
            # For every constraint, its (model) edges with their coefficients, and the required coverage
            # (the number of edges or the length of the constraint, times the coverage fraction)
            constraints_terms = [self._get_subpath_constraint_terms(j) for j in range(len(self.subpath_constraints))]
            for i in range(self.k):
                for j, (terms, required) in enumerate(constraints_terms):
                    self.solver.add_constraint(
                        self.solver.quicksum(self._model_edge_vars[(u, v, i)] * coefficient if coefficient != 1 else self._model_edge_vars[(u, v, i)] for ((u, v), coefficient) in terms)
                        >= required
                        * self.subpaths_vars[(i, j)],
                        name=f"7a_i={i}_j={j}",
                    )
            for j in range(len(self.subpath_constraints)):
                self.solver.add_constraint(
                    self.solver.quicksum(self.subpaths_vars[(i, j)] for i in range(self.k)) >= 1,
                    name=f"7b_j={j}",
                )

    def _get_subpath_constraints_min_weight(self, weight_type: type) -> float:
        """
        Returns the minimum weight of a solution path covering a subpath constraint: `subpath_constraints_min_weight`, if set, 
        otherwise 1 if `weight_type` is `int`, and `subpath_constraints_min_weight_tolerance_factor` times the solver tolerance 
        if `weight_type` is `float`.
        """
        if self.subpath_constraints_min_weight is not None:
            return self.subpath_constraints_min_weight
        if weight_type == int:
            return 1
        return AbstractPathModelDAG.subpath_constraints_min_weight_tolerance_factor * self.solver_options.get("tolerance", sw.SolverWrapper.tolerance)

    def _encode_subpath_constraints_min_weight(self, weight_type: type, path_weights_vars: dict = None, given_weights: list = None):
        """
        Encodes that a solution path covering a subpath constraint has weight at least 
        `_get_subpath_constraints_min_weight(weight_type)`, so that zero-weight paths cannot cover subpath constraints. 
        For every path `i` and every subpath constraint `j` given as input, it adds

            path_weights_vars[i] >= min_weight * subpaths_vars[(i, j)]

        If instead the path weights are given (`given_weights`, a list of `k` numbers), then it forbids the paths 
        with weight smaller than the minimum weight to cover the subpath constraints.

        Child classes with path weights must call this method after creating their path weight variables.
        """
        if self.is_solved() or len(self.subpaths_vars) == 0:
            return

        # (real weights with CP-SAT: the smallest multiple of the step that is large enough)
        min_weight = cpsatbackend.round_up_to_real_grid(self._get_subpath_constraints_min_weight(weight_type), self.solver_options)
        for i in range(self.k):
            for j in range(self.num_input_subpath_constraints):
                if given_weights is not None:
                    if given_weights[i] < min_weight:
                        self.solver.add_constraint(
                            self.subpaths_vars[(i, j)] == 0,
                            name=f"7c_min_weight_i={i}_j={j}",
                        )
                else:
                    self.solver.add_constraint(
                        path_weights_vars[i] >= min_weight * self.subpaths_vars[(i, j)],
                        name=f"7c_min_weight_i={i}_j={j}",
                    )

    def _get_path_weights_ub(self, max_flow_value: float, weight_type: type, default_ub: float, margin: float = 0) -> float:
        """
        Returns the upper bound on the path weights (and on the products of an edge variable and a path weight) used by the
        child classes with path weights.

        If `optimize_with_tight_weight_bounds` is `False`, this is `max(default_ub, m)` (`default_ub` is the child class' own
        bound, e.g. k times the maximum edge flow; `m` as below), rounded up for int weights. Otherwise, it is
        `max(max_flow_value, m) + margin`, rounded up for int weights, where `max_flow_value`
        is the maximum flow value of an edge that is not ignored, and `m` is the minimum weight of a path covering a subpath 
        constraint (see `_get_subpath_constraints_min_weight`), if there are subpath constraints.

        This is exact for the models where lowering the weight of a path whose weight exceeds `max_flow_value` does not
        make the solution worse: every edge of such a path is over-explained (its explained flow is at least the path weight), 
        and it stays so if the path weight is lowered to `max(max_flow_value, m)`. This holds for kLeastAbsErrors 
        (lowering it strictly decreases the errors, so every optimal solution satisfies the bound), and for kMinPathError 
        and kMinDiscordantNodes (the errors do not increase, so some optimal solution satisfies the bound). 
        The paths do not change, so this is compatible with the safety optimizations and the symmetry breaking.
        `margin` is for models that need to lower the weights to a value in a slightly larger interval.
        """
        if not self.optimize_with_tight_weight_bounds:
            required = self._get_subpath_constraints_min_weight(weight_type) if self.num_input_subpath_constraints else 0
            bound = max(default_ub, required)
            return math.ceil(bound) if weight_type is int else bound

        # max_flow_value is -inf if all edges are ignored
        weights_ub = max(0, max_flow_value)
        if self.num_input_subpath_constraints > 0:
            weights_ub = max(weights_ub, self._get_subpath_constraints_min_weight(weight_type))
        weights_ub += margin
        if weight_type == int:
            weights_ub = math.ceil(weights_ub - 1e-9)
        self.solve_statistics["optimizations_applied"].add("optimize_with_tight_weight_bounds")
        return cpsatbackend.round_up_to_real_grid(weights_ub, self.solver_options)

    def _verify_subpath_constraints_min_weight(self, paths: list, weights: list, weight_type: type, tolerance: float = 0.001) -> bool:
        """
        Checks that every subpath constraint given as input is covered (with the required coverage) by some solution path
        of weight at least `_get_subpath_constraints_min_weight(weight_type)`, up to a relative `tolerance` and the solver tolerance.

        `paths` are lists of nodes of `self.G` (without the global source and sink), and `weights` are their weights.
        """
        min_weight = self._get_subpath_constraints_min_weight(weight_type)
        solver_tolerance = self.solver_options.get("tolerance", sw.SolverWrapper.tolerance)
        paths_edges = [set(zip(path[:-1], path[1:])) for path in paths]

        for constraint in self.subpath_constraints[:self.num_input_subpath_constraints]:
            if self.subpath_constraints_coverage_length is None:
                edge_length = {e: 1 for e in constraint}
                coverage_fraction = self.subpath_constraints_coverage
            else:
                edge_length = {(u, v): self.G[u][v].get(self.length_attr, 1) for (u, v) in constraint}
                coverage_fraction = self.subpath_constraints_coverage_length
            required_length = sum(edge_length[e] for e in constraint) * coverage_fraction

            if not any(
                weight >= min_weight * (1 - tolerance) - solver_tolerance
                and sum(edge_length[e] for e in constraint if e in path_edges) >= required_length - tolerance
                for path_edges, weight in zip(paths_edges, weights)
            ):
                utils.logger.error(f"{__name__}: The subpath constraint {constraint} is not covered by a solution path of weight at least {min_weight}.")
                return False

        return True

    def _encode_edge_position_variables(self):

        ###############################
        #                             #
        # Encoding position variables #
        #                             #
        ###############################

        # edge_position_vars[(u, v, i)] = position (i.e., index) 
        # of the edge (u, v) in the path i, starting from position 0. 
        # The variables are on the edges of the model graph, whose lengths are the total lengths of the edges of
        # self.G for which they stand; the upper bounds are the same as for self.G.
        if self.encode_edge_position or self.encode_path_length:
            max_length = self.G.number_of_nodes()
            if self.length_attr is not None:
                max_length = sum(self.solver.number(self.G[u][v].get(self.length_attr, 1)) for (u,v) in self.G.edges())
            edge_length = {edge: self._get_model_edge_length(edge) for edge in self.G_model.edges()}

        if self.encode_edge_position:
            self._model_edge_position_vars = self.solver.add_variables(
                self.edge_indexes, name_prefix="position", lb=0, ub=max_length, var_type="integer"
            )
            for i in range(self.k):
                for (u,v) in self.G_model.edges():
                    self.solver.add_constraint(
                        self._model_edge_position_vars[(u, v, i)] 
                            == self.solver.quicksum(
                                self._model_edge_vars[(edge[0], edge[1], i)] 
                                * edge_length[edge]
                                for edge in self.G_model.reachable_edges_rev_from[u]
                                ),
                        name=f"position_u={u}_v={v}_i={i}"
                    )

        # path_length_vars[(i)] = length of path i
        if self.encode_path_length:
            # (the lengths of the edges need not be integers)
            integer_lengths = all(length == int(length) for length in edge_length.values())
            self.path_length_vars = self.solver.add_variables(
                self.path_indexes, name_prefix="path_length", lb=0, ub=max_length, var_type="integer" if integer_lengths else "continuous"
            )
            for i in range(self.k):
                self.solver.add_constraint(
                    self.path_length_vars[(i)] 
                        == self.solver.quicksum(
                            self._model_edge_vars[(edge[0], edge[1], i)] 
                            * edge_length[edge]
                            for edge in self.G_model.edges()
                            ),
                    name=f"path_length_constr_i={i}"
                )

    def _get_safe_lists(self):
        """
            Build and return the aggregated list of "safe" edge/path constraints used by optimization.

            This method combines multiple optional sources into a single list:

                - `self.external_safe_paths` (if provided),
                - safe paths computed when `self.optimize_with_safe_paths` is enabled,
                - maximal safe sequences via dominators when `self.optimize_with_safe_sequences` is enabled,
                - safe sequences derived by extending each subpath constraint in `self.subpath_constraints` when `self.optimize_with_subpath_constraints_as_safe_sequences` is enabled 
                (only if every edge of every constraint must be covered, see `_full_coverage_of_constraints()`: a zero-length edge
                under coverage by length 1 need not be).

            If `self.trusted_edges_for_safety` is not set, a warning is logged.

            Returns:
                    list: A concatenated list of safe path/sequence collections to be used by downstream optimization routines. If no safe paths or sequences are generated, returns an empty list.
        """

        # The safe lists are computed on the model graph self.G_model (which is self.G, or its contraction),
        # from the trusted edges, external safe paths and subpath constraints mapped to it (see _contract_graph())
        safe_lists = []
        
        if self._external_safe_paths_model is not None:
            safe_lists += self._external_safe_paths_model

        if self.trusted_edges_for_safety is None:
            utils.logger.warning(f"{__name__}: No trusted edges provided for safety optimizations.")

        if self.optimize_with_safe_paths:
            safe_lists += safetypathcovers.safe_paths(
                G=self.G_model,
                edges_to_cover=self._trusted_edges_for_safety_model,
                no_duplicates=False,
                threads=self.threads,
            )
            self.solve_statistics["optimizations_applied"].add("optimize_with_safe_paths")

        if self.optimize_with_safe_sequences:
            safe_lists += safetypathcoverscycles.maximal_safe_sequences_via_dominators(
                G=self.G_model,
                X=self._trusted_edges_for_safety_model,
            )
            self.solve_statistics["optimizations_applied"].add("optimize_with_safe_sequences")

            # The paths safe for all flows near the flow values (the error models, see utils/objectivebound.py)
            if self.solve_statistics.get("flow_trusted_edges"):
                safe_lists += self._map_safe_paths_to_model(self._find_flow_trusted_paths(self.solve_statistics["objective_upper_bound"]))

        if self.optimize_with_subpath_constraints_as_safe_sequences and len(self.subpath_constraints) > 0:
            # (C1: with coverage by length 1, a zero-length constraint edge need not be covered)
            if self._full_coverage_of_constraints():
                safe_lists += safetypathcovers.safe_sequences(
                    G=self.G_model,
                    edges_or_subpath_constraints_to_cover=self._get_input_subpath_constraints_model(),
                    no_duplicates=False,
                    threads=self.threads,
                )
                self.solve_statistics["optimizations_applied"].add("optimize_with_subpath_constraints_as_safe_sequences")

        return safe_lists

    def _map_safe_paths_to_model(self, paths: list) -> list:
        """The paths (lists of edges of `self.G`) as lists of edges of the model graph (see `_contract_graph()`)."""
        mapped = [self.contraction.map_edge_sequence(path) for path in paths]
        return [path for path in mapped if len(path) > 0]

    def _compute_safe_lists(self):
        """
        Computes the safe lists (see `_get_safe_lists`) into `self.safe_lists`.

        If `optimize_with_safety_as_subpath_constraints` is set, the safe lists are also added to the subpath constraints.
        Thus, this method must be called before encoding the paths and the subpath constraints.

        The safe lists are lists of edges of the model graph `self.G_model` (see `_contract_graph()`). Thus, the
        subpath constraints `self.subpath_constraints[j]` with `j >= self.num_input_subpath_constraints` are also lists
        of edges of the model graph, while those given as input are lists of edges of `self.G`.
        """

        if self.is_solved():
            return

        # Paths with different given weights are not interchangeable, so we cannot fix the safe lists to specific paths.
        # We can use them only as subpath constraints, which hold whatever the path weights.
        if self.given_weights is not None and not self.optimize_with_safety_as_subpath_constraints:
            self.safe_lists = []
            utils.logger.debug(f"{__name__}: The paths have given weights, so the safe lists are not fixed to paths.")
            return

        self.safe_lists = self._get_safe_lists()

        # The R_agg safe paths join the safe lists, before the selection of the lists fixed to layers. R_agg runs within
        # the model's time limit: the time it takes is subtracted from the time limit of the solver (E35).
        given_weights_safety_start = time.perf_counter()
        self.safe_lists += self._compute_given_weights_safety(self.safe_lists)
        if self.solve_statistics.get("given_weights_safety_time") is not None and self.solver is not None:
            model_time_limit = self.solver_options.get("time_limit", sw.SolverWrapper.time_limit)
            if model_time_limit != float("inf"):
                elapsed = time.perf_counter() - given_weights_safety_start
                self.solver.set_time_limit(max(0.1, model_time_limit - elapsed))

        if self.optimize_with_safety_as_subpath_constraints:
            self.subpath_constraints += self.safe_lists
            self.solve_statistics["optimizations_applied"].add("optimize_with_safety_as_subpath_constraints")

    # ------------------------------------------------------------------ given-weights safety (R_agg)
    def _init_given_weights_safety_options(self, optimization_options: dict):
        """Reads and checks the options of the given-weights safety (see `_compute_given_weights_safety`)."""
        cls = type(self)
        self.optimize_with_given_weights_safety = optimization_options.get("optimize_with_given_weights_safety", None)
        if self.optimize_with_given_weights_safety is not None and not isinstance(self.optimize_with_given_weights_safety, bool):
            utils.logger.error(f"{__name__}: optimize_with_given_weights_safety must be None, True or False, not {self.optimize_with_given_weights_safety!r}")
            raise ValueError(f"optimize_with_given_weights_safety must be None, True or False, not {self.optimize_with_given_weights_safety!r}")
        self.given_weights_safety_time_limit = optimization_options.get("given_weights_safety_time_limit", cls.given_weights_safety_time_limit)
        self.given_weights_safety_min_size = optimization_options.get("given_weights_safety_min_size", cls.given_weights_safety_min_size_default)
        self.given_weights_safety_deferral_time = optimization_options.get(
            "given_weights_safety_deferral_time", self._given_weights_safety_deferral_default())
        for key in ("given_weights_safety_time_limit", "given_weights_safety_min_size", "given_weights_safety_deferral_time"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
                utils.logger.error(f"{__name__}: {key} must be a non-negative number, not {value!r}")
                raise ValueError(f"{key} must be a non-negative number, not {value!r}")
        # Set by _compute_given_weights_safety when R_agg is deferred to after a first solve without it
        self._given_weights_safety_deferred = False
        # The R_agg safe paths (lists of edges of self.G) and the certified optimal paths (lists of edges of G_model)
        self.given_weights_safety_paths = []
        self._given_weights_safety_certificate = None

    def _freeze_init_kwargs(self):
        """Copies the inputs of a model that may be rebuilt later (once), preserving the identity of the nodes across the graph and constraints."""
        if getattr(self, "_init_kwargs_are_frozen", False):
            return
        graph = self._init_kwargs["G"]
        memo = {id(node): node for node in graph}
        memo[id(graph)] = graph.copy()
        self._init_kwargs = copy.deepcopy(self._init_kwargs, memo)
        self._init_kwargs_are_frozen = True

    def _given_weights_safety_deferral_default(self) -> float:
        """The default of `given_weights_safety_deferral_time` (child classes override it)."""
        return type(self).given_weights_safety_deferral_time_default

    def _given_weights_safety_instance(self):
        """
        Child classes supporting the given-weights safety (see `flowpaths/utils/givenweightssafety.py`) return here the
        keyword arguments of `ModelGivenWeightsSafety` describing their instance on the model graph (except `D`, `k`,
        `known_safe_lists`, `solver_options` and `time_limit`), or a string with the reason why it does not apply.
        """
        return "not supported by this model"

    def _given_weights_safety_default(self) -> tuple:
        """The rule of the option `optimize_with_given_weights_safety = None`: `(on, reason)` (child classes override it)."""
        return False, "off by default for this model"

    def _given_weights_safety_budget(self) -> float:
        """The time budget of R_agg: `given_weights_safety_time_limit`, but at most a quarter of the model's time limit."""
        model_time_limit = self.solver_options.get("time_limit", sw.SolverWrapper.time_limit)
        if model_time_limit == float("inf"):
            return self.given_weights_safety_time_limit
        return min(self.given_weights_safety_time_limit, 0.25 * model_time_limit)

    def _compute_given_weights_safety(self, known_safe_lists: list) -> list:
        """
        The option `optimize_with_given_weights_safety` (R_agg, see `flowpaths/utils/givenweightssafety.py`): computes
        the paths contained in a positive-weight path of every solution of objective at most the upper bound U, records
        them in `self.given_weights_safety_paths` (as lists of edges of `self.G`), and returns them (as lists of edges of
        the model graph). If the lower bound OPT(R_agg) reaches U, the heuristic solution is optimal: its paths are then
        fixed to the layers (see `_get_paths_to_fix_from_safe_lists`). If U is improved by its heuristic, the safe
        sequences of the trusted edges T(U) of the new U are returned too. The decision is in
        `solve_statistics["given_weights_safety"]`, the outcome in the keys `given_weights_safety_*`.
        """
        self._given_weights_safety_certificate = None
        self.given_weights_safety_paths = []
        stats = self.solve_statistics
        option = self.optimize_with_given_weights_safety

        def skip(reason):
            stats["given_weights_safety"] = reason
            utils.logger.debug(f"{__name__}: given-weights safety: {reason}")
            return []

        if option is False:
            return skip("off: optimize_with_given_weights_safety = False")
        if self.given_weights is not None:
            return skip("off: the path weights are given")
        if getattr(self, "weight_type", None) != int:
            return skip("off: requires integer weights (weight_type=int)")
        if self.optimize_with_safety_as_subpath_constraints:
            return skip("off: not combined with optimize_with_safety_as_subpath_constraints")
        if self.G_model.number_of_edges() * self.k < self.given_weights_safety_min_size:
            return skip(f"off: small model ({self.G_model.number_of_edges()} edges x k = {self.k} < "
                        f"given_weights_safety_min_size = {self.given_weights_safety_min_size})")
        instance = self._given_weights_safety_instance()
        if isinstance(instance, str):
            return skip("off: " + instance)
        if option is None and getattr(self, "_loss_local_search_deferred", False):
            return skip("off: with the local search (optimize_with_loss_local_search)")
        if option is None:
            on, reason = self._given_weights_safety_default()
            if not on:
                return skip("off: " + reason)
            decision = "on: " + reason
        else:
            decision = "on: optimize_with_given_weights_safety = True"
        if self.given_weights_safety_deferral_time > 0 and hasattr(self, "_solve_given_weights_safety_deferred"):
            # R_agg costs many small ILPs: the model is first solved without it (see given_weights_safety_deferral_time)
            self._freeze_init_kwargs()
            self._given_weights_safety_deferred = True
            return skip(decision + "; deferred to after a first solve of at most "
                                   f"{self.given_weights_safety_deferral_time} s without it")
        stats["given_weights_safety"] = decision

        from flowpaths.utils import givenweightssafety as gws
        start_time = time.perf_counter()
        engine = gws.ModelGivenWeightsSafety(
            D=self.G_model, k=self.k, known_safe_lists=known_safe_lists, solution_value=gws.model_solution_value(self),
            solver_options=self.solver_options, time_limit=self._given_weights_safety_budget(), **instance)
        safe_paths = engine.compute()
        st = engine.stats
        # If the restricted master improved the upper bound U of the objective-bound trusted edges (see
        # utils/objectivebound.py), the edges trusted by the new U give more safe sequences
        extra_lists = []
        if st.get("U_source") in gws.HEURISTIC_U_SOURCES and hasattr(self, "_objective_bound_all_trusted_edges_for") \
                and self.optimize_with_safe_sequences:
            old = set(self.trusted_edges_for_safety or set())
            trusted = old | self._objective_bound_all_trusted_edges_for(engine.U)
            if trusted != old:
                extra_lists = safetypathcoverscycles.maximal_safe_sequences_via_dominators(
                    G=self.G_model, X=self.contraction.map_trusted_edges(trusted))
                stats["given_weights_safety_new_trusted_edges"] = len(trusted - old)
            extra_lists = extra_lists + self._map_safe_paths_to_model(self._find_flow_trusted_paths(engine.U))
            self._apply_flow_intervals(engine.U)
        stats["given_weights_safety_status"] = st["status"]
        stats["given_weights_safety_time"] = time.perf_counter() - start_time
        stats["given_weights_safety_ilp_calls"] = st.get("ilp_calls", 0)
        stats["given_weights_safety_upper_bound"] = engine.U
        stats["given_weights_safety_upper_bound_source"] = st.get("U_source")
        stats["given_weights_safety_lower_bound"] = engine.lower_bound
        stats["given_weights_safety_num_safe_paths"] = len(safe_paths)
        stats["given_weights_safety_certified"] = engine.certificate is not None
        if engine.certificate is not None:
            self._given_weights_safety_certificate = [list(zip(path[:-1], path[1:])) for path in engine.certificate]
        self.given_weights_safety_paths = [
            [e for edge in path for e in self.contraction.get_expansion(edge)] for path in safe_paths]
        if len(safe_paths) > 0 or engine.certificate is not None:
            stats["optimizations_applied"].add("optimize_with_given_weights_safety")
        utils.logger.info(f"{__name__}: given-weights safety: {st['status']}, {len(safe_paths)} safe paths, "
                          f"U = {engine.U}, LB = {engine.lower_bound}")
        return [list(path) for path in safe_paths] + [list(seq) for seq in extra_lists]

    def _apply_safety_optimizations(self):

        if self.is_solved():
            return

        self.paths_to_fix = []

        # If optimize_with_safety_as_subpath_constraints is set, the safe lists
        # have already been added to the subpath constraints by _compute_safe_lists()
        if not self.optimize_with_safety_as_subpath_constraints:
            self.paths_to_fix = self._get_paths_to_fix_from_safe_lists()
            self.solve_statistics["edge_variables=1"] = 0

            # iterating over safe lists
            for i in range(min(len(self.paths_to_fix), self.k)):
                # print("Fixing variables for safe list #", i)
                # iterate over the edges in the safe list to fix variables to 1
                for u, v in self.paths_to_fix[i]:
                    self.solver.add_constraint(
                        self._model_edge_vars[(u, v, i)] == 1,
                        name=f"safe_list_u={u}_v={v}_i={i}",
                    )
                    self.edges_set_to_one[(u, v, i)] = True
                    self.solve_statistics["edge_variables=1"] += 1
            if len(self.paths_to_fix) > 0:
                self.solve_statistics["optimizations_applied"].add("optimize_with_safe_lists")
            utils.logger.debug(f"{__name__}: Fixed {self.solve_statistics['edge_variables=1']} edge variables to 1 via safety optimizations.")

            self._apply_safety_optimizations_fix_zero_edges()

    def _apply_safety_optimizations_fix_zero_edges(self):
        """
        Prune layer-edge variables to zero using safe path/sequence reachability while
        preserving edges that can be part of the path/sequence or its connectors.

        For each path/sequence i in `self.paths_to_fix` we build a protection set of edges that
        must not be fixed to 0 for layer i:

        1) Protect all edges that appear in the path/sequence itself.
        2) Whole path/sequence reachability: let first_node be the first node of the path/sequence
                and last_node the last node. Protect any edge (u,v) such that
                    - u is reachable (forward) from last_node, OR
                    - v can reach (backward) first_node.
        3) Gap-bridging between consecutive edges: for every pair of consecutive
                edges whose endpoints do not match (a gap), let
                    - current_last  = end node of the first edge, and
                    - current_start = start node of the next edge.
                Protect any edge (u,v) such that
                    - u is reachable (forward) from current_last, AND
                    - v can reach (backward) current_start.

        All remaining edges (u,v) not in the protection set are fixed to 0 in
        layer i.

        Notes:
        - Requires `self.paths_to_fix` already computed and `self._model_edge_vars` created.
        """
        
        if not self.optimize_with_safe_zero_edges:
            return

        if not hasattr(self, "paths_to_fix") or self.paths_to_fix is None:
            return

        fixed_zero_count = 0
        # Ensure we don't go beyond k layers
        for i in range(min(len(self.paths_to_fix), self.k)):
            path = self.paths_to_fix[i]
            if not path or len(path) == 0:
                continue

            # Build the set of edges that should NOT be fixed to 0 for this layer i
            # Start by protecting all edges in the path itself
            protected_edges = set((u, v) for (u, v) in path if self.G_model.has_edge(u, v))

            # Also protect edges that are reachable from the last node of the path
            # or that can reach the first node of the path
            first_node = path[0][0]
            last_node = path[-1][1]
            for (u, v) in self.G_model.edges:
                if (u in self.G_model.reachable_nodes_from[last_node]) or (v in self.G_model.nodes_reaching[first_node]):
                    protected_edges.add((u, v))

            # Collect pairs of non-contiguous consecutive edges (gaps)
            gap_pairs = []
            for idx in range(len(path) - 1):
                end_prev = path[idx][1]
                start_next = path[idx + 1][0]
                # We consider all consecutive edges as gap pairs, because there could be a cycle
                # formed between them (this is not the case in DAGs)
                if end_prev != start_next:
                    gap_pairs.append((end_prev, start_next))

            # For each gap, add edges that can lie on some path bridging the gap
            for (current_last, current_start) in gap_pairs:
                for (u, v) in self.G_model.edges:
                    if (u in self.G_model.reachable_nodes_from[current_last]) and (v in self.G_model.nodes_reaching[current_start]):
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
        self.solve_statistics["optimizations_applied"].add("optimize_with_safe_zero_edges")
        self.solve_statistics["edge_variables=0"] = self.solve_statistics.get("edge_variables=0", 0) + fixed_zero_count
        utils.logger.debug(f"{__name__}: Fixed {fixed_zero_count} edge variables to 0 via reachability pruning.")

    def _get_paths_to_fix_from_safe_lists(self) -> list:
        """
        The safe lists to fix to distinct paths, chosen from `self.safe_lists` with the method `safe_lists_selection`
        (see flowpaths/utils/safeselection.py): the lists through a maximum-weight edge antichain ("antichain",
        "largest_antichain"), or an exact choice of pairwise-incompatible lists ("incompatible_count",
        "incompatible_weight", "incompatible_lex"), started from the antichain selection and never worse than it.
        """

        # If the given-weights safety proved a heuristic solution optimal, its k paths are fixed to the k layers
        if getattr(self, "_given_weights_safety_certificate", None) is not None:
            return [list(path) for path in self._given_weights_safety_certificate]

        # If we have no safe lists, we return an empty list
        if self.safe_lists is None or len(self.safe_lists) == 0:
            return []

        if self.optimize_with_safety_from_largest_antichain:
            self.solve_statistics["optimizations_applied"].add("optimize_with_safety_from_largest_antichain")

        exact = self.safe_lists_selection in safeselection.EXACT_METHODS
        # the exact selections maximizing the number of lists first start from the antichain with the most lists
        largest = self.optimize_with_safety_from_largest_antichain or (
            exact and self.safe_lists_selection != safeselection.INCOMPATIBLE_WEIGHT)
        initial = self._select_safe_list_indices_by_antichain(self.safe_lists, largest=largest)
        if not exact:
            selected = initial
        else:
            start = time.perf_counter()
            selected = safeselection.select_from_pool(
                self.G_model, self.safe_lists, initial, self.safe_lists_selection, bool(self.optimize_with_safe_zero_edges),
                time_limit=self.safe_lists_selection_time_limit, stats=self.solve_statistics,
                lengths=self._safe_list_lengths(self.safe_lists))
            self.solve_statistics["safe_lists_selection_time"] = time.perf_counter() - start
            self.solve_statistics["optimizations_applied"].add("safe_lists_selection_" + self.safe_lists_selection)
            utils.logger.debug(f"{__name__}: {self.safe_lists_selection}: {len(selected)} safe lists (antichain: {len(initial)}), status {self.solve_statistics.get('safe_lists_selection_status')}")

        paths_to_fix = [self.safe_lists[i] for i in selected]

        utils.logger.debug(f"{__name__}: paths_to_fix from safe lists SIZE: {len(paths_to_fix)}")
        utils.logger.debug(f"{__name__}: paths_to_fix from safe lists: {paths_to_fix}")

        return paths_to_fix

    def _select_safe_list_indices_by_antichain(self, safe_lists: list, largest: bool = False) -> list:
        # The indices of the safe lists to fix to distinct paths: the longest safe list through each edge of a
        # maximum-weight edge antichain, where every edge weighs the length of the longest safe list through it (with
        # `largest`, of an edge antichain with the most edges, and then of maximum weight).

        # (the lengths are numbers of edges of self.G, see _safe_list_lengths)
        safe_list_lengths = self._safe_list_lengths(safe_lists)

        large_constant = 0
        if largest:
            large_constant = self.G.number_of_edges() * self.G.number_of_edges()

        longest_safe_list = dict()
        for i, safe_list in enumerate(safe_lists):
            for edge in safe_list:
                if edge not in longest_safe_list:
                    longest_safe_list[edge] = i
                elif safe_list_lengths[longest_safe_list[edge]] < safe_list_lengths[i]:
                    longest_safe_list[edge] = i

        len_of_longest_safe_list = {
            edge: large_constant + safe_list_lengths[longest_safe_list[edge]]
            for edge in longest_safe_list
        }

        _, edge_antichain = self.G_model.compute_max_edge_antichain(
            get_antichain=True, weight_function=len_of_longest_safe_list
        )
        utils.logger.debug(f"{__name__}: edge_antichain from safe lists SIZE: {len(edge_antichain)}")

        return [longest_safe_list[edge] for edge in edge_antichain if edge in longest_safe_list]
    
    def _apply_symmetry_breaking_lexicographic_paths(self):
        """
        Add constraints that break symmetry among paths that are not already ordered through the safety optimisations.

        Imposes a lexicographic ordering x^i >=_lex x^{i-1} on the binary edge vectors of
        consecutive free paths with O(|E| * k) constraints.

        If the paths have given weights (`given_weights`), then only paths with equal given weights are interchangeable.
        In this case, the lexicographic ordering is imposed only between consecutive paths with the same given weight.
        In the following, (i-1, i) then denotes such a pair of paths, which are not necessarily consecutive.

        For each consecutive free pair of paths (i-1, i) and each edge position p:

        - tied[(p, i)] = 1 iff paths i-1 and i agree on all edges before position p
        - diff[(p, i)] >= |x[edge_p, i] - x[edge_p, i-1]|  (unsigned difference)

        tied[(0, i)] = 1, per definition, so only p = 1..m are variables.

        Constraints per position p, per pair (i-1, i):
          (1) x[p,i] - x[p,i-1]         >= tied[p,i] - 1          (lex: if still tied, can't decrease)
          (2) diff[p,i]                 >= x[p,i] - x[p,i-1]      (diff captures increase)
          (3) diff[p,i]                 >= x[p,i-1] - x[p,i]      (diff captures decrease)
          (4) tied[p+1,i]               <= tied[p,i]              (monotone: once untied, stays untied)
          (5) tied[p+1,i] + diff[p,i]   <= 1                      (tie breaks on any difference)
          (6) tied[p+1,i]               >= tied[p,i] - diff[p,i]  (tie persists when equal)
        """
        if self.is_solved():
            return
        
        if not self.optimize_with_symmetry_breaking_lexicographic_paths:
            return    

        utils.logger.info(f"{__name__}: Applying symmetry breaking (lex, tie-propagation). Solver size before: {len(self.solver.get_all_variable_names())}")

        edge_list = list(self.G_model.edges())
        m = len(edge_list)

        # We store the number of paths that have already been fixed (e.g. by the safety optimizations)
        if hasattr(self, "paths_to_fix") and self.paths_to_fix is not None:
            n_fixed = len(self.paths_to_fix)

        # previous_path[i] is the path that path i is ordered after
        if self.given_weights is None:
            previous_path = {i: i - 1 for i in range(n_fixed + 1, self.k)}
        else:
            # Only paths with equal given weights are interchangeable, so we order only these
            previous_path = {}
            last_path_with_weight = {}
            for i in range(n_fixed, self.k):
                if self.given_weights[i] in last_path_with_weight:
                    previous_path[i] = last_path_with_weight[self.given_weights[i]]
                last_path_with_weight[self.given_weights[i]] = i
        free_pair_indices = list(previous_path.keys())

        self.solve_statistics["optimizations_applied"].add("optimize_with_symmetry_breaking_lexicographic_paths")
        if len(free_pair_indices) >= 1:
            utils.logger.info(f"{__name__}: Symmetry breaking: breaking symmetry between {len(free_pair_indices)} path pairs")
        else:
            utils.logger.info(f"{__name__}: Symmetry breaking: no free path pairs to order.")
            return

        # sym_tied[(p, i)]: 1 iff paths i-1 and i agree on edges 0..p-1.
        # p=0 is always 1 (constant), so variables run from p=1 to p=m.
        tied_indexes = [(p, i) for i in free_pair_indices for p in range(1, m + 1)]
        self.symmetry_tied_vars = self.solver.add_variables(
            tied_indexes, name_prefix="sym_tied", lb=0, ub=1, var_type="binary"
        )

        # sym_diff[(p, i)]: |x[edge_p, i] - x[edge_p, i-1]|, one per edge position.
        diff_indexes = [(p, i) for i in free_pair_indices for p in range(m)]
        self.symmetry_diff_vars = self.solver.add_variables(
            diff_indexes, name_prefix="sym_diff", lb=0, ub=1, var_type="binary"
        )

        for i in free_pair_indices:
            for p, (u, v) in enumerate(edge_list):
                x_i   = self._model_edge_vars[(u, v, i)]
                x_im1 = self._model_edge_vars[(u, v, previous_path[i])]
                diff   = self.symmetry_diff_vars[(p, i)]
                # tied[0] = 1 is a constant; for p >= 1 use the variable
                tied_p  = 1 if p == 0 else self.symmetry_tied_vars[(p, i)]
                tied_p1 = self.symmetry_tied_vars[(p + 1, i)]

                # (1) lex: if still tied at p, x[i] cannot go below x[i-1]
                self.solver.add_constraint(
                    x_i - x_im1 >= tied_p - 1,
                    name=f"sym_lex_p={p}_i={i}",
                )
                # (2) diff captures increase
                self.solver.add_constraint(
                    diff >= x_i - x_im1,
                    name=f"sym_diff_up_p={p}_i={i}",
                )
                # (3) diff captures decrease
                self.solver.add_constraint(
                    diff >= x_im1 - x_i,
                    name=f"sym_diff_dn_p={p}_i={i}",
                )
                # (4) tied is monotone
                self.solver.add_constraint(
                    tied_p1 <= tied_p,
                    name=f"sym_tied_mono_p={p}_i={i}",
                )
                # (5) tie breaks on any difference
                self.solver.add_constraint(
                    tied_p1 + diff <= 1,
                    name=f"sym_tied_break_p={p}_i={i}",
                )
                # (6) tie persists when equal
                self.solver.add_constraint(
                    tied_p1 >= tied_p - diff,
                    name=f"sym_tied_persist_p={p}_i={i}",
                )

        utils.logger.info(f"{__name__}: Solver size after: {len(self.solver.get_all_variable_names())}")
    
    def _check_valid_subpath_constraints(self):
        """
        Checks if the subpath constraints are valid.

        Parameters
        ----------
        - subpath_constraints (list): The subpath constraints to be checked.

        Returns
        ----------
        - True if the subpath constraints are valid, False otherwise.

        The method checks if the subpath constraints are valid by ensuring that each subpath
        is a valid path in the graph.
        """

        # Check that self.subpath_constraints is a list of lists
        if not all(isinstance(subpath, list) for subpath in self.subpath_constraints):
            utils.logger.error(f"{__name__}: subpath_constraints must be a list of lists of edges.")
            raise ValueError("subpath_constraints must be a list of lists of edges.")

        for subpath in self.subpath_constraints:
            # Check that each subpath has at least one edge
            if len(subpath) == 0:
                utils.logger.error(f"{__name__}: subpath {subpath} must have at least 1 edge.")
                raise ValueError(f"Subpath {subpath} must have at least 1 edge.")
            # Check that each subpath is a list of tuples of two nodes (edges)
            if not all(isinstance(e, tuple) and len(e) == 2 for e in subpath):
                utils.logger.error(f"{__name__}: each subpath must be a list of edges, where each edge is a tuple of two nodes.")
                raise ValueError("Each subpath must be a list of edges, where each edge is a tuple of two nodes.")
            # Check that each edge in the subpath is in the graph
            for e in subpath:
                if not self.G.has_edge(e[0], e[1]):
                    utils.logger.error(f"{__name__}: subpath {subpath} contains the edge {e} which is not in the graph.")
                    raise ValueError(f"Subpath {subpath} contains the edge {e} which is not in the graph.")

    def _encode_edge_multiplicity_product(self, u, v, i, product_var, weight_var, weight_ub, name: str,
                                          product_ub=None, integer_ub=None):
        # edge_vars are binary: a McCormick product (see flowpaths/utils/weightproducts.py)
        self.solver.add_binary_continuous_product_constraint(
            binary_var=self._model_edge_vars[(u, v, i)], continuous_var=weight_var, product_var=product_var,
            lb=0, ub=weight_ub, name=name, product_ub=product_ub)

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

        # If we already received an external solution, we don't need to solve the model
        if self.external_solution_paths is not None:
            utils.logger.info(f"{__name__}: no need to solve, we have an external solution.")
            self._is_solved = True
            return True

        # The rows of the product flow conservation, if on (see flowpaths/utils/productflowconservation.py)
        self._finalize_product_flow_conservation()

        # self.write_model(f"model-{self.id}.lp")
        start_time = time.perf_counter()
        self.solver.optimize()
        self.solve_statistics[f"milp_solve_time_for_num_paths_{self.k}"] = (
            time.perf_counter() - start_time
        )

        self.solve_statistics[f"milp_solver_status_for_num_paths_{self.k}"] = (
            self.solver.get_model_status()
        )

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

    def _store_incumbent_solution(self):
        """Capture the current solver incumbent into dedicated instance variables."""
        self._incumbent_edge_vars_sol = self.solver.get_values(self._model_edge_vars, binary_values=True)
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

    def get_solution_paths(self) -> list:
        """
        Retrieves the solution paths from the graph.

        This method returns the solution paths either from the external solution paths
        if they are provided at initialization time, or by calculating them based on the
        edge variable solutions.

        Returns
        ----------
        - A list of paths, where each path is represented as a list of vertices.
        """
        if self.external_solution_paths is not None:
            return self.external_solution_paths

        if self._model_edge_vars_sol == {}:
            self._model_edge_vars_sol = self.solver.get_values(self._model_edge_vars, binary_values=True)

        return self._decode_solution_paths_from_values(self._model_edge_vars_sol)

    def get_incumbent_solution_paths(self) -> list:
        if not self.has_incumbent_solution():
            raise Exception("No incumbent solution stored.")
        return self._decode_solution_paths_from_values(self._incumbent_edge_vars_sol)

    def _decode_solution_paths_from_values(self, edge_values) -> list:
        """
        Decode source-to-sink paths from edge binary values for all layers. The values are those of the edges of the
        model graph, and the paths are expanded to paths of `self.G` (see `_contract_graph()`).
        """

        G = self.G_model
        paths = []
        for i in range(self.k):
            vertex = G.source
            # checking if there is a path from source to sink
            found_path = False
            for out_neighbor in G.successors(vertex):
                if edge_values[(str(vertex), str(out_neighbor), i)] == 1:
                    found_path = True
                    break
            if not found_path:
                path = []
                paths.append(path)
                # print("Warning: No path found for path index", i)
            else:
                path = [vertex]
                while vertex != G.sink:
                    for out_neighbor in G.successors(vertex):
                        if edge_values[(str(vertex), str(out_neighbor), i)] == 1:
                            vertex = out_neighbor
                            break
                    path.append(vertex)
                if len(path) < 2:
                    utils.logger.error(f"{__name__}: Something went wrong, solution path {path} has less than 2 vertices. This should not happen. Make sure the stDAG has no edge from global source {G.source} to global sink {G.sink}.")
                    raise Exception(f"Something went wrong, solution path {path} has less than 2 vertices. This should not happen. Make sure the stDAG has no edge from global source {G.source} to global sink {G.sink}.")

                # From the model graph to self.G
                path = self.contraction.expand_path(path)

                # We remove the first and the last vertex, because
                # these are the global source and the global sink introduced by stDAG
                paths.append(path[1:-1])

        return paths

    @abstractmethod
    def is_valid_solution(self) -> bool:
        """
        Implement this class in the child class to perform a basic check whether the solution is valid.
        
        If you cannot perform such a check, provide an implementation that always returns True.
        """
        pass

    def verify_edge_position(self):
        
        if not self.encode_edge_position:
            return True
        
        self.check_is_solved()

        paths = self.get_solution_paths()

        edge_position_sol = self.solver.get_values(self._model_edge_position_vars)

        for path_index, path in enumerate(paths):
            current_edge_position = 0
            if self.contraction.is_identity:
                path_temp = [self.G.source] + path
            else:
                # The position variables are on the edges of the model graph
                path_temp = self.contraction.contract_path([self.G.source] + path + [self.G.sink]) if len(path) > 0 else []
            for (u,v) in zip(path_temp[:-1], path_temp[1:]):
                if round(edge_position_sol[(str(u), str(v), path_index)]) != current_edge_position:
                    return False
                current_edge_position += self._get_model_edge_length((u, v))
        return True
    
    def verify_path_length(self):
        
        if not self.encode_path_length:
            return True
        
        self.check_is_solved()

        paths = self.get_solution_paths()

        path_length_sol = self.solver.get_values(self.path_length_vars)

        for path_index, path in enumerate(paths):
            if len(path) > 0:
                path_temp = [self.G.source] + path + [self.G.sink]            
                path_length = 0
                for (u,v) in zip(path_temp[:-1], path_temp[1:]):
                    path_length += self.G[u][v].get(self.length_attr, 1)   

                if abs(path_length_sol[(path_index)] - path_length) > 0.001 * max(1, path_length):
                    return False
    
    
        return True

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

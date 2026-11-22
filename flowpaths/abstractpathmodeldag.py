import networkx as nx
import flowpaths.stdag as stdag
import flowpaths.abstractsourcesinkmodel as abstractsourcesinkmodel
from flowpaths.utils import safetypathcovers
from flowpaths.utils import safetypathcoverscycles
from flowpaths.utils import solverwrapper as sw
from flowpaths.utils import optimizationoptions
from flowpaths.utils import contraction
from flowpaths.utils import preprocessingcache
from flowpaths.utils import flowtigs
from flowpaths.utils import safeselection
from flowpaths.utils import safetyproducers
from flowpaths.utils import fdscsafety
from flowpaths.utils import safetypropagation
from flowpaths.utils import constraintgaps
from flowpaths.utils import subpathused
import flowpaths.utils as utils
import time
import copy
import math

def objective_cutoff_solver_options(model) -> dict:
    """
    The solver options of the main (M)ILP of `model`: its `solver_options`, plus the solver option `objective_cutoff`
    if the optimization option `"objective_cutoff"` is set and the model supports it (class attribute
    `supports_objective_cutoff`, a linear objective to minimize). Set by
    [NumPathsOptimization](numpathsoptimization.md) when it stops on the solver's bounds: the model with k + 1 paths
    only needs to tell whether a solution below the threshold of the stopping rule exists (infeasible: the rule holds),
    and, if so, its optimum. The cutoff is passed only to the main solver, never to the small (M)ILPs of the
    heuristics, nor to the models of the components (see utils/componentsplit.py).
    """
    options = dict(model.solver_options or {})
    optimization_options = getattr(model, "optimization_options", None) or {}
    cutoff = optimization_options.get("objective_cutoff", None)
    if cutoff is not None and getattr(model, "supports_objective_cutoff", False):
        options["objective_cutoff"] = float(cutoff)
        if isinstance(getattr(model, "solve_statistics", None), dict):
            model.solve_statistics["objective_cutoff"] = float(cutoff)
    # The objective target (stop at the first solution within it, a lower bound valid for the model), same conditions
    target = optimization_options.get("objective_target", None)
    if target is not None and getattr(model, "supports_objective_cutoff", False):
        options["objective_target"] = float(target)
        if isinstance(getattr(model, "solve_statistics", None), dict):
            model.solve_statistics["objective_target"] = float(target)
    return options


class AbstractPathModelDAG(abstractsourcesinkmodel.AbstractSourceSinkModel):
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
    # How the safe lists fixed to distinct layers are chosen (see flowpaths/utils/safeselection.py): "antichain" (the
    # default), "largest_antichain" (= optimize_with_safety_from_largest_antichain), or an exact choice of pairwise-
    # incompatible lists, "incompatible_count", "incompatible_weight" or "incompatible_lex", within a time limit
    safe_lists_selection = safeselection.safe_lists_selection
    safe_lists_selection_time_limit = safeselection.safe_lists_selection_time_limit
    # Off by default: in our experiments, the lexicographic ordering of the paths did not speed up the solvers,
    # and often slowed them down (e.g., with Gurobi on kLeastAbsErrors and MinFlowDecomp).
    optimize_with_symmetry_breaking_lexicographic_paths = False
    # Off by default: in our experiments, ordering the paths by weight helped MinFlowDecomp with HiGHS a bit, 
    # but slowed down kLeastAbsErrors (see _apply_symmetry_breaking_weight_order)
    optimize_with_symmetry_breaking_weight_order = False
    # Off by default: order the free paths by the edge they use in a level cut (crossed exactly once by every path), see
    # _apply_symmetry_breaking_cut_order; with the weight order, ties are broken by weight
    optimize_with_symmetry_breaking_cut_order = False
    # Off by default: in a DAG, these constraints are implied by the linear relaxation,
    # so they cannot improve its bound (see _apply_lp_tightening_constraints).
    optimize_with_lp_tightening_constraints = False
    # The child classes with path weights bound them by the maximum edge flow, instead of a looser bound (see _get_path_weights_ub)
    optimize_with_tight_weight_bounds = True
    # For float path weights, the default minimum weight of a path covering a subpath constraint is this multiple of the
    # solver tolerance (a smaller minimum weight is not enforced by the solvers); for int path weights it is 1
    subpath_constraints_min_weight_tolerance_factor = 100
    # Filling the gaps of the subpath constraints that have a unique bridge (see flowpaths/utils/constraintgaps.py):
    # exact; makes e.g. the node-path constraints of NodeExpandedDiGraph contiguous
    optimize_with_constraint_gap_filling = False
    # Contraction of the graph before building the (M)ILP (see flowpaths/utils/contraction.py)
    optimize_with_unitig_contraction = False
    optimize_with_y_to_v_contraction = False
    # Whether the child class supports the contraction, that is, whether it encodes its edge terms via
    # self.contraction.get_terms() on the edges of self.G_model (the child classes that do not support it
    # are always built on the uncontracted graph)
    supports_contraction = False
    # Given-weights safety (R_agg, see flowpaths/utils/givenweightssafety.py): off by default; the child classes
    # supporting it implement _given_weights_safety_instance()
    optimize_with_given_weights_safety = False
    given_weights_safety_time_limit = 30.0
    # R_agg is skipped on the models whose (model graph edges) x k is below this size (0: never skipped)
    given_weights_safety_min_size = 0
    # Deferral of R_agg (notes/38): if > 0, the model is first built and solved without R_agg for at most this many
    # seconds (and at most 10% of its time limit); only if that does not solve it, it is rebuilt with R_agg (models with
    # the objective-bound mixin, see ObjectiveBoundTrustedEdgesMixin._solve_given_weights_safety_deferred). 0: off
    given_weights_safety_deferral_time = 0
    # Product flow conservation (see flowpaths/utils/productflowconservation.py): for every path i and product family
    # (the weights, and e.g. the slacks of kMinPathError), the products c_i * x(e, i) form a flow of value c_i
    optimize_with_product_flow_conservation = False
    # Flow-safe paths (Khan et al.) and flowtigs (see flowpaths/utils/flowtigs.py), for the child classes declaring
    # _exact_flow_edges() (kFlowDecomp)
    optimize_with_flow_safe_paths = True
    optimize_with_flowtigs = flowtigs.optimize_with_flowtigs
    # Flow-safe sequences (research prototype, see flowpaths/research/flowsafesequences.py): the safe lists of the pool
    # extended to maximal flow-safe (gapped) sequences, for the child classes declaring _exact_flow_edges(), on DAGs
    optimize_with_flow_safe_sequences = False
    flow_safe_sequences_seeds = "all"
    flow_safe_sequences_time_limit = 30.0
    # Pool producers and extension (see flowpaths/utils/safetyproducers.py): the k-cover safe lists (Caceres et al.,
    # TCBB 2022, on the cover graph of the trusted edges; k-dependent) and the extension of every list of the pool by
    # edge dominators, post-dominators and gap bridges (then the lists contained in others are removed)
    optimize_with_k_cover_safety = safetyproducers.DEFAULT_K_COVER_SAFETY
    k_cover_safety_time_limit = safetyproducers.DEFAULT_K_COVER_SAFETY_TIME_LIMIT
    k_cover_safety_max_arcs = safetyproducers.DEFAULT_K_COVER_SAFETY_MAX_ARCS
    optimize_with_safe_lists_extension = safetyproducers.DEFAULT_EXTENSION
    # The safe paths of R_struct(k) with the subpath constraints and the known safe lists (k-dependent): by minimum
    # flows (flowpaths/utils/constrainedcovers.py, engine "flow") or by the ILP group testing of
    # flowpaths/research/coversafety.py (engine "ilp", the research prototype)
    optimize_with_cover_safety = safetyproducers.DEFAULT_COVER_SAFETY
    cover_safety_time_limit = safetyproducers.DEFAULT_COVER_SAFETY_TIME_LIMIT
    cover_safety_gate = safetyproducers.DEFAULT_COVER_SAFETY_GATE
    cover_safety_engine = safetyproducers.DEFAULT_COVER_SAFETY_ENGINE

    def __init__(
        self,
        G: stdag.stDAG,
        k: int,
        subpath_constraints: list = [],
        subpath_constraints_coverage: float = 1,
        subpath_constraints_coverage_length: float = None,
        subpath_constraints_min_weight: float = None,
        subpath_constraints_used: float = 1,
        subpath_constraints_used_length: float = None,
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

        - `subpath_constraints_used: float`, optional

            The fraction of the subpath constraints (by number) that must be *used*, i.e. each covered (with the required
            coverage) by some solution path of weight at least `subpath_constraints_min_weight` (Bedaux's "p-used"). Defaults to 1
            (all). See [`flowpaths.utils.subpathused`](subpath-constraints.md#4-using-only-a-fraction-of-the-constraints).

        - `subpath_constraints_used_length: float`, optional

            The same, by length: the used constraints must make up at least this fraction of the total length of the
            constraints (the length of a constraint is the sum of the lengths `length_attr` of its edges). Defaults to `None`;
            if set, `length_attr` must be set, and `subpath_constraints_used` cannot be set.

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

        # Partially used subpath constraints (see flowpaths/utils/subpathused.py): the weight of every input constraint in
        # the requirement (computed before the gap filling below, which changes the lengths but not which paths cover a
        # constraint), the requirement, and whether some constraint may be left out (otherwise this is the default model)
        self.subpath_constraints_used = subpath_constraints_used
        self.subpath_constraints_used_length = subpath_constraints_used_length
        self._subpath_constraints_used_weights = []
        self._subpath_constraints_used_required = 0.0
        self._subpath_constraints_relaxed = False
        if len(self.subpath_constraints) > 0:
            subpathused.validate(subpath_constraints_used, subpath_constraints_used_length, self.length_attr, type(self).__name__)
            self._subpath_constraints_used_weights = subpathused.constraint_weights(
                self.G, self.subpath_constraints, self.length_attr, by_length=subpath_constraints_used_length is not None)
            self._subpath_constraints_used_required, self._subpath_constraints_relaxed = subpathused.requirement(
                self._subpath_constraints_used_weights, subpath_constraints_used, subpath_constraints_used_length)
        # Which input constraints may be left out (the forced ones become hard, see _apply_forced_used_constraints)
        self._subpath_constraints_soft = [self._subpath_constraints_relaxed] * len(self.subpath_constraints)

        # The gaps of the subpath constraints with a unique bridge are filled (exact, see flowpaths/utils/constraintgaps.py),
        # only with full coverage (with partial coverage, more edges would change the fraction to cover). This is exact
        # also with partially used constraints: a path covers the filled constraint iff it covers the constraint.
        self._constraint_gap_filling_stats = None
        if (optimization_options or {}).get("optimize_with_constraint_gap_filling", AbstractPathModelDAG.optimize_with_constraint_gap_filling) \
                and len(self.subpath_constraints) > 0 and subpathused.full_coverage(self.G, self.subpath_constraints, self.subpath_constraints_coverage, self.subpath_constraints_coverage_length, self.length_attr) and constraintgaps.has_gaps(self.subpath_constraints):
            self.subpath_constraints, self._constraint_gap_filling_stats = constraintgaps.fill_unique_gaps(
                self.G, self.subpath_constraints)
        # The input constraints and their requirement, for the checks of the solutions (_subpath_constraints_used_flags)
        self._subpath_constraints_original = (list(self.subpath_constraints), list(self._subpath_constraints_used_weights),
                                              self._subpath_constraints_used_required, self._subpath_constraints_relaxed)

        self.subpath_constraints_min_weight = subpath_constraints_min_weight
        if self.subpath_constraints_min_weight is not None and self.subpath_constraints_min_weight < 0:
            utils.logger.error(f"{__name__}: subpath_constraints_min_weight must be non-negative, not {self.subpath_constraints_min_weight}")
            raise ValueError(f"subpath_constraints_min_weight must be non-negative, not {self.subpath_constraints_min_weight}")

        self.solve_statistics = solve_statistics
        self.solve_statistics["optimizations_applied"] = set()
        if self._subpath_constraints_relaxed:
            self.solve_statistics["subpath_constraints_used_required"] = self._subpath_constraints_used_required
            self.solve_statistics["subpath_constraints_used_total"] = float(sum(self._subpath_constraints_used_weights))
        if self._constraint_gap_filling_stats is not None:
            self.solve_statistics["optimizations_applied"].add("optimize_with_constraint_gap_filling")
            for key in ("gaps", "gaps_filled", "constraints_contiguous", "time"):
                self.solve_statistics[f"constraint_gap_filling_{key}"] = self._constraint_gap_filling_stats[key]
        self.edge_vars = {}
        self.edge_vars_sol = {}
        # The products weight * edge_vars encoded with the core helper _encode_weight_product(), and their weights
        self._core_weight_products = {}
        self._core_path_weights = {}
        self.subpaths_vars = {}
        self.encode_edge_position = encode_edge_position
        self.encode_path_length = encode_path_length
        self.edge_position_vars = {}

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
        self.optimization_options_used_binary = bool(optimization_options.get("subpath_constraints_used_binary", subpathused.subpath_constraints_used_binary))
        self.optimize_with_constraint_clique_cuts = bool(optimization_options.get(
            "optimize_with_constraint_clique_cuts", subpathused.optimize_with_constraint_clique_cuts))
        self.optimize_with_forced_used_constraints = bool(optimization_options.get(
            "optimize_with_forced_used_constraints", subpathused.optimize_with_forced_used_constraints))
        self.trusted_edges_for_safety = optimization_options.get("trusted_edges_for_safety", None)
        self.optimize_with_safe_zero_edges = optimization_options.get("optimize_with_safe_zero_edges", AbstractPathModelDAG.optimize_with_safe_zero_edges)
        self.external_solution_paths = optimization_options.get("external_solution_paths", None)
        self.allow_empty_paths = optimization_options.get("allow_empty_paths", False)
        self.optimize_with_safety_as_subpath_constraints = optimization_options.get("optimize_with_safety_as_subpath_constraints", AbstractPathModelDAG.optimize_with_safety_as_subpath_constraints)
        self.optimize_with_safety_from_largest_antichain = optimization_options.get("optimize_with_safety_from_largest_antichain", AbstractPathModelDAG.optimize_with_safety_from_largest_antichain)
        # "largest_antichain" and optimize_with_safety_from_largest_antichain are the same selection
        self.safe_lists_selection = safeselection.resolve_method(optimization_options, self.optimize_with_safety_from_largest_antichain)
        if self.safe_lists_selection == safeselection.LARGEST_ANTICHAIN:
            self.optimize_with_safety_from_largest_antichain = True
        elif self.safe_lists_selection == safeselection.ANTICHAIN:
            self.optimize_with_safety_from_largest_antichain = False
        self.safe_lists_selection_time_limit = optimization_options.get("safe_lists_selection_time_limit", AbstractPathModelDAG.safe_lists_selection_time_limit)
        self.optimize_with_unitig_contraction = optimization_options.get("optimize_with_unitig_contraction", AbstractPathModelDAG.optimize_with_unitig_contraction)
        self.optimize_with_y_to_v_contraction = optimization_options.get("optimize_with_y_to_v_contraction", AbstractPathModelDAG.optimize_with_y_to_v_contraction)

        # The graph on which the (M)ILP is built (the model graph): G itself, or its contraction, 
        # which is computed in create_solver_and_paths(). See _contract_graph().
        self.contraction = contraction.GraphContraction.identity(self.G)
        self.G_model = self.G
        # The cache shared by the models of a loop over k, if self.G comes from it (see utils/preprocessingcache.py)
        self._preprocessing_cache = preprocessingcache.cache_for_st_graph(optimization_options, self.G)
        self.optimize_with_tight_weight_bounds = optimization_options.get("optimize_with_tight_weight_bounds", AbstractPathModelDAG.optimize_with_tight_weight_bounds)
        self.optimize_with_symmetry_breaking_weight_order = optimization_options.get("optimize_with_symmetry_breaking_weight_order", AbstractPathModelDAG.optimize_with_symmetry_breaking_weight_order)
        self.optimize_with_symmetry_breaking_cut_order = optimization_options.get("optimize_with_symmetry_breaking_cut_order", AbstractPathModelDAG.optimize_with_symmetry_breaking_cut_order)
        # (the cut, its edge ranks and the ordered pairs of layers, set by _apply_symmetry_breaking_cut_order)
        self._cut_order = None
        self.optimize_with_given_weights_safety = optimization_options.get("optimize_with_given_weights_safety", AbstractPathModelDAG.optimize_with_given_weights_safety)
        self.given_weights_safety_time_limit = optimization_options.get("given_weights_safety_time_limit", AbstractPathModelDAG.given_weights_safety_time_limit)
        self.given_weights_safety_min_size = optimization_options.get("given_weights_safety_min_size", AbstractPathModelDAG.given_weights_safety_min_size)
        self.given_weights_safety_deferral_time = optimization_options.get("given_weights_safety_deferral_time", AbstractPathModelDAG.given_weights_safety_deferral_time)
        if isinstance(self.given_weights_safety_deferral_time, bool) or not isinstance(self.given_weights_safety_deferral_time, (int, float)) \
                or not self.given_weights_safety_deferral_time >= 0:
            utils.logger.error(f"{__name__}: given_weights_safety_deferral_time must be a non-negative number, not {self.given_weights_safety_deferral_time!r}")
            raise ValueError(f"given_weights_safety_deferral_time must be a non-negative number, not {self.given_weights_safety_deferral_time!r}")
        # Set by _compute_given_weights_safety when R_agg is deferred to after a first solve without it
        self._given_weights_safety_deferred = False
        # Product flow conservation (see flowpaths/utils/productflowconservation.py)
        self._init_product_flow_conservation_options(optimization_options)
        # The R_agg safe paths and the certified optimal paths (see _compute_given_weights_safety)
        self.given_weights_safety_paths = []
        self._given_weights_safety_certificate = None
        self._given_weights_safety_key = None
        # Excess-flow cuts, weight-determining cuts (see flowpaths/utils/safetycuts.py) and safety restarts (see
        # flowpaths/utils/safetyrestarts.py), for the child classes declaring the needed hooks
        self._init_safety_cuts_options(optimization_options)
        # Path polishing of numerically invalid solutions (see AbstractSourceSinkModel._polish_invalid_solution())
        self.path_polishing = optimization_options.get("path_polishing", type(self).path_polishing)
        self.path_polishing_resolve = optimization_options.get("path_polishing_resolve", type(self).path_polishing_resolve)
        self._init_safety_restarts_options(optimization_options)
        # Flow-safe paths and flowtigs (see flowpaths/utils/flowtigs.py), for the child classes declaring _exact_flow_edges()
        self.optimize_with_flow_safe_paths = optimization_options.get("optimize_with_flow_safe_paths", type(self).optimize_with_flow_safe_paths)
        self._init_flowtigs_options(optimization_options)
        self.optimize_with_flow_safe_sequences = optimization_options.get("optimize_with_flow_safe_sequences", type(self).optimize_with_flow_safe_sequences)
        self.flow_safe_sequences_seeds = optimization_options.get("flow_safe_sequences_seeds", type(self).flow_safe_sequences_seeds)
        if self.flow_safe_sequences_seeds not in ("antichain", "all"):
            raise ValueError(f"flow_safe_sequences_seeds must be 'antichain' or 'all', not {self.flow_safe_sequences_seeds!r}")
        self.flow_safe_sequences_time_limit = optimization_options.get("flow_safe_sequences_time_limit", type(self).flow_safe_sequences_time_limit)
        safetyproducers.init_options(self, optimization_options)
        # The FDSC-safe paths (see flowpaths/utils/fdscsafety.py): the paths in every flow decomposition satisfying the
        # subpath constraints, for the models declaring _exact_flow_edges() (integer weights, contiguous constraints)
        fdscsafety.init_options(self, optimization_options)
        # Safety propagation after the anchors: A, B, C1, C3, C4, C5, witnesses (see flowpaths/utils/safetypropagation.py)
        safetypropagation.init_options(self, optimization_options)
        # With partially used constraints, the defaults of some exact options differ (see
        # subpathused.RELAXED_DEFAULTS: the layers are not fixed by the constraints, and the LP needs the tighter rows)
        if self._subpath_constraints_relaxed:
            for key, value in subpathused.RELAXED_DEFAULTS.items():
                if key not in optimization_options:
                    setattr(self, key, value)
        
        self._is_solved = False
        self._has_incumbent_solution = False
        self._incumbent_objective_value = None
        self._incumbent_edge_vars_sol = None
        if self.external_solution_paths is not None:
            self._is_solved = True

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

        self.solver = sw.SolverWrapper(**objective_cutoff_solver_options(self))

        # Partially used constraints that every considered solution uses anyway become hard (flowpaths/utils/subpathused.py)
        self._apply_forced_used_constraints()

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

        # Weight-determining cuts (see flowpaths/utils/safetycuts.py): fixings that must be known before the child class 
        # encodes its constraints (the rows with the weight variables are added in _finalize_safety_cuts())
        self._apply_exact_cut_weights_fixings()

        # Cut order before the lexicographic order (which then starts with the cut edges, see _apply_symmetry_breaking_cut_order)
        self._apply_symmetry_breaking_cut_order()
        self._apply_symmetry_breaking_lexicographic_paths()
        # C5: witness-order symmetry breaking of the free layers (see flowpaths/utils/safetypropagation.py)
        safetypropagation.apply_witness_order(self)

        self.solve_statistics["graph_width"] = self.G.get_width()
        # How k = None was set, if the child class computed the constrained width (see stDAG.get_width, E27)
        self.solve_statistics.update(getattr(self.G, "constrained_width_statistics", None) or {})
        self.solve_statistics["edge_number"] = self.G.number_of_edges()
        self.solve_statistics["node_number"] = self.G.number_of_nodes()

    def _get_y_to_v_contraction_edges_with_terms(self):
        """
        Child classes supporting the Y-to-V contraction return here the set of edges of `self.G` whose only term in
        the model is the equality "explained flow = flow value", when these equalities are implied by flow
        conservation (see `flowpaths/utils/contraction.py`). The default `None` means that the Y-to-V contraction
        is not exact for the model (or for its current parameters), and thus it is not applied.
        """
        return None

    def _contract_graph(self):
        """
        Computes the contraction `self.contraction` of `self.G` (see `flowpaths/utils/contraction.py`), and the model
        graph `self.G_model = self.contraction.graph`, on which the (M)ILP is built. It then maps to the model graph
        the trusted edges, the external safe paths and the subpath constraints.

        - If `optimize_with_y_to_v_contraction` is set, and the child class supports it (see
          `_get_y_to_v_contraction_edges_with_terms()`), this is the Y-to-V contraction;
        - otherwise, if `optimize_with_unitig_contraction` is set, this is the unitig contraction;
        - otherwise (or if the child class does not support contraction), this is the identity, and the (M)ILP is
          the same as without contraction.

        Every edge of the model graph stands for a path of `self.G` (`self.contraction.get_expansion()`); the child
        classes encode on each edge of the model graph the terms of the edges `self.contraction.get_terms()` of `self.G`.
        """
        self.contraction = contraction.GraphContraction.identity(self.G)
        start_time = time.perf_counter()
        if self.supports_contraction:
            edges_with_terms = self._get_y_to_v_contraction_edges_with_terms() if self.optimize_with_y_to_v_contraction else None
            # The contraction does not depend on k: with the cache of a loop over k, it is computed only once
            if edges_with_terms is not None:
                self.contraction = preprocessingcache.cached(
                    self._preprocessing_cache, ("contraction", "y_to_v", frozenset(edges_with_terms)),
                    lambda: contraction.GraphContraction.y_to_v(self.G, edges_with_terms=edges_with_terms), anchor=self.G)
                self.solve_statistics["optimizations_applied"].add("optimize_with_y_to_v_contraction")
            elif self.optimize_with_unitig_contraction:
                self.contraction = preprocessingcache.cached(
                    self._preprocessing_cache, ("contraction", "unitigs"),
                    lambda: contraction.GraphContraction.unitigs(self.G), anchor=self.G)
                self.solve_statistics["optimizations_applied"].add("optimize_with_unitig_contraction")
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
            self.contraction.map_edge_multiset(constraint, self.length_attr) for constraint in self.subpath_constraints
        ]

        if not self.contraction.is_identity:
            self.solve_statistics.update(self.contraction.get_statistics())
            self.solve_statistics["contraction_time"] = time.perf_counter() - start_time
            utils.logger.debug(f"{__name__}: {self.contraction.method} contraction from {self.G.number_of_edges()} to {self.G_model.number_of_edges()} edges.")

    def _get_model_edge_length(self, edge) -> float:
        """The length of an edge of the model graph: the sum of the lengths (`length_attr`, or 1 if missing) of the edges of `self.G` for which it stands."""
        return self.contraction.get_edge_length(edge, self.length_attr)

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
            required = sum(count for (_, count, _) in triples) * self.subpath_constraints_coverage
        else:
            # If however we specified that the coverage fraction is in terms of edge lengths,
            # then the constraint length is the sum of the lengths of the edges (each edge without a length gets length 1),
            # and the fraction of this length that we need to cover is self.subpath_constraints_coverage_length
            terms = [(edge, length) for (edge, _, length) in triples]
            required = sum(length for (_, _, length) in triples) * self.subpath_constraints_coverage_length

        return terms, required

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

        self.edge_vars = self.solver.add_variables(self.edge_indexes, name_prefix="edge", lb=0, ub=1, var_type="binary")

        for i in range(self.k):
            
            if not self.allow_empty_paths:
                self.solver.add_constraint(
                    self.solver.quicksum(
                        self.edge_vars[(self.G_model.source, v, i)]
                        for v in self.G_model.successors(self.G_model.source)
                    )
                    == 1,
                    name=f"10a_i={i}",
                )
            else:
                self.solver.add_constraint(
                    self.solver.quicksum(
                        self.edge_vars[(self.G_model.source, v, i)]
                        for v in self.G_model.successors(self.G_model.source)
                    )
                    <= 1,
                    name=f"10a_i={i}",
                )
            # Not needed, follows from the others
            # self.solver.add_constraint(
            #     self.solver.quicksum(
            #         self.edge_vars[(u, self.G_model.sink, i)]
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
                    self.solver.quicksum(self.edge_vars[(u, v, i)] for u in self.G_model.predecessors(v))
                    - self.solver.quicksum(self.edge_vars[(v, w, i)] for w in self.G_model.successors(v))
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
                self.edge_vars[(self.G_model.source, v, i)]
                for v in self.G_model.successors(self.G_model.source)
            )
            sink_in_i = self.solver.quicksum(
                self.edge_vars[(u, self.G_model.sink, i)]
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
                    self.solver.quicksum(self.edge_vars[(u, v, i)] for u in self.G_model.predecessors(v)) <= 1,
                    name=f"lp_tight_in_deg_v={v}_i={i}",
                )
                self.solver.add_constraint(
                    self.solver.quicksum(self.edge_vars[(v, w, i)] for w in self.G_model.successors(v)) <= 1,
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

        # C1 (disaggregated) and C4 (mandatory edges), see flowpaths/utils/safetypropagation.py
        if safetypropagation.encode_subpath_constraints(self):
            return

        if len(self.subpath_constraints) > 0:
            self.subpaths_vars = self.solver.add_variables(
                self.subpath_indexes, name_prefix="r", lb=0, ub=1, var_type="binary")
        
            # For every constraint, its (model) edges with their coefficients, and the required coverage 
            # (the number of edges or the length of the constraint, times the coverage fraction)
            constraints_terms = [self._get_subpath_constraint_terms(j) for j in range(len(self.subpath_constraints))]
            for i in range(self.k):
                for j, (terms, required) in enumerate(constraints_terms):
                    self.solver.add_constraint(
                        self.solver.quicksum(self.edge_vars[(u, v, i)] * coefficient for ((u, v), coefficient) in terms)
                        >= required * self.subpaths_vars[(i, j)],
                        name=f"7a_i={i}_j={j}",
                    )
            self._encode_subpath_constraints_selection()

    def has_uncoverable_subpath_constraint(self) -> bool:
        """
        True if a subpath constraint that must hold entirely (full coverage, not partially used) lies on no
        source-sink path of the graph: its edges are not pairwise reachable in their order. Then no number of paths
        gives a feasible solution, and [NumPathsOptimization](numpathsoptimization.md) stops at once instead of trying
        every k up to its time limit. Structural (no flow values involved), so it holds for every model.
        """
        constraints = (self.subpath_constraints or [])[:getattr(self, "num_input_subpath_constraints", None)]
        if len(constraints) == 0 or not subpathused.constraints_hold_entirely(self):
            return False
        G = self.G
        order = {v: i for i, v in enumerate(nx.topological_sort(G))}
        reach = {}
        for constraint in constraints:
            # a path visits the edges of a constraint in topological order (whatever the given order)
            constraint = sorted(constraint, key=lambda e: (order.get(e[0], -1), order.get(e[1], -1)))
            for (_, b), (c, _) in zip(constraint, constraint[1:]):
                if b == c:
                    continue
                if b not in reach:
                    reach[b] = nx.descendants(G, b) if b in G else set()
                if c not in reach[b]:
                    return True
        return False

    def _used_constraints_positive_edges(self):
        """
        Hook for `optimize_with_forced_used_constraints` (partially used constraints, see flowpaths/utils/subpathused.py):
        the edges of `self.G` that every considered solution (every feasible one, or every one of cost at most an upper
        bound on the optimum) uses with a path of weight at least the minimum weight of a path covering a constraint.
        `None` (the default): not known, nothing is forced.
        """
        return None

    def _apply_forced_used_constraints(self):
        """
        With partially used constraints and `optimize_with_forced_used_constraints` (default True; exact): an input
        constraint lying on every s-t path through an edge of `_used_constraints_positive_edges()` is used by every
        considered solution, so it becomes hard (its weight is subtracted from the requirement). If the forced
        constraints meet the requirement, the others are dropped (they no longer constrain anything); if the others
        must then all be used, every input constraint is hard (the default model). The feasible set only shrinks to a set
        containing every optimal solution. Statistics: `subpath_constraints_forced`, `subpath_constraints_forced_weight`.
        """
        if not subpathused.is_relaxed(self) or not self.optimize_with_forced_used_constraints or self.is_solved():
            return
        start = time.perf_counter()
        positive = self._used_constraints_positive_edges()
        n = self.num_input_subpath_constraints
        stats = self.solve_statistics
        stats["subpath_constraints_forced"] = 0
        if not positive:
            return
        flags = subpathused.forced_flags(self.G, self.subpath_constraints[:n], positive)
        stats["subpath_constraints_forced_time"] = time.perf_counter() - start
        if not any(flags):
            return
        weights = self._subpath_constraints_used_weights
        forced_weight = sum(w for w, f in zip(weights, flags) if f)
        rest = self._subpath_constraints_used_required - forced_weight
        total = float(sum(weights))
        tolerance = subpathused.LENGTH_TOLERANCE * max(1.0, total)
        hard = [j for j in range(n) if flags[j]]
        soft = [j for j in range(n) if not flags[j]]
        stats["subpath_constraints_forced"] = len(hard)
        stats["subpath_constraints_forced_weight"] = forced_weight
        if rest <= tolerance:
            # the forced constraints meet the requirement: the others are free
            keep, soft_flags, relaxed = hard, [False] * len(hard), False
            stats["subpath_constraints_freed"] = len(soft)
        else:
            soft_weights = [weights[j] for j in soft]
            keep = hard + soft
            relaxed = len(soft) > 0 and sum(soft_weights) - min(soft_weights) >= rest - tolerance
            soft_flags = [False] * len(hard) + [relaxed] * len(soft)
        self.subpath_constraints = [self.subpath_constraints[j] for j in keep] + self.subpath_constraints[n:]
        self.num_input_subpath_constraints = len(keep)
        self._subpath_constraints_used_weights = [weights[j] for j in keep]
        self._subpath_constraints_used_required = max(0.0, rest)
        self._subpath_constraints_soft = soft_flags
        self._subpath_constraints_relaxed = relaxed
        self.solve_statistics["optimizations_applied"].add("optimize_with_forced_used_constraints")

    def _subpath_constraint_is_soft(self, j: int) -> bool:
        """Whether the subpath constraint j may be left out by a solution (partially used constraints)."""
        return subpathused.is_relaxed(self) and j < self.num_input_subpath_constraints and self._subpath_constraints_soft[j]

    def _encode_subpath_constraints_selection(self, exactly_one: bool = False):
        """
        The rows 7b: every subpath constraint j is covered by some path (`sum_i r[i, j] >= 1`, or `== 1` with
        `exactly_one`, see the C1 encoding of flowpaths/utils/safetypropagation.py). With partially used constraints
        (`subpath_constraints_used` / `subpath_constraints_used_length`, see flowpaths/utils/subpathused.py), the input
        constraints get instead `sum_i r[i, j] >= u[j]` (`== u[j]`) with `u[j]` in [0, 1], and one row 7d,
        `sum_j weight_j u[j] >= required`; the safe lists added as constraints (j >= num_input_subpath_constraints) stay hard.
        """
        self.subpaths_used_vars = {}
        relaxed = subpathused.is_relaxed(self)
        soft = [j for j in range(self.num_input_subpath_constraints) if self._subpath_constraint_is_soft(j)]
        if relaxed:
            binary = self.optimization_options_used_binary
            self.subpaths_used_vars = self.solver.add_variables(
                soft, name_prefix="used", lb=0, ub=1, var_type="binary" if binary else "continuous")
        for j in range(len(self.subpath_constraints)):
            total = self.solver.quicksum(self.subpaths_vars[(i, j)] for i in range(self.k))
            rhs = self.subpaths_used_vars[j] if j in self.subpaths_used_vars else 1
            if exactly_one:
                self.solver.add_constraint(total == rhs, name=f"7b_j={j}")
            else:
                self.solver.add_constraint(total >= rhs, name=f"7b_j={j}")
        if relaxed:
            weights = self._subpath_constraints_used_weights
            tolerance = subpathused.LENGTH_TOLERANCE * max(1.0, float(sum(weights))) if self.subpath_constraints_used_length is not None else 0
            self.solver.add_constraint(
                self.solver.quicksum(self.subpaths_used_vars[j] * weights[j] if weights[j] != 1 else self.subpaths_used_vars[j]
                                     for j in soft)
                >= self._subpath_constraints_used_required - tolerance,
                name="7d_used",
            )
        self._encode_constraint_clique_cuts()

    def _encode_constraint_clique_cuts(self):
        """
        `optimize_with_constraint_clique_cuts` (exact; see flowpaths/utils/subpathused.py): for every clique A of
        pairwise-incompatible input constraints (full coverage), `sum_{j in A} r[i, j] <= 1` for every path i.
        Statistics: `constraint_clique_cuts`.
        """
        if not self.optimize_with_constraint_clique_cuts or self.num_input_subpath_constraints < 3:
            return
        if not (subpathused.full_coverage(self.G, self.subpath_constraints, self.subpath_constraints_coverage, self.subpath_constraints_coverage_length, self.length_attr)):
            return
        start = time.perf_counter()
        lists = self._get_input_subpath_constraints_model()
        cliques = subpathused.incompatibility_cliques(self.G_model, lists)
        for t, clique in enumerate(cliques):
            for i in range(self.k):
                self.solver.add_constraint(
                    self.solver.quicksum(self.subpaths_vars[(i, j)] for j in clique) <= 1, name=f"7e_clique_t={t}_i={i}")
        self.solve_statistics["constraint_clique_cuts"] = len(cliques)
        self.solve_statistics["constraint_clique_cuts_time"] = time.perf_counter() - start
        if cliques:
            self.solve_statistics["optimizations_applied"].add("optimize_with_constraint_clique_cuts")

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

        min_weight = self._get_subpath_constraints_min_weight(weight_type)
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

        If `optimize_with_tight_weight_bounds` is `False`, this is `default_ub` (the child class' own bound, e.g. k times the 
        maximum edge flow). Otherwise, it is `max(max_flow_value, m) + margin`, rounded up for int weights, where `max_flow_value` 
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
        return weights_ub

    def _subpath_constraints_used_flags(self, paths_edges: list, weights: list, weight_type: type, tolerance: float = 0.001) -> list:
        """
        For every subpath constraint given as input, whether it is used by the solution: covered (with the required
        coverage) by some path of weight at least `_get_subpath_constraints_min_weight(weight_type)`, up to a relative
        `tolerance` and the solver tolerance. `paths_edges` are the sets of edges of `self.G` of the paths.
        """
        constraints = self._subpath_constraints_original[0]
        return subpathused.used_flags(
            self.G, constraints, paths_edges, weights,
            self.subpath_constraints_coverage, self.subpath_constraints_coverage_length, self.length_attr,
            self._get_subpath_constraints_min_weight(weight_type), tolerance,
            self.solver_options.get("tolerance", sw.SolverWrapper.tolerance))

    def _subpath_constraints_satisfied_by_edges(self, paths_edges: list, weights: list, weight_type: type, tolerance: float = 0.001) -> bool:
        """Whether a solution (paths as sets of edges of `self.G`, and weights) satisfies the input subpath constraints:
        every one is used, or, with partially used constraints, enough of them (see flowpaths/utils/subpathused.py)."""
        flags = self._subpath_constraints_used_flags(paths_edges, weights, weight_type, tolerance)
        constraints, weights_c, required, relaxed = self._subpath_constraints_original
        if not relaxed:
            return all(flags)
        return subpathused.meets_requirement(flags, weights_c, required)

    def _verify_subpath_constraints_min_weight(self, paths: list, weights: list, weight_type: type, tolerance: float = 0.001) -> bool:
        """
        Checks that every subpath constraint given as input is covered (with the required coverage) by some solution path
        of weight at least `_get_subpath_constraints_min_weight(weight_type)`, up to a relative `tolerance` and the solver tolerance;
        with partially used constraints (`subpath_constraints_used`, `subpath_constraints_used_length`), that the
        constraints covered in this way meet the requirement.

        `paths` are lists of nodes of `self.G` (without the global source and sink), and `weights` are their weights.
        """
        paths_edges = [set(zip(path[:-1], path[1:])) for path in paths]
        flags = self._subpath_constraints_used_flags(paths_edges, weights, weight_type, tolerance)
        constraints, weights_c, required, relaxed = self._subpath_constraints_original
        if relaxed:
            if not subpathused.meets_requirement(flags, weights_c, required):
                utils.logger.error(f"{__name__}: The used subpath constraints ({sum(flags)} of {len(flags)}) do not meet the requirement {required}.")
                return False
            return True
        for constraint, flag in zip(constraints, flags):
            if not flag:
                utils.logger.error(f"{__name__}: The subpath constraint {constraint} is not covered by a solution path of weight at least {self._get_subpath_constraints_min_weight(weight_type)}.")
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
                max_length = sum(self.G[u][v].get(self.length_attr, 1) for (u,v) in self.G.edges())
            edge_length = {edge: self._get_model_edge_length(edge) for edge in self.G_model.edges()}

        if self.encode_edge_position:
            self.edge_position_vars = self.solver.add_variables(
                self.edge_indexes, name_prefix="position", lb=0, ub=max_length, var_type="integer"
            )
            for i in range(self.k):
                for (u,v) in self.G_model.edges():
                    self.solver.add_constraint(
                        self.edge_position_vars[(u, v, i)] 
                            == self.solver.quicksum(
                                self.edge_vars[(edge[0], edge[1], i)] 
                                * edge_length[edge]
                                for edge in self.G_model.reachable_edges_rev_from[u]
                                ),
                        name=f"position_u={u}_v={v}_i={i}"
                    )

        # path_length_vars[(i)] = length of path i
        if self.encode_path_length:
            self.path_length_vars = self.solver.add_variables(
                self.path_indexes, name_prefix="path_length", lb=0, ub=max_length, var_type="integer"
            )
            for i in range(self.k):
                self.solver.add_constraint(
                    self.path_length_vars[(i)] 
                        == self.solver.quicksum(
                            self.edge_vars[(edge[0], edge[1], i)] 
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
                (with full coverage of every named positive-coefficient element; zero-length elements disable this rule).

            If `self.trusted_edges_for_safety` is not set, a warning is logged.

            Returns:
                    list: A concatenated list of safe path/sequence collections to be used by downstream optimization routines. If no safe paths or sequences are generated, returns an empty list.
        """

        # The safe lists are computed on the model graph self.G_model (which is self.G, or its contraction), 
        # from the trusted edges, external safe paths and subpath constraints mapped to it (see _contract_graph())
        safe_lists = []
        
        if self._external_safe_paths_model is not None:
            safe_lists += self._external_safe_paths_model

        # The flow-safe paths and the flowtigs of the models declaring exact flow edges (see flowpaths/utils/flowtigs.py)
        safe_lists += self._flowtig_safe_lists()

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

        # (not with partially used constraints: a constraint that may be left out is not a safe path, see
        # flowpaths/utils/subpathused.py)
        if self.optimize_with_subpath_constraints_as_safe_sequences and len(self.subpath_constraints) > 0:
            if subpathused.constraints_hold_entirely(self):
                safe_lists += safetypathcovers.safe_sequences(
                    G=self.G_model,
                    edges_or_subpath_constraints_to_cover=self._get_input_subpath_constraints_model(),
                    no_duplicates=False,
                    threads=self.threads,
                )
                self.solve_statistics["optimizations_applied"].add("optimize_with_subpath_constraints_as_safe_sequences")

        # FDSC-safe paths: in every flow decomposition satisfying the subpath constraints (see flowpaths/utils/fdscsafety.py);
        # they contain the flow-safe paths and the constraints, and are added before the flow-safe sequences extend the pool
        if self.optimize_with_fdsc_safe_paths:
            safe_lists += fdscsafety.model_safe_lists(self)

        # Flow-safe sequences: the lists of the pool extended to maximal flow-safe sequences (research prototype, see
        # flowpaths/research/flowsafesequences.py); sound for the models declaring exact flow edges
        if self.optimize_with_flow_safe_sequences:
            from flowpaths.research import flowsafesequences
            extended = flowsafesequences.flow_safe_sequence_lists(self, safe_lists)
            safe_lists += extended
            if len(extended) > 0:
                self.solve_statistics["optimizations_applied"].add("optimize_with_flow_safe_sequences")

        # U-trusted sequences: the lists of the pool and the edges of T(U) extended to sequences that every solution of
        # cost at most the objective upper bound U contains (kLeastAbsErrors; see flowpaths/utils/trustedsequences.py)
        if getattr(self, "optimize_with_objective_bound_trusted_sequences", False):
            safe_lists += self._objective_bound_trusted_sequence_lists(safe_lists)

        return safe_lists

    def _get_input_subpath_constraints_model(self) -> list:
        """The subpath constraints given as input, as lists of edges of the model graph (see `_contract_graph()`)."""
        if self.contraction.is_identity:
            return self.subpath_constraints[:self.num_input_subpath_constraints]
        return [[edge for (edge, _, _) in triples] for triples in self._subpath_constraints_model]

    def _get_safe_lists_and_optimizations(self):
        # The safe lists, and the optimizations that _get_safe_lists() records in the statistics
        applied_before = set(self.solve_statistics["optimizations_applied"])
        safe_lists = self._get_safe_lists()
        # the statistics of the flow-safe sequences, replayed with the cache of a loop over k
        extra_stats = {key: value for key, value in self.solve_statistics.items()
                       if key.startswith(("flow_safe_sequences_", "objective_bound_trusted_sequences_", "fdsc_safe_paths_"))}
        return safe_lists, self.solve_statistics["optimizations_applied"] - applied_before, extra_stats

    def _safety_cache_key(self):
        # The options on which the safety optimizations depend (the same for all models of a loop over k)
        return (
            self.optimize_with_safe_paths,
            self.optimize_with_safe_sequences,
            self.optimize_with_subpath_constraints_as_safe_sequences,
            self.optimize_with_safety_from_largest_antichain,
            self.safe_lists_selection,
            self.safe_lists_selection_time_limit,
            self.optimize_with_safety_as_subpath_constraints,
            self.given_weights is None,
            len(self.external_safe_paths or []),
            # The trusted edges can depend on k (e.g. those of an objective upper bound in kLeastAbsErrors)
            frozenset(self.trusted_edges_for_safety or []),
            self.num_input_subpath_constraints,
            self.subpath_constraints_coverage,
            self.subpath_constraints_coverage_length,
            # partially used constraints are not in the pool (see flowpaths/utils/subpathused.py); the forced ones
            subpathused.is_relaxed(self),
            tuple(map(tuple, self.subpath_constraints[:self.num_input_subpath_constraints])) if self._subpath_constraints_original[3] else None,
            # the safe lists are computed on the model graph, so they depend on the contraction
            self.contraction.method,
            # the R_agg safe paths depend on k and on the upper bound (None when they are not computed yet, or off)
            self._given_weights_safety_key,
            self.optimize_with_flow_safe_paths,
            self.optimize_with_flowtigs,
            self.optimize_with_flow_safe_sequences,
            self.flow_safe_sequences_seeds,
            self.flow_safe_sequences_time_limit,
            fdscsafety.cache_key(self),
            # the U-trusted sequences depend on U and on the solution along which they are extended
            getattr(self, "_objective_bound_sequences_key", None),
            # the k-cover safe lists (k-dependent) and the extension (see flowpaths/utils/safetyproducers.py)
            getattr(self, "_safety_producers_key", None),
        )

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

        # The safe lists do not depend on k: with the cache of a loop over k, they are computed only once
        safe_lists, optimizations_applied, extra_stats = preprocessingcache.cached(
            self._preprocessing_cache, ("safe_lists", self._safety_cache_key()), self._get_safe_lists_and_optimizations, anchor=self.G)
        self.solve_statistics.update(extra_stats)
        self.safe_lists = list(safe_lists)
        self.solve_statistics["optimizations_applied"] |= optimizations_applied

        # The R_agg safe paths join the pool of safe lists, before the antichain selection and the fixings. R_agg runs
        # within the model's time limit: the time it takes is subtracted from the time limit of the solver.
        given_weights_safety_start = time.perf_counter()
        self.safe_lists += self._compute_given_weights_safety(self.safe_lists)
        # (no solver when only the pool of safe lists is computed, see _compute_safe_lists_pool_only)
        if self.optimize_with_given_weights_safety and self.solver is not None:
            model_time_limit = self.solver_options.get("time_limit", sw.SolverWrapper.time_limit)
            if model_time_limit != float("inf"):
                elapsed = time.perf_counter() - given_weights_safety_start
                self.solver.set_time_limit(max(0.1, model_time_limit - elapsed))

        # The k-cover safe lists and the extension of every list (flowpaths/utils/safetyproducers.py): after all
        # other producers, before the selection of the lists fixed to distinct layers
        self.safe_lists = safetyproducers.apply(self, self.safe_lists)

        if self.optimize_with_safety_as_subpath_constraints:
            self.subpath_constraints += self.safe_lists
            self.solve_statistics["optimizations_applied"].add("optimize_with_safety_as_subpath_constraints")

    def _given_weights_safety_instance(self):
        """
        Child classes supporting given-weights safety (see `flowpaths/utils/givenweightssafety.py`) return here the
        keyword arguments of `ModelGivenWeightsSafety` describing their instance on the model graph (except `D`, `k`,
        `known_safe_lists`, `solver_options` and `time_limit`), or a string with the reason why it does not apply.
        """
        return "not supported by this model"

    def _given_weights_safety_budget(self) -> float:
        """The time budget of the given-weights safety: `given_weights_safety_time_limit`, but at most a quarter of the
        model's time limit (the rest is left to the solver)."""
        model_time_limit = self.solver_options.get("time_limit", sw.SolverWrapper.time_limit)
        if model_time_limit == float("inf"):
            return self.given_weights_safety_time_limit
        return min(self.given_weights_safety_time_limit, 0.25 * model_time_limit)

    def _compute_given_weights_safety(self, known_safe_lists: list) -> list:
        """
        If `optimize_with_given_weights_safety` is set, computes the R_agg safe paths on the model graph (see
        `flowpaths/utils/givenweightssafety.py`), records them in `self.given_weights_safety_paths` (as lists of edges
        of `self.G`), and returns them (as lists of edges of the model graph). If the lower bound OPT(R_agg) reaches the
        upper bound U, the heuristic solution is optimal: its paths are then fixed to the layers (see
        `_get_paths_to_fix_from_safe_lists`). The statistics are recorded in `solve_statistics` (keys
        `given_weights_safety_*`).
        """
        self._given_weights_safety_key = None
        self._given_weights_safety_certificate = None
        self.given_weights_safety_paths = []
        if not self.optimize_with_given_weights_safety:
            return []
        stats = self.solve_statistics
        start_time = time.perf_counter()
        if self.given_weights is not None:
            instance = "the path weights are given"
        elif getattr(self, "weight_type", None) != int:
            instance = "requires integer weights (weight_type=int)"
        elif self.optimize_with_safety_as_subpath_constraints:
            instance = "not combined with optimize_with_safety_as_subpath_constraints"
        elif self.G_model.number_of_edges() * self.k < self.given_weights_safety_min_size:
            # (small models, e.g. the component models of the component DP: the plain ILP is solved in milliseconds)
            instance = (f"small model: {self.G_model.number_of_edges()} edges x k = {self.k} < "
                        f"given_weights_safety_min_size = {self.given_weights_safety_min_size}")
        else:
            instance = self._given_weights_safety_instance()
        if isinstance(instance, str):
            stats["given_weights_safety_status"] = "skipped: " + instance
            utils.logger.info(f"{__name__}: given-weights safety skipped: {instance}")
            return []
        if self.given_weights_safety_deferral_time > 0 and hasattr(self, "_solve_given_weights_safety_deferred"):
            # R_agg costs many small ILPs; the model is first solved without it (see given_weights_safety_deferral_time)
            self._given_weights_safety_deferred = True
            stats["given_weights_safety_status"] = "deferred"
            utils.logger.info(f"{__name__}: given-weights safety deferred to after a first solve without it")
            return []
        from flowpaths.utils import givenweightssafety as gws
        # E60: the input subpath constraints that R_agg does not contain (partial coverage, partially used constraints)
        # are checked on the solutions of its restricted master heuristic
        instance.setdefault("solution_check", gws.model_solution_check(self))
        engine = gws.ModelGivenWeightsSafety(
            D=self.G_model, k=self.k, known_safe_lists=known_safe_lists,
            solver_options=self.solver_options, time_limit=self._given_weights_safety_budget(), **instance)
        safe_paths = engine.compute()
        st = engine.stats
        # If the heuristic of the given-weights safety improved the objective upper bound U of the objective-bound
        # trusted edges (see utils/objectivebound.py), the edges trusted by the new U give more safe sequences
        extra_lists = []
        if st.get("U_source") in gws.HEURISTIC_U_SOURCES and hasattr(self, "_objective_bound_trusted_edges_for") \
                and self.optimize_with_safe_sequences:
            trusted = set(self.trusted_edges_for_safety or set()) | self._objective_bound_trusted_edges_for(engine.U)
            if trusted != set(self.trusted_edges_for_safety or set()):
                extra_lists = safetypathcoverscycles.maximal_safe_sequences_via_dominators(
                    G=self.G_model, X=self.contraction.map_trusted_edges(trusted))
                stats["given_weights_safety_new_trusted_edges"] = len(trusted - set(self.trusted_edges_for_safety or set()))
            # The U-trusted sequences of the new U, extended along the heuristic solution of R_agg (of cost U)
            if getattr(self, "optimize_with_objective_bound_trusted_sequences", False) and engine.heuristic is not None:
                solution = self._given_weights_safety_solution_paths(engine.heuristic)
                extra_lists += self._objective_bound_trusted_sequence_lists(
                    list(known_safe_lists) + [list(p) for p in safe_paths] + [list(q) for q in extra_lists],
                    upper_bound=engine.U, solution=solution,
                    stats_prefix="given_weights_safety_trusted_sequences_")
        stats["given_weights_safety_status"] = st["status"]
        stats["given_weights_safety_time"] = time.perf_counter() - start_time
        stats["given_weights_safety_ilp_calls"] = st.get("ilp_calls", 0)
        stats["given_weights_safety_ilp_time"] = st.get("ilp_time", 0.0)
        stats["given_weights_safety_upper_bound"] = engine.U
        stats["given_weights_safety_lower_bound"] = engine.lower_bound
        stats["given_weights_safety_num_safe_paths"] = len(safe_paths)
        stats["given_weights_safety_safe_paths_total_length"] = sum(
            len(self.contraction.get_expansion(edge)) for path in safe_paths for edge in path)
        stats["given_weights_safety_certified"] = 1 if engine.certificate is not None else 0
        if engine.certificate is not None:
            self._given_weights_safety_certificate = [
                [(u, v) for u, v in zip(path[:-1], path[1:])] for path in engine.certificate]
        self.given_weights_safety_paths = [
            [e for edge in path for e in self.contraction.get_expansion(edge)] for path in safe_paths]
        self._given_weights_safety_key = (
            self.k, engine.U, tuple(tuple(path) for path in safe_paths),
            None if engine.certificate is None else tuple(tuple(path) for path in engine.certificate))
        if len(safe_paths) > 0 or engine.certificate is not None:
            stats["optimizations_applied"].add("optimize_with_given_weights_safety")
        utils.logger.info(f"{__name__}: given-weights safety: {st['status']}, {len(safe_paths)} safe paths, U = {engine.U}, LB = {engine.lower_bound}")
        return [list(path) for path in safe_paths] + [list(seq) for seq in extra_lists]

    def _given_weights_safety_solution_paths(self, heuristic) -> list:
        """The paths (lists of nodes of the model graph, from its source to its sink) and weights of a solution of the
        given-weights safety, as `(edges of self.G, weight)` of positive weight."""
        paths, weights = heuristic
        result = []
        for path, weight in zip(paths, weights):
            if not weight > 0:
                continue
            edges = [e for me in zip(path[:-1], path[1:]) for e in self.contraction.get_expansion(me)]
            if len(edges) > 0:
                result.append((edges, float(weight)))
        return result

    def _apply_safety_optimizations(self):

        if self.is_solved():
            return

        self.paths_to_fix = []

        # If optimize_with_safety_as_subpath_constraints is set, the safe lists
        # have already been added to the subpath constraints by _compute_safe_lists()
        if self.optimize_with_safety_as_subpath_constraints:
            # (C3 can still prune the witnesses; A is off in this mode, see flowpaths/utils/safetypropagation.py)
            safetypropagation.apply(self)
        else:
            self.paths_to_fix = self._get_paths_to_fix_from_safe_lists()
            self.solve_statistics["edge_variables=1"] = 0

            # iterating over safe lists
            for i in range(min(len(self.paths_to_fix), self.k)):
                # print("Fixing variables for safe list #", i)
                # iterate over the edges in the safe list to fix variables to 1
                for u, v in self.paths_to_fix[i]:
                    self.solver.add_constraint(
                        self.edge_vars[(u, v, i)] == 1,
                        name=f"safe_list_u={u}_v={v}_i={i}",
                    )
                    self.edges_set_to_one[(u, v, i)] = True
                    self.solve_statistics["edge_variables=1"] += 1
            if len(self.paths_to_fix) > 0:
                self.solve_statistics["optimizations_applied"].add("optimize_with_safe_lists")
            utils.logger.debug(f"{__name__}: Fixed {self.solve_statistics['edge_variables=1']} edge variables to 1 via safety optimizations.")

            self._apply_safety_optimizations_fix_zero_edges()

            # Propagation after the anchors (A, B, C3, witnesses; see flowpaths/utils/safetypropagation.py)
            safetypropagation.apply(self)

            # Flowtigs: the unique-layer propagation (see flowpaths/utils/flowtigs.py)
            self._apply_flowtigs_propagation()

    def _flowtigs_plain_walks_enabled(self) -> bool:
        # On DAGs, (a) are the flow-safe paths of Khan et al.
        return bool(self.optimize_with_flow_safe_paths or self.optimize_with_flowtigs)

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
        - Requires `self.paths_to_fix` already computed and `self.edge_vars` created.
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

            # These edges do not depend on k: with the cache of a loop over k, they are computed only once
            zero_edges = preprocessingcache.cached(
                self._preprocessing_cache, ("zero_edges", tuple(path), self._safety_cache_key()),
                lambda: self._get_edges_to_fix_to_zero(path), anchor=self.G)

            for (u, v) in zero_edges:
                # Queue zero-fix for batch bounds update
                # self.solver.queue_fix_variable(self.edge_vars[(u, v, i)], int(0))
                self.solver.add_constraint(
                    self.edge_vars[(u, v, i)] == 0,
                    name=f"i={i}_u={u}_v={v}_fix0",
                )
                self.edges_set_to_zero[(u, v, i)] = True
                fixed_zero_count += 1

        # Accumulate into solve statistics
        self.solve_statistics["optimizations_applied"].add("optimize_with_safe_zero_edges")
        self.solve_statistics["edge_variables=0"] = self.solve_statistics.get("edge_variables=0", 0) + fixed_zero_count
        utils.logger.debug(f"{__name__}: Fixed {fixed_zero_count} edge variables to 0 via reachability pruning.")

    def _get_edges_to_fix_to_zero(self, path) -> list:
        """The edges (in the order of `self.G_model.edges`) that no source-to-sink path containing the safe path or
        sequence `path` can use (see `_apply_safety_optimizations_fix_zero_edges`)."""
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

        # For each gap, add edges that can lie on some path bridging the gap: (u, v) with u reachable from the end of the
        # previous edge and v reaching the start of the next one. Such a u lies between the two in a topological order, so
        # only the nodes reachable from the gap's start without passing that position are scanned (the gaps of a list
        # are disjoint intervals: one pass over the graph per list, instead of one per gap; the same edges)
        if gap_pairs:
            pos = self.G_model.__dict__.get("_topological_positions")
            if pos is None:
                pos = {node: index for index, node in enumerate(nx.topological_sort(self.G_model))}
                self.G_model.__dict__["_topological_positions"] = pos
            for (current_last, current_start) in gap_pairs:
                reaching_start = self.G_model.nodes_reaching[current_start]
                limit = pos[current_start]
                seen = {current_last}
                stack = [current_last]
                while stack:
                    u = stack.pop()
                    for v in self.G_model.successors(u):
                        if v in reaching_start:
                            protected_edges.add((u, v))
                        if v not in seen and pos[v] <= limit:
                            seen.add(v)
                            stack.append(v)

        # Every other edge is fixed to 0 for this layer i
        return [(u, v) for (u, v) in self.G_model.edges if (u, v) not in protected_edges]

    def _get_paths_to_fix_from_safe_lists(self) -> list:
        # If given-weights safety proved a heuristic solution optimal, its k paths are fixed to the k layers
        if self._given_weights_safety_certificate is not None:
            return [list(path) for path in self._given_weights_safety_certificate]
        # The paths to fix do not depend on k: with the cache of a loop over k, they are computed only once
        if self.optimize_with_safety_from_largest_antichain and self.safe_lists:
            self.solve_statistics["optimizations_applied"].add("optimize_with_safety_from_largest_antichain")
        paths_to_fix, selection_stats = preprocessingcache.cached(
            self._preprocessing_cache, ("paths_to_fix", self._safety_cache_key()), self._compute_paths_to_fix_from_safe_lists, anchor=self.G)
        self.solve_statistics.update(selection_stats)
        if self.safe_lists_selection in safeselection.EXACT_METHODS and self.safe_lists:
            self.solve_statistics["optimizations_applied"].add("safe_lists_selection_" + self.safe_lists_selection)
        return list(paths_to_fix)

    def _compute_paths_to_fix_from_safe_lists(self) -> tuple:
        # Returns the paths to fix based on the safe lists (see _select_safe_lists), and the statistics of the selection
        selection_stats = {}
        paths_to_fix = self._select_safe_lists(self.safe_lists, selection_stats)
        if self.optimize_with_safety_from_largest_antichain and self.safe_lists:
            self.solve_statistics["optimizations_applied"].add("optimize_with_safety_from_largest_antichain")
        utils.logger.debug(f"{__name__}: paths_to_fix from safe lists SIZE: {len(paths_to_fix)}")
        return paths_to_fix, selection_stats

    def _safe_list_lengths(self, safe_lists: list) -> list:
        # The length of a safe list is its number of edges of self.G: with contraction, an edge of the model graph 
        # stands for the edges of its expansion. So the safe lists are chosen as without contraction.
        if self.contraction.is_identity:
            return [len(safe_list) for safe_list in safe_lists]
        expansion_length = self.__dict__.setdefault("_expansion_length_memo", {})
        lengths = []
        for safe_list in safe_lists:
            total = 0
            for edge in safe_list:
                length = expansion_length.get(edge)
                if length is None:
                    length = expansion_length[edge] = len(self.contraction.get_expansion(edge))
                total += length
            lengths.append(total)
        return lengths

    def _select_safe_lists(self, safe_lists: list, stats: dict = None) -> list:
        """
        The safe lists to fix to distinct layers, chosen from `safe_lists` with the method `safe_lists_selection` (see
        `flowpaths/utils/safeselection.py`): the antichain selection (`_select_safe_lists_by_antichain`), or an exact
        choice of pairwise-incompatible lists, started from the antichain selection (and never worse than it).
        """
        if safe_lists is None or len(safe_lists) == 0:
            return []
        if self.safe_lists_selection not in safeselection.EXACT_METHODS:
            return self._select_safe_lists_by_antichain(safe_lists)
        stats = stats if stats is not None else {}
        start = time.perf_counter()
        # the antichain selection maximizing the number of lists first is the better start for the count, the
        # default one for the weights (the exact search keeps the better one for its objective)
        initial = self._select_safe_list_indices_by_antichain(
            safe_lists, largest=self.safe_lists_selection != safeselection.INCOMPATIBLE_WEIGHT)
        time_limit = self.safe_lists_selection_time_limit
        remaining = None if time_limit is None else max(0.0, time_limit - (time.perf_counter() - start))
        cp = safeselection.ListCompatibility(self.G_model, safe_lists)
        selected = safeselection.select(
            cp, self.safe_lists_selection, self._safe_list_lengths(safe_lists), bool(self.optimize_with_safe_zero_edges),
            initial, time_limit=remaining, stats=stats)
        stats["safe_lists_selection_time"] = time.perf_counter() - start
        utils.logger.debug(f"{__name__}: {self.safe_lists_selection}: {len(selected)} safe lists (antichain: {len(initial)}), status {stats.get('safe_lists_selection_status')}")
        return [safe_lists[i] for i in selected]

    def _compute_safe_lists_pool_only(self):
        """
        Computes the model graph (the contraction), the pool of safe lists `self.safe_lists` and, with the selections
        maximizing the number of lists first, the lists `self.paths_to_fix` fixed to distinct layers, as
        `create_solver_and_paths()` would, but builds no (M)ILP: no solver, no variables. With the cache of a loop
        over k, the results are stored in the cache and reused by the models of the loop. Used by the internal option
        `safe_lists_pool_only` (MinFlowDecomp, to compute `get_safe_lists_lower_bound()` before building any model).
        """
        self.solver = None
        self._contract_graph()
        self._compute_safe_lists()
        self.paths_to_fix = None
        if (self.safe_lists_selection in (safeselection.INCOMPATIBLE_COUNT, safeselection.INCOMPATIBLE_LEX)
                and not self.optimize_with_safety_as_subpath_constraints and getattr(self, "safe_lists", None)):
            self.paths_to_fix = self._get_paths_to_fix_from_safe_lists()

    def get_safe_lists_lower_bound(self) -> int:
        """
        The size of a set of pairwise-incompatible safe lists of the pool `self.safe_lists`, as large as found within
        `safe_lists_selection_time_limit` (at least the size of the antichain selection maximizing the number of
        lists). Each of them lies in a different path of every solution, so if every safe list lies in some path of
        *every* feasible solution (true for the pools of kFlowDecomp: flow-safe paths and sequences, safe sequences of
        the trusted edges, subpath constraints), every feasible solution has at least this many paths of positive
        weight (see flowpaths/utils/safeselection.py and notes/05 §O11). Returns 0 without safe lists.
        """
        safe_lists = getattr(self, "safe_lists", None)
        if not safe_lists:
            return 0
        # With the selections maximizing the number of lists first, the fixed lists are already such a set
        fixed = getattr(self, "paths_to_fix", None)
        if self.safe_lists_selection in (safeselection.INCOMPATIBLE_COUNT, safeselection.INCOMPATIBLE_LEX) and fixed \
                and self._given_weights_safety_certificate is None and not self.optimize_with_safety_as_subpath_constraints:
            return safetyproducers.guard_lower_bound(self, len(fixed), fixed)

        def compute():
            initial = self._select_safe_list_indices_by_antichain(safe_lists, largest=True)
            cp = safeselection.ListCompatibility(self.G_model, safe_lists)
            return safeselection.incompatible_count_lower_bound(cp, initial, time_limit=self.safe_lists_selection_time_limit)

        bound = preprocessingcache.cached(
            self._preprocessing_cache, ("safe_lists_lower_bound", self._safety_cache_key()), compute, anchor=self.G)
        # (with k-cover safe lists in the pool, a bound > k proves only that k is infeasible)
        return safetyproducers.guard_lower_bound(self, bound, fixed)

    def _select_safe_lists_by_antichain(self, safe_lists: list) -> list:
        # Returns the safe lists to fix to distinct layers, chosen from `safe_lists` (see _select_safe_list_indices_by_antichain)
        if safe_lists is None or len(safe_lists) == 0:
            return []
        # With the flow-safe sequences, the antichain maximizes the number of lists first: the longer extended lists
        # would otherwise pull the maximum-weight antichain to fewer lists, i.e. fewer fixed layers than without them
        # (E40: 11 instead of 14 layers on catfish-LP Salmon SRR020734 #16726 at k = OPT - 1). The pool with them
        # contains the pool without them, so the count-first antichain never fixes fewer layers than without them.
        largest = self.optimize_with_safety_from_largest_antichain or bool(self.optimize_with_flow_safe_sequences)
        return [safe_lists[i] for i in self._select_safe_list_indices_by_antichain(safe_lists, largest=largest)]

    def _select_safe_list_indices_by_antichain(self, safe_lists: list, largest: bool = False) -> list:
        
        # Returns the indices of the safe lists to fix to distinct layers, chosen from `safe_lists`.
        # The method finds the longest safe list for each edge and returns the longest safe lists through the edges
        # of a maximum-weight edge antichain (with `largest`, of an edge antichain with the most edges, and then of
        # maximum weight).

        # If we have no safe lists, we return an empty list
        if safe_lists is None or len(safe_lists) == 0:
            return []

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
        # for edge, length in len_of_longest_safe_list.items():
        #     utils.logger.debug(f"{__name__}: edge {edge} has longest safe list of length {length} at index {longest_safe_list[edge]}")

        _, edge_antichain = self.G_model.compute_max_edge_antichain(
            get_antichain=True, weight_function=len_of_longest_safe_list
        )
        utils.logger.debug(f"{__name__}: edge_antichain from safe lists SIZE: {len(edge_antichain)}")
        # utils.logger.debug(f"{__name__}: edge_antichain from safe lists: {len(edge_antichain)}")

        paths_to_fix = []
        for edge in edge_antichain:
            # utils.logger.debug(f"{__name__}: edge {edge} in edge_antichain, longest safe list idx: {longest_safe_list[edge]}, safe list: {safe_lists[longest_safe_list[edge]]}")
            paths_to_fix.append(longest_safe_list[edge])

        return paths_to_fix
    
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

        # The lexicographic order and the weight order of the free paths cannot be imposed together (the lexicographically 
        # smaller of two paths may be the heavier one in every optimal solution), so we apply only the weight order.
        if self._uses_symmetry_breaking_weight_order():
            utils.logger.warning(
                f"{__name__}: both optimize_with_symmetry_breaking_lexicographic_paths and optimize_with_symmetry_breaking_weight_order "
                f"are set; they cannot be combined, so only the weight order is applied."
            )
            return

        utils.logger.info(f"{__name__}: Applying symmetry breaking (lex, tie-propagation). Solver size before: {len(self.solver.get_all_variable_names())}")

        edge_list = list(self.G_model.edges())
        if self._cut_order is not None:
            # With the cut order (path i uses a cut edge of rank >= that of path i - 1), the lexicographic order must
            # agree with it: the cut edges come first, by decreasing rank (x^i >=_lex x^{i-1} then means that the first
            # cut edge used by one of the two paths, the one of largest rank, is used by path i)
            cut_edges = sorted(self._cut_order["ranks"], key=lambda e: -self._cut_order["ranks"][e])
            in_cut = set(cut_edges)
            edge_list = cut_edges + [e for e in edge_list if e not in in_cut]
        m = len(edge_list)

        # We store the number of paths that have already been fixed (e.g. by the safety optimizations); at most k
        # (E44: n_fixed was unset if paths_to_fix was missing or None)
        n_fixed = min(len(getattr(self, "paths_to_fix", None) or []), self.k)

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
                x_i   = self.edge_vars[(u, v, i)]
                x_im1 = self.edge_vars[(u, v, previous_path[i])]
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
    
    def _apply_symmetry_breaking_cut_order(self):
        """
        Breaks the symmetry between the free paths (those not fixed by the safety optimizations) with a *level cut* C of
        the model graph (`stDAG.get_level_cuts()`): every source-to-sink path of the model graph contains exactly one
        edge of C, so with ranks r(c) = 1..|C| the rank of path i is $\\rho_i = \\sum_{c \\in C} r(c) x_{c,i}$ (an integer;
        0 for an empty path), and the rows $\\rho_{i-1} \\le \\rho_i$ for consecutive free paths are valid whenever the
        free paths are interchangeable (permuting them maps solutions to solutions of the same cost; then some optimal
        solution has them sorted by rank). This is $|C|$ non-zeros per pair, against the $2m$ binaries and $6m$ rows per
        pair of the lexicographic order. C is the level cut with the most edges that the free paths may use (not fixed
        to 0 in all of them); the ranks follow the flow values of the cut edges (then the edge names).

        - With the weight order (`optimize_with_symmetry_breaking_weight_order`), the free paths are sorted by (rank,
          weight): $w_{i-1} - w_i \\le M (\\rho_i - \\rho_{i-1})$ replaces $w_{i-1} \\le w_i$.
        - With the lexicographic order, its edge order starts with the edges of C by decreasing rank, so that both orders
          agree (the cut rows are then implied by the lexicographic rows, and tighter in the linear relaxation).
        - With given weights, only consecutive free paths with the same given weight are ordered (as the lexicographic
          order does); if some free path has an assigned weight (antichain weights "given" / "given_values", or any
          other weight fixed per layer), nothing is done (the free paths are no longer interchangeable).
        """
        if self.is_solved() or not self.optimize_with_symmetry_breaking_cut_order:
            return
        stats = self.solve_statistics
        n_fixed = min(len(getattr(self, "paths_to_fix", None) or []), self.k)
        if any(j >= n_fixed for j in (getattr(self, "_core_fixed_path_weights", None) or {})):
            stats["cut_order_status"] = "skipped: weights assigned to free layers"
            return
        if self.given_weights is None:
            pairs = [(i - 1, i) for i in range(n_fixed + 1, self.k)]
        else:
            pairs, last = [], {}
            for i in range(n_fixed, self.k):
                if self.given_weights[i] in last:
                    pairs.append((last[self.given_weights[i]], i))
                last[self.given_weights[i]] = i
        if not pairs:
            stats["cut_order_status"] = "skipped: fewer than 2 free layers"
            return
        free = sorted({i for pair in pairs for i in pair})
        zeros = self.edges_set_to_zero
        cuts = preprocessingcache.cached(
            self._preprocessing_cache, ("level_cuts", self.contraction.method), self.G_model.get_level_cuts, anchor=self.G)
        best = None
        for cut in cuts:
            usable = [e for e in cut if any((e[0], e[1], i) not in zeros for i in free)]
            if best is None or len(usable) > len(best):
                best = usable
        if best is None or len(best) < 2:
            stats["cut_order_status"] = "skipped: no level cut with 2 usable edges"
            return
        exact = self._model_exact_flows() if hasattr(self, "_model_exact_flows") else None
        exact = exact or {}
        ordered = sorted(best, key=lambda e: (exact.get(e, float("inf")), str(e)))
        ranks = {e: r + 1 for r, e in enumerate(ordered)}
        rank_expr = {i: self.solver.quicksum(ranks[e] * self.edge_vars[(e[0], e[1], i)] for e in ordered
                                             if (e[0], e[1], i) not in zeros) for i in free}
        for (i_prev, i) in pairs:
            self.solver.add_constraint(rank_expr[i] - rank_expr[i_prev] >= 0, name=f"sym_cut_order_i={i}")
        self._cut_order = {"ranks": ranks, "pairs": pairs, "rank_expr": rank_expr}
        stats["cut_order_status"] = "applied"
        stats["cut_order_cut_size"] = len(ordered)
        stats["cut_order_pairs"] = len(pairs)
        stats["optimizations_applied"].add("optimize_with_symmetry_breaking_cut_order")

    def _uses_symmetry_breaking_weight_order(self) -> bool:
        """
        Returns whether the symmetry between the free paths is broken by ordering their weights (see `_apply_symmetry_breaking_weight_order`):
        if `optimize_with_symmetry_breaking_weight_order` is set, the class has path weight variables 
        (`supports_symmetry_breaking_weight_order`), and the path weights are not given.
        """
        return (
            self.optimize_with_symmetry_breaking_weight_order
            and getattr(self, "supports_symmetry_breaking_weight_order", False)
            and self.given_weights is None
        )

    def _apply_symmetry_breaking_weight_order(self, path_weights_vars: dict):
        """
        Breaks the symmetry between the paths that were not fixed by the safety optimizations (the free paths), by ordering 
        their weights: `path_weights_vars[i-1] <= path_weights_vars[i]` for every two consecutive free paths i - 1, i 
        (Grigorjew et al., SEA 2024, constraint 11b). This adds k - 1 constraints, instead of the 2m(k - 1) binary variables 
        and 6m(k - 1) constraints of `_apply_symmetry_breaking_lexicographic_paths`.

        This is valid when the free paths are interchangeable, that is, when permuting them (with their weights and other 
        variables) maps every solution to a solution of the same cost; then some optimal solution has them sorted by weight. 
        This holds for kFlowDecomp, kLeastAbsErrors, kMinPathError and kMinDiscordantNodes, which call this method after creating their 
        path weight variables, and set `supports_symmetry_breaking_weight_order = True`. 
        It does not hold with given path weights, so then this does nothing. 
        It cannot be combined with the lexicographic order of the free paths, so then only the weight order is applied.
        """
        if self.is_solved() or not self._uses_symmetry_breaking_weight_order():
            return

        # The first n_fixed paths were fixed to safe paths or sequences, so they are not interchangeable with the others
        n_fixed = min(len(getattr(self, "paths_to_fix", None) or []), self.k)
        if self._cut_order is not None:
            # With the cut order, the free paths are sorted by (cut rank, weight): the weights are ordered only between
            # consecutive paths using the same cut edge, w_{i-1} - w_i <= M (rank_i - rank_{i-1}), M = the weight bound
            big_m = self._path_weight_ub() if hasattr(self, "_path_weight_ub") else self.w_max
            rank = self._cut_order["rank_expr"]
            for (i_prev, i) in self._cut_order["pairs"]:
                self.solver.add_constraint(
                    path_weights_vars[i_prev] - path_weights_vars[i] <= big_m * (rank[i] - rank[i_prev]),
                    name=f"sym_cut_weight_order_i={i}",
                )
            self.solve_statistics["optimizations_applied"].add("optimize_with_symmetry_breaking_weight_order")
            return
        for i in range(n_fixed + 1, self.k):
            self.solver.add_constraint(
                path_weights_vars[i - 1] <= path_weights_vars[i],
                name=f"sym_weight_order_i={i}",
            )
        self.solve_statistics["optimizations_applied"].add("optimize_with_symmetry_breaking_weight_order")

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
                                          product_ub=None, integer_ub=None, is_path_weight: bool = True):
        # edge_vars are binary: a McCormick product, linear if the weight of path i is fixed by the weight-determining
        # cuts (see flowpaths/utils/safetycuts.py)
        if is_path_weight:
            self._encode_path_weight_product(
                i, binary_var=self.edge_vars[(u, v, i)], weight_var=weight_var, product_var=product_var,
                lb=0, ub=weight_ub, name=name, product_ub=product_ub)
        else:
            self.solver.add_binary_continuous_product_constraint(
                binary_var=self.edge_vars[(u, v, i)], continuous_var=weight_var, product_var=product_var,
                lb=0, ub=weight_ub, name=name, product_ub=product_ub)

    # The edge values of the incumbent are rounded to 0/1 (see AbstractSourceSinkModel._store_incumbent_solution)
    _incumbent_edge_values_are_binary = True

    # solve(), _solve_once() and the solved / incumbent state are in the common core, AbstractSourceSinkModel
    # (flowpaths/abstractsourcesinkmodel.py); these are its hooks
    def _has_external_solution(self) -> bool:
        return self.external_solution_paths is not None

    def _record_solve_once_statistics(self, start_time: float):
        self.solve_statistics[f"milp_solve_time_for_num_paths_{self.k}"] = (
            time.perf_counter() - start_time
        )

        self.solve_statistics[f"milp_solver_status_for_num_paths_{self.k}"] = (
            self.solver.get_model_status()
        )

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

        if self.edge_vars_sol == {}:
            self.edge_vars_sol = self.solver.get_values(self.edge_vars, binary_values=True)

        return self._decode_solution_paths_from_values(self.edge_vars_sol)

    def get_incumbent_solution_paths(self) -> list:
        """
        The paths of the incumbent stored when the solver stopped at the time limit, as paths of the model's graph
        (with `flow_attr_origin="node"`, of its node-expanded graph, with vertices `v.0`, `v.1`). To report them, use
        `get_incumbent_solution()`, which gives them in the names of the input graph, as `get_solution()`.
        """
        if not self.has_incumbent_solution():
            raise Exception("No incumbent solution stored.")
        if getattr(self, "_given_weight_quotient", None) is not None:
            return self._given_weight_quotient.get_incumbent_solution(False)["paths"]
        return self._decode_solution_paths_from_values(self._incumbent_edge_vars_sol)

    def get_incumbent_solution(self, remove_empty_paths=True) -> dict:
        """
        The incumbent stored when the solver stopped at the time limit (see `has_incumbent_solution()`), in the format of
        `get_solution()`: a dict with the paths (key `"paths"`, in the vertex names of the input graph, also with
        `flow_attr_origin="node"`) and, if the model has path weights, their values in the incumbent (key `"weights"`).
        With `remove_empty_paths`, the empty paths and the paths of weight 0 are dropped (E58).
        """
        if getattr(self, "_given_weight_quotient", None) is not None:
            return self._given_weight_quotient.get_incumbent_solution(remove_empty_paths)
        paths = self.get_incumbent_solution_paths()
        weights = None
        if self.given_weights is not None:
            as_int = getattr(self, "weight_type", float) == int
            weights = [round(w) if as_int else float(w) for w in self.given_weights]
        elif getattr(self, "path_weights_vars", None) is not None:
            try:
                values = self.solver.get_values(self.path_weights_vars)
                as_int = getattr(self, "weight_type", float) == int
                weights = [round(values[i]) if as_int else float(values[i]) for i in range(len(paths))]
            except Exception as e:
                utils.logger.debug(f"{__name__}: could not read the path weights of the incumbent: {e}")
        solution = {"_paths_internal": paths, "paths": paths}
        from flowpaths.nodeexpandeddigraph import NodeExpandedDiGraph
        # (kMinDiscordantNodes is always on its node-expanded graph, without flow_attr_origin)
        if (getattr(self, "flow_attr_origin", "edge") == "node" and getattr(self, "G_internal", None) is not None) \
                or isinstance(getattr(self, "G_internal", None), NodeExpandedDiGraph):
            solution["paths"] = self.G_internal.get_condensed_paths(paths)
        if weights is not None:
            solution["weights"] = weights
        if remove_empty_paths:
            keep = [i for i, p in enumerate(solution["paths"]) if len(p) > 0 and (weights is None or weights[i] != 0)]
            solution = {key: [value[i] for i in keep] for key, value in solution.items()}
        return solution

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

    def verify_edge_position(self):
        
        if not self.encode_edge_position:
            return True
        
        self.check_is_solved()

        paths = self.get_solution_paths()

        edge_position_sol = self.solver.get_values(self.edge_position_vars)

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

                if round(path_length_sol[(path_index)]) != path_length:
                    return False
    
    
        return True

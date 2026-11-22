import time
import networkx as nx
import flowpaths.stdag as stdag
import flowpaths.kflowdecomp as kflowdecomp
import flowpaths.kpathcover as kpathcover
import flowpaths.abstractpathmodeldag as pathmodel
import flowpaths.utils.solverwrapper as sw
import flowpaths.utils.graphutils as gu
import flowpaths.mingenset as mgs
import flowpaths.utils as utils
from flowpaths.utils import automode
from flowpaths.utils import optimizationoptions
from flowpaths.utils import mfdbounds
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import componentsplit
from flowpaths.utils import preprocessingcache
from flowpaths.utils import antichains
from flowpaths.utils import safetycuts
from flowpaths.utils import restrictedweights
from flowpaths.utils import safetypropagation
from flowpaths.utils import affinemfd, junctionrefinement
from flowpaths.utils import catfishheuristic
from flowpaths.utils import splitweights
from flowpaths.utils import splitfreecover
from flowpaths.utils import splitcutscan
from flowpaths.utils import pathlp
from flowpaths.utils import constrainedcovers
from flowpaths.utils import constraintflow
from flowpaths.utils import subpathused
from flowpaths.utils import coverweights
import copy
import math

class MinFlowDecomp(pathmodel.AbstractPathModelDAG): # Note that we inherit from AbstractPathModelDAG to be able to use this class to also compute safe paths. 
    """
    A class to decompose a network flow if a directed acyclic graph into a minimum number of weighted paths.
    """

    # Default optimization parameters
    subgraph_lowerbound_size = 20
    subgraph_lowerbound_shift = 18
    use_min_gen_set_lowerbound = False
    use_min_gen_set_lowerbound_partition_constraints = False
    use_min_gen_set_lowerbound_partition_constraints_min_constraint_len = 2
    use_min_gen_set_lowerbound_partition_constraints_limit_num_constraints = 3
    min_gen_set_remove_sums_of_two = True
    optimize_with_given_weights = False
    use_subgraph_scanning_lowerbound = False
    use_subgraph_scanning_weights_in_given_weights_optimization = True
    use_flow_width_lowerbound = True
    use_weighted_cut_lowerbound = True
    optimize_with_mfdw = False
    mfdw_time_limit = 10
    optimize_with_component_split = True
    # The catfish heuristic (Shao and Kingsford; flowpaths/utils/catfishheuristic.py) before MFDW: its decomposition is
    # an upper bound of the loop over k, and its path weights are added to the weights of MFDW (see _solve_with_catfish)
    optimize_with_catfish = False
    catfish_time_limit = 5
    # Exact exchanges of full-route weights on low-dimensional positive support.
    optimize_with_affine_decomposition = False
    affine_max_paths = 128
    affine_use_ilp = False
    affine_time_limit = 2.0
    # Improve a valid Catfish witness by reassigning its path segments at two junctions.
    optimize_with_junction_refinement = False
    junction_refinement_time_limit = 0.4
    # One primal-only MFDW retry after refinement introduces a new weight at gap one.
    optimize_with_junction_mfdw_rescue = False
    junction_mfdw_rescue_time_limit = 10.0
    # "union": one MFDW with W = the default weights and catfish's weights; "second_run": the default MFDW, then a second
    # MFDW with W = catfish's weights and the flow values, below the best decomposition found
    catfish_mfdw_weights = "union"
    # Cheap heuristic decompositions (greedy variants of flowpaths/utils/pathlp.py) before MFDW: the best one is an upper
    # bound of the loop over k (as catfish's), and their path weights are added to the weights of MFDW
    optimize_with_heuristic_weights = False
    # With contiguous subpath constraints (integer weights): a decomposition satisfying them by the bridge reduction of
    # Williams et al. (TCBB 2023; flowpaths/utils/fdscsafety.py): the constraints merged by the greedy of their
    # Algorithm 1, each run replaced by a bridge edge, bridge reweighting, then the greedy (maximum-bottleneck paths)
    # and/or the catfish heuristic on the reduced graph, mapped back. Its number of paths is an upper bound of the loop
    # over k (as catfish's without constraints). fdsc_heuristic_method: "greedy", "catfish" or "best" (both)
    optimize_with_fdsc_heuristic = False
    fdsc_heuristic_method = "best"
    fdsc_heuristic_time_limit = 5
    # With subpath constraints: the constrained width (the minimum number of s-t paths covering the edges with positive
    # flow and containing the constraints) as a lower bound, by one minimum flow (flowpaths/utils/constrainedcovers.py)
    # when the constraints are contiguous with full coverage; otherwise, every k is checked with a kPathCover ILP
    # (alias: optimize_with_constrained_cover_skip)
    use_constrained_width_lowerbound = False
    # With subpath constraints (covered entirely): before anything else, a necessary condition for a decomposition
    # satisfying them to exist, for any k (flowpaths/utils/constraintflow.py: the edges used by pairwise-incompatible
    # constraints carry at least min_weight times their number; one LP). If it fails, solve() returns False at once,
    # instead of trying every k until the time limit.
    check_constraint_flow_feasibility = True
    # Pairwise-incompatible safe lists as a lower bound on k (see flowpaths/utils/safeselection.py, notes/05 §O11)
    use_safe_lists_lowerbound = False
    # With use_safe_lists_lowerbound: compute the safe-lists lower bound first, from the pool of safe lists alone (no
    # ILP), before MFDW and the loop over k (see _safe_lists_lowerbound_from_pool); False: from the first model of the loop
    safe_lists_lowerbound_first = False

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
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
        additional_starts: list = [],
        additional_ends: list = [],
        optimization_options: dict = {},
        solver_options: dict = {},
    ):
        """
        Initialize the Minimum Flow Decomposition model, minimizing the number of paths.

        Parameters
        ----------
        - `G : nx.DiGraph`
            
            The input directed acyclic graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html).

        - `flow_attr : str`
            
            The attribute name from where to get the flow values on the edges.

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

        - `subpath_constraints_coverage: float`, optional
            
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

        - `subpath_constraints_min_weight: float`, optional

            The minimum weight of a solution path covering a subpath constraint (so that a path of weight 0 cannot cover it).
            Default is `None`, meaning 1 if `weight_type` is `int`, and 100 times the solver tolerance (1e-4 by default) if `weight_type` is `float`.

        - `length_attr: str`, optional
            
            The attribute name from where to get the edge lengths (or node length, if `flow_attr_origin` is `"node"`). Defaults to `None`.
            
            - If set, then the subpath lengths (above) are in terms of the edge/node lengths specified in the `length_attr` field of each edge/node.
            - If set, and an edge/node has a missing edge length, then it gets length 1.

        - `elements_to_ignore : list`, optional

            List of edges (or nodes, if `flow_attr_origin` is `"node"`) to ignore when adding constrains on flow explanation by the weighted paths. 
            Default is an empty list. See [ignoring edges documentation](ignoring-edges.md)

        - `additional_starts: list`, optional
            
            List of additional start nodes of the paths. Default is an empty list. See [additional start/end nodes documentation](additional-start-end-nodes.md). **You can set this only if `flow_attr_origin` is `"node"`**.

        - `additional_ends: list`, optional
            
            List of additional end nodes of the paths. Default is an empty list. See [additional start/end nodes documentation](additional-start-end-nodes.md). **You can set this only if `flow_attr_origin` is `"node"`**.

        - `optimization_options : dict`, optional
            
            Dictionary with the optimization options. Default is an empty dict. See [optimization options documentation](solver-options-optimizations.md).
            This class also supports the optimization `"optimize_with_greedy": True` (this is the default value). This
            will use a greedy algorithm to solve the problem, and if the number of paths returned by it equals a lowerbound on the solution size,
            then we know the greedy solution is optimum, and it will use that. The lowerbound used currently is the edge-width of the graph,
            meaning the minimum number of paths needed to cover all edges with non-zero flow (except those in `elements_to_ignore`). This is a correct lowerbound 
            because the paths of positive weight of any flow decomposition must cover all these edges.

        - `solver_options : dict`, optional
            
            Dictionary with the solver options. Default is `{}`. See [solver options documentation](solver-options-optimizations.md).

        Raises
        ------
        `ValueError`

        - If `weight_type` is not `int` or `float`.
        - If some edge does not have the flow attribute specified as `flow_attr`.
        - If the graph does not satisfy flow conservation on nodes different from source or sink.
        - If the graph contains edges with negative (<0) flow values.
        - If the graph is not acyclic.
        - If `flow_attr_origin` is not "node" or "edge".
        """

        # Handling node-weighted graphs
        self.flow_attr_origin = flow_attr_origin
        if self.flow_attr_origin == "node":
            if G.number_of_nodes() == 0:
                utils.logger.error(f"{__name__}: The input graph G has no nodes. Please provide a graph with at least one node.")
                raise ValueError(f"The input graph G has no nodes. Please provide a graph with at least one node.")
            if len(additional_starts) + len(additional_ends) == 0:
                self.G_internal = nedg.NodeExpandedDiGraph(
                    G=G, 
                    node_flow_attr=flow_attr, 
                    node_length_attr=length_attr)
            else:
                self.G_internal = nedg.NodeExpandedDiGraph(
                    G=G, 
                    node_flow_attr=flow_attr, 
                    node_length_attr=length_attr,
                    try_filling_in_missing_flow_attr=True,
                    additional_starts=additional_starts,
                    additional_ends=additional_ends,
                )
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
            if len(additional_starts) + len(additional_ends) > 0:
                utils.logger.error(f"additional_starts and additional_ends are not supported when flow_attr_origin is 'edge'.")
                raise ValueError(f"additional_starts and additional_ends are not supported when flow_attr_origin is 'edge'.")
            self.G_internal = G
            subpath_constraints_internal = subpath_constraints
            if not all(isinstance(edge, tuple) and len(edge) == 2 for edge in elements_to_ignore):
                utils.logger.error(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
                raise ValueError(f"elements_to_ignore must be a list of edges (i.e. tuples of nodes), not {elements_to_ignore}")
            edges_to_ignore_internal = elements_to_ignore

        else:
            utils.logger.error(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")
            raise ValueError(f"flow_attr_origin must be either 'node' or 'edge', not {self.flow_attr_origin}")

        self.G = self.G_internal
        self.subpath_constraints = subpath_constraints_internal
        self.edges_to_ignore = edges_to_ignore_internal
        
        self.flow_attr = flow_attr
        # Integer weights for integral flow values given as floats (option optimize_with_integer_weights_for_integral_flows,
        # see utils/automode.py)
        weight_type, weight_type_converted = automode.integer_weight_type(
            self, self.G, flow_attr, weight_type, self.edges_to_ignore, optimization_options)
        self.weight_type = weight_type
        self.subpath_constraints_coverage = subpath_constraints_coverage
        self.subpath_constraints_coverage_length = subpath_constraints_coverage_length
        self.subpath_constraints_min_weight = subpath_constraints_min_weight
        self.length_attr = length_attr
        # Partially used subpath constraints (see flowpaths/utils/subpathused.py): whether some may be left out (then the
        # optimizations using every constraint as a fact are skipped; the models of the loop get the same parameters)
        self.subpath_constraints_used = subpath_constraints_used
        self.subpath_constraints_used_length = subpath_constraints_used_length
        self._subpath_constraints_relaxed = subpathused.relaxed_for(
            self.G, self.subpath_constraints, length_attr, subpath_constraints_used, subpath_constraints_used_length, __name__)
        self.optimization_options = optimizationoptions.process_optimization_options(optimization_options, caller=type(self).__name__)
        splitcutscan.validate_options(self.optimization_options)
        affinemfd.validate_options(self.optimization_options)
        rescue_cap = self.optimization_options.get("junction_mfdw_rescue_time_limit", self.junction_mfdw_rescue_time_limit)
        if isinstance(rescue_cap, bool) or not isinstance(rescue_cap, (int, float)) or not math.isfinite(rescue_cap) or rescue_cap < 0:
            raise ValueError("junction_mfdw_rescue_time_limit must be finite and nonnegative")
        # A copy of the options. With the auto mode (optimization_options={"mode": "auto"}, see utils/automode.py), the
        # options that the user did not set are chosen from features of the graph; the models created internally receive
        # the resolved options (without "mode")
        self.optimization_options = automode.apply_auto_mode(
            self, self.G, self.optimization_options, flow_attr=self.flow_attr, weight_type=self.weight_type, k=None,
            constraints=self.subpath_constraints,
            edges_to_ignore=self.edges_to_ignore, error_scaling=None, given_weights=None,
            full_coverage=subpathused.full_coverage(self.G, self.subpath_constraints, self.subpath_constraints_coverage, self.subpath_constraints_coverage_length, self.length_attr),
            constraints_relaxed=self._subpath_constraints_relaxed,
            weight_type_converted=weight_type_converted)
        self.solver_options = solver_options
        self.time_limit = self.solver_options.get("time_limit", sw.SolverWrapper.time_limit)
        self.solve_time_start = None

        self.solve_statistics = {}
        automode.record_report(self)
        self._solution = None
        self._lowerbound_k = None
        self._is_solved = False

        # Internal variables
        self._generating_set = None
        self._all_subgraph_weights = None
        self._given_weights_model = None
        self._source_flow = None
        self._mfdw_model = None
        self._junction_original_mfdw = None
        self._junction_rescue_used = False
        self._catfish_model = None
        self._heuristic_model = None
        self._fdsc_model = None
        # Statistics of the lower bounds and of the MFDW upper bound, added to solve_statistics
        self._bounds_statistics = {}
        self._component_models = None
        self._preprocessing_cache = None

        utils.logger.info(f"{__name__}: initialized with graph id = {utils.fpid(G)}")

    def solve(self) -> bool:
        """
        Attempts to solve the flow decomposition problem using a model with varying number of paths.

        This method iterates over a range of possible path numbers, creating and solving a flow decomposition model for each count.
        If a solution is found, it stores the solution and relevant statistics, and returns True. If no solution is found after
        iterating through all possible path counts, it returns False.

        Returns:
            bool: True if a solution is found, False otherwise.

        Note:
            This overloads the `solve()` method from `AbstractPathModelDAG` class.
        """
        self.solve_time_start = time.perf_counter()
        self._component_models = None
        # The kFlowDecomp models for the different k share the preprocessing not depending on k
        self._preprocessing_cache = preprocessingcache.new_cache_if_enabled(self.optimization_options)
        self._reuse_auto_mode_st_graph()

        if self.optimization_options.get("optimize_with_affine_decomposition", self.optimize_with_affine_decomposition):
            # The public constrained-width option requests a separately recorded cover
            # bound. Compute it through its normal cached path even if affine closes k.
            if self._uses_constrained_width():
                self.get_lowerbound_k()
            certificate = self._affine_certificate()
            if certificate is not None:
                k = len(certificate.get_solution()["paths"])
                self._lowerbound_k = k
                max_k = self.optimization_options.get("exact_flow_max_k")
                if max_k is not None and k > max_k:
                    self._bounds_statistics["exact_flow_max_k_exceeded"] = True
                    self.solve_statistics.update(self._bounds_statistics)
                    return False
                return self._accept_decomposition(certificate)

        if self._constraint_flow_is_infeasible():
            self._bounds_statistics["constraint_flow_infeasible"] = True
            self.solve_statistics.update(self._bounds_statistics)
            return False

        # Internal (the exact-flow step of the error models, see flowpaths/utils/exactflow.py): only decide whether a
        # decomposition into at most max_k paths exists; the loop stops above max_k
        max_k = self.optimization_options.get("exact_flow_max_k", None)

        # A minimum flow decomposition is the union of minimum flow decompositions of the weakly connected components
        if self.optimization_options.get("optimize_with_component_split", MinFlowDecomp.optimize_with_component_split):
            component_split_plan = self._get_component_split_plan()
            if component_split_plan is not None:
                return self._solve_with_component_split(component_split_plan)

        if self.optimization_options.get("optimize_with_given_weights", MinFlowDecomp.optimize_with_given_weights):            
            self._solve_with_given_weights()

        # With use_safe_lists_lowerbound, the loop skips the values of k below the safe-lists lower bound. With
        # safe_lists_lowerbound_first, it is computed here from the pool of safe lists alone (no ILP), so that it also
        # certifies the greedy decomposition (greedy = lower bound: no MFDW, no ILP), gives MFDW a stronger bound, and
        # the loop starts at it; otherwise, it is computed from the first kFlowDecomp model of the loop.
        use_safe_lists_lowerbound = self.optimization_options.get("use_safe_lists_lowerbound", MinFlowDecomp.use_safe_lists_lowerbound)
        safe_lists_lowerbound = None
        mfdw_lowerbound = None
        first = self.optimization_options.get("safe_lists_lowerbound_first", MinFlowDecomp.safe_lists_lowerbound_first)
        if first not in (True, False, "keep_mfdw_bound"):
            raise ValueError(f"safe_lists_lowerbound_first must be True, False or 'keep_mfdw_bound', not {first!r}")
        if use_safe_lists_lowerbound and first:
            if first == "keep_mfdw_bound":
                # MFDW keeps the lower bound of get_lowerbound_k() as its constraint (it is skipped if the greedy meets
                # the safe-lists lower bound)
                mfdw_lowerbound = self.get_lowerbound_k()
            safe_lists_lowerbound = self._safe_lists_lowerbound_from_pool()

        # Cover then weights (see flowpaths/utils/coverweights.py): one minimum cover of the edges with positive flow
        # containing the subpath constraints has the constrained width t (a lower bound); integer weights of its paths
        # that explain the flow exactly give an optimal decomposition, and the loop over k is not run
        if coverweights.is_enabled(self):
            greedy = self._greedy_num_paths()
            if greedy is not None and greedy <= self.get_lowerbound_k():
                self._bounds_statistics["cover_weights_status"] = "skipped: the greedy decomposition meets the lower bound"
            else:
                certificate = coverweights.mfd_certificate(self)
                if certificate is not None:
                    return self._accept_decomposition(certificate)

        self._catfish_model = None
        catfish_mfdw_weights = self.optimization_options.get("catfish_mfdw_weights", MinFlowDecomp.catfish_mfdw_weights)
        if catfish_mfdw_weights not in ("union", "second_run"):
            raise ValueError(f"catfish_mfdw_weights must be 'union' or 'second_run', not {catfish_mfdw_weights!r}")
        refine = self.optimization_options.get("optimize_with_junction_refinement", self.optimize_with_junction_refinement)
        if self.optimization_options.get("optimize_with_catfish", self.optimize_with_catfish or refine):
            self._solve_with_catfish()

        self._heuristic_model = None
        if self.optimization_options.get("optimize_with_heuristic_weights", MinFlowDecomp.optimize_with_heuristic_weights):
            self._solve_with_heuristics()

        self._fdsc_model = None
        if self.optimization_options.get("optimize_with_fdsc_heuristic", MinFlowDecomp.optimize_with_fdsc_heuristic):
            self._solve_with_fdsc_heuristic()

        if self.optimization_options.get("optimize_with_mfdw", MinFlowDecomp.optimize_with_mfdw):
            before = getattr(self, "_lowerbound_before_new_bounds", None)
            if before is not None and before < self.get_lowerbound_k():
                mfdw_lowerbound = before if mfdw_lowerbound is None else min(mfdw_lowerbound, before)
            self._solve_with_mfdw(mfdw_lowerbound)

        # Preserve the original Catfish upper bound and weight domain in MFDW.
        # Refining first can make that native search harder even with a smaller
        # incumbent. The valid refined witness is still available to the k-loop.
        if refine and self._catfish_model is not None:
            before_refinement = self._incumbent_upper_bound()
            self._refine_catfish_incumbent()
            if self.optimization_options.get("optimize_with_junction_mfdw_rescue", self.optimize_with_junction_mfdw_rescue):
                self._rescue_junction_mfdw(before_refinement)

        # A minimum flow decomposition has at most as many paths as edges (e.g. exactly one per edge in a star),
        # so we try also k = number of edges. With subpath constraints, at most one more path per constraint: if a
        # decomposition exists, removing min_weight from the weight of one covering path per constraint leaves a flow
        # decomposable into at most as many paths as edges.
        for i in range(self.get_lowerbound_k(), self.G.number_of_edges() + len(self.subpath_constraints) + 1):
            if safe_lists_lowerbound is not None and i < safe_lists_lowerbound:
                continue
            if max_k is not None and i > max_k:
                # every k' <= max_k was excluded (or skipped by a valid lower bound)
                self._bounds_statistics["exact_flow_max_k_exceeded"] = True
                self.solve_statistics.update(self._bounds_statistics)
                return False
            utils.logger.info(f"{__name__}: iteration with k = {i}")
            fd_model = None
            # Checking if we have already found a solution with the same number of paths
            # via the min gen set and given weights approach
            if self._given_weights_model is not None and self._given_weights_model.is_solved():
                if len(self._given_weights_model.get_solution(remove_empty_paths=True)["paths"]) == i:
                    fd_model = self._given_weights_model
            # The decompositions of MFDW and of the catfish heuristic have at least as many paths as a minimum flow
            # decomposition, and no solution with fewer than i paths exists, so we use the best one once i reaches its
            # number of paths.
            if fd_model is None:
                incumbent = self._best_incumbent()
                if incumbent is not None and len(incumbent.get_solution()["paths"]) <= i:
                    fd_model = incumbent

            if fd_model is None:
                # We never pass a non-positive time limit to the solver; if the time budget is exhausted, we stop.
                if self._loop_time_limit_reached(i):
                    return False
                # The split weights at k = w + j (see flowpaths/utils/splitweights.py): k decided exactly, without the
                # kFlowDecomp model, by the candidates or a compact exact model
                try:
                    split_status, split_model = self._decide_split_k(i)
                except sw.ModelBuildTimeLimitError:
                    utils.logger.info(f"{__name__}: build time limit reached in split decision with k = {i}")
                    self._bounds_statistics["split_weights_build_time_limit_reached_k"] = i
                    split_status, split_model = None, None
                if split_status == "infeasible":
                    continue
                if split_status == "solved":
                    fd_model = split_model

            if fd_model is None:
                # One deadline for the whole loop, the outer deadline self.solve_time_start + self.time_limit: every
                # stage below (cover check, propagation, construction, safe lists, probe, solve) first checks it, every
                # child is built with the time left at its construction (_loop_solver_options, so a split decision that
                # used time does not leave the fallback a stale limit), and the kFlowDecomp child inherits the absolute
                # deadline (_solve_deadline, see utils/timebudget.py), so that the rows added right before its native
                # solve and the probe count too (C7).
                if self._loop_time_limit_reached(i):
                    return False
                try:
                    # With subpath constraints: if no i paths cover the edges and the constraints, skip k = i
                    if self._constrained_cover_is_infeasible(i, self._loop_solver_options()):
                        continue
                    if self._loop_time_limit_reached(i):
                        return False
                    # The propagation after the anchors proves k = i infeasible without an ILP (see utils/safetypropagation.py)
                    if safetypropagation.mfd_k_is_infeasible(self, i):
                        continue
                    if self._loop_time_limit_reached(i):
                        return False
                    # The model must also be built within the remaining time (a model with large k and many edges can
                    # take longer to build than the whole time limit, bug E48)
                    build_start = time.perf_counter()
                    fd_model = self._new_kflowdecomp_model(
                        i, self._get_optimization_options_with_cache(), self._loop_solver_options())
                    self._bounds_statistics["layered_model_build_time"] = self._bounds_statistics.get(
                        "layered_model_build_time", 0) + time.perf_counter() - build_start
                    self._bounds_statistics["layered_models_built"] = self._bounds_statistics.get("layered_models_built", 0) + 1
                    fd_model._solve_deadline = self.solve_time_start + self.time_limit
                    if not fd_model.is_solved() and self._loop_time_limit_reached(i):
                        return False
                    if use_safe_lists_lowerbound and safe_lists_lowerbound is None:
                        safe_lists_lowerbound = self._safe_lists_lowerbound(fd_model, i)
                        if safe_lists_lowerbound > i:
                            continue
                    if not fd_model.is_solved() and self._loop_time_limit_reached(i):
                        return False
                    # The restricted-weight probe at k = i (see flowpaths/utils/restrictedweights.py); it returns a
                    # solved model of its own or fd_model itself
                    fd_model = restrictedweights.run_probe(self, fd_model, i)
                    if not fd_model.is_solved():
                        if self._loop_time_limit_reached(i):
                            return False
                        solve_start = time.perf_counter()
                        fd_model.solve()
                        self._bounds_statistics["layered_model_solve_time"] = self._bounds_statistics.get(
                            "layered_model_solve_time", 0) + time.perf_counter() - solve_start
                except sw.ModelBuildTimeLimitError:
                    # The cover and probe models, the construction and the rows added by the solve can reach their build
                    # deadline: a time limit, never an infeasibility
                    if fd_model is not None and getattr(fd_model, "solver", None) is not None:
                        fd_model.solver.did_timeout = True
                    utils.logger.info(f"{__name__}: time limit reached while building the model with k = {i}")
                    self._bounds_statistics["build_time_limit_reached_k"] = i
                    self.solve_statistics.update(self._bounds_statistics)
                    return False

            if fd_model.is_solved():
                return self._accept_decomposition(fd_model)
            elif fd_model.solver.get_model_status() != sw.SolverWrapper.infeasible_status:
                # If the model is not solved and the status is not infeasible,
                # it means that the solver stopped because of an unexpected termination,
                # thus we cannot conclude that the model is infeasible.
                # In this case, we stop the search.
                return False

        return False

    def _decide_split_k(self, k: int):
        """The exact split stages at k: the cut-anchored decision (`optimize_with_anchored_split`, only in its gate, see
        flowpaths/utils/splitfreecover.py), else the split weights (`optimize_with_split_weights`). Returns
        ("infeasible", None), ("solved", model) or (None, None).

        Not run when a known decomposition already has at most k paths: the loop takes the MFDW / catfish incumbents
        before this call, and the kFlowDecomp model at k accepts the greedy decomposition without an ILP, so a split
        model would only find another optimum (it cost up to 1 s on small graphs whose lower bound meets the greedy,
        notes/58 §5). Statistic: `split_decision_skipped_k`."""
        upper = self._incumbent_upper_bound()
        if upper is not None and upper <= k:
            self._bounds_statistics["split_decision_skipped_k"] = k
            return None, None
        status, model = splitcutscan.mfd_decide_k(self, k)
        if status is not None:
            return status, model
        if self.time_limit - self.solve_time_elapsed <= 0:
            return None, None
        status, model = splitfreecover.mfd_decide_k(self, k)
        if status == "unknown":
            return None, None
        if status is not None:
            return status, model
        return splitweights.mfd_decide_k(self, k)

    def _loop_time_limit_reached(self, k: int) -> bool:
        if self.time_limit - self.solve_time_elapsed > 0:
            return False
        utils.logger.info(f"{__name__}: time limit reached in iteration with k = {k}")
        self._bounds_statistics["time_limit_reached_k"] = k
        self.solve_statistics.update(self._bounds_statistics)
        return True

    def _loop_solver_options(self) -> dict:
        """Fresh remaining budgets for the next child construction; caller checks that time remains."""
        options = copy.deepcopy(self.solver_options)
        remaining = self.time_limit - self.solve_time_elapsed
        if remaining <= 0:
            raise sw.ModelBuildTimeLimitError("the parent MFD time budget was exhausted")
        if remaining != float("inf"):
            options["time_limit"] = remaining
            options["build_time_limit"] = min(options.get("build_time_limit", float("inf")), remaining)
        return options

    def _accept_decomposition(self, fd_model) -> bool:
        """The solution of `fd_model` (a solved model with `get_solution()`) becomes the minimum flow decomposition."""
        self._solution = self._remove_zero_weight_paths(fd_model.get_solution(remove_empty_paths=True))
        if self.flow_attr_origin == "node":
            # If the flow_attr_origin is "node", we need to convert the solution paths from the expanded graph to paths in the original graph.
            self._solution["_paths_internal"] = self._solution["paths"]
            self._solution["paths"] = self.G_internal.get_condensed_paths(self._solution["paths"])
        self.set_solved()
        self.solve_statistics = fd_model.solve_statistics
        automode.record_report(self)
        self.solve_statistics.update(self._bounds_statistics)
        self.solve_statistics["mfd_solve_time"] = time.perf_counter() - self.solve_time_start
        self.fd_model = fd_model
        return True

    def _reuse_auto_mode_st_graph(self):
        # With the auto mode, the features were computed on an stDAG of self.G (with its width, and the greedy
        # decomposition when the flow is conserved); the loop over k reuses it (the same construction as its own)
        st_graph = getattr(self, "_auto_mode_st_graph", None)
        if self._preprocessing_cache is None or not isinstance(st_graph, stdag.stDAG) or st_graph.base_graph is not self.G:
            return
        self._preprocessing_cache.get_st_graph("stdag", lambda: st_graph)
        greedy = st_graph.__dict__.get("_auto_mode_greedy")
        if greedy is not None and greedy[0] == self.flow_attr:
            self._preprocessing_cache.get("greedy_decomposition", lambda: ([list(p) for p in greedy[1]], list(greedy[2])),
                                          anchor=st_graph)

    def _new_kflowdecomp_model(self, k: int, optimization_options: dict, solver_options: dict):
        # The kFlowDecomp model with k paths of the loop over k
        return kflowdecomp.kFlowDecomp(
            G=self.G,
            flow_attr=self.flow_attr,
            k=k,
            weight_type=self.weight_type,
            subpath_constraints=self.subpath_constraints,
            subpath_constraints_coverage=self.subpath_constraints_coverage,
            subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
            subpath_constraints_min_weight=self.subpath_constraints_min_weight,
            **subpathused.option_kwargs(self),
            length_attr=self.length_attr,
            elements_to_ignore=self.edges_to_ignore,
            optimization_options=optimization_options,
            solver_options=solver_options,
        )

    def _st_graph(self):
        # The stDAG of self.G, shared with the kFlowDecomp models of the loop (see utils/preprocessingcache.py)
        return preprocessingcache.cached_st_graph(self._preprocessing_cache, "stdag", lambda: stdag.stDAG(self.G))

    def _greedy_num_paths(self):
        """
        The number of paths of the greedy decomposition that the kFlowDecomp models of the loop accept as soon as k
        reaches it (`optimize_with_greedy`, no ignored edges, conserved flow, subpath constraints satisfied), or
        `None` if the greedy does not apply. The decomposition is shared with these models through the cache.
        """
        if not (self.optimization_options.get("optimize_with_greedy", kflowdecomp.kFlowDecomp.optimize_with_greedy)
                and len(self.edges_to_ignore) == 0 and gu.check_flow_conservation(self.G, self.flow_attr)):
            return None
        stG = preprocessingcache.cached_st_graph(self._preprocessing_cache, "stdag", lambda: stdag.stDAG(self.G))
        paths, _ = preprocessingcache.cached(self._preprocessing_cache, "greedy_decomposition",
                                             lambda: stG.decompose_using_max_bottleneck(self.flow_attr), anchor=stG)
        if len(paths) == 0:
            return None
        # (as kFlowDecomp._get_solution_with_greedy: E62, and partially used constraints)
        if len(self.subpath_constraints) > 0:
            _, weights = preprocessingcache.cached(self._preprocessing_cache, "greedy_decomposition",
                                                   lambda: stG.decompose_using_max_bottleneck(self.flow_attr), anchor=stG)
            min_weight = componentsplit.constraint_min_weight(self.weight_type, self.subpath_constraints_min_weight, self.solver_options)
            if not subpathused.solution_satisfies(
                    stG, self.subpath_constraints, [set(zip(P[:-1], P[1:])) for P in paths], list(weights),
                    self.subpath_constraints_coverage, self.subpath_constraints_coverage_length, self.length_attr,
                    min_weight, self.subpath_constraints_used, self.subpath_constraints_used_length, tolerance=1e-9):
                return None
        return len(paths)

    def _safe_lists_lowerbound_from_pool(self) -> int:
        """
        The safe-lists lower bound of `use_safe_lists_lowerbound`, computed before MFDW and the loop over k
        (`safe_lists_lowerbound_first`) from the pool of safe lists of a kFlowDecomp model that is not built (the
        internal option `safe_lists_pool_only`: the contraction, the pool and its selection, no ILP; they are stored
        in the cache of the loop, so the models of the loop reuse them). The pool of kFlowDecomp does not depend on
        k (its trusted edges are the edges with positive flow), and every list of it lies in some path of every
        decomposition satisfying the subpath constraints (flow-safe paths and sequences, safe sequences of the edges
        with positive flow, subpath constraints with full coverage), so c pairwise-incompatible lists of it prove
        k >= c for every decomposition. If the greedy decomposition already meets the lower bound of
        `get_lowerbound_k()`, nothing is computed (the loop accepts it at its first k). The lower bound is raised to
        c; then the greedy is certified if it has c paths (MFDW is skipped), MFDW stops as soon as it meets c, and
        the loop starts at c. Statistics: `safe_lists_lowerbound*`.
        """
        lowerbound = self.get_lowerbound_k()
        greedy = self._greedy_num_paths()
        if greedy is not None:
            self._bounds_statistics["greedy_num_paths"] = greedy
            if greedy <= lowerbound:
                self._bounds_statistics["safe_lists_lowerbound_first"] = "skipped: greedy meets the lower bound"
                return None
        start_time = time.perf_counter()
        options = {**self._get_optimization_options_with_cache(), "optimize_with_greedy": False, "safe_lists_pool_only": True}
        pool_model = self._new_kflowdecomp_model(lowerbound, options, copy.deepcopy(self.solver_options))
        self._bounds_statistics["safe_lists_lowerbound_first"] = "computed"
        bound = self._safe_lists_lowerbound(pool_model, lowerbound)
        self._bounds_statistics["safe_lists_lowerbound_first_time"] = time.perf_counter() - start_time
        if greedy is not None and greedy <= bound:
            self._bounds_statistics["safe_lists_lowerbound_greedy_certified"] = 1
        return bound

    def _safe_lists_lowerbound(self, fd_model, k: int) -> int:
        """
        The lower bound of `use_safe_lists_lowerbound`: the size of a set of pairwise-incompatible safe lists of the
        kFlowDecomp model `fd_model` (built for k, not solved; see `AbstractPathModelDAG.get_safe_lists_lower_bound`).
        Every list of its pool lies in some positive-weight path of every decomposition satisfying the subpath
        constraints (flow-safe paths and sequences, safe sequences of the edges with positive flow, subpath constraints),
        and pairwise-incompatible lists lie in different paths, so every solution has at least this many paths. If it
        exceeds k, the lower bound `_lowerbound_k` is raised to it. The statistics are `safe_lists_lowerbound*`.
        """
        start_time = time.perf_counter()
        bound = 0
        if not fd_model.is_solved():
            bound = fd_model.get_safe_lists_lower_bound()
        self._bounds_statistics["safe_lists_lowerbound"] = bound
        self._bounds_statistics["safe_lists_lowerbound_time"] = time.perf_counter() - start_time
        if bound > k:
            utils.logger.info(f"{__name__}: the safe-lists lower bound {bound} exceeds k = {k}, for graph id = {utils.fpid(self.G)}")
            self._lowerbound_k = max(self._lowerbound_k or 0, bound)
            self._bounds_statistics["safe_lists_lowerbound_improved"] = 1
        return bound

    def _constraint_flow_is_infeasible(self) -> bool:
        """
        With `check_constraint_flow_feasibility` (default `True`) and subpath constraints that must be covered
        entirely: whether no flow decomposition satisfies them, for any number of paths, by the necessary condition of
        `flowpaths/utils/constraintflow.py` (one LP, on the remaining time). Statistics: `constraint_flow_check`,
        `constraint_flow_check_time`.
        """
        # (not with partially used constraints: the theorem needs every constraint, flowpaths/utils/subpathused.py)
        full_coverage = subpathused.full_coverage(self.G, self.subpath_constraints, self.subpath_constraints_coverage, self.subpath_constraints_coverage_length, self.length_attr) \
            and not self._subpath_constraints_relaxed
        if len(self.subpath_constraints) == 0 or not full_coverage or not self.optimization_options.get(
                "check_constraint_flow_feasibility", MinFlowDecomp.check_constraint_flow_feasibility):
            return False
        min_weight = componentsplit.constraint_min_weight(self.weight_type, self.subpath_constraints_min_weight, self.solver_options)
        infeasible = constraintflow.constraint_flow_is_infeasible(
            self.G, self.flow_attr, self.edges_to_ignore, self.subpath_constraints, min_weight, self.solver_options,
            time_limit=self.time_limit - self.solve_time_elapsed, statistics=self._bounds_statistics)
        if infeasible:
            utils.logger.warning(f"{__name__}: no flow decomposition satisfies the subpath constraints, for any number of paths ({self._bounds_statistics['constraint_flow_check']}), graph id = {utils.fpid(self.G)}")
        return infeasible

    def _uses_constrained_width(self) -> bool:
        return len(self.subpath_constraints) > 0 and self.optimization_options.get(
            "use_constrained_width_lowerbound", MinFlowDecomp.use_constrained_width_lowerbound)

    def _constrained_width_items(self, stG):
        """The required edges and the constraints of the constrained width (see `_constrained_width_lowerbound`), or
        `None` if the polynomial algorithm does not apply (gapped constraints, or not full coverage)."""
        full_coverage = subpathused.full_coverage(self.G, self.subpath_constraints, self.subpath_constraints_coverage, self.subpath_constraints_coverage_length, self.length_attr) \
            and not self._subpath_constraints_relaxed
        if not full_coverage or not all(constrainedcovers.is_contiguous_edge_path(R) for R in self.subpath_constraints):
            return None
        not_required = set(self.edges_to_ignore) | stG.get_zero_flow_edges(self.flow_attr)
        required = [(u, v) for (u, v) in stG.edges() if u != stG.source and v != stG.sink and (u, v) not in not_required]
        return required, [list(R) for R in self.subpath_constraints]

    def _constrained_width_lowerbound(self, stG, lowerbound: int) -> int:
        """
        With `use_constrained_width_lowerbound` (default `False`; alias `optimize_with_constrained_cover_skip`) and
        subpath constraints: the *constrained width*, the minimum number of s-t paths covering the edges with positive
        flow (not ignored) and containing every subpath constraint. The positive-weight paths of a flow decomposition
        satisfying the constraints are such a cover, so it is a lower bound on k. It is one minimum flow without merging
        the constraints (`flowpaths/utils/constrainedcovers.py`), when the constraints are contiguous with full coverage;
        otherwise (gapped constraints, partial coverage), every k of the loop is checked with a kPathCover ILP instead
        (`_constrained_cover_is_infeasible`). Statistics: `constrained_width_lowerbound`, `constrained_width_time`, and
        `constrained_cover_skipped_k` (the values of k it skips).
        """
        if not self._uses_constrained_width():
            return lowerbound
        start_time = time.perf_counter()
        items = self._constrained_width_items(stG)
        statistics = self._bounds_statistics
        if items is None:
            statistics["constrained_width_status"] = "kPathCover per k (gapped constraints or partial coverage)"
            return lowerbound
        try:
            width = constrainedcovers.edge_constrained_width(stG, items[0], items[1])
        except ValueError as e:  # (a constraint not on a path of the graph: left to the models)
            statistics["constrained_width_status"] = f"skipped: {e}"
            return lowerbound
        statistics["constrained_width_time"] = time.perf_counter() - start_time
        statistics["constrained_width_status"] = "min flow"
        if width is None:
            return lowerbound
        statistics["constrained_width_lowerbound"] = width
        if width > lowerbound:
            statistics["constrained_cover_skipped_k"] = list(range(lowerbound, width))
            utils.logger.info(f"{__name__}: the constrained width {width} exceeds the lower bound {lowerbound}")
            return width
        return lowerbound

    def _constrained_cover_is_infeasible(self, k: int, solver_options: dict) -> bool:
        """
        With `use_constrained_width_lowerbound`, when the constrained width is not computed by a minimum flow (gapped
        constraints, or partial coverage): whether no k s-t paths cover the edges with positive flow (not ignored) and
        contain every subpath constraint (with its coverage). The positive-weight paths of a flow decomposition with at
        most k paths are such a cover, so if the 0/1 model `kPathCover` with k paths is infeasible, then so is
        `kFlowDecomp` with k paths, and k is skipped. If the check does not finish (time limit), k is not skipped. The
        skipped values of k are in `solve_statistics["constrained_cover_skipped_k"]`.
        """
        if not self._uses_constrained_width() or self._constrained_width_items(self._st_graph()) is not None:
            return False
        start_time = time.perf_counter()
        zero_flow_edges = [(u, v) for u, v, data in self.G.edges(data=True) if data.get(self.flow_attr, None) == 0]
        cover_model = kpathcover.kPathCover(
            G=self.G,
            k=k,
            cover_type="edge",
            subpath_constraints=self.subpath_constraints,
            subpath_constraints_coverage=self.subpath_constraints_coverage,
            subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
            **subpathused.option_kwargs(self),
            length_attr=self.length_attr,
            elements_to_ignore=list(set(self.edges_to_ignore) | set(zero_flow_edges)),
            solver_options=solver_options,
        )
        # (its construction is charged to the loop's outer deadline, as for the kFlowDecomp children)
        cover_model._solve_deadline = self.solve_time_start + self.time_limit
        if not cover_model.is_solved() and self._loop_time_limit_reached(k):
            return False
        cover_model.solve()
        infeasible = (not cover_model.is_solved()) and cover_model.solver.get_model_status() == sw.SolverWrapper.infeasible_status
        statistics = self._bounds_statistics
        statistics["constrained_cover_time"] = statistics.get("constrained_cover_time", 0) + time.perf_counter() - start_time
        # (the time of the check is taken from the budget of the kFlowDecomp model with k paths: the loop builds it
        # with the time left after the check, _loop_solver_options)
        if infeasible:
            statistics.setdefault("constrained_cover_skipped_k", []).append(k)
            utils.logger.info(f"{__name__}: no {k} paths cover the edges and the subpath constraints; skipping k = {k}")
        return infeasible

    def _get_optimization_options_with_cache(self) -> dict:
        # The optimization options of the kFlowDecomp models of the loop over k, with the cache they share. The loop
        # reaches k only if no decomposition into fewer than k paths exists, so all paths of their solutions have
        # positive weight ("positive_path_weights", read by the forced weights, see utils/restrictedweights.py)
        options = {**self.optimization_options, "positive_path_weights": True}
        if self._preprocessing_cache is None:
            return options
        return {**options, "preprocessing_cache": self._preprocessing_cache}

    def _get_component_split_plan(self):
        """
        Returns the plan for solving the weakly connected components of the internal graph separately
        (see `componentsplit.plan_flow_decomposition_split`), or `None` if the graph is not split.

        For node-weighted graphs with additional start or end nodes, the global source and sink nodes added by
        `NodeExpandedDiGraph` are not considered as connecting the components (a path uses them only at its ends).
        """
        # (with partially used constraints the requirement couples the components, flowpaths/utils/subpathused.py)
        if self._subpath_constraints_relaxed:
            self._bounds_statistics["component_split_status"] = "skipped: partially used subpath constraints"
            return None
        hub_nodes = []
        if self.flow_attr_origin == "node":
            for hub in [self.G_internal.global_source_id, self.G_internal.global_sink_id]:
                hub_nodes += [hub + ".0", hub + ".1"]
        return componentsplit.plan_flow_decomposition_split(
            G=self.G,
            flow_attr=self.flow_attr,
            edges_to_ignore=self.edges_to_ignore,
            constraints=self.subpath_constraints,
            hub_nodes=hub_nodes,
            cyclic=False,
            constraint_min_weight=componentsplit.constraint_min_weight(self.weight_type, self.subpath_constraints_min_weight, self.solver_options),
        )

    def _solve_with_component_split(self, plan: dict) -> bool:
        """
        Solves a `MinFlowDecomp` model (with all the optimizations and lower bounds) on every weakly connected
        component needing paths, within the remaining time budget, and merges their solutions
        (see `componentsplit.solve_flow_decomposition_on_components`, shared with `MinFlowDecompCycles`).
        """
        def make_component_model(component, optimization_options, solver_options):
            return MinFlowDecomp(
                G=component["graph"],
                flow_attr=self.flow_attr,
                flow_attr_origin="edge",
                weight_type=self.weight_type,
                subpath_constraints=component["constraints"],
                subpath_constraints_coverage=self.subpath_constraints_coverage,
                subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
                subpath_constraints_min_weight=self.subpath_constraints_min_weight,
                length_attr=self.length_attr,
                elements_to_ignore=component["edges_to_ignore"],
                optimization_options=optimization_options,
                solver_options=solver_options,
            )

        # Without the options referring to the whole graph (e.g. the lower bound "lowerbound_k")
        return componentsplit.solve_flow_decomposition_on_components(
            self, plan, make_component_model,
            component_optimization_options=componentsplit.component_optimization_options(self.optimization_options),
            sequences_key="paths", time_statistic_key="mfd_solve_time")

    def _solve_with_given_weights(self) -> bool:

        all_weights = set({self.G.edges[e][self.flow_attr] for e in self.G.edges() if self.flow_attr in self.G.edges[e]})
        all_weights_list = list(all_weights)
        
        # We call this so that the generating set is computed and stored in the class, if this optimization is activated
        _ = self.get_lowerbound_k()

        if self._generating_set is not None:
            all_weights.update(self._generating_set)
            all_weights_list = list(all_weights)

        # print("all_weights_list", sorted(all_weights_list))

        if self.optimization_options.get("use_subgraph_scanning_weights_in_given_weights_optimization", MinFlowDecomp.use_subgraph_scanning_weights_in_given_weights_optimization):
            if self._all_subgraph_weights is not None:
                all_weights.update(self._all_subgraph_weights)
                all_weights_list = list(all_weights)
        
        # print("all_weights_list", sorted(all_weights_list))

        given_weights_optimization_options = copy.deepcopy(self.optimization_options)
        given_weights_optimization_options["optimize_with_greedy"] = False
        utils.logger.info(f"{__name__}: Solving with given weights = {all_weights_list}")

        given_weights_kfd_solver_options = copy.deepcopy(self.solver_options)
        if "time_limit" in given_weights_kfd_solver_options:
            given_weights_kfd_solver_options["time_limit"] = self.time_limit - self.solve_time_elapsed
            if given_weights_kfd_solver_options["time_limit"] <= 0:
                utils.logger.info(f"{__name__}: time limit reached, not solving with given weights")
                return
        given_weights_kfd_solver = kflowdecomp.kFlowDecomp(
            G=self.G,
            k = len(all_weights_list),
            flow_attr=self.flow_attr,
            weight_type=self.weight_type,
            subpath_constraints=self.subpath_constraints,
            subpath_constraints_coverage=self.subpath_constraints_coverage,
            subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
            subpath_constraints_min_weight=self.subpath_constraints_min_weight,
            **subpathused.option_kwargs(self),
            length_attr=self.length_attr,
            elements_to_ignore=self.edges_to_ignore,
            solution_weights_superset=all_weights_list,
            optimization_options=given_weights_optimization_options,
            solver_options=given_weights_kfd_solver_options,
            )
        given_weights_kfd_solver.solve()

        if given_weights_kfd_solver.is_solved():
            self._given_weights_model = given_weights_kfd_solver
            sol = self._given_weights_model.get_solution(remove_empty_paths=True)
            utils.logger.info(f"{__name__}: found an MFD solution with given weights in {len(sol['paths'])} paths weights {sol['weights']}")
        else:
            utils.logger.info(f"{__name__}: did NOT found an MFD solution with given weights")

    def _best_incumbent(self):
        """The decomposition with fewest paths among those of MFDW and of the catfish heuristic (a model with
        `get_solution()`), or `None`."""
        best = None
        for model in (self._mfdw_model, self._catfish_model, getattr(self, "_heuristic_model", None),
                      getattr(self, "_fdsc_model", None)):
            if model is not None and model.is_solved():
                if best is None or len(model.get_solution()["paths"]) < len(best.get_solution()["paths"]):
                    best = model
        return best

    def _incumbent_upper_bound(self):
        """The fewest paths of a decomposition known before the loop over k (the greedy, the catfish heuristic, MFDW),
        or `None`; also records it in the statistics."""
        bounds = []
        greedy = self._greedy_num_paths()
        if greedy is not None:
            self._bounds_statistics["greedy_num_paths"] = greedy
            bounds.append(greedy)
        incumbent = self._best_incumbent()
        if incumbent is not None:
            bounds.append(len(incumbent.get_solution()["paths"]))
        return min(bounds) if bounds else None

    def _affine_certificate(self):
        """An exact low-dimensional solution or None if the native k-loop is needed."""
        if self.weight_type is not int or self.edges_to_ignore or self.flow_attr_origin != "edge":
            return None
        allow_ilp = self.optimization_options.get("affine_use_ilp", self.affine_use_ilp)
        features = (self._auto_mode_report or {}).get("features") or {}
        # All exchanges at one vertex share its canonical default-route row. Three
        # such exchanges must be in a single block, beyond the arithmetic solver.
        if not allow_ilp and features.get("largest_local_exchange_dimension", 0) > 2:
            self._bounds_statistics["affine_status"] = "unresolved local block"
            return None
        if self.subpath_constraints:
            min_weight = componentsplit.constraint_min_weight(self.weight_type, self.subpath_constraints_min_weight,
                                                             self.solver_options)
            if (self._subpath_constraints_relaxed or self.subpath_constraints_coverage != 1
                    or self.subpath_constraints_coverage_length is not None or not 0 < min_weight <= 1):
                return None
            if any(not path or any(a[1] != b[0] for a, b in zip(path, path[1:])) for path in self.subpath_constraints):
                return None
        start = time.perf_counter()
        limit = self.optimization_options.get("affine_time_limit", self.affine_time_limit)
        deadline = min(self.solve_time_start + self.time_limit, start + limit)
        solution = affinemfd.decompose(
            self.G, self.flow_attr, self.subpath_constraints,
            self.optimization_options.get("affine_max_paths", self.affine_max_paths),
            allow_ilp,
            self.solver_options, deadline, self._bounds_statistics)
        certificate = _GivenDecomposition(self, solution, solution["weights"]) if solution is not None else None
        finish = time.perf_counter()
        self._bounds_statistics["affine_time"] = finish - start
        if finish >= deadline:
            self._bounds_statistics["affine_status"] = "budget"
            return None
        return certificate if certificate is not None and certificate.is_valid_solution() else None

    def _refine_catfish_incumbent(self):
        """Refine after MFDW, retaining its original inputs and the shared solve deadline."""
        model = self._catfish_model
        solution = model.get_solution()
        before = len(solution["paths"])
        target = self.get_lowerbound_k()
        upper = self._incumbent_upper_bound()
        if upper is not None and upper <= target:
            self._bounds_statistics["junction_status"] = "skipped: incumbent meets lower bound"
            return
        start = time.perf_counter()
        limit = self.optimization_options.get("junction_refinement_time_limit", self.junction_refinement_time_limit)
        deadline = min(self.solve_time_start + self.time_limit, start + limit)
        if before <= target or deadline <= start:
            return
        refined = junctionrefinement.refine(self.G, solution, target, deadline)
        model.accept_shorter_decomposition(refined)
        self._bounds_statistics.update(junction_initial_paths=before,
                                       junction_final_paths=len(self._catfish_model.get_solution()["paths"]),
                                       junction_time=time.perf_counter() - start)

    def _solve_with_catfish(self):
        """
        Runs the catfish heuristic (Shao and Kingsford, TCBB 2019; `flowpaths/utils/catfishheuristic.py`, the better of
        its two variants, within `catfish_time_limit` seconds) when it applies (no subpath constraints, since its paths
        need not satisfy them; no ignored edges; integer flow values, conserved), unless the greedy decomposition
        already meets the lower bound. Its decomposition is an upper bound: the loop over k returns it when k reaches its
        number of paths, MFDW searches only below it (and is skipped if it meets the lower bound), and its path weights
        are added to the weights of MFDW (`catfish_mfdw_weights`). Statistics: `catfish_*`.
        """
        statistics = self._bounds_statistics
        if len(self.subpath_constraints) > 0:
            statistics["catfish_status"] = "skipped: subpath constraints"
            return
        if len(self.edges_to_ignore) > 0:
            statistics["catfish_status"] = "skipped: ignored edges"
            return
        lowerbound = self.get_lowerbound_k()
        greedy = self._greedy_num_paths()
        if greedy is not None and greedy <= lowerbound:
            statistics["catfish_status"] = "skipped: the greedy decomposition meets the lower bound"
            return
        remaining_time = self.time_limit - self.solve_time_elapsed
        time_limit = self.optimization_options.get("catfish_time_limit", MinFlowDecomp.catfish_time_limit)
        time_limit = remaining_time if time_limit is None else min(time_limit, remaining_time)
        if time_limit <= 0:
            statistics["catfish_status"] = "skipped: time limit"
            return
        try:
            model = catfishheuristic.CatfishModel(self.G, self.flow_attr, time_limit=time_limit)
        except ValueError as e:
            statistics["catfish_status"] = f"skipped: {e}"
            return
        model.solve()
        statistics.update(model.solve_statistics)
        if not model.is_solved():
            utils.logger.info(f"{__name__}: the catfish heuristic found no decomposition ({statistics.get('catfish_status')})")
            return
        self._catfish_model = model
        k = len(model.get_solution()["paths"])
        utils.logger.info(f"{__name__}: the catfish heuristic found a flow decomposition with {k} paths (lower bound {lowerbound}, greedy {greedy})")
        if k < lowerbound:
            utils.logger.warning(f"{__name__}: the catfish heuristic found fewer paths than the lower bound {lowerbound}, for graph id = {utils.fpid(self.G)}")

    def _solve_with_fdsc_heuristic(self):
        """
        `optimize_with_fdsc_heuristic`: with contiguous subpath constraints of full coverage, integer weights (a
        constraint covered by a path of weight >= 1), no ignored edges and a conserved flow, a decomposition satisfying
        the constraints by the bridge reduction (`fdscsafety.FDSCInstance.decomposition`, `fdsc_heuristic_method`).
        It is an upper bound: the loop over k returns it when k reaches its number of paths. Skipped when the greedy
        decomposition of the loop (accepted if it satisfies the constraints) meets the lower bound. Statistics:
        `fdsc_heuristic_*`.
        """
        from flowpaths.utils import fdscsafety
        statistics = self._bounds_statistics
        start = time.perf_counter()
        full_coverage = subpathused.full_coverage(self.G, self.subpath_constraints, self.subpath_constraints_coverage, self.subpath_constraints_coverage_length, self.length_attr)
        min_weight = self.subpath_constraints_min_weight
        if len(self.subpath_constraints) == 0:
            statistics["fdsc_heuristic_status"] = "skipped: no subpath constraints"
            return
        if not full_coverage or self.weight_type is not int or (min_weight is not None and not (0 < min_weight <= 1)):
            statistics["fdsc_heuristic_status"] = "skipped: partial coverage, float weights or minimum weight > 1"
            return
        if len(self.edges_to_ignore) > 0:
            statistics["fdsc_heuristic_status"] = "skipped: ignored edges"
            return
        method = self.optimization_options.get("fdsc_heuristic_method", MinFlowDecomp.fdsc_heuristic_method)
        if method not in ("greedy", "catfish", "best"):
            raise ValueError(f"fdsc_heuristic_method must be 'greedy', 'catfish' or 'best', not {method!r}")
        lowerbound = self.get_lowerbound_k()
        greedy = self._greedy_num_paths()
        if greedy is not None and greedy <= lowerbound:
            statistics["fdsc_heuristic_status"] = "skipped: the greedy decomposition meets the lower bound"
            return
        try:
            inst = fdscsafety.FDSCInstance(self.G, self.flow_attr, self.subpath_constraints)
        except ValueError as err:
            statistics["fdsc_heuristic_status"] = f"skipped: {err}"
            return
        if not inst.is_feasible():
            statistics["fdsc_heuristic_status"] = "infeasible"
            return
        remaining = self.time_limit - self.solve_time_elapsed
        time_limit = self.optimization_options.get("fdsc_heuristic_time_limit", MinFlowDecomp.fdsc_heuristic_time_limit)
        time_limit = remaining if time_limit is None else min(time_limit, remaining)
        best = None
        for m in (("greedy", "catfish") if method == "best" else (method,)):
            try:
                decomposition = inst.decomposition(method=m, reweight=True, time_limit=time_limit)
            except Exception as err:  # the catfish heuristic's time-out, or a defensive failure
                statistics[f"fdsc_heuristic_{m}_status"] = f"failed: {type(err).__name__}"
                continue
            statistics[f"fdsc_heuristic_num_paths_{m}"] = len(decomposition)
            if best is None or len(decomposition) < len(best):
                best = decomposition
        statistics["fdsc_heuristic_time"] = time.perf_counter() - start
        if best is None:
            statistics["fdsc_heuristic_status"] = "no decomposition"
            return
        solution = {"paths": [list(p) for _, p in best], "weights": [w for w, _ in best]}
        edge_paths = [list(zip(p[:-1], p[1:])) for p in solution["paths"]]
        covered = all(any(fdscsafety.is_subpath(P, [tuple(e) for e in R]) for P in edge_paths)
                      for R in self.subpath_constraints)
        model = _GivenDecomposition(self, solution, sorted(set(solution["weights"])))
        if not (covered and model.is_solved()):
            statistics["fdsc_heuristic_status"] = "invalid"
            return
        statistics["fdsc_heuristic_status"] = "ok"
        statistics["fdsc_heuristic_num_paths"] = len(best)
        self._fdsc_model = model
        utils.logger.info(f"{__name__}: the FDSC bridge heuristic found a decomposition with {len(best)} paths satisfying the subpath constraints (lower bound {lowerbound})")

    def _solve_with_heuristics(self):
        """
        `optimize_with_heuristic_weights`: the greedy variants of `flowpaths/utils/pathlp.py` (maximum bottleneck with
        ties by the most / fewest edges, the path through the heaviest residual edge), gated as the catfish heuristic.
        The decomposition with fewest paths is an upper bound (the loop returns it when k reaches it), and all their
        weights are added to the weights of MFDW. Statistics: `heuristic_*`.
        """
        statistics = self._bounds_statistics
        if len(self.subpath_constraints) > 0 or len(self.edges_to_ignore) > 0:
            statistics["heuristic_status"] = "skipped: subpath constraints or ignored edges"
            return
        lowerbound = self.get_lowerbound_k()
        greedy = self._greedy_num_paths()
        if greedy is not None and greedy <= lowerbound:
            statistics["heuristic_status"] = "skipped: the greedy decomposition meets the lower bound"
            return
        start = time.perf_counter()
        stG = self._st_graph()
        best, weights = None, set()
        for rule in ("bottleneck_long", "bottleneck_short", "heaviest_edge"):
            result = pathlp.greedy_variant(stG, self.flow_attr, self.edges_to_ignore, rule)
            if result is None:
                continue
            statistics[f"heuristic_num_paths_{rule}"] = len(result["paths"])
            weights |= {w for w in result["weights"] if w > 0}
            if best is None or len(result["paths"]) < len(best["paths"]):
                best = result
        statistics["heuristic_time"] = time.perf_counter() - start
        if best is None:
            statistics["heuristic_status"] = "no decomposition"
            return
        model = _GivenDecomposition(self, best, sorted(weights))
        statistics["heuristic_status"] = "ok" if model.is_solved() else "invalid"
        statistics["heuristic_num_paths"] = len(best["paths"])
        if model.is_solved():
            self._heuristic_model = model

    def _solve_with_mfdw(self, constraint_lowerbound: int = None):
        # Solves the MFDW model (SEA 2024), whose number of paths is an upper bound U on the MFD (see
        # `flowpaths.utils.mfdbounds`); the search over k then stops at k = U at the latest. Its solution is not
        # used as a MIP start, since the search over k solves kFlowDecomp models only for k < U, where a solution with
        # U paths is not feasible. As in SEA 2024, we do not use it with subpath constraints, since its paths need not
        # satisfy them.
        if len(self.subpath_constraints) > 0:
            utils.logger.info(f"{__name__}: not solving MFDW, because there are subpath constraints")
            return

        lowerbound = self.get_lowerbound_k()

        # The search over k accepts the greedy decomposition as soon as k reaches its number of paths (if the greedy
        # applies: no ignored edges, conserved flow), and the decomposition of the catfish heuristic likewise. So MFDW
        # is useful only if it finds fewer paths than both: we skip it if one of them meets the lower bound, and
        # otherwise search only for such solutions.
        upperbound = self._incumbent_upper_bound()
        if upperbound is not None:
            if upperbound <= lowerbound:
                utils.logger.info(f"{__name__}: not solving MFDW, because a known decomposition meets the lower bound")
                return
            upperbound -= 1
        # (safe_lists_lowerbound_first = "keep_mfdw_bound": the weaker bound as the constraint of MFDW)
        if constraint_lowerbound is not None:
            lowerbound = min(lowerbound, constraint_lowerbound)

        catfish_weights = self._catfish_model.get_weights() if self._catfish_model is not None else []
        mode = self.optimization_options.get("catfish_mfdw_weights", MinFlowDecomp.catfish_mfdw_weights)
        heuristic_weights = self._heuristic_model.get_weights() if getattr(self, "_heuristic_model", None) is not None else []
        weights = None
        if (catfish_weights and mode == "union") or heuristic_weights:
            flows = mfdbounds.get_constrained_flows(self._st_graph(), self.flow_attr, self.edges_to_ignore)
            if all(f >= 0 and mfdbounds.is_integral(f) for f in flows.values()):
                weights = sorted(set(mfdbounds.get_mfdw_default_weights(flows)) | set(heuristic_weights)
                                 | (set(catfish_weights) if mode == "union" else set()))
        self._run_mfdw(lowerbound, upperbound, weights, key="mfdw")

        if catfish_weights and mode == "second_run":
            # A second MFDW with W = catfish's weights and the flow values, below the best decomposition found so far
            upperbound = self._incumbent_upper_bound()
            if upperbound is None or upperbound > lowerbound:
                flows = mfdbounds.get_constrained_flows(self._st_graph(), self.flow_attr, self.edges_to_ignore)
                weights = sorted(set(catfish_weights) | {int(round(f)) for f in flows.values() if f > 0})
                self._run_mfdw(lowerbound, None if upperbound is None else upperbound - 1, weights, key="mfdw_catfish")

    def _rescue_junction_mfdw(self, previous_upper):
        """One primal-only retry when refinement adds a weight and leaves exactly gap one."""
        start = time.perf_counter()
        stats = self._bounds_statistics

        def finish(status):
            stats["junction_rescue_status"] = status
            stats["junction_rescue_seconds"] = time.perf_counter() - start

        original = self._junction_original_mfdw
        if self._junction_rescue_used or original is None:
            finish("already tried or no original MFDW")
            return
        if (self.weight_type is not int or self.flow_attr_origin != "edge" or self.subpath_constraints
                or self.edges_to_ignore or self._catfish_model is None
                or self.optimization_options.get("catfish_mfdw_weights", self.catfish_mfdw_weights) != "union"):
            finish("out of scope")
            return
        current, lower = self._incumbent_upper_bound(), self.get_lowerbound_k()
        stats.update(junction_rescue_previous_upper=previous_upper, junction_rescue_upper=current,
                     junction_rescue_lower=lower)
        if previous_upper is None or current is None or current >= previous_upper or current - lower != 1:
            finish("no strict improvement at gap one")
            return
        cap = self.optimization_options.get("junction_mfdw_rescue_time_limit", self.junction_mfdw_rescue_time_limit)
        budget = min(10.0, cap, 0.2 * max(0, self.time_limit - self.solve_time_elapsed))
        deadline = min(start + budget, self.solve_time_start + self.time_limit)
        if budget <= 0:
            finish("time limit or disabled cap")
            return
        flows = mfdbounds.get_constrained_flows(self._st_graph(), self.flow_attr, self.edges_to_ignore)
        values = set(mfdbounds.get_mfdw_default_weights(flows)) | set(self._catfish_model.get_weights())
        if self._heuristic_model is not None:
            values.update(self._heuristic_model.get_weights())
        added = values - original[2]
        if not added:
            finish("no new weight")
            return
        if time.perf_counter() >= deadline:
            finish("time limit")
            return
        self._junction_rescue_used = True
        constraint_lower = min(lower, original[0]) if original[0] is not None else lower
        stats.update(junction_rescue_new_weights=sorted(added), junction_rescue_budget=budget,
                     junction_rescue_constraint_lower=constraint_lower, junction_rescue_constraint_upper=current - 1)
        self._run_mfdw(constraint_lower, current - 1, sorted(values), key="junction_rescue_mfdw",
                       deadline=deadline, validate_solution=True)
        finish("time limit" if time.perf_counter() >= deadline else
               "improved" if self._incumbent_upper_bound() < current else "no improved primal")

    def _run_mfdw(self, lowerbound: int, upperbound: int, weights: list, key: str, *,
                  deadline: float = None, validate_solution: bool = False):
        """One MFDW model (weights `weights`, default if None) within the remaining time and `mfdw_time_limit`; if it
        finds a decomposition with fewer paths than the current incumbent, it becomes `self._mfdw_model`. The
        statistics are prefixed by `key` (`mfdw_*`, or `mfdw_catfish_*` for the second run)."""
        mfdw_solver_options = copy.deepcopy(self.solver_options)
        mfdw_time_limit = self.optimization_options.get("mfdw_time_limit", MinFlowDecomp.mfdw_time_limit)
        remaining_time = self.time_limit - self.solve_time_elapsed
        if deadline is not None:
            deadline = min(deadline, self.solve_time_start + self.time_limit)
            remaining_time = min(remaining_time, deadline - time.perf_counter())
        if remaining_time <= 0:
            utils.logger.info(f"{__name__}: time limit reached, not solving MFDW")
            return
        mfdw_solver_options["time_limit"] = min(remaining_time, mfdw_time_limit if mfdw_time_limit is not None else float("inf"))
        try:
            mfdw_model = mfdbounds.MFDWModel(
                G=self.G,
                flow_attr=self.flow_attr,
                edges_to_ignore=self.edges_to_ignore,
                weights=weights,
                lowerbound=lowerbound,
                upperbound=upperbound,
                solver_options=mfdw_solver_options,
                **({"deadline": deadline} if deadline is not None else {}),
            )
        except ValueError as e:
            utils.logger.info(f"{__name__}: not solving MFDW: {e}")
            return
        if key == "mfdw" and self.optimization_options.get("optimize_with_junction_mfdw_rescue", self.optimize_with_junction_mfdw_rescue):
            # The complete actual domain also covers weights=None and default generation.
            self._junction_original_mfdw = (lowerbound, upperbound, frozenset(mfdw_model.weights))
        if deadline is not None and time.perf_counter() >= deadline:
            return
        mfdw_model.solve()
        self._bounds_statistics.update({key + k[len("mfdw"):]: v for k, v in mfdw_model.solve_statistics.items()})
        if deadline is not None and time.perf_counter() >= deadline:
            return
        if mfdw_model.is_solved():
            if validate_solution and not mfdw_model.is_valid_solution(tolerance=self.solver_options.get("tolerance", 1e-6)):
                self._bounds_statistics[key + "_invalid_primal"] = True
                return
            if deadline is not None and time.perf_counter() >= deadline:
                return
            num_paths = len(mfdw_model.get_solution()["paths"])
            utils.logger.info(f"{__name__}: MFDW ({key}) found a flow decomposition with {num_paths} paths (lower bound {lowerbound})")
            if num_paths < lowerbound:
                utils.logger.warning(f"{__name__}: MFDW found fewer paths than the lower bound {lowerbound}, for graph id = {utils.fpid(self.G)}")
            incumbent = self._best_incumbent()
            improves = incumbent is None or num_paths < len(incumbent.get_solution()["paths"])
            if deadline is not None and time.perf_counter() >= deadline:
                return
            if improves:
                self._mfdw_model = mfdw_model
        else:
            utils.logger.info(f"{__name__}: MFDW ({key}) found no flow decomposition (status {mfdw_model.solve_statistics.get('mfdw_status')})")

    def _get_source_flow(self):
        if self._source_flow is None:
            self._source_flow = 0
            for v in self.G.nodes():
                if self.G.in_degree(v) == 0:
                    for _, _, data in self.G.out_edges(v, data=True):
                        if self.flow_attr in data:
                            self._source_flow += data[self.flow_attr]
            utils.logger.debug(f"{__name__}: source_flow = {self._source_flow}")
            return self._source_flow
        else:
            return self._source_flow

    def _get_partition_constraints_for_min_gen_set(
            self, 
            min_constraint_len: int = 1, 
            limit_num_constraints: int = None) -> list:
        """
        Get the partition constraints for the min gen set problem. 

        Returns
        -------
        - `partition_constraints: list`
        
            A list of partition constraints, where each constraint is a list of numbers, 
            such that numbers of each constraint sum up to the flow value.
        """

        partition_constraints = set()

        # The level cuts of the graph: the edges spanning each level boundary, where the sources get level 0, the nodes 
        # with in-neighbours only sources get level 1, and so on. Every source-to-sink path crosses such a cut exactly once.
        # They are computed by the shared helper stDAG.get_level_cuts() (also used by the weight-determining cuts of
        # optimize_with_exact_cut_weights, see flowpaths/utils/safetycuts.py): the level cuts 1, ..., level(sink) - 2
        # of the stDAG, without its source and sink edges, are the level cuts of self.G.
        stG = preprocessingcache.cached_st_graph(self._preprocessing_cache, "stdag", lambda: stdag.stDAG(self.G))
        level_edges = [
            [(u, v) for (u, v) in cut if u != stG.source and v != stG.sink]
            for cut in stG.get_level_cuts()[1:-1]
        ]
        max_level = len(level_edges)

        source_flow = self._get_source_flow()

        # Now we create the partition constraints
        for i in range(max_level):
            
            level_flow_sum = 0
            level_flow_parts = []
            for u, v in level_edges[i]:
                if (u, v) in self.edges_to_ignore or self.flow_attr not in self.G.edges[u, v]:
                    continue
                level_flow_sum += self.G.edges[u, v][self.flow_attr]
                level_flow_parts.append(self.G.edges[u, v][self.flow_attr])
            
            if level_flow_sum == source_flow and len(level_flow_parts) >= min_constraint_len:
                # We add the constraint for this level
                partition_constraints.add(tuple(sorted(level_flow_parts)))

        partition_constraints_list = [list(constraint) for constraint in partition_constraints]
        
        partition_constraints_list = sorted(partition_constraints_list, key=lambda x: min(x), reverse=False)

        # We remove the constraints whose min value equals the min value of the previous constraint
        partition_constraints_list = [constraint for i, constraint in enumerate(partition_constraints_list) if i == 0 or min(constraint) != min(partition_constraints_list[i-1])]

        if limit_num_constraints is not None:
            partition_constraints_list = partition_constraints_list[:limit_num_constraints]

        utils.logger.debug(f"{__name__}: partition_constraints = {partition_constraints_list}")

        return partition_constraints_list
    
    def _get_lowerbound_with_min_gen_set(self) -> int:

        min_gen_set_start_time = time.perf_counter()
        edges_to_ignore = set(self.edges_to_ignore)

        # The path weights sum up to the flow out of the sources (i.e., nodes with in-degree 0) only if no edge
        # exiting a source is ignored. Otherwise, the total flow is not known, and we do not use this lower bound.
        for u in self.G.nodes():
            if self.G.in_degree(u) == 0:
                for e in self.G.out_edges(u):
                    if e in edges_to_ignore or self.flow_attr not in self.G.edges[e]:
                        utils.logger.info(f"{__name__}: not using the min gen set lower bound, because the edge {e} exiting a source is ignored")
                        return None

        # The path weights must generate only the flow values of the edges that are not ignored
        all_weights = list(set({self.G.edges[e][self.flow_attr] for e in self.G.edges() if e not in edges_to_ignore and self.flow_attr in self.G.edges[e]}))
        # Get the source_flow as the sum of the flow values on all the edges exiting the source nodes
        # (i.e., nodes with in-degree 0)
        source_flow = self._get_source_flow()
        # source_flow = sum(self.G.nodes[n].get(self.flow_attr, 0) for n in self.G.nodes() if self.G.in_degree(n) == 0)
        current_lowerbound_k = self._lowerbound_k if self._lowerbound_k is not None else 1
        min_gen_set_lowerbound = None

        partition_constraints = None
        if self.optimization_options.get("use_min_gen_set_lowerbound_partition_constraints", MinFlowDecomp.use_min_gen_set_lowerbound_partition_constraints):
            partition_constraints = self._get_partition_constraints_for_min_gen_set(
                min_constraint_len = self.optimization_options.get("use_min_gen_set_lowerbound_partition_constraints_min_constraint_len", MinFlowDecomp.use_min_gen_set_lowerbound_partition_constraints_min_constraint_len),
                limit_num_constraints = self.optimization_options.get("use_min_gen_set_lowerbound_partition_constraints_limit_num_constraints", MinFlowDecomp.use_min_gen_set_lowerbound_partition_constraints_limit_num_constraints),
                )
        mingenset_solver_options = copy.deepcopy(self.solver_options)
        if "time_limit" in mingenset_solver_options:
            mingenset_solver_options["time_limit"] = self.time_limit - self.solve_time_elapsed
            if mingenset_solver_options["time_limit"] <= 0:
                utils.logger.info(f"{__name__}: time limit reached, not computing the min gen set lower bound")
                return None

        mingenset_model = mgs.MinGenSet(
            numbers = all_weights, 
            total = source_flow, 
            weight_type = self.weight_type,
            lowerbound = current_lowerbound_k,
            partition_constraints=partition_constraints,
            remove_sums_of_two = self.optimization_options.get("min_gen_set_remove_sums_of_two", MinFlowDecomp.min_gen_set_remove_sums_of_two),
            solver_options = mingenset_solver_options,
            )
        mingenset_model.solve()
    
        # If we solved the min gen set problem, we store it and the model, and return the number of elements in the generating set
        if mingenset_model.is_solved():        
            self._generating_set = mingenset_model.get_solution()
            min_gen_set_lowerbound = len(self._generating_set)
            utils.logger.info(f"{__name__}: found a min gen set solution with {min_gen_set_lowerbound} elements ({self._generating_set})")
        else:
            # E.g., the time limit was reached; then we have no lower bound from the min gen set
            utils.logger.info(f"{__name__}: did NOT find a min gen set solution")
        
        self.solve_statistics["min_gen_set_solve_time"] = time.perf_counter() - min_gen_set_start_time
        
        return min_gen_set_lowerbound
    
    def _get_lowerbound_with_subgraph_scanning(self) -> int:

        start_time = time.perf_counter()
        topo_order = list(nx.topological_sort(self.G))
        right_node_index = 0
        subgraph_subpath_constraints = []    
        current_lowerbound_k = self._lowerbound_k if self._lowerbound_k is not None else 1    
        subgraph_scanning_lowerbound = 0
        all_subgraph_weights = set()

        right_node_index = MinFlowDecomp.subgraph_lowerbound_size

        while right_node_index < self.G.number_of_nodes() - 1:
            
            # print("right_node_index", right_node_index)
            subgraph = gu.get_subgraph_between_topological_nodes(
                self.G, 
                topo_order=topo_order, 
                left=right_node_index - MinFlowDecomp.subgraph_lowerbound_size, 
                right=right_node_index)

            subgraph_subpath_constraints = self._get_subgraph_subpath_constraints(subgraph)
            subgraph_edges_to_ignore = [e for e in self.edges_to_ignore if subgraph.has_edge(*e)]
            
            subgraph_optimization_options = copy.deepcopy(self.optimization_options)
            subgraph_optimization_options["use_subgraph_scanning_lowerbound"] = False
            subgraph_optimization_options["lowerbound_k"] = current_lowerbound_k
            subgraph_optimization_options["optimize_with_component_split"] = False

            subgraph_solver_options = copy.deepcopy(self.solver_options)
            if "time_limit" in subgraph_solver_options:
                subgraph_solver_options["time_limit"] = self.time_limit - self.solve_time_elapsed
                if subgraph_solver_options["time_limit"] <= 0:
                    # The lower bound from the subgraphs solved so far is still valid
                    utils.logger.info(f"{__name__}: time limit reached, stopping the subgraph scanning")
                    break

            subgraph_mfd_solver = MinFlowDecomp(
                    G=subgraph,
                    flow_attr=self.flow_attr,
                    weight_type=self.weight_type,
                    subpath_constraints=subgraph_subpath_constraints,
                    subpath_constraints_coverage=self.subpath_constraints_coverage,
                    subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
                    subpath_constraints_min_weight=self.subpath_constraints_min_weight,
                    length_attr=self.length_attr,
                    elements_to_ignore=subgraph_edges_to_ignore,
                    optimization_options=subgraph_optimization_options,
                    solver_options=subgraph_solver_options,
                )
            subgraph_mfd_solver.solve()
            if subgraph_mfd_solver.is_solved():
                subgraph_mfd_solution = subgraph_mfd_solver.get_solution()
                subgraph_scanning_lowerbound = max(subgraph_scanning_lowerbound, len(subgraph_mfd_solution["weights"]))
                all_subgraph_weights.update(subgraph_mfd_solution["weights"])

            right_node_index = min(right_node_index + MinFlowDecomp.subgraph_lowerbound_shift, self.G.number_of_nodes() - 1)

        # Removing zero weight
        if 0 in all_subgraph_weights:
            all_subgraph_weights.remove(0)

        self._all_subgraph_weights = all_subgraph_weights

        self.solve_statistics["subgraph_scanning_time"] = time.perf_counter() - start_time
        
        return subgraph_scanning_lowerbound if subgraph_scanning_lowerbound > 0 else None

    def _get_subgraph_subpath_constraints(self, subgraph: nx.DiGraph) -> list:
        # The subpath constraints for the MFD of a window `subgraph` of the subgraph scanning lower bound.
        # A window consists of consecutive nodes in topological order and of the edges incident to them. The nodes of
        # a path of G in the window are consecutive on the path, so the edges of the path in the window form one path
        # from a source to a sink of the window; these restrictions of the paths of a decomposition of G (with the
        # same weights) form a decomposition of the window.
        # - A constraint all of whose edges are in the window is covered by the restriction of the path covering it,
        #   which contains the same edges of the constraint, so this holds for every coverage fraction.
        # - If the constraints must be covered entirely, the edges of a constraint that are in the window are also
        #   covered by the restriction of the path covering the constraint, so we keep them as a constraint.
        # (Previously, the constraints were filtered as lists of nodes, which dropped all of them.)
        # - With partially used constraints (flowpaths/utils/subpathused.py) none is kept: a constraint may be left out,
        #   and the requirement refers to all of them.
        if self._subpath_constraints_relaxed:
            return []
        coverage = self.subpath_constraints_coverage if self.subpath_constraints_coverage_length is None else self.subpath_constraints_coverage_length
        full_coverage = subpathused.full_coverage(self.G, self.subpath_constraints, self.subpath_constraints_coverage, self.subpath_constraints_coverage_length, self.length_attr)
        subgraph_constraints = []
        for constraint in self.subpath_constraints:
            edges_in_window = [e for e in constraint if subgraph.has_edge(*e)]
            if len(edges_in_window) == len(constraint) or (full_coverage and len(edges_in_window) > 0):
                subgraph_constraints.append(edges_in_window)
        return subgraph_constraints

    @property
    def solve_time_elapsed(self):
        """
        Returns the elapsed time since the start of the solve process.

        Returns
        -------
        - `float`
        
            The elapsed time in seconds.
        """
        return time.perf_counter() - self.solve_time_start if self.solve_time_start is not None else 0

    def get_solution(self):
        """
        Retrieves the solution for the flow decomposition problem.

        Returns
        -------
        - `solution: dict`
        
            A dictionary containing the solution paths (key `"paths"`) and their corresponding weights (key `"weights"`).

        Raises
        -------
        - `exception` If model is not solved.
        """
        self.check_is_solved()
        return self._solution
    
    def get_objective_value(self):

        """The number of paths of the solution (the objective of the model)."""
        self.check_is_solved()

        # Number of paths
        return len(self._solution["paths"])

    def is_valid_solution(self) -> bool:
        """Whether the solution satisfies the constraints of the model (e.g. it explains the flow of every edge that is
        not ignored), up to a numerical tolerance.
        """
        if self._component_models is not None:
            return self.is_solved() and all(model.is_valid_solution() for model in self._component_models)
        return self.fd_model.is_valid_solution()
    
    def get_lowerbound_k(self):

        """A lower bound on the number of paths (walks) of every solution (e.g. the width of the edges that must be
        covered), computed once and cached. `NumPathsOptimization` starts its loop over k from it.
        """
        if self._lowerbound_k != None:
            return self._lowerbound_k
        
        # (The kFlowDecomp models of the loop over k reuse this stDAG, see utils/preprocessingcache.py)
        stG = preprocessingcache.cached_st_graph(self._preprocessing_cache, "stdag", lambda: stdag.stDAG(self.G))

        self._lowerbound_k = self.optimization_options.get("lowerbound_k", 1)

        # Only the edges that are not ignored and have non-zero flow must be covered by the paths of positive weight
        # (in particular, not the global source/sink edges, so zero-flow sources/sinks need not be covered).
        edges_to_ignore = set(self.edges_to_ignore) | stG.get_zero_flow_edges(self.flow_attr)

        # The flow value of each such edge is the sum of the weights of a non-empty subset of the paths,
        # and k paths have at most 2^k - 1 non-empty subsets. So we need at least ceil(log2(D + 1)) paths,
        # where D is the number of distinct flow values of these edges.
        num_distinct_flow_values = self._get_num_distinct_values(
            values=[stG.edges[e][self.flow_attr] for e in stG.edges() if e not in edges_to_ignore],
            tolerance=self.solver_options.get("tolerance", sw.SolverWrapper.tolerance),
        )
        self._lowerbound_k = max(self._lowerbound_k, math.ceil(math.log2(num_distinct_flow_values + 1)))

        self._lowerbound_k = max(self._lowerbound_k, stG.get_width(edges_to_ignore=edges_to_ignore))

        # The flow-width (integer weights), the weighted-cut bound, or both combined, as one minimum flow
        # (see flowpaths.utils.mfdbounds for why they are lower bounds, also with ignored edges and subpath constraints)
        use_flow_width = self.optimization_options.get("use_flow_width_lowerbound", MinFlowDecomp.use_flow_width_lowerbound)
        use_weighted_cut = self.optimization_options.get("use_weighted_cut_lowerbound", MinFlowDecomp.use_weighted_cut_lowerbound)
        if use_flow_width or use_weighted_cut:
            min_flow_lowerbound = mfdbounds.compute_min_flow_lowerbound(
                stG,
                flow_attr=self.flow_attr,
                edges_to_ignore=self.edges_to_ignore,
                weight_type=self.weight_type,
                use_flow_width=use_flow_width,
                use_weighted_cut=use_weighted_cut,
                tolerance=self.solver_options.get("tolerance", sw.SolverWrapper.tolerance),
                statistics=self._bounds_statistics,
            )
            if min_flow_lowerbound is not None:
                self._lowerbound_k = max(self._lowerbound_k, min_flow_lowerbound)

        # With subpath constraints: the constrained width (one minimum flow, see _constrained_width_lowerbound)
        self._lowerbound_k = self._constrained_width_lowerbound(stG, self._lowerbound_k)

        if self.optimization_options.get("use_min_gen_set_lowerbound", MinFlowDecomp.use_min_gen_set_lowerbound):  
            mingenset_lowerbound = self._get_lowerbound_with_min_gen_set()
            if mingenset_lowerbound is not None:
                self._lowerbound_k = max(self._lowerbound_k, mingenset_lowerbound)

        if self.optimization_options.get("use_subgraph_scanning_lowerbound", MinFlowDecomp.use_subgraph_scanning_lowerbound):
            subgraph_scanning_lowerbound = self._get_lowerbound_with_subgraph_scanning()
            if subgraph_scanning_lowerbound is not None:
                self._lowerbound_k = max(self._lowerbound_k, subgraph_scanning_lowerbound)

        if self.optimization_options.get("optimize_with_antichain_weights", safetycuts.optimize_with_antichain_weights):
            self._apply_antichain_weights_certificate(stG)

        # (MFDW keeps the bound before the path LP and the split weights as its constraint: a higher constraint made
        # it slower in the feeling run, notes/28; it still searches only below the incumbents)
        self._lowerbound_before_new_bounds = self._lowerbound_k

        # The path LP by column generation (a relaxation of MFD, see flowpaths/utils/pathlp.py)
        self._lowerbound_k = pathlp.mfd_lower_bound(self, self._lowerbound_k)

        # The split weights at k = w, w + 1, w + 2: no candidate weight multiset, no decomposition into k paths
        # (see flowpaths/utils/splitweights.py)
        self._lowerbound_k = splitweights.mfd_lower_bound(self, self._lowerbound_k)

        # The mandatory-free antichain bound t + ceil(W/2) of a one-crossing cut with t edges (no ILP, see
        # flowpaths/utils/splitfreecover.py)
        self._lowerbound_k = splitfreecover.mfd_lower_bound(self, self._lowerbound_k)

        # Optional non-widest one-crossing cuts and exact empty-guard pairing.
        self._lowerbound_k = splitcutscan.mfd_lower_bound(self, self._lowerbound_k)

        return self._lowerbound_k

    def _apply_antichain_weights_certificate(self, stG):
        """
        The certificate of `flowpaths/utils/antichains.py` §3: with k = w (the width of the positive, non-ignored
        edges), the weights of every solution are the values of every maximum antichain. If two maximum antichains
        have different multisets of values (or a value occurring once is on two incomparable edges of maximum
        antichains), no decomposition into w paths exists, and the lower bound becomes w + 1 (without an ILP). The
        width is itself a lower bound. The statistics (`antichain_*`) are added to `solve_statistics`.
        """
        start_time = time.perf_counter()
        flows = mfdbounds.get_constrained_flows(stG, self.flow_attr, self.edges_to_ignore)
        if len(flows) == 0 or any(f < 0 for f in flows.values()):
            return
        scale = max(1.0, max(abs(f) for f in flows.values()))
        tolerance = safetycuts.EXCESS_RELATIVE_TOLERANCE * scale
        value_tolerance = max(tolerance, 10 * self.solver_options.get("tolerance", sw.SolverWrapper.tolerance))
        structure = antichains.compute_antichain_structure(stG, flows, tolerance, value_tolerance)
        if structure is None:
            return
        stats = self._bounds_statistics
        stats["antichain_width"] = structure.width
        stats["antichain_lowerbound_before"] = self._lowerbound_k
        stats["antichain_consistent"] = structure.consistent
        stats["antichain_consistent_multisets"] = structure.consistent_multisets
        stats["antichain_left_right_differ"] = structure.left_right_differ
        stats["antichain_unique_values_on_chains"] = structure.unique_values_on_chains
        stats["antichain_middle_components"] = structure.num_middle_components
        stats["antichain_inconsistent_components"] = structure.num_inconsistent_components
        # Level cuts with w positive edges are maximum antichains too (their values are compared for the statistics)
        level_differ = False
        for cut in stG.get_level_cuts():
            positive = [e for e in cut if flows.get(e, 0) > tolerance]
            if len(positive) == structure.width and not antichains.same_multiset(
                    [flows[e] for e in positive], structure.values, value_tolerance):
                level_differ = True
        stats["antichain_level_cut_differ"] = level_differ
        self._lowerbound_k = max(self._lowerbound_k, structure.width)
        raised = self._lowerbound_k == structure.width and not structure.consistent
        if raised:
            self._lowerbound_k = structure.width + 1
            utils.logger.info(f"{__name__}: the maximum antichains have different values: no decomposition into "
                              f"{structure.width} paths; lower bound {self._lowerbound_k}")
        stats["antichain_lowerbound_raised"] = raised
        stats["antichain_lowerbound"] = self._lowerbound_k
        stats["antichain_certificate_time"] = time.perf_counter() - start_time

    @staticmethod
    def _get_num_distinct_values(values: list, tolerance: float) -> int:
        # Returns the number of distinct values, where a value within `tolerance` of the previous (sorted) value
        # counts as the same value, so that floating-point noise cannot inflate lower bounds based on this number.
        num_distinct_values = 0
        previous_value = None
        for value in sorted(values):
            if previous_value is None or value - previous_value > tolerance:
                num_distinct_values += 1
            previous_value = value
        return num_distinct_values

    def _remove_zero_weight_paths(self, solution: dict) -> dict:
        if self.subpath_constraints and self.subpath_constraints_min_weight == 0:
            return solution
        # A minimum flow decomposition never needs paths of weight 0. They can appear only if the search
        # started from an invalid lower bound on the number of paths; in this case, we remove them.
        non_zero_indices = [i for i, weight in enumerate(solution["weights"]) if weight > 0]
        if len(non_zero_indices) < len(solution["weights"]):
            utils.logger.warning(f"{__name__}: removed {len(solution['weights']) - len(non_zero_indices)} zero-weight paths from the solution of graph id = {utils.fpid(self.G)}")
        return {
            "paths": [solution["paths"][i] for i in non_zero_indices],
            "weights": [solution["weights"][i] for i in non_zero_indices],
        }


class _GivenDecomposition:
    """A decomposition found by a heuristic, with the interface used by the loop over k (`is_solved`, `get_solution`,
    `is_valid_solution`, `solve_statistics`, `get_weights`); it is solved only if it explains the flow exactly."""

    def __init__(self, mfd, solution: dict, weights: list):
        self.solve_statistics = {}
        self._weights = list(weights)
        self._solution = {"paths": [list(p) for p in solution["paths"]], "weights": list(solution["weights"])}
        flows = mfdbounds.get_constrained_flows(mfd._st_graph(), mfd.flow_attr, mfd.edges_to_ignore)
        explained = {e: 0 for e in flows}
        ok = True
        for path, weight in zip(self._solution["paths"], self._solution["weights"]):
            if weight <= 0:
                ok = False
            for e in zip(path[:-1], path[1:]):
                if e in explained:
                    explained[e] += weight
                elif not mfd._st_graph().has_edge(*e):
                    ok = False
        tolerance = 1e-9 * max([1.0] + [abs(f) for f in flows.values()])
        self._is_solved = ok and all(abs(explained[e] - f) <= tolerance for e, f in flows.items())

    def is_solved(self) -> bool:
        return self._is_solved

    def get_solution(self, remove_empty_paths: bool = True) -> dict:
        return {"paths": [list(p) for p in self._solution["paths"]], "weights": list(self._solution["weights"])}

    def is_valid_solution(self, tolerance: float = 0.001) -> bool:
        return self._is_solved

    def get_weights(self) -> list:
        return list(self._weights)

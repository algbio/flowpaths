import time
import networkx as nx
import flowpaths.stdag as stdag
import flowpaths.kflowdecomp as kflowdecomp
import flowpaths.abstractpathmodeldag as pathmodel
import flowpaths.utils.solverwrapper as sw
import flowpaths.utils.graphutils as gu
import flowpaths.mingenset as mgs
from flowpaths.utils import weighttype
import flowpaths.utils as utils
from flowpaths.utils import optimizationoptions
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import mfdbounds
from flowpaths.utils import catfishheuristic
from flowpaths.utils import restrictedweights
from flowpaths.utils import splitweights
from flowpaths.utils import splitfreecover
from flowpaths.utils import fdscheuristic
from flowpaths.utils import affinemfd
from flowpaths.utils import splitcutscan
from flowpaths.utils import junctionrefinement
from flowpaths.utils import cpsatbackend
from flowpaths.utils import equalflowsplits
from flowpaths.utils import optimizationmode
from flowpaths.utils import solverchoice
from flowpaths.utils import weightorder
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
    optimize_with_component_split = True
    use_flow_width_lowerbound = True
    use_weighted_cut_lowerbound = True
    # The safe lists fixed by a kFlowDecomp model are pairwise incompatible and each lies in some path of every
    # decomposition, so their number c proves k >= c (skips the values of k below it; see _safe_lists_lowerbound)
    use_safe_lists_lowerbound = True
    # The MFDW upper bound (MFDWModel of flowpaths/utils/mfdbounds.py; SEA 2024): before the loop over k, the linear
    # MFD-with-given-weights model gives a decomposition with U paths, which the loop accepts at k = U (see
    # _solve_with_mfdw). None: applied iff the weights are integers, there are no subpath constraints, the flow values
    # are integers, and the greedy decomposition does not already meet the lower bound; True: also with float weights
    # (if the flow values are integers); False: never. With CP-SAT, None is False. mfdw_time_limit: seconds for MFDW
    # (within the time limit).
    optimize_with_mfdw = None
    mfdw_time_limit = 10
    # The catfish heuristic (Shao and Kingsford, TCBB 2019; our Python version, flowpaths/utils/catfishheuristic.py)
    # before MFDW: its decomposition is an upper bound of the loop over k, and its path weights are added to the
    # weights of MFDW (see _solve_with_catfish). None: applied with the gate of MFDW (integer weights, no subpath
    # constraints, greedy above the lower bound) and no ignored edges; True: also with float weights (integer flow
    # values); False: never. catfish_time_limit: seconds for the heuristic (within the time limit).
    optimize_with_catfish = None
    catfish_time_limit = 5
    # The restricted-weight probe (flowpaths/utils/restrictedweights.py): at every k of the loop, before the kFlowDecomp
    # model, MFDW with exactly k paths and the weights of restricted_weights_set (the edge flows, then also their
    # differences at a node); a decomposition found is optimal. None: with the gate of catfish / MFDW (integer weights,
    # no subpath constraints, greedy above the lower bound) and integer flow values; True: also with float weights
    # (integer flow values); False: never. Within restricted_weights_time_fraction of the remaining time, at most
    # restricted_weights_time_limit seconds, per k.
    optimize_with_restricted_weights_probe = None
    restricted_weights_set = "flows,flows_diffs"
    restricted_weights_time_fraction = 0.25
    restricted_weights_time_limit = 10
    # The split weights (flowpaths/utils/splitweights.py): with k = w + j paths (w the width), the path weights refine
    # the flow values of every one-crossing cut (level cuts, maximum antichains) with k - t extra parts. If no multiset
    # of k weights does, k is excluded: use_split_weights_lowerbound raises the lower bound over k = w .. w +
    # split_weights_max_extra (no ILP); optimize_with_split_weights decides these k in the loop, before the kFlowDecomp
    # model, by MFDW over the complete candidate values or by the split model (within split_weights_mfdw_time_limit
    # seconds). None: with the gate of catfish / MFDW (integer weights, no subpath constraints, greedy above the lower
    # bound); True: also when the greedy meets the lower bound; False: never. Integer weights only.
    use_split_weights_lowerbound = None
    optimize_with_split_weights = None
    split_weights_max_extra = 2
    split_weights_time_limit = 2.0
    split_weights_mfdw_time_limit = 10.0
    # The anchored split (flowpaths/utils/splitfreecover.py): for a widest one-crossing cut of t edges, the W pairwise
    # incomparable edges whose flow value is no sum of compatible cut values lie on distinct paths of non-singleton cut
    # groups, so k >= t + ceil(W/2) (use_mandatory_free_lowerbound, no ILP); when W = 2j at k = t + j (3 <= j <= 5)
    # and a decomposition with k + 1 paths is known, k is decided by the cut-anchored split model
    # (optimize_with_anchored_split). Gate as the split weights (also no ignored edges, conserved integer flows).
    use_mandatory_free_lowerbound = None
    optimize_with_anchored_split = None
    # With contiguous subpath constraints of full coverage and integer weights, the bridge reduction of Williams,
    # Tomescu and Mumey (TCBB 2023; flowpaths/utils/fdscheuristic.py: the constraints merged into runs, replaced by
    # bridges, reweighted, decomposed by the greedy and by catfish) gives a decomposition satisfying the constraints,
    # an upper bound of the loop over k (optimize_with_fdsc_heuristic; catfish and MFDW do not apply there). None:
    # applied with subpath constraints, integer weights, full coverage, subpath_constraints_min_weight None or <= 1 and
    # no ignored edges; True: the same; False: never. fdsc_heuristic_time_limit: seconds (within the time limit).
    optimize_with_fdsc_heuristic = None
    fdsc_heuristic_time_limit = 5
    # The route-exchange decomposition (flowpaths/utils/affinemfd.py): with integer weights, every decomposition is the
    # flow's route weights plus an integer combination of route exchanges; blocks of at most two exchanges are solved
    # arithmetically, giving a minimum flow decomposition before (and instead of) the loop over k; otherwise nothing is
    # concluded. None: applied with integer weights, edge flows, no ignored edges, at most affine_max_edges edges, and a
    # positive support with at most affine_max_paths routes and exchange dimension at most affine_max_dimension (no
    # subpath constraints, or contiguous ones of full coverage with subpath_constraints_min_weight None or <= 1); True:
    # also above these sizes; False: never. Within affine_time_limit seconds and half of the remaining time.
    optimize_with_affine_decomposition = None
    affine_max_paths = 128
    affine_time_limit = 2.0
    affine_max_edges = 256
    affine_max_dimension = 8
    _affine_time_fraction = 0.5
    # Hard integer instances (see _hard_mfd_gate): integer weights, no subpath constraints, no ignored edges, width at
    # least hard_mfd_min_width, greedy decomposition at least hard_mfd_min_gap paths above the lower bound, at most
    # hard_mfd_max_edges edges. On them (None), or always (True; False: never):
    # - use_split_cut_scan_lowerbound (flowpaths/utils/splitcutscan.py): the mandatory-free antichain bound at every
    #   one-crossing cut, with exact pairing exclusions at saturated cuts (no ILP);
    # - optimize_with_split_weight_classes (flowpaths/utils/splitclasses.py): at a saturated cut, an exact decision of
    #   k in the loop by routing the complete finite domains of the free path weights.
    # Their numeric options (time limits, caps) are in splitcutscan.DEFAULTS.
    use_split_cut_scan_lowerbound = None
    optimize_with_split_weight_classes = None
    hard_mfd_min_width = 10
    hard_mfd_min_gap = 2
    hard_mfd_max_edges = 1200
    # The junction refinement (flowpaths/utils/junctionrefinement.py): after MFDW (which keeps catfish's original
    # decomposition as its bound and weights), the catfish decomposition is improved by reassigning path segments at
    # one or two junctions; an upper bound only. None: on hard instances (see above); True: whenever catfish found a
    # decomposition; False: never. Within junction_refinement_time_limit seconds and 10% of the remaining time.
    optimize_with_junction_refinement = None
    junction_refinement_time_limit = 0.4
    _junction_time_fraction = 0.1
    # One MFDW retry after the junction refinement (optimize_with_junction_mfdw_rescue): only if the refinement strictly
    # improved the best known decomposition to one path above the lower bound and its weights add a new weight to
    # those of the first MFDW; MFDW over the enlarged weights searches a decomposition with one path less (an upper
    # bound only: its infeasibility proves nothing). None: on hard instances; True: whenever these conditions hold;
    # False: never. Within junction_mfdw_rescue_time_limit seconds and 20% of the remaining time.
    optimize_with_junction_mfdw_rescue = None
    junction_mfdw_rescue_time_limit = 10.0
    _junction_rescue_time_fraction = 0.2
    # The producers of upper bounds run before the loop over k, in this order (names of methods without arguments).
    # Each may register a decomposition with _add_incumbent; the loop accepts the one with fewest paths as soon as k
    # reaches its number of paths (no decomposition with fewer paths exists then). MFDW runs last: it searches only
    # below the decompositions registered before it, and uses the weights of catfish.
    # The junction refinement runs after MFDW, so that MFDW sees catfish's original decomposition.
    _upper_bound_providers = ("_solve_with_catfish", "_solve_with_fdsc_heuristic", "_solve_with_mfdw",
                              "_solve_with_junction_refinement", "_solve_with_junction_mfdw_rescue")

    # Keys of optimization_options that refer to the whole graph: if one of them is given, the graph is not split
    _keys_preventing_component_split = ("external_solution_paths", "external_safe_paths", "trusted_edges_for_safety", "lowerbound_k")

    # The type that weight_type="auto" means if all input values are integers: int, or float (then "auto" always means
    # float). See flowpaths/utils/weighttype.py.
    auto_weight_type_on_integer_data = int
    # The solver chosen by external_solver="auto" for integer weights (see flowpaths/utils/solverchoice.py)
    automatic_solver = "cpsat"
    # Equal-flow splits (flowpaths/utils/equalflowsplits.py): if the kFlowDecomp model at some k is not solved after
    # equal_flow_splits_start_time seconds, smaller graphs are tried, in which the paths through a vertex continue as equal flow values
    # suggest. Exact: these graphs can only give a solution at k, never exclude k. None: applied iff the weights are integers, the flow
    # is conserved and integral, and there are no subpath constraints and no ignored edges; True: the same conditions, and a warning if
    # they do not hold; False: never.
    optimize_with_equal_flow_splits = None
    equal_flow_splits_start_time = 1.0
    # Off in the mode "auto" with CP-SAT and Gurobi (see flowpaths/utils/optimizationmode.py): the heuristics for an upper bound, the
    # exact stages for split weights and route exchanges, and the additional lower bounds
    options_only_in_extended_mode = (
        "optimize_with_mfdw",
        "optimize_with_catfish",
        "optimize_with_junction_refinement",
        "optimize_with_junction_mfdw_rescue",
        "optimize_with_fdsc_heuristic",
        "optimize_with_restricted_weights_probe",
        "optimize_with_affine_decomposition",
        "use_split_weights_lowerbound",
        "optimize_with_split_weights",
        "use_mandatory_free_lowerbound",
        "optimize_with_anchored_split",
        "use_split_cut_scan_lowerbound",
        "optimize_with_split_weight_classes",
        "use_flow_width_lowerbound",
        "use_weighted_cut_lowerbound",
        "use_safe_lists_lowerbound",
    )

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        flow_attr_origin: str = "edge",
        weight_type: type | str = "auto",
        subpath_constraints: list = [],
        subpath_constraints_coverage: float = 1.0,
        subpath_constraints_coverage_length: float = None,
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

        - `weight_type : type | str`, optional

            The type of the weights: `int`, `float`, or `"auto"` (the default), which means `int` if all input values are
            integers (also as floats, such as `5.0`), and `float` otherwise. See [weight type](weight-type.md).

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

        - If `weight_type` is not `int`, `float` or `"auto"`.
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

        self._has_additional_starts_ends = len(additional_starts) + len(additional_ends) > 0
        self.G = self.G_internal
        self.subpath_constraints = subpath_constraints_internal
        self.edges_to_ignore = edges_to_ignore_internal
        
        self.flow_attr = flow_attr
        weight_type, self.weight_type_reason = weighttype.resolve_weight_type(
            weight_type, self.G, flow_attr, self.edges_to_ignore, min_weight=subpath_constraints_min_weight,
            model=self)
        self.weight_type = weight_type
        solver_options = solverchoice.resolve_solver(
            self, solver_options, weight_type, {(u, v): f for (u, v, f) in self.G.edges(data=flow_attr) if (u, v) not in self.edges_to_ignore},
            coefficients=[*([d.get(length_attr) for _, _, d in self.G.edges(data=True)] if length_attr is not None else []), subpath_constraints_coverage, subpath_constraints_coverage_length, subpath_constraints_min_weight])
        cpsatbackend.check_weight_type(weight_type, solver_options, type(self).__name__)
        self.subpath_constraints_coverage = subpath_constraints_coverage
        self.subpath_constraints_coverage_length = subpath_constraints_coverage_length
        self.subpath_constraints_min_weight = subpath_constraints_min_weight
        self.length_attr = length_attr
        self.optimization_options = optimizationmode.apply_mode(
            optimizationoptions.process_optimization_options(optimization_options, caller=type(self).__name__),
            solver_options, type(self).options_only_in_extended_mode)
        splitcutscan.validate_options(self.optimization_options)
        weightorder.check_options(self.optimization_options)
        self.solver_options = solver_options
        self.time_limit = self.solver_options.get("time_limit", sw.SolverWrapper.time_limit)
        self.solve_time_start = None

        self.solve_statistics = weighttype.model_statistics(self)
        self.solve_statistics["optimization_mode"] = optimizationmode.effective_mode(self.optimization_options, solver_options)
        self._solution = None
        self._lowerbound_k = None
        self._is_solved = False

        # Internal variables
        self._generating_set = None
        self._all_subgraph_weights = None
        self._given_weights_model = None
        self._source_flow = None
        self._component_models = None
        self._bounds_statistics = {}
        # The decompositions registered by the upper-bound providers (name -> solved model with get_solution())
        self._incumbents = {}
        self._split_graphs = None
        self._mfdw_model = None
        self._catfish_model = None
        # The MFDW run before the loop: its weights and the largest number of paths searched (see _mfdw_decides)
        self._mfdw_run = None
        self._mfdw_lowerbound = None
        self._junction_rescue_used = False
        self._restricted_weights = None
        # The split weights: the one-crossing cuts, the candidates at every k, the lower bound before them
        self._split_cuts = None
        self._split_results = {}
        self._lowerbound_before_new_bounds = None
        self._positive_width = None
        # The best known number of paths before the junction refinement (None: not run)
        self._upper_before_refinement = None
        self._st_graph_value = None
        self._greedy_num_paths_value = False  # not computed yet
        # Which method answered (see solve_statistics["mfd_method"]), and the last one of the split stages
        self._answer_method = None
        self._split_answer = None
        self._proven_lowerbound_k = None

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

        Whatever method answered, `solve_statistics` has the keys of `MFD_STATISTICS_KEYS` (see
        `_fill_mfd_statistics()`), and `fd_model` is the model whose solution was accepted.
        """
        self.solve_time_start = time.perf_counter()
        self._answer_method = None
        self._proven_lowerbound_k = None
        solved = self._solve_search()
        self._fill_mfd_statistics(solved)
        return solved

    # The keys that solve() always sets in solve_statistics (None when not known):
    # - "mfd_method": which method answered: "kFlowDecomp" (the kFlowDecomp model at k), "affine_decomposition",
    #   "component_split", "given_weights", an upper-bound provider accepted at k ("mfdw", "catfish" (possibly improved
    #   by the junction refinement), "fdsc_heuristic", "junction_mfdw_rescue"), "restricted_weights_probe",
    #   "split_weight_classes", "anchored_split", "split_weights" or "equal_flow_splits"; None if not solved
    # - "mfd_model": the class name of `fd_model` (None if not solved)
    # - "mfd_k": the number of paths of the solution (None if not solved)
    # - "mfd_lowerbound_k", "mfd_upperbound_k": lower and upper bounds on the minimum number of paths (both equal to
    #   mfd_k when solved; otherwise the largest k below which every k was proven infeasible, and the fewest paths of a
    #   known decomposition, or None)
    # - "optimizations_applied": the optimizations applied by the answering model (if it records them), plus the option
    #   of the method that answered (a set)
    # - "mfd_solve_time": the time of solve(), in seconds
    MFD_STATISTICS_KEYS = ("mfd_method", "mfd_model", "mfd_k", "mfd_lowerbound_k", "mfd_upperbound_k",
                           "optimizations_applied", "mfd_solve_time")
    _METHOD_OPTIONS = {
        "affine_decomposition": "optimize_with_affine_decomposition",
        "component_split": "optimize_with_component_split",
        "given_weights": "optimize_with_given_weights",
        "mfdw": "optimize_with_mfdw",
        "catfish": "optimize_with_catfish",
        "fdsc_heuristic": "optimize_with_fdsc_heuristic",
        "junction_mfdw_rescue": "optimize_with_junction_mfdw_rescue",
        "restricted_weights_probe": "optimize_with_restricted_weights_probe",
        "split_weight_classes": "optimize_with_split_weight_classes",
        "anchored_split": "optimize_with_anchored_split",
        "split_weights": "optimize_with_split_weights",
        "equal_flow_splits": "optimize_with_equal_flow_splits",
    }

    def _fill_mfd_statistics(self, solved: bool):
        """Sets the keys `MFD_STATISTICS_KEYS` of `solve_statistics` (see their description above), and `"optimization_mode"`."""
        stats = self.solve_statistics
        stats["optimization_mode"] = optimizationmode.effective_mode(self.optimization_options, self.solver_options)
        fd_model = getattr(self, "fd_model", None) if solved else None
        applied = set()
        if solved:
            k = len(self._solution["paths"])
            lower = upper = k
            if self._answer_method == "component_split":
                for model in self._component_models or []:
                    applied |= set(model.solve_statistics.get("optimizations_applied", set()))
            elif fd_model is not None:
                applied |= set(fd_model.solve_statistics.get("optimizations_applied", set()))
            if self._answer_method in self._METHOD_OPTIONS:
                applied.add(self._METHOD_OPTIONS[self._answer_method])
        else:
            k = None
            lower = self._proven_lowerbound_k if self._proven_lowerbound_k is not None else self._lowerbound_k
            try:
                upper = self._incumbent_upper_bound()
            except Exception:
                upper = None
        stats["mfd_method"] = self._answer_method if solved else None
        stats["mfd_model"] = type(fd_model).__name__ if fd_model is not None else None
        stats["mfd_k"] = k
        stats["mfd_lowerbound_k"] = lower
        stats["mfd_upperbound_k"] = upper
        stats["optimizations_applied"] = applied
        stats["mfd_solve_time"] = time.perf_counter() - self.solve_time_start
        # (of this model: its kFlowDecomp models get the resolved type)
        stats.update(weighttype.model_statistics(self))

    def _solve_search(self) -> bool:
        """The body of `solve()`: the methods in their order, then the loop over k."""

        # The route-exchange decomposition (low-dimensional route ambiguity): a minimum flow decomposition, or nothing
        certificate = self._solve_with_affine_decomposition()
        if certificate is not None:
            self._lowerbound_k = len(certificate.get_solution()["paths"])
            self._answer_method = "affine_decomposition"
            return self._accept_decomposition(certificate)

        # A minimum flow decomposition is the union of minimum flow decompositions of the weakly connected components
        if self.optimization_options.get("optimize_with_component_split", MinFlowDecomp.optimize_with_component_split):
            components = self._get_components_to_split()
            if components is not None:
                self._answer_method = "component_split"
                return self._solve_with_component_split(components)

        if self.optimization_options.get("optimize_with_given_weights", MinFlowDecomp.optimize_with_given_weights):            
            self._solve_with_given_weights()

        # The upper bounds (decompositions) known before the loop over k
        self._incumbents = {}
        for provider in self._upper_bound_providers:
            getattr(self, provider)()

        # Reserve one witness per constraint. Greedily decomposing the residual flow
        # eliminates at least one edge per path, including when some edges are ignored.
        max_k = self.G.number_of_edges() + len(self.subpath_constraints)
        use_safe_lists_lowerbound = self.optimization_options.get("use_safe_lists_lowerbound", MinFlowDecomp.use_safe_lists_lowerbound)
        use_probe = self._restricted_weights_probe_applies()
        use_split_weights = self._split_weights_apply("optimize_with_split_weights", self.optimization_options.get(
            "optimize_with_split_weights", MinFlowDecomp.optimize_with_split_weights))
        use_anchored_split = self._split_weights_apply("optimize_with_anchored_split", self.optimization_options.get(
            "optimize_with_anchored_split", MinFlowDecomp.optimize_with_anchored_split))
        use_weight_classes = self._hard_mfd_applies("optimize_with_split_weight_classes", self.optimization_options.get(
            "optimize_with_split_weight_classes", MinFlowDecomp.optimize_with_split_weight_classes))
        use_equal_flow_splits = self._equal_flow_splits_apply()
        safe_lists_lowerbound = 0
        for i in range(self.get_lowerbound_k(), max_k + 1):
            if i < safe_lists_lowerbound:
                continue
            # every k < i was proven infeasible (or is below a lower bound)
            self._proven_lowerbound_k = i
            utils.logger.info(f"{__name__}: iteration with k = {i}")
            fd_model = None
            method = "kFlowDecomp"
            # Checking if we have already found a solution with the same number of paths
            # via the min gen set and given weights approach
            if self._given_weights_model is not None and self._given_weights_model.is_solved():
                if len(self._given_weights_model.get_solution(remove_empty_paths=True)["paths"]) == i:
                    fd_model = self._given_weights_model
                    method = "given_weights"
            # No decomposition with fewer than i paths exists, so a known decomposition with at most i paths is optimal
            if fd_model is None:
                name, incumbent = self._best_incumbent()
                if incumbent is not None and len(incumbent.get_solution()["paths"]) <= i:
                    fd_model = incumbent
                    method = name
                    self._bounds_statistics["upper_bound_accepted"] = name

            # The anchored split and the split weights at k = w + j: k decided exactly, without the kFlowDecomp model, by
            # the candidates or a compact exact model
            if (fd_model is None and (use_split_weights or use_anchored_split or use_weight_classes)
                    and self.time_limit - self.solve_time_elapsed > 0):
                split_status, split_model = self._decide_split_k(i, use_anchored_split, use_split_weights,
                                                                 use_weight_classes)
                if split_status == "infeasible":
                    continue
                if split_status == "solved":
                    fd_model = split_model
                    method = self._split_answer

            fd_solver_options = copy.deepcopy(self.solver_options)
            if "time_limit" in fd_solver_options:
                fd_solver_options["time_limit"] = self.time_limit - self.solve_time_elapsed

            if fd_model is None and use_equal_flow_splits and self._split_graphs is not None and self._split_graphs["blocks"] is not None:
                # (the previous k already needed the split graphs)
                if self.time_limit - self.solve_time_elapsed <= 0:
                    return False
                fd_model, method = self._solve_k_with_equal_flow_splits(i, None)
                if fd_model is None:
                    return False

            if fd_model is None:
                # We never pass a non-positive time limit to the solver; if the time budget is exhausted, we stop.
                if fd_solver_options.get("time_limit", float("inf")) <= 0:
                    utils.logger.info(f"{__name__}: time limit reached before iteration with k = {i}")
                    return False
                if use_equal_flow_splits:  # (first the usual model for a short time, see _solve_k_with_equal_flow_splits)
                    fd_solver_options["time_limit"] = min(
                        self.time_limit - self.solve_time_elapsed,
                        self.optimization_options.get("equal_flow_splits_start_time", MinFlowDecomp.equal_flow_splits_start_time))
                # (every k' < i was excluded, which the order rules use, see flowpaths/utils/weightorder.py)
                fd_model = kflowdecomp.kFlowDecomp(
                    G=self.G,
                    flow_attr=self.flow_attr,
                    k=i,
                    weight_type=self.weight_type,
                    subpath_constraints=self.subpath_constraints,
                    subpath_constraints_coverage=self.subpath_constraints_coverage,
                    subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
                    subpath_constraints_min_weight=self.subpath_constraints_min_weight,
                    length_attr=self.length_attr,
                    elements_to_ignore=self.edges_to_ignore,
                    optimization_options={**self.optimization_options, "no_solution_with_fewer_paths": True},
                    solver_options=fd_solver_options,
                )
                if use_safe_lists_lowerbound and not fd_model.is_solved():
                    safe_lists_lowerbound = max(safe_lists_lowerbound, self._safe_lists_lowerbound(fd_model, i))
                    if safe_lists_lowerbound > i:
                        continue
                if use_probe and not fd_model.is_solved() and getattr(fd_model, "external_solution_paths", None) is None:
                    # The restricted-weight probe at k = i: an MFDW solution with i paths is optimal
                    probed_model = restrictedweights.run_probe(self, fd_model, i)
                    if probed_model is not fd_model:
                        method = "restricted_weights_probe"
                    fd_model = probed_model
                if not fd_model.is_solved():
                    fd_model.solve()
                if (use_equal_flow_splits and not fd_model.is_solved()
                        and fd_model.solver.get_model_status() != sw.SolverWrapper.infeasible_status):
                    fd_model, method = self._solve_k_with_equal_flow_splits(i, fd_model)

            if fd_model.is_solved():
                self._answer_method = method
                return self._accept_decomposition(fd_model)
            elif fd_model.solver.get_model_status() != sw.SolverWrapper.infeasible_status:
                # If the model is not solved and the status is not infeasible,
                # it means that the solver stopped because of an unexpected termination,
                # thus we cannot conclude that the model is infeasible.
                # In this case, we stop the search.
                return False

        return False

    def _equal_flow_splits_apply(self) -> bool:
        """Whether the equal-flow splits are used; the decision is in `solve_statistics["equal_flow_splits"]`."""
        option = self.optimization_options.get("optimize_with_equal_flow_splits", MinFlowDecomp.optimize_with_equal_flow_splits)
        if option not in (None, True, False):
            raise ValueError(f"optimize_with_equal_flow_splits must be None, True or False, not {option!r}")
        if option is False:
            reason = "off: optimize_with_equal_flow_splits = False"
        elif self.weight_type is not int:
            reason = "off: weight_type is not int"
        elif len(self.subpath_constraints) > 0:
            reason = "off: subpath constraints"
        elif len(self.edges_to_ignore) > 0:
            reason = "off: ignored edges"
        elif not gu.check_flow_conservation(self.G, self.flow_attr) or any(
                float(f) != int(f) for _, _, f in self.G.edges(data=self.flow_attr)):
            reason = "off: the flow is not conserved or not integral"
        else:
            reason = None
        self._bounds_statistics["equal_flow_splits"] = "on" if reason is None else reason
        if reason is not None and option is True:
            utils.logger.warning(f"{__name__}: optimize_with_equal_flow_splits does not apply ({reason})")
        return reason is None

    def _solve_k_with_equal_flow_splits(self, k: int, fd_model):
        """
        `k` paths, where every smaller number is excluded, and the kFlowDecomp model `fd_model` was not decided in
        `equal_flow_splits_start_time` seconds (or `None`: this happened at a smaller number of paths). Tries, until one of them decides `k`:

        1. the graph with all equal-flow splits (at most half of the remaining time); a solution is optimal;
        2. if it has no solution, shown in t seconds: the original graph for max(5, 10t) seconds, since `k` is then usually
           below the optimum, and is excluded on the original graph in a similar time;
        3. the graph with the splits of single pairs of edges only (at most half of the remaining time);
        4. the original graph, in the remaining time.

        Returns the deciding (or the last) model and the name of the method. Only the original graph can exclude `k`.
        """
        if self._split_graphs is None:
            start = time.perf_counter()
            blocks = equalflowsplits.split_graph(self.G, self.flow_attr, "blocks")
            pairs = equalflowsplits.split_graph(self.G, self.flow_attr, "pairs") if blocks is not None else None
            if pairs is not None and blocks.num_edges == pairs.num_edges and blocks.num_splits == pairs.num_splits:
                pairs = None
            self._split_graphs = {"blocks": blocks, "pairs": pairs}
            self._bounds_statistics["equal_flow_splits_time"] = time.perf_counter() - start
            self._bounds_statistics["equal_flow_splits_num"] = blocks.num_splits if blocks is not None else 0
        runs = self._bounds_statistics.setdefault("equal_flow_splits_runs", [])

        def run(rule, time_limit):
            split = self._split_graphs.get(rule, None)
            time_limit = min(time_limit, self.time_limit - self.solve_time_elapsed)
            if time_limit <= 0:
                return None, "unknown", 0.0
            start = time.perf_counter()
            model = kflowdecomp.kFlowDecomp(
                G=self.G if split is None else split.graph,
                flow_attr=self.flow_attr,
                k=k,
                weight_type=self.weight_type,
                optimization_options={**self.optimization_options, "no_solution_with_fewer_paths": True},
                solver_options={**copy.deepcopy(self.solver_options), "time_limit": time_limit},
            )
            if not model.is_solved():
                model.solve()
            if model.is_solved():
                status = "solved"
            else:
                status = "infeasible" if model.solver.get_model_status() == sw.SolverWrapper.infeasible_status else "unknown"
            elapsed = time.perf_counter() - start
            runs.append((k, rule, status, round(elapsed, 3)))
            return model, status, elapsed

        if self._split_graphs["blocks"] is not None:
            model, status, elapsed = run("blocks", (self.time_limit - self.solve_time_elapsed) / 2)
            if status == "solved":
                return equalflowsplits.SplitGraphModel(model, self._split_graphs["blocks"]), "equal_flow_splits"
            if status == "infeasible":
                model, status, _ = run("original", max(5.0, 10 * elapsed))
                if status in ("solved", "infeasible"):
                    return model, "kFlowDecomp"
            if self._split_graphs["pairs"] is not None:
                model, status, _ = run("pairs", (self.time_limit - self.solve_time_elapsed) / 2)
                if status == "solved":
                    return equalflowsplits.SplitGraphModel(model, self._split_graphs["pairs"]), "equal_flow_splits"
        model, status, _ = run("original", float("inf"))
        return (model if model is not None else fd_model), "kFlowDecomp"

    def _accept_decomposition(self, fd_model) -> bool:
        """The solution of `fd_model` (a solved model with `get_solution()`) becomes the minimum flow decomposition."""
        self._solution = self._remove_zero_weight_paths(fd_model.get_solution(remove_empty_paths=True))
        if self.flow_attr_origin == "node":
            # If the flow_attr_origin is "node", we need to convert the solution paths from the expanded graph to paths in the original graph.
            self._solution["_paths_internal"] = self._solution["paths"]
            self._solution["paths"] = self.G_internal.get_condensed_paths(self._solution["paths"])
        self.set_solved()
        self.solve_statistics = dict(fd_model.solve_statistics)
        self.solve_statistics.update(self._bounds_statistics)
        self.solve_statistics["mfd_solve_time"] = time.perf_counter() - self.solve_time_start
        self.fd_model = fd_model
        return True

    def _add_incumbent(self, name: str, model):
        """Registers the decomposition of `model` (solved, with `get_solution()` and `is_valid_solution()`) as an upper
        bound of the loop over k, under `name` (used in the statistic `upper_bound_accepted`)."""
        if model is not None and model.is_solved():
            self._incumbents[name] = model

    def _best_incumbent(self):
        """`(name, model)` of the registered decomposition with fewest paths, or `(None, None)`."""
        best = (None, None)
        for name, model in self._incumbents.items():
            if best[1] is None or len(model.get_solution()["paths"]) < len(best[1].get_solution()["paths"]):
                best = (name, model)
        return best

    def _st_graph(self):
        """The stDAG of `self.G` (computed once)."""
        if self._st_graph_value is None:
            self._st_graph_value = stdag.stDAG(self.G)
        return self._st_graph_value

    def _greedy_num_paths(self):
        """
        The number of paths of the greedy (maximum-bottleneck) decomposition, which the kFlowDecomp models of the loop
        accept as soon as k reaches it, or `None` if it does not apply here (`optimize_with_greedy` off, ignored edges,
        flow not conserved, subpath constraints, or no path).
        """
        if self._greedy_num_paths_value is False:
            self._greedy_num_paths_value = None
            if (self.optimization_options.get("optimize_with_greedy", kflowdecomp.kFlowDecomp.optimize_with_greedy)
                    and len(self.edges_to_ignore) == 0 and len(self.subpath_constraints) == 0
                    and gu.check_flow_conservation(self.G, self.flow_attr)):
                paths, _ = stdag.stDAG(self.G).decompose_using_max_bottleneck(self.flow_attr)
                if len(paths) > 0:
                    self._greedy_num_paths_value = len(paths)
                    self._bounds_statistics["greedy_num_paths"] = len(paths)
        return self._greedy_num_paths_value

    def _incumbent_upper_bound(self):
        """The fewest paths of a decomposition known before the loop over k (the greedy, the registered ones), or `None`."""
        bounds = [b for b in [self._greedy_num_paths()] if b is not None]
        _, incumbent = self._best_incumbent()
        if incumbent is not None:
            bounds.append(len(incumbent.get_solution()["paths"]))
        return min(bounds) if bounds else None

    def _heuristic_upper_bound_gate(self, option, name: str):
        """
        The gate shared by the upper-bound providers and loop stages of integer MFD without subpath constraints
        (catfish, the restricted-weight probe, the split weights; = MFDW's gate): `option` None applies them iff the
        weights are integers, there are no subpath constraints, and the greedy decomposition does not already meet the
        lower bound (or does not apply); True also with float weights; False never. Returns `None` if they apply, and
        otherwise the reason. Raises ValueError if `option` (of the key `name`) is not None, True or False.
        """
        if option not in (None, True, False):
            raise ValueError(f"{name} must be None, True or False, not {option!r}")
        if option is False:
            return f"off: {name} = False"
        if len(self.subpath_constraints) > 0:
            return "off: subpath constraints"
        if option is None and self.weight_type is not int:
            return "off: weight_type is not int"
        greedy = self._greedy_num_paths()
        lowerbound = self.get_lowerbound_k()
        if greedy is not None and greedy <= lowerbound:
            return f"off: the greedy decomposition ({greedy} paths) meets the lower bound {lowerbound}"
        return None

    def _solve_with_catfish(self):
        """
        The upper-bound provider of `optimize_with_catfish`: the catfish heuristic (Shao and Kingsford, TCBB 2019;
        `flowpaths/utils/catfishheuristic.py`, the better of its two variants, within `catfish_time_limit` seconds and
        the remaining time). Its decomposition is an upper bound: the loop over k accepts it when k reaches its number
        of paths, MFDW searches only below it (and is skipped if it meets the lower bound), and its path weights are
        added to the weights of MFDW. Gate: `_heuristic_upper_bound_gate`, and no ignored edges (the heuristic needs
        all flow values); a flow that is not conserved or has non-integer values is skipped. The decision is in
        `solve_statistics["catfish"]`, the heuristic's statistics in `catfish_*`.
        """
        option = self.optimization_options.get("optimize_with_catfish", MinFlowDecomp.optimize_with_catfish)

        def decide(decision):
            self._bounds_statistics["catfish"] = decision
            utils.logger.info(f"{__name__}: catfish heuristic {decision}")

        reason = self._heuristic_upper_bound_gate(option, "optimize_with_catfish")
        if reason is not None:
            return decide(reason)
        if len(self.edges_to_ignore) > 0:
            return decide("off: ignored edges")
        remaining_time = self.time_limit - self.solve_time_elapsed
        time_limit = self.optimization_options.get("catfish_time_limit", MinFlowDecomp.catfish_time_limit)
        time_limit = remaining_time if time_limit is None else min(time_limit, remaining_time)
        if time_limit <= 0:
            return decide("off: time limit reached")
        try:
            model = catfishheuristic.CatfishModel(self.G, self.flow_attr, time_limit=time_limit)
        except ValueError as e:
            return decide(f"off: {e}")
        decide("on")
        model.solve()
        self._bounds_statistics.update(model.solve_statistics)
        if not model.is_solved():
            utils.logger.info(f"{__name__}: the catfish heuristic found no decomposition ({model.solve_statistics.get('catfish_status')})")
            return
        num_paths = len(model.get_solution()["paths"])
        lowerbound = self.get_lowerbound_k()
        utils.logger.info(f"{__name__}: the catfish heuristic found a flow decomposition with {num_paths} paths (lower bound {lowerbound})")
        if num_paths < lowerbound:
            utils.logger.warning(f"{__name__}: the catfish heuristic found fewer paths than the lower bound {lowerbound}, for graph id = {utils.fpid(self.G)}")
        self._catfish_model = model
        self._add_incumbent("catfish", model)

    def _solve_with_junction_refinement(self):
        """
        The upper-bound provider of `optimize_with_junction_refinement` (after MFDW): the catfish decomposition is
        replaced by its junction refinement (`junctionrefinement.refine`, towards the lower bound) if that is valid and
        has fewer paths. Skipped when a known decomposition meets the lower bound. Within
        `junction_refinement_time_limit` seconds and 10% of the remaining time. Statistics: the decision in
        `solve_statistics["hard_mfd"]["optimize_with_junction_refinement"]`, `junction_status`,
        `junction_initial_paths`, `junction_final_paths`, `junction_time`.
        """
        if not self._hard_mfd_applies("optimize_with_junction_refinement", self.optimization_options.get(
                "optimize_with_junction_refinement", MinFlowDecomp.optimize_with_junction_refinement)):
            return
        model = self._catfish_model
        if model is None or not model.is_solved():
            self._bounds_statistics["junction_status"] = "skipped: no catfish decomposition"
            return
        target = self.get_lowerbound_k()
        upper = self._incumbent_upper_bound()
        self._upper_before_refinement = upper
        if upper is not None and upper <= target:
            self._bounds_statistics["junction_status"] = "skipped: a known decomposition meets the lower bound"
            return
        start = time.perf_counter()
        remaining = self.time_limit - self.solve_time_elapsed
        limit = self.optimization_options.get("junction_refinement_time_limit", MinFlowDecomp.junction_refinement_time_limit)
        budget = min(limit if limit is not None else float("inf"), self._junction_time_fraction * remaining)
        solution = model.get_solution()
        before = len(solution["paths"])
        if budget <= 0:
            self._bounds_statistics["junction_status"] = "skipped: time limit"
            return
        refined = junctionrefinement.refine(self.G, solution, target, start + budget)
        accepted = model.accept_shorter_decomposition(refined)
        after = len(model.get_solution()["paths"])
        self._bounds_statistics.update(junction_status="improved" if accepted else "not improved",
                                       junction_initial_paths=before, junction_final_paths=after,
                                       junction_time=time.perf_counter() - start)
        utils.logger.info(f"{__name__}: the junction refinement of the catfish decomposition: {before} -> {after} paths")

    def _solve_with_junction_mfdw_rescue(self):
        """
        The upper-bound provider of `optimize_with_junction_mfdw_rescue` (after the junction refinement): once, if the
        refinement strictly improved the best known decomposition to exactly one path above the lower bound L and the
        weights of the refined catfish decomposition add a weight to those of the first MFDW, MFDW over the default
        weights and catfish's (`mfdbounds.MFDWModel`, with at most L paths) is solved again; a valid decomposition is
        registered as an incumbent. Its infeasibility never raises L (restricted weights). Within
        `junction_mfdw_rescue_time_limit` seconds and 20% of the remaining time. Statistics: the decision in
        `solve_statistics["hard_mfd"]["optimize_with_junction_mfdw_rescue"]`, `junction_rescue_status`,
        `junction_rescue_*`.
        """
        if not self._hard_mfd_applies("optimize_with_junction_mfdw_rescue", self.optimization_options.get(
                "optimize_with_junction_mfdw_rescue", MinFlowDecomp.optimize_with_junction_mfdw_rescue)):
            return
        start = time.perf_counter()
        stats = self._bounds_statistics

        def finish(status):
            stats["junction_rescue_status"] = status
            stats["junction_rescue_seconds"] = time.perf_counter() - start

        if self._junction_rescue_used:
            return finish("already tried")
        previous = self._upper_before_refinement
        if previous is None or self._mfdw_run is None or self._catfish_model is None:
            return finish("skipped: no refinement or no MFDW")
        if (self.weight_type is not int or self.flow_attr_origin != "edge" or len(self.subpath_constraints) > 0
                or len(self.edges_to_ignore) > 0):
            return finish("out of scope")
        current, lower = self._incumbent_upper_bound(), self.get_lowerbound_k()
        stats.update(junction_rescue_previous_upper=previous, junction_rescue_upper=current, junction_rescue_lower=lower)
        if current is None or current >= previous or current - lower != 1:
            return finish("no strict improvement at gap one")
        cap = self.optimization_options.get("junction_mfdw_rescue_time_limit", MinFlowDecomp.junction_mfdw_rescue_time_limit)
        budget = min(cap if cap is not None else float("inf"),
                     self._junction_rescue_time_fraction * (self.time_limit - self.solve_time_elapsed))
        if budget <= 0:
            return finish("time limit")
        flows = mfdbounds.get_constrained_flows(self._st_graph(), self.flow_attr, self.edges_to_ignore)
        values = set(mfdbounds.get_mfdw_default_weights(flows)) | set(self._catfish_model.get_weights())
        added = values - set(self._mfdw_run[0])
        if not added:
            return finish("no new weight")
        self._junction_rescue_used = True
        mfdw_lower = lower if self._mfdw_lowerbound is None else min(lower, self._mfdw_lowerbound)
        stats.update(junction_rescue_new_weights=sorted(added), junction_rescue_budget=budget)
        solver_options = copy.deepcopy(self.solver_options)
        solver_options["time_limit"] = min(budget, self.time_limit - self.solve_time_elapsed)
        if solver_options["time_limit"] <= 0:
            return finish("time limit")
        try:
            model = mfdbounds.MFDWModel(G=self.G, flow_attr=self.flow_attr, edges_to_ignore=self.edges_to_ignore,
                                        weights=sorted(values), lowerbound=mfdw_lower, upperbound=current - 1,
                                        solver_options=solver_options)
        except ValueError as e:
            return finish(f"not solved: {e}")
        model.solve()
        stats.update({"junction_rescue_" + k: v for k, v in model.solve_statistics.items()})
        if (model.is_solved() and model.is_valid_solution(tolerance=self.solver_options.get("tolerance", sw.SolverWrapper.tolerance))
                and len(model.get_solution()["paths"]) < current):
            self._add_incumbent("junction_mfdw_rescue", model)
            return finish("improved")
        return finish("no improved primal")

    def _subpath_constraints_full_coverage(self) -> bool:
        """Whether a solution must contain every subpath constraint whole: coverage 1, or length coverage 1 with
        positive lengths (a zero-length edge of a constraint need not be covered)."""
        if self.subpath_constraints_coverage_length is None:
            return self.subpath_constraints_coverage == 1
        if self.subpath_constraints_coverage_length != 1:
            return False
        return all(float(self.G[u][v].get(self.length_attr, 1)) > 0 for c in self.subpath_constraints for u, v in c)

    def _solve_with_fdsc_heuristic(self):
        """
        The upper-bound provider of `optimize_with_fdsc_heuristic`: with contiguous subpath constraints of full coverage,
        integer weights (a constraint covered by a path of weight >= 1), no ignored edges and a conserved integer flow,
        the better decomposition of the bridge reduction decomposed by the greedy and by catfish
        (`fdscheuristic.FDSCHeuristicModel`), within `fdsc_heuristic_time_limit` seconds and the remaining time. It
        satisfies the constraints, so the loop over k accepts it when k reaches its number of paths. The decision is
        in `solve_statistics["fdsc_heuristic"]`, the heuristic's statistics in `fdsc_heuristic_*`.
        """
        option = self.optimization_options.get("optimize_with_fdsc_heuristic", MinFlowDecomp.optimize_with_fdsc_heuristic)

        def decide(decision):
            self._bounds_statistics["fdsc_heuristic"] = decision
            utils.logger.info(f"{__name__}: FDSC bridge heuristic {decision}")

        if option not in (None, True, False):
            raise ValueError(f"optimize_with_fdsc_heuristic must be None, True or False, not {option!r}")
        if option is False:
            return decide("off: optimize_with_fdsc_heuristic = False")
        if len(self.subpath_constraints) == 0:
            return decide("off: no subpath constraints")
        if self.weight_type is not int:
            return decide("off: weight_type is not int")
        min_weight = self.subpath_constraints_min_weight
        if not self._subpath_constraints_full_coverage() or (min_weight is not None and not 0 < min_weight <= 1):
            return decide("off: partial coverage or minimum weight > 1")
        if len(self.edges_to_ignore) > 0:
            return decide("off: ignored edges")
        remaining_time = self.time_limit - self.solve_time_elapsed
        time_limit = self.optimization_options.get("fdsc_heuristic_time_limit", MinFlowDecomp.fdsc_heuristic_time_limit)
        time_limit = remaining_time if time_limit is None else min(time_limit, remaining_time)
        if time_limit <= 0:
            return decide("off: time limit reached")
        try:
            model = fdscheuristic.FDSCHeuristicModel(self.G, self.flow_attr, self.subpath_constraints,
                                                     time_limit=time_limit)
        except (ValueError, KeyError) as e:  # gapped constraints, flow not conserved or not integer, ...
            return decide(f"off: {e}")
        decide("on")
        model.solve()
        self._bounds_statistics.update(model.solve_statistics)
        if not model.is_solved():
            return
        utils.logger.info(f"{__name__}: the FDSC bridge heuristic found a decomposition with {len(model.get_solution()['paths'])} paths satisfying the subpath constraints")
        self._add_incumbent("fdsc_heuristic", model)

    def _affine_decomposition_gate(self, option):
        """The gate of `optimize_with_affine_decomposition` (value `option`): `None` if it applies, else the reason."""
        if not (option is None or option is True or option is False):
            raise ValueError(f"optimize_with_affine_decomposition must be None, True or False, not {option!r}")
        if option is False:
            return "off: optimize_with_affine_decomposition = False"
        if self.weight_type is not int:
            return "off: weight_type is not int"
        if self.flow_attr_origin != "edge":
            return "off: node flows"
        if len(self.edges_to_ignore) > 0:
            return "off: ignored edges"
        if len(self.subpath_constraints) > 0:
            min_weight = self.subpath_constraints_min_weight
            if (self.subpath_constraints_coverage != 1 or self.subpath_constraints_coverage_length is not None
                    or (min_weight is not None and not 0 < min_weight <= 1)):
                return "off: partial coverage or minimum weight > 1"
            if any(len(c) == 0 or any(a[1] != b[0] for a, b in zip(c, c[1:])) for c in self.subpath_constraints):
                return "off: non-contiguous subpath constraints"
        if option is None and self.G.number_of_edges() > self.optimization_options.get(
                "affine_max_edges", MinFlowDecomp.affine_max_edges):
            return "off: too many edges"
        stG = self._st_graph()
        flows = {(u, v): stG.edges[u, v].get(self.flow_attr, 0) for u, v in stG.edges()
                 if u != stG.source and v != stG.sink}
        dimension, largest_local = affinemfd.route_dimensions(
            stG, flows,
            max_routes=self.optimization_options.get("affine_max_paths", MinFlowDecomp.affine_max_paths),
            max_dimension=self.optimization_options.get("affine_max_dimension", MinFlowDecomp.affine_max_dimension))
        self._bounds_statistics["affine_largest_local_dimension"] = largest_local
        # All exchanges at one vertex share one route row: more than two of them form a block beyond the arithmetic
        if largest_local > 2:
            return "off: a local exchange block of dimension > 2"
        if option is None and dimension is None:
            return "off: too many routes or exchanges"
        return None

    def _solve_with_affine_decomposition(self):
        """
        `optimize_with_affine_decomposition` (see `flowpaths/utils/affinemfd.py`): a minimum flow decomposition by route
        exchanges (an `AffineDecomposition`, checked independently), or `None` (the gate does not apply, a block is
        unresolved, the time limit; nothing is concluded then). Within `affine_time_limit` seconds and half of the
        remaining time. The decision is in `solve_statistics["affine_decomposition"]`, the statistics in `affine_*`.
        """
        option = self.optimization_options.get("optimize_with_affine_decomposition",
                                               MinFlowDecomp.optimize_with_affine_decomposition)
        reason = self._affine_decomposition_gate(option)
        self._bounds_statistics["affine_decomposition"] = "on" if reason is None else reason
        if reason is not None:
            return None
        start = time.perf_counter()
        remaining = self.time_limit - self.solve_time_elapsed
        limit = self.optimization_options.get("affine_time_limit", MinFlowDecomp.affine_time_limit)
        deadline = start + min(limit if limit is not None else float("inf"), self._affine_time_fraction * remaining)
        solution = affinemfd.decompose(
            self.G, self.flow_attr, self.subpath_constraints,
            self.optimization_options.get("affine_max_paths", MinFlowDecomp.affine_max_paths),
            deadline, self._bounds_statistics)
        self._bounds_statistics["affine_time"] = time.perf_counter() - start
        if solution is None:
            return None
        certificate = affinemfd.AffineDecomposition(self.G, self.flow_attr, solution, self.subpath_constraints)
        if not certificate.is_solved():
            utils.logger.warning(f"{__name__}: the route-exchange decomposition failed its check, for graph id = {utils.fpid(self.G)}")
            self._bounds_statistics["affine_status"] = "invalid decomposition"
            return None
        utils.logger.info(f"{__name__}: the route-exchange decomposition is minimum, with {len(solution['paths'])} paths")
        return certificate

    def _restricted_weights_probe_applies(self) -> bool:
        """The gate of `optimize_with_restricted_weights_probe` (that of `_heuristic_upper_bound_gate`, and integer
        flow values, which MFDW needs); the decision is in `solve_statistics["restricted_weights_probe"]`."""
        option = self.optimization_options.get("optimize_with_restricted_weights_probe",
                                               MinFlowDecomp.optimize_with_restricted_weights_probe)
        reason = self._heuristic_upper_bound_gate(option, "optimize_with_restricted_weights_probe")
        if reason is None and option is None and cpsatbackend.is_cpsat(self.solver_options):
            # (its models take longer than those of the loop, see docs/solver-options-optimizations.md, Section 1.1)
            reason = "off: default with CP-SAT"
        if reason is None:
            flows = mfdbounds.get_constrained_flows(self._st_graph(), self.flow_attr, self.edges_to_ignore)
            if not all(f >= 0 and mfdbounds.is_integral(f) for f in flows.values()):
                reason = "off: non-integer flow values"
        self._bounds_statistics["restricted_weights_probe"] = "on" if reason is None else reason
        return reason is None

    def _split_weights_apply(self, key: str, option) -> bool:
        """The gate of `use_split_weights_lowerbound`, `optimize_with_split_weights`, `use_mandatory_free_lowerbound`,
        `optimize_with_anchored_split` (`key`, with value `option`): that of `_heuristic_upper_bound_gate`, except that
        True does not extend them to float weights (the candidates are integer multisets, the cut values are summed
        as integers). The decision is in `solve_statistics["split_weights"][key]`."""
        reason = self._heuristic_upper_bound_gate(option, key)
        if reason is None and self.weight_type is not int:
            reason = "off: weight_type is not int"
        self._bounds_statistics.setdefault("split_weights", {})[key] = "on" if reason is None else reason
        return reason is None

    def _hard_mfd_gate(self, key: str, option):
        """
        The gate of the stages for hard integer MFD instances (`key`: `use_split_cut_scan_lowerbound`,
        `optimize_with_split_weight_classes`, `optimize_with_junction_refinement`, `optimize_with_junction_mfdw_rescue`,
        with value `option`; = dev/all auto, Nov-22 policy): None applies them iff the weights are integers, there are no subpath
        constraints and no ignored edges, the width of the positive edges is at least `hard_mfd_min_width` (10), the
        greedy decomposition has at least `hard_mfd_min_gap` (2) paths more than the lower bound (before the split-weight
        bounds), and the graph has at most `hard_mfd_max_edges` (1200) edges; True always (each stage checks its own
        scope); False never. Returns `None` if they apply, else the reason. (On standard instances they cost about 3%
        of the time without gains, hence the gate.) With CP-SAT, None never applies the first two.
        """
        if not (option is None or option is True or option is False):
            raise ValueError(f"{key} must be None, True or False, not {option!r}")
        if option is False:
            return f"off: {key} = False"
        if option is True:
            return None
        if key in ("use_split_cut_scan_lowerbound", "optimize_with_split_weight_classes") and cpsatbackend.is_cpsat(self.solver_options):
            # (they take longer than the models of the loop, see docs/solver-options-optimizations.md, Section 1.1)
            return "off: default with CP-SAT"
        if self.weight_type is not int:
            return "off: weight_type is not int"
        if len(self.subpath_constraints) > 0:
            return "off: subpath constraints"
        if len(self.edges_to_ignore) > 0:
            return "off: ignored edges"
        max_edges = self.optimization_options.get("hard_mfd_max_edges", MinFlowDecomp.hard_mfd_max_edges)
        if self.G.number_of_edges() > max_edges:
            return f"off: more than {max_edges} edges"
        if self._lowerbound_before_new_bounds is None:
            self.get_lowerbound_k()
        width = self._positive_width or 0
        min_width = self.optimization_options.get("hard_mfd_min_width", MinFlowDecomp.hard_mfd_min_width)
        if width < min_width:
            return f"off: width {width} < {min_width}"
        greedy = self._greedy_num_paths()
        gap = None if greedy is None else greedy - self._lowerbound_before_new_bounds
        min_gap = self.optimization_options.get("hard_mfd_min_gap", MinFlowDecomp.hard_mfd_min_gap)
        if gap is None or gap < min_gap:
            return f"off: greedy gap {gap} < {min_gap}"
        return None

    def _hard_mfd_applies(self, key: str, option) -> bool:
        """Whether `_hard_mfd_gate(key, option)` applies; the decision is in `solve_statistics["hard_mfd"][key]`."""
        reason = self._hard_mfd_gate(key, option)
        self._bounds_statistics.setdefault("hard_mfd", {})[key] = "on" if reason is None else reason
        return reason is None

    def _decide_split_k(self, k: int, use_anchored_split: bool = False, use_split_weights: bool = True,
                        use_weight_classes: bool = False):
        """The exact split stages at k: the weight classes at a saturated cut (`splitcutscan.mfd_decide_k`), else the
        cut-anchored decision (`splitfreecover.mfd_decide_k`, only in its own gate), else the split weights
        (`splitweights.mfd_decide_k`). Returns ("infeasible", None), ("solved", model) or
        (None, None); a time-out of the anchored decision is (None, None) (never an infeasibility), and the split
        weights are then not tried. Not run when a known decomposition (the greedy, a registered one) has at most k
        paths: the loop accepts it at k, and a split model would only find another optimum (statistic
        `split_decision_skipped_k`)."""
        upper = self._incumbent_upper_bound()
        if upper is not None and upper <= k:
            self._bounds_statistics["split_decision_skipped_k"] = k
            return None, None
        if use_weight_classes:
            status, model = splitcutscan.mfd_decide_k(self, k)
            if status is not None:
                self._split_answer = "split_weight_classes"
                return status, model
            if self.time_limit - self.solve_time_elapsed <= 0:
                return None, None
        if use_anchored_split:
            status, model = splitfreecover.mfd_decide_k(self, k)
            if status == "unknown":
                return None, None
            if status is not None:
                self._split_answer = "anchored_split"
                return status, model
            if self.time_limit - self.solve_time_elapsed <= 0:
                return None, None
        if use_split_weights:
            self._split_answer = "split_weights"
            return splitweights.mfd_decide_k(self, k)
        return None, None

    def _mfdw_decides(self, k: int, weights: list) -> bool:
        """Whether the MFDW run before the loop already decided, for the weights `weights` (a subset of its weights),
        that no decomposition into k paths exists: it was solved to optimality (the loop accepts its decomposition at
        its number of paths, so k is below it) or proved that no decomposition has at most its upper bound >= k paths."""
        if self._mfdw_run is None:
            return False
        mfdw_weights, upperbound = self._mfdw_run
        if not set(weights) <= mfdw_weights:
            return False
        if self._bounds_statistics.get("mfdw_optimal"):
            return True
        return (self._bounds_statistics.get("mfdw_status") == sw.SolverWrapper.infeasible_status
                and (upperbound is None or k <= upperbound))

    def _solve_with_mfdw(self):
        """
        The upper-bound provider of `optimize_with_mfdw`: the MFDW model (`mfdbounds.MFDWModel`, SEA 2024) with the
        default weights (powers of two and flow values; with `optimize_with_catfish`, also the weights of the catfish
        decomposition) gives a decomposition with U paths, which the loop over k
        accepts at k = U. The loop also accepts the greedy decomposition at its number of paths, so MFDW is useful only
        if it finds fewer paths: it is skipped if the greedy meets the lower bound, and otherwise searches only below
        the greedy (and stops at the lower bound). Within `mfdw_time_limit` seconds and the remaining time; a
        non-optimal MFDW solution is still an upper bound. Not with subpath constraints (its paths need not satisfy
        them, as in SEA 2024) or non-integer flow values. The decision is in `solve_statistics["mfdw"]`, the MFDW
        statistics in `mfdw_*`.
        """
        option = self.optimization_options.get("optimize_with_mfdw", MinFlowDecomp.optimize_with_mfdw)
        if option not in (None, True, False):
            raise ValueError(f"optimize_with_mfdw must be None, True or False, not {option!r}")

        def decide(decision):
            self._bounds_statistics["mfdw"] = decision
            utils.logger.info(f"{__name__}: MFDW {decision}")

        if option is False:
            return decide("off: optimize_with_mfdw = False")
        if len(self.subpath_constraints) > 0:
            return decide("off: subpath constraints")
        if option is None and self.weight_type is not int:
            return decide("off: weight_type is not int")
        if option is None and cpsatbackend.is_cpsat(self.solver_options):
            # CP-SAT is slow on this minimization over integer flows: it often used the whole mfdw_time_limit, while the
            # models of the loop are fast (see docs/solver-options-optimizations.md, Section 1.1)
            return decide("off: default with CP-SAT")
        flows = mfdbounds.get_constrained_flows(stdag.stDAG(self.G), self.flow_attr, self.edges_to_ignore)
        if not all(f >= 0 and mfdbounds.is_integral(f) for f in flows.values()):
            return decide("off: non-integer flow values")
        lowerbound = self.get_lowerbound_k()
        upperbound = self._incumbent_upper_bound()
        if upperbound is not None:
            if upperbound <= lowerbound:
                return decide(f"off: a known decomposition ({upperbound} paths) meets the lower bound {lowerbound}")
            upperbound -= 1

        remaining_time = self.time_limit - self.solve_time_elapsed
        if remaining_time <= 0:
            return decide("off: time limit reached")
        mfdw_time_limit = self.optimization_options.get("mfdw_time_limit", MinFlowDecomp.mfdw_time_limit)
        solver_options = copy.deepcopy(self.solver_options)
        solver_options["time_limit"] = min(remaining_time, mfdw_time_limit if mfdw_time_limit is not None else float("inf"))
        decide(f"on: lower bound {lowerbound}, searching up to {upperbound if upperbound is not None else 'any number of'} paths")
        # The weights of the catfish decomposition join the default weights (one MFDW over their union)
        weights = None
        if self._catfish_model is not None:
            weights = sorted(set(mfdbounds.get_mfdw_default_weights(flows)) | set(self._catfish_model.get_weights()))
        # (the lower bound before the split weights, as dev/all: a higher constraint made MFDW slower)
        self._mfdw_lowerbound = min(lowerbound, self._lowerbound_before_new_bounds or lowerbound)
        model = mfdbounds.MFDWModel(
            G=self.G,
            flow_attr=self.flow_attr,
            edges_to_ignore=self.edges_to_ignore,
            weights=weights,
            lowerbound=self._mfdw_lowerbound,
            upperbound=upperbound,
            solver_options=solver_options,
        )
        model.solve()
        self._bounds_statistics.update(model.solve_statistics)
        self._mfdw_run = (set(model.weights), upperbound)
        if model.is_solved():
            num_paths = len(model.get_solution()["paths"])
            utils.logger.info(f"{__name__}: MFDW found a flow decomposition with {num_paths} paths (lower bound {lowerbound})")
            if num_paths < lowerbound:
                utils.logger.warning(f"{__name__}: MFDW found fewer paths than the lower bound {lowerbound}, for graph id = {utils.fpid(self.G)}")
            self._mfdw_model = model
            self._add_incumbent("mfdw", model)

    def _safe_lists_lowerbound(self, fd_model, k: int) -> int:
        """
        The lower bound of `use_safe_lists_lowerbound`: the number of safe lists that the kFlowDecomp model `fd_model`
        (built for k, not solved) fixes to distinct paths. They are pairwise incompatible (no source-to-sink path
        contains two of them), and every list of its pool (safe paths and sequences of the edges with positive flow,
        flow-safe paths, subpath constraints with full coverage) lies in some path of every decomposition, for every
        number of paths, so every decomposition has at least this many paths. With the default selection of kFlowDecomp
        ("incompatible_lex", see flowpaths/utils/safeselection.py) it is the largest such number found. It can exceed
        the width with safe sequences or subpath constraints. Statistics: `safe_lists_lowerbound*`.
        """
        bound = len(getattr(fd_model, "paths_to_fix", None) or [])
        self._bounds_statistics["safe_lists_lowerbound"] = max(bound, self._bounds_statistics.get("safe_lists_lowerbound", 0))
        if bound > k:
            utils.logger.info(f"{__name__}: the safe-lists lower bound {bound} exceeds k = {k}, for graph id = {utils.fpid(self.G)}")
            self._lowerbound_k = max(self._lowerbound_k or 0, bound)
            self._bounds_statistics["safe_lists_lowerbound_improved"] = 1
        return bound

    def _get_components_to_split(self):
        """
        Returns the weakly connected components of the internal graph that need paths, as a list of
        `(graph, edges_to_ignore)`, if the graph is split into components (`optimize_with_component_split`), else `None`.

        Every source-to-sink path lies in one weakly connected component, so a minimum flow decomposition of the graph
        is the union of minimum flow decompositions of its components, and its number of paths is their sum. A component
        needs paths if it has an edge that is not ignored and has a non-zero (or missing) flow value; the others need
        none (a path of positive weight would over-explain their edges), and are dropped.

        The graph is not split if it has one component; if there are subpath constraints; if a node-weighted graph has
        additional start or end nodes (their global source and sink connect the components); if `optimization_options`
        has a key referring to the whole graph (`_keys_preventing_component_split`); or if a component without ignored
        edges does not satisfy flow conservation (`kFlowDecomp` checks it only when no edge is ignored, so the model of
        the component would raise an error that the model of the whole graph does not raise).
        """
        if len(self.subpath_constraints) > 0 or (self.flow_attr_origin == "node" and self._has_additional_starts_ends):
            return None
        if any(self.optimization_options.get(key) is not None for key in MinFlowDecomp._keys_preventing_component_split):
            return None
        node_sets = list(nx.weakly_connected_components(self.G))
        if len(node_sets) < 2:
            return None

        edges_to_ignore = set(self.edges_to_ignore)
        components = []
        for nodes in node_sets:
            H = nx.DiGraph()
            H.add_nodes_from((v, self.G.nodes[v]) for v in nodes)
            H.add_edges_from(self.G.edges(nodes, data=True))
            ignored = [e for e in H.edges() if e in edges_to_ignore]
            needs_paths = any((u, v) not in edges_to_ignore and data.get(self.flow_attr, 1) != 0
                              for u, v, data in H.edges(data=True))
            if not needs_paths:
                continue
            if len(ignored) == 0 and not gu.check_flow_conservation(H, self.flow_attr):
                return None
            components.append((H, ignored))
        if len(components) == 0:
            return None
        return components

    def _solve_with_component_split(self, components: list) -> bool:
        """
        Solves a `MinFlowDecomp` model on every component returned by `_get_components_to_split`, within the remaining
        time budget, and merges their solutions.
        """
        options = dict(self.optimization_options)
        options["optimize_with_component_split"] = False
        self._component_models = []
        paths, weights = [], []
        for H, ignored in components:
            component_solver_options = copy.deepcopy(self.solver_options)
            if "time_limit" in component_solver_options:
                component_solver_options["time_limit"] = self.time_limit - self.solve_time_elapsed
                if component_solver_options["time_limit"] <= 0:
                    utils.logger.info(f"{__name__}: time limit reached before solving all components")
                    return False
            model = MinFlowDecomp(
                G=H,
                flow_attr=self.flow_attr,
                flow_attr_origin="edge",
                weight_type=self.weight_type,
                elements_to_ignore=ignored,
                optimization_options=options,
                solver_options=component_solver_options,
            )
            if not model.solve():
                return False
            self._component_models.append(model)
            paths += model.get_solution()["paths"]
            weights += model.get_solution()["weights"]

        self._solution = {"paths": paths, "weights": weights}
        if self.flow_attr_origin == "node":
            self._solution["_paths_internal"] = self._solution["paths"]
            self._solution["paths"] = self.G_internal.get_condensed_paths(self._solution["paths"])
        self.set_solved()
        # The solution is the union of the solutions of the component models (self._component_models)
        self.fd_model = None
        self.solve_statistics = {
            "component_split_num_components": len(components),
            "mfd_solve_time": time.perf_counter() - self.solve_time_start,
        }
        return True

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

        # Sources get level 0, nodes with in-neighbors only sources get level 1, and so on
        level = dict()
        max_level = 0
        for node in nx.topological_sort(self.G):
            if self.G.in_degree(node) == 0:
                level[node] = 0
            else:
                level[node] = max([level[n] for n in self.G.predecessors(node)]) + 1
                max_level = max(max_level, level[node])

        level_edges = [[] for _ in range(max_level)]

        # An edge (u,v) is at level i if level[u] <= i and level[v] >= i+1
        for u, v in self.G.edges():
            for i in range(level[u], level[v]):
                level_edges[i].append((u, v))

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

            subgraph_subpath_constraints = [c for c in self.subpath_constraints if all(n in subgraph.nodes() for n in c)]
            subgraph_edges_to_ignore = [e for e in self.edges_to_ignore if all(n in subgraph.nodes() for n in e)]
            
            subgraph_optimization_options = copy.deepcopy(self.optimization_options)
            subgraph_optimization_options["use_subgraph_scanning_lowerbound"] = False
            subgraph_optimization_options["lowerbound_k"] = current_lowerbound_k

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

        self.check_is_solved()

        # Number of paths
        return len(self._solution["paths"])

    def is_valid_solution(self) -> bool:
        if self._component_models is not None:
            return all(model.is_valid_solution() for model in self._component_models)
        return self.fd_model.is_valid_solution()
    
    def get_lowerbound_k(self):

        if self._lowerbound_k != None:
            return self._lowerbound_k
        
        stG = stdag.stDAG(self.G)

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

        # (with every edge ignored or of zero flow nothing must be covered; get_width would then return the width of
        # the whole graph, which is not a lower bound: a single witness of a subpath constraint can suffice)
        if all(e in edges_to_ignore for e in stG.edges()):
            self._positive_width = 0
        else:
            self._positive_width = stG.get_width(edges_to_ignore=edges_to_ignore)
        self._lowerbound_k = max(self._lowerbound_k, self._positive_width)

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

        if self.optimization_options.get("use_min_gen_set_lowerbound", MinFlowDecomp.use_min_gen_set_lowerbound):  
            mingenset_lowerbound = self._get_lowerbound_with_min_gen_set()
            if mingenset_lowerbound is not None:
                self._lowerbound_k = max(self._lowerbound_k, mingenset_lowerbound)

        if self.optimization_options.get("use_subgraph_scanning_lowerbound", MinFlowDecomp.use_subgraph_scanning_lowerbound):
            subgraph_scanning_lowerbound = self._get_lowerbound_with_subgraph_scanning()
            if subgraph_scanning_lowerbound is not None:
                self._lowerbound_k = max(self._lowerbound_k, subgraph_scanning_lowerbound)

        self._lowerbound_before_new_bounds = self._lowerbound_k

        # The split weights at k = w .. w + split_weights_max_extra: no candidate weight multiset, no decomposition
        # into k paths (see flowpaths/utils/splitweights.py)
        if self._split_weights_apply("use_split_weights_lowerbound", self.optimization_options.get(
                "use_split_weights_lowerbound", MinFlowDecomp.use_split_weights_lowerbound)):
            self._lowerbound_k = splitweights.mfd_lower_bound(self, self._lowerbound_k)

        # The mandatory-free antichain bound t + ceil(W/2) of a one-crossing cut with t edges (no ILP, see
        # flowpaths/utils/splitfreecover.py)
        if self._split_weights_apply("use_mandatory_free_lowerbound", self.optimization_options.get(
                "use_mandatory_free_lowerbound", MinFlowDecomp.use_mandatory_free_lowerbound)):
            self._lowerbound_k = splitfreecover.mfd_lower_bound(self, self._lowerbound_k)

        # The same bound at every one-crossing cut, with pairing exclusions at saturated cuts (hard instances, no ILP)
        if self._hard_mfd_applies("use_split_cut_scan_lowerbound", self.optimization_options.get(
                "use_split_cut_scan_lowerbound", MinFlowDecomp.use_split_cut_scan_lowerbound)):
            self._lowerbound_k = splitcutscan.mfd_lower_bound(self, self._lowerbound_k)

        return self._lowerbound_k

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
        # At minimum k even a zero-weight layer can be the sole witness of a requirement.
        if self.subpath_constraints and self.subpath_constraints_min_weight == 0:
            return solution
        non_zero_indices = [i for i, weight in enumerate(solution["weights"]) if weight > 0]
        if len(non_zero_indices) < len(solution["weights"]):
            utils.logger.warning(f"{__name__}: removed {len(solution['weights']) - len(non_zero_indices)} zero-weight paths from the solution of graph id = {utils.fpid(self.G)}")
        return {
            "paths": [solution["paths"][i] for i in non_zero_indices],
            "weights": [solution["weights"][i] for i in non_zero_indices],
        }

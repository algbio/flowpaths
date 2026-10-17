import networkx as nx
import flowpaths.stdag as stdag
import flowpaths.utils.graphutils as gu
import flowpaths.abstractpathmodeldag as pathmodel
import flowpaths.utils.safetyflowdecomp as sfd
import flowpaths.utils as utils
import flowpaths.nodeexpandeddigraph as nedg
from flowpaths.utils import subpathused
from flowpaths.utils import constrainedcovers
from flowpaths.utils import constraintgaps
from copy import deepcopy

class kPathCover(pathmodel.AbstractPathModelDAG):
    # The model supports the unitig contraction (see flowpaths/utils/contraction.py)
    supports_contraction = True
    # Solve by one minimum flow instead of the ILP when the subpath constraints are contiguous with full coverage
    # (see _min_flow_cover and flowpaths/utils/constrainedcovers.py)
    optimize_with_min_flow_cover = False

    def __init__(
        self,
        G: nx.DiGraph,
        k: int,
        cover_type: str = "edge",
        subpath_constraints: list = [],
        subpath_constraints_coverage: float = 1.0,
        subpath_constraints_coverage_length: float = None,
        subpath_constraints_used: float = 1.0,
        subpath_constraints_used_length: float = None,
        length_attr: str = None,
        elements_to_ignore: list = [],
        additional_starts: list = [],
        additional_ends: list = [],
        optimization_options: dict = {},
        solver_options: dict = {},
    ):
        """
        This class finds, if possible, `k` paths covering the edges of a directed acyclic graph (DAG) -- and generalizations of this problem, see the parameters below.

        Parameters
        ----------
        - `G : nx.DiGraph`
            
            The input directed acyclic graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html).

        - `k: int`
            
            The number of paths to decompose in.

        - `cover_type : str`, optional

            The elements of the graph to cover. Default is `"edge"`. Options:
            
            - `"edge"`: cover the edges of the graph. This is the default.
            - `"node"`: cover the nodes of the graph.

        - `subpath_constraints: list`, optional
            
            List of subpath constraints. Default is an empty list. 
            Each subpath constraint is a list of edges that must be covered by some solution path, according 
            to the `subpath_constraints_coverage` or `subpath_constraints_coverage_length` parameters (see below).

        - `subpath_constraints_coverage: float`, optional
            
            Coverage fraction of the subpath constraints that must be covered by some solution paths. 
            
            Defaults to `1.0`, meaning that 100% of the edges (or nodes, if `flow_attr_origin` is `"node"`) of 
            the constraint need to be covered by some solution path). 
            See [subpath constraints documentation](subpath-constraints.md#3-relaxing-the-constraint-coverage)

        - `subpath_constraints_coverage_length: float`, optional
            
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

        - `length_attr: str`, optional
            
            The attribute name from where to get the edge lengths (or node length, if `flow_attr_origin` is `"node"`). Defaults to `None`.
            
            - If set, then the subpath lengths (above) are in terms of the edge/node lengths specified in the `length_attr` field of each edge/node.
            - If set, and an edge/node has a missing edge length, then it gets length 1.

        - `elements_to_ignore: list`, optional

            List of edges (or nodes, if `flow_attr_origin` is `"node"`) to ignore when adding constrains on flow explanation by the weighted paths. 
            Default is an empty list. See [ignoring edges documentation](ignoring-edges.md)

        - `additional_starts: list`, optional
            
            List of additional start nodes of the paths. Default is an empty list. See [additional start/end nodes documentation](additional-start-end-nodes.md).

        - `additional_ends: list`, optional
            
            List of additional end nodes of the paths. Default is an empty list. See [additional start/end nodes documentation](additional-start-end-nodes.md).

        - `optimization_options : dict`, optional
            
            Dictionary with the optimization options. Default is `None`. See [optimization options documentation](solver-options-optimizations.md).

        - `solver_options : dict`, optional
            
            Dictionary with the solver options. Default is `None`. See [solver options documentation](solver-options-optimizations.md).

        """

        # Handling node-weighted graphs
        self.cover_type = cover_type
        if self.cover_type == "node":
            if G.number_of_nodes() == 0:
                utils.logger.error(f"{__name__}: The input graph G has no nodes. Please provide a graph with at least one node.")
                raise ValueError(f"The input graph G has no nodes. Please provide a graph with at least one node.")
            # NodeExpandedDiGraph needs to have flow_attr on edges, otherwise it will add the edges to edges_to_ignore
            G_with_flow_attr = deepcopy(G)
            node_flow_attr = str(id(G_with_flow_attr)) + "_flow_attr"
            for node in G_with_flow_attr.nodes():
                G_with_flow_attr.nodes[node][node_flow_attr] = 0 # any dummy value
            # (the node lengths, for subpath_constraints_coverage_length and subpath_constraints_used_length: E61)
            self.G_internal = nedg.NodeExpandedDiGraph(G_with_flow_attr, node_flow_attr=node_flow_attr, node_length_attr=length_attr)
            subpath_constraints_internal = self.G_internal.get_expanded_subpath_constraints(subpath_constraints)
            
            edges_to_ignore_internal = self.G_internal.edges_to_ignore
            if not all(isinstance(node, str) for node in elements_to_ignore):
                utils.logger.error(f"elements_to_ignore must be a list of nodes, i.e. strings, not {elements_to_ignore}")
                raise ValueError(f"elements_to_ignore must be a list of nodes, i.e. strings, not {elements_to_ignore}")
            edges_to_ignore_internal += [self.G_internal.get_expanded_edge(node) for node in elements_to_ignore]
            edges_to_ignore_internal = list(set(edges_to_ignore_internal))
            
            additional_starts_internal = self.G_internal.get_expanded_additional_starts(additional_starts)
            additional_ends_internal = self.G_internal.get_expanded_additional_ends(additional_ends)
        elif self.cover_type == "edge":
            if G.number_of_edges() == 0:
                utils.logger.error(f"{__name__}: The input graph G has no edges. Please provide a graph with at least one edge.")
                raise ValueError(f"The input graph G has no edges. Please provide a graph with at least one edge.")
            self.G_internal = G
            subpath_constraints_internal = subpath_constraints
            
            if not all(isinstance(edge, tuple) and len(edge) == 2 for edge in elements_to_ignore):
                utils.logger.error(f"elements_to_ignore must be a list of edges, i.e. tuples of nodes, not {elements_to_ignore}")
                raise ValueError(f"elements_to_ignore must be a list of edges, i.e. tuples of nodes, not {elements_to_ignore}")
            edges_to_ignore_internal = elements_to_ignore

            additional_starts_internal = additional_starts
            additional_ends_internal = additional_ends
        else:
            utils.logger.error(f"cover_type must be either 'node' or 'edge', not {self.cover_type}")
            raise ValueError(f"cover_type must be either 'node' or 'edge', not {self.cover_type}")

        self.G = stdag.stDAG(self.G_internal, additional_starts=additional_starts_internal, additional_ends=additional_ends_internal)
        self.subpath_constraints = subpath_constraints_internal
        self.edges_to_ignore = self.G.source_sink_edges.union(edges_to_ignore_internal)

        self.k = k
        self.subpath_constraints_coverage = subpath_constraints_coverage
        self.subpath_constraints_coverage_length = subpath_constraints_coverage_length
        self.length_attr = length_attr
        # Partially used subpath constraints (see flowpaths/utils/subpathused.py): some may be left out, so they are not
        # covered by themselves, and the minimum flow cover does not apply
        self.subpath_constraints_used = subpath_constraints_used
        self.subpath_constraints_used_length = subpath_constraints_used_length
        self._constraints_relaxed = subpathused.relaxed_for(
            self.G, self.subpath_constraints, length_attr, subpath_constraints_used, subpath_constraints_used_length, __name__)

        self._solution = None
        self._lowerbound_k = None
        
        self.solve_statistics = {}
        self.optimization_options = optimization_options.copy() if optimization_options else {}
        self.optimization_options["trusted_edges_for_safety"] = set(e for e in self.G.edges() if e not in self.edges_to_ignore)

        # The gaps of the subpath constraints with a unique bridge are filled (optimize_with_constraint_gap_filling,
        # flowpaths/utils/constraintgaps.py) before the minimum flow cover, which needs contiguous constraints (the parent
        # class fills them otherwise; here they are already filled)
        if self.optimization_options.get("optimize_with_constraint_gap_filling", False) \
                and subpathused.full_coverage(self.G, self.subpath_constraints, self.subpath_constraints_coverage, self.subpath_constraints_coverage_length, self.length_attr) \
                and not self._constraints_relaxed and constraintgaps.has_gaps(self.subpath_constraints):
            self.subpath_constraints, gap_stats = constraintgaps.fill_unique_gaps(self.G, self.subpath_constraints)
            self._constraint_gap_filling_stats_kpc = gap_stats
        else:
            self._constraint_gap_filling_stats_kpc = None

        # The minimum flow instead of the ILP (optimize_with_min_flow_cover): if the cover has at most k paths, it is
        # passed to the parent class as an external solution; otherwise the model is infeasible
        self._min_flow_cover = None
        if self.optimization_options.get("optimize_with_min_flow_cover", kPathCover.optimize_with_min_flow_cover) \
                and self.optimization_options.get("external_solution_paths", None) is None:
            # (MinPathCover passes the cover computed by its first kPathCover model with the internal option
            # "min_flow_cover", so that it is not computed twice)
            self._min_flow_cover = self.optimization_options.get("min_flow_cover", None) or self._compute_min_flow_cover()
            if self._min_flow_cover is not None and self._min_flow_cover[0] <= self.k:
                self.optimization_options["external_solution_paths"] = self._pad_cover(self._min_flow_cover[1], self.k)
        self.optimization_options.pop("min_flow_cover", None)

        # Call the constructor of the parent class AbstractPathModelDAG
        super().__init__(
            G=self.G, 
            k=self.k,
            subpath_constraints=self.subpath_constraints, 
            subpath_constraints_coverage=self.subpath_constraints_coverage, 
            subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
            subpath_constraints_used=subpath_constraints_used,
            subpath_constraints_used_length=subpath_constraints_used_length,
            length_attr=self.length_attr, 
            optimization_options=self.optimization_options,
            solver_options=solver_options,
            solve_statistics=self.solve_statistics,
        )

        if self._constraint_gap_filling_stats_kpc is not None:
            self.solve_statistics["optimizations_applied"].add("optimize_with_constraint_gap_filling")
            for key in ("gaps", "gaps_filled", "constraints_contiguous", "time"):
                self.solve_statistics[f"constraint_gap_filling_{key}"] = self._constraint_gap_filling_stats_kpc[key]

        if self._min_flow_cover is not None:
            # No ILP: the status of the minimum flow stands in for the solver's
            self.solver = _MinFlowCoverStatus(self._min_flow_cover[0] <= self.k, self.solver_options)
            self.solve_statistics["min_flow_cover_size"] = self._min_flow_cover[0]
            self.solve_statistics["min_flow_cover_time"] = self._min_flow_cover[2]
            self.solve_statistics["graph_width"] = self.G.get_width()
        elif self.external_solution_paths is None:
            # This method is called from the super class AbstractPathModelDAG
            self.create_solver_and_paths()

            # This method is called from the current class to encode the path cover
            self._encode_path_cover()

        utils.logger.info(f"{__name__}: initialized with graph id = {utils.fpid(G)}, k = {self.k}")

    def _used_constraints_positive_edges(self):
        # Partially used constraints (flowpaths/utils/subpathused.py): every edge that is not ignored is covered by a
        # path (the paths have no weights)
        return {e for e in self.G.edges() if e not in self.edges_to_ignore}

    def _compute_min_flow_cover(self):
        """
        A minimum cover of the edges to cover (all edges of the stDAG except the ignored ones and the source/sink edges)
        by s-t paths containing every subpath constraint, by one minimum flow (`constrainedcovers.edge_min_cover`, no
        ILP; minimum path cover with subpath constraints without merging the constraints). It applies when the
        constraints are contiguous (each a path of edges) and must be covered entirely (coverage 1); with gapped
        constraints the problem is NP-hard, and the ILP is used. Returns `(size, paths, time)` (paths as lists of nodes
        without the source and sink of the stDAG), or `None` if it does not apply.
        """
        import time
        full_coverage = subpathused.full_coverage(self.G, self.subpath_constraints, self.subpath_constraints_coverage, self.subpath_constraints_coverage_length, self.length_attr)
        if not full_coverage or not all(constrainedcovers.is_contiguous_edge_path(R) for R in self.subpath_constraints):
            return None
        # (partially used constraints: NP-hard in general, the ILP is used)
        if self._constraints_relaxed:
            return None
        start = time.perf_counter()
        G = self.G
        required = [e for e in G.edges() if e not in self.edges_to_ignore]
        try:
            size, paths = constrainedcovers.edge_min_cover(G, required, self.subpath_constraints)
        except ValueError as e:
            utils.logger.info(f"{__name__}: minimum flow cover not used: {e}")
            return None
        if size is None:
            return None
        node_paths = [[u for (u, _) in P][1:] for P in paths]
        return size, node_paths, time.perf_counter() - start

    def _pad_cover(self, paths: list, k: int) -> list:
        """The paths of a cover, repeated cyclically up to k paths (a cover with fewer paths is also one with k)."""
        if len(paths) == 0:
            G = self.G
            path = nx.shortest_path(G, G.source, G.sink)
            paths = [path[1:-1]]
        return [list(paths[i % len(paths)]) for i in range(k)]

    def solve(self) -> bool:
        """Solves the model. Returns `True` if a cover with k paths was found (see `is_solved()`)."""
        if self._min_flow_cover is not None and self._min_flow_cover[0] > self.k:
            utils.logger.info(f"{__name__}: no cover with {self.k} paths (the minimum cover has {self._min_flow_cover[0]})")
            self._is_solved = False
            return False
        return super().solve()

    def _encode_path_cover(self):
        
        # The edges of the subpath constraints are covered by the constraints themselves when these must be covered
        # entirely (E45: this set used to hold pairs of consecutive edges, so it never matched an edge, and the cover
        # rows of these edges were always added; they are redundant, so this changed no solution)
        subpath_constraint_edges = set()
        # (not if some constraints may be left out, see flowpaths/utils/subpathused.py)
        if subpathused.constraints_hold_entirely(self):
            for subpath_constraint in self.subpath_constraints:
                subpath_constraint_edges.update(tuple(edge) for edge in subpath_constraint)

        # The edges of the model graph self.G_model (see _contract_graph()) that stand for some edge that must be covered
        for u, v in self.G_model.edges():
            if all(
                (edge in self.edges_to_ignore) or (edge in subpath_constraint_edges)
                for edge in self.contraction.get_terms((u, v))
            ):
                continue
            
            # We require that  self.edge_vars[(u, v, i)] is 1 for at least one i
            self.solver.add_constraint(
                self.solver.quicksum(
                    self.edge_vars[(u, v, i)]
                    for i in range(self.k)
                ) >= 1,
                name=f"cover_u={u}_v={v}",
            )

    def get_solution(self):
        """
        Retrieves the solution for the k-path cover problem.

        Returns
        -------
        - `solution: dict`
        
            A dictionary containing the solution paths, under key `"paths"`.

        Raises
        ------
        - `exception` If model is not solved.
        """

        if self._solution is None:
            self.check_is_solved()
            
            if self.cover_type == "edge":
                self._solution = {
                    "paths": self.get_solution_paths(),
                }
            elif self.cover_type == "node":
                self._solution = {
                    "_paths_internal": self.get_solution_paths(),
                    "paths": self.G_internal.get_condensed_paths(self.get_solution_paths()),
                }
            
        return self._solution

    def is_valid_solution(self):
        """
        Checks if the solution is valid, meaning it covers all required edges.

        Raises
        ------
        - ValueError: If the solution is not available (i.e., self.solution is None).

        Returns
        -------
        - bool: True if the solution is valid, False otherwise.

        Notes
        -------
        - get_solution() must be called before this method.
        """

        if self._solution is None:
            utils.logger.error(f"{__name__}: Solution is not available. Call get_solution() first.")
            raise ValueError("Solution is not available. Call get_solution() first.")

        solution_paths = self._solution.get("_paths_internal", self._solution["paths"])
        solution_paths_of_edges = [
            [(path[i], path[i + 1]) for i in range(len(path) - 1)]
            for path in solution_paths
        ]

        covered_by_paths = {(u, v): 0 for (u, v) in self.G.edges()}
        for path in solution_paths_of_edges:
            for e in path:
                if e in covered_by_paths:
                    covered_by_paths[e] += 1

        for u, v in self.G.edges():
            if (u,v) not in self.edges_to_ignore:
                if covered_by_paths[(u, v)] == 0: 
                    return False

        # The subpath constraints (all, or enough of them with partially used constraints); the paths have no weights
        if self.num_input_subpath_constraints > 0 and not self._subpath_constraints_satisfied_by_edges(
                [set(path) for path in solution_paths_of_edges], [1] * len(solution_paths_of_edges), int):
            return False

        return True
    
    def get_objective_value(self):
        
        """The number k of paths (walks) of the model (its objective is feasibility)."""
        self.check_is_solved()

        return self.k
    
    def get_lowerbound_k(self):

        """A lower bound on the number of paths (walks) of every solution (e.g. the width of the edges that must be
        covered), computed once and cached. `NumPathsOptimization` starts its loop over k from it.
        """
        if self._lowerbound_k is None:
            self._lowerbound_k = self.G.get_width(edges_to_ignore=self.edges_to_ignore)
        
        return self._lowerbound_k


class _MinFlowCoverStatus:
    """Stands in for the `solver` attribute of a `kPathCover` solved by a minimum flow (`optimize_with_min_flow_cover`),
    so that `model.solver.get_model_status()` works as for the ILP."""

    def __init__(self, feasible: bool, solver_options: dict):
        self.feasible = feasible
        self.external_solver = (solver_options or {}).get("external_solver", "highs")

    def get_model_status(self, raw=False):
        return "kOptimal" if self.feasible else "kInfeasible"

    def has_feasible_solution(self) -> bool:
        return self.feasible

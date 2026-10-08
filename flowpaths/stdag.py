import networkx as nx
from flowpaths.utils import graphutils
import flowpaths.utils as utils
from flowpaths.abstractsourcesinkgraph import AbstractSourceSinkGraph
from typing import Optional


class stDAG(AbstractSourceSinkGraph):
    """Augmented DAG with global source/sink.

    This class derives from [`AbstractSourceSinkGraph`](abstractsourcesinkgraph.md), which centralises the creation of a
    unique global source and sink and the shared flow utility helpers. Only DAG specific
    validation (acyclicity) and derived DAG-only structures (topological orders and
    reachability caches) remain here.

    """
    def __init__(
        self,
        base_graph: nx.DiGraph,
        additional_starts: Optional[list] = None,
        additional_ends: Optional[list] = None,
    ):
        """
        - `base_graph : nx.DiGraph`: the input DAG; its nodes must be strings.
        - `additional_starts : list`, optional: nodes of `base_graph` where paths may also start; the global source is
          linked to them (besides the sources). Default `None`.
        - `additional_ends : list`, optional: nodes of `base_graph` where paths may also end; they are linked to the
          global sink (besides the sinks). Default `None`.

        Raises `ValueError` if `base_graph` has a cycle, a node that is not a string, or an additional start or end
        that is not one of its nodes.
        """
        super().__init__(
            base_graph=base_graph,
            additional_starts=additional_starts,
            additional_ends=additional_ends,
        )

    def _pre_build_validate(self):
        """
        Checks that `base_graph` is acyclic.

        Raises
        ----------
        - ValueError: If the base graph is not a directed acyclic graph (DAG).
        """

        if not nx.is_directed_acyclic_graph(self.base_graph):
            utils.logger.error(f"{__name__}: The base graph must be a directed acyclic graph.")
            raise ValueError("The base graph must be a directed acyclic graph.")

    def _post_build(self):
        self.width = None
        self._flow_width_cache = dict()
        self.topological_order = list(nx.topological_sort(self))
        self.topological_order_rev = list(reversed(self.topological_order))
        self._reachable_nodes_from = None
        self._reachable_edges_from = None
        self._nodes_reaching = None
        self._reachable_edges_rev_from = None
        self._level_cuts = None

    @property
    def reachable_nodes_from(self):

        if self._reachable_nodes_from is None:
            # Initialize by traversing the nodes in reverse topological order.
            self._reachable_nodes_from = {node:{node} for node in self.nodes()}
            for node in self.topological_order_rev:
                for v in self.successors(node):
                    self._reachable_nodes_from[node] |= self._reachable_nodes_from[v]
        
        return self._reachable_nodes_from
    
    @property
    def reachable_edges_from(self):
        
        if self._reachable_edges_from is None:
            # Initialize by traversing the nodes in reverse topological order.
            self._reachable_edges_from = {node:set() for node in self.nodes()}
            for node in self.topological_order_rev:
                for v in self.successors(node):
                    self._reachable_edges_from[node] |= self._reachable_edges_from[v]
                    self._reachable_edges_from[node] |= {(node, v)}
        
        return self._reachable_edges_from

    @property
    def nodes_reaching(self):

        if self._nodes_reaching is None:
            # Initialize by traversing the nodes in topological order.
            self._nodes_reaching = {node:{node} for node in self.nodes()}
            for node in self.topological_order:
                for v in self.predecessors(node):
                    self._nodes_reaching[node] |= self._nodes_reaching[v]

        return self._nodes_reaching

    @property
    def reachable_edges_rev_from(self):

        if self._reachable_edges_rev_from is None:
            # Initialize by traversing the nodes in topological order.
            self._reachable_edges_rev_from = {node:set() for node in self.nodes()}
            for node in self.topological_order:
                for v in self.predecessors(node):
                    self._reachable_edges_rev_from[node] |= self._reachable_edges_rev_from[v]
                    self._reachable_edges_rev_from[node] |= {(v, node)}

        return self._reachable_edges_rev_from

    def get_level_cuts(self) -> list:
        """
        Returns the *level cuts* of the stDAG: the list `cuts`, where `cuts[i]` is the list of the edges `(u, v)` with
        `level(u) <= i < level(v)`, for `i = 0, ..., level(sink) - 1`. Here `level(v)` is the number of edges of a longest
        path from the global source to `v` (the global source has level 0).

        **Every source-to-sink path crosses every level cut exactly once.** The levels strictly increase along a path
        (every edge `(u, v)` has `level(u) < level(v)`), so a path from level 0 to level `level(sink)` has exactly one
        edge going from a level `<= i` to a level `> i`. The same holds for every set `A` of nodes closed under
        predecessors (here `A = {v : level(v) <= i}`), with the cut made of the edges leaving `A`.

        Since `level_stDAG(v) = level_G(v) + 1` for the nodes of the base graph (the global source is linked only to
        the sources of the base graph and to additional starts, which have in-neighbours of level `>= 1` if they are not
        sources), the cuts `1, ..., level(sink) - 2` restricted to the edges of the base graph are the level cuts of the base
        graph used by MinGenSet's partition constraints (see `MinFlowDecomp._get_partition_constraints_for_min_gen_set`).
        Besides MinGenSet, they are used by the weight-determining cuts (`optimize_with_exact_cut_weights`, see
        `flowpaths/utils/safetycuts.py`).

        The result is computed once and cached (the graph is not modified after its construction).
        """
        if self._level_cuts is None:
            level = dict()
            for node in self.topological_order:
                level[node] = max((level[u] + 1 for u in self.predecessors(node)), default=0)
            max_level = max(level.values(), default=0)
            cuts = [[] for _ in range(max_level)]
            for u, v in self.edges():
                for i in range(level[u], level[v]):
                    cuts[i].append((u, v))
            self._level_cuts = cuts
        return self._level_cuts

    def get_width(
        self,
        edges_to_ignore: list = None,
        subpath_constraints: list = None,
        subpath_constraints_coverage: float = 1.0,
        subpath_constraints_coverage_length: float = None,
        length_attr: str = None,
        solver_options: dict = None,
        on_timeout: str = "raise",
        subpath_constraints_used: float = 1.0,
        subpath_constraints_used_length: float = None,
    ) -> int:
        """
        Calculate and return the width of the graph.
        The width is computed as the minimum number of paths needed to cover all the edges of the graph, 
        except those in the `edges_to_ignore` list. 
        
        If the width has already been computed and `edges_to_ignore` is empty,
        the stored value is returned.

        Returns
        ----------
        - int: The width of the graph.

        With `subpath_constraints`, the width is the minimum number of paths covering the edges and satisfying the constraints
        (computed with [`MinPathCover`](minimum-path-cover.md): by one minimum flow if the constraints are contiguous
        with full coverage, otherwise by its ILPs within the time limit of `solver_options`). With
        `subpath_constraints_used` / `subpath_constraints_used_length` < 1, only that fraction of them must be used (see
        flowpaths/utils/subpathused.py).
        If this does not finish within the time limit:

        - with `on_timeout="raise"` (the default), a `ValueError` is raised;
        - with `on_timeout="lower_bound"` (used by `get_lowerbound_k()` of kMinPathError, e.g. in NumPathsOptimization),
          a lower bound on the constrained width is returned: the larger of the width without the constraints and the k
          of the last iteration of MinPathCover (all smaller k were proven infeasible), with a warning (E57);
        - with `on_timeout="fallback"` (used by the models when `k=None`), the number of paths of the best cover found
          (the incumbent of the solver, an upper bound on the constrained width) is returned, or, if there is none, the
          width without the constraints (a lower bound: then a model with this k may be infeasible), with a warning.
          How the value was obtained is stored in `self.constrained_width_statistics`.
        """

        if subpath_constraints is not None:
            # When constraints are provided, width is the constrained minimum path cover size.
            from flowpaths.minpathcover import MinPathCover

            edges_to_ignore_list = [
                edge
                for edge in set(edges_to_ignore or [])
                if isinstance(edge, tuple) and len(edge) == 2 and self.base_graph.has_edge(edge[0], edge[1])
            ]

            mpc_model = MinPathCover(
                G=self.base_graph,
                cover_type="edge",
                subpath_constraints=subpath_constraints,
                subpath_constraints_coverage=subpath_constraints_coverage,
                subpath_constraints_coverage_length=subpath_constraints_coverage_length,
                subpath_constraints_used=subpath_constraints_used,
                subpath_constraints_used_length=subpath_constraints_used_length,
                length_attr=length_attr,
                elements_to_ignore=edges_to_ignore_list,
                additional_starts=list(self.additional_starts),
                additional_ends=list(self.additional_ends),
                # (one minimum flow instead of the ILPs, when the constraints are contiguous with full coverage)
                optimization_options={"optimize_with_min_flow_cover": True},
                solver_options=solver_options or {},
            )
            mpc_model.solve()
            if not mpc_model.is_solved():
                if on_timeout == "lower_bound":
                    # E57: a lower bound, never an upper bound (the incumbent cover is not used)
                    width = self.get_width(edges_to_ignore=edges_to_ignore)
                    proven = mpc_model.get_proven_lowerbound_k()
                    value = max(width, proven if proven is not None else 0)
                    utils.logger.warning(
                        f"{__name__}: MinPathCover did not find the constrained width (time limit reached, or infeasible "
                        f"constraints); using the lower bound {value} (width without the constraints {width}, last k of MinPathCover {proven}).")
                    self.constrained_width_statistics = {"constrained_width_status": "lower_bound", "constrained_width_value": value}
                    return value
                if on_timeout != "fallback":
                    utils.logger.error(f"{__name__}: Could not compute constrained width with MinPathCover.")
                    raise ValueError("Could not compute constrained width with MinPathCover.")
                # E27: the best cover found, or the width without the constraints
                incumbent_k = mpc_model.get_incumbent_k()
                width = self.get_width(edges_to_ignore=edges_to_ignore)
                if incumbent_k is not None:
                    # The width without the constraints is a lower bound: if the cover found has this size, it is optimal
                    status = "optimal" if incumbent_k <= width else "incumbent"
                    if status == "incumbent":
                        utils.logger.warning(
                            f"{__name__}: MinPathCover did not finish within the time limit; using the number of paths of the best "
                            f"cover found, {incumbent_k} (an upper bound on the constrained width).")
                    self.constrained_width_statistics = {"constrained_width_status": status, "constrained_width_value": incumbent_k}
                    return incumbent_k
                utils.logger.warning(
                    f"{__name__}: MinPathCover did not find the constrained width (time limit reached, or infeasible constraints), and found no cover; using the width "
                    f"without the constraints, {width} (a lower bound: the model may be infeasible with this number of paths).")
                self.constrained_width_statistics = {"constrained_width_status": "unconstrained_fallback", "constrained_width_value": width}
                return width
            self.constrained_width_statistics = {"constrained_width_status": "optimal", "constrained_width_value": mpc_model.get_objective_value()}
            return mpc_model.get_objective_value()

        if self.width is not None and (edges_to_ignore is None or len(edges_to_ignore) == 0):
            return self.width
        
        edges_to_ignore_set = set(edges_to_ignore or [])
        # The widths with ignored edges are stored too (e.g. the auto mode and MinFlowDecomp compute the same one)
        memo = self.__dict__.setdefault("_width_memo", {})
        memo_key = frozenset(edges_to_ignore_set)
        if memo_key in memo:
            return memo[memo_key]

        # The minimum number of source-sink paths covering the edges that are not ignored (= the maximum antichain of these
        # edges): one minimum flow, by a greedy cover and augmenting paths (graphutils.dag_min_path_cover_of_edges; the
        # network simplex of compute_max_edge_antichain took ~0.5 s per call on long graphs with thousands of edges)
        required = [e for e in self.edges() if e not in edges_to_ignore_set]
        # (no edge to cover: compute_max_edge_antichain treats an empty weight function as the default weights; kept)
        width = graphutils.dag_min_path_cover_of_edges(self, self.source, self.sink, required) if required else None
        if width is None:
            weight_function = {e: 1 for e in self.edges() if e not in edges_to_ignore_set}
            width = self.compute_max_edge_antichain(get_antichain=False, weight_function=weight_function)
        if (edges_to_ignore is None or len(edges_to_ignore) == 0):
            self.width = width
        memo[memo_key] = width

        return width

    def get_flow_width(self, flow_attr: str, edges_to_ignore: list = None) -> int:
        """
        Calculate, store, and return the [flow-width](https://arxiv.org/abs/2409.20278) of the graph.
        The flow-width is the minimum number of source-to-sink paths such that

        - every edge with a positive flow value (given as `flow_attr` in the edge data) is covered by at least one path, and
        - every edge is covered by at most as many paths as its flow value (so edges with flow value 0 are not used).

        The edges in `edges_to_ignore`, the edges without `flow_attr`, and the edges from the global source
        and to the global sink are not constrained: they need not be covered, and any number of paths can use them.

        For integer flow values, the flow-width is a lower bound on the number of paths of any flow decomposition
        with integer weights, and it is at least the width of the edges with positive flow value
        (see Lemma 14 in the above paper). This does not hold for decompositions with non-integer weights.

        The value is stored for every pair of `flow_attr` and `edges_to_ignore`, and returned if already computed.

        Returns
        ----------
        - int: The flow-width of the graph, or `None` if there are no such paths (for example, if the flow is not conserved).
        """

        edges_to_ignore_set = frozenset(edges_to_ignore or [])
        cache_key = (flow_attr, edges_to_ignore_set)
        if cache_key in self._flow_width_cache:
            return self._flow_width_cache[cache_key]

        G_nx = nx.DiGraph()

        G_nx.add_nodes_from(self.nodes())

        for u, v, data in self.edges(data=True):
            # the cost of each path is 1
            cost = 1 if u == self.source else 0

            if u == self.source or v == self.sink or (u, v) in edges_to_ignore_set or flow_attr not in data:
                # unconstrained edge
                edge_demand = 0
                edge_capacity = float('inf')
            else:
                # the edge must be covered if it has positive flow, and it can be used at most flow value times
                edge_demand = int(data[flow_attr] > 0)
                edge_capacity = data[flow_attr]

            # adding the edge
            G_nx.add_edge(u, v, l=edge_demand, u=edge_capacity, c=cost)

        minFlowCost, _ = graphutils.min_cost_flow(G_nx, self.source, self.sink)
        if minFlowCost is not None:
            # the cost is a float when the flow values are floats (e.g., as read from files)
            minFlowCost = int(round(minFlowCost))

        self._flow_width_cache[cache_key] = minFlowCost

        return minFlowCost

    def compute_max_edge_antichain(self, get_antichain=False, weight_function=None):
        """
        Computes the maximum edge antichain in a directed graph.

        Parameters
        ----------
        - get_antichain (bool): If True, the function also returns the antichain along with its cost. Default is False.
        - weight_function (dict): A dictionary where keys are edges (tuples) and values are weights.
                If None, weights 1 are used for original graph edges, and weights 0 are used for global source / global sink edges.
                If given, the antichain weight is computed as the sum of the weights of the edges in the antichain,
                where edges that have some missing weight again get weight 0.
                Default is None.

        Returns
        ----------
        - If get_antichain is False, returns the size of maximum edge antichain.
        - If get_antichain is True, returns a tuple containing the
                size of maximum edge antichain and the antichain.
        """

        G_nx = nx.DiGraph()
        demand = dict()

        G_nx.add_nodes_from(self.nodes())

        for u, v in self.edges():
            # the cost of each path is 1
            cost = 1 if u == self.source else 0

            edge_demand = int(u != self.source and v != self.sink)
            if weight_function:
                edge_demand = weight_function.get((u, v), 0)

            demand[(u, v)] = edge_demand
            # adding the edge
            G_nx.add_edge(u, v, l=demand[(u, v)], u=graphutils.bigNumber, c=cost)

        minFlowCost, minFlow = graphutils.min_cost_flow(G_nx, self.source, self.sink)

        # def DFS_find_reachable_from_source(u, visited):
        #     if visited[u] != 0:
        #         return
        #     assert u != self.sink
        #     visited[u] = 1
        #     for v in self.successors(u):
        #         if minFlow[u][v] > demand[(u, v)]:
        #             if visited[v] == 0:
        #                 DFS_find_reachable_from_source(v, visited)
        #     for v in self.predecessors(u):
        #         if visited[v] == 0:
        #             DFS_find_reachable_from_source(v, visited)
        
        # The following code was created by Claude 3.7 Sonnet to avoid recursion and uses a stack instead.
        def DFS_find_reachable_from_source(start_node, visited):
            stack = [start_node]
            
            while stack:
                u = stack.pop()
                if visited[u] != 0:
                    continue
                    
                assert u != self.sink
                visited[u] = 1
                
                for v in self.successors(u):
                    if minFlow[u][v] > demand[(u, v)] and visited[v] == 0:
                        stack.append(v)
                        
                for v in self.predecessors(u):
                    if visited[v] == 0:
                        stack.append(v)

        # def DFS_find_saturating(u, visited):
        #     if visited[u] != 1:
        #         return
        #     visited[u] = 2
        #     for v in self.successors(u):
        #         if minFlow[u][v] > demand[(u, v)]:
        #             DFS_find_saturating(v, visited)
        #         elif (
        #             minFlow[u][v] == demand[(u, v)]
        #             and demand[(u, v)] >= 1
        #             and visited[v] == 0
        #         ):
        #             antichain.append((u, v))
        #     for v in self.predecessors(u):
        #         DFS_find_saturating(v, visited)

        # The following code was created by Claude 3.7 Sonnet to avoid recursion and uses a stack instead.
        def DFS_find_saturating(start_node, visited):
            stack = [start_node]
            
            while stack:
                u = stack.pop()
                
                if visited[u] != 1:
                    continue
                    
                visited[u] = 2
                
                # Process successors
                for v in self.successors(u):
                    if minFlow[u][v] > demand[(u, v)]:
                        if visited[v] == 1:  # Only visit nodes marked as reachable (1)
                            stack.append(v)
                    elif (minFlow[u][v] == demand[(u, v)] 
                        and demand[(u, v)] >= 1 
                        and visited[v] == 0):
                        antichain.append((u, v))
                
                # Process predecessors
                for v in self.predecessors(u):
                    if visited[v] == 1:  # Only visit nodes marked as reachable (1)
                        stack.append(v)

        if get_antichain:
            antichain = []
            visited = {node: 0 for node in self.nodes()}
            DFS_find_reachable_from_source(self.source, visited)
            DFS_find_saturating(self.source, visited)
            if weight_function:
                assert minFlowCost == sum(
                    map(lambda edge: weight_function[edge], antichain)
                )
            else:
                assert minFlowCost == len(antichain)
            return minFlowCost, antichain

        return minFlowCost

    def decompose_using_max_bottleneck(self, flow_attr: str):
        """
        Decomposes the flow greedily into paths using the maximum bottleneck algorithm.
        This method iteratively finds the path with the maximum bottleneck capacity
        in the graph and decomposes the flow along that path. The process continues
        until no more paths can be found.

        !!! note "Note"
            The decomposition path do not contain the global source nor sink.

        Returns
        ----------
        - tuple: A tuple containing two lists:
            - paths (list of lists): A list of paths, where each path is represented
                as a list of nodes.
            - weights (list): A list of weights (bottleneck capacities) corresponding to each path.
        """

        paths = list()
        weights = list()

        temp_G = nx.DiGraph()
        temp_G.add_nodes_from(self.nodes())
        temp_G.add_edges_from(self.edges(data=True))
        temp_G.remove_nodes_from([self.source, self.sink])

        while True:
            bottleneck, path = graphutils.max_bottleneck_path(temp_G, flow_attr)
            if path is None:
                break

            for i in range(len(path) - 1):
                temp_G[path[i]][path[i + 1]][flow_attr] -= bottleneck

            paths.append(path)
            weights.append(bottleneck)

        return (paths, weights)

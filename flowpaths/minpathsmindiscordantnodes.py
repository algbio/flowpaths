import networkx as nx
from copy import deepcopy
import time
import numbers
from types import SimpleNamespace

import flowpaths.kmindiscordantnodes as kmindiscordantnodes
import flowpaths.minpathcover as minpathcover
import flowpaths.nodeexpandeddigraph as nedg
import flowpaths.numpathsoptimization as numpathsoptimization
import flowpaths.utils as utils


class MinPathsMinDiscordantNodes(numpathsoptimization.NumPathsOptimization):
    """
    Minimize the number of paths for k-MinDiscordantNodes on DAG-like inputs.

    The class wraps :class:`NumPathsOptimization` with:
    - ``model_type`` fixed to ``kMinDiscordantNodes``
    - ``stop_on_delta_abs`` fixed to ``0``

    This means the search over ``k`` stops at the first plateau, i.e. when the
    objective no longer improves in absolute value.

    Multi-component behavior
    ------------------------
    If ``G`` has multiple weakly connected components, this class solves one
    component-local instance per component and merges the solutions.
    Constraints and optional start/end nodes are filtered per component.
    A single global ``time_limit`` is enforced across all component solves.
    """

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        weight_type: type = float,
        discordance_tolerance: float = 0.1,
        subsequence_constraints: list = None,
        additional_starts: list = None,
        additional_ends: list = None,
        optimization_options: dict = None,
        solver_options: dict = None,
        round_flow_values_to_int: bool = True,
        flow_values_divisor: float = 1,
        min_num_paths: int = None,
        max_num_paths: int = 2**64,
        time_limit: float = float("inf"),
        lexicographic: bool = True,
    ):
        """
        Build a MinPathsMinDiscordantNodes optimizer.

        Parameters
        ----------
        G : nx.DiGraph
            Input graph.
        flow_attr : str
            Node/edge attribute name used by the wrapped discordance model.
        weight_type : type, default=float
            Type for path weights (typically ``int`` or ``float``).
        discordance_tolerance : float, default=0.1
            Relative tolerance used when deciding if a node is discordant.
        subsequence_constraints : list, optional
            List of node sequences that must be covered. In multi-component
            mode, each sequence must lie entirely inside one component.
        additional_starts : list, optional
            Optional allowed start nodes. Filtered per component in
            multi-component mode.
        additional_ends : list, optional
            Optional allowed end nodes. Filtered per component in
            multi-component mode.
        optimization_options : dict, optional
            Options forwarded to underlying models.
        solver_options : dict, optional
            Solver backend options (HiGHS/Gurobi wrapper options).
        round_flow_values_to_int : bool, default=True
            Round the (divided) flow values to the nearest integer before
            solving (e.g. read counts given as floats).
        flow_values_divisor : float, default=1
            Divides node/edge flow values before solving. Division happens
            before optional rounding.
        min_num_paths : int, optional
            Lower bound for ``k``. If ``None``, a lower bound is computed via
            ``MinPathCover`` on a node-expanded graph (per component when
            componentized).
        max_num_paths : int, default=2**64
            Upper bound for ``k``.
        time_limit : float, default=inf
            Global time limit in seconds. For multi-component graphs, each
            component receives the remaining budget.
        lexicographic : bool, default=True
            The objective: with ``True``, the minimum number of discordant
            nodes over all numbers of paths k, and then the smallest k with it
            (MultiTrans' objective, exactly). A lower bound D on the number of
            discordant nodes over all k (one minimum-discordance flow MILP,
            see ``flowpaths/utils/discordancebound.py``) stops the search over
            k at the first k whose optimum is D; the model for k + 1 gets the
            objective cutoff OPT(k) - 1 and the solution for k (plus a path of
            weight 0) as MIP start. If D is not certified as attainable (with
            subsequence constraints, rarely), the search stops at the first k
            with OPT(k) <= D (optimal), or at the first k whose optimum equals
            that of k - 1 once it is at most the attainable value of the
            bound's witness (the fallback rule, reported in
            ``solve_statistics["lexicographic"]["certified"] = False``). With
            ``False``, the former rule: the search stops at the first k where
            the optimum does not improve, and returns the previous k.
        """
        # The auto mode (optimization_options={"mode": "auto"}, see utils/automode.py, model kind "dn"): the options
        # that the user did not set are chosen once from features of G, and passed (without "mode") to the models
        from flowpaths.utils import automode
        self._auto_mode_report = None
        optimization_options = automode.apply_auto_mode(
            self, G, optimization_options, flow_attr=flow_attr, constraints=subsequence_constraints or [],
            solver=(solver_options or {}).get("external_solver", "highs"),
            additional_starts=additional_starts or [], additional_ends=additional_ends or [])
        self._is_componentized = False
        self._component_graphs = []
        self._component_labels = []
        self._component_models = []
        self._component_solutions = None
        self._component_objective_value = None
        self._logged_cross_component_constraints = set()
        self._constraint_reachability_infeasible = False
        self._path_cover_seed_info = {}
        self.weight_type = weight_type
        self._round_flow_values_to_int = round_flow_values_to_int
        self._flow_values_divisor = self._validate_flow_values_divisor(flow_values_divisor)
        self._original_graph = G.copy()
        self._lexicographic = bool(lexicographic)
        self._lexicographic_statistics = None

        self._model_init_kwargs = {
            "flow_attr": flow_attr,
            "weight_type": weight_type,
            "discordance_tolerance": discordance_tolerance,
            "subsequence_constraints": subsequence_constraints or [],
            "additional_starts": additional_starts or [],
            "additional_ends": additional_ends or [],
            "optimization_options": optimization_options,
            "solver_options": solver_options or {},
            "round_flow_values_to_int": round_flow_values_to_int,
            "flow_values_divisor": self._flow_values_divisor,
            "min_num_paths": min_num_paths,
            "max_num_paths": max_num_paths,
            "time_limit": time_limit,
            "lexicographic": lexicographic,
        }

        G = self._get_preprocessed_graph_with_scaled_flows(
            G=G,
            flow_attr=flow_attr,
            flow_values_divisor=self._flow_values_divisor,
            round_flow_values_to_int=round_flow_values_to_int,
        )

        if not self._validate_subsequence_constraint_reachability(
            graph=G,
            constraints=self._model_init_kwargs["subsequence_constraints"],
        ):
            self._constraint_reachability_infeasible = True
            return

        # The closure of the subsequence constraints, and the removal of the implied ones (exact; see
        # flowpaths/utils/constraintclosure.py)
        self._constraint_closure_statistics = None
        optimization_options = dict(optimization_options or {})
        closure_mode = optimization_options.get("optimize_with_constraint_closure",
                                                MinPathsMinDiscordantNodes.optimize_with_constraint_closure)
        if closure_mode and subsequence_constraints and not additional_starts and not additional_ends:
            from flowpaths.utils import constraintclosure
            closure_start = time.perf_counter()
            subsequence_constraints, self._constraint_closure_statistics = constraintclosure.close_and_reduce_constraints(
                G, subsequence_constraints, mode="reduce" if closure_mode == "reduce" else "close")
            self._constraint_closure_statistics["time"] = time.perf_counter() - closure_start
            self._model_init_kwargs["subsequence_constraints"] = subsequence_constraints

        weak_components = list(nx.weakly_connected_components(G))
        if len(weak_components) > 1:
            self._is_componentized = True
            utils.logger.info(
                f"{__name__}: Detected {len(weak_components)} weakly connected components; solving them independently.",
            )
            for component_index, nodes in enumerate(weak_components, start=1):
                component_graph = G.subgraph(nodes).copy()
                component_name = self._set_component_graph_component_suffix(
                    component_graph=component_graph,
                    parent_graph=G,
                    component_index=component_index,
                    total_components=len(weak_components),
                )
                self._component_graphs.append(component_graph)
                self._component_labels.append(component_name)
                utils.logger.info(
                    f"{__name__}: Prepared component {component_index}/{len(weak_components)} as '{component_name}' with {component_graph.number_of_nodes()} nodes and {component_graph.number_of_edges()} edges.",
                )
            super().__init__(
                model_type=kmindiscordantnodes.kMinDiscordantNodes,
                stop_on_delta_abs=0,
                min_num_paths=(1 if min_num_paths is None else min_num_paths),
                max_num_paths=max_num_paths,
                time_limit=time_limit,
                G=G,
                flow_attr=flow_attr,
                weight_type=weight_type,
                discordance_tolerance=discordance_tolerance,
                subsequence_constraints=subsequence_constraints or [],
                additional_starts=additional_starts or [],
                additional_ends=additional_ends or [],
                optimization_options=optimization_options,
                solver_options=solver_options or {},
            )
            return

        if min_num_paths is None:
            min_num_paths_lb, seed_paths = self._compute_min_path_cover_lower_bound_and_seed(
                G=G,
                subsequence_constraints=subsequence_constraints or [],
                additional_starts=additional_starts or [],
                additional_ends=additional_ends or [],
                optimization_options=optimization_options or {},
                solver_options=solver_options or {},
            )
        else:
            min_num_paths_lb = min_num_paths
            seed_paths = None

        merged_optimization_options = self._get_optimization_options_with_path_cover_seed(
            optimization_options=optimization_options,
            seed_paths=seed_paths,
        )
        self._model_init_kwargs["optimization_options"] = merged_optimization_options
        
        super().__init__(
            model_type=kmindiscordantnodes.kMinDiscordantNodes,
            stop_on_delta_abs=0,
            min_num_paths=max(min_num_paths_lb, 1),
            max_num_paths=max_num_paths,
            time_limit=time_limit,
            G=G,
            flow_attr=flow_attr,
            weight_type=weight_type,
            discordance_tolerance=discordance_tolerance,
            subsequence_constraints=subsequence_constraints or [],
            additional_starts=additional_starts or [],
            additional_ends=additional_ends or [],
            optimization_options=merged_optimization_options,
            solver_options=solver_options or {},
        )

    def _validate_flow_values_divisor(self, flow_values_divisor: float) -> float:
        """Validate and normalize the flow scaling divisor."""
        if not isinstance(flow_values_divisor, numbers.Real) or flow_values_divisor <= 0:
            raise ValueError(f"flow_values_divisor must be a positive real value, not {flow_values_divisor}")
        return float(flow_values_divisor)

    def _get_preprocessed_graph_with_scaled_flows(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        flow_values_divisor: float,
        round_flow_values_to_int: bool,
    ) -> nx.DiGraph:
        """Return an internal graph copy with flow scaling and optional rounding."""
        rounded_graph = G.copy()

        scaled_node_flows = 0
        scaled_edge_flows = 0
        rounded_node_flows = 0
        rounded_edge_flows = 0

        for node, data in rounded_graph.nodes(data=True):
            if flow_attr not in data:
                continue
            value = data[flow_attr]
            if not isinstance(value, numbers.Real):
                utils.logger.warning(
                    f"{__name__}: Skipping non-numeric node flow for node '{node}' and attribute '{flow_attr}': {value}",
                )
                continue

            scaled_value = float(value) / flow_values_divisor
            if scaled_value != value:
                scaled_node_flows += 1

            rounded_value = int(round(scaled_value)) if round_flow_values_to_int else scaled_value
            if rounded_value != value:
                rounded_node_flows += 1
            data[flow_attr] = rounded_value

        for source, target, data in rounded_graph.edges(data=True):
            if flow_attr not in data:
                continue
            value = data[flow_attr]
            if not isinstance(value, numbers.Real):
                utils.logger.warning(
                    f"{__name__}: Skipping non-numeric edge flow for edge ({source}, {target}) and attribute '{flow_attr}': {value}",
                )
                continue

            scaled_value = float(value) / flow_values_divisor
            if scaled_value != value:
                scaled_edge_flows += 1

            rounded_value = int(round(scaled_value)) if round_flow_values_to_int else scaled_value
            if rounded_value != value:
                rounded_edge_flows += 1
            data[flow_attr] = rounded_value

        utils.logger.info(
            f"{__name__}: Preprocessed flow values for attribute '{flow_attr}' with divisor={flow_values_divisor} "
            f"(nodes scaled={scaled_node_flows}, edges scaled={scaled_edge_flows}, "
            f"nodes rounded={rounded_node_flows}, edges rounded={rounded_edge_flows}, "
            f"round_to_int={round_flow_values_to_int}).",
        )
        return rounded_graph

    def _get_trivial_single_node_solution(self, graph: nx.DiGraph):
        """Return a direct feasible solution for one isolated node, if applicable."""
        if graph.number_of_nodes() != 1 or graph.number_of_edges() != 0:
            return None

        node = next(iter(graph.nodes()))
        node_flow = graph.nodes[node].get(self._model_init_kwargs["flow_attr"], None)
        if node_flow is None:
            return None

        return {
            "paths": [[node]],
            "weights": [self.weight_type(node_flow)],
            "discordant_nodes": {node: 0},
        }

    def _compute_min_path_cover_lower_bound_and_seed(
        self,
        G: nx.DiGraph,
        subsequence_constraints: list,
        additional_starts: list,
        additional_ends: list,
        optimization_options: dict,
        solver_options: dict,
    ):
        """Compute the structural lower bound and retain a path-cover witness for seeding/logging."""
        G_expanded = deepcopy(G)
        node_flow_attr = str(id(G_expanded)) + "_flow_attr"
        for node in G_expanded.nodes():
            G_expanded.nodes[node][node_flow_attr] = 0

        ne_graph = nedg.NodeExpandedDiGraph(G_expanded, node_flow_attr=node_flow_attr)

        expanded_subpath_constraints = []
        for constraint in subsequence_constraints:
            expanded_subpath_constraints.append([ne_graph.get_expanded_edge(node) for node in constraint])

        min_path_cover_model = minpathcover.MinPathCover(
            G=ne_graph,
            cover_type="edge",
            subpath_constraints=expanded_subpath_constraints,
            # E30: kMinDiscordantNodes covers every node and every edge (the edges (u.1, v.0) too), so the paths must
            # cover all edges of the node-expanded graph; ignoring the edges (u.1, v.0) gave a lower bound that could
            # be infeasible for the model (a cover of the nodes and the constraints needing fewer paths)
            elements_to_ignore=[],
            # the path cover is on the node-expanded graph, so the additional starts (ends) are the nodes v.0 (v.1)
            additional_starts=ne_graph.get_expanded_additional_starts(additional_starts or []),
            additional_ends=ne_graph.get_expanded_additional_ends(additional_ends or []),
            optimization_options=optimization_options or {},
            solver_options=solver_options or {},
        )
        mpc_solved = min_path_cover_model.solve()
        solve_status = None
        if isinstance(min_path_cover_model.solve_statistics, dict):
            solve_status = min_path_cover_model.solve_statistics.get("milp_solver_status_for_num_paths_" + str(getattr(min_path_cover_model.model, "k", "")))

        if not mpc_solved:
            fallback_lb = 1
            self._path_cover_seed_info = {
                "lower_bound": fallback_lb,
                "seed_paths": [],
                "solve_status": solve_status,
                "solved": False,
            }
            utils.logger.warning(
                f"{__name__}: MinPathCover failed while building a structural feasibility witness; falling back to lower bound {fallback_lb}.",
            )
            return fallback_lb, None

        min_path_cover_solution = min_path_cover_model.get_solution()
        # The paths are in the node-expanded graph (v.0, v.1, ...), so we map them back to the original nodes.
        seed_paths = self._condense_expanded_seed_paths(min_path_cover_solution.get("paths", []))
        lower_bound = min_path_cover_model.get_objective_value()
        self._path_cover_seed_info = {
            "lower_bound": lower_bound,
            "seed_paths": seed_paths,
            "solve_status": solve_status,
            "solved": True,
        }
        utils.logger.info(
            f"{__name__}: MinPathCover found a structural feasibility witness with {len(seed_paths)} paths; using lower bound k={lower_bound}.",
        )
        return lower_bound, seed_paths

    def _get_optimization_options_with_path_cover_seed(self, optimization_options: dict, seed_paths):
        """Return model optimization options augmented with a path-cover witness when available."""
        merged_options = deepcopy(optimization_options) if optimization_options is not None else {}
        if seed_paths:
            merged_options["path_cover_mip_start_paths"] = deepcopy(seed_paths)
        return merged_options

    def _condense_expanded_seed_paths(self, expanded_paths: list):
        """Map expanded-graph source/sink paths to original node sequences."""
        condensed_paths = []
        for path in expanded_paths:
            condensed_path = []
            for node in path:
                if not isinstance(node, str):
                    continue
                if node.startswith("source_") or node.startswith("sink_"):
                    continue
                if node.endswith(".0"):
                    condensed_path.append(node[:-2])
            condensed_paths.append(condensed_path)
        return condensed_paths

    def _merge_path_cover_seed_info_into_statistics(self):
        """Expose the structural path-cover witness in solve statistics when available."""
        if not self._path_cover_seed_info:
            return
        if self.solve_statistics is None:
            self.solve_statistics = {}
        self.solve_statistics.setdefault("path_cover_lower_bound", self._path_cover_seed_info.get("lower_bound"))
        self.solve_statistics.setdefault("path_cover_seed_path_count", len(self._path_cover_seed_info.get("seed_paths", [])))
        self.solve_statistics.setdefault("path_cover_seed_solved", self._path_cover_seed_info.get("solved"))

    def _log_single_component_failure(self):
        """Log timeouts and infeasibility explicitly so they are not conflated."""
        solve_status = None
        if isinstance(self.solve_statistics, dict):
            solve_status = self.solve_statistics.get("solve_status")

        witness_path_count = len(self._path_cover_seed_info.get("seed_paths", []))
        graph_name = self._get_graph_name(self.kwargs.get("G", self._original_graph))

        if solve_status == numpathsoptimization.NumPathsOptimization.timeout_status_name:
            utils.logger.warning(
                f"{__name__}: Graph '{graph_name}' timed out while solving the weighted discordance model; a structural path-cover witness with {witness_path_count} paths exists, so this is not being reported as an infeasible constraint set.",
            )
        elif solve_status == numpathsoptimization.NumPathsOptimization.infeasible_status_name:
            utils.logger.error(
                f"{__name__}: Graph '{graph_name}' is infeasible for the weighted discordance model. Structural witness paths available: {witness_path_count}.",
            )

    def _solve_trivial_single_node_graph(self, graph: nx.DiGraph) -> bool:
        """Solve the isolated single-node case directly without building a MILP."""
        trivial_solution = self._get_trivial_single_node_solution(graph)
        if trivial_solution is None:
            return False

        self._solution = trivial_solution
        self._component_objective_value = 0
        self.model = SimpleNamespace(
            k=1,
            get_objective_value=lambda: 0,
            is_valid_solution=lambda: True,
        )
        self.solve_statistics = {
            "solve_status": numpathsoptimization.NumPathsOptimization.solved_status_name,
            "solve_time": 0,
            "path_cover_lower_bound": 1,
            "path_cover_seed_path_count": 1,
            "path_cover_seed_solved": True,
            "solve_mode": "trivial_single_node",
        }
        self._lexicographic_statistics = {"best_value": 0, "best_k": 1, "lower": 0, "certified": True,
                                          "certified_optimal": True}
        if self._lexicographic:
            self.solve_statistics["lexicographic"] = self._lexicographic_statistics
        self.set_solved()
        utils.logger.info(
            f"{__name__}: Solved isolated single-node graph via direct shortcut.",
        )
        return True

    def _get_graph_name(self, graph: nx.DiGraph) -> str:
        """Best-effort graph label used in component naming and logging."""
        graph_name = getattr(graph, "name", None)
        if not graph_name and hasattr(graph, "graph"):
            graph_name = graph.graph.get("name")
        if not graph_name:
            graph_name = getattr(graph, "id", None)
        return str(graph_name) if graph_name else "graph"

    def _set_component_graph_component_suffix(
        self,
        component_graph: nx.DiGraph,
        parent_graph: nx.DiGraph,
        component_index: int,
        total_components: int,
    ) -> str:
        """Attach a deterministic component suffix to graph name/id for logging clarity."""
        parent_name = self._get_graph_name(parent_graph)
        component_name = f"{parent_name}__component_{component_index}_of_{total_components}"
        component_graph.name = component_name
        if hasattr(component_graph, "graph"):
            component_graph.graph["name"] = component_name

        if hasattr(component_graph, "id"):
            try:
                component_graph.id = component_name
            except Exception:
                # Keep this best-effort and non-fatal for graph implementations with read-only id.
                pass

        return component_name

    def _map_component_subsequence_constraints(self, component_nodes):
        """Return component-local constraints and drop cross-component ones."""
        component_constraints = []
        for constraint in self._model_init_kwargs["subsequence_constraints"]:
            in_component = [node in component_nodes for node in constraint]
            if all(in_component):
                component_constraints.append(constraint)
            elif any(in_component):
                constraint_key = tuple(constraint)
                if constraint_key not in self._logged_cross_component_constraints:
                    utils.logger.critical(
                        f"{__name__}: Dropping subsequence constraint {constraint} because it spans multiple weakly connected components.",
                    )
                    self._logged_cross_component_constraints.add(constraint_key)
        return component_constraints

    def _validate_subsequence_constraint_reachability(self, graph: nx.DiGraph, constraints: list) -> bool:
        """Ensure each consecutive node pair in each constraint is reachable."""
        for constraint_index, constraint in enumerate(constraints or [], start=1):
            for node_index, (source, target) in enumerate(zip(constraint, constraint[1:]), start=1):
                if source not in graph:
                    utils.logger.critical(
                        f"{__name__}: Constraint #{constraint_index} infeasible: node '{source}' (position {node_index}) is not in graph.",
                    )
                    return False

                if target not in graph:
                    utils.logger.critical(
                        f"{__name__}: Constraint #{constraint_index} infeasible: node '{target}' (position {node_index + 1}) is not in graph.",
                    )
                    return False

                if not nx.has_path(graph, source, target):
                    utils.logger.critical(
                        f"{__name__}: Constraint #{constraint_index} infeasible: no path from '{source}' to '{target}' between positions {node_index}->{node_index + 1} in constraint {constraint}.",
                    )
                    return False

        return True

    def _build_component_model(self, component_graph: nx.DiGraph, remaining_time: float):
        """Construct a component-local model with filtered options and budget."""
        component_nodes = set(component_graph.nodes())
        component_subsequence_constraints = self._map_component_subsequence_constraints(component_nodes)
        component_additional_starts = [
            node
            for node in self._model_init_kwargs["additional_starts"]
            if node in component_nodes
        ]
        component_additional_ends = [
            node
            for node in self._model_init_kwargs["additional_ends"]
            if node in component_nodes
        ]

        utils.logger.info(
            f"{__name__}: Building component model for '{self._get_graph_name(component_graph)}' with {len(component_subsequence_constraints)} subsequence constraints, {len(component_additional_starts)} additional starts, {len(component_additional_ends)} additional ends, remaining_time={remaining_time:.3f}s.",
        )

        return MinPathsMinDiscordantNodes(
            G=component_graph,
            flow_attr=self._model_init_kwargs["flow_attr"],
            weight_type=self._model_init_kwargs["weight_type"],
            discordance_tolerance=self._model_init_kwargs["discordance_tolerance"],
            subsequence_constraints=component_subsequence_constraints,
            additional_starts=component_additional_starts,
            additional_ends=component_additional_ends,
            optimization_options=self._model_init_kwargs["optimization_options"],
            solver_options=self._model_init_kwargs["solver_options"],
            round_flow_values_to_int=self._model_init_kwargs["round_flow_values_to_int"],
            flow_values_divisor=self._model_init_kwargs["flow_values_divisor"],
            min_num_paths=self._model_init_kwargs["min_num_paths"],
            max_num_paths=self._model_init_kwargs["max_num_paths"],
            time_limit=remaining_time,
            lexicographic=self._model_init_kwargs["lexicographic"],
        )

    def _merge_component_solutions(self, solutions):
        """Merge per-component solution dictionaries into one global solution."""
        merged_solution = {}
        for solution in solutions:
            for key, value in solution.items():
                if key == "_weights_scaled_to_original":
                    continue
                if key not in merged_solution:
                    merged_solution[key] = deepcopy(value)
                elif isinstance(value, list) and isinstance(merged_solution[key], list):
                    merged_solution[key].extend(deepcopy(value))
                elif isinstance(value, dict) and isinstance(merged_solution[key], dict):
                    merged_solution[key].update(deepcopy(value))
                else:
                    merged_solution[key] = deepcopy(value)
        merged_solution["_weights_scaled_to_original"] = False
        return merged_solution

    def _get_trivial_zero_flow_component_solution(self, component_graph: nx.DiGraph):
        """Backward-compatible wrapper for the isolated single-node shortcut."""
        return self._get_trivial_single_node_solution(component_graph)

    def solve(self) -> bool:
        """
        Solve the model.

        For a single-component graph, delegates to ``NumPathsOptimization``.
        For multiple weakly connected components, solves components one by one,
        consuming a shared global time budget and summing objective values.
        """
        if self._constraint_reachability_infeasible:
            utils.logger.critical(
                f"{__name__}: Aborting solve because subsequence constraints are infeasible (reachability pre-check failed).",
            )
            self.solve_statistics = {
                "solve_status": numpathsoptimization.NumPathsOptimization.infeasible_status_name,
                "solve_time": 0,
            }
            self._is_solved = False
            return False

        if not self._is_componentized:
            graph = self.kwargs.get("G", self._original_graph)
            if self._solve_trivial_single_node_graph(graph):
                return True

            solved = self._solve_lexicographic() if self._lexicographic else super().solve()
            self._merge_path_cover_seed_info_into_statistics()
            self._record_auto_mode_report()
            if not solved:
                self._log_single_component_failure()
            return solved

        self.solve_time_start = time.perf_counter()
        self._component_models = []
        self._component_solutions = []
        self._component_objective_value = 0

        utils.logger.info(
            f"{__name__}: Starting multi-component solve for {len(self._component_graphs)} components with global time_limit={self.time_limit}.",
        )

        for component_index, component_graph in enumerate(self._component_graphs, start=1):
            component_name = self._get_graph_name(component_graph)
            remaining_time = self.time_limit - self.solve_time_elapsed
            if remaining_time <= 0:
                utils.logger.warning(
                    f"{__name__}: Time budget exhausted before component {component_index}/{len(self._component_graphs)} ('{component_name}').",
                )
                self.solve_statistics = {
                    "solve_status": numpathsoptimization.NumPathsOptimization.timeout_status_name,
                    "solve_time": self.solve_time_elapsed,
                }
                self._is_solved = False
                return False

            utils.logger.info(
                f"{__name__}: Solving component {component_index}/{len(self._component_graphs)} ('{component_name}') with remaining_time={remaining_time:.3f}s.",
            )

            trivial_solution = self._get_trivial_zero_flow_component_solution(component_graph)
            if trivial_solution is not None:
                utils.logger.info(
                    f"{__name__}: Component '{component_name}' solved via trivial isolated-node shortcut.",
                )
                self._component_solutions.append(trivial_solution)
                continue

            component_model = self._build_component_model(component_graph, remaining_time)
            component_model.solve()
            self._component_models.append(component_model)

            if not component_model.is_solved():
                component_status = None
                if isinstance(component_model.solve_statistics, dict):
                    component_status = component_model.solve_statistics.get("solve_status")
                if component_status == numpathsoptimization.NumPathsOptimization.timeout_status_name:
                    witness_count = 0
                    if hasattr(component_model, "_path_cover_seed_info"):
                        witness_count = len(component_model._path_cover_seed_info.get("seed_paths", []))
                    utils.logger.warning(
                        f"{__name__}: Component '{component_name}' timed out while solving the weighted discordance model. Structural path-cover witness paths: {witness_count}.",
                    )
                else:
                    utils.logger.error(
                        f"{__name__}: Component '{component_name}' failed with solve_status={component_status}.",
                    )
                self.solve_statistics = {
                    "solve_status": component_status or numpathsoptimization.NumPathsOptimization.infeasible_status_name,
                    "solve_time": self.solve_time_elapsed,
                    "failed_component_name": component_name,
                    "failed_component_index": component_index,
                    "failed_component_status": component_status,
                }
                self._is_solved = False
                return False

            component_solution = component_model.get_solution(remove_empty_paths=False)
            self._component_solutions.append(component_solution)
            self._component_objective_value += component_model.get_objective_value()
            utils.logger.info(
                f"{__name__}: Component '{component_name}' solved. Partial global objective={self._component_objective_value}.",
            )

        self._solution = self._merge_component_solutions(self._component_solutions)
        self.solve_statistics = {
            "solve_status": numpathsoptimization.NumPathsOptimization.solved_status_name,
            "solve_time": self.solve_time_elapsed,
        }
        if self._lexicographic:
            # the lexicographic optimum of the graph is the sum of those of its components (they are independent)
            component_stats = [getattr(m, "_lexicographic_statistics", None) or
                               (m.solve_statistics or {}).get("lexicographic") for m in self._component_models]
            self.solve_statistics["lexicographic"] = {
                "components": len(self._component_solutions),
                "best_value": sum((st or {}).get("best_value") or 0 for st in component_stats),
                "best_k": sum(len(sol.get("paths", [])) for sol in self._component_solutions),
                "lower": sum((st or {}).get("lower") or 0 for st in component_stats),
                "certified": all((st or {}).get("certified", True) for st in component_stats),
                "certified_optimal": all((st or {}).get("certified_optimal", True) for st in component_stats),
            }
        self._record_auto_mode_report()
        utils.logger.info(
            f"{__name__}: Multi-component solve completed. Total objective={self._component_objective_value}, solve_time={self.solve_time_elapsed:.3f}s.",
        )
        self.set_solved()
        return True

    # The tolerance of the evaluation of the discordant nodes in the lexicographic loop: relative to the flow value of
    # the node, with an absolute floor of the same value (as the independent evaluator of the MultiTrans comparison)
    lexicographic_evaluation_tolerance = 1e-6

    def _evaluated_discordance(self, solution: dict) -> int:
        """The number of nodes of the (preprocessed) graph whose explained flow in `solution` (in the original nodes,
        with the weights of the model) is outside its concordance interval (`kmindiscordantnodes.discordance_thresholds`),
        up to `lexicographic_evaluation_tolerance` (relative, with the same absolute floor)."""
        kw = self.kwargs
        graph, flow_attr = kw["G"], kw["flow_attr"]
        explained = {v: 0.0 for v in graph.nodes()}
        for path, weight in zip(solution.get("paths", []), solution.get("weights", [])):
            for v in path:
                if v in explained:
                    explained[v] += weight
        count = 0
        for v, data in graph.nodes(data=True):
            if flow_attr not in data:
                continue
            lb, ub, _, _ = kmindiscordantnodes.discordance_thresholds(data[flow_attr], kw["discordance_tolerance"],
                                                                     kw["weight_type"])
            tol = self.lexicographic_evaluation_tolerance * max(1.0, abs(float(data[flow_attr])))
            if explained[v] < lb - tol or explained[v] > ub + tol:
                count += 1
        return count

    # The weight polish (_polish_weights): the target margin inside the concordance intervals, relative to the flow
    # value of the node
    weight_polish_margin = 1e-5

    def _polish_weights(self, solution: dict) -> dict:
        """
        The same paths, with weights moved inside the concordance intervals of the nodes that the model counted as
        concordant (one LP over the k weights: maximize the margin t <= 1, with the explained flow of every such node
        in [lb + t s, ub - t s], s = `weight_polish_margin` max(1, f), at most a quarter of the interval; a path covering
        a subsequence constraint keeps its minimum weight). Within the feasibility tolerance, the solvers return
        explained flows up to about 1e-6 outside the intervals (Gurobi puts them exactly there); after the polish, the
        evaluation does not depend on the tolerance. Returns `solution` unchanged if the LP fails or does not lower
        the evaluated number of discordant nodes or the margin.
        """
        import flowpaths.utils.solverwrapper as sw
        kw = self.kwargs
        graph, flow_attr, weight_type = kw["G"], kw["flow_attr"], kw["weight_type"]
        paths, weights = solution.get("paths", []), solution.get("weights", [])
        model_discordant = solution.get("discordant_nodes", {})
        if weight_type == int or not paths:
            return solution
        concordant = [v for v, data in graph.nodes(data=True) if flow_attr in data and not model_discordant.get(v, 0)]
        constraints = kw.get("subsequence_constraints") or []
        min_weight = kw.get("subsequence_constraints_min_weight")
        if min_weight is None:
            min_weight = 100 * (kw.get("solver_options") or {}).get("tolerance", sw.SolverWrapper.tolerance)

        def covers(path, constraint):
            position = 0
            for v in path:
                if position < len(constraint) and v == constraint[position]:
                    position += 1
            return position == len(constraint)

        try:
            options = {key: value for key, value in (kw.get("solver_options") or {}).items()
                       if key not in ("objective_cutoff", "objective_target", "build_time_limit")}
            options["time_limit"] = min(options.get("time_limit", float("inf")), 10.0)
            solver = sw.SolverWrapper(**options)
            w_ub = max([float(w) for w in weights] + [0.0]) + 1.0
            indexes = list(range(len(paths)))
            w = solver.add_variables(indexes, name_prefix="w", lb=0, ub=w_ub, var_type="continuous")
            t = solver.add_variables([0], name_prefix="t", lb=0, ub=1, var_type="continuous")[0]
            for i, path in enumerate(paths):
                if weights[i] >= 0.5 * min_weight and any(covers(path, c) for c in constraints):
                    solver.add_constraint(w[i] >= min_weight, name=f"minw_{i}")
            through = {v: [] for v in graph.nodes()}
            for i, path in enumerate(paths):
                for v in path:
                    if v in through:
                        through[v].append(i)
            for v in concordant:
                f = float(graph.nodes[v][flow_attr])
                lb, ub, _, _ = kmindiscordantnodes.discordance_thresholds(f, kw["discordance_tolerance"], weight_type)
                margin = min(self.weight_polish_margin * max(1.0, abs(f)), (ub - lb) / 4)
                expr = solver.quicksum(w[i] for i in through[v]) if through[v] else 0
                if not through[v]:
                    continue
                solver.add_constraint(expr - margin * t >= lb, name=f"lb_{v}")
                solver.add_constraint(expr + margin * t <= ub, name=f"ub_{v}")
            solver.set_objective(t, sense="maximize")
            solver.optimize()
            if solver.get_model_status() != "kOptimal":
                return solution
            values = solver.get_values(w)
        except Exception as e:  # pragma: no cover - defensive
            utils.logger.debug(f"{__name__}: weight polish failed ({e!r})")
            return solution
        polished = dict(solution)
        polished["weights"] = [max(0.0, float(values[i])) for i in indexes]
        if self._evaluated_discordance(polished) > self._evaluated_discordance(solution):
            return solution
        polished["discordant_nodes"] = dict(model_discordant)
        polished["_weights_polished"] = True
        return polished

    # The largest fraction of the time limit spent on the lower bound over all k (flowpaths/utils/discordancebound.py)
    lexicographic_bound_time_fraction = 0.25
    # Optimization options read by this class (notes/43 §2): the closure of the constraints (False, "reduce" or
    # "close"), the heuristic MIP start (the weights of the minimum path cover fitted by a small MILP at the first k;
    # the solution for k - 1 plus a path of the witness of the lower bound, refitted, later), and the search over k
    # ("linear": cutoff OPT(k - 1) - 1; "decision": cutoff D, when D is certified)
    optimize_with_constraint_closure = False
    optimize_with_discordance_heuristic_start = False
    discordance_k_search = "linear"
    heuristic_start_time_limit = 5.0

    # The number of re-solves of the same k with margins inside the intervals of the nodes counted as concordant only
    # within the tolerances of the solver (see _solve_lexicographic)
    margin_retries = 3

    def _offending_nodes(self, solution: dict) -> list:
        """The nodes that the model counted as concordant (`solution["discordant_nodes"]`) but whose explained flow
        is outside their interval in the evaluation (`_evaluated_discordance`)."""
        kw = self.kwargs
        graph, flow_attr = kw["G"], kw["flow_attr"]
        explained = {v: 0.0 for v in graph.nodes()}
        for path, weight in zip(solution.get("paths", []), solution.get("weights", [])):
            for v in path:
                if v in explained:
                    explained[v] += weight
        offending = []
        for v, data in graph.nodes(data=True):
            if flow_attr not in data or (solution.get("discordant_nodes") or {}).get(v, 0):
                continue
            lb, ub, _, _ = kmindiscordantnodes.discordance_thresholds(data[flow_attr], kw["discordance_tolerance"],
                                                                     kw["weight_type"])
            tol = self.lexicographic_evaluation_tolerance * max(1.0, abs(float(data[flow_attr])))
            if explained[v] < lb - tol or explained[v] > ub + tol:
                offending.append(v)
        return offending

    def _record_auto_mode_report(self):
        report = getattr(self, "_auto_mode_report", None)
        if report is not None and isinstance(self.solve_statistics, dict):
            self.solve_statistics["auto_mode"] = report

    def _fit_weights(self, paths: list, time_limit: float):
        """
        The weights minimizing the number of discordant nodes for the given paths (in the nodes of the preprocessed
        graph): a small MILP with one weight per path, one binary per node, and one binary per (path, constraint)
        covering it (a constraint needs a covering path of the minimum weight). Returns a solution dict (weight-polished)
        or `None` (a constraint not covered by the paths, or no solution in the time limit).
        """
        import flowpaths.utils.solverwrapper as sw
        kw = self.kwargs
        graph, flow_attr, weight_type = kw["G"], kw["flow_attr"], kw["weight_type"]
        constraints = kw.get("subsequence_constraints") or []
        min_weight = kw.get("subsequence_constraints_min_weight")
        if min_weight is None:
            min_weight = 1 if weight_type == int else 100 * (kw.get("solver_options") or {}).get("tolerance", sw.SolverWrapper.tolerance)

        def covers(path, constraint):
            position = 0
            for v in path:
                if position < len(constraint) and v == constraint[position]:
                    position += 1
            return position == len(constraint)

        covering = []
        for c in constraints:
            cj = [i for i, path in enumerate(paths) if covers(path, c)]
            if not cj:
                return None
            covering.append(cj)
        flows = {v: float(d[flow_attr]) for v, d in graph.nodes(data=True) if flow_attr in d}
        w_ub = max(list(flows.values()) + [float(min_weight)]) * (1 + kw["discordance_tolerance"]) + 1
        options = {key: value for key, value in (kw.get("solver_options") or {}).items()
                   if key not in ("objective_cutoff", "objective_target", "build_time_limit")}
        options["time_limit"] = max(0.01, min(options.get("time_limit", float("inf")), time_limit))
        try:
            solver = sw.SolverWrapper(**options)
            indexes = list(range(len(paths)))
            w = solver.add_variables(indexes, name_prefix="w", lb=0, ub=w_ub,
                                     var_type="integer" if weight_type == int else "continuous")
            nodes = list(flows)
            z = solver.add_variables(nodes, name_prefix="z", lb=0, ub=1, var_type="binary")
            for j, cj in enumerate(covering):
                d = solver.add_variables(cj, name_prefix=f"d{j}_", lb=0, ub=1, var_type="binary")
                solver.add_constraint(solver.quicksum(d[i] for i in cj) >= 1, name=f"cov_{j}")
                for i in cj:
                    solver.add_constraint(w[i] >= min_weight * d[i], name=f"minw_{j}_{i}")
            through = {v: [] for v in nodes}
            for i, path in enumerate(paths):
                for v in path:
                    if v in through:
                        through[v].append(i)
            for v in nodes:
                lb, ub, _, _ = kmindiscordantnodes.discordance_thresholds(flows[v], kw["discordance_tolerance"], weight_type)
                expr = solver.quicksum(w[i] for i in through[v]) if through[v] else 0
                big_m = max(0.0, len(through[v]) * w_ub - ub)
                if not through[v]:
                    if lb > 0:
                        solver.add_constraint(z[v] >= 1, name=f"zf_{v}")
                    continue
                solver.add_constraint(expr >= lb - lb * z[v], name=f"lb_{v}")
                solver.add_constraint(expr <= ub + big_m * z[v], name=f"ub_{v}")
            solver.set_objective(solver.quicksum(z[v] for v in nodes), sense="minimize")
            solver.optimize()
            if not solver.has_feasible_solution():
                return None
            values = solver.get_values(w)
            z_values = solver.get_values(z)
        except Exception as e:  # pragma: no cover - defensive
            utils.logger.debug(f"{__name__}: weight fit failed ({e!r})")
            return None
        weights = [(int(round(values[i])) if weight_type == int else max(0.0, float(values[i]))) for i in indexes]
        solution = {"paths": [list(p) for p in paths], "weights": weights,
                    "discordant_nodes": {v: int(round(z_values[v])) for v in nodes}}
        return self._polish_weights(solution)

    def _solve_lexicographic(self) -> bool:
        """
        The loop over k for the lexicographic objective (see `lexicographic` in __init__; notes/43 §1).

        OPT(k), the minimum number of discordant nodes with k paths, is non-increasing in k: a solution with k paths
        plus a path of weight 0 (which covers no constraint, as subpath_vars may stay 0 for it) is a solution with
        k + 1 paths with the same explained flow, hence the same discordant nodes. So the loop goes up from the first
        feasible k (the minimum path cover of all edges and the constraints) until OPT(k) reaches the lower bound D
        over all k; the model for k + 1 only looks for solutions with at most OPT(k) - 1 discordant nodes (objective
        cutoff), stops as soon as it finds one with D (objective target), and starts from the solution for k.
        """
        from flowpaths.utils import discordancebound

        self.solve_time_start = time.perf_counter()
        kw = self.kwargs
        solver_options = dict(kw.get("solver_options") or {})
        stats = {"lower": None, "upper": None, "certified": False, "witness_k": None, "decisions": []}
        self._lexicographic_statistics = stats

        bound_time = self.lexicographic_bound_time_fraction * self.time_limit if self.time_limit != float("inf") \
            else float("inf")
        try:
            bounds = discordancebound.compute_discordance_bounds(
                G=kw["G"], flow_attr=kw["flow_attr"], discordance_tolerance=kw["discordance_tolerance"],
                weight_type=kw["weight_type"], subsequence_constraints=kw.get("subsequence_constraints") or [],
                additional_starts=kw.get("additional_starts") or [], additional_ends=kw.get("additional_ends") or [],
                min_weight=kw.get("subsequence_constraints_min_weight"),
                solver_options=solver_options, time_limit=bound_time)
        except Exception as e:  # pragma: no cover - defensive: without a bound, the fallback rule applies
            utils.logger.warning(f"{__name__}: the lower bound on the discordant nodes failed ({e!r}); fallback rule")
            bounds = {"lower": 0, "upper": None, "certified": False, "witness": None, "time": 0.0}
        lower, upper, certified = bounds["lower"], bounds["upper"], bounds["certified"]
        witness = bounds.get("witness")
        witness_k = len(witness["paths"]) if witness else None
        stats.update(lower=lower, upper=upper, certified=certified, witness_k=witness_k,
                     bound_time=bounds.get("time"), bound_stage=bounds.get("stage"))

        optimization_options = kw.get("optimization_options") or {}
        use_heuristic = bool(optimization_options.get("optimize_with_discordance_heuristic_start",
                                                      MinPathsMinDiscordantNodes.optimize_with_discordance_heuristic_start))
        k_search = optimization_options.get("discordance_k_search", MinPathsMinDiscordantNodes.discordance_k_search)
        stats["heuristic_start"] = use_heuristic
        stats["k_search"] = k_search
        if getattr(self, "_constraint_closure_statistics", None):
            stats["constraint_closure"] = self._constraint_closure_statistics
        witness_paths_by_weight = []
        if witness is not None:
            witness_paths_by_weight = [p for _, p in sorted(zip(witness["weights"], witness["paths"]),
                                                            key=lambda t: -t[0]) if len(p) > 0]

        k_history = []
        margins = {}
        best_model, best_value, best_k, best_solution = None, None, None, None
        solve_status = None
        incumbent = None
        k_start = max(self.min_num_paths, self.get_lowerbound_k())
        stats["k_start"] = k_start
        found_any = False
        for k in range(k_start, self.max_num_paths + 1):
            if best_value is not None and best_value <= lower:
                solve_status = "solved"
                stats["decisions"].append({"k": k, "decision": "lower bound reached"})
                break
            remaining = self.time_limit - self.solve_time_elapsed
            if remaining <= 0:
                solve_status = "timeout"
                break
            if witness is not None and k >= witness_k and (best_value is None or best_value > upper):
                if certified:
                    # the witness has the minimum number of discordant nodes over all k, and no smaller k has it
                    best_model, best_k = None, witness_k
                    best_solution = {"paths": [list(p) for p in witness["paths"]], "weights": list(witness["weights"])}
                    best_value = self._evaluated_discordance(best_solution)
                    stats["decisions"].append({"k": k, "decision": "witness"})
                    solve_status = "solved"
                    break
            model_kwargs = self._add_preprocessing_cache(deepcopy(kw))
            options = dict(model_kwargs.get("optimization_options") or {})
            # the discordant-node count is an integer: cutoff OPT(k - 1) - 1, target D (with a margin of 1/2); in the
            # decision search (D certified), the cutoff is D: OPT(k) is computed only if it is D
            if best_value is not None:
                options["objective_cutoff"] = best_value - 0.5
            if k_search == "decision" and certified:
                options["objective_cutoff"] = min(options.get("objective_cutoff", float("inf")), lower + 0.5)
            options["objective_target"] = lower + 0.5
            model_kwargs["optimization_options"] = options
            if self.time_limit != float("inf"):
                so = dict(model_kwargs.get("solver_options") or {})
                so["time_limit"] = min(so.get("time_limit", float("inf")), remaining)
                model_kwargs["solver_options"] = so
            t_k = time.perf_counter()
            for attempt in range(self.margin_retries + 1):
                if margins:
                    options["discordance_margins"] = dict(margins)
                    model_kwargs["optimization_options"] = options
                model = self.model_type(**model_kwargs, k=k)
                start_set = False
                heuristic = None
                if use_heuristic:
                    t_h = time.perf_counter()
                    budget = min(self.heuristic_start_time_limit, 0.05 * max(0.0, self.time_limit - self.solve_time_elapsed))
                    if best_solution is None:
                        seed = [list(p) for p in (self._path_cover_seed_info or {}).get("seed_paths", []) if p]
                        if 0 < len(seed) <= k:
                            heuristic = self._fit_weights(seed + [seed[0]] * (k - len(seed)), budget)
                    else:
                        current = [list(p) for p in best_solution["paths"]]
                        extra = next((p for p in witness_paths_by_weight if p not in current), None)
                        if extra is not None and len(current) < k:
                            heuristic = self._fit_weights(current + [list(extra)] * (k - len(current)), budget)
                    if heuristic is not None:
                        heuristic_value = self._evaluated_discordance(heuristic)
                        entry_h = {"value": heuristic_value, "time": time.perf_counter() - t_h}
                        stats.setdefault("heuristic", []).append([k, heuristic_value, round(entry_h["time"], 3)])
                        if best_value is not None and heuristic_value >= best_value:
                            heuristic = None
                if heuristic is not None:
                    start_set = model.set_mip_start_from_solution(
                        [model._get_seed_internal_path(p) for p in heuristic["paths"]], heuristic["weights"])
                elif best_solution is not None:
                    start_set = model.set_mip_start_from_solution(
                        [model._get_seed_internal_path(p) for p in best_solution["paths"]], best_solution["weights"])
                elif witness is not None and k >= witness_k:
                    # (the paths of the witness, in the node-expanded graph, without the source and sink of its own st-DAG)
                    start_set = model.set_mip_start_from_solution([p[1:-1] for p in witness["_paths_internal_st"]],
                                                                  witness["weights"])
                model.solve()
                status = model.solver.get_model_status()
                entry = {"k": k, "model_status": status, "solved": bool(model.is_solved()), "mip_start": start_set,
                         "time": time.perf_counter() - t_k}
                k_history.append(entry)
                solution, value = None, None
                if not model.is_solved():
                    break
                # The number of discordant nodes of the solution, evaluated from its paths and weights (a true upper
                # bound on OPT(k)), after the weight polish. Within the tolerances, the solver can count a node as
                # concordant whose explained flow is outside its interval: by up to the integrality tolerance times the
                # weight bound in the products w x(e) (1e-4 on a node of flow 3.28 with weights up to 121, graph 565;
                # the min weight 1e-4 through a node of flow 0). Then the same k is solved again with a margin inside
                # the interval of these nodes (4 tolerance x weight bound x k, at most a quarter of the interval).
                solution = self._polish_weights(model.get_solution(remove_empty_paths=False))
                value = self._evaluated_discordance(solution)
                model_value = model.get_objective_value()
                if value <= model_value:
                    break
                stats["numerical_discrepancies"] = stats.get("numerical_discrepancies", 0) + 1
                offending = self._offending_nodes(solution)
                if attempt == self.margin_retries or not offending or self.solve_time_elapsed >= self.time_limit:
                    break
                tol = float((kw.get("solver_options") or {}).get("tolerance", 1e-6))
                base = 4 * tol * float(getattr(model, "path_weights_ub", 1.0)) * k
                for v in offending:
                    margins[v] = max(base, 4 * margins.get(v, 0.0))
                stats["margin_retries"] = stats.get("margin_retries", 0) + 1
                entry.update(model_status="margin_retry", objective=value, model_objective=model_value)
                t_k = time.perf_counter()
                if self.time_limit != float("inf"):
                    so = dict(model_kwargs.get("solver_options") or {})
                    so["time_limit"] = max(0.01, self.time_limit - self.solve_time_elapsed)
                    model_kwargs["solver_options"] = so
            if model.is_solved():
                found_any = True
                entry["objective"] = value
                if value != model.get_objective_value():
                    entry["model_objective"] = model.get_objective_value()
                if best_value is None or value < best_value:
                    best_model, best_value, best_k = model, value, k
                    best_solution = solution
                    continue
                # (the cutoff makes an equal value impossible; kept for safety, e.g. a solver ignoring the cutoff)
                plateau = True
            elif status == "kInfeasible" and best_value is not None:
                # no solution with fewer discordant nodes than for k - 1: OPT(k) = OPT(k - 1)
                entry["model_status"] = "cutoff"
                plateau = True
            elif status == "kInfeasible" and not found_any:
                # (not expected after E30: the first k is the minimum cover of all edges and the constraints)
                continue
            else:
                if status == "kTimeLimit":
                    solve_status = "timeout"
                    if model.has_incumbent_solution():
                        value = model.get_incumbent_objective_value()
                        if best_value is None or value < best_value:
                            incumbent = ({key: val for key, val in model.get_incumbent_solution(remove_empty_paths=False).items()
                                          if not key.startswith("_")}, value)
                else:
                    solve_status = "infeasible" if not found_any else "timeout"
                break
            if plateau and not certified and (upper is None or best_value <= upper):
                # the fallback rule: the bound is not certified, and the optimum has reached the attainable value of
                # the witness (if any) and does not improve from k - 1 to k
                stats["decisions"].append({"k": k, "decision": "fallback plateau"})
                solve_status = "solved"
                break
            if self.solve_time_elapsed >= self.time_limit:
                solve_status = "timeout"
                break
        else:
            solve_status = "solved" if best_value is not None else "infeasible"
        if solve_status is None:
            solve_status = "solved" if best_value is not None else "infeasible"

        stats.update(best_value=best_value, best_k=best_k, certified_optimal=bool(
            best_value is not None and solve_status == "solved" and (best_value <= lower or (certified and best_value == upper))))
        self.solve_statistics = {
            "solve_status": solve_status,
            "solve_time": self.solve_time_elapsed,
            "k_history": k_history,
            "lexicographic": stats,
        }
        if solve_status == "solved" and best_solution is not None:
            if best_model is not None:
                self.solve_statistics.update(best_model.solve_statistics)
                self.solve_statistics["solve_status"] = "solved"
                self.solve_statistics["solve_time"] = self.solve_time_elapsed
                self.solve_statistics["k_history"] = k_history
                self.solve_statistics["lexicographic"] = stats
            self.model = best_model if best_model is not None else SimpleNamespace(k=best_k, solve_statistics={})
            self._solution = {key: val for key, val in best_solution.items() if not key.startswith("_") or key == "_paths_internal"}
            self.set_solved()
            return True
        if solve_status == "timeout":
            if incumbent is not None:
                self._incumbent_solution, self._incumbent_objective_value = incumbent
            elif best_solution is not None:
                self._incumbent_solution = {key: val for key, val in best_solution.items() if not key.startswith("_")}
                self._incumbent_objective_value = best_value
        return False

    def get_solution(self, remove_empty_paths=True):
        """Return merged solution, optionally removing empty paths."""
        if not self._is_componentized:
            raw_solution = super().get_solution(remove_empty_paths=False)
            self._solution = self._postprocess_solution_for_original_graph(raw_solution)
            return self._remove_empty_sequences(self._solution) if remove_empty_paths else self._solution

        self.check_is_solved()
        if self._solution is None:
            self._solution = self._merge_component_solutions(self._component_solutions or [])

        self._solution = self._postprocess_solution_for_original_graph(self._solution)

        return self._remove_empty_sequences(self._solution) if remove_empty_paths else self._solution

    def get_objective_value(self):
        """Return discordant-node count for the postprocessed solution."""
        self.check_is_solved()
        solution = self.get_solution(remove_empty_paths=False)
        return sum(solution.get("discordant_nodes", {}).values())

    def is_valid_solution(self) -> bool:
        """Validate transformed solution against original graph flow values."""
        self.check_is_solved()
        solution = self.get_solution(remove_empty_paths=False)
        if solution is None:
            return False

        sequence_key = "paths" if "paths" in solution else "walks"
        sequences = solution.get(sequence_key, [])
        weights = solution.get("weights", [])
        if len(sequences) != len(weights):
            return False

        if self._is_componentized:
            return all(component_model.is_valid_solution() for component_model in self._component_models) and self._is_solution_discordance_consistent(solution)

        return self._is_solution_discordance_consistent(solution)

    def _postprocess_solution_for_original_graph(self, solution: dict):
        """Scale solution weights back and recompute discordance labels on original flows."""
        if solution is None:
            return solution

        if solution.get("_weights_scaled_to_original", False):
            return solution

        processed_solution = deepcopy(solution)
        weights = processed_solution.get("weights", [])
        processed_solution["weights"] = [weight * self._flow_values_divisor for weight in weights]
        processed_solution["discordant_nodes"] = self._compute_discordant_nodes_for_solution(processed_solution)
        processed_solution["_weights_scaled_to_original"] = True
        return processed_solution

    def _compute_discordant_nodes_for_solution(self, solution: dict) -> dict:
        """Compute discordance labels from solution sequences and original node flows."""
        sequence_key = "paths" if "paths" in solution else "walks"
        sequences = solution.get(sequence_key, [])
        weights = solution.get("weights", [])

        covered_weight_per_node = {node: 0 for node in self._original_graph.nodes()}
        for sequence, weight in zip(sequences, weights):
            for node in sequence:
                if node in covered_weight_per_node:
                    covered_weight_per_node[node] += weight

        discordant_nodes = {}
        flow_attr = self._model_init_kwargs["flow_attr"]
        for node, data in self._original_graph.nodes(data=True):
            if flow_attr not in data:
                continue
            flow_value = data[flow_attr]
            if not isinstance(flow_value, numbers.Real):
                continue

            interval_lb = (1 - self._model_init_kwargs["discordance_tolerance"]) * flow_value
            interval_ub = (1 + self._model_init_kwargs["discordance_tolerance"]) * flow_value
            node_value = covered_weight_per_node.get(node, 0)
            inside_interval = interval_lb - 0.001 <= node_value <= interval_ub + 0.001
            discordant_nodes[node] = 0 if inside_interval else 1

        return discordant_nodes

    def _is_solution_discordance_consistent(self, solution: dict, tolerance: float = 0.001) -> bool:
        """Check that discordance labels match interval checks on original flows."""
        expected_discordant_nodes = self._compute_discordant_nodes_for_solution(solution)
        reported_discordant_nodes = solution.get("discordant_nodes", {})

        for node, expected_value in expected_discordant_nodes.items():
            reported_value = reported_discordant_nodes.get(node)
            if reported_value is None:
                return False
            if int(round(reported_value)) != expected_value:
                return False

        objective_value = self.get_objective_value()
        expected_objective = sum(expected_discordant_nodes.values())
        if abs(objective_value - expected_objective) > tolerance * max(1, len(expected_discordant_nodes)):
            return False

        return True

    def get_lowerbound_k(self):
        """Return lower bound used for the ``k`` search."""
        if not self._is_componentized:
            return super().get_lowerbound_k()

        return sum(component_graph.number_of_nodes() > 0 for component_graph in self._component_graphs)
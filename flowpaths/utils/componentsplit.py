"""
Helpers to solve a model separately on the weakly connected components of its graph.

Every source-to-sink path (or walk) of an st-graph lies in one weakly connected component of the graph without the
global source and sink. Therefore, the problems whose objective and constraints are sums over the edges and paths
decompose over these components:

- Minimum Flow Decomposition is additive: the minimum number of paths (walks) of the graph is the sum of the minimum
  numbers of paths (walks) of its components (see `MinFlowDecomp` and `MinFlowDecompCycles`).
- The models with a fixed number k of paths (walks), such as `kMinPathError` and `kLeastAbsErrors`, couple the
  components only through k: if component c receives k_c paths, then the objective is the sum of the objectives of
  the components. See `ComponentSplitModel` below.

The components are computed on the *internal* graph of the models (that is, after node expansion for node-weighted
graphs, and with the additional edges), and the sub-models are built on the components of the internal graph, as
edge-weighted graphs. So the solutions of the sub-models use the internal node names, and can be merged directly into
a solution of the whole model.
"""

import copy
import time
from collections import deque

import networkx as nx
from flowpaths.utils import automode

import flowpaths.utils as utils


class ComponentPartition:
    """
    The weakly connected components of a graph `G`, after removing the nodes in `hub_nodes`.

    Hub nodes are nodes that can connect several components without letting a path pass from one component to
    another, such as the global source and sink nodes that `NodeExpandedDiGraph` adds for additional start and end
    nodes. Every component receives (a copy of) the hub nodes that it can reach via hub nodes only.

    The components are sorted by the position of their first node in `G.nodes()`, and their nodes keep the order
    of `G.nodes()`.
    """

    def __init__(self, G: nx.DiGraph, hub_nodes=()):
        self.G = G
        self.hub_nodes = set(hub_nodes) & set(G.nodes())

        # Weakly connected components of G without the hub nodes (by BFS, since G can be a subclass of nx.DiGraph
        # whose constructor takes arguments, for which subgraph views cannot be created)
        self.node_to_component = dict()
        self.components = []
        for start in G.nodes():
            if start in self.hub_nodes or start in self.node_to_component:
                continue
            index = len(self.components)
            self.node_to_component[start] = index
            queue = deque([start])
            while queue:
                u = queue.popleft()
                for w in list(G.successors(u)) + list(G.predecessors(u)):
                    if w not in self.hub_nodes and w not in self.node_to_component:
                        self.node_to_component[w] = index
                        queue.append(w)
            self.components.append(None)
        component_nodes = [[] for _ in self.components]
        for v in G.nodes():
            if v in self.node_to_component:
                component_nodes[self.node_to_component[v]].append(v)
        self.components = component_nodes

        # The hub nodes reachable from each component via hub nodes only
        self.component_hubs = [set() for _ in self.components]
        if self.hub_nodes:
            for index, nodes in enumerate(self.components):
                queue = deque()
                for u in nodes:
                    for w in list(G.successors(u)) + list(G.predecessors(u)):
                        if w in self.hub_nodes and w not in self.component_hubs[index]:
                            self.component_hubs[index].add(w)
                            queue.append(w)
                while queue:
                    h = queue.popleft()
                    for w in list(G.successors(h)) + list(G.predecessors(h)):
                        if w in self.hub_nodes and w not in self.component_hubs[index]:
                            self.component_hubs[index].add(w)
                            queue.append(w)

    def __len__(self):
        return len(self.components)

    def edge_components(self, u, v) -> list:
        """
        Returns the list of the indices of the components containing edge `(u, v)`: one index, or the indices of
        all components having both endpoints as hub nodes, if both endpoints are hub nodes.
        """
        if u not in self.hub_nodes:
            return [self.node_to_component[u]]
        if v not in self.hub_nodes:
            return [self.node_to_component[v]]
        return [index for index, hubs in enumerate(self.component_hubs) if u in hubs and v in hubs]

    def edges_by_component(self, edges) -> list:
        """
        Distributes an iterable of edges of `G` over the components (edges not in `G` are dropped).
        Returns a list with one list of edges per component, in the order of `edges`.
        """
        result = [[] for _ in self.components]
        for (u, v) in edges:
            if not self.G.has_edge(u, v):
                continue
            for index in self.edge_components(u, v):
                result[index].append((u, v))
        return result

    def nodes_by_component(self, nodes) -> list:
        """Distributes an iterable of nodes of `G` (not hub nodes) over the components (other nodes are dropped)."""
        result = [[] for _ in self.components]
        for v in nodes:
            if v in self.node_to_component:
                result[self.node_to_component[v]].append(v)
        return result

    def constraints_by_component(self, constraints: list):
        """
        Distributes a list of subpath (or subset) constraints (every constraint is a list of edges of `G`) over the
        components. Returns a list with one list of constraints per component (in the order of `constraints`), or
        `None` if some constraint has an edge not in `G`, or has edges in more than one component (such a
        constraint couples components, if it does not need to be covered entirely).
        """
        result = [[] for _ in self.components]
        for constraint in constraints:
            indices = set()
            for edge in constraint:
                if not (isinstance(edge, tuple) and len(edge) == 2) or not self.G.has_edge(edge[0], edge[1]):
                    return None
                indices.update(self.edge_components(edge[0], edge[1]))
            if len(indices) != 1:
                return None
            result[indices.pop()].append(constraint)
        return result

    def component_graph(self, index: int, graph_id: str = None) -> nx.DiGraph:
        """
        Returns the component `index`, with its hub nodes, as a new `nx.DiGraph` (with copies of the node and edge
        attribute dictionaries).
        """
        nodes = self.components[index] + [h for h in self.G.nodes() if h in self.component_hubs[index]]
        node_set = set(nodes)
        H = nx.DiGraph()
        H.graph.update(self.G.graph)
        H.graph["id"] = graph_id if graph_id is not None else f"{utils.fpid(self.G)}_component{index}"
        H.add_nodes_from((v, self.G.nodes[v]) for v in nodes)
        H.add_edges_from((u, v, data) for u in nodes for v, data in self.G.adj[u].items() if v in node_set)
        return H


def merge_solve_statistics(statistics_list: list) -> dict:
    """
    Merges the `solve_statistics` dictionaries of the models solved on the components: sets are united, numbers are
    added (except for keys containing `largest` or starting with `max_`, whose maximum is taken, and keys starting
    with `avg_`, whose mean is taken), and other values are kept if they are equal in all dictionaries having the
    key (otherwise, the list of the values is stored).
    """
    merged = dict()
    keys = []
    for stats in statistics_list:
        for key in stats:
            if key not in merged:
                merged[key] = None
                keys.append(key)
    for key in keys:
        values = [stats[key] for stats in statistics_list if key in stats]
        if all(isinstance(value, set) for value in values):
            merged[key] = set().union(*values)
        elif all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
            if "largest" in key or key.startswith("max_"):
                merged[key] = max(values)
            elif key.startswith("avg_"):
                merged[key] = sum(values) / len(values)
            else:
                merged[key] = sum(values)
        elif all(value == values[0] for value in values):
            merged[key] = copy.copy(values[0])
        else:
            merged[key] = list(values)
    return merged


# Keys of optimization_options that refer to the whole graph, and thus are not passed to the models of the components
# (these models compute their own trusted edges, safe paths and lower bounds)
KEYS_NOT_PASSED_TO_COMPONENTS = (
    "trusted_edges_for_safety",
    "external_safe_paths",
    "external_solution_paths",
    "lowerbound_k",
    "preprocessing_cache",
    # The models of the components compute their own objective upper bounds (see utils/objectivebound.py)
    "objective_upper_bound_source",
    # The cutoff of NumPathsOptimization refers to the objective of the whole graph
    "objective_cutoff",
    "objective_target",
)


def component_optimization_options(optimization_options: dict) -> dict:
    """The optimization options of the models solved on the components: the given ones, without the keys referring
    to the whole graph, and without the component split (the components are not split again)."""
    options = {key: value for key, value in optimization_options.items() if key not in KEYS_NOT_PASSED_TO_COMPONENTS}
    options["optimize_with_component_split"] = False
    options["optimize_with_component_dp"] = False
    # The MFD step of the exact flows runs on the whole graph only (see utils/exactflow.py); the component models keep
    # the certificate by the heuristics
    if options.get("exact_flow_mfd_time_limit", 0):
        options["exact_flow_mfd_time_limit"] = 0
    return options


def restrict_walk_multiplicity_cap(options: dict, graph) -> dict:
    """Restrict an already validated edge-domain mapping to one component.

    A walk lies wholly in one weak component. Its traversal constraints are
    precisely the original constraints on that component's edges. Scalar caps
    continue to apply to all edges, including the child's boundary helpers.
    """
    result = dict(options)
    cap = result.get("walk_multiplicity_cap")
    if isinstance(cap, dict):
        result["walk_multiplicity_cap"] = {edge: bound for edge, bound in cap.items() if graph.has_edge(*edge)}
    return result


def as_weight_type(value, weight_type: type):
    """Casts a path weight to `weight_type` (a float is cast to int only if it is integral). The solutions of the
    components can have weights of different types, for example when a component is solved by the greedy algorithm of
    `kFlowDecomp` (which returns the flow values of the graph as weights)."""
    if weight_type == float:
        return float(value)
    if weight_type == int and float(value).is_integer():
        return int(value)
    return value


def remaining_time_limit(time_limit: float, start_time: float) -> float:
    """Returns the time left from a budget of `time_limit` seconds started at `start_time` (`time.perf_counter()`)."""
    return time_limit - (time.perf_counter() - start_time)


def has_source_and_sink(H: nx.DiGraph, additional_starts=(), additional_ends=()) -> bool:
    """Whether `H` has a node without in-coming edges or in `additional_starts`, and one without out-going edges
    or in `additional_ends` (that is, whether an st-graph can be built from it)."""
    has_source = any(H.in_degree(v) == 0 for v in H.nodes()) or any(v in H for v in additional_starts)
    has_sink = any(H.out_degree(v) == 0 for v in H.nodes()) or any(v in H for v in additional_ends)
    return has_source and has_sink


def constraint_min_weight(weight_type: type, min_weight, solver_options: dict) -> float:
    """The minimum weight of a path (walk) covering a constraint, as in the models (see
    `AbstractPathModelDAG._get_subpath_constraints_min_weight`)."""
    if min_weight is not None:
        return min_weight
    if weight_type == int:
        return 1
    import flowpaths.abstractpathmodeldag as pathmodel
    import flowpaths.utils.solverwrapper as sw
    return pathmodel.AbstractPathModelDAG.subpath_constraints_min_weight_tolerance_factor * (solver_options or {}).get("tolerance", sw.SolverWrapper.tolerance)


def max_flow_value(H: nx.DiGraph, flow_attr: str, edges_to_ignore) -> float:
    """The maximum flow value of the edges of `H` that are not ignored (`-inf` if there is none)."""
    ignored = set(edges_to_ignore)
    values = [data.get(flow_attr, 0) for u, v, data in H.edges(data=True) if (u, v) not in ignored]
    return max(values) if values else float("-inf")


def is_required_edge(data: dict, flow_attr: str) -> bool:
    """Whether an edge (not ignored) must be covered by some path of positive weight in a flow decomposition: its
    flow value is non-zero, or missing (then the models raise an error, as without the component split)."""
    return flow_attr not in data or data[flow_attr] != 0


def plan_flow_decomposition_split(
    G: nx.DiGraph,
    flow_attr: str,
    edges_to_ignore,
    constraints: list,
    hub_nodes=(),
    cyclic: bool = False,
    constraint_min_weight: float = 1,
) -> list:
    """
    Plans solving a (minimum) flow decomposition model on the weakly connected components of its internal graph `G`
    (after node expansion, for node-weighted graphs).

    Returns a dict with keys `"num_components"` (the number of components of `G`) and `"components"`, a list with one
    dict per component that needs paths (walks), with keys:

    - `"graph"`: the component as a new `nx.DiGraph`;
    - `"edges_to_ignore"`: the edges of `edges_to_ignore` in the component;
    - `"constraints"`: the subpath (subset) constraints in the component.

    A component needs paths if it has an edge that is not ignored and has a non-zero (or missing) flow value, or a
    constraint; the other components need no path of positive weight, and are dropped.

    Returns `None` (meaning: do not split) if `G` has one component, if no component needs paths, if some constraint
    has edges in several components (or edges not in `G`), or if solving a component alone would raise an error that
    the model on the whole graph does not raise:

    - (DAGs) a component without ignored edges that does not satisfy flow conservation (`kFlowDecomp` checks flow
      conservation only if no edge is ignored);
    - (graphs with cycles) a component needing walks without a source or a sink (no walk can reach it, so the model on
      the whole graph is infeasible);
    - a component with constraints whose maximum flow value (over the edges not ignored) is smaller than
      `constraint_min_weight`, the minimum weight of a path (walk) covering a constraint: the models bound the path
      weights by the maximum flow value of their graph, so the model of the component would be infeasible.

    With `hub_nodes` (the global source and sink nodes of a `NodeExpandedDiGraph` with additional start or end nodes),
    every component receives its own copy of the hub nodes, and the flow value of an edge between two hub nodes is set
    to the flow entering (exiting) the component through it, so that flow conservation holds as in `G`.
    """
    import flowpaths.utils.graphutils as gu

    partition = ComponentPartition(G, hub_nodes=hub_nodes)
    if len(partition) < 2:
        return None

    constraints_by_component = partition.constraints_by_component(constraints)
    if constraints_by_component is None:
        utils.logger.info(f"{__name__}: not splitting graph id = {utils.fpid(G)} into components, because a constraint is not inside one component")
        return None
    ignored_by_component = partition.edges_by_component(edges_to_ignore)

    plan = []
    for index in range(len(partition)):
        H = partition.component_graph(index)
        ignored = set(ignored_by_component[index])
        needs_paths = len(constraints_by_component[index]) > 0 or any(
            is_required_edge(data, flow_attr) for u, v, data in H.edges(data=True) if (u, v) not in ignored
        )
        if not needs_paths:
            continue
        if len(constraints_by_component[index]) > 0 and max_flow_value(H, flow_attr, ignored) < constraint_min_weight:
            utils.logger.info(f"{__name__}: not splitting graph id = {utils.fpid(G)}, because component {index} has constraints and a maximum flow value smaller than the minimum weight of a path covering them")
            return None
        if cyclic:
            if not has_source_and_sink(H):
                utils.logger.info(f"{__name__}: not splitting graph id = {utils.fpid(G)}, because component {index} has no source or no sink")
                return None
        else:
            _set_hub_edge_flows(H, flow_attr, partition.hub_nodes)
            if len(ignored) == 0 and not gu.check_flow_conservation(H, flow_attr):
                utils.logger.info(f"{__name__}: not splitting graph id = {utils.fpid(G)}, because component {index} does not satisfy flow conservation")
                return None
        plan.append({
            "graph": H,
            "edges_to_ignore": ignored_by_component[index],
            "constraints": constraints_by_component[index],
        })

    if len(plan) == 0:
        return None

    utils.logger.info(f"{__name__}: splitting graph id = {utils.fpid(G)} into {len(partition)} components, of which {len(plan)} need paths")
    return {"num_components": len(partition), "components": plan}


def _set_hub_edge_flows(H: nx.DiGraph, flow_attr: str, hub_nodes: set):
    # An edge (a, b) between hub nodes gets the flow exiting b to the non-hub nodes of H (e.g. the edge between the two
    # nodes of the global source of a NodeExpandedDiGraph), or else the flow entering a from them (the global sink).
    for a, b, data in H.edges(data=True):
        if a not in hub_nodes or b not in hub_nodes or flow_attr not in data:
            continue
        out_edges = [d for _, w, d in H.out_edges(b, data=True) if w not in hub_nodes]
        in_edges = [d for w, _, d in H.in_edges(a, data=True) if w not in hub_nodes]
        for edges in (out_edges, in_edges):
            if len(edges) > 0 and all(flow_attr in d for d in edges):
                data[flow_attr] = sum(d[flow_attr] for d in edges)
                break


def component_split_statistics(statistics_list: list, num_components: int, num_solved: int) -> dict:
    """Merged `solve_statistics` of the models solved on the components (see `merge_solve_statistics`), plus the
    number of components of the graph (`"component_split_components"`) and the number of components solved
    (`"component_split_components_solved"`)."""
    statistics = merge_solve_statistics([s for s in statistics_list if isinstance(s, dict)])
    statistics["component_split_components"] = num_components
    statistics["component_split_components_solved"] = num_solved
    return statistics


def solve_flow_decomposition_on_components(model, plan: dict, make_component_model, component_optimization_options: dict,
                                           sequences_key: str, time_statistic_key: str) -> bool:
    """
    Solves a minimum flow decomposition model (`MinFlowDecomp` or `MinFlowDecompCycles`, the `model`) on every weakly
    connected component of `plan` (see `plan_flow_decomposition_split`), within the remaining time budget of the model,
    and merges their solutions (the decomposition is additive over the components). Shared by the DAG and the cyclic
    versions.

    - `make_component_model(component, optimization_options, solver_options)` builds the model of a component (a model
      of the same class, with all its optimizations and lower bounds);
    - `sequences_key` is `"paths"` or `"walks"`;
    - `time_statistic_key` is the key of `solve_statistics` receiving the total solve time.

    The model must have `solver_options`, `time_limit`, `solve_time_elapsed`, `optimization_options`,
    `flow_attr_origin`, `weight_type` and (for node-weighted graphs) `G_internal`.
    """
    model._component_models = []
    component_solutions = []

    for index, component in enumerate(plan["components"]):
        component_solver_options = copy.deepcopy(model.solver_options)
        # (With no time limit, this is float("inf"), the default of the solver)
        component_solver_options["time_limit"] = model.time_limit - model.solve_time_elapsed
        # We never pass a non-positive time limit to the solver; if the time budget is exhausted, we stop.
        if component_solver_options["time_limit"] <= 0:
            utils.logger.info(f"{__name__}: time limit reached before solving component {index}")
            set_flow_decomposition_split_statistics(model, plan, time_statistic_key)
            return False
        options = restrict_walk_multiplicity_cap(component_optimization_options, component["graph"])
        component_model = make_component_model(component, options, component_solver_options)
        component_model.solve()
        model._component_models.append(component_model)
        if not component_model.is_solved():
            utils.logger.info(f"{__name__}: component {index} of graph id = {utils.fpid(model.G)} was not solved")
            set_flow_decomposition_split_statistics(model, plan, time_statistic_key)
            return False
        component_solutions.append(component_model.get_solution())

    # The solutions of the components are in the node names of the internal graph
    model._solution = {
        sequences_key: [sequence for solution in component_solutions for sequence in solution[sequences_key]],
        "weights": [as_weight_type(weight, model.weight_type) for solution in component_solutions for weight in solution["weights"]],
    }
    if model.flow_attr_origin == "node":
        model._solution[f"_{sequences_key}_internal"] = model._solution[sequences_key]
        model._solution[sequences_key] = model.G_internal.get_condensed_paths(model._solution[sequences_key])
    model.set_solved()
    set_flow_decomposition_split_statistics(model, plan, time_statistic_key)
    model.fd_model = None
    return True


def set_flow_decomposition_split_statistics(model, plan: dict, time_statistic_key: str):
    """The `solve_statistics` of a minimum flow decomposition model solved on its components (see above)."""
    model.solve_statistics = component_split_statistics(
        statistics_list=[component_model.solve_statistics for component_model in model._component_models],
        num_components=plan["num_components"],
        num_solved=sum(1 for component_model in model._component_models if component_model.is_solved()),
    )
    automode.record_report(model)
    model.solve_statistics[time_statistic_key] = model.solve_time_elapsed


# ----------------------------------------------------------------------------------------------------------------------
# Models with a fixed number k of paths (walks): kMinPathError, kLeastAbsErrors, their versions with cycles, and kLeastSquares
# ----------------------------------------------------------------------------------------------------------------------
#
# If component c receives k_c paths, then the objective is the sum over the components of their optimal objective with
# k_c paths, OPT_c(k_c). Every component c needs at least L_c paths (for kMinPathError, all edges with positive flow
# must be covered, so L_c is the width of c; for kLeastAbsErrors and kLeastSquares, L_c is 0, unless c has constraints, or every edge
# must be covered).
#
# - If k = sum_c L_c (for example, kMinPathError with k = None, i.e. k = width), then the only feasible allocation is
#   k_c = L_c, and every component is solved once ("forced" split, option `optimize_with_component_split`).
# - Otherwise, with the option `optimize_with_component_dp`, OPT_c(j) is computed for all needed j, and the best
#   allocation is found by a min-sum knapsack DP over the components. Since a path of weight 0 can be added to any
#   solution without changing its objective, OPT_c is non-increasing in j, and once OPT_c(j) = 0, the solutions for
#   larger j are obtained by padding with paths of weight 0.


class FixedKModelAdapter:
    """
    What the component split needs to know about one model class with a fixed number of paths (walks). A model opts in
    by returning an instance of a subclass from its hook `_component_split_adapter()` (see `_get_fixed_k_adapter`).
    The subclass implements `model_class()` and `submodel_kwargs(model, component)`, and sets the class attributes below.
    """

    cyclic = False
    zero_paths_allowed = False      # whether a component can receive no path (kLeastAbsErrors)
    per_path_zero_keys = ()         # keys of the solution with one value per path (besides "weights"), 0 when padding
    has_edge_errors = False

    @property
    def sequences_key(self):
        return "walks" if self.cyclic else "paths"

    @property
    def internal_key(self):
        return "_walks_internal" if self.cyclic else "_paths_internal"

    def constraints(self, model):
        return model.subset_constraints if self.cyclic else model.subpath_constraints

    def st_graph(self, H, starts, ends):
        if self.cyclic:
            import flowpaths.stdigraph as stdigraph
            return stdigraph.stDiGraph(H, additional_starts=starts, additional_ends=ends)
        import flowpaths.stdag as stdag
        return stdag.stDAG(H, additional_starts=starts, additional_ends=ends)

    def constrained_width(self, model, st, edges_to_ignore, constraints, solver_options):
        if self.cyclic:
            return st.get_width(
                edges_to_ignore=edges_to_ignore,
                subset_constraints=constraints,
                subset_constraints_coverage=model.subset_constraints_coverage,
                solver_options=solver_options,
            )
        return st.get_width(
            edges_to_ignore=edges_to_ignore,
            subpath_constraints=constraints,
            subpath_constraints_coverage=model.subpath_constraints_coverage,
            subpath_constraints_coverage_length=model.subpath_constraints_coverage_length,
            length_attr=model.length_attr,
            solver_options=solver_options,
        )

    def can_split(self, model, hook_args: dict) -> bool:
        return True

    def must_cover_all_edges(self, model) -> bool:
        return False

    def common_kwargs(self, model, component) -> dict:
        kwargs = dict(
            G=component.graph,
            flow_attr=model.flow_attr,
            flow_attr_origin="edge",
            weight_type=model.weight_type,
            elements_to_ignore=component.edges_to_ignore,
            error_scaling=component.error_scaling,
            additional_starts=component.additional_starts,
            additional_ends=component.additional_ends,
            additional_edges=component.additional_edges,
            additional_edges_lambda=model.additional_edges_lambda,
        )
        if self.cyclic:
            kwargs.update(
                subset_constraints=component.constraints,
                subset_constraints_coverage=model.subset_constraints_coverage,
                subset_constraints_min_weight=model.subset_constraints_min_weight,
            )
        else:
            kwargs.update(
                subpath_constraints=component.constraints,
                subpath_constraints_coverage=model.subpath_constraints_coverage,
                subpath_constraints_coverage_length=model.subpath_constraints_coverage_length,
                subpath_constraints_min_weight=model.subpath_constraints_min_weight,
                length_attr=model.length_attr,
            )
        return kwargs

    def submodel_kwargs(self, model, component) -> dict:
        raise NotImplementedError

    def uncovered_cost(self, factor: float, flow_value: float) -> float:
        """The objective term of an edge with error scaling `factor` that no path covers (models with zero_paths_allowed)."""
        return factor * flow_value

    def objective(self, submodel) -> float:
        """The objective value of a solved model of a component that the allocation DP minimizes."""
        return submodel.get_objective_value()


class kMinPathErrorAdapter(FixedKModelAdapter):
    per_path_zero_keys = ("slacks", "scaled_slacks")

    def model_class(self):
        from flowpaths.kminpatherror import kMinPathError
        return kMinPathError

    def can_split(self, model, hook_args):
        # With given weights, every weight can be used by at most one path, which couples the components
        return model.solution_weights_superset is None

    def submodel_kwargs(self, model, component):
        kwargs = self.common_kwargs(model, component)
        kwargs.update(path_length_ranges=model.path_length_ranges, path_length_factors=model.path_length_factors)
        if getattr(model, "coverage_decay", None) is not None:
            # notes/41: the decay factors of the edges of the component (in the names of the internal graph)
            kwargs.update(coverage_decay={e: f for e, f in model.coverage_decay.items() if component.graph_full.has_edge(*e)},
                          coverage_decay_anchor=model.coverage_decay_anchor)
        if getattr(model, "annotated_mode", False):
            # Annotated mode without annotated paths: the novelty terms and rules of the free paths of the component
            # (see flowpaths/utils/annotatedpaths.py, can_split; notes/52 §13)
            from flowpaths.utils import annotatedpaths
            kwargs.update(annotatedpaths.novelty_kwargs(model, set(component.graph_full.nodes())))
        return kwargs


class kLeastAbsErrorsAdapter(FixedKModelAdapter):
    zero_paths_allowed = True
    has_edge_errors = True

    def model_class(self):
        from flowpaths.kleastabserrors import kLeastAbsErrors
        return kLeastAbsErrors

    def can_split(self, model, hook_args):
        return model.solution_weights_superset is None

    def must_cover_all_edges(self, model):
        return model.cover_every_edge

    def submodel_kwargs(self, model, component):
        kwargs = self.common_kwargs(model, component)
        kwargs.update(cover_every_edge=model.cover_every_edge, trusted_edges_for_safety=component.trusted_edges)
        if getattr(model, "annotated_mode", False):
            # Annotated mode without annotated paths: the novelty terms and rules of the free paths of the component
            # (see flowpaths/utils/annotatedpaths.py, can_split)
            from flowpaths.utils import annotatedpaths
            kwargs.update(annotatedpaths.novelty_kwargs(model, set(component.graph_full.nodes())))
        return kwargs


class kLeastSquaresAdapter(FixedKModelAdapter):
    """
    kLeastSquares: the objective is the sum over the components of their (scaled) squared residuals, plus the penalty of
    their used additional edges. With the piecewise-linear approximation (HiGHS, or `exact=False`), the models of the
    components receive the breakpoints of the model of the whole graph as `least_squares_breakpoints`, so that they
    approximate every square in the same way, and the DP minimizes the sum of their piecewise-linear objective values:
    the split then has the optimum of the approximation of the whole graph. An uncovered edge costs $c_e f_e^2$ in both
    (the residual $f_e$ is a breakpoint).
    """
    zero_paths_allowed = True
    has_edge_errors = True

    def model_class(self):
        from flowpaths.kleastsquares import kLeastSquares
        return kLeastSquares

    def can_split(self, model, hook_args):
        # With given weights, every weight can be used by at most one path, which couples the components. With a given
        # objective_upper_bound, the residual ranges (and thus the breakpoints) of the approximation depend on it, and it
        # is not an upper bound for a single component
        return model.solution_weights_superset is None and (model.exact or model.objective_upper_bound is None)

    def must_cover_all_edges(self, model):
        return model.cover_every_edge

    def submodel_kwargs(self, model, component):
        kwargs = self.common_kwargs(model, component)
        kwargs.update(cover_every_edge=model.cover_every_edge, trusted_edges_for_safety=component.trusted_edges,
                      exact=model.exact)
        if not model.exact:
            kwargs["least_squares_breakpoints"] = model.get_residual_breakpoints_of_edges(component.basic_edges)
        return kwargs

    def uncovered_cost(self, factor, flow_value):
        return factor * flow_value * flow_value

    def objective(self, submodel):
        if submodel.exact:
            return submodel.get_objective_value()
        # The objective value of the piecewise-linear model (see kLeastSquares.solve())
        return submodel.solve_statistics["pwl_objective_value"]


class kMinPathErrorCyclesAdapter(FixedKModelAdapter):
    cyclic = True
    per_path_zero_keys = ("slacks",)

    def model_class(self):
        from flowpaths.kminpatherrorcycles import kMinPathErrorCycles
        return kMinPathErrorCycles

    def can_split(self, model, hook_args):
        # The trusted edges chosen by a percentile of the flow values of the whole graph cannot be passed to the
        # models of the components
        return hook_args.get("trusted_edges_for_safety_percentile", None) is None

    def submodel_kwargs(self, model, component):
        return self.common_kwargs(model, component)


class kLeastAbsErrorsCyclesAdapter(FixedKModelAdapter):
    cyclic = True
    zero_paths_allowed = True
    has_edge_errors = True

    def model_class(self):
        from flowpaths.kleastabserrorscycles import kLeastAbsErrorsCycles
        return kLeastAbsErrorsCycles

    def submodel_kwargs(self, model, component):
        kwargs = self.common_kwargs(model, component)
        # The trusted edges of the whole model (given, or chosen by a percentile of the flow values of the whole graph)
        kwargs.update(trusted_edges_for_safety=component.trusted_edges)
        return kwargs


def _get_fixed_k_adapter(model):
    """
    The adapter of a model with a fixed number of paths (walks), from its hook `_component_split_adapter()` (the models
    opt in to the component split by returning a `FixedKModelAdapter` there, and calling `setup_component_split(self)`
    at the end of their constructor), or `None`.
    """
    hook = getattr(model, "_component_split_adapter", None)
    adapter = hook() if callable(hook) else None
    # Only the exact classes: a subclass may have a different constructor
    if adapter is None or type(model) is not adapter.model_class():
        return None
    return adapter


class _Component:
    """One weakly connected component of the internal graph of a model with a fixed number of paths (walks)."""

    def __init__(self, index):
        self.index = index
        self.graph = None               # nx.DiGraph, without the additional edges
        self.graph_full = None          # nx.DiGraph, with the additional edges
        self.edges_to_ignore = []
        self.additional_edges = []
        self.constraints = []
        self.error_scaling = {}
        self.additional_starts = []
        self.additional_ends = []
        self.trusted_edges = []
        self.basic_edges = []           # edges that are neither ignored nor additional
        self.min_paths = 0              # every solution has at least this many paths in the component
        self.max_paths = None           # None: no limit; 0: the component cannot be reached by any path
        self.cost_without_paths = 0     # the objective of the component with no path (if allowed)


class ComponentSplitModel:
    """
    Solves a model with a fixed number k of paths (walks) on the weakly connected components of its internal graph,
    and merges the solutions (see the comments above). Created by `setup_component_split()`, which is called at the
    end of the constructors of the models, before creating the solver.
    """

    def __init__(self, model, adapter, components: list, num_components: int, allocation: list = None):
        self.model = model
        self.adapter = adapter
        self.components = components
        self.num_components = num_components
        self.forced = allocation is not None
        self.allocation = allocation
        self.submodels = dict()         # (component position, number of paths) -> model
        self.objectives = dict()        # (component position, number of paths) -> objective value, or None if infeasible
        self.status = "kNotset"
        self.objective_value = None
        self.parts = None               # (component, model or None, number of padding paths) in the solution
        self.time_limit = model.solver_options.get("time_limit", float("inf"))
        self.submodel_optimization_options = component_optimization_options(model.optimization_options)
        if adapter.cyclic:
            # With float weights, the walk multiplicity bounds of the models depend on the smallest positive flow value
            # of their graph: the models of the components use the value of the whole graph, as without the split
            self.submodel_optimization_options["walk_multiplicity_min_weight"] = model.get_walk_multiplicity_min_weight(
                model.G, model.flow_attr, model.edges_to_ignore, model.optimization_options, model.solver_options)
        if not self.forced:
            # In a loop over k (e.g. NumPathsOptimization), the models of the components with j paths, and their optimal
            # objective values, do not depend on k, and are shared through the cache of the loop
            from flowpaths.utils import preprocessingcache
            cache = preprocessingcache.cache_for_st_graph(model.optimization_options, model.G)
            if cache is not None:
                shared = cache.get("component_dp_models", lambda: {"submodels": dict(), "objectives": dict()}, anchor=model.G)
                self.submodels = shared["submodels"]
                self.objectives = shared["objectives"]
        if self.forced:
            # We build the models now, as the model on the whole graph would be built in its constructor
            for position, component in enumerate(components):
                if allocation[position] > 0:
                    self.submodels[(position, allocation[position])] = self._build_submodel(position, allocation[position], self.time_limit)

    def _build_submodel(self, position: int, k: int, time_limit: float):
        component = self.components[position]
        solver_options = dict(self.model.solver_options)
        if time_limit != float("inf") or "time_limit" in solver_options:
            solver_options["time_limit"] = time_limit
        kwargs = self.adapter.submodel_kwargs(self.model, component)
        return self.adapter.model_class()(
            k=k,
            optimization_options=restrict_walk_multiplicity_cap(self.submodel_optimization_options, component.graph_full),
            solver_options=solver_options,
            **kwargs,
        )

    def _remaining_time(self, start_time) -> float:
        return self.time_limit - (time.perf_counter() - start_time)

    def _solve_submodel(self, position: int, k: int, start_time) -> str:
        """Solves (building it if needed) the model of a component with k paths. Returns "optimal", "infeasible", or
        another status (e.g. the time limit was reached)."""
        key = (position, k)
        if key in self.objectives:
            # Solved before (in a loop over k, see __init__)
            return "optimal" if self.objectives[key] is not None else "infeasible"
        remaining = self._remaining_time(start_time)
        # We never pass a non-positive time limit to the solver; if the time budget is exhausted, we stop.
        if remaining <= 0:
            return "kTimeLimit"
        if key not in self.submodels:
            self.submodels[key] = self._build_submodel(position, k, remaining)
            remaining = self._remaining_time(start_time)
            if remaining <= 0:
                return "kTimeLimit"
        submodel = self.submodels[key]
        if self.time_limit != float("inf"):
            submodel.solver.set_time_limit(remaining)
        submodel.solve()
        if submodel.is_solved():
            self.objectives[key] = self.adapter.objective(submodel)
            return "optimal"
        status = submodel.solver.get_model_status()
        if status == "kInfeasible":
            self.objectives[key] = None
            return "infeasible"
        return status

    def solve(self) -> bool:
        start_time = time.perf_counter()
        # E56: the components share the time left of the model's budget, which started at its construction
        from flowpaths.utils import timebudget
        left = timebudget.remaining(self.model)
        if left < self.time_limit:
            self.time_limit = max(timebudget.MIN_TIME_LIMIT, left)
        self.status = "kNotset"
        if self.forced:
            ok = self._solve_forced(start_time)
        else:
            ok = self._solve_dp(start_time)
        self._set_statistics(start_time)
        if not ok:
            self.model._is_solved = False
            return False
        self._set_solution()
        self.status = "kOptimal"
        self.model._solution = self.solution
        self.model._is_solved = True
        self._set_statistics(start_time)
        utils.logger.info(f"{__name__}: solved graph id = {utils.fpid(self.model.G)} on {len(self.components)} components, allocation {self.allocation}, objective {self.objective_value}")
        return True

    def _solve_forced(self, start_time) -> bool:
        self.parts = []
        for position, component in enumerate(self.components):
            k = self.allocation[position]
            if k == 0:
                self.parts.append((component, None, 0))
                continue
            status = self._solve_submodel(position, k, start_time)
            if status != "optimal":
                self.status = "kInfeasible" if status == "infeasible" else status
                return False
            self.parts.append((component, self.submodels[(position, k)], 0))
        return True

    def _solve_dp(self, start_time) -> bool:
        k = self.model.k
        total_min = sum(c.min_paths for c in self.components)
        # best[position][j] = (objective, number of paths of the model used, or 0 for no path), for j paths
        best = []
        zero_tolerance = self.model.solver_options.get("tolerance", 1e-6)
        for position, component in enumerate(self.components):
            upper = k - (total_min - component.min_paths)
            if component.max_paths is not None:
                upper = min(upper, component.max_paths)
            best_position = dict()
            if component.min_paths == 0:
                best_position[0] = (component.cost_without_paths, 0)
            # The best (objective, number of paths) over the solved models with at least 1 and at most j paths
            current = None
            for j in range(max(1, component.min_paths), upper + 1):
                if current is not None and current[0] <= zero_tolerance:
                    # A solution with objective 0 stays optimal when padded with paths of weight 0
                    best_position[j] = current
                    continue
                status = self._solve_submodel(position, j, start_time)
                if status == "optimal":
                    objective = self.objectives[(position, j)]
                    if current is None or objective < current[0]:
                        current = (objective, j)
                elif status != "infeasible":
                    self.status = status
                    return False
                if current is not None:
                    best_position[j] = current
            best.append(best_position)

        # Min-sum knapsack DP over the components: dp[t] = (objective, allocation) with t paths in total
        dp = {0: (0, [])}
        for position in range(len(self.components)):
            new_dp = dict()
            for total, (objective, allocation) in dp.items():
                for j, (component_objective, _) in best[position].items():
                    if total + j > k:
                        continue
                    candidate = objective + component_objective
                    if total + j not in new_dp or candidate < new_dp[total + j][0]:
                        new_dp[total + j] = (candidate, allocation + [j])
            dp = new_dp
        if k not in dp:
            self.status = "kInfeasible"
            return False

        self.allocation = dp[k][1]
        self.parts = []
        for position, component in enumerate(self.components):
            j = self.allocation[position]
            _, model_paths = best[position][j]
            if model_paths == 0:
                self.parts.append((component, None, 0))
            else:
                self.parts.append((component, self.submodels[(position, model_paths)], j - model_paths))
        return True

    def _set_solution(self):
        adapter = self.adapter
        model = self.model
        zero = model.weight_type(0)
        sequences = []
        per_path = {"weights": []}
        for key in adapter.per_path_zero_keys:
            per_path[key] = []
        edge_errors = dict()
        objective_value = 0
        for component, submodel, padding in self.parts:
            if submodel is None:
                objective_value += component.cost_without_paths
                if adapter.has_edge_errors:
                    for (u, v) in component.basic_edges:
                        f = component.graph.edges[u, v][model.flow_attr]
                        # Integer path weights do not make observed residuals
                        # integral. With no path, the actual residual is f.
                        edge_errors[(u, v)] = float(f)
                continue
            objective_value += submodel.get_objective_value()
            if adapter.cyclic:
                solution = submodel.get_solution(remove_empty_walks=False)
            else:
                solution = submodel.get_solution(remove_empty_paths=False)
            sequences += [list(seq) for seq in solution[adapter.sequences_key]]
            sequences += [list(solution[adapter.sequences_key][0]) for _ in range(padding)]
            for key in per_path:
                if key in solution:
                    per_path[key] += list(solution[key]) + [zero if key != "scaled_slacks" else 0.0] * padding
            if adapter.has_edge_errors:
                edge_errors.update(solution["edge_errors"])

        self.objective_value = objective_value
        solution = dict()
        if model.flow_attr_origin == "node":
            solution[adapter.internal_key] = sequences
            solution[adapter.sequences_key] = model.G_internal.get_condensed_paths(sequences)
        else:
            solution[adapter.sequences_key] = sequences
        solution["weights"] = per_path["weights"]
        for key in adapter.per_path_zero_keys:
            if key == "scaled_slacks" and len(getattr(model, "path_length_factors", [])) == 0:
                continue
            solution[key] = per_path[key]
        if adapter.has_edge_errors:
            solution["edge_errors"] = edge_errors
        self.solution = solution

    def _set_statistics(self, start_time):
        solved = [m for m in self.submodels.values() if m.is_solved()]
        statistics = component_split_statistics(
            statistics_list=[m.solve_statistics for m in solved],
            num_components=self.num_components,
            num_solved=len(solved),
        )
        statistics["component_split_mode"] = "forced" if self.forced else "dp"
        statistics["component_split_models_solved"] = len(solved)
        statistics["component_split_time"] = time.perf_counter() - start_time
        statistics["model_status"] = self.status
        statistics[f"milp_solver_status_for_num_paths_{self.model.k}"] = self.status
        if not isinstance(statistics.get("optimizations_applied"), set):
            statistics["optimizations_applied"] = set()
        self.model.solve_statistics = statistics
        automode.record_report(self.model)

    def get_objective_value(self):
        self.model.check_is_solved()
        return self.objective_value

    def get_adapter_objective_value(self):
        """The sum of the objective values minimized by the allocation DP (see `FixedKModelAdapter.objective()`) of the
        parts of the solution (for kLeastSquares with the piecewise-linear approximation, its objective value)."""
        self.model.check_is_solved()
        return sum(component.cost_without_paths if submodel is None else self.adapter.objective(submodel)
                   for component, submodel, _ in self.parts)

    def is_valid_solution(self) -> bool:
        if not self.model.is_solved():
            return False
        if len(self.solution[self.adapter.sequences_key]) != self.model.k:
            return False
        return all(submodel.is_valid_solution() for _, submodel, _ in self.parts if submodel is not None)


class _ComponentSplitSolverStatus:
    """Stands in for the `solver` attribute of a model solved on its components (see `ComponentSplitModel`), so that
    `model.solver.get_model_status()` and `model.solver.get_objective_value()` work as for the other models."""

    def __init__(self, split: ComponentSplitModel):
        self._split = split
        self.external_solver = split.model.solver_options.get("external_solver", "highs")

    def get_model_status(self, raw=False):
        return self._split.status

    def get_objective_value(self):
        return self._split.objective_value

    def has_feasible_solution(self) -> bool:
        return self._split.status == "kOptimal"


def setup_component_split(model, **hook_args) -> bool:
    """
    Called by the constructors of `kMinPathError`, `kLeastAbsErrors`, `kLeastSquares`, `kMinPathErrorCycles` and
    `kLeastAbsErrorsCycles` after processing their input, and before creating their solver. If the model can be
    solved on the weakly connected components of its internal graph (see the options `optimize_with_component_split`
    and `optimize_with_component_dp`), it sets `model._component_split` to a `ComponentSplitModel` and returns `True`;
    the model then does not create its own solver. Otherwise, it returns `False`.
    """
    model._component_split = None
    adapter = _get_fixed_k_adapter(model)
    if adapter is None:
        return False
    optimization_options = model.optimization_options
    use_split = optimization_options.get("optimize_with_component_split", ComponentSplitDefaults.optimize_with_component_split)
    use_dp = optimization_options.get("optimize_with_component_dp", ComponentSplitDefaults.optimize_with_component_dp)
    if not (use_split or use_dp):
        return False
    # With partially used subpath constraints the requirement couples the components (see flowpaths/utils/subpathused.py)
    from flowpaths.utils import subpathused
    if subpathused.is_relaxed(model):
        model.solve_statistics["component_split_status"] = "skipped: partially used subpath constraints"
        return False
    if not adapter.can_split(model, hook_args):
        return False
    if optimization_options.get("external_solution_paths", None) is not None:
        return False

    planned = _plan_fixed_k_components(model, adapter)
    if planned is None:
        return False
    components, num_components = planned

    k = model.k
    total_min = sum(c.min_paths for c in components)
    if total_min < k and any(len(c.constraints) > 0 for c in components):
        # The lower bounds of the components with constraints may be too weak: compute the constrained ones
        if not _set_constrained_min_paths(model, adapter, components):
            return False
        total_min = sum(c.min_paths for c in components)

    if total_min > k:
        # No allocation is feasible; the model on the whole graph reports it
        return False
    if total_min == k:
        allocation = [c.min_paths for c in components]
        if any(c.max_paths is not None and a > c.max_paths for c, a in zip(components, allocation)):
            return False
        split = ComponentSplitModel(model, adapter, components, num_components, allocation=allocation)
    elif use_dp:
        if not any(c.max_paths is None for c in components):
            return False
        split = ComponentSplitModel(model, adapter, components, num_components, allocation=None)
    else:
        return False

    model._component_split = split
    model.solver = _ComponentSplitSolverStatus(split)
    utils.logger.info(f"{__name__}: graph id = {utils.fpid(model.G)} will be solved on {len(components)} of its {num_components} components ({'forced allocation' if split.forced else 'DP over the components'})")
    return True


class ComponentSplitDefaults:
    """Default values of the component split options for the models with a fixed number of paths (walks)."""
    optimize_with_component_split = True
    optimize_with_component_dp = False


def _plan_fixed_k_components(model, adapter):
    """Returns (the components needing paths, the number of components), or None if the model is not split."""
    G = model.G_internal
    partition = ComponentPartition(G)
    if len(partition) < 2:
        return None

    constraints_by_component = partition.constraints_by_component(adapter.constraints(model))
    if constraints_by_component is None:
        return None
    additional_edges = set(model.additional_edges)
    ignored_by_component = partition.edges_by_component(model.edges_to_ignore)
    additional_by_component = partition.edges_by_component(additional_edges)
    starts_by_component = partition.nodes_by_component(model.G.additional_starts)
    ends_by_component = partition.nodes_by_component(model.G.additional_ends)
    trusted = getattr(model, "trusted_edges_for_safety", None) if adapter.has_edge_errors else None
    trusted_by_component = partition.edges_by_component(trusted or [])
    error_scaling = model.edge_error_scaling
    flow_attr = model.flow_attr
    cover_all = adapter.must_cover_all_edges(model)
    min_weight = constraint_min_weight(
        model.weight_type,
        model.subset_constraints_min_weight if adapter.cyclic else model.subpath_constraints_min_weight,
        model.solver_options,
    )

    components = []
    for index in range(len(partition)):
        component = _Component(index)
        H_full = partition.component_graph(index)
        ignored = set(ignored_by_component[index])
        additional = set(additional_by_component[index])
        component.edges_to_ignore = [e for e in ignored_by_component[index] if e not in additional]
        component.additional_edges = list(additional_by_component[index])
        component.constraints = constraints_by_component[index]
        component.error_scaling = {e: f for e, f in error_scaling.items() if isinstance(e, tuple) and len(e) == 2 and H_full.has_edge(*e)}
        component.additional_starts = starts_by_component[index]
        component.additional_ends = ends_by_component[index]
        component.trusted_edges = [e for e in trusted_by_component[index] if e not in additional]
        component.basic_edges = [(u, v) for u, v in H_full.edges() if (u, v) not in ignored and (u, v) not in additional]
        H = H_full.copy()
        H.remove_edges_from(additional)
        component.graph = H
        component.graph_full = H_full

        required = [(u, v) for (u, v) in component.basic_edges if is_required_edge(H_full.edges[u, v], flow_attr)]
        must_cover = component.basic_edges if cover_all else ([] if adapter.zero_paths_allowed else required)
        component.cost_without_paths = sum(
            adapter.uncovered_cost(error_scaling.get((u, v), 1), H_full.edges[u, v].get(flow_attr, 0)) for (u, v) in component.basic_edges
        ) if adapter.zero_paths_allowed else 0
        needs_paths = len(component.constraints) > 0 or len(must_cover) > 0
        if not needs_paths and component.cost_without_paths == 0:
            # The component needs no path (and has objective 0 without paths)
            continue
        if len(component.constraints) > 0 and max_flow_value(H_full, flow_attr, ignored) < min_weight:
            # The models bound the path weights (and errors, slacks) by k times the maximum flow value of their graph,
            # which would not allow a path of weight min_weight covering the constraints in the component
            return None

        if not has_source_and_sink(H_full, component.additional_starts, component.additional_ends):
            if needs_paths:
                # No path can reach the component, so the model on the whole graph is infeasible
                return None
            component.max_paths = 0
            component.min_paths = 0
            components.append(component)
            continue

        if len(must_cover) > 0:
            st = adapter.st_graph(H_full, component.additional_starts, component.additional_ends)
            ignore_for_width = set(st.source_sink_edges) | ignored | additional
            if not cover_all:
                ignore_for_width |= st.get_zero_flow_edges(flow_attr)
            component.min_paths = st.get_width(edges_to_ignore=list(ignore_for_width))
        component.min_paths = max(component.min_paths, 1 if len(component.constraints) > 0 else 0)
        components.append(component)

    if len(components) == 0:
        return None
    return components, len(partition)


def _set_constrained_min_paths(model, adapter, components) -> bool:
    """Sets the minimum number of paths of the components with constraints to their constrained width. Returns False
    if it cannot be computed (e.g. the time limit was reached)."""
    cover_all = adapter.must_cover_all_edges(model)
    for component in components:
        if len(component.constraints) == 0 or component.max_paths == 0:
            continue
        st = adapter.st_graph(component.graph_full, component.additional_starts, component.additional_ends)
        ignored = set(component.edges_to_ignore) | set(component.additional_edges) | set(st.source_sink_edges)
        if adapter.zero_paths_allowed and not cover_all:
            # Only the constraints must be covered
            ignored |= set(st.edges())
        elif not cover_all:
            ignored |= st.get_zero_flow_edges(model.flow_attr)
        try:
            # E56: within the time left of the model's budget (see utils/timebudget.py)
            from flowpaths.utils import timebudget
            width = adapter.constrained_width(model, st, list(ignored), component.constraints,
                                              timebudget.solver_options(model, model.solver_options))
        except ValueError:
            return False
        if width is None:
            return False
        component.min_paths = max(component.min_paths, int(round(width)))
    return True

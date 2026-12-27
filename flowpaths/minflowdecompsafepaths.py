import numbers
import time
from decimal import Decimal
from fractions import Fraction

import networkx as nx
import flowpaths.stdag as stdag
import flowpaths.kflowdecomp as kflowdecomp
import flowpaths.minflowdecomp as minflowdecomp
import flowpaths.utils as utils
import flowpaths.utils.graphutils as gu
import flowpaths.utils.safetyflowdecomp as sfd
import flowpaths.utils.solverwrapper as sw
import flowpaths.utils.weighttype as weighttype


class _Stop(Exception):
    """Ends the search without a proof; the argument is the value of `solve_statistics["status"]`."""


def _fraction(value) -> Fraction:
    # (Fraction does not accept all numpy types, for example np.float32)
    return Fraction(value if isinstance(value, (numbers.Rational, float, Decimal)) else float(value))


class MinFlowDecompSafePaths:
    """
    Computes all maximal *safe paths* of the minimum flow decompositions of a DAG: the maximal paths that are contained in
    some path of **every** decomposition of the flow into `k` weighted paths, where `k` is the minimum number of paths
    (or a given number).
    """

    # The type of the weights for weight_type="auto" and integer input values. The parameter is resolved by MinFlowDecomp
    # (on its graph, see __init__), so this is always the type of that class.
    auto_weight_type_on_integer_data = minflowdecomp.MinFlowDecomp.auto_weight_type_on_integer_data

    SCHEMES = ("pool", "top-down")
    GROUP_TESTS = ("any", "max")

    # The optimization options of the kFlowDecomp model that keep, up to the order of the paths, ALL decompositions into at
    # most k paths. No other option is passed to the model of the group tests. In particular, these are left out:
    # - optimize_with_greedy, external_solution_paths: they answer with one decomposition, without a model;
    # - external_safe_paths: the paths of a caller are not proven here;
    # - optimize_with_symmetry_breaking_lexicographic_paths, allow_empty_paths, objective_cutoff: not needed.
    _EXACT_OPTIONS = frozenset({
        "optimize_with_flow_safe_paths",
        "optimize_with_safe_paths",
        "optimize_with_safe_sequences",
        "optimize_with_safe_zero_edges",
        "optimize_with_subpath_constraints_as_safe_sequences",
        "optimize_with_safety_as_subpath_constraints",
        "optimize_with_safety_from_largest_antichain",
        "safe_lists_selection",
        "safe_lists_selection_time_limit",
        "optimize_with_lp_tightening_constraints",
        "optimize_with_constraint_gap_filling",
        "optimize_with_tight_weight_bounds",
        "optimize_with_product_flow_conservation",
        "product_flow_conservation_families",
        "optimize_with_unitig_contraction",
        "optimize_with_weight_order_rules",
        "weight_order_rules",
    })

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        k: int = None,
        flow_attr_origin: str = "edge",
        weight_type: type = "auto",
        subpath_constraints: list = [],
        subpath_constraints_coverage: float = 1.0,
        subpath_constraints_coverage_length: float = None,
        subpath_constraints_min_weight: float = None,
        length_attr: str = None,
        elements_to_ignore: list = [],
        additional_starts: list = [],
        additional_ends: list = [],
        scheme: str = "pool",
        group_test: str = "any",
        confirm_solver_options: dict = None,
        optimization_options: dict = {},
        solver_options: dict = {},
    ):
        """
        Initialize the computation of the safe paths. The graph, the flow, the constraints and the ignored elements are
        those of [Minimum Flow Decomposition](minimum-flow-decomposition.md), with the same meaning.

        Parameters
        ----------
        - `G : nx.DiGraph`

            The input directed acyclic graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html).

        - `flow_attr : str`

            The attribute name from where to get the flow values on the edges (or nodes, see `flow_attr_origin`).

        - `k : int`, optional

            The number of paths of the decompositions. Default is `None`: the minimum number of paths, which is computed
            first with [MinFlowDecomp](minimum-flow-decomposition.md). If a larger `k` is given, then the safe paths are those of all
            decompositions into **at most** `k` paths of positive weight.

        - `flow_attr_origin : str`, optional

            `"edge"` (default) or `"node"`: whether the flow values are on the edges or on the nodes, see
            [the documentation](node-expanded-digraph.md).

        - `weight_type : type`, optional

            The type of the path weights: `int`, `float`, or `"auto"` (default), which means `int` if all input values are integers
            and `float` otherwise, see [Weight type](weight-type.md). The two types define different sets of decompositions (and
            possibly different values of `k`), and thus different safe paths.

        - `subpath_constraints`, `subpath_constraints_coverage`, `subpath_constraints_coverage_length`, `subpath_constraints_min_weight`, `length_attr`, optional

            The subpath constraints that every decomposition must satisfy, see [subpath constraints](subpath-constraints.md).
            `subpath_constraints_min_weight` must be positive.

        - `elements_to_ignore : list`, optional

            List of edges (or nodes, if `flow_attr_origin` is `"node"`) whose flow values are ignored. See [ignoring edges](ignoring-edges.md).

        - `additional_starts`, `additional_ends : list`, optional

            Nodes where the paths can also start or end, only with `flow_attr_origin = "node"`. See
            [additional start/end nodes](additional-start-end-nodes.md).

        - `scheme : str`, optional

            How the safe paths are searched (the result is the same):

            - `"pool"` (default): keeps the maximal windows of the paths of one decomposition that are contained in all decompositions
            found so far, and asks for a decomposition avoiding at least one of them, until there is none.
            - `"top-down"`: the scheme AllMaxSafe-TopDown of [Dias et al. (2023)](https://doi.org/10.1093/bioinformatics/btad640), for comparison.

        - `group_test : str`, optional

            The (M)ILP that tests a group of paths: `"any"` (default) asks for a decomposition avoiding at least one of them;
            `"max"` for a decomposition avoiding as many of them as possible (as in Dias et al.).

        - `confirm_solver_options : dict`, optional

            If given, every answer "no decomposition avoids any of these paths" (this makes the paths safe, and it is the only
            answer that cannot be checked) must be confirmed by a second solver with these solver options, for example
            `{"external_solver": "gurobi"}`. Default is `None`: no confirmation. The time limit is that of `solver_options`.

        - `optimization_options : dict`, optional

            Optimization options, see [the documentation](solver-options-optimizations.md). They are used when computing the first
            decomposition; the models of the group tests use only those that keep all decompositions.

        - `solver_options : dict`, optional

            Solver options, see [the documentation](solver-options-optimizations.md). `time_limit` is the limit for the entire `solve()`.

        Raises
        ------
        - `ValueError`

            - If `scheme`, `group_test` or `k` are not valid, or if `subpath_constraints_min_weight` is not positive.
            - In all cases in which [MinFlowDecomp](minimum-flow-decomposition.md) raises it (e.g. a graph with cycles, or without flow conservation).
        """
        if scheme not in self.SCHEMES:
            utils.logger.error(f"{__name__}: scheme must be one of {self.SCHEMES}, not {scheme!r}")
            raise ValueError(f"scheme must be one of {self.SCHEMES}, not {scheme!r}")
        if group_test not in self.GROUP_TESTS:
            utils.logger.error(f"{__name__}: group_test must be one of {self.GROUP_TESTS}, not {group_test!r}")
            raise ValueError(f"group_test must be one of {self.GROUP_TESTS}, not {group_test!r}")
        if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k <= 0):
            utils.logger.error(f"{__name__}: k must be a positive integer or None, not {k!r}")
            raise ValueError(f"k must be a positive integer or None, not {k!r}")
        if subpath_constraints_min_weight is not None and subpath_constraints_min_weight <= 0:
            # A path of weight 0 is not a path of the decomposition, so it cannot be the witness of a constraint here
            utils.logger.error(f"{__name__}: subpath_constraints_min_weight must be positive, not {subpath_constraints_min_weight}")
            raise ValueError(f"subpath_constraints_min_weight must be positive, not {subpath_constraints_min_weight}")

        self.scheme = scheme
        self.group_test = group_test
        self.solver_options = dict(solver_options or {})
        self.confirm_solver_options = None if confirm_solver_options is None else dict(confirm_solver_options)
        self.optimization_options = dict(optimization_options or {})
        self.time_limit = self.solver_options.get("time_limit", sw.SolverWrapper.time_limit)
        self.k = k
        self._given_k = k

        # MinFlowDecomp checks the input, and expands the graphs with flow values on nodes. Everything below is on its
        # graph self._G (its nodes are strings).
        self.mfd_model = minflowdecomp.MinFlowDecomp(
            G=G,
            flow_attr=flow_attr,
            flow_attr_origin=flow_attr_origin,
            weight_type=weight_type,
            subpath_constraints=subpath_constraints,
            subpath_constraints_coverage=subpath_constraints_coverage,
            subpath_constraints_coverage_length=subpath_constraints_coverage_length,
            subpath_constraints_min_weight=subpath_constraints_min_weight,
            length_attr=length_attr,
            elements_to_ignore=elements_to_ignore,
            additional_starts=additional_starts,
            additional_ends=additional_ends,
            optimization_options=self.optimization_options,
            solver_options=self.solver_options,
        )
        self.flow_attr = flow_attr
        self.flow_attr_origin = flow_attr_origin
        self.weight_type, self.weight_type_reason = self.mfd_model.weight_type, self.mfd_model.weight_type_reason
        # (the solver chosen by MinFlowDecomp, also for the models of the group tests)
        self.solver_options = dict(self.mfd_model.solver_options)
        self.external_solver, self.external_solver_reason = self.mfd_model.external_solver, self.mfd_model.external_solver_reason
        self._G = self.mfd_model.G
        if not nx.is_directed_acyclic_graph(self._G):
            utils.logger.error(f"{__name__}: The input graph is not acyclic.")
            raise ValueError("The input graph is not acyclic.")
        self._ignored = set(self.mfd_model.edges_to_ignore)
        for u, v, data in self._G.edges(data=True):
            if (u, v) not in self._ignored and not data.get(flow_attr, -1) >= 0:
                utils.logger.error(f"{__name__}: The edge ({u}, {v}) has no non-negative flow value, and it is not ignored.")
                raise ValueError(f"The edge ({u}, {v}) has no non-negative flow value, and it is not ignored.")
        if len(self._ignored) == 0 and not gu.check_flow_conservation(self._G, flow_attr):
            utils.logger.error(f"{__name__}: The graph G does not satisfy flow conservation.")
            raise ValueError("The graph G does not satisfy flow conservation.")
        self._flow = {
            (u, v): _fraction(data[flow_attr])
            for u, v, data in self._G.edges(data=True) if (u, v) not in self._ignored
        }

        self._status = None
        self._paths = None
        self._weights = None
        self._safe = []        # proven safe paths (tuples of nodes of self._G)
        self._unproven = []    # paths whose safety was not decided
        self.solve_statistics = weighttype.model_statistics(self)

    # ------------------------------------------------------------------------------------------------ results
    def solve(self) -> bool:
        """
        Computes the safe paths.

        Returns
        -------
        - `bool`

            `True` if the answer is complete, i.e. `get_safe_paths()` returns **all** maximal safe paths. `False` otherwise;
            `solve_statistics["status"]` then says why, and `get_safe_paths()` returns the paths proven to be safe.

        `solve_statistics` has the following keys:

        - `"status"`: `"complete"`; `"time_limit"`; `"infeasible"` (there is no decomposition into `k` paths);
        `"unverified"` (a decomposition returned by the solver is not one, exactly computed); `"solver_error"` (the solver
        ended in an unexpected way, or called a model infeasible that has a solution).
        - `"k"`: the number of paths; `"mfd_time"`, `"safety_time"`: the time in seconds for the first decomposition, and for the rest.
        - `"num_group_tests"`, and `"group_tests"`: for every (M)ILP solved, a dict with the number of paths tested, whether a
        decomposition avoiding some of them was found (`None` if undecided), and the time in seconds.
        - `"unexpected_solver_status"`: the status of the solver, only if `"status"` is `"solver_error"`.
        - `"num_rejected_decompositions"`: solutions of the solver that were proven not to be decompositions, and then excluded.
        - `"num_false_infeasible"`: how many times HiGHS reported the model of a test as infeasible, although it has a solution;
        it is then solved again without presolve.
        - `"num_overturned"`: answers "all safe" of the main solver for which the second solver (`confirm_solver_options`)
        found a counterexample.
        - `"weight_type"`, `"weight_type_reason"`: the type of the weights, and why it was chosen.
        """
        self._start = time.perf_counter()
        stats = self.solve_statistics = {
            "status": None, "k": self._given_k, "mfd_time": None, "safety_time": None, "num_group_tests": 0, "group_tests": [],
            "num_rejected_decompositions": 0, "num_false_infeasible": 0, "num_overturned": 0,
            **weighttype.model_statistics(self),
        }
        self.k = self._given_k
        self._safe, self._unproven, self._paths, self._weights = [], [], None, None
        self._testers = {}
        try:
            try:
                self._compute_first_decomposition()
            finally:
                stats["mfd_time"] = time.perf_counter() - self._start
            self._flow_safe = self._compute_flow_safe_paths(self._paths)
            self._safe = list(self._flow_safe)
            if self.scheme == "pool":
                self._search_with_pool()
            else:
                self._search_top_down()
            stats["status"] = "complete"
            self._unproven = []
        except _Stop as stop:
            stats["status"] = str(stop)
            if self._paths is None and stats["status"] != "infeasible":
                # Every path of positive excess flow is safe for all decompositions, whatever their number of paths
                self._safe = self._compute_flow_safe_paths(self._any_paths())
        self._safe = _maximal(self._safe)
        self._unproven = [path for path in _maximal(self._unproven) if not any(_contains(q, path) for q in self._safe)]
        stats["safety_time"] = time.perf_counter() - self._start - stats["mfd_time"]
        self._status = stats["status"]
        utils.logger.info(f"{__name__}: status {self._status}, k = {self.k}, {len(self._safe)} safe paths, "
                          f"{stats['num_group_tests']} group tests")
        return self.is_solved()

    def is_solved(self) -> bool:
        """`True` if all maximal safe paths were computed."""
        return self._status == "complete"

    def get_safe_paths(self) -> list:
        """
        The safe paths, as lists of nodes; none is contained in another one.

        If `is_solved()`, these are all the maximal safe paths. Otherwise, these are the paths that were **proven** to be safe
        (at least the maximal paths safe for all flow decompositions of any number of paths, unless `k` is infeasible):
        each of them is safe, but it may not be maximal, and others may be missing.
        """
        self._check_solve_called()
        return self._to_input_graph(self._safe)

    def get_unproven_paths(self) -> list:
        """
        If the computation is not complete, the candidates that remained undecided: every safe path is contained in a path
        of `get_safe_paths()` or of this list, but the paths of this list (and their subpaths) are **not** known to be safe.
        This is empty if `is_solved()`, or if no decomposition is known (every path is then a candidate).
        """
        self._check_solve_called()
        return self._to_input_graph(self._unproven)

    def get_solution(self) -> dict:
        """
        A dictionary with the keys:

        - `"safe_paths"`: as `get_safe_paths()`;
        - `"complete"`: as `is_solved()`;
        - `"k"`: the number of paths of the decompositions (`None` if it was not found);
        - `"paths"`, `"weights"`: one decomposition into (at most) `k` paths (`None` if it was not found).
        """
        self._check_solve_called()
        return {
            "safe_paths": self.get_safe_paths(),
            "complete": self.is_solved(),
            "k": self.k,
            "paths": None if self._paths is None else self._to_input_graph(self._paths, keep_all=True),
            "weights": None if self._weights is None else list(self._weights),
        }

    def _check_solve_called(self):
        if self._status is None:
            utils.logger.error(f"{__name__}: Call the solve method first.")
            raise Exception("The safe paths are not computed. Call the `solve` method first.")

    def _to_input_graph(self, paths: list, keep_all: bool = False) -> list:
        if self.flow_attr_origin == "node":
            # A maximal window of the expanded graph consists of entire nodes (v.0 has one out-edge, to v.1, which has one
            # in-edge). The artificial start / end nodes of additional_starts / additional_ends are removed here.
            condensed = [tuple(path) for path in self._G.get_condensed_paths(paths)]
            paths = condensed if keep_all else _maximal([path for path in condensed if len(path) > 0])
        return [list(path) for path in paths]

    def _time_left(self) -> float:
        left = self.time_limit - (time.perf_counter() - self._start)
        if left <= 0:
            raise _Stop("time_limit")
        return left

    # ------------------------------------------------------------------------------------------------ first decomposition
    def _compute_first_decomposition(self):
        """Sets `self.k`, `self._paths` and `self._weights` (one verified decomposition, paths of positive weight only)."""
        if self._given_k is None:
            model = self.mfd_model
            model.time_limit = self._time_left()
            if not model.solve():
                if not self._time_is_over() and not self._mfd_is_infeasible():
                    last_model = getattr(model, "fd_model", None)
                    self.solve_statistics["unexpected_solver_status"] = (
                        None if getattr(last_model, "solver", None) is None else last_model.solver.get_model_status())
                    raise _Stop("solver_error")
                raise _Stop("time_limit" if self._time_is_over() else "infeasible")
            # (the paths in the expanded graph, for flow values on nodes)
            solution = model.get_solution()
        else:
            model = self._build_model(self._given_k, dict(self.optimization_options), self.solver_options)
            if not model.is_solved() and not model.solve():
                status = model.solver.get_model_status()
                if status == sw.SolverWrapper.infeasible_status:
                    raise _Stop("infeasible")
                if status == "kTimeLimit":
                    raise _Stop("time_limit")
                self.solve_statistics["unexpected_solver_status"] = status
                raise _Stop("solver_error")
            solution = model.get_solution(remove_empty_paths=True)
        paths = [tuple(path) for path in solution.get("_paths_internal", solution["paths"])]
        paths, weights, _ = self._verify(paths, solution["weights"])
        if paths is None:
            raise _Stop("unverified")
        self._paths, self._weights = paths, weights
        if self._given_k is None:
            self.k = self.solve_statistics["k"] = len(paths)

    def _time_is_over(self) -> bool:
        # (a solver can stop slightly before its limit)
        return time.perf_counter() - self._start >= 0.95 * self.time_limit

    def _mfd_is_infeasible(self) -> bool:
        # MinFlowDecomp stops without a solution, and not at its time limit, either because no number of paths has one (e.g.
        # fractional flow values with integer weights), or at an unexpected status, recorded in the last model
        lower = self.mfd_model.solve_statistics.get("mfd_lowerbound_k", None)
        return lower is not None and lower >= self._G.number_of_edges() + len(self.mfd_model.subpath_constraints)

    def _build_model(self, k: int, optimization_options: dict, solver_options: dict):
        mfd = self.mfd_model
        solver_options = dict(solver_options)
        if self.time_limit != float("inf"):
            solver_options["time_limit"] = self._time_left()
        return kflowdecomp.kFlowDecomp(
            G=self._G,
            flow_attr=self.flow_attr,
            k=k,
            weight_type=self.weight_type,
            subpath_constraints=mfd.subpath_constraints,
            subpath_constraints_coverage=mfd.subpath_constraints_coverage,
            subpath_constraints_coverage_length=mfd.subpath_constraints_coverage_length,
            subpath_constraints_min_weight=mfd.subpath_constraints_min_weight,
            length_attr=mfd.length_attr,
            elements_to_ignore=list(self._ignored),
            optimization_options=optimization_options,
            solver_options=solver_options,
        )

    # ------------------------------------------------------------------------------------------------ verification
    def _verify(self, paths: list, weights: list) -> tuple:
        """
        Checks a decomposition returned by a solver with exact arithmetic. Returns `(paths, weights, False)` for the paths of
        positive weight and their exact weights, or `(None, None, refuted)` if the check failed, where `refuted` tells whether
        it is proven that no weights make these paths a decomposition.
        """
        for path in paths:
            if len(path) < 2 or any(not self._G.has_edge(u, v) for u, v in zip(path, path[1:])):
                return None, None, False
        rounded = [round(w) for w in weights] if self.weight_type is int else [Fraction(w) for w in weights]
        candidate, refuted = rounded, False
        if not self._is_decomposition(paths, candidate):
            candidate, refuted = _exact_weights(paths, self._flow, rounded, self.weight_type is int)
            if candidate is None or not self._is_decomposition(paths, candidate):
                if refuted and self.weight_type is float and self._is_approximate_decomposition(paths, weights):
                    # The flow values are floats that are not exactly conserved: only an approximate check is possible
                    candidate = list(weights)
                else:
                    return None, None, refuted
        positive = [i for i, w in enumerate(candidate) if w > 0]
        return ([paths[i] for i in positive],
                [int(candidate[i]) if self.weight_type is int else float(candidate[i]) for i in positive], False)

    def _is_decomposition(self, paths: list, weights: list) -> bool:
        if any(w < 0 for w in weights):
            return False
        total = dict.fromkeys(self._flow, 0)
        for path, w in zip(paths, weights):
            for e in zip(path, path[1:]):
                if e in total:
                    total[e] += w
        return all(total[e] == f for e, f in self._flow.items()) and self._satisfies_constraints(paths, weights)

    def _is_approximate_decomposition(self, paths: list, weights: list) -> bool:
        if all(f.denominator == 1 for f in self._flow.values()):
            return False
        total = dict.fromkeys(self._flow, 0.0)
        for path, w in zip(paths, weights):
            for e in zip(path, path[1:]):
                if e in total:
                    total[e] += w
        tolerance = 10 * self.solver_options.get("tolerance", sw.SolverWrapper.tolerance) * max(1, len(paths))
        largest = max([1.0] + [float(f) for f in self._flow.values()])
        return (all(w >= -tolerance for w in weights) and self._satisfies_constraints(paths, weights, tolerance)
                and all(abs(total[e] - float(f)) <= tolerance * largest for e, f in self._flow.items()))

    def _satisfies_constraints(self, paths: list, weights: list, tolerance: float = 0) -> bool:
        mfd = self.mfd_model
        min_weight = mfd.subpath_constraints_min_weight
        if min_weight is None:
            min_weight = 1 if self.weight_type is int else 0
        edges_of_paths = [set(zip(path, path[1:])) for path, w in zip(paths, weights) if w > 0 and w >= min_weight * (1 - 1e-6) - tolerance]
        for constraint in mfd.subpath_constraints:
            if mfd.subpath_constraints_coverage_length is None:
                length = {tuple(e): 1 for e in constraint}
                coverage = mfd.subpath_constraints_coverage
            else:
                length = {tuple(e): self._G.edges[tuple(e)].get(mfd.length_attr, 1) for e in constraint}
                coverage = mfd.subpath_constraints_coverage_length
            required = sum(length.values()) * coverage - 1e-6
            if not any(sum(l for e, l in length.items() if e in edges) >= required for edges in edges_of_paths):
                return False
        return True

    # ------------------------------------------------------------------------------------------------ paths known to be safe
    def _compute_flow_safe_paths(self, paths: list) -> list:
        """
        The maximal subpaths of `paths` with positive excess flow: they are safe for all flow decompositions (of any number of
        paths). The flow of an ignored edge is only known to lie between 0 and the flow through its neighbours.
        """
        H = nx.DiGraph()
        for u, v in self._G.edges:
            if (u, v) in self._flow:
                H.add_edge(u, v, lb=self._flow[(u, v)], ub=self._flow[(u, v)])
        for u, v in self._ignored:
            if not self._G.has_edge(u, v):
                continue
            upper = [float("inf")]
            if self._G.in_degree(u) > 0 and all((x, u) in self._flow for x in self._G.predecessors(u)):
                upper.append(sum(self._flow[(x, u)] for x in self._G.predecessors(u)))
            if self._G.out_degree(v) > 0 and all((v, y) in self._flow for y in self._G.successors(v)):
                upper.append(sum(self._flow[(v, y)] for y in self._G.successors(v)))
            H.add_edge(u, v, lb=0, ub=min(upper))
        # (a path of positive weight has no edge of flow 0)
        paths = [path for path in paths if all(H.edges[e]["ub"] > 0 for e in zip(path, path[1:]))]
        safe = sfd.compute_inexact_flow_decomp_safe_paths(H, "lb", "ub", paths)
        return _maximal([tuple([path[0][0]] + [v for _, v in path]) for path in safe])

    def _any_paths(self) -> list:
        # Paths that cover the edges, when no decomposition is known: the greedy decomposition if there is one
        if len(self._ignored) == 0:
            paths, _ = stdag.stDAG(self._G).decompose_using_max_bottleneck(self.flow_attr)
            return [tuple(path) for path in paths]
        paths, covered = [], set()
        usable = nx.DiGraph([e for e in self._G.edges if self._flow.get(e, 1) > 0])
        for edge in usable.edges:
            if edge in covered:
                continue
            path = list(edge)
            while usable.out_degree(path[-1]) > 0:
                path.append(max(usable.successors(path[-1]), key=lambda y: self._flow.get((path[-1], y), 0)))
            while usable.in_degree(path[0]) > 0:
                path.insert(0, max(usable.predecessors(path[0]), key=lambda x: self._flow.get((x, path[0]), 0)))
            covered.update(zip(path, path[1:]))
            paths.append(tuple(path))
        return paths

    def _is_known_safe(self, path: tuple) -> bool:
        return any(_contains(q, path) for q in self._flow_safe)

    # ------------------------------------------------------------------------------------------------ schemes
    def _search_with_pool(self):
        """
        Invariant: every safe path is contained in some path of `windows`. It holds at first, since a safe path is contained in
        a path of the first decomposition, and it is kept, since it is also contained in a path of every new one. When no
        decomposition avoids any of the windows, all of them are safe, so they are exactly the maximal safe paths.
        Every new decomposition avoids some window, which is then replaced by proper subpaths, so the search ends.
        """
        windows = _maximal(self._paths)
        while True:
            self._unproven = windows
            unknown = [w for w in windows if not self._is_known_safe(w)]
            if len(unknown) == 0:
                break
            paths = self._find_decomposition_avoiding(unknown)
            if paths is None:
                break
            windows = _common_windows(windows, paths)
        self._safe = windows

    def _search_top_down(self):
        """Algorithms 1 and 2 of Dias et al. (2023). The triple `(i, l, r)` is the window `self._paths[i][l:r]`."""
        windows = {(i, 0, len(path)) for i, path in enumerate(self._paths)}

        def path_of(window):
            return self._paths[window[0]][window[1]:window[2]]
        while len(windows) > 0:
            self._unproven = [path_of(t) for t in windows]
            unknown = {path_of(t) for t in windows if not self._is_known_safe(path_of(t))}
            unsafe = set()
            while len(unknown) > 0:
                paths = self._find_decomposition_avoiding(sorted(unknown))
                if paths is None:
                    break
                avoided = {w for w in unknown if not any(_contains(q, w) for q in paths)}
                unsafe |= avoided
                unknown -= avoided
            too_long = {t for t in windows if path_of(t) in unsafe}
            self._safe += [path_of(t) for t in windows - too_long]
            # A window is tested next only if every window of its path that is longer by one node is unsafe
            windows = {(i, l + 1, r) for i, l, r in too_long if r == len(self._paths[i]) or (i, l + 1, r + 1) in too_long}
            windows |= {(i, l, r - 1) for i, l, r in too_long if l == 0 or (i, l - 1, r - 1) in too_long}
            windows = {(i, l, r) for i, l, r in windows if r - l >= 2}

    # ------------------------------------------------------------------------------------------------ group tests
    def _find_decomposition_avoiding(self, windows: list):
        """
        The paths of a verified decomposition into at most k paths that does not contain at least one of `windows`, or `None`
        if there is no such decomposition (all windows are safe). Raises `_Stop` if this could not be decided.
        """
        paths = self._tester("main").test(windows)
        if paths is None and self.confirm_solver_options is not None:
            paths = self._tester("confirm").test(windows)
            if paths is not None:
                self.solve_statistics["num_overturned"] += 1
                utils.logger.warning(f"{__name__}: the second solver found a decomposition whose existence was denied by the first one.")
        return paths

    def _tester(self, name: str):
        if name not in self._testers:
            solver_options = self.solver_options
            if name == "confirm":
                solver_options = {k: v for k, v in self.solver_options.items() if k in ("threads", "tolerance")}
                solver_options.update(self.confirm_solver_options)
            self._testers[name] = _GroupTester(self, solver_options)
        return self._testers[name]


class _GroupTester:
    """
    The (M)ILP of the group tests: the model `kFlowDecomp` for k paths, whose solutions are all decompositions into at most k
    paths of positive weight, plus the rows of the paths under test.

    For every path P under test, a binary variable `avoided[P]` can be 1 only if no solution path contains P:
    `sum(x[e, i] for e in P) <= |P| - avoided[P]` for all i. The test maximizes either their number, or a binary variable that
    is at most their sum. In both cases the model always has a solution (any decomposition), so a solver that reports
    "infeasible" has made an error, which is detected; it is never taken as a proof of safety. (HiGHS is then run once more
    without presolve.) The model is built once: after a
    test, its variables `avoided` are fixed to 0, which makes its rows redundant.

    Paths of weight 0 (possible if k is not minimum) do not matter: a decomposition that avoids P has a solution in which they
    are copies of paths of positive weight. In the other direction, the decomposition returned has only paths of positive weight.
    """

    def __init__(self, owner: MinFlowDecompSafePaths, solver_options: dict):
        self.owner = owner
        options = {key: value for key, value in owner.optimization_options.items() if key in owner._EXACT_OPTIONS}
        options["optimize_with_greedy"] = False
        self.model = owner._build_model(owner.k, options, solver_options)
        # (done by the method solve() of the models, which is not called here)
        self.model._finalize_product_flow_conservation()
        self.solver = self.model.solver
        self.num_tests = 0
        self.num_cuts = 0
        self.without_presolve = False
        self.solver_options = solver_options

    def test(self, windows: list):
        owner = self.owner
        start = time.perf_counter()
        record = {"num_paths": len(windows), "avoided": None, "time": None}
        owner.solve_statistics["num_group_tests"] += 1
        owner.solve_statistics["group_tests"].append(record)
        variables = self._add_windows(windows)
        try:
            while True:
                paths, retry = self._solve_once(windows)
                if not retry:
                    break
            record["avoided"] = paths is not None
            return paths
        finally:
            for variable in variables:
                self.solver.queue_fix_variable(variable, 0)
            record["time"] = time.perf_counter() - start

    def _add_windows(self, windows: list) -> list:
        solver, model, t = self.solver, self.model, self.num_tests
        self.num_tests += 1
        avoided = solver.add_variables(list(range(len(windows))), name_prefix=f"avoided_{t}_", lb=0, ub=1, var_type="binary")
        for j, window in enumerate(windows):
            # (with the unitig contraction, several edges of the window can be one edge of the model)
            edges = list(dict.fromkeys(model.contraction.get_model_edge(e) for e in zip(window, window[1:])))
            for i in range(model.k):
                solver.add_constraint(
                    solver.quicksum(model._model_edge_vars[(u, v, i)] for u, v in edges) + avoided[j] <= len(edges),
                    name=f"avoid_{t}_{j}_{i}")
        variables = [avoided[j] for j in range(len(windows))]
        if self.owner.group_test == "max":
            solver.set_objective(solver.quicksum(variables), sense="maximize")
            return variables
        some = solver.add_variables([0], name_prefix=f"some_avoided_{t}_", lb=0, ub=1, var_type="binary")[0]
        solver.add_constraint(some - solver.quicksum(variables) <= 0, name=f"some_avoided_{t}")
        solver.set_objective(solver.quicksum([some]), sense="maximize")
        return variables + [some]

    def _solve_once(self, windows: list) -> tuple:
        """`(paths, False)`, `(None, False)` if all windows are safe, or `(None, True)` if the test must be repeated."""
        owner, solver, model = self.owner, self.solver, self.model
        left = owner._time_left()
        if left != float("inf"):
            solver.set_time_limit(left)
        solver.optimize()
        status = solver.get_model_status()
        without_presolve, self.without_presolve = self.without_presolve, False
        if without_presolve:
            solver.solver.setOptionValue("presolve", self.solver_options.get("presolve", sw.SolverWrapper.presolve))
        elif status == sw.SolverWrapper.infeasible_status and solver.external_solver == "highs":
            # A known error of the MIP presolve of HiGHS (seen with 1.15.1 and 1.16.1): the model has a solution
            utils.logger.warning(f"{__name__}: HiGHS reported a feasible model as infeasible; it is solved again without presolve")
            owner.solve_statistics["num_false_infeasible"] += 1
            self.without_presolve = True
            solver.solver.setOptionValue("presolve", "off")
            return None, True
        if status not in ("kOptimal", "kTimeLimit"):
            owner.solve_statistics["unexpected_solver_status"] = status
            utils.logger.error(f"{__name__}: unexpected solver status {status} in a group test (the model has a solution)")
            raise _Stop("solver_error")
        if status == "kTimeLimit" and not solver.has_feasible_solution():
            raise _Stop("time_limit")
        try:
            edge_values = solver.get_values(model._model_edge_vars, binary_values=True)
            weights = list(solver.get_values({i: model.path_weights_vars[i] for i in range(model.k)}).values())
            paths = [tuple(path) for path in model._decode_solution_paths_from_values(edge_values)]
        except Exception as error:
            # e.g. a value that is not binary up to the tolerance
            utils.logger.error(f"{__name__}: the solution of a group test cannot be read: {error}")
            raise _Stop("time_limit" if status == "kTimeLimit" else "unverified")
        if all(any(_contains(path, w) for path in paths) for w in windows):
            # No window is avoided: this is the optimum, or the best solution within the time limit
            if status == "kTimeLimit":
                raise _Stop("time_limit")
            if solver.get_objective_value() > 0.5:
                raise _Stop("unverified")
            return None, False
        paths, _, refuted = owner._verify(paths, weights)
        if paths is not None:
            return paths, False
        if not refuted:
            raise _Stop("unverified")
        # A false solution, within the tolerances of the solver: exclude exactly these k paths, and repeat
        owner.solve_statistics["num_rejected_decompositions"] += 1
        ones = [key for key, value in edge_values.items() if value == 1]
        solver.add_constraint(solver.quicksum(model._model_edge_vars[key] for key in ones) <= len(ones) - 1,
                              name=f"rejected_{self.num_cuts}")
        self.num_cuts += 1
        return None, True


# ---------------------------------------------------------------------------------------------------- helpers
def _contains(path: tuple, window: tuple) -> bool:
    """Whether `window` is a contiguous part of `path` (a path of a DAG has no repeated node)."""
    try:
        i = path.index(window[0])
    except ValueError:
        return False
    return path[i:i + len(window)] == window


def _maximal(paths: list) -> list:
    """The paths that are not contained in another one, without duplicates, sorted."""
    result = []
    for path in sorted(set(paths), key=len, reverse=True):
        if not any(_contains(q, path) for q in result):
            result.append(path)
    return sorted(result)


def _common_windows(windows: list, paths: list) -> list:
    """The maximal paths that are contained both in a path of `windows` and in one of `paths` (with at least one edge)."""
    edges_of_paths = [set(zip(path, path[1:])) for path in paths]
    common = set()
    for w in windows:
        for edges in edges_of_paths:
            # the edges of w in a path of a DAG that are consecutive in w are also consecutive in that path
            start = 0
            for i in range(1, len(w) + 1):
                if i == len(w) or (w[i - 1], w[i]) not in edges:
                    if i - start >= 2:
                        common.add(w[start:i])
                    start = i
    return _maximal(common)


def _exact_weights(paths: list, flow: dict, approximate: list, integer: bool) -> tuple:
    """
    Solves exactly the linear system "the weights of the paths through every edge of `flow` sum up to its flow", with
    `approximate` as the values of the free weights. Returns `(weights, False)`, or `(None, refuted)`, where `refuted` tells
    whether it is proven that the system has no non-negative (integer, if `integer`) solution.
    """
    through = {}
    for i, path in enumerate(paths):
        for e in zip(path, path[1:]):
            if e in flow:
                through.setdefault(e, set()).add(i)
    rows = {}
    for e, f in flow.items():
        if rows.setdefault(frozenset(through.get(e, ())), f) != f:
            return None, True
    n = len(paths)
    reduced = {}  # pivot column -> row (coefficients, right-hand side)
    for columns, f in rows.items():
        row = [Fraction(int(i in columns)) for i in range(n)] + [Fraction(f)]
        for pivot, other in reduced.items():
            if row[pivot] != 0:
                factor = row[pivot]
                row = [a - factor * b for a, b in zip(row, other)]
        pivot = next((i for i in range(n) if row[i] != 0), None)
        if pivot is None:
            if row[n] != 0:
                return None, True
            continue
        row = [a / row[pivot] for a in row]
        for other_pivot, other in reduced.items():
            if other[pivot] != 0:
                factor = other[pivot]
                reduced[other_pivot] = [a - factor * b for a, b in zip(other, row)]
        reduced[pivot] = row
    weights = [Fraction(w) for w in approximate]
    for pivot, row in reduced.items():
        weights[pivot] = row[n] - sum(row[i] * weights[i] for i in range(n) if i != pivot and row[i] != 0)
    if any(w < 0 for w in weights) or (integer and any(w.denominator != 1 for w in weights)):
        return None, len(reduced) == n
    return weights, False

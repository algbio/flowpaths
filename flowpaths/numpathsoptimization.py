import time
import copy
import inspect
import flowpaths.abstractpathmodeldag as pathmodel
import flowpaths.abstractwalkmodeldigraph as walkmodel
import flowpaths.utils as utils
import flowpaths.utils.solverwrapper as sw
from flowpaths.utils import preprocessingcache
from flowpaths.utils import warmstart

class NumPathsOptimization(pathmodel.AbstractPathModelDAG, walkmodel.AbstractWalkModelDiGraph):
    # We inherit both abstract bases so this optimizer can wrap either DAG path
    # models or cyclic walk models while exposing a unified API.
    
    # Default values of the optimization options read by this class (from the optimization_options of the models)
    optimize_with_cache_across_k = True
    optimize_with_mip_start_from_previous_k = False
    # The delta stopping rule decided with bounds (see _delta_threshold): the static default, and the value in the auto
    # mode (optimization_options={"mode": "auto"} of the models)
    optimize_with_delta_bounds = False
    optimize_with_delta_bounds_in_auto_mode = True

    # Storing some status names
    solved_status_name = "solved"
    timeout_status_name = "timeout"
    unbounded_status_name = "unbounded"
    infeasible_status_name = "infeasible"

    def __init__(
        self,
        model_type,
        stop_on_first_feasible: bool = None,
        stop_on_delta_abs: float = None,
        stop_on_delta_rel: float = None,
        stop_on_infeasible_on_delta: bool = True,
        min_num_paths: int = 1,
        max_num_paths: int = 2**64,
        time_limit: float = float("inf"),
        **kwargs,
    ):
        """
        This is a generic class to find the "best" number of path/walks for optimization
        problems implemented using `AbstractPathModelDAG` or
        `AbstractWalkModelDiGraph`, and parameterized by the number of
        paths/walks considered.
        The class iterates over a range of `k` values, creating and
        solving a model for each path/walk count until one of the stopping conditions is met.
        
        Parameters
        ----------

        - `model_type`

            The type of the model used for optimization.

        - `stop_on_first_feasible : bool`, optional

            If True, the optimization process stops as soon as a feasible solution is found.
            Default is None.

        - `stop_on_delta_abs` : float, optional

            The threshold for change (in absolute value) in objective value between iterations to determine stopping the optimization.
            Default is `None`.

        - `stop_on_delta_rel` : float, optional

            The relative threshold for change (in absolute value) in objective value between iterations to determine stopping the optimization. 
            This is computed as the difference in objective value between iterations divided by the objective value of the previous iteration.
            Default is `None`. For [k-Least Absolute Errors](k-least-absolute-errors.md) and
            [k-Least Squares](k-least-squares.md) we recommend 0.3 (see
            [choosing the stopping threshold](numpathsoptimization.md#choosing-the-stopping-threshold)).

            !!! warning "Pass at least one stopping criterion"
                At least one of the stopping criterion must be set: `stop_on_first_feasible`, `stop_on_delta_abs`, `stop_on_delta_rel`.

        - `stop_on_infeasible_on_delta : bool`, optional

            If True (default), and a delta-based stopping mode is enabled
            (`stop_on_delta_abs` or `stop_on_delta_rel`), stop immediately and
            report infeasible when an iteration becomes infeasible (including
            the first tried iteration). Exception: with subpath (or subset)
            constraints, the infeasible iterations before the first feasible one
            are skipped, since the constraints may need more paths.

        - `min_num_paths : int`, optional

            Minimum number of paths/walks to be considered in the optimization.
            Default is 1. The class will also call `get_lowerbound_k()` on the
            `model_type` and the provided arguments to get a better lower bound.

        - `max_num_paths : int`, optional
            
            Maximum number of paths/walks to be computed.
            Default is `2**64`.

        - `time_limit : float`, optional
            
            Time limit (in seconds) for the optimization process.
            Default is `float("inf")`.

        - `**kwargs`

            The keyword arguments to be passed to the model. 

            !!! warning "Note"
                
                Do not pass the parameter `k` here, as it will be handled by the internal optimization process.

            !!! tip "Objective upper bounds"

                If the model has a parameter `objective_upper_bound` and a method `get_objective_upper_bound_for_more_paths()`
                (for example [k-Least Absolute Errors](k-least-absolute-errors.md)), then the objective value of the solution
                for k paths/walks is passed as `objective_upper_bound` to the model for k + 1 paths/walks (adding a path/walk
                of weight 0 to it gives a solution with k + 1 paths/walks of the same objective value), unless a smaller one
                is passed in `**kwargs`.

            !!! tip "Deciding the delta stopping rule with bounds"

                With `stop_on_delta_abs` or `stop_on_delta_rel`, the rule at k + 1 compares the optimum OPT(k + 1) with the
                optimum OPT(k): it stops (and returns the solution for k) iff OPT(k + 1) >= tau, where tau = OPT(k) -
                `stop_on_delta_abs`, or (1 - `stop_on_delta_rel`) OPT(k) (the smaller of the two if both are set), since
                OPT(k + 1) <= OPT(k) for the models above. If the optimization option `"optimize_with_delta_bounds"` of
                the models is true (default: true in the auto mode, `"mode": "auto"`, false otherwise), this is decided
                with bounds, with the same outcome: (1) if a lower bound valid for every k (the model's
                `get_objective_lowerbound_for_any_k()`, e.g. the distance from the flow values to the nearest flow for
                kLeastAbsErrors) is at least tau, the rule holds without solving the model for k + 1; (2) otherwise the
                model for k + 1 is solved with the objective cutoff tau (the optimization option `"objective_cutoff"`): if
                no solution of objective at most tau exists, the solver stops as soon as its bound proves it, and the rule
                holds; otherwise the solver returns the optimum OPT(k + 1), and the rule is applied to it as before (it
                fails, and OPT(k + 1) is the reference of the next comparison).

        Raises
        ------

        - `ValueError`

            If none of the stopping criteria (`stop_on_first_feasible`, `stop_on_delta_abs`, or
            `stop_on_delta_rel`) is provided (i.e., all are `None`).
        """
       
        self.model_type = model_type
        self.stop_on_first_feasible = stop_on_first_feasible
        self.stop_on_delta_abs = stop_on_delta_abs
        self.stop_on_delta_rel = stop_on_delta_rel
        self.stop_on_infeasible_on_delta = stop_on_infeasible_on_delta
        self.min_num_paths = min_num_paths
        self.max_num_paths = max_num_paths
        self.time_limit = time_limit
        self.solve_time_start = None
        self.kwargs = kwargs

        # We allow only one of the stopping criteria to be set
        if (stop_on_first_feasible is None) and (stop_on_delta_abs is None) and (stop_on_delta_rel is None):
            raise ValueError(
                "At least one of the stopping criteria must be set: stop_on_first_feasible, stop_on_delta_abs, stop_on_delta_rel"
            )
        
        if 'k' in self.kwargs:
            raise ValueError("Do not pass the parameter `k` in the keyword arguments of NumPathsOptimization. This will be iterated over internally to find the best number of paths/walks according to the stopping criteria.")
        
        # Whether the objective value of the solution for k paths/walks can be passed as an upper bound to the model for k + 1
        self._pass_objective_upper_bound = self._model_accepts_objective_upper_bound()

        self.lowerbound_k = None
        self._preprocessing_cache = None
        self._solution = None
        self._incumbent_solution = None
        self._incumbent_objective_value = None
        self.solve_statistics = None
        self._is_solved = False

        utils.logger.info(f"{__name__}: created NumPathsOptimization with model_type = {model_type}")

    def _model_accepts_objective_upper_bound(self) -> bool:
        if not hasattr(self.model_type, "get_objective_upper_bound_for_more_paths"):
            return False
        if getattr(self.model_type, "objective_upper_bound_requires_annotated_paths", False) \
                and self.kwargs.get("annotated_paths") is None:
            return False
        try:
            parameters = inspect.signature(self.model_type.__init__).parameters
        except (TypeError, ValueError):
            return False
        return "objective_upper_bound" in parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())

    def _get_unfiltered_solution_from_model(self, model):
        """
        Retrieve solution from wrapped model without removing empty paths/walks,
        regardless of whether the model exposes `remove_empty_paths` or
        `remove_empty_walks`.
        """

        try:
            return model.get_solution(remove_empty_paths=False)
        except TypeError:
            pass

        try:
            return model.get_solution(remove_empty_walks=False)
        except TypeError:
            pass

        return model.get_solution()

    def solve(self) -> bool:
        """
        Attempts to solve the optimization problem by iterating over a range of `k` values, creating and
        solving a model for each count until one of the stopping conditions is met.
        The method iterates from the maximum between the minimum allowed paths and a lower bound (via
        `get_lowerbound_k()` of the model) to the maximum allowed paths. For each iteration:

        - Creates a model instance with the current number of paths/walks (`k`).
        - Solves the model, and checks if it has been successfully solved.
        - Applies various stopping criteria including:

            - `stop_on_first_feasible`: stops at the first feasible solution.
            - `stop_on_delta_abs`: stops if the absolute change in the objective value between iterations is
                less than or equal to the `stop_on_delta_abs` value.
            - `stop_on_delta_rel`: stops if the relative change in the objective value between iterations is
                less than or equal to the `stop_on_delta_rel` value.

        - Stops if the elapsed time exceeds the designated time limit.

        Upon termination, the method sets the overall solve status:

        - If no feasible solution was found, the status is marked as infeasible.
        - If the process did not exceed the time limit but no other stopping condition was met, the status
            is marked as unbounded.
        - If any of the stopping criteria (feasible or delta conditions) were satisfied, the status is set as solved.

        If a valid solution is found, it stores the solution, updates solve statistics and the model,
        marks the problem as solved, and returns `True`. Otherwise, it returns `False`.
        
        Returns
        -------

        - `bool`
        
            `True` if an optimal solution is found and the problem is marked as solved, `False` otherwise.
            
        """
        
        self.solve_time_start = time.perf_counter()
        previous_solution_objective_value = None
        solve_status = None
        found_feasible = False
        previous_feasible_model = None
        selected_model = None
        self._incumbent_solution = None
        self._incumbent_objective_value = None
        # Upper bound on the optimum for the next k (see _model_accepts_objective_upper_bound)
        objective_upper_bound_for_next_k = None
        # One entry per k tried: k, the model status, whether it was solved, and the time (construction + solve)
        k_history = []

        # The models for the different k share the preprocessing that does not depend on k (see utils/preprocessingcache.py)
        model_optimization_options = self.kwargs.get("optimization_options", None) or {}
        self._preprocessing_cache = None
        if self._model_accepts_optimization_options() and model_optimization_options.get(
                "optimize_with_cache_across_k", NumPathsOptimization.optimize_with_cache_across_k):
            self._preprocessing_cache = preprocessingcache.PreprocessingCache()
        # The model for k gets the solution for k-1 (plus a path of weight 0) as MIP start (see utils/warmstart.py)
        use_mip_start_from_previous_k = model_optimization_options.get(
            "optimize_with_mip_start_from_previous_k", NumPathsOptimization.optimize_with_mip_start_from_previous_k)
        # The delta stopping rule decided with bounds (see the tip in the documentation of __init__)
        use_delta_bounds = self._use_delta_bounds(model_optimization_options)
        delta_bounds_statistics = {"enabled": use_delta_bounds, "lowerbound_for_any_k": None, "decisions": []}
        lowerbound_for_any_k = None

        for k in range(max(self.min_num_paths,self.get_lowerbound_k()), self.max_num_paths+1):
            remaining_time = self.time_limit - self.solve_time_elapsed
            if remaining_time <= 0:
                solve_status = NumPathsOptimization.timeout_status_name
                utils.logger.info(
                    f"{__name__}: model id = {id(self)}, no remaining time before iteration k = {k}, stopping with timeout"
                )
                break

            model_kwargs = self._add_preprocessing_cache(copy.deepcopy(self.kwargs))
            # Enforce a global wall-clock budget by capping each per-k model with
            # the remaining time (without overriding a stricter caller-provided cap).
            if self.time_limit != float("inf"):
                if "solver_options" in model_kwargs and isinstance(model_kwargs["solver_options"], dict):
                    solver_time_limit = model_kwargs["solver_options"].get("time_limit", float("inf"))
                    model_kwargs["solver_options"]["time_limit"] = min(solver_time_limit, remaining_time)
                if "time_limit" in model_kwargs:
                    model_time_limit = model_kwargs.get("time_limit", float("inf"))
                    model_kwargs["time_limit"] = min(model_time_limit, remaining_time)

            if self._pass_objective_upper_bound and objective_upper_bound_for_next_k is not None:
                given_upper_bound = model_kwargs.get("objective_upper_bound")
                if given_upper_bound is None or objective_upper_bound_for_next_k < given_upper_bound:
                    model_kwargs["objective_upper_bound"] = objective_upper_bound_for_next_k
                    options = dict(model_kwargs.get("optimization_options") or {})
                    options["objective_upper_bound_source"] = "previous_k"
                    model_kwargs["optimization_options"] = options

            # The delta stopping rule decided with bounds: by a lower bound valid for every k, or with the threshold of
            # the rule as objective cutoff of the model for k
            cutoff = None
            k_start_time = time.perf_counter()
            if use_delta_bounds and previous_solution_objective_value is not None:
                threshold = self._delta_threshold(previous_solution_objective_value)
                if lowerbound_for_any_k is None and hasattr(previous_feasible_model, "get_objective_lowerbound_for_any_k"):
                    lowerbound_for_any_k = previous_feasible_model.get_objective_lowerbound_for_any_k()
                    delta_bounds_statistics["lowerbound_for_any_k"] = lowerbound_for_any_k
                    delta_bounds_statistics["lowerbound_time"] = time.perf_counter() - k_start_time
                if lowerbound_for_any_k is not None and lowerbound_for_any_k >= threshold:
                    # OPT(k) >= lower bound >= threshold: the rule holds, the solution for k - 1 is selected
                    delta_bounds_statistics["decisions"].append({"k": k, "decision": "lower bound", "threshold": threshold})
                    k_history.append({"k": k, "model_status": "delta_lowerbound", "solved": False,
                                      "time": time.perf_counter() - k_start_time})
                    utils.logger.info(f"{__name__}: model id = {id(self)}, k = {k}: the lower bound {lowerbound_for_any_k} "
                                      f">= {threshold}, the delta rule holds without solving")
                    solve_status = NumPathsOptimization.solved_status_name
                    selected_model = previous_feasible_model
                    break
                cutoff = threshold
                options = dict(model_kwargs.get("optimization_options") or {})
                options["objective_cutoff"] = cutoff
                model_kwargs["optimization_options"] = options

            # Create the model
            utils.logger.info(f"{__name__}: model id = {id(self)}, iteration with k = {k}")
            model = self.model_type(**model_kwargs, k=k)
            if use_mip_start_from_previous_k and previous_feasible_model is not None \
                    and self.kwargs.get("annotated_paths") is None:
                warmstart.set_mip_start_from_previous_model(previous_feasible_model, model)
            model.solve()

            model_status = None
            if hasattr(model, "solver") and hasattr(model.solver, "get_model_status"):
                model_status = model.solver.get_model_status()
            elif hasattr(model, "solve_statistics") and isinstance(model.solve_statistics, dict):
                model_status = model.solve_statistics.get("model_status")

            k_history.append({"k": k, "model_status": model_status, "solved": bool(model.is_solved()),
                              "time": time.perf_counter() - k_start_time})

            if cutoff is not None and not model.is_solved() and model_status == sw.SolverWrapper.infeasible_status \
                    and (model.solve_statistics or {}).get("objective_cutoff") is not None:
                # No solution of objective at most the threshold: OPT(k) > threshold, the rule holds (the models with an
                # objective upper bound for more paths are feasible for k if they are for k - 1)
                delta_bounds_statistics["decisions"].append({"k": k, "decision": "cutoff", "threshold": cutoff})
                k_history[-1]["model_status"] = "delta_cutoff"
                solve_status = NumPathsOptimization.solved_status_name
                selected_model = previous_feasible_model
                break
            if cutoff is not None:
                delta_bounds_statistics["decisions"].append({"k": k, "decision": "solved" if model.is_solved() else str(model_status),
                                                             "threshold": cutoff})

            if model.is_solved():
                found_feasible = True
                current_solution_objective_value = model.get_objective_value()
                if cutoff is not None and hasattr(model, "get_objective_upper_bound_for_more_paths"):
                    # With the cutoff row (HiGHS), a solution near the cutoff can have its error variables below the
                    # errors by the feasibility tolerance: the rule uses the objective computed from its paths and weights
                    evaluated = model.get_objective_upper_bound_for_more_paths()
                    if evaluated is not None:
                        current_solution_objective_value = evaluated
                utils.logger.info(f"{__name__}: model id = {id(self)}, iteration with k = {k}, current_solution_objective_value = {current_solution_objective_value}")
                if self.stop_on_first_feasible:
                    solve_status = NumPathsOptimization.solved_status_name
                    selected_model = model
                    break
                if previous_solution_objective_value is not None:
                    # (the objective values of the solver have a relative precision of about its tolerance, so an exact
                    # tie with the delta, e.g. integer objectives and an integer stop_on_delta_abs, is decided with the
                    # tolerance _delta_tie_tolerance; see _delta_threshold)
                    tie = self._delta_tie_tolerance(previous_solution_objective_value)
                    abs_delta = abs(previous_solution_objective_value - current_solution_objective_value)
                    if self.stop_on_delta_abs is not None:
                        if abs_delta <= self.stop_on_delta_abs + tie:
                            solve_status = NumPathsOptimization.solved_status_name
                            selected_model = previous_feasible_model
                            break
                    if self.stop_on_delta_rel is not None:
                        if abs_delta <= self.stop_on_delta_rel * abs(previous_solution_objective_value) + tie:
                            solve_status = NumPathsOptimization.solved_status_name
                            selected_model = previous_feasible_model
                            break

                previous_feasible_model = model
                previous_solution_objective_value = current_solution_objective_value
                if self._pass_objective_upper_bound:
                    objective_upper_bound_for_next_k = model.get_objective_upper_bound_for_more_paths()

                # Preserve paper-like timeout semantics: when current k hits the
                # time limit but has an incumbent, return best-so-far.
                if model_status == "kTimeLimit":
                    solve_status = NumPathsOptimization.timeout_status_name
                    selected_model = model
                    utils.logger.info(
                        f"{__name__}: model id = {id(self)}, iteration with k = {k}, solver reported time limit with feasible incumbent"
                    )
                    break
            else:
                utils.logger.info(f"{__name__}: model id = {id(self)}, iteration with k = {k}, model is not solved")
                if model_status == "kTimeLimit":
                    solve_status = NumPathsOptimization.timeout_status_name
                    if hasattr(model, "has_incumbent_solution") and model.has_incumbent_solution():
                        if hasattr(model, "get_incumbent_solution"):
                            # E58: in the vertex names of the input graph (also with flow_attr_origin="node"), with weights
                            self._incumbent_solution = {
                                key: value for key, value in model.get_incumbent_solution(remove_empty_paths=False).items()
                                if not key.startswith("_")}
                        elif hasattr(model, "get_incumbent_solution_paths"):
                            self._incumbent_solution = {
                                "paths": model.get_incumbent_solution_paths(),
                            }
                        elif hasattr(model, "get_incumbent_solution_walks"):
                            self._incumbent_solution = {
                                "walks": model.get_incumbent_solution_walks(),
                            }
                        if hasattr(model, "get_incumbent_objective_value"):
                            self._incumbent_objective_value = model.get_incumbent_objective_value()
                    utils.logger.info(
                        f"{__name__}: model id = {id(self)}, iteration with k = {k}, solver reported time limit"
                    )
                    break
                # With subpath (or subset) constraints, an infeasible k before any feasible one only means that the
                # constraints need more paths, so the search goes on (it used to stop at the first such k and report
                # no solution); otherwise, and after a feasible k, an infeasible k stops the search as before
                constraints_need_more_paths = not found_feasible and self._has_constraints()
                if (
                    self.stop_on_infeasible_on_delta
                    and not constraints_need_more_paths
                    and (self.stop_on_delta_abs is not None or self.stop_on_delta_rel is not None)
                    and model_status == sw.SolverWrapper.infeasible_status
                ):
                    solve_status = NumPathsOptimization.infeasible_status_name
                    utils.logger.info(
                        f"{__name__}: model id = {id(self)}, iteration with k = {k}, stopping on infeasible model while running delta-based stopping"
                    )
                    break
            if self.solve_time_elapsed >= self.time_limit:
                solve_status = NumPathsOptimization.timeout_status_name
                utils.logger.info(f"{__name__}: model id = {id(self)}, iteration with k = {k}, time out")
                break
            
        if solve_status != NumPathsOptimization.timeout_status_name:
            if not found_feasible:
                solve_status = NumPathsOptimization.infeasible_status_name
            elif solve_status is None:
                solve_status = NumPathsOptimization.unbounded_status_name
        
        # The model of the largest k solved before the loop stopped (see get_last_solved_solution)
        self._last_solved_model = previous_feasible_model
        self.solve_statistics = {
                "solve_status": solve_status,
                "solve_time": self.solve_time_elapsed,
                "k_history": k_history,
                "delta_bounds": delta_bounds_statistics,
            }

        if solve_status == NumPathsOptimization.solved_status_name:
            if selected_model is None:
                selected_model = previous_feasible_model if previous_feasible_model is not None else model
            # Store the unfiltered solution when the wrapped model supports it,
            # so callers can decide whether to remove empty paths/walks.
            self._solution = self._get_unfiltered_solution_from_model(selected_model)
            self.set_solved()
            self.solve_statistics.update(selected_model.solve_statistics)
            self.model = selected_model
            return True
            
        return False

    def _remove_empty_sequences(self, solution):
        """
        Removes empty paths/walks from a solution dictionary.

        A path/walk is considered non-empty if it has at least two nodes.
        Lists aligned with the sequence list (for example, "weights" and
        "slacks")
        are filtered consistently.
        """

        if solution is None:
            return solution

        sequence_key = None
        if "paths" in solution:
            sequence_key = "paths"
        elif "walks" in solution:
            sequence_key = "walks"

        if sequence_key is None:
            return solution

        solution_copy = copy.deepcopy(solution)
        keep_indices = [
            idx
            for idx, seq in enumerate(solution_copy[sequence_key])
            if len(seq) > 1
        ]

        solution_copy[sequence_key] = [solution_copy[sequence_key][idx] for idx in keep_indices]

        for key, value in solution_copy.items():
            if key == sequence_key:
                continue
            if isinstance(value, list) and len(value) == len(solution[sequence_key]):
                solution_copy[key] = [value[idx] for idx in keep_indices]

        return solution_copy

    def get_solution(self, remove_empty_paths=False):
        """
        Retrieves the solution from the wrapped model.

        Parameters
        ----------
        - `remove_empty_paths: bool`, optional

            If True, remove empty paths/walks (fewer than two nodes)
            and filter aligned list fields consistently. Default is False.

        Returns
        -------

        - `solution: dict`
        
            The solution obtained from the wrapped model.

        Raises
        -------

        - `exception` If model is not solved.
        """

        self.check_is_solved()
        if self._solution is not None:
            return self._remove_empty_sequences(self._solution) if remove_empty_paths else self._solution

        self._solution = self._get_unfiltered_solution_from_model(self.model)

        return self._remove_empty_sequences(self._solution) if remove_empty_paths else self._solution

    def get_last_solved_solution(self, remove_empty_paths=False):
        """The solution of the largest number of paths/walks solved (to optimality) before the loop stopped, or `None`.
        When `solve()` returns `False` because of the time limit, this is the best decomposition proven optimal for its
        number of paths/walks (with one or more fewer than the timed-out iteration); when it returns `True`, it is the
        selected solution or the one with one more path/walk (the delta rule compares them)."""
        model = getattr(self, "_last_solved_model", None)
        if model is None or not model.is_solved():
            return None
        if hasattr(model, "get_solution"):
            solution = model.get_solution(remove_empty_paths=False)
            solution = {key: value for key, value in solution.items() if not key.startswith("_")}
            return self._remove_empty_sequences(solution) if remove_empty_paths else solution
        return None

    def get_last_solved_objective_value(self):
        """The objective value of `get_last_solved_solution()`, or `None`."""
        model = getattr(self, "_last_solved_model", None)
        return model.get_objective_value() if model is not None and model.is_solved() else None

    def has_incumbent_solution(self) -> bool:
        """Whether no model of the loop over k was solved, but one stopped at the time limit with a feasible solution (the incumbent)."""
        return self._incumbent_solution is not None

    def get_incumbent_solution(self, remove_empty_paths=False):
        """The incumbent (see `has_incumbent_solution()`), in the format of `get_solution()`: paths in the vertex names of the
        input graph, with their weights (E58). With `remove_empty_paths`, the empty paths are dropped.
        """
        if not self.has_incumbent_solution():
            raise Exception("No incumbent solution stored.")
        return self._remove_empty_sequences(self._incumbent_solution) if remove_empty_paths else self._incumbent_solution

    def get_incumbent_objective_value(self):
        """The objective value of the incumbent (see `has_incumbent_solution()`)."""
        if not self.has_incumbent_solution():
            raise Exception("No incumbent solution stored.")
        return self._incumbent_objective_value
    
    def get_objective_value(self):
        """
        Returns the objective value of the model, if it is solved. Otherwise, raises an exception.
        """

        self.check_is_solved()

        return self.model.get_objective_value()

    def is_valid_solution(self) -> bool:
        """
        Checks if the solution is valid, by calling the `is_valid_solution()` method of the model.
        """
        return self.model.is_valid_solution()
    
    def _use_delta_bounds(self, model_optimization_options: dict) -> bool:
        """Whether the delta stopping rule is decided with bounds (see the documentation of __init__): a delta rule is set,
        the models have the property OPT(k + 1) <= OPT(k) (an objective upper bound for more paths), and the option
        `"optimize_with_delta_bounds"` of the models is true (default: true in the auto mode)."""
        if self.stop_on_delta_abs is None and self.stop_on_delta_rel is None:
            return False
        if not self._pass_objective_upper_bound:
            return False
        model_optimization_options = model_optimization_options or {}
        default = (NumPathsOptimization.optimize_with_delta_bounds_in_auto_mode
                   if model_optimization_options.get("mode", None) == "auto"
                   else NumPathsOptimization.optimize_with_delta_bounds)
        if self.kwargs.get("annotated_paths") is not None:
            # flowpaths-paper notes/51: not audited with annotated paths
            return False
        return bool(model_optimization_options.get("optimize_with_delta_bounds", default))

    def _delta_threshold(self, previous_value: float) -> float:
        """The threshold tau of the delta stopping rule: with OPT(k + 1) <= OPT(k) = `previous_value`, the rule stops at
        k + 1 iff OPT(k + 1) >= tau. For stop_on_delta_abs: |OPT(k) - OPT(k + 1)| <= delta iff OPT(k + 1) >= OPT(k) - delta;
        for stop_on_delta_rel: iff OPT(k + 1) >= OPT(k) - delta |OPT(k)| (with OPT(k) = 0: iff OPT(k + 1) = 0, i.e. >= 0,
        as the objectives are non-negative). Both set: the rule stops if either holds, i.e. the smaller threshold."""
        tie = self._delta_tie_tolerance(previous_value)
        thresholds = []
        if self.stop_on_delta_abs is not None:
            thresholds.append(previous_value - self.stop_on_delta_abs - tie)
        if self.stop_on_delta_rel is not None:
            thresholds.append(previous_value - self.stop_on_delta_rel * abs(previous_value) - tie)
        return min(thresholds)

    # The relative precision of the objective values of the solvers (their default tolerance, bug E1)
    delta_tie_tolerance = 1e-6

    def _delta_tie_tolerance(self, previous_value: float) -> float:
        return NumPathsOptimization.delta_tie_tolerance * max(1.0, abs(previous_value))

    def _has_constraints(self) -> bool:
        # Whether the wrapped model gets non-empty subpath (DAG models) or subset (models with cycles) constraints
        return bool(self.kwargs.get("subpath_constraints")) or bool(self.kwargs.get("subset_constraints")) \
            or bool(self.kwargs.get("subsequence_constraints"))

    # The largest fraction of time_limit spent on the lower bound of the wrapped model (see get_lowerbound_k)
    lowerbound_time_fraction = 0.25

    def get_lowerbound_k(self):
        
        """The lower bound on the number of paths (walks) of the wrapped model (its `get_lowerbound_k()`), where the loop
        over k starts (with `min_num_paths`, the larger of the two; see "Lower bound, time limit and objective bounds").
        """
        if self.lowerbound_k != None:
            return self.lowerbound_k
        
        kwargs = self._add_preprocessing_cache(dict(self.kwargs))
        if self.time_limit != float("inf") and self._has_constraints():
            # E57: the lower bound (e.g. the constrained width of kMinPathError, by MinPathCover) gets at most a fraction of
            # the time limit of the loop; if it does not finish, the model returns a weaker lower bound
            options = dict(kwargs.get("solver_options", None) or {})
            options["time_limit"] = min(options.get("time_limit", float("inf")),
                                        NumPathsOptimization.lowerbound_time_fraction * self.time_limit)
            kwargs["solver_options"] = options
        tmp_model = self.model_type(**kwargs, k = 1)
        self.lowerbound_k = tmp_model.get_lowerbound_k()
        # A subpath constraint on no source-sink path: infeasible for every k (the loop over k is empty)
        if getattr(tmp_model, "has_uncoverable_subpath_constraint", None) is not None \
                and tmp_model.has_uncoverable_subpath_constraint():
            utils.logger.info(f"{__name__}: a subpath constraint lies on no source-sink path, infeasible for every k")
            self.uncoverable_constraints = True
            self.lowerbound_k = self.max_num_paths + 1

        return self.lowerbound_k

    def _model_accepts_optimization_options(self) -> bool:
        try:
            parameters = inspect.signature(self.model_type).parameters
        except (TypeError, ValueError):
            return False
        return "optimization_options" in parameters or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())

    def _add_preprocessing_cache(self, model_kwargs: dict) -> dict:
        # Adds the cache shared by the models of the loop over k to their optimization options
        if self._preprocessing_cache is not None:
            optimization_options = dict(model_kwargs.get("optimization_options", None) or {})
            optimization_options["preprocessing_cache"] = self._preprocessing_cache
            model_kwargs["optimization_options"] = optimization_options
        return model_kwargs
    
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
            

        



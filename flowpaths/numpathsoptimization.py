import time
import copy
import inspect
import math
import flowpaths.abstractpathmodeldag as pathmodel
import flowpaths.abstractwalkmodeldigraph as walkmodel
from flowpaths.utils import weighttype
import flowpaths.utils as utils
import flowpaths.utils.solverwrapper as sw

class NumPathsOptimization(pathmodel.AbstractPathModelDAG, walkmodel.AbstractWalkModelDiGraph):
    # We inherit both abstract bases so this optimizer can wrap either DAG path
    # models or cyclic walk models while exposing a unified API.
    
    # Storing some status names
    solved_status_name = "solved"
    timeout_status_name = "timeout"
    unbounded_status_name = "unbounded"
    infeasible_status_name = "infeasible"
    # The delta stopping rule decided with bounds (see the documentation of __init__), for the models with an objective
    # cutoff (the optimization option "optimize_with_delta_bounds" of the models)
    optimize_with_delta_bounds = True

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

            Stops when the objective value for k + 1 paths/walks is at least the one for k minus `stop_on_delta_abs`
            (the decrease is at most this value, or the objective does not decrease), and returns the solution for k.
            Default is `None`.

        - `stop_on_delta_rel` : float, optional

            Stops when the objective value for k + 1 paths/walks is at least (1 - `stop_on_delta_rel`) times the one
            for k (the decrease, divided by the previous objective value, is at most this value, or the objective does
            not decrease), and returns the solution for k.
            Default is `None`.

            !!! warning "Pass at least one stopping criterion"
                At least one of the stopping criterion must be set: `stop_on_first_feasible`, `stop_on_delta_abs`, `stop_on_delta_rel`.

        - `stop_on_infeasible_on_delta : bool`, optional

            If True (default), and a delta-based stopping mode is enabled
            (`stop_on_delta_abs` or `stop_on_delta_rel`), stop immediately and
            report infeasible when an iteration becomes infeasible (including
            the first tried iteration).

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

            !!! note "Weight type"

                `weight_type="auto"` (the default of the models) depends only on the input values, so it is the same type
                for every k (see [weight type](weight-type.md)).

            !!! tip "Objective upper bounds"

                If the model has a parameter `objective_upper_bound` and a method `get_objective_upper_bound_for_more_paths()`
                (for example [k-Least Absolute Errors](k-least-absolute-errors.md)), then the objective value of the solution
                for k paths/walks is passed as `objective_upper_bound` to the model for k + 1 paths/walks (adding a path/walk
                of weight 0 to it gives a solution with k + 1 paths/walks of the same objective value), unless a smaller one
                is passed in `**kwargs`. Approximate least squares skips this step because changing the
                residual bounds also changes the tangent grid.

            !!! tip "Deciding the delta stopping rule with bounds"

                With `stop_on_delta_abs` or `stop_on_delta_rel`, the rule at k + 1 compares the optimum OPT(k + 1) with the
                optimum OPT(k): it stops (and returns the solution for k) iff OPT(k + 1) >= tau, where tau = OPT(k) -
                `stop_on_delta_abs`, or (1 - `stop_on_delta_rel`) OPT(k) (the smaller of the two if both are set), since
                OPT(k + 1) <= OPT(k) for the models above. For the models with an objective cutoff (class attribute
                `supports_objective_cutoff`: `kLeastAbsErrors`, `kLeastAbsErrorsCycles`), if their optimization option
                `"optimize_with_delta_bounds"` is true (the default), this is decided with bounds, with the same outcome:
                (1) if a lower bound valid for every k (the model's `get_objective_lowerbound_for_any_k()`, the distance
                from the flow values to the nearest flow) is at least tau, the rule holds without building the model for
                k + 1; (2) otherwise the model for k + 1 is solved with the objective cutoff tau (the optimization option
                `"objective_cutoff"`): if no solution of objective at most tau exists, the solver stops as soon as its
                bound proves it, and the rule holds; otherwise the solver returns the optimum OPT(k + 1), and the rule is
                applied to it as before. Only the comparison of float losses (float weights, with or without
                bounds) allows for roundoff (at most 1e-9 in objective units). The decisions are in
                `solve_statistics["delta_bounds"]`.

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
        self._solution = None
        self._incumbent_solution = None
        self._incumbent_objective_value = None
        self.solve_statistics = None
        self._is_solved = False

        utils.logger.info(f"{__name__}: created NumPathsOptimization with model_type = {model_type}")

    def _model_accepts_objective_upper_bound(self) -> bool:
        if not hasattr(self.model_type, "get_objective_upper_bound_for_more_paths"):
            return False
        try:
            parameters = inspect.signature(self.model_type.__init__).parameters
        except (TypeError, ValueError):
            return False
        return "objective_upper_bound" in parameters

    def _use_delta_bounds(self) -> bool:
        """Whether the delta stopping rule is decided with bounds (see the documentation of __init__): a delta rule is set,
        the models have the property OPT(k + 1) <= OPT(k) (an objective upper bound for more paths) and an objective
        cutoff, and their option `"optimize_with_delta_bounds"` is true (the default)."""
        if self.stop_on_delta_abs is None and self.stop_on_delta_rel is None:
            return False
        if not self._pass_objective_upper_bound or not getattr(self.model_type, "supports_objective_cutoff", False):
            return False
        if self.kwargs.get("solution_weights_superset") is not None:
            return False
        optimization_options = self.kwargs.get("optimization_options", None) or {}
        value = optimization_options.get("optimize_with_delta_bounds", NumPathsOptimization.optimize_with_delta_bounds)
        if not isinstance(value, bool):
            utils.logger.error(f"{__name__}: optimize_with_delta_bounds must be True or False, not {value!r}")
            raise ValueError(f"optimize_with_delta_bounds must be True or False, not {value!r}")
        return value

    def _delta_threshold(self, previous_value: float) -> float:
        """The threshold tau of the delta stopping rule: with OPT(k + 1) <= OPT(k) = `previous_value`, the rule stops at
        k + 1 iff OPT(k + 1) >= tau. For stop_on_delta_abs: |OPT(k) - OPT(k + 1)| <= delta iff OPT(k + 1) >= OPT(k) - delta;
        for stop_on_delta_rel: iff OPT(k + 1) >= OPT(k) - delta |OPT(k)| (with OPT(k) = 0: iff OPT(k + 1) = 0, i.e. >= 0,
        as the objectives are non-negative). Both set: the rule stops if either holds, i.e. the smaller threshold.
        """
        thresholds = []
        if self.stop_on_delta_abs is not None:
            thresholds.append(previous_value - self.stop_on_delta_abs)
        if self.stop_on_delta_rel is not None:
            thresholds.append(previous_value - self.stop_on_delta_rel * abs(previous_value))
        return min(thresholds)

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
            - `stop_on_delta_abs`: stops if the objective value decreases by at most `stop_on_delta_abs` from one
                iteration to the next (also if it does not decrease).
            - `stop_on_delta_rel`: stops if the objective value decreases by at most `stop_on_delta_rel` times the
                previous value (also if it does not decrease).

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
        # The delta stopping rule decided with bounds (see the documentation of __init__)
        use_delta_bounds = self._use_delta_bounds()
        delta_bounds_statistics = {"enabled": use_delta_bounds, "lowerbound_for_any_k": None, "decisions": []}
        lowerbound_for_any_k = None
        # The weight type of the models (the same for every k: weight_type="auto" depends only on the input values)
        weight_type_statistics = {}

        for k in range(max(self.min_num_paths,self.get_lowerbound_k()), self.max_num_paths+1):
            remaining_time = self.time_limit - self.solve_time_elapsed
            if remaining_time <= 0:
                solve_status = NumPathsOptimization.timeout_status_name
                utils.logger.info(
                    f"{__name__}: model id = {id(self)}, no remaining time before iteration k = {k}, stopping with timeout"
                )
                break

            model_kwargs = copy.deepcopy(self.kwargs)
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
            if use_delta_bounds and previous_solution_objective_value is not None:
                threshold = self._delta_threshold(previous_solution_objective_value)
                if lowerbound_for_any_k is None and hasattr(previous_feasible_model, "get_objective_lowerbound_for_any_k"):
                    start = time.perf_counter()
                    lowerbound_for_any_k = previous_feasible_model.get_objective_lowerbound_for_any_k()
                    delta_bounds_statistics["lowerbound_for_any_k"] = lowerbound_for_any_k
                    delta_bounds_statistics["lowerbound_time"] = time.perf_counter() - start
                if lowerbound_for_any_k is not None and lowerbound_for_any_k >= threshold:
                    # OPT(k) >= lower bound >= threshold: the rule holds, the solution for k - 1 is selected
                    delta_bounds_statistics["decisions"].append({"k": k, "decision": "lower bound", "threshold": threshold})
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
            model.solve()
            weight_type_statistics = weighttype.model_statistics(model)

            model_status = None
            if hasattr(model, "solver") and hasattr(model.solver, "get_model_status"):
                model_status = model.solver.get_model_status()
            elif hasattr(model, "solve_statistics") and isinstance(model.solve_statistics, dict):
                model_status = model.solve_statistics.get("model_status")

            if cutoff is not None and not model.is_solved() and model_status == sw.SolverWrapper.infeasible_status \
                    and (model.solve_statistics or {}).get("objective_cutoff") is not None:
                # No solution of objective at most the threshold: OPT(k) > threshold, the rule holds (the models with an
                # objective upper bound for more paths are feasible for k if they are for k - 1)
                delta_bounds_statistics["decisions"].append({"k": k, "decision": "cutoff", "threshold": cutoff})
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
                    # The rule is one-sided, as with bounds: it stops iff OPT(k) >= tau (see _delta_threshold), so
                    # also when the objective does not decrease. An approximate model (least squares with HiGHS) or a
                    # solver gap can return a larger objective for more paths; that is no improvement either.
                    improvement = previous_solution_objective_value - current_solution_objective_value
                    # Two solutions of equal loss can differ in the last bits of their re-evaluated float losses,
                    # with or without a cutoff. Bound that allowance in absolute units, and keep it out of the cutoff
                    # itself. The rule is then the same whether it is decided with bounds or not.
                    tie = 0
                    if getattr(model, "weight_type", None) is float:
                        tie = min(64 * math.ulp(previous_solution_objective_value), 1e-9)
                    if self.stop_on_delta_abs is not None:
                        if improvement <= self.stop_on_delta_abs + tie:
                            solve_status = NumPathsOptimization.solved_status_name
                            selected_model = previous_feasible_model
                            break
                    if self.stop_on_delta_rel is not None:
                        if improvement <= self.stop_on_delta_rel * abs(previous_solution_objective_value) + tie:
                            solve_status = NumPathsOptimization.solved_status_name
                            selected_model = previous_feasible_model
                            break

                previous_feasible_model = model
                previous_solution_objective_value = current_solution_objective_value
                # Changing the error bounds of approximate least squares also changes its tangent grid.
                if self._pass_objective_upper_bound and getattr(model, "exact", True):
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
                        if hasattr(model, "get_incumbent_solution_paths"):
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
                if (
                    self.stop_on_infeasible_on_delta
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
        
        self.solve_statistics = {
                "solve_status": solve_status,
                "solve_time": self.solve_time_elapsed,
                "delta_bounds": delta_bounds_statistics,
                **weight_type_statistics,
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

        A path/walk is considered non-empty if it has at least two nodes, or at least one if the weights are on the nodes.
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
        # With node weights, a path of a single node is not empty: it is an edge of the node-expanded graph
        internal_sequences = solution_copy.get(f"_{sequence_key}_internal", solution_copy[sequence_key])
        keep_indices = [
            idx
            for idx, seq in enumerate(solution_copy[sequence_key])
            if len(internal_sequences[idx]) > 1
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

    def has_incumbent_solution(self) -> bool:
        return self._incumbent_solution is not None

    def get_incumbent_solution(self, remove_empty_paths=False):
        if not self.has_incumbent_solution():
            raise Exception("No incumbent solution stored.")
        return self._remove_empty_sequences(self._incumbent_solution) if remove_empty_paths else self._incumbent_solution

    def get_incumbent_objective_value(self):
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
    
    def get_lowerbound_k(self):
        
        # Returns the lower bound for number of paths/walks using wrapped model's `get_lowerbound_k()`.

        if self.lowerbound_k != None:
            return self.lowerbound_k
        
        tmp_model = self.model_type(**self.kwargs, k = 1)
        self.lowerbound_k = tmp_model.get_lowerbound_k()

        return self.lowerbound_k
    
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
            

        



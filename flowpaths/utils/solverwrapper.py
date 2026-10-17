from math import log2
from math import ceil
import highspy
from typing import Union
import time
import re
import os
import signal
import math
import flowpaths.utils as utils
import numpy as np
import warnings

class ModelBuildTimeLimitError(TimeoutError):
    """
    Raised while a model is being built when its build time exceeds the solver option `build_time_limit` (seconds; by
    default infinite, i.e. not checked). The loops over k (e.g. `MinFlowDecomp`, `MinFlowDecompCycles`) set it to their
    remaining time budget, so that a model too large to be built in time ends the search as a time-out instead of
    running past the time limit (the `time_limit` of the solver itself starts only at `optimize()`).
    """


class SolverWrapper:
    """Unified MILP/LP modelling convenience layer for HiGHS and Gurobi.

    This class provides *one* API that delegates to either the
    [HiGHS (``highspy``)](https://highs.dev) or
    [Gurobi (``gurobipy``)](https://www.gurobi.com/solutions/gurobi-optimizer/) back-end.
    Only a very small, stable subset of features needed by *flowpaths* is
    wrapped - it is **not** a general purpose replacement for the native APIs.

    Key capabilities
    ----------------
    - Create variables (continuous / integer) in bulk with name prefixing
    - Add linear constraints
    - Add specialized modelling shortcuts:
            - binary * continuous (McCormick) product constraints
            - integer * continuous product constraints (bit expansion + binaries)
            - piecewise constant constraints (one-hot selection)
            - tangent-line (outer) approximations of a square, ``t >= x^2``
    - Build linear objectives without triggering a solve (HiGHS) or with native
        semantics (Gurobi)
    - Build separable convex quadratic objectives $\\sum c (x - a)^2$ + linear
        with ``set_sum_of_squares_objective``: with both backends for continuous
        models (HiGHS solves convex QPs), and with Gurobi also for MIQPs.
    - Build **quadratic** objectives (e.g. sums of squares) with Gurobi, by
        passing a ``gurobipy.QuadExpr`` to ``set_objective``. HiGHS cannot solve
        mixed-integer quadratic programs (MIQPs), so a quadratic objective is
        rejected with a clear error for HiGHS; use a piecewise-linear
        approximation instead (see ``add_square_outer_approximation_constraints``).
    - Optimize with optional *custom* wall clock timeout (in addition to the
        solver internal time limit)
    - Retrieve objective, variable names, variable values (optionally enforcing
        integrality for binaries), status (mapped to HiGHS style codes)
    - Persist model to disk (``.lp`` / ``.mps`` depending on backend support)

    Design notes
    ------------
    - A minimal set of solver parameters is exposed via keyword arguments in
        ``__init__`` to keep call sites clean.
    - Status codes for Gurobi are mapped onto HiGHS style names where a clear
        1-to-1 mapping exists (see ``gurobi_status_to_highs``).
    - A *secondary* timeout based on POSIX signals can be enabled to guard
        against situations where the native solver time limit is not obeyed
        precisely. When this fires ``did_timeout`` is set and the reported status
        becomes ``kTimeLimit``.

    Parameters
    ----------
    **kwargs :
        Flexible configuration. Recognised keys (all optional):
        - ``external_solver`` (str): ``"highs"`` (default) or ``"gurobi"``.
        - ``threads`` (int): Thread limit for solver (default: ``4``).
        - ``time_limit`` (float): Internal solver time limit in seconds
            (default: ``inf`` = no limit).
        - ``build_time_limit`` (float): Time budget in seconds for building the model, from the creation of the
            wrapper until ``optimize()``; exceeding it raises ``ModelBuildTimeLimitError`` (default: ``inf`` = not
            checked). The loops over k of ``MinFlowDecomp`` / ``MinFlowDecompCycles`` set it to their remaining time.
        - ``use_also_custom_timeout`` (bool): If ``True`` activate an *extra*
            signal based timeout equal to ``time_limit`` (default ``False``).
        - ``presolve`` (str): HiGHS presolve strategy (default ``"choose"``).
        - ``log_to_console`` (str): ``"true"`` / ``"false"`` (default
            ``"false"``) - normalized to solver specific flags.
        - ``tolerance`` (float): MIP gap, feasibility, integrality tolerance
            applied uniformly (default ``1e-6``; must be >= 1e-9).
        - ``optimization_sense`` (str): ``"minimize"`` or ``"maximize``
            (default ``"minimize"``).
        - ``gurobi_params`` (dict): optional extra Gurobi parameters passed
            through via ``Env.setParam`` before model creation.
        - ``highs_options`` (dict): optional extra HiGHS options (name -> value,
            see https://ergo-code.github.io/HiGHS/stable/options/definitions/),
            set with ``Highs.setOptionValue`` after the options above, so they
            override them (also in the copies solved by
            ``solve_copy_with_fixed_variables``). An unknown option name or an
            invalid value raises ``ValueError``. Overriding the tolerances or the
            gaps set from ``tolerance`` is logged as a warning (we observed wrong
            optima with tolerances below 1e-6, bug E1). Ignored with Gurobi.
        - ``objective_cutoff`` (float): for minimization, discard every solution
            whose objective value is larger than this value (with HiGHS, the
            constraint objective <= cutoff is added to the model before solving,
            for a linear objective; with Gurobi, the parameter ``Cutoff``, for
            mixed-integer models). If no solution is within the cutoff, the model
            status is ``kInfeasible`` (Gurobi's ``CUTOFF`` status is mapped to it).
            HiGHS' own option ``objective_bound`` is not used: with highspy 1.15.1,
            its MIP solver returned solutions above it as optimal. Default
            ``None`` (no cutoff). With the piecewise-linear least-squares models,
            the cutoff applies to the objective of the model that is solved.
        - ``objective_target`` (float): for minimization, stop as soon as a
            solution of objective value at most this value is found (HiGHS option
            ``objective_target``, Gurobi parameter ``BestObjStop``; for
            mixed-integer models). The model status is then ``kObjectiveTarget``
            (Gurobi's ``USER_OBJ_LIMIT`` is mapped to it), and the models count
            it as solved (the solution is feasible, but not proven optimal).
            Default ``None``.
        - ``highs_confirm_infeasible`` (bool): with HiGHS, a status
            ``kInfeasible`` or ``kUnboundedOrInfeasible`` of a run with presolve
            on is confirmed by solving the same model once more with presolve
            off, within the time left of the run's time limit (see
            ``optimize()``). Default ``True`` (``SolverWrapper.highs_confirm_infeasible``).
            Ignored with Gurobi.

    Attributes
    ----------
    external_solver : str
            Active backend (``"highs"`` or ``"gurobi"``).
    solver : object
            Underlying solver object (``highspy.Highs`` or ``gurobipy.Model``).
    time_limit : float
            Configured internal solver time limit (seconds).
    use_also_custom_timeout : bool
            Whether the secondary POSIX signal timeout is enabled.
    tolerance : float
            Unified tolerance applied to various solver parameters.
    optimization_sense : str
            ``"minimize"`` or ``"maximize"`` as last set on the objective.
    did_timeout : bool
        Flag set to ``True`` only when the *custom* timeout fired.
    statistics : dict
        Counters of the confirmations of ``highs_confirm_infeasible`` over the
        ``optimize()`` calls of this wrapper: ``highs_infeasible_rechecks``
        (re-solves with presolve off), ``highs_infeasible_confirmed`` (also
        infeasible), ``highs_infeasible_overturned`` (a solution was found: the
        result of the re-solve is used), ``highs_infeasible_unconfirmed`` (not
        decided, e.g. no time left: the status is then that of the re-solve, or
        ``kTimeLimit``), ``highs_infeasible_recheck_time`` (seconds).

    Raises
    ------
    ValueError
        If unsupported solver name, invalid optimization sense or an invalid
        tolerance (< 1e-9) is supplied.
    """
    # storing some defaults
    threads = 4
    time_limit = float('inf')
    presolve = "choose"
    log_to_console = "false"
    external_solver = "highs"
    tolerance = 1e-6
    optimization_sense = "minimize"
    infeasible_status = "kInfeasible"
    use_also_custom_timeout = False
    # HiGHS 1.15.1's MIP presolve can declare a feasible model infeasible: an IsoQuant joint-reads fit MIP (2,162 rows,
    # 1,382 columns) is kInfeasible in 0.01 s with presolve on, for every seed and tolerance tried, while presolve off
    # and Gurobi 13.0.3 give the optimum 33950 (switching off either of the presolve rules "doubleton equation" or
    # "aggregator" also avoids it). The loops over k skip a k declared infeasible, and several lower bounds and safety
    # tests take an infeasible status as a proof, so a false verdict gives a wrong optimum. With
    # highs_confirm_infeasible, such a status is confirmed with presolve off (see optimize()).
    highs_confirm_infeasible = True
    # Gurobi: the models share one started environment per process (and per logging choice), instead of starting a
    # new one per model (about 18 ms each, the license check), unless ``gurobi_params`` are given (they may be
    # parameters that must be set before the environment starts). The parameters of each model are set on the model.
    gurobi_share_env = True
    _gurobi_shared_envs = {}

    # HiGHS runs MIPs on a process-wide scheduler that is created with the thread count of the first
    # run; a later run requesting a different thread count fails silently (model status kNotset).
    # We remember the thread count of the scheduler and reset it when a different one is requested.
    _highs_scheduler_threads = None

    # We try to map gurobi status codes to HiGHS status codes when there is a clear correspondence
    gurobi_status_to_highs = {
        2: "kOptimal",
        3: "kInfeasible",
        4: "kUnboundedOrInfeasible",
        5: "kUnbounded",
        7: "kIterationLimit",
        9: "kTimeLimit",
        10: "kSolutionLimit",
        17: "kMemoryLimit",
        # CUTOFF: no solution within the objective cutoff (see `objective_cutoff`), as HiGHS' kInfeasible
        6: "kInfeasible",
        # USER_OBJ_LIMIT: a solution within the objective target was found (see `objective_target`), as HiGHS
        15: "kObjectiveTarget",
    }

    def __init__(
        self,
        **kwargs
        ):

        self.external_solver = kwargs.get("external_solver", SolverWrapper.external_solver)  # Default solver
        self.time_limit = kwargs.get("time_limit", SolverWrapper.time_limit)
        # The build-time deadline (see ModelBuildTimeLimitError); checked while variables and constraints are added
        build_time_limit = kwargs.get("build_time_limit", float("inf"))
        self._build_deadline = None if build_time_limit == float("inf") else time.perf_counter() + max(0.0, build_time_limit)
        self._build_checks = 0
        self.use_also_custom_timeout = kwargs.get("use_also_custom_timeout", SolverWrapper.use_also_custom_timeout)
        self.tolerance = kwargs.get("tolerance", SolverWrapper.tolerance)  # Default tolerance value
        if self.tolerance < 1e-9:
            utils.logger.error(f"{__name__}: The tolerance value must be >=1e-9.")
            raise ValueError("The tolerance value must be >=1e-9.")
        
        self.optimization_sense = kwargs.get("optimization_sense", SolverWrapper.optimization_sense)  # Default optimization sense
        if self.optimization_sense not in ["minimize", "maximize"]:
            utils.logger.error(f"{__name__}: The optimization sense must be either `minimize` or `maximize`.")
            raise ValueError(f"Optimization sense {self.optimization_sense} is not supported. Only [\"minimize\", \"maximize\"] are supported.")

        self.objective_cutoff = kwargs.get("objective_cutoff", None)
        if self.objective_cutoff is not None:
            if isinstance(self.objective_cutoff, bool) or not isinstance(self.objective_cutoff, (int, float)) \
                    or self.objective_cutoff != self.objective_cutoff:
                utils.logger.error(f"{__name__}: objective_cutoff must be a number, not {self.objective_cutoff!r}")
                raise ValueError(f"objective_cutoff must be a number, not {self.objective_cutoff!r}")
            if self.optimization_sense != "minimize":
                utils.logger.error(f"{__name__}: objective_cutoff is supported only for minimization")
                raise ValueError("objective_cutoff is supported only for minimization")
            self.objective_cutoff = float(self.objective_cutoff)
        self.objective_target = kwargs.get("objective_target", None)
        if self.objective_target is not None:
            if isinstance(self.objective_target, bool) or not isinstance(self.objective_target, (int, float)) \
                    or self.objective_target != self.objective_target:
                utils.logger.error(f"{__name__}: objective_target must be a number, not {self.objective_target!r}")
                raise ValueError(f"objective_target must be a number, not {self.objective_target!r}")
            if self.optimization_sense != "minimize":
                utils.logger.error(f"{__name__}: objective_target is supported only for minimization")
                raise ValueError("objective_target is supported only for minimization")
            self.objective_target = float(self.objective_target)

        self.did_timeout = False
        # highs_confirm_infeasible (see optimize()): the status reported instead of the solver's when an infeasible
        # status could not be re-checked (no time left), and the counters of the re-checks
        self.highs_confirm_infeasible = bool(kwargs.get("highs_confirm_infeasible", SolverWrapper.highs_confirm_infeasible))
        self._status_override = None
        self.statistics = {"highs_infeasible_rechecks": 0, "highs_infeasible_confirmed": 0,
                           "highs_infeasible_overturned": 0, "highs_infeasible_unconfirmed": 0,
                           "highs_infeasible_recheck_time": 0.0}
        # Set to True by `set_objective` when the objective is a quadratic expression (Gurobi only)
        self.objective_is_quadratic = False
        # Set to True by `set_sum_of_squares_objective` when a Hessian was passed to HiGHS
        self._highs_has_hessian = False
        # The linear objective of HiGHS (for objective_cutoff), and the objective for which the cutoff row was added
        self._highs_linear_objective = None
        self._highs_cutoff_applied_to = None

        self.highs_options = {}
        if self.external_solver == "highs":
            self.solver = HighsCustom()
            self.threads = kwargs.get("threads", SolverWrapper.threads)
            self.solver.setOptionValue("solver", "choose")
            self.solver.setOptionValue("threads", self.threads)
            self.solver.setOptionValue("time_limit", kwargs.get("time_limit", SolverWrapper.time_limit))
            self.solver.setOptionValue("presolve", kwargs.get("presolve", SolverWrapper.presolve))
            self.solver.setOptionValue("log_to_console", kwargs.get("log_to_console", SolverWrapper.log_to_console))
            self.solver.setOptionValue("mip_rel_gap", self.tolerance)
            self.solver.setOptionValue("mip_feasibility_tolerance", self.tolerance)
            self.solver.setOptionValue("mip_abs_gap", self.tolerance)
            self.solver.setOptionValue("mip_rel_gap", self.tolerance)
            self.solver.setOptionValue("primal_feasibility_tolerance", max(self.tolerance, 1e-7))
            if self.objective_target is not None:
                self.solver.setOptionValue("objective_target", self.objective_target)
            # E63: RENS off (unless highs_run_rens, or highs_options below turn it on)
            self.solver.setOptionValue("mip_heuristic_run_rens", bool(SolverWrapper.highs_run_rens))
            self.highs_options = SolverWrapper._check_highs_options(kwargs.get("highs_options", None))
            SolverWrapper._apply_highs_options(self.solver, self.highs_options)
        elif self.external_solver == "gurobi":
            import gurobipy

            log = 1 if kwargs.get("log_to_console", SolverWrapper.log_to_console) == "true" else 0
            params = [("TimeLimit", kwargs.get("time_limit", SolverWrapper.time_limit)),
                      ("Threads", kwargs.get("threads", SolverWrapper.threads)),
                      ("MIPGap", self.tolerance), ("IntFeasTol", self.tolerance), ("FeasibilityTol", self.tolerance)]
            if self.objective_cutoff is not None:
                params.append(("Cutoff", self.objective_cutoff))
            if self.objective_target is not None:
                params.append(("BestObjStop", self.objective_target))

            gurobi_params = kwargs.get("gurobi_params", {})
            if gurobi_params is None:
                gurobi_params = {}
            if not isinstance(gurobi_params, dict):
                utils.logger.error(f"{__name__}: `gurobi_params` must be a dict when using external_solver='gurobi'.")
                raise ValueError("`gurobi_params` must be a dict when using external_solver='gurobi'.")

            if kwargs.get("gurobi_share_env", SolverWrapper.gurobi_share_env) and len(gurobi_params) == 0:
                # One started environment per process and logging choice; the parameters are set on the model.
                # The key includes the process id: a Gurobi environment must not be reused in a forked child process
                shared_env_key = (os.getpid(), log)
                self.env = SolverWrapper._gurobi_shared_envs.get(shared_env_key)
                if self.env is None:
                    self.env = gurobipy.Env(empty=True)
                    self.env.setParam("OutputFlag", 0)
                    self.env.setParam("LogToConsole", log)
                    self.env.setParam("OutputFlag", log)
                    self.env.start()
                    SolverWrapper._gurobi_shared_envs[shared_env_key] = self.env
                self.solver = gurobipy.Model(env=self.env)
                for param_name, param_value in params:
                    self.solver.setParam(param_name, param_value)
                params = None

            if params is not None:
                import gurobipy

                self.env = gurobipy.Env(empty=True)
                self.env.setParam("OutputFlag", 0)
                self.env.setParam("LogToConsole", log)
                self.env.setParam("OutputFlag", log)
                for param_name, param_value in params:
                    self.env.setParam(param_name, param_value)

                for param_name, param_value in gurobi_params.items():
                    try:
                        self.env.setParam(str(param_name), param_value)
                    except Exception as exc:
                        utils.logger.error(
                            f"{__name__}: Failed to set Gurobi parameter '{param_name}' to value '{param_value}': {exc}",
                        )
                        raise ValueError(
                            f"Failed to set Gurobi parameter '{param_name}' to value '{param_value}': {exc}"
                        ) from exc

                self.env.start()
                self.solver = gurobipy.Model(env=self.env)
            
        else:
            utils.logger.error(f"{__name__}: Unsupported solver type `{self.external_solver}`. Supported solvers are `highs` and `gurobi`.")
            raise ValueError(
                f"Unsupported solver type `{self.external_solver}`, supported solvers are `highs` and `gurobi`."
            )
        
        utils.logger.debug(f"{__name__}: solver_options (kwargs) = {kwargs}")

        # Pending bound updates to apply in batch before solving
        # Stores backend variables directly
        self._pending_fix_vars = []      # list[var]
        self._pending_fix_vals = []      # list[float]
        self._pending_lb_vars = []       # list[var]
        self._pending_lb_vals = []       # list[float]

        # MIP start values (HiGHS), passed to the solver right before solving (see set_start_values)
        self._pending_start_values = {}  # dict[column index, float]

    # HiGHS options set from `tolerance` (or by the wrapper for correctness); overriding them is logged as a warning
    _highs_guarded_options = ("mip_rel_gap", "mip_abs_gap", "mip_feasibility_tolerance", "primal_feasibility_tolerance",
                              "dual_feasibility_tolerance", "threads", "objective_bound")

    @staticmethod
    def _check_highs_options(highs_options) -> dict:
        if highs_options is None:
            return {}
        if not isinstance(highs_options, dict):
            utils.logger.error(f"{__name__}: `highs_options` must be a dict (option name -> value).")
            raise ValueError("`highs_options` must be a dict (option name -> value).")
        for name in highs_options:
            if name in SolverWrapper._highs_guarded_options:
                utils.logger.warning(f"{__name__}: `highs_options` overrides the HiGHS option `{name}` set by flowpaths "
                                     f"(accuracy: see the `tolerance` option).")
        return dict(highs_options)

    @staticmethod
    def _apply_highs_options(highs_solver, highs_options: dict):
        for name, value in highs_options.items():
            status = highs_solver.setOptionValue(str(name), value)
            if status == highspy.HighsStatus.kError:
                utils.logger.error(f"{__name__}: HiGHS rejected the option `{name}` = {value!r}.")
                raise ValueError(f"HiGHS rejected the option `{name}` = {value!r} (unknown name or invalid value).")

    def queue_fix_variable(self, var, value: Union[int, float]):
        """Queue a variable to be fixed (LB=UB=value) in a later batch update."""
        self._pending_fix_vars.append(var)
        self._pending_fix_vals.append(float(value))

    def queue_set_var_lower_bound(self, var, lb: Union[int, float]):
        """Queue a variable to have its lower bound raised to ``lb`` in batch."""
        self._pending_lb_vars.append(var)
        self._pending_lb_vals.append(float(lb))

    def _apply_pending_bound_updates(self):
        """Apply any queued bound fixes/updates in a backend-specific batched way."""
        try:
            # Nothing to do fast exit
            if not (self._pending_fix_vars or self._pending_lb_vars):
                return

            if self.external_solver == "gurobi":
                import gurobipy as gp
                if self._pending_fix_vars:
                    self.solver.setAttr(gp.GRB.Attr.LB, self._pending_fix_vars, self._pending_fix_vals)
                    self.solver.setAttr(gp.GRB.Attr.UB, self._pending_fix_vars, self._pending_fix_vals)
                if self._pending_lb_vars:
                    self.solver.setAttr(gp.GRB.Attr.LB, self._pending_lb_vars, self._pending_lb_vals)
                self.solver.update()

            elif self.external_solver == "highs":
                # HiGHS batched updates
                import numpy as np  # local alias to ensure available
                if self._pending_fix_vars:
                    idxs = np.array([v.index for v in self._pending_fix_vars], dtype=np.int32)
                    vals = np.array(self._pending_fix_vals, dtype=np.float64)
                    self.solver.changeColsBounds(len(idxs), idxs, vals, vals)
                if self._pending_lb_vars:
                    idxs = np.array([v.index for v in self._pending_lb_vars], dtype=np.int32)
                    lbs  = np.array(self._pending_lb_vals, dtype=np.float64)
                    # Prefer dedicated lower bound update if available, else fall back to bounds change with UB unchanged
                    if hasattr(self.solver, "changeColsLower"):
                        self.solver.changeColsLower(len(idxs), idxs, lbs)
                    else:
                        # As a conservative fallback, raise LB via changeColsBounds using current UBs fetched via getCols
                        status, nret, lowers, uppers, costs, nnz = self.solver.getCols(len(idxs), idxs)
                        # Use returned uppers in the same order as idxs
                        current_ubs = uppers.astype(np.float64, copy=False)
                        self.solver.changeColsBounds(len(idxs), idxs, lbs, current_ubs)

        finally:
            # Clear queues regardless of success
            self._pending_fix_vars.clear()
            self._pending_fix_vals.clear()
            self._pending_lb_vars.clear()
            self._pending_lb_vals.clear()

    def _check_build_deadline(self, every: int = 1):
        # Raises ModelBuildTimeLimitError if the build-time deadline has passed (checked once every `every` calls)
        if self._build_deadline is None:
            return
        self._build_checks += 1
        if self._build_checks % every == 0 and time.perf_counter() > self._build_deadline:
            raise ModelBuildTimeLimitError("the model could not be built within the time budget (build_time_limit)")

    def add_variables(self, indexes, name_prefix: str, lb=0, ub=1, var_type="integer"):
        """Create a set of variables sharing a common name prefix.

        !!! warning "Important: Avoid collisions!"
        
            This function does not track or enforce unique/non-overlapping
            prefixes. The caller is responsible for choosing prefixes that do not
            create ambiguous names when mixed with other variables.

        Parameters
        ----------
        indexes : iterable
            Iterable of index labels (numbers or hashables) used *only* to
            suffix the variable names for uniqueness.
        name_prefix : str
            Prefix for each created variable (e.g. ``x_``). Must be unique with
            respect to existing prefixes (no prefix / super-prefix relations).
        lb, ub : float | dict | sequence, default (0, 1)
            Lower and upper bounds for created variables. Can be:
            - scalars (applied to all indexes), or
            - dicts mapping each index -> bound, or
            - sequences aligned with ``indexes`` order (same length).
        var_type : {"integer", "continuous", "binary"}, default "integer"
            Variable domain type.

        Returns
        -------
        dict | list
            Mapping from provided index to underlying solver variable objects
            (HiGHS returns an internal structure; Gurobi returns a dict).

        """
        
        self._check_build_deadline()
    # No internal tracking of prefixes; caller must avoid collisions.
        
        # Normalize bounds to per-index arrays when necessary
        def _materialize_bounds(param, default_value, param_name):
            # scalar
            if isinstance(param, (int, float)):
                return [float(param)] * len(indexes)
            # dict mapping index -> value
            if isinstance(param, dict):
                vals = []
                missing = []
                for idx in indexes:
                    if idx in param:
                        vals.append(float(param[idx]))
                    else:
                        missing.append(idx)
                if missing:
                    utils.logger.error(f"{__name__}: Missing {param_name} for indexes: {missing[:3]}{'...' if len(missing)>3 else ''}")
                    raise ValueError(f"Missing {param_name} for some indexes")
                return vals
            # sequence aligned with indexes
            try:
                seq = list(param)
                if len(seq) != len(indexes):
                    utils.logger.error(f"{__name__}: Length of {param_name} ({len(seq)}) does not match number of indexes ({len(indexes)}).")
                    raise ValueError(f"Length of {param_name} does not match number of indexes.")
                return [float(x) for x in seq]
            except TypeError:
                # Not iterable; fall back to default scalar for all
                return [float(default_value)] * len(indexes)

        lbs = _materialize_bounds(lb, 0.0, "lb")
        ubs = _materialize_bounds(ub, 1.0, "ub")

        if self.external_solver == "highs":

            var_type_map = {
                "integer": highspy.HighsVarType.kInteger,
                "continuous": highspy.HighsVarType.kContinuous,
                # HiGHS uses integer + [0,1] bounds to represent binary variables.
                "binary": highspy.HighsVarType.kInteger,
            }
            return self.solver.addVariables(
                indexes, 
                lb=lbs, 
                ub=ubs, 
                type=var_type_map[var_type], 
                name_prefix=name_prefix)
        elif self.external_solver == "gurobi":
            import gurobipy

            var_type_map = {
                "integer": gurobipy.GRB.INTEGER,
                "continuous": gurobipy.GRB.CONTINUOUS,
                "binary": gurobipy.GRB.BINARY,
            }
            # Single batched call using keys with per-index bounds
            keys = list(indexes)
            lb_map = {idx: float(lbs[pos]) for pos, idx in enumerate(keys)}
            ub_map = {idx: float(ubs[pos]) for pos, idx in enumerate(keys)}

            vars_td = self.solver.addVars(
                keys,
                lb=lb_map,
                ub=ub_map,
                vtype=var_type_map[var_type],
                name=name_prefix,
            )
            # Keep model in a consistent state
            self.solver.update()
            return vars_td

    def add_constraint(self, expr, name=""):
        """Add a linear (in)equation to the model.

        Parameters
        ----------
        expr : linear expression / bool
            The solver specific constraint expression.
        name : str, optional
            Optional identifier for the constraint.
        """
        self._check_build_deadline(every=256)
        if self.external_solver == "highs":
            self.solver.addConstr(expr, name=name)
        elif self.external_solver == "gurobi":
            self.solver.addConstr(expr, name=name)

    def add_indicator_constraint(self, binary_var, binary_value: int, expr, name=""):
        """Add an indicator constraint (Gurobi only).

        Parameters
        ----------
        binary_var : variable
            Binary variable controlling activation.
        binary_value : int
            Indicator value in {0, 1} for activation.
        expr : TempConstr
            Constraint expression activated by the indicator.
        name : str, optional
            Optional identifier.
        """
        if binary_value not in (0, 1):
            raise ValueError("binary_value must be 0 or 1.")
        if self.external_solver != "gurobi":
            raise ValueError("Indicator constraints are currently supported only with external_solver='gurobi'.")

        self.solver.addGenConstrIndicator(binary_var, binary_value, expr, name=name)

    def set_start_values(self, variable_values: dict):
        """Assign MIP-start values to variables when supported by the backend.

        Parameters
        ----------
        variable_values : dict
            Mapping ``variable -> value``.

        Notes
        -----
        - Gurobi: values are assigned to the ``Start`` attribute.
        - HiGHS: the values are passed with ``Highs.setSolution`` (as a sparse, possibly partial, solution) right
          before the next ``optimize()``, so that variables and constraints can still be added after this call.
          HiGHS completes a partial start by solving the model with the given values fixed (an LP if all
          integer variables have a value, otherwise a MIP), and ignores it if it is infeasible. HiGHS' RENS heuristic
          is off by default (SolverWrapper.highs_run_rens, E63).
        - The start values do not change the optimal objective value, only (possibly) the solving time.
          Several calls accumulate, and later values of the same variable overwrite earlier ones.
        """
        if not variable_values:
            return

        if self.external_solver == "gurobi":
            import gurobipy as gp

            vars_to_seed = list(variable_values.keys())
            start_values = [float(value) for value in variable_values.values()]
            self.solver.setAttr(gp.GRB.Attr.Start, vars_to_seed, start_values)
            self.solver.update()
        elif self.external_solver == "highs":
            for var, value in variable_values.items():
                self._pending_start_values[var.index] = float(value)
            utils.logger.debug(f"{__name__}: queued {len(variable_values)} MIP start values for HiGHS.")

    # E63: whether HiGHS runs its RENS heuristic (HiGHS option mip_heuristic_run_rens). HiGHS 1.15.1's RENS sub-MIP can run
    # forever, ignoring the time limit and cancelSolve(), with an incumbent from a MIP start (kLAE + NumPathsOptimization on
    # IsoQuant Mouse graphs, > 8 h with time_limit 20) or found by HiGHS itself (after a restart); so it is off by default.
    # The option highs_options={"mip_heuristic_run_rens": True} turns it on for one model.
    highs_run_rens = False

    def _apply_pending_start_values(self):
        """Pass the queued MIP start values to HiGHS (see ``set_start_values``)."""
        if self.external_solver != "highs" or not self._pending_start_values:
            return
        indices = np.fromiter(self._pending_start_values.keys(), dtype=np.int32, count=len(self._pending_start_values))
        values = np.fromiter(self._pending_start_values.values(), dtype=np.float64, count=len(self._pending_start_values))
        status = self.solver.setSolution(len(indices), indices, values)
        if status == highspy.HighsStatus.kError:
            utils.logger.warning(f"{__name__}: HiGHS rejected the MIP start values (status {status}).")
        else:
            utils.logger.debug(f"{__name__}: passed {len(indices)} MIP start values to HiGHS (status {status}).")
        self._pending_start_values = {}

    def set_time_limit(self, time_limit: float):
        """Change the time limit (in seconds) of the next ``optimize()`` call.

        Parameters
        ----------
        time_limit : float
            Must be positive (use ``float('inf')`` for no limit).
        """
        if not time_limit > 0:
            utils.logger.error(f"{__name__}: The time limit must be positive, not {time_limit}.")
            raise ValueError(f"The time limit must be positive, not {time_limit}.")
        self.time_limit = time_limit
        if self.external_solver == "highs":
            self.solver.setOptionValue("time_limit", float(time_limit))
        elif self.external_solver == "gurobi":
            self.solver.setParam("TimeLimit", float(time_limit))

    def add_binary_continuous_product_constraint(self, binary_var, continuous_var, product_var, lb, ub, name: str, product_ub=None):
        """
        Description
        -----------
        This function adds constraints to model the equality: `binary_var` * `continuous_var` = `product_var`.

        Assumptions:
            - `binary_var` $\\in [0,1]$
            - lb ≤ `continuous_var` ≤ ub

        Note:
            This works correctly also if `continuous_var` is an integer variable.

        Args:
            binary_var (variable): The binary variable.
            continuous_var (variable): The continuous variable (can also be integer).
            product_var (variable): The variable that should be equal to the product of the binary and continuous variables.
            lb (float): The lower bound of the continuous variable.
            ub (float): The upper bound of the continuous variable.
            name (str): The name of the constraint.
            product_ub (float, optional): An upper bound on `product_var` smaller than `ub`, which holds in the model anyway
                (for example, because of other constraints). If set, the constraint `product_var <= ub * binary_var` becomes
                `product_var <= product_ub * binary_var`, which is stronger in the linear relaxation. Note that this 
                also implies `continuous_var <= product_ub` when `binary_var` is 1.
        """
        self.add_constraint(product_var <= (ub if product_ub is None else product_ub) * binary_var, name=name + "_a")
        self.add_constraint(product_var >= lb * binary_var, name=name + "_b")
        self.add_constraint(product_var <= continuous_var - lb * (1 - binary_var), name=name + "_c")
        self.add_constraint(product_var >= continuous_var - ub * (1 - binary_var), name=name + "_d")

    def add_integer_continuous_product_constraint(self, integer_var, continuous_var, product_var, lb, ub, name: str, integer_ub=None, product_ub=None):
        """
        This function adds constraints to model the equality:
            integer_var * continuous_var = product_var

        Assumptions
        -----------
        - lb <= continuous_var <= ub
        - 0 <= integer_var <= integer_ub, and integer_var is an integer variable

        The integer variable is written in binary with ceil(log2(integer_ub + 1)) bits, and the product of every bit
        with `continuous_var` is encoded as in `add_binary_continuous_product_constraint()`. If `integer_ub` <= 1,
        then `integer_var` is binary, and this is a single binary * continuous product (no bits).

        !!!tip "Note"
            This works correctly also if `continuous_var` is an integer variable.

        Parameters
        ----------
        integer_var : Variable
            The integer variable.
        continuous_var : Variable
            The continuous variable (can also be integer).
        product_var : Variable
            The variable that should be equal to the product of the integer and continuous variables.
        lb, ub : float
            The lower and upper bounds of the continuous variable.
        name : str
            The name of the constraint
        integer_ub : float, optional
            An upper bound on `integer_var`, which determines the number of bits. If `None`, the bound `ub` of the
            continuous variable is used instead, which is correct only if `integer_var` is at most `ub`.
        product_ub : float, optional
            An upper bound on `product_var`, which holds in the model anyway (for example, because of other constraints). 
            If set, the constraint `product_var <= product_ub * integer_var` is added (it holds, since `product_var` is 0 
            when `integer_var` is 0), which is stronger in the linear relaxation than the encoding when `product_ub` < `ub`. 
            For a binary `integer_var`, it replaces the constraint `product_var <= ub * integer_var` of the product.
        """

        if integer_ub is not None and integer_ub <= 1:
            # integer_var is binary: a single McCormick product suffices
            self.add_binary_continuous_product_constraint(binary_var=integer_var, continuous_var=continuous_var,
                                                          product_var=product_var, lb=lb, ub=ub, name=name,
                                                          product_ub=product_ub)
            return
        if product_ub is not None:
            self.add_constraint(product_var <= product_ub * integer_var, name=f"{name}_prod_ub")
        # the bits encode integer_var, so their number depends on its upper bound (if known)
        num_bits = ceil(log2((integer_ub if integer_ub is not None else ub) + 1))
        bits = list(range(num_bits))

        binary_vars = self.add_variables(
            indexes=bits,
            name_prefix=f"binary_{name}",
            lb=0,
            ub=1,
            var_type="integer"
        )

        # We encode integer_var == sum(binary_vars[i] * 2^i)
        self.add_constraint(
            self.quicksum(binary_vars[i] * 2**i for i in bits) 
            == integer_var, 
            name=f"{name}_int_eq"
        )

        comp_vars = self.add_variables(
            indexes=bits,
            name_prefix=f"comp_{name}",
            lb=lb,
            ub=ub,
            var_type="continuous"
        )

        # We encode comp_vars[i] == binary_vars[i] * continuous_var
        for i in bits:
            self.add_binary_continuous_product_constraint(
                binary_var=binary_vars[i],
                continuous_var=continuous_var,
                product_var=comp_vars[i],
                lb=lb,
                ub=ub,
                name=f"product_{i}_{name}"
            )

        # We encode product_var == sum_{i in bits} comp_vars[i] * 2^i
        self.add_constraint(
            self.quicksum(comp_vars[i] * 2**i for i in bits) 
            == product_var, 
            name=f"{name}_prod_eq"
        )

    def quicksum(self, expr):
        """Backend agnostic fast summation of linear terms.

        Parameters
        ----------
        expr : iterable
            Iterable of linear terms.

        Returns
        -------
        linear expression
            A solver specific linear expression representing the sum.
        """
        if self.external_solver == "highs":
            return self.solver.qsum(expr)
        elif self.external_solver == "gurobi":
            import gurobipy

            return gurobipy.quicksum(expr)

    def supports_quadratic_objective(self) -> bool:
        """Return whether the backend can optimize a quadratic objective over the (mixed-integer) model.

        - Gurobi: ``True`` (convex MIQPs are solved exactly; pass a ``gurobipy.QuadExpr`` to ``set_objective``).
        - HiGHS: ``False``. HiGHS solves continuous convex QPs, but not *mixed-integer* QPs: with
          highspy 1.15.1, a model with integer columns and a Hessian makes ``run()`` return
          ``HighsStatus.kError`` (log: *"Cannot solve MIQP problems with HiGHS"*), leaving the model
          status ``kNotset``. Moreover, the highspy modelling layer rejects products of variables
          (*"Only linear expressions are allowed."*). Use a piecewise-linear approximation instead,
          e.g. via ``add_square_outer_approximation_constraints``.
        """
        return self.external_solver == "gurobi"

    @staticmethod
    def is_quadratic_expression(expr) -> bool:
        """Return ``True`` if ``expr`` is a quadratic expression (currently: a ``gurobipy.QuadExpr``).

        The check does not import gurobipy, so it can be used with any backend.
        """
        return type(expr).__name__ == "QuadExpr" or hasattr(expr, "getQCoeff")

    def set_objective(self, expr, sense="minimize"):
        """Set (and replace) the objective.

        For HiGHS this delegates to ``HighsCustom.set_objective_without_solving``
        (i.e. does not trigger a solve). For Gurobi it uses the native
        ``setObjective`` method.

        Parameters
        ----------
        expr : linear expression | quadratic expression (Gurobi only)
            Objective expression. With Gurobi, this can also be a quadratic
            expression (``gurobipy.QuadExpr``), for example
            ``solver.quicksum(c[e] * d[e] * d[e] for e in E)``, in which case the
            model becomes a (mixed-integer) quadratic program. Gurobi solves
            convex MIQPs (e.g. minimizing a non-negative combination of squares)
            exactly.
        sense : {"minimize", "min", "maximize", "max"}, default "minimize"
            Optimization direction.

        Raises
        ------
        ValueError
            - If ``sense`` is invalid.
            - If ``expr`` is quadratic and the backend is HiGHS, which cannot
              solve mixed-integer quadratic programs (see ``supports_quadratic_objective``).
        """

        if sense not in ["minimize", "min", "maximize", "max"]:
            utils.logger.error(f"{__name__}: The objective sense must be either `minimize` or `maximize`.")
            raise ValueError(f"Objective sense {sense} is not supported. Only [\"minimize\", \"min\", \"maximize\", \"max\"] are supported.")

        is_quadratic = SolverWrapper.is_quadratic_expression(expr)
        if is_quadratic and not self.supports_quadratic_objective():
            utils.logger.error(
                f"{__name__}: Quadratic objectives are not supported with external_solver='{self.external_solver}'."
            )
            raise ValueError(
                f"Quadratic objectives are not supported with external_solver='{self.external_solver}': "
                "HiGHS cannot solve mixed-integer quadratic programs (MIQP). "
                "Use external_solver='gurobi', or a piecewise-linear approximation of the quadratic terms "
                "(see SolverWrapper.add_square_outer_approximation_constraints)."
            )
        self.optimization_sense = sense

        if self.external_solver == "highs":
            self._clear_highs_hessian()
            self.solver.set_objective_without_solving(expr, sense=sense)
            self._highs_linear_objective = expr
        elif self.external_solver == "gurobi":
            import gurobipy

            self.solver.setObjective(
                expr,
                gurobipy.GRB.MINIMIZE if sense in ["minimize", "min"] else gurobipy.GRB.MAXIMIZE,
            )
        self.objective_is_quadratic = is_quadratic
        if is_quadratic:
            utils.logger.debug(f"{__name__}: Set a quadratic objective (the model is a (MI)QP).")

    def set_sum_of_squares_objective(self, terms, linear_expr=None, sense="minimize"):
        """Set (and replace) the convex quadratic objective $\\sum_j c_j (\\sum_i b_{ji} x_i - a_j)^2$ + ``linear_expr``.

        Parameters
        ----------
        terms : iterable of (float, variable | list of (float, variable), float)
            Triples ``(c, x, a)`` for the term $c (x - a)^2$, or ``(c, [(b_1, x_1), (b_2, x_2), ...], a)`` for the term
            $c (b_1 x_1 + b_2 x_2 + \\dots - a)^2$, with ``c >= 0``.
        linear_expr : linear expression, optional
            A linear expression added to the objective (e.g. a penalty).
        sense : {"minimize", "min"}
            Only minimization is supported (the objective is convex).

        Notes
        -----
        - HiGHS solves the resulting convex QP if the model has no integer variables (HiGHS cannot solve MIQPs:
          a `ValueError` is raised otherwise). The quadratic part is passed to HiGHS as a Hessian matrix, so no product
          of variables is built in the highspy modelling layer.
        - Gurobi solves it also with integer variables (convex MIQP).
        - The objective value reported by `get_objective_value` includes the constant $\\sum_j c_j a_j^2$.
        """
        if sense not in ["minimize", "min"]:
            utils.logger.error(f"{__name__}: set_sum_of_squares_objective supports only minimization, not {sense}")
            raise ValueError(f"set_sum_of_squares_objective supports only minimization, not {sense}")
        affine_terms = []
        for (c, x, a) in terms:
            c = float(c)
            if c < 0 or c != c:
                utils.logger.error(f"{__name__}: the coefficients of a sum of squares must be >= 0")
                raise ValueError("The coefficients of a sum of squares objective must be >= 0 (convexity).")
            if c == 0:
                continue
            combination = [(float(b), y) for (b, y) in x] if isinstance(x, (list, tuple)) else [(1.0, x)]
            affine_terms.append((c, combination, float(a)))

        if self.external_solver == "gurobi":
            import gurobipy

            expr = gurobipy.QuadExpr()
            for c, combination, a in affine_terms:
                inner = gurobipy.LinExpr([b for b, _ in combination], [y for _, y in combination]) - a
                expr.add(inner * inner, c)
            if linear_expr is not None:
                expr.add(linear_expr)
            self.solver.setObjective(expr, gurobipy.GRB.MINIMIZE)
            self.optimization_sense = "minimize"
            self.objective_is_quadratic = True
            return

        # HiGHS: linear part + Hessian (HiGHS minimizes 1/2 x^T Q x + c^T x + offset)
        integrality = list(self.solver.getLp().integrality_)
        if any(t != highspy.HighsVarType.kContinuous for t in integrality):
            utils.logger.error(f"{__name__}: HiGHS cannot solve mixed-integer quadratic programs")
            raise ValueError(
                "HiGHS cannot solve mixed-integer quadratic programs (MIQP): set_sum_of_squares_objective requires a "
                "model with only continuous variables with HiGHS. Use external_solver='gurobi', or a piecewise-linear "
                "approximation (see SolverWrapper.add_square_outer_approximation_constraints)."
            )
        hessian = {}  # (row, col) with row >= col -> value
        linear_coefficients = {}
        constant = 0.0
        variable_of_index = {}
        for c, combination, a in affine_terms:
            # c (sum_i b_i x_i - a)^2 = c sum_{i,j} b_i b_j x_i x_j - 2 c a sum_i b_i x_i + c a^2
            for b_i, x_i in combination:
                variable_of_index[x_i.index] = x_i
                linear_coefficients[x_i.index] = linear_coefficients.get(x_i.index, 0.0) - 2.0 * c * a * b_i
                for b_j, x_j in combination:
                    if x_i.index >= x_j.index:
                        key = (x_i.index, x_j.index)
                        # the Hessian of c (b^T x)^2 is 2 c b b^T; the lower triangle holds each off-diagonal pair once
                        hessian[key] = hessian.get(key, 0.0) + 2.0 * c * b_i * b_j
            constant += c * a * a
        linear = self.solver.qsum([]) if linear_expr is None else linear_expr
        for j, coefficient in linear_coefficients.items():
            if coefficient != 0:
                linear = linear + coefficient * variable_of_index[j]
        linear = linear + constant
        self._clear_highs_hessian()
        self.solver.set_objective_without_solving(linear, sense="minimize")
        self.optimization_sense = "minimize"
        num_cols = self.solver.numVariables
        entries = sorted((col, row, value) for (row, col), value in hessian.items() if value != 0)
        index = np.array([row for _, row, _ in entries], dtype=np.int32)
        values = np.array([value for _, _, value in entries], dtype=np.float64)
        start = np.searchsorted(np.array([col for col, _, _ in entries], dtype=np.int64), np.arange(num_cols + 1)).astype(np.int32)
        status = self.solver.passHessian(num_cols, len(entries), highspy.HessianFormat.kTriangular, start, index, values)
        if status != highspy.HighsStatus.kOk:
            utils.logger.error(f"{__name__}: HiGHS passHessian returned {status}")
            raise ValueError(f"HiGHS could not set the quadratic objective (passHessian returned {status}).")
        self._highs_has_hessian = True
        self.objective_is_quadratic = True

    def _clear_highs_hessian(self):
        if self.external_solver == "highs" and self._highs_has_hessian:
            num_cols = self.solver.numVariables
            self.solver.passHessian(num_cols, 0, highspy.HessianFormat.kTriangular,
                                    np.zeros(num_cols + 1, dtype=np.int32), np.array([], dtype=np.int32),
                                    np.array([], dtype=np.float64))
            self._highs_has_hessian = False
            self.objective_is_quadratic = False

    def optimize(self):
        """Run the solver.

        Behaviour:
        - If ``time_limit`` is infinity OR ``use_also_custom_timeout`` is
            ``False`` we rely solely on the backend's time limit handling.
        - Otherwise we also arm a POSIX signal based timeout (coarse, whole
            seconds) which, when firing, sets ``did_timeout``. The underlying
            solver is not forcibly terminated beyond the signal alarm; we rely on
            cooperative interruption.
        - With HiGHS and ``highs_confirm_infeasible`` (default): if a run with
            presolve on ends with ``kInfeasible`` or ``kUnboundedOrInfeasible``,
            the same model is solved once more with presolve off, within the
            time left of the HiGHS ``time_limit`` (HiGHS 1.15.1's presolve
            declared a feasible MIP infeasible). The status and the solution are
            then those of this second run: infeasible only if it confirms it.
            Without time left, the status is ``kTimeLimit``. The outcome is
            counted in ``statistics``.
        """
        # The build is over: the build-time deadline no longer applies (the solver's time_limit does)
        self._build_deadline = None
        # Resetting the timeout flag
        self.did_timeout = False
        self._status_override = None
        # A new solve replaces the values of a re-fit copy (see solve_copy_with_fixed_variables)
        self._value_override = None

        # For both solvers, we have the same function to call
        # If the time limit is infinite, we call the optimize function directly
        # Otherwise, we call the function with a timeout
        # Apply any queued bound updates right before solving
        self._apply_pending_bound_updates()

        if self.external_solver == "highs":
            self._apply_highs_objective_cutoff()
            self._apply_pending_start_values()
            self._prepare_highs_scheduler()

        if self.time_limit == float('inf') or (not self.use_also_custom_timeout):
            self._run_solver()
        else:
            utils.logger.debug(f"{__name__}: Running also with use_also_custom_timeout ({self.time_limit} sec)")
            self._run_with_timeout(self.time_limit, self._run_solver)

    def _run_solver(self):
        """One solve of the backend; with HiGHS, followed by the confirmation of an infeasible status (see `optimize`)."""
        if self.external_solver != "highs":
            self.solver.optimize()
            return
        start_time = time.perf_counter()
        self.solver.optimize()
        if self.highs_confirm_infeasible:
            self._confirm_highs_infeasible(time.perf_counter() - start_time)

    _highs_infeasible_statuses = (highspy.HighsModelStatus.kInfeasible, highspy.HighsModelStatus.kUnboundedOrInfeasible)

    def _confirm_highs_infeasible(self, elapsed: float):
        """`highs_confirm_infeasible`: re-solves with presolve off a model that HiGHS declared infeasible with presolve on."""
        status = self.solver.getModelStatus()
        if self.did_timeout or status not in SolverWrapper._highs_infeasible_statuses:
            return
        presolve = self.solver.getOptionValue("presolve")[1]
        if presolve == "off":
            return
        time_limit = float(self.solver.getOptionValue("time_limit")[1])
        remaining = time_limit - elapsed
        stats = self.statistics
        stats["highs_infeasible_rechecks"] += 1
        if not remaining > 0:
            # (not decided: the run used the whole time limit)
            stats["highs_infeasible_unconfirmed"] += 1
            self._status_override = "kTimeLimit"
            utils.logger.warning(f"{__name__}: HiGHS reported {status.name} with presolve {presolve!r}, and no time is "
                                 f"left to confirm it without presolve: status kTimeLimit")
            return
        start_time = time.perf_counter()
        self.solver.clearSolver()
        self.solver.setOptionValue("presolve", "off")
        self.solver.setOptionValue("time_limit", remaining)
        try:
            self.solver.optimize()
        finally:
            self.solver.setOptionValue("presolve", presolve)
            self.solver.setOptionValue("time_limit", time_limit)
        seconds = time.perf_counter() - start_time
        stats["highs_infeasible_recheck_time"] += seconds
        second = self.solver.getModelStatus()
        if second in SolverWrapper._highs_infeasible_statuses:
            stats["highs_infeasible_confirmed"] += 1
            utils.logger.debug(f"{__name__}: HiGHS {status.name} (presolve {presolve!r}) confirmed without presolve "
                               f"({second.name}, {seconds:.3f} s)")
        elif second == highspy.HighsModelStatus.kOptimal or self.solver.getInfo().primal_solution_status == 2:
            stats["highs_infeasible_overturned"] += 1
            utils.logger.warning(f"{__name__}: HiGHS reported {status.name} with presolve {presolve!r}, but without "
                                 f"presolve the status is {second.name} (objective {self.solver.getObjectiveValue()}); "
                                 f"using the result without presolve")
        else:
            stats["highs_infeasible_unconfirmed"] += 1
            utils.logger.warning(f"{__name__}: HiGHS reported {status.name} with presolve {presolve!r}, not confirmed "
                                 f"without presolve (status {second.name}, {seconds:.3f} s)")

    def _apply_highs_objective_cutoff(self):
        # objective_cutoff with HiGHS: the row objective <= cutoff, added once per objective expression
        if self.objective_cutoff is None or self._highs_linear_objective is None:
            return
        if self._highs_has_hessian:
            utils.logger.error(f"{__name__}: objective_cutoff is not supported with a quadratic objective and HiGHS")
            raise ValueError("objective_cutoff is not supported with a quadratic objective and HiGHS")
        if self._highs_cutoff_applied_to is self._highs_linear_objective:
            return
        self.solver.addConstr(self._highs_linear_objective <= self.objective_cutoff, name="objective_cutoff")
        self._highs_cutoff_applied_to = self._highs_linear_objective

    def _prepare_highs_scheduler(self):
        """Reset HiGHS' process-wide scheduler if it was created with a different thread count.

        Without this, a HiGHS run requesting a different number of threads than the first run in the
        process returns without solving (model status ``kNotset``). The first flowpaths run in the process also
        resets it, since the scheduler may have been created by a direct use of highspy.
        """
        previous = SolverWrapper._highs_scheduler_threads
        # previous is None: no flowpaths run yet in this process, but other code may have created the scheduler with
        # another thread count (e.g. a direct use of highspy), so it is reset too (E37)
        if previous is None or previous != self.threads:
            utils.logger.debug(f"{__name__}: resetting the HiGHS scheduler ({previous} -> {self.threads} threads)")
            highspy.Highs.resetGlobalScheduler(True)
        SolverWrapper._highs_scheduler_threads = self.threads

    def write_model(self, filename):
        """Persist model to a file supported by the backend.

        Parameters
        ----------
        filename : str | os.PathLike
            Target path. HiGHS chooses format based on extension; Gurobi uses
            native ``write`` method behaviour.
        """
        if self.external_solver == "highs":
            self.solver.writeModel(filename)
        elif self.external_solver == "gurobi":
            self.solver.write(filename)

    def get_model_status(self, raw = False):
        """Return HiGHS style model status string (or raw Gurobi code).

        If the *custom* timeout was triggered the synthetic status ``kTimeLimit``
        is returned irrespective of the underlying solver state.

        Parameters
        ----------
        raw : bool, default False
            When using Gurobi: if ``True`` return the untouched integer status
            code; otherwise attempt to map to a HiGHS style enum name.

        Returns
        -------
        str | int
            Status name (always a string for HiGHS). Integer code for Gurobi
            only when ``raw=True``.
        """
        
        # If the solver has timed out with our custom time limit, we return the timeout status
        # This is set in the __run_with_timeout function
        if self.did_timeout:
            return "kTimeLimit"
        
        # If the solver has not timed out, we return the model status
        if self.external_solver == "highs":
            # (an infeasible status not confirmed for lack of time, see optimize())
            if self._status_override is not None:
                return self._status_override
            return self.solver.getModelStatus().name
        elif self.external_solver == "gurobi":
            return SolverWrapper.gurobi_status_to_highs.get(self.solver.status, self.solver.status) if not raw else self.solver.status

    def has_feasible_solution(self) -> bool:
        """Return whether the backend currently exposes a feasible incumbent.

        This is primarily used to recover a best-known solution on solver time
        limit. It is conservative: returns ``False`` when feasibility cannot be
        established with confidence.
        """
        status = self.get_model_status()

        if status in ("kOptimal", 2):
            return True

        if status not in ("kTimeLimit", "kObjectiveTarget"):
            return False

        if self.external_solver == "gurobi":
            try:
                return int(getattr(self.solver, "SolCount", 0)) > 0
            except Exception:
                return False

        # HiGHS: best-effort incumbent check under time limit.
        try:
            objective_value = float(self.solver.getObjectiveValue())
            variable_values = self.solver.allVariableValues()
            return math.isfinite(objective_value) and len(variable_values) > 0
        except Exception:
            return False

    def get_all_variable_values(self):
        """Return values for all variables in solver insertion order."""
        if getattr(self, "_value_override", None) is not None:
            return list(self._value_override["values"])
        if self.external_solver == "highs":
            return self.solver.allVariableValues()
        elif self.external_solver == "gurobi":
            return [var.X for var in self.solver.getVars()]

    def get_all_variable_names(self):
        """Return names for all variables in solver insertion order."""
        if self.external_solver == "highs":
            return self.solver.allVariableNames()
        elif self.external_solver == "gurobi":
            return [var.VarName for var in self.solver.getVars()]

    def print_variable_names_values(self):
        """Print ``name = value`` lines for every variable (debug helper)."""
        varNames = self.get_all_variable_names()
        varValues = self.get_all_variable_values()

        for index, var in enumerate(varNames):
            print(f"{var} = {varValues[index]}")

    # def parse_var_name(self, string, name_prefix):
    #     pattern = rf"{name_prefix}\(\s*('?[\w(),]+'?|[0-9]+)\s*,\s*('?[\w(),]+'?|[0-9]+)\s*,\s*([0-9]+)\s*\)"
    #     match = re.match(pattern, string)

    #     return match.groups()

    def parse_var_name(self, string, name_prefix):
        """Parse a variable name and extract indices inside parentheses or brackets.

        Supported forms:
        - ``<prefix>(i,j,...)`` (HiGHS style / tuple repr)
        - ``<prefix>[i,j,...]`` (Gurobi addVars style)
        - Single-suffix names ``<prefix><i>`` are handled elsewhere.

    Returns a list of raw index components as strings (quotes stripped).
    Commas inside nested parentheses/brackets are treated as part of the
    component, e.g. ``var((a,b))`` -> ["(a,b)"].
        """
        # Try parentheses first
        match = re.match(rf"{re.escape(name_prefix)}\(\s*(.*?)\s*\)$", string)
        if match:
            components_str = match.group(1)
        else:
            # Try square brackets (Gurobi addVars style)
            match = re.match(rf"{re.escape(name_prefix)}\[\s*(.*?)\s*\]$", string)
            if match:
                components_str = match.group(1)
            else:
                # Not a structured name for this prefix
                return None

        # Split at top-level commas only; keep commas inside nested () or []
        if components_str.strip() == "":
            return []

        components = []
        buf = []
        in_quote = False
        depth_paren = 0
        depth_brack = 0

        for ch in components_str:
            if in_quote:
                buf.append(ch)
                if ch == "'":
                    in_quote = False
                continue

            if ch == "'":
                in_quote = True
                buf.append(ch)
                continue

            if ch == '(':
                depth_paren += 1
                buf.append(ch)
                continue
            if ch == ')' and depth_paren > 0:
                depth_paren -= 1
                buf.append(ch)
                continue
            if ch == '[':
                depth_brack += 1
                buf.append(ch)
                continue
            if ch == ']' and depth_brack > 0:
                depth_brack -= 1
                buf.append(ch)
                continue

            if ch == ',' and depth_paren == 0 and depth_brack == 0:
                token = ''.join(buf).strip()
                if len(token) >= 2 and token[0] == "'" and token[-1] == "'":
                    token = token[1:-1]
                components.append(token)
                buf = []
            else:
                buf.append(ch)

        # Flush last token
        token = ''.join(buf).strip()
        if len(token) >= 2 and token[0] == "'" and token[-1] == "'":
            token = token[1:-1]
        if token != "" or components_str.strip() != "":
            components.append(token)

        return components


    def get_variable_values(
        self, name_prefix, index_types: list, binary_values: bool = False 
    ) -> dict:
        """
        !!! warning "Deprecated"

            Use `get_values(...)` instead.

        Retrieve the values of variables belonging to a given prefix.

        This method matches variables using one of these forms for the given
        ``name_prefix``:
        - Structured names: ``<prefix>(i, j, ...)`` or ``<prefix>[i, j, ...]``
        - Legacy single numeric suffix: ``<prefix>k`` or ``<prefix>_k``
        - Exact scalar variable name: ``<prefix>`` (when ``index_types`` is empty)

        Under these rules, overlapping prefixes (e.g., ``x`` and ``x_long``)
        won't interfere with each other. Callers must still avoid custom ad-hoc
        naming that mimics these patterns for different variables.

        Args:
            name_prefix (str): The prefix of the variable names to filter.
            index_types (list): A list of types corresponding to the indices of the variables.
                                Each type in the list is used to cast the string indices to 
                                the appropriate type.
                                If empty, then it is assumed that the variable has no index, and does exact matching with the variable name.
            binary_values (bool, optional): If True, ensures that the variable values (rounded) are 
                                            binary (0 or 1). Defaults to False.

        Returns:
            values: A dictionary where the keys are the indices of the variables (as tuples or 
                single values) and the values are the corresponding variable values.
                If index_types is empty, then the unique key is 0 and the value is the variable value.

        Raises:
            Exception: If the length of `index_types` does not match the number of indices 
                    in a variable name.
            Exception: If `binary_values` is True and a variable value (rounded) is not binary.
        """
        # Emit a deprecation warning (hidden by default unless enabled by filters)
        warnings.warn(
            "SolverWrapper.get_variable_values is deprecated and will be removed in a future release. "
            "Use SolverWrapper.get_values(...) instead.",
            DeprecationWarning,
            stacklevel=2,
        )

        varNames = self.get_all_variable_names()
        varValues = self.get_all_variable_values()

        values: dict = {}

        def _cast_components(comps, types):
            casted = []
            for c, t in zip(comps, types):
                if t is int:
                    casted.append(int(c))
                elif t is float:
                    casted.append(float(c))
                elif t is str:
                    casted.append(str(c))
                else:
                    casted.append(t(c))
            if len(casted) == 0:
                return ()
            if len(casted) == 1:
                return casted[0]
            return tuple(casted)

        simple_numeric = re.compile(r"^-?\d+$")

        for i, var in enumerate(varNames):
            val = varValues[i]

            # Scalar exact name
            if not index_types:
                if var == name_prefix:
                    values[0] = val
                    if binary_values:
                        rv = int(round(values[0]))
                        if rv not in (0, 1):
                            raise Exception(f"Variable {var} has value {values[0]}, which is not binary.")
                        values[0] = rv
                    # exact scalar match is unique
                    continue
                else:
                    continue

            # Structured prefix(name) or prefix[name]
            comps = self.parse_var_name(var, name_prefix)
            if comps is not None:
                if len(comps) != len(index_types):
                    # Ignore mismatched arity
                    continue
                try:
                    key = _cast_components(comps, index_types)
                except Exception:
                    # Skip if casting fails
                    continue
                values[key] = val
                continue

            # Legacy numeric suffix: prefix<idx> or prefix_<idx>
            if len(index_types) == 1 and var.startswith(name_prefix):
                suffix = var[len(name_prefix):]
                if suffix.startswith("_"):
                    suffix_try = suffix[1:]
                else:
                    suffix_try = suffix
                if simple_numeric.match(suffix_try):
                    try:
                        key = _cast_components([suffix_try], index_types)
                        values[key] = val
                    except Exception:
                        pass

        if binary_values:
            tol = max(1e-9, getattr(self, "tolerance", 1e-9))
            for k, v in list(values.items()):
                rv = int(round(v))
                if rv not in (0, 1) or abs(v - rv) > tol:
                    raise Exception(f"Variable {name_prefix}{k if k!=0 else ''} has non-binary value {v}")
                values[k] = rv

        return values

    def get_objective_value(self):
        """Return objective value of last solve.

        Returns
        -------
        float
            Objective value according to the configured optimization sense.
        """
        if getattr(self, "_value_override", None) is not None:
            return self._value_override["objective"]
        if self.external_solver == "highs":
            return self.solver.getObjectiveValue()
        elif self.external_solver == "gurobi":
            return self.solver.objVal

    def get_values(self, variables, binary_values: bool = False) -> dict:
        """Return solution values for variables without name parsing.

        Parameters
        ----------
        variables : iterable | mapping
            Either an iterable of (index, variable) pairs, or a mapping where
            keys are indices and values are variable objects (e.g., a dict or
            a Gurobi tupledict).
        binary_values : bool, default False
            If True, round values to 0/1 and validate against tolerance.

        Returns
        -------
        dict
            Dictionary mapping each provided index to its solution value.

        Notes
        -----
        - For HiGHS, values are retrieved using the internal column index of each
          variable via a single call to ``allVariableValues``.
        - For Gurobi, values are read from ``Var.X``.
        - Indices are taken from the first element of each tuple in ``variables``
          (when an iterable of pairs is supplied). If a mapping is supplied,
          its items() are used.
        """
        # Prepare a value accessor per backend
        if self.external_solver == "highs":
            all_vals = self.get_all_variable_values()

            def _val_of(v):
                idx = getattr(v, "index", None)
                if idx is None:
                    raise Exception("HiGHS variable object missing 'index' attribute.")
                return all_vals[idx]
        elif self.external_solver == "gurobi" and getattr(self, "_value_override", None) is not None:
            all_vals = self._value_override["values"]

            def _val_of(v):
                return all_vals[v.index]
        elif self.external_solver == "gurobi":
            def _val_of(v):
                return v.X
        else:
            raise ValueError(f"Unsupported solver type '{self.external_solver}'.")

        def _maybe_round_binary(val):
            if not binary_values:
                return val
            tol = max(1e-9, getattr(self, "tolerance", 1e-9))
            rv = int(round(val))
            if rv not in (0, 1) or abs(val - rv) > tol:
                raise Exception(f"Variable has non-binary value {val}")
            return rv

        # Build an iterator of (index, variable) pairs
        try:
            pair_iter = variables.items()
        except AttributeError:
            # variables may already be an iterable of pairs or a mapping that
            # doesn't expose items(); handle both
            def _pair_gen():
                for elem in variables:
                    if isinstance(elem, tuple) and len(elem) == 2:
                        yield elem  # (index, var)
                    else:
                        # Assume elem is a key into a mapping supporting __getitem__
                        yield (elem, variables[elem])
            pair_iter = _pair_gen()

        result = {}
        for key, var in pair_iter:
            value = _val_of(var)
            result[key] = _maybe_round_binary(value)
        return result

    def add_piecewise_constant_constraint(
        self, x, y, ranges: list, constants: list, name_prefix: str
    ):
        """
        Enforces that variable `y` equals a constant from `constants` depending on the range that `x` falls into.
        
        For each piece i:
            `if x in [ranges[i][0], ranges[i][1]] then y = constants[i].`

        Assumptions:
            - The ranges must be non-overlapping. Otherwise, if x belongs to more ranges, the solver will choose one arbitrarily.
            - The value of x must be within the union of the ranges. Otherwise the solver will not find a feasible solution.
        
        This is modeled by:
        - introducing binary variables z[i] with sum(z) = 1,
        - for each piece i:
                `x >= L_i - M*(1 - z[i])`
                `x <= U_i + M*(1 - z[i])`
                `y <= constant[i] + M*(1 - z[i])`
                `y >= constant[i] - M*(1 - z[i])`

        Parameters
        ----------
        x: The continuous variable (created earlier) whose value determines the segment.
        y: The continuous variable whose value equals the corresponding constant.
        ranges: List of tuples [(L0, U0), (L1, U1), ...]
        constants: List of constants [c0, c1, ...] for each segment.
        name_prefix: A prefix for naming the added variables and constraints.
        
        Returns
        -------
        y: The created piecewise output variable.
        """
        if len(ranges) != len(constants):
            utils.logger.error(f"{__name__}: The length of `ranges` and `constants` must be the same.")
            raise ValueError("`ranges` and `constants` must have the same length.")

        pieces = len(ranges)
        Ls = [r[0] for r in ranges]
        Us = [r[1] for r in ranges]
        M = (max(Us) - min(Ls)) * 2

        # Create binary variables z[i] for each piece.
        z = self.add_variables(
            [(i) for i in range(pieces)],
            name_prefix=f"z_{name_prefix}",
            lb=0,
            ub=1,
            var_type="integer"
        )

        # Enforce that exactly one piece is active: sum_i z[i] == 1.
        self.add_constraint(self.quicksum(z[i] for i in range(pieces)) == 1, name=f"sum_z_{name_prefix}")

        # For each piece i, add the constraints:
        for i in range(pieces):
            L = Ls[i]
            U = Us[i]
            c = constants[i]
            # Link x with the range [L, U] if piece i is active.
            self.add_constraint(x >= L - M * (1 - z[i]), name=f"{name_prefix}_L_{i}")
            self.add_constraint(x <= U + M * (1 - z[i]), name=f"{name_prefix}_U_{i}")
            self.add_constraint(y <= c + M * (1 - z[i]), name=f"{name_prefix}_yU_{i}")
            self.add_constraint(y >= c - M * (1 - z[i]), name=f"{name_prefix}_yL_{i}")

    def add_square_outer_approximation_constraints(self, x, t, breakpoints, name_prefix: str) -> int:
        """
        Adds linear constraints stating that `t` is at least the tangent line of the convex function
        $x^2$ at every breakpoint $a$ in `breakpoints`:

        $$
        t \\geq 2 a x - a^2 \\quad \\text{for every } a \\in \\text{breakpoints}.
        $$

        Since $x^2 \\geq 2ax - a^2$ for all $x$ (with equality iff $x = a$), the set of feasible
        $(x, t)$ contains the epigraph $\\{t \\geq x^2\\}$ (an *outer* approximation). If `t` appears
        with a positive coefficient in a minimization objective, then at an optimum
        $t = \\max_a (2ax - a^2) \\leq x^2$, i.e. `t` is a piecewise-linear under-estimate of $x^2$ that
        is exact whenever $x$ is one of the breakpoints. Between two consecutive breakpoints $a < b$
        the under-estimation is at most $(b-a)^2/4$; for breakpoints in geometric progression with
        ratio $r$ (i.e. $b = ra$), the relative under-estimation is at most $((r-1)/(r+1))^2$.

        Works with every backend (only linear constraints are added).

        Parameters
        ----------
        x : variable or linear expression
            The quantity whose square is approximated.
        t : variable
            The variable that upper-bounds the approximation of $x^2$.
        breakpoints : iterable of float
            Tangent points. Duplicates are removed.
        name_prefix : str
            Prefix for the names of the added constraints.

        Returns
        -------
        int
            The number of constraints added.
        """
        unique_breakpoints = sorted({float(a) for a in breakpoints})
        for j, a in enumerate(unique_breakpoints):
            self.add_constraint(t >= 2.0 * a * x - a * a, name=f"{name_prefix}_tangent_{j}")
        return len(unique_breakpoints)

    def _timeout_handler(self, signum, frame):
        """Internal: mark *custom* timeout occurrence.

        Sets ``did_timeout`` which is later consulted by ``get_model_status``.
        """
        self.did_timeout = True
        # raise TimeoutException("Function timed out!")

    def fix_variable(self, var, value: Union[int, float]):
        """Fix an existing variable to a constant value by tightening its bounds.

        This avoids adding an explicit equality constraint (var == value) which can
        slow down solving compared to changing bounds directly.

        Parameters
        ----------
        var : backend variable object
            The variable returned previously by ``add_variables``.
        value : int | float
            The value to which the variable should be fixed.
        """

        # Normalize to float for solvers expecting floating bounds
        value = float(value)
        if self.external_solver == "gurobi":
            # Gurobi exposes direct LB / UB attributes
            try:
                var.LB = value
                var.UB = value
            except Exception as e:
                utils.logger.error(f"{__name__}: Could not fix gurobi variable: {e}")
                raise
        elif self.external_solver == "highs":
            # HiGHS: change column bounds using internal index of variable
            try:
                self.solver.changeColsBounds(
                    1,
                    np.array([var.index], dtype=np.int32),
                    np.array([value], dtype=np.float64 if isinstance(value, float) else np.int64),
                    np.array([value], dtype=np.float64 if isinstance(value, float) else np.int64),
                )
            except Exception as e:
                utils.logger.error(f"{__name__}: Could not fix highs variable: {e}")
                raise

    def solve_copy_with_fixed_variables(self, variables: list, values: list, time_limit: float, tolerance: float = None):
        """
        Solves a **copy** of the model, with the given variables fixed to the given values (and optionally another
        tolerance), within `time_limit` seconds. The model of this wrapper, and its solution, are not changed.
        Returns `(status, values of all variables in insertion order, objective value)`, with `None` values if the copy
        has no solution. Use `set_value_override()` to read these values through this wrapper.
        """
        tolerance = self.tolerance if tolerance is None else tolerance
        time_limit = max(float(time_limit), 1e-3)
        if self.external_solver == "highs":
            copy_solver = highspy.Highs()
            copy_solver.setOptionValue("output_flag", False)
            copy_solver.passModel(self.solver.getModel())
            copy_solver.setOptionValue("threads", self.threads)
            copy_solver.setOptionValue("presolve", "on")
            copy_solver.setOptionValue("time_limit", time_limit)
            copy_solver.setOptionValue("mip_rel_gap", tolerance)
            copy_solver.setOptionValue("mip_abs_gap", tolerance)
            copy_solver.setOptionValue("mip_feasibility_tolerance", tolerance)
            copy_solver.setOptionValue("primal_feasibility_tolerance", max(tolerance, 1e-7))
            copy_solver.setOptionValue("mip_heuristic_run_rens", bool(SolverWrapper.highs_run_rens))  # E63
            SolverWrapper._apply_highs_options(copy_solver, {name: value for name, value in self.highs_options.items()
                                                             if name not in ("time_limit", "log_to_console", "output_flag")})
            if len(variables) > 0:
                idxs = np.array([var.index for var in variables], dtype=np.int32)
                vals = np.array(values, dtype=np.float64)
                copy_solver.changeColsBounds(len(idxs), idxs, vals, vals)
            self._prepare_highs_scheduler()
            copy_solver.run()
            status = copy_solver.modelStatusToString(copy_solver.getModelStatus())
            status = {"Optimal": "kOptimal", "Infeasible": "kInfeasible", "Time limit reached": "kTimeLimit"}.get(status, status)
            has_solution = copy_solver.getInfo().primal_solution_status == 2
            if status != "kOptimal" or not has_solution:
                return status, None, None
            return status, list(copy_solver.getSolution().col_value), copy_solver.getInfo().objective_function_value
        elif self.external_solver == "gurobi":
            self.solver.update()
            copy_solver = self.solver.copy()
            copy_vars = copy_solver.getVars()
            for var, value in zip(variables, values):
                copy_vars[var.index].LB = value
                copy_vars[var.index].UB = value
            copy_solver.Params.TimeLimit = time_limit
            copy_solver.Params.MIPGap = tolerance
            copy_solver.Params.IntFeasTol = tolerance
            copy_solver.Params.FeasibilityTol = tolerance
            copy_solver.optimize()
            status = SolverWrapper.gurobi_status_to_highs.get(copy_solver.Status, copy_solver.Status)
            if status != "kOptimal":
                return status, None, None
            return status, [var.X for var in copy_vars], copy_solver.ObjVal

    def set_value_override(self, values: list = None, objective=None):
        """The values of all variables (and the objective value) returned by the getters of this wrapper, instead of
        those of the last solve (e.g. those of `solve_copy_with_fixed_variables()`); `None` restores the latter. The
        next `optimize()` clears it."""
        self._value_override = None if values is None else {"values": list(values), "objective": objective}

    def _run_with_timeout(self, timeout, func):
        """Execute ``func`` with an additional coarse timeout.

        A POSIX ``SIGALRM`` is armed for ``timeout`` (ceil) seconds. When it
        triggers we simply set ``did_timeout`` and allow control to return.
        Non-POSIX platforms currently fall back silently to just running the
        function (because signals are not available under Windows).

        Parameters
        ----------
        timeout : float
            Seconds before alarm.
        func : callable
            Zero-argument function (typically ``self.solver.optimize``).
        """
        # Use signal-based timeout on Unix-like systems
        if os.name == 'posix':
            signal.signal(signal.SIGALRM, self._timeout_handler)
            signal.alarm(math.ceil(timeout))  # Schedule the timeout alarm
            try:
                utils.logger.debug(f"{__name__}: Running the solver with integer timeout from the signal module (timeout {math.ceil(timeout)} sec)")
                func()
            except Exception as e:
                pass
            finally:
                signal.alarm(0)  # Disable alarm after execution



class HighsCustom(highspy.Highs):
    """Thin subclass of ``highspy.Highs`` exposing a no-solve objective setter.

    The stock ``Highs`` object couples ``minimize`` / ``maximize`` with an
    immediate solve. For modelling convenience we sometimes want to *build* a
    model incrementally and set/replace an objective multiple times before the
    first solve. ``set_objective_without_solving`` mirrors the internal logic of
    ``Highs.minimize`` / ``Highs.maximize`` sans the final call to ``solve``.
    """

    def __init__(self):
        super().__init__()

    def set_objective_without_solving(self, obj, sense: str = "minimize") -> None:
        """Set objective coefficients and sense without triggering ``solve``.

        Parameters
        ----------
        obj : linear expression
            Must be a linear expression (a single variable should be wrapped
            by the caller). Inequality expressions are rejected.
        sense : {"minimize", "min", "maximize", "max"}, default "minimize"
            Optimization direction.

        Raises
        ------
        Exception
            If the provided expression encodes an inequality.
        ValueError
            If ``sense`` is invalid.
        """

        if obj is not None:
            # if we have a single variable, wrap it in a linear expression
            # expr = highspy.highs_linear_expression(obj) if isinstance(obj, highspy.highs_var) else obj
            expr = obj

            if expr.bounds is not None:
                raise Exception("Objective cannot be an inequality")

            # reset objective
            super().changeColsCost(
                self.numVariables,
                np.arange(self.numVariables, dtype=np.int32),
                np.full(self.numVariables, 0, dtype=np.float64),
            )

            # if we have duplicate variables, add the vals
            idxs, vals = expr.unique_elements()
            super().changeColsCost(len(idxs), idxs, vals)
            super().changeObjectiveOffset(expr.constant or 0.0)

        if sense in ["minimize", "min"]:
            super().changeObjectiveSense(highspy.ObjSense.kMinimize)
        elif sense in ["maximize", "max"]:
            super().changeObjectiveSense(highspy.ObjSense.kMaximize)
        else:
            raise ValueError(f"Invalid objective sense: {sense}. Use 'minimize' or 'maximize'.")
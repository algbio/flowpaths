from math import log2
from math import ceil
import highspy
from typing import Union
import re
import os
import signal
import math
import numbers
import flowpaths.utils as utils
from flowpaths.utils import cpsatbackend
import numpy as np
import warnings


def objective_cutoff_solver_options(model) -> dict:
    """
    The solver options of the main (M)ILP of `model`: its `solver_options`, plus the solver option `objective_cutoff`
    if the optimization option `"objective_cutoff"` is set and the model supports it (class attribute
    `supports_objective_cutoff`: a linear objective to minimize). Set by
    [NumPathsOptimization](numpathsoptimization.md) when it decides its delta stopping rule with bounds: the model with
    k + 1 paths only needs to tell whether a solution within the threshold of the rule exists (infeasible: the rule
    holds), and, if so, its optimum. The cutoff is passed only to the main solver, never to the small (M)ILPs of the
    heuristics.
    """
    options = dict(getattr(model, "solver_options", None) or {})
    optimization_options = getattr(model, "optimization_options", None) or {}
    cutoff = optimization_options.get("objective_cutoff", None)
    if cutoff is not None and getattr(model, "supports_objective_cutoff", False):
        options["objective_cutoff"] = cutoff
        if isinstance(getattr(model, "solve_statistics", None), dict):
            model.solve_statistics["objective_cutoff"] = cutoff
    return options

class SolverWrapper:
    """Unified MILP/LP modelling convenience layer for HiGHS, Gurobi and CP-SAT.

    This class provides *one* API that delegates to the
    [HiGHS (``highspy``)](https://highs.dev),
    [Gurobi (``gurobipy``)](https://www.gurobi.com/solutions/gurobi-optimizer/) or
    [CP-SAT (``ortools``)](https://developers.google.com/optimization/cp/cp_solver) back-end.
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
    - CP-SAT (``flowpaths/utils/cpsatbackend.py``) is an exact solver over the
        integers, and nothing is rounded for it: a continuous variable (unless
        marked with ``implied_integer``), an infinite bound, or data that do not
        fit in 62 bits raise a ``ValueError``. Rational coefficients are
        scaled to integers exactly. ``tolerance`` has no meaning for it.

    Parameters
    ----------
    **kwargs :
        Flexible configuration. Recognised keys (all optional):

    - ``external_solver`` (str): ``"highs"`` (default), ``"gurobi"`` or
        ``"cpsat"`` (for integer variables; continuous variables need
        ``cpsat_real_step``, see below).
    - ``threads`` (int): Thread limit for solver (default: ``4``).
    - ``time_limit`` (float): Internal solver time limit in seconds
        (default: ``inf`` = no limit).
    - ``use_also_custom_timeout`` (bool): If ``True`` activate an *extra*
        signal based timeout equal to ``time_limit`` (default ``False``).
    - ``presolve`` (str): HiGHS presolve strategy (default ``"choose"``).
    - ``highs_presolve_aggregator`` (bool): whether the presolve of HiGHS uses
        its rule "aggregator" (default ``False``: it can make a feasible model
        infeasible).
    - ``highs_run_rens`` (bool): Whether HiGHS runs its RENS heuristic
        (default ``False``: in HiGHS 1.15.1 it can ignore the time limit).
    - ``log_to_console`` (str): ``"true"`` / ``"false"`` (default
        ``"false"``) - normalized to solver specific flags.
    - ``tolerance`` (float): MIP gap, feasibility, integrality tolerance
        applied uniformly (default ``1e-6``; must be >= 1e-9). CP-SAT is
        exact and ignores it.
    - ``optimization_sense`` (str): ``"minimize"`` or ``"maximize``
        (default ``"minimize"``).
    - ``gurobi_params`` (dict): optional extra Gurobi parameters passed
        through via ``Env.setParam`` before model creation.
    - ``cpsat_real_step`` (float): with CP-SAT, continuous variables are multiples
        of this step 1/D (default ``None``: they are an error). Afterwards their
        values are improved without this restriction, for fixed integer variables.
    - ``cpsat_params`` (dict): optional extra CP-SAT parameters (fields of
        ``SatParameters``, for example ``{"random_seed": 1}``), set before
        every solve.
    - ``objective_cutoff`` (float): for minimization, discard every solution
        whose objective value is larger than this value (with HiGHS, the
        constraint objective <= cutoff is added to the model before solving,
        for a linear objective; with Gurobi, the parameter ``Cutoff``). If no
        solution is within the cutoff, the model status is ``kInfeasible``
        (Gurobi's ``CUTOFF`` status is mapped to it). HiGHS' own option
        ``objective_bound`` is not used (with highspy 1.15.1 its MIP solver
        returned solutions above it as optimal). Default ``None`` (no
        cutoff). The models set it on their main solver only, from the
        optimization option ``"objective_cutoff"`` (see
        ``objective_cutoff_solver_options`` in ``abstractpathmodeldag``).

    Attributes
    ----------
    external_solver : str
            Active backend (``"highs"``, ``"gurobi"`` or ``"cpsat"``).
    solver : object
            Underlying solver object (``highspy.Highs``, ``gurobipy.Model`` or
            ``cpsatbackend.CpSatModel``).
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

    Raises
    ------
    ValueError
        If unsupported solver name, invalid optimization sense or an invalid
        tolerance (< 1e-9) is supplied.
    ImportError
        If ``external_solver`` is ``"cpsat"`` and OR-Tools is not installed.
    """
    # storing some defaults
    threads = 4
    time_limit = float('inf')
    presolve = "choose"
    # The aggregator of the presolve of HiGHS (seen with 1.15.1 and 1.16.1) can turn a feasible model into an infeasible one, and
    # then the loops over k, the lower bounds and the safety tests get a false proof. So it is off by default.
    highs_presolve_aggregator = False
    # Its bit in the HiGHS option presolve_rule_off (kPresolveRuleAggregator of HiGHS)
    HIGHS_PRESOLVE_RULE_AGGREGATOR = 1 << 12
    log_to_console = "false"
    external_solver = "highs"
    tolerance = 1e-6
    optimization_sense = "minimize"
    infeasible_status = "kInfeasible"
    use_also_custom_timeout = False
    # E63: whether HiGHS runs its RENS heuristic (HiGHS option mip_heuristic_run_rens). With an incumbent (for example one
    # found by HiGHS itself after a restart), the RENS sub-MIP of HiGHS 1.15.1 can run forever, ignoring the time limit
    # (kLeastAbsErrors with NumPathsOptimization on IsoQuant graphs: > 8 h with time_limit 20). So it is off by default;
    # the solver option `highs_run_rens=True` turns it back on.
    highs_run_rens = False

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
        # CUTOFF: no solution within the objective cutoff (see `objective_cutoff`), as HiGHS' kInfeasible
        6: "kInfeasible",
        9: "kTimeLimit",
        10: "kSolutionLimit",
        17: "kMemoryLimit",
    }

    def __init__(
        self,
        **kwargs
        ):

        self.external_solver = kwargs.get("external_solver", SolverWrapper.external_solver)  # Default solver
        self.cpsat_real_denominator = None
        if self.external_solver == "cpsat" and kwargs.get("cpsat_real_step", None) is not None:
            self.cpsat_real_denominator = cpsatbackend.real_step_denominator(kwargs["cpsat_real_step"])
        if self.external_solver == "auto":
            # (the models that choose the solver pass an explicit one, see flowpaths/utils/solverchoice.py)
            self.external_solver = "highs"
        self.time_limit = kwargs.get("time_limit", SolverWrapper.time_limit)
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
        # The linear objective of HiGHS (for objective_cutoff), and the objective to which the cutoff row was added
        self._highs_linear_objective = None
        self._highs_cutoff_applied_to = None

        self.did_timeout = False
        # Set to True by `set_objective` when the objective is a quadratic expression (Gurobi only)
        self.objective_is_quadratic = False
        # Not None if Gurobi returned an "optimal" solution that contradicts its own bound (see `_run_solver`)
        self.gurobi_inconsistent_optimum = None

        if self.external_solver == "highs":
            self.solver = HighsCustom()
            self.threads = kwargs.get("threads", SolverWrapper.threads)
            self.solver.setOptionValue("solver", "choose")
            self.solver.setOptionValue("threads", self.threads)
            self.solver.setOptionValue("time_limit", kwargs.get("time_limit", SolverWrapper.time_limit))
            self.solver.setOptionValue("presolve", kwargs.get("presolve", SolverWrapper.presolve))
            if not kwargs.get("highs_presolve_aggregator", SolverWrapper.highs_presolve_aggregator):
                self.solver.setOptionValue("presolve_rule_off", SolverWrapper.HIGHS_PRESOLVE_RULE_AGGREGATOR)
            self.solver.setOptionValue("log_to_console", kwargs.get("log_to_console", SolverWrapper.log_to_console))
            self.solver.setOptionValue("mip_rel_gap", self.tolerance)
            self.solver.setOptionValue("mip_feasibility_tolerance", self.tolerance)
            self.solver.setOptionValue("mip_abs_gap", self.tolerance)
            self.solver.setOptionValue("mip_rel_gap", self.tolerance)
            self.solver.setOptionValue("primal_feasibility_tolerance", max(self.tolerance, 1e-7))
            self.solver.setOptionValue("mip_heuristic_run_rens", bool(kwargs.get("highs_run_rens", SolverWrapper.highs_run_rens)))  # E63
        elif self.external_solver == "gurobi":
            import gurobipy

            self.env = gurobipy.Env(empty=True)
            self.env.setParam("OutputFlag", 0)
            self.env.setParam("LogToConsole", 1 if kwargs.get("log_to_console", SolverWrapper.log_to_console) == "true" else 0)
            self.env.setParam("OutputFlag", 1 if kwargs.get("log_to_console", SolverWrapper.log_to_console) == "true" else 0)
            self.env.setParam("TimeLimit", kwargs.get("time_limit", SolverWrapper.time_limit))
            self.env.setParam("Threads", kwargs.get("threads", SolverWrapper.threads))
            self.env.setParam("MIPGap", self.tolerance)
            self.env.setParam("IntFeasTol", self.tolerance)
            self.env.setParam("FeasibilityTol", self.tolerance)
            if self.objective_cutoff is not None:
                self.env.setParam("Cutoff", self.objective_cutoff)

            gurobi_params = kwargs.get("gurobi_params", {})
            if gurobi_params is None:
                gurobi_params = {}
            if not isinstance(gurobi_params, dict):
                utils.logger.error(f"{__name__}: `gurobi_params` must be a dict when using external_solver='gurobi'.")
                raise ValueError("`gurobi_params` must be a dict when using external_solver='gurobi'.")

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

        elif self.external_solver == "cpsat":
            cpsat_params = kwargs.get("cpsat_params", None) or {}
            if not isinstance(cpsat_params, dict):
                utils.logger.error(f"{__name__}: `cpsat_params` must be a dict when using external_solver='cpsat'.")
                raise ValueError("`cpsat_params` must be a dict when using external_solver='cpsat'.")
            self.threads = kwargs.get("threads", SolverWrapper.threads)
            self.solver = cpsatbackend.CpSatModel(
                time_limit=self.time_limit,
                threads=self.threads,
                log=kwargs.get("log_to_console", SolverWrapper.log_to_console) == "true",
                params=cpsat_params,
            )
            self.solver.objective_cutoff = self.objective_cutoff

        else:
            utils.logger.error(f"{__name__}: Unsupported solver type `{self.external_solver}`. Supported solvers are `highs`, `gurobi` and `cpsat`.")
            raise ValueError(
                f"Unsupported solver type `{self.external_solver}`, supported solvers are `highs`, `gurobi` and `cpsat`."
            )
        
        utils.logger.debug(f"{__name__}: solver_options (kwargs) = {kwargs}")

        # Pending bound updates to apply in batch before solving
        # Stores backend variables directly
        self._pending_fix_vars = []      # list[var]
        self._pending_fix_vals = []      # list[float]
        self._pending_lb_vars = []       # list[var]
        self._pending_lb_vals = []       # list[float]
        # MIP start values queued for HiGHS (see set_start_values)
        self._pending_start_values = {}  # dict[column index, float]
        # Whether set_start_values() was given values (with either solver)
        self.start_values_set = False

    def number(self, value):
        """``value`` in the arithmetic of the backend, for data that the models combine before passing them to a constraint.

        For CP-SAT, which has no tolerance, this is the exact number (an ``int`` or a ``Fraction``, see
        ``cpsatbackend.exact_number``): for example, ``number(100) * number(0.55)`` is 55, and not 55.00000000000001,
        which would exclude the value 55. For the other backends, ``value`` itself.
        """
        return cpsatbackend.exact_number(value) if self.external_solver == "cpsat" else value

    def queue_fix_variable(self, var, value: Union[int, float]):
        """Queue a variable to be fixed (LB=UB=value) in a later batch update."""
        self._pending_fix_vars.append(var)
        self._pending_fix_vals.append(value if self.external_solver == "cpsat" else float(value))

    def queue_set_var_lower_bound(self, var, lb: Union[int, float]):
        """Queue a variable to have its lower bound raised to ``lb`` in batch."""
        self._pending_lb_vars.append(var)
        self._pending_lb_vals.append(lb if self.external_solver == "cpsat" else float(lb))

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

            elif self.external_solver == "cpsat":
                for var, value in zip(self._pending_fix_vars, self._pending_fix_vals):
                    self.solver.set_bounds(var, value, value)
                for var, value in zip(self._pending_lb_vars, self._pending_lb_vals):
                    self.solver.set_bounds(var, lb=value)

        finally:
            # Clear queues regardless of success
            self._pending_fix_vars.clear()
            self._pending_fix_vals.clear()
            self._pending_lb_vars.clear()
            self._pending_lb_vals.clear()

    def add_variables(self, indexes, name_prefix: str, lb=0, ub=1, var_type="integer", implied_integer: bool = False):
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
        implied_integer : bool, default False
            Only for ``"continuous"`` variables with CP-SAT, which has integer
            variables only (the other backends ignore it). ``True`` states that
            the model has an optimal solution in which these variables are
            integers (if it has a solution), so that they can be declared
            integer without changing the optimum. Write the argument next to
            the call. A continuous variable without this mark is an error with
            CP-SAT.

        Returns
        -------
        dict | list
            Mapping from provided index to underlying solver variable objects
            (HiGHS returns an internal structure; Gurobi returns a dict).

        """
        
    # No internal tracking of prefixes; caller must avoid collisions.
        
        # Normalize bounds to per-index arrays when necessary
        def _materialize_bounds(param, default_value, param_name):
            # (CP-SAT keeps the exact values: a float has only 53 bits)
            to_bound = float if self.external_solver != "cpsat" else (lambda value: value)
            # scalar (numbers.Real also covers NumPy scalars such as np.int64 / np.float32, which are not int / float
            # and would otherwise reach the non-iterable fallback below and silently get the default bound)
            if isinstance(param, numbers.Real):
                return [to_bound(param)] * len(indexes)
            # dict mapping index -> value
            if isinstance(param, dict):
                vals = []
                missing = []
                for idx in indexes:
                    if idx in param:
                        vals.append(to_bound(param[idx]))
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
                return [to_bound(x) for x in seq]
            except TypeError:
                # Not iterable: only None means the default; anything else is an error (never a silent default bound)
                if param is None:
                    return [to_bound(default_value)] * len(indexes)
                raise TypeError(f"{param_name} must be a real number, a dict or a sequence, not {type(param).__name__}")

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
        elif self.external_solver == "cpsat":
            if var_type not in ("integer", "continuous", "binary"):
                raise KeyError(var_type)
            if var_type == "continuous" and self.cpsat_real_denominator is not None:
                return {
                    index: self.solver.add_real_variable(f"{name_prefix}{index}".replace(" ", ""), lower, upper, self.cpsat_real_denominator)
                    for index, lower, upper in zip(indexes, lbs, ubs)
                }
            if var_type == "continuous" and not implied_integer:
                utils.logger.error(f"{__name__}: the variables '{name_prefix}' are continuous (external_solver='cpsat')")
                raise ValueError(
                    f"The variables '{name_prefix}' of the model are continuous, but CP-SAT has only integer variables. "
                    "This model, with these data or options (e.g. fractional flow values, or path length factors), "
                    "needs external_solver 'highs' or 'gurobi'."
                )
            return {
                index: self.solver.add_variable(f"{name_prefix}{index}".replace(" ", ""), lower, upper)
                for index, lower, upper in zip(indexes, lbs, ubs)
            }

    def add_constraint(self, expr, name=""):
        """Add a linear (in)equation to the model.

        Parameters
        ----------
        expr : linear expression / bool
            The solver specific constraint expression.
        name : str, optional
            Optional identifier for the constraint.
        """
        if self.external_solver == "highs":
            self.solver.addConstr(expr, name=name)
        elif self.external_solver == "gurobi":
            self.solver.addConstr(expr, name=name)
        elif self.external_solver == "cpsat":
            self.solver.add_constraint(expr, name=name)

    def add_indicator_constraint(self, binary_var, binary_value: int, expr, name=""):
        """Add an indicator constraint (Gurobi and CP-SAT only).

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
        if self.external_solver == "cpsat":
            self.solver.add_constraint(expr, name=name, enforcement=(binary_var.index, binary_value))
            return
        if self.external_solver != "gurobi":
            raise ValueError("Indicator constraints are currently supported only with external_solver='gurobi' or 'cpsat'.")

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
          HiGHS completes a partial start by solving the model with the given values fixed, and ignores it if it is
          infeasible. HiGHS' RENS heuristic stays off by default (``highs_run_rens``).
        - CP-SAT: the values are search hints of the next ``optimize()``, possibly partial and infeasible. A value that
          is not an integer (up to 1e-6) is ignored.
        - The start values do not change the optimal objective value, only (possibly) the solving time.
          Several calls accumulate, and later values of the same variable overwrite earlier ones.
        """
        if not variable_values:
            return
        self.start_values_set = True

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
        elif self.external_solver == "cpsat":
            for var, value in variable_values.items():
                value *= getattr(var, "denominator", 1)
                if hasattr(var, "denominator") or abs(value - round(value)) <= 1e-6:
                    self.solver.hints[var.index] = int(round(value))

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

    def set_objective_cutoff(self, objective_cutoff: float):
        """Set the objective cutoff (see the solver option ``objective_cutoff``) of the next ``optimize()`` call.

        For minimization only. With HiGHS it must be called before the first ``optimize()`` with the current objective
        (the cutoff is a row added once per objective).
        """
        if isinstance(objective_cutoff, bool) or not isinstance(objective_cutoff, (int, float)) \
                or objective_cutoff != objective_cutoff:
            utils.logger.error(f"{__name__}: objective_cutoff must be a number, not {objective_cutoff!r}")
            raise ValueError(f"objective_cutoff must be a number, not {objective_cutoff!r}")
        if self.optimization_sense != "minimize":
            utils.logger.error(f"{__name__}: objective_cutoff is supported only for minimization")
            raise ValueError("objective_cutoff is supported only for minimization")
        if self.external_solver == "highs" and self._highs_cutoff_applied_to is not None:
            utils.logger.error(f"{__name__}: the objective cutoff of HiGHS was already added to the model")
            raise ValueError("The objective cutoff of HiGHS was already added to the model.")
        self.objective_cutoff = float(objective_cutoff)
        if self.external_solver == "gurobi":
            self.solver.setParam("Cutoff", self.objective_cutoff)
        elif self.external_solver == "cpsat":
            self.solver.objective_cutoff = self.objective_cutoff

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
        elif self.external_solver == "cpsat":
            self.solver.time_limit = float(time_limit)

    def add_binary_continuous_product_constraint(self, binary_var, continuous_var, product_var, lb, ub, name: str, product_ub=None):
        r"""
        Description
        -----------
        This function adds constraints to model the equality: `binary_var` * `continuous_var` = `product_var`.

        Assumptions:

        - `binary_var` $\in [0,1]$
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
        # HiGHS does not accept coefficients below 1e-9, so tiny positive upper bounds are increased (they remain valid)
        ub, product_ub = (1e-6 if x is not None and 0 < x < 1e-6 else x for x in (ub, product_ub))
        denominator = getattr(product_var, "denominator", None) if self.external_solver == "cpsat" else None
        if denominator is not None:
            # (the product is a multiple of the step, so its bounds are rounded to such multiples; the numbers remain small)
            ub, product_ub = (x if x is None else cpsatbackend.round_to_grid(x, denominator) for x in (ub, product_ub))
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
            An upper bound on `product_var` smaller than `integer_ub * ub`, which holds in the model anyway (nonnegative
            `continuous_var` only). If set, the product of `continuous_var` and the bit of value 2^i is bounded by
            `product_ub / 2^i`, rounded up if `product_ub` is an integer (see `product_ub` in
            `add_binary_continuous_product_constraint()`). This avoids unnecessarily large coefficients.
        """

        if integer_ub is not None and integer_ub <= 1:
            # integer_var is binary: a single McCormick product suffices
            self.add_binary_continuous_product_constraint(binary_var=integer_var, continuous_var=continuous_var,
                                                          product_var=product_var, lb=lb, ub=ub, name=name,
                                                          product_ub=product_ub)
            return
        # the bits encode integer_var, so their number depends on its upper bound (if known)
        max_value = integer_ub if integer_ub is not None else ub
        # (the number of bits of an integer, also above 2^53)
        num_bits = int(max_value).bit_length() if self.external_solver == "cpsat" else ceil(log2(max_value + 1))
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
            var_type="continuous",
            # comp_vars[i] == binary_vars[i] * continuous_var in every solution, and with CP-SAT continuous_var is an integer
            implied_integer=True,
        )

        # We encode comp_vars[i] == binary_vars[i] * continuous_var
        for i in bits:
            comp_ub = None
            if product_ub is not None:
                comp_ub = min(ub, -(-product_ub // 2**i) if isinstance(product_ub, int) else product_ub / 2**i)
            self.add_binary_continuous_product_constraint(
                binary_var=binary_vars[i],
                continuous_var=continuous_var,
                product_var=comp_vars[i],
                lb=lb,
                ub=ub,
                name=f"product_{i}_{name}",
                product_ub=comp_ub,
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
        elif self.external_solver == "cpsat":
            return cpsatbackend.quicksum(expr)

    def supports_quadratic_objective(self) -> bool:
        """Return whether the backend can optimize a quadratic objective over the (mixed-integer) model.

        - Gurobi: ``True`` (convex MIQPs are solved exactly; pass a ``gurobipy.QuadExpr`` to ``set_objective``).
        - HiGHS: ``False``. HiGHS solves continuous convex QPs, but not *mixed-integer* QPs: with
          highspy 1.15.1, a model with integer columns and a Hessian makes ``run()`` return
          ``HighsStatus.kError`` (log: *"Cannot solve MIQP problems with HiGHS"*), leaving the model
          status ``kNotset``. Moreover, the highspy modelling layer rejects products of variables
          (*"Only linear expressions are allowed."*). Use a piecewise-linear approximation instead,
          e.g. via ``add_square_outer_approximation_constraints``.
        - CP-SAT: ``False`` (this wrapper builds only linear models for it).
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
        - ``ValueError`` if ``sense`` is invalid.
        - ``ValueError`` if ``expr`` is quadratic and the backend is HiGHS, which cannot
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
                f"{'HiGHS cannot solve mixed-integer quadratic programs (MIQP)' if self.external_solver == 'highs' else 'only linear objectives are supported'}. "
                "Use external_solver='gurobi', or a piecewise-linear approximation of the quadratic terms "
                "(see SolverWrapper.add_square_outer_approximation_constraints)."
            )
        self.optimization_sense = sense

        if self.external_solver == "highs":
            self.solver.set_objective_without_solving(expr, sense=sense)
            self._highs_linear_objective = None if is_quadratic else expr
        elif self.external_solver == "gurobi":
            import gurobipy

            self.solver.setObjective(
                expr,
                gurobipy.GRB.MINIMIZE if sense in ["minimize", "min"] else gurobipy.GRB.MAXIMIZE,
            )
        elif self.external_solver == "cpsat":
            self.solver.set_objective(expr, minimize=sense in ["minimize", "min"])
        self.objective_is_quadratic = is_quadratic
        if is_quadratic:
            utils.logger.debug(f"{__name__}: Set a quadratic objective (the model is a (MI)QP).")

    def optimize(self):
        """Run the solver.

        Behaviour:

        - If ``time_limit`` is infinity OR ``use_also_custom_timeout`` is
            ``False`` we rely solely on the backend's time limit handling.
        - Otherwise we also arm a POSIX signal based timeout (coarse, whole
            seconds) which, when firing, sets ``did_timeout``. The underlying
            solver is not forcibly terminated beyond the signal alarm; we rely on
            cooperative interruption.
        """
        # Resetting the timeout flag
        self.did_timeout = False

        # For both solvers, we have the same function to call
        # If the time limit is infinite, we call the optimize function directly
        # Otherwise, we call the function with a timeout
        # Apply any queued bound updates right before solving
        self._apply_pending_bound_updates()

        if self.external_solver == "highs":
            self._apply_highs_objective_cutoff()
            self._apply_pending_start_values()
            self._prepare_highs_scheduler(self.threads)

        elif self.external_solver == "cpsat" and self.objective_cutoff is not None \
                and self.optimization_sense not in ("minimize", "min"):
            utils.logger.error(f"{__name__}: objective_cutoff is supported only for minimization")
            raise ValueError("objective_cutoff is supported only for minimization")

        if self.time_limit == float('inf') or (not self.use_also_custom_timeout):
            self._run_solver()
        elif self.external_solver == "cpsat":
            # _run_with_timeout ignores the exceptions of the solver; those of CP-SAT (an invalid model) must be raised
            errors = []

            def optimize():
                try:
                    self.solver.optimize()
                except Exception as error:
                    errors.append(error)
            self._run_with_timeout(self.time_limit, optimize)
            if errors:
                raise errors[0]
        else:
            utils.logger.debug(f"{__name__}: Running also with use_also_custom_timeout ({self.time_limit} sec)")
            self._run_with_timeout(self.time_limit, self._run_solver)

    def _run_solver(self):
        self.solver.optimize()
        if self.external_solver == "gurobi" and self._gurobi_optimum_is_inconsistent():
            self._solve_again_without_gurobi_presolve()

    def _gurobi_optimum_is_inconsistent(self) -> bool:
        """
        Whether Gurobi reports an optimal solution whose value is not within the gap of its own bound. This happens if the
        optimal solution of the presolved model becomes worse when it is mapped back to the model ("uncrushing solution degraded
        objective value" in the log of Gurobi 13.0.3).
        """
        model = self.solver
        if model.Status != 2 or not model.IsMIP or model.NumObj > 1:
            return False
        value, bound = model.ObjVal, model.ObjBound
        return abs(value - bound) > 10 * max(model.Params.MIPGap * abs(value), model.Params.MIPGapAbs, 1e-6 * max(1.0, abs(value)))

    def _solve_again_without_gurobi_presolve(self):
        model = self.solver
        utils.logger.warning(f"{__name__}: Gurobi reports an optimal solution of value {model.ObjVal}, but the bound {model.ObjBound}; "
                             f"solving again without presolve")
        presolve, time_limit = model.Params.Presolve, model.Params.TimeLimit
        remaining = time_limit - model.Runtime
        if remaining > 0:
            model.setParam("Presolve", 0)
            model.setParam("TimeLimit", remaining)
            try:
                model.reset()
                model.optimize()
            finally:
                # (the solution remains available: only optimize() and reset() discard it)
                model.setParam("Presolve", presolve)
                model.setParam("TimeLimit", time_limit)
        self.gurobi_inconsistent_optimum = "solved again" if remaining > 0 and not self._gurobi_optimum_is_inconsistent() else "not resolved"
        if self.gurobi_inconsistent_optimum == "not resolved":
            utils.logger.error(f"{__name__}: the solution of Gurobi may not be optimal: value {model.ObjVal}, bound {model.ObjBound}")

    def _apply_highs_objective_cutoff(self):
        # objective_cutoff with HiGHS: the row objective <= cutoff, added once per objective expression
        if self.objective_cutoff is None or self._highs_linear_objective is None:
            return
        if self.optimization_sense not in ("minimize", "min"):
            utils.logger.error(f"{__name__}: objective_cutoff is supported only for minimization")
            raise ValueError("objective_cutoff is supported only for minimization")
        if self._highs_cutoff_applied_to is self._highs_linear_objective:
            return
        self.solver.addConstr(self._highs_linear_objective <= self.objective_cutoff, name="objective_cutoff")
        self._highs_cutoff_applied_to = self._highs_linear_objective

    @staticmethod
    def _prepare_highs_scheduler(threads: int):
        """Reset HiGHS' process-wide scheduler if it was created with a different thread count.

        Without this, a HiGHS run requesting a different number of threads than the first run in the
        process returns without solving (model status ``kNotset``). The first flowpaths run in the process also
        resets it, since the scheduler may have been created by a direct use of highspy. Call it before every HiGHS
        run, also those without a `SolverWrapper` (`safeselection.max_weight_clique_ilp`).
        """
        previous = SolverWrapper._highs_scheduler_threads
        # previous is None: no flowpaths run yet in this process, but other code may have created the scheduler with
        # another thread count (e.g. a direct use of highspy), so it is reset too (E37f)
        if previous is None or previous != threads:
            utils.logger.debug(f"{__name__}: resetting the HiGHS scheduler ({previous} -> {threads} threads)")
            highspy.Highs.resetGlobalScheduler(True)
        SolverWrapper._highs_scheduler_threads = threads

    def write_model(self, filename):
        """Persist model to a file supported by the backend.

        Parameters
        ----------
        filename : str | os.PathLike
            Target path. HiGHS chooses format based on extension; Gurobi uses
            native ``write`` method behaviour. CP-SAT: ``.lp`` and ``.mps``
            files are written through HiGHS (with the rows scaled to integers),
            other extensions in CP-SAT's own format (text for ``.txt`` and
            ``.textproto``, otherwise binary).
        """
        if self.external_solver == "highs":
            self.solver.writeModel(filename)
        elif self.external_solver == "gurobi":
            self.solver.write(filename)
        elif self.external_solver == "cpsat":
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
            When using CP-SAT: if ``True`` return the name of CP-SAT's own
            status, e.g. ``"FEASIBLE"`` (a time limit with a solution) or
            ``"UNKNOWN"`` (without one).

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
            return self.solver.getModelStatus().name
        elif self.external_solver == "gurobi":
            return SolverWrapper.gurobi_status_to_highs.get(self.solver.status, self.solver.status) if not raw else self.solver.status
        elif self.external_solver == "cpsat":
            return self.solver.native_status if raw else self.solver.status

    def has_feasible_solution(self) -> bool:
        """Return whether the backend currently exposes a feasible incumbent.

        This is primarily used to recover a best-known solution on solver time
        limit. It is conservative: returns ``False`` when feasibility cannot be
        established with confidence.
        """
        status = self.get_model_status()

        if status in ("kOptimal", 2):
            return True

        if status != "kTimeLimit":
            return False

        if self.external_solver == "gurobi":
            try:
                return int(getattr(self.solver, "SolCount", 0)) > 0
            except Exception:
                return False

        if self.external_solver == "cpsat":
            return self.solver.solution is not None

        # HiGHS: best-effort incumbent check under time limit.
        try:
            objective_value = float(self.solver.getObjectiveValue())
            variable_values = self.solver.allVariableValues()
            return math.isfinite(objective_value) and len(variable_values) > 0
        except Exception:
            return False

    def get_all_variable_values(self):
        """Return values for all variables in solver insertion order."""
        if self.external_solver == "highs":
            return self.solver.allVariableValues()
        elif self.external_solver == "gurobi":
            return [var.X for var in self.solver.getVars()]
        elif self.external_solver == "cpsat":
            return [self.solver.get_value(var) for var in self.solver.variables]

    def get_all_variable_names(self):
        """Return names for all variables in solver insertion order."""
        if self.external_solver == "highs":
            return self.solver.allVariableNames()
        elif self.external_solver == "gurobi":
            return [var.VarName for var in self.solver.getVars()]
        elif self.external_solver == "cpsat":
            return [var.name for var in self.solver.variables]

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
        if self.external_solver == "highs":
            return self.solver.getObjectiveValue()
        elif self.external_solver == "gurobi":
            return self.solver.objVal
        elif self.external_solver == "cpsat":
            return self.solver.get_objective_value()

    def get_objective_bound(self):
        """Return the bound on the optimal objective value proven by the last solve.

        A lower bound when minimizing, an upper bound when maximizing: for example, after a time limit, the optimum is
        between this bound and the objective value of the incumbent.

        Returns
        -------
        float | None
            The bound, or ``None`` if the backend has none (or an infinite one).
        """
        if self.external_solver == "cpsat":
            return self.solver.get_objective_bound()
        try:
            bound = self.solver.getInfo().mip_dual_bound if self.external_solver == "highs" else self.solver.ObjBound
        except Exception:
            return None
        return bound if math.isfinite(bound) else None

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
        elif self.external_solver == "gurobi":
            def _val_of(v):
                return v.X
        elif self.external_solver == "cpsat":
            _val_of = self.solver.get_value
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

    # Up to this number of values of x, t >= x * x is written with linear rows only
    EXACT_SQUARE_MAX_ROWS = 64

    def add_exact_square_constraint(self, x, t, lb: int, ub: int, name_prefix: str) -> int:
        """
        With CP-SAT, for integer variables with lb <= x <= ub: `t >= x * x` exactly. Returns the number of linear rows.

        For every integer a, all integers x satisfy (x - a) * (x - a - 1) >= 0, i.e. x * x >= (2 * a + 1) * x - a * (a + 1), with equality
        for x = a and x = a + 1. So the rows t >= (2 * a + 1) * x - a * (a + 1) for lb <= a < ub are exact. For a larger range,
        only some of them are added, and the constraint t = x * x.
        """
        if self.external_solver != "cpsat":
            raise ValueError("add_exact_square_constraint needs external_solver='cpsat'")
        if ub <= lb:
            self.add_constraint(t >= lb * lb, name=f"{name_prefix}_value")
            return 1
        if ub - lb <= SolverWrapper.EXACT_SQUARE_MAX_ROWS:
            points = range(lb, ub)
        else:
            # around 0, and with growing distances up to the ends of the range
            points, step = {lb, ub - 1}, 1.0
            while step < max(abs(lb), abs(ub)):
                points |= {a for a in (int(step), -int(step) - 1) if lb <= a < ub}
                step *= 1.5
            points |= {a for a in (-1, 0) if lb <= a < ub}
            self.solver.squares.append((t.index, x.index))
        for a in sorted(points):
            self.add_constraint(t >= (2 * a + 1) * x - a * (a + 1), name=f"{name_prefix}_a={a}")
        return len(points)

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

        if self.external_solver == "cpsat":
            self.solver.set_bounds(var, value, value)
            return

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
    """Thin subclass of ``highspy.Highs`` with a no-solve objective setter.

    ``Highs.minimize`` / ``Highs.maximize`` set the objective and then solve at once. flowpaths builds a model
    first and solves only when the user calls ``solve()``, so it needs to set (or replace) the objective without
    solving. Older highspy versions offered no public way to do this, so flowpaths used to copy the internal
    steps of ``minimize`` without the final ``solve``. highspy now has the public ``Highs.setObjective(obj, sense)``
    (it sets the costs, the offset and the sense, and does not solve); this class delegates to it, so it relies only
    on highspy's public API.
    """

    _SENSES = {
        "minimize": highspy.ObjSense.kMinimize,
        "min": highspy.ObjSense.kMinimize,
        "maximize": highspy.ObjSense.kMaximize,
        "max": highspy.ObjSense.kMaximize,
    }

    def __init__(self):
        super().__init__()

    def set_objective_without_solving(self, obj, sense: str = "minimize") -> None:
        """Set (replace) the objective and its sense without triggering a solve.

        Parameters
        ----------
        obj : linear expression, single variable, number, or None
            The new objective. Coefficients of repeated variables are added, and the constant becomes the
            objective offset. Every variable not in ``obj`` gets cost 0 (the previous objective is replaced).
            ``None`` keeps the current costs and only changes the sense.
        sense : {"minimize", "min", "maximize", "max"}, default "minimize"
            Optimization direction.

        Raises
        ------
        ValueError
            If ``sense`` is invalid (checked before anything is changed).
        highspy.HighsError
            If ``obj`` is an inequality (raised by highspy).
        """
        if sense not in self._SENSES:
            raise ValueError(f"Invalid objective sense: {sense}. Use 'minimize' or 'maximize'.")
        # Public highspy API: sets the costs, offset and sense; does not solve.
        self.setObjective(obj, self._SENSES[sense])
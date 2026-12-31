"""
Internal helpers shared by the k-Least Squares models
([`kLeastSquares`](k-least-squares.md) and [`kLeastSquaresCycles`](k-least-squares-cycles.md)).

The least-squares objective $\\sum_e c_e (f_e - \\phi_e)^2$ is quadratic. Gurobi minimizes it exactly
(as a convex MIQP), while for HiGHS, which cannot solve MIQPs, the models minimize a piecewise-linear
convex *outer approximation*: for every edge $e$, a variable $t_e$ is bounded from below by the tangent
lines of the square of the residual $d_e = f_e - \\phi_e$ at a set of *breakpoints* (residual values),
and $\\sum_e c_e t_e$ is minimized. The functions in this module choose these breakpoints and validate
the related options.
"""

import math
import numbers
from . import cpsatbackend
from .logging import logger

# Ratio of the default geometric grid of breakpoints
DEFAULT_GEOMETRIC_RATIO = 2.0

# For float weights, the smallest step of the geometric grid is min(1, max_flow * FLOAT_MIN_STEP_FRACTION)
FLOAT_MIN_STEP_FRACTION = 2.0 ** -10

# We log a warning if an edge gets more than this number of breakpoints
LARGE_NUMBER_OF_BREAKPOINTS = 10_000

# Relative slack applied to a user-given objective upper bound, to be robust to floating point rounding
OBJECTIVE_UPPER_BOUND_RELATIVE_SLACK = 1e-9


def choose_solver(model, exact, weight_type, solver_options: dict) -> dict:
    """
    The solver options of a least-squares model. If no solver is given (or `"auto"`): CP-SAT for `exact=True` with
    integer weights (if OR-Tools is installed; `weight_type="auto"` is not resolved yet, and the model raises an error later if it means `float`), since HiGHS cannot solve the exact model; HiGHS otherwise, which
    `choose_solver_for_integer_weights` can change later. The choice and its reason are set in `model`, as by `solverchoice.resolve_solver`.
    """
    from flowpaths.utils import solverchoice
    from flowpaths.utils.solverwrapper import SolverWrapper
    options = dict(solver_options or {})
    if options.get("external_solver", SolverWrapper.external_solver if SolverWrapper.external_solver != "highs" else "auto") == "auto":
        cpsat = exact is True and weight_type in (int, "auto") and solverchoice.cpsat_is_available()
        options["external_solver"] = "cpsat" if cpsat or "cpsat_params" in options else "highs"
        model.external_solver_reason = "auto: exact=True with integer weights" if cpsat else (
            "auto: cpsat_params are given" if "cpsat_params" in options else f"auto: the default of {type(model).__name__}")
    else:
        options.setdefault("external_solver", SolverWrapper.external_solver)
        model.external_solver_reason = "given"
    model.external_solver = options["external_solver"]
    return options


def choose_solver_for_integer_weights(model, exact, breakpoints, weight_type, solver_options: dict, flows: dict, k, coefficients: list) -> tuple:
    """
    The second part of `choose_solver`, when the graph is known: with integer weights, and no solver, `exact` or `breakpoints` given, CP-SAT
    replaces HiGHS if it supports the data (see `solverchoice.resolve_solver` for the arguments). Returns the solver options, and whether the model is exact.
    """
    from flowpaths.utils import solverchoice
    if exact is not None or breakpoints is not None or weight_type is not int or not model.external_solver_reason.startswith("auto: the default"):
        return solver_options, model.exact
    # (the model adds the squares of the errors)
    largest = max((abs(f) for f in flows.values() if f is not None), default=0)
    options = {key: value for key, value in solver_options.items() if key != "external_solver"}
    options = solverchoice.resolve_solver(model, options, weight_type, flows, k=k, integer_flows=True, coefficients=[*coefficients, largest ** 2])
    return options, resolve_exact(exact, options, type(model).__name__)


def resolve_exact(exact, solver_options: dict, caller: str) -> bool:
    """
    Decide whether a least-squares model is solved exactly (MIQP) or via the piecewise-linear approximation.

    - `exact=None`: exact if `solver_options["external_solver"] == "gurobi"`, approximate otherwise (HiGHS).
    - `exact=True`: requires Gurobi, raises `ValueError` otherwise.
    - `exact=False`: always use the piecewise-linear approximation (also with Gurobi).

    With CP-SAT the model is always exact: the residuals are integers (integer weights and flow values are required, see
    `SolverWrapper.add_exact_square_constraint`).
    """
    if cpsatbackend.is_cpsat(solver_options):
        if exact is False:
            logger.error(f"{caller}: exact=False is not supported with external_solver='cpsat'")
            raise ValueError("exact=False is not supported with external_solver='cpsat': with integer weights it computes the squares exactly")
        return True
    # the default backend is the one SolverWrapper uses (its class attribute, which users can change)
    from flowpaths.utils.solverwrapper import SolverWrapper
    external_solver = (solver_options or {}).get("external_solver", SolverWrapper.external_solver)
    if exact is None:
        return external_solver == "gurobi"
    if not isinstance(exact, bool):
        logger.error(f"{caller}: exact must be True, False or None, not {exact!r}")
        raise ValueError(f"exact must be True, False or None, not {exact!r}")
    if exact and external_solver != "gurobi":
        logger.error(f"{caller}: exact=True requires external_solver='gurobi', not '{external_solver}'")
        raise ValueError(
            f"exact=True requires solver_options['external_solver'] = 'gurobi' (got '{external_solver}'). "
            "The least-squares objective is quadratic, and HiGHS cannot solve mixed-integer quadratic "
            "programs (MIQP). Use Gurobi for the exact model, or pass exact=None / exact=False to solve "
            "the piecewise-linear outer approximation with HiGHS (see `least_squares_breakpoints`)."
        )
    return exact


def check_breakpoints_spec(spec, caller: str, allow_dict: bool = True):
    """
    Validate a `least_squares_breakpoints` specification. Accepted values:

    - `None` or `"geometric"`: default geometric grid (ratio `DEFAULT_GEOMETRIC_RATIO`);
    - a number `r > 1`: geometric grid with ratio `r`;
    - `"integer"`: one breakpoint at every integer value of the explained flow;
    - a list (or tuple / set) of finite numbers: explicit residual values;
    - a dict mapping edges (or nodes) to any of the above (except a dict).
    """
    if spec is None:
        return
    if isinstance(spec, str):
        if spec in ("geometric", "integer"):
            return
        logger.error(f"{caller}: unknown least_squares_breakpoints '{spec}'")
        raise ValueError(f"least_squares_breakpoints must be None, 'geometric', 'integer', a number > 1, a list of numbers, or a dict; not '{spec}'")
    if isinstance(spec, bool):
        logger.error(f"{caller}: least_squares_breakpoints cannot be a bool")
        raise ValueError("least_squares_breakpoints cannot be a bool")
    if isinstance(spec, numbers.Real):
        if not math.isfinite(spec) or spec <= 1:
            logger.error(f"{caller}: the geometric ratio least_squares_breakpoints must be > 1, not {spec}")
            raise ValueError(f"The geometric ratio least_squares_breakpoints must be a finite number > 1, not {spec}")
        return
    if isinstance(spec, dict):
        if not allow_dict:
            logger.error(f"{caller}: least_squares_breakpoints cannot contain nested dicts")
            raise ValueError("least_squares_breakpoints cannot contain nested dicts")
        for value in spec.values():
            check_breakpoints_spec(value, caller, allow_dict=False)
        return
    if isinstance(spec, (list, tuple, set)):
        for value in spec:
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
                logger.error(f"{caller}: least_squares_breakpoints must contain only finite numbers, found {value!r}")
                raise ValueError(f"least_squares_breakpoints must contain only finite numbers, found {value!r}")
        return
    logger.error(f"{caller}: invalid least_squares_breakpoints {spec!r}")
    raise ValueError(f"least_squares_breakpoints must be None, 'geometric', 'integer', a number > 1, a list of numbers, or a dict; not {spec!r}")


def check_objective_upper_bound(objective_upper_bound, caller: str):
    """Validate `objective_upper_bound` (None or a finite non-negative number) and return it as a float (or None)."""
    if objective_upper_bound is None:
        return None
    if isinstance(objective_upper_bound, bool) or not isinstance(objective_upper_bound, numbers.Real) \
            or not math.isfinite(objective_upper_bound) or objective_upper_bound < 0:
        logger.error(f"{caller}: objective_upper_bound must be a finite non-negative number, not {objective_upper_bound!r}")
        raise ValueError(f"objective_upper_bound must be a finite non-negative number, not {objective_upper_bound!r}")
    return float(objective_upper_bound)


def objective_upper_bound_with_slack(objective_upper_bound: float) -> float:
    """Return the upper bound enlarged by a tiny relative slack, to be robust to floating point rounding."""
    return objective_upper_bound + OBJECTIVE_UPPER_BOUND_RELATIVE_SLACK * max(1.0, abs(objective_upper_bound))


def geometric_min_step(weight_type: type, max_flow_value: float) -> float:
    """
    Smallest step of the geometric grid: 1 for integer weights (so that residuals -1, 0, 1 are exact),
    and `min(1, max_flow_value * FLOAT_MIN_STEP_FRACTION)` for float weights.
    """
    if weight_type == int or max_flow_value <= 0:
        return 1.0
    return min(1.0, max_flow_value * FLOAT_MIN_STEP_FRACTION)


def residual_breakpoints(
    flow: float,
    lo: float,
    hi: float,
    spec=None,
    min_step: float = 1.0,
    integer_lattice: bool = False,
    caller: str = __name__,
) -> list:
    """
    Return the sorted residual values $a$ at which the tangent lines $t \\geq 2 a d - a^2$ of $d^2$ are placed
    for one edge with flow value `flow`, whose residual $d = f - \\phi$ ranges in `[lo, hi]` (so `hi <= flow`).

    Parameters
    ----------
    - `flow: float`: the flow value $f$ of the edge.
    - `lo, hi: float`: the range of reachable residuals.
    - `spec`: the breakpoints specification of this edge (see `check_breakpoints_spec`; not a dict).
        - `None` / `"geometric"` / `r > 1`: the residuals $0$, `hi` (normally $= f$, i.e. the edge is not covered), `lo`,
          and $\\pm \\delta r^j$ ($j = 0, 1, \\dots$) inside `[lo, hi]`, where $\\delta$ = `min_step`.
        - `"integer"`: every residual $f - j$ in `[lo, hi]`, for integers $j \\geq 0$ (i.e. every integer explained flow).
        - list: the given residuals, plus $0$ and `hi`.
    - `min_step: float`: the smallest step $\\delta$ of the geometric grid.
    - `integer_lattice: bool`: if `True`, residuals can only take values $f - j$ for integer $j$ (integer weights);
        every breakpoint is then replaced by its (one or two) nearest points of this lattice, since the
        approximation is exact at every breakpoint that is a reachable residual.
    """
    points = set()
    if isinstance(spec, str) and spec == "integer":
        j_min = max(0, math.ceil(flow - hi - 1e-9))
        j_max = math.floor(flow - lo + 1e-9)
        if j_max - j_min + 1 > LARGE_NUMBER_OF_BREAKPOINTS:
            logger.warning(f"{caller}: 'integer' breakpoints create {j_max - j_min + 1} tangents for an edge with flow value {flow}")
        return [flow - j for j in range(j_max, j_min - 1, -1)]

    if isinstance(spec, (list, tuple, set)):
        points.update(float(a) for a in spec)
        points.add(float(hi))
        if lo <= 0 <= hi:
            points.add(0.0)
    else:
        ratio = DEFAULT_GEOMETRIC_RATIO if spec is None or isinstance(spec, str) else float(spec)
        points.update([float(lo), float(hi)])
        if lo <= 0 <= hi:
            points.add(0.0)
        step = min_step
        while step < hi:
            if step > lo:
                points.add(step)
            step *= ratio
        step = min_step
        while -step > lo:
            if -step < hi:
                points.add(-step)
            step *= ratio

    if integer_lattice:
        # The two lattice points flow - ceil(flow - a) <= a <= flow - floor(flow - a) (a single one if a is on the lattice)
        points = {flow - math.ceil(flow - a - 1e-9) for a in points} | {flow - math.floor(flow - a + 1e-9) for a in points}

    if len(points) > LARGE_NUMBER_OF_BREAKPOINTS:
        logger.warning(f"{caller}: {len(points)} tangents for an edge with flow value {flow}")
    return sorted(points)

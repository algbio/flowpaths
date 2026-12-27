"""The automatic choice of the solver: `solver_options={"external_solver": "auto"}`, which is the default of the models.

`resolve_solver` turns the solver options of a model into options with an explicit solver, at construction, so that the
model and everything that it calls use the same solver:

- a solver given by the user is never changed (also if it is given for all models, by `SolverWrapper.external_solver`);
- `"cpsat"` for the models in which it was measured to be at least as good as HiGHS (class attribute
  `automatic_solver = "cpsat"`), if the weights are integers and the data are supported by CP-SAT; also for real weights, in
  steps of 0.01, in the models with `automatic_real_weights = True`;
- `"highs"` otherwise: real weights, no OR-Tools package, options that only HiGHS has, numbers that CP-SAT cannot represent.

The choice and its reason are in `model.external_solver`, `model.external_solver_reason` and in `solve_statistics`
(`"external_solver"`, `"external_solver_reason"`). Models without the attribute, and those written by users, use HiGHS.
"""
import importlib.util
import math
from fractions import Fraction

from flowpaths.utils import cpsatbackend
from flowpaths.utils.logging import logger

AUTO = "auto"
# Options that have a meaning only for HiGHS: a user who sets them expects HiGHS
HIGHS_OPTIONS = ("presolve", "highs_run_rens", "highs_presolve_aggregator")
# The numbers in the rows of CP-SAT (after scaling to integers) must be below 2^62; this limit leaves a margin
MAX_NUMBER = 2 ** 58
# The default step of the grid for real weights with CP-SAT
CPSAT_REAL_STEP = 0.01


def cpsat_is_available() -> bool:
    return importlib.util.find_spec("ortools") is not None


def _why_not_cpsat(model, solver_options: dict, weight_type, flows: dict, k, integer_flows: bool, coefficients: list):
    """The reason against CP-SAT, or `None`."""
    if getattr(type(model), "automatic_solver", "highs") != "cpsat":
        return f"the default of {type(model).__name__}"
    if weight_type is not None and weight_type is not int and not (weight_type is float and getattr(type(model), "automatic_real_weights", False)):
        return "the weights are not integers"
    for option in HIGHS_OPTIONS:
        if option in solver_options:
            return f"the option '{option}' of HiGHS is given"
    if not cpsat_is_available():
        return "OR-Tools is not installed"
    largest, denominator = 1, 1
    try:
        for edge, value in flows.items():
            if value is None:
                continue
            value = cpsatbackend.exact_number(value)
            if integer_flows and isinstance(value, Fraction):
                return f"the flow value {value} of the edge {edge} is not an integer"
            largest = max(largest, abs(value))
        for value in coefficients:
            if value is not None:
                value = Fraction(cpsatbackend.exact_number(value))
                denominator = math.lcm(denominator, value.denominator)
                largest = max(largest, abs(value))
    except (TypeError, ValueError):
        # (e.g. infinite values: the model reports them, or not, as before)
        return "a value is not a finite number"
    # The rows add the flow values of at most all edges, over the k paths; in graphs with cycles also over the traversals
    num_edges = len(flows) + 1
    if largest * denominator * num_edges ** 2 * max(1, k if k is not None else num_edges) > MAX_NUMBER:
        return "the numbers are too large"
    return None


def resolve_solver(model, solver_options: dict, weight_type, flows: dict, k: int = None, integer_flows: bool = False, coefficients=(),
                   against: str = None) -> dict:
    """
    The solver options of `model` with an explicit `"external_solver"` (a new dict), see the module documentation.

    - `flows`: the flow value (or `None`) of every edge that is not ignored; `integer_flows`: the model needs integers with CP-SAT.
    - `coefficients`: the other numbers of the model (error scaling factors, lengths, penalties, ...).
    - `against`: why this instance should not be solved by CP-SAT (e.g. a feature that it does not support), or `None`.
    """
    from flowpaths.utils.solverwrapper import SolverWrapper
    options = dict(solver_options or {})
    given = options.get("external_solver", None)
    if given is None and SolverWrapper.external_solver != "highs":
        given = SolverWrapper.external_solver
    if given is not None and given != AUTO:
        solver, reason = given, "given"
    elif "cpsat_params" in options:
        solver, reason = "cpsat", "auto: cpsat_params are given"
    else:
        why_not = against if against is not None and weight_type is int else _why_not_cpsat(model, options, weight_type, flows, k, integer_flows, list(coefficients))
        # (weight_type None: a model without weights)
        weights = "no weights" if weight_type is None else "integer weights" if weight_type is int else "real weights, in steps"
        solver, reason = ("cpsat", f"auto: {weights}") if why_not is None else ("highs", f"auto: {why_not}")
    options["external_solver"] = solver
    if solver == "cpsat" and weight_type is float and getattr(type(model), "cpsat_real_weights", False):
        # real weights on a grid (see flowpaths/utils/cpsatbackend.py)
        options.setdefault("cpsat_real_step", CPSAT_REAL_STEP)
    model.external_solver, model.external_solver_reason = solver, reason
    logger.info(f"{type(model).__name__}: solver {solver} ({reason})")
    return options


def statistics(model) -> dict:
    """The entries of `solve_statistics` on the solver; empty if it was not chosen here."""
    if getattr(model, "external_solver_reason", None) is None:
        return {}
    return {"external_solver": model.external_solver, "external_solver_reason": model.external_solver_reason}

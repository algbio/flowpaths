"""
The overall time budget of a model (E56).

The `time_limit` of `solver_options` is the budget of the whole model: it starts when the model is created, so the
preprocessing of the constructor (e.g. the constrained width of `k = None`, or of the components of the component split,
computed with `MinPathCover`) and the solve share it. Before, every `MinPathCover` call of the constructor got the full
time limit and the solver got it again, so a model could run for several times its limit (kLeastAbsErrors with
`k = None` and read-subpath constraints on an IsoQuant SIRV graph: 602 s with `time_limit` 300, notes/34).

- `start(model, solver_options)`: starts the budget of the model (only the first call counts).
- `remaining(model)`: the time left (`inf` without a time limit, or if the budget was not started).
- `solver_options(model, options)`: a copy of `options` whose `time_limit` is the time left (at least `MIN_TIME_LIMIT`).
- `apply_to_solver(model)`: lowers the time limit of `model.solver` to the time left; returns False if none is left.
"""
import time

# The smallest time limit passed to a solver (a non-positive time limit is not allowed)
MIN_TIME_LIMIT = 1e-3


def _limit(options) -> float:
    if not isinstance(options, dict):
        return float("inf")
    value = options.get("time_limit", float("inf"))
    return float("inf") if value is None else float(value)


def start(model, solver_options) -> None:
    if getattr(model, "_time_budget_start", None) is None:
        model._time_budget_start = time.perf_counter()
        model._time_budget_limit = _limit(solver_options)


def remaining(model) -> float:
    start_time = getattr(model, "_time_budget_start", None)
    limit = getattr(model, "_time_budget_limit", float("inf"))
    now = time.perf_counter()
    left = float("inf") if start_time is None or limit == float("inf") else limit - (now - start_time)
    # Feasibility children of an outer k-loop can have no local timebudget.start.
    # Their absolute deadline still includes preprocessing, construction and the
    # final rows added immediately before optimize().
    deadline = getattr(model, "_solve_deadline", float("inf"))
    return min(left, deadline - now)


def solver_options(model, options) -> dict:
    options = dict(options or {})
    left = remaining(model)
    if left != float("inf"):
        options["time_limit"] = max(MIN_TIME_LIMIT, min(_limit(options), left))
    return options


def apply_to_solver(model) -> bool:
    """Lowers the time limit of `model.solver` to the time left of the budget (never raises it; at least
    `MIN_TIME_LIMIT`, so that the solver still runs and reports its status, e.g. `kTimeLimit`). Returns False if the
    budget was already exhausted."""
    left = remaining(model)
    if left == float("inf"):
        return True
    solver = getattr(model, "solver", None)
    if solver is not None and left < getattr(solver, "time_limit", float("inf")):
        solver.set_time_limit(max(MIN_TIME_LIMIT, left))
    return left > 0

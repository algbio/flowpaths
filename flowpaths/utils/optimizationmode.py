"""
The optimization option `"mode"` of the models.

- `"auto"` (default): with CP-SAT and Gurobi, a small set of optimizations; the options that a model lists in its class
  attribute `options_only_in_extended_mode` are off. With HiGHS, which needs more help on hard instances, the same as `"extended"`.
- `"extended"`: all optimizations that can help, each one still applied only where its own default says so.

An option that is given explicitly (and is not `None`) always wins over the mode. The optimal objective value does not depend on the
mode.
"""

MODES = ("auto", "extended")
# The mode if none is given
DEFAULT_MODE = "auto"
SOLVERS_WITH_AUTO_MODE = ("cpsat", "gurobi")


def check_mode(optimization_options: dict) -> str:
    """The mode in `optimization_options` (default `DEFAULT_MODE`); raises a ValueError if it is not one of `MODES`."""
    optimization_options = optimization_options or {}
    mode = optimization_options.get("mode", None)
    if mode is None:
        return DEFAULT_MODE
    if mode not in MODES:
        raise ValueError(f'The optimization option "mode" must be one of {MODES}, not {mode!r}')
    return mode


def effective_mode(optimization_options: dict, solver_options: dict) -> str:
    """`"auto"` or `"extended"`, after replacing `"auto"` by `"extended"` for the solvers for which they are the same."""
    from flowpaths.utils.solverwrapper import SolverWrapper
    solver = (solver_options or {}).get("external_solver", SolverWrapper.external_solver)
    return check_mode(optimization_options) if solver in SOLVERS_WITH_AUTO_MODE else "extended"


def apply_mode(optimization_options: dict, solver_options: dict, only_in_extended_mode) -> dict:
    """
    A copy of `optimization_options` in which, in the mode `"auto"`, every option in `only_in_extended_mode` that is not given (or is
    `None`) is `False`. `solver_options` are those after the automatic choice of the solver.
    """
    options = dict(optimization_options or {})
    if effective_mode(options, solver_options) == "auto":
        for name in only_in_extended_mode:
            if options.get(name, None) is None:
                options[name] = False
    return options

"""
The CP-SAT (OR-Tools) backend of [`SolverWrapper`](solver-wrapper.md), used with
`solver_options={"external_solver": "cpsat"}` (OR-Tools is installed with flowpaths, except on platforms without a package of it).

CP-SAT is an exact solver over **integer** variables with 64-bit integer data. This module holds the model
(`CpSatModel`: variables, linear rows, objective, solution) and the linear expressions that the flowpaths models build
with the usual Python operators. It never rounds a model silently:

- **Numbers** are read exactly (`exact_number`): integers as they are, and a float as the shortest decimal number that
  Python prints for it, i.e. as the number typed by the user (`0.1` is 1/10).
- **Rows** `lb <= sum(c * x) <= ub` with rational coefficients are multiplied by the least common multiple D of the
  denominators of the coefficients. The left-hand side is then an integer, so `ceil(D * lb)` and `floor(D * ub)` give
  exactly the same integer solutions. A bound that lies strictly inside such an interval by at most `NEAR_INTEGER`
  (e.g. `<= 2.9999999`) would be accepted as `<= 3` by the solvers with a tolerance and means `<= 2` here: it can only be
  numerical noise, and it is an error.
- **Objectives** with rational coefficients are scaled in the same way, and their value is scaled back exactly.
- **Continuous variables** do not exist in CP-SAT. A variable declared `"continuous"` is accepted only if the model marks
  it with `implied_integer=True` (see `SolverWrapper.add_variables`), i.e. if it is proven that some optimal solution has
  an integer value there; otherwise it is an error.
- **Real variables on a grid.** With a step 1/D (`real_step`; the option `cpsat_real_step` of the models that support it), a
  continuous variable is an integer variable divided by D, and its bounds and the bounds of its rows are rounded to the grid
  with a tolerance (`NEAR_INTEGER`), as the other solvers have one. The solution is an optimum over the grid. Then
  `refine_real_values` fixes the integer variables, and solves the linear program over the real variables, without the grid.
- **Bounds** must be finite, and the activity of every row and of the objective must fit in 62 bits (`MAX_ACTIVITY`),
  so that no 64-bit computation of the solver can overflow; otherwise it is an error.

OR-Tools is imported only when a model is created.
"""

import importlib.util
import math
import numbers
import time
from fractions import Fraction

import flowpaths.utils as utils

SOLVER_NAME = "cpsat"

# Every row (and the objective), after scaling, must satisfy sum |c| * max(|lb|, |ub|) <= MAX_ACTIVITY, and so must the
# bounds of the variables. CP-SAT itself rejects models whose activities exceed half of the 64-bit range.
MAX_ACTIVITY = 2 ** 62 - 2
# A row bound within this distance of an integer, on the infeasible side of it, is considered numerical noise
NEAR_INTEGER = Fraction(1, 10 ** 6)

_ALTERNATIVES = (
    "CP-SAT solves only models over the integers. Use integer data (weight_type=int, integer flow values), or "
    "solver_options={'external_solver': 'highs'} or {'external_solver': 'gurobi'}."
)


def import_cp_model():
    """The module `ortools.sat.python.cp_model`, or an `ImportError` that says how to install it."""
    try:
        from ortools.sat.python import cp_model
    except ImportError as error:
        message = ("external_solver='cpsat' needs the package OR-Tools, which could not be imported "
                   f"({error}). Install it with: pip install ortools. It has no "
                   "package for some platforms and for very recent Python versions; use then external_solver 'highs'.")
        utils.logger.error(f"{__name__}: {message}")
        raise ImportError(message) from error
    return cp_model


def _error(message: str) -> ValueError:
    utils.logger.error(f"{__name__}: {message}")
    return ValueError(message)


# ------------------------------------------------------------------------------------------------ numbers
def exact_number(value):
    """
    `value` as an `int` if it is an integer, otherwise as a `Fraction`. A float is read as the shortest decimal number
    that represents it (that of `repr`), e.g. `0.1` is 1/10. Raises `ValueError` for infinite and `nan` values, and
    `TypeError` if `value` is not a real number.
    """
    if type(value) is int:
        return value
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else value
    if isinstance(value, numbers.Integral):  # also bool and the NumPy integers
        return int(value)
    if isinstance(value, numbers.Real):  # also the NumPy floats
        value = float(value)
        if not math.isfinite(value):
            raise _error(f"the value {value} is not finite: CP-SAT needs finite integer data")
        if value.is_integer():
            return int(value)
        return Fraction(repr(value))
    raise TypeError(f"expected a real number, not {type(value).__name__}")


def _is_infinite(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (int, Fraction)) and math.isinf(value)


# ------------------------------------------------------------------------------------------------ expressions
class _Operators:
    """The arithmetic of `CpSatVariable` and `CpSatExpression`: linear expressions with exact coefficients."""

    __slots__ = ()
    # NumPy scalars must not treat the expressions as arrays: `np.int64(2) * x` then calls `x.__rmul__`
    __array_ufunc__ = None

    def _parts(self):
        raise NotImplementedError

    def __add__(self, other):
        terms, constant = self._parts()
        terms = dict(terms)
        if isinstance(other, _Operators):
            other_terms, other_constant = other._parts()
            for index, coefficient in other_terms.items():
                terms[index] = terms.get(index, 0) + coefficient
            return CpSatExpression(terms, constant + other_constant)
        return CpSatExpression(terms, constant + exact_number(other))

    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __pos__(self):
        return self

    def __sub__(self, other):
        return self + (other * -1 if isinstance(other, _Operators) else -exact_number(other))

    def __rsub__(self, other):
        return self * -1 + other

    def __mul__(self, factor):
        if isinstance(factor, _Operators):
            raise TypeError("only linear expressions are supported with external_solver='cpsat' (product of variables)")
        factor = exact_number(factor)
        terms, constant = self._parts()
        return CpSatExpression({index: coefficient * factor for index, coefficient in terms.items()}, constant * factor)

    __rmul__ = __mul__

    def _compare(self, other, lower: bool, upper: bool):
        # self - other >= 0 (lower), self - other <= 0 (upper), or both
        if _is_infinite(other):
            if lower and upper:
                raise _error(f"an expression cannot be equal to {other}")
            if (other > 0) == lower:  # >= inf, or <= -inf
                raise _error(f"infeasible constraint: the bound is {other}")
            return CpSatConstraint({}, None, None)
        difference = self - other
        return CpSatConstraint(difference.terms, -difference.constant if lower else None,
                               -difference.constant if upper else None)

    def __le__(self, other):
        return self._compare(other, False, True)

    def __ge__(self, other):
        return self._compare(other, True, False)

    def __eq__(self, other):
        constraint = self._compare(other, True, True)
        if isinstance(self, CpSatVariable) and isinstance(other, CpSatVariable):
            constraint.same_variable = self is other
        return constraint

    def __ne__(self, other):
        raise TypeError("the constraint != is not supported")

    def __lt__(self, other):
        raise TypeError("strict inequalities are not supported")

    __gt__ = __lt__


class CpSatVariable(_Operators):
    """An integer variable of a `CpSatModel`: its position `index` in the model and its `name`."""

    __slots__ = ("index", "name")

    def __init__(self, index: int, name: str):
        self.index = index
        self.name = name

    def _parts(self):
        return {self.index: 1}, 0

    def __hash__(self):
        return hash(self.index)

    def __repr__(self):
        return self.name


class CpSatRealVariable(CpSatVariable):
    """A real variable on a grid: the integer variable `index` of the model, divided by `denominator`."""

    __slots__ = ("denominator", "_part")

    def __init__(self, index: int, name: str, denominator: int):
        super().__init__(index, name)
        self.denominator = denominator
        self._part = Fraction(1, denominator)

    def _parts(self):
        return {self.index: self._part}, 0


class CpSatExpression(_Operators):
    """A linear expression: `terms` is a dict from variable indices to exact coefficients. Never modified in place."""

    __slots__ = ("terms", "constant")
    __hash__ = None

    def __init__(self, terms: dict, constant=0):
        self.terms = terms
        self.constant = constant

    def _parts(self):
        return self.terms, self.constant

    def __repr__(self):
        return " + ".join([f"{c}*x{i}" for i, c in self.terms.items()] + [str(self.constant)])


class CpSatConstraint:
    """`lb <= sum(terms) <= ub`, where a bound can be `None` (none). Created by comparing expressions."""

    __slots__ = ("terms", "lb", "ub", "same_variable")

    def __init__(self, terms: dict, lb, ub):
        self.terms = terms
        self.lb = lb
        self.ub = ub
        self.same_variable = None

    def __bool__(self):
        # Variables are dictionary keys, for which Python can compare two of them
        if self.same_variable is not None:
            return self.same_variable
        raise TypeError("a constraint has no truth value (a chained comparison 'a <= x <= b' is not supported)")


def quicksum(items) -> CpSatExpression:
    """The sum of an iterable of expressions, variables and numbers."""
    terms, constant = {}, 0
    for item in items:
        if type(item) is CpSatVariable:
            terms[item.index] = terms.get(item.index, 0) + 1
        elif isinstance(item, _Operators):
            other_terms, other_constant = item._parts()
            for index, coefficient in other_terms.items():
                terms[index] = terms.get(index, 0) + coefficient
            constant += other_constant
        else:
            constant += exact_number(item)
    return CpSatExpression(terms, constant)


def _common_denominator(coefficients) -> int:
    denominator = 1
    for coefficient in coefficients:
        if type(coefficient) is not int:
            denominator = math.lcm(denominator, coefficient.denominator)
    return denominator


# ------------------------------------------------------------------------------------------------ the model
class CpSatModel:
    """
    An integer linear model solved with CP-SAT: the object `SolverWrapper.solver` with `external_solver="cpsat"`. The
    model is kept here and passed to CP-SAT by every `optimize()`, so rows, columns, bounds and the objective can be
    changed between solves.

    After `optimize()`:

    - `status`: a HiGHS style name. `"kOptimal"`, `"kInfeasible"` and `"kTimeLimit"` as for the other solvers (with
      `"kTimeLimit"`, `solution` is `None` if no solution was found yet); `"kSolutionLimit"` (see `solution_limit`), and
      `"kInterrupt"` if the search stopped before the time limit without a proof (a limit in `cpsat_params`, or Ctrl+C).
    - `native_status`: the name of CP-SAT's own status (`"OPTIMAL"`, `"FEASIBLE"`, `"INFEASIBLE"`, `"UNKNOWN"`).
    - `solution`: the list of the (int) values of the variables, or `None`.
    """

    def __init__(self, time_limit: float = float("inf"), threads: int = 4, log: bool = False, params: dict = None):
        self._cp_model = import_cp_model()
        self.time_limit = time_limit
        self.threads = threads
        self.log = log
        self.params = dict(params or {})
        self.solution_limit = None
        self.variables = []
        self.lower, self.upper = [], []
        # The indices of the real variables (see `add_real_variable`), and their values after `refine_real_values`
        self.real_indices = set()
        self.refined = None
        # The bounds of the rows with real variables before they are rounded to integers: position in `rows` -> (lb, ub)
        self._exact_bounds = {}
        # (variable indices, integer coefficients, integer lower / upper bound or None, name, enforcement literal);
        # the literal is None or (index of a binary variable, 0 or 1): the row holds only if the variable has this value
        self.rows = []
        # (index of t, index of x): the constraints t = x * x
        self.squares = []
        self._bounds_widened = False
        self._set_objective_data([], [], 1, 0, True)
        self.hints = {}
        self.objective_cutoff = None
        self._new_solver()  # validates the parameters
        self._clear_result()

    def _clear_result(self):
        self.status = "kNotset"
        self.native_status = None
        self.solution = None
        self.refined = None
        self._bound = None
        self.solve_info = {}

    # -------------------------------------------------------------------------------- variables
    def add_variable(self, name: str, lb, ub) -> CpSatVariable:
        """An integer variable with `lb <= x <= ub` (fractional bounds are rounded inwards, which is exact)."""
        lb, ub = self._integer_bounds(lb, ub, name)
        variable = CpSatVariable(len(self.variables), name)
        self.variables.append(variable)
        self.lower.append(lb)
        self.upper.append(ub)
        return variable

    def add_real_variable(self, name: str, lb, ub, denominator: int) -> CpSatRealVariable:
        """A variable with `lb <= x <= ub` whose values are multiples of `1 / denominator` (up to `refine_real_values`)."""
        lb, ub = self._grid_bounds(lb, ub, name, denominator)
        variable = CpSatRealVariable(len(self.variables), name, denominator)
        self.variables.append(variable)
        self.real_indices.add(variable.index)
        self.lower.append(lb)
        self.upper.append(ub)
        return variable

    def _grid_bounds(self, lb, ub, name: str, denominator: int) -> tuple:
        if not _is_infinite(lb):
            lb = _round_with_tolerance(exact_number(lb) * denominator, True)
        if not _is_infinite(ub):
            ub = _round_with_tolerance(exact_number(ub) * denominator, False)
        return self._integer_bounds(lb, ub, name)

    def _integer_bounds(self, lb, ub, name: str) -> tuple:
        if _is_infinite(lb) or _is_infinite(ub):
            raise _error(f"the variable {name} has an infinite bound ([{lb}, {ub}]), but CP-SAT needs finite bounds. "
                         "Give it a bound that some optimal solution satisfies.")
        lb = _round_bound(exact_number(lb), True, f"the lower bound of the variable {name}")
        ub = _round_bound(exact_number(ub), False, f"the upper bound of the variable {name}")
        if max(abs(lb), abs(ub)) > MAX_ACTIVITY:
            raise _error(f"the bounds [{lb}, {ub}] of the variable {name} do not fit in the 62 bits available with CP-SAT. "
                         "Use smaller data, or external_solver 'highs' or 'gurobi'.")
        return lb, ub

    def set_bounds(self, variable: CpSatVariable, lb=None, ub=None):
        """Replaces the given bounds of `variable`."""
        index = variable.index
        if type(variable) is CpSatRealVariable:
            current = [Fraction(x, variable.denominator) for x in (self.lower[index], self.upper[index])]
            new_lb, new_ub = self._grid_bounds(current[0] if lb is None else lb, current[1] if ub is None else ub,
                                               variable.name, variable.denominator)
        else:
            new_lb, new_ub = self._integer_bounds(
                self.lower[index] if lb is None else lb, self.upper[index] if ub is None else ub, variable.name)
        self._bounds_widened |= new_lb < self.lower[index] or new_ub > self.upper[index]
        self.lower[index], self.upper[index] = new_lb, new_ub

    # -------------------------------------------------------------------------------- rows
    def _check_activity(self, indices, coefficients, what: str):
        activity = sum(abs(c) * max(abs(self.lower[i]), abs(self.upper[i])) for i, c in zip(indices, coefficients))
        if activity > MAX_ACTIVITY or any(abs(c) > MAX_ACTIVITY for c in coefficients):
            raise _error(
                f"{what} can reach the absolute value {activity} with integer coefficients, which does not fit in the "
                "62 bits available with CP-SAT. The data are too large, or have too many decimals (they are scaled to "
                "integers exactly). Use smaller or rounder data, or external_solver 'highs' or 'gurobi'.")

    def add_constraint(self, constraint, name: str = "", enforcement: tuple = None):
        """Adds a `CpSatConstraint` (or a bool, for a constraint without variables)."""
        if isinstance(constraint, bool):
            # a comparison of two numbers
            constraint = CpSatConstraint({}, 0 if constraint else 1, None)
        if not isinstance(constraint, CpSatConstraint):
            raise TypeError(f"expected a constraint, not {type(constraint).__name__}")
        terms = [(index, c) for index, c in constraint.terms.items() if c != 0]
        scale = _common_denominator(c for _, c in terms)
        indices = [index for index, _ in terms]
        coefficients = [int(c * scale) for _, c in terms]
        what = f"the constraint '{name}'"
        lb = None if constraint.lb is None else constraint.lb * scale
        ub = None if constraint.ub is None else constraint.ub * scale
        if self.real_indices and any(index in self.real_indices for index in indices):
            self._exact_bounds[len(self.rows)] = (lb, ub)
            lb = None if lb is None else _round_with_tolerance(lb, True)
            ub = None if ub is None else _round_with_tolerance(ub, False)
        else:
            lb = None if lb is None else _round_bound(lb, True, what)
            ub = None if ub is None else _round_bound(ub, False, what)
        self._check_activity(indices, coefficients, what)
        # A side beyond the range of the row is replaced by the end of the 62-bit range: it is redundant, or infeasible
        # also after the replacement
        if lb is not None:
            lb = max(-MAX_ACTIVITY - 1, min(MAX_ACTIVITY + 1, lb))
        if ub is not None:
            ub = max(-MAX_ACTIVITY - 1, min(MAX_ACTIVITY + 1, ub))
        self.rows.append((indices, coefficients, lb, ub, name, enforcement))

    def delete_tail(self, num_rows: int, num_variables: int):
        """Deletes the rows with position >= `num_rows` and the variables with position >= `num_variables`."""
        del self.rows[num_rows:]
        self._exact_bounds = {row: bounds for row, bounds in self._exact_bounds.items() if row < num_rows}
        self.squares = [(t, x) for t, x in self.squares if t < num_variables and x < num_variables]
        self.real_indices = {index for index in self.real_indices if index < num_variables}
        del self.variables[num_variables:]
        del self.lower[num_variables:]
        del self.upper[num_variables:]
        self.hints = {index: value for index, value in self.hints.items() if index < num_variables}
        if any(index >= num_variables for index in self._objective_indices):
            self.set_objective(0)

    # -------------------------------------------------------------------------------- objective
    def _set_objective_data(self, indices, coefficients, scale, constant, minimize):
        # value = sum(coefficients * x) / scale + constant
        self._objective_indices = indices
        self._objective_coefficients = coefficients
        self._objective_scale = scale
        self._objective_constant = constant
        self.minimize = minimize

    def set_objective(self, expression, minimize: bool = True):
        """Replaces the objective by a linear expression, a variable or a number."""
        if not isinstance(expression, _Operators):
            expression = CpSatExpression({}, exact_number(expression))
        terms, constant = expression._parts()
        terms = [(index, c) for index, c in terms.items() if c != 0]
        scale = _common_denominator(c for _, c in terms)
        indices = [index for index, _ in terms]
        coefficients = [int(c * scale) for _, c in terms]
        self._check_activity(indices, coefficients, "the objective")
        self._set_objective_data(indices, coefficients, scale, constant, minimize)

    def _objective_from_scaled(self, scaled: int):
        return exact_number(Fraction(scaled, self._objective_scale) + self._objective_constant)

    def get_objective_value(self):
        """The exact objective value of the solution (an `int`, or a `float` if it is not an integer)."""
        self._check_solution()
        if self.refined is not None:
            return float(sum(c * self.refined.get(i, self.solution[i]) for i, c in zip(self._objective_indices, self._objective_coefficients))
                         / self._objective_scale + self._objective_constant)
        value = self._objective_from_scaled(
            sum(c * self.solution[i] for i, c in zip(self._objective_indices, self._objective_coefficients)))
        return value if type(value) is int else float(value)

    def get_objective_bound(self):
        """The bound on the optimum proven by the last solve (`None` if there is none)."""
        return self._bound

    def _check_solution(self):
        if self.solution is None:
            raise Exception(f"CP-SAT has no solution (status {self.status}).")

    def get_value(self, variable: CpSatVariable):
        self._check_solution()
        if type(variable) is CpSatRealVariable:
            value = self.solution[variable.index] if self.refined is None else self.refined[variable.index]
            return value / variable.denominator
        return self.solution[variable.index]

    def refine_real_values(self, time_limit: float = float("inf")) -> bool:
        """
        Replaces the values of the real variables in the solution by an optimum of the linear program that remains when the
        integer variables are fixed to their values, without the grid (solved by HiGHS). Returns whether this was done; the
        solution on the grid is feasible for this program, and remains if the program was not solved or is not better.
        """
        if self.solution is None or not self.real_indices:
            return False
        import highspy
        import numpy as np
        from flowpaths.utils.solverwrapper import SolverWrapper
        self.refined = None
        value = self.get_objective_value()
        real = sorted(self.real_indices)
        position = {index: j for j, index in enumerate(real)}
        # (in the units of the variables, not of the grid, and every row divided by its largest coefficient)
        infinity = highspy.kHighsInf
        row_lower, row_upper, starts, columns, entries = [], [], [0], [], []
        for row, (lb, ub) in self._exact_bounds.items():
            indices, coefficients, _, _, _, enforcement = self.rows[row]
            if enforcement is not None and self.solution[enforcement[0]] != enforcement[1]:
                continue
            fixed = sum(c * self.solution[i] for i, c in zip(indices, coefficients) if i not in position)
            terms = [(position[i], c) for i, c in zip(indices, coefficients) if i in position]
            scale = max(abs(c) * self.variables[real[j]].denominator for j, c in terms)
            row_lower.append(-infinity if lb is None else float((lb - fixed) / Fraction(scale)))
            row_upper.append(infinity if ub is None else float((ub - fixed) / Fraction(scale)))
            columns.extend(j for j, _ in terms)
            entries.extend(float(Fraction(c * self.variables[real[j]].denominator) / Fraction(scale)) for j, c in terms)
            starts.append(len(columns))
        costs = dict(zip(self._objective_indices, self._objective_coefficients))
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = len(real), len(row_lower)
        sign = 1 if self.minimize else -1
        lp.col_cost_ = np.array([sign * float(Fraction(costs.get(i, 0) * self.variables[i].denominator, self._objective_scale)) for i in real])
        lp.col_lower_ = np.array([self.lower[i] / self.variables[i].denominator for i in real], dtype=float)
        lp.col_upper_ = np.array([self.upper[i] / self.variables[i].denominator for i in real], dtype=float)
        lp.row_lower_, lp.row_upper_ = np.array(row_lower, dtype=float), np.array(row_upper, dtype=float)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_, lp.a_matrix_.index_ = np.array(starts, dtype=np.int32), np.array(columns, dtype=np.int32)
        lp.a_matrix_.value_ = np.array(entries, dtype=float)
        solver = highspy.Highs()
        solver.setOptionValue("output_flag", False)
        solver.setOptionValue("threads", 1)
        if not math.isinf(time_limit):
            solver.setOptionValue("time_limit", max(0.01, float(time_limit)))
        solver.passModel(lp)
        SolverWrapper._prepare_highs_scheduler(1)
        solver.run()
        if solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            utils.logger.debug(f"{__name__}: the linear program of the real values ended with {solver.getModelStatus()}")
            return False
        values = solver.getSolution().col_value
        self.refined = {i: values[j] * self.variables[i].denominator for j, i in enumerate(real)}
        refined_value = self.get_objective_value()
        if (refined_value - value) * sign > 0:
            self.refined = None
            return False
        return True

    # -------------------------------------------------------------------------------- solving
    def _new_solver(self):
        solver = self._cp_model.CpSolver()
        solver.parameters.num_workers = self.threads
        solver.parameters.log_search_progress = self.log
        for name, value in self.params.items():
            try:
                current = getattr(solver.parameters, str(name))
                if isinstance(value, (list, tuple)):
                    current.extend(value)  # a repeated parameter
                else:
                    setattr(solver.parameters, str(name), value)
            except Exception as exception:
                raise _error(f"failed to set the CP-SAT parameter '{name}' to '{value}': {exception}") from exception
        return solver

    def _build(self, with_names: bool = False):
        """The CP-SAT model and its variables, or `None` if a row without variables or an empty domain is infeasible."""
        cp_model = self._cp_model
        if self._bounds_widened:
            for indices, coefficients, _, _, name, _ in self.rows:
                self._check_activity(indices, coefficients, f"the constraint '{name}'")
            self._check_activity(self._objective_indices, self._objective_coefficients, "the objective")
            self._bounds_widened = False
        if any(lb > ub for lb, ub in zip(self.lower, self.upper)):
            return None
        model = cp_model.CpModel()
        if with_names:
            x = [model.new_int_var(lb, ub, v.name) for lb, ub, v in zip(self.lower, self.upper, self.variables)]
        else:
            x = [model.new_int_var(lb, ub, "") for lb, ub in zip(self.lower, self.upper)]
        weighted_sum = cp_model.LinearExpr.weighted_sum
        rows = self.rows
        cutoff = self._cutoff_row()
        if cutoff is not None:
            rows = rows + [cutoff]
        for indices, coefficients, lb, ub, name, enforcement in rows:
            if lb is None and ub is None:
                continue
            if not indices:
                if (lb is None or lb <= 0) and (ub is None or ub >= 0):
                    continue
                if enforcement is None:
                    return None
                # an enforced contradiction: the literal is false
                model.add(x[enforcement[0]] == 1 - enforcement[1])
                continue
            row = model.add_linear_constraint(
                weighted_sum([x[i] for i in indices], coefficients),
                cp_model.INT_MIN if lb is None else lb, cp_model.INT_MAX if ub is None else ub)
            if enforcement is not None:
                literal = x[enforcement[0]]
                row.only_enforce_if(literal if enforcement[1] == 1 else literal.negated())
            if with_names and name:
                row.with_name(name)
        for t, r in self.squares:
            model.add_multiplication_equality(x[t], [x[r], x[r]])
        if self._objective_indices:
            objective = weighted_sum([x[i] for i in self._objective_indices], self._objective_coefficients)
            model.minimize(objective) if self.minimize else model.maximize(objective)
        for index, value in self.hints.items():
            model.add_hint(x[index], value)
        return model, x

    def _cutoff_row(self):
        # objective <= cutoff, exactly: the scaled objective is an integer
        if self.objective_cutoff is None or self.objective_cutoff == float("inf"):
            return None
        if self.objective_cutoff == -float("inf"):
            return [], [], 1, None, "objective_cutoff", None
        ub = math.floor((exact_number(self.objective_cutoff) - self._objective_constant) * self._objective_scale)
        ub = max(-MAX_ACTIVITY - 1, min(MAX_ACTIVITY + 1, ub))
        return self._objective_indices, self._objective_coefficients, None, ub, "objective_cutoff", None

    def optimize(self):
        """Solves the model within `time_limit` seconds (including the time to pass it to CP-SAT)."""
        start = time.perf_counter()
        self._clear_result()
        built = self._build()
        hints_given, self.hints = len(self.hints), {}
        self.solve_info = {"build_time": time.perf_counter() - start, "num_hints": hints_given}
        if built is None:
            self.status, self.native_status = "kInfeasible", "INFEASIBLE"
            return
        model, _ = built
        solver = self._new_solver()
        bounds = []
        solver.best_bound_callback = bounds.append
        if self.time_limit != float("inf"):
            remaining = self.time_limit - self.solve_info["build_time"]
            if remaining <= 0:
                self.status, self.native_status = "kTimeLimit", "UNKNOWN"
                return
            solver.parameters.max_time_in_seconds = min(
                remaining, self.params.get("max_time_in_seconds", float("inf")))
        callback = None
        if self.solution_limit:
            callback = _solution_counter(self._cp_model, self.solution_limit)
            status = solver.solve(model, callback)
        else:
            status = solver.solve(model)
        self.native_status = solver.status_name(status)
        if self.native_status == "MODEL_INVALID":
            # cannot happen for the models accepted above; never report it as infeasible
            raise RuntimeError(f"CP-SAT rejected the model: {model.validate()}")
        elapsed = time.perf_counter() - start
        self.solve_info.update(solve_time=elapsed - self.solve_info["build_time"], num_conflicts=solver.num_conflicts,
                               num_branches=solver.num_branches, deterministic_time=solver.deterministic_time)
        if self.native_status in ("OPTIMAL", "FEASIBLE"):
            self.solution = [int(v) for v in solver.response_proto.solution]
            self.refine_real_values()
        if self.native_status == "OPTIMAL":
            self.status = "kOptimal"
            # (an optimum over the grid gives no bound for the real variables)
            self._bound = None if self.real_indices else self.get_objective_value()
            return
        if self.native_status == "INFEASIBLE":
            self.status = "kInfeasible"
            return
        # FEASIBLE or UNKNOWN: some limit was reached
        self._bound = None if self.real_indices else self._read_bound(bounds)
        if callback is not None and callback.count >= self.solution_limit:
            self.status = "kSolutionLimit"
        elif self.time_limit == float("inf") or (self._has_other_limits() and elapsed < 0.9 * self.time_limit):
            self.status = "kInterrupt"
        else:
            # (CP-SAT can stop slightly before its time limit)
            self.status = "kTimeLimit"

    def _has_other_limits(self) -> bool:
        return any(str(name).startswith("max_") or name == "stop_after_first_solution" for name in self.params)

    def _read_bound(self, bounds: list):
        # The best of the bounds reported during the search (the response of CP-SAT has a default 0 if there is none) and
        # of the bound from the domains of the variables. They are integers, passed as doubles: exact below 2^53,
        # otherwise moved outwards by their rounding.
        if not self._objective_indices:
            return None
        sign = 1 if self.minimize else -1
        best = sum(min(sign * c * self.lower[i], sign * c * self.upper[i])
                   for i, c in zip(self._objective_indices, self._objective_coefficients))
        for bound in bounds:
            if math.isfinite(bound):
                best = max(best, sign * int(bound) - (int(math.ulp(bound)) if abs(bound) >= 2 ** 53 else 0))
        value = self._objective_from_scaled(sign * best)
        return value if type(value) is int else float(value)

    # -------------------------------------------------------------------------------- files
    def write(self, filename):
        """
        Writes the model: `.lp` and `.mps` files are written by HiGHS (the scaled integer rows; not possible with
        indicator constraints or numbers above 2^53), any other extension in CP-SAT's own format, as text if the name
        ends with `txt` or `textproto`, and in binary otherwise.
        """
        filename = str(filename)
        if filename.endswith((".lp", ".mps")):
            return self._write_with_highs(filename)
        built = self._build(with_names=True)
        if built is None:
            raise _error("the model is trivially infeasible (an empty domain, or a false row without variables)")
        if filename.endswith("textproto"):
            with open(filename, "w") as file:
                file.write(str(built[0].proto))
        elif not built[0].export_to_file(filename):
            raise OSError(f"CP-SAT could not write the model to {filename}")

    def _write_with_highs(self, filename):
        import highspy
        cutoff = self._cutoff_row()
        rows = self.rows + ([] if cutoff is None else [cutoff])
        largest = max([abs(v) for v in self.lower + self.upper + self._objective_coefficients]
                      + [abs(v) for _, coefficients, lb, ub, _, _ in rows for v in coefficients + [lb or 0, ub or 0]],
                      default=0)
        if self.squares or largest > 2 ** 53 or any(enforcement is not None for *_, enforcement in rows):
            raise _error("a model with indicator constraints, or with numbers above 2^53, cannot be written as .lp or "
                         ".mps; use CP-SAT's own format (extension .txt)")
        highs = highspy.Highs()
        highs.setOptionValue("output_flag", False)
        inf = highspy.kHighsInf
        costs = dict(zip(self._objective_indices, self._objective_coefficients))
        for index, variable in enumerate(self.variables):
            highs.addCol(costs.get(index, 0), self.lower[index], self.upper[index], 0, [], [])
            highs.changeColIntegrality(index, highspy.HighsVarType.kInteger)
            highs.passColName(index, "".join(variable.name.split()))
        for position, (indices, coefficients, lb, ub, name, _) in enumerate(rows):
            highs.addRow(-inf if lb is None else lb, inf if ub is None else ub, len(indices), indices, coefficients)
        if not self.minimize:
            highs.changeObjectiveSense(highspy.ObjSense.kMaximize)
        if highs.writeModel(filename) == highspy.HighsStatus.kError:
            raise OSError(f"HiGHS could not write the model to {filename}")


def _near_integer_error(what: str, bound) -> ValueError:
    return _error(f"{what} has the bound {float(bound)!r}, which differs from an integer only by numerical noise. "
                  "CP-SAT has no tolerance: round the data. " + _ALTERNATIVES)


def _round_bound(bound, is_lower: bool, what: str) -> int:
    """`ceil(bound)` for a lower bound, `floor(bound)` for an upper one: exact for an integer left-hand side."""
    if type(bound) is int:
        return bound
    if bound.denominator == 1:
        return bound.numerator
    rounded = math.ceil(bound) if is_lower else math.floor(bound)
    # lb = n + noise, or ub = n - noise, where the solvers with a tolerance accept n
    if 1 - abs(rounded - bound) <= NEAR_INTEGER:
        raise _near_integer_error(what, bound)
    return rounded


def _round_with_tolerance(bound, is_lower: bool) -> int:
    """As `_round_bound`, but a bound that misses an integer by numerical noise is rounded to it (rows on a grid)."""
    if type(bound) is int:
        return bound
    return math.ceil(bound - NEAR_INTEGER) if is_lower else math.floor(bound + NEAR_INTEGER)


def round_to_grid(upper_bound, denominator: int):
    """The largest multiple of `1 / denominator` that is at most `upper_bound` (up to numerical noise)."""
    return exact_number(Fraction(_round_with_tolerance(exact_number(upper_bound) * denominator, False), denominator))


def _solution_counter(cp_model, limit: int):
    class SolutionCounter(cp_model.CpSolverSolutionCallback):
        def __init__(self):
            super().__init__()
            self.count = 0

        def on_solution_callback(self):
            self.count += 1
            if self.count >= limit:
                self.stop_search()

    return SolutionCounter()


# ------------------------------------------------------------------------------------------------ options of the models
def is_cpsat(solver_options: dict) -> bool:
    """Whether `solver_options` ask for the CP-SAT backend."""
    from flowpaths.utils.solverwrapper import SolverWrapper
    return (solver_options or {}).get("external_solver", SolverWrapper.external_solver) == SOLVER_NAME


def with_options_off(optimization_options: dict, solver_options: dict, names) -> dict:
    """
    The optimization options of a model, with `False` for the options `names` that are not given (or `None`, the default) if
    the solver is CP-SAT. A new dictionary; with another solver, a copy of the given one.
    """
    options = dict(optimization_options or {})
    if is_cpsat(solver_options):
        for name in names:
            if options.get(name, None) is None:
                options[name] = False
    return options


def real_step_denominator(step) -> int:
    """The integer D of the option `cpsat_real_step` = 1/D."""
    try:
        inverse = 1 / exact_number(step) if not isinstance(step, bool) else 0
    except (TypeError, ValueError, ZeroDivisionError):
        inverse = 0
    if inverse < 1 or Fraction(inverse).denominator != 1:
        raise _error(f"cpsat_real_step must be 1/D for a positive integer D (e.g. 0.01), not {step!r}")
    return int(inverse)


def real_step(solver_options: dict) -> float:
    """The step of the grid of the real variables with CP-SAT; 0 without a grid (also with the other solvers)."""
    if not is_cpsat(solver_options) or (solver_options or {}).get("cpsat_real_step") is None:
        return 0
    return 1 / real_step_denominator(solver_options["cpsat_real_step"])


def round_up_to_real_grid(value, solver_options: dict):
    """With real variables on a grid: the smallest multiple of the step that is at least `value`; otherwise `value`."""
    if real_step(solver_options) == 0:
        return value
    denominator = real_step_denominator(solver_options["cpsat_real_step"])
    return exact_number(Fraction(_round_with_tolerance(exact_number(value) * denominator, True), denominator))


def check_weight_type(weight_type: type, solver_options: dict, caller: str):
    """
    When CP-SAT is asked for: raises `ImportError` if OR-Tools is not installed (also for an instance that no solver would
    need to see), and `ValueError` if a model with weights of type `weight_type` cannot be solved by CP-SAT.
    """
    if not is_cpsat(solver_options):
        return
    if importlib.util.find_spec("ortools") is None:
        import_cp_model()
    if weight_type is not int and (solver_options or {}).get("cpsat_real_step") is None:
        name = getattr(weight_type, "__name__", weight_type)
        raise _error(f"{caller}: weight_type={name} is not supported with external_solver='cpsat'. {_ALTERNATIVES}")


def check_integer_flows(flows: dict, solver_options: dict, caller: str):
    """
    Raises `ValueError` if a flow value (of the dict `edge -> value`, `None` if missing) is not an integer, for a model
    whose edge errors `|f - explained flow|` are then not integers, when CP-SAT is asked for.
    """
    # (with real variables on a grid the errors can be fractional)
    if not is_cpsat(solver_options) or solver_options.get("cpsat_real_step") is not None:
        return
    for edge, value in flows.items():
        if value is not None and value != round(value):
            raise _error(f"{caller}: the flow value {value} of the edge {edge} is not an integer, which is not supported "
                         f"with external_solver='cpsat'. {_ALTERNATIVES}")


def model_numbers(values: dict, solver_options: dict) -> dict:
    """The dict `values` with exact numbers for CP-SAT (see `exact_number`), otherwise `values` itself."""
    if not is_cpsat(solver_options):
        return values
    return {key: exact_number(value) for key, value in values.items()}


def check_not_cpsat(solver_options: dict, caller: str, reason: str):
    """Raises `ValueError` if `solver_options` ask for CP-SAT, for a model that does not support it."""
    if is_cpsat(solver_options):
        raise _error(f"{caller} is not supported with external_solver='cpsat': {reason}. "
                     "Use solver_options={'external_solver': 'highs'} or {'external_solver': 'gurobi'}.")


def helper_solver_options(solver_options: dict, statistics: dict, helper: str) -> dict:
    """
    The solver options of an internal helper model that is inherently continuous (e.g. a linear program giving a bound or
    a heuristic solution): with CP-SAT, HiGHS solves it, which is recorded in `statistics["helper_solvers"][helper]`.
    With the other solvers, `solver_options` unchanged.
    """
    if not is_cpsat(solver_options):
        return solver_options
    if isinstance(statistics, dict):
        statistics.setdefault("helper_solvers", {})[helper] = "highs"
    options = {key: value for key, value in solver_options.items() if key not in ("cpsat_params", "cpsat_real_step")}
    options["external_solver"] = "highs"
    return options

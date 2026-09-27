"""
The common core of all models over `k` source-to-sink paths (in a DAG, [`AbstractPathModelDAG`](abstract-path-model.md))
or walks (in a graph with cycles, [`AbstractWalkModelDiGraph`](abstract-walk-model.md)).

Both abstract classes derive from `AbstractSourceSinkModel`, which holds what does not depend on paths vs walks:

- the solve logic (`solve()`, `_solve_once()`): the component split, the rows of the safety cuts that need the variables
  of the child class, the iterated safety restarts, one solver call, the incumbent on a timeout;
- the solved / incumbent state and its accessors (`is_solved()`, `has_incumbent_solution()`, ...);
- the core optimizations inherited through mixins: the excess-flow and weight-determining cuts
  (`flowpaths/utils/safetycuts.py`), the safety restarts (`flowpaths/utils/safetyrestarts.py`) and the flowtigs
  (`flowpaths/utils/flowtigs.py`);
- the abstract methods every model implements (`get_solution()`, `get_objective_value()`, `is_valid_solution()`,
  `get_lowerbound_k()`).

See `docs/adding-a-model.md` for how to add a new model, and which hooks unlock which optimizations.
"""

import time
from abc import ABC, abstractmethod

import flowpaths.utils as utils
from flowpaths.utils import safetycuts
from flowpaths.utils import safetyrestarts
from flowpaths.utils import flowtigs


class AbstractSourceSinkModel(safetycuts.SafetyCutsMixin, safetyrestarts.SafetyRestartsMixin, flowtigs.FlowtigsMixin, ABC):
    """
    The common base class of [`AbstractPathModelDAG`](abstract-path-model.md) and
    [`AbstractWalkModelDiGraph`](abstract-walk-model.md). A new model derives from one of these two classes, not from
    this one directly.
    """

    # Whether the edge values of the incumbent are rounded to 0/1 (paths in a DAG) or kept as multiplicities (walks)
    _incumbent_edge_values_are_binary = False

    # ------------------------------------------------------------------ hooks of the child abstract classes
    def _has_external_solution(self) -> bool:
        """Whether the solution was given from outside (e.g. `external_solution_paths`), so that there is nothing to solve."""
        return False

    def _record_solve_once_statistics(self, start_time: float):
        """Records in `solve_statistics` the statistics of one solver call started at `start_time` (see `_solve_once()`)."""
        pass

    # ------------------------------------------------------------------ solving
    def solve(self) -> bool:
        """
        Solves the optimization model for the current instance.

        Returns
        ----------
        - True if the model is solved successfully, False otherwise.

        The method first checks if an external solution is already provided. If so, it sets the
        solved attribute to True and returns True.

        If not, it optimizes the model using the solver, and records the solve time and solver status
        in the solve_statistics dictionary. If the solver status indicates an optimal solution
        (either 'kOptimal' (highs) or status code 2 (gurobi)), it sets the solved attribute to True and returns True.
        Otherwise, it sets the solved attribute to False and returns False.
        """
        utils.logger.info(f"{__name__}: solving...")

        # The model is solved on the weakly connected components of its graph (see utils/componentsplit.py)
        if getattr(self, "_component_split", None) is not None:
            return self._component_split.solve()

        # If we already received an external solution, we don't need to solve the model
        if self._has_external_solution():
            utils.logger.info(f"{__name__}: no need to solve, we have an external solution.")
            self._is_solved = True
            return True

        # The rows of the excess-flow and weight-determining cuts that need the variables of the child class
        # (see flowpaths/utils/safetycuts.py)
        self._finalize_safety_cuts()

        # Iterated safety restarts (see flowpaths/utils/safetyrestarts.py)
        if self._safety_restarts_apply():
            return self._solve_with_safety_restarts()
        return self._solve_once()

    def _solve_once(self) -> bool:
        """Solves the (M)ILP once, within the time limit of the solver (see `solve()`)."""
        # self.write_model(f"model-{self.id}.lp")
        start_time = time.perf_counter()
        self.solver.optimize()
        self._record_solve_once_statistics(start_time)

        self._has_incumbent_solution = False
        self._incumbent_objective_value = None
        self._incumbent_edge_vars_sol = None

        solver_status = self.solver.get_model_status()
        if solver_status == "kOptimal" or solver_status == 2:
            self._is_solved = True
            utils.logger.info(f"{__name__}: solved successfully. Objective value: {self.get_objective_value()}")
            return True

        # Store best incumbent on timeout (without marking solved).
        if solver_status == "kTimeLimit" and self.solver.has_feasible_solution():
            self._store_incumbent_solution()
            self._is_solved = False
            utils.logger.warning(
                f"{__name__}: solver reached time limit; stored best feasible incumbent. Objective value: {self._incumbent_objective_value}",
            )
            return False

        self._is_solved = False
        return False

    def _store_incumbent_solution(self):
        """Capture the current solver incumbent into dedicated instance variables."""
        if self._incumbent_edge_values_are_binary:
            self._incumbent_edge_vars_sol = self.solver.get_values(self.edge_vars, binary_values=True)
        else:
            self._incumbent_edge_vars_sol = self.solver.get_values(self.edge_vars)
        self._has_incumbent_solution = True
        try:
            self._incumbent_objective_value = self.solver.get_objective_value()
        except Exception:
            self._incumbent_objective_value = None

    # ------------------------------------------------------------------ solved / incumbent state
    def check_is_solved(self):
        if not self.is_solved():
            utils.logger.error(f"{__name__}: Model not solved. If you want to solve it, call the `solve` method first.")
            raise Exception(
                "Model not solved. If you want to solve it, call the `solve` method first. \
                  If you already ran the `solve` method, then the model is infeasible, or you need to increase parameter time_limit.")

    def is_solved(self):
        return self._is_solved

    def has_incumbent_solution(self) -> bool:
        return self._has_incumbent_solution

    def get_incumbent_objective_value(self):
        if not self.has_incumbent_solution():
            raise Exception("No incumbent solution stored.")
        return self._incumbent_objective_value

    def set_solved(self):
        self._is_solved = True

    # ------------------------------------------------------------------ what every model implements
    @abstractmethod
    def get_solution(self):
        """
        Implement this class in the child class to return the full solution of the model.
        The solution paths are obtained with the get_solution_paths method.
        """
        pass

    @abstractmethod
    def get_lowerbound_k(self):
        """
        Implement this class in the child class to return a lower bound on the number of solution paths to the model.
        If you have no lower bound, you should implement this method to return 1.
        """
        pass

    @abstractmethod
    def is_valid_solution(self) -> bool:
        """
        Implement this class in the child class to perform a basic check whether the solution is valid.

        If you cannot perform such a check, provide an implementation that always returns True.
        """
        pass

    @abstractmethod
    def get_objective_value(self):
        """
        Implement this class in the child class to return the objective value of the model. This is needed to be able to
        compute the safe paths (i.e. those appearing any optimum solution) for any child class.

        A basic objective value is `k` (when we're trying to minimize the number of paths). If your model has a different
        objective, you should implement this method to return the objective value of the model. If your model has no objective value,
        you should implement this method to return None.
        """
        pass

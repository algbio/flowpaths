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

    # Path polishing (see _polish_invalid_solution()): the default of the optimization option "path_polishing", and
    # the tolerance of the second step
    path_polishing = True
    path_polishing_tolerance = 1e-9

    # ------------------------------------------------------------------ hooks of the child abstract classes
    def _has_external_solution(self) -> bool:
        """Whether the solution was given from outside (e.g. `external_solution_paths`), so that there is nothing to solve."""
        return False

    def _record_solve_once_statistics(self, start_time: float):
        """Records in `solve_statistics` the statistics of one solver call started at `start_time` (see `_solve_once()`)."""
        pass

    def _encode_edge_multiplicity_product(self, u, v, i, product_var, weight_var, weight_ub, name: str,
                                          product_ub=None, integer_ub=None, is_path_weight: bool = True):
        """
        Encodes `product_var == weight_var * edge_vars[(u, v, i)]`, where `edge_vars` are binary (paths in a DAG) or
        multiplicities (walks). Implemented by `AbstractPathModelDAG` and `AbstractWalkModelDiGraph`; the models call
        `_encode_weight_product()` instead.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------ weight products (core helper for all models)
    def _encode_weight_product(self, u, v, i, product_var, weight_var, weight_ub, name: str,
                               product_ub=None, integer_ub=None, is_path_weight: bool = True):
        """
        Encodes `product_var == weight_var * edge_vars[(u, v, i)]` on the edge `(u, v)` of the model graph `self.G_model`,
        for path/walk `i`. Every model with path/walk weights encodes its products with this method, and so inherits:

        - the edges fixed by the safety optimizations: `product_var == 0` if `(u, v, i)` is in `self.edges_set_to_zero`,
          and `product_var == weight_var` if it is in `self.edges_set_to_one`;
        - the weights fixed by the weight-determining cuts (DAGs, see `flowpaths/utils/safetycuts.py`): then the product
          is the linear `product_var == weight * edge_vars[(u, v, i)]` (only if `is_path_weight`);
        - the binary (DAG) or bit-wise (walks, `integer_ub` bits, by default the multiplicity bound of the edge)
          McCormick encoding of the product, with the bound `product_ub` on `product_var` if given
          (see `_get_weight_product_ub()`, which gives the tight bounds of the models declaring `_exact_flow_edges()`);
        - if `is_path_weight` (the default; pass `False` for other multipliers, e.g. the slacks of kMinPathError),
          the product is recorded, so the core knows `{(u, v, i): product_var}` and the weights `{i: weight_var}`
          (the default hooks `_edge_weight_product_vars()` and `_path_weight_terms()` of the safety cuts).

        `weight_ub` is an upper bound on `weight_var`, and `name` the name of the product constraints.
        """
        if is_path_weight:
            self._core_weight_products[(u, v, i)] = product_var
            self._core_path_weights[i] = weight_var
        if (u, v, i) in self.edges_set_to_zero:
            self.solver.add_constraint(product_var == 0, name=f"i={i}_u={u}_v={v}_10b")
        elif (u, v, i) in self.edges_set_to_one:
            self.solver.add_constraint(product_var == weight_var, name=f"i={i}_u={u}_v={v}_10b")
        else:
            self._encode_edge_multiplicity_product(
                u, v, i, product_var=product_var, weight_var=weight_var, weight_ub=weight_ub, name=name,
                product_ub=product_ub, integer_ub=integer_ub, is_path_weight=is_path_weight)

    def _model_edge_exact_flow_values(self, edge) -> list:
        """
        The distinct values of the exact edges of `self.G` (see `_exact_flow_edges()`) whose terms the model graph edge
        `edge` carries (`self.contraction.get_terms(edge)`, in this order). Without contraction, this is `[f(edge)]` if
        `edge` is exact, and `[]` otherwise. With contraction, all of them are equal in every feasible solution (the
        explained flow of the model edge equals each of them); if they differ, the model is infeasible.
        """
        cache = getattr(self, "_model_edge_exact_values_cache", None)
        if cache is None or cache[0] is not self.contraction:
            cache = (self.contraction, dict(), self._exact_flow_edges() or dict())
            self._model_edge_exact_values_cache = cache
        values_of_edge, exact = cache[1], cache[2]
        if edge not in values_of_edge:
            values = []
            for original_edge in self.contraction.get_terms(edge):
                if original_edge not in exact:
                    continue
                value = exact[original_edge]
                if value not in values:
                    values.append(value)
            values_of_edge[edge] = values
        return values_of_edge[edge]

    def _get_weight_product_ub(self, edge, default_ub):
        """
        An upper bound on the products `weight_i * edge_vars[(u, v, i)]` of the model graph edge `edge = (u, v)`: with
        `optimize_with_tight_weight_bounds`, the smallest exact flow value of the edge (the products of an exact edge are
        non-negative and sum up to its flow value), if the edge is exact; otherwise `default_ub`.
        The bound `product <= f(u, v) * edge_vars[(u, v, i)]` is stronger in the linear relaxation than
        `product <= default_ub * edge_vars[(u, v, i)]`.
        """
        values = self._model_edge_exact_flow_values(edge) if self.optimize_with_tight_weight_bounds else []
        if len(values) == 0:
            return default_ub
        self.solve_statistics["optimizations_applied"].add("optimize_with_tight_weight_bounds")
        return min(values)

    # ------------------------------------------------------------------ default hooks of the safety cuts, from the products
    def _edge_weight_product_vars(self) -> dict:
        # The products encoded with _encode_weight_product(); a model can override this hook
        return getattr(self, "_core_weight_products", {})

    def _path_weight_terms(self):
        # The weights of the products encoded with _encode_weight_product(), if all k are known; a model can override this hook
        weights = getattr(self, "_core_path_weights", {})
        if len(weights) != self.k:
            return None
        return {i: weights[i] for i in range(self.k)}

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
            solved = self._solve_with_safety_restarts()
        else:
            solved = self._solve_once()
        if solved:
            # If the solution of the solver is numerically invalid, re-fit its weights (see _polish_invalid_solution())
            solved = self._polish_invalid_solution()
        return solved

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

    # ------------------------------------------------------------------ path polishing (E29)
    def _reset_solution_cache(self):
        """Forgets the solution read from the solver, after the solver solved the model again. Models caching their
        solution elsewhere than in `self._solution` (and `self.edge_vars_sol`) extend this method."""
        self._solution = None
        self.edge_vars_sol = {}

    def _solution_validity(self):
        """`is_valid_solution()` of the current solution, or `None` if it cannot be checked."""
        try:
            self.get_solution()
            return bool(self.is_valid_solution())
        except Exception as e:
            utils.logger.debug(f"{__name__}: could not check the validity of the solution: {e}")
            return None

    def _polish_invalid_solution(self) -> bool:
        """
        **Path polishing** (called by `solve()` after an optimal solve). The solvers accept integrality violations
        within their tolerance; a violation on an edge variable is amplified by the big-M constants of the weight
        products, and the solution can then fail `is_valid_solution()`, although the paths (walks) are right (E29 in
        the notes). If the solution is valid (the usual case), nothing is done. Otherwise:

        1. the paths (walks) of the solver are kept: the edge variables are fixed to their rounded values, and the
           model is solved again from scratch (the solver's presolve removes the fixed variables, so the products
           become exact), which re-fits only the weights and the other variables (errors, slacks), a small problem;
        2. if this is not optimal, or still invalid, the bounds are restored, and the model is solved once more with
           tolerance `path_polishing_tolerance` (1e-9);
        3. if this is not solved (a solver can wrongly report infeasibility at a small tolerance: E1 in the notes;
           or it can reach the time limit), the first solution is restored (MIP start at the original tolerance), so
           that no caller concludes infeasibility: the result is then the same as without polishing.

        `solve_statistics["path_polishing"]` records the outcome (`"refit"`, `"resolved_tolerance"`, `"failed_restored"` (the invalid
        solution is kept) or `"failed"`), and
        `solve_statistics["path_polishing_time"]` its time. With the optimization option `"path_polishing": False`,
        nothing is done. Returns whether the model is solved.
        """
        if not getattr(self, "path_polishing", AbstractSourceSinkModel.path_polishing):
            return True
        if getattr(self, "solver", None) is None or self._has_external_solution() or len(getattr(self, "edge_vars", {})) == 0:
            return True
        if self._solution_validity() is not False:
            return True

        start_time = time.perf_counter()
        statistics_before = dict(self.solve_statistics)
        utils.logger.warning(f"{__name__}: the solution of the solver is not valid; re-fitting its weights with its paths fixed (path polishing)")
        original_values = list(self.solver.get_all_variable_values())
        keys = list(self.edge_vars.keys())
        variables = [self.edge_vars[key] for key in keys]
        values = self.solver.get_values(self.edge_vars)
        lbs, ubs = self.solver.get_variable_bounds(variables)
        rounded = [min(max(float(round(values[key])), lb), ub) for key, lb, ub in zip(keys, lbs, ubs)]

        # 1. The paths fixed, the weights re-fitted
        self.solver.set_variable_bounds(variables, rounded, rounded)
        # (from scratch: the previous solution satisfies the fixed bounds within the tolerance, so the solver could
        # return it unchanged)
        self.solver.clear_solution()
        solved = self._solve_once()
        self._reset_solution_cache()
        if solved and self._solution_validity():
            outcome = "refit"
        else:
            # 2. The model solved again, with a smaller tolerance
            self.solver.set_variable_bounds(variables, lbs, ubs)
            tolerance = self.solver.tolerance
            self.solver.set_tolerance(self.path_polishing_tolerance)
            self.solver.clear_solution()
            solved = self._solve_once()
            self.solver.set_tolerance(tolerance)
            self._reset_solution_cache()
            outcome = "resolved_tolerance" if solved and self._solution_validity() else "failed"
            if not solved:
                # 3. With a small tolerance, a solver can wrongly report infeasibility (E1 in the notes: HiGHS at 1e-9),
                #    or not finish in time. The model is feasible within the tolerance: its first solution is restored
                #    (as a MIP start, at the original tolerance), so that no caller concludes infeasibility (e.g. the
                #    loops over k), and the result is the same as without polishing (with "failed_restored")
                self.solver.set_start_from_all_values(original_values)
                solved = self._solve_once()
                self._reset_solution_cache()
                outcome = "failed_restored" if solved else "failed"
        if solved:
            # The statistics of the first solve (the time of the polishing is recorded separately)
            self.solve_statistics.clear()
            self.solve_statistics.update(statistics_before)
        self.solve_statistics["path_polishing"] = outcome
        self.solve_statistics["path_polishing_time"] = time.perf_counter() - start_time
        if outcome == "failed":
            utils.logger.warning(f"{__name__}: path polishing failed (solved = {solved})")
        return solved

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

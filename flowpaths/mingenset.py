import flowpaths.utils.solverwrapper as sw
from flowpaths.utils import weighttype
from flowpaths.utils import nativenumbers
import flowpaths.utils as utils
from flowpaths.utils import cpsatbackend
from flowpaths.utils import solverchoice
import time
from typing import Union, Type, Optional

class MinGenSet():
    # The type that weight_type="auto" means if all input values are integers: int, or float (then "auto" always means
    # float). See flowpaths/utils/weighttype.py.
    auto_weight_type_on_integer_data = int
    # The solver chosen by external_solver="auto" for integer weights (see flowpaths/utils/solverchoice.py)
    automatic_solver = "cpsat"

    def __init__(
            self, 
            numbers: list,
            total: Union[int, float],
            weight_type: Type[Union[int, float]] | str = "auto",
            max_multiplicity: int = 1,
            lowerbound: int = 1,
            partition_constraints: Optional[list] = None,
            remove_complement_values: bool = True,
            remove_sums_of_two: bool = False,
            solver_options: dict = {}
            ):
        r"""
        This class solves the minimum generating set problem. Given a list `numbers` and a total value `total`,
        the goal is to find the smallest list of numbers `generating_set` such that:
        
        - the sum of the elements in `generating_set` equals `total`, and
        - every element of `numbers` can be expressed as the sum of some elements in `generating_set`.

        This class solves a more general problem, in which we are also given `max_multiplicity`, 
        the maximum number of times each element in `generating_set` can be used to represent the elements of `numbers`.

        Parameters
        ----------

        - `numbers` : list

            The list of numbers to be generated.

        - `total` : int | float

            The total value that the sum of the elements in the generating set should equal.
            
        - `weight_type` : type

            The type of the numbers in `generating_set`: `int`, `float`, or `"auto"` (the default), which means `int` if `numbers`,
            `total` and the numbers in `partition_constraints` are integers (also as floats, such as `5.0`), and `float`
            otherwise. An integer generating set can need more elements. See [weight type](weight-type.md).

        - `max_multiplicity` : int

            The maximum number of times each element in the generating set can be used to represent the elements of `numbers`. Default is 1.

        - `lowerbound` : int

            The minimum number of elements in the generating set. Default is 1.

        - `partition_constraints` : list

            A list of lists, where each inner list is made up of numbers, such that the sum of the numbers in each inner list is equal to `total`.
            That is, each inner list is a number partition of `total`.
            These constraints are imposed as:

            - each number in an inner list must be obtained by summing up a subset of numbers in the generating set, and
            - each number in the generating set must be used exactly once to obtain the numbers in the inner list.

            You cannot set this if `max_multiplicity > 1`.

        - `remove_complement_values` : bool

            If `True`, if `a` contains both `x` and `total - x`, it keeps only the smallest of them. Default is `True`.
            This is always correct to do if `max_multiplicity` is 1. If say the generating set is $g_1, g_2, g_3, g_4$, with $g_1 + g_2 + g_3 + g_4 = total$.
            If $x = g_1 + g_3$, then $total - x = g_2 + g_4$. So $total - x$ is expressed as a sum of values in the generating set.

            If `max_multiplicity > 1`, this does not hold (with total 11, the set $\{1, 10\}$ generates $2 = 1 + 1$, but not $11 - 2 = 9$),
            so the complements are kept, also if this is `True`.
        
        - `remove_sums_of_two` : bool

            If `True`, it removes elements from `a` that are the sum of two other elements in `a`. Default is `False`.
            This is not always correct to do, as it might lead to a smaller generating set. For example, suppose the generating set is $g_1, g_2, g_3, g_4$, with $g_1$ different from $g_4$ 
            Suppose $x = g_1 + g_2$, $y = g_1 + g_3$ and $x+y \in a$. Then $x+y$ is expressed as $2 g_1 + g_2 + g_3$, 
            thus it needs repeating $g_1$ **twice**. So $x+y$ cannot be expressed as a sum of elements in the generating set. 

            You cannot set this to `True` if `max_multiplicity > 1`.
            
            !!! note "Note"
                Setting this to `True` always gives a generating set smaller or of the same size (i.e., not larger) as setting it to `False`. 
                Thus, the size of the former generating set can be used as a lower bound for the size of the latter generating set.

        - `solver_options : dict`, optional
            
            Dictionary with the solver options. Default is `{}`. See [solver options documentation](solver-options-optimizations.md).
        """
        
        # Make a copy of the list (with Python numbers, since the solver wrappers do not handle all NumPy numbers)
        self.numbers = [nativenumbers.native_scalar(number) for number in numbers]
        total = nativenumbers.native_scalar(total)
        utils.logger.debug(f"{__name__}: Initial numbers: {self.numbers}")
        self.initial_numbers = numbers
        self.total = total
        utils.logger.debug(f"{__name__}: Generating set sum = {self.total}")
        weight_type, self.weight_type_reason = weighttype.resolve_weight_type(
            weight_type, model=self,
            values=[total, *self.numbers, *(number for constraint in (partition_constraints or [])
                                            if isinstance(constraint, list) for number in constraint)])
        self.weight_type = weight_type
        self.max_multiplicity = max_multiplicity
        if self.max_multiplicity < 1:
            utils.logger.error(f"{__name__}: `max_multiplicity` must be at least 1.")
            raise ValueError("`max_multiplicity` must be at least 1.")
        self.lowerbound = lowerbound
        self.partition_constraints = partition_constraints
        if self.partition_constraints is not None and self.max_multiplicity > 1:
            utils.logger.error(f"{__name__}: `partition_constraints` is set, but `max_multiplicity > 1`. This is not allowed.")
            raise ValueError("`partition_constraints` is not allowed when `max_multiplicity > 1`.")

        self._is_solved = False
        self._solution = None
        self.solver = None
        self.solve_statistics = weighttype.model_statistics(self)
        self.solver_options = solver_options

        if self.weight_type not in [int, float]:
            utils.logger.error(f"{__name__}: weight_type must be either `int` or `float`.")
            raise ValueError("weight_type must be either `int` or `float`.")
        solver_options = solverchoice.resolve_solver(
            self, solver_options, self.weight_type, {**dict(enumerate(self.numbers)), "total": total}, k=max_multiplicity)
        self.solver_options = solver_options
        self.solve_statistics = weighttype.model_statistics(self)
        cpsatbackend.check_weight_type(self.weight_type, solver_options, type(self).__name__)
        
        if self.partition_constraints is not None:
            if not all(isinstance(constraint, list) for constraint in self.partition_constraints):
                utils.logger.error(f"{__name__}: partition_constraints must be a list of lists.")
                raise ValueError("partition_constraints must be a list of lists.")        
            if not all(sum(constraint) == self.total for constraint in self.partition_constraints):
                utils.logger.error(f"{__name__}: The sum of the numbers inside each subset constraint must equal the total value.")
                raise ValueError("The sum of the numbers inside each subset constraint must equal the total value.")

        if False and remove_sums_of_two:
            if self.max_multiplicity > 1:
                utils.logger.error(f"{__name__}: `remove_sums_of_two` is set to True, but `max_multiplicity > 1`. This is not allowed.")
                raise ValueError("`remove_sums_of_two` is not allowed when `max_multiplicity > 1`.")

            elements_to_remove = set()
            for val1 in self.numbers:
                for val2 in self.numbers:
                    if val1 + val2 in self.numbers:
                        elements_to_remove.add(val1 + val2)

            self.numbers = list(set(self.numbers) - elements_to_remove)

        if remove_complement_values:
            elements_to_remove = set()
            for val in self.numbers:
                # The complement of a number is generated too only if no element is used more than once
                if self.max_multiplicity == 1 and total - val in self.numbers and total - val > val:
                    elements_to_remove.add(total - val)
                if val == total or val == 0:
                    elements_to_remove.add(val)

            self.numbers = list(set(self.numbers) - elements_to_remove)

        utils.logger.debug(f"{__name__}: Numbers after removing values: {self.numbers}")

    def _create_solver(self, k, time_limit=float('inf')):

        solver_options = dict(self.solver_options)
        solver_options["time_limit"] = time_limit
        self.solver = sw.SolverWrapper(**solver_options)

        self.genset_indexes = [(i)   for i in range(k)]
        self.x_indexes = [(i,j) for i in range(k) for j in range(len(self.numbers))]

        self.genset_vars = self.solver.add_variables(
            self.genset_indexes, 
            name_prefix="gen_set", 
            lb=0, 
            ub=self.total,
            var_type="integer" if self.weight_type == int else "continuous"
        )

        # x_vars[(i, j)] is the number of times the i-th element of the generating set is used to express the j-th number in a
        if self.max_multiplicity == 1:            
            # If max_multiplicity is 1, x_vars[(i, j)] is binary
            self.x_vars = self.solver.add_variables(
                self.x_indexes, 
                name_prefix="x", 
                lb=0, 
                ub=1, 
                var_type="integer"
            )
        else:
            # Otherwise, it is an arbitrary integer
            self.x_vars = self.solver.add_variables(
                self.x_indexes, 
                name_prefix="x", 
                lb=0, 
                ub=self.max_multiplicity, 
                var_type="integer"
            )

        # pi_vars[(i, j)] = x_vars[(i, j)] * genset_vars[i], where the element genset_vars[i] is at most self.total, 
        # and it can be used up to self.max_multiplicity times
        self.pi_vars = self.solver.add_variables(
            self.x_indexes, 
            name_prefix="pi", 
            lb=0, 
            ub=self.total * self.max_multiplicity, 
            var_type="integer" if self.weight_type == int else "continuous"
        )

        # Constraints

        # Sum of elements in the generating set equals total
        self.solver.add_constraint(
            self.solver.quicksum(
                self.genset_vars[i]
                for i in self.genset_indexes
            )
            == self.total,
            name=f"total",
        )

        for j in range(len(self.numbers)):              

            # pi_vars[(i, j)] = x_vars[(i, j)] * genset_vars[i]
            if self.max_multiplicity == 1:
                # If max_multiplicity is 1, we can use binary constraints
                for i in range(k):
                    self.solver.add_binary_continuous_product_constraint(
                        binary_var=self.x_vars[(i, j)],
                        continuous_var=self.genset_vars[(i)],
                        product_var=self.pi_vars[(i, j)],
                        lb=0,
                        ub=self.total,
                        name=f"pi_i={i}_j={j}",
                    )
            else:  
                for i in range(k):
                    self.solver.add_integer_continuous_product_constraint(
                            integer_var=self.x_vars[(i, j)],
                            integer_ub=self.max_multiplicity,
                            continuous_var=self.genset_vars[(i)],
                            product_var=self.pi_vars[(i, j)],
                            lb=0,
                            ub=self.total,
                            name=f"pi_i={i}_j={j}",
                        )

            # Sum of pi_vars[(i, j)] for all i is self.numbers[j]
            self.solver.add_constraint(
                self.solver.quicksum(
                    self.pi_vars[(i, j)]
                    for i in self.genset_indexes
                )
                == self.numbers[j],
                name=f"sum_pi_j={j}",
            )

        # Encoding the symmetry breaking constraints
        self._encode_symmetry_breaking(k)

        # Encoding the subset constraints
        if self.partition_constraints is not None:
            self._encode_partition_constraints(k)

    def _encode_symmetry_breaking(self, k):
        for i in range(k - 1):
            self.solver.add_constraint(
                self.genset_vars[i] <= self.genset_vars[i+1],
                name=f"b_{i}_leq_b_{i+1}",
            )

    def _encode_partition_constraints(self, k):

        if self.partition_constraints is None:
            return

        if len(self.partition_constraints) == 0:
            return

        # t is maximum number of subsets in a subset constraint
        t = max(len(c) for c in self.partition_constraints)            

        # The indices of the y_vars
        y_indexes = [(i, j, c) for i in range(k) for j in range(t) for c in range(len(self.partition_constraints))]

        # y_vars[(i, j, c)] = 1 iff the i-th element of the generating set is used in the j-th subset of the c-th constraint
        y_vars = self.solver.add_variables(
            y_indexes, 
            name_prefix="y", 
            lb=0, 
            ub=1, 
            var_type="integer"
        )
        # pi_y_vars[(i, j, c)] = y_vars[(i, j, c)] * genset_vars[i]
        pi_y_vars = self.solver.add_variables(
            y_indexes, 
            name_prefix="product_y", 
            lb=0, 
            ub=self.total, 
            var_type="integer" if self.weight_type == int else "continuous"
        )
        for i in range(k):
            for j in range(t):
                for c in range(len(self.partition_constraints)):
                    self.solver.add_binary_continuous_product_constraint(
                        binary_var=y_vars[(i, j, c)],
                        continuous_var=self.genset_vars[(i)],
                        product_var=pi_y_vars[(i, j, c)],
                        lb=0,
                        ub=self.total,
                        name=f"pi_y_i={i}_j={j}_c={c}",
                    )

        # Every element in the generating set must be used exactly once to obtain the numbers in each subset
        for i in range(k):
            for c in range(len(self.partition_constraints)):
                self.solver.add_constraint(
                    self.solver.quicksum(
                        y_vars[(i, j, c)]
                        for j in range(t)
                    )
                    == 1,
                    name=f"used_exactly_once_constr={c}_i={j}",
                )

        # Imposing the subset constraints
        for c, constraint in enumerate(self.partition_constraints):
            for j in range(len(constraint)):
                self.solver.add_constraint(
                    self.solver.quicksum(
                        pi_y_vars[(i, j, c)]
                        for i in range(k)
                    )
                    == constraint[j],
                    name=f"subset_sum_constr={c}_subset_j={j}",
                )
                
    def solve(self):
        """
        Solves the minimum generating set problem. Returns `True` if the model was solved, `False` otherwise.

        The `time_limit` in `solver_options` applies to the whole solve (over all the numbers of elements tried).
        If it is reached, the minimum generating set is unknown, and this returns `False`.
        """
        start_time = time.perf_counter()
        # The time limit is for the whole solve, over all numbers of elements tried
        time_limit = self.solver_options.get("time_limit", sw.SolverWrapper.time_limit)

        # If the numbers are at most total, the differences between consecutive values in sorted(numbers + [total])
        # form a generating set (using each element once) with at most len(self.numbers) + 1 elements.
        # Each partition constraint (of total into len(constraint) parts) adds at most len(constraint) - 1 elements to it.
        # Since the elements of the generating set can be 0, if some k is feasible, then also all larger k are feasible.
        max_k = len(self.numbers) + 1
        if self.partition_constraints is not None:
            max_k += sum(len(constraint) - 1 for constraint in self.partition_constraints)

        # Solve for increasing numbers of elements in the generating set
        for k in range(self.lowerbound, max(self.lowerbound, max_k) + 1):
            remaining_time = time_limit - (time.perf_counter() - start_time)
            if remaining_time <= 0:
                utils.logger.info(f"{__name__}: time limit reached before trying {k} elements")
                self.solve_statistics = {
                    **weighttype.model_statistics(self),
                    "solve_time": time.perf_counter() - start_time,
                    "status": "kTimeLimit",
                }
                return False

            self._create_solver(k=k, time_limit=remaining_time)
            self.solver.optimize()

            if self.solver.get_model_status() == "kOptimal":
                genset_sol = self.solver.get_values(self.genset_vars)
                # The solver returns floats within its tolerance: 2.9999999 is 3 (int() would truncate it to 2)
                self._solution = sorted(
                    round(genset_sol[i]) if self.weight_type == int else float(genset_sol[i]) for i in range(k))
                self._is_solved = True
                self.solve_statistics = {
                    **weighttype.model_statistics(self),
                    "solve_time": time.perf_counter() - start_time,
                    "num_elements": k,
                    "status": self.solver.get_model_status(),
                }
                return True
            else:
                self.solve_statistics = {
                    **weighttype.model_statistics(self),
                    "solve_time": time.perf_counter() - start_time,
                    "status": self.solver.get_model_status(),
                }
                # Only if there is no generating set with k elements we can try k+1 elements. 
                # Otherwise (e.g., the time limit was reached), the minimum generating set is unknown, and we stop without a solution.
                if self.solver.get_model_status() != sw.SolverWrapper.infeasible_status:
                    utils.logger.info(f"{__name__}: stopping, because the model with {k} elements has status {self.solver.get_model_status()}")
                    return False
        return False

    def is_solved(self):
        """
        Returns `True` if the model was solved, `False` otherwise.
        """
        if self._is_solved is None:
            utils.logger.error(f"{__name__}: Model not yet solved. If you want to solve it, call the `solve` method first.")
            raise Exception("Model not yet solved. If you want to solve it, call the `solve` method first.")
        
        return self._is_solved
    
    def check_is_solved(self):
        if not self.is_solved():
            raise Exception(
                "Model not solved. If you want to solve it, call the solve method first. \
                  If you already ran the solve method, then the model is infeasible, or you need to increase parameter time_limit."
            )

    def get_solution(self):
        """
        Returns the solution to the minimum generating set problem, if the model was solved. 
        
        !!! warning "Warning"
            Call the `solve` method first.
        """
        if self._solution is not None:
            return self._solution
        
        self.check_is_solved()

        return self._solution  

        
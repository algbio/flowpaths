# Weight type: integer or real weights

The decomposition models have a parameter `weight_type`, the type of the weights of the solution paths (walks):

| `weight_type` | The weights are |
|---|---|
| `"auto"` (default) | integers if all input values are integers, and real numbers otherwise; always real numbers in [*k*-Minimum Path Error](k-min-path-error.md) (also with cycles) |
| `int` | integers |
| `float` | real numbers |

!!! warning "Changed in version 0.5.0"

    Before, the default was `float` in most models, and `int` in `MinFlowDecompCycles`, `kInexactFlowDecomp` and `MinInexactFlowDecomp`. **With integer input values, the models for flow decomposition, least absolute errors and discordant nodes now return integer weights by default, and their optimal value can be worse than with real weights** (see [below](#3-when-integer-weights-change-the-answer)). Pass `weight_type=float` for the previous behaviour. Nothing changes in `kMinPathError(Cycles)`, and in `kLeastSquares(Cycles)` this holds only after version 0.6.1 (in 0.5.0 to 0.6.1, `"auto"` means real weights there).

```python
import flowpaths as fp

model = fp.kLeastAbsErrors(graph, flow_attr="flow", k=3)                    # integer weights iff the flow values are integers
model = fp.kLeastAbsErrors(graph, flow_attr="flow", k=3, weight_type=float) # real weights

model.weight_type                             # the type used: int or float, never "auto"
model.solve_statistics["weight_type"]         # its name: "int" or "float"
model.solve_statistics["weight_type_reason"]  # e.g. "auto: all input values are integers",
                                              # "auto: the value 2.5 ('flow') of the edge ('a', 'b') is not an integer", or "given"
```

The reason for this default is speed: many optimizations apply only to integer weights, mainly in Minimum Flow Decomposition and *k*-Least Absolute Errors (see [Solver options and optimizations](solver-options-optimizations.md)). Besides, if the values are counts (e.g. of reads), integer weights are usually what one expects.

## 1. The rule

`"auto"` means `int` if all of the following are integers, and `float` otherwise:

- the flow values of the edges (or nodes, with `flow_attr_origin="node"`) that are not ignored; for the inexact models, both ends of their intervals;
- the given weights (`solution_weights_superset`), if any;
- the minimum weight of the constraints (`subpath_constraints_min_weight`, `subset_constraints_min_weight` or `subsequence_constraints_min_weight`), if given.

The test is exact. It considers the values, not their Python types: `5`, `5.0`, `numpy.int64(5)` and `numpy.float32(5)` are integers. There is no tolerance: `4.999999999` is not an integer, so round the values yourself if they are integers up to numerical errors.

The following do **not** count:

- *ignored elements* (`elements_to_ignore`, or error scaling factor 0): their values are not used;
- *missing values*: an element without a value is ignored, or an error that the model reports;
- *infinite upper bounds* of intervals;
- *error scaling factors, path length factors, penalties, tolerances, lengths and coverages*: they scale errors or lengths, and do not restrict the weights.

A value of 0 is an integer. If no value counts (all elements are ignored), the type is `int`.

## 2. The models

In `kMinPathError` and `kMinPathErrorCycles`, `"auto"` always means `float`, also for integer input values: there, integer weights give a larger error, and are slower with HiGHS and Gurobi (see [the measurements](#3-when-integer-weights-change-the-answer)). Pass `weight_type=int` if you need integer weights, for example with `path_length_factors` in `kMinPathError`.

The rule is the same in all other models, with these remarks:

- **Models that call other models** decide once and pass the type on: `MinFlowDecomp` to its `kFlowDecomp` models and to its weakly connected components, for example. In [NumPathsOptimization](numpathsoptimization.md) the type is the same for every number of paths, since the rule depends only on the input values.
- **[MinFlowDecompSafePaths](minimum-flow-decomposition-safe-paths.md)**: the safe paths are those of all decompositions with weights of this type, so the type can change the safe paths, and not only the weights.
- **[MinPathsMinDiscordantNodes](min-paths-min-discordant-nodes.md) and its version with cycles** first divide the flow values by `flow_values_divisor` and round them (`round_flow_values_to_int=True`, the default). The rule sees the values after this step, so by default the weights are integers. **With a divisor different from 1, `"auto"` always means `float`**: integer weights are multiplied by the divisor again, so they would be multiples of it, which is often too coarse. Pass `weight_type=int` to get such weights.
- **[MinErrorFlow](minimum-error-flow.md)**: the type of the corrected flow values. For integer input values the minimum error is the same for both types, because some optimal flow is integral. So the corrected flow is integral, and a model decomposing it also uses integer weights. (With `few_flow_values_epsilon`, the number of distinct flow values can be larger with integers.)
- **[MinGenSet](minimum-generating-set.md)**: the type of the generating set. The numbers, the total and the numbers of the partition constraints count.
- **[SparseFlowDecomp](sparse-least-squares.md)** is also an exception: `"auto"` always means `float`. It is a numerical method, and its integer weights are its real weights rounded, which only increases the error. Pass `weight_type=int` to round them.

## 3. When integer weights change the answer

Integer weights are a restriction, so the optimum can only get worse. How often this happens depends on the model:

- **[Minimum Path Error](k-min-path-error.md): often** (so `"auto"` means `float`). Already with one path and two edges of values 1 and 2, the best weight is 1.5, with slack 0.5, and with integer weights the slack is 1. With integer weights the *slacks* are integers too, also when the errors are multiplied by fractional error scaling factors.
- **[Least Squares](k-least-squares.md): almost always, but little**, since the best weights are averages. On 495 splice graphs with integer flow values, the sum of the squared errors was larger on 384 of them, by 0.05% in the median. The increase is large only relative to a very small error: it was at most 17 in total, and above 1% on 118 graphs, nearly all with an error below 1000. With real weights, use `weight_type=float`.
- **[Least Absolute Errors](k-least-absolute-errors.md): rarely**, and in our tests only with constraints (below) or cycles.
- **[Minimum Discordant Nodes](k-min-discordant-nodes.md): sometimes**, for small flow values: the interval $[0.9 \cdot 4, 1.1 \cdot 4]$ contains only the integer 4.
- **[Minimum Flow Decomposition](minimum-flow-decomposition.md) without constraints: we know of no example.** An integer flow always has a decomposition into paths with integer weights, but we have no proof that the minimum number of paths is the same for both types.
- **Flow decomposition with [subpath constraints](subpath-constraints.md) can become infeasible.** A path covering a constraint must have a positive weight, so weight at least 1 with integers. If two constraints need two different paths through an edge of flow value 1, there is no integer solution, but there is one with weights 0.5 and 0.5. Then `solve()` returns `False`, and the message of `get_solution()` suggests `weight_type=float`. The error models remain feasible, but the constraints can cost more: a constraint through edges of value 0 adds an error of 1 per edge, instead of about 0.0001.

The table compares both types on graphs from RNA data and simulations with integer flow values, without cycles and constraints (version 0.4.0, 1 thread, time limit 60 s). A speedup below 1 means that integer weights are *slower*. The optima are compared on the instances solved with both types.

| Model | Solver | Instances | Solved, `int` / `float` | Speedup of `int` | Worse optimum with `int` |
|---|---|---|---|---|---|
| Minimum Flow Decomposition | HiGHS | 36 | 26 / 16 | 1.87 | 0 of 16 |
| | Gurobi | 36 | 28 / 21 | 2.31 | 0 of 21 |
| *k*-Least Absolute Errors | HiGHS | 45 | 34 / 25 | 2.38 | 0 of 25 |
| | Gurobi | 45 | 42 / 38 | 1.18 | 0 of 38 |
| *k*-Minimum Path Error | HiGHS | 40 | 22 / 24 | 0.70 | 21 of 22 (median 1.25%, at most 6.5%) |
| | Gurobi | 40 | 38 / 37 | 0.84 | 30 of 35 (median 1.23%, at most 6.5%) |
| *k*-Least Squares | Gurobi | 30 | 27 / 23 | 0.71 | 17 of 22 (median 0.20%, at most 12.0%) |

This is why `"auto"` means `float` in *k*-Minimum Path Error. In *k*-Least Squares, integer weights are not slower any more: on 89 graphs, Gurobi was equally fast with both types, and CP-SAT, which needs integer weights, solves the model exactly, while HiGHS only approximates it. We did not measure the speed of the models for graphs with cycles, discordant nodes, inexact flows and Minimum Error Flow; they follow the general rule, except *k*-Minimum Path Error with cycles.

!!! tip "Which type should I use?"

    Keep the default if the values are counts and the paths should have integer abundances. Use `weight_type=float` if the values are integers by accident (e.g. rounded coverages), if you compare errors with results of version 0.4.1 or earlier, or if a decomposition with constraints is infeasible.

## 4. Fractional input values

If some value is fractional, `"auto"` means `float`. For most models this was already the default. It is new for:

- **[kInexactFlowDecomp](k-inexact-flow-decomposition.md) and [MinInexactFlowDecomp](minimum-inexact-flow-decomposition.md)**: with fractional interval ends, for example $[0.9 f, 1.1 f]$, the weights are now real numbers. This allows more solutions (an interval such as $[1.2, 1.8]$ contains no integer), so fewer paths can suffice, but the models can be slower, because the optimizations for integer weights do not apply. For integer weights, pass `weight_type=int`: an interval $[\ell, u]$ is then replaced by $[\lceil \ell \rceil, \lfloor u \rfloor]$, as before.
- **[MinFlowDecompCycles](minimum-flow-decomposition-cycles.md)**: a fractional flow has no decomposition into integer weights, so it could not be solved with the previous default `int`. See also [walks with float weights](solver-options-optimizations.md#3-the-number-of-traversals-of-an-edge-by-a-walk-graphs-with-cycles).

## 5. Developers

The rule is implemented once, in `flowpaths/utils/weighttype.py`. A model calls `resolve_weight_type()` in its constructor, before anything depends on the type, and stores the result: `self.weight_type` is always `int` or `float`.

Every model states in its class attribute `auto_weight_type_on_integer_data` what `"auto"` means for integer input values: `int`, or `float`, with which `"auto"` always means `float` in this model (as in `kMinPathError`, `kMinPathErrorCycles` and `SparseFlowDecomp`).

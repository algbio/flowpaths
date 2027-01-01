# Weight type: integer or real weights

The decomposition models have a parameter `weight_type`, the type of the weights of the solution paths or walks:

| `weight_type` | The weights are |
|---|---|
| `"auto"` (default) | integers if all input values are integers, and real numbers otherwise |
| `int` | integers |
| `float` | real numbers |

In [*k*-Minimum Path Error](k-min-path-error.md) (also with cycles) and in [Sparse Least-Squares Error](sparse-least-squares.md), `"auto"` always means real numbers.

```python
import flowpaths as fp

model = fp.kLeastAbsErrors(graph, flow_attr="flow", k=3)                    # integer weights if the flow values are integers
model = fp.kLeastAbsErrors(graph, flow_attr="flow", k=3, weight_type=float) # real weights

model.weight_type                             # the type used: int or float
model.solve_statistics["weight_type_reason"]  # why, e.g. "auto: all input values are integers"
```

Models with integer weights are usually faster to solve, because more optimizations apply to them. Moreover, if the flow values are counts, such as numbers of reads, integer weights are usually what you expect.

!!! warning "Changed in version 0.5.0"
    Up to version 0.4.1, most models used real weights by default. Pass `weight_type=float` to get the same results. In `kLeastSquares` and `kLeastSquaresCycles`, the default changed only after version 0.6.1.

## 1. The rule

`"auto"` means `int` if all the following values are integers:

- the flow values of the edges (or nodes) that are not ignored, or both ends of their intervals in the inexact models;
- the given weights (`solution_weights_superset`), if any;
- the minimum weight of the subpath, subset or subsequence constraints, if given.

Only the value counts, not its Python type: both `5` and `5.0` are integers. There is no tolerance: `4.999999999` is not an integer, so round such values yourself. Other parameters, such as error scaling factors and lengths, do not matter.

## 2. Remarks on some models

- **[MinPathsMinDiscordantNodes](min-paths-min-discordant-nodes.md)**, also with cycles: the flow values are first divided by `flow_values_divisor` and rounded, so the weights are integers by default. If the divisor is not 1, `"auto"` means `float`.
- **[MinErrorFlow](minimum-error-flow.md)**: `weight_type` is the type of the corrected flow values.
- **[MinGenSet](minimum-generating-set.md)**: `weight_type` is the type of the numbers in the generating set.
- **[Inexact flow decomposition](k-inexact-flow-decomposition.md)**: with `weight_type=int`, the ends of the intervals are rounded to the integers inside the interval.

## 3. When integer weights change the answer

With integer weights, the optimum can be worse than with real weights:

- **[Minimum Path Error](k-min-path-error.md)**: often. For example, if one path has two edges of flow values 1 and 2, the best weight is 1.5. This is why its default is real weights.
- **[Least Squares](k-least-squares.md)**: often, but usually only by a small amount.
- **[Least Absolute Errors](k-least-absolute-errors.md)**: rarely, mainly with constraints or cycles.
- **[Minimum Discordant Nodes](k-min-discordant-nodes.md)**: sometimes, if the flow values are small.
- **[Minimum Flow Decomposition](minimum-flow-decomposition.md)**: we do not know any example without constraints. With [subpath constraints](subpath-constraints.md), there may be no solution with integer weights. For example, if two constraints need two different paths through an edge of flow value 1, the weights must be fractional. In this case, pass `weight_type=float`.

## 4. For developers

A model calls `resolve_weight_type()` from `flowpaths/utils/weighttype.py` in its constructor. Its class attribute `auto_weight_type_on_integer_data` (`int` or `float`) says what `"auto"` means for integer input values.

# Minimum Generating Set

## 1. Definition

- **INPUT**: A list of numbers $a_1,\dots,a_n$ and a number $T$.

- **OUTPUT**: A minimum number $k$ of numbers $g_1,\dots,g_k$ whose sum is $T$, such that every $a_j$ is the sum of some of them.

This problem gives a lower bound on the number of paths of a [Minimum Flow Decomposition](minimum-flow-decomposition.md): if the $a_j$ are the flow values of the edges, and $T$ is the total flow, then the path weights satisfy these two conditions.

!!! note "Integers by default"
    If all input numbers are integers, the numbers in the generating set are integers by default, otherwise real numbers (see [Weight type](weight-type.md)). Pass `weight_type=float` for real numbers, which can give a smaller set.

## 2. Example

``` python
import flowpaths as fp

model = fp.MinGenSet([2, 4, 6, 7, 9], total=13)
model.solve()
if model.is_solved():
    print(model.get_solution())  # [2, 4, 7]
```

Indeed, 6 = 2 + 4, 9 = 2 + 7, and 2 + 4 + 7 = 13.

::: flowpaths.mingenset

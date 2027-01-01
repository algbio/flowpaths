# Minimum Set Cover

## 1. Definition

- **INPUT**: A set $U$, and subsets $S_1,\dots,S_n$ of $U$, with weights $w_1,\dots,w_n$ (by default, all weights are 1).

- **OUTPUT**: Some of these subsets, such that every element of $U$ is in at least one of them, and the sum of their weights is minimum.

## 2. Example

``` python
import flowpaths as fp

model = fp.MinSetCover(
    universe=[1, 2, 3, 4, 5],
    subsets=[{1, 2, 3}, {2, 4}, {3, 5}, {1, 4, 5}])
model.solve()
if model.is_solved():
    print(model.get_solution())                 # [0, 3], the indices of the subsets
    print(model.get_solution(as_subsets=True))  # [{1, 2, 3}, {1, 4, 5}]
```

::: flowpaths.minsetcover
    options:
      filters: 
        - "!^_"

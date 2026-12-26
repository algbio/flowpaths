"""MinSetCover without subset_weights raised a TypeError; the documentation says that every subset then has weight 1."""
import itertools
import random

import pytest

import flowpaths as fp


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize("seed", range(10))
def test_without_subset_weights(seed, solver):
    rnd = random.Random(seed)
    universe = list(range(rnd.randint(3, 6)))
    subsets = [rnd.sample(universe, rnd.randint(1, 3)) for _ in range(rnd.randint(3, 6))] + [[x] for x in universe]
    model = fp.MinSetCover(universe, subsets, solver_options={"external_solver": solver, "threads": 1})
    assert model.solve()
    cover = model.get_solution(as_subsets=True)
    assert set().union(*cover) == set(universe)
    assert len(cover) == next(k for k in range(1, len(subsets) + 1) for c in itertools.combinations(subsets, k)
                              if set().union(*c) == set(universe))

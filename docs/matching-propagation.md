# Matching propagation (research option)

`optimization_options={"optimize_with_matching_propagation": True}` adds
matching support filtering to the existing mandatory-item propagation on DAGs.
It is off by default. Each tested clique consists of pairwise incompatible
mandatory items, so its witnesses must occupy distinct layers. Unsupported
item-layer witnesses are deleted; a unique supported layer receives the item.
Rejecting a witness does not fix the item's individual edges to zero.

The initial implementation runs only when all layers are anchored and the input
constraints are hard, full coverage with strictly positive terms. Given weights,
cyclic models and safety-as-subpath mode follow the existing propagation skips.
It never orders or relabels distinguished layers. Inexact models preserve the
existing cutoff-safe interpretation of their mandatory pool.

`matching_propagation_max_cliques` (20) and `matching_propagation_max_items` (200)
bound the greedy clique scan; omitted cliques only weaken inference. Statistics
are `matching_cliques`, `matching_deleted`, and `matching_time`, plus the existing
propagation counts. No production auto rule is enabled.

See `tests/test_matching_propagation.py` for exhaustive matching support checks
and a realizable Hall-set example beyond singleton propagation.

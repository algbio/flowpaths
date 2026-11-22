# Optional deferred junction rescue (research only)

`flowpaths.research.junctionrescue.JunctionRescueMFD` subclasses the deferred
schedule in commit `d1c923b`. It does not change `MinFlowDecomp` or AUTO.

```python
from flowpaths.research.junctionrescue import JunctionRescueMFD
model = JunctionRescueMFD(
    G, "flow", weight_type=int,
    optimization_options={"mode": "auto"},
    solver_options={"external_solver": "highs", "threads": 1,
                    "time_limit": 60, "tolerance": 1e-6},
    junction_mfdw_rescue_time_limit=10.0,
    junction_mfdw_rescue_max_gap=1,
)
model.solve()
```

The original MFDW input and schedule are preserved. After optional junction
refinement, a rescue is eligible only when an original MFDW was attempted,
refinement strictly improved the best incumbent, the improved witness does
not already meet the global lower bound, and its positive gap is at most the
configured maximum. Scope is unconstrained integer edge flow, with no ignored
edges, and the ordinary union weight policy. The rescue uses ordinary MFDW
weights union the refined Catfish and heuristic weights, upper bound one less
than the new incumbent, and the original valid (possibly weaker) MFDW lower
constraint. An identical previously attempted domain and bound pair is skipped.

There is at most one rescue. Its whole-stage cap is the smaller of the explicit
cap and 20% of the remaining original solve budget. Preparation, construction,
native solve and witness validation are charged to that cap and the original
absolute deadline. Native MFDW also deducts its construction time from its
allowance. A late result is discarded. Native return and validation still have
normal non-preemptible Python/solver overhead; external strict-budget reporting
must use measured total time.

Correctness is primal-only: integer MFDW class flows decompose into positive
weighted paths, and the returned decomposition is validated before acceptance.
Only a strictly smaller valid witness can replace the incumbent. Infeasibility
of a restricted weight domain, timeout and exhausted preparation do not raise
any lower bound. Restricting eligibility can miss useful primal improvements,
but cannot invalidate an exact proof. The unrestricted existing k-search keeps
its remaining budget and proof semantics.

Statistics prefixed `junction_rescue_` give eligibility outcome, stage time,
parent lower/upper bounds, attempted domain and bound pair, native statistics,
and accepted path count. This is an optional scheduling experiment; a second
probe can consume time without improving the incumbent. Promotion requires
paired development evidence, not just the motivating gain.

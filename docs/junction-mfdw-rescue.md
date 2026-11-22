# Junction MFDW rescue: a bounded primal retry

The A3 development candidate uses the normal `MinFlowDecomp` entry point:

```python
model = fp.MinFlowDecomp(
    G, "flow", weight_type=int,
    optimization_options={"mode": "auto", "optimize_with_junction_mfdw_rescue": True},
    solver_options={"external_solver": "highs", "threads": 1,
                    "time_limit": 60, "tolerance": 1e-6},
)
model.solve()
```

The classic default is off. AUTO enables the candidate under the existing
hard-MFD gate: integer weights, no constraints or ignored edges, width at least
10, initial greedy gap at least2, and at most1200 edges. Explicit `False`
overrides AUTO. The candidate neither enables a disabled MFDW nor bypasses an
explicitly disabled Catfish/refinement option.

The original MFDW runs before refinement, unchanged. Its complete actual weight
domain (including default weights when the input was `None`) is recorded. After
validated junction refinement, exactly one retry is eligible only if:

- the best incumbent has strictly improved and remains one above the global lower bound;
- the refined union of ordinary, Catfish and heuristic weights has at least one
  value absent from the original complete MFDW domain;
- integer edge-flow scope applies, without subpath constraints or ignored edges,
  and `catfish_mfdw_weights` is `union`.

A smaller upper bound or a reduced domain alone does not trigger the retry.
The retry searches below the improved incumbent, using the original valid
MFDW lower constraint if weaker. It calls the same `_run_mfdw` / `MFDWModel`
machinery; no second model implementation or research subclass is shipped.

The stage receives min(10 seconds, `junction_mfdw_rescue_time_limit`,20% of the
remaining original solve budget). Domain preparation, model construction,
native solving and validation all share this deadline. `MFDWModel` accepts the
absolute deadline and deducts constructor and build time before native solving.
The parent checks it after construction, solving and validation; late results
are discarded. The ordinary MFDW time cap also applies. Python/native calls
can return just after a deadline; strict benchmark results use measured total
time, and such late rescue results are not accepted.

## One-sided correctness

For each positive candidate weight, MFDW finds an integral conserved class flow.
On a DAG this decomposes into source-to-sink paths. Its weighted sum equals the
original edge flows. A solved retry is independently checked by the model's
primal validator before it can replace the incumbent, and only a strictly
smaller witness is accepted. Thus it supplies a valid upper bound. A restricted
weight domain may omit every optimum, so infeasibility of this retry supplies
no lower bound and does not skip any k. The original exact k-search proceeds
with its remaining time. Eligibility affects performance only, not exactness.

The motivating five-graph pilot recovered one Gurobi OPT16 solve while retaining
a repaired HiGHS OPT18 solve. The recovered witness uses4428, absent from its
original MFDW domain. HiGHS spends about10 seconds on that retry without a gain.
This motivates the narrow new-weight gate, not an unconditional second pass or
a general speed claim. Wider development selection belongs to the parent
campaign; benchmark B has not been used for this decision.

Statistics `junction_rescue_*` record the gate, new weights, cap and time;
`junction_rescue_mfdw_*` record the reused native stage. Its native optimality
or infeasibility concerns the restricted domain only.

# Reusable dual path safety (research option)

`optimize_with_reusable_dual_safety=True` copies the constructed root PFC LP and
uses its prices for many DAG target-avoidance shortest-path queries.
It is off by default. Enable `optimize_with_product_flow_conservation` and
disable `exact_flow_pfc_gate` to ensure a PFC root model is available.

Supported model: ordinary `kLeastAbsErrors` with finite nonnegative L1 coefficients, integer or continuous weights,
including finite given weights, contraction, ignored edges and nonnegative
additional-edge penalties. Annotations, cyclic models, other objectives and
unbounded weight domains are skipped. All original linear coupling constraints remain
in the copied LP; pricing uses outer domains of its labeled layers. No new
symmetry representative is selected. The bound includes every contracted error
group and clips each group price to its actual L1 coefficient.

For prices theta with |theta_g|<=c_g, every target-avoiding solution has cost at
least `-sum(theta_g*f_g) + sum_i min(w_i*theta(P_i))`. Zero-weight paths may
contain the target structurally, and empty layers are retained when allowed.
Weight endpoints are the model's original column bounds, never an incumbent's
weight choice or an arbitrary bit grid. A strict bound above the same valid
incumbent cutoff certifies safety. Certificates add a common-path witness row;
only a uniquely compatible positive layer receives fixed edges. No rebuild is
performed.

A second bound retains all linear row prices. Their signed row-bound terms
give a constant gamma and residual column costs r=c-A^T*y, so F(z)>=gamma+r*z.
Auxiliary columns are minimized over their original bounds. Each layer restores
its binary path and declared products pi=w*x; for each weight endpoint the edge
cost is r_x+w*r_pi and the weight cost is r_w*w. At weight zero the target may
occur structurally. The maximum of both valid bounds is used. This transfers
reduced-cost fixing to whole path patterns without solving a fresh LP per query.

The method has a significant limitation: when every priced layer permits zero
or an empty path, every layer minimum is <=0. If the fixed data term is already
<=U, no target can be certified by the error prices. The full dual also has a
target-independent ceiling from its zero-weight structural paths and allowed
empty layers. If both ceilings are <=U, an exact early stop is recorded as
`dual_safety_status='blocked by zero/empty layer options'`.
Even a tight root LP can have prices unable to certify a truly safe target.

Options: `dual_safety_time_limit` (2 s total LP/pricing allowance),
`dual_safety_max_candidates` (100), `dual_safety_apply` (True; False only measures),
and optional `dual_safety_candidates` (contiguous edge paths on `G_model`).
Otherwise candidates come from the existing pre-search feasible heuristic,
preserving continuous weights. A supplied objective upper bound is assumed
valid; this feature does not manufacture a new incumbent.

Statistics `dual_safety_*` report LP/pricing/total time, cutoff, root objective,
candidate/query counts, the analytic skip, certified length and extra fixed
edges. Tests compare avoidance distances with exhaustive path enumeration and
price bounds with exact positive-path avoidance ILPs in HiGHS/Gurobi.

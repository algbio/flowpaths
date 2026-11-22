# Optional cut scan and saturated residual-weight classes

The ordinary `MinFlowDecomp` entry point accepts two independent opt-in flags:

```python
model = flowpaths.MinFlowDecomp(
    G, "flow", weight_type=int,
    optimization_options={
        "mode": "auto",
        "use_split_cut_scan_lowerbound": True,
        "optimize_with_split_weight_classes": True,
    },
    solver_options={"external_solver": "highs", "threads": 1, "time_limit": 60},
)
```

Both flags default to false, including AUTO. The supported scope is a simple
DAG with conserved nonnegative integer exact flows, integer path weights,
no ignored edges and no subpath constraints. Zero-flow edges and isolated
vertices are removed only from the helper's positive support; returned paths
are checked against every original edge. Node-flow inputs can use the stage
only when their internal expanded graph satisfies this same scope.

## Proof of the cut bound and pairing exclusion

Let C be a positive one-crossing cut with t physical edges. The k positive
paths of a decomposition partition into t nonempty groups at C. Write
k=t+j. At most j groups split, and at most2j paths belong to split groups.
Every other path has the weight of its singleton anchor. Equal anchor values
are separate physical copies in all subset sums.

An edge e is mandatory for a split-group path when f(e) is not a subset sum
of the values of physical anchors compatible with e. Compatibility means
that a positive source-sink path can contain both edges. An antichain Q of W
mandatory edges therefore requires W distinct free paths, proving
k >= t + ceil(W/2). A partial mandatory set is still valid.

If W=2j, all2j free paths are present, each Q edge has exactly one, and exactly
j anchors split into two paths each. Each free path's weight at e belongs to

    D_e = { f(e) - sum(f(a) for a in T) :
            T subset of compatible physical anchors,
            1 <= f(e) - sum(f(a) for a in T) <= max(f(C))-1 }.

The paired free carriers of an anchor have weights summing to its flow and
must be compatible with it. Consequently every decomposition induces a
perfect pairing of Q assigned to distinct compatible physical anchors with
complementary domain weights. Exhaustive failure in the existing empty-guard
pairing oracle certifies infeasibility. Its timeouts are inconclusive.

For k below the source flow F, any decomposition with fewer than k positive
integer paths can be padded to exactly k by splitting a path's weight into
two positive integer weights on the same route. Hence an exact-k exclusion
also excludes all smaller positive path counts. Zero-weight witness paths
are irrelevant in the supported unconstrained scope.

## Exact finite-domain model

There is one nonnegative integer singleton commodity g_v for each distinct
anchor value v, and one nonnegative integer free commodity h_w for each w
in the complete union of D_e. Both conserve path counts at every internal
vertex. The sum of weight times count on each original edge equals its exact
flow. On anchor a, only singleton commodity f(a) is permitted, with count
s_a in{0,1}. The free count at a is2(1-s_a). At each e in Q, the free count is1,
and only weights in D_e are permitted. The total free source count is2j.

Every true exact-k decomposition maps to these variables by the saturated
argument. Conversely every integral commodity flow decomposes into paths of
its fixed positive weight. A DAG path meets Q at most once; the equal total
source count and Q count force every free path to meet Q exactly once. The
anchor equations force exactly j split groups and t-j singleton groups, so
there are exactly2j+(t-j)=k positive paths. Exact edge reconstruction proves
feasibility for the original graph. Native infeasibility is therefore a full
exact-k exclusion, not a restricted-weight heuristic result.

Two reductions preserve completeness. A domain weight can be removed if it
has no compatible anchor and partner-Q weight summing to that anchor flow;
iteration is sound because every actual carrier retains its actual partner.
A class-w edge variable is needed only on a positive source-to-Q-to-sink route
in the graph retaining edges with flow at least w. Every actual weight-w path
has that property. Resource caps reject whole preparations, never truncate a
complete domain.

## Dispatch, budgets and certificates

The cut scan reuses the existing generated one-crossing cut family, including
narrower level cuts; existing value-multiset deduplication is preserved. It
checks pairing immediately after each applicable cut, within a shared scan
budget of min(configured seconds,5% of remaining time). It caches physical
anchors and mandatory antichains. This changes neither the old widest-anchor
rule nor AUTO defaults.

At k, the class stage selects the saturated cached cut with the fewest
estimated free columns after pruning, subject to configured value/column
caps. Its budget is min(configured seconds,25% of remaining time), including
uncached discovery, domains, construction, optimization and primal replay.
The native time limit is refreshed after construction. Expired or incomplete
work returns unknown, then the ordinary split/layered stages recompute their
remaining budget. Python graph operations use cooperative checks; hard wall
limits still require an outer watchdog.

`split_cut_scan_certificates` records every retained cut and antichain;
`split_cut_scan_pair_exclusions` includes the existing pairing certificate.
`split_weight_class_decisions` records k, selected cut, native status, domain
sizes, columns and total stage time. Feasible commodity decompositions are
reconstructed and checked exactly before being accepted by MinFlowDecomp.

## Validation and empirical scope

`tests/test_split_weight_classes.py` checks both native solvers against an
independent exhaustive positive-integer path subtraction oracle, both with
and without support pruning. Normal-entry tests compare optima, and focused
regressions cover invalid cuts, nonmandatory/comparable edges, fractional and
nonconserved flows, repeated anchor weights, zero-only components, resource
caps, invalid options, disabled defaults and shared deadlines through fallback.
Two raw simulated graph fixtures retain the narrower-anchor OPT18 proof and
the saturated-class OPT16 proof. No supplied decomposition is an optimization
input. Prior experiments and independent real certificate replays are recorded
in the workspace note `notes/nov22_mfd.md`; these development successes do not
establish a default classifier or a held-out aggregate performance gain.

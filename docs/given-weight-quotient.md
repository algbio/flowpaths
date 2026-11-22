# Fixed-multiset path quotient (research option)

`optimization_options={'optimize_with_given_weight_quotient': True}` replaces
the labeled path variables of `kLeastAbsErrors` or `kFlowDecomp` with one
integer flow per distinct supplied weight. The option is off by default.
The auto mode also leaves it off. Classes use exact equality of the supplied
numbers; close floating-point values are not merged.

```python
model = fp.kLeastAbsErrors(
    G, flow_attr="flow", k=2, weight_type=float,
    solution_weights_superset=[0.7, 0.7, 0.7],
    optimization_options={
        "optimize_with_given_weight_quotient": True,
        "given_weight_quotient_single_class_lp": True,
    },
    solver_options={"external_solver": "highs", "threads": 1, "time_limit": 60},
)
if model.solve():
    solution = model.get_solution()
elif model.has_incumbent_solution():
    solution = model.get_incumbent_solution()
```

The list supplies three available slots while `k=2` caps the number used.
Unused slots stay empty in `get_solution(remove_empty_paths=False)`; the
default output removes them together with their corresponding weights.

For weight `a` occurring `c[a]` times, `y[e,a]` counts its paths through edge
`e`. Impose conservation, source value at most `c[a]`, and total source value
at most the original `k`. Explained flow is `sum(a*y[e,a])`. Exact FD keeps
its flow equalities and minimizes source path count; LAE keeps continuous
absolute error variables, including with integer path weights. Thus `K` path
layers become `D` weight classes. Counts remain integral with fractional
given weights; relaxing them can change the optimum.

On a DAG each integral class flow decomposes into unit source-to-sink paths.
Assign those paths to the original equal-weight slots and leave unused slots
empty. This proves exact equivalence without path-dependent constraints.
Identical paths are returned separately with their supplied weights; merging
their weights would violate the fixed multiset. Unlike the existing MFDW
decoder, this decoder therefore retains duplicate unit paths.

Supported integration: edge-weighted DAGs, positive finite given weights,
ignored edges, unitig contraction, exact-FD Y-to-V contraction, and (LAE) edge coverage and
nonnegative additional-edge penalties. Error scaling must be finite and
nonnegative. Integer mode requires integral given weights. Read/subpath
constraints, node-weighted integration, zero/negative given
weights and unsupported model types fall back to the labeled model. An
edge-count marginal does not encode compatible simultaneous read routing.
Only the exact supported model classes are redirected; custom subclasses keep
their own encoders and constraints, including subclasses with the same name.
Annotations keep the original API restriction: `annotated_paths` and
`solution_weights_superset` cannot be combined. Extra starts/ends and finite
error scaling are supported by the LAE backend. Paid additional edges retain
the integral class-flow model, even when the one-class LP option is enabled.

No new symmetry representative is imposed: paths of the same weight can
exchange tails at a merge. At an articulation, matching within a weight
class is free, but separate blocks must agree on their class-count vectors.
Independent block minima without that interface need not be feasible.

The class-flow idea is the [SEA 2024 MFDW formulation](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.SEA.2024.14) already used in
`utils/mfdbounds.py`, and in the powers-of-two safety relaxation. This option
extends its use to the public fixed-multiset LAE model, arbitrary positive
real given weights and the existing solution/timeout interface. It is not a
new MFDW principle or an exact algorithm for unknown path weights.

Statistics `given_weight_quotient_*` report classes/layers, flow-variable
count, model edges, build/solve time and status. Time limits include building;
timeout incumbents can be replayed through the usual incumbent API. Full
theory, scope counterexamples and natural-graph comparisons are recorded in
`flowpaths-paper/notes/nov22_quotient.md` and
`flowpaths-paper/notes/nov22_quotient_integration.md`. The regular solve-status
statistics remain available. Both solver-level and optimization-level
`objective_cutoff`/`objective_target` settings use the usual model semantics;
the LP encodes the cutoff explicitly, including with Gurobi.

At a time limit, a native incumbent may have slack residual variables. The
backend validates its decoded paths and reports their actual objective through
`get_incumbent_objective_value()`. This can improve on the native solver's
reported cost. Statistics `given_weight_quotient_native_objective` and
`given_weight_quotient_decoded_objective` retain both numbers. Optimality still
requires agreement with the native optimum. A decoded point must meet an
objective cutoff; target success is checked against its actual decoded cost.
Bound comparisons use an absolute tolerance of 1e-6, so a one-unit violation
cannot be accepted merely because the objective is large.

`kFlowDecomp.get_objective_value()` retains its existing feasibility API (the
model's number of slots). Use `len(model.get_solution()["paths"])` to count
the actual nonempty paths; the native exact-FD objective minimizes that count.

## One weight: exact discrete convex-cost network LP

The additional option `given_weight_quotient_single_class_lp=True` (also off
by default) applies to LAE with one distinct given weight and no paid
additional edges. It requires `optimize_with_given_weight_quotient=True`;
enabling the LP option alone does not select another backend. It replaces
h_e(q)=sum_g c_g*abs(w*q-f_g), defined on
integer counts q, by its linear interpolation between consecutive integers.
The successive slopes are nondecreasing. Parallel arc segments with integer
capacities encode this interpolated cost using continuous variables and
network conservation only. Breaks are needed just at floor(f_g/w) and its
successor, clipped to the path-count cap. An integral optimal flow exists by
network integrality, and its cost is exactly the original discrete cost.

This is exact with arbitrary positive real fixed weight and fractional
observations. It is **not** the continuous relaxation of absolute errors:
for f=0.5 and w=1, that relaxation falsely attains zero, whereas the correct
integer-count cost and this network LP attain 0.5. Edge coverage becomes an
integer lower bound on the first segment. If an LP solver returns a
fractional point of a degenerate optimal face, the backend selects an
integral optimum with aggregate integer variables within the remaining
budget; it does not round a fractional routing. The optional fast path is a
standard discrete-convex network-flow transfer, not a new general network
algorithm. The same lattice-interpolation principle is already used by
`MinErrorFlow`'s fractional-observation chord and grid correction. This fast
path adds the supplied multiplicity/source cap, a continuous segment-flow
formulation, and reconstruction of the original fixed-weight path slots.
The parallel-arc construction is standard; see Bertsekas,
[*Network Optimization*](https://web.mit.edu/dimitrib/www/netbook_Full_Book_NEW.pdf),
Exercise 1.19 and Section 8.8.2.

## Automatic selection

A predeclared 95-graph natural panel (Catfish, TCBB24 noisy, StringTie,
RefSim), both solvers at 60 s, preserves every independently checked optimum.
Solved counts are unchanged: 90/95 on HiGHS, 91/95 on Gurobi. Held-out repeat
graphs show shifted geometric speedups of 0.992 and 1.052, respectively;
neither a repeat-weight rule nor a one-class rule meets the two-solver
promotion criterion. Both options therefore remain opt-in. The natural
multisets come from existing truth headers, rather than an inference of
unknown weights; this evidence does not establish a speedup for ordinary
unknown-weight transcript assembly. All one-class records in that source
inventory have only one supplied path.
On the four predeclared hard graphs at 300 s, neither formulation gains a
solve on either solver. A separate six-graph exact-FD panel also preserves
solved counts (5/6 on each solver). These results support an opt-in backend
and its API repairs while leaving automatic selection unchanged.

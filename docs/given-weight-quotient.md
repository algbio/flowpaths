# Fixed-multiset path quotient (research option)

`optimization_options={'optimize_with_given_weight_quotient': True}` replaces
the labeled path variables of `kLeastAbsErrors` or `kFlowDecomp` with one
integer flow per distinct supplied weight. The option is off by default.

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
ignored edges, unitig/Y-to-V contraction, and (LAE) edge coverage and
nonnegative additional-edge penalties. Error scaling must be finite and
nonnegative. Integer mode requires integral given weights. Read/subpath
constraints, annotations, node-weighted integration, zero/negative given
weights and unsupported model types fall back to the labeled model. An
edge-count marginal does not encode compatible simultaneous read routing.

No new symmetry representative is imposed: paths of the same weight can
exchange tails at a merge. At an articulation, matching within a weight
class is free, but separate blocks must agree on their class-count vectors.
Independent block minima without that interface need not be feasible.

The class-flow idea is the SEA 2024 MFDW formulation already used in
`utils/mfdbounds.py`, and in the powers-of-two safety relaxation. This option
extends its use to the public fixed-multiset LAE model, arbitrary positive
real given weights and the existing solution/timeout interface. It is not a
new MFDW principle or an exact algorithm for unknown path weights.

Statistics `given_weight_quotient_*` report classes/layers, flow-variable
count, model edges, build/solve time and status. Time limits include building;
timeout incumbents can be replayed through the usual incumbent API. Full
theory, scope counterexamples and natural-graph comparisons are recorded in
`flowpaths-paper/notes/nov22_quotient.md`.

## One weight: exact discrete convex-cost network LP

The additional option `given_weight_quotient_single_class_lp=True` (also off
by default) applies to LAE with one distinct given weight and no paid
additional edges. It replaces h_e(q)=sum_g c_g*abs(w*q-f_g), defined on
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

# Optimization history (for developers)

This page is the starting point for anyone who continues the work on the speed of the flowpaths models. It lists
what was ported to `main`, what was left out and why, which bugs are still open, and how a change should be
evaluated.

!!! warning "The defaults on this page are those of version 0.5.0"
    Since version 0.6.0, flowpaths chooses the solver automatically (usually CP-SAT for integer weights), and has two
    modes. With CP-SAT and Gurobi, many of the optimizations below are on only in the mode `"extended"`. For the
    current defaults, see [Solver options and optimizations](../solver-options-optimizations.md).

## 1. Purpose and how to read this page

Most optimizations below were first developed on a research branch with an *auto mode*. The auto mode computed
features of each instance and switched rules on or off. That branch grew far beyond `main` (about 450 commits,
+78k lines), so it was not merged. Instead, each rule that paid off was ported to `main` as a plain option of the
model:

- the option is registered in `flowpaths/utils/optimizationoptions.py`;
- its default is "on where the auto mode turned it on", with the gate hard-coded from what the model already knows
  (weight type, constraints, greedy bound, width, ...); most of these options take `None` (= the gate),
  `True` or `False` (= force);
- the decision is recorded in `solve_statistics` under the option's name;
- it is documented in [Solver options and optimizations](../solver-options-optimizations.md) and tested in
  `tests/test_<feature>.py`, including "option on vs off gives the same optimum" with HiGHS and Gurobi.

Read section 2 to see what is on `main` today, section 3 before reviving an idea, and section 6 before
measuring anything.

### Where the research code lives

The research branches are kept as git tags `archive/<branch>` on `origin`. They are not maintained and do not
build on top of current `main`; use them as a source to copy from.

| theme | tags |
|---|---|
| research integration branch with the auto mode (source of almost every port) | `archive/dev/all` (`flowpaths/utils/automode.py`); `archive/opt/auto-mode`, `archive/research/auto-selection`, `archive/research/auto-depth`, `archive/research/presets` |
| port branches | `archive/port/simple-auto`, `archive/port/pfc`, `archive/port/bounds-fixes` |
| MFD bounds and heuristics | `archive/opt/mfd-bounds-mfdw`, `archive/research/catfish-ub`, `archive/research/restricted-weights`, `archive/research/split-weights`, `archive/research/mfd-loop`, `archive/research/nov22-*` (affine, junction, quotient, loss DPs) |
| safety | `archive/opt/safety-cuts`, `archive/research/safe-selection`, `archive/research/flow-safe-sequences`, `archive/research/fss-budget`, `archive/opt/flowtigs`, `archive/research/safety-propagation`, `archive/research/safety-producers` |
| given-weights safety and objective bounds | `archive/research/given-weights-safety`, `archive/research/given-weights-safety-fixes`, `archive/opt/objective-bound-trust`, `archive/research/cover-weights`, `archive/research/exact-flow-shortcut` |
| model tightening and reductions | `archive/opt/model-tightening`, `archive/opt/contraction`, `archive/opt/components-caching`, `archive/opt/antichain-weights`, `archive/research/pfc-ext` |
| experiments that were not adopted | `archive/exp/int-product-bits`, `archive/exp/weight-symbreak`, `archive/research/better-model`, `archive/research/highs-configs` |
| least squares | `archive/feat/least-squares`, `archive/feat/least-squares-fixes`, `archive/feat/sparse-ls` |
| correctness reviews and fixes | `archive/review/astra-correctness`, `archive/review/highs-infeasible-guard`, `archive/dev/fixes`, `archive/fix/*` |
| fixed points of older code | `archive/detached/v0.2.12-f99e1cf`, `archive/detached/pre-antichain-fix-b4cd0be`, `archive/detached/esa25-era-0b4ffc0` |

Run `git tag -l 'archive/*'` for the full list. The detailed notes (evidence, proofs, per-rule studies, bug
reproductions, benchmark scripts and summary tables) are in a separate private repository,
**flowpaths-paper-notes**, under the owner's account. Paths such as `notes/64_auto_port_inventory.md` below refer
to that repository. The most useful files there:

- `notes/64_auto_port_inventory.md`: all rules r1–r35 of the auto mode (what, models, evidence, size, risks);
- `notes/65_batch_port_brief.md`: one log entry per port (commits, defaults, gates, what was left out, open risks);
- `notes/REPORT.md` §5: the bug list (E1, E2, ...); `notes/56_*.md`: the second review (C1, C2, ...);
- `results/feeling/pfc_port/tables.md`, `results/feeling/batch_port/tables.md`: measured gains of the ports.

Rule numbers r1–r35 below are those of `notes/64`.

## 2. Optimizations on main

"Effect" is measured on the port itself where we have a number ("port"); otherwise it is the study on the
research branch ("dev", one run, 1 thread, 60 s, HiGHS unless stated, mostly no held-out data). Speed-ups are
shifted geometric means (SGM, shift 1 s) of "off" over "on". Solved counts are "off → on".

Correctness types:

- **exact**: an exact reduction; the optimum is the same, the model is smaller or not needed;
- **valid inequality**: rows satisfied by every optimal solution;
- **safe fixing**: fixes variables that every optimal solution (or one of them) agrees with;
- **lower bound**: lets the loop over k skip values of k, or stop early;
- **heuristic**: an upper bound, start or schedule; it cannot change the optimum.

### 2.1 Before the batch port (`port/simple-auto`, `port/pfc`)

| rule | option (default / gate) | models | idea | type | effect | commit |
|---|---|---|---|---|---|---|
| r7 tight weight bounds | `optimize_with_tight_weight_bounds` (True) | all weighted models | bound path weights and big-M by the max edge flow F, not k·F | valid inequality | dev: MFD 1.08×, kMPE 1.03×, kLAE 1.01× | 2be04ec |
| r17 min flow cover | `optimize_with_min_flow_cover` (True) | kPathCover, MinPathCover | a minimum path cover is one minimum flow; no ILP | exact | port: 120 graphs, same optima, 3.7× | a2f4a33 |
| r1 component split | `optimize_with_component_split` (True) | MinFlowDecomp | solve each weakly connected component separately | exact | port: 160 IsoQuant graphs, 149 → 152 solved, 1.66× | adcbb1d |
| r5 flow-width and weighted-cut LB | `use_flow_width_lowerbound`, `use_weighted_cut_lowerbound` (True) | MinFlowDecomp | lower bound on k from one minimum flow | lower bound | port: 295 graphs, 279 → 279, 1.02× | 9ed0e9b |
| r10 product flow conservation | `optimize_with_product_flow_conservation` (None: on for kLAE, kLS and their cycle versions; kMPE only if k > width) | kLAE(C), kLS(C), kMPE | rows "w_i · x(·, i) is a flow of value w_i"; the LP bound becomes the distance to the nearest flow | valid inequality | port, 581 error-model instances: HiGHS 248 → 369 (1.86×), Gurobi 410 → 473 (1.64×); kMPE at k = width + 2 HiGHS 8 → 81 | 2c2955d, d177833 |

`kLeastSquares` and `kLeastSquaresCycles` were added in the same period (43361af, 931d807, bd6001e, 0e48c6c).

### 2.2 The batch port (`port/auto-batch`)

"Hard gate" (MFD) = integer weights, no constraints, no ignored edges, width ≥ 10, greedy − lower bound ≥ 2,
at most 1,200 edges.

| rule | option (default / gate) | models | idea | type | effect | commit |
|---|---|---|---|---|---|---|
| r26 constraint closure | `optimize_with_constraint_closure` ("close"; with subsequence constraints, acyclic, no extra starts/ends) | MinPathsMinDiscordantNodes | replace constraints by their dominator closure; drop implied ones | exact | dev: 95 → 98 of 104 (300 s), 1.26× | d804233 |
| r20 gap filling | `optimize_with_constraint_gap_filling` (True; constraints with a gap and full coverage) | all DAG models | fill a constraint gap that has a unique bridge | exact | dev: kLAE 1.7–1.8× on one thesis dataset (partly from code not ported) | 1b789c9 |
| r12 safe-list selection | `safe_lists_selection` ("incompatible_lex" for kFD/MFD, kLAE, kMPE, kMDN/MPMDN, MFD-cycles; "antichain" otherwise), `safe_lists_selection_time_limit` (5 s) | as listed | fix the largest set of pairwise-incompatible safe lists, ties by most fixed variables | safe fixing | dev: hard MFD 103 → 116 (1.46×), kMPE 76 → 91 | d51ad8a |
| r13 safe-lists LB | `use_safe_lists_lowerbound` (True) | MinFlowDecomp | c pairwise-incompatible lists give k ≥ c | lower bound | dev: about 1.00–1.04× | d51ad8a |
| r3 unitig contraction | `optimize_with_unitig_contraction` (None: on if it removes an edge and the kept fraction ≤ `unitig_contraction_max_kept_fraction`, 0.99; kLS 0.6) | kFD/MFD, kLAE, kMPE, kLS; kFD/MFD, kLAE, kMPE with cycles | one variable per chain (unitig) | exact | dev: 1.09–1.14×, up to 1.9× on contractible graphs; port: neutral on cyclic error models | a101ef9, da9c23b |
| r4 MFDW | `optimize_with_mfdw` (None: int weights, no constraints, integral flows, greedy > LB), `mfdw_time_limit` (10 s) | MinFlowDecomp | linear model with weights from a fixed set gives an upper bound; the loop accepts it when k reaches it | heuristic | dev: 1.53–1.77× when the gap is ≥ 2 | ea8516a |
| r16 Catfish | `optimize_with_catfish` (None: as r4, no ignored edges), `catfish_time_limit` (5 s) | MinFlowDecomp | Python Catfish decomposition = upper bound; its weights join MFDW's set | heuristic | dev: 370 hard, 156 → 167 (1.32×) | 9f0bffe |
| r14 restricted-weights probe | `optimize_with_restricted_weights_probe` (None: as r4) | MinFlowDecomp | at each k, MFDW with exactly k paths over the flow values (and differences) | heuristic | dev: 1.00–1.14× | b26709d |
| r18 split weights | `use_split_weights_lowerbound`, `optimize_with_split_weights` (None: as r4, int) | MinFlowDecomp | at k = w..w+2 the weights must refine every one-crossing cut: combinatorial LB and exact decision | lower bound + exact | dev: 370 hard, 164 → 172 (1.22×) | ab8e8a2 |
| r18b anchored split | `use_mandatory_free_lowerbound`, `optimize_with_anchored_split` (None: as r18) | MinFlowDecomp | paths split across a mandatory antichain give k ≥ t + ⌈W/2⌉; cut-anchored exact model at saturation | lower bound + exact | dev, held out: hard half 3 → 8 (HiGHS), 1 → 10 (Gurobi) | 0575aa9 |
| r22 FDSC heuristic | `optimize_with_fdsc_heuristic` (None: subpath constraints, int, full coverage, no ignored edges) | MinFlowDecomp | bridge reduction (Williams et al.) + greedy/Catfish = upper bound that satisfies the constraints | heuristic | dev: 1.10–1.37× | ceae7c6 |
| r31 affine decomposition | `optimize_with_affine_decomposition` (None: int, ≤ 256 edges, ≤ 128 routes, dimension ≤ 8) | MinFlowDecomp | route-exchange lattice; small blocks solved arithmetically, result checked independently | exact | dev: no solved change, 929 graphs 7.4 → 4.2 s total | c4eb8ad |
| r32+r33 cut scan, weight classes | `use_split_cut_scan_lowerbound`, `optimize_with_split_weight_classes` (None: hard gate) | MinFlowDecomp | pairings at more one-crossing cuts; exact routing of integral weight classes at a saturated cut | lower bound + exact | port: one simulated graph HiGHS 28.2 → 0.58 s, Gurobi time-out → 0.58 s | f02713b |
| r34 junction refinement | `optimize_with_junction_refinement` (None: hard gate), 0.4 s | MinFlowDecomp | reassign path segments at 1–2 junctions of the Catfish solution | heuristic | dev: better bound on 113 of 143 hard graphs | c8fa079 |
| r35 junction MFDW rescue | `optimize_with_junction_mfdw_rescue` (None: hard gate) | MinFlowDecomp | one MFDW retry if r34 leaves gap one with a new weight | heuristic | dev: +2 Gurobi certificates | fbb9d74 |
| r6 objective-bound trusted edges | `optimize_with_objective_bound_trusted_edges` (True), `objective_bound_heuristics`; new parameter `objective_upper_bound` | kLAE(C), kLS(C) | an edge whose error alone exceeds a heuristic upper bound U is used by every optimum, so it is trusted | safe fixing | dev: kLAE 1.03×, kLS 216 → 229 solved; port: neutral on cyclic | 02b56e3, c30b616 |
| flow trust | `optimize_with_flow_trusted_edges`, `optimize_with_flow_trusted_paths` (DAGs), `optimize_with_flow_intervals`, `optimize_with_nearest_flow_certificate` (DAGs) (all on), `flow_trust_time_limit` (2 s, ≤ 5%) | kLAE(C), kLS(C) | what all flows of cost ≤ U have in common: edges, paths, intervals; exact convex min-cost flow | safe fixing, bounds, exact | held out: kLAE 2.95× / 2.59×, kLS 2.21× / 2.94× (HiGHS / Gurobi), +35 solved of 2036; cycles 1.02–1.26× | `feat/flow-trust` |
| r24 exact-flow certificate | `optimize_with_exact_flow_certificate` (True), `exact_flow_mfd_time_limit` (2 s) | kLAE, kLS, kMPE (DAGs) | on exact flows, optimum 0 iff a decomposition into ≤ k paths exists (heuristic or short kFD) | exact | dev: kLAE 1.2–11× on exact-flow sets | 4f94bae |
| r25 PFC gate on exact flows | `exact_flow_pfc_gate` (True; no constraints) | kLAE, kLS | drop the r10 rows when the flows are a flow (their LP bound is 0) | heuristic | dev: kLAE HiGHS 50 → 75 on one dataset | f3cf615 |
| r21 NPO delta bounds | `optimize_with_delta_bounds` (True); previous-k optimum as upper bound | NumPathsOptimization with kLAE(C) | decide the stopping rule at k+1 by a k-independent lower bound or an objective cutoff | lower bound | dev: thesis set Gurobi 4 → 11, HiGHS 0 → 10 | 8079728 |
| r19 heuristic MIP start | `optimize_with_heuristic_mip_start` (None: with subpath constraints) | kLAE | best heuristic solution as MIP start | heuristic | dev: HiGHS 31 → 33 (1.38×) | ad5eef8 |
| r9 given-weights safety (R_agg) | `optimize_with_given_weights_safety` (None: int weights, greedy U > 0, at most half the edges trusted by U), `given_weights_safety_time_limit` (30 s, ≤ 25% of the limit) | kLAE, kLS (DAGs) | a class-flow relaxation of all solutions of objective ≤ U; paths in all of them are fixed | safe fixing | port (kLS, with r23): HiGHS 67 → 74 (0.97×), Gurobi 73 → 80 (1.14×) | 04b9d22 |
| r15 size gate | `given_weights_safety_min_size` (100 for kLAE, else 0) | kLAE | skip R_agg when edges × k < 100 | heuristic | dev: 73 → 75, 1.34× | dfa8c2e |
| r23 deferral | `given_weights_safety_deferral_time` (2 s: kLAE with Gurobi; kLS with every solver) | kLAE, kLS | solve 2 s without R_agg first; then rebuild with the incumbent as U and MIP start | heuristic | port: see r9; before the kLS deferral HiGHS 0.85× | cdabfa7, d46115a |
| r17 with constraints | `optimize_with_min_flow_cover` (True; contiguous constraints of full coverage after gap filling) | kPathCover, MinPathCover | the constrained cover as one minimum flow on a line-graph network | exact | dev: 4.8× / 6.7× on 400 graphs | 7d92219 |
| r28 small-k loss DP | `optimize_with_smallk_loss_dp` (None: int, integral flows, no constraints; kLAE k ≤ 2, kLS k = 1 with Gurobi), `smallk_loss_dp_time_limit` (5 s, ≤ 10%) | kLAE, kLS | exact dynamic program instead of the (M)ILP | exact | dev, held out: 5.35× HiGHS, 4.51× Gurobi on eligible instances | 0deede9 |
| r29 one-path DP with constraints | same option (k = 1, contiguous full-count constraints) | kLAE, kLS | forced-edge reduction + one-path DP | exact | dev: 10.4× HiGHS, 7.5× Gurobi | 845db81 |
| r30 two-path DP with constraints | same option (kLAE k = 2, small instances) | kLAE | bounded two-path DP with conflict orientation | exact | dev: 1.83× / 1.70× | 942ba6a |

### 2.2b After 0.4

| rule | option (default / gate) | models | idea | type | effect | where |
|---|---|---|---|---|---|---|
| weight order rules | `optimize_with_weight_order_rules` (None: int weights; HiGHS and Gurobi, with cycles only Gurobi), `weight_order_rules` | kFD/MFD, kIFD/MIFD, kFD/MFD with cycles | a layer with a fixed safe list holds the heaviest path containing it, free layers sorted by weight, lower bounds on the weights | valid inequality up to the order of the paths | dev: hard MFD 1.10x / 1.12x (HiGHS / Gurobi), with subpath constraints 1.54x / 2.35x; held out 1.03x / 1.10x | `flowpaths/utils/weightorder.py` |

With kLAE, a prototype of the first two rules made Gurobi slower (0.46–0.64x), so they are not in the error models.

### 2.3 Measured effect of the batch on the port

`archive/port/pfc` (d177833) vs `port/auto-batch` at cdabfa7, both with default options: 764 instances, 1 thread,
60 s, HiGHS 1.16.1, Gurobi 13.0.3 (`results/feeling/batch_port/tables.md`). The later commits (r17 with
constraints, r28–r30, the kLS deferral, the NumPy fix) are not in this table.

| model | n | HiGHS solved | HiGHS speed-up | Gurobi solved | Gurobi speed-up |
|---|---:|---:|---:|---:|---:|
| all | 764 | 455 → 566 | 1.59× | 549 → 638 | 1.48× |
| MFD | 108 | 33 → 71 | 2.67× | 29 → 73 | 3.85× |
| MFD with subpath constraints | 50 | 31 → 39 | 2.18× | 30 → 36 | 1.83× |
| MFD with cycles | 25 | 14 → 16 | 1.28× | 16 → 17 | 1.22× |
| kLAE | 89 | 49 → 73 | 3.22× | 70 → 85 | 1.55× |
| kLS | 89 | 49 → 73 | 1.56× | 63 → 73 | 1.41× |
| kLS with cycles | 31 | 17 → 22 | 2.29× | 12 → 16 | 1.47× |
| kMPE | 200 | 115 → 127 | 1.25× | 174 → 183 | 1.20× |
| kLAE / kMPE with cycles | 172 | neutral (1.00× on a rerun without load) | | neutral | |

0 invalid solutions. All 20 objective differences are HiGHS kLS, whose objective is an approximation (section 5);
Gurobi had none. Golden suite on that commit: HiGHS 865 passed, Gurobi 316 passed, 0 failed.

## 3. Optimizations not on main

| rule | idea | evidence (dev) | why not ported | where |
|---|---|---|---|---|
| auto mode | per-instance features (`compute_features`) choose the rules | held-out half: 1.15× overall | a framework of its own; the ports hard-code the gates instead | `archive/dev/all`, `flowpaths/utils/automode.py` |
| r2 component DP | min-sum DP over per-component error models, for every q ≤ k | kLAE 1.13×; kMPE at k = w+2 1.45× (8 → 12); kLS lost graphs | needs the component split for error models (about 1,200 lines with adapters); kLS regressions | `archive/dev/all`, `flowpaths/utils/componentsplit.py` |
| r8 antichain weights | at k = width every path crosses one edge of a maximum antichain, so the weights are its flow values; two such antichains with different values give LB width + 1 | hard MFD 34 → 36, 1.41× (1.07× vs level cuts) | overlaps with MFDW and split weights; touches the given-weights path where bug E5 was | `archive/opt/antichain-weights`; `archive/dev/all`, `flowpaths/utils/antichains.py` |
| r11 flow-safe sequences | extend safe lists to maximal sequences of positive excess | alone 87 → 101 / 112 → 117; with r12 1.04× / 0.90× | largely redundant with r12; harmful with the antichain selection (E40) | `archive/research/flow-safe-sequences`; `archive/dev/all`, `flowpaths/research/flowsafesequences.py`, `flowpaths/utils/flowtigs.py` |
| integer weights for integral flows | use int weights in MFD when all flows are integral | never enabled | can change the optimum (a float decomposition may need fewer paths) | `archive/dev/all`, `automode.py` (`optimize_with_integer_weights_for_integral_flows`) |
| r9 for kMPE, discordant nodes | R_agg for the other error models | kMPE 2.5–3.6× slower | not worth it | `archive/research/given-weights-safety`; `archive/dev/all`, `flowpaths/research/givenweightssafety.py` |
| r1 with constraints / error models | component split beyond plain MFD | see r2 | larger code | `archive/dev/all`, `componentsplit.py` |
| r3 Y-to-V contraction | contract Y-shaped junctions too | not used by the auto mode | not part of r3 | `archive/opt/contraction` |
| r13 for path covers | safe-lists LB for MinPathCover with constraints; "LB first from the pool" | 394 → 400 | small gain, more code | `archive/dev/all`, `safeselection.py` |
| r14 layered engine | probe on the layered kFD weight encodings; "long and narrow" gate with constraints, forced weights | Huizenga 267 → 276 (1.14×) | large engine | `archive/research/restricted-weights`, `archive/research/long-narrow` |
| r16 extras | Catfish second run, heuristic weights in MFDW's set | – | small, research-only | `archive/research/catfish-ub` |
| r18 extras | split path LP, cut-order symmetry breaking, path-count bounds, standalone mandatory-free cover bound, `anchored_split_*` tuning options | – | research-only | `archive/research/split-weights`; `archive/dev/all`, `splitweights.py` |
| r31 exchange ILP | native exchange ILP for larger route blocks (`affine_use_ilp`) | off in the auto mode | not used | `archive/dev/all`, `flowpaths/utils/affinemfd.py` |
| objective-bound extras | incumbent phase, rebuild and safety restarts; sequences trusted by U; cover-weights / anchored MIP start; preprocessing cache across k | – | infrastructure (time budgets, restarts) | `archive/opt/objective-bound-trust`, `archive/research/cover-weights`; `archive/dev/all`, `objectivebound.py`, `coverweights.py` |
| r24 extras | MFD method of the certificate and its re-completion step | – | larger, little gain | `archive/research/exact-flow-shortcut` |
| NPO extras | lower bound k from the constraint cover; MIP start from the previous k | – | small | `archive/dev/all`, `numpathsoptimization.py` |
| time budgets | one shared budget per solve, build time limits | fixed overruns (E48, E56) | the ports use the remaining time per call instead | `archive/dev/all`, `flowpaths/utils/timebudget.py` |
| HiGHS infeasibility guard | re-solve once with presolve off before trusting "infeasible" | 0 of 319 verdicts overturned; +8.5% wall time | cost; see section 5 | `archive/review/highs-infeasible-guard` |
| cyclic domains (C2) | opt-in walk multiplicity cap and positive weight floor | – | design decision pending | `archive/review/astra-correctness` (521fe19) |
| exact lexicographic MPMDN (E32) | minimize discordant nodes over all k, then paths | 2 graphs fixed | new algorithm (830 lines), decision pending | `archive/research/discordant-auto` |

## 4. Bugs

### 4.1 Still open

| issue | effect | notes |
|---|---|---|
| HiGHS false infeasibility (section 5) | a non-minimal k (MFD) or a wrong "infeasible" can be reported as optimal | no guard on `main`; see section 3 |
| HiGHS numerically invalid solutions on large flows (E29, E42, E46, E50, E64) | a decomposition off by 1–3 on a few edges, from integrality slack amplified by big-M | the library does not reject them; benchmarks must call `is_valid_solution()` |
| solver wrong optima (E41, E53 HiGHS; E52 Gurobi) | "optimal" values that are not optimal, on large flows | always cross-check objectives across solvers |
| C2: cyclic models with float weights | a walk of weight < 1 around a cycle is infeasible with the default multiplicity bounds | opt-in fix archived; decision pending |
| C3: ignored edges in cyclic models | kFD-cycles infeasible at k = 1 on small cases | fixed in `archive/review/astra-correctness` (5e7e947), not ported |
| E27: `k=None` with constraints | the constrained width is itself a hard ILP; on time-out the model cannot be built | fixed on a research branch, not ported |
| E32: MinPathsMinDiscordantNodes | stops at the first k where discordance stops improving; may miss a later decrease | design; see section 3 |
| E33, E34, E54 | SparsestLeastSquares incumbent weights; MinErrorFlow l2_normalized with Gurobi; HiGHS QP cycling in MinErrorFlow l2 | found on research branches; not re-checked on `main` |
| kMPE with k < width, or non-flow values at small k | infeasible | by design, but surprising |
| `MinPathsMinDiscordantNodes.get_objective_value()` | re-evaluates on unrounded flows; equal MILP optima can show different values | pre-existing |

Open risks of the ports (from the port log):

- `MinFlowDecomp.fd_model` can now be an `MFDWModel`, `SplitMFDWModel`, `CatfishModel`, FDSC or affine model, or
  `None` after a component split. Only `get_solution`, `is_solved`, `is_valid_solution` and `solve_statistics`
  (keys `MinFlowDecomp.MFD_STATISTICS_KEYS`) are guaranteed.
- With contraction, `edge_vars` and the other per-edge attributes are read-only views keyed by the input edges;
  each access costs a Python call. Library code uses the `_model_*` dicts.
- The safe-list selection is recomputed for every k of the MFD loop (≤ 5 s each in the worst case).
- R_agg can use up to 25% of the time limit on easy kLAE / kLS graphs; the deferral swaps the model's `__dict__`,
  so references to the old solver become stale.
- The objective-bound heuristics cost up to 10 s per model on large graphs; the certificate adds up to 2 s per model
  on undecided exact flows, also inside NumPathsOptimization loops.
- In NumPathsOptimization loops the loss DPs answer only k = 1 (later k get an upper bound or cutoff); a DP that falls
  back does not subtract its time (≤ 10%).
- The constrained min flow cover has no time limit; its line graph is Σ indeg·outdeg (large on hubs).
- The MFD hard gate is evaluated per component; the research branch decided on the whole graph. That policy was
  about 3% slower on standard graphs.
- The anchored-split decision may use the whole remaining time at saturation.

### 4.2 Fixed during the ports

| bug | fix | commit |
|---|---|---|
| C4, C6: unsound weight, slack and error bounds in the error models | sound bounds | 44cd192, bd6001e |
| kLAE without tight bounds: error cap k·F made some instances infeasible | always max(f, k·W − f); same in the objective-bound check | ea3765c, b329ce0 |
| C1: zero-length constraint edges under length coverage 1 were forced | full-coverage check at three gates | c467dc8 |
| C5: kLAE(C) with int weights and fractional flows (integer errors rounded up, or infeasible) | continuous errors unless all data is integral | 4d23ac3 |
| NumPy scalar flows: a NumPy bound silently became 1 (wrong optima); HiGHS rejected NumPy numbers | `numbers.Real` check; NumPy values converted in the internal graph | f3b3722 |
| HiGHS MIP starts were a no-op | `setSolution` before optimizing | ad5eef8 |
| E60, E35: R_agg unsound with partial coverage; its budget outside the time limit | heuristic solutions checked by the model; time subtracted | 04b9d22 |
| E49, E51: split weights (HiGHS false infeasible; `StopIteration` crash) | fixed in the port | ab8e8a2 |
| MinPathCover loop range empty when the minimum exceeds the edge count | upper bound ≥ start + 1 | 7d92219 |
| `safetypathcoverscycles.find_idom` IndexError once an edge is trusted | returns None | c30b616 |
| per-edge model attributes keyed by contracted edges | views keyed by input edges | da9c23b |
| MFD `solve_statistics` depended on which model answered | fixed set of keys | 9098eb6 |

Research-branch bugs fixed before the port (closure and selection crashes on empty constraints / lists, the cutoff
bypass f79c73c, the auxiliary-objective exclusion ac81c57) are part of the ported code.

## 5. Solver notes

- **HiGHS 1.16.1 vs 1.15.1.** `main` requires `highspy>=1.16.1`. On 644 instances with the 0.3.1 defaults,
  1.16.1 solved 260 → 307 (1.31×), with large gains on kLAE-cycles and kMPE. The older reproducers (two presolve
  false infeasibilities, a reduced-cost hang) are fixed in 1.16.1. **New in 1.16.1:** presolve declares one
  MFD-with-constraints model infeasible at k = 24 (feasible with presolve off, with 1.15.1 and with Gurobi), so
  0.3.1 reported 25 paths as optimal. The port branch gives 24 on that instance thanks to the new bounds, but the
  solver issue remains. Reproducer (MPS + script): `results/feeling/highs_1161/repro_mfd_sc_47/` in the notes
  repository.
- **No MIQP in HiGHS.** HiGHS solves only continuous convex QPs. So `kLeastSquares` with HiGHS uses a piecewise-linear
  tangent approximation of the squared residuals; Gurobi solves the exact MIQP. HiGHS kLS objectives are therefore
  not exact (they are above Gurobi's optimum), and options can change which approximate optimum is returned. Compare
  kLS objectives only with Gurobi.
- **HiGHS MIP starts now take effect** (they were silently ignored before ad5eef8). Any timing of HiGHS before that
  commit ran without starts.
- **Tolerance.** Keep `tolerance` ≥ 1e-6 (the default). With 1e-9, HiGHS reported non-optimal solutions as optimal
  (bug E1), and integrality slack multiplied by large coefficients gives invalid solutions (E21, E29).
- **Threads.** HiGHS builds a process-wide scheduler with the thread count of its first run; flowpaths resets it
  when the count changes (E12, E37). Run benchmarks with a fixed thread count (we use 1).

## 6. How to evaluate a change

1. **Unit suite**, from the repository root (the tests open `./tests/*.graph`):

    ```bash
    python -m pytest -n 8 tests
    ```

    At f3b3722: 6,927 passed, 74 skipped. A new option needs its own `tests/test_<feature>.py` with a brute-force
    oracle where possible, and "on vs off vs default give the same optimum" on random small instances with HiGHS
    and Gurobi. Check that the tests fail when the key lines of the change are reverted (mutation check).

2. **Golden suite** on real graphs (`tests_real/` in the notes repository): reference optima computed with the plain
   ILPs (all optimizations off, Gurobi). Run the file, not the folder, from outside the workspace:

    ```bash
    FP_ROOT=<flowpaths tree> FP_FIXED=1 FP_SOLVERS=highs FP_CONFIGS=none,paper,default FP_TL=60 \
      python -m pytest <notes>/tests_real/test_golden.py -q -n 16
    ```

    Repeat with `FP_SOLVERS=gurobi FP_CONFIGS=default`. It must have 0 failures; skips are time limits.

3. **A/B run** of one option (`scripts/benchmark/` in the notes repository):

    ```bash
    FP_ROOT=<tree> AB_CONFIGS='{"off": {"<option>": false}, "default": {}}' \
      python run_option_ab.py run --list <list.txt> \
      --configs highs:off highs:default gurobi:off gurobi:default --jobs 10 --out raw/ab.jsonl
    python summarize_option_ab.py off default raw/ab.jsonl
    ```

    Instance lists are in `results/feeling/*/list.txt`. Use 1 thread and 60 s. Do not run other heavy jobs at the
    same time: load changed timings by about 10% in our runs.

4. **What to report.**
    - The exact flowpaths commit, HiGHS and Gurobi versions, threads, time limit, number of parallel jobs.
    - Solved counts per model and solver, as "A → B" with the instances gained and lost (+/−).
    - Speed-up as the shifted geometric mean of the times (shift 1 s, unsolved counted as the time limit), also on
      the subset where the slower arm took ≥ 1 s.
    - Objective differences between the arms and across solvers, and the number of invalid solutions
      (`is_valid_solution()` and an independent check). Every difference must be explained (HiGHS kLS
      approximation, a time-out) or treated as a bug.
    - Whether the evidence is on held-out data. Most research-branch numbers above are on development data only;
      timing noise is about ±5–10%.

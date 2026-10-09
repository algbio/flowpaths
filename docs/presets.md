# Presets by data type

The models of flowpaths have many options, and their best values depend on the data: how noisy the weights are, where
the subpath constraints come from, how many paths to expect. A **preset** collects the settings that worked best on one
type of data in our measurements, so that you do not have to find them again:

| preset | data | model (other models) | number of paths | pre-processing | post-processing |
|---|---|---|---|---|---|
| [`long_read_intron_graphs`](#long-read-intron-graphs) | per-gene intron graphs from long reads (IsoQuant type), read paths as subpath constraints | `kLeastAbsErrors` (`kMinPathError`) | `NumPathsOptimization`, δ = 0.3 | read paths with ≥ 0.1% of the gene's reads; remove intron vertices < 1% of an adjacent intron | (`kMinPathError`: drop paths < 1% of the total weight) |
| [`viral_contig_graphs`](#viral-contig-graphs) | viral contig variation graphs, contigs as subpath constraints | `kLeastAbsErrors` (`kMinPathError`) | `NumPathsOptimization`, δ = 0.3 | drop the contigs that alone force an extra path (`subpath_constraints_drop_critical`) | drop paths < 5% of the total weight (`kLeastAbsErrors` only) |
| [`noisy_rnaseq_flows`](#noisy-rna-seq-flows) | edge weights that are not a flow (e.g. simulated RNA-seq with errors), no constraints | `kLeastAbsErrors` (`kLeastSquares`, `kMinPathError`) | `NumPathsOptimization`, δ = 0.3 (`kMinPathError`: k = width) | – | – |
| [`exact_flows`](#exact-flows) | flows (conservation holds), with or without subpath constraints | `MinFlowDecomp` | minimum | – | – |

All presets use the [auto mode](solver-options-optimizations.md) (`optimization_options={"mode": "auto"}`).

!!! info "Presets are opt-in, inspectable and versioned"

    - A preset never changes the defaults of the library: the classes behave as before unless you pass the preset's
      arguments to them.
    - A preset is plain data (a `Preset` dataclass of dicts and lists): print it, change any field, or save it with
      your results (`preset.as_dict()`).
    - Each preset has a `version` (the date of the evidence it rests on) and an `evidence` field. **The presets
      reflect the current evidence and may be updated when better settings are found.** If you need fixed settings
      (e.g. for a paper), save `preset.as_dict()` with your results, or copy its values into your code.

## Using a preset

There are two ways. **(a) Pass its keyword arguments to the classes yourself:**

``` python
import flowpaths as fp

preset = fp.presets.get("long_read_intron_graphs")
print(preset)  # model, keyword arguments, steps, hints, evidence, version

G = fp.utils.read_intron_graph("path/to/gene_dir")
H, constraints, report = preset.preprocess(G)          # the pre-processing steps
model = fp.NumPathsOptimization(
    model_type=preset.model_class,                      # fp.kLeastAbsErrors
    G=H,
    flow_attr="flow",
    subpath_constraints=constraints,
    solver_options={"threads": 1, "time_limit": 20},
    time_limit=20,
    **preset.npo_kwargs,                                # stop_on_delta_rel=0.3
    **preset.model_kwargs,                              # flow_attr_origin="node", weight_type=int, auto mode
)
model.solve()
sol = model.get_solution(remove_empty_paths=True)
paths, weights = preset.postprocess(sol["paths"], sol["weights"])  # the post-processing steps
```

**(b) Run the whole pipeline** (pre-processing → model or `NumPathsOptimization` → post-processing) with one call:

``` python
result = fp.presets.run("long_read_intron_graphs", G, solver_options={"threads": 1}, time_limit=20)
if result["solved"]:
    print(result["paths"], result["weights"])
```

`run()` returns a dict with `paths` and `weights` (after the post-processing), `paths_raw` / `weights_raw` (before
it), `solved`, the solved `model`, the pre-processed `graph` and `subpath_constraints`, a report per pre-processing step
and the preset used (`preset`). `time_limit` is the limit of `NumPathsOptimization` for the whole loop and the default
`time_limit` of each model. Further keyword arguments override the model's (e.g. `weight_type=int`), and `k=...` solves
the model for that number of paths instead of optimizing it.

**Other models and overrides.** `fp.presets.get(name, "kMinPathError")` gives the preset for another model it supports
(`preset.models` lists them); this changes only what the evidence says should change (e.g. the post-processing). Any
field can be changed on the returned copy:

``` python
preset = fp.presets.get("long_read_intron_graphs", "kMinPathError")
preset.npo_kwargs["stop_on_delta_rel"] = 0.1          # keep more minor paths
preset.preprocessing[0][1]["min_relative_support"] = 0.005
result = preset.run(G, solver_options={"external_solver": "gurobi", "threads": 4})
```

The pre- and post-processing steps are functions of `flowpaths.utils` that you can also call directly (see
[Filters for noisy inputs](#filters-for-noisy-inputs) below).

## Long-read intron graphs

`long_read_intron_graphs` — per-gene node-weighted graphs whose vertices are introns and read start / end positions,
whose weights are read counts, and whose subpath constraints are the read paths, as written by IsoQuant and read with
[`fp.utils.read_intron_graph()`](utils.md) (which also stores the read count of each read path).

- **Model:** `kLeastAbsErrors(flow_attr_origin="node", weight_type=int, optimization_options={"mode": "auto"})` in
  `NumPathsOptimization(stop_on_delta_rel=0.3)`, with all the (filtered) read paths as subpath constraints.
- **Pre-processing:**
    1. `filter_subpath_constraints_by_support(min_relative_support=0.001, min_support=1)`: keep as constraints only the
       read paths with at least 0.1% of the gene's reads. At high depth, a read path seen a few times (a misalignment, a
       noise intron) still forces a path of its own; a relative threshold removes such constraints at every depth.
    2. `junction_ratio_filter(min_ratio=0.01, node_type_attr="type", node_types=["intron"])`: remove the intron vertices
       with less than 1% of the weight of an adjacent intron vertex, and the read paths through them (the "junction
       ratio" filter of transcript assemblers).
- **Variant `kMinPathError`:** the same, and drop the predicted paths with less than 1% of the gene's total predicted
  weight (`filter_paths_by_relative_weight(min_relative_weight=0.01)`): kMinPathError's path weights absorb the errors,
  which leaves light extra paths; kLeastAbsErrors does not need this filter.
- **Use it** for long-read (ONT) intron graphs at any depth. **Do not use it blindly** for other technologies or for
  very low depth: the thresholds were chosen on simulated and spike-in ONT data (R9.4 / R10.4); check them on data with
  a known truth. The junction-ratio step needs the vertex attribute `type` (`"intron"` for intron vertices); change
  `node_type_attr` / `node_types` for other graphs.
- **Evidence** (version 2026-10-08). Settings chosen on one half of a sample of 800 simulated Mouse genes (ONT R10.4,
  IsoQuant 4.1 graphs), evaluated held out by intron-chain F1 (HiGHS, 1 thread, 20 s per gene):

    | set | kLAE, no filter | kLAE preset | kMPE preset (+1% path filter) |
    |---|---|---|---|
    | Mouse R10.4 (held-out half) | 0.557 | 0.757 | 0.738 |
    | Mouse R9.4 | 0.440 | 0.644 | 0.615 |
    | SIRV R10 / R9, full depth | 0.397 / 0.189 | 0.812 / 0.735 | 0.771 / 0.769 |
    | SIRV R10 / R9, downsampled | 0.812 / 0.789 | 0.812 / 0.789 | 0.882 / 0.817 |

  Both filters raise precision and also recall (fewer forced paths), and the models fail less often within the time
  limit (1–6 instead of 18–24 genes per set).

## Viral contig graphs

`viral_contig_graphs` — node-weighted contig variation graphs of a viral quasispecies (node weights = coverage), with
the assembled contigs as subpath constraints (node lists), as in the Huizenga and Bedaux theses.

- **Model:** `kLeastAbsErrors(flow_attr_origin="node", subpath_constraints_drop_critical=True,
  optimization_options={"mode": "auto"})` in `NumPathsOptimization(stop_on_delta_rel=0.3)`.
- **Pre-processing:** the contigs that alone force an extra path are dropped by the model itself
  (`subpath_constraints_drop_critical=True`, see [Subpath constraints](subpath-constraints.md#dropping-the-constraints-that-alone-force-an-extra-path-erroneous-constraints)).
- **Post-processing:** drop the haplotypes with less than 5% of the total weight (kLeastAbsErrors only; the variant
  `kMinPathError` has no filter, since it lowered kMinPathError's accuracy).
- **Use it** when a few misassembled (chimeric) contigs raise the minimum path cover with the contigs above the number
  of haplotypes (a diagnostic: `MinPathCover` with the contigs gives more paths than without them).
- **Do not use it** on noise-free contigs whose path cover already *underestimates* the number of haplotypes
  (haplotypes that differ by a few SNPs): every "critical" contig is then a true one (on Bedaux's noise-free artificial
  graphs the path F1 went from 0.662 to 0.606). Set `subpath_constraints_drop_critical=False` there, or use partially
  used constraints (`subpath_constraints_used`).
- **Hint:** if the node weights are integer read counts, add `weight_type=int` (more auto-mode rules then apply);
  fractional coverages keep the default `float`.
- **Evidence** (version 2026-10-07). On the held-out half of the 86 acyclic HCV / HIV graphs of the Huizenga thesis
  (60 s): solved 19 → 28 (HiGHS) and 20 → 28 (Gurobi), path F1 0.635 → 0.811 and 0.840 → 0.903 (0.818 / 0.927 with the
  5% filter); the graphs whose number of haplotypes equals the cover are unchanged (F1 1.000). δ = 0.3 instead of 0.1:
  36–37 instead of 10–11 of 46 graphs solved, same k and haplotypes. kMinPathError on all 86 graphs: +24 / +20 solved,
  F1 0.522 → 0.804 / 0.750 → 0.864.

## Noisy RNA-seq flows

`noisy_rnaseq_flows` — edge-weighted splice graphs whose weights do not satisfy flow conservation (e.g. RNA-seq
abundances with errors, as in the TCBB 2024 imperfect-flow data), without subpath constraints.

- **Model:** `kLeastAbsErrors(optimization_options={"mode": "auto"})` in `NumPathsOptimization(stop_on_delta_rel=0.3)`.
  Variants: `kLeastSquares` (the same; exact with Gurobi, and with HiGHS through a piecewise-linear approximation),
  `kMinPathError` with `k=None` (the width rule, no `NumPathsOptimization`).
- **Variant `CorrectedMinFlowDecomp`** (fast, never fails): the grid correction of `MinErrorFlow` with an automatic
  unit, then `MinFlowDecomp` (see [grid correction](minimum-error-flow.md#5-grid-correction)). On 990 held-out TCBB 2024
  graphs (width ≥ 2, 60 s, auto mode): path F1 0.583 / 0.587 (HiGHS / Gurobi), 0 failures, mean 1.8 / 1.2 s;
  kLeastAbsErrors with δ = 0.3: 0.566 / 0.577 (10.7 / 1.3 s); kMinPathError with k = width: 0.699 / 0.710; the plain
  correction followed by MinFlowDecomp: 0.383 / 0.410 with 249 / 162 time-outs.
- **Do not use it** for exact flows (use `exact_flows`). On wide graphs where recall matters most, δ = 0.1 keeps more
  minor paths (see [choosing the stopping threshold](numpathsoptimization.md#choosing-the-stopping-threshold)).
- **Evidence** (version 2026-10-07; 105 graphs of the TCBB 2024 data, 15 per width bin, 60 s for the whole loop): δ =
  0.3 instead of 0.1 solved 101 instead of 84 graphs (Gurobi) and 89 instead of 71 (HiGHS), with path precision 0.80
  instead of 0.66, but overall path F1 0.502 instead of 0.529 with Gurobi (recall). On the same sample, kMinPathError with
  k = width had path F1 0.63 / 0.64 (HiGHS / Gurobi).

## Exact flows

`exact_flows` — weights that form a flow (e.g. simulated, or corrected with [MinErrorFlow](minimum-error-flow.md)),
decomposed into the minimum number of paths: `MinFlowDecomp(optimization_options={"mode": "auto"})`, with or without
subpath constraints.

- **Hint:** if the flow values are integers, pass `weight_type=int`: several auto-mode rules of `MinFlowDecomp`
  (greedy and catfish upper bounds, restricted and split weights) need integer weights.
- **Evidence** (version 2026-10-05; 1 thread, 60 s): on 1,317 exact DAGs the auto mode solved 1,279 graphs instead of
  1,258, 1.99× (HiGHS) and 2.61× (Gurobi) faster (shifted geometric mean); with subpath constraints 1,061 instead of
  1,038 of 1,125, 2.03× / 2.69×.

## Filters for noisy inputs

The steps of the presets are general functions of `flowpaths.utils`, for any node- or edge-weighted graph:

- `junction_ratio_filter(G, min_ratio, flow_attr="flow", flow_attr_origin="node", node_type_attr=None, node_types=None, subpath_constraints=None)`:
  remove the nodes (or edges, with `flow_attr_origin="edge"`) whose weight is below `min_ratio` times the largest
  weight of an adjacent node (edge), and the subpath constraints through them; returns the filtered copy and the kept
  constraints.
- `filter_subpath_constraints_by_support(subpath_constraints, support, min_relative_support, min_support=None, total_support=None)`:
  keep the constraints whose support (e.g. read count) is at least `min_relative_support` of the total.
- `filter_paths_by_relative_weight(paths, weights, min_relative_weight, reference="total")`: drop the solution paths
  lighter than a fraction of the total (or the largest, `reference="max"`) weight.

``` python
G = fp.utils.read_intron_graph("path/to/gene_dir")
constraints, counts = fp.utils.filter_subpath_constraints_by_support(
    G.graph["constraints"], G.graph["constraints_read_counts"],
    min_relative_support=0.001, min_support=1, total_support=G.graph["read_count_total"])
H, constraints = fp.utils.junction_ratio_filter(G, min_ratio=0.01, node_type_attr="type", node_types=["intron"],
                                                subpath_constraints=constraints)
```

See also the example [`examples/presets_by_data_type.py`](https://github.com/algbio/flowpaths/blob/main/examples/presets_by_data_type.py).

::: flowpaths.presets
    options:
      members:
        - Preset
        - get
        - names
        - run

::: flowpaths.utils.graphutils.junction_ratio_filter

::: flowpaths.utils.graphutils.filter_subpath_constraints_by_support

::: flowpaths.utils.graphutils.filter_paths_by_relative_weight

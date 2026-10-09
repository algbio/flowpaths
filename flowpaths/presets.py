"""
Presets by data type: recommended settings of the models for some common kinds of input data.

A preset is plain data that you can inspect, copy and override: the name of the model class, the keyword arguments of
the model, the keyword arguments of `NumPathsOptimization` (if the number of paths is chosen by it), and the
pre-/post-processing steps with their parameters. Presets never change the defaults of the library: they are used only
if you ask for them.

``` python
import flowpaths as fp

preset = fp.presets.get("long_read_intron_graphs")
print(preset)                       # everything it sets, its evidence and its version

# (a) Use its keyword arguments with the classes yourself
G = fp.utils.read_intron_graph("path/to/gene_dir")
H, constraints, report = preset.preprocess(G)
model = fp.NumPathsOptimization(model_type=preset.model_class, G=H, flow_attr="flow",
                                subpath_constraints=constraints, **preset.npo_kwargs, **preset.model_kwargs)
model.solve()
sol = model.get_solution(remove_empty_paths=True)
paths, weights = preset.postprocess(sol["paths"], sol["weights"])

# (b) Or run the whole pipeline (preprocess -> model -> postprocess)
result = fp.presets.run("long_read_intron_graphs", G, solver_options={"threads": 1, "time_limit": 20})
print(result["paths"], result["weights"])
```

The presets reflect the evidence available at their `version` date (data sets, measurements, the reference in
`evidence`), and may be updated when better settings are found; pin the values you use (e.g. copy
`preset.as_dict()`) if you need them to stay fixed.
"""

import copy
from dataclasses import dataclass, field, asdict, replace

import flowpaths.utils as utils


# ----------------------------------------------------------------------------------------------- pre / post steps
def _support_step(G, constraints, support, flow_attr, min_relative_support=0.0, min_support=None,
                  total_support="graph"):
    if support is None:
        raise ValueError(
            "the step 'filter_subpath_constraints_by_support' needs the support of each subpath constraint: pass "
            "subpath_constraints_support=..., or a graph read with fp.utils.read_intron_graph() (which stores the "
            "read counts in G.graph['constraints_read_counts'])")
    if total_support == "graph":
        total_support = G.graph.get("read_count_total")
    kept, kept_support = utils.filter_subpath_constraints_by_support(
        constraints, support, min_relative_support=min_relative_support, min_support=min_support,
        total_support=total_support)
    info = {"subpath_constraints_before": len(constraints), "subpath_constraints_after": len(kept)}
    return G, kept, kept_support, info


def _junction_ratio_step(G, constraints, support, flow_attr, min_ratio, flow_attr_origin="node", node_type_attr=None,
                         node_types=None, remove_isolated_nodes=True):
    from flowpaths.utils.graphutils import _subpath_constraint_in_graph
    H, _ = utils.junction_ratio_filter(G, min_ratio, flow_attr=flow_attr, flow_attr_origin=flow_attr_origin,
                                       node_type_attr=node_type_attr, node_types=node_types, subpath_constraints=[],
                                       remove_isolated_nodes=remove_isolated_nodes)
    ctype = "node" if flow_attr_origin == "node" else "edge"
    keep = [i for i, c in enumerate(constraints) if _subpath_constraint_in_graph(H, c, ctype)]
    info = {"removed": len(H.graph["junction_ratio_removed"]), "subpath_constraints_before": len(constraints),
            "subpath_constraints_after": len(keep)}
    return H, [constraints[i] for i in keep], (None if support is None else [support[i] for i in keep]), info


def _path_weight_step(paths, weights, min_relative_weight, reference="total"):
    return utils.filter_paths_by_relative_weight(paths, weights, min_relative_weight=min_relative_weight,
                                                 reference=reference)


#: The pre-processing steps a preset can use, by name: `(G, constraints, support, flow_attr, **params)` ->
#: `(G, constraints, support, info)`. Each wraps the function of `flowpaths.utils` with the same name.
PREPROCESSING_STEPS = {
    "filter_subpath_constraints_by_support": _support_step,
    "junction_ratio_filter": _junction_ratio_step,
}

#: The post-processing steps a preset can use, by name: `(paths, weights, **params)` -> `(paths, weights)`.
POSTPROCESSING_STEPS = {
    "filter_paths_by_relative_weight": _path_weight_step,
}


# ----------------------------------------------------------------------------------------------------- the class
@dataclass
class Preset:
    """
    Recommended settings for one type of data. All fields are plain data (strings, dicts, lists) and can be changed.

    Fields
    ------
    - `name`: the name used by `flowpaths.presets.get()`.
    - `version`: the date (YYYY-MM-DD) of the evidence the settings rest on.
    - `model_type`: the name of the model class, e.g. `"kLeastAbsErrors"` (the class: `model_class`).
    - `model_kwargs`: the keyword arguments for the model (e.g. `optimization_options`, `weight_type`,
      `flow_attr_origin`, subpath-constraint options), to which you add the graph, `flow_attr`, the subpath
      constraints and your `solver_options`.
    - `npo_kwargs`: the keyword arguments for `NumPathsOptimization` (e.g. `stop_on_delta_rel`), or `None` if the model
      is used directly (e.g. `MinFlowDecomp`, or a model with `k=None`, its width rule).
    - `preprocessing`: a list of `[step, params]`, applied in order by `preprocess()`; `step` is the name of a function
      of `flowpaths.utils` (see `PREPROCESSING_STEPS`).
    - `postprocessing`: the same for the paths and weights of the solution (see `POSTPROCESSING_STEPS`).
    - `variants`: for other model classes this preset supports, the fields that change, e.g.
      `{"kMinPathError": {"postprocessing": [...]}}`; see `with_model()`.
    - `summary`, `use_when`, `do_not_use_when`, `hints`, `evidence`: documentation.
    """

    name: str
    version: str
    model_type: str
    model_kwargs: dict = field(default_factory=dict)
    npo_kwargs: dict = None
    preprocessing: list = field(default_factory=list)
    postprocessing: list = field(default_factory=list)
    variants: dict = field(default_factory=dict)
    summary: str = ""
    use_when: str = ""
    do_not_use_when: str = ""
    hints: list = field(default_factory=list)
    evidence: str = ""

    @property
    def model_class(self):
        """The model class named by `model_type`, e.g. `flowpaths.kLeastAbsErrors`."""
        import flowpaths
        if not hasattr(flowpaths, self.model_type):
            raise ValueError(f"unknown model class flowpaths.{self.model_type}")
        return getattr(flowpaths, self.model_type)

    @property
    def models(self) -> list:
        """The model classes this preset supports (`model_type` first, then the `variants`)."""
        return [self.model_type] + [m for m in self.variants if m != self.model_type]

    def with_model(self, model_type: str) -> "Preset":
        """
        A copy of the preset for another supported model class (one of `models`): the fields of
        `variants[model_type]` replace those of the preset (`model_kwargs` is updated key by key). The copy has no
        variants; to switch again, start from `flowpaths.presets.get(name, model_type)`.
        """
        if model_type == self.model_type:
            return copy.deepcopy(self)
        if model_type not in self.variants:
            raise ValueError(f"preset '{self.name}' has no variant for {model_type}; supported: {self.models}")
        changes = copy.deepcopy(self.variants[model_type])
        base = copy.deepcopy(self)
        if "model_kwargs" in changes:
            base.model_kwargs.update(changes.pop("model_kwargs"))
        return replace(base, model_type=model_type, variants={}, **changes)

    def as_dict(self) -> dict:
        """The preset as a plain dict (a deep copy), e.g. to save it with the results."""
        d = asdict(self)
        mk = d.get("model_kwargs", {})
        if isinstance(mk.get("weight_type"), type):
            mk["weight_type"] = mk["weight_type"].__name__
        return d

    def __str__(self):
        lines = [f"Preset '{self.name}' (version {self.version})", f"  {self.summary}",
                 f"  model: {self.model_type}  (other models: {self.models[1:] or 'none'})",
                 f"  model_kwargs: {self.model_kwargs}", f"  npo_kwargs: {self.npo_kwargs}",
                 f"  preprocessing: {self.preprocessing}", f"  postprocessing: {self.postprocessing}"]
        lines += [f"  hint: {h}" for h in self.hints]
        lines.append(f"  evidence: {self.evidence}")
        return "\n".join(lines)

    # ------------------------------------------------------------------------------------------ the pipeline parts
    def preprocess(self, G, subpath_constraints: list = None, subpath_constraints_support: list = None,
                   flow_attr: str = "flow"):
        """
        Apply the pre-processing steps.

        Parameters
        ----------
        - `G`: the graph (not modified).
        - `subpath_constraints`: default `G.graph["constraints"]` (as set by `read_intron_graph()`), or none.
        - `subpath_constraints_support`: the support of each constraint (for `filter_subpath_constraints_by_support`);
          default `G.graph["constraints_read_counts"]` when the constraints are taken from the graph.
        - `flow_attr`: the weight attribute.

        Returns
        -------
        `(H, constraints, report)`: the graph to decompose, its subpath constraints, and one dict per step.
        """
        if subpath_constraints is None:
            subpath_constraints = list(G.graph.get("constraints", []))
            if subpath_constraints_support is None:
                subpath_constraints_support = G.graph.get("constraints_read_counts")
        elif subpath_constraints_support is None and subpath_constraints is G.graph.get("constraints"):
            subpath_constraints_support = G.graph.get("constraints_read_counts")
        H, cons, support = G, list(subpath_constraints), subpath_constraints_support
        if support is not None and len(support) != len(cons):
            raise ValueError("subpath_constraints_support must be aligned with subpath_constraints")
        report = []
        for step, params in self.preprocessing:
            if step not in PREPROCESSING_STEPS:
                raise ValueError(f"unknown pre-processing step '{step}'; known: {sorted(PREPROCESSING_STEPS)}")
            H, cons, support, info = PREPROCESSING_STEPS[step](H, cons, support, flow_attr, **params)
            report.append({"step": step, **info})
        return H, cons, report

    def postprocess(self, paths: list, weights: list):
        """Apply the post-processing steps to the paths and weights of a solution; returns `(paths, weights)`."""
        for step, params in self.postprocessing:
            if step not in POSTPROCESSING_STEPS:
                raise ValueError(f"unknown post-processing step '{step}'; known: {sorted(POSTPROCESSING_STEPS)}")
            paths, weights = POSTPROCESSING_STEPS[step](paths, weights, **params)
        return paths, weights

    def make_model(self, G, flow_attr: str = "flow", subpath_constraints: list = None, k: int = None,
                   solver_options: dict = None, time_limit: float = None, **model_kwargs):
        """
        The model of the preset for `G` (no pre-processing): `NumPathsOptimization(model_class, **npo_kwargs, ...)` if
        `npo_kwargs` is set and `k` is not given, otherwise `model_class(G, flow_attr, k=k, ...)` (`k` only if the
        model takes it). `model_kwargs` override those of the preset; `solver_options` are added to the model's;
        `time_limit` (seconds) is the time limit of `NumPathsOptimization` for the whole loop and the default
        `solver_options["time_limit"]` of each model.
        """
        cls = self.model_class
        kwargs = copy.deepcopy(self.model_kwargs)
        kwargs.update(model_kwargs)
        so = dict(kwargs.get("solver_options") or {})
        so.update(solver_options or {})
        if time_limit is not None:
            so.setdefault("time_limit", time_limit)
        kwargs["solver_options"] = so
        if subpath_constraints is not None:
            kwargs["subpath_constraints"] = subpath_constraints
        if self.npo_kwargs is not None and k is None:
            import flowpaths
            npo = dict(self.npo_kwargs)
            if time_limit is not None:
                npo["time_limit"] = time_limit
            elif "time_limit" in so:
                npo.setdefault("time_limit", so["time_limit"])
            return flowpaths.NumPathsOptimization(model_type=cls, G=G, flow_attr=flow_attr, **npo, **kwargs)
        import inspect
        if "k" in inspect.signature(cls.__init__).parameters:
            kwargs["k"] = k
        elif k is not None:
            raise ValueError(f"{self.model_type} does not take k")
        return cls(G, flow_attr=flow_attr, **kwargs)

    def run(self, G, flow_attr: str = "flow", subpath_constraints: list = None,
            subpath_constraints_support: list = None, k: int = None, solver_options: dict = None,
            time_limit: float = None, **model_kwargs) -> dict:
        """
        The whole pipeline: `preprocess()`, `make_model()` and `solve()`, then `postprocess()` of the solution.

        Returns
        -------
        A dict with `paths` and `weights` (after the post-processing; `None` if the model is not solved),
        `paths_raw` / `weights_raw` (before it, empty paths removed), `solved`, `model` (the solved
        model or `NumPathsOptimization`), `graph` and `subpath_constraints` (the pre-processed input),
        `preprocessing` (one report per step) and `preset` (`as_dict()`).
        """
        H, cons, report = self.preprocess(G, subpath_constraints=subpath_constraints,
                                          subpath_constraints_support=subpath_constraints_support, flow_attr=flow_attr)
        model = self.make_model(H, flow_attr=flow_attr, subpath_constraints=cons, k=k, solver_options=solver_options,
                                time_limit=time_limit, **model_kwargs)
        model.solve()
        out = {"solved": bool(model.is_solved()), "model": model, "graph": H, "subpath_constraints": cons,
               "preprocessing": report, "preset": self.as_dict(), "paths": None, "weights": None,
               "paths_raw": None, "weights_raw": None}
        if out["solved"]:
            try:
                sol = model.get_solution(remove_empty_paths=True)
            except TypeError:
                sol = model.get_solution()
            paths, weights = list(sol["paths"]), list(sol["weights"])
            keep = [i for i, w in enumerate(weights) if w > 0 and len(paths[i]) > 0]
            paths, weights = [paths[i] for i in keep], [weights[i] for i in keep]
            out["paths_raw"], out["weights_raw"] = paths, weights
            out["paths"], out["weights"] = self.postprocess(paths, weights)
        return out


# ------------------------------------------------------------------------------------------------------ presets
_AUTO = {"mode": "auto"}


def _long_read_intron_graphs() -> Preset:
    return Preset(
        name="long_read_intron_graphs",
        version="2026-10-08",
        model_type="kLeastAbsErrors",
        model_kwargs={"flow_attr_origin": "node", "weight_type": int, "optimization_options": dict(_AUTO)},
        npo_kwargs={"stop_on_delta_rel": 0.3},
        preprocessing=[
            ["filter_subpath_constraints_by_support", {"min_relative_support": 0.001, "min_support": 1}],
            ["junction_ratio_filter", {"min_ratio": 0.01, "node_type_attr": "type", "node_types": ["intron"]}],
        ],
        postprocessing=[],
        variants={
            "kMinPathError": {"postprocessing": [
                ["filter_paths_by_relative_weight", {"min_relative_weight": 0.01, "reference": "total"}]]},
        },
        summary=("Node-weighted intron graphs of one gene from long reads (IsoQuant type, read with "
                 "fp.utils.read_intron_graph), with the read paths as subpath constraints: drop the read paths with "
                 "< 0.1% of the gene's reads, remove the intron vertices with < 1% of the weight of an adjacent "
                 "intron vertex, then kLeastAbsErrors with NumPathsOptimization(stop_on_delta_rel=0.3), auto mode, "
                 "integer weights. Variant kMinPathError: the same, plus dropping the paths with < 1% of the "
                 "gene's total predicted weight."),
        use_when=("Per-gene intron graphs whose node weights are read counts and whose subpath constraints are the "
                  "read paths (vertices.tsv / edges.tsv / read_subpaths.tsv, as written by IsoQuant), at any depth."),
        do_not_use_when=("The thresholds were chosen on simulated and spike-in ONT data (R9 / R10); for other "
                         "technologies or very low depth check them on data with a known truth. The junction-ratio "
                         "rule needs the node attribute 'type' == 'intron' (change node_type_attr / node_types "
                         "otherwise). Not for viral contig graphs: there the noisy constraints are not light "
                         "(use 'viral_contig_graphs')."),
        hints=["Pass solver_options (threads, time_limit) per gene; 20 s per gene with 1 thread was enough for "
               "98-99% of the Mouse genes.",
               "For kMinPathError use fp.presets.get('long_read_intron_graphs', 'kMinPathError'): its weights "
               "absorb errors, hence the path filter; kLeastAbsErrors does not need it."],
        evidence=("flowpaths-paper notes/34, notes/35 (step 3: held-out protocol, rules chosen on half A of 800 "
                  "simulated Mouse ONT R10.4 genes, IsoQuant 4.1 graphs), notes/24 (fixed settings of the final "
                  "experiments, approved 2026-10-08). Intron-chain F1, HiGHS, 20 s, held out: kLAE + both rules "
                  "Mouse R10 half B 0.757 (no rule 0.557), Mouse R9 0.644 (0.440), SIRV R10 / R9 full depth "
                  "0.812 / 0.735 (0.397 / 0.189), downsampled SIRV unchanged (0.812 / 0.789); kMPE + both rules "
                  "+ 1% path filter 0.738 / 0.615 / 0.771 / 0.769 (SIRV downsampled 0.882 / 0.817). Failures "
                  "(time-outs) 1-6 instead of 18-24 per set."),
    )


def _viral_contig_graphs() -> Preset:
    return Preset(
        name="viral_contig_graphs",
        version="2026-10-07",
        model_type="kLeastAbsErrors",
        model_kwargs={"flow_attr_origin": "node", "subpath_constraints_drop_critical": True,
                      "optimization_options": dict(_AUTO)},
        npo_kwargs={"stop_on_delta_rel": 0.3},
        preprocessing=[],
        postprocessing=[["filter_paths_by_relative_weight", {"min_relative_weight": 0.05, "reference": "total"}]],
        variants={"kMinPathError": {"postprocessing": []}},
        summary=("Viral contig variation graphs (node weights = coverage, contigs as subpath constraints, "
                 "Huizenga / Bedaux type): drop the contigs that alone force an extra path "
                 "(subpath_constraints_drop_critical), kLeastAbsErrors with NumPathsOptimization(stop_on_delta_rel"
                 "=0.3), auto mode, then drop the haplotypes with < 5% of the total weight. Variant kMinPathError: "
                 "no path filter."),
        use_when=("Contigs from an assembler on a viral quasispecies graph, where a few misassembled (chimeric) "
                  "contigs raise the minimum path cover with the contigs above the number of haplotypes (check: "
                  "MinPathCover with the contigs > without them)."),
        do_not_use_when=("Noise-free contigs on graphs whose path cover already underestimates the number of "
                         "haplotypes (haplotypes differing by a few SNPs): every 'critical' contig is then a true one "
                         "(Bedaux's noise-free artificial graphs: path F1 0.662 -> 0.606). Then set "
                         "subpath_constraints_drop_critical=False, or use partially used constraints "
                         "(subpath_constraints_used)."),
        hints=["If the node weights are integer read counts, add weight_type=int (more auto-mode rules apply, e.g. "
               "the given-weights safety with Gurobi); fractional coverages keep the default float.",
               "For a fixed k, use k = the MinPathCover with the contigs and subpath_constraints_drop_critical=True "
               "(on these graphs NumPathsOptimization with delta 0.3 stops at that k)."],
        evidence=("flowpaths-paper notes/38 (part A: delta 0.3; part B: rules chosen on half A of the 86 acyclic "
                  "HCV / HIV graphs of the Huizenga thesis, held out on half B and Bedaux's 120 artificial graphs), "
                  "notes/36, notes/40. Held-out half B, kLAE, 60 s: solved 19 -> 28 (HiGHS) / 20 -> 28 (Gurobi), path "
                  "F1 0.635 -> 0.811 / 0.840 -> 0.903, with the 5% path filter 0.818 / 0.927; graphs with k = h "
                  "unchanged (F1 1.000). Delta 0.3 vs 0.1 (Huizenga graphs): 10-11 -> 36-37 of 46 solved, same k "
                  "and haplotypes. kMPE (all 86): solved +24 / +20, F1 0.522 -> 0.804 / 0.750 -> 0.864; the 5% filter "
                  "lowers kMPE's F1, hence no filter in the variant."),
    )


def _noisy_rnaseq_flows() -> Preset:
    return Preset(
        name="noisy_rnaseq_flows",
        version="2026-10-07",
        model_type="kLeastAbsErrors",
        model_kwargs={"optimization_options": dict(_AUTO)},
        npo_kwargs={"stop_on_delta_rel": 0.3},
        preprocessing=[],
        postprocessing=[],
        variants={"kLeastSquares": {}, "kMinPathError": {"npo_kwargs": None},
                  "CorrectedMinFlowDecomp": {"npo_kwargs": None,
                                             "model_kwargs": {"error_norm": "l1", "grid_unit": "auto"}}},
        summary=("Edge-weighted splice graphs whose weights do not form a flow (simulated RNA-seq with errors, "
                 "TCBB 2024 type), without subpath constraints: kLeastAbsErrors (or kLeastSquares) with "
                 "NumPathsOptimization(stop_on_delta_rel=0.3), auto mode. Variant kMinPathError: k = None (the "
                 "width rule), no NumPathsOptimization."),
        use_when="Inexact (noisy) edge weights, unknown number of paths, precision matters at least as much as recall.",
        do_not_use_when=("Exact flows (use 'exact_flows'). On wide graphs where recall matters most, "
                         "stop_on_delta_rel=0.1 keeps more minor paths (path F1 -0.027 overall with 0.3, Gurobi). "
                         "kLeastSquares is exact with Gurobi; with HiGHS it uses a piecewise-linear approximation "
                         "(slower)."),
        hints=["Pass weight_type=int if the weights are read counts and you want integer path weights.",
               "Fast alternative: fp.presets.get('noisy_rnaseq_flows', 'CorrectedMinFlowDecomp') (grid correction "
               "with an automatic unit, then MinFlowDecomp): never fails, ~10x faster with HiGHS, path F1 about that "
               "of kLeastAbsErrors with NumPathsOptimization, below kMinPathError (flowpaths-paper notes/44)."],
        evidence=("flowpaths-paper notes/38 part A (105 graphs of the TCBB 2024 imperfect-flow data, 15 per width "
                  "bin, 60 s for the whole loop): delta 0.1 -> 0.3 kLAE solved 84 -> 101 (Gurobi) / 71 -> 89 "
                  "(HiGHS), path precision 0.66 -> 0.80, F1 on the graphs both solve 0.604 -> 0.617 / 0.629 -> "
                  "0.670, overall F1 0.529 -> 0.502 (Gurobi, recall loss) / 0.446 -> 0.453; kLS solved 64 -> 86, F1 "
                  "0.465 -> 0.496. On the same sample (notes/31) kMPE with k = width had path F1 0.627 / 0.642 "
                  "(HiGHS / Gurobi) vs kLAE NPO (delta 0.1) 0.537 / 0.608."),
    )


def _exact_flows() -> Preset:
    return Preset(
        name="exact_flows",
        version="2026-10-05",
        model_type="MinFlowDecomp",
        model_kwargs={"optimization_options": dict(_AUTO)},
        npo_kwargs=None,
        preprocessing=[],
        postprocessing=[],
        variants={},
        summary=("Exact flows (flow conservation holds), minimum number of paths: MinFlowDecomp in auto mode, "
                 "with or without subpath constraints."),
        use_when="The weights form a flow (e.g. simulated, or corrected with MinErrorFlow).",
        do_not_use_when=("The weights are noisy (MinFlowDecomp is then infeasible or needs many paths): use an "
                         "error model ('noisy_rnaseq_flows'), or correct the flow first with MinErrorFlow."),
        hints=["If the flow values are integers, pass weight_type=int: several auto-mode rules of MinFlowDecomp "
               "(greedy / catfish upper bounds, restricted and split weights) need integer weights."],
        evidence=("flowpaths-paper notes/10 (auto rules), notes/26 (provisional benchmark, 1 thread, 60 s): MFD on "
                  "1,317 exact DAGs solved 1,258 (baseline) -> 1,279 (auto, HiGHS), 1.99x (HiGHS) / 2.61x (Gurobi) "
                  "shifted geometric mean; MFD + subpath constraints 1,038 -> 1,061, 2.03x / 2.69x."),
    )


_PRESETS = {
    "long_read_intron_graphs": _long_read_intron_graphs,
    "viral_contig_graphs": _viral_contig_graphs,
    "noisy_rnaseq_flows": _noisy_rnaseq_flows,
    "exact_flows": _exact_flows,
}


def names() -> list:
    """The names of the presets."""
    return list(_PRESETS)


def get(name: str, model_type: str = None) -> Preset:
    """
    A fresh copy of the preset `name` (changing it does not change the preset), for its default model class or, with
    `model_type`, for another one it supports (e.g. `get("long_read_intron_graphs", "kMinPathError")`).
    """
    if name not in _PRESETS:
        raise ValueError(f"unknown preset '{name}'; available: {names()}")
    preset = _PRESETS[name]()
    return preset if model_type is None else preset.with_model(model_type)


def run(preset, G, flow_attr: str = "flow", **kwargs) -> dict:
    """
    Run the pipeline of a preset (a `Preset`, or a name for `get()`) on `G`: pre-processing, the model (or
    `NumPathsOptimization`), the post-processing. `flow_attr` is the node (or edge) attribute with the weights
    (default `"flow"`). The keyword arguments are those of `Preset.run()`
    (`subpath_constraints`, `subpath_constraints_support`, `k`, `solver_options`, `time_limit`, and overrides of the
    model's keyword arguments).
    """
    if isinstance(preset, str):
        preset = get(preset)
    return preset.run(G, flow_attr=flow_attr, **kwargs)

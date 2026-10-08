"""Presets by data type (docs: presets.md): the recommended settings for some common kinds of data, as plain data.

1. A long-read intron graph (IsoQuant format, SIRV spike-in, ONT R10, full depth): the preset's pre-processing, then
   the model, used (a) by passing the preset's keyword arguments to the classes and (b) with fp.presets.run().
2. A viral contig graph with a chimeric contig (preset viral_contig_graphs).
3. Noisy edge weights (preset noisy_rnaseq_flows), and an exact flow (preset exact_flows).
"""
from pathlib import Path

import networkx as nx

import flowpaths as fp

GENE_DIR = Path(__file__).resolve().parents[1] / "tests" / "data" / "intron_graph_presets" / "R10full_SIRV1.1.SIRV1"
SOLVER_OPTIONS = {"threads": 1}  # add "external_solver": "gurobi" to use Gurobi


def intron_graph_example():
    preset = fp.presets.get("long_read_intron_graphs")
    print(preset, "\n")

    G = fp.utils.read_intron_graph(GENE_DIR)
    print(f"{G.graph['id']}: {G.number_of_nodes()} vertices, {len(G.graph['constraints'])} read paths, "
          f"{G.graph['read_count_total']} reads")

    # (a) The preset's keyword arguments, passed to the classes
    H, constraints, report = preset.preprocess(G)
    for step in report:
        print("  pre-processing:", step)
    model = fp.NumPathsOptimization(model_type=preset.model_class, G=H, flow_attr="flow",
                                    subpath_constraints=constraints, solver_options=SOLVER_OPTIONS, time_limit=60,
                                    **preset.npo_kwargs, **preset.model_kwargs)
    model.solve()
    if model.is_solved():
        sol = model.get_solution(remove_empty_paths=True)
        paths, weights = preset.postprocess(sol["paths"], sol["weights"])
        print(f"  (a) {preset.model_type}: {len(paths)} transcripts, weights {weights}")

    # (b) The whole pipeline in one call, here for the kMinPathError variant (which adds a path-weight filter)
    preset_mpe = fp.presets.get("long_read_intron_graphs", "kMinPathError")
    result = fp.presets.run(preset_mpe, G, solver_options=SOLVER_OPTIONS, time_limit=60)
    if result["solved"]:
        print(f"  (b) {preset_mpe.model_type}: {len(result['paths_raw'])} paths, {len(result['paths'])} after "
              f"dropping those < 1% of the total weight; weights {result['weights']}")


def viral_contig_graph_example():
    # Two haplotypes a-x1-b-y1-c (weight 20) and a-x2-b-y2-c (weight 10); the contig x1-b-y2 is chimeric, and with it
    # the minimum path cover with the contigs needs 3 paths. The preset drops it (subpath_constraints_drop_critical).
    G = nx.DiGraph([("a", "x1"), ("a", "x2"), ("x1", "b"), ("x2", "b"), ("b", "y1"), ("b", "y2"), ("y1", "c"),
                    ("y2", "c")])
    for v, f in {"a": 30, "x1": 20, "x2": 10, "b": 30, "y1": 20, "y2": 10, "c": 30}.items():
        G.nodes[v]["flow"] = f
    contigs = [["a", "x1", "b", "y1"], ["a", "x2", "b", "y2"], ["x1", "b", "y2"]]
    result = fp.presets.run("viral_contig_graphs", G, subpath_constraints=contigs, solver_options=SOLVER_OPTIONS)
    if result["solved"]:
        print("viral_contig_graphs:", result["paths"], result["weights"])


def edge_weight_examples():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 6), ("s", "b", 7), ("a", "b", 2), ("a", "c", 5), ("b", "c", 9), ("c", "d", 6),
                    ("c", "t", 8), ("d", "t", 6)]:
        G.add_edge(u, v, flow=f)
    result = fp.presets.run("noisy_rnaseq_flows", G, solver_options=SOLVER_OPTIONS)
    if result["solved"]:
        print("noisy_rnaseq_flows:", result["paths"], result["weights"])

    G.edges["a", "c"]["flow"] = 4
    G.edges["c", "t"]["flow"] = 7
    result = fp.presets.run("exact_flows", G, solver_options=SOLVER_OPTIONS, weight_type=int)
    if result["solved"]:
        print("exact_flows:", result["paths"], result["weights"])


def main():
    intron_graph_example()
    viral_contig_graph_example()
    edge_weight_examples()


if __name__ == "__main__":
    main()

Flowpaths implements various helper functions on graphs. They can be accessed with the prefix `flowpaths.utils.`

| Function | What it does |
|---|---|
| `draw` | Draws a graph and a solution (paths and weights), with graphviz or as a Sankey diagram; see below. |
| `read_intron_graph`, `read_intron_graphs` | Read one (all) node-weighted intron graphs of long-read transcript data from a folder in the TSV format of `vertices.tsv`, `edges.tsv` and, optionally, `read_subpaths.tsv` (the read paths, as subpath constraints) and `paths.tsv` (ground-truth transcripts). |
| `junction_ratio_filter`, `filter_subpath_constraints_by_support`, `filter_paths_by_relative_weight` | Filters for noisy inputs and outputs; see [below](#filters-for-noisy-inputs). |
| `critical_subpath_constraints` | The subpath constraints that alone force an extra path; see [below](#critical-subpath-constraints). |
| `check_flow_conservation` | Whether the edge values are a flow (conserved at every node that is not a source or a sink). |
| `max_bottleneck_path` | The source-to-sink path whose smallest edge value is largest (the step of the greedy decomposition). |
| `min_cost_flow` | A minimum-cost flow with lower bounds and capacities on the edges (networkx network simplex). |
| `auto_additional_edges_lambda` | The default penalty of the [additional edges](additional-edges-penalty.md) of `kMinPathError`, used when `additional_edges_lambda=None`. |
| `fpid` | The identifier of a graph (`G.graph["id"]` if set), used in the log messages. |
| `configure_logging`, `logger` | The log of flowpaths; see [Logging](#logging). |
| `register_optimization_options` | Registers the `optimization_options` keys of your own model, see [How to add a new model](adding-a-model.md). |

## Graph visualization and drawing

You can create drawing as this one

![An example of the graph drawing](example_drawing.png)

using the following code:

``` python 
import flowpaths as fp
import networkx as nx

# Create a simple graph
graph = nx.DiGraph()
graph.graph["id"] = "simple_graph"
graph.add_edge("s", "a", flow=6)
graph.add_edge("s", "b", flow=7)
graph.add_edge("a", "b", flow=2)
graph.add_edge("a", "c", flow=5)
graph.add_edge("b", "c", flow=9)
graph.add_edge("c", "d", flow=6)
graph.add_edge("c", "t", flow=7)
graph.add_edge("d", "t", flow=6)

# Solve the minimum path error model
mpe_model = fp.kMinPathError(graph, flow_attr="flow", k=3, weight_type=float)
mpe_model.solve()

# Draw the solution
if mpe_model.is_solved():
    solution = mpe_model.get_solution()
    fp.utils.draw(
        G=graph,
        filename="simple_graph.pdf",
        flow_attr="flow",
        paths=solution["paths"],
        weights=solution["weights"],
        draw_options={
        "show_graph_edges": True,
        "show_edge_weights": False,
        "show_path_weights": False,
        "show_path_weight_on_first_edge": True,
        "pathwidth": 2,
    })
```

This produces a file with extension `.pdf` storing the PDF image of the graph.

### Sankey Diagram Visualization

For acyclic graphs (DAGs), you can create interactive Sankey diagrams using plotly. Sankey diagrams are particularly effective for visualizing flow decompositions, as they show:

- Each node in the graph as a labeled box
- Each path as a colored flow whose width represents the path weight

![An example of a Sankey diagram](example_sankey.png)

To create a Sankey diagram, set `"style": "sankey"` in the `draw_options`:

```python
import flowpaths as fp
import networkx as nx

# Create a sample DAG
G = nx.DiGraph()
G.add_edge('s', 'a', flow=10)
G.add_edge('s', 'b', flow=5)
G.add_edge('a', 'c', flow=6)
G.add_edge('a', 'd', flow=4)
G.add_edge('b', 'c', flow=3)
G.add_edge('b', 'd', flow=2)
G.add_edge('c', 't', flow=9)
G.add_edge('d', 't', flow=6)

# Compute minimum flow decomposition
solver = fp.MinFlowDecomp(G, flow_attr='flow')
solver.solve()
solution = solver.get_solution()

# Draw as interactive Sankey diagram
fp.utils.draw(
    G=G,
    filename="flow_sankey.html",  # saves as HTML (interactive)
    flow_attr='flow',
    paths=solution['paths'],
    weights=solution['weights'],
    draw_options={
        "style": "sankey"
    }
)
```

**Features:**

- **Interactive:** Hover over nodes and links to see details, zoom and pan the diagram
- **Jupyter support:** Automatically displays inline when run in Jupyter notebooks
- **Dual output:** Automatically saves both HTML (interactive) and a static image (PDF by default)
- **Automatic coloring:** Each path gets a distinct color; shared edges show blended colors
- **Graph identification:** Uses the graph's ID as the diagram title if available

**Requirements:**

- **plotly:** Installed automatically with flowpaths
- **kaleido:** Installed automatically with flowpaths for static image export

**File formats:**

The function automatically saves both formats:
- HTML file (interactive): `[basename].html`
- Static image: `[basename].pdf` (or .png, .svg if specified)

```python
# Saves both output.html and output.pdf
fp.utils.draw(G, "output", paths=paths, weights=weights, 
              draw_options={"style": "sankey"})

# Saves both flow.html and flow.png
fp.utils.draw(G, "flow.png", paths=paths, weights=weights,
              draw_options={"style": "sankey"})

# Saves both diagram.html and diagram.svg
fp.utils.draw(G, "diagram.svg", paths=paths, weights=weights,
              draw_options={"style": "sankey"})
```

**Note:** Sankey diagrams require the graph to be acyclic (DAG). If the graph contains cycles, use the traditional graphviz rendering (`"style": "default"` or `"style": "points"`).

See [examples/sankey_demo.py](https://github.com/algbio/flowpaths/blob/main/examples/sankey_demo.py) and [examples/sankey_demo.ipynb](https://github.com/algbio/flowpaths/blob/main/examples/sankey_demo.ipynb) for complete examples.

## Filters for noisy inputs

`junction_ratio_filter` (remove the nodes / edges much lighter than an adjacent one, and the subpath constraints through
them), `filter_subpath_constraints_by_support` (keep the constraints with enough support, relative to the total) and
`filter_paths_by_relative_weight` (drop light solution paths) are the pre- and post-processing steps of the
[presets by data type](presets.md); their documentation is in the module `flowpaths.utils.graphutils` below and on
the presets page. `read_intron_graph` stores the read count of each read path (`G.graph["constraints_read_counts"]`)
and their total (`G.graph["read_count_total"]`) for the support filter.

## Critical subpath constraints

With subpath constraints (for example the contigs of a viral contig variation graph), the number of paths is often
taken as the minimum path cover with the constraints (`MinPathCover`). A misassembled contig that is incompatible with
the true haplotypes forces one more path. `fp.utils.critical_subpath_constraints(G, constraints)` returns the
constraints whose removal lowers that cover (minimum flows and group testing, no ILP):

``` python
res = fp.utils.critical_subpath_constraints(G, contigs, cover_type="node", max_rounds=5)
kept = [c for j, c in enumerate(contigs) if j not in set(res["critical"])]
print(res["k_before"], "->", res["k_after"])
```

This is a diagnostic / pre-processing step, not an exact optimization: dropping a constraint changes the problem. On the
contig variation graphs of the Huizenga MSc thesis whose cover exceeds the number of haplotypes, dropping the critical
contigs before `MinPathCover` + `kLeastAbsErrors` made 16 of 30 such graphs solvable in 60 s with the true haplotypes
(notes/38 of the study workspace).

::: flowpaths.utils.criticalconstraints.critical_subpath_constraints

## Logging

flowpaths exposes a simple logging helper via `fp.utils.configure_logging`. Use it to control verbosity, enable console/file logging, and set file mode.

Basic usage (console logging at INFO level):

```python
import flowpaths as fp

fp.utils.configure_logging(
    level=fp.utils.logging.INFO,
    log_to_console=True,
)
```

Also log to a file (append mode):

```python
fp.utils.configure_logging(
    level=fp.utils.logging.DEBUG,      # default is DEBUG
    log_to_console=True,               # show logs in terminal
    log_file="flowpaths.log",         # write logs to this file
    file_mode="a",                    # "a" append (or "w" overwrite)
)
```

Notes:
- Levels available: `fp.utils.logging.DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`.
- Default level is DEBUG. If you prefer quieter output, use INFO or WARNING.
- Internally, the package logs through its own logger; `configure_logging` sets handlers/formatters accordingly.

API reference:

::: flowpaths.utils.logging.configure_logging

---

::: flowpaths.utils.graphutils
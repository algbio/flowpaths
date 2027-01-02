# Various utils

Flowpaths implements various helper functions on graphs. They can be accessed with the prefix `flowpaths.utils.`

## Graph visualization and drawing

The function [`fp.utils.draw`](#flowpaths.utils.graphutils.draw) draws a graph, and the paths or walks of a solution. There are two kinds of drawings:

- [weighted tube maps](#weighted-tube-maps), in which the width of a path is its weight, with `"style": "tubes"`;
- [Graphviz drawings](#graphviz-drawings), in which every path is a thin line, with `"style": "default"` or `"style": "points"`.

### Weighted tube maps

![A graph with three paths, drawn as tubes](figures/klae-light.svg#only-light){ width="500" }
![A graph with three paths, drawn as tubes](figures/klae-dark.svg#only-dark){ width="500" }

In a weighted tube map, every path is a tube, and the width of the tube is the weight of the path. The tubes of the paths through an edge are on top of each other. If they explain the weight of the edge exactly, then they fill the edge. Otherwise, the error is drawn in red:

- the paths through *(a,c)* have less weight than the edge: the missing part is empty;
- the paths through *(s,a)* have more weight than the edge: the additional part is hatched.

The example above is a solution of [*k*-Least Absolute Errors](k-least-absolute-errors.md). You can draw it with the following code:

``` python
import flowpaths as fp
import networkx as nx

graph = nx.DiGraph()
graph.add_edge("s", "a", flow=3)
graph.add_edge("s", "b", flow=7)
graph.add_edge("a", "b", flow=3)
graph.add_edge("a", "c", flow=4)
graph.add_edge("b", "c", flow=10)
graph.add_edge("c", "d", flow=4)
graph.add_edge("c", "t", flow=8)
graph.add_edge("d", "t", flow=3)

model = fp.kLeastAbsErrors(graph, flow_attr="flow", k=3)
model.solve()
solution = model.get_solution()

fp.utils.draw(
    graph,
    filename="tube_map.svg",
    flow_attr="flow",
    paths=solution["paths"],
    weights=solution["weights"],
    draw_options={"style": "tubes"},
)
```

This works for the solutions of all models:

| To draw | Pass to `draw` |
|---|---|
| a graph without paths | no `paths` and `weights` |
| the walks of a model with cycles | `paths=solution["walks"]` |
| weights on the nodes | `flow_attr_origin="node"` |
| the slacks of a *k*-Minimum Path Error solution | `slacks=solution["slacks"]` |
| the intervals of an Inexact Flow Decomposition | `lowerbound_attr` and `upperbound_attr` |
| the discordant nodes, in red | `discordance_tolerance` |
| constraints, as dark outlines | `subpath_constraints` or `subset_constraints` |
| ignored edges, and additional edges, as dashed lines | `elements_to_ignore` and `additional_edges` |

**Files.** The type of the file is given by its extension. You can use `.svg`, `.pdf` and `.html`. In a `.pdf` file, some characters, such as β, are shown as `?`. The `.html` file is a page in which you can zoom, and highlight single paths. In a Jupyter notebook, you can leave out the file name: the drawing is shown below the cell, if `draw` is in its last line.

**Very different weights.** If some paths have much larger weights than others, then use a logarithmic scale, with `"scale": "log"` in the `draw_options`. In this example, the paths have weights 1000, 30 and 4. The first drawing has the usual scale, and the second one has the logarithmic scale:

![Three paths with weights 1000, 30 and 4. The last two are very thin](figures/scale-linear-light.svg#only-light){ width="45%" style="vertical-align: top" } ![Three paths with weights 1000, 30 and 4. The last two are very thin](figures/scale-linear-dark.svg#only-dark){ width="45%" style="vertical-align: top" } ![The same paths with a logarithmic scale](figures/scale-log-light.svg#only-light){ width="45%" style="vertical-align: top" } ![The same paths with a logarithmic scale](figures/scale-log-dark.svg#only-dark){ width="45%" style="vertical-align: top" }

**Larger graphs.** The next drawing shows a solution of *k*-Minimum Path Error for the intron graph of a gene, with weights on the nodes. The number after the name of a node is its weight. If the names of the nodes are long, they are written vertically.

![An intron graph with eight paths](figures/gene-light.svg#only-light)
![An intron graph with eight paths](figures/gene-dark.svg#only-dark)

All options are described [below](#flowpaths.utils.graphutils.draw). See [examples/tube_maps.py](https://github.com/algbio/flowpaths/blob/main/examples/tube_maps.py) and [examples/tube_maps.ipynb](https://github.com/algbio/flowpaths/blob/main/examples/tube_maps.ipynb) for more examples.

### Graphviz drawings

!!! note "Graphviz"
    These drawings need the program [Graphviz](https://graphviz.org/download/), which is not installed by `pip`.

You can create drawings such as this one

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
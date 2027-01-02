[![PyPI - Version](https://img.shields.io/pypi/v/flowpaths)](https://pypi.org/project/flowpaths/)
[![License - MIT](https://img.shields.io/pypi/l/flowpaths)](https://github.com/algbio/flowpaths/blob/main/LICENSE)
[![GitHub Actions Workflow Status](https://img.shields.io/github/actions/workflow/status/algbio/flowpaths/dx3-tests.yml)](https://github.com/algbio/flowpaths/actions/workflows/dx3-tests.yml)
[![codecov](https://codecov.io/gh/algbio/flowpaths/branch/main/graph/badge.svg)](https://codecov.io/gh/algbio/flowpaths)

# <img src="https://raw.githubusercontent.com/algbio/flowpaths/main/docs/flowpaths-logo.svg" height="30" alt=""> The _flowpaths_ Python Package

This package implements fast solvers for decomposing weighted directed graphs into weighted paths or walks, based on (Mixed) Integer Linear Programming ((M)ILP) formulations. It supports both acyclic graphs (DAGs, decomposed into paths) and general graphs with cycles (decomposed into walks), and makes it easy to create new decomposition models.

<table>
<tr>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/algbio/flowpaths/main/docs/figures/graph-dark.svg"><img src="https://raw.githubusercontent.com/algbio/flowpaths/main/docs/figures/graph-light.svg" alt="A weighted graph"></picture><br><b>A weighted graph.</b> The width of an edge is its weight.</td>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/algbio/flowpaths/main/docs/figures/mfd-dark.svg"><img src="https://raw.githubusercontent.com/algbio/flowpaths/main/docs/figures/mfd-light.svg" alt="The same graph, decomposed into three paths"></picture><br><a href="https://algbio.github.io/flowpaths/minimum-flow-decomposition.html"><b>Minimum Flow Decomposition.</b></a> The fewest paths that explain all weights exactly. The width of a path is its weight.</td>
</tr>
<tr>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/algbio/flowpaths/main/docs/figures/cycle-mfd-dark.svg"><img src="https://raw.githubusercontent.com/algbio/flowpaths/main/docs/figures/cycle-mfd-light.svg" alt="A graph with a cycle, decomposed into two walks"></picture><br><a href="https://algbio.github.io/flowpaths/minimum-flow-decomposition-cycles.html"><b>Graphs with cycles.</b></a> The solutions are walks, which can repeat nodes and edges.</td>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/algbio/flowpaths/main/docs/figures/klae-dark.svg"><img src="https://raw.githubusercontent.com/algbio/flowpaths/main/docs/figures/klae-light.svg" alt="A graph whose weights have errors, and three paths"></picture><br><a href="https://algbio.github.io/flowpaths/k-least-absolute-errors.html"><b>Weights with errors.</b></a> Find <i>k</i> paths with the smallest total error (in red).</td>
</tr>
</table>

To find the right model for your problem, see [Choosing a model](https://algbio.github.io/flowpaths/choosing-a-model.html).

### Installation

```bash
pip install flowpaths
```

### Documentation

The documentation is available at [algbio.github.io/flowpaths/](https://algbio.github.io/flowpaths/).

### Requirements

- Python >= 3.10
- Dependencies installed automatically: networkx, numpy, ortools (the solver CP-SAT), highspy (the solver HiGHS), and graphviz
- Optional: gurobipy (to use the solver Gurobi)

### Basic usage example

For more examples, see the [examples/](https://github.com/algbio/flowpaths/tree/main/examples) folder.

```python
import flowpaths as fp
import networkx as nx

# Create a simple graph
graph = nx.DiGraph()
graph.add_edge("s", "a", flow=2)
graph.add_edge("a", "t", flow=2)
graph.add_edge("s", "b", flow=5)
graph.add_edge("b", "t", flow=5)
# ...

# Create a Minimum Flow Decomposition solver
mfd_solver = fp.MinFlowDecomp(graph, flow_attr="flow") 

mfd_solver.solve() # We solve it

if mfd_solver.is_solved(): # We get the solution
    print(mfd_solver.get_solution())
    # {'paths': [['s', 'b', 't'], ['s', 'a', 't']], 'weights': [5, 2]}
```

For graphs with cycles, use the cyclic variants which return walks rather than simple paths:

```python
import flowpaths as fp
import networkx as nx

G = nx.DiGraph()
G.add_edge("s", "a", flow=1)
G.add_edge("a", "b", flow=2)  # part of a cycle
G.add_edge("b", "a", flow=2)  # part of a cycle
G.add_edge("a", "t", flow=1)

mfd_solver = fp.MinFlowDecompCycles(G, flow_attr="flow")
mfd_solver.solve()
if mfd_solver.is_solved():
    print(mfd_solver.get_solution())
    # {'walks': [['s', 'a', 'b', 'a', 'b', 'a', 't']], 'weights': [1]}
```

### Design principles

1. **Easy to use**: You pass a directed graph (as a [networkx](https://networkx.org) [DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html)), and the solvers return optimal weighted paths (or walks for cyclic models). See the [examples/](https://github.com/algbio/flowpaths/tree/main/examples) folder.
 
2. **It just works**: You do not need to install an (M)ILP solver. This is possible thanks to the fast open source solvers [CP-SAT](https://developers.google.com/optimization/cp/cp_solver) and [HiGHS](https://highs.dev), which get installed once you install this package. Flowpaths [chooses one of them automatically](https://algbio.github.io/flowpaths/solver-options-optimizations.html#11-the-cp-sat-solver-and-the-automatic-choice-of-the-solver), depending on the model and on the weights.
    - If you have a [Gurobi](https://www.gurobi.com/solutions/gurobi-optimizer/) license ([free for academic users](https://www.gurobi.com/features/academic-named-user-license/)), you can install the [gurobipy Python package](https://support.gurobi.com/hc/en-us/articles/360044290292-How-do-I-install-Gurobi-for-Python), and then you can run the Gurobi solver by just passing the entry `"external_solver": "gurobi"` in the `solver_options` dictionary.

3. **Easy to implement other decomposition models**: 
    - For DAGs, use the abstract class `AbstractPathModelDAG`, which encodes a given number of paths. See docs: [Abstract Path Model](https://algbio.github.io/flowpaths/abstract-path-model.html).
    - For general directed graphs with cycles, use `AbstractWalkModelDiGraph`, which encodes a given number of walks. See docs: [Abstract Walk Model](https://algbio.github.io/flowpaths/abstract-walk-model.html).
    
    You can inherit from these classes to add weights and model-specific constraints/objectives. See [a basic example](examples/custom_path_model.py). These abstract classes interface with a wrapper for popular MILP solvers, so you don't need to worry about solver-specific details.

4. **Fast**: Having solvers implemented using `AbstractPathModelDAG` or `AbstractWalkModelDiGraph` means that any optimization to the path-/walk-finding mechanisms benefits **all** solvers that inherit from these classes. In particular, in these abstract classes we implement "safety optimizations" described in [this paper](https://doi.org/10.4230/LIPIcs.ESA.2025.55) (for DAGs) and [this paper](http://arxiv.org/abs/2511.19153) (for general graphs), based on ideas first introduced in [this paper](https://doi.org/10.4230/LIPIcs.SEA.2024.14). These can provide up to **1000x speedups**, depending on the graph instance, while preserving global optimality (under some simple assumptions).

5. **Flexible inputs**: The models support graphs with flows/weights on either edges or nodes, and additional real use-case input features, such as [subpath constraints](https://algbio.github.io/flowpaths/subpath-constraints.html) or [subset constraints](https://algbio.github.io/flowpaths/subset-constraints.html).

### Models currently implemented

Walks are for the versions of the models for graphs with cycles.

- [**Minimum Flow Decomposition**](https://algbio.github.io/flowpaths/minimum-flow-decomposition.html): Given a graph with flow values on its edges (i.e. at every node different from source or sink the flow entering the node is equal to the flow exiting the node), find the minimum number of weighted paths / walks such that, for every edge, the sum of the weights of the paths / walks going through the edge equals the flow value of the edge.

- [**Safe Paths of Minimum Flow Decompositions**](https://algbio.github.io/flowpaths/minimum-flow-decomposition-safe-paths.html): Find all maximal paths that are contained in some path of *every* minimum flow decomposition (only for acyclic graphs).

- [**Inexact Flow Decomposition**](https://algbio.github.io/flowpaths/minimum-inexact-flow-decomposition.html): Given an acyclic graph with an interval on every edge, find the minimum number of weighted paths such that, for every edge, the sum of the weights of the paths going through it is in its interval.

- [**_k_-Least Absolute Errors**](https://algbio.github.io/flowpaths/k-least-absolute-errors.html): Given a graph with weights on its edges, and a number $k$, find $k$ weighted paths / walks such that the sum of the absolute errors of the edges is minimized. 
    - The *error of an edge* is defined as the weight of the edge minus the sum of the weights of the paths / walks going through it.

- [**_k_-Least Squares**](https://algbio.github.io/flowpaths/k-least-squares.html): The same, but minimizing the sum of the squared errors of the edges. 
    - This is solved exactly with CP-SAT (for integer weights) and with Gurobi, and approximately with HiGHS.

- [**Sparse Least-Squares Error**](https://algbio.github.io/flowpaths/sparse-least-squares.html): Given an acyclic graph with weights on its edges, find a small set of weighted paths minimizing the sum of the squared errors of the edges. The number of paths is not fixed in advance. This is solved with a Frank-Wolfe algorithm, without an (M)ILP solver.

- [**_k_-Minimum Path Error**](https://algbio.github.io/flowpaths/k-min-path-error.html): Given a graph with weights on its edges, and a number $k$, find $k$ weighted paths / walks, with associated *slack* values, such that:
    - The absolute error of each edge (defined as in $k$-Least Absolute Errors above) is at most the sum of the slacks of the paths / walks going through the edge, and
    - The sum of path / walk slacks is minimized.

- [**_k_-Minimum Discordant Nodes**](https://algbio.github.io/flowpaths/k-min-discordant-nodes.html): Given a graph with weights on its nodes, and a number $k$, find $k$ weighted paths / walks covering the graph and minimizing the number of *discordant* nodes, i.e. nodes whose weight differs by more than a given tolerance from the sum of the weights of the paths / walks going through it.

- [**Minimum-Paths Minimum Discordant Nodes**](https://algbio.github.io/flowpaths/min-paths-min-discordant-nodes.html): The same, but the number $k$ of paths / walks is also chosen by the model.

- [**Minimum Path Cover**](https://algbio.github.io/flowpaths/minimum-path-cover.html): Given a graph, find a minimum number of paths / walks such that every edge appears in at least one path / walk.

- [**Correcting Weights to a Flow**](https://algbio.github.io/flowpaths/minimum-error-flow.html): Given a graph with weights on its edges, find a flow minimizing the sum of the absolute differences between the flow and the weights. This flow can then be decomposed with Minimum Flow Decomposition.

### Contributing

Contributions are welcome! Please read the [CONTRIBUTING.md](https://github.com/algbio/flowpaths/blob/main/CONTRIBUTING.md) guide for how to set up a dev environment, run tests locally, and build/preview the documentation with [Material for MkDocs](https://squidfunk.github.io/mkdocs-material/).

### License and support

- License: MIT
- Issues: [https://github.com/algbio/flowpaths/issues](https://github.com/algbio/flowpaths/issues)

# Examples of using the _flowpaths_ package

This folder contains example implementations demonstrating the various solvers and features of the flowpaths package.

## Prerequisites

Before running the examples, you need to install the flowpaths package.

### Install from PyPI

```bash
pip install flowpaths
```

### Install from Source (for development)

From the repository root:

```bash
pip install -e .
```

Or for development with all dependencies:

```bash
pip install -e ".[dev]"
```

## Running Examples

All example files can be run from the command line. From the repository root:

```bash
python examples/min_flow_decomp.py
python examples/min_path_error.py
# ... or any other example file
```

**Note:** On some systems (particularly macOS and Linux with multiple Python versions), you may need to use `python3` instead of `python`:

```bash
python3 examples/min_flow_decomp.py
```

This is typically the case when:
- Python 2 is still installed as the default `python` command
- Your system has both Python 2 and Python 3, with `python` pointing to Python 2
- You're on a recent macOS or Linux distribution that doesn't include a `python` command (only `python3`)

To check which Python version is used by the `python` command, run:

```bash
python --version   # or python3 --version
```

All examples also run as part of the test suite: `pytest tests/test_examples.py`.

The problems are explained in the [documentation](https://algbio.github.io/flowpaths/). "With cycles" means general directed graphs, where the solutions are *walks*, which can repeat nodes and edges; all other examples are for directed acyclic graphs (DAGs).

## Flow decomposition

The flow values are exact: the weighted paths must explain them without errors.

- [**min_flow_decomp.py**](min_flow_decomp.py): minimum flow decomposition, the basic example
- [**min_flow_decomp_cycles.py**](min_flow_decomp_cycles.py): with cycles: the minimum number of walks, a given number of walks, and subset constraints
- [**min_flow_decomp_subpaths.py**](min_flow_decomp_subpaths.py): subpath constraints, which must appear in some solution path
- [**min_flow_decomp_safe_paths.py**](min_flow_decomp_safe_paths.py): the safe paths, i.e. the paths that appear in every minimum flow decomposition
- [**min_flow_decomp_automatic.py**](min_flow_decomp_automatic.py): finding the number of paths with `NumPathsOptimization`
- [**inexact_flow_solver.py**](inexact_flow_solver.py): inexact flows, i.e. an interval of allowed values for every edge

## Flow values with errors

### Minimum path error

- [**min_path_error.py**](min_path_error.py): *k*-minimum path error, the basic example
- [**min_path_error_cycles.py**](min_path_error_cycles.py): with cycles
- [**min_path_error_iterative.py**](min_path_error_iterative.py): increasing the number of paths with `NumPathsOptimization`
- [**min_path_error_ignore_edges.py**](min_path_error_ignore_edges.py): ignoring the errors of some edges
- [**min_path_error_extension.py**](min_path_error_extension.py): edge lengths
- [**min_path_error_additional_starts.py**](min_path_error_additional_starts.py): additional start and end nodes, with flow values on the nodes
- [**min_path_error_additional_edges.py**](min_path_error_additional_edges.py): additional edges, which the solution paths may use
- [**kmin_path_error_intron_graphs.py**](kmin_path_error_intron_graphs.py): intron graphs of RNA reads
- [**cycles_percentile.py**](cycles_percentile.py): with cycles: ignoring the edges of smallest flow values

### Least absolute errors and least squares

- [**least_abs_errors.py**](least_abs_errors.py): *k*-least absolute errors, the basic example
- [**least_abs_errors_cycles.py**](least_abs_errors_cycles.py): with cycles
- [**least_abs_errors_cover_every_edge.py**](least_abs_errors_cover_every_edge.py): solution paths that cover every edge
- [**sparse_flow_decomp.py**](sparse_flow_decomp.py): sparse least squares, for large graphs

### Correcting the flow values

- [**min_error_flow.py**](min_error_flow.py): the flow nearest to the given values
- [**min_error_flow_cycles.py**](min_error_flow_cycles.py): with cycles
- [**node_weights_flow_correction.py**](node_weights_flow_correction.py): for values on the nodes

## Flow values on the nodes

- [**node_weights_mfd.py**](node_weights_mfd.py): minimum flow decomposition
- [**node_weights_least_abs_errors.py**](node_weights_least_abs_errors.py): *k*-least absolute errors
- [**internal_node_weights.py**](internal_node_weights.py): several models

## Path covers and related problems

- [**min_path_cover.py**](min_path_cover.py): minimum path cover
- [**min_path_cover_cycles.py**](min_path_cover_cycles.py): with cycles
- [**min_set_cover.py**](min_set_cover.py): minimum set cover
- [**min_gen_set.py**](min_gen_set.py): minimum generating set

## Your own model

- [**custom_path_model.py**](custom_path_model.py): a model built from `AbstractPathModelDAG`
- [**avoid_subpaths.py**](avoid_subpaths.py): another one, a path that avoids given subpaths

## Drawing

- [**tube_maps.py**](tube_maps.py): weighted tube maps of graphs and solutions, as images and HTML pages
- [**tube_maps.ipynb**](tube_maps.ipynb): the same in a Jupyter notebook

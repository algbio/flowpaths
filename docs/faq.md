# Frequently Asked Questions (FAQ)

This page answers common questions about using the flowpaths package, its models, performance, and troubleshooting. For full guides see the model-specific docs linked throughout.

## What problems does flowpaths solve?

Given a graph with weights on its edges or nodes, flowpaths finds weighted paths, or walks if the graph has cycles, that explain these weights:

- exactly: Minimum Flow Decomposition, k-Flow Decomposition, and Safe Paths of Minimum Flow Decompositions;
- within an interval given for every edge: Inexact Flow Decomposition;
- with the smallest error: k-Least Absolute Errors, k-Least Squares, Sparse Least-Squares Error, k-Minimum Path Error, and k-Minimum Discordant Nodes.

It also solves related problems: Minimum Path Cover, Correcting Weights to a Flow, Minimum Generating Set, and Minimum Set Cover.

See “[Models currently implemented](index.md#models-currently-implemented)” on the Home page.

## How do I install it and what Python versions are supported?

- Install with: `pip install flowpaths`.
- Requires Python >= 3.10. All dependencies (networkx, numpy, ortools, highspy, graphviz) are installed automatically.
- To draw graphs as [weighted tube maps](utils.md#weighted-tube-maps), you need nothing else. For the [Graphviz drawings](utils.md#graphviz-drawings), you also need the program [Graphviz](https://graphviz.org/download/).

## Do I need to install a commercial MILP solver?

- No. By default, flowpaths uses two open-source solvers that are installed with it: CP-SAT (OR-Tools) for integer weights, and also for real weights in `kMinPathError`, and HiGHS otherwise. See [the automatic choice of the solver](solver-options-optimizations.md#11-the-cp-sat-solver-and-the-automatic-choice-of-the-solver) for the details.
- If you have Gurobi, install gurobipy and set `solver_options={"external_solver": "gurobi"}` for potential speed-ups. Academic users can obtain a free academic license—see the Gurobi website for details.

## The installation fails because of `ortools`. What can I do?

- OR-Tools (the solver CP-SAT) is optional. Usually, it is skipped automatically if there is no package for your system. This does not work on Alpine Linux. There, install flowpaths without it: `pip install --no-deps flowpaths`, and then `pip install networkx highspy graphviz numpy` (and `typing_extensions` with Python 3.10). The models then use HiGHS.

## What does a solution look like?

- The models have the function `get_solution()`, which returns a dict:
  - `paths` (or `walks` for the models with cycles): list of s–t node lists.
  - `weights`: list of non-negative numbers, one per path/walk. In most models, they are integers if all input values are integers, see “[Weight type](weight-type.md)”.
- Example: `{ 'paths': [['s','b','t'], ['s','a','t']], 'weights': [5, 2] }`.
- Some models return also other values, for example `slacks` in `kMinPathError`.
- The order of the paths/walks has no meaning. If there are several optimal solutions, flowpaths returns one of them, which can change from run to run.

## Can I use weights/flows on nodes instead of edges?

- Yes. In most models, pass `flow_attr_origin="node"` and set `flow_attr` to the node attribute.
- Internally, node weights are supported via `NodeExpandedDiGraph`.
- See “[Flows/weights on nodes](node-expanded-digraph.md)” for details and examples.

## How do subpath or subset constraints work?

- On DAGs: use subpath constraints, i.e., sequences of edges that must appear in at least one solution path. See “[Subpath constraints](subpath-constraints.md)”.
- On general directed graphs (with cycles): use subset constraints, i.e., sets of edges that must co-occur in at least one solution walk. See “[Subset constraints](subset-constraints.md)”.
- Both support relaxing coverage: fraction of edges to be covered by a solution path/walk.

## My edge weights don’t satisfy flow conservation. What should I use?

- Use one of the models for arbitrary weights:
  - [k-Least Absolute Errors](k-least-absolute-errors.md) minimizes the sum of the absolute errors of the edges.
  - [k-Least Squares](k-least-squares.md) minimizes the sum of the squared errors of the edges.
  - [k-Minimum Path Error](k-min-path-error.md) gives a slack to every path, namely how much the weight along the path can vary, and minimizes the sum of the slacks.
  - [k-Minimum Discordant Nodes](k-min-discordant-nodes.md) minimizes the number of nodes whose weight is not explained up to a tolerance.
- If you know an interval for the weight of every edge, use [Inexact Flow Decomposition](minimum-inexact-flow-decomposition.md).
- A faster, but less principled, approach is to first [correct the weights to become a flow](minimum-error-flow.md), and then to decompose this flow with [Minimum Flow Decomposition](minimum-flow-decomposition.md).

## How do I choose k?

- If you know k, use the k-model variant.
- If you want to explain all weights exactly, `MinFlowDecomp` and `MinFlowDecompCycles` find the minimum k. They solve the problem for increasing values of k, starting from a lower bound.
- For the other models, `NumPathsOptimization` increases k until a stopping criterion is met. See “[Optimizing k](numpathsoptimization.md)”.
- Finally, some models allow passing `k = None`. They then set k to the minimum number of paths/walks needed to cover all edges of the graph.

## What are “safe paths” and “safe sequences” optimizations?

- They shrink the search space of the ILP by precomputing sequences of edges that are guaranteed to be in some path of every solution. This speeds up solves without losing optimality (under simple assumptions).
- Evidence: large speedups, especially on wide graphs.
  - DAG speedups up to two orders of magnitude for path-finding ILPs in realistic settings ([Sena & Tomescu, 2024](https://arxiv.org/abs/2411.03871)).
  - For MFD, search-space and dimensionality reductions speed up ILPs up to 34× on hard instances, and even higher on variants ([Grigorjew et al., SEA 2024](https://doi.org/10.4230/LIPIcs.SEA.2024.14)).
- These are turned on by default. You can further configure them with `optimization_options` (see “[Solver options and optimizations](solver-options-optimizations.md)”).

## Which papers back the formulations and performance?

- See “[References](references.md)” for links.

## Why do I get `is_solved() == False`?

- The time limit was reached. Increase `solver_options["time_limit"]`.
- The model has no solution. Common causes:
  - `k` is too small: for example, the paths must cover all edges, or explain all flow values exactly.
  - The constraints cannot be satisfied together. With subpath constraints, a decomposition may also have no solution in *integer* weights: see the next question.
  - The flow is not conserved, in `MinFlowDecompCycles` and `kFlowDecompCycles`. (On DAGs, `MinFlowDecomp` and `kFlowDecomp` raise a `ValueError` in this case.)
- In the models with a fixed k, `model.solver.get_model_status()` tells which case it is: `"kTimeLimit"` or `"kInfeasible"`.

## Why are the weights integers, and why is the optimum worse than before?

- By default, the weights are integers if all input values are integers, because such models are usually faster to solve. Up to version 0.4.1, most models used real weights.
- With integer weights, the optimum can be worse, and with subpath constraints there may be no solution.
- Pass `weight_type=float` for real weights. See “[Weight type](weight-type.md)”.

## What about graphs with cycles?

- Use the “with cycles” classes (e.g., `MinFlowDecompCycles`, `kFlowDecompCycles`, `kLeastAbsErrorsCycles`, `kMinPathErrorCycles`). These produce `walks` instead of simple paths.
- Constraints in cyclic models generalize subpath constraints to subset constraints since order can’t be enforced around cycles.

## Are the results exact or heuristic?

- The models are solved to optimality via ILP/MILP. If the time limit is reached, `is_solved()` is `False` and no solution is returned.
- There are three exceptions:
  - `kMinPathError` with real weights: by default, the paths are found with weights in steps of 0.01, and then the best real weights for these paths are computed. See [Solver options and optimizations](solver-options-optimizations.md#11-the-cp-sat-solver-and-the-automatic-choice-of-the-solver).
  - `kLeastSquares` and `kLeastSquaresCycles` with the solver HiGHS: the squares are approximated. See [k-Least Squares](k-least-squares.md#3-solving-with-highs-piecewise-linear-outer-approximation).
  - `SparseFlowDecomp`: an iterative algorithm, which does not fix or minimize the number of paths.

## How do I validate a solution?

- The models have the function `is_valid_solution()`. For example, for a flow decomposition it checks that, for every edge that is not ignored, the sum of the weights of the paths/walks using it equals its flow value.

## Minimal code examples

- See the main README and the `examples/` directory for runnable scripts, including DAG and cyclic variants, node-weighted graphs, and constraints.

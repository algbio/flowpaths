!!! info inline end "See also"

    - [k-Least Squares](k-least-squares.md)
    - [k-Least Absolute Errors](k-least-absolute-errors.md)
    - [k-Min Path Error](k-min-path-error.md)
    - [An Optimization Routine for the Number k of Paths](numpathsoptimization.md)

# k-Poisson Deviance

When the weights are **read counts** (coverages), the noise on a weight $f$ is roughly Poisson: its standard deviation is
$\sqrt{f}$. An error of 10 on an edge of weight 10,000 is then well within the noise, while an error of 10 on an edge of
weight 25 is two standard deviations. Least absolute errors and least squares charge both errors the same, so they spend
their paths on the noise of the heavy edges and leave the light paths unexplained. The k-Poisson Deviance model chooses
the $k$ weighted paths that **maximize the Poisson likelihood** of the observed weights.

## 1. Definition

- **INPUT**: a DAG $G = (V,E)$ with non-negative weights $f(u,v)$ (no flow conservation needed), and $k$.
- **OUTPUT**: $k$ source-to-sink paths $P_1,\dots,P_k$ with weights $w_1,\dots,w_k \geq 0$ minimizing

$$
\sum_{(u,v) \in E} c_{uv} \, D\big(f(u,v), \phi(u,v)\big), \qquad \phi(u,v) = \sum_{i : (u,v) \in P_i} w_i,
$$

where $D(f, \phi) = 2\left(f \ln \frac{f}{\phi} - f + \phi\right)$ (and $D(0, \phi) = 2\phi$) is the Poisson deviance, and
$c_{uv} \in [0,1]$ is an optional `error_scaling` factor (1 by default).

In words:

- $D(f, \phi) = 0$ exactly when the paths explain the weight ($\phi = f$), and near it $D \approx (f - \phi)^2 / f$: a squared
  error measured in units of the Poisson standard deviation $\sqrt{f}$.
- $D(f, \phi) \to \infty$ when $\phi \to 0 < f$: **every edge of positive weight is on some path**, as in a flow
  decomposition and in [k-Min Path Error](k-min-path-error.md), and unlike in k-Least Absolute Errors / k-Least Squares,
  which may leave light edges unexplained.
- With `cover_every_edge=True`, edges of weight 0 must be covered too (if every edge of the graph is known to be real).

## 2. Solving

The model is [k-Least Squares](k-least-squares.md) with the square of the residual $d = f - \phi$ replaced by the convex
function $D(f, f - d)$. It is solved, with HiGHS and with Gurobi, by the same piecewise-linear outer approximation
(tangent lines) and the same optimizations (auto mode: safety, contraction, component split, objective-bound
heuristics), except the given-weights safety, which is specific to squares. The tangents are at the explained flows
$\phi = f + z\sqrt{f}$ for $z \in \{-4, -3.75, \dots, 4\}$ (rounded to integers with `weight_type=int`), then
geometrically further away. The approximation is exact at $\phi = f$ and at every breakpoint, and under-estimates $D$ by
at most about 0.016 per edge in the central range. `solve_statistics` reports the true deviance of the solution
(`true_objective_value`) and the value of the approximation (`pwl_objective_value`, a lower bound on the optimum when
solved to optimality).

`get_lowerbound_k()` is the width of the edges that must be covered, so that
[NumPathsOptimization](numpathsoptimization.md) starts at the smallest feasible $k$.

## 3. Example

```python
import flowpaths as fp
import networkx as nx

G = nx.DiGraph()
G.add_edge("s", "a", flow=103)
G.add_edge("a", "t", flow=96)
G.add_edge("s", "b", flow=9)
G.add_edge("b", "t", flow=12)
G.add_edge("a", "b", flow=4)

m = fp.kPoissonDeviance(G, flow_attr="flow", k=3, weight_type=int, cover_every_edge=True,
                        optimization_options={"mode": "auto"})
m.solve()
print(m.get_solution(), m.get_objective_value())
```

## 4. When to use it

On the TCBB24 noisy Catfish graphs (Poisson noise; notes/48 of the flowpaths paper workspace), with $k$ = the width and
`cover_every_edge=True`, it is more accurate than k-Min Path Error, k-Least Absolute Errors and k-Least Squares, at the
speed of k-Min Path Error. The parameters are those of [k-Least Squares](k-least-squares.md), except `exact` (always the
piecewise-linear model) and `least_squares_breakpoints` (only a dict of residual breakpoints per edge).

::: flowpaths.kpoissondeviance

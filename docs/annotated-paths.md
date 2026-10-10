# Annotated paths (research option)

!!! warning "Opt-in; it changes the problem"
    This option changes the optimization problem by design. It is a research option (flowpaths-paper notes/51),
    available in [$k$-Least Absolute Errors](k-least-absolute-errors.md) and [$k$-Minimum Path Error](k-min-path-error.md)
    on acyclic graphs.

Sometimes some source-to-sink paths are known in advance. For example, the annotated transcripts of a gene can be mapped
onto its intron graph. With `annotated_paths`, these paths enter the model as candidates: each annotated path $a$ gets
its own weight $w_a \geq 0$. This is one continuous variable per path, without path variables. Then $k$ **free**
(novel) paths are added as usual. The explained flow of an edge $e$ is

$$
\hat f(e) = \sum_{a \ni e} w_a + \sum_{i=1}^{k} w_i\, x_{e,i},
$$

and the model's usual error is taken on $f - \hat f$. kLeastAbsErrors minimizes $\sum_e |f(e) - \hat f(e)|$.
In kMinPathError, each annotated path also gets its own slack $\rho_a \geq 0$. There, $|f(e) - \hat f(e)| \leq
\sum_i \rho_i x_{e,i} + \sum_{a \ni e} \rho_a$, and the objective adds $\sum_a \rho_a$.

Here $k$ is the number of free paths, and it may be 0. The cost of novelty applies to the free paths only:

- `novel_path_penalty` ($\lambda$): each free path of positive weight adds $\lambda$ to the objective;
- `novel_path_min_relative_weight` ($\varrho$): a free path of positive weight has weight at least
  $\varrho F$, where $F$ is the total flow (the sum of the flow values out of the sources);
- [NumPathsOptimization](numpathsoptimization.md) with `min_num_paths=0` chooses the number of free paths.

A subpath constraint contained in an annotated path counts as explained by the annotation, and is dropped
(`annotated_paths_cover_constraints=True`, the default). The other constraints must be covered by free paths.
With `annotated_paths_cover_constraints="weight"`, the annotated paths containing a dropped constraint must also have
total weight at least `annotated_constraints_min_weight` (default 1). This is like assigning a read to the annotated
transcripts compatible with it.
Annotated edges missing from the graph can be given as [additional edges](additional-edges-penalty.md).

```python
import flowpaths as fp

model = fp.NumPathsOptimization(
    model_type=fp.kLeastAbsErrors, G=G, flow_attr="flow", flow_attr_origin="node", weight_type=int,
    stop_on_delta_rel=0.3, min_num_paths=0,
    annotated_paths=[["s1", "a", "b", "t1"]],   # source-to-sink paths of G (lists of nodes)
    novel_path_penalty=0.0, novel_path_min_relative_weight=0.02,
    subpath_constraints=constraints, optimization_options={"mode": "auto"})
model.solve()
sol = model.get_solution()
sol["paths"], sol["weights"]            # the free (novel) paths
sol["annotated"]["weights"]             # the weights of the annotated paths, aligned with the input
```

**Optimizations.** Many optimizations of the library assume that the $k$ paths alone explain the flow. These include
safety, flow-based lower bounds, objective-bound trusted edges, the exact-flow certificate, the component split and
given-weight safety. With annotated paths, they are all switched off. Three optimizations are kept: weight-order
symmetry breaking of the free paths, unitig contraction, and gap filling of subpath constraints. These stay exact,
because an annotated path is a source-to-sink path. The weight bounds are adapted. The model is checked against a brute
force on small graphs (`tests/test_annotated_paths.py`).

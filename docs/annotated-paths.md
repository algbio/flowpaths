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
Its error variables are continuous, also with integer free-path weights. Fractional observations and fixed
annotated weights therefore keep their mathematical absolute errors, without rounding or ceilings.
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

## Given annotated weights and evidence rules for the free paths

Four more options of `kLeastAbsErrors` and `kMinPathError` (with `annotated_paths`) let a read-assignment tool keep
its own abundances for the annotated paths and decompose only the rest, under per-read evidence:

- `annotated_paths_weights`: one entry per annotated path, `None` (free weight), a number (fixed weight) or a pair
  `(lb, ub)` (weight bounds).
- `novel_path_required_subpaths`: a list of groups of subpaths (lists of nodes). Every free path of positive weight
  contains at least one subpath of every group, e.g. one read path supported by enough reads, or a polyA end.
- `novel_path_forbidden_nodes`: no free path of positive weight goes through these nodes, e.g. non-canonical introns.
- `novel_path_exclusive_node_sets`: a free path of positive weight goes through nodes of at most one of these sets,
  e.g. the introns of the two strands.

```python
model = fp.kLeastAbsErrors(G, flow_attr="flow", flow_attr_origin="node", k=3,
                           annotated_paths=[["s1", "i1", "i2", "t1"]], annotated_paths_weights=[42],
                           novel_path_required_subpaths=[[["i1", "i3"], ["i4"]]],
                           novel_path_forbidden_nodes=["i5"],
                           novel_path_exclusive_node_sets=[{"i1", "i2"}, {"i5", "i6"}])
```

The rules are linear rows on the "used" binary of each free path (a free path of weight 0 is unrestricted), so the
lower bounds on the number of free paths stay valid. They are checked against the brute force of
`tests/test_annotated_paths.py` (`test_annotated_rules_bruteforce`).

## Fixed annotated weights: the residual reformulation

When every annotated weight is fixed (`annotated_paths_weights` all numbers, or pairs with `lb = ub`), `kLeastAbsErrors`
solves the free paths on the *residual* instead. With $c(e) = \sum_{a \ni e} w_a$ and $r = f - c$, the error of an
edge is $|r(e) - y(e)|$, where $y(e) \ge 0$ is the flow of the free paths on $e$, and
$|r - y| = |r^+ - y| + r^-$ (for $r < 0 \le y$, $|r - y| = y + |r|$). So the free paths solve `kLeastAbsErrors` on the
graph with flow values $r^+ = \max(r, 0)$ with the remaining subpath constraints, and the optimum is that optimum plus
the constant $C = \sum_e \lambda_e r^-(e)$. The optimal free paths are the same, including when the free weights
are integer and the fixed annotation estimates or residual observations are fractional.

- Without novelty terms (`novel_path_penalty = 0`, `novel_path_min_relative_weight = 0`, no rules), this is an ordinary
  `kLeastAbsErrors` model. Every optimization of the library applies to it with its existing proof: safety,
  objective-bound trusted edges with $U - C$, heuristics, the exact-flow certificate and the component split.
- Otherwise it is the annotated model without annotated paths. The novelty terms and rules apply to the free paths, and
  $\rho$ uses the total flow of the input graph (`novel_path_reference_flow`). It keeps the optimizations of
  `SOUND_OPTIONS` and adds the component split. A free path lies in one component, and every novelty term is per path.
  A free path of weight 0 is unused.

`solve_statistics["annotated_residual"]` is `"plain"`, `"novelty"` or `"off"`. The optimization option
`optimize_with_annotated_residual=False` switches the reformulation off. The tests are `test_residual_bruteforce` and
`test_residual_numpathsoptimization` (brute force, one or two components, with $U = $ OPT, mutation-checked).

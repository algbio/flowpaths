# How to add a new model

Every model of flowpaths derives from common code, and the optimizations live in this common code (the *core*). A new
model therefore gets the solver, the $k$ paths (or walks), and the optimizations, by deriving from one class and by
declaring a few small *hooks*. This page lists what to implement, and which optimizations each hook unlocks.

A complete example (about 60 lines of code) is [`examples/new_model_template.py`](https://github.com/algbio/flowpaths/blob/main/examples/new_model_template.py):
a $k$-flow decomposition maximizing the smallest path weight. Its test, `tests/test_new_model_template.py`, checks that it
inherits the optimizations listed below, and that they do not change its optimum.

## 1. The class to derive from

| Graph | Derive from | The core encodes | Constraints on the paths/walks |
|---|---|---|---|
| DAG | [`AbstractPathModelDAG`](abstract-path-model.md) | `k` s-t paths: `edge_vars[(u, v, i)]` ∈ {0, 1} | subpath constraints |
| graph with cycles | [`AbstractWalkModelDiGraph`](abstract-walk-model.md) | `k` s-t walks: `edge_vars[(u, v, i)]` = multiplicity | subset constraints |

Both derive from `AbstractSourceSinkModel` (`flowpaths/abstractsourcesinkmodel.py`), which holds the solve logic, the
solution state, and the core mixins (safety cuts, safety restarts, flowtigs); a model does not derive from it directly.

To choose $k$ automatically (e.g. the smallest $k$ with a feasible model, or until the objective stops improving), wrap
the model in [`NumPathsOptimization`](numpathsoptimization.md); it needs no extra code.

## 2. What a model must implement

The constructor:

1. builds the st-graph: `self.stG = fp.stDAG(G)` (or `fp.stDiGraph(G)`), which adds the global source and sink;
2. calls `super().__init__(self.stG, k, ..., optimization_options=options, solver_options=..., solve_statistics={})`,
   where `options["trusted_edges_for_safety"]` is set if the safety optimizations are valid for the model (see below);
3. calls `self.create_solver_and_paths()` (walks: `self.create_solver_and_walks()`): this creates the solver, the
   contraction, the safe lists and the path (walk) variables, and applies the safety optimizations;
4. adds its own variables and constraints on the edges `(u, v)` of `self.G_model` (the model graph: `self.G`, or its
   contraction), and sets the objective with `self.solver.set_objective(...)`.

Then it implements four methods (abstract in the core):

| Method | Returns |
|---|---|
| `get_solution()` | the solution, e.g. `{"paths": self.get_solution_paths(), "weights": [...]}` (cache it in `self._solution`) |
| `get_objective_value()` | the objective value of the solution |
| `is_valid_solution()` | whether the solution satisfies the model (up to a tolerance) |
| `get_lowerbound_k()` | a lower bound on the number of paths (walks), e.g. `self.G.get_width(...)`, or 1 |

`solve()`, `is_solved()`, the incumbent on a timeout, and the time limits come from the core.

## 3. The optional hooks, and what they unlock

| Hook (what the model declares) | Meaning | Unlocks (implemented in the core) |
|---|---|---|
| `optimization_options["trusted_edges_for_safety"]` | edges that appear in some path of **every** solution (e.g. all edges with positive flow in a flow decomposition) | safe paths / safe sequences fixed to paths, fixing edges to 0, safety as subpath (subset) constraints, the largest-antichain selection, subpath constraints as safe sequences |
| `_exact_flow_edges()` → `{edge of self.G: f}` | the explained flow (the sum of the weights of the paths through the edge, counted with multiplicity) equals `f` in every feasible solution | Khan et al.'s flow-safe paths (`optimize_with_flow_safe_paths`), the flowtigs (`optimize_with_flowtigs`), the excess-flow cuts (`optimize_with_safety_excess_cuts`), the weight-determining cuts (`optimize_with_exact_cut_weights`, DAGs), the tight product bounds (`_get_weight_product_ub()`), and `_model_edge_exact_flow_values()` |
| encode the products `weight * edge_vars` with `self._encode_weight_product(u, v, i, ...)` | the core helper for the products | the edges fixed by safety, the linear products of the weights fixed by the weight-determining cuts, and the core knows the products and weights (the default hooks `_edge_weight_product_vars()` and `_path_weight_terms()` of the cuts) |
| `self._encode_weight_product(..., is_path_weight=False, product_family="<kind>")` for another product `c_i * edge_vars` | the product equals `c_i * edge_vars[(u, v, i)]` in every feasible solution, with the same `c_i` on all edges of layer `i` (e.g. the slacks of kMinPathError, `"slacks"`); or `self._record_product_family_member(...)`, or override `_product_flow_conservation_families()` | the product flow conservation of this family (`optimize_with_product_flow_conservation`, see `flowpaths/utils/productflowconservation.py`; the weight products are a family already) |
| `supports_symmetry_breaking_weight_order = True`, and a call to `self._apply_symmetry_breaking_weight_order(weights)` | the paths not fixed by safety are interchangeable | the weight-order symmetry breaking (`optimize_with_symmetry_breaking_weight_order`); the assignment of the weights determined by a cut |
| `supports_contraction = True` | the terms are encoded on the edges of `self.G_model`, from `self.contraction.get_terms((u, v))` (or `_model_edge_exact_flow_values((u, v))`) | the unitig contraction (`optimize_with_unitig_contraction`) |
| `_get_y_to_v_contraction_edges_with_terms()` (DAGs) | the edges whose only term is "explained flow = flow value", when implied by flow conservation | the Y-to-V contraction (`optimize_with_y_to_v_contraction`) |
| `self._get_path_weights_ub(...)` (walks: `_get_walk_weights_ub`) as the bound of the weights | lowering a weight larger than the largest flow value does not worsen the solution | the tight weight bounds (`optimize_with_tight_weight_bounds`) |
| `self._encode_subpath_constraints_min_weight(weight_type, weights)` (walks: `_encode_subset_constraints_min_weight`) | the paths covering a constraint have positive weight | constraints covered by paths of weight at least `subpath_constraints_min_weight` |
| `_path_weight_ub()` | a bound on the weights (default: `self.w_max`) | tighter excess-flow cuts |
| `_given_weights_safety_instance()` (DAGs) | the instance for the given-weights safety R_agg (see `flowpaths/utils/givenweightssafety.py`) | `optimize_with_given_weights_safety` |
| `objectivebound.ObjectiveBoundPathsMixin` (walks: `ObjectiveBoundWalksMixin`) as a base class, plus the hooks of the objective (weights, products, errors, reading the solution) | an error objective with a known cost of an uncovered edge | the objective-bound trusted edges, and the iterated safety restarts (`optimize_with_safety_restarts`) |
| `_component_split_adapter()`, and `componentsplit.setup_component_split(self)` at the end of the constructor | how to build the model on a weakly connected component (a `componentsplit.FixedKModelAdapter`) | the component split and the component DP (`optimize_with_component_split`, `optimize_with_component_dp`) |
| nothing (all models) | – | the solver wrapper (HiGHS or Gurobi), time limits and incumbents, the lexicographic symmetry breaking of the free paths (`optimize_with_symmetry_breaking_lexicographic_paths`, valid only if the paths are interchangeable), the LP-tightening constraints, the preprocessing cache of the loops over k |
| `is_valid_solution()` (required anyway) | – | path polishing: if a solution of the solver is numerically invalid, the core re-fits its weights with the paths fixed, in a copy of the model (option `path_polishing`, `solve_statistics["path_polishing"]`) |

Without any optional hook, the model is solved exactly as written; each hook only adds valid fixings or cuts.
**Correctness is the responsibility of the declaration**: for example, `trusted_edges_for_safety` must hold for every
solution, and `_exact_flow_edges()` for every *feasible* solution.

## 4. Minimal sketch

```python
import flowpaths as fp

class kMyModel(fp.AbstractPathModelDAG):
    supports_symmetry_breaking_weight_order = True   # the free paths are interchangeable
    supports_contraction = True                      # the terms are encoded on self.G_model

    def __init__(self, G, flow_attr, k, optimization_options=None, solver_options=None):
        self.stG = fp.stDAG(G)
        self.flow_attr = flow_attr
        self.w_max = max(self.stG.edges[e][flow_attr] for e in self.stG.edges() if e not in self.stG.source_sink_edges)
        options = dict(optimization_options or {})
        options["trusted_edges_for_safety"] = self.stG.get_non_zero_flow_edges(flow_attr=flow_attr, edges_to_ignore=self.stG.source_sink_edges)
        super().__init__(self.stG, k, optimization_options=options, solver_options=solver_options or {}, solve_statistics={})
        self.create_solver_and_paths()

        w = self.solver.add_variables(self.path_indexes, name_prefix="w", lb=0, ub=self.w_max, var_type="continuous")
        pi = self.solver.add_variables(self.edge_indexes, name_prefix="pi", lb=0, ub=self.w_max, var_type="continuous")
        for (u, v) in self.G_model.edges():
            flow_values = self._model_edge_exact_flow_values((u, v))   # [f(u, v)], or [] for an ignored edge
            if not flow_values:
                continue
            for i in range(self.k):
                self._encode_weight_product(u, v, i, product_var=pi[(u, v, i)], weight_var=w[i], weight_ub=self.w_max,
                                            name=f"pi_{u}_{v}_{i}", product_ub=self._get_weight_product_ub((u, v), self.w_max))
            for j, f in enumerate(flow_values):
                self.solver.add_constraint(self.solver.quicksum(pi[(u, v, i)] for i in range(self.k)) == f, name=f"f_{u}_{v}_{j}")
        self._apply_symmetry_breaking_weight_order(w)
        # ... the objective of the model: self.solver.set_objective(...)

    def _exact_flow_edges(self):
        return {e: self.G.edges[e][self.flow_attr] for e in self.G.edges() if e not in self.G.source_sink_edges}

    # get_solution(), get_objective_value(), is_valid_solution(), get_lowerbound_k(): see the template
```

## 5. Checking a new model

- Compare its optimum with all optimizations off (`optimize_with_safe_paths`, `optimize_with_safe_sequences`,
  `optimize_with_safe_zero_edges`, `optimize_with_flow_safe_paths`, ... set to `False`) and with the defaults and the
  optional optimizations on, on random instances: they must be equal.
- `solve_statistics["optimizations_applied"]` lists the optimizations that were applied.
- Options that a model reads from `optimization_options` itself must be registered with
  `flowpaths.utils.optimizationoptions.register_optimization_options()`.

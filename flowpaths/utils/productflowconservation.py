"""
**Product flow conservation** (option `optimize_with_product_flow_conservation`), implemented once for all models on
DAGs ([`AbstractPathModelDAG`](abstract-path-model.md)) and on graphs with cycles
([`AbstractWalkModelDiGraph`](abstract-walk-model.md)).

## The rows

Let $x(e, i)$ be the edge variables of path (walk) $i$ on the model graph `self.G_model` (`self.G`, or its unitig
contraction): binary for paths, integer
multiplicities in $\\{0, \\dots, M_e\\}$ for walks. A *product family* is a set of variables
$\\pi(e, i) = c_i \\cdot x(e, i)$, one per edge $e$ and layer $i$, for a per-layer value $c_i \\geq 0$, e.g. the path
weight $w_i$ (every model with weights), or the slack $\\rho_i$ of kMinPathError. In every integer solution,
$\\pi(\\cdot, i)$ is a flow of value $c_i$ along path (walk) $i$: at every node $v \\neq s, t$, the in-multiplicity of
layer $i$ equals its out-multiplicity, so

$$\\sum_{(u, v)} \\pi(u, v, i) = c_i \\sum_{(u, v)} x(u, v, i) = c_i \\sum_{(v, w)} x(v, w, i) = \\sum_{(v, w)} \\pi(v, w, i),$$

and $\\sum_{(s, v)} \\pi(s, v, i) = c_i$, since $\\sum_{(s, v)} x(s, v, i) = 1$ (the source cannot be re-entered). With
`allow_empty_paths` / `allow_empty_walks`, the sum of the source edges of layer $i$ is 0 or 1, and the row is
$\\sum_{(s, v)} \\pi(s, v, i) \\leq c_i$. These rows are implied by every integer solution, so adding them does not change
the optimum, but they are not implied by the linear relaxation: the McCormick (or bit-wise McCormick) products of a
fractional path need not be conserved, so a fractional path split over a bubble can count its value twice. With them,
the explained flow $\\sum_i \\pi(\\cdot, i)$ of the LP relaxation is a flow, so e.g. the LP bound of kLeastAbsErrors is at
least the distance from the edge values $f$ to the nearest flow.

For every declared family, the core adds the $k \\cdot (|V| - 1)$ rows; on the edges without a product in the family
(e.g. the edges from the global source and to the global sink, the ignored edges, the edges without error terms), it
first adds an auxiliary product $c_i \\cdot x(e, i)$, encoded with `_encode_weight_product(..., is_path_weight=False)`
(so also bit-wise for walks, and with the edges fixed by safety). The rows only remove fractional points, so they are
compatible with the subpath / subset constraints and the safety optimizations (which only remove integer solutions
that are not needed), and with the component split of MinFlowDecomp (every component is its own model).

## Declaring a family (hooks)

- Every product encoded with `_encode_weight_product(..., is_path_weight=True)` (the default) is in the family
  `"weights"`, with value the weight variable of its layer. Nothing to do for a model with path weights.
- Any other product $c_i \\cdot x(e, i)$ is declared by passing `product_family="<kind>"` (or `"<kind>:<suffix>"` for
  several families of the same kind) to `_encode_weight_product()`, or, if the model encodes it by other means, by
  calling `self._record_product_family_member(family, u, v, i, product_var, value_var, value_ub)`.
  Example: the slacks of kMinPathError(Cycles), `product_family="slacks"`.
- A model can also override `_product_flow_conservation_families()`, which returns
  `{family name: ProductFamily(products={(u, v, i): var}, values={i: var}, value_ubs={i: float})}`.

Declare only products that are **exactly** $c_i \\cdot x(e, i)$ in every feasible integer solution, for the same $c_i$ on
all edges of the layer; otherwise the rows can cut off optimal solutions.

The option `product_flow_conservation_families` (a list of kinds, default `None`: all declared families) restricts the
families, e.g. `["weights"]`.

## Default (per model)

If `optimize_with_product_flow_conservation` is not given (or is `None`), the model decides with
`_product_flow_conservation_default()`: by default the class attribute `product_flow_conservation_default` (`False`;
`True` for kLeastAbsErrors, kLeastSquares and their versions with cycles), for kMinPathError `k > width`, or CP-SAT (see
`kMinPathError._product_flow_conservation_default()`), and for kInexactFlowDecomp at least 2 paths without a fixed
safe list (see `kInexactFlowDecomp._product_flow_conservation_default()`). A given `True` / `False` always overrides it. The decision is
recorded in `solve_statistics["product_flow_conservation"]`.
"""

from dataclasses import dataclass, field

from flowpaths.utils.logging import logger

WEIGHTS_FAMILY = "weights"


@dataclass
class ProductFamily:
    """
    A family of per-layer products `products[(u, v, i)] == values[i] * edge_vars[(u, v, i)]` on the edges of the model
    graph; `value_ubs[i]` is an upper bound on `values[i]` (the bound of the auxiliary products).
    """
    products: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)
    value_ubs: dict = field(default_factory=dict)


def family_kind(name: str) -> str:
    """The kind of a family name `"<kind>"` or `"<kind>:<suffix>"`."""
    return name.split(":", 1)[0]


class ProductFlowConservationMixin:
    """The product flow conservation of the models with paths (walks) (see the module documentation)."""

    # None: the default rule of the model, _product_flow_conservation_default()
    optimize_with_product_flow_conservation = None
    product_flow_conservation_families = None
    # The default of the model when the option is not given (overridden by the models where it pays off)
    product_flow_conservation_default = False

    def _init_product_flow_conservation_options(self, optimization_options: dict):
        optimization_options = optimization_options or {}
        value = optimization_options.get("optimize_with_product_flow_conservation", None)
        if value is not None and not isinstance(value, bool):
            logger.error(f"{__name__}: optimize_with_product_flow_conservation must be None, True or False, not {value!r}")
            raise ValueError(f"optimize_with_product_flow_conservation must be None, True or False, not {value!r}")
        self.optimize_with_product_flow_conservation = value
        families = optimization_options.get("product_flow_conservation_families", None)
        if families is not None:
            if isinstance(families, str) or not all(isinstance(f, str) for f in families):
                logger.error(f"{__name__}: product_flow_conservation_families must be None or a list of strings, not {families!r}")
                raise ValueError(f"product_flow_conservation_families must be None or a list of strings, not {families!r}")
            families = frozenset(families)
        self.product_flow_conservation_families = families
        self._product_flow_conservation_done = False
        # {family name: ProductFamily} of the families other than "weights" (see _record_product_family_member())
        self._core_product_families = {}

    # ------------------------------------------------------------------ the default rule
    def _product_flow_conservation_default(self) -> tuple:
        """
        Hook: `(on, reason)`, the decision when the option is not given. By default, the class attribute
        `product_flow_conservation_default`.
        """
        on = bool(type(self).product_flow_conservation_default)
        return on, f"{type(self).__name__}: {'on' if on else 'off'}"

    def _resolve_product_flow_conservation(self) -> bool:
        """Resolves the option (the given value, or the default rule of the model) and records the decision."""
        value = getattr(self, "optimize_with_product_flow_conservation", None)
        if value is None:
            value, reason = self._product_flow_conservation_default()
            self.solve_statistics["product_flow_conservation"] = f"default: {reason}"
        else:
            self.solve_statistics["product_flow_conservation"] = f"given: {'on' if value else 'off'}"
        self.optimize_with_product_flow_conservation = bool(value)
        return self.optimize_with_product_flow_conservation

    # ------------------------------------------------------------------ hooks
    def _record_product_family_member(self, family: str, u, v, i, product_var, value_var, value_ub):
        """Declares `product_var == value_var * edge_vars[(u, v, i)]` as a member of the product family `family`."""
        if family == WEIGHTS_FAMILY:
            logger.error(f"{__name__}: the family '{WEIGHTS_FAMILY}' is recorded by _encode_weight_product(is_path_weight=True)")
            raise ValueError(f"the family '{WEIGHTS_FAMILY}' is recorded by _encode_weight_product(is_path_weight=True)")
        fam = self._core_product_families.setdefault(family, ProductFamily())
        if i in fam.values and fam.values[i] is not value_var:
            logger.error(f"{__name__}: product family {family}, layer {i}: two different value variables")
            raise ValueError(f"product family {family}, layer {i}: two different value variables")
        fam.products[(u, v, i)] = product_var
        fam.values[i] = value_var
        fam.value_ubs[i] = max(fam.value_ubs.get(i, 0), value_ub)

    def _product_flow_conservation_families(self) -> dict:
        """
        Hook: the product families `{name: ProductFamily}` to conserve (see the module documentation). By default,
        the weight products recorded by `_encode_weight_product()` (family `"weights"`), and the families declared with
        `product_family=` or `_record_product_family_member()`.
        """
        families = {}
        if len(self._core_path_weights) > 0:
            families[WEIGHTS_FAMILY] = ProductFamily(
                products=self._core_weight_products, values=self._core_path_weights,
                value_ubs=self._core_path_weight_ubs)
        families.update(self._core_product_families)
        return families

    def _product_flow_conservation_allows_empty(self) -> bool:
        """Hook: whether a layer can be empty (`allow_empty_paths` / `allow_empty_walks`)."""
        return bool(getattr(self, "allow_empty_paths", False) or getattr(self, "allow_empty_walks", False))

    def _product_multiplicity_ub(self, u, v) -> int:
        """Hook: an upper bound on `edge_vars[(u, v, i)]` (1 for paths; the multiplicity bound of the edge for walks)."""
        return 1

    def _product_family_ub(self, name: str, u, v):
        """Hook: an upper bound on the products of the family `name` on the edge (u, v), or `None` (the walk models have
        one that is smaller than `_product_multiplicity_ub(u, v)` times the bound of the value)."""
        return None

    # ------------------------------------------------------------------ the rows
    def _finalize_product_flow_conservation(self):
        """
        Adds the rows of every declared family (see the module documentation), if the option (or the default rule of
        the model) is on. Called once by `solve()`, before solving, after the child class has encoded its products.
        """
        if getattr(self, "_product_flow_conservation_done", True):
            return
        self._product_flow_conservation_done = True
        if not self._resolve_product_flow_conservation():
            return
        # the rows are on the model graph (the graph of the edge variables: self.G, or its unitig contraction)
        G = getattr(self, "G_model", self.G)
        allows_empty = self._product_flow_conservation_allows_empty()
        applied = []
        for name, fam in self._product_flow_conservation_families().items():
            kinds = self.product_flow_conservation_families
            if kinds is not None and family_kind(name) not in kinds:
                continue
            if len(fam.products) == 0:
                continue
            tag = name.replace(":", "_")
            layers = [i for i in range(self.k) if i in fam.values]
            missing = [(u, v, i) for i in layers for (u, v) in G.edges() if (u, v, i) not in fam.products]
            aux = {}
            if len(missing) > 0:
                product_ubs = {(u, v): self._product_family_ub(name, u, v) for (u, v) in G.edges()}
                aux = self.solver.add_variables(
                    missing, name_prefix=f"pfc_{tag}_aux", lb=0,
                    ub={(u, v, i): fam.value_ubs[i] * self._product_multiplicity_ub(u, v) if product_ubs[(u, v)] is None
                        else product_ubs[(u, v)] for (u, v, i) in missing},
                    var_type="continuous",
                    # aux = value * edge variable in every solution. With CP-SAT, the value variables are integers
                    implied_integer=True)
                for (u, v, i) in missing:
                    self._encode_weight_product(u, v, i, product_var=aux[(u, v, i)], weight_var=fam.values[i],
                                                weight_ub=fam.value_ubs[i], name=f"pfc_{tag}_aux_u={u}_v={v}_i={i}",
                                                product_ub=product_ubs[(u, v)], is_path_weight=False,
                                                fixed_name=f"pfc_{tag}_aux_fixed_u={u}_v={v}_i={i}")

            def prod(u, v, i):
                key = (u, v, i)
                return fam.products[key] if key in fam.products else aux[key]

            for i in layers:
                for v in G.nodes():
                    if v == G.source or v == G.sink:
                        continue
                    self.solver.add_constraint(
                        self.solver.quicksum(prod(u, v, i) for u in G.predecessors(v))
                        == self.solver.quicksum(prod(v, w, i) for w in G.successors(v)), name=f"pfc_{tag}_v={v}_i={i}")
                out_of_source = self.solver.quicksum(prod(G.source, v, i) for v in G.successors(G.source))
                if allows_empty:
                    self.solver.add_constraint(out_of_source <= fam.values[i], name=f"pfc_{tag}_src_i={i}")
                else:
                    self.solver.add_constraint(out_of_source == fam.values[i], name=f"pfc_{tag}_src_i={i}")
            applied.append(name)
        if len(applied) > 0:
            self.solve_statistics["optimizations_applied"].add("optimize_with_product_flow_conservation")
            self.solve_statistics["product_flow_conservation_families"] = ",".join(sorted(applied))

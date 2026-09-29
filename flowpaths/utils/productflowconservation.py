"""
**Product flow conservation** (`optimize_with_product_flow_conservation`, research/robust-fd and research/pfc-ext),
implemented once for all models on DAGs ([`AbstractPathModelDAG`](abstract-path-model.md)) and on graphs with cycles
([`AbstractWalkModelDiGraph`](abstract-walk-model.md)). See `notes/15_robust_fd_paper.md` §5.

## The rows

Let $x(e, i)$ be the edge variables of path (walk) $i$ on the model graph `self.G_model`: binary for paths, integer
multiplicities in $\\{0, \\dots, M_e\\}$ for walks. A *product family* is a set of variables
$\\pi(e, i) = c_i \\cdot x(e, i)$, one per edge $e$ and layer $i$, for a per-layer value $c_i \\geq 0$, e.g. the path
weight $w_i$ (every model with weights), or the slack $\\rho_i$ of kMinPathError. In every integer solution,
$\\pi(\\cdot, i)$ is a flow of value $c_i$ along path (walk) $i$: at every node $v \\neq s, t$, the in-multiplicity of
layer $i$ equals its out-multiplicity, so

$$\\sum_{(u, v)} \\pi(u, v, i) = c_i \\sum_{(u, v)} x(u, v, i) = c_i \\sum_{(v, w)} x(v, w, i) = \\sum_{(v, w)} \\pi(v, w, i),$$

and $\\sum_{(s, v)} \\pi(s, v, i) = c_i$, since $\\sum_{(s, v)} x(s, v, i) = 1$ (the source cannot be re-entered). With
`allow_empty_paths` / `allow_empty_walks`, the sum of the source edges of layer $i$ is 0 or 1, and the row is
$\\sum_{(s, v)} \\pi(s, v, i) \\leq c_i$. These rows are implied by every integer solution, but not by the linear
relaxation: the McCormick (or bit-wise McCormick) products of a fractional path need not be conserved, so a fractional
path split over a bubble can count its value twice. For every declared family, the core adds the $k \\cdot (|V| - 1)$
rows; on the edges without a product in the family (e.g. the edges from the global source and to the global sink, the
ignored edges, the edges without error terms), it first adds an auxiliary product $c_i \\cdot x(e, i)$, encoded with
`_encode_weight_product(..., is_path_weight=False)` (so also bit-wise for walks, and with the edges fixed by safety).
The rows are on `self.G_model`, so they hold with contraction (a model edge is a variable like any other), with subpath /
subset constraints (they only remove solutions), and with the component split (every component is its own model).

## Declaring a family (hooks)

- Every product encoded with `_encode_weight_product(..., is_path_weight=True)` (the default) is in the family
  `"weights"`, with value the weight variable of its layer. Nothing to do for a model with path weights.
- Any other product $c_i \\cdot x(e, i)$ is declared by passing `product_family="<kind>"` (or `"<kind>:<suffix>"` for
  several families of the same kind, e.g. one per scenario) to `_encode_weight_product()`, or, if the model encodes it
  by other means, by calling `self._record_product_family_member(family, u, v, i, product_var, value_var, value_ub)`.
  Example: the slacks of kMinPathError, `product_family="slacks"`.
- A model can also override `_product_flow_conservation_families()`, which returns
  `{family name: ProductFamily(products={(u, v, i): var}, values={i: var}, value_ubs={i: float})}`.

Declare only products that are **exactly** $c_i \\cdot x(e, i)$ in every feasible integer solution, for the same $c_i$ on
all edges of the layer; otherwise the rows can cut off optimal solutions.

The option `product_flow_conservation_families` (a list of kinds, default `None`: all declared families) restricts the
families, e.g. `["weights"]`.
"""

from dataclasses import dataclass, field

from flowpaths.utils.logging import logger

optimize_with_product_flow_conservation = False
product_flow_conservation_families = None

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
    """The product flow conservation of `AbstractSourceSinkModel` (see the module documentation)."""

    optimize_with_product_flow_conservation = optimize_with_product_flow_conservation
    product_flow_conservation_families = product_flow_conservation_families

    def _init_product_flow_conservation_options(self, optimization_options: dict):
        optimization_options = optimization_options or {}
        self.optimize_with_product_flow_conservation = optimization_options.get(
            "optimize_with_product_flow_conservation", type(self).optimize_with_product_flow_conservation)
        families = optimization_options.get("product_flow_conservation_families", product_flow_conservation_families)
        if families is not None:
            if isinstance(families, str) or not all(isinstance(f, str) for f in families):
                logger.error(f"{__name__}: product_flow_conservation_families must be None or a list of strings, not {families!r}")
                raise ValueError(f"product_flow_conservation_families must be None or a list of strings, not {families!r}")
            families = frozenset(families)
        self.product_flow_conservation_families = families
        self._product_flow_conservation_done = False
        # {family name: ProductFamily} of the families other than "weights" (see _record_product_family_member())
        self._core_product_families = {}

    # ------------------------------------------------------------------ hooks
    def _record_product_family_member(self, family: str, u, v, i, product_var, value_var, value_ub):
        """Declares `product_var == value_var * edge_vars[(u, v, i)]` as a member of the product family `family`."""
        if family == WEIGHTS_FAMILY:
            logger.error(f"{__name__}: the family '{WEIGHTS_FAMILY}' is recorded by _encode_weight_product(is_path_weight=True)")
            raise ValueError(f"the family '{WEIGHTS_FAMILY}' is recorded by _encode_weight_product(is_path_weight=True)")
        if not hasattr(self, "_core_product_families"):
            self._core_product_families = {}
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
        the weight products recorded by `_encode_weight_product()` (family `"weights"`, unless the weights are given,
        when the products are linear and the rows implied), and the families declared with `product_family=` or
        `_record_product_family_member()`.
        """
        families = {}
        weights = getattr(self, "_core_path_weights", {})
        if len(weights) > 0 and getattr(self, "given_weights", None) is None:
            families[WEIGHTS_FAMILY] = ProductFamily(
                products=getattr(self, "_core_weight_products", {}), values=weights,
                value_ubs=getattr(self, "_core_path_weight_ubs", {}))
        families.update(getattr(self, "_core_product_families", {}))
        return families

    def _product_flow_conservation_allows_empty(self) -> bool:
        """Hook: whether a layer can be empty (`allow_empty_paths` / `allow_empty_walks`)."""
        return bool(getattr(self, "allow_empty_paths", False) or getattr(self, "allow_empty_walks", False))

    # ------------------------------------------------------------------ the rows
    def _finalize_product_flow_conservation(self):
        """
        Adds the rows of every declared family (see the module documentation). Called once by `solve()`, before
        solving, after the child class has encoded its products.
        """
        if not getattr(self, "optimize_with_product_flow_conservation", False) or getattr(self, "_product_flow_conservation_done", False):
            return
        self._product_flow_conservation_done = True
        G = self.G_model
        allows_empty = self._product_flow_conservation_allows_empty()
        applied = []
        for name, fam in self._product_flow_conservation_families().items():
            kinds = getattr(self, "product_flow_conservation_families", None)
            if kinds is not None and family_kind(name) not in kinds:
                continue
            if len(fam.products) == 0:
                continue
            tag = name.replace(":", "_")
            layers = [i for i in range(self.k) if i in fam.values]
            missing = [(u, v, i) for i in layers for (u, v) in G.edges() if (u, v, i) not in fam.products]
            aux = {}
            if len(missing) > 0:
                aux = self.solver.add_variables(missing, name_prefix=f"pfc_{tag}_aux", lb=0,
                                                ub={key: fam.value_ubs[key[2]] for key in missing}, var_type="continuous")
                for (u, v, i) in missing:
                    self._encode_weight_product(u, v, i, product_var=aux[(u, v, i)], weight_var=fam.values[i],
                                                weight_ub=fam.value_ubs[i], name=f"pfc_{tag}_aux_u={u}_v={v}_i={i}",
                                                is_path_weight=False)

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

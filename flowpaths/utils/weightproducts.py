"""
The products `weight * edge_vars` of the models with path (walk) weights, encoded by one helper,
`WeightProductMixin._encode_weight_product()`, inherited by [`AbstractPathModelDAG`](abstract-path-model.md) and
[`AbstractWalkModelDiGraph`](abstract-walk-model.md).

Every model with path/walk weights (kFlowDecomp, kLeastAbsErrors, kLeastSquares, kMinPathError, kMinDiscordantNodes and
their versions with cycles) encodes its products `pi(u, v, i) = w_i * x(u, v, i)` with this helper, which handles:

- the edges fixed by the safety optimizations: `product_var == 0` if `(u, v, i)` is in `self.edges_set_to_zero`, and
  `product_var == weight_var` if it is in `self.edges_set_to_one`;
- otherwise the McCormick encoding of the product: binary `edge_vars` on DAGs, bit-wise for the multiplicities of the
  walks (`_encode_edge_multiplicity_product()`, implemented by the two abstract classes);
- the record of the products and of their multipliers (`is_path_weight=True`, the default): the core then knows
  `{(u, v, i): product_var}`, the weights `{i: weight_var}` and their upper bounds, without the models having to
  declare them (the family `"weights"` of the product flow conservation, `flowpaths/utils/productflowconservation.py`);
- the declaration of the other products in a family of the product flow conservation (`product_family=...`).
"""


class WeightProductMixin:
    """The helper for the products `weight_var * edge_vars[(u, v, i)]` (see the module documentation)."""

    def _init_weight_products(self):
        # The products weight * edge_vars encoded with _encode_weight_product(is_path_weight=True), their weights, and
        # the upper bounds of the weights
        self._core_weight_products = {}
        self._core_path_weights = {}
        self._core_path_weight_ubs = {}

    def _encode_edge_multiplicity_product(self, u, v, i, product_var, weight_var, weight_ub, name: str,
                                          product_ub=None, integer_ub=None):
        """
        Encodes `product_var == weight_var * edge_vars[(u, v, i)]` with the McCormick inequalities: `edge_vars` are
        binary (paths in a DAG) or multiplicities (walks). Implemented by `AbstractPathModelDAG` and
        `AbstractWalkModelDiGraph`; the models call `_encode_weight_product()` instead.
        """
        raise NotImplementedError

    def _encode_weight_product(self, u, v, i, product_var, weight_var, weight_ub, name: str,
                               product_ub=None, integer_ub=None, is_path_weight: bool = True,
                               fixed_name: str = None, product_family: str = None) -> bool:
        """
        Encodes `product_var == weight_var * edge_vars[(u, v, i)]` on the edge `(u, v)` of the model graph `self.G_model`, for path/walk `i`:

        - `product_var == 0` if `(u, v, i)` is in `self.edges_set_to_zero`, and `product_var == weight_var` if it is in
          `self.edges_set_to_one` (constraint name `fixed_name`, by default `i={i}_u={u}_v={v}_10b`);
        - otherwise the binary (DAG) or bit-wise (walks, `integer_ub` bits, by default the multiplicity bound
          `self.edge_upper_bounds[(u, v)]` of the edge) McCormick encoding of the product, with the constraint name
          `name`, and the bound `product_ub` on `product_var` if given (DAGs only);
        - if `is_path_weight` (the default; pass `False` for other multipliers, e.g. the slacks of kMinPathError), the
          product is recorded in `self._core_weight_products`, and `weight_var` (with its upper bound `weight_ub`) in
          `self._core_path_weights` (`self._core_path_weight_ubs`); it is then in the family `"weights"` of the product
          flow conservation (`flowpaths/utils/productflowconservation.py`);
        - if `product_family` is given (with `is_path_weight=False`), the product is declared as a member of this family
          of the product flow conservation, with value `weight_var`. Pass it only if
          `product_var == weight_var * edge_vars[(u, v, i)]` in every feasible solution, with the same `weight_var` on
          all edges of layer `i` (e.g. the slacks of kMinPathError: `product_family="slacks"`).

        `weight_ub` is an upper bound on `weight_var`. Returns `True` if the McCormick product was encoded, `False` if
        the edge variable is fixed by safety.
        """
        if is_path_weight:
            self._core_weight_products[(u, v, i)] = product_var
            self._core_path_weights[i] = weight_var
            self._core_path_weight_ubs[i] = max(self._core_path_weight_ubs.get(i, 0), weight_ub)
        elif product_family is not None:
            self._record_product_family_member(product_family, u, v, i, product_var, weight_var, weight_ub)
        if fixed_name is None:
            fixed_name = f"i={i}_u={u}_v={v}_10b"
        if (u, v, i) in self.edges_set_to_zero:
            self.solver.add_constraint(product_var == 0, name=fixed_name)
            return False
        if (u, v, i) in self.edges_set_to_one:
            self.solver.add_constraint(product_var == weight_var, name=fixed_name)
            return False
        self._encode_edge_multiplicity_product(
            u, v, i, product_var=product_var, weight_var=weight_var, weight_ub=weight_ub, name=name,
            product_ub=product_ub, integer_ub=integer_ub)
        return True

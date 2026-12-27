"""The type of the solution weights (parameter `weight_type` of the models).

`weight_type="auto"` (the default of the models) looks for integer weights if the input values are integers, and for float
weights otherwise. `resolve_weight_type` turns the parameter into `int` or `float` at construction, so the models only
ever see one of the two types; `int` and `float` given by the user are returned as they are.

The rule: `int` iff all the *relevant input values* are integers. These are

- the flow values (or the ends of the intervals) of the edges (or nodes) that are not ignored;
- the given weights (`solution_weights_superset`), if any;
- the minimum weight of the constraints (`subpath_constraints_min_weight`, ...), if given.

The test is exact, without a tolerance: `5`, `5.0`, `np.int64(5)` and `np.float32(5)` are integers, `5.000001` and
`0.1 + 0.2` are not. Not relevant are:

- ignored elements, also those with error scaling factor 0 (their values are not used);
- missing values (an element without a value is either ignored, or an error that the model reports);
- infinite upper bounds of intervals (no restriction);
- error scaling factors, path length factors, penalties, tolerances, lengths and coverages: they scale errors or lengths,
  and do not restrict the weights.

In `MinPathsMinDiscordantNodes(Cycles)` with `flow_values_divisor` different from 1, `"auto"` means `float`: integer weights
would be multiples of the divisor in the original units.

A flow of 0 is an integer. If there is no relevant value at all, the type is `int`.

Every model states in its class attribute `auto_weight_type_on_integer_data` which type `"auto"` means for integer input
values: `int` (the rule above), or `float`, with which `"auto"` always means `float` in this model. To change the default of
a model, change this line of its class. It is `float` in `kMinPathError(Cycles)` and `kLeastSquares(Cycles)`, where integer
weights are slower and give a worse optimum (see docs/weight-type.md), and in `SparseFlowDecomp`, which only rounds them.
"""
import math

import flowpaths.utils as utils

AUTO = "auto"


def is_integer(value) -> bool:
    """Whether the number `value` is an integer, exactly (`5.0` is one). `False` if it is infinite, nan or not a number."""
    if isinstance(value, int):
        return True
    try:
        return bool(math.isfinite(value) and value == int(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _first_fractional(G, value_attrs, edges_to_ignore):
    # A description of the first value of an edge that is not ignored which is not an integer (None: there is none)
    edges_to_ignore = set(edges_to_ignore or [])
    for u, v, data in G.edges(data=True):
        if (u, v) in edges_to_ignore:
            continue
        for attr, infinity_allowed in value_attrs:
            value = data.get(attr, None)
            if value is None or is_integer(value) or (infinity_allowed and value == math.inf):
                continue
            return f"the value {value} ('{attr}') of the edge {(u, v)} is not an integer"
    return None


def resolve_weight_type(
    weight_type,
    G=None,
    flow_attr: str = None,
    edges_to_ignore=None,
    upperbound_attr: str = None,
    given_weights: list = None,
    min_weight: float = None,
    values: list = None,
    model=None,
    float_reason: str = None,
) -> tuple:
    """
    Resolves the parameter `weight_type` of a model: returns `(resolved type, reason)`. The type is `int` or `float` for
    `"auto"`; a type is returned as it is, with the reason `"given"` (the models check that it is `int` or `float`).

    Parameters
    ----------
    - `weight_type`: `int`, `float` or `"auto"` (see the module documentation).
    - `G`, `flow_attr`, `edges_to_ignore`: the graph (node-expanded if the values are on the nodes) whose edges have the
      values `flow_attr`, and the edges whose values do not count.
    - `upperbound_attr`: a second attribute with values, which may be infinite.
    - `given_weights`, `min_weight`: the given path weights and the minimum weight of the constraints (`None`: not given).
    - `values`: other numbers that count (`MinGenSet`, and the node values of `MinPathsMinDiscordantNodes`).
    - `model`: the model (for its class attribute `auto_weight_type_on_integer_data`; `None`: `int`).

    - `float_reason`: if given, `"auto"` means `float` whatever the values are, for this reason.

    Raises `ValueError` if `weight_type` is a string other than `"auto"`.
    """
    if not isinstance(weight_type, str):
        return weight_type, "given"
    caller = __name__ if model is None else type(model).__name__
    if weight_type != AUTO:
        utils.logger.error(f"{caller}: weight_type must be either int, float or \"auto\", not {weight_type}")
        raise ValueError(f"weight_type must be either int, float or \"auto\", not {weight_type}")

    fractional = None
    if G is not None:
        attrs = [(flow_attr, False)] + ([(upperbound_attr, True)] if upperbound_attr is not None else [])
        fractional = _first_fractional(G, attrs, edges_to_ignore)
    if fractional is None:
        value = next((value for value in (values if values is not None else []) if not is_integer(value)), None)
        if value is not None:
            fractional = f"the value {value} is not an integer"
    if fractional is None and given_weights is not None:
        value = next((value for value in given_weights if not is_integer(value)), None)
        if value is not None:
            fractional = f"the given weight {value} is not an integer"
    if fractional is None and min_weight is not None and not is_integer(min_weight):
        fractional = f"the minimum weight {min_weight} of the constraints is not an integer"

    if float_reason is not None:
        resolved, reason = float, f"auto: {float_reason}"
    elif fractional is not None:
        resolved, reason = float, f"auto: {fractional}"
    else:
        resolved, reason = getattr(model, "auto_weight_type_on_integer_data", int), "auto: all input values are integers"
        if resolved is not int:
            reason += f", but the default of {caller} is float"
    utils.logger.info(f"{caller}: weight_type resolved to {resolved.__name__} ({reason})")
    return resolved, reason


def statistics(weight_type: type, reason: str) -> dict:
    """The entries of `solve_statistics` on the weight type: its name, and why it was chosen."""
    return {"weight_type": getattr(weight_type, "__name__", str(weight_type)), "weight_type_reason": reason}


def model_statistics(model) -> dict:
    """`statistics` of `model`, and its solver if it was chosen here; empty if it has no (resolved) weight type."""
    from flowpaths.utils import solverchoice
    if getattr(model, "weight_type_reason", None) is None:
        return {}
    return {**statistics(model.weight_type, model.weight_type_reason), **solverchoice.statistics(model)}


def infeasibility_hint(model) -> str:
    """The sentence added to the error of a model that is not solved, if it looks for integers by the automatic type."""
    if getattr(model, "weight_type", None) is int and str(getattr(model, "weight_type_reason", "")).startswith(AUTO):
        return (" The model looks for integer weights, since all input values are integers (weight_type=\"auto\");"
                " if it is infeasible, it may have a solution with weight_type=float.")
    return ""

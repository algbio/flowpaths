"""weight_type="auto" (the default): integer weights iff all relevant input values are integers, except in the models
in which it always means float (flowpaths/utils/weighttype.py)."""
import inspect
import math
from decimal import Decimal
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

import flowpaths as fp
from flowpaths.utils import weighttype

SOLVERS = ["highs", "gurobi"]
CONVERTERS = {"int": int, "float": float, "int64": np.int64, "float32": np.float32, "float64": np.float64}


def _solver_options(solver):
    if solver == "gurobi":
        pytest.importorskip("gurobipy")
    return {"external_solver": solver, "threads": 1}


# ------------------------------------------------------------------ inputs (integer values; divided by 2 for fractional ones)
DAG_FLOW = {("s", "a"): 6, ("s", "b"): 7, ("a", "b"): 2, ("a", "c"): 4, ("b", "c"): 9, ("c", "d"): 6, ("c", "t"): 7, ("d", "t"): 6}
CYCLIC_FLOW = {("s", "a"): 5, ("a", "b"): 8, ("b", "a"): 3, ("b", "t"): 5}


def _graph(values, convert=int, error_edge=None):
    G = nx.DiGraph()
    for edge, value in values.items():
        G.add_edge(*edge, flow=convert(value + (1 if edge == error_edge else 0)))
    return G


def _edge_dag(convert=int):
    return _graph(DAG_FLOW, convert)


def _edge_dag_errors(convert=int):
    return _graph(DAG_FLOW, convert, error_edge=("a", "b"))


def _edge_cyclic(convert=int):
    return _graph(CYCLIC_FLOW, convert)


def _edge_cyclic_errors(convert=int):
    return _graph(CYCLIC_FLOW, convert, error_edge=("b", "t"))


def _nodes(edges, values, convert):
    G = nx.DiGraph()
    for node, value in values.items():
        G.add_node(node, flow=convert(value))
    G.add_edges_from(edges)
    return G


def _node_dag(convert=int):
    return _nodes(DAG_FLOW, {"s": 13, "a": 6, "b": 9, "c": 13, "d": 6, "t": 13}, convert)


def _node_cyclic(convert=int):
    return _nodes(CYCLIC_FLOW, {"s": 5, "a": 8, "b": 8, "t": 5}, convert)


def _intervals(convert=int):
    G = nx.DiGraph()
    for edge, value in DAG_FLOW.items():
        G.add_edge(*edge, lb=convert(value - 1), ub=convert(value + 1))
    G.edges["a", "b"]["ub"] = float("inf")
    return G


EDGE = {"flow_attr": "flow"}
NODE = {"flow_attr": "flow", "flow_attr_origin": "node"}
INTERVAL = {"lowerbound_attr": "lb", "upperbound_attr": "ub"}
# name: (class, graph(convert), arguments)
MODELS = {
    "kFlowDecomp": (fp.kFlowDecomp, _edge_dag, {**EDGE, "k": 4}),
    "kFlowDecomp nodes": (fp.kFlowDecomp, _node_dag, {**NODE, "k": 4}),
    "MinFlowDecomp": (fp.MinFlowDecomp, _edge_dag, EDGE),
    "MinFlowDecomp nodes": (fp.MinFlowDecomp, _node_dag, NODE),
    "kInexactFlowDecomp": (fp.kInexactFlowDecomp, _intervals, {**INTERVAL, "k": 3}),
    "MinInexactFlowDecomp": (fp.MinInexactFlowDecomp, _intervals, INTERVAL),
    "MinInexactFlowDecomp total weight": (fp.MinInexactFlowDecomp, _intervals, {**INTERVAL, "minimize_total_weight": True}),
    "kMinPathError": (fp.kMinPathError, _edge_dag_errors, {**EDGE, "k": 3}),
    "kMinPathError exact": (fp.kMinPathError, _edge_dag, {**EDGE, "k": 4}),
    "kMinPathError nodes": (fp.kMinPathError, _node_dag, {**NODE, "k": 2}),
    "kLeastAbsErrors": (fp.kLeastAbsErrors, _edge_dag_errors, {**EDGE, "k": 3}),
    "kLeastAbsErrors k=1": (fp.kLeastAbsErrors, _edge_dag_errors, {**EDGE, "k": 1}),
    "kLeastAbsErrors k=2": (fp.kLeastAbsErrors, _edge_dag_errors, {**EDGE, "k": 2}),
    "kLeastAbsErrors nodes": (fp.kLeastAbsErrors, _node_dag, {**NODE, "k": 2}),
    "kLeastSquares": (fp.kLeastSquares, _edge_dag_errors, {**EDGE, "k": 3}),
    "kLeastSquares k=2": (fp.kLeastSquares, _edge_dag_errors, {**EDGE, "k": 2}),
    "kMinDiscordantNodes": (fp.kMinDiscordantNodes, _node_dag, {**EDGE, "k": 4}),
    "MinPathsMinDiscordantNodes": (fp.MinPathsMinDiscordantNodes, _node_dag, {**EDGE, "round_flow_values_to_int": False}),
    "kFlowDecompCycles": (fp.kFlowDecompCycles, _edge_cyclic, {**EDGE, "k": 2}),
    "MinFlowDecompCycles": (fp.MinFlowDecompCycles, _edge_cyclic, EDGE),
    "MinFlowDecompCycles nodes": (fp.MinFlowDecompCycles, _node_cyclic, NODE),
    "kMinPathErrorCycles": (fp.kMinPathErrorCycles, _edge_cyclic_errors, {**EDGE, "k": 1}),
    "kLeastAbsErrorsCycles": (fp.kLeastAbsErrorsCycles, _edge_cyclic_errors, {**EDGE, "k": 1}),
    "kLeastSquaresCycles": (fp.kLeastSquaresCycles, _edge_cyclic_errors, {**EDGE, "k": 1}),
    "kMinDiscordantNodesCycles": (fp.kMinDiscordantNodesCycles, _node_cyclic, {**EDGE, "k": 1}),
    "MinPathsMinDiscordantNodesCycles": (fp.MinPathsMinDiscordantNodesCycles, _node_cyclic, {**EDGE, "round_flow_values_to_int": False}),
}
CLASSES = sorted({model[0] for model in MODELS.values()} | {fp.MinGenSet, fp.MinErrorFlow, fp.SparseFlowDecomp, fp.MinFlowDecompSafePaths}, key=lambda c: c.__name__)


# The models in which "auto" means float also for integer input values
FLOAT_CLASSES = {fp.kMinPathError, fp.kMinPathErrorCycles, fp.kLeastSquares, fp.kLeastSquaresCycles, fp.SparseFlowDecomp}


def _on_integer_data(cls):
    """The type that "auto" means for integer input values, and its reason."""
    if cls in FLOAT_CLASSES:
        return float, f"auto: all input values are integers, but the default of {cls.__name__} is float"
    return int, "auto: all input values are integers"


def _half(value):
    return value / 2


def _check(model, weight_type, reason):
    assert model.weight_type is weight_type
    assert model.weight_type_reason.startswith(reason)
    assert model.solve_statistics["weight_type"] == weight_type.__name__
    assert model.solve_statistics["weight_type_reason"] == model.weight_type_reason


# ------------------------------------------------------------------ the helper
@pytest.mark.parametrize("value, expected", [
    (5, True), (0, True), (5.0, True), (0.0, True), (np.int64(5), True), (np.uint8(5), True), (np.float32(5), True),
    (np.float64(1e18), True), (Fraction(4, 2), True), (Decimal("3.0"), True),
    (0.5, False), (5.000001, False), (sum([0.1] * 10), False), (1 - 2.0 ** -53, False), (np.float32(0.1), False),
    (Fraction(5, 2), False), (Decimal("3.5"), False), (math.inf, False), (math.nan, False), (None, False), ("5", False),
])
def test_is_integer(value, expected):
    assert weighttype.is_integer(value) is expected


def test_rule():
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=5, ub=math.inf)
    G.add_edge("b", "c", flow=2.5, ub=3)
    G.add_edge("c", "d", ub=3)
    resolve = weighttype.resolve_weight_type
    assert resolve("auto", G, "flow")[0] is float
    assert "2.5" in resolve("auto", G, "flow")[1] and "('b', 'c')" in resolve("auto", G, "flow")[1]
    # ignored elements, missing values and infinite upper bounds do not count
    assert resolve("auto", G, "flow", [("b", "c")]) == (int, "auto: all input values are integers")
    assert resolve("auto", G, "flow", [("b", "c")], upperbound_attr="ub")[0] is int
    G.edges["a", "b"]["flow"] = math.inf
    assert resolve("auto", G, "flow", [("b", "c")])[0] is float
    # given weights, the minimum weight of the constraints, other values
    assert resolve("auto", given_weights=[1, 2.0], min_weight=3.0, values=[0])[0] is int
    assert resolve("auto", given_weights=[1, 2.5])[0] is float
    assert resolve("auto", min_weight=0.5)[0] is float
    assert resolve("auto", values=[1, 0.5])[0] is float
    # nothing relevant
    assert resolve("auto")[0] is int
    # explicit types are not changed
    assert resolve(float, G, "flow", [("a", "b"), ("b", "c")]) == (float, "given")
    assert resolve(int, G, "flow") == (int, "given")
    with pytest.raises(ValueError):
        resolve("int")


# ------------------------------------------------------------------ the models
@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_auto_is_the_default(cls):
    assert inspect.signature(cls.__init__).parameters["weight_type"].default == "auto"


def test_every_model_with_a_weight_type_is_tested():
    with_weight_type = {getattr(fp, name) for name in fp.__all__ if inspect.isclass(getattr(fp, name))
                        and "weight_type" in inspect.signature(getattr(fp, name).__init__).parameters}
    assert with_weight_type == set(CLASSES)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", MODELS)
def test_integral_inputs(name, solver):
    cls, graph, arguments = MODELS[name]
    options = {"solver_options": _solver_options(solver)}
    weight_type, reason = _on_integer_data(cls)
    explicit = cls(graph(int), **arguments, weight_type=weight_type, **options)
    explicit.solve()
    _check(explicit, weight_type, "given")
    assert explicit.is_solved()
    for converter in CONVERTERS.values():
        model = cls(graph(converter), **arguments, **options)
        assert model.weight_type is weight_type and model.weight_type_reason == reason
        model.solve()
        _check(model, weight_type, reason)
        assert model.is_solved() and model.is_valid_solution()
        assert model.get_objective_value() == pytest.approx(explicit.get_objective_value())
        assert all(type(weight) is weight_type for weight in model.get_solution()["weights"]), (converter, model.get_solution())


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", MODELS)
def test_fractional_inputs(name, solver):
    cls, graph, arguments = MODELS[name]
    options = {"solver_options": _solver_options(solver)}
    explicit = cls(graph(_half), **arguments, weight_type=float, **options)
    explicit.solve()
    _check(explicit, float, "given")
    model = cls(graph(_half), **arguments, **options)
    model.solve()
    _check(model, float, "auto: the value")
    assert model.is_solved() == explicit.is_solved()
    assert model.is_solved() and model.is_valid_solution()
    assert model.get_objective_value() == pytest.approx(explicit.get_objective_value(), abs=1e-6)
    assert all(type(weight) is float for weight in model.get_solution()["weights"])


@pytest.mark.parametrize("name", [name for name, model in MODELS.items()
                                  if "elements_to_ignore" in inspect.signature(model[0].__init__).parameters])
def test_ignored_fractional_element(name):
    cls, graph, arguments = MODELS[name]
    weight_type, reason = _on_integer_data(cls)
    G = graph(int)
    if arguments.get("flow_attr_origin") == "node":
        element = "b"
        G.nodes[element]["flow"] = 1.5
    else:
        element = ("a", "b")
        G.edges[element].update(flow=1.5, lb=1.5, ub=1.7)
    if cls not in (fp.kFlowDecomp, fp.MinFlowDecomp, fp.kFlowDecompCycles, fp.MinFlowDecompCycles):
        _check(cls(G, **arguments), float, "auto: the value 1.5")
    model = cls(G, **arguments, elements_to_ignore=[element])
    model.solve()
    _check(model, weight_type, reason)
    assert model.is_solved() and model.is_valid_solution()
    if "error_scaling" in inspect.signature(cls.__init__).parameters:
        # factor 0: the element is ignored; other factors do not restrict the weights
        _check(cls(G, **arguments, error_scaling={element: 0}), weight_type, reason)
        _check(cls(graph(int), **arguments, error_scaling={element: 0.5}), weight_type, reason)


@pytest.mark.parametrize("cls", [fp.kFlowDecomp, fp.kMinPathError, fp.kLeastAbsErrors, fp.kLeastSquares])
def test_given_weights(cls):
    G = _edge_dag()
    # a decomposition of the flow: s-a-b-c-d-t 2, s-a-c-d-t 4, s-b-c-t 7
    model = cls(G, "flow", k=3, solution_weights_superset=[2.0, 4, 7, np.int64(1)])
    model.solve()
    _check(model, *_on_integer_data(cls))
    assert model.is_solved() and model.is_valid_solution()
    solution = model.get_solution()
    assert sorted(w for p, w in zip(solution["paths"], solution["weights"]) if len(p) > 1 and w > 0) == [2, 4, 7]
    model = cls(G, "flow", k=3, solution_weights_superset=[2, 4, 7, 0.5])
    _check(model, float, "auto: the given weight 0.5")


@pytest.mark.parametrize("name", [name for name, model in MODELS.items()
                                  if any("constraints_min_weight" in p for p in inspect.signature(model[0].__init__).parameters)])
def test_constraint_min_weight(name):
    cls, graph, arguments = MODELS[name]
    parameter = next(p for p in inspect.signature(cls.__init__).parameters if p.endswith("constraints_min_weight"))
    _check(cls(graph(int), **arguments, **{parameter: 2.0}), *_on_integer_data(cls))
    _check(cls(graph(int), **arguments, **{parameter: 0.5}), float, "auto: the minimum weight 0.5")


@pytest.mark.parametrize("name", MODELS)
def test_invalid_weight_type(name):
    cls, graph, arguments = MODELS[name]
    with pytest.raises(ValueError):
        cls(graph(int), **arguments, weight_type="integer")


# ------------------------------------------------------------------ the class attribute auto_weight_type_on_integer_data
def test_class_settings():
    # Every class states the type itself. To change the default of a model, change the line in its class and here.
    settings = {cls: vars(cls)["auto_weight_type_on_integer_data"] for cls in CLASSES}
    assert settings == {cls: float if cls in FLOAT_CLASSES else int for cls in CLASSES}


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("setting", [int, float])
def test_both_class_settings(name, setting, monkeypatch):
    cls, graph, arguments = MODELS[name]
    monkeypatch.setattr(cls, "auto_weight_type_on_integer_data", setting)
    model, explicit = cls(graph(int), **arguments), cls(graph(int), **arguments, weight_type=setting)
    for m in (model, explicit):
        m.solve()
        assert m.is_solved() and m.is_valid_solution()
        assert all(type(weight) is setting for weight in m.get_solution()["weights"])
    _check(model, setting, "auto: all input values are integers")
    _check(explicit, setting, "given")
    assert model.get_objective_value() == pytest.approx(explicit.get_objective_value(), abs=1e-6)
    # fractional values: float with both settings; explicit types are not affected
    assert cls(graph(_half), **arguments).weight_type is float
    assert cls(graph(int), **arguments, weight_type=int).weight_type is int


@pytest.mark.parametrize("setting", [int, float])
def test_class_setting_in_num_paths_optimization(setting, monkeypatch):
    monkeypatch.setattr(fp.kMinPathError, "auto_weight_type_on_integer_data", setting)
    model = fp.NumPathsOptimization(model_type=fp.kMinPathError, G=_edge_dag_errors(), flow_attr="flow", stop_on_delta_abs=0)
    assert model.solve()
    assert model.model.weight_type is setting and model.solve_statistics["weight_type"] == setting.__name__


# ------------------------------------------------------------------ the safe paths of the minimum flow decompositions
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("graph, arguments", [(_edge_dag, EDGE), (_node_dag, NODE)], ids=["edges", "nodes"])
def test_min_flow_decomp_safe_paths(graph, arguments, solver):
    options = {"solver_options": _solver_options(solver)}
    for converters, weight_type, reason in [(CONVERTERS.values(), int, "auto: all input values are integers"),
                                            ([_half], float, "auto: the value")]:
        explicit = fp.MinFlowDecompSafePaths(graph(int if weight_type is int else _half), **arguments, weight_type=weight_type, **options)
        assert explicit.solve()
        _check(explicit, weight_type, "given")
        for converter in converters:
            model = fp.MinFlowDecompSafePaths(graph(converter), **arguments, **options)
            _check(model, weight_type, reason)
            assert model.solve()
            _check(model, weight_type, reason)
            assert sorted(model.get_safe_paths()) == sorted(explicit.get_safe_paths())
            assert model.get_solution()["k"] == explicit.get_solution()["k"]
            assert all(type(weight) is weight_type for weight in model.get_solution()["weights"])
    ignored = "b" if arguments is NODE else ("a", "b")
    G = graph(int)
    (G.nodes if arguments is NODE else G.edges)[ignored]["flow"] = 1.5
    _check(fp.MinFlowDecompSafePaths(G, **arguments, elements_to_ignore=[ignored]), int, "auto: all input values are integers")
    with pytest.raises(ValueError):
        fp.MinFlowDecompSafePaths(graph(int), **arguments, weight_type="integer")


# ------------------------------------------------------------------ wrappers
@pytest.mark.parametrize("model_type, stop", [
    (fp.kFlowDecomp, {"stop_on_first_feasible": True}), (fp.kMinPathError, {"stop_on_delta_abs": 0}),
    (fp.kLeastAbsErrors, {"stop_on_delta_rel": 0.05})])
@pytest.mark.parametrize("convert, weight_type", [(int, int), (_half, float)])
def test_num_paths_optimization(model_type, stop, convert, weight_type):
    if convert is int:
        weight_type = _on_integer_data(model_type)[0]
    model = fp.NumPathsOptimization(model_type=model_type, G=_edge_dag(convert), flow_attr="flow", **stop)
    explicit = fp.NumPathsOptimization(model_type=model_type, G=_edge_dag(convert), flow_attr="flow", weight_type=weight_type, **stop)
    assert model.solve() and explicit.solve()
    assert model.solve_statistics["weight_type"] == weight_type.__name__
    assert model.model.weight_type is weight_type
    assert model.get_objective_value() == pytest.approx(explicit.get_objective_value(), abs=1e-6)
    assert model.model.k == explicit.model.k


@pytest.mark.parametrize("cls, graph", [(fp.MinPathsMinDiscordantNodes, _node_dag), (fp.MinPathsMinDiscordantNodesCycles, _node_cyclic)])
def test_min_paths_min_discordant_nodes_rounding(cls, graph):
    # The rule sees the flow values of the models: scaled, and rounded (by default)
    assert cls(graph(_half), "flow").weight_type is int
    assert cls(graph(_half), "flow", round_flow_values_to_int=False).weight_type is float
    assert cls(graph(int), "flow", round_flow_values_to_int=False).weight_type is int
    assert cls(graph(int), "flow", round_flow_values_to_int=False, flow_values_divisor=3).weight_type is float
    # With a divisor "auto" means float (integer weights would be multiples of it), but int can be asked for
    model = cls(graph(int), "flow", flow_values_divisor=3)
    assert model.weight_type is float and "flow_values_divisor" in model.weight_type_reason
    assert model.solve() and model.solve_statistics["weight_type"] == "float"
    assert cls(graph(int), "flow", flow_values_divisor=1.0).weight_type is int
    assert cls(graph(int), "flow", flow_values_divisor=3, weight_type=int).weight_type is int


@pytest.mark.parametrize("cls, graph", [(fp.MinPathsMinDiscordantNodes, _node_dag), (fp.MinPathsMinDiscordantNodesCycles, _node_cyclic)])
def test_components_use_one_type(cls, graph):
    # One component with integer and one with fractional values: float for both
    G = nx.union(graph(int), graph(_half), rename=("x", "y"))
    model = cls(G, "flow", round_flow_values_to_int=False)
    assert model.solve()
    _check(model, float, "auto: the value")
    assert all(component.weight_type is float for component in model._component_models)


def test_min_flow_decomp_components_use_one_type():
    G = nx.union(_edge_dag(int), _edge_dag(_half), rename=("x", "y"))
    model = fp.MinFlowDecomp(G, "flow")
    assert model.solve()
    _check(model, float, "auto: the value")
    assert all(type(weight) is float for weight in model.get_solution()["weights"])


# ------------------------------------------------------------------ MinErrorFlow, MinGenSet, SparseFlowDecomp
@pytest.mark.parametrize("solver", SOLVERS)
def test_min_error_flow(solver):
    options = {"solver_options": _solver_options(solver)}
    for graph in (_edge_dag_errors, _edge_cyclic_errors):
        for convert, weight_type in [*((c, int) for c in CONVERTERS.values()), (_half, float)]:
            model = fp.MinErrorFlow(graph(convert), "flow", **options)
            assert model.solve()
            _check(model, weight_type, "auto")
            values = [f for _, _, f in model.get_corrected_graph().edges(data="flow")]
            assert all(type(value) is weight_type for value in values)
            explicit = fp.MinErrorFlow(graph(convert), "flow", weight_type=float, **options)
            explicit.solve()
            # an integer flow has the same minimum error (the constraint matrix is totally unimodular)
            assert model.get_objective_value() == pytest.approx(explicit.get_objective_value(), abs=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_min_gen_set(solver):
    options = {"solver_options": _solver_options(solver)}
    model = fp.MinGenSet([1.0, np.int64(3), 7], total=10, **options)
    assert model.solve()
    _check(model, int, "auto")
    assert all(type(value) is int for value in model.get_solution())
    for numbers, total, constraints in (([1, 3.5], 10, None), ([1, 3], 10.5, None), ([1, 3], 10, [[2.5, 7.5]])):
        assert fp.MinGenSet(numbers, total=total, partition_constraints=constraints, **options).weight_type is float


def test_sparse_flow_decomp_keeps_float():
    # its integer weights are the float weights rounded, which increases the loss
    model = fp.SparseFlowDecomp(_edge_dag(), "flow")
    model.solve()
    _check(model, float, "auto: all input values are integers, but the default of SparseFlowDecomp is float")


# ------------------------------------------------------------------ where the types differ
def _constrained_bottleneck():
    # Both constraints need the edge (c, d), of flow 1: two paths of weight 1/2, impossible with integer weights
    G = nx.DiGraph()
    for u, v in [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "d"), ("c", "e"), ("d", "t"), ("e", "t")]:
        G.add_edge(u, v, flow=1)
    return G, [[("a", "c"), ("c", "d")], [("b", "c"), ("c", "d")]]


@pytest.mark.parametrize("solver", SOLVERS)
def test_infeasible_with_integer_weights(solver):
    G, constraints = _constrained_bottleneck()
    options = {"solver_options": _solver_options(solver)}
    for cls, arguments in ((fp.MinFlowDecomp, {}), (fp.kFlowDecomp, {"k": 4})):
        model = cls(G, "flow", subpath_constraints=constraints, **arguments, **options)
        assert not model.solve()
        _check(model, int, "auto")
        with pytest.raises(Exception, match="weight_type=float"):
            model.get_solution()
        model = cls(G, "flow", subpath_constraints=constraints, weight_type=float, **arguments, **options)
        assert model.solve() and model.is_valid_solution()
        assert model.solve_statistics["weight_type"] == "float"
    # (no hint if the user chose the type)
    model = fp.kFlowDecomp(G, "flow", k=4, subpath_constraints=constraints, weight_type=int, **options)
    model.solve()
    with pytest.raises(Exception) as error:
        model.get_solution()
    assert "weight_type" not in str(error.value)


@pytest.mark.parametrize("solver", SOLVERS)
def test_min_path_error_auto_is_float(solver):
    # One path, edge values 1 and 2: slack 1/2 with weight 3/2, slack 1 with integer weights
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=1)
    G.add_edge("a", "t", flow=2)
    options = {"solver_options": _solver_options(solver)}
    for weight_type, objective in (("auto", 0.5), (int, 1), (float, 0.5)):
        model = fp.kMinPathError(G, "flow", k=1, weight_type=weight_type, **options)
        assert model.solve() and model.is_valid_solution()
        assert model.get_objective_value() == pytest.approx(objective)


def test_min_path_error_path_length_factors():
    # The path length factors need integer weights, so weight_type=int must be given
    arguments = {"flow_attr": "flow", "k": 3, "path_length_ranges": [[0, 100]], "path_length_factors": [1]}
    with pytest.raises(ValueError):
        fp.kMinPathError(_edge_dag_errors(), **arguments)
    assert fp.kMinPathError(_edge_dag_errors(), **arguments, weight_type=int).solve()

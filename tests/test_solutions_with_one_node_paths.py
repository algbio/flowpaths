"""
With edge weights, a path (walk) can be a single node: an additional start that is also an additional end, or a node
without edges. It covers no edge, so it changes nothing in the solution. is_valid_solution() of kMinPathError(Cycles)
raised a ValueError.
"""
import networkx as nx
import pytest

import flowpaths as fp

ONE_THREAD = {"threads": 1}


@pytest.mark.parametrize("model_class", [fp.kMinPathError, fp.kMinPathErrorCycles])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_only_a_start_that_is_an_end(model_class, k):
    # All edges have flow value 0: the optimum is 0, and paths of the single node b are optimal
    G = nx.DiGraph([("a", "b"), ("b", "c")])
    nx.set_edge_attributes(G, 0, "flow")
    model = model_class(G, "flow", k=k, weight_type=int, additional_starts=["b"], additional_ends=["b"], solver_options=ONE_THREAD)
    assert model.solve() and model.get_objective_value() == 0
    assert model.is_valid_solution()


@pytest.mark.parametrize("model_name", [
    "kMinPathError", "kLeastAbsErrors", "kLeastSquares", "kFlowDecomp", "kPathCover",
    "kMinPathErrorCycles", "kLeastAbsErrorsCycles", "kLeastSquaresCycles", "kFlowDecompCycles", "kPathCoverCycles"])
def test_one_node_path_in_the_solution(model_name):
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=3)
    G.add_edge("b", "c", flow=3)
    G.add_node("isolated")
    arguments = {} if "PathCover" in model_name else {"flow_attr": "flow", "weight_type": int}
    model = getattr(fp, model_name)(G, k=2, solver_options=ONE_THREAD, **arguments)
    assert model.solve()
    solution = model.get_solution()
    key = "walks" if model_name.endswith("Cycles") else "paths"
    # Another optimal solution, which the solver could have returned
    one_node = {**solution, key: [["a", "b", "c"], ["isolated"]]}
    for name, values in (("weights", [3, 2]), ("slacks", [0, 0])):
        if name in solution:
            one_node[name] = values
    model._solution = one_node
    assert model.is_valid_solution()

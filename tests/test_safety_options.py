"""
Regression tests for the safety options of the DAG models:

- `optimize_with_safety_as_subpath_constraints` must encode the safe lists as subpath constraints (it used to add them
  after the subpath constraints were encoded, so it had no effect);
- kFlowDecomp must add its flow-safe paths to the user's `external_safe_paths`, instead of overwriting them;
- the path-length variables must be created when `encode_path_length` is set (they used to depend on `encode_edge_position`).
"""

import networkx as nx
import pytest
import flowpaths as fp
import flowpaths.abstractpathmodeldag as pathmodel
from flowpaths.utils import safetyflowdecomp
import os

# fixtures next to this file (independent of the working directory)
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

SOLVER_OPTIONS = {"external_solver": "highs", "time_limit": 60}


def example_graph():
    #         s
    #        / \
    #      10   5
    #      /     \
    #     a       b
    #     |\     /|
    #     6 \   / 2
    #     |  \ /  |
    #     | 4 X 3 |
    #     |  / \  |
    #     |/     \|
    #     c       d
    #      \     /
    #       9   6
    #        \ /
    #         t
    G = nx.DiGraph()
    G.graph["id"] = "safety_options_test_graph"
    G.add_edge("s", "a", flow=10)
    G.add_edge("s", "b", flow=5)
    G.add_edge("a", "c", flow=6)
    G.add_edge("a", "d", flow=4)
    G.add_edge("b", "c", flow=3)
    G.add_edge("b", "d", flow=2)
    G.add_edge("c", "t", flow=9)
    G.add_edge("d", "t", flow=6)
    return G


def covers(paths, subpath):
    """Whether some path (list of nodes) contains all edges of `subpath`."""
    return any(set(subpath) <= set(zip(path[:-1], path[1:])) for path in paths)


def test_safety_as_subpath_constraints_are_encoded():
    G = example_graph()
    for model in [
        fp.kFlowDecomp(
            G, flow_attr="flow", k=4, weight_type=int,
            optimization_options={"optimize_with_greedy": False, "optimize_with_safety_as_subpath_constraints": True},
            solver_options=SOLVER_OPTIONS,
        ),
        fp.kMinPathError(
            G, flow_attr="flow", k=4, weight_type=int,
            optimization_options={"optimize_with_safety_as_subpath_constraints": True},
            solver_options=SOLVER_OPTIONS,
        ),
    ]:
        assert len(model.safe_lists) > 0
        # No path is fixed, and every safe list is a subpath constraint, with one r variable per path
        assert model.paths_to_fix == []
        assert len(model.edges_set_to_one) == 0
        assert all(safe_list in model.subpath_constraints for safe_list in model.safe_lists)
        assert len(model.subpaths_vars) == model.k * len(model.subpath_constraints)

        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        paths = [[model.G.source] + path + [model.G.sink] for path in model.get_solution()["paths"]]
        assert all(covers(paths, safe_list) for safe_list in model.safe_lists)


def test_external_safe_paths_as_subpath_constraints_are_enforced():
    # External safe paths are trusted by the model: we pass one that is not in the unique optimum
    # (the path s-b-t, of weight 5), to check that it is enforced as a subpath constraint.
    G = nx.DiGraph()
    G.graph["id"] = "external_safe_paths_enforced"
    G.add_edge("s", "a", flow=5)
    G.add_edge("a", "t", flow=5)
    G.add_edge("s", "b", flow=0)
    G.add_edge("b", "t", flow=0)
    forced_path = [("s", "b"), ("b", "t")]

    objectives = []
    for safety_as_subpath_constraints in [False, True]:
        model = fp.kLeastAbsErrors(
            G, flow_attr="flow", k=1, weight_type=int,
            optimization_options={
                "external_safe_paths": [forced_path],
                "optimize_with_safety_as_subpath_constraints": safety_as_subpath_constraints,
            },
            solver_options=SOLVER_OPTIONS,
        )
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        assert model.get_solution()["paths"] == [["s", "b", "t"]]
        objectives.append(model.get_objective_value())

    # Fixed to the only path, or as a subpath constraint, the external safe path gives the same model
    assert objectives == [10, 10]


NO_SAFETY = {
    "optimize_with_safe_paths": False,
    "optimize_with_safe_sequences": False,
    "optimize_with_safe_zero_edges": False,
    "optimize_with_subpath_constraints_as_safe_sequences": False,
}
ERROR_GRAPHS = fp.graphutils.read_graphs(f"{TESTS_DIR}/test_graphs_errors.graph")


@pytest.mark.parametrize("graph", ERROR_GRAPHS[:4] + ERROR_GRAPHS[7:], ids=lambda graph: graph.graph["id"][:8])
def test_safety_as_subpath_constraints_same_optimum(graph):
    width = fp.stDAG(graph).get_width()
    for cls, kwargs in [
        (fp.kMinPathError, {}),
        # Every solution covers every edge, so all edges can be trusted for safety
        (fp.kLeastAbsErrors, {"cover_every_edge": True, "trusted_edges_for_safety": list(graph.edges())}),
    ]:
        objectives = []
        for optimization_options in [dict(NO_SAFETY), {"optimize_with_safety_as_subpath_constraints": True}]:
            model = cls(
                graph, flow_attr="flow", k=width, weight_type=int,
                optimization_options=optimization_options, solver_options=SOLVER_OPTIONS, **kwargs,
            )
            model.solve()
            assert model.is_solved()
            assert model.is_valid_solution()
            objectives.append(model.get_objective_value())
        assert len(model.subpath_constraints) > 0
        assert objectives[0] == pytest.approx(objectives[1])


def test_kflowdecomp_keeps_user_external_safe_paths():
    G = example_graph()
    flow_safe_paths = safetyflowdecomp.compute_flow_decomp_safe_paths(G=G, flow_attr="flow")
    # A single edge with positive flow appears in every flow decomposition
    user_safe_paths = [[("b", "d")]]
    assert user_safe_paths[0] not in flow_safe_paths

    model = fp.kFlowDecomp(
        G, flow_attr="flow", k=4, weight_type=int,
        optimization_options={"optimize_with_greedy": False, "external_safe_paths": user_safe_paths},
        solver_options=SOLVER_OPTIONS,
    )
    # The flow-safe paths are computed by the core (flowpaths/utils/flowtigs.py), and pooled with the user's safe paths
    assert model.external_safe_paths == user_safe_paths
    assert user_safe_paths[0] in model.safe_lists
    assert all(any(path == safe_list[i:i + len(path)] for safe_list in model.safe_lists for i in range(len(safe_list)))
               for path in flow_safe_paths)
    # The user's list is not modified
    assert user_safe_paths == [[("b", "d")]]

    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()


class _PathLengthModel(pathmodel.AbstractPathModelDAG):
    """A minimal model finding k shortest source-to-sink paths, to test the edge-position and path-length variables."""

    def __init__(self, G, k, encode_edge_position, encode_path_length):
        super().__init__(
            fp.stDAG(G),
            k,
            encode_edge_position=encode_edge_position,
            encode_path_length=encode_path_length,
            optimization_options={"optimize_with_safe_sequences": False, "optimize_with_safe_zero_edges": False},
            solver_options=SOLVER_OPTIONS,
            solve_statistics={},
        )
        self.create_solver_and_paths()
        self.solver.set_objective(
            self.solver.quicksum(self.edge_vars[(u, v, i)] for (u, v) in self.G.edges() for i in range(self.k)),
            sense="minimize",
        )

    def get_solution(self):
        return {"paths": self.get_solution_paths()}

    def get_lowerbound_k(self):
        return 1

    def is_valid_solution(self):
        return self.verify_edge_position() and self.verify_path_length()

    def get_objective_value(self):
        return self.solver.get_objective_value()


@pytest.mark.parametrize("encode_edge_position", [False, True])
@pytest.mark.parametrize("encode_path_length", [False, True])
def test_edge_position_and_path_length_variables(encode_edge_position, encode_path_length):
    G = example_graph()
    model = _PathLengthModel(G, k=2, encode_edge_position=encode_edge_position, encode_path_length=encode_path_length)
    assert (len(model.edge_position_vars) > 0) == encode_edge_position
    assert hasattr(model, "path_length_vars") == encode_path_length
    if encode_path_length:
        assert len(model.path_length_vars) == model.k

    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    if encode_path_length:
        # Every shortest path has 3 edges of G, plus the edges from the global source and to the global sink
        path_lengths = model.solver.get_values(model.path_length_vars)
        assert [round(path_lengths[i]) for i in range(model.k)] == [5, 5]

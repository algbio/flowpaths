import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import solverwrapper as sw

gurobipy = pytest.importorskip("gurobipy")


@pytest.fixture(autouse=True)
def _extended_mode(monkeypatch):
    """The MIP start is only in the mode "extended"."""
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")


def diamond():
    G = nx.DiGraph()
    for v, f in [("s", 7), ("a", 2), ("b", 5), ("t", 7)]:
        G.add_node(v, flow=f)
    G.add_edges_from([("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")])
    return G


@pytest.mark.parametrize("seed_paths", [[["s", "a", "t"], ["s", "b", "t"]], [["s", "b", "t"], ["s", "a", "t"]]])
def test_path_cover_mip_start_is_consistent_with_safety_fixings(monkeypatch, seed_paths):
    # Safety fixes the sequence through a to one path of the model, and the one through b to the other; the seed
    # paths used to be assigned in their given order, so one of the two orders gave an infeasible MIP start.
    recorded = {}

    def record(self, variable_values):
        recorded.update(variable_values)

    monkeypatch.setattr(sw.SolverWrapper, "set_start_values", record)
    try:
        model = fp.kMinDiscordantNodes(
            diamond(),
            flow_attr="flow",
            k=2,
            weight_type=int,
            optimization_options={"path_cover_mip_start_paths": seed_paths},
            solver_options={"external_solver": "gurobi", "threads": 1},
        )
    except gurobipy.GurobiError as error:
        pytest.skip(f"Gurobi not available: {error}")
    assert len(model.edges_set_to_one) > 0, "the test needs safety to fix some edges"
    assert "optimize_with_path_cover_mip_start" in model.solve_statistics["optimizations_applied"]
    for (u, v, i) in model.edges_set_to_one:
        assert recorded[model.edge_vars[(u, v, i)]] == 1.0
    for (u, v, i) in model.edges_set_to_zero:
        assert recorded[model.edge_vars[(u, v, i)]] == 0.0

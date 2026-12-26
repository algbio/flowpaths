"""
is_solved() and check_is_solved() before solve() and after an infeasible or a stopped solve(). MinSetCover raised an
AttributeError (its solver has no attribute `logger`), and MinPathsMinDiscordantNodes did before solve() if a
subsequence constraint cannot be on a path (is_solved() was not defined yet).
"""
import networkx as nx
import pytest

import flowpaths as fp


FAN = nx.DiGraph([("a", "b"), ("a", "c"), ("a", "d")])
nx.set_edge_attributes(FAN, 1, "flow")
nx.set_node_attributes(FAN, 1, "flow")
UNREACHABLE = [["b", "c"]]
NO_TIME = {"time_limit": 1e-9}

# Models that cannot be solved: infeasible, or no time
UNSOLVED = {
    "MinSetCover": lambda: fp.MinSetCover([1, 2], [[1]], [1]),
    "MinGenSet": lambda: fp.MinGenSet([3], total=2, weight_type=int),
    "MinErrorFlow": lambda: fp.MinErrorFlow(FAN, "flow", solver_options=NO_TIME),
    "kFlowDecomp": lambda: fp.kFlowDecomp(FAN, "flow", k=2, weight_type=int),
    "kFlowDecompCycles": lambda: fp.kFlowDecompCycles(FAN, "flow", k=2, weight_type=int),
    "MinFlowDecomp": lambda: fp.MinFlowDecomp(FAN, "flow", solver_options=NO_TIME),
    "MinFlowDecompCycles": lambda: fp.MinFlowDecompCycles(FAN, "flow", solver_options=NO_TIME),
    "kPathCover": lambda: fp.kPathCover(FAN, k=2),
    "kPathCoverCycles": lambda: fp.kPathCoverCycles(FAN, k=2),
    "MinPathCoverCycles": lambda: fp.MinPathCoverCycles(FAN, solver_options=NO_TIME),
    "kMinDiscordantNodes": lambda: fp.kMinDiscordantNodes(FAN, "flow", k=2),
    "kMinDiscordantNodesCycles": lambda: fp.kMinDiscordantNodesCycles(FAN, "flow", k=2),
    "MinPathsMinDiscordantNodes": lambda: fp.MinPathsMinDiscordantNodes(FAN, "flow", subsequence_constraints=UNREACHABLE),
    "MinPathsMinDiscordantNodesCycles": lambda: fp.MinPathsMinDiscordantNodesCycles(
        FAN, "flow", max_num_paths=2),
    "NumPathsOptimization": lambda: fp.NumPathsOptimization(
        model_type=fp.kFlowDecomp, stop_on_first_feasible=True, max_num_paths=2, G=FAN, flow_attr="flow"),
}


@pytest.mark.parametrize("name", UNSOLVED)
def test_unsolved_model(name):
    model = UNSOLVED[name]()
    check = getattr(model, "check_is_solved", getattr(model, "_check_is_solved", None))
    if name == "MinSetCover":
        with pytest.raises(Exception, match="not yet solved"):
            model.is_solved()
    else:
        assert not model.is_solved()
        with pytest.raises(Exception, match="not solved"):
            check()
    assert not model.solve()
    assert not model.is_solved()
    for method in (check, model.get_solution):
        with pytest.raises(Exception, match="not solved"):
            method()

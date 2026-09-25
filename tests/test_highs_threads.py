import networkx as nx
import pytest

import flowpaths as fp


def two_path_graph():
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=2)
    G.add_edge("a", "t", flow=2)
    G.add_edge("s", "b", flow=5)
    G.add_edge("b", "t", flow=5)
    return G


@pytest.mark.parametrize("thread_sequence", [(1, 4, 1), (2, 1, 3)])
def test_changing_highs_threads_in_one_process(thread_sequence):
    # HiGHS creates its MIP scheduler with the thread count of the first run in the process;
    # models with another thread count must still be solved (they used to return kNotset).
    for threads in thread_sequence:
        model = fp.kFlowDecomp(
            two_path_graph(),
            flow_attr="flow",
            k=2,
            weight_type=int,
            optimization_options={"optimize_with_greedy": False},
            solver_options={"threads": threads},
        )
        model.solve()
        assert model.is_solved(), f"not solved with threads={threads}: {model.solver.get_model_status()}"
        assert sorted(model.get_solution()["weights"]) == [2, 5]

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


def test_clique_mip_after_a_run_with_other_threads():
    # The MIP of the exact selection of the safe lists runs HiGHS directly, with 1 thread: after a run with 4 threads, it
    # returned without solving ([], False)
    import random
    from flowpaths.utils import safeselection, solverwrapper
    rnd = random.Random(3)
    graph = nx.gnp_random_graph(16, 0.5, seed=3)
    adjacency = [sum(1 << j for j in graph.neighbors(i)) for i in range(16)]
    weights = [rnd.randint(1, 9) for _ in range(16)]
    for threads in (4, 1, 2):
        solver = solverwrapper.SolverWrapper(threads=threads)
        x = solver.add_variables(list(range(12)), "x")
        for _ in range(8):
            solver.add_constraint(solver.quicksum(rnd.randint(3, 30) * x[i] for i in range(12)) <= 80)
        solver.set_objective(solver.quicksum(rnd.randint(1, 30) * x[i] for i in range(12)), "maximize")
        solver.optimize()
        assert solver.get_model_status() == "kOptimal"
        clique, optimal = safeselection.max_weight_clique_ilp(adjacency, weights)
        assert optimal
        assert sum(weights[i] for i in clique) == sum(weights[i] for i in safeselection.max_weight_clique(adjacency, weights)[0])


def test_direct_highspy_use_before_the_first_model():
    # E37f: a direct use of highspy (default threads) before the first flowpaths model made that model return kNotset
    import subprocess, sys, textwrap
    code = textwrap.dedent("""
        import highspy, networkx as nx, flowpaths as fp
        h = highspy.Highs(); h.setOptionValue("output_flag", False)
        x = h.addVariable(lb=0, ub=1); h.minimize(x)
        G = nx.DiGraph(); G.add_edge("a", "b", flow=3); G.add_edge("b", "c", flow=2)
        m = fp.kLeastAbsErrors(G, flow_attr="flow", k=1, weight_type=int, solver_options={"threads": 1})
        m.solve()
        print("SOLVED", m.is_solved())
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert "SOLVED True" in out.stdout, out.stdout + out.stderr

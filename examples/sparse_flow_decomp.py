import flowpaths as fp
import networkx as nx

def main():

    # Create a simple graph, whose flow values satisfy flow conservation
    graph = nx.DiGraph()
    graph.graph["id"] = "simple_graph"
    graph.add_edge("s", "a", flow=6)
    graph.add_edge("s", "b", flow=7)
    graph.add_edge("a", "b", flow=2)
    graph.add_edge("a", "c", flow=4)
    graph.add_edge("b", "c", flow=9)
    graph.add_edge("c", "d", flow=6)
    graph.add_edge("c", "t", flow=7)
    graph.add_edge("d", "t", flow=6)

    # We create a Sparse Flow Decomposition solver with default settings,
    # by specifying that the flow value of each edge is in the attribute `flow` of the edges.
    # The solver uses the Blended Pairwise Conditional Gradient algorithm, so it needs
    # no MILP solver and no number of paths k: sparsity comes from the algorithm itself.
    sfd_model = fp.SparseFlowDecomp(graph, flow_attr="flow")

    # We solve it
    sfd_model.solve()

    # We process its solution
    process_solution(sfd_model)

    # We solve again, with integer path weights. By default, the solver stops as soon as
    # the rounded weights reproduce the flow exactly (optimization option "early_stopping").
    sfd_model_int = fp.SparseFlowDecomp(graph, flow_attr="flow", weight_type=int)
    sfd_model_int.solve()
    process_solution(sfd_model_int)

    # For comparison, a Minimum Flow Decomposition gives the minimum number of paths,
    # at the cost of solving an integer linear program.
    mfd_model = fp.MinFlowDecomp(graph, flow_attr="flow", weight_type=int)
    mfd_model.solve()
    print("Minimum Flow Decomposition:", mfd_model.get_solution())

    # Sparse Flow Decomposition also handles inexact flows, which do not satisfy flow conservation.
    # It then minimizes the squared reconstruction error of the flow.
    inexact_graph = nx.DiGraph()
    inexact_graph.graph["id"] = "inexact_graph"
    inexact_graph.add_edge("s", "a", flow=3)
    inexact_graph.add_edge("s", "b", flow=7)
    inexact_graph.add_edge("a", "b", flow=2)
    inexact_graph.add_edge("a", "c", flow=7)
    inexact_graph.add_edge("b", "c", flow=9)
    inexact_graph.add_edge("c", "d", flow=6)
    inexact_graph.add_edge("c", "t", flow=7)
    inexact_graph.add_edge("d", "t", flow=3)

    # We also set some solver options: a maximum number of iterations, a time limit (in seconds),
    # and the tolerance on the Frank-Wolfe gap used to certify optimality.
    sfd_model_inexact = fp.SparseFlowDecomp(
        inexact_graph,
        flow_attr="flow",
        weight_type=float,
        solver_options={
            "max_iterations": 1000,
            "time_limit": 10,
            "epsilon": 1e-8,
        },
    )
    sfd_model_inexact.solve()
    process_solution(sfd_model_inexact)

def process_solution(model: fp.SparseFlowDecomp):
    if model.is_solved():
        print(model.get_solution())
        print("model.is_valid_solution()", model.is_valid_solution())
        print("model.solve_statistics", model.solve_statistics)
    else:
        print("Model could not be solved.")

if __name__ == "__main__":
    main()

######################
# Inexact flow decomposition: every edge has an interval [lb, ub] instead of a flow value, and we look for weighted
# source-to-sink paths whose weights sum, on every edge, to a value in its interval.
#
# This model was introduced by
# Williams, Reynolds and Mumey, "RNA Transcript Assembly Using Inexact Flows", 2019 IEEE International Conference on
# Bioinformatics and Biomedicine (BIBM), https://doi.org/10.1109/BIBM47256.2019.8983180
#
# For an example of how to implement a new model by subclassing AbstractPathModelDAG (with a minimal version of this
# model), see examples/custom_path_model.py.
######################

import flowpaths as fp
import networkx as nx


def main():
    # Create a simple graph, with the flow interval of each edge in the attributes `lb` and `ub`
    graph = nx.DiGraph()
    graph.graph["id"] = "simple_graph"
    graph.add_edge("0", "a", lb=2, ub=6)
    graph.add_edge("0", "b", lb=7, ub=7)
    graph.add_edge("a", "b", lb=1, ub=2)
    graph.add_edge("a", "c", lb=3, ub=5)
    graph.add_edge("b", "c", lb=5, ub=9)
    graph.add_edge("c", "d", lb=3, ub=6)
    graph.add_edge("c", "1", lb=4, ub=7)
    graph.add_edge("d", "1", lb=2, ub=6)

    # Decomposition into a given number k of paths (some may get weight 0)
    for k in [2, 3]:
        kifd_model = fp.kInexactFlowDecomp(graph, lowerbound_attr="lb", upperbound_attr="ub", k=k)
        kifd_model.solve()
        if kifd_model.is_solved():
            print(f"k = {k}:", kifd_model.get_solution())
            print("model.is_valid_solution()", kifd_model.is_valid_solution())
        else:
            print(f"k = {k}: no decomposition, status", kifd_model.get_model_status())

    # Among the decompositions into 3 paths, one with minimum total weight (the paper's tie-breaking objective)
    kifd_model = fp.kInexactFlowDecomp(graph, lowerbound_attr="lb", upperbound_attr="ub", k=3, minimize_total_weight=True)
    kifd_model.solve()
    if kifd_model.is_solved():
        print("minimum total weight:", kifd_model.get_objective_value(), kifd_model.get_solution())

    # Decomposition into a minimum number of paths
    mifd_model = fp.MinInexactFlowDecomp(graph, lowerbound_attr="lb", upperbound_attr="ub")
    mifd_model.solve()
    if mifd_model.is_solved():
        print("minimum number of paths:", mifd_model.get_solution())
        print("model.is_valid_solution()", mifd_model.is_valid_solution())
        print("method:", mifd_model.solve_statistics["mifd_method"],
              "lower bound:", mifd_model.solve_statistics["mifd_lowerbound_k"])

    # Float weights, and an edge with an unbounded interval
    graph.add_edge("0", "1", lb=0.5, ub=float("inf"))
    mifd_model = fp.MinInexactFlowDecomp(graph, lowerbound_attr="lb", upperbound_attr="ub", weight_type=float)
    mifd_model.solve()
    if mifd_model.is_solved():
        print("float weights:", mifd_model.get_solution())

    # Infeasible intervals are detected before solving any (M)ILP
    graph["0"]["b"]["lb"] = 0
    graph["0"]["b"]["ub"] = 1  # now at most 1 + 2 enters b, but (b,c) needs at least 5
    mifd_model = fp.MinInexactFlowDecomp(graph, lowerbound_attr="lb", upperbound_attr="ub")
    print("infeasible intervals, solved:", mifd_model.solve(), mifd_model.solve_statistics["solve_status"])


if __name__ == "__main__":
    main()

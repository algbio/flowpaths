"""
Flow decomposition in graphs with cycles: the solution consists of weighted walks, which can repeat nodes and edges.

1. `MinFlowDecompCycles`: the minimum number of walks;
2. `kFlowDecompCycles`: a given number of walks;
3. subset constraints: sets of edges that must appear together in some walk;
4. a graph read from a file.
"""
import pathlib

import flowpaths as fp
import networkx as nx

GRAPH_FILE = pathlib.Path(__file__).parent.parent / "tests" / "cyclic_graphs" / "gt5.kmer15.(92000.94000).V76.E104.cyc64.graph"


def example_graph():
    graph = nx.DiGraph()
    graph.add_edge("s", "a", flow=3)
    graph.add_edge("a", "t", flow=3)
    graph.add_edge("s", "b", flow=6)
    graph.add_edge("b", "a", flow=2)
    graph.add_edge("a", "h", flow=2)
    graph.add_edge("h", "t", flow=6)
    graph.add_edge("b", "c", flow=4)
    graph.add_edge("c", "d", flow=4)
    graph.add_edge("c", "h", flow=4)
    graph.add_edge("d", "h", flow=0)
    graph.add_edge("d", "e", flow=4)
    graph.add_edge("e", "c", flow=4)  # the cycle c -> d -> e -> c
    graph.add_edge("e", "f", flow=8)
    graph.add_edge("f", "g", flow=8)
    graph.add_edge("g", "e", flow=8)  # the cycle e -> f -> g -> e
    return graph


def process_solution(model):
    if not model.is_solved():
        print("The model could not be solved.")
        return
    solution = model.get_solution()
    for walk, weight in zip(solution["walks"], solution["weights"]):
        print(f"weight {weight}: {' -> '.join(walk)}")
    print("Is the solution valid?", model.is_valid_solution())


def min_flow_decomp():
    model = fp.MinFlowDecompCycles(example_graph(), flow_attr="flow")
    model.solve()
    process_solution(model)


def k_flow_decomp():
    # The model is infeasible if there is no decomposition into k walks
    for k in [1, 4]:
        model = fp.kFlowDecompCycles(example_graph(), flow_attr="flow", k=k)
        model.solve()
        process_solution(model)


def subset_constraints():
    # Some walk must contain both (s, a) and (a, h). The order of the edges in a constraint does not matter.
    model = fp.MinFlowDecompCycles(example_graph(), flow_attr="flow", subset_constraints=[[("s", "a"), ("a", "h")]])
    model.solve()
    process_solution(model)


def graph_from_file():
    graph = fp.graphutils.read_graphs(str(GRAPH_FILE))[0]
    model = fp.MinFlowDecompCycles(graph, flow_attr="flow", solver_options={"external_solver": "highs", "time_limit": 60})
    model.solve()
    process_solution(model)
    # Draw the graph and the walks (this needs Graphviz)
    if model.is_solved():
        solution = model.get_solution()
        fp.utils.draw(graph, "test_graph_cycles.pdf", flow_attr="flow", paths=solution["walks"], weights=solution["weights"])


def main():
    min_flow_decomp()
    k_flow_decomp()
    subset_constraints()
    graph_from_file()


if __name__ == "__main__":
    main()

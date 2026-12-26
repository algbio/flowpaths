import flowpaths as fp
import networkx as nx


def main():
    # Two minimum decompositions: the paths of weight 2 through a and c continue through d and e, or through e and d
    graph = nx.DiGraph()
    for u, v, flow in [("s", "a", 2), ("a", "b", 2), ("s", "c", 2), ("c", "b", 2), ("s", "b", 3),
                       ("b", "d", 2), ("d", "t", 2), ("b", "e", 2), ("e", "t", 2), ("b", "t", 3)]:
        graph.add_edge(u, v, flow=flow)

    # The maximal paths that are in every minimum flow decomposition
    model = fp.MinFlowDecompSafePaths(graph, flow_attr="flow", solver_options={"time_limit": 60})
    model.solve()
    print_solution(model)

    # The maximal paths that are in every decomposition into at most 5 paths
    model = fp.MinFlowDecompSafePaths(graph, flow_attr="flow", k=5)
    model.solve()
    print_solution(model)

    # The maximal paths that are in every minimum flow decomposition with a path through a, b and d: now it is unique
    model = fp.MinFlowDecompSafePaths(graph, flow_attr="flow", subpath_constraints=[[("a", "b"), ("b", "d")]])
    model.solve()
    print_solution(model)


def print_solution(model):
    if model.is_solved():
        print(f"All maximal safe paths for k = {model.k}:")
    else:
        print(f"Not complete ({model.solve_statistics['status']}); some safe paths:")
    for path in model.get_safe_paths():
        print("  ", path)


if __name__ == "__main__":
    main()

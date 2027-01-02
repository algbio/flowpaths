"""
Weighted tube maps: drawings of a graph, and of the paths or walks of a solution. Every path is a tube, and the width of the tube is the weight of the path.

The drawings are saved in the current folder. See also https://algbio.github.io/flowpaths/utils.html#weighted-tube-maps
"""

from pathlib import Path

import networkx as nx

import flowpaths as fp

GENE = Path(__file__).resolve().parents[1] / "tests" / "acyclic_graphs" / "SIRV.ONT_R10.real_exp_downsample" / "SIRV6.1.SIRV6"


def draw_errors():
    """A graph whose weights are not a flow: first alone, and then with the paths of three models. The errors of the edges are in red."""
    graph = nx.DiGraph()
    graph.add_edge("s", "a", flow=3)
    graph.add_edge("s", "b", flow=7)
    graph.add_edge("a", "b", flow=3)
    graph.add_edge("a", "c", flow=4)
    graph.add_edge("b", "c", flow=10)
    graph.add_edge("c", "d", flow=4)
    graph.add_edge("c", "t", flow=8)
    graph.add_edge("d", "t", flow=3)

    fp.utils.draw(graph, "tube_map_graph.svg", flow_attr="flow", draw_options={"style": "tubes"})

    for model_class in [fp.kLeastAbsErrors, fp.kLeastSquares, fp.kMinPathError]:
        model = model_class(graph, flow_attr="flow", k=3, weight_type=int)
        model.solve()
        solution = model.get_solution()
        print(model_class.__name__, model.get_objective_value(), solution["paths"], solution["weights"])
        fp.utils.draw(
            graph,
            f"tube_map_{model_class.__name__}.svg",
            flow_attr="flow",
            paths=solution["paths"],
            weights=solution["weights"],
            slacks=solution.get("slacks"),  # only kMinPathError has slacks: the width of a path then varies along the path
            draw_options={"style": "tubes", "show_legend": True},
        )


def draw_cycle():
    """A graph with a cycle, and three walks. One walk must contain the edges (a,c), (d,c) and (d,y), which are outlined."""
    graph = nx.DiGraph()
    graph.add_edge("a", "c", flow=3)
    graph.add_edge("b", "c", flow=2)
    graph.add_edge("c", "d", flow=7)
    graph.add_edge("d", "c", flow=2)
    graph.add_edge("d", "x", flow=3)
    graph.add_edge("d", "y", flow=2)
    subset_constraints = [[("a", "c"), ("d", "c"), ("d", "y")]]

    model = fp.MinFlowDecompCycles(graph, flow_attr="flow", subset_constraints=subset_constraints)
    model.solve()
    solution = model.get_solution()
    print(solution["walks"], solution["weights"])
    fp.utils.draw(
        graph,
        "tube_map_cycle.svg",
        flow_attr="flow",
        paths=solution["walks"],
        weights=solution["weights"],
        subset_constraints=subset_constraints,
        draw_options={"style": "tubes"},
    )


def draw_gene():
    """The intron graph of a gene, with weights on the nodes. The drawings are pages for the browser, in which single paths can be highlighted."""
    graph = fp.utils.read_intron_graph(GENE)
    model = fp.kMinPathError(graph, flow_attr="flow", flow_attr_origin="node", subpath_constraints=graph.graph["constraints"], weight_type=int)
    model.solve()
    solution = model.get_solution()
    print(f"{len(solution['paths'])} paths with weights {solution['weights']}")
    for scale in ["linear", "log"]:  # with a logarithmic scale, paths with small weights are easier to see
        fp.utils.draw(
            graph,
            f"tube_map_gene_{scale}.html",
            flow_attr="flow",
            flow_attr_origin="node",
            paths=solution["paths"],
            weights=solution["weights"],
            slacks=solution["slacks"],
            draw_options={"style": "tubes", "scale": scale, "show_graph_title": True},
        )


def main():
    draw_errors()
    draw_cycle()
    draw_gene()


if __name__ == "__main__":
    main()

"""
Draws the figures of the documentation, for light and dark pages, with the style "tubes" of `flowpaths.utils.draw`:

    python docs/figures/make_figures.py

The solutions are those in the text of the pages, because some of the problems have several optimal solutions.
"""

import pathlib

import networkx as nx

import flowpaths as fp


def graph(edges, flow=None, **attributes):
    """A graph with edges such as "sa ab bt", and with lists of their values"""
    G = nx.DiGraph()
    attributes = {"flow": flow, **attributes} if flow else attributes
    for i, (u, v) in enumerate(edges.split()):
        G.add_edge(u, v, **{name: values[i] for name, values in attributes.items()})
    return G


def graph_of_nodes(edges, **flow):
    """A graph with values on its nodes"""
    G = graph(edges)
    nx.set_node_attributes(G, flow, "flow")
    return G


def constraint(edges):
    return [tuple(e) for e in edges.split()]


# the graph of most pages, and its minimum flow decomposition
EDGES = "sa sb ab ac bc cd ct dt"
FLOW = graph(EDGES, [6, 7, 2, 4, 9, 6, 7, 6])
MFD = dict(paths="sacdt sabcdt sbct", weights=[4, 2, 7])
# the same graph with other weights
ERRORS = graph(EDGES, [3, 7, 3, 4, 10, 4, 8, 3])
MIDDLE = graph(EDGES, [6, 7, 22, 4, 29, 26, 7, 6])
SCALED = graph("sa sb ab ac bc ad cd ct dt", [60, 70, 20, 40, 90, 1, 60, 70, 60])
BOUNDS = graph(EDGES, lb=[2, 7, 1, 3, 5, 3, 4, 2], ub=[6, 7, 2, 5, 9, 6, 7, 6])
WRONG = graph(EDGES, [7, 7, 2, 4, 9, 7, 7, 6])
CORRECTED = [constraint("sa"), constraint("cd")]
# graphs with cycles
CYCLE = graph("sa ab ba bc bt ct", [7, 10, 3, 3, 4, 3])
CYCLE_ERRORS = graph("sa ab ba bc bt ct", [9, 10, 3, 3, 4, 4])
LOOPS = graph("sa at sb ba ah ht bc cd ch de ec ef fg ge", [3, 3, 6, 2, 2, 6, 4, 4, 4, 4, 4, 8, 8, 8])
SUBSET = graph("ac bc cd dc dx dy", [3, 2, 7, 2, 3, 2])
COVER = graph("sa at sb ba ah ht bc cd ch dh de ec ef fg ge")
# others
TWO = graph("sa ab sc cb sb bd dt be et bt", [2, 2, 2, 2, 3, 2, 2, 2, 2, 3])
NODES = graph_of_nodes("sa sb ac bc ct", s=8, a=5, b=3, c=12, t=8)
NODES_CYCLE = graph_of_nodes("sa ab ba bt", s=5, a=10, b=10, t=5)
ORDERS = graph(EDGES, [1030, 4, 30, 1000, 34, 1030, 4, 1030])
ORDERS_MFD = dict(paths="sacdt sabcdt sbct", weights=[1000, 30, 4])
# an intron graph with weights on the nodes, and a solution of kMinPathError with its subpath constraints
GENE = fp.utils.read_intron_graph(pathlib.Path(__file__).parents[2] / "tests/acyclic_graphs/SIRV.ONT_R10.real_exp_downsample/SIRV6.1.SIRV6")
GENE_PATHS = ["15 0 1 2 19", "15 0 3 1 18", "15 0 1 2 5 4 7 8 6 22", "15 0 3 13 5 4 7 8 6 21", "15 0 3 1 2 5 4 10 9 20", "16 12 11 9 8 6 21", "14 5 4 7 17", "15 0 3 1 2 5 4 7 8 6 21"]

FIGURES = {
    "graph": (FLOW, {}),
    "mfd": (FLOW, MFD),
    "graph-constraint": (FLOW, dict(subpath_constraints=[constraint("ac ct")])),
    "mfd-constraint": (FLOW, dict(paths="sact sabct sbcdt sbct", weights=[4, 2, 6, 1], subpath_constraints=[constraint("ac ct")])),
    "sparse": (FLOW, dict(paths="sact sbcdt sabct sbct", weights=[4, 6, 2, 1])),
    "klae": (ERRORS, dict(paths="sact sabcdt sbct", weights=[1, 3, 7])),
    "kls": (ERRORS, dict(paths="sacdt sabcdt sbct", weights=[2, 2, 8])),
    "kmpe": (ERRORS, dict(paths="sacdt sabct sbct", weights=[3, 2, 7], slacks=[1, 1, 0])),
    "middle": (MIDDLE, dict(subpath_constraints=[constraint("ab bc cd")])),
    "middle-mpe": (MIDDLE, dict(paths="sacdt sabcdt sbct abcd", weights=[4, 2, 7, 20])),
    "ignored": (SCALED, {}),
    "ignored-mpe": (SCALED, dict(paths="sacdt sabcdt sbct", weights=[40, 20, 70], elements_to_ignore=[("a", "d")])),
    "intervals": (BOUNDS, {}),
    "intervals-mfd": (BOUNDS, dict(paths="sacdt sabcdt sbct", weights=[3, 1, 7])),
    "wrong": (WRONG, dict(subset_constraints=CORRECTED)),
    "corrected": (FLOW, dict(subset_constraints=CORRECTED)),
    "corrected-mfd": (WRONG, MFD),
    "cover": (graph(EDGES), dict(paths="sabcdt sact sbct")),
    "cycle": (CYCLE, {}),
    "cycle-mfd": (CYCLE, dict(paths="sababct sabt", weights=[3, 4])),
    "cycle-constraint": (CYCLE, dict(paths="sababt sabct sabt", weights=[3, 3, 1], subset_constraints=[constraint("ba bt")])),
    "cycle-klae": (CYCLE_ERRORS, dict(paths="sababct sabt", weights=[3, 4])),
    "cycle-kls": (CYCLE_ERRORS, dict(paths="sababct sabt", weights=[3, 5])),
    "cycle-kmpe": (CYCLE_ERRORS, dict(paths="sababct sabt", weights=[4, 4], slacks=[1, 0])),
    "cycle-cover": (COVER, dict(paths="saht sbat sbcht sbcdefgecdht")),
    "loops": (LOOPS, {}),
    "loops-mfd": (LOOPS, dict(paths="sbcdefgefgecht sat sbaht", weights=[4, 3, 2])),
    "subset": (SUBSET, dict(subset_constraints=[constraint("ac dc dy")])),
    "subset-mfd": (SUBSET, dict(paths="acdx bcdcdy", weights=[3, 2])),
    "subset-constraint": (SUBSET, dict(paths="acdx bcdx acdcdy", weights=[1, 2, 2], subset_constraints=[constraint("ac dc dy")])),
    "safe-1": (TWO, dict(paths="sabdt scbet sbt", weights=[2, 2, 3])),
    "safe-2": (TWO, dict(paths="sabet scbdt sbt", weights=[2, 2, 3])),
    "nodes": (NODES, {}),
    "discordant": (NODES, dict(paths="sact sbct", weights=[5, 3])),
    "cycle-nodes": (NODES_CYCLE, dict(paths="sababt", weights=[5])),
    "scale-linear": (ORDERS, ORDERS_MFD),
    "scale-log": (ORDERS, dict(ORDERS_MFD, scale="log")),
    "gene": (GENE, dict(paths=[path.split() for path in GENE_PATHS], weights=[27, 18, 9, 6, 5, 4, 2, 2], slacks=[0, 0, 3, 3, 1, 1, 0, 1])),
}


def main(folder=pathlib.Path(__file__).parent, width=380):
    for name, (G, arguments) in FIGURES.items():
        arguments = dict(arguments, flow_attr="flow", lowerbound_attr="lb", upperbound_attr="ub")
        if isinstance(arguments.get("paths"), str):
            arguments["paths"] = [list(path) for path in arguments["paths"].split()]
        if G in (NODES, NODES_CYCLE, GENE):
            arguments["flow_attr_origin"] = "node"
        if G in (NODES, NODES_CYCLE):
            arguments["discordance_tolerance"] = 0.1
        options = {"style": "tubes", "width": width, "scale": arguments.pop("scale", "linear"), "transparent": True}
        for theme in ("light", "dark"):
            fp.utils.draw(G, folder / f"{name}-{theme}.svg", **arguments, draw_options={**options, "theme": theme})


if __name__ == "__main__":
    main()

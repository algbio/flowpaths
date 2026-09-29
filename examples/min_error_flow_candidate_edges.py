import flowpaths as fp
import networkx as nx

# A splice graph in which the junction (a, c) was missed: node a receives 10 but sends only 5,
# and node c sends 5 but receives nothing.
graph = nx.DiGraph()
graph.add_edge("s", "a", flow=10)
graph.add_edge("a", "b", flow=5)
graph.add_edge("b", "t", flow=5)
graph.add_edge("s", "c", flow=0)
graph.add_edge("c", "t", flow=5)

# Without candidate edges, the minimum correction has error 10
model = fp.MinErrorFlow(graph, flow_attr="flow")
model.solve()
print("without candidates: error", model.get_solution()["error"])

# The candidate edges (a, c) and (b, c) may be added by the correction, each at a cost of 1 per unit of flow
# (the default) plus a fixed cost of 2 if it is used.
model = fp.MinErrorFlow(
    graph,
    flow_attr="flow",
    candidate_edges=[("a", "c"), ("b", "c")],
    candidate_edge_unit_cost=1,
    candidate_edge_fixed_cost=2,
)
model.solve()
if model.is_solved():
    solution = model.get_solution()
    print("with candidates: error", solution["error"], "objective", solution["objective_value"])
    print("added edges:", solution["added_edges"])  # {('a', 'c'): 5.0}
    corrected_graph = model.get_corrected_graph()
    print("corrected graph:", corrected_graph.edges(data=True))

    # The corrected graph (with the added edge) is a flow, and can be decomposed
    mfd_model = fp.MinFlowDecomp(corrected_graph, flow_attr="flow")
    mfd_model.solve()
    if mfd_model.is_solved():
        print(mfd_model.get_solution())

# A candidate edge with its own costs, which is too expensive to be used
model = fp.MinErrorFlow(graph, flow_attr="flow", candidate_edges={("a", "c"): {"unit_cost": 1, "fixed_cost": 6}})
model.solve()
print("expensive candidate: added edges", model.get_solution()["added_edges"])  # {}

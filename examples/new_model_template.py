######################
# A minimal new model, written as described in docs/adding-a-model.md: the core (AbstractPathModelDAG) gives it the
# solver, the k paths, the safety optimizations and the other optimizations of the core, through a few small hooks.
#
# The problem (k-Flow Decomposition maximizing the smallest weight): given a flow on the edges of a DAG and a number
# k, decompose the flow into k weighted s-t paths (for every edge, the weights of the paths through it sum up to its
# flow value), so that the smallest path weight is as large as possible.
#
# What the model declares, and what it gets from the core (see the table in docs/adding-a-model.md):
# - trusted_edges_for_safety (the edges with positive flow are in every solution): safe paths/sequences fixed to
#   paths, fixing edges to 0, and the other safety optimizations;
# - _exact_flow_edges() (the explained flow of an edge is its flow value in every solution): Khan et al.'s flow-safe
#   paths, the flowtigs, the excess-flow cuts, the weight-determining cuts, and the tight bounds on the products;
# - the products weight * edge variable, encoded with the core helper _encode_weight_product(): the edges fixed by
#   safety, and the weights fixed by the weight-determining cuts, are handled there;
# - supports_symmetry_breaking_weight_order (the free paths are interchangeable): the weight-order symmetry breaking;
# - supports_contraction (the terms of the model are encoded per edge of the contracted graph): unitig contraction;
# - is_valid_solution(): the core re-fits the weights if a solution of the solver is numerically invalid.
######################

import flowpaths as fp
import networkx as nx


class kMaxMinWeightFlowDecomp(fp.AbstractPathModelDAG):
    # The paths not fixed by safety are interchangeable, so the core can order them by weight
    supports_symmetry_breaking_weight_order = True
    # The flow terms are encoded on the edges of the model graph self.G_model (G or its unitig contraction)
    supports_contraction = True

    def __init__(self, G: nx.DiGraph, flow_attr: str, k: int, optimization_options: dict = None, solver_options: dict = None):
        self.stG = fp.stDAG(G)
        self.flow_attr = flow_attr
        self.edges_to_ignore = set(self.stG.source_sink_edges)
        self.w_max = max(self.stG.edges[e][flow_attr] for e in self.stG.edges() if e not in self.edges_to_ignore)
        self._solution = None

        options = dict(optimization_options or {})
        # The edges with positive flow appear in some path of every solution
        options["trusted_edges_for_safety"] = self.stG.get_non_zero_flow_edges(flow_attr=flow_attr, edges_to_ignore=self.edges_to_ignore)
        super().__init__(self.stG, k, optimization_options=options, solver_options=solver_options or {}, solve_statistics={})

        # The paths (edge_vars), the safety optimizations, the contraction, ...
        self.create_solver_and_paths()

        self.path_weights_vars = self.solver.add_variables(self.path_indexes, name_prefix="w", lb=0, ub=self.w_max, var_type="continuous")
        self.pi_vars = self.solver.add_variables(self.edge_indexes, name_prefix="pi", lb=0, ub=self.w_max, var_type="continuous")
        for (u, v) in self.G_model.edges():
            # The distinct flow values of the edges of G that the model edge (u, v) stands for (from _exact_flow_edges())
            flow_values = self._model_edge_exact_flow_values((u, v))
            if len(flow_values) == 0:
                continue
            for i in range(self.k):
                # pi_vars[(u, v, i)] == path_weights_vars[i] * edge_vars[(u, v, i)]
                self._encode_weight_product(
                    u, v, i, product_var=self.pi_vars[(u, v, i)], weight_var=self.path_weights_vars[i],
                    weight_ub=self.w_max, name=f"pi_u={u}_v={v}_i={i}",
                    product_ub=self._get_weight_product_ub((u, v), self.w_max))
            for index, f_u_v in enumerate(flow_values):
                self.solver.add_constraint(
                    self.solver.quicksum(self.pi_vars[(u, v, i)] for i in range(self.k)) == f_u_v, name=f"flow_u={u}_v={v}_{index}")

        # The core orders the free paths by weight (if optimize_with_symmetry_breaking_weight_order is set)
        self._apply_symmetry_breaking_weight_order(self.path_weights_vars)

        # Maximize the smallest weight z
        self.z = self.solver.add_variables(["z"], name_prefix="z", lb=0, ub=self.w_max, var_type="continuous")["z"]
        for i in range(self.k):
            self.solver.add_constraint(self.z <= self.path_weights_vars[i], name=f"z_i={i}")
        self.solver.set_objective(self.solver.quicksum([self.z]), sense="maximize")

    # ------------------------------------------------------------------ hooks of the core
    def _exact_flow_edges(self):
        # In every solution, the explained flow of every edge equals its flow value
        return {e: self.G.edges[e][self.flow_attr] for e in self.G.edges() if e not in self.edges_to_ignore}

    # ------------------------------------------------------------------ the four methods every model implements
    def get_solution(self):
        if self._solution is None:
            self.check_is_solved()
            weights = self.solver.get_values(self.path_weights_vars)
            self._solution = {"paths": self.get_solution_paths(), "weights": [weights[i] for i in range(self.k)]}
        return self._solution

    def get_objective_value(self):
        return min(self.get_solution()["weights"])

    def is_valid_solution(self, tolerance: float = 1e-3) -> bool:
        solution = self.get_solution()
        explained = {e: 0 for e in self.G.edges()}
        for path, weight in zip(solution["paths"], solution["weights"]):
            for e in zip(path[:-1], path[1:]):
                explained[e] += weight
        return all(abs(explained[e] - self.G.edges[e][self.flow_attr]) <= tolerance * self.k
                   for e in self.G.edges() if e not in self.edges_to_ignore)

    def get_lowerbound_k(self):
        return self.G.get_width(edges_to_ignore=list(self.edges_to_ignore))


def main():
    G = nx.DiGraph()
    G.add_edge("a", "b", flow=5)
    G.add_edge("a", "c", flow=4)
    G.add_edge("b", "d", flow=5)
    G.add_edge("c", "d", flow=4)
    G.add_edge("d", "e", flow=6)
    G.add_edge("d", "f", flow=3)

    model = kMaxMinWeightFlowDecomp(G, flow_attr="flow", k=3)
    model.solve()
    if model.is_solved():
        print(model.get_solution(), "smallest weight:", model.get_objective_value())
        print("optimizations applied:", sorted(model.solve_statistics["optimizations_applied"]))


if __name__ == "__main__":
    main()

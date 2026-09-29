"""Tests for the candidate edges of MinErrorFlow (`candidate_edges`): edges absent from the input graph that the correction
may add, with a cost per unit of flow and a fixed cost.

- Small hand-made instances with known optima (a missing edge restoring conservation, an expensive one, fixed vs unit cost,
  the sparsity term, cycles created by candidates, sources/sinks semantics, node-weighted graphs, few flow values).
- Brute force on small random graphs: for every subset S of the candidates, the fixed-subset problem is solved with the
  existing MinErrorFlow code (without candidates) on an auxiliary graph H = G + S + {SS, TT}, where SS -> v for every source
  (and additional start) v of G, v -> TT for every sink (and additional end) of G (so that the sources and sinks of G keep
  their role), and the edges of S have weight 0 and error scale factor equal to their unit cost (their L1 error is then
  exactly unit_cost * flow); the fixed costs of S are added. The optimum with candidates must be the minimum over S.
"""
import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp

HIGHS = {"external_solver": "highs"}
GUROBI = {"external_solver": "gurobi", "threads": 1}
TOL = 1e-5


def _gurobi_available():
    try:
        import gurobipy as gp
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        env.dispose()
        return True
    except Exception:
        return False


HAVE_GUROBI = _gurobi_available()
SOLVERS = [HIGHS] + ([GUROBI] if HAVE_GUROBI else [])
needs_gurobi = pytest.mark.skipif(not HAVE_GUROBI, reason="Gurobi not available")


def solve(G, **kwargs):
    kwargs.setdefault("flow_attr", "flow")
    model = fp.MinErrorFlow(G, **kwargs)
    model.solve()
    assert model.is_solved()
    return model, model.get_solution()


def graph(edges):
    G = nx.DiGraph()
    for u, v, f in edges:
        G.add_edge(u, v, flow=f)
    return G


def missing_edge_graph():
    # a has in-flow 10 and out-flow 5; c has in-flow 0 and out-flow 5: the missing edge (a, c) restores conservation.
    # Without it, the optimum error is 10 (5 on the path s-a-b-t, 5 on s-c-t).
    return graph([("s", "a", 10), ("a", "b", 5), ("b", "t", 5), ("s", "c", 0), ("c", "t", 5)])


# ----------------------------------------------------------------------------------------------------------------------
# Hand-made instances
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
def test_missing_edge_restores_conservation(solver, weight_type):
    G = missing_edge_graph()
    model, sol = solve(G, weight_type=weight_type, candidate_edges=[("a", "c"), ("b", "c")], solver_options=solver)
    assert sol["error"] == pytest.approx(0, abs=TOL)
    assert sol["objective_value"] == pytest.approx(5, abs=TOL)  # default unit cost 1
    assert set(sol["added_edges"]) == {("a", "c")}
    assert sol["added_edges"][("a", "c")] == pytest.approx(5, abs=TOL)
    assert sol["candidate_edges_cost"] == pytest.approx(5, abs=TOL)
    CG = sol["graph"]
    assert CG.has_edge("a", "c") and not CG.has_edge("b", "c")
    assert CG["a"]["c"]["flow"] == pytest.approx(5, abs=TOL)
    assert CG.graph["added_edges"] == [("a", "c")]
    assert isinstance(CG["a"]["c"]["flow"], weight_type)
    # The corrected graph is a flow, and the input graph is not modified
    for v in ["a", "b", "c"]:
        assert sum(CG[u][v]["flow"] for u in CG.predecessors(v)) == pytest.approx(sum(CG[v][w]["flow"] for w in CG.successors(v)), abs=TOL)
    assert not G.has_edge("a", "c")
    # MinFlowDecomp accepts the corrected graph
    mfd = fp.MinFlowDecomp(CG, flow_attr="flow", weight_type=weight_type, solver_options=solver)
    mfd.solve()
    assert mfd.is_solved()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("unit_cost,fixed_cost,used", [
    (1, 0, True), (1, 4, True), (1, 6, False), (0, 9.5, True), (0, 10.5, False), (1.5, 0, True), (2.5, 0, False), (1, 100, False),
])
def test_unit_vs_fixed_cost(solver, weight_type, unit_cost, fixed_cost, used):
    # Using (a, c) costs 5 * unit_cost + fixed_cost, not using it costs 10 (the error)
    G = missing_edge_graph()
    _, sol = solve(G, weight_type=weight_type, candidate_edges={("a", "c"): {"unit_cost": unit_cost, "fixed_cost": fixed_cost}},
                   solver_options=solver)
    expected = min(10, 5 * unit_cost + fixed_cost)
    assert sol["objective_value"] == pytest.approx(expected, abs=TOL)
    assert (("a", "c") in sol["added_edges"]) == used
    assert sol["graph"].has_edge("a", "c") == used
    assert sol["graph"].graph["added_edges"] == ([("a", "c")] if used else [])
    if not used:
        assert sol["error"] == pytest.approx(10, abs=TOL)
        assert sol["candidate_edges_cost"] == 0


@pytest.mark.parametrize("solver", SOLVERS)
def test_default_costs_and_dict_defaults(solver):
    G = missing_edge_graph()
    # The defaults apply to the list form, and to the keys missing from the dict form
    _, sol = solve(G, candidate_edges=[("a", "c")], candidate_edge_unit_cost=1, candidate_edge_fixed_cost=6, solver_options=solver)
    assert sol["added_edges"] == {} and sol["objective_value"] == pytest.approx(10, abs=TOL)
    _, sol = solve(G, candidate_edges={("a", "c"): {"unit_cost": 0}}, candidate_edge_fixed_cost=6, solver_options=solver)
    assert set(sol["added_edges"]) == {("a", "c")} and sol["objective_value"] == pytest.approx(6, abs=TOL)
    _, sol = solve(G, candidate_edges={("a", "c"): None}, candidate_edge_unit_cost=0.5, solver_options=solver)
    assert sol["objective_value"] == pytest.approx(2.5, abs=TOL)


@pytest.mark.parametrize("solver", SOLVERS)
def test_no_binaries_without_fixed_cost(solver):
    G = missing_edge_graph()
    model, _ = solve(G, candidate_edges=[("a", "c"), ("b", "c")], solver_options=solver)
    assert model.candidate_used_vars == {}
    model, _ = solve(G, candidate_edges={("a", "c"): {"fixed_cost": 1}, ("b", "c"): {}}, solver_options=solver)
    assert set(model.candidate_used_vars) == {("a", "c")}


def test_candidate_bound():
    # M_e = min(U, (B - F_e) / c_e), where B = 25 is the error of the zero flow (the sum of the weights)
    G = missing_edge_graph()
    model = fp.MinErrorFlow(G, flow_attr="flow", candidate_edges={("a", "c"): {"unit_cost": 2, "fixed_cost": 4},
                                                                    ("b", "c"): {"unit_cost": 0, "fixed_cost": 31},
                                                                    ("a", "t"): {"unit_cost": 0}})
    assert model._candidate_objective_bound == pytest.approx(25)
    assert model._candidate_ub[("a", "c")] == pytest.approx(10.5, rel=1e-5)
    assert model._candidate_ub[("b", "c")] == 0
    assert model._candidate_ub[("a", "t")] == model.ub
    model.solve()
    # The free candidate (a, t) takes the excess of a; c keeps an error of 5
    sol = model.get_solution()
    assert sol["objective_value"] == pytest.approx(5, abs=TOL) and model.get_objective_value() == pytest.approx(5, abs=TOL)
    assert set(sol["added_edges"]) == {("a", "t")}


@pytest.mark.parametrize("solver", SOLVERS)
def test_sparsity_counts_candidate_flow(solver):
    # With the candidate (a, c) (unit cost 0): error 0, flow value 10 (5 through b, 5 through the candidate);
    # without it: error 10, flow value 5. The sparsity term penalizes the flow value, which includes the flow on the candidate.
    G = missing_edge_graph()
    lam = 0.3
    _, sol = solve(G, sparsity_lambda=lam, candidate_edges={("a", "c"): {"unit_cost": 0}}, solver_options=solver)
    assert sol["objective_value"] == pytest.approx(lam * 10, abs=TOL)
    assert set(sol["added_edges"]) == {("a", "c")}
    CG = sol["graph"]
    flow_value = sum(CG[u][v]["flow"] for u, v in CG.edges() if CG.in_degree(u) == 0)
    assert flow_value == pytest.approx(10, abs=TOL)
    # With lambda = 3, using the candidate costs 3 * 10 = 30, while the zero flow costs 25 (the optimum)
    _, sol = solve(G, sparsity_lambda=3, candidate_edges={("a", "c"): {"unit_cost": 0}}, solver_options=solver)
    assert sol["added_edges"] == {}
    assert sol["objective_value"] == pytest.approx(25, abs=TOL)


@pytest.mark.parametrize("solver", SOLVERS)
def test_candidate_creating_cycle(solver):
    # a has in 5, out 10; b has in 10, out 5: the candidate (b, a) closes the cycle a-b-a and carries 5
    G = graph([("s", "a", 5), ("a", "b", 10), ("b", "t", 5)])
    with pytest.raises(ValueError, match="cycle"):
        fp.MinErrorFlow(G, flow_attr="flow", candidate_edges=[("b", "a")])
    with pytest.raises(ValueError, match="sparsity_lambda"):
        fp.MinErrorFlow(G, flow_attr="flow", candidate_edges=[("b", "a")], allow_candidate_cycles=True, sparsity_lambda=0.1)
    model, sol = solve(G, candidate_edges={("b", "a"): {"unit_cost": 0.5}}, allow_candidate_cycles=True, solver_options=solver)
    assert not model.is_acyclic
    assert sol["objective_value"] == pytest.approx(2.5, abs=TOL)
    assert sol["added_edges"] == pytest.approx({("b", "a"): 5})
    assert not nx.is_directed_acyclic_graph(sol["graph"])
    # With unit cost 2, the candidate is not used (error 5 < 10)
    _, sol = solve(G, candidate_edges={("b", "a"): {"unit_cost": 2}}, allow_candidate_cycles=True, solver_options=solver)
    assert sol["added_edges"] == {} and sol["objective_value"] == pytest.approx(5, abs=TOL)
    # A candidate edge that does not create a cycle is accepted without the option
    model, _ = solve(G, candidate_edges=[("s", "b")], solver_options=solver)
    assert model.is_acyclic


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("cyclic", [False, True])
def test_sources_and_sinks_keep_their_role(solver, cyclic):
    # u has an excess of 5 (a -> u is 5, u -> t is 0). The candidate (u, s) enters the source s: s may still start flow,
    # but it does not become a node where flow can end, so the flow on (u, s) must continue on s -> t (weight 0): the error
    # stays 5. Similarly, w has a deficit of 5 (r -> w is 0, w -> z is 5), and the candidate (q, w) leaves the sink q: q
    # does not become a node where flow can start, so the flow on (q, w) must come from p -> q (weight 0).
    edges = [("a", "u", 5), ("u", "t", 0), ("s", "t", 0), ("p", "q", 0), ("r", "w", 0), ("w", "z", 5)]
    if cyclic:
        edges += [("x", "y", 1), ("y", "x", 1)]  # a separate cycle, so that the cyclic code path is used
    G = graph(edges)
    candidates = {("u", "s"): {"unit_cost": 0}, ("q", "w"): {"unit_cost": 0}}
    model, sol = solve(G, candidate_edges=candidates, solver_options=solver)
    assert model.is_acyclic != cyclic
    assert sol["objective_value"] == pytest.approx(10, abs=TOL)
    # With additional_ends=["s"] and additional_starts=["q"] (acyclic only), s may end flow and q may start flow,
    # and the candidates fix u and w
    if not cyclic:
        _, sol = solve(G, candidate_edges=candidates, additional_ends=["s"], solver_options=solver)
        assert sol["objective_value"] == pytest.approx(5, abs=TOL)
        assert ("u", "s") in sol["added_edges"]
        _, sol = solve(G, candidate_edges=candidates, additional_ends=["s"], additional_starts=["q"], solver_options=solver)
        assert sol["objective_value"] == pytest.approx(0, abs=TOL)
        assert sol["added_edges"] == pytest.approx({("u", "s"): 5, ("q", "w"): 5})


@pytest.mark.parametrize("solver", SOLVERS)
def test_cyclic_input_graph(solver):
    # A graph with a cycle a-b-a; the candidate (c, d) restores conservation at c and d
    G = graph([("s", "a", 5), ("a", "b", 7), ("b", "a", 2), ("b", "c", 5), ("c", "t", 2), ("s", "d", 0), ("d", "t", 3)])
    model, sol = solve(G, candidate_edges=[("c", "d")], solver_options=solver)
    assert not model.is_acyclic
    assert sol["error"] == pytest.approx(0, abs=TOL)
    assert sol["added_edges"] == pytest.approx({("c", "d"): 3})


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
def test_node_weighted(solver, weight_type):
    # a has weight 10 but only 5 can leave through b; c (a source) has weight 5; the candidate edge (a, c)
    # (no weight of its own) carries 5 from a to c
    G = nx.DiGraph()
    for v, f in [("s", 10), ("a", 10), ("b", 5), ("c", 5), ("t", 10)]:
        G.add_node(v, flow=f)
    G.add_edges_from([("s", "a"), ("a", "b"), ("b", "t"), ("c", "t")])
    _, sol = solve(G, flow_attr_origin="node", weight_type=weight_type, candidate_edges=[("a", "c")], solver_options=solver)
    assert sol["error"] == pytest.approx(0, abs=TOL)
    assert sol["objective_value"] == pytest.approx(5, abs=TOL)
    assert sol["added_edges"] == pytest.approx({("a", "c"): 5})
    CG = sol["graph"]
    assert CG.has_edge("a", "c") and CG.edges["a", "c"] == {}
    assert CG.graph["added_edges"] == [("a", "c")]
    assert {v: CG.nodes[v]["flow"] for v in CG} == pytest.approx({"s": 10, "a": 10, "b": 5, "c": 5, "t": 10})
    # Without the candidate the error is 10
    _, sol = solve(G, flow_attr_origin="node", weight_type=weight_type, solver_options=solver)
    assert sol["error"] == pytest.approx(10, abs=TOL)
    # An expensive candidate is not used
    _, sol = solve(G, flow_attr_origin="node", weight_type=weight_type, candidate_edges=[("a", "c")],
                   candidate_edge_fixed_cost=20, solver_options=solver)
    assert sol["added_edges"] == {} and not sol["graph"].has_edge("a", "c")


@pytest.mark.parametrize("solver", SOLVERS)
def test_additional_starts_with_candidates(solver):
    # b has in 2, out 7: as an additional start it can emit the extra 5; alternatively the candidate (x, b) brings 5 from x,
    # which has an excess of 5
    G = graph([("s", "a", 2), ("a", "b", 2), ("b", "t", 7), ("s2", "x", 5), ("x", "y", 0), ("y", "t2", 0)])
    _, sol = solve(G, candidate_edges={("x", "b"): {"unit_cost": 0.2}}, solver_options=solver)
    assert sol["objective_value"] == pytest.approx(1, abs=TOL)
    assert sol["added_edges"] == pytest.approx({("x", "b"): 5})
    _, sol = solve(G, candidate_edges={("x", "b"): {"unit_cost": 0.2}}, additional_starts=["b"], additional_ends=["x"], solver_options=solver)
    assert sol["objective_value"] == pytest.approx(0, abs=TOL)
    assert sol["added_edges"] == {}


@pytest.mark.parametrize("solver", SOLVERS)
def test_elements_to_ignore_and_error_scaling(solver):
    G = missing_edge_graph()
    # Ignoring (s, a) and (c, t) leaves their values free: the error is 0 without the candidate
    _, sol = solve(G, candidate_edges=[("a", "c")], elements_to_ignore=[("s", "a"), ("c", "t")], solver_options=solver)
    assert sol["objective_value"] == pytest.approx(0, abs=TOL) and sol["added_edges"] == {}
    # With error scale 0.1 on all edges, the error without the candidate is 1 < 5
    scaling = {e: 0.1 for e in G.edges()}
    _, sol = solve(G, candidate_edges=[("a", "c")], error_scaling=scaling, solver_options=solver)
    assert sol["objective_value"] == pytest.approx(1, abs=TOL) and sol["added_edges"] == {}
    _, sol = solve(G, candidate_edges={("a", "c"): {"unit_cost": 0.1}}, error_scaling=scaling, solver_options=solver)
    assert sol["objective_value"] == pytest.approx(0.5, abs=TOL) and set(sol["added_edges"]) == {("a", "c")}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
def test_l2(solver, weight_type):
    G = missing_edge_graph()
    # With unit cost 0, the candidate makes the squared error 0
    _, sol = solve(G, error_norm="l2", weight_type=weight_type, candidate_edges={("a", "c"): {"unit_cost": 0}}, solver_options=solver)
    assert sol["objective_value"] == pytest.approx(0, abs=1e-4)
    assert sol["added_edges"] == pytest.approx({("a", "c"): 5}, abs=1e-3)
    # With unit cost 1: minimize over y of the squared error with (a, c) = y plus y (both solvers agree, see the cross-check below)
    _, sol = solve(G, error_norm="l2", weight_type=weight_type, candidate_edges=[("a", "c")], solver_options=solver)
    expected = 5.0 if weight_type == int else 4.785714285714
    assert sol["objective_value"] == pytest.approx(expected, abs=1e-4)


@needs_gurobi
@pytest.mark.parametrize("weight_type", [int, float])
def test_l2_fixed_cost_gurobi(weight_type):
    G = missing_edge_graph()
    with pytest.raises(ValueError, match="gurobi"):
        fp.MinErrorFlow(G, flow_attr="flow", error_norm="l2", candidate_edges=[("a", "c")], candidate_edge_fixed_cost=1)
    # The squared error without the candidate: min 2(x-5)^2 + (x-10)^2 + y^2 + (y-5)^2 = 50/3 + 12.5 (float), 17 + 13 (int)
    no_candidate = 50 / 3 + 12.5 if weight_type == float else 30
    for F, used in [(1, True), (40, False)]:
        _, sol = solve(G, error_norm="l2", weight_type=weight_type, solver_options=GUROBI,
                       candidate_edges={("a", "c"): {"unit_cost": 0, "fixed_cost": F}})
        assert sol["objective_value"] == pytest.approx(F if used else no_candidate, abs=1e-4)
        assert (("a", "c") in sol["added_edges"]) == used


@pytest.mark.parametrize("solver", SOLVERS)
def test_few_flow_values(solver):
    # The second model is really solved (bug: the first solution was returned)
    G = graph([("s", "a", 7), ("s", "b", 7), ("a", "b", 2), ("a", "c", 4), ("b", "c", 9), ("c", "d", 7), ("c", "t", 7), ("d", "t", 6)])
    _, sol = solve(G, weight_type=int, few_flow_values_epsilon=3, solver_options=solver)
    values = {d["flow"] for *_, d in sol["graph"].edges(data=True)}
    assert len(values) <= 2
    assert sol["objective_value"] <= (1 + 3) * 2 + TOL
    assert sol["objective_value"] == pytest.approx(sol["error"], abs=TOL)
    # Node-weighted graphs (bug: KeyError); the error is that of the returned flow values (the error variables of the
    # second model are only lower bounds): one flow value, 9, with error 1 + 2 + 4 + 0 = 7 = the optimum
    H = nx.DiGraph()
    for v, f in [("s", 10), ("a", 7), ("b", 5), ("t", 9)]:
        H.add_node(v, flow=f)
    H.add_edges_from([("s", "a"), ("a", "b"), ("b", "t")])
    model, sol = solve(H, flow_attr_origin="node", few_flow_values_epsilon=0.5, solver_options=solver)
    flows = dict(sol["graph"].nodes(data="flow"))
    assert len(set(flows.values())) == 1
    assert sol["error"] == pytest.approx(sum(abs(flows[v] - H.nodes[v]["flow"]) for v in H), abs=TOL)
    assert sol["error"] <= 1.5 * 7 + TOL and sol["objective_value"] == pytest.approx(sol["error"], abs=TOL)
    # With candidate edges
    G = missing_edge_graph()
    model, sol = solve(G, weight_type=int, few_flow_values_epsilon=0.5, candidate_edges={("a", "c"): {"fixed_cost": 1}, ("b", "c"): {}},
                       solver_options=solver)
    assert sol["objective_value"] <= 1.5 * 6 + TOL
    assert sol["objective_value"] == pytest.approx(sol["error"] + sol["candidate_edges_cost"], abs=TOL)
    CG = sol["graph"]
    assert model.solve_statistics["few_flow_values_number"] >= len({d["flow"] for *_, d in CG.edges(data=True) if d["flow"] > 0})


def test_validation():
    G = missing_edge_graph()
    bad = [
        dict(candidate_edges=[("a", "zz")]),
        dict(candidate_edges=[("a", "a")]),
        dict(candidate_edges=[("a", "b")]),
        dict(candidate_edges=[("a", "c"), ("a", "c")]),
        dict(candidate_edges=[("a", "c", 1)]),
        dict(candidate_edges="ac"),
        dict(candidate_edges={("a", "c"): {"cost": 1}}),
        dict(candidate_edges={("a", "c"): {"unit_cost": -1}}),
        dict(candidate_edges=[("a", "c")], candidate_edge_fixed_cost=float("inf")),
        dict(candidate_edges=[("a", "c")], candidate_edge_unit_cost=-0.5),
        dict(candidate_edges=[("a", "c")], elements_to_ignore=[("a", "c")]),
        dict(candidate_edges=[("a", "c")], error_scaling={("a", "c"): 0.5}),
        dict(candidate_edges=[("a", "c")], error_norm="l2_normalized"),
        dict(candidate_edges=[("a", "c")], candidate_edge_fixed_cost=1, error_norm="l2", solver_options=HIGHS),
    ]
    for kwargs in bad:
        with pytest.raises(ValueError):
            fp.MinErrorFlow(G, flow_attr="flow", **kwargs)
    with pytest.raises(ValueError):
        fp.MinErrorFlow(G, flow_attr="flow", error_norm="l2_normalized", few_flow_values_epsilon=0.1)
    # No candidates: the solution has an empty added_edges, and the graph has no added_edges attribute
    for empty in [None, [], {}]:
        _, sol = solve(G, candidate_edges=empty)
        assert sol["added_edges"] == {} and "added_edges" not in sol["graph"].graph


# ----------------------------------------------------------------------------------------------------------------------
# Brute force on small random graphs
# ----------------------------------------------------------------------------------------------------------------------

def oracle(G, subset, costs, flow_attr_origin="edge", additional_starts=(), additional_ends=(), **kwargs):
    """The optimum with the candidate edges of `subset` forced to be present (paying their fixed costs), computed with
    MinErrorFlow without candidate edges on H = G + subset + {SS, TT} (see the module docstring)."""
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes(data=True))
    H.add_edges_from(G.edges(data=True))
    ignore = []
    starts = [v for v in G if G.in_degree(v) == 0 or v in additional_starts]
    ends = [v for v in G if G.out_degree(v) == 0 or v in additional_ends]
    if flow_attr_origin == "edge":
        for v in starts:
            H.add_edge("SS", v)
            ignore.append(("SS", v))
        for v in ends:
            H.add_edge(v, "TT")
            ignore.append((v, "TT"))
        scaling = {}
        for e in subset:
            H.add_edge(*e, flow=0)
            scaling[e] = costs[e]["unit_cost"]
        kwargs.update(elements_to_ignore=ignore, error_scaling=scaling)
    else:
        # Node-weighted: SS and TT have no weight (ignored), and the edges have no weight (candidates must have unit cost 0)
        H.add_node("SS")
        H.add_node("TT")
        H.add_edges_from(("SS", v) for v in starts)
        H.add_edges_from((v, "TT") for v in ends)
        assert all(costs[e]["unit_cost"] == 0 for e in subset)
        H.add_edges_from(subset)
    model = fp.MinErrorFlow(H, flow_attr="flow", flow_attr_origin=flow_attr_origin, **kwargs)
    model.solve()
    assert model.is_solved()
    return model.get_solution()["objective_value"] + sum(costs[e]["fixed_cost"] for e in subset)


def random_instance(rng, n, acyclic, flow_attr_origin="edge", unit_costs=(0, 0.25, 0.5, 1), fixed_costs=(0, 0, 0.5, 1, 3), num_candidates=4,
                    weight_type=int):
    nodes = [f"v{i}" for i in range(n)]
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    for i in range(n):
        for j in range(n):
            if i != j and (i < j or not acyclic) and rng.random() < (0.45 if i < j else 0.12):
                G.add_edge(nodes[i], nodes[j])
    w = (lambda: rng.randint(0, 9)) if weight_type == int else (lambda: round(rng.uniform(0, 9), 3))
    if flow_attr_origin == "edge":
        for e in G.edges():
            G.edges[e]["flow"] = w()
    else:
        for v in G.nodes():
            G.nodes[v]["flow"] = w()
    non_edges = [(nodes[i], nodes[j]) for i in range(n) for j in range(n)
                 if i != j and (i < j or not acyclic) and not G.has_edge(nodes[i], nodes[j])]
    rng.shuffle(non_edges)
    candidates = {e: {"unit_cost": rng.choice(unit_costs), "fixed_cost": rng.choice(fixed_costs)} for e in non_edges[:num_candidates]}
    return G, candidates


def check_brute_force(G, candidates, solver, **kwargs):
    model, sol = solve(G, candidate_edges=candidates, solver_options=solver, **kwargs)
    kwargs.pop("allow_candidate_cycles", None)
    best = min(oracle(G, list(S), candidates, solver_options=solver, **kwargs)
               for r in range(len(candidates) + 1) for S in itertools.combinations(candidates, r))
    assert sol["objective_value"] == pytest.approx(best, abs=1e-5, rel=1e-6)
    # The added edges, with their flows, are in the corrected graph; the objective is the error plus the costs (and sparsity)
    CG = sol["graph"]
    assert set(CG.edges()) == set(G.edges()) | set(sol["added_edges"])
    if kwargs.get("flow_attr_origin", "edge") == "edge" and kwargs.get("sparsity_lambda", 0) == 0 and kwargs.get("error_norm", "l1") == "l1":
        for e, y in sol["added_edges"].items():
            assert CG.edges[e]["flow"] == y
        assert sol["objective_value"] == pytest.approx(sol["error"] + sol["candidate_edges_cost"], abs=1e-5, rel=1e-6)
    return model, sol


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("seed", range(12))
def test_brute_force_dag(solver, weight_type, seed):
    rng = random.Random(1000 * seed + (weight_type == int))
    G, candidates = random_instance(rng, rng.randint(4, 7), acyclic=True, weight_type=weight_type)
    if G.number_of_edges() == 0:
        return
    check_brute_force(G, candidates, solver, weight_type=weight_type)
    # With the sparsity term, and with additional starts/ends
    check_brute_force(G, candidates, solver, weight_type=weight_type, sparsity_lambda=0.4)
    nodes = list(G.nodes())
    check_brute_force(G, candidates, solver, weight_type=weight_type, additional_starts=[rng.choice(nodes)],
                      additional_ends=[rng.choice(nodes)])


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(12))
def test_brute_force_cycles(solver, seed):
    # Graphs with cycles, and acyclic graphs whose candidate edges may create cycles
    rng = random.Random(2000 + seed)
    acyclic = seed % 2 == 0
    G, _ = random_instance(rng, rng.randint(4, 6), acyclic=acyclic)
    if G.number_of_edges() == 0:
        return
    nodes = list(G.nodes())
    non_edges = [(u, v) for u in nodes for v in nodes if u != v and not G.has_edge(u, v)]
    rng.shuffle(non_edges)
    candidates = {e: {"unit_cost": rng.choice((0, 0.25, 0.5, 1)), "fixed_cost": rng.choice((0, 0.5, 1, 3))} for e in non_edges[:4]}
    check_brute_force(G, candidates, solver, allow_candidate_cycles=True)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(6))
def test_brute_force_node_weighted(solver, seed):
    rng = random.Random(3000 + seed)
    G, candidates = random_instance(rng, rng.randint(4, 6), acyclic=seed % 3 != 0, flow_attr_origin="node", unit_costs=(0,),
                                    fixed_costs=(0.25, 0.5, 2))
    check_brute_force(G, candidates, solver, flow_attr_origin="node", allow_candidate_cycles=True)


@needs_gurobi
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("seed", range(5))
def test_brute_force_l2_fixed_costs(weight_type, seed):
    # "l2" with unit cost 0 and positive fixed costs (a MIQP, Gurobi): the candidate edges of the oracle have error scale 0
    rng = random.Random(4000 + seed)
    G, candidates = random_instance(rng, rng.randint(4, 6), acyclic=True, unit_costs=(0,), fixed_costs=(1, 5, 20), weight_type=weight_type)
    if G.number_of_edges() == 0:
        return
    check_brute_force(G, candidates, GUROBI, weight_type=weight_type, error_norm="l2")


@needs_gurobi
@pytest.mark.parametrize("weight_type", [int, float])
@pytest.mark.parametrize("seed", range(6))
def test_solvers_agree(weight_type, seed):
    # Cross-check HiGHS and Gurobi, including "l2" with unit costs (for which there is no brute-force oracle)
    rng = random.Random(5000 + seed)
    G, candidates = random_instance(rng, rng.randint(4, 7), acyclic=True, weight_type=weight_type, fixed_costs=(0,))
    if G.number_of_edges() == 0:
        return
    for kwargs in [dict(), dict(error_norm="l2"), dict(sparsity_lambda=0.3), dict(few_flow_values_epsilon=0.2)]:
        if "few_flow_values_epsilon" in kwargs:
            # the second model optimizes the number of flow values: compare it
            values = []
            for s in (HIGHS, GUROBI):
                model, _ = solve(G, weight_type=weight_type, candidate_edges=candidates, solver_options=s, **kwargs)
                values.append(model.solve_statistics.get("few_flow_values_number"))
            if values[0] is not None and values[1] is not None:
                assert values[0] == pytest.approx(values[1], abs=1e-6)
            continue
        objectives = [solve(G, weight_type=weight_type, candidate_edges=candidates, solver_options=s, **kwargs)[1]["objective_value"]
                      for s in (HIGHS, GUROBI)]
        assert objectives[0] == pytest.approx(objectives[1], abs=1e-4, rel=1e-5)

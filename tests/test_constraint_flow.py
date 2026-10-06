"""
The k-independent feasibility check of subpath constraints (flowpaths/utils/constraintflow.py), its use in MinFlowDecomp
(`check_constraint_flow_feasibility`) and in MinErrorFlow (`subpath_constraints`), and the k range of MinFlowDecomp with
subpath constraints.

Regression: R9 SIRV3 of the SIRV study (notes/30). MinErrorFlow(l1, subpath_constraints) set the node weights so that
the edge 14 -> 9 carries exactly 1 unit, while the read constraints 19-14-9-4-2-23 and 19-14-9-21 both use it and then
diverge: MinFlowDecomp with the constraints was infeasible for every k, and its loop over k climbed until the 60 s
time limit (HiGHS and Gurobi).
"""
import itertools
import time

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import constraintflow

SOLVERS = ["highs", "gurobi"]

SIRV3_WEIGHTS = {'0': 57, '1': 53, '2': 25, '3': 21, '4': 25, '5': 13, '6': 10, '7': 9, '8': 8, '9': 6, '10': 5, '11': 5,
                 '12': 4, '13': 3, '14': 3, '15': 1, '16': 9, '17': 42, '18': 10, '19': 3, '20': 1, '21': 1, '22': 5,
                 '23': 29, '24': 53, '25': 16}
# The corrected weights of MinErrorFlow(l1, subpath_constraints) at dev/all 38b0959
SIRV3_L1_WEIGHTS = {'0': 53, '1': 53, '2': 13, '3': 3, '4': 13, '5': 5, '6': 1, '7': 9, '8': 8, '9': 7, '10': 5, '11': 5,
                    '12': 5, '13': 3, '14': 6, '15': 3, '16': 9, '17': 53, '18': 5, '19': 6, '20': 3, '21': 1, '22': 5,
                    '23': 14, '24': 53, '25': 3}
SIRV3_EDGES = [('0', '1'), ('1', '24'), ('2', '23'), ('3', '25'), ('4', '2'), ('5', '11'), ('6', '23'), ('7', '9'),
               ('7', '3'), ('8', '4'), ('8', '6'), ('9', '4'), ('9', '12'), ('9', '21'), ('10', '4'), ('11', '22'),
               ('12', '10'), ('13', '8'), ('14', '8'), ('14', '9'), ('15', '13'), ('16', '7'), ('17', '0'), ('18', '5'),
               ('19', '14'), ('20', '15')]
SIRV3_CONSTRAINTS = [['17', '0', '1', '24'], ['3', '25'], ['4', '2', '23'], ['18', '5'], ['17', '0'],
                     ['16', '7', '3', '25'], ['6', '23'], ['18', '5', '11', '22'], ['1', '24'], ['13', '8', '6', '23'],
                     ['16', '7'], ['8', '6', '23'], ['9', '4', '2', '23'], ['12', '10', '4', '2', '23'], ['4'],
                     ['2', '23'], ['19', '14', '8', '4', '2', '23'], ['20', '15', '13', '8', '6', '23'],
                     ['19', '14', '9', '4', '2', '23'], ['19', '14', '9', '21'], ['16', '7', '9', '12', '10', '4', '2', '23'],
                     ['11', '22'], ['8'], ['9', '12', '10', '4', '2', '23'], ['8', '4', '2', '23'], ['10', '4', '2', '23']]


def skip_if_missing(solver):
    if solver == "gurobi":
        pytest.importorskip("gurobipy")


def node_graph(weights, edges):
    G = nx.DiGraph()
    for v, w in weights.items():
        G.add_node(v, flow=w)
    G.add_edges_from(edges)
    return G


def small_graph():
    # p (2) -> r, p -> z (1); q (1) -> r; r (2) -> x (1), r -> y (1). Conservation forces 1 unit on p -> r (r gets 1
    # from q), but the constraints p-r-x and p-r-y both use p -> r and then diverge: they need 2 units there.
    return node_graph({"p": 2, "q": 1, "r": 2, "x": 1, "y": 1, "z": 1},
                      [("p", "r"), ("p", "z"), ("q", "r"), ("r", "x"), ("r", "y")])


SMALL_CONSTRAINTS = [["p", "r", "x"], ["p", "r", "y"]]


def mfd(G, constraints, solver, time_limit=60, options=None):
    model = fp.MinFlowDecomp(G, "flow", flow_attr_origin="node", weight_type=int, subpath_constraints=constraints,
                             optimization_options=options if options is not None else {"mode": "auto"},
                             solver_options={"external_solver": solver, "threads": 1, "time_limit": time_limit})
    start = time.perf_counter()
    model.solve()
    return model, time.perf_counter() - start


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("options", [{"mode": "auto"}, {}])
def test_mfd_infeasible_constraints_detected(solver, options):
    skip_if_missing(solver)
    model, elapsed = mfd(small_graph(), SMALL_CONSTRAINTS, solver, options=options)
    assert not model.is_solved()
    assert model.solve_statistics["constraint_flow_check"].startswith("infeasible")
    assert elapsed < 5
    # Each constraint alone is feasible
    for constraint in SMALL_CONSTRAINTS:
        model, _ = mfd(small_graph(), [constraint], solver, options=options)
        assert model.is_solved()
        assert model.solve_statistics["constraint_flow_check"] == "feasible"


@pytest.mark.parametrize("solver", SOLVERS)
def test_sirv3_l1_corrected_graph_is_infeasible_at_once(solver):
    skip_if_missing(solver)
    G = node_graph(SIRV3_L1_WEIGHTS, SIRV3_EDGES)
    model, elapsed = mfd(G, SIRV3_CONSTRAINTS, solver)
    assert not model.is_solved()
    assert elapsed < 5   # it hit the 60 s time limit before
    # Without one of the two diverging constraints, it is solved
    model, _ = mfd(G, [c for c in SIRV3_CONSTRAINTS if c != ['19', '14', '9', '21']], solver)
    assert model.is_solved()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("norm", ["l1", "l2"])
def test_min_error_flow_keeps_room_for_incompatible_constraints(solver, norm):
    skip_if_missing(solver)
    for G, constraints in [(small_graph(), SMALL_CONSTRAINTS), (node_graph(SIRV3_WEIGHTS, SIRV3_EDGES), SIRV3_CONSTRAINTS)]:
        mef = fp.MinErrorFlow(G, "flow", flow_attr_origin="node", weight_type=int, error_norm=norm,
                              subpath_constraints=constraints, solver_options={"external_solver": solver, "threads": 1})
        mef.solve()
        assert mef.is_solved()
        corrected = mef.get_corrected_graph()
        model, elapsed = mfd(corrected, constraints, solver)
        assert model.is_solved()
        assert model.is_valid_solution()
        assert elapsed < 10


def test_edge_multiplicities_gapped_constraints():
    G = small_graph()
    N = fp.NodeExpandedDiGraph(G, node_flow_attr="flow")
    internal = N.get_expanded_subpath_constraints(SMALL_CONSTRAINTS)
    mult = constraintflow.edge_multiplicities(N, internal)
    # The gap p.1 -> r.0 of the node constraints has a unique path, used by both diverging constraints
    assert mult[("p.1", "r.0")] == 2 and mult[("p.0", "p.1")] == 2 and mult[("r.0", "r.1")] == 2
    assert mult[("r.1", "x.0")] == 1 and mult[("x.0", "x.1")] == 1
    # Compatible constraints (one path contains both) do not add up
    mult = constraintflow.edge_multiplicities(N, N.get_expanded_subpath_constraints([["p", "r"], ["r", "x"]]))
    assert max(mult.values()) == 1
    # A gap with two paths is not filled: the gap a-d of a -> b -> d, a -> c -> d need not use a -> b
    H = nx.DiGraph([("s", "a"), ("a", "b"), ("b", "d"), ("a", "c"), ("c", "d"), ("d", "e"), ("d", "f")])
    mult = constraintflow.edge_multiplicities(H, [[("s", "a"), ("d", "e")], [("s", "a"), ("d", "f")]])
    assert mult[("s", "a")] == 2 and ("a", "b") not in mult and ("b", "d") not in mult


@pytest.mark.parametrize("solver", SOLVERS)
def test_mfd_k_range_with_constraints(solver):
    # 4 stages of (v_i -> v_i+1, v_i -> a_i -> v_i+1): 12 edges, 16 s-t paths, all of them constraints, weight 1
    # each. The minimum decomposition has 16 > 12 paths; the loop over k used to stop at k = number of edges.
    skip_if_missing(solver)
    stages = 4
    G = nx.DiGraph()
    for i in range(stages):
        G.add_edges_from([(f"v{i}", f"v{i+1}"), (f"v{i}", f"a{i}"), (f"a{i}", f"v{i+1}")])
    paths = []
    for choice in itertools.product([0, 1], repeat=stages):
        path = []
        for i, c in enumerate(choice):
            path += [(f"v{i}", f"v{i+1}")] if c == 0 else [(f"v{i}", f"a{i}"), (f"a{i}", f"v{i+1}")]
        paths.append(path)
    for e in G.edges():
        G.edges[e]["flow"] = sum(e in p for p in paths)
    model = fp.MinFlowDecomp(G, "flow", weight_type=int, subpath_constraints=paths, optimization_options={"mode": "auto"},
                             solver_options={"external_solver": solver, "threads": 1, "time_limit": 60})
    model.solve()
    assert model.is_solved()
    assert len(model.get_solution()["paths"]) == 16
    assert model.is_valid_solution()


def test_option_off_and_partial_coverage_skip_the_check():
    model = fp.MinFlowDecomp(small_graph(), "flow", flow_attr_origin="node", weight_type=int,
                             subpath_constraints=SMALL_CONSTRAINTS,
                             optimization_options={"check_constraint_flow_feasibility": False},
                             solver_options={"threads": 1, "time_limit": 5})
    model.solve()
    assert not model.is_solved()
    assert "constraint_flow_check" not in model.solve_statistics
    # With partial coverage, the check does not apply (a path may cover half of a constraint)
    model = fp.MinFlowDecomp(small_graph(), "flow", flow_attr_origin="node", weight_type=int,
                             subpath_constraints=SMALL_CONSTRAINTS, subpath_constraints_coverage=0.5,
                             solver_options={"threads": 1, "time_limit": 5})
    model.solve()
    assert "constraint_flow_check" not in model.solve_statistics

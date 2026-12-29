"""Equal-flow splits (flowpaths/utils/equalflowsplits.py) and the option optimize_with_equal_flow_splits of MinFlowDecomp."""
import collections
import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import equalflowsplits, solverwrapper as sw

from test_cpsat_backend import GUROBI_OK, ORTOOLS

SOLVERS = ["highs"] + (["cpsat"] if ORTOOLS else []) + (["gurobi"] if GUROBI_OK else [])
NEVER_FIRST = {"equal_flow_splits_start_time": 0}  # the split graphs are used at every k


def random_flow(rng, num_nodes=(5, 9), num_paths=(3, 8), max_weight=12):
    n = rng.randint(*num_nodes)
    G = nx.DiGraph()
    for _ in range(rng.randint(*num_paths)):
        path = ["0"] + [str(v) for v in sorted(rng.sample(range(1, n - 1), rng.randint(1, n - 2)))] + [str(n - 1)]
        weight = rng.randint(1, max_weight)
        for u, v in zip(path, path[1:]):
            G.add_edge(u, v, flow=(G[u][v]["flow"] if G.has_edge(u, v) else 0) + weight)
    return G


def brute_force_blocks(ins, outs):
    """The blocks from the definition: the balanced pairs are all unions of t >= 2 disjoint blocks."""
    subsets = lambda flows: [frozenset(c) for r in range(1, len(flows) + 1) for c in itertools.combinations(range(len(flows)), r)]
    pairs = {(a, b) for a in subsets(ins) for b in subsets(outs) if sum(ins[i] for i in a) == sum(outs[j] for j in b)}
    minimal = [p for p in pairs if not any(q != p and q[0] <= p[0] and q[1] <= p[1] for q in pairs)]
    unions = set()
    for r in range(1, len(minimal) + 1):
        for chosen in itertools.combinations(minimal, r):
            unions.add((frozenset().union(*(a for a, _ in chosen)), frozenset().union(*(b for _, b in chosen))))
    partition = (sum(len(a) for a, _ in minimal), sum(len(b) for _, b in minimal)) == (len(ins), len(outs))
    return {(tuple(sorted(a)), tuple(sorted(b))) for a, b in minimal} if len(minimal) >= 2 and partition and unions == pairs else None


def test_balanced_blocks_against_the_definition():
    rng = random.Random(1)
    found = collections.Counter()
    for _ in range(3000):
        parts = [rng.randint(1, rng.choice([4, 9, 40])) for _ in range(rng.randint(2, 6))]
        def merge():
            flows = [0] * rng.randint(1, min(4, len(parts)))
            for i, part in enumerate(rng.sample(parts, len(parts))):
                flows[i if i < len(flows) else rng.randrange(len(flows))] += part
            return flows
        ins, outs = merge(), merge()
        expected = brute_force_blocks(ins, outs)
        blocks = equalflowsplits.balanced_blocks(ins, outs)
        assert (None if blocks is None else {(tuple(a), tuple(b)) for a, b in blocks}) == expected, (ins, outs)
        found[expected is not None] += 1
    assert min(found.values()) > 200
    assert equalflowsplits.balanced_blocks([1, 2], [1, 3]) is None  # not conserved


@pytest.mark.parametrize("rule", equalflowsplits.RULES)
def test_decompositions_of_the_split_graph_are_decompositions(rule):
    splits = 0
    for seed in range(150):
        G = random_flow(random.Random(seed))
        split = equalflowsplits.split_graph(G, "flow", rule)
        if split is None:
            continue
        splits += 1
        H = split.graph
        assert nx.is_directed_acyclic_graph(H) and fp.utils.check_flow_conservation(H, "flow")
        explained = collections.Counter()
        for path, weight in zip(*fp.stDAG(H).decompose_using_max_bottleneck("flow")):
            nodes = split.original_path(path)
            assert G.in_degree(nodes[0]) == 0 and G.out_degree(nodes[-1]) == 0
            for edge in zip(nodes, nodes[1:]):
                explained[edge] += weight
        assert explained == {(u, v): f for u, v, f in G.edges(data="flow")}
    assert splits > 50


def test_rule_pairs_and_errors():
    G = nx.DiGraph()
    # at v: 5 = 5, 3 = 3, and {4, 6} = {1, 9}
    for i, f in enumerate([5, 3, 4, 6]):
        G.add_edge("s", f"a{i}", flow=f + 100)
        G.add_edge(f"a{i}", "v", flow=f)
        G.add_edge(f"a{i}", "t", flow=100)
    for i, f in enumerate([5, 3, 1, 9]):
        G.add_edge("v", f"b{i}", flow=f)
        G.add_edge("s", f"b{i}", flow=200 + 7 * i)
        G.add_edge(f"b{i}", "t", flow=f + 200 + 7 * i)
    assert len(equalflowsplits.balanced_blocks([5, 3, 4, 6], [5, 3, 1, 9]) or []) in (0, 3)
    assert equalflowsplits.split_graph(G, "flow", "pairs", max_degree=1) is None
    with pytest.raises(ValueError):
        equalflowsplits.split_graph(G, "flow", "all")


@pytest.mark.parametrize("solver", SOLVERS)
def test_same_optimum(solver):
    methods = collections.Counter()
    for seed in range(40):
        G = random_flow(random.Random(1000 + seed), max_weight=random.Random(seed).choice([4, 12, 1000]))
        options = {"external_solver": solver, "threads": 1, "time_limit": 60}
        off = fp.MinFlowDecomp(G, "flow", weight_type=int, solver_options=options,
                               optimization_options={"optimize_with_equal_flow_splits": False, "optimize_with_greedy": False})
        on = fp.MinFlowDecomp(G, "flow", weight_type=int, solver_options=options,
                              optimization_options={"optimize_with_greedy": False, **NEVER_FIRST})
        assert off.solve() and on.solve()
        assert on.is_valid_solution() and off.get_objective_value() == on.get_objective_value(), seed
        explained = collections.Counter()
        solution = on.get_solution()
        for path, weight in zip(solution["paths"], solution["weights"]):
            for edge in zip(path, path[1:]):
                explained[edge] += weight
        assert explained == {(u, v): f for u, v, f in G.edges(data="flow")}
        methods[on.solve_statistics["mfd_method"]] += 1
    if solver == "cpsat":  # (with HiGHS, other methods answer most of these graphs first)
        assert methods["equal_flow_splits"] > 10, methods


@pytest.mark.skipif(not ORTOOLS, reason="needs OR-Tools")
def test_wrong_splits_do_not_change_the_answer():
    # Shao and Kingsford (2019), Fig. 5, with one more edge at a and b so that the exact contraction does not resolve the vertices:
    # pairing the two edges of flow 10 costs one path
    counterexample = [("0", "2", 5), ("0", "3", 3), ("2", "3", 3), ("0", "x", 1), ("x", "2", 1), ("3", "8", 2), ("2", "8", 3), ("3", "y", 3),
                      ("y", "8", 3), ("3", "z", 1), ("z", "8", 1)]
    G = nx.DiGraph()
    for u, v, f in counterexample:
        G.add_edge(u, v, flow=f)
    model = fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options={"optimize_with_greedy": False, **NEVER_FIRST},
                             solver_options={"external_solver": "cpsat", "threads": 1})
    assert model.solve() and model.get_objective_value() == 4
    # a split graph without a solution at the optimum: the answer is that of the original graph
    wrong = 0
    for seed in range(4000):
        G = random_flow(random.Random(seed), num_nodes=(5, 7), num_paths=(4, 7), max_weight=6)
        split = equalflowsplits.split_graph(G, "flow", "blocks")
        if split is None:
            continue
        options = {"solver_options": {"external_solver": "cpsat", "threads": 1}, "weight_type": int}
        optimum = fp.MinFlowDecomp(G, "flow", optimization_options={"optimize_with_equal_flow_splits": False}, **options)
        restricted = fp.MinFlowDecomp(split.graph, "flow", optimization_options={"optimize_with_equal_flow_splits": False}, **options)
        assert optimum.solve() and restricted.solve()
        assert restricted.get_objective_value() >= optimum.get_objective_value()
        if restricted.get_objective_value() > optimum.get_objective_value():
            wrong += 1
            model = fp.MinFlowDecomp(G, "flow", optimization_options={"optimize_with_greedy": False, **NEVER_FIRST}, **options)
            assert model.solve() and model.get_objective_value() == optimum.get_objective_value()
            assert model.solve_statistics["mfd_method"] in ("kFlowDecomp", "equal_flow_splits")
            if wrong == 2:
                break
    print("graphs with a wrong split:", wrong)


def test_gates():
    G = random_flow(random.Random(3))
    first = next(iter(G.edges))

    def decision(**kwargs):
        options = kwargs.pop("options", {})
        H = kwargs.pop("graph", G)
        model = fp.MinFlowDecomp(H, "flow", optimization_options={"optimize_with_affine_decomposition": False, "optimize_with_greedy": False, **options}, **kwargs)
        model.solve()
        return model.solve_statistics.get("equal_flow_splits", model._bounds_statistics.get("equal_flow_splits"))
    assert decision(weight_type=int) == "on"
    assert decision(weight_type=float) == "off: weight_type is not int"
    assert decision(weight_type=int, subpath_constraints=[[first]]) == "off: subpath constraints"
    assert decision(weight_type=int, elements_to_ignore=[first]) == "off: ignored edges"
    assert decision(weight_type=int, options={"optimize_with_equal_flow_splits": False}).endswith("= False")
    with pytest.raises(ValueError):
        decision(weight_type=int, options={"optimize_with_equal_flow_splits": "yes"})

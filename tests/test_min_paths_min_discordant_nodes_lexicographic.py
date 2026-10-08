"""The lexicographic objective of MinPathsMinDiscordantNodes (E32), its lower bound over all k
(flowpaths/utils/discordancebound.py), and the first k of the loop (E30). Brute force: OPT(k) of kMinDiscordantNodes
for k = 1..K, evaluated from the (weight-polished) paths and weights."""
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import discordancebound

SOLVERS = ["highs", "gurobi"]


def _gurobi_available():
    try:
        import gurobipy  # noqa: F401
        gurobipy.Model().dispose()
        return True
    except Exception:
        return False


def _solvers():
    return [s for s in SOLVERS if s == "highs" or _gurobi_available()]


def _random_instance(seed, n=7, p=0.35, max_constraints=4, integer_flows=False):
    r = random.Random(seed)
    G = nx.DiGraph()
    for i in range(n):
        f = round(r.uniform(0.5, 30), 2) if r.random() > 0.08 else 0.0
        G.add_node(str(i), flow=float(round(f)) if integer_flows else f)
    for i in range(n):
        for j in range(i + 1, n):
            if r.random() < p:
                G.add_edge(str(i), str(j))
    constraints = []
    for _ in range(seed % (max_constraints + 1)):
        a, b = sorted(r.sample(range(n), 2))
        if nx.has_path(G, str(a), str(b)):
            constraints.append([str(a), str(b)])
    return G, constraints


def _brute_force(G, constraints, solver, weight_type, kmax, evaluator):
    profile = []
    for k in range(1, kmax + 1):
        m = fp.kMinDiscordantNodes(G=G, flow_attr="flow", k=k, weight_type=weight_type,
                                   subsequence_constraints=constraints,
                                   solver_options={"external_solver": solver, "threads": 1})
        m.solve()
        profile.append(evaluator._evaluated_discordance(evaluator._polish_weights(m.get_solution(remove_empty_paths=False)))
                       if m.is_solved() else None)
    best = min(v for v in profile if v is not None)
    return best, 1 + profile.index(best), profile


@pytest.mark.parametrize("solver", _solvers())
@pytest.mark.parametrize("weight_type", [float, int])
@pytest.mark.parametrize("seed", range(12))
def test_lexicographic_optimum_matches_brute_force(seed, weight_type, solver):
    G, constraints = _random_instance(seed, integer_flows=(weight_type == int))
    model = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", weight_type=weight_type,
                                          subsequence_constraints=constraints, round_flow_values_to_int=False,
                                          solver_options={"external_solver": solver, "threads": 1})
    assert model.solve()
    stats = model.solve_statistics["lexicographic"]
    kmax = max(stats["best_k"] + 2, stats.get("witness_k") or 0, 6)
    best, best_k, profile = _brute_force(G, constraints, solver, weight_type, kmax, model)
    assert (stats["best_value"], stats["best_k"]) == (best, best_k), profile
    assert stats["certified_optimal"]
    # the returned solution has these numbers of paths and discordant nodes
    solution = model.get_solution(remove_empty_paths=False)
    assert len(solution["paths"]) == best_k
    assert model._evaluated_discordance(solution) == best


@pytest.mark.parametrize("solver", _solvers())
@pytest.mark.parametrize("seed", range(10))
def test_discordance_bound_is_exact(seed, solver):
    G, constraints = _random_instance(100 + seed, n=8)
    bounds = discordancebound.compute_discordance_bounds(G, "flow", subsequence_constraints=constraints,
                                                         solver_options={"external_solver": solver})
    assert bounds["certified"]
    witness = bounds["witness"]
    # the witness is a solution: every node and edge covered, every constraint covered by a path of the min weight
    covered_nodes = {v for path in witness["paths"] for v in path}
    covered_edges = {e for path in witness["paths"] for e in zip(path[:-1], path[1:])}
    assert covered_nodes == set(G.nodes()) and covered_edges == set(G.edges())
    for c in constraints:
        assert any(set(c) <= set(p) and w >= 1e-4 - 1e-12 for p, w in zip(witness["paths"], witness["weights"]))
    model = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=constraints,
                                          round_flow_values_to_int=False, solver_options={"external_solver": solver})
    assert model._evaluated_discordance(witness) == bounds["upper"] == bounds["lower"]
    best, _, profile = _brute_force(G, constraints, solver, float, len(witness["paths"]), model)
    assert best == bounds["lower"], profile


@pytest.mark.parametrize("solver", _solvers())
def test_first_k_covers_all_edges(solver):
    # E30: covering the nodes and the constraints needs 2 paths, covering also the edge (a, t) needs 3
    G = nx.DiGraph()
    for v in ["s1", "s2", "a", "b", "t"]:
        G.add_node(v, flow=10)
    G.add_edges_from([("s1", "a"), ("s2", "a"), ("a", "b"), ("b", "t"), ("a", "t")])
    constraints = [["s1", "b"], ["s2", "b"]]
    for lexicographic in [True, False]:
        model = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=constraints,
                                              lexicographic=lexicographic, solver_options={"external_solver": solver})
        assert model._path_cover_seed_info["lower_bound"] == 3
        assert model.solve()
        assert len(model.get_solution(remove_empty_paths=False)["paths"]) == 3


@pytest.mark.parametrize("solver", _solvers())
def test_plateau_then_decrease(solver):
    # OPT(k) can stay equal from k to k + 1 and decrease later (E32): on this instance OPT(8) = OPT(9) = 3 and
    # OPT(10) = 2 (found by a search over the random instances); the former rule stopped at k = 8
    G, constraints = _random_instance(401, n=9, p=0.4, max_constraints=3)
    model = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=constraints,
                                          round_flow_values_to_int=False,
                                          solver_options={"external_solver": solver, "threads": 1})
    assert model.solve()
    stats = model.solve_statistics["lexicographic"]
    assert (stats["best_value"], stats["best_k"]) == (2, 10) and stats["certified_optimal"]
    best, best_k, profile = _brute_force(G, constraints, solver, float, 10, model)
    assert (best, best_k) == (2, 10) and profile[7:10] == [3, 3, 2], profile
    old = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=constraints,
                                        round_flow_values_to_int=False, lexicographic=False,
                                        solver_options={"external_solver": solver, "threads": 1})
    assert old.solve()
    assert model._evaluated_discordance(old.get_solution(remove_empty_paths=False)) == 3


def test_lexicographic_false_keeps_the_plateau_rule():
    G, constraints = _random_instance(3)
    model = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=constraints,
                                          round_flow_values_to_int=False, lexicographic=False)
    assert model.solve()
    assert "lexicographic" not in model.solve_statistics


# ----------------------------------------------------------------------------------------------------------------------
# The options of notes/43 §2: they change the time, never the lexicographic optimum
OPTION_VARIANTS = [
    {"optimize_with_constraint_closure": "reduce"},
    {"optimize_with_constraint_closure": "close"},
    {"optimize_with_discordance_heuristic_start": True},
    {"discordance_k_search": "decision"},
    {"optimize_with_constraint_gap_filling": True},
    {"optimize_with_unitig_contraction": True},
    {"safe_lists_selection": "incompatible_lex"},
    {"optimize_with_symmetry_breaking_weight_order": True},
    {"discordance_gurobi_indicators": False},
    {"mode": "auto"},
]


@pytest.mark.parametrize("solver", _solvers())
@pytest.mark.parametrize("seed", range(8))
def test_options_keep_the_lexicographic_optimum(seed, solver):
    G, constraints = _random_instance(500 + seed, n=9, p=0.4, max_constraints=7)
    reference = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=constraints,
                                              round_flow_values_to_int=False,
                                              solver_options={"external_solver": solver, "threads": 1})
    assert reference.solve()
    expected = (reference.solve_statistics["lexicographic"]["best_value"], reference.solve_statistics["lexicographic"]["best_k"])
    for options in OPTION_VARIANTS:
        model = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=constraints,
                                              round_flow_values_to_int=False, optimization_options=dict(options),
                                              solver_options={"external_solver": solver, "threads": 1})
        assert model.solve(), options
        solution = model.get_solution(remove_empty_paths=False)
        assert (model._evaluated_discordance(solution), len(solution["paths"])) == expected, options
        # every constraint is covered by a path of weight at least the minimum weight
        for c in constraints:
            assert any(set(c) <= set(p) and w >= 1e-4 - 1e-9 for p, w in zip(solution["paths"], solution["weights"]))


def test_constraint_closure_is_exact():
    from flowpaths.utils import constraintclosure
    # s -> a -> b -> {c, d} -> e -> t: every path through (a, c) contains s, b, e, t; (b, e) is implied by (a, c)
    G = nx.DiGraph([("s", "a"), ("a", "b"), ("b", "c"), ("b", "d"), ("c", "e"), ("d", "e"), ("e", "t"), ("s", "x"),
                    ("x", "t")])
    closed, stats = constraintclosure.close_and_reduce_constraints(G, [["a", "c"], ["b", "e"], ["a", "c"]])
    assert closed == [["s", "a", "b", "c", "e", "t"]] and stats["constraints_out"] == 1
    reduced, _ = constraintclosure.close_and_reduce_constraints(G, [["a", "c"], ["b", "e"]], mode="reduce")
    assert reduced == [["a", "c"]]
    # (c, d) cannot be on one path: kept as given (infeasible constraints are checked elsewhere)
    kept, _ = constraintclosure.close_and_reduce_constraints(G, [["b", "d"], ["a", "c"]])
    assert len(kept) == 2

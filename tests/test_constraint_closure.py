"""The closure of the subsequence constraints and the removal of the implied ones (option
optimize_with_constraint_closure of MinPathsMinDiscordantNodes, flowpaths/utils/constraintclosure.py)."""
import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import constraintclosure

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


def _random_instance(seed, n=9, p=0.4, max_constraints=7, integer_flows=False):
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
        nodes = sorted(r.sample(range(n), r.choice([2, 2, 3])))
        if all(nx.has_path(G, str(a), str(b)) for a, b in zip(nodes, nodes[1:])):
            constraints.append([str(v) for v in nodes])
    return G, constraints


def _source_sink_paths(G):
    sources = [v for v in G if G.in_degree(v) == 0]
    sinks = [v for v in G if G.out_degree(v) == 0]
    for s, t in itertools.product(sources, sinks):
        if s == t:
            yield [s]
        else:
            yield from nx.all_simple_paths(G, s, t)


def _contains_subsequence(path, C):
    it = iter(path)
    return all(v in it for v in C)


def test_constraint_closure_small_example():
    # s -> a -> b -> {c, d} -> e -> t: every path through (a, c) contains s, b, e, t; (b, e) is implied by (a, c)
    G = nx.DiGraph([("s", "a"), ("a", "b"), ("b", "c"), ("b", "d"), ("c", "e"), ("d", "e"), ("e", "t"), ("s", "x"),
                    ("x", "t")])
    closed, stats = constraintclosure.close_and_reduce_constraints(G, [["a", "c"], ["b", "e"], ["a", "c"]])
    assert closed == [["s", "a", "b", "c", "e", "t"]] and stats["constraints_out"] == 1
    assert stats["closure_nodes_added"] == 4
    reduced, _ = constraintclosure.close_and_reduce_constraints(G, [["a", "c"], ["b", "e"]], mode="reduce")
    assert reduced == [["a", "c"]]
    # (b, d) and (a, c) are not on one path: both kept
    kept, _ = constraintclosure.close_and_reduce_constraints(G, [["b", "d"], ["a", "c"]])
    assert len(kept) == 2
    # empty constraints are kept as given
    kept, _ = constraintclosure.close_and_reduce_constraints(G, [[], ["a", "c"]])
    assert kept == [["s", "a", "b", "c", "e", "t"], []]
    with pytest.raises(ValueError):
        constraintclosure.close_and_reduce_constraints(G, [["a", "c"]], mode="other")


@pytest.mark.parametrize("seed", range(40))
def test_closure_is_the_intersection_of_the_paths_containing_the_constraint(seed):
    # Brute force: the closure of C is the set of nodes common to all source-sink paths containing C; a constraint is
    # removed only if its closure lies in the closure of a kept one
    G, _ = _random_instance(seed, n=8, p=0.35)
    r = random.Random(1000 + seed)
    paths = list(_source_sink_paths(G))
    constraints = []
    for _ in range(6):
        nodes = sorted(r.sample(range(8), r.choice([1, 2, 3])))
        C = [str(v) for v in nodes]
        if any(_contains_subsequence(P, C) for P in paths):
            constraints.append(C)
    if not constraints:
        return
    closures = [constraintclosure.close_and_reduce_constraints(G, [C])[0][0] for C in constraints]
    for C, closure in zip(constraints, closures):
        common = set.intersection(*[set(P) for P in paths if _contains_subsequence(P, C)])
        assert set(closure) == common
        assert _contains_subsequence(closure, C)
    new, stats = constraintclosure.close_and_reduce_constraints(G, constraints)
    assert stats["constraints_in"] == len(constraints) and stats["constraints_out"] == len(new)
    # same set of paths covering every constraint, constraint by constraint
    for C in constraints:
        assert any(set(c) >= set(closures[constraints.index(C)]) for c in new)
    for c in new:
        assert c in closures


@pytest.mark.parametrize("solver", _solvers())
@pytest.mark.parametrize("seed", range(10))
def test_constraint_closure_keeps_the_optimum(seed, solver):
    G, constraints = _random_instance(500 + seed, integer_flows=(seed % 2 == 0))
    results = []
    for option in [False, "reduce", "close", None]:
        options = {} if option is None else {"optimize_with_constraint_closure": option}
        model = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=constraints,
                                              optimization_options=options,
                                              solver_options={"external_solver": solver, "threads": 1})
        assert model.solve(), option
        assert model.is_valid_solution()
        solution = model.get_solution(remove_empty_paths=False)
        # every (original) constraint is covered by a path of positive weight
        for c in constraints:
            assert any(_contains_subsequence(p, c) and w > 0 for p, w in zip(solution["paths"], solution["weights"]))
        results.append(_milp_objective_and_k(model))
    assert len(set(results)) == 1, results


def _milp_objective_and_k(model):
    # The optimum of the MILPs (number of discordant nodes) and the number of paths chosen; get_objective_value()
    # re-evaluates the discordance of the solution on the original (unrounded) flows, so it can differ between equal
    # optima
    if not model._is_componentized:
        return round(model.model.get_objective_value(), 6), model.model.k
    return (round(sum(m.model.get_objective_value() for m in model._component_models), 6),
            sum(m.model.k for m in model._component_models))


def _chain_graph():
    G = nx.DiGraph([("s", "a"), ("a", "b"), ("b", "c"), ("b", "d"), ("c", "e"), ("d", "e"), ("e", "t")])
    for v, f in zip("sabcdet", [10, 10, 10, 6, 4, 10, 10]):
        G.nodes[v]["flow"] = f
    return G


def test_constraint_closure_decision_in_solve_statistics():
    G = _chain_graph()
    solver_options = {"external_solver": "highs"}
    model = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=[["a", "c"], ["b", "e"]],
                                          solver_options=solver_options)
    assert model.solve()
    stats = model.solve_statistics["constraint_closure"]
    assert stats["decision"] == "default: close"
    assert stats["constraints_in"] == 2 and stats["constraints_out"] == 1
    assert model.kwargs["subsequence_constraints"] == [["s", "a", "b", "c", "e", "t"]]

    model = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=[["a", "c"], ["b", "e"]],
                                          optimization_options={"optimize_with_constraint_closure": "reduce"},
                                          solver_options=solver_options)
    assert model.solve()
    assert model.solve_statistics["constraint_closure"]["decision"] == "given: reduce"
    assert model.kwargs["subsequence_constraints"] == [["a", "c"]]

    model = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=[["a", "c"], ["b", "e"]],
                                          optimization_options={"optimize_with_constraint_closure": False},
                                          solver_options=solver_options)
    assert model.solve()
    assert model.solve_statistics["constraint_closure"] == {"decision": "given: off"}
    assert model.kwargs["subsequence_constraints"] == [["a", "c"], ["b", "e"]]

    model = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", solver_options=solver_options)
    assert model.solve()
    assert model.solve_statistics["constraint_closure"]["decision"] == "default: off (no subsequence constraints)"

    # with additional starts or ends the closure (sources and sinks as terminals) is not applied
    model = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=[["a", "c"], ["b", "e"]],
                                          additional_starts=["b"], solver_options=solver_options)
    assert model.solve()
    assert model.solve_statistics["constraint_closure"]["decision"].startswith("default: off (additional starts")
    assert model.kwargs["subsequence_constraints"] == [["a", "c"], ["b", "e"]]

    with pytest.raises(ValueError):
        fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=[["a", "c"]],
                                      optimization_options={"optimize_with_constraint_closure": "other"})


def test_constraint_closure_with_several_components():
    G = _chain_graph()
    H = nx.relabel_nodes(_chain_graph(), {v: v + "2" for v in "sabcdet"})
    G = nx.union(G, H)
    constraints = [["a", "c"], ["b", "e"], ["a2", "d2"], ["d2", "t2"]]
    results = []
    for option in [False, "close"]:
        model = fp.MinPathsMinDiscordantNodes(G=G, flow_attr="flow", subsequence_constraints=constraints,
                                              optimization_options={"optimize_with_constraint_closure": option},
                                              solver_options={"external_solver": "highs"})
        assert model.solve()
        assert model.is_valid_solution()
        results.append(_milp_objective_and_k(model))
    assert results[0] == results[1]
    assert model.solve_statistics["constraint_closure"]["constraints_out"] == 2

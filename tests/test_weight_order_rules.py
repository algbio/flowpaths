"""Tests of the order rules on the path weights (option `optimize_with_weight_order_rules`, flowpaths/utils/weightorder.py).

- **All solutions are kept**: on random tiny flows, all decompositions into k paths are enumerated (with weight-0 paths,
  subpath constraints with gaps, partial coverage and minimum weights, ignored edges), and for each of them some numbering
  of its paths must satisfy every row of the model given to the solver. No solver is used. The same check must fail for
  a mutant of every rule.
- The same for graphs with cycles: all decompositions into k walks.
- Differential tests: with and without the rules, for every solver (the large one-off runs are in the research workspace).
- The gates, the statistics, the options, and the MIP starts.
"""
import collections
import inspect
import itertools
import random
import types

import networkx as nx
import pytest

import flowpaths as fp
import flowpaths.kflowdecomp as kflowdecomp
import flowpaths.kflowdecompcycles as kflowdecompcycles
from flowpaths.utils import warmstart, weightorder

RULES = weightorder.RULES
OPTION = "optimize_with_weight_order_rules"


def _gurobi_available():
    try:
        import gurobipy
        env = gurobipy.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        env.dispose()
        return True
    except Exception:
        return False


def _cpsat_available():
    try:
        import ortools.sat.python.cp_model  # noqa: F401
        return True
    except ImportError:
        return False


SOLVERS = ["highs"] + (["cpsat"] if _cpsat_available() else []) + (["gurobi"] if _gurobi_available() else [])
ROW_SOLVERS = [s for s in SOLVERS if s != "gurobi"]  # (Gurobi gets the same rows as HiGHS)
# (MinFlowDecomp answers with its loop over kFlowDecomp models)
LOOP_ONLY = {**{f"optimize_with_{name}": False for name in (
    "greedy", "mfdw", "catfish", "restricted_weights_probe", "fdsc_heuristic", "junction_refinement",
    "junction_mfdw_rescue", "affine_decomposition", "split_weights", "anchored_split", "split_weight_classes")},
    "use_split_weights_lowerbound": False, "use_mandatory_free_lowerbound": False}


def solver_options(solver):
    return {"external_solver": solver, "threads": 1, "time_limit": 60}


# ------------------------------------------------------------------------------- enumeration of all decompositions
def tiny_case(seed):
    """`(arguments of kFlowDecomp without k, paths)`: a random flow with at most 8 source-to-sink paths."""
    rng = random.Random(seed)
    while True:
        inner = [str(i) for i in range(rng.randint(2, 4))]
        G, used = nx.DiGraph(), []
        for _ in range(rng.randint(2, 4)):
            path = ["s"] + sorted(rng.sample(inner, rng.randint(1, len(inner)))) + ["t"]
            weight = rng.randint(1, 3)
            used.append(path)
            for u, v in zip(path, path[1:]):
                G.add_edge(u, v, flow=(G[u][v]["flow"] if G.has_edge(u, v) else 0) + weight)
        paths = [tuple(p) for p in nx.all_simple_paths(G, "s", "t")]
        if len(paths) <= 8:
            break
    kwargs = {"G": G, "flow_attr": "flow", "weight_type": int}
    if rng.random() < 0.4:
        constraints = []
        for _ in range(rng.randint(1, 2)):
            edges = list(zip(*[(p := rng.choice(used)), p[1:]]))
            a = rng.randrange(len(edges))
            chosen = edges[a:rng.randint(a + 1, len(edges))]
            constraints.append([chosen[0], chosen[-1]] if len(chosen) > 2 and rng.random() < 0.5 else chosen)
        kwargs["subpath_constraints"] = constraints
        if rng.random() < 0.4:
            kwargs["subpath_constraints_coverage"] = 0.5
        if rng.random() < 0.4:
            kwargs["subpath_constraints_min_weight"] = rng.choice([0, 1, 2])
    if rng.random() < 0.25:
        kwargs["elements_to_ignore"] = [rng.choice(list(G.edges()))]
    options = {**LOOP_ONLY}
    if rng.random() < 0.3:
        options["optimize_with_unitig_contraction"] = rng.random() < 0.5
    if rng.random() < 0.3:
        options["safe_lists_selection"] = rng.choice(["antichain", "incompatible_count"])
    if rng.random() < 0.2:
        options["optimize_with_flow_safe_paths"] = False
    if rng.random() < 0.15:
        options["optimize_with_safe_sequences"] = False
    if rng.random() < 0.15:
        options["optimize_with_safe_zero_edges"] = False
    if rng.random() < 0.1:
        options["optimize_with_safety_as_subpath_constraints"] = True
    kwargs["optimization_options"] = options
    return kwargs, paths


def _min_weight(kwargs):
    return 1 if (value := kwargs.get("subpath_constraints_min_weight")) is None else value


def _covers(kwargs, constraint, path):
    edges = set(zip(path, path[1:]))
    return sum(e in edges for e in constraint) >= kwargs.get("subpath_constraints_coverage", 1) * len(constraint)


def decompositions(kwargs, paths, k):
    """All multisets of k pairs (path, weight >= 0) that are solutions, as lists."""
    G, ignored = kwargs["G"], set(kwargs.get("elements_to_ignore", []))
    flow = {(u, v): f for u, v, f in G.edges(data="flow") if (u, v) not in ignored}
    top = max(list(flow.values()) + [_min_weight(kwargs) if kwargs.get("subpath_constraints") else 0])
    edges = [[e for e in zip(p, p[1:]) if e in flow] for p in paths]
    constraints = kwargs.get("subpath_constraints", [])
    result = []

    def extend(chosen, residual, last):
        if len(chosen) == k:
            if not any(residual.values()) and all(any(w >= _min_weight(kwargs) and _covers(kwargs, c, paths[q])
                                                      for q, w in chosen) for c in constraints):
                result.append([(paths[q], w) for q, w in chosen])
            return
        for q in range(last[0], len(paths)):
            for w in range(last[1] if q == last[0] else 0, min([top] + [residual[e] for e in edges[q]]) + 1):
                rest = dict(residual)
                for e in edges[q]:
                    rest[e] -= w
                extend(chosen + [(q, w)], rest, (q, w))
    extend([], flow, (0, 0))
    return result


# ------------------------------------------------------------------------------- the rows of a model
def model_rows(model):
    """`(terms, lb, ub, literal)` for the rows (and the bounds) of a model: `terms` is a list of (index, coefficient);
    a row with a `literal` (index, value) holds only if this variable has this value (CP-SAT)."""
    if model.solver.external_solver == "cpsat":
        model.solver._apply_pending_bound_updates()
        cp = model.solver.solver
        return ([(list(zip(i, c)), lb, ub, enforcement) for i, c, lb, ub, _, enforcement in cp.rows]
                + [([(i, 1)], lb, ub, None) for i, (lb, ub) in enumerate(zip(cp.lower, cp.upper))])
    model.solver._apply_pending_bound_updates()
    lp = model.solver.solver.getLp()
    matrix = lp.a_matrix_
    start, index, value = list(matrix.start_), list(matrix.index_), list(matrix.value_)
    colwise = "Col" in str(matrix.format_)
    terms = [[] for _ in range(lp.num_row_)]
    for major in range(len(start) - 1):
        for q in range(start[major], start[major + 1]):
            row, column = (index[q], major) if colwise else (major, index[q])
            terms[row].append((column, value[q]))
    return ([(t, lb, ub, None) for t, lb, ub in zip(terms, lp.row_lower_, lp.row_upper_)]
            + [([(i, 1)], lb, ub, None) for i, (lb, ub) in enumerate(zip(lp.col_lower_, lp.col_upper_))])


def is_kept(model, kwargs, decomposition, rows):
    """Whether some numbering of the paths (walks) of the decomposition satisfies all rows of the model between the edge
    variables, the weights and their products (and, for paths, the constraint variables)."""
    layers = []
    for path, weight in decomposition:
        used = collections.Counter(zip(path, path[1:]))
        used.update([(model.G.source, path[0]), (path[-1], model.G.sink)])
        # (all edges of a unitig are used the same number of times)
        layers.append((path, {edge: used[model.contraction.get_expansion(edge)[0]] for edge in model.G_model.edges()}, weight))
    num_variables = 1 + max(i for terms, *_ in rows for i, _ in terms)
    paths = isinstance(model, fp.kFlowDecomp)
    for order in itertools.permutations(layers):
        values = [None] * num_variables
        for i, (path, used, weight) in enumerate(order):
            for u, v in model.G_model.edges():
                values[model._model_edge_vars[(u, v, i)].index] = used[(u, v)]
                if (u, v, i) in model._core_weight_products:  # (the variables of the ignored edges are free)
                    values[model._model_pi_vars[(u, v, i)].index] = weight * used[(u, v)]
            values[model.path_weights_vars[i].index] = weight
            for j in range(len(model.subpath_constraints) if paths else 0):
                if j < model.num_input_subpath_constraints:
                    covered = weight >= _min_weight(kwargs) and _covers(kwargs, kwargs["subpath_constraints"][j], path)
                else:  # (a safe list, with optimize_with_safety_as_subpath_constraints)
                    covered = all(used[e] for e in model.subpath_constraints[j])
                values[model.subpaths_vars[(i, j)].index] = int(covered)
        if all((literal is not None and values[literal[0]] != literal[1])
               or any(values[i] is None for i, _ in terms)
               or ((lb is None or sum(c * values[i] for i, c in terms) >= lb - 1e-9)
                   and (ub is None or sum(c * values[i] for i, c in terms) <= ub + 1e-9))
               for terms, lb, ub, literal in rows):
            return True
    return False


def _subset_covered(kwargs, constraint, walk):
    return len(set(constraint) & set(zip(walk, walk[1:]))) >= kwargs.get("subset_constraints_coverage", 1) * len(set(constraint))


def cyclic_case(seed):
    """The arguments of kFlowDecompCycles without k: a random flow from 1 to 3 walks."""
    rng = random.Random(seed)
    inner = "abcd"[:rng.randint(2, 4)]
    G, walks = nx.DiGraph(), []
    for _ in range(rng.randint(1, 3)):
        walk = ["s"] + [rng.choice(inner) for _ in range(rng.randint(1, 5))] + ["t"]
        walk = [v for i, v in enumerate(walk) if i == 0 or v != walk[i - 1]]
        walks.append(walk)
        weight = rng.randint(1, 3)
        for u, v in zip(walk, walk[1:]):
            G.add_edge(u, v, flow=(G[u][v]["flow"] if G.has_edge(u, v) else 0) + weight)
    kwargs = {"G": G, "flow_attr": "flow", "weight_type": int}
    if rng.random() < 0.3:
        walk = rng.choice(walks)
        edges = list(zip(walk, walk[1:]))
        kwargs["subset_constraints"] = [rng.sample(edges, rng.randint(1, min(3, len(edges))))]
        if rng.random() < 0.3:
            kwargs["subset_constraints_coverage"] = 0.5
        if rng.random() < 0.3:
            kwargs["subset_constraints_min_weight"] = rng.choice([0, 1, 2])
    if rng.random() < 0.2:
        kwargs["elements_to_ignore"] = [rng.choice(list(G.edges()))]
    options = {}
    for key, probability in (("optimize_with_unitig_contraction", 0.3), ("optimize_with_safe_sequences_allow_geq_constraints", 0.1),
                             ("optimize_with_safe_sequences_fix_zero_edges", 0.1), ("optimize_with_safe_sequences", 0.1)):
        if rng.random() < probability:
            options[key] = False
    if rng.random() < 0.6:
        options["safe_lists_selection"] = rng.choice(["incompatible_lex", "incompatible_count"])
    if rng.random() < 0.1:
        options["optimize_with_safety_as_subset_constraints"] = True
    if rng.random() < 0.1:
        options["optimize_with_max_safe_antichain_as_subset_constraints"] = True
    kwargs["optimization_options"] = options
    return kwargs


def walk_decompositions(kwargs, k, limit=4000):
    """All decompositions into k walks (as multisets of (walk, weight)), one walk for every vector of traversals; the walks of
    weight 0 are simple paths, and those with ignored edges use each of them at most twice. `None` if there are too many."""
    G, ignored = kwargs["G"], set(kwargs.get("elements_to_ignore", []))
    flow = {(u, v): f for u, v, f in G.edges(data="flow") if (u, v) not in ignored}
    constraints = kwargs.get("subset_constraints", [])
    min_weight = 1 if (value := kwargs.get("subset_constraints_min_weight")) is None else value
    walks = {}

    def grow(walk, used):
        if len(walks) > 300:
            return
        if walk[-1] == "t":
            walks.setdefault(tuple(sorted(used.items())), tuple(walk))
            return
        for v in G.successors(walk[-1]):
            e = (walk[-1], v)
            if used.get(e, 0) < flow.get(e, 2):
                grow(walk + [v], {**used, e: used.get(e, 0) + 1})
    grow(["s"], {})
    if len(walks) > 300:
        return None
    candidates = [(walk, dict(key)) for key, walk in sorted(walks.items())]
    top = max(list(flow.values()) + [min_weight if constraints else 0])
    result = []

    def extend(chosen, residual, last):
        if len(result) > limit:
            return
        if len(chosen) == k:
            if not any(residual.values()) and all(any(w >= min_weight and _subset_covered(kwargs, c, walk) for walk, w in chosen)
                                                  for c in constraints):
                result.append(list(chosen))
            return
        for q in range(last[0], len(candidates)):
            walk, used = candidates[q]
            for w in range(last[1] if q == last[0] else 0, top + 1):
                if w == 0 and len(set(walk)) < len(walk):
                    continue
                if any(w * n > residual[e] for e, n in used.items() if e in residual):
                    break
                extend(chosen + [(walk, w)], {e: r - w * used.get(e, 0) for e, r in residual.items()}, (q, w))
    extend([], flow, (0, 0))
    return None if len(result) > limit else result


def lost_solutions(seeds, solver, applied=None, cycles=False):
    """`(number of decompositions checked, [(seed, k, decomposition not kept)])`, for k up to the minimum + 1; the rules used
    are counted in `applied`. At the minimum, the model is also built as by the loop of MinFlowDecomp."""
    checked, lost = 0, []
    for seed in seeds:
        kwargs, paths = (cyclic_case(seed), None) if cycles else tiny_case(seed)
        minimum = None
        for k in range(1, 5 if cycles else 6):
            solutions = walk_decompositions(kwargs, k) if cycles else decompositions(kwargs, paths, k)
            if solutions is None:
                break
            if minimum is None and solutions:
                minimum = k
            if minimum is None or k > minimum + 1:
                continue
            for in_loop in ([False, True] if k == minimum else [False]):
                options = {**kwargs["optimization_options"], OPTION: True}
                if in_loop:
                    options["no_solution_with_fewer_paths"] = True
                cls = kflowdecompcycles.kFlowDecompCycles if cycles else kflowdecomp.kFlowDecomp
                model = cls(**{**kwargs, "optimization_options": options}, k=k, solver_options=solver_options(solver))
                for rule in RULES:
                    if applied is not None and isinstance(n := model.solve_statistics["weight_order_rules"].get(rule), int):
                        applied[rule] = applied.get(rule, 0) + (n > 0)
                rows = model_rows(model)
                sample = solutions if len(solutions) <= 12 else random.Random(seed).sample(solutions, 12)
                checked += len(sample)
                lost += [(seed, k, s) for s in sample if not is_kept(model, kwargs, s, rows)]
    return checked, lost


@pytest.mark.parametrize("solver", ROW_SOLVERS)
def test_all_decompositions_are_kept(solver):
    applied = {}
    checked, lost = lost_solutions(range(60), solver, applied)
    assert lost == []
    assert checked > 200
    assert all(applied.get(rule, 0) >= 5 for rule in RULES), applied


@pytest.mark.parametrize("solver", ROW_SOLVERS)
def test_all_walk_decompositions_are_kept(solver):
    applied = {}
    checked, lost = lost_solutions(range(150), solver, applied, cycles=True)
    assert lost == []
    assert checked > 200
    assert all(applied.get(rule, 0) >= 5 for rule in RULES), applied


MUTANTS = {
    # layer i holds the lightest path containing its list (then its lower bound is wrong)
    "anchor_heaviest_reversed": [("products - w[i] <= 0", "products - w[i] >= 0")],
    # w_l <= w_i whenever l uses one edge of the list, although the other edges are not implied
    "anchor_heaviest_one_edge": [("rest &= ~self.through[best]", "rest = 0")],
    # the last anchored layer is sorted with the free ones
    "free_sorted_with_anchor": [("for i in range(p + 1, k):", "for i in range(max(p, 1), k):")],
    # one path too few can contain the list
    "anchor_lowerbound_too_large": [("(1 + num_free)", "max(1, num_free)")],
    # the flow leaving a list is not subtracted
    "anchor_lowerbound_no_excess": [(" - sum(flow_bounds[g][1] for g in leaving)", "")],
    # positive weights although a solution with fewer paths can exist
    "positive_weights_outside_loop": [('if not optimization_options.get("no_solution_with_fewer_paths", False):', "if False:")],
}


def use_mutant(name, replacements, monkeypatch):
    source = inspect.getsource(weightorder)
    for old, new in replacements:
        assert old in source
        source = source.replace(old, new)
    mutant = types.ModuleType("flowpaths.utils.weightorder_mutant")
    mutant.__package__ = "flowpaths.utils"
    exec(compile(source, name, "exec"), mutant.__dict__)
    monkeypatch.setattr(kflowdecomp, "weightorder", mutant)
    monkeypatch.setattr(kflowdecompcycles, "weightorder", mutant)


CYCLIC_MUTANTS = {
    "anchor_heaviest_reversed": MUTANTS["anchor_heaviest_reversed"],
    "free_sorted_with_anchor": MUTANTS["free_sorted_with_anchor"],
    "anchor_lowerbound_too_large": MUTANTS["anchor_lowerbound_too_large"],
    "positive_weights_outside_loop": MUTANTS["positive_weights_outside_loop"],
    # the edges inside the strongly connected components are used as the others
    "edges_inside_components": [("if not G.is_scc_edge(u, v):", "if True:")],
    # layer i need not contain its list
    "max_safe_antichain": [("if model.optimize_with_max_safe_antichain_as_subset_constraints:", "if False:")],
}


@pytest.mark.parametrize("name", CYCLIC_MUTANTS)
def test_mutants_lose_walk_solutions(name, monkeypatch):
    use_mutant(name, CYCLIC_MUTANTS[name], monkeypatch)
    assert any(lost_solutions([seed], "highs", cycles=True)[1] for seed in range(1500))


@pytest.mark.parametrize("name", MUTANTS)
def test_mutants_lose_solutions(name, monkeypatch):
    use_mutant(name, MUTANTS[name], monkeypatch)
    assert any(lost_solutions([seed], "highs")[1] for seed in range(400))


def test_weight_0_witness_at_the_minimum(monkeypatch):
    # The flow has one decomposition into 2 paths; the constraint needs a third path, which can only have weight 0
    G = nx.DiGraph()
    nx.add_path(G, "samct", flow=1)
    nx.add_path(G, "sbmdt", flow=1)

    def num_paths(solver):
        model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, subpath_constraints=[[("a", "m"), ("m", "d")], [("a", "m"), ("m", "c")]],
                                 subpath_constraints_min_weight=0, solver_options=solver_options(solver), optimization_options=LOOP_ONLY)
        return len(model.get_solution()["paths"]) if model.solve() else None
    assert [num_paths(solver) for solver in SOLVERS] == [3] * len(SOLVERS)
    use_mutant("min_weight", [("min_weight(int) < 1", "min_weight(int) < 0")], monkeypatch)
    assert num_paths("highs") != 3


# ------------------------------------------------------------------------------- differential tests
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("family", ["kfd", "mfd", "kifd", "mifd", "kfd_cyc", "mfd_cyc"])
def test_same_answers_on_the_cases_of_cpsat(family, solver):
    """The random cases of the CP-SAT tests (node weights, lengths, more options), against brute force where possible."""
    import cpsat_random_cases as crc
    for seed in range(25):
        case = crc.random_case(family, seed)
        options = case.kwargs["optimization_options"]
        expected = crc.solve(case, solver_options("highs"), {**options, OPTION: False})[:2]
        assert crc.solve(case, solver_options(solver), {**options, OPTION: True})[:2] == expected, case
        reference = crc.brute_force(case)
        assert reference is NotImplemented or expected[1] == reference, case


def random_flow(seed, num_paths=9, max_weight=30):
    rng = random.Random(seed)
    G = nx.DiGraph()
    for _ in range(num_paths):
        path = ["s"] + sorted(rng.sample("abcdefgh", rng.randint(2, 5))) + ["t"]
        weight = rng.randint(1, max_weight)
        for u, v in zip(path, path[1:]):
            G.add_edge(u, v, flow=(G[u][v]["flow"] if G.has_edge(u, v) else 0) + weight)
    return G


def _widen(rng, G):
    for u, v, d in G.edges(data=True):
        low, up = (rng.randint(0, 5), rng.randint(0, 5)) if rng.random() < 0.7 else (0, 0)
        d["lb"], d["ub"] = max(0, d["flow"] - low), d["flow"] + up


def _run(model):
    """The number of paths, "infeasible", or `None` (time limit); the solution is checked."""
    if not model.solve():
        solver = getattr(getattr(model, "fd_model", None) or model, "solver", None)
        return "infeasible" if solver is not None and solver.get_model_status() == "kInfeasible" else None
    solution = model.get_solution()
    assert model.is_valid_solution()
    return len(solution.get("paths", solution.get("walks")))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("family", ["paths", "inexact", "walks"])
def test_same_answers(family, solver):
    applied = 0
    for seed in range(25):
        rng = random.Random(seed)
        if family == "walks":
            kwargs = cyclic_case(10 ** 5 + seed)
            options = kwargs.pop("optimization_options")
        else:
            G = random_flow(seed, rng.randint(3, 7), rng.choice([3, 30, 1000]))
            kwargs, options = {"G": G, "flow_attr": "flow", "weight_type": int}, dict(LOOP_ONLY)
            if rng.random() < 0.4:
                path = nx.shortest_path(G, "s", "t")
                kwargs["subpath_constraints"] = [list(zip(path, path[1:]))[:rng.randint(1, 3)]]
            options.update(rng.choice([{}, {"optimize_with_product_flow_conservation": True}, {"safe_lists_selection": "antichain"},
                                       {"optimize_with_symmetry_breaking_lexicographic_paths": True},
                                       {"optimize_with_safety_as_subpath_constraints": True}, {"optimize_with_tight_weight_bounds": False}]))
        if family == "inexact":
            _widen(rng, kwargs["G"])
            del kwargs["flow_attr"]
            kwargs.update(lowerbound_attr="lb", upperbound_attr="ub")
            options = {"optimize_with_exact_flow_delegation": False, "optimize_with_greedy": False, "optimize_with_catfish": False}
        k_class, min_class = {"paths": (fp.kFlowDecomp, fp.MinFlowDecomp), "walks": (fp.kFlowDecompCycles, fp.MinFlowDecompCycles),
                              "inexact": (fp.kInexactFlowDecomp, fp.MinInexactFlowDecomp)}[family]

        def answers(solver, on):
            nonlocal applied
            arguments = {**kwargs, "optimization_options": {**options, OPTION: on}, "solver_options": solver_options(solver)}
            model = min_class(**arguments)
            result = [_run(model)]
            for k in (result[0] - 1, result[0], result[0] + 1):
                if k >= 1:
                    model = k_class(**arguments, k=k)
                    result.append(_run(model))
                    applied += on and OPTION in model.solve_statistics["optimizations_applied"]
            return result
        assert answers(solver, True) == answers("highs", False), seed
    assert applied >= 5


@pytest.mark.parametrize("solver", SOLVERS)
def test_every_subset_of_rules(solver):
    for seed in range(4):
        G = random_flow(seed, 7)
        optima = set()
        for rules in [None, []] + [[rule] for rule in RULES] + [RULES[:2], RULES[2:]]:
            model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=solver_options(solver),
                                     optimization_options={**LOOP_ONLY, "weight_order_rules": rules})
            assert model.solve() and model.is_valid_solution()
            optima.add(model.get_objective_value())
            stats = model.solve_statistics["weight_order_rules"]
            assert stats["decision"] == "on"
            for rule in RULES:
                assert isinstance(stats[rule], int) == (rules is None or rule in rules)
        assert len(optima) == 1


@pytest.mark.skipif("cpsat" not in SOLVERS, reason="OR-Tools is not installed")
def test_enforced_rows_with_cpsat(monkeypatch):
    # with CP-SAT the rule anchor_heaviest is enforced by one edge variable; a wrong direction is found by the check above
    model = build(random_flow(1), 12, solver="cpsat")
    enforced = [row for row in model.solver.solver.rows if row[4].startswith("weight_order_anchor")]
    assert len(enforced) == model.solve_statistics["weight_order_rules"]["anchor_heaviest"] > 0
    assert any(row[5] is not None for row in enforced)
    use_mutant("reversed", [("w[i] - w[l] >= 0", "w[l] - w[i] >= 0")], monkeypatch)
    assert any(lost_solutions([seed], "cpsat")[1] for seed in range(400))


def test_float_weights():
    for seed in range(10):
        G = random_flow(seed, 6)
        for u, v in G.edges():
            G[u][v]["flow"] *= 0.25
        values = set()
        for option in (None, True):
            model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float, solver_options=solver_options("highs"),
                                     optimization_options={**LOOP_ONLY, OPTION: option})
            assert model.solve() and model.is_valid_solution()
            values.add(model.get_objective_value())
            stats = model.solve_statistics["weight_order_rules"]
            if option is None:
                assert stats["decision"] == "off: weight_type is not int"
            else:
                assert stats["decision"] == "on" and stats["positive_weights"] == "off: weight_type is not int"
        assert len(values) == 1


# ------------------------------------------------------------------------------- gates, statistics, options
def build(G, k, options=None, solver="highs", **kwargs):
    return fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, solver_options=solver_options(solver),
                          optimization_options={"optimize_with_greedy": False, **(options or {})}, **kwargs)


IN_LOOP = {"no_solution_with_fewer_paths": True}


def test_gates():
    G = random_flow(1)
    edge = next(iter(G.edges()))

    def stats(options=None, **kwargs):
        return build(G, 12, options, **kwargs).solve_statistics["weight_order_rules"]
    assert stats()["decision"] == "on"
    assert stats()["positive_weights"] == "off: fewer paths not excluded"
    assert stats(IN_LOOP)["positive_weights"] == 12
    assert stats({OPTION: False})["decision"].startswith("off")
    assert stats({"allow_empty_paths": True})["decision"] == "off: empty paths"
    assert stats({**IN_LOOP, "lowerbound_k": 2})["positive_weights"] == "off: lowerbound_k given"
    constraint = {"subpath_constraints": [[edge]]}
    assert stats(IN_LOOP, **constraint)["positive_weights"] == 12
    assert stats(IN_LOOP, **constraint, subpath_constraints_min_weight=0)["positive_weights"].startswith("off")
    assert stats(IN_LOOP, **constraint, subpath_constraints_min_weight=0.5)["positive_weights"].startswith("off")
    lex = stats({"optimize_with_symmetry_breaking_lexicographic_paths": True})
    assert lex["free_sorted"] == "off: lexicographic order" and lex["anchor_heaviest"] > 0
    model = build(G, 3, {"optimize_with_unitig_contraction": False}, solution_weights_superset=[1, 2, 3])
    assert OPTION not in model.solve_statistics["optimizations_applied"]
    assert "weight_order_rules" not in model.solve_statistics


@pytest.mark.parametrize("solver", SOLVERS)
def test_default_depends_on_the_solver(solver, monkeypatch):
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")  # (in the mode "auto", off with Gurobi)
    G = nx.DiGraph()
    nx.add_path(G, "sabact", flow=2)
    G["s"]["a"]["flow"] = G["c"]["t"]["flow"] = 2
    for option, weight_type in itertools.product((None, True, False), (int,) if solver == "cpsat" else (int, float)):
        model = fp.kFlowDecompCycles(G, flow_attr="flow", k=2, weight_type=weight_type, elements_to_ignore=[("a", "b")],
                                     optimization_options={OPTION: option}, solver_options=solver_options(solver))
        decision = model.solve_statistics["weight_order_rules"]["decision"]
        assert (decision == "on") == (option is True or (option is None and weight_type is int and solver == "gurobi")), decision


def test_zero_flow_and_zero_weights():
    # only weight-0 paths: the rule positive_weights must be off
    G = nx.DiGraph()
    nx.add_path(G, "sat", flow=0)
    for solver in SOLVERS:
        model = build(G, 1, IN_LOOP, solver)
        assert model.solve_statistics["weight_order_rules"]["positive_weights"] == "off: no positive flow"
        assert model.solve()
    # a plain kFlowDecomp can use weight-0 paths
    nx.set_edge_attributes(G, 1, "flow")
    for solver in SOLVERS:
        model = build(G, 3, solver=solver)
        assert model.solve() and sorted(model.get_solution()["weights"]) == [0, 0, 1]


def test_fractional_flow_values():
    G = nx.DiGraph()
    nx.add_path(G, "sat", flow=1.5)
    model = build(G, 1)
    assert model.solve_statistics["weight_order_rules"]["anchor_lowerbound"] == "off: fractional flow values"
    assert not model.solve()


def test_compatible_fixed_lists_turn_the_rules_off(monkeypatch):
    G = random_flow(2)
    path = nx.shortest_path(G, "s", "t")
    lists = [[e] for e in zip(path, path[1:])][:2]
    monkeypatch.setattr(fp.kFlowDecomp, "_get_paths_to_fix_from_safe_lists", lambda self: lists)
    model = build(G, 10, {"optimize_with_unitig_contraction": False})
    assert model.solve_statistics["weight_order_rules"]["decision"] == "off: compatible safe lists"


@pytest.mark.parametrize("cls", [fp.kFlowDecomp, fp.MinFlowDecomp])
def test_invalid_options(cls):
    G = random_flow(1, 3)
    k = {"k": 3} if cls is fp.kFlowDecomp else {}
    for options in ({OPTION: 1}, {OPTION: "auto"}, {"weight_order_rules": "free_sorted"}, {"weight_order_rules": ["sorted"]}):
        with pytest.raises(ValueError):
            cls(G, flow_attr="flow", weight_type=int, optimization_options=options, **k)


@pytest.mark.parametrize("solver", SOLVERS)
def test_mip_start_follows_the_numbering(solver):
    """A start built from a solution in any order satisfies all rows of the model."""
    started = 0
    for seed in range(12):
        G = random_flow(seed)
        paths, weights = fp.stdag.stDAG(G).decompose_using_max_bottleneck("flow")
        pairs = list(zip(paths, weights))
        random.Random(seed).shuffle(pairs)
        model = build(G, len(pairs) + 1, solver=solver)
        assert model._weight_order_rules_applied
        values = {}
        model.solver.set_start_values = values.update
        started += warmstart.set_mip_start_from_smaller_solution(model, [p for p, _ in pairs], [w for _, w in pairs])
        if solver == "gurobi" or not values:
            continue
        values = {variable.index: value for variable, value in values.items()}
        for terms, lb, ub, literal in model_rows(model):
            if literal is not None and values[literal[0]] != literal[1]:
                continue
            total = sum(c * values[i] for i, c in terms)
            assert (lb is None or total >= lb - 1e-9) and (ub is None or total <= ub + 1e-9)
    assert started >= 6

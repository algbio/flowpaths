"""
MinFlowDecompSafePaths: comparison with brute force over all decompositions, agreement of schemes, group tests and
solvers, time limits, verification of the solutions, input checks.
"""

import itertools
import random

import networkx as nx
import pytest

import flowpaths as fp
import flowpaths.minflowdecompsafepaths as module
from flowpaths.utils import solverwrapper as sw


def _gurobi_available():
    try:
        import gurobipy
        gurobipy.Env().dispose()
        return True
    except Exception:
        return False


def _cpsat_available():
    # the CP-SAT backend of SolverWrapper, if this version of flowpaths has it, and OR-Tools
    try:
        from flowpaths.utils import cpsatbackend
        cpsatbackend.import_cp_model()
        return True
    except ImportError:
        return False


FLOAT_SOLVERS = ["highs"] + (["gurobi"] if _gurobi_available() else [])
SOLVERS = FLOAT_SOLVERS + (["cpsat"] if _cpsat_available() else [])
VARIANTS = [(scheme, test) for scheme in fp.MinFlowDecompSafePaths.SCHEMES for test in fp.MinFlowDecompSafePaths.GROUP_TESTS]


# ---------------------------------------------------------------------------------------------------- brute force
def _weights_exist(paths, flow, ignored, integer=True):
    """Whether positive weights make `paths` a decomposition (exhaustive for integer weights)."""
    if not integer:
        weights, refuted = module._exact_weights(paths, {e: module.Fraction(f) for e, f in flow.items() if e not in ignored},
                                                 [0] * len(paths), False)
        # (at the minimum number of paths, the paths are linearly independent, so this is conclusive)
        assert weights is not None or refuted
        return weights is not None and all(w > 0 for w in weights)
    if len(paths) == 0:
        return all(f == 0 for e, f in flow.items() if e not in ignored)
    edges = [e for e in zip(paths[0], paths[0][1:]) if e not in ignored]
    for w in range(1, (min(flow[e] for e in edges) if edges else 1) + 1):
        for e in edges:
            flow[e] -= w
        found = _weights_exist(paths[1:], flow, ignored)
        for e in edges:
            flow[e] += w
        if found:
            return True
    return False


def _covered(constraint, path, coverage):
    edges = set(zip(path, path[1:]))
    return sum(tuple(e) in edges for e in constraint) >= len(constraint) * coverage - 1e-9


def _brute_force(G, k=None, constraints=(), coverage=1.0, ignored=(), integer=True):
    """`(k, all decompositions into at most k paths (sets of paths), the maximal safe paths)`; k: the minimum if `None`."""
    sources = [v for v in G if G.in_degree(v) == 0]
    sinks = [v for v in G if G.out_degree(v) == 0]
    routes = [tuple(p) for s in sources for t in sinks for p in nx.all_simple_paths(G, s, t)]
    flow = {(u, v): d.get("flow", 0) for u, v, d in G.edges(data=True)}
    decompositions = []
    for size in range(1, len(routes) + 1):
        if (k is not None and size > k) or (k is None and decompositions):
            break
        for paths in itertools.combinations(routes, size):
            if all(any(_covered(c, p, coverage) for p in paths) for c in constraints) \
                    and _weights_exist(list(paths), dict(flow), set(ignored), integer):
                decompositions.append(paths)
    if not decompositions:
        return None, [], []
    windows = {p[i:j] for p in decompositions[0] for i in range(len(p)) for j in range(i + 2, len(p) + 1)}
    safe = [w for w in windows if all(any(module._contains(p, w) for p in paths) for paths in decompositions)]
    return k or len(decompositions[0]), decompositions, module._maximal(safe)


def _random_graph(rng, max_inner=6, max_paths=5, max_weight=5):
    G = nx.DiGraph()
    inner = [str(i) for i in range(rng.randint(3, max_inner))]
    for _ in range(rng.randint(3, max_paths)):
        path = ["s"] + sorted(rng.sample(inner, rng.randint(1, len(inner))), key=int) + ["t"]
        w = rng.randint(1, max_weight)
        for u, v in zip(path, path[1:]):
            G.add_edge(u, v, flow=(G.edges[u, v]["flow"] if G.has_edge(u, v) else 0) + w)
    return G


def _num_routes(G):
    return sum(1 for _ in nx.all_simple_paths(G, "s", "t"))


def _instances(first_seed, count, max_routes=12, **kwargs):
    seed = first_seed
    while count > 0:
        rng = random.Random(seed)
        G = _random_graph(rng, **kwargs)
        seed += 1
        if _num_routes(G) <= max_routes:
            count -= 1
            yield seed - 1, rng, G


def _solve(G, solver="highs", solver_options=None, **kwargs):
    model = fp.MinFlowDecompSafePaths(
        G, "flow", solver_options={"external_solver": solver, "threads": 1, **(solver_options or {})}, **kwargs)
    model.solve()
    return model


def _result(model):
    assert model.is_solved(), model.solve_statistics
    return sorted(tuple(p) for p in model.get_safe_paths())


# ---------------------------------------------------------------------------------------------------- tests
@pytest.mark.parametrize("solver", SOLVERS)
def test_brute_force(solver):
    several = beyond = 0
    for seed, _, G in _instances(0, 60):
        k, decompositions, safe = _brute_force(G)
        for scheme, group_test in VARIANTS:
            model = _solve(G, solver, scheme=scheme, group_test=group_test)
            assert model.k == k
            assert _result(model) == safe, (seed, scheme, group_test)
            assert model.get_unproven_paths() == []
        several += len(decompositions) > 1
        beyond += safe != model._flow_safe
    # the instances are not trivial
    assert several >= 10 and beyond >= 10


@pytest.mark.parametrize("solver", SOLVERS)
def test_brute_force_subpath_constraints(solver):
    changed = 0
    for seed, rng, G in _instances(1000, 50):
        routes = [tuple(p) for p in nx.all_simple_paths(G, "s", "t")]
        constraints = []
        for _ in range(rng.randint(1, 2)):
            edges = list(zip(*(lambda p: (p, p[1:]))(rng.choice(routes))))
            if rng.random() < 0.5:   # a contiguous path, otherwise a sequence with gaps
                i = rng.randrange(len(edges))
                constraints.append(edges[i:i + 3])
            else:
                constraints.append(sorted(rng.sample(edges, min(len(edges), 2)), key=edges.index))
        coverage = rng.choice([1.0, 1.0, 0.5])
        k, _, safe = _brute_force(G, constraints=constraints, coverage=coverage)
        for scheme, group_test in VARIANTS:
            model = _solve(G, solver, scheme=scheme, group_test=group_test, subpath_constraints=constraints,
                           subpath_constraints_coverage=coverage)
            if k is None:
                assert not model.is_solved() and model.get_safe_paths() == []
                continue
            assert model.k == k and _result(model) == safe, (seed, scheme, group_test, constraints, coverage)
        changed += safe != _brute_force(G)[2]
    assert changed >= 5


@pytest.mark.parametrize("solver", SOLVERS)
def test_brute_force_larger_k(solver):
    fewer = 0
    for seed, _, G in _instances(2000, 25, max_routes=9):
        optimum, _, safe_at_optimum = _brute_force(G)
        for k in (optimum + 1, optimum + 2):
            _, _, safe = _brute_force(G, k=k)
            for scheme, group_test in VARIANTS:
                assert _result(_solve(G, solver, k=k, scheme=scheme, group_test=group_test)) == safe, (seed, k, scheme, group_test)
        fewer += safe != safe_at_optimum
        assert _result(_solve(G, solver, k=optimum)) == safe_at_optimum
        if optimum > 1:
            model = _solve(G, solver, k=optimum - 1)
            assert not model.is_solved()
            assert model.solve_statistics["status"] == "infeasible"
            assert model.get_safe_paths() == []
    assert fewer >= 3


@pytest.mark.parametrize("solver", FLOAT_SOLVERS)
def test_brute_force_float_weights(solver):
    for seed, _, G in _instances(3000, 40):
        k, _, safe = _brute_force(G, integer=False)
        for scheme, group_test in VARIANTS:
            model = _solve(G, solver, scheme=scheme, group_test=group_test, weight_type=float)
            assert model.k == k and _result(model) == safe, (seed, scheme, group_test)


@pytest.mark.parametrize("solver", SOLVERS)
def test_brute_force_ignored_and_zero_edges(solver):
    for seed, rng, G in _instances(4000, 40, max_routes=10):
        nodes = ["s"] + sorted([v for v in G if v not in "st"], key=int) + ["t"]
        # an edge of flow 0 (no path of a decomposition uses it), and ignored edges with arbitrary flow values
        candidates = [(u, v) for i, u in enumerate(nodes) for v in nodes[i + 1:] if not G.has_edge(u, v)]
        if candidates:
            G.add_edge(*rng.choice(candidates), flow=0)
        ignored = rng.sample(sorted(G.edges), rng.randint(0, 2))
        for e in ignored:
            G.edges[e]["flow"] = rng.randint(0, 9)
        if _num_routes(G) > 13:
            continue
        k, _, safe = _brute_force(G, ignored=ignored)
        for scheme, group_test in VARIANTS:
            model = _solve(G, solver, scheme=scheme, group_test=group_test, elements_to_ignore=ignored)
            assert model.k == k and _result(model) == safe, (seed, scheme, group_test, ignored)


@pytest.mark.parametrize("solver", SOLVERS)
def test_brute_force_node_weights(solver):
    for seed, rng, G in _instances(5000, 30, max_routes=9):
        # node flows of the same decomposition; "." of the expanded graph written out by hand
        H = nx.DiGraph()
        for u, v in G.edges:
            H.add_edge(u, v)
        for v in H:
            H.nodes[v]["flow"] = sum(d["flow"] for _, _, d in (G.in_edges(v, data=True) or G.out_edges(v, data=True)))
        H.nodes["s"]["flow"] = sum(d["flow"] for _, _, d in G.out_edges("s", data=True))
        expanded, ignored = nx.DiGraph(), []
        for v in H:
            expanded.add_edge(v + "a", v + "b", flow=H.nodes[v]["flow"])
        for u, v in H.edges:
            expanded.add_edge(u + "b", v + "a")
            ignored.append((u + "b", v + "a"))
        k, _, safe = _brute_force(expanded, ignored=ignored)
        safe = sorted(tuple(v[:-1] for v in p[::2]) for p in safe)
        for scheme, group_test in VARIANTS:
            model = _solve(H, solver, scheme=scheme, group_test=group_test, flow_attr_origin="node")
            assert model.k == k and _result(model) == safe, (seed, scheme, group_test)
            assert all(p[0] == "s" and p[-1] == "t" for p in model.get_solution()["paths"])


def test_node_weights_additional_starts_and_ends():
    G = nx.DiGraph()
    for v, f in [("a", 3), ("b", 5), ("c", 5), ("d", 1)]:
        G.add_node(v, flow=f)
    G.add_edges_from([("a", "b"), ("b", "c"), ("c", "d")])
    assert not _solve(G, flow_attr_origin="node").is_solved()
    model = _solve(G, flow_attr_origin="node", additional_starts=["b"], additional_ends=["c"])
    # two paths: weights 3 + 2 through b, c, and 1 + 4: at least three paths; b, c is in all
    assert model.is_solved()
    assert all(set(p) <= set("abcd") for p in model.get_safe_paths())
    decomposition = model.get_solution()
    assert len(decomposition["paths"]) == model.k
    assert any(module._contains(tuple(p), ("b", "c")) for p in model.get_safe_paths())


def _ambiguous_graph(blocks=3):
    """A chain of blocks of three parallel routes with flows 2, 2, 3: many decompositions into 3 paths."""
    G = nx.DiGraph()
    for b in range(blocks):
        for name, f in (("x", 2), ("y", 2), ("z", 3)):
            G.add_edge(f"v{b}", f"{name}{b}", flow=f)
            G.add_edge(f"{name}{b}", f"v{b + 1}", flow=f)
    return G


@pytest.mark.parametrize("solver", SOLVERS)
def test_time_limit_returns_only_proven_paths(solver, monkeypatch):
    G = _ambiguous_graph()
    G.add_edge("v3", "w", flow=7)
    complete = _result(_solve(G, solver))

    # the solver reaches the time limit in the second group test
    original = module._GroupTester._solve_once
    calls = []

    def limited(self, windows):
        calls.append(len(windows))
        if len(calls) > 1:
            raise module._Stop("time_limit")
        return original(self, windows)
    monkeypatch.setattr(module._GroupTester, "_solve_once", limited)
    for scheme in fp.MinFlowDecompSafePaths.SCHEMES:
        calls.clear()
        model = _solve(G, solver, scheme=scheme)
        assert not model.is_solved()
        assert model.solve_statistics["status"] == "time_limit"
        assert model.get_solution()["complete"] is False
        proven = [tuple(p) for p in model.get_safe_paths()]
        assert proven and all(any(module._contains(q, p) for q in complete) for p in proven)
        # every safe path is in a proven or an undecided path
        undecided = [tuple(p) for p in model.get_unproven_paths()]
        assert undecided
        assert all(any(module._contains(q, p) for q in proven + undecided) for p in complete)


@pytest.mark.parametrize("ignored", [[], [("v0", "x0")]])
def test_time_limit_before_the_first_decomposition(ignored, monkeypatch):
    G = _ambiguous_graph()
    complete = _result(_solve(G, elements_to_ignore=ignored))
    monkeypatch.setattr(fp.MinFlowDecomp, "solve", lambda self: False)
    monkeypatch.setattr(fp.MinFlowDecompSafePaths, "_time_is_over", lambda self: True)
    model = _solve(G, elements_to_ignore=ignored)
    assert not model.is_solved() and model.solve_statistics["status"] == "time_limit"
    assert model.k is None and model.get_solution()["paths"] is None
    proven = [tuple(p) for p in model.get_safe_paths()]
    assert proven and all(any(module._contains(q, p) for q in complete) for p in proven)


@pytest.mark.parametrize("solver", SOLVERS)
def test_real_time_limit(solver):
    G = _ambiguous_graph(9)
    model = _solve(G, solver, solver_options={"time_limit": 0.05})
    assert model.solve_statistics["status"] in ("time_limit", "complete")
    assert len(model.get_safe_paths()) > 0


@pytest.mark.parametrize("solver", SOLVERS)
def test_false_infeasible_is_never_a_proof(solver, monkeypatch):
    """The model of a group test always has a solution, so "infeasible" is an error of the solver."""
    G = _ambiguous_graph()
    original = sw.SolverWrapper.get_model_status
    model = fp.MinFlowDecompSafePaths(G, "flow", k=3, solver_options={"external_solver": solver, "threads": 1})
    tests = []
    solve_once = module._GroupTester._solve_once

    def wrong(self, windows):
        tests.append(1)
        monkeypatch.setattr(sw.SolverWrapper, "get_model_status", lambda self, raw=False: "kInfeasible")
        try:
            return solve_once(self, windows)
        finally:
            monkeypatch.setattr(sw.SolverWrapper, "get_model_status", original)
    monkeypatch.setattr(module._GroupTester, "_solve_once", wrong)
    assert model.solve() is False
    assert tests and model.solve_statistics["status"] == "solver_error"
    assert sorted(map(tuple, model.get_safe_paths())) == model._flow_safe
    assert model.solve_statistics["unexpected_solver_status"] == "kInfeasible"
    assert model.solve_statistics["num_false_infeasible"] == (1 if solver == "highs" else 0)


def test_highs_false_infeasible_is_repaired_without_presolve(monkeypatch):
    G = _ambiguous_graph()
    safe = _result(_solve(G))
    original, wrong = sw.SolverWrapper.get_model_status, [True]
    model = fp.MinFlowDecompSafePaths(G, "flow", solver_options={"external_solver": "highs", "threads": 1})
    solve_once = module._GroupTester._solve_once

    def first_wrong(self, windows):
        monkeypatch.setattr(sw.SolverWrapper, "get_model_status",
                            lambda self, raw=False: "kInfeasible" if wrong and wrong.pop() else original(self, raw))
        return solve_once(self, windows)
    monkeypatch.setattr(module._GroupTester, "_solve_once", first_wrong)
    assert model.solve() and model.solve_statistics["num_false_infeasible"] == 1
    assert _result(model) == safe


def test_confirmation_by_a_second_solver(monkeypatch):
    G = _ambiguous_graph()
    safe = _result(_solve(G))
    # A main solver that wrongly answers that everything is safe
    original = module._GroupTester.test

    def wrong(self, windows):
        return None if self is self.owner._testers["main"] else original(self, windows)
    monkeypatch.setattr(module._GroupTester, "test", wrong)
    assert _result(_solve(G)) != safe
    model = _solve(G, confirm_solver_options={"external_solver": SOLVERS[-1], "threads": 1})
    assert _result(model) == safe
    assert model.solve_statistics["num_overturned"] > 0


@pytest.mark.parametrize("solver", SOLVERS)
def test_false_decompositions_are_excluded(solver, monkeypatch):
    """A solution of the solver that is not a decomposition is rejected, and the search goes on."""
    for seed, _, G in _instances(6000, 8):
        safe = _brute_force(G)[2]
        original = fp.MinFlowDecompSafePaths._verify
        rejected = []

        def verify(self, paths, weights):
            # wrongly refute the first solutions of the group tests: they are then found again in another order
            if self._paths is not None and len(rejected) < 2:
                rejected.append(1)
                return None, None, True
            return original(self, paths, weights)
        monkeypatch.setattr(fp.MinFlowDecompSafePaths, "_verify", verify)
        model = _solve(G, solver)
        monkeypatch.setattr(fp.MinFlowDecompSafePaths, "_verify", original)
        assert model.solve_statistics["num_rejected_decompositions"] == len(rejected)
        if not rejected:
            assert _result(model) == safe, seed


def test_verification_is_exact():
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=10 ** 9 + 1)
    G.add_edge("a", "t", flow=10 ** 9)
    G.add_edge("a", "u", flow=1)
    model = _solve(G)
    paths = [("s", "a", "t"), ("s", "a", "u")]
    assert model._verify(paths, [10 ** 9, 1]) == (paths, [10 ** 9, 1], False)
    # the weights are recomputed from the paths, whatever the numerical noise
    assert model._verify(paths, [10 ** 9 + 3.2, 0.4]) == (paths, [10 ** 9, 1], False)
    # one path is not a decomposition, and this is proven
    assert model._verify(paths[:1], [10 ** 9]) == (None, None, True)
    # not a path of the graph
    assert model._verify([("s", "t")], [1]) == (None, None, False)


def test_exact_weights():
    paths = [("s", "a", "t"), ("s", "b", "t"), ("s", "a", "b", "t")]
    flow = {("s", "a"): 5, ("s", "b"): 1, ("a", "t"): 3, ("a", "b"): 2, ("b", "t"): 3}
    assert module._exact_weights(paths, flow, [0, 0, 0], True) == ([3, 1, 2], False)
    flow[("a", "b")] = 3
    assert module._exact_weights(paths, flow, [0, 0, 0], True) == (None, True)
    # dependent paths: the free weight is the given one, and a failure proves nothing
    paths = [("s", "a", "b", "t"), ("s", "c", "b", "d"), ("s", "a", "b", "d"), ("s", "c", "b", "t")]
    flow = {("s", "a"): 2, ("s", "c"): 2, ("a", "b"): 2, ("c", "b"): 2, ("b", "t"): 2, ("b", "d"): 2}
    weights, _ = module._exact_weights(paths, flow, [1, 1, 1, 1], True)
    assert weights == [1, 1, 1, 1]
    assert module._exact_weights(paths, flow, [5, 5, 5, 5], True) == (None, False)


@pytest.mark.parametrize("solver", FLOAT_SOLVERS)
def test_non_conserved_float_flow_noise(solver):
    G = nx.DiGraph()
    for path, w in ((["s", "a", "b", "t"], 0.1), (["s", "a", "c", "t"], 0.2), (["s", "b", "t"], 0.7), (["s", "c", "t"], 1.3)):
        for e in zip(path, path[1:]):
            G.add_edge(*e, flow=(G.edges[e]["flow"] if G.has_edge(*e) else 0) + w)
    model = _solve(G, solver, weight_type=float)
    assert _result(model) == [("s", "a", "b", "t"), ("s", "a", "c", "t"), ("s", "b", "t"), ("s", "c", "t")]


@pytest.mark.parametrize("solver", SOLVERS)
def test_simple_graphs(solver):
    # one path; the solver is not used for the paths of positive excess flow
    G = nx.DiGraph()
    nx.add_path(G, "sabt", flow=3)
    model = _solve(G, solver)
    assert _result(model) == [tuple("sabt")] and model.k == 1 and model.solve_statistics["num_group_tests"] == 0
    # two components
    nx.add_path(G, "wxy", flow=1)
    G.add_edge("w", "y", flow=2)
    model = _solve(G, solver)
    assert _result(model) == [tuple("sabt"), tuple("wxy"), tuple("wy")] and model.k == 3
    # solve() can be called again
    assert model.solve() and model.k == 3
    # large flows
    H = _ambiguous_graph(2)
    for e in H.edges:
        H.edges[e]["flow"] *= 10 ** 6
    expected = _result(_solve(_ambiguous_graph(2), solver))
    assert _result(_solve(H, solver)) == expected


def test_options_that_lose_decompositions_are_not_passed():
    options = {"optimize_with_greedy": True, "external_safe_paths": [[("v0", "x0"), ("x0", "v1"), ("v1", "x1")]],
               "optimize_with_symmetry_breaking_lexicographic_paths": True, "optimize_with_safe_sequences": False}
    G = _ambiguous_graph(2)
    given = dict(options)
    model = _solve(G, k=3, optimization_options=options)
    assert options == given
    assert _result(model) == _result(_solve(G, k=3))
    tester = model._testers["main"].model
    assert not tester.optimize_with_symmetry_breaking_lexicographic_paths
    assert not tester.optimize_with_safe_sequences
    assert not tester.optimize_with_greedy


@pytest.mark.parametrize("options", [
    {"optimize_with_safe_sequences": False, "optimize_with_safe_paths": True},
    {"optimize_with_safe_sequences": False, "optimize_with_flow_safe_paths": False, "optimize_with_safe_zero_edges": False},
    {"optimize_with_safety_as_subpath_constraints": True},
    {"optimize_with_unitig_contraction": False, "optimize_with_product_flow_conservation": True},
    {"optimize_with_unitig_contraction": True, "optimize_with_product_flow_conservation": False},
    {"optimize_with_tight_weight_bounds": False, "optimize_with_lp_tightening_constraints": True},
    {"safe_lists_selection": "antichain"},
])
def test_optimization_options_do_not_change_the_safe_paths(options):
    for seed, _, G in _instances(7000, 12):
        assert _result(_solve(G, optimization_options=options)) == _brute_force(G)[2], seed


def test_infeasible_integer_weights():
    G = nx.DiGraph()
    nx.add_path(G, "sat", flow=1.5)
    model = _solve(G, weight_type=int)
    assert not model.is_solved() and model.solve_statistics["status"] == "infeasible"
    assert model.get_safe_paths() == []
    assert _result(_solve(G, weight_type=float)) == [tuple("sat")]


def test_invalid_input():
    G = _ambiguous_graph(1)
    for kwargs in ({"scheme": "bottom-up"}, {"group_test": "all"}, {"k": 0}, {"k": 2.0}, {"k": True},
                   {"subpath_constraints_min_weight": 0}, {"additional_starts": ["x0"]}, {"weight_type": str}):
        with pytest.raises(ValueError):
            _solve(G, **kwargs)
    with pytest.raises(Exception):
        fp.MinFlowDecompSafePaths(G, "flow").get_safe_paths()
    H = G.copy()
    H.edges["v0", "x0"]["flow"] = 5
    with pytest.raises(ValueError):
        _solve(H)
    H.edges["v0", "x0"]["flow"] = -2
    with pytest.raises(ValueError):
        _solve(H, elements_to_ignore=[("x0", "v1")])
    H = G.copy()
    H.add_edge("v1", "v0", flow=1)
    with pytest.raises(ValueError):
        _solve(H)

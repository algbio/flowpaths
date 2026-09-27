"""
Tests of the safety cuts and restarts of the core (flowpaths/utils/safetycuts.py, flowpaths/utils/safetyrestarts.py):

- `optimize_with_safety_excess_cuts`: the claim Σ_j w_j occ_j(P) >= excess(P) on the ground-truth decompositions of
  random DAGs and graphs with cycles (also with ignored edges); the maximal walks agree with the flow-safe paths of
  Khan et al.; the optimum of MinFlowDecomp (and MinFlowDecompCycles) is the same with and without the cuts, also with
  subpath constraints, ignored edges, contraction and given weights.
- `optimize_with_exact_cut_weights`: the claim "a level cut with k positive exact edges determines the weights" on the
  ground truth; the same optimum on and off.
- `optimize_with_safety_restarts`: the same optimum as without restarts (kLeastAbsErrors, kLeastAbsErrorsCycles).
- A tiny model subclass declaring only the hooks gets the cuts.
- The shared level-cut helper gives MinGenSet the same partition constraints as before.
"""

import itertools
import random
from collections import Counter

import networkx as nx
import pytest

import flowpaths as fp
import flowpaths.abstractpathmodeldag as pathmodel
from flowpaths.utils import safetycuts
from flowpaths.utils import safetyflowdecomp as sfd

from test_contraction import random_graph, random_subpaths, random_cyclic_graph

SOLVER_OPTIONS = {"external_solver": "highs", "threads": 1, "time_limit": 60}
EXCESS = {"optimize_with_safety_excess_cuts": True}
EXCESS_LINEAR = {"optimize_with_safety_excess_cuts": True, "safety_excess_cuts_mode": "linear"}
CUT_WEIGHTS = {"optimize_with_exact_cut_weights": True}
BOTH = {**EXCESS, **CUT_WEIGHTS}
CONFIGS = {"excess": EXCESS, "excess_linear": EXCESS_LINEAR, "cut_weights": CUT_WEIGHTS, "both": BOTH}
NO_GREEDY = {"optimize_with_greedy": False}


def occurrences(walk_nodes: list, pattern_edges: tuple) -> int:
    edges = list(zip(walk_nodes[:-1], walk_nodes[1:]))
    ell = len(pattern_edges)
    return sum(1 for p in range(len(edges) - ell + 1) if tuple(edges[p:p + ell]) == tuple(pattern_edges))


def random_ignored(G: nx.DiGraph, seed: int, fraction: float = 0.2) -> list:
    rnd = random.Random(seed)
    return [e for e in sorted(G.edges()) if rnd.random() < fraction]


# ------------------------------------------------------------------------------------------ the claims (ground truth)

@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("with_ignored", [False, True])
def test_excess_claim_on_ground_truth_dag(seed, with_ignored):
    G, paths, weights = random_graph(seed)
    stG = fp.stDAG(G)
    ignored = set(random_ignored(G, seed)) if with_ignored else set()
    if with_ignored:
        # the flow of an ignored edge is arbitrary: change it, it must not matter
        for e in ignored:
            G.edges[e]["flow"] += 7
    exact = {e: G.edges[e]["flow"] for e in G.edges() if e not in ignored}
    walks = safetycuts.excess_safe_walks(stG, exact)
    full_paths = [[stG.source] + p + [stG.sink] for p in paths]
    for walk, excess in walks:
        assert len(walk) >= 2 and excess > 0
        assert sum(w * occurrences(p, walk) for p, w in zip(full_paths, weights)) >= excess - 1e-9


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("with_ignored", [False, True])
def test_excess_claim_on_ground_truth_cycles(seed, with_ignored):
    G, walks_nodes, weights = random_cyclic_graph(seed)
    stG = fp.stDiGraph(G)
    ignored = set(random_ignored(G, seed)) if with_ignored else set()
    exact = {e: G.edges[e]["flow"] for e in G.edges() if e not in ignored}
    walks = safetycuts.excess_safe_walks(stG, exact, max_walks=2000)
    full = [[stG.source] + w + [stG.sink] for w in walks_nodes]
    for walk, excess in walks:
        assert all(stG.source not in e and stG.sink not in e for e in walk)
        assert sum(w * occurrences(p, walk) for p, w in zip(full, weights)) >= excess - 1e-9


@pytest.mark.parametrize("seed", range(30))
def test_excess_walks_agree_with_khan_flow_safe_paths(seed):
    G, _, _ = random_graph(seed)
    stG = fp.stDAG(G)
    exact = {e: G.edges[e]["flow"] for e in G.edges()}
    mine = {walk for walk, _ in safetycuts.excess_safe_walks(stG, exact)}
    khan = {tuple(p) for p in sfd.compute_flow_decomp_safe_paths(G, "flow") if len(p) >= 2}

    def contains(big, small):
        return any(big[i:i + len(small)] == small for i in range(len(big) - len(small) + 1))

    # Khan's maximal safe paths are subpaths of the maximal walks, and the maximal walks are among them
    assert all(any(contains(m, k) for m in mine) for k in khan)
    assert mine <= khan


@pytest.mark.parametrize("seed", range(60))
def test_exact_cut_claim_on_ground_truth(seed):
    G, paths, weights = random_graph(seed)
    stG = fp.stDAG(G)
    k = len(paths)
    full = [set(zip([stG.source] + p + [stG.sink], p + [stG.sink])) for p in paths]
    for cut in stG.get_level_cuts():
        positive = [c for c in cut if c in G.edges() and G.edges[c]["flow"] > 0]
        # every path crosses the cut exactly once
        assert all(len(set(cut) & edges) == 1 for edges in full)
        if len(positive) == k:
            assert Counter(weights) == Counter(G.edges[c]["flow"] for c in positive)


@pytest.mark.parametrize("seed", range(40))
def test_level_cuts_give_the_same_min_gen_set_partitions(seed):
    # The shared helper stDAG.get_level_cuts() reproduces the previous (own) computation of MinFlowDecomp
    G, _, _ = random_graph(seed)
    ignored = random_ignored(G, seed, 0.1)
    mfd = fp.MinFlowDecomp(G, flow_attr="flow", elements_to_ignore=ignored, solver_options=SOLVER_OPTIONS)

    def previous(min_constraint_len, limit):
        level, max_level = {}, 0
        for node in nx.topological_sort(mfd.G):
            level[node] = 0 if mfd.G.in_degree(node) == 0 else max(level[n] for n in mfd.G.predecessors(node)) + 1
            max_level = max(max_level, level[node])
        level_edges = [[] for _ in range(max_level)]
        for u, v in mfd.G.edges():
            for i in range(level[u], level[v]):
                level_edges[i].append((u, v))
        source_flow = mfd._get_source_flow()
        constraints = set()
        for i in range(max_level):
            parts = [mfd.G.edges[e]["flow"] for e in level_edges[i] if e not in mfd.edges_to_ignore]
            if sum(parts) == source_flow and len(parts) >= min_constraint_len:
                constraints.add(tuple(sorted(parts)))
        result = sorted([list(c) for c in constraints], key=lambda x: min(x))
        result = [c for i, c in enumerate(result) if i == 0 or min(c) != min(result[i - 1])]
        return result[:limit] if limit is not None else result

    for min_len, limit in [(1, None), (2, 3)]:
        assert mfd._get_partition_constraints_for_min_gen_set(min_len, limit) == previous(min_len, limit)


# ------------------------------------------------------------------------------------------ on/off: the same optimum

def mfd_cases(seed: int):
    G, paths, weights = random_graph(seed, max_weight=6)
    cases = [("plain", G, {})]
    cases.append(("subpaths", G, {"subpath_constraints": random_subpaths(paths, seed)}))
    cases.append(("ignored", G, {"elements_to_ignore": random_ignored(G, seed)}))
    return cases


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("extra", [{}, {"optimize_with_unitig_contraction": True}, {"optimize_with_given_weights": True}],
                         ids=["base", "unitigs", "given_weights"])
def test_min_flow_decomp_same_optimum(seed, extra):
    for name, G, kwargs in mfd_cases(seed):
        objectives = {}
        for config, options in [("off", {})] + list(CONFIGS.items()):
            model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options={**NO_GREEDY, **extra, **options},
                                     solver_options=SOLVER_OPTIONS, **kwargs)
            model.solve()
            assert model.is_solved(), (name, config)
            assert model.is_valid_solution(), (name, config)
            objectives[config] = model.get_objective_value()
        assert len(set(objectives.values())) == 1, (name, objectives)


@pytest.mark.parametrize("seed", range(25))
def test_kflowdecomp_same_feasibility(seed):
    # At k = the optimum and at k = optimum - 1 (infeasible), with the cuts on and off
    for name, G, kwargs in mfd_cases(seed):
        mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS, **kwargs)
        mfd.solve()
        opt = mfd.get_objective_value()
        for k in [opt - 1, opt] if opt > 1 else [opt]:
            results = set()
            for options in [{}] + list(CONFIGS.values()):
                model = fp.kFlowDecomp(G, flow_attr="flow", k=k, weight_type=int, optimization_options={**NO_GREEDY, **options},
                                       solver_options=SOLVER_OPTIONS, **kwargs)
                model.solve()
                results.add(model.is_solved())
                if model.is_solved():
                    assert model.is_valid_solution()
            assert results == {k == opt}, (name, k)


@pytest.mark.parametrize("seed", range(20))
def test_cuts_trigger_on_width_instances(seed):
    # With k = the size of a level cut, the weights are determined, and the solution is valid
    G, paths, weights = random_graph(seed, max_weight=6)
    stG = fp.stDAG(G)
    best = max(len([c for c in cut if c in G.edges() and G.edges[c]["flow"] > 0]) for cut in stG.get_level_cuts())
    model = fp.kFlowDecomp(G, flow_attr="flow", k=best, weight_type=int, optimization_options={**NO_GREEDY, **BOTH},
                           solver_options=SOLVER_OPTIONS)
    assert model.solve_statistics["exact_cut_weights"] in ("given", "determined")
    model.solve()
    if model.is_solved():
        assert model.is_valid_solution()
        cut_values = None
        for cut in stG.get_level_cuts():
            positive = [c for c in cut if c in G.edges() and G.edges[c]["flow"] > 0]
            if len(positive) == best:
                cut_values = Counter(G.edges[c]["flow"] for c in positive)
                break
        assert Counter(model.get_solution()["weights"]) == cut_values


@pytest.mark.parametrize("seed", range(20))
def test_min_flow_decomp_cycles_same_optimum(seed):
    G, walks, weights = random_cyclic_graph(seed)
    objectives = []
    for options in [{}, EXCESS, EXCESS_LINEAR]:
        model = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=int, optimization_options=options, solver_options=SOLVER_OPTIONS)
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        objectives.append(model.get_objective_value())
    assert len(set(objectives)) == 1


def test_excess_cuts_fix_flow_safe_paths_with_ignored_edges():
    # Bug E27: the flow-safe paths of Khan et al. used the flow of ignored edges (a -> b -> d), which cut off the
    # only solution x -> a -> c -> d -> y forced by the subpath constraint
    G = nx.DiGraph()
    for u, v, f in [("a", "b", 5), ("a", "c", 5), ("b", "d", 5), ("c", "d", 5), ("x", "a", 10), ("d", "y", 10)]:
        G.add_edge(u, v, flow=f)
    ignored = [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]
    for options in [{}, BOTH]:
        model = fp.kFlowDecomp(G, flow_attr="flow", k=1, elements_to_ignore=ignored, subpath_constraints=[[("a", "c")]],
                               optimization_options=options, solver_options=SOLVER_OPTIONS)
        model.solve()
        assert model.is_solved()
        assert model.get_solution()["paths"] == [["x", "a", "c", "d", "y"]]


def test_linear_special_case_and_statistics():
    # Two disjoint chains: k = 2 = the number of fixed layers, every safe path is inside a fixed layer
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 3), ("a", "b", 3), ("b", "c", 3), ("c", "t", 3), ("s", "x", 5), ("x", "y", 5), ("y", "t", 5)]:
        G.add_edge(u, v, flow=f)
    model = fp.kFlowDecomp(G, flow_attr="flow", k=2, optimization_options={**NO_GREEDY, **BOTH}, solver_options=SOLVER_OPTIONS)
    model.solve()
    stats = model.solve_statistics
    assert model.is_solved() and model.is_valid_solution()
    assert stats["safety_excess_cuts"] > 0 and stats["safety_excess_cuts_linear"] == stats["safety_excess_cuts"]
    assert stats["safety_excess_cuts_vars"] == 0
    assert stats["exact_cut_weights"] == "given"
    assert {"optimize_with_safety_excess_cuts", "optimize_with_exact_cut_weights"} <= stats["optimizations_applied"]


def test_invalid_mode():
    G, _, _ = random_graph(0)
    with pytest.raises(ValueError):
        fp.kFlowDecomp(G, flow_attr="flow", k=2, optimization_options={"safety_excess_cuts_mode": "all"})


# ------------------------------------------------------------------------------------------ a new model gets the features

class TinyFlowDecomp(pathmodel.AbstractPathModelDAG):
    """A minimal k-flow decomposition (float weights), declaring only the hooks of the core."""
    supports_symmetry_breaking_weight_order = True

    def __init__(self, G, flow_attr, k, optimization_options=None):
        self.stG = fp.stDAG(G)
        self.flow_attr = flow_attr
        self.w_max = max(G.edges[e][flow_attr] for e in G.edges())
        options = dict(optimization_options or {})
        options["trusted_edges_for_safety"] = self.stG.get_non_zero_flow_edges(flow_attr=flow_attr, edges_to_ignore=self.stG.source_sink_edges)
        super().__init__(self.stG, k, optimization_options=options, solver_options=SOLVER_OPTIONS, solve_statistics={})
        self.create_solver_and_paths()
        self.w = self.solver.add_variables(range(k), name_prefix="tw", lb=0, ub=self.w_max, var_type="continuous")
        self.pi = self.solver.add_variables(self.edge_indexes, name_prefix="tpi", lb=0, ub=self.w_max, var_type="continuous")
        for (u, v) in self.G.edges():
            if (u, v) in self.G.source_sink_edges:
                continue
            for i in range(k):
                self._encode_path_weight_product(i, self.edge_vars[(u, v, i)], self.w[i], self.pi[(u, v, i)], 0, self.w_max, f"tp_{u}_{v}_{i}")
            self.solver.add_constraint(self.solver.quicksum(self.pi[(u, v, i)] for i in range(k)) == self.G.edges[(u, v)][flow_attr], name=f"tf_{u}_{v}")

    # the hooks
    def _exact_flow_edges(self):
        return {e: self.G.edges[e][self.flow_attr] for e in self.G.edges() if e not in self.G.source_sink_edges}

    def _path_weight_terms(self):
        return {i: self.w[i] for i in range(self.k)}

    def _edge_weight_product_vars(self):
        return {key: var for key, var in self.pi.items() if key[:2] not in self.G.source_sink_edges}

    def get_solution(self):
        return self.get_solution_paths()

    def get_objective_value(self):
        return self.k

    def get_lowerbound_k(self):
        return 1

    def is_valid_solution(self):
        return True


@pytest.mark.parametrize("seed", range(10))
def test_new_model_gets_the_features_from_the_hooks(seed):
    G, paths, weights = random_graph(seed, max_weight=6)
    mfd = fp.MinFlowDecomp(G, flow_attr="flow", solver_options=SOLVER_OPTIONS)
    mfd.solve()
    k = mfd.get_objective_value()
    for kk in ([k - 1, k] if k > 1 else [k]):
        results = set()
        for options in [{}, BOTH]:
            model = TinyFlowDecomp(G, "flow", kk, optimization_options=options)
            model.solve()
            results.add(model.is_solved())
            if options and model.solve_statistics.get("safety_excess_walks", 0) > 0:
                assert "optimize_with_safety_excess_cuts" in model.solve_statistics["optimizations_applied"] \
                    or model.solve_statistics["safety_excess_cuts"] == 0
            if options:
                assert "exact_cut_max_positive_edges" in model.solve_statistics
        assert results == {kk == k}


# ------------------------------------------------------------------------------------------ restarts

def noisy(G, seed, amount=3):
    rnd = random.Random(seed)
    H = G.copy()
    for u, v in H.edges():
        H[u][v]["flow"] = max(0, H[u][v]["flow"] + rnd.randint(-amount, amount))
    return H


RESTARTS = {"optimize_with_safety_restarts": True, "safety_restarts_phase_time": 1e-3, "objective_bound_heuristics": []}


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kLeastAbsErrorsCycles])
def test_restarts_same_optimum(seed, cls):
    if cls is fp.kLeastAbsErrors:
        G, paths, _ = random_graph(seed, num_paths=4)
        k = len(paths)
    else:
        G, paths, _ = random_cyclic_graph(seed)
        k = 2
    G = noisy(G, seed)
    objectives = []
    for options in [{}, RESTARTS]:
        model = cls(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options, solver_options=SOLVER_OPTIONS)
        model.solve()
        assert model.is_solved()
        assert model.is_valid_solution()
        objectives.append(model.get_objective_value())
        if options:
            assert "safety_restarts" in model.solve_statistics
    assert objectives[0] == pytest.approx(objectives[1])


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("cls", [fp.kLeastAbsErrors, fp.kLeastAbsErrorsCycles])
def test_restarts_rebuild_with_the_incumbent(seed, cls, monkeypatch):
    # Force a restart: after the first (short) phase, the "incumbent" is an optimal solution of the reference model.
    # The model is rebuilt with U = its objective value, gets it as a MIP start (DAGs), and has the same optimum.
    if cls is fp.kLeastAbsErrors:
        G, paths, _ = random_graph(100 + seed, n=9, num_paths=4)
        k = len(paths)
    else:
        G, paths, _ = random_cyclic_graph(seed)
        k = 2
    G = noisy(G, seed)
    reference = cls(G, flow_attr="flow", k=k, weight_type=int, optimization_options={"objective_bound_heuristics": []},
                    solver_options=SOLVER_OPTIONS)
    reference.solve()
    assert reference.is_solved()
    walks, weights = reference._objective_bound_solution_walks_and_weights()
    assert reference._objective_bound_evaluate(walks, weights) == pytest.approx(reference.get_objective_value())
    incumbent = (reference.get_objective_value(), walks, weights)
    calls = []
    original = cls._safety_restarts_incumbent

    def patched(self):
        calls.append(1)
        return incumbent if len(calls) == 1 else original(self)

    monkeypatch.setattr(cls, "_safety_restarts_incumbent", patched)
    model = cls(G, flow_attr="flow", k=k, weight_type=int, optimization_options=RESTARTS, solver_options=SOLVER_OPTIONS)
    model.solve()
    assert model.is_solved()
    assert model.is_valid_solution()
    assert model.get_objective_value() == pytest.approx(reference.get_objective_value())
    history = model.solve_statistics["safety_restarts"]
    if model.solve_statistics["safety_restarts_rounds"] > 0:
        assert history[1]["upper_bound"] == pytest.approx(reference.get_objective_value())
        if cls is fp.kLeastAbsErrors:
            # the incumbent satisfies the fixings of the rebuilt model, so it is a valid MIP start
            assert history[0]["start_set"]


def test_restarts_options_validation():
    G, _, _ = random_graph(0)
    for bad in [{"safety_restarts_phase_time": 0}, {"safety_restarts_max_rounds": -1}]:
        with pytest.raises(ValueError):
            fp.kLeastAbsErrors(G, flow_attr="flow", k=2, optimization_options=bad)

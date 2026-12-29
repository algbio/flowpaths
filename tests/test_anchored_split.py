"""The anchored split of MinFlowDecomp (use_mandatory_free_lowerbound, optimize_with_anchored_split;
flowpaths/utils/splitfreecover.py): the mandatory-free antichain lower bound and the cut-anchored exact decision inside
MinFlowDecomp, against an independent brute-force optimum on tiny DAGs, with HiGHS and Gurobi; the free-cover rows of the
split model against an exhaustive oracle; the gates."""
from functools import lru_cache
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.stdag import stDAG
from flowpaths.utils import optimizationoptions, splitfreecover, splitweights
from flowpaths.utils.splitweights import SplitMFDWModel, one_crossing_cuts

from test_cut_anchored_split import graph, oracle

@pytest.fixture(autouse=True)
def _extended_mode(monkeypatch):
    """These tests are about optimizations that are only in the mode "extended" with CP-SAT and Gurobi."""
    monkeypatch.setattr("flowpaths.utils.optimizationmode.DEFAULT_MODE", "extended")


SOLVERS = ["highs", "gurobi"]


def random_flow(seed):
    """A tiny DAG (source "0", sink str(n - 1)) whose flow is a sum of random weighted paths; half of the instances are
    layered junction graphs (they have non-singleton cut groups)."""
    rng = random.Random(seed)
    if seed % 2:
        layers, nid = [[0]], 1
        for _ in range(rng.randint(2, 3)):
            width = rng.randint(1, 3)
            layers.append(list(range(nid, nid + width)))
            nid += width
        layers.append([nid])
        n = nid + 1
        E = {(u, v) for A, B in zip(layers, layers[1:]) for u in A for v in B if rng.random() < 0.8 or len(A) == 1 or len(B) == 1}
        for A, B in zip(layers, layers[1:]):
            E |= {(rng.choice(A), v) for v in B if not any(e[1] == v for e in E)}
            E |= {(u, rng.choice(B)) for u in A if not any(e[0] == u for e in E)}
    else:
        n = rng.randint(4, 7)
        E = {(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.45}
        E |= {(rng.randrange(0, v), v) for v in range(1, n) if not any(e[1] == v for e in E)}
        E |= {(u, rng.randrange(u + 1, n)) for u in range(n - 1) if not any(e[0] == u for e in E)}
    out = {}
    for u, v in E:
        out.setdefault(u, []).append(v)
    flow = {e: 0 for e in E}
    for _ in range(rng.randint(3, 7)):
        p = [0]
        while p[-1] != n - 1 and out.get(p[-1]):
            p.append(rng.choice(sorted(out[p[-1]])))
        if p[-1] != n - 1:
            continue
        w = rng.randint(1, rng.choice([4, 9, 15]))
        for e in zip(p, p[1:]):
            flow[e] += w
    G = nx.DiGraph()
    for (u, v), f in flow.items():
        G.add_edge(str(u), str(v), flow=f)
    # nodes without positive flow stay as zero-flow structure; drop isolated parts that are not on a 0 -> n-1 path
    keep = nx.descendants(G, "0") | {"0"}
    keep &= nx.ancestors(G, str(n - 1)) | {str(n - 1)}
    return G.subgraph(keep).copy(), "0", str(n - 1)


def brute_force_opt(G, s, t):
    """Minimum number of positive integer-weight s-t paths whose weights sum to the flow on every edge."""
    edges = list(G.edges())
    paths = [tuple(edges.index(e) for e in zip(p, p[1:])) for p in nx.all_simple_paths(G, s, t)]

    @lru_cache(None)
    def best(res):
        positive = [i for i, f in enumerate(res) if f]
        if not positive:
            return 0
        choices = {i: [p for p in paths if i in p and all(res[x] for x in p)] for i in positive}
        edge = min(positive, key=lambda i: len(choices[i]))
        answer = 10 ** 6
        for p in choices[edge]:
            for w in range(1, min(res[x] for x in p) + 1):
                nxt = list(res)
                for x in p:
                    nxt[x] -= w
                answer = min(answer, 1 + best(tuple(nxt)))
        return answer

    return best(tuple(G.edges[e]["flow"] for e in edges))


def instances(count, min_paths=0):
    found, seed = [], 0
    while len(found) < count:
        G, s, t = random_flow(seed)
        seed += 1
        if G.number_of_edges() == 0 or sum(1 for _ in nx.all_simple_paths(G, s, t)) > 30:
            continue
        if not any(G.edges[e]["flow"] for e in G.edges()):
            continue
        opt = brute_force_opt(G, s, t)
        if opt >= min_paths:
            found.append((seed - 1, G, opt))
    return found


CASES = instances(70, min_paths=3)


def junction(seed):
    """s -> a_i -> m -> b_j -> t with random in-values A and out-values B of equal sum: non-singleton cut groups are
    forced whenever the values do not match by subset sums."""
    rng = random.Random(seed)
    p, q = rng.randint(2, 4), rng.randint(2, 4)
    while True:
        A = [rng.randint(1, 20) for _ in range(p)]
        B = [rng.randint(1, 20) for _ in range(q - 1)]
        last = sum(A) - sum(B)
        if last >= 1:
            B.append(last)
            break
    G = nx.DiGraph()
    m, t = p + 1, p + q + 2
    for i, a in enumerate(A):
        G.add_edge("0", str(i + 1), flow=a)
        G.add_edge(str(i + 1), str(m), flow=a)
    for j, b in enumerate(B):
        G.add_edge(str(m), str(m + 1 + j), flow=b)
        G.add_edge(str(m + 1 + j), str(t), flow=b)
    return G, "0", str(t)


# junction seeds where the mandatory-free bound t + W/2 (W even) is below the optimum, so that the anchored stage must
# prove infeasibility (found by exhaustive search over seeds 0..1689: these are all such seeds there)
STAGE_SEEDS = [142, 302, 432, 838, 984, 1388]
JUNCTIONS = [(seed, *junction(seed)[:1]) for seed in list(range(60)) + STAGE_SEEDS]
JUNCTIONS = [(seed, G, brute_force_opt(G, "0", max(G.nodes(), key=int))) for seed, G in JUNCTIONS]


def solve(G, solver, **options):
    m = fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options=options,
                         solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-6, "time_limit": 60})
    assert m.solve()
    assert m.is_valid_solution()
    return m


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("variant", ["default", "off", "forced", "stage_from_j1", "stage_from_j1_no_split_weights"])
def test_default_with_rule_matches_brute_force(monkeypatch, solver, variant):
    options = {}
    if variant == "off":
        options.update(use_mandatory_free_lowerbound=False, optimize_with_anchored_split=False)
    if variant == "forced":
        options.update(use_mandatory_free_lowerbound=True, optimize_with_anchored_split=True, optimize_with_greedy=False,
                       optimize_with_mfdw=False, optimize_with_catfish=False)
    if variant.startswith("stage_from_j1"):
        monkeypatch.setattr(splitfreecover, "ANCHORED_SPLIT_MIN_EXTRA", 1)
    if variant == "stage_from_j1_no_split_weights":
        options.update(use_split_weights_lowerbound=False, optimize_with_split_weights=False)
    for seed, G, opt in CASES + JUNCTIONS:
        m = solve(G, solver, **options)
        assert len(m.get_solution()["paths"]) == opt, (seed, solver, variant)
        stats = m.solve_statistics
        assert stats.get("mandatory_free_lowerbound", 0) <= opt, (seed, stats.get("mandatory_free_lowerbound"))
        if variant == "stage_from_j1_no_split_weights" and (seed, G, opt) in JUNCTIONS and seed in STAGE_SEEDS:
            # the stage proves k = OPT - 1 infeasible inside the search
            assert [d[2] for d in stats.get("anchored_split_decisions", [])] == ["kInfeasible"], (seed, stats)


GAP_CASES = JUNCTIONS


@pytest.mark.parametrize("solver", SOLVERS)
def test_anchored_stage_decisions_match_brute_force(monkeypatch, solver):
    """The stage itself, with its incumbent gate forced, at the only k where W = 2j (k = t + W/2): it must find a
    decomposition into at most k paths iff k >= OPT, and prove infeasibility otherwise."""
    import time
    monkeypatch.setattr(splitfreecover, "ANCHORED_SPLIT_MIN_EXTRA", 1)
    decided = {"solved": 0, "infeasible": 0}
    for seed, G, opt in GAP_CASES:
        m = fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options={"optimize_with_anchored_split": True},
                             solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-6, "time_limit": 60})
        m.solve_time_start = time.perf_counter()
        data = splitfreecover._mfd_anchor(m)
        if not data or data["W"] == 0 or data["W"] % 2:
            continue
        k = data["t"] + data["W"] // 2
        if not 1 <= k - data["t"] <= splitfreecover.ANCHORED_SPLIT_MAX_EXTRA:
            continue
        monkeypatch.setattr(m, "_incumbent_upper_bound", lambda k=k: k + 1)
        status, model = splitfreecover.mfd_decide_k(m, k)
        assert status == ("solved" if k >= opt else "infeasible"), (seed, solver, k, opt, status)
        if status == "solved":
            assert model.is_valid_solution() and len(model.get_solution()["paths"]) <= k
        decided[status] += 1
    assert decided["solved"] >= 5 and decided["infeasible"] >= 3, decided


def test_lower_bound_never_exceeds_brute_force():
    raised = 0
    for seed, G, opt in CASES + JUNCTIONS:
        m = solve(G, "highs", use_split_weights_lowerbound=False, optimize_with_split_weights=False)
        bound = m.solve_statistics.get("mandatory_free_lowerbound")
        if bound is not None:
            assert bound <= opt, seed
            raised += bound > m.solve_statistics["mandatory_free_cut_width"]
    assert raised >= 10, raised


def test_gates_and_options():
    G = JUNCTIONS[0][1]
    keys = ("use_mandatory_free_lowerbound", "optimize_with_anchored_split")
    m = solve(G, "highs", optimize_with_greedy=False)
    assert all(m.solve_statistics["split_weights"][key] == "on" for key in keys), m.solve_statistics["split_weights"]
    m = solve(G, "highs", **{key: False for key in keys})
    assert all(m.solve_statistics["split_weights"][key] == f"off: {key} = False" for key in keys)
    assert "mandatory_free_lowerbound" not in m.solve_statistics
    # float weights: off, even when forced (subset sums of integer cut values)
    m = fp.MinFlowDecomp(G, "flow", weight_type=float,
                         optimization_options={**{key: True for key in keys}, "optimize_with_greedy": False})
    assert m.solve() and m.is_valid_solution()
    assert all(m.solve_statistics["split_weights"][key] == "off: weight_type is not int" for key in keys)
    path = next(nx.all_simple_paths(G, "0", max(G.nodes(), key=int)))
    m = fp.MinFlowDecomp(G, "flow", weight_type=int, subpath_constraints=[list(zip(path, path[1:]))[:1]],
                         optimization_options={**{key: True for key in keys}, "optimize_with_greedy": False})
    assert m.solve() and m.is_valid_solution()
    assert all(m.solve_statistics["split_weights"][key] == "off: subpath constraints" for key in keys)
    # ignored edges: out of the scope of the anchor (inside the stage)
    e = next(iter(G.edges()))
    m = fp.MinFlowDecomp(G, "flow", weight_type=int, elements_to_ignore=[e],
                         optimization_options={**{key: True for key in keys}, "optimize_with_greedy": False})
    assert m.solve() and m.is_valid_solution()
    assert m.solve_statistics.get("mandatory_free_scope") == "out of scope"
    with pytest.raises(ValueError):
        solve(G, "highs", optimize_with_anchored_split="yes")
    for key in keys:
        assert key in optimizationoptions.OPTIMIZATION_OPTIONS


@pytest.mark.parametrize("solver", SOLVERS)
def test_stage_time_out_is_unknown_never_infeasible(monkeypatch, solver):
    """A native time-out of the anchored model leaves k to the kFlowDecomp model (the optimum is unchanged)."""
    calls = []

    def timed_out(self):
        calls.append(self.k)
        self.solve_statistics["split_model_status"] = "kTimeLimit"
        return False

    monkeypatch.setattr(splitweights.SplitMFDWModel, "solve", timed_out)
    monkeypatch.setattr(splitfreecover, "ANCHORED_SPLIT_MIN_EXTRA", 1)
    for seed, G, opt in [case for case in JUNCTIONS if case[0] in STAGE_SEEDS]:
        m = solve(G, solver, use_split_weights_lowerbound=False, optimize_with_split_weights=False)
        assert len(m.get_solution()["paths"]) == opt, seed
        for k, j, status, _ in m.solve_statistics.get("anchored_split_decisions", []):
            assert status == "kTimeLimit"
    assert calls, "the anchored stage was never reached"


def test_decide_split_k_never_turns_a_time_out_into_infeasibility(monkeypatch):
    """Contract of MinFlowDecomp._decide_split_k: a time-out of the anchored model is (None, None), so the search goes
    on with the kFlowDecomp model at the same k (here at k = OPT, where an exclusion would be wrong)."""
    import time

    def timed_out(self):
        self.solve_statistics["split_model_status"] = "kTimeLimit"
        return False

    monkeypatch.setattr(splitweights.SplitMFDWModel, "solve", timed_out)
    monkeypatch.setattr(splitfreecover, "ANCHORED_SPLIT_MIN_EXTRA", 1)
    checked = 0
    for seed, G, opt in JUNCTIONS:
        m = fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options={"optimize_with_anchored_split": True},
                             solver_options={"external_solver": "highs", "threads": 1, "time_limit": 60})
        m.solve_time_start = time.perf_counter()
        data = splitfreecover._mfd_anchor(m)
        if not data or data["W"] == 0 or data["W"] % 2 or data["t"] + data["W"] // 2 != opt:
            continue
        monkeypatch.setattr(m, "_incumbent_upper_bound", lambda: opt + 1)
        assert m._decide_split_k(opt, True, True) == (None, None), seed
        assert m._bounds_statistics["anchored_split_decisions"][-1][2] == "kTimeLimit"
        checked += 1
    assert checked >= 5, checked


def _decisions(stats):
    """The [k, ...] entries of the split decisions (flattened over components)."""
    out = []
    for key in ("split_weights_decisions", "anchored_split_decisions"):
        for d in stats.get(key, []):
            out += d if d and isinstance(d[0], list) else [d]
    return out


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("variant", ["default", "no_split_weights_lowerbound"])
def test_no_split_model_once_the_greedy_meets_k(solver, variant):
    """When the lower bound (the mandatory-free bound, the split weights' bound, ...) reaches the number of paths of the
    greedy decomposition, the kFlowDecomp model at k accepts the greedy without an ILP: no split model is solved at
    k >= greedy (one cost 1 s on a small real graph whose mandatory-free bound met the greedy). In this port the gate
    of the split stages is already off when the greedy meets the classical lower bound, and the loop accepts a known
    decomposition at its own k before the split stage."""
    options = {} if variant == "default" else {"use_split_weights_lowerbound": False}
    met = 0
    for seed, G, opt in CASES + JUNCTIONS:
        m = solve(G, solver, **options)
        stats = m.solve_statistics
        greedy = stats.get("greedy_num_paths")
        assert len(m.get_solution()["paths"]) == opt, seed
        assert greedy is None or all(d[0] < greedy for d in _decisions(stats)), (seed, _decisions(stats))
        if greedy == opt and not _decisions(stats):
            met += 1
    assert met >= 20, met


# ------------------------------------------------------------------------------------------ the free-cover rows
@pytest.mark.parametrize('solver', ['highs', 'gurobi'])
@pytest.mark.parametrize('seed', range(24))
@pytest.mark.parametrize('labeled', [False, True])
def test_subset_cover_rows_match_independent_oracle(seed, solver, labeled):
    G = graph(seed)
    opt = oracle(G)
    H = stDAG(G)
    flows = {e: G.edges[e]['flow'] for e in G.edges()}
    _, V, C = one_crossing_cuts(H, flows, with_edges=True)[0]
    C = [e for e in C if flows.get(e, 0) > 0]
    total = sum(d['flow'] for u, v, d in G.edges(data=True) if not G.in_degree(u))
    for k in sorted({sum(V.values()), max(sum(V.values()), opt-1), opt, total}):
        model = SplitMFDWModel(G, 'flow', V, k, stG=H, anchor_cut=C,
            singleton_subset_covers=True, label_mandatory_free=labeled, decision_only=True,
            solver_options={'external_solver': solver, 'threads': 1,
                            'tolerance': 1e-6, 'time_limit': 5})
        solved = model.solve()
        assert model.solve_statistics['split_model_status'] in ('kOptimal', 'kInfeasible')
        assert solved == (opt <= k <= total), (seed, solver, k, opt)
        if solved:
            assert model.is_valid_solution()


@pytest.mark.parametrize('solver', ['highs', 'gurobi'])
def test_subset_cover_rows_disconnected_and_ignored(solver):
    G = nx.DiGraph()
    for prefix in ('a', 'b'):
        G.add_edge(prefix+'0', prefix+'1', flow=3)
        G.add_edge(prefix+'1', prefix+'2', flow=999)
    from collections import Counter
    for k in (2, 3, 4):
        model = SplitMFDWModel(G, 'flow', Counter({3: 2}), k,
            edges_to_ignore=[('a1', 'a2'), ('b1', 'b2')],
            anchor_cut=[('a0', 'a1'), ('b0', 'b1')], singleton_subset_covers=True,
            decision_only=True,
            solver_options={'external_solver': solver, 'threads': 1,
                            'tolerance': 1e-6, 'time_limit': 5})
        assert model.solve()
        assert model.is_valid_solution()


def test_free_cover_rows_preserve_known_canonical_decompositions():
    import random
    from flowpaths.utils.splitfreecover import _anchor_free_cover
    for seed in range(200):
        rng = random.Random(9173 + seed)
        G = nx.DiGraph()
        paths = []
        for _ in range(rng.randint(1, 7)):
            p = ['0'] + [str(v) for v in range(1, 5) if rng.random() < .5] + ['5']
            w = rng.randint(1, 4)
            edges = set(zip(p, p[1:]))
            paths.append(edges)
            for e in edges:
                if not G.has_edge(*e):
                    G.add_edge(*e, flow=0)
                G.edges[e]['flow'] += w
        if not G.has_edge('0', '5'):
            G.add_edge('0', '5', flow=0)
        H = stDAG(G)
        flows = {e: G.edges[e]['flow'] for e in G.edges()}
        for _, _, C in one_crossing_cuts(H, flows, with_edges=True):
            C = [e for e in C if flows.get(e, 0) > 0]
            groups = {e: [i for i, p in enumerate(paths) if e in p] for e in C}
            assert sum(len(g) for g in groups.values()) == len(paths)
            free = {i for group in groups.values() if len(group) >= 2 for i in group}
            mandatory, width, antichain = _anchor_free_cover(H, flows, C, with_antichain=True)
            assert width <= len(free)
            assert len(antichain) == width
            choices = [{i for i in free if e in paths[i]} for e in antichain]
            assert all(choices)
            assert sum(len(c) for c in choices) == len(set().union(*choices))
            assert all(any(e in paths[i] for i in free) for e in mandatory)


@pytest.mark.parametrize('solver', ['highs', 'gurobi'])
@pytest.mark.parametrize('labeled', [False, True])
def test_nontrivial_subset_cover_across_ignored_edge(solver, labeled):
    from collections import Counter
    G = nx.DiGraph()
    for u, v, f in [('s','a',5),('s','b',6),('a','m',5),('b','m',6),
                    ('m','n',999),('n','c',3),('n','d',8),('c','t',3),('d','t',8)]:
        G.add_edge(u, v, flow=f)
    for k in (2, 3, 4):
        model = SplitMFDWModel(G, 'flow', Counter({5:1,6:1}), k,
            edges_to_ignore=[('m','n')], anchor_cut=[('s','a'),('s','b')],
            singleton_subset_covers=True, label_mandatory_free=labeled, decision_only=True,
            solver_options={'external_solver': solver, 'threads': 1,
                            'tolerance': 1e-6, 'time_limit': 5})
        assert model.solve() == (k >= 3)
        assert model.solve_statistics['split_model_required_free_width'] == 2
        if k >= 3:
            assert model.is_valid_solution()


@pytest.mark.parametrize('solver', ['highs', 'gurobi'])
def test_explicit_positive_deficit_certificate(solver):
    # Two serial three-way cuts: no outgoing value is a subset sum of {5, 7, 11}. Three incomparable edges therefore
    # require three free paths, exceeding 2j = 2 at k = 4, although the graph's width is only 3: the mandatory-free
    # bound is t + ceil(3/2) = 5, the optimum
    G = nx.DiGraph()
    for i, weight in enumerate((5, 7, 11)):
        G.add_edge('0', str(i + 1), flow=weight)
        G.add_edge(str(i + 1), '4', flow=weight)
    for i, weight in enumerate((6, 8, 9)):
        G.add_edge('4', str(i + 5), flow=weight)
        G.add_edge(str(i + 5), '8', flow=weight)
    assert oracle(G) == 5
    weak = {"use_flow_width_lowerbound": False, "use_weighted_cut_lowerbound": False, "use_safe_lists_lowerbound": False,
            "use_split_weights_lowerbound": False, "optimize_with_greedy": False}
    m = fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options={**weak, "use_mandatory_free_lowerbound": True})
    assert m.get_lowerbound_k() == 5
    assert m._bounds_statistics["mandatory_free_antichain"] == 3
    m = fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options={**weak, "use_mandatory_free_lowerbound": False})
    assert m.get_lowerbound_k() == 3
    H = stDAG(G)
    flows = {e: G.edges[e]['flow'] for e in G.edges()}
    _, V, _ = one_crossing_cuts(H, flows, with_edges=True)[0]
    for k in (4, 5):
        # Independent native check: no proposed cover or label rows.
        model = SplitMFDWModel(G, 'flow', V, k, stG=H, decision_only=True,
            solver_options={'external_solver': solver, 'threads': 1,
                            'tolerance': 1e-6, 'time_limit': 5})
        assert model.solve() == (k == 5)
        assert model.solve_statistics['split_model_status'] == (
            'kOptimal' if k == 5 else 'kInfeasible')
        if k == 5:
            assert model.is_valid_solution()

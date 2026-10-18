"""Auto rule "anchored_split" (flowpaths/utils/splitfreecover.py, notes/58): the mandatory-free antichain lower bound
and the cut-anchored exact decision inside MinFlowDecomp, against an independent brute-force optimum on tiny DAGs."""
from functools import lru_cache
import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import splitfreecover, splitweights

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
    m = fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options={"mode": "auto", **options},
                         solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-6, "time_limit": 60})
    assert m.solve()
    assert m.is_valid_solution()
    return m


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("variant", ["auto", "stage_from_j1", "stage_from_j1_no_split_weights"])
def test_auto_with_rule_matches_brute_force(solver, variant):
    options = {}
    if variant != "auto":
        options["anchored_split_min_extra"] = 1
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
    decided = {"solved": 0, "infeasible": 0}
    for seed, G, opt in GAP_CASES:
        m = fp.MinFlowDecomp(G, "flow", weight_type=int,
                             optimization_options={"optimize_with_anchored_split": True, "anchored_split_min_extra": 1},
                             solver_options={"external_solver": solver, "threads": 1, "tolerance": 1e-6, "time_limit": 60})
        m.solve_time_start = time.perf_counter()
        data = splitfreecover._mfd_anchor(m)
        if not data or data["W"] == 0 or data["W"] % 2:
            continue
        k = data["t"] + data["W"] // 2
        if not 1 <= k - data["t"] <= splitfreecover.anchored_split_max_extra:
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


def test_rule_report_scope_and_override():
    G = CASES[0][1]
    m = fp.MinFlowDecomp(G, "flow", weight_type=int, optimization_options={"mode": "auto"})
    report = {r["rule"]: r for r in m.solve_statistics["auto_mode"]["rules"]}["anchored_split"]
    assert "use_mandatory_free_lowerbound" in report["values"] or not report["fired"]
    m = fp.MinFlowDecomp(G, "flow", weight_type=float, optimization_options={"mode": "auto"})
    report = {r["rule"]: r for r in m.solve_statistics["auto_mode"]["rules"]}["anchored_split"]
    assert not report["fired"] and "weight_type" in report["reason"]
    path = next(nx.all_simple_paths(G, "0", max(G.nodes(), key=int)))
    m = fp.MinFlowDecomp(G, "flow", weight_type=int, subpath_constraints=[list(zip(path, path[1:]))[:1]],
                         optimization_options={"mode": "auto"})
    report = {r["rule"]: r for r in m.solve_statistics["auto_mode"]["rules"]}["anchored_split"]
    assert not report["fired"] and "subpath constraints" in report["reason"]
    m = fp.MinFlowDecomp(G, "flow", weight_type=int,
                         optimization_options={"mode": "auto", "use_mandatory_free_lowerbound": False})
    assert m.optimization_options["use_mandatory_free_lowerbound"] is False
    # out of the auto mode the options default to off
    m = fp.MinFlowDecomp(G, "flow", weight_type=int)
    assert not m.optimization_options.get("use_mandatory_free_lowerbound", splitfreecover.use_mandatory_free_lowerbound)
    assert not m.optimization_options.get("optimize_with_anchored_split", splitfreecover.optimize_with_anchored_split)


@pytest.mark.parametrize("solver", SOLVERS)
def test_stage_time_out_is_unknown_never_infeasible(monkeypatch, solver):
    """A native time-out of the anchored model leaves k to the kFlowDecomp model (the optimum is unchanged)."""
    calls = []

    def timed_out(self):
        calls.append(self.k)
        self.solve_statistics["split_model_status"] = "kTimeLimit"
        return False

    monkeypatch.setattr(splitweights.SplitMFDWModel, "solve", timed_out)
    for seed, G, opt in [case for case in JUNCTIONS if case[0] in STAGE_SEEDS]:
        m = solve(G, solver, anchored_split_min_extra=1, anchored_split_time_limit=5,
                  use_split_weights_lowerbound=False, optimize_with_split_weights=False)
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
    checked = 0
    for seed, G, opt in JUNCTIONS:
        m = fp.MinFlowDecomp(G, "flow", weight_type=int,
                             optimization_options={"optimize_with_anchored_split": True, "anchored_split_min_extra": 1},
                             solver_options={"external_solver": "highs", "threads": 1, "time_limit": 60})
        m.solve_time_start = time.perf_counter()
        data = splitfreecover._mfd_anchor(m)
        if not data or data["W"] == 0 or data["W"] % 2 or data["t"] + data["W"] // 2 != opt:
            continue
        monkeypatch.setattr(m, "_incumbent_upper_bound", lambda: opt + 1)
        assert m._decide_split_k(opt) == (None, None), seed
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
@pytest.mark.parametrize("variant", ["auto", "no_split_weights_lowerbound"])
def test_no_split_model_once_the_greedy_meets_k(solver, variant):
    """When the lower bound (the mandatory-free bound, the split weights' bound, ...) reaches the number of paths of the
    greedy decomposition, the kFlowDecomp model at k accepts the greedy without an ILP: no split model is solved at
    k >= greedy (one cost 1 s on a small real graph whose mandatory-free bound met the greedy, notes/58 §5)."""
    options = {} if variant == "auto" else {"use_split_weights_lowerbound": False}
    met = met_mandatory_free = 0
    for seed, G, opt in CASES + JUNCTIONS:
        m = solve(G, solver, **options)
        stats = m.solve_statistics
        greedy = stats.get("greedy_num_paths")
        assert len(m.get_solution()["paths"]) == opt, seed
        assert greedy is None or all(d[0] < greedy for d in _decisions(stats)), (seed, _decisions(stats))
        if greedy == opt and "split_decision_skipped_k" in stats:
            met += 1
            met_mandatory_free += stats.get("mandatory_free_lowerbound") == opt
    assert met >= 20, met
    if variant == "no_split_weights_lowerbound":
        assert met_mandatory_free >= 3, met_mandatory_free

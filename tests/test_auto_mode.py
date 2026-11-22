"""
Tests of the feature-based auto mode (`optimization_options={"mode": "auto"}`, flowpaths/utils/automode.py):

- the features (components, unitig kept-edge fraction, SCC edge share, width, k, bounds, |T(U)|/m);
- the rules: which ones fire on which features, and that explicit user options always override them;
- the report in `solve_statistics["auto_mode"]` (also after the component split and the loop over k);
- exactness: with "auto" and with the static defaults, every model has the same optimal objective value;
- the hook for further rules (`register_auto_rule`).
"""

import random

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import automode

SOLVER_OPTIONS = {"threads": 1, "time_limit": 60}


def random_dag(seed: int, num_components: int = 1, num_paths: int = 4, n: int = 8, subdivide: float = 0.4):
    """A union of random weighted source-to-sink paths (flow conserved) in `num_components` disjoint copies, with some
    edges subdivided into chains (so that the unitig contraction has something to contract)."""
    rnd = random.Random(seed)
    G = nx.DiGraph()
    for c in range(num_components):
        nodes = [f"c{c}v{i}" for i in range(n)]
        for p in range(num_paths):
            inner = sorted(rnd.sample(range(1, n - 1), rnd.randint(1, n - 2)))
            path = [nodes[0]] + [nodes[i] for i in inner] + [nodes[-1]]
            w = rnd.randint(1, 10)
            for u, v in zip(path[:-1], path[1:]):
                G.add_edge(u, v, flow=G.edges[u, v]["flow"] + w if G.has_edge(u, v) else w)
    for u, v in list(G.edges()):
        if rnd.random() < subdivide:
            f = G.edges[u, v]["flow"]
            G.remove_edge(u, v)
            chain = [u] + [f"{u}_{v}_x{j}" for j in range(rnd.randint(1, 3))] + [v]
            for a, b in zip(chain[:-1], chain[1:]):
                G.add_edge(a, b, flow=f)
    G.graph["id"] = f"random_dag_{seed}_{num_components}"
    return G


def noisy(G: nx.DiGraph, seed: int):
    rnd = random.Random(seed)
    H = G.copy()
    for u, v in H.edges():
        H.edges[u, v]["flow"] = max(0, H.edges[u, v]["flow"] + rnd.randint(-2, 2))
    return H


def random_cyclic(seed: int, num_components: int = 1):
    """A DAG plus a back edge in every component, carrying a circulation (flow still conserved)."""
    G = random_dag(seed, num_components, num_paths=3, n=6, subdivide=0.2)
    rnd = random.Random(seed)
    order = list(nx.topological_sort(G))
    for c in range(num_components):
        # a path a -> ... -> b between two inner nodes of the component, closed into a cycle by the edge (b, a)
        inner = [v for v in order if v.startswith(f"c{c}") and v not in (f"c{c}v0", f"c{c}v5")]
        pairs = [(a, b) for i, a in enumerate(inner) for b in inner[i + 1:] if nx.has_path(G, a, b)]
        if not pairs:
            continue
        a, b = pairs[rnd.randrange(len(pairs))]
        path = nx.shortest_path(G, a, b)
        w = rnd.randint(1, 3)
        for u, v in zip(path[:-1], path[1:]):
            G.edges[u, v]["flow"] += w
        G.add_edge(b, a, flow=w)
    G.graph["id"] = f"random_cyclic_{seed}_{num_components}"
    return G


def rules_by_name(model):
    return {r["rule"]: r for r in model.solve_statistics["auto_mode"]["rules"]}


# ------------------------------------------------------------------------------------------
# Features
# ------------------------------------------------------------------------------------------

def test_features_dag():
    G = random_dag(1, num_components=3)
    f = automode.compute_features(G, "mfd", flow_attr="flow", weight_type=int)
    assert f["components"] == 3
    assert f["m"] == G.number_of_edges()
    assert not f["cyclic"] and f["scc_edge_share"] == 0
    assert 0 < f["unitig_kept_fraction"] < 1
    assert f["width"] == fp.stDAG(G).get_width()
    assert f["k"] == f["width"]
    assert f["lb"] >= f["width"] and f["ub"] >= f["lb"] and f["gap"] == f["ub"] - f["lb"]
    assert f["time_ms"] < 5000


def test_features_error_models_and_cycles():
    G = noisy(random_dag(2, num_components=2), 2)
    f = automode.compute_features(G, "klae", flow_attr="flow", weight_type=int, k=3)
    assert f["k"] == 3 and f["lb"] == 0 and f["ub"] >= 0
    assert 0 <= f["trusted_by_u_fraction"] <= 1 and 0 <= f["u_relative"] <= 1
    C = random_cyclic(3)
    f = automode.compute_features(C, "mfd_cycles", flow_attr="flow", weight_type=int)
    assert f["cyclic"] and 0 < f["scc_edge_share"] < 1


def test_invalid_mode():
    with pytest.raises(ValueError):
        fp.MinFlowDecomp(random_dag(4), flow_attr="flow", optimization_options={"mode": "fast"})


# ------------------------------------------------------------------------------------------
# Rules, report, overrides
# ------------------------------------------------------------------------------------------

def test_default_mode_has_no_report():
    m = fp.MinFlowDecomp(random_dag(5), flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS)
    m.solve()
    assert "auto_mode" not in m.solve_statistics
    m = fp.MinFlowDecomp(random_dag(5), flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                         optimization_options={"mode": "default"})
    m.solve()
    assert "auto_mode" not in m.solve_statistics


def test_report_every_rule_has_a_reason():
    names = {r.name for r in automode.AUTO_RULES}
    for cls, G, kw in [(fp.MinFlowDecomp, random_dag(6, 2), {}),
                       (fp.kLeastAbsErrors, noisy(random_dag(6, 2), 6), {"k": None}),
                       (fp.kMinPathError, noisy(random_dag(6, 2), 6), {"k": None}),
                       (fp.MinFlowDecompCycles, random_cyclic(6, 2), {}),
                       (fp.kMinPathErrorCycles, noisy(random_cyclic(6, 2), 6), {"k": None})]:
        m = cls(G, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                optimization_options={"mode": "auto"}, **kw)
        m.solve()
        report = m.solve_statistics["auto_mode"]
        assert report["mode"] == "auto" and report["features"]["components"] == 2
        assert len(report["rules"]) > 0
        for r in report["rules"]:
            assert r["rule"] in names and isinstance(r["reason"], str) and r["reason"]


def test_user_options_override_the_rules():
    G = random_dag(7, 2)
    user = {"mode": "auto", "optimize_with_unitig_contraction": False, "optimize_with_component_split": False}
    m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS, optimization_options=user)
    assert m.optimization_options["optimize_with_unitig_contraction"] is False
    assert m.optimization_options["optimize_with_component_split"] is False
    assert "mode" not in m.optimization_options
    m.solve()
    rules = rules_by_name(m)
    for r in rules.values():
        if set(r.get("values", {})) & {"optimize_with_unitig_contraction", "optimize_with_component_split"}:
            pytest.fail(f"rule {r['rule']} set a key given by the user")
    assert any("overridden by the user" in r["reason"] for r in rules.values())
    assert "component_split_components" not in m.solve_statistics
    # the user's dictionary is not changed
    assert user == {"mode": "auto", "optimize_with_unitig_contraction": False, "optimize_with_component_split": False}


def test_resolve_options_pure():
    feats = automode.compute_features(random_dag(8, 2), "mfd", flow_attr="flow", weight_type=int)
    options, report = automode.resolve_options("mfd", feats, {"mode": "auto", "optimize_with_mfdw": False})
    assert "mode" not in options and options["optimize_with_mfdw"] is False
    assert report["features"] is feats


def test_register_auto_rule_hook():
    rule = automode.AutoRule(
        name="test_rule", keys=("optimize_with_safe_paths",), models=frozenset({"mfd"}),
        mechanism="test", decide=lambda f: ({"optimize_with_safe_paths": f["components"] >= 2}, "components >= 2"))
    automode.register_auto_rule(rule)
    try:
        m = fp.MinFlowDecomp(random_dag(9, 2), flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                             optimization_options={"mode": "auto"})
        assert m.optimization_options["optimize_with_safe_paths"] is True
        m.solve()
        assert rules_by_name(m)["test_rule"]["fired"]
    finally:
        automode.AUTO_RULES[:] = [r for r in automode.AUTO_RULES if r.name != "test_rule"]


def test_given_weights_safety_rule_is_registered_for_klae_only():
    # The R_agg rule is registered (results/feeling/rag_models: it helps kLAE on DAGs only)
    rules = [r for r in automode.AUTO_RULES if r.name == "given_weights_safety"]
    assert len(rules) == 1
    # (and for kLeastSquares if its feeling run passed the bar, results/feeling/auto_kls; LS_GIVEN_WEIGHTS_SAFETY_MODELS)
    assert rules[0].models == frozenset({"klae"}) | automode.LS_GIVEN_WEIGHTS_SAFETY_MODELS
    assert rules[0].keys == ("optimize_with_given_weights_safety",)


# ------------------------------------------------------------------------------------------
# Exactness: auto vs the static defaults
# ------------------------------------------------------------------------------------------

def _objective(model, is_mfd):
    sol = model.get_solution()
    return len(sol["walks" if "walks" in sol else "paths"]) if is_mfd else model.get_objective_value()


@pytest.mark.parametrize("seed", range(6))
def test_auto_is_exact(seed):
    comps = 1 + seed % 3
    D = random_dag(100 + seed, comps, num_paths=3, n=6)
    N = noisy(D, seed)
    C = random_cyclic(200 + seed, comps)
    NC = noisy(C, seed)
    NC2 = NC if comps <= 2 else noisy(random_cyclic(200 + seed, 2), seed)
    cases = [
        (fp.MinFlowDecomp, D, {}, True),
        (fp.kFlowDecomp, D, {"k": fp.MinFlowDecomp(D, flow_attr="flow", weight_type=int).get_lowerbound_k() + 2}, False),
        (fp.kLeastAbsErrors, N, {"k": comps + 1}, False),
        (fp.kMinPathError, N, {"k": None}, False),
        (fp.MinFlowDecompCycles, C, {}, True),
        # (with 3 components, the static defaults of kLeastAbsErrorsCycles take > 60 s on these graphs)
        (fp.kLeastAbsErrorsCycles, NC2, {"k": min(comps, 2) + 1}, False),
        (fp.kMinPathErrorCycles, NC, {"k": None}, False),
    ]
    for cls, G, kw, is_mfd in cases:
        objs = {}
        for mode in ["default", "auto"]:
            m = cls(G, flow_attr="flow", weight_type=int, solver_options=SOLVER_OPTIONS,
                    optimization_options={"mode": mode}, **kw)
            m.solve()
            assert m.is_solved(), (cls.__name__, mode)
            assert m.is_valid_solution(), (cls.__name__, mode)
            objs[mode] = _objective(m, is_mfd)
            if mode == "auto":
                assert "auto_mode" in m.solve_statistics, cls.__name__
        assert abs(objs["default"] - objs["auto"]) <= 1e-6 * max(1, abs(objs["default"])), (cls.__name__, objs)


# ------------------------------------------------------------------------------------------
# The individual rules, on synthetic features
# ------------------------------------------------------------------------------------------

def _features(**kw):
    f = dict(model="mfd", weight_type="int", has_constraints=False, num_constraints=0, has_ignored_edges=False,
             given_weights=False, n=10, m=10, components=1, cyclic=False, scc_edge_share=0.0,
             unitig_kept_fraction=0.5, width=3, k=3, distinct_flow_values=3, lb=3, ub=4, gap=1, u_relative=None,
             trusted_by_u_fraction=None, time_ms=1.0)
    f.update(kw)
    return f


def _decisions(model, **kw):
    options, report = automode.resolve_options(model, _features(model=model, **kw), {"mode": "auto"})
    return options, {r["rule"]: r for r in report["rules"]}


def test_rule_unitig_contraction_threshold():
    options, rules = _decisions("kmpe", unitig_kept_fraction=0.6)
    assert options["optimize_with_unitig_contraction"] is True and rules["unitig_contraction"]["fired"]
    options, rules = _decisions("kmpe_cycles", unitig_kept_fraction=1.0)
    assert options["optimize_with_unitig_contraction"] is False and not rules["unitig_contraction"]["fired"]


def test_rule_mfdw():
    options, rules = _decisions("mfd", gap=2)
    assert options["optimize_with_mfdw"] is True
    options, rules = _decisions("mfd", gap=0)
    assert options["optimize_with_mfdw"] is False and "certified" in rules["mfdw"]["reason"]
    options, _ = _decisions("mfd", gap=3, has_constraints=True)
    assert options["optimize_with_mfdw"] is False
    options, _ = _decisions("mfd", gap=None)
    assert options["optimize_with_mfdw"] is True


def test_rule_restricted_weights_probe():
    key = "optimize_with_restricted_weights_probe"
    options, rules = _decisions("mfd", gap=2)
    assert options[key] is True and rules["restricted_weights_probe"]["fired"]
    options, rules = _decisions("mfd", gap=0)
    assert options[key] is False and "certified" in rules["restricted_weights_probe"]["reason"]
    options, _ = _decisions("mfd", gap=3, has_constraints=True)
    assert options[key] is False
    options, _ = _decisions("kfd")
    assert key not in options


def test_rule_split_weights():
    keys = ("use_split_weights_lowerbound", "optimize_with_split_weights")
    options, rules = _decisions("mfd", gap=2)
    assert all(options[k] is True for k in keys) and rules["split_weights"]["fired"]
    options, rules = _decisions("mfd", gap=0)
    assert all(options[k] is False for k in keys) and "certified" in rules["split_weights"]["reason"]
    options, _ = _decisions("mfd", gap=3, has_constraints=True)
    assert all(options[k] is False for k in keys)
    options, _ = _decisions("mfd", gap=3, weight_type="float")
    assert all(options[k] is False for k in keys)
    options, _ = _decisions("kfd")
    assert not any(k in options for k in keys)


def test_rule_component_dp():
    options, _ = _decisions("klae", components=3, k=3, width=3)
    assert options["optimize_with_component_dp"] is True
    options, rules = _decisions("kmpe", components=3, k=3, width=3)
    assert options["optimize_with_component_dp"] is False and "forced" in rules["component_dp"]["reason"]
    options, _ = _decisions("kmpe", components=3, k=5, width=3)
    assert options["optimize_with_component_dp"] is True
    options, _ = _decisions("klae", components=1)
    assert options["optimize_with_component_dp"] is False


def test_rule_component_split_and_always_on_rules():
    options, rules = _decisions("mfd", components=1)
    assert options["optimize_with_component_split"] is True and not rules["component_split"]["fired"]
    options, rules = _decisions("mfd", components=4)
    assert rules["component_split"]["fired"]
    assert options["use_weighted_cut_lowerbound"] is True and options["optimize_with_tight_weight_bounds"] is True
    options, _ = _decisions("klae")
    assert options["optimize_with_objective_bound_trusted_edges"] is True
    assert "optimize_with_mfdw" not in options


def test_rule_product_flow_conservation():
    # on for the models of automode.PRODUCT_FLOW_CONSERVATION_MODELS (kLAE, with and without cycles), absent for the others
    options, rules = _decisions("klae")
    assert options["optimize_with_product_flow_conservation"] is True and rules["product_flow_conservation"]["fired"]
    for model in sorted(set(automode.ALL_MODELS) - automode.PRODUCT_FLOW_CONSERVATION_MODELS
                        - automode.PRODUCT_FLOW_CONSERVATION_KPLUS_MODELS):
        options, rules = _decisions(model)
        assert "optimize_with_product_flow_conservation" not in options and "product_flow_conservation" not in rules
    # kMinPathError: only with k > width
    options, rules = _decisions("kmpe", k=5, width=3)
    assert options["optimize_with_product_flow_conservation"] is True and rules["product_flow_conservation"]["fired"]
    options, rules = _decisions("kmpe", k=3, width=3)
    assert options["optimize_with_product_flow_conservation"] is False and not rules["product_flow_conservation"]["fired"]
    # explicit options win
    options, report = automode.resolve_options("klae", _features(model="klae"),
                                               {"mode": "auto", "optimize_with_product_flow_conservation": False})
    assert options["optimize_with_product_flow_conservation"] is False
    assert any(r["rule"] == "product_flow_conservation" and "overridden" in r["reason"] for r in report["rules"])


def test_auto_mode_applies_product_flow_conservation_to_klae():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 6), ("a", "b", 3), ("a", "c", 4), ("b", "t", 3), ("c", "t", 2)]:
        G.add_edge(u, v, flow=f)
    # Exercise the native formulation: exact small-k dispatch has no LP rows.
    m = fp.kLeastAbsErrors(G, flow_attr="flow", k=2, weight_type=int,
                          optimization_options={"mode": "auto", "optimize_with_smallk_loss_dp": False})
    m.solve()
    assert m.is_solved()
    assert "optimize_with_product_flow_conservation" in m.solve_statistics["optimizations_applied"]


def test_rule_flow_safe_sequences():
    # on for MinFlowDecomp and kFlowDecomp (DAGs with exact flows), absent for the other models
    for model in ("mfd", "kfd"):
        options, rules = _decisions(model)
        assert options["optimize_with_flow_safe_sequences"] is True and rules["flow_safe_sequences"]["fired"]
    for model in sorted(set(automode.ALL_MODELS) - {"mfd", "kfd"}):
        options, rules = _decisions(model)
        assert "optimize_with_flow_safe_sequences" not in options and "flow_safe_sequences" not in rules
    options, report = automode.resolve_options("mfd", _features(model="mfd"),
                                               {"mode": "auto", "optimize_with_flow_safe_sequences": False})
    assert options["optimize_with_flow_safe_sequences"] is False
    assert any(r["rule"] == "flow_safe_sequences" and "overridden" in r["reason"] for r in report["rules"])


def test_auto_mode_flow_safe_sequences_same_optimum():
    # the gapped example of notes/14: the auto mode (with the flow-safe sequences) gives the same optimum
    from test_contraction import random_graph
    for seed in range(8):
        G, _, _ = random_graph(seed)
        sizes = []
        for options in ({"mode": "auto"}, {"mode": "auto", "optimize_with_flow_safe_sequences": False}, {}):
            m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=options)
            m.solve()
            assert m.is_solved() and m.is_valid_solution()
            sizes.append(len(m.get_solution()["paths"]))
        assert len(set(sizes)) == 1


def test_rule_safe_lists_selection():
    # incompatible_lex for the models on DAGs (results/feeling/auto_selection); the walk models keep the default
    # antichain selection
    expected = {"mfd": "incompatible_lex", "kfd": "incompatible_lex", "klae": "incompatible_lex",
                "kmpe": "incompatible_lex", "mfd_cycles": "incompatible_lex", "dn": "incompatible_lex"}
    assert automode.SAFE_LISTS_SELECTION_BY_MODEL == expected
    for model in sorted(automode.ALL_MODELS):
        options, rules = _decisions(model)
        if model in expected:
            assert options["safe_lists_selection"] == expected[model] and rules["safe_lists_selection"]["fired"]
        else:
            assert "safe_lists_selection" not in options and "safe_lists_selection" not in rules
    # explicit options win, also the older key optimize_with_safety_from_largest_antichain
    for user in ({"safe_lists_selection": "antichain"}, {"optimize_with_safety_from_largest_antichain": True}):
        options, report = automode.resolve_options("mfd", _features(model="mfd"), {"mode": "auto", **user})
        assert options.get("safe_lists_selection") == user.get("safe_lists_selection")
        assert any(r["rule"] == "safe_lists_selection" and "overridden" in r["reason"] for r in report["rules"])


def test_rule_safe_lists_lowerbound():
    options, rules = _decisions("mfd")
    assert options["use_safe_lists_lowerbound"] is True and rules["safe_lists_lowerbound"]["fired"]
    for model in sorted(automode.ALL_MODELS - {"mfd"}):
        options, rules = _decisions(model)
        assert "use_safe_lists_lowerbound" not in options and "safe_lists_lowerbound" not in rules
    options, _ = automode.resolve_options("mfd", _features(model="mfd"), {"mode": "auto", "use_safe_lists_lowerbound": False})
    assert options["use_safe_lists_lowerbound"] is False


def test_auto_mode_safe_lists_selection_same_optimum():
    # the auto mode (with the exact selection and the lower bound) gives the same optimum as the static defaults and
    # as the auto mode with the antichain selection
    from test_contraction import random_graph
    for seed in range(8):
        G, _, _ = random_graph(seed)
        sizes = []
        for options in ({"mode": "auto"}, {"mode": "auto", "safe_lists_selection": "antichain",
                                           "use_safe_lists_lowerbound": False}, {}):
            m = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int, optimization_options=options,
                                 solver_options=SOLVER_OPTIONS)
            m.solve()
            assert m.is_solved() and m.is_valid_solution()
            sizes.append(len(m.get_solution()["paths"]))
            if options == {"mode": "auto"}:
                assert m.optimization_options["safe_lists_selection"] == "incompatible_lex"
                assert m.optimization_options["use_safe_lists_lowerbound"] is True
        assert len(set(sizes)) == 1
    for cls, method in ((fp.kLeastAbsErrors, "incompatible_lex"), (fp.kMinPathError, "incompatible_lex")):
        for seed in range(4):
            # (one component: the static defaults of kLeastAbsErrors take > 20 s on two of these components)
            G = noisy(random_dag(300 + seed, 1, num_paths=3, n=6), seed)
            objs = []
            for options in ({"mode": "auto"}, {"mode": "auto", "safe_lists_selection": "antichain"}, {}):
                m = cls(G, flow_attr="flow", k=None, weight_type=int, optimization_options=options,
                        solver_options=SOLVER_OPTIONS)
                m.solve()
                assert m.is_solved() and m.is_valid_solution()
                objs.append(m.get_objective_value())
                if options == {"mode": "auto"}:
                    assert m.optimization_options["safe_lists_selection"] == method
            assert max(objs) - min(objs) <= 1e-6 * max(1, abs(max(objs))), (cls.__name__, objs)


def test_auto_mode_mfd_cycles_selection_same_optimum():
    # research/integration2: MinFlowDecompCycles in the auto mode selects the safe walks with incompatible_lex; same
    # optimum as with the antichain selection and as the static defaults, with HiGHS and Gurobi
    from test_contraction import random_cyclic_graph, gurobi_available
    solvers = [SOLVER_OPTIONS] + ([{**SOLVER_OPTIONS, "external_solver": "gurobi"}] if gurobi_available() else [])
    for so in solvers:
        for seed in range(8):
            G = random_cyclic_graph(seed)[0]
            sizes = []
            for options in ({"mode": "auto"}, {"mode": "auto", "safe_lists_selection": "antichain"}, {}):
                m = fp.MinFlowDecompCycles(G, flow_attr="flow", weight_type=int, optimization_options=options,
                                           solver_options=so)
                m.solve()
                assert m.is_solved() and m.is_valid_solution()
                sizes.append(len(m.get_solution()["walks"]))
                if options == {"mode": "auto"}:
                    assert m.optimization_options["safe_lists_selection"] == "incompatible_lex"
            assert len(set(sizes)) == 1, (seed, sizes)


def test_auto_mode_kmpe_kplus_product_flow_conservation_same_optimum():
    # research/integration2: kMinPathError with k > width gets the product flow conservation in the auto mode; same
    # optimum as without it and as the static defaults
    for seed in range(5):
        G = noisy(random_dag(500 + seed, 1, num_paths=3, n=6), seed)
        k = fp.stDAG(G).get_width() + 1
        objs = []
        for options in ({"mode": "auto"}, {"mode": "auto", "optimize_with_product_flow_conservation": False}, {}):
            m = fp.kMinPathError(G, flow_attr="flow", k=k, weight_type=int, optimization_options=options,
                                 solver_options=SOLVER_OPTIONS)
            m.solve()
            assert m.is_solved() and m.is_valid_solution()
            objs.append(m.get_objective_value())
            if options == {"mode": "auto"}:
                assert m.optimization_options["optimize_with_product_flow_conservation"] is True
        assert max(objs) - min(objs) < 1e-6, objs


def test_rule_given_weights_safety_min_size():
    options, rules = _decisions("klae")
    assert options["given_weights_safety_min_size"] == automode.GIVEN_WEIGHTS_SAFETY_MIN_SIZE
    assert rules["given_weights_safety_min_size"]["fired"]
    for model in sorted(automode.ALL_MODELS - {"klae"}):
        options, rules = _decisions(model)
        assert "given_weights_safety_min_size" not in options
    options, _ = automode.resolve_options("klae", _features(model="klae"), {"mode": "auto", "given_weights_safety_min_size": 0})
    assert options["given_weights_safety_min_size"] == 0


def test_rules_discordant_nodes():
    # the discordant-nodes models (kind "dn", notes/43): only their own rules apply (constraint closure, selection)
    import networkx as nx
    assert "dn" not in automode.ALL_MODELS
    G = nx.DiGraph([("a", "b"), ("b", "c"), ("a", "c"), ("c", "d")])
    f = automode.compute_dn_features(G, constraints=[["a", "c"], ["a", "d"]], solver="highs")
    assert f["constraints"] == 2 and f["constraints_after_reduction"] == 1
    options, report = automode.resolve_options("dn", f, {"mode": "auto"})
    assert options == {"optimize_with_constraint_closure": "close", "safe_lists_selection": "incompatible_lex"}
    assert {r["rule"] for r in report["rules"]} == {"constraint_closure", "safe_lists_selection"}
    f0 = automode.compute_dn_features(G, constraints=[], solver="highs")
    options, _ = automode.resolve_options("dn", f0, {"mode": "auto", "safe_lists_selection": "antichain"})
    assert options == {"optimize_with_constraint_closure": False, "safe_lists_selection": "antichain"}

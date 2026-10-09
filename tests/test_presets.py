"""Presets by data type (flowpaths.presets) and the pre-/post-processing functions they use
(flowpaths.utils.junction_ratio_filter, filter_subpath_constraints_by_support, filter_paths_by_relative_weight)."""
import json
import pathlib
import random

import networkx as nx
import pytest

import flowpaths as fp

DATA = pathlib.Path(__file__).parent / "data" / "intron_graph_presets"
EXPECTED = json.loads((DATA / "expected_preprocessing.json").read_text())
SOLVERS = ["highs", "gurobi"]


def _have(solver):
    if solver == "gurobi":
        try:
            import gurobipy
            gurobipy.Model()
        except Exception:
            return False
    return True


def _num(x):
    return float(x.replace("p", "."))


def _steps(cfg, order="jr_first"):
    """The preprocessing list of a benchmark config name (jrX: junction ratio X%, rcrXX: read paths >= XX/1000)."""
    jr = [["junction_ratio_filter", {"min_ratio": _num(p[2:]) / 100, "node_type_attr": "type", "node_types": ["intron"]}]
          for p in cfg.split("_") if p.startswith("jr")]
    rcr = [["filter_subpath_constraints_by_support", {"min_relative_support": _num(p[3:]) / 1000, "min_support": 1}]
           for p in cfg.split("_") if p.startswith("rcr")]
    return jr + rcr if order == "jr_first" else rcr + jr


# ------------------------------------------------------------------------------------------------ the presets as data
def test_names_and_fields():
    assert fp.presets.names() == ["long_read_intron_graphs", "viral_contig_graphs", "noisy_rnaseq_flows", "exact_flows"]
    for name in fp.presets.names():
        p = fp.presets.get(name)
        assert p.name == name and p.version and p.evidence and p.summary and p.use_when and p.do_not_use_when
        assert p.model_kwargs["optimization_options"] == {"mode": "auto"}
        assert p.model_class is getattr(fp, p.model_type)
        for step, params in p.preprocessing:
            assert step in fp.presets.PREPROCESSING_STEPS and hasattr(fp.utils, step) and isinstance(params, dict)
        for step, params in p.postprocessing:
            assert step in fp.presets.POSTPROCESSING_STEPS and hasattr(fp.utils, step)
        d = p.as_dict()
        json.dumps(d)  # plain data
        assert name in str(p)
        for m in p.models:
            assert fp.presets.get(name, m).model_type == m


def test_contents():
    p = fp.presets.get("long_read_intron_graphs")
    assert p.model_type == "kLeastAbsErrors" and p.npo_kwargs == {"stop_on_delta_rel": 0.3}
    assert p.model_kwargs["weight_type"] is int and p.model_kwargs["flow_attr_origin"] == "node"
    assert p.preprocessing == _steps("jr1_rcr01", "rcr_first")  # the support filter first (the order does not matter)
    assert p.postprocessing == []
    q = fp.presets.get("long_read_intron_graphs", "kMinPathError")
    assert q.postprocessing == [["filter_paths_by_relative_weight", {"min_relative_weight": 0.01, "reference": "total"}]]
    assert q.preprocessing == p.preprocessing and q.npo_kwargs == p.npo_kwargs and q.variants == {}
    v = fp.presets.get("viral_contig_graphs")
    assert v.model_kwargs["subpath_constraints_drop_critical"] is True and v.npo_kwargs == {"stop_on_delta_rel": 0.3}
    assert v.postprocessing[0][1]["min_relative_weight"] == 0.05
    assert fp.presets.get("viral_contig_graphs", "kMinPathError").postprocessing == []
    assert fp.presets.get("noisy_rnaseq_flows").npo_kwargs == {"stop_on_delta_rel": 0.3}
    assert fp.presets.get("noisy_rnaseq_flows", "kMinPathError").npo_kwargs is None
    e = fp.presets.get("exact_flows")
    assert e.model_type == "MinFlowDecomp" and e.npo_kwargs is None


def test_get_returns_a_copy_and_errors():
    p = fp.presets.get("long_read_intron_graphs")
    p.model_kwargs["optimization_options"]["mode"] = "default"
    p.npo_kwargs["stop_on_delta_rel"] = 0.1
    p.preprocessing[0][1]["min_relative_support"] = 0.5
    q = fp.presets.get("long_read_intron_graphs")
    assert q.model_kwargs["optimization_options"]["mode"] == "auto" and q.npo_kwargs["stop_on_delta_rel"] == 0.3
    assert q.preprocessing[0][1]["min_relative_support"] == 0.001
    with pytest.raises(ValueError):
        fp.presets.get("no_such_preset")
    with pytest.raises(ValueError):
        fp.presets.get("exact_flows", "kLeastAbsErrors")
    with pytest.raises(ValueError):
        fp.presets.get("long_read_intron_graphs", "kMinPathError").with_model("kLeastAbsErrors")


def test_presets_do_not_change_library_defaults():
    import inspect
    sig = inspect.signature(fp.kLeastAbsErrors.__init__).parameters
    assert sig["subpath_constraints_drop_critical"].default is False and sig["weight_type"].default is float
    assert inspect.signature(fp.NumPathsOptimization.__init__).parameters["stop_on_delta_rel"].default is None
    G = fp.utils.read_intron_graph(DATA / "M10red_chr1.1.ENSMUSG00000026185.9")
    fp.presets.run("long_read_intron_graphs", G, solver_options={"threads": 1})
    assert len(G.graph["constraints"]) == EXPECTED["M10red_chr1.1.ENSMUSG00000026185.9"]["constraints"]
    assert inspect.signature(fp.kLeastAbsErrors.__init__).parameters["weight_type"].default is float


# ------------------------------------------------------------------------------------------- kwargs accepted by classes
def _edge_graph():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 6), ("s", "b", 7), ("a", "b", 2), ("a", "c", 4), ("b", "c", 9), ("c", "d", 6),
                    ("c", "t", 7), ("d", "t", 6)]:
        G.add_edge(u, v, flow=f)
    return G


def _noisy_edge_graph():
    G = _edge_graph()
    G.edges["a", "c"]["flow"] = 5
    G.edges["c", "t"]["flow"] = 8
    return G


@pytest.mark.parametrize("name", ["long_read_intron_graphs", "viral_contig_graphs", "noisy_rnaseq_flows", "exact_flows"])
def test_kwargs_accepted_by_classes(name):
    for m in fp.presets.get(name).models:
        p = fp.presets.get(name, m)
        if p.model_kwargs.get("flow_attr_origin") == "node":
            G = fp.utils.read_intron_graph(DATA / "M10red_chr1.1.ENSMUSG00000026185.9")
            cons = G.graph["constraints"]
        else:
            G, cons = _edge_graph(), []
        kw = dict(p.model_kwargs, subpath_constraints=cons, solver_options={"threads": 1})
        if p.model_type in ("MinFlowDecomp", "CorrectedMinFlowDecomp"):
            p.model_class(G, flow_attr="flow", **kw)
        else:
            p.model_class(G, flow_attr="flow", k=3, **kw)
        if p.npo_kwargs is not None:
            fp.NumPathsOptimization(model_type=p.model_class, G=G, flow_attr="flow", **p.npo_kwargs, **kw)
        model = p.make_model(G, subpath_constraints=cons, solver_options={"threads": 1}, time_limit=10)
        assert isinstance(model, fp.NumPathsOptimization if p.npo_kwargs is not None else p.model_class)
        if p.npo_kwargs is not None:
            assert model.time_limit == 10 and model.stop_on_delta_rel == p.npo_kwargs["stop_on_delta_rel"]


# ----------------------------------------------------------------- the preprocessing reproduces the benchmark scripts
@pytest.mark.parametrize("key", sorted(EXPECTED))
@pytest.mark.parametrize("cfg", ["jr1", "jr5", "rcr01", "rcr05", "jr1_rcr01", "jr1_rcr05"])
@pytest.mark.parametrize("order", ["jr_first", "rcr_first"])
def test_preprocessing_reproduces_benchmark_scripts(key, cfg, order):
    exp = EXPECTED[key][cfg]
    G = fp.utils.read_intron_graph(DATA / key)
    assert G.number_of_nodes() == EXPECTED[key]["n"] and len(G.graph["constraints"]) == EXPECTED[key]["constraints"]
    p = fp.presets.get("long_read_intron_graphs")
    p.preprocessing = _steps(cfg, order)
    H, cons, report = p.preprocess(G)
    assert sorted(H.nodes) == exp["nodes"]
    assert sorted([list(e) for e in H.edges]) == exp["edges"]
    assert [list(c) for c in cons] == exp["constraints"]
    assert len(report) == len(p.preprocessing)
    assert G.number_of_nodes() == EXPECTED[key]["n"]  # the input is not modified


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_preprocessing_functions_directly(key):
    G = fp.utils.read_intron_graph(DATA / key)
    cons, counts = fp.utils.filter_subpath_constraints_by_support(
        G.graph["constraints"], G.graph["constraints_read_counts"], min_relative_support=0.001, min_support=1,
        total_support=G.graph["read_count_total"])
    assert [list(c) for c in cons] == EXPECTED[key]["rcr01"]["constraints"]
    assert len(counts) == len(cons)
    H, kept = fp.utils.junction_ratio_filter(G, 0.01, node_type_attr="type", node_types=["intron"])
    assert sorted(H.nodes) == EXPECTED[key]["jr1"]["nodes"]
    assert [list(c) for c in kept] == EXPECTED[key]["jr1"]["constraints"]
    assert H.graph["constraints"] == kept and len(H.graph["constraints_read_counts"]) == len(kept)
    assert H.graph["n"] == H.number_of_nodes() and H.graph["m"] == H.number_of_edges()
    assert set(H.graph["junction_ratio_removed"]) == set(G.nodes) - set(H.nodes)
    assert H.graph["read_count_total"] == G.graph["read_count_total"]


def test_read_intron_graph_read_counts(tmp_path):
    d = tmp_path / "g"
    d.mkdir()
    (d / "vertices.tsv").write_text("vertex_id\ttype\tchr\tstart\tend\tweight\n0\tread_start\tc\t1\t1\t10\n"
                                    "1\tintron\tc\t5\t9\t10\n2\tread_end\tc\t12\t12\t10\n")
    (d / "edges.tsv").write_text("u\tv\n0\t1\n1\t2\n")
    (d / "read_subpaths.tsv").write_text("read_count\tis_fl\tstatus\tpath\tpath_simple\n"
                                         "4\t1\tok\t0-1-2\t0,1,2\n3\t0\tok\t0-1\t0,1\n2\t1\tok\t0-1-2\t0,1,2\n"
                                         "5\t1\tok\t*\t\n")
    G = fp.utils.read_intron_graph(d)
    assert G.graph["constraints"] == [["0", "1", "2"], ["0", "1"]]
    assert G.graph["constraints_read_counts"] == [6, 3] and G.graph["read_count_total"] == 9
    (d / "read_subpaths.tsv").write_text("path_simple\n0,1,2\n")
    G = fp.utils.read_intron_graph(d)
    assert G.graph["constraints"] == [["0", "1", "2"]] and "constraints_read_counts" not in G.graph


# ---------------------------------------------------------------------------------------------- the functions, units
def test_junction_ratio_filter_nodes_all_types():
    G = nx.DiGraph([("s", "a"), ("a", "b"), ("a", "x"), ("x", "b"), ("b", "t")])
    for v, f in {"s": 100, "a": 100, "b": 100, "x": 0.5, "t": 100}.items():
        G.nodes[v]["flow"] = f
    cons = [["s", "a", "x"], ["a", "b"]]
    H, kept = fp.utils.junction_ratio_filter(G, 0.01, subpath_constraints=cons)
    assert set(H.nodes) == {"s", "a", "b", "t"} and kept == [["a", "b"]]
    H, kept = fp.utils.junction_ratio_filter(G, 0.004, subpath_constraints=cons)
    assert set(H.nodes) == set(G.nodes) and kept == cons
    # the isolated nodes left behind are removed too (unless asked otherwise)
    G2 = nx.DiGraph([("a", "x"), ("y", "z")])
    for v, f in {"a": 100, "x": 0.5, "y": 1, "z": 1}.items():
        G2.nodes[v]["flow"] = f
    H, _ = fp.utils.junction_ratio_filter(G2, 0.01)
    assert set(H.nodes) == {"y", "z"}
    H, _ = fp.utils.junction_ratio_filter(G2, 0.01, remove_isolated_nodes=False)
    assert set(H.nodes) == {"a", "y", "z"}


def test_junction_ratio_filter_edges():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 100), ("a", "b", 99), ("a", "c", 0.5), ("c", "b", 0.5), ("b", "t", 100)]:
        G.add_edge(u, v, flow=f)
    cons = [[("s", "a"), ("a", "c")], [("a", "b"), ("b", "t")]]
    H, kept = fp.utils.junction_ratio_filter(G, 0.01, flow_attr_origin="edge", subpath_constraints=cons)
    # (a, c) < 1% of (s, a); (c, b) < 1% of (b, t); c is then isolated
    assert set(H.edges) == {("s", "a"), ("a", "b"), ("b", "t")} and "c" not in H and kept == [cons[1]]


def test_junction_ratio_filter_validation():
    G = nx.DiGraph([("a", "b")])
    G.nodes["a"]["flow"] = 1
    with pytest.raises(ValueError):
        fp.utils.junction_ratio_filter(G, 0.01)  # b has no weight
    G.nodes["b"]["flow"] = 1
    with pytest.raises(ValueError):
        fp.utils.junction_ratio_filter(G, 0.01, node_type_attr="type")
    with pytest.raises(ValueError):
        fp.utils.junction_ratio_filter(G, 0.01, flow_attr_origin="edge", node_type_attr="type", node_types=["x"])
    with pytest.raises(ValueError):
        fp.utils.junction_ratio_filter(G, 0.01, flow_attr_origin="path")


def test_filter_subpath_constraints_by_support():
    cons = [["a"], ["b"], ["c"], ["d"]]
    sup = [1000, 5, 1, 0.5]
    assert fp.utils.filter_subpath_constraints_by_support(cons, sup, 0.004) == ([["a"], ["b"]], [1000, 5])
    assert fp.utils.filter_subpath_constraints_by_support(cons, sup, 0.0, min_support=1) == (cons[:3], sup[:3])
    assert fp.utils.filter_subpath_constraints_by_support(cons, sup, 0.001, total_support=10)[0] == cons
    assert fp.utils.filter_subpath_constraints_by_support(cons, sup)[0] == cons
    with pytest.raises(ValueError):
        fp.utils.filter_subpath_constraints_by_support(cons, sup[:2], 0.1)


def _script_postfilter(paths, weights, pf):
    """scripts/bench/sirv_summarize.py postfilter_paths (notes/35), on rounded weights."""
    ws = [int(round(w)) if w is not None else 0 for w in weights]
    ref = sum(ws) if pf.endswith("t") else max(ws, default=0)
    x = float(pf[:-1]) / 100
    keep = [i for i, w in enumerate(ws) if w > 0 and w >= x * ref]
    return [paths[i] for i in keep], [weights[i] for i in keep]


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("pf", ["1t", "2t", "5t", "5m", "10m"])
def test_filter_paths_by_relative_weight_equals_benchmark(seed, pf):
    rng = random.Random(seed)
    weights = [rng.choice([0, 1, 2, 3, 10, 50, 200, 1000]) for _ in range(rng.randint(0, 12))]
    paths = [[str(i)] for i in range(len(weights))]
    got = fp.utils.filter_paths_by_relative_weight(paths, weights, float(pf[:-1]) / 100,
                                                   reference="total" if pf.endswith("t") else "max")
    assert got == _script_postfilter(paths, weights, pf)


def test_filter_paths_by_relative_weight_validation():
    with pytest.raises(ValueError):
        fp.utils.filter_paths_by_relative_weight([["a"]], [], 0.1)
    with pytest.raises(ValueError):
        fp.utils.filter_paths_by_relative_weight([["a"]], [1], 0.1, reference="median")
    assert fp.utils.filter_paths_by_relative_weight([], [], 0.1) == ([], [])


# ------------------------------------------------------------------------------------- the pipeline, end to end
def _chimeric_example():
    G = nx.DiGraph([("a", "x1"), ("a", "x2"), ("x1", "b"), ("x2", "b"), ("b", "y1"), ("b", "y2"), ("y1", "c"), ("y2", "c")])
    for v, f in {"a": 30, "x1": 20, "x2": 10, "b": 30, "y1": 20, "y2": 10, "c": 30}.items():
        G.nodes[v]["flow"] = f
    cons = [["a", "x1", "b", "y1"], ["a", "x2", "b", "y2"], ["x1", "b", "y2"]]
    return G, cons


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("key", ["M10red_chr1.1.ENSMUSG00000026185.9", "M9full_chr1.1.ENSMUSG00000014980.15",
                                 "R10full_SIRV1.1.SIRV1"])
@pytest.mark.parametrize("model", ["kLeastAbsErrors", "kMinPathError"])
def test_pipeline_long_read_intron_graphs(solver, key, model):
    if not _have(solver):
        pytest.skip(f"{solver} not available")
    G = fp.utils.read_intron_graph(DATA / key)
    p = fp.presets.get("long_read_intron_graphs", model)
    r = fp.presets.run(p, G, solver_options={"external_solver": solver, "threads": 1}, time_limit=60)
    assert r["solved"]
    H, cons = r["graph"], r["subpath_constraints"]
    assert [list(c) for c in cons] == EXPECTED[key]["jr1_rcr01"]["constraints"]
    assert sorted(H.nodes) == EXPECTED[key]["jr1_rcr01"]["nodes"]
    assert r["paths"] and all(w > 0 and float(w).is_integer() for w in r["weights"])
    # every path is a path of the filtered graph, and every kept read path is covered by a solution path
    for path in r["paths"]:
        assert all(H.has_edge(u, v) for u, v in zip(path, path[1:]))
    sol_paths = r["paths_raw"]
    for c in cons:
        assert any(any(sp[i:i + len(c)] == list(c) for i in range(len(sp) - len(c) + 1)) for sp in sol_paths)
    assert len(r["paths"]) <= len(r["paths_raw"])
    if model == "kLeastAbsErrors":
        assert r["paths"] == r["paths_raw"]


@pytest.mark.parametrize("solver", SOLVERS)
def test_pipeline_long_read_same_as_manual(solver):
    """run() equals the manual use of the kwargs (the 'a' way of the docs)."""
    if not _have(solver):
        pytest.skip(f"{solver} not available")
    G = fp.utils.read_intron_graph(DATA / "M9full_chr1.1.ENSMUSG00000014980.15")
    p = fp.presets.get("long_read_intron_graphs")
    so = {"external_solver": solver, "threads": 1}
    H, cons, _ = p.preprocess(G)
    npo = fp.NumPathsOptimization(model_type=p.model_class, G=H, flow_attr="flow", subpath_constraints=cons,
                                  **p.npo_kwargs, **dict(p.model_kwargs, solver_options=so))
    npo.solve()
    sol = npo.get_solution(remove_empty_paths=True)
    r = p.run(G, solver_options=so)
    assert r["solved"] and npo.is_solved()
    assert r["model"].get_objective_value() == pytest.approx(npo.get_objective_value())
    assert len(r["paths"]) == len([w for w in sol["weights"] if w > 0])


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("model", ["kLeastAbsErrors", "kMinPathError"])
def test_pipeline_viral_contig_graphs(solver, model):
    if not _have(solver):
        pytest.skip(f"{solver} not available")
    G, cons = _chimeric_example()
    r = fp.presets.run(fp.presets.get("viral_contig_graphs", model), G, subpath_constraints=cons,
                       solver_options={"external_solver": solver, "threads": 1}, time_limit=60)
    assert r["solved"]
    got = sorted(zip(map(tuple, r["paths"]), r["weights"]))
    assert [p for p, _ in got] == [("a", "x1", "b", "y1", "c"), ("a", "x2", "b", "y2", "c")]
    assert [w for _, w in got] == pytest.approx([20, 10])


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("model", ["kLeastAbsErrors", "kLeastSquares", "kMinPathError"])
def test_pipeline_noisy_rnaseq_flows(solver, model):
    if not _have(solver):
        pytest.skip(f"{solver} not available")
    G = _noisy_edge_graph()
    r = fp.presets.run(fp.presets.get("noisy_rnaseq_flows", model), G,
                       solver_options={"external_solver": solver, "threads": 1}, time_limit=60)
    assert r["solved"] and 1 <= len(r["paths"]) <= 4
    for path in r["paths"]:
        assert path[0] == "s" and path[-1] == "t"


@pytest.mark.parametrize("solver", SOLVERS)
def test_pipeline_exact_flows(solver):
    if not _have(solver):
        pytest.skip(f"{solver} not available")
    G = _edge_graph()
    r = fp.presets.run("exact_flows", G, solver_options={"external_solver": solver, "threads": 1}, weight_type=int)
    assert r["solved"] and len(r["paths"]) == 3 and sum(r["weights"]) == 13
    with pytest.raises(ValueError):
        fp.presets.run("exact_flows", G, k=3)


def test_pipeline_needs_support_for_the_support_filter():
    G, cons = _chimeric_example()
    p = fp.presets.get("long_read_intron_graphs")
    with pytest.raises(ValueError):
        p.preprocess(G, subpath_constraints=cons)
    H, kept, report = p.preprocess(G, subpath_constraints=cons, subpath_constraints_support=[100, 50, 1])
    # 1 read of 151 is 0.66% >= 0.1% (and >= 1 read): kept; no node of this graph has the attribute "type" == "intron"
    assert kept == cons and set(H.nodes) == set(G.nodes)

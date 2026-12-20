"""
The attributes of the models keyed by edges (`edge_vars`, `edge_vars_sol`, `pi_vars`, `edge_errors_vars`,
`residual_vars`, `additional_edges_used_vars`, ...) are keyed by the edges of the input graph also with the unitig
contraction (a read-only view of `_model_<name>`, keyed by the edges of `G_model`). With contraction on and off,
reading them by original edges after solving gives consistent values: the same keys, the explained flow of every
original edge equals its flow (exact decompositions) or differs from it by the value of its error variable, and the
view returns the variable of the chain's model edge.
"""

import pytest

import flowpaths as fp
from flowpaths.utils import contraction

from test_contraction import random_graph, perturbed, random_cyclic_graph, gurobi_available

SO = {"threads": 1, "time_limit": 60}
ON = {"optimize_with_unitig_contraction": True, "optimize_with_smallk_loss_dp": False}
OFF = {"optimize_with_unitig_contraction": False, "optimize_with_smallk_loss_dp": False}
SOLVERS = ["highs"] + (["gurobi"] if gurobi_available() else [])


def edge_flow(model, u, v):
    return model.G.edges[u, v].get("flow", 0) if model.G.has_edge(u, v) else 0


def explained(model, x, w, u, v):
    return sum(w[i] * x[(u, v, i)] for i in range(model.k))


def normalized(model, keys):
    # The global source and sink of every stDAG / stDiGraph have their own names
    rename = {model.G.source: "SOURCE", model.G.sink: "SINK"}
    return {tuple(rename.get(x, x) for x in key[:2]) + tuple(key[2:]) for key in keys}


def check_view_structure(model, name):
    model_dict = getattr(model, "_model_" + name)
    view = getattr(model, name)
    if len(model_dict) == 0:  # e.g. squared_residual_vars of kLeastSquares with Gurobi (exact quadratic objective)
        assert len(view) == 0
        return
    if model.contraction.is_identity:
        assert view is model_dict
        return
    assert isinstance(view, contraction.OriginalEdgeView)
    keys = list(view)
    assert len(keys) == len(view) and len(set(keys)) == len(keys)
    for key in keys:
        assert model.G.has_edge(*key[:2])
        assert key in view
        # the variable (value) of the model edge to which the original edge is attached
        if name in ("edge_errors_vars", "residual_vars", "additional_edges_used_vars"):
            assert view[key] is model_dict[{"edge_errors_vars": model.__dict__.get("_edge_error_representative"),
                                            "residual_vars": model.__dict__.get("_residual_representative"),
                                            "additional_edges_used_vars": model.__dict__.get("_additional_edge_representative")}[name][key]]
        else:
            get = model.contraction.get_terms_model_edge if name in ("pi_vars", "gamma_vars") else model.contraction.get_model_edge
            assert view[key] is model_dict[get(key[:2]) + key[2:]]
    # the keys of the model dictionary that are not original keys (edges of the global source and sink of G_model)
    # are still accepted; a key that is both is read as an original key (the same variable, except for the products of
    # the second model edge of a chain contracted to two edges, which carry no terms)
    for key in model_dict:
        if not model.G.has_edge(*key[:2]):
            assert view[key] is model_dict[key]
    # read-only
    assert len(keys) > 0
    with pytest.raises(TypeError):
        view[keys[0]] = 0


def solved_pair(make_model):
    models = {}
    for name, options in (("on", ON), ("off", OFF)):
        model = make_model(options)
        model.solve()
        assert model.is_solved()
        models[name] = model
    assert not models["on"].contraction.is_identity
    assert models["off"].contraction.is_identity
    return models


def dag_cases(seed, solver):
    G, paths, weights = random_graph(seed, subdivide=0.6)
    Gn = perturbed(G, seed)
    k = len(paths)
    so = dict(SO, external_solver=solver)
    return {
        "kfd": lambda o: fp.kFlowDecomp(G, "flow", k=k, weight_type=int, optimization_options=dict(o, optimize_with_greedy=False), solver_options=so),
        "klae": lambda o: fp.kLeastAbsErrors(Gn, "flow", k=k, weight_type=int, optimization_options=o, solver_options=so),
        "kmpe": lambda o: fp.kMinPathError(Gn, "flow", k=k, weight_type=int, optimization_options=o, solver_options=so),
        "kls": lambda o: fp.kLeastSquares(Gn, "flow", k=k, weight_type=int, optimization_options=o, solver_options=so),
    }


def cyclic_cases(seed, solver):
    G, walks, weights = random_cyclic_graph(seed)
    Gn = perturbed(G, seed, amount=2)
    k = len(walks)
    so = dict(SO, external_solver=solver)
    return {
        "kfdc": lambda o: fp.kFlowDecompCycles(G, "flow", k=k, weight_type=int, optimization_options=o, solver_options=so),
        "klaec": lambda o: fp.kLeastAbsErrorsCycles(Gn, "flow", k=k, weight_type=int, optimization_options=o, solver_options=so),
        "kmpec": lambda o: fp.kMinPathErrorCycles(Gn, "flow", k=k, weight_type=int, optimization_options=o, solver_options=so),
    }


def check_consistent(models, case):
    on, off = models["on"], models["off"]
    assert on.get_objective_value() == pytest.approx(off.get_objective_value(), rel=1e-6, abs=1e-6)
    names = ["edge_vars", "edge_vars_sol", "pi_vars"]
    if case in ("klae", "klaec"):
        names.append("edge_errors_vars")
    if case == "kls":
        names += ["residual_vars", "squared_residual_vars"]
    if case in ("kmpe", "kmpec"):
        names.append("gamma_vars")
    for name in names:
        check_view_structure(on, name)
    # same keys as without contraction
    for name in ["edge_vars", "edge_vars_sol"] + [n for n in names if n in ("edge_errors_vars", "residual_vars", "squared_residual_vars")]:
        assert normalized(on, getattr(on, name)) == normalized(off, getattr(off, name)), name

    for model in (on, off):
        x = model.solver.get_values(model.edge_vars)
        w = model.solver.get_values(model.path_weights_vars)
        assert set(x) == set(model.edge_vars)
        for key, value in x.items():
            assert round(value) == round(model.edge_vars_sol[key])
        if case != "kls":
            pi = model.solver.get_values(model.pi_vars)
            for key, value in pi.items():
                if key[0] == model.G.source or key[1] == model.G.sink:
                    continue  # no flow on the edges of the global source and sink: their products are not encoded
                assert value == pytest.approx(w[key[2]] * x[key], abs=1e-4)
        for (u, v) in model.G.edges():
            if u == model.G.source or v == model.G.sink:
                continue
            flow = edge_flow(model, u, v)
            if case in ("kfd", "kfdc"):
                assert explained(model, x, w, u, v) == pytest.approx(flow, abs=1e-4)
            elif case in ("klae", "klaec"):
                errors = model.solver.get_values(model.edge_errors_vars)
                assert errors[(u, v)] == pytest.approx(abs(explained(model, x, w, u, v) - flow), abs=1e-4)
                assert model.get_solution()["edge_errors"][(u, v)] == pytest.approx(errors[(u, v)], abs=1e-4)
            elif case == "kls":
                residual = model.solver.get_values(model.residual_vars)
                assert abs(residual[(u, v)]) == pytest.approx(abs(explained(model, x, w, u, v) - flow), abs=1e-3)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("case", ["kfd", "klae", "kmpe", "kls"])
def test_dag_models_read_by_original_edges(case, seed, solver):
    if case == "kls" and solver != "gurobi":
        pytest.skip("kLeastSquares: exact residuals with Gurobi only")
    check_consistent(solved_pair(dag_cases(seed, solver)[case]), case)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("case", ["kfdc", "klaec", "kmpec"])
def test_cyclic_models_read_by_original_edges(case, seed, solver):
    check_consistent(solved_pair(cyclic_cases(seed, solver)[case]), case)


def test_additional_edges_used_vars_by_original_edges():
    G, paths, weights = random_graph(3, subdivide=0.6)
    Gn = perturbed(G, 3)
    import networkx as nx
    order = [v for v in nx.topological_sort(G) if v.startswith("x")]
    additional = [(a, b) for j, a in enumerate(order) for b in order[j + 1:] if not G.has_edge(a, b)][:3]
    models = {}
    for name, options in (("on", ON), ("off", OFF)):
        model = fp.kLeastAbsErrors(Gn, "flow", k=len(paths), weight_type=int, additional_edges=additional,
                                   additional_edges_lambda=1.5, optimization_options=options, solver_options=SO)
        model.solve()
        models[name] = model
    assert models["on"].get_objective_value() == pytest.approx(models["off"].get_objective_value())
    assert set(models["on"].additional_edges_used_vars) == set(models["off"].additional_edges_used_vars) == set(additional)


def test_user_constraint_on_original_edges():
    # A user subclass written for the uncontracted model: forbids path 0 from using a chain edge, by its original key
    G, paths, weights = random_graph(1, subdivide=1.0)
    chain_edges = [(u, v) for (u, v) in G.edges() if u.startswith("x")]
    assert chain_edges
    forbidden = chain_edges[0]

    class Forbid(fp.kFlowDecomp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            for i in range(self.k):
                self.solver.add_constraint(self.edge_vars[(forbidden[0], forbidden[1], i)] == 0, name=f"forbid_{i}")

    objectives = []
    for options in (ON, OFF):
        model = Forbid(G, "flow", k=len(paths), weight_type=int,
                       optimization_options=dict(options, optimize_with_greedy=False, optimize_with_safe_paths=False,
                                                 optimize_with_safe_sequences=False, optimize_with_safe_zero_edges=False),
                       solver_options=SO)
        model.solve()
        objectives.append(model.is_solved())
    # the flow of the forbidden edge is positive, so no decomposition avoids it
    assert objectives == [False, False]


def test_access_before_build_and_unknown_attribute():
    G, paths, _ = random_graph(0)
    model = fp.kFlowDecomp(G, "flow", k=len(paths), weight_type=int, optimization_options=ON, solver_options=SO)
    # attributes the model does not have still raise AttributeError (getattr defaults keep working)
    assert getattr(model, "edge_errors_vars", "missing") == "missing"
    assert not hasattr(model, "residual_vars")

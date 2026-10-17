"""Exhaustive structural checks and strict native LP/callback regressions."""
import itertools
import random
from types import SimpleNamespace

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils.safetypropagation import Reach
from flowpaths.utils.witnesscliquecuts import WitnessCliqueCuts, greedy_cliques


def diamonds():
    graph = nx.DiGraph()
    graph.add_edges_from([('s', 'a0'), ('s', 'a1'), ('a0', 'm'), ('a1', 'm'),
                          ('m', 'b0'), ('m', 'b1'), ('b0', 't'), ('b1', 't')])
    nx.set_edge_attributes(graph, 2, 'flow')
    paths = list(nx.all_simple_paths(graph, 's', 't'))
    return graph, [list(zip(p[:-1], p[1:])) for p in paths]


def tiny(k, c1=True, auto=False, params=None, item_witnesses=False):
    graph, constraints = diamonds()
    options = {'mode': 'auto'} if auto else {
        'optimize_with_safe_sequences': False, 'optimize_with_safe_paths': False,
        'optimize_with_subpath_constraints_as_safe_sequences': False,
        'optimize_with_flow_safe_paths': False, 'optimize_with_safe_lists_extension': False,
        'optimize_with_greedy': False, 'optimize_with_component_split': False}
    options['optimize_with_disaggregated_subpath_constraints'] = c1
    options['optimize_with_safety_items_as_witnesses'] = item_witnesses
    return fp.kFlowDecomp(graph, k=k, flow_attr='flow', subpath_constraints=constraints,
                         optimization_options=options,
                         solver_options={'external_solver': 'gurobi', 'threads': 1,
                                         'time_limit': 10, 'tolerance': 1e-6,
                                         'gurobi_params': params or {}})


def test_all_five_node_dags_and_all_realizable_items():
    # Every ordered DAG on 5 vertices, every nonempty sublist of every s-t
    # path, and every returned clique versus every complete path.
    possible = list(itertools.combinations(range(5), 2))
    count = 0
    for mask in range(1 << len(possible)):
        graph = nx.DiGraph()
        graph.add_nodes_from(range(5))
        graph.add_edges_from(e for j, e in enumerate(possible) if mask >> j & 1)
        paths = list(nx.all_simple_paths(graph, 0, 4))
        if not paths:
            continue
        reach = Reach(graph)
        path_masks = [reach.mask(zip(p[:-1], p[1:])) for p in paths]
        items = set()
        for p in paths:
            edges = list(zip(p[:-1], p[1:]))
            for s in range(1, 1 << len(edges)):
                items.add(reach.mask([e for j, e in enumerate(edges) if s >> j & 1]))
        items = sorted(items)
        for clique in greedy_cliques(reach, items, max_cliques=1000, max_items=1000):
            assert all(sum((items[q] & p) == items[q] for q in clique) <= 1 for p in path_masks)
            count += 1
    assert count > 1000


@pytest.mark.parametrize('c1', [False, True])
def test_strict_lp_infeasibility_with_two_free_layers(c1):
    import gurobipy as gp
    model = tiny(2, c1)
    cuts = WitnessCliqueCuts(model)
    assert len(cuts.cliques) == 1 and len(cuts.cliques[0]) == 4
    native = model.solver.solver
    native.update()
    lp = native.relax()
    lp.optimize()
    assert lp.Status == gp.GRB.OPTIMAL
    cuts.add_static()
    native.update()
    lp = native.relax()
    lp.optimize()
    assert lp.Status == gp.GRB.INFEASIBLE
    # Independent path/weight enumeration: no two of four routes cover all
    # four full-route constraints, while using each once matches edge flow 2.
    graph, routes = diamonds()
    feasible = []
    for assignment in itertools.product(range(4), repeat=2):
        for weights in itertools.product(range(3), repeat=2):
            cover = all(any(set(q) <= set(routes[a]) and w > 0
                            for a, w in zip(assignment, weights)) for q in routes)
            if cover and all(sum(w for a, w in zip(assignment, weights) if e in routes[a]) == 2
                             for e in graph.edges()):
                feasible.append((assignment, weights))
    assert not feasible
    assert all(sum(e in p for p in routes) == 2 for e in graph.edges())


def test_strict_with_current_auto_anchors_and_free_layer():
    import gurobipy as gp
    model = tiny(5, auto=True)
    cuts = WitnessCliqueCuts(model)
    assert cuts.stats['free_layers'] >= 1
    native = model.solver.solver
    native.update()
    lp = native.relax()
    free = len(model.paths_to_fix)
    names = [model.subpaths_vars[free, j].VarName for j in range(4)]
    lp.setObjective(gp.quicksum(lp.getVarByName(n) for n in names), gp.GRB.MAXIMIZE)
    lp.optimize()
    assert lp.Status == gp.GRB.OPTIMAL and lp.ObjVal > 1.5
    for j, row in enumerate(cuts.rows):
        lp.addConstr(gp.quicksum(lp.getVarByName(v.VarName) for v in row) <= 1)
    lp.optimize()
    assert lp.Status == gp.GRB.OPTIMAL and lp.ObjVal <= 1 + 1e-6


def test_dynamic_cbcut_fires_and_preserves_integer_optimum():
    import gurobipy as gp
    model = tiny(5, auto=True, params={'Presolve': 0, 'Cuts': 0, 'Heuristics': 0})
    native = model.solver.solver
    free = len(model.paths_to_fix)
    native.setObjective(gp.quicksum(model.subpaths_vars[free, j] for j in range(4)), gp.GRB.MAXIMIZE)
    cuts = WitnessCliqueCuts(model).install('dynamic')
    model.solve()
    assert native.Status == gp.GRB.OPTIMAL and native.ObjVal <= 1 + 1e-6
    assert cuts.error is None and cuts.stats['cuts'] >= 1


def test_native_integer_solutions_preserved_random_graphs():
    rnd = random.Random(20261017)
    for case in range(20):
        graph = nx.DiGraph()
        graph.add_edges_from((str(i), str(i+1)) for i in range(5))
        graph.add_edges_from((str(i), str(j)) for i in range(5) for j in range(i+2, 6)
                             if rnd.random() < .4)
        all_paths = list(nx.all_simple_paths(graph, '0', '5'))
        routes = [list(zip(p[:-1], p[1:])) for p in all_paths]
        truth = rnd.sample(routes, min(4, len(routes)))
        weights = [rnd.randrange(1, 4) for _ in truth]
        nx.set_edge_attributes(graph, {e: sum(w for p, w in zip(truth, weights) if e in p)
                                      for e in graph.edges()}, 'flow')
        for mode in ('observe', 'static', 'dynamic'):
            model = fp.kFlowDecomp(graph, k=len(truth), flow_attr='flow', subpath_constraints=truth,
                    optimization_options={'mode': 'auto', 'optimize_with_greedy': False,
                                          'optimize_with_component_split': False},
                    solver_options={'external_solver': 'gurobi', 'threads': 1,
                                    'time_limit': 10, 'tolerance': 1e-6})
            if getattr(model, 'solver', None) is not None:
                cuts = WitnessCliqueCuts(model).install(mode)
            else:
                cuts = None
            model.solve()
            assert model.is_solved() and model.is_valid_solution()
            assert cuts is None or cuts.error is None


def test_partial_coverage_skipped():
    graph, routes = diamonds()
    model = fp.kFlowDecomp(graph, k=4, flow_attr='flow', subpath_constraints=routes,
             subpath_constraints_coverage=.5,
             optimization_options={'optimize_with_greedy': False},
             solver_options={'external_solver': 'gurobi', 'threads': 1, 'tolerance': 1e-6})
    cuts = WitnessCliqueCuts(model)
    assert cuts.items == [] and cuts.rows == []


def test_unsupported_model_skips_without_touching_solver():
    model = SimpleNamespace(G_model=nx.DiGraph())
    cuts = WitnessCliqueCuts(model).install('dynamic')
    assert cuts.stats['skip'] == 'not a DAG' and not cuts.rows


def test_existing_item_and_subpath_witnesses_share_valid_cliques():
    model = tiny(4, item_witnesses=True)
    native = model.solver.solver
    native.update()
    assert model._propagation_item_witnesses[0]
    cuts = WitnessCliqueCuts(model).install('static')
    assert any(v.VarName.startswith('rw') for row in cuts.rows for v in row)
    model.solve()
    assert model.is_solved() and model.is_valid_solution()
    assert len(model.get_solution()['paths']) == 4

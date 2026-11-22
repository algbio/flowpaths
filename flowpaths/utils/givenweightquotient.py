"""Exact unlabeled class flows for a fixed multiset of positive path weights.

This transfers the SEA24 MFDW formulation to the given-multiset kLAE API,
including real-valued fixed weights. It is not the powers-of-two relaxation:
one integral flow counts paths of each *actual* weight, bounded by its supplied
multiplicity. Only objective/coverage properties invariant under exchangeable
routing are supported. Subpath constraints and cycles require more information.
"""
import collections
import copy
import math
import time

from flowpaths.utils import solverwrapper as sw
from flowpaths.utils import timebudget

OPTION = 'optimize_with_given_weight_quotient'


def setup(model):
    if not model.optimization_options.get('optimize_with_given_weight_quotient', False):
        return False
    weights = getattr(model, 'solution_weights_superset', None)
    reason = None
    if type(model).__name__ not in ('kLeastAbsErrors', 'kFlowDecomp'):
        reason = 'unsupported model'
    elif weights is None or not weights:
        reason = 'given weights required'
    elif any(not math.isfinite(w) or w <= 0 for w in weights):
        reason = 'positive finite given weights required'
    elif model.weight_type is int and any(w != round(w) for w in weights):
        reason = 'fractional given weights require weight_type=float'
    elif getattr(model, 'annotated_mode', False) or model.subpath_constraints:
        reason = 'path-dependent constraints'
    elif model.flow_attr_origin != 'edge':
        reason = 'edge-weighted integration only'
    elif getattr(model, 'additional_edges_lambda', 0) < 0:
        reason = 'negative additional-edge penalty'
    elif any(not math.isfinite(c) or c < 0 for c in getattr(model, 'edge_error_scaling', {}).values()):
        reason = 'nonnegative finite error coefficients required'
    if reason:
        model.solve_statistics['given_weight_quotient_status'] = 'skipped: ' + reason
        return False
    model._contract_graph()
    engine = GivenWeightQuotient(model)
    model._given_weight_quotient = engine
    model._component_split = engine  # existing external-model delegation hook
    model.solver = engine.solver
    model._safety_restarts_done = True
    return True


class GivenWeightQuotient:
    def __init__(self, model):
        start = time.perf_counter()
        self.model = model
        self.exact = type(model).__name__ == 'kFlowDecomp'
        self.counts = collections.Counter(model.solution_weights_superset)
        self.weights = list(self.counts)
        self.incumbent = None
        self.objective = None
        solver_options = timebudget.solver_options(model, model.solver_options)
        solver_options['build_time_limit'] = min(solver_options.get('build_time_limit', float('inf')),
                                                  timebudget.remaining(model))
        self.solver = sw.SolverWrapper(**solver_options)
        solver, G = self.solver, model.G_model
        keys = [(u, v, j) for j in range(len(self.weights)) for u, v in G.edges()]
        self.flow = solver.add_variables(keys, name_prefix='qflow', lb=0,
                    ub={key: self.counts[self.weights[key[2]]] for key in keys}, var_type='integer')
        source_terms = []
        for j, w in enumerate(self.weights):
            for v in G:
                if v in (G.source, G.sink):
                    continue
                solver.add_constraint(solver.quicksum(self.flow[u, v, j] for u in G.predecessors(v)) ==
                                      solver.quicksum(self.flow[v, t, j] for t in G.successors(v)))
            terms = [self.flow[G.source, v, j] for v in G.successors(G.source)]
            solver.add_constraint(solver.quicksum(terms) <= self.counts[w])
            source_terms.extend(terms)
        solver.add_constraint(solver.quicksum(source_terms) <= model.original_k)
        explained = {e: solver.quicksum(w * self.flow[(*e, j)] for j, w in enumerate(self.weights)) for e in G.edges()}
        self.error_vars = {}
        self.used_vars = {}
        if self.exact:
            for edge in G.edges():
                for f in model._model_edge_exact_flow_values(edge):
                    solver.add_constraint(explained[edge] == f)
            solver.set_objective(solver.quicksum(source_terms), sense='minimize')
        else:
            model.edge_indexes_basic = [e for e in model.G.edges()
                if e not in model.edges_to_ignore and e not in model.additional_edges]
            model._compute_edge_error_groups()
            groups = model._edge_error_groups
            upper = sum(model.solution_weights_superset)
            self.error_vars = solver.add_variables([r for _, _, _, r in groups], name_prefix='qerr', lb=0,
                ub={r: max(f, upper-f) for _, f, _, r in groups},
                var_type='continuous')
            for edge, f, coefficient, representative in groups:
                solver.add_constraint(f-explained[edge] <= self.error_vars[representative])
                solver.add_constraint(explained[edge]-f <= self.error_vars[representative])
            model._compute_additional_edge_groups()
            additions = model._additional_edge_groups
            if additions:
                self.used_vars = solver.add_variables([r for _, r, _ in additions], name_prefix='qused',
                                                       lb=0, ub=1, var_type='binary')
                for edge, representative, _ in additions:
                    for j, w in enumerate(self.weights):
                        solver.add_constraint(self.flow[(*edge, j)] <= self.counts[w] * self.used_vars[representative])
            solver.set_objective(solver.quicksum(c*self.error_vars[r] for _, _, c, r in groups) +
                model.additional_edges_lambda * solver.quicksum(n*self.used_vars[r] for _, r, n in additions),
                sense='minimize')
            if model.cover_every_edge:
                for edge in G.edges():
                    if any(e not in model.edges_to_ignore and e not in model.additional_edges
                           for e in model.contraction.get_terms(edge)):
                        solver.add_constraint(solver.quicksum(self.flow[(*edge, j)] for j in range(len(self.weights))) >= 1)
        model.solve_statistics.update(given_weight_quotient_status='built',
            given_weight_quotient_layers=len(model.solution_weights_superset),
            given_weight_quotient_classes=len(self.weights), given_weight_quotient_flow_variables=len(keys),
            given_weight_quotient_build_time=time.perf_counter()-start,
            given_weight_quotient_model_edges=G.number_of_edges())
        model.solve_statistics['optimizations_applied'].add(OPTION)

    def solve(self):
        m = self.model
        if m._is_solved:
            return True
        start = time.perf_counter()
        timebudget.apply_to_solver(m)
        self.solver.optimize()
        status = self.solver.get_model_status()
        m.solve_statistics.update(given_weight_quotient_status=status,
                                  given_weight_quotient_solve_time=time.perf_counter()-start)
        accepted = status in ('kOptimal', 2) or (status == 'kObjectiveTarget' and self.solver.has_feasible_solution())
        if not accepted and not (status == 'kTimeLimit' and self.solver.has_feasible_solution()):
            return False
        try:
            self.incumbent, self.objective = self._decode()
        except (ValueError, IndexError):
            m.solve_statistics['given_weight_quotient_status'] = 'nonconserving numerical class flow'
            return False
        if not self._valid(self.incumbent):
            m.solve_statistics['given_weight_quotient_status'] = 'invalid numerical decomposition'
            self.incumbent, self.objective = None, None
            return False
        if accepted:
            m._solution = self.incumbent
            m.external_solution_paths = self.incumbent['paths']
            m.path_weights_sol = list(self.incumbent['weights'])
            m._is_solved = True
            m._has_incumbent_solution = False
        else:
            m._has_incumbent_solution = True
            m._incumbent_objective_value = self.objective
        return accepted

    def _decode(self):
        m, G = self.model, self.model.G_model
        values = self.solver.get_values(self.flow)
        paths = [[] for _ in m.solution_weights_superset]
        slots = collections.defaultdict(collections.deque)
        for i, weight in enumerate(m.solution_weights_superset):
            slots[weight].append(i)
        for j, weight in enumerate(self.weights):
            remaining = {e: int(round(values[(*e, j)])) for e in G.edges()}
            while any(remaining[G.source, v] for v in G.successors(G.source)):
                route = [G.source]
                while route[-1] != G.sink:
                    v = next((v for v in G.successors(route[-1]) if remaining[route[-1], v] > 0), None)
                    if v is None:
                        raise ValueError('nonconserving numerical class flow')
                    route.append(v)
                edges = list(zip(route[:-1], route[1:]))
                multiplicity = min(remaining[e] for e in edges)
                for edge in edges:
                    remaining[edge] -= multiplicity
                expanded = m.contraction.expand_path(route)[1:-1]
                # Keep unit paths separate: merging their weights would violate
                # the supplied multiset, even when the node sequences coincide.
                for _ in range(multiplicity):
                    paths[slots[weight].popleft()] = list(expanded)
        solution = {'paths': paths, 'weights': [round(w) if m.weight_type is int else float(w)
                                               for w in m.solution_weights_superset]}
        explained, used = collections.Counter(), set()
        for path, weight in zip(paths, solution['weights']):
            for edge in zip(path[:-1], path[1:]):
                explained[edge] += weight
                used.add(edge)
        if self.exact:
            objective = sum(bool(path) for path in paths)
        else:
            errors = {e: abs(m.G.edges[e][m.flow_attr]-explained[e]) for e in m.edge_indexes_basic}
            solution['edge_errors'] = errors
            objective = sum(m.edge_error_scaling.get(e, 1)*error for e, error in errors.items()) + \
                        m.additional_edges_lambda * len(used & set(m.additional_edges))
        return solution, objective

    def _valid(self, solution, tolerance=1e-6):
        m = self.model
        if len([p for p in solution['paths'] if p]) > m.original_k:
            return False
        explained, used = collections.Counter(), set()
        for path, weight in zip(solution['paths'], solution['weights']):
            for edge in zip(path[:-1], path[1:]):
                if not m.G.has_edge(*edge):
                    return False
                explained[edge] += weight
                used.add(edge)
        if self.exact:
            if any(abs(explained[e]-data[m.flow_attr]) > tolerance*max(1, abs(data[m.flow_attr]))
                   for *edge, data in m.G.edges(data=True) for e in [tuple(edge)]
                   if m.flow_attr in data and e not in m.edges_to_ignore):
                return False
        elif m.cover_every_edge and any(e not in used for e in m.edge_indexes_basic):
            return False
        return abs(self.objective-self.solver.get_objective_value()) <= tolerance*max(1, abs(self.objective))

    def get_objective_value(self):
        self.model.check_is_solved()
        return self.objective

    def is_valid_solution(self, tolerance=0.001):
        return self.model.is_solved() and self._valid(self.model._solution, tolerance)

    def get_incumbent_solution(self, remove_empty_paths=True):
        if self.incumbent is None or not self.model.has_incumbent_solution():
            raise ValueError('No quotient incumbent available')
        solution = copy.deepcopy(self.incumbent)
        return self.model._remove_empty_paths(solution) if remove_empty_paths else solution

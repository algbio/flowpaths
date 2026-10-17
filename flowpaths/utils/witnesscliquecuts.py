"""Research-only global incompatibility cuts on existing DAG witnesses.

The cuts use structural implications r[q,i]=1 => Q subset of path i.
They do not use local bounds, incumbent cutoffs, or objective-bounded safety.
No defaults or option registry are changed: the experiment installs this module
explicitly after a model constructor finishes.
"""
from functools import partial
import math
import time

from flowpaths.utils import safetypropagation as sp


def greedy_cliques(reach, items, max_cliques=80, max_items=400):
    """Deterministic bounded pool, shared by static and dynamic controls."""
    chosen = sorted(range(len(items)), key=lambda q: (-items[q].bit_count(), q))[:max_items]
    cones = {q: reach.comparable(items[q]) for q in chosen}
    adjacent = {q: {r for r in chosen if r != q and items[r] & ~cones[q]} for q in chosen}
    seen, result = set(), []
    for seed in sorted(chosen, key=lambda q: (-len(adjacent[q]), q)):
        if len(result) >= max_cliques:
            break
        clique, remaining = [seed], set(adjacent[seed])
        while remaining:
            q = min(remaining, key=lambda r: (-len(adjacent[r] & remaining), r))
            clique.append(q)
            remaining &= adjacent[q]
        key = tuple(sorted(clique))
        if len(key) > 1 and key not in seen:
            seen.add(key)
            result.append(key)
    return result


def collect_witnesses(model):
    """Only existing full positive-coverage and C1-tight item witnesses.

    Soft/optional item selection does not invalidate the packing cut: each
    selected witness still implies containment. Partial coverage is skipped.
    """
    reach = sp._reach(model)
    items, variables = [], []
    sub = getattr(model, "subpaths_vars", {}) or {}
    for q in range(len(model.subpath_constraints)):
        terms, required = model._get_subpath_constraint_terms(q)
        if (not terms or not all(math.isfinite(c) and c > 0 for _, c in terms)
                or not math.isfinite(required) or required < sum(c for _, c in terms)):
            continue
        domain = {i: sub[i, q] for i in range(model.k) if (i, q) in sub}
        if domain:
            items.append(reach.mask([e for e, _ in terms]))
            variables.append(domain)
    witness, families = getattr(model, "_propagation_item_witnesses", ({}, []))
    propagation = getattr(model, "_propagation", None)
    if propagation is not None:
        for q, layers, _ in families:
            items.append(propagation.pending[q])
            variables.append({i: witness[i, q] for i in layers})
    return reach, items, variables


class WitnessCliqueCuts:
    """One fixed pool of global rows, eagerly added or separated at MIPNODE."""
    def __init__(self, model, max_cliques=80, max_items=400, tolerance=1e-6):
        if tolerance < 1e-6:
            raise ValueError("cut tolerance must be at least 1e-6")
        start = time.perf_counter()
        self.model = model
        self.tolerance = tolerance
        self.rows = []
        self.items, self.cliques = [], []
        self.flat_variables, self.row_indices = [], []
        self.stats = dict(cliques=0, rows=0, callbacks=0, cuts=0, root_cuts=0,
                          nonroot_cuts=0, max_violation=0., separation_time=0.)
        self.error = None
        if not isinstance(model.G_model, __import__('flowpaths').stDAG):
            self.stats['skip'] = 'not a DAG'
            return
        reach, self.items, variables = collect_witnesses(model)
        self.cliques = greedy_cliques(reach, self.items, max_cliques, max_items)
        for clique in self.cliques:
            for i in range(model.k):
                row = [variables[q][i] for q in clique if i in variables[q]]
                if len(row) > 1:
                    self.rows.append(row)
        self.flat_variables, self.row_indices = [], []
        index = {}
        for row in self.rows:
            positions = []
            for variable in row:
                key = id(variable)
                if key not in index:
                    index[key] = len(self.flat_variables)
                    self.flat_variables.append(variable)
                positions.append(index[key])
            self.row_indices.append(positions)
        self.stats.update(items=len(self.items), cliques=len(self.cliques), rows=len(self.rows),
                          setup_time=time.perf_counter()-start,
                          free_layers=max(0, model.k-len(getattr(model, 'paths_to_fix', None) or [])))

    def add_static(self):
        for j, row in enumerate(self.rows):
            self.model.solver.add_constraint(self.model.solver.quicksum(row) <= 1,
                                             name=f"witness_clique_{j}")
        self.stats['cuts'] = len(self.rows)

    def callback(self, native, where):
        import gurobipy as gp
        if where != gp.GRB.Callback.MIPNODE:
            return
        if native.cbGet(gp.GRB.Callback.MIPNODE_STATUS) != gp.GRB.OPTIMAL:
            return
        start = time.perf_counter()
        try:
            self.stats['callbacks'] += 1
            node = native.cbGet(gp.GRB.Callback.MIPNODE_NODCNT)
            values = native.cbGetNodeRel(self.flat_variables)
            for row, positions in zip(self.rows, self.row_indices):
                violation = sum(values[j] for j in positions)-1
                if violation > self.tolerance:
                    native.cbCut(gp.quicksum(row) <= 1)
                    self.stats['cuts'] += 1
                    self.stats['root_cuts' if node < .5 else 'nonroot_cuts'] += 1
                    self.stats['max_violation'] = max(self.stats['max_violation'], violation)
        except Exception as exc:
            self.error = repr(exc)
            native.terminate()
        finally:
            self.stats['separation_time'] += time.perf_counter()-start

    def install(self, mode):
        if mode not in ('static', 'dynamic', 'observe'):
            raise ValueError(mode)
        if 'skip' in self.stats:
            return self
        if mode == 'static':
            self.add_static()
        elif mode == 'dynamic':
            if self.model.solver.external_solver != 'gurobi':
                raise ValueError('dynamic witness cuts require Gurobi')
            self.model.solver.solver.Params.PreCrush = 1
            self.model.solver.optimize = partial(self.model.solver.optimize, callback=self.callback)
        return self

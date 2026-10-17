"""
Safety propagation after the anchors (research/safety-propagation; notes/19 steps 3-7, notes/21).

The models on DAGs fix pairwise-incompatible safe lists (the *anchors*, `paths_to_fix`) to the layers 0..p-1 and fix
to 0 the edges that a path containing its list cannot use. This module adds the steps after the anchors, each its own
option (all off by default):

- **A** `optimize_with_coverage_propagation`: anchor-and-propagate. *Items* are edge sets that lie entirely on one path
  of every considered solution (the pool lists that are not anchors, the edges of the must-cover set M = the trusted
  edges, the subpath constraints with full coverage, the mandatory edges of the partial ones with C4). With F = k - p
  free layers: an item compatible with no anchored layer is a new anchor (Rule 1; F = 0: k is infeasible); with F = 0,
  an item compatible with exactly one anchored layer joins its required set Req_j (Rule 2). At the fixpoint, layer j
  gets x[e, j] = 1 for e in Req_j and x[e, j] = 0 outside its cone (the edges compatible with Req_j). In
  MinFlowDecomp, the values of k proven infeasible are skipped without building the ILP.
- **B** `optimize_with_private_edge_bounds` (with all k layers anchored): an edge e of M with cand(e) = {j} is
  *private* to j. kFlowDecomp / MinFlowDecomp: w_j = f(e) (fixed: the products of layer j become linear; two private
  edges with different flows prove k infeasible), the edges with flow < w_j are excluded from layer j, and a shared edge
  whose candidate layers all have fixed weights needs a subset of them summing to its flow (notes/19, md 2.6).
  kLeastAbsErrors / kMinPathError / kLeastSquares: per-layer lower bounds (weighted median, minimax midpoint, weighted
  mean), logged in `solve_statistics["propagation_lower_bound"]`; optional warm-start weights.
- **C1** `optimize_with_disaggregated_subpath_constraints`: x[e, i] >= r[i, j] for the edges of a fully covered
  constraint (instead of one aggregated row), and sum_i r[i, j] = 1.
- **C3** `optimize_with_subpath_witness_pruning`: r[i, j] = 0 when layer i cannot cover constraint j (its allowed
  edges cover less than the required part), r[i, j] = 1 when only layer i can.
- **C4** `optimize_with_partial_coverage_mandatory_edges`: for coverage < 1 (edges or length), an edge of the
  constraint that every sufficiently covering s-t path uses is mandatory: x[e, i] >= r[i, j].
- **C5** `optimize_with_witness_order_symmetry_breaking`: free layer i > p may witness item j only if free layer i - 1
  witnesses an earlier item (bin-packing order). Not combined with the lexicographic or weight order, nor with weights
  assigned to free layers.
- **Witnesses** `optimize_with_safety_items_as_witnesses` (notes/19 step 7, the owner's question): the items not in
  any Req at the fixpoint are imposed like subpath constraints (a witness per item among its candidate layers, C1-tight,
  C3-pruned) instead of being discarded.

"Considered solutions": every feasible solution (kFlowDecomp, kMinPathError: M = positive edges), or every solution
covering the trusted edges (kLeastAbsErrors / kLeastSquares: the user's trusted edges, T(U), full-coverage
constraints, cover_every_edge), after relabelling the layers. Everything runs on the model graph `G_model`.
"""

import time

from flowpaths.utils import safeselection
from flowpaths.utils.logging import logger

# Defaults of the options
optimize_with_coverage_propagation = False
optimize_with_private_edge_bounds = False
optimize_with_disaggregated_subpath_constraints = False
optimize_with_subpath_witness_pruning = False
optimize_with_partial_coverage_mandatory_edges = False
optimize_with_witness_order_symmetry_breaking = False
optimize_with_safety_items_as_witnesses = False
# With B in the error models: warm-start values for the weights of the anchored layers (a partial MIP start)
private_edge_bounds_warm_start = False
# MinFlowDecomp: with A (or B) on, check every k with the propagation (no ILP) before building the model
propagation_skip_infeasible_k = True
# B, md 2.6: subsets of at most this many candidate layers are enumerated
SUBSET_MAX_CANDIDATES = 12

OPTION_KEYS = {
    "optimize_with_coverage_propagation": "optimize_with_coverage_propagation",
    "optimize_with_private_edge_bounds": "optimize_with_private_edge_bounds",
    "optimize_with_disaggregated_subpath_constraints": "optimize_with_disaggregated_subpath_constraints",
    "optimize_with_subpath_witness_pruning": "optimize_with_subpath_witness_pruning",
    "optimize_with_partial_coverage_mandatory_edges": "optimize_with_partial_coverage_mandatory_edges",
    "optimize_with_witness_order_symmetry_breaking": "optimize_with_witness_order_symmetry_breaking",
    "optimize_with_safety_items_as_witnesses": "optimize_with_safety_items_as_witnesses",
    "private_edge_bounds_warm_start": "private_edge_bounds_warm_start",
    "propagation_skip_infeasible_k": "propagation_skip_infeasible_k",
}

# The kind of lower bound of B, by model class
ERROR_KINDS = {"kLeastAbsErrors": "abs", "kMinPathError": "minmax", "kLeastSquares": "squares"}


def init_options(model, optimization_options: dict):
    """Reads the options of this module into attributes of `model` (called by `AbstractPathModelDAG.__init__`)."""
    optimization_options = optimization_options or {}
    model.optimize_with_coverage_propagation = optimization_options.get(
        "optimize_with_coverage_propagation", optimize_with_coverage_propagation)
    model.optimize_with_private_edge_bounds = optimization_options.get(
        "optimize_with_private_edge_bounds", optimize_with_private_edge_bounds)
    model.optimize_with_disaggregated_subpath_constraints = optimization_options.get(
        "optimize_with_disaggregated_subpath_constraints", optimize_with_disaggregated_subpath_constraints)
    model.optimize_with_subpath_witness_pruning = optimization_options.get(
        "optimize_with_subpath_witness_pruning", optimize_with_subpath_witness_pruning)
    model.optimize_with_partial_coverage_mandatory_edges = optimization_options.get(
        "optimize_with_partial_coverage_mandatory_edges", optimize_with_partial_coverage_mandatory_edges)
    model.optimize_with_witness_order_symmetry_breaking = optimization_options.get(
        "optimize_with_witness_order_symmetry_breaking", optimize_with_witness_order_symmetry_breaking)
    model.optimize_with_safety_items_as_witnesses = optimization_options.get(
        "optimize_with_safety_items_as_witnesses", optimize_with_safety_items_as_witnesses)
    model.private_edge_bounds_warm_start = optimization_options.get(
        "private_edge_bounds_warm_start", private_edge_bounds_warm_start)
    model._propagation = None
    model.optimize_with_matching_propagation = optimization_options.get("optimize_with_matching_propagation", False)
    model.matching_propagation_max_cliques = optimization_options.get("matching_propagation_max_cliques", 20)
    model.matching_propagation_max_items = optimization_options.get("matching_propagation_max_items", 200)


def _any_on(model) -> bool:
    return bool(getattr(model, "optimize_with_coverage_propagation", False)
                or getattr(model, "optimize_with_private_edge_bounds", False)
                or _matching_supported(model))


# ---------------------------------------------------------------------------------------------------------- bitsets
class Reach:
    """Reachability bitsets of the edges of a DAG (see `safeselection.ListCompatibility`), with the comparable-edge
    mask of every edge (cached) and of every edge set."""

    def __init__(self, G):
        self.cp = safeselection.ListCompatibility(G, [])
        self.G = G
        self.edges = self.cp.edges
        self.edge_index = self.cp.edge_index
        self.m = self.cp.m
        self.full = (1 << self.m) - 1
        self._cmp = {}

    def bit(self, e) -> int:
        idx = self.edge_index.get(e)
        return 0 if idx is None else 1 << idx

    def mask(self, edges) -> int:
        mask = 0
        for e in edges:
            idx = self.edge_index.get(e)
            if idx is not None:
                mask |= 1 << idx
        return mask

    def comparable_edge(self, idx: int) -> int:
        c = self._cmp.get(idx)
        if c is None:
            u, v = self.edges[idx]
            comp = self.cp.component
            c = self.cp.R[comp[v]] | self.cp.B[comp[u]] | (1 << idx)
            self._cmp[idx] = c
        return c

    def comparable(self, mask: int) -> int:
        """The edges comparable with every edge of `mask` (the cone of a chain `mask`)."""
        comp = self.full
        for idx in _bits(mask):
            comp &= self.comparable_edge(idx)
        return comp

    def sorted_edges(self, mask: int) -> list:
        pos = self.cp.position
        edges = [self.edges[i] for i in _bits(mask)]
        edges.sort(key=lambda e: (pos[e[0]], pos[e[1]]))
        return edges


def _bits(x: int):
    while x:
        low = x & -x
        yield low.bit_length() - 1
        x ^= low


def _popcount(x: int) -> int:
    return x.bit_count()


# ---------------------------------------------------------------------------------------------------------- engine
class PropagationResult:
    def __init__(self):
        self.status = "applied"
        self.infeasible_reason = None
        self.req = []          # per anchored layer: bitmask of the required edges
        self.allowed = []      # per anchored layer: bitmask of the edges the layer may use
        self.p_initial = 0
        self.k = 0
        self.rule1 = 0
        self.rule2 = 0
        self.rounds = 0
        self.items = 0
        self.weights = {}      # B (exact models): {layer: fixed weight}
        self.exclusions = 0
        self.subset_ones = 0
        self.subset_zeros = 0
        self.private = {}      # {layer: [edge index]} (with F = 0)
        self.shared = 0
        self.pending = []      # item masks not in any Req at the fixpoint
        self.pending_cand = []
        self.matching_cliques = 0
        self.matching_deleted = 0
        self.matching_time = 0.0

    @property
    def p(self) -> int:
        return len(self.req)

    @property
    def infeasible(self) -> bool:
        return self.status == "infeasible"


def propagate(reach: Reach, anchors: list, items: list, k: int, M: int = 0, exact: dict = None,
              weight_tolerance: float = 0.0, private_bounds: bool = False, rules: bool = True,
              matching: bool = False, max_cliques: int = 20, max_items: int = 200) -> PropagationResult:
    """
    The fixpoint of Rule 1, Rule 2 (and, with `private_bounds` and `exact`, the weight deductions of B in the exact
    models) on the anchors (bitmasks, pairwise incompatible), the items (bitmasks) and k. `M`: the must-cover edges
    (bitmask); `exact`: {edge index: flow value} of the exact edges (kFlowDecomp). With `rules=False`, only the cones
    of the anchors are computed (for C3 / witnesses without A).
    """
    res = PropagationResult()
    res.k = k
    res.p_initial = len(anchors)
    if len(anchors) > k:
        res.status = "infeasible"
        res.infeasible_reason = f"{len(anchors)} pairwise-incompatible anchors > k = {k}"
        return res
    req = list(anchors)
    comp = [reach.comparable(a) for a in anchors]
    excl = [0] * len(anchors)

    def allowed(j):
        return comp[j] & ~excl[j]

    # items: drop those contained in an anchor (they lie on it), and the duplicates
    pending = []
    seen = set()
    for it in items:
        if it == 0 or it in seen:
            continue
        seen.add(it)
        if any(it & ~r == 0 for r in req):
            continue
        pending.append(it)
    res.items = len(pending)
    cand = [set(j for j in range(len(req)) if it & ~allowed(j) == 0) for it in pending]
    alive = [True] * len(pending)
    weights = {}

    def infeasible(reason):
        res.status = "infeasible"
        res.infeasible_reason = reason
        return res

    def recheck(j):
        a = allowed(j)
        for t, it in enumerate(pending):
            if alive[t] and j in cand[t] and it & ~a != 0:
                cand[t].discard(j)

    changed = True
    while changed:
        changed = False
        res.rounds += 1
        F = k - len(req)
        if rules:
            # Rule 1: the items compatible with no anchored layer
            empty = [t for t in range(len(pending)) if alive[t] and not cand[t]]
            if empty:
                if F == 0:
                    return infeasible(f"an item is compatible with none of the k = {k} anchored layers")
                # the item fixing the most variables (ones + zeros) becomes the next anchor
                best = max(empty, key=lambda t: (_popcount(pending[t]) + reach.m - _popcount(reach.comparable(pending[t])), -t))
                j = len(req)
                req.append(pending[best])
                comp.append(reach.comparable(pending[best]))
                excl.append(0)
                alive[best] = False
                res.rule1 += 1
                if req[j] & ~allowed(j) != 0:
                    return infeasible(f"the new anchor of layer {j} is not a chain")
                a = allowed(j)
                for t, it in enumerate(pending):
                    if alive[t] and it & ~a == 0:
                        cand[t].add(j)
                changed = True
                continue
            # Rule 2 (F = 0): the items compatible with exactly one anchored layer
            if F == 0:
                dirty = set()
                for t, it in enumerate(pending):
                    if not alive[t] or len(cand[t]) != 1:
                        continue
                    j = next(iter(cand[t]))
                    alive[t] = False
                    if it & ~req[j] != 0:
                        req[j] |= it
                        comp[j] &= reach.comparable(it)
                        if req[j] & ~allowed(j) != 0:
                            return infeasible(f"layer {j} must contain an edge it cannot use")
                        dirty.add(j)
                        res.rule2 += 1
                if dirty:
                    for j in dirty:
                        recheck(j)
                    changed = True
                    continue
        # Initial supported scope: all layers anchored, hence no relabelling of
        # free layers or implicit free-domain values is involved.
        if matching and len(req) == k and res.matching_cliques < max_cliques:
            from flowpaths.utils.matchingpropagation import clique_filter
            active = [t for t in range(len(pending)) if alive[t]]
            started = time.perf_counter()
            filtered, info = clique_filter(reach, [pending[t] for t in active], [cand[t] for t in active],
                                           max_cliques=max_cliques - res.matching_cliques, max_items=max_items)
            res.matching_time += time.perf_counter() - started
            res.matching_cliques += info['cliques']
            res.matching_deleted += info['deleted']
            if filtered is None:
                return infeasible("incompatible mandatory items have no matching to anchored layers")
            if info['deleted']:
                for t, domain in zip(active, filtered):
                    cand[t] = domain
                changed = True
                continue
        # B (exact models, F = 0): private edges fix the weights; capacity exclusions; subset sums
        if private_bounds and exact and len(req) == k:
            outcome = _private_edges_step(reach, req, comp, excl, M, exact, weights, weight_tolerance, res)
            if outcome == "infeasible":
                return res
            if outcome:
                for j in range(len(req)):
                    recheck(j)
                # the edges of M forced into a layer by the subset sums are items already (or in a list); the
                # recheck above updates the candidates, and Rule 2 runs again
                changed = True
                continue
    res.req = req
    res.allowed = [allowed(j) for j in range(len(req))]
    res.weights = weights
    res.pending = [pending[t] for t in range(len(pending)) if alive[t]]
    res.pending_cand = [set(cand[t]) for t in range(len(pending)) if alive[t]]
    # private and shared edges of M (with F = 0)
    if len(req) == k and M:
        for idx in _bits(M):
            layers = [j for j in range(k) if res.allowed[j] >> idx & 1]
            if len(layers) == 1:
                res.private.setdefault(layers[0], []).append(idx)
            elif len(layers) >= 2:
                res.shared += 1
    return res


def _private_edges_step(reach, req, comp, excl, M, exact, weights, tol, res):
    """One round of B for the exact models; returns "infeasible", True (something changed) or False."""
    k = len(req)
    allowed = [comp[j] & ~excl[j] for j in range(k)]
    changed = False
    # private edges -> weights
    cand_of = {}
    for idx in _bits(M):
        if idx not in exact:
            continue
        layers = [j for j in range(k) if allowed[j] >> idx & 1]
        if not layers:
            res.status = "infeasible"
            res.infeasible_reason = f"the edge {reach.edges[idx]} of M can be used by no layer"
            return "infeasible"
        cand_of[idx] = layers
        if len(layers) == 1:
            j = layers[0]
            f = exact[idx]
            if j in weights:
                if abs(weights[j] - f) > tol:
                    res.status = "infeasible"
                    res.infeasible_reason = f"layer {j} has private edges with flows {weights[j]} and {f}"
                    return "infeasible"
            else:
                weights[j] = f
                changed = True
    # capacity exclusions: a layer of weight w cannot use an exact edge of flow < w
    for j, w in weights.items():
        if w <= tol:
            continue
        for idx, f in exact.items():
            if f < w - tol and allowed[j] >> idx & 1:
                if req[j] >> idx & 1:
                    res.status = "infeasible"
                    res.infeasible_reason = f"layer {j} of weight {w} must use an edge of flow {f}"
                    return "infeasible"
                excl[j] |= 1 << idx
                allowed[j] &= ~(1 << idx)
                res.exclusions += 1
                changed = True
    # subset sums (md 2.6): every candidate layer of a shared exact edge has a fixed weight
    for idx, layers in cand_of.items():
        layers = [j for j in layers if allowed[j] >> idx & 1]
        if len(layers) < 2 or len(layers) > SUBSET_MAX_CANDIDATES or any(j not in weights for j in layers):
            continue
        f = exact[idx]
        must = [j for j in layers if req[j] >> idx & 1]
        optional = [j for j in layers if not req[j] >> idx & 1]
        base = sum(weights[j] for j in must)
        in_all = set(optional)
        in_some = set()
        found = False
        for subset in range(1 << len(optional)):
            chosen = [optional[b] for b in range(len(optional)) if subset >> b & 1]
            if not must and not chosen:
                continue
            # (integer weights: tol = 0.5 and the sums are integers; float weights: the errors add up)
            slack = tol if tol == 0.5 else tol * max(1, len(must) + len(chosen))
            if abs(base + sum(weights[j] for j in chosen) - f) <= slack:
                found = True
                in_all &= set(chosen)
                in_some |= set(chosen)
        if not found:
            res.status = "infeasible"
            res.infeasible_reason = f"no subset of the weights of the layers {layers} sums to the flow {f} of {reach.edges[idx]}"
            return "infeasible"
        for j in in_all:
            # layer j must use the edge (it is compatible with Req_j, since it is allowed)
            req[j] |= 1 << idx
            comp[j] &= reach.comparable_edge(idx)
            res.subset_ones += 1
            changed = True
        for j in optional:
            if j not in in_some:
                excl[j] |= 1 << idx
                allowed[j] &= ~(1 << idx)
                res.subset_zeros += 1
                changed = True
        for j in in_all:
            if req[j] & ~(comp[j] & ~excl[j]) != 0:
                res.status = "infeasible"
                res.infeasible_reason = f"layer {j} must contain an edge it cannot use"
                return "infeasible"
    return changed


# ---------------------------------------------------------------------------------------------------------- model glue
def _skip_reason(model):
    if model.is_solved():
        return "solved"
    if getattr(model, "given_weights", None) is not None:
        return "given weights"
    if getattr(model, "optimize_with_safety_as_subpath_constraints", False):
        return "optimize_with_safety_as_subpath_constraints"
    if getattr(model, "_given_weights_safety_certificate", None) is not None:
        return "R_agg certificate"
    import flowpaths.stdag as stdag
    if not isinstance(model.G_model, stdag.stDAG):
        return "not a DAG"
    return None


def _reach(model) -> Reach:
    r = getattr(model, "_propagation_reach", None)
    if r is None or r.G is not model.G_model:
        r = Reach(model.G_model)
        model._propagation_reach = r
    return r


def _is_full_coverage(model, j: int) -> bool:
    if j >= model.num_input_subpath_constraints:
        return True
    if model.subpath_constraints_coverage_length is None:
        return model.subpath_constraints_coverage >= 1
    return model.subpath_constraints_coverage_length >= 1


def _required_edges_of_constraint(model, j: int) -> list:
    """The model edges that a path covering constraint j uses: all its edges (with positive coefficient) with full
    coverage, its mandatory edges with C4, otherwise none. None for the input constraints that a solution may leave out
    (partially used constraints, flowpaths/utils/subpathused.py): they are not items."""
    if model._subpath_constraint_is_soft(j):
        return []
    terms, required = model._get_subpath_constraint_terms(j)
    if _is_full_coverage(model, j):
        return [e for (e, c) in terms if c > 0]
    if getattr(model, "optimize_with_partial_coverage_mandatory_edges", False):
        return mandatory_edges(model, j)
    return []


def mandatory_edges(model, j: int) -> list:
    """C4: the edges of constraint j used by every s-t path covering at least the required part of it (cached)."""
    cache = getattr(model, "_propagation_mandatory", None)
    if cache is None:
        cache = model._propagation_mandatory = {}
    if j in cache:
        return cache[j]
    terms, required = model._get_subpath_constraint_terms(j)
    weight = {}
    for (e, c) in terms:
        weight[e] = weight.get(e, 0) + c
    G = model.G_model
    if not weight:
        cache[j] = []
        return []
    order = getattr(G, "topological_order", None)
    if order is None:
        import networkx as nx
        order = list(nx.topological_sort(G))
    preds = getattr(model, "_propagation_preds", None)
    if preds is None:
        preds = model._propagation_preds = {v: list(G.predecessors(v)) for v in order}
    source, sink = G.source, G.sink
    eps = 1e-9 * max(1.0, required)
    NEG = float("-inf")

    def best_without(skip):
        # the largest coverage of an s-t path of G_model avoiding the edge `skip` (-inf if there is none)
        best = {source: 0.0}
        for v in order:
            if v == source:
                continue
            b = NEG
            for u in preds[v]:
                bu = best.get(u, NEG)
                if bu == NEG or (u, v) == skip:
                    continue
                val = bu + weight.get((u, v), 0)
                if val > b:
                    b = val
            best[v] = b
        return best.get(sink, NEG)

    result = [e for e in weight if weight[e] > 0 and best_without(e) < required - eps]
    cache[j] = result
    return result


def _items(model, reach: Reach, anchors_masks: list) -> list:
    """The items (bitmasks): the pool lists, the edges of M not in any list, the full-coverage subpath constraints and
    (C4) the mandatory edges of the partial ones; without the duplicates and the items contained in another one."""
    lists = [reach.mask(lst) for lst in (getattr(model, "safe_lists", None) or [])]
    for j in range(len(model.subpath_constraints)):
        edges = _required_edges_of_constraint(model, j)
        if edges:
            lists.append(reach.mask(edges))
    lists = [x for x in set(lists) if x]
    # dominance: larger first
    lists.sort(key=lambda x: (-_popcount(x), x))
    kept = []
    for x in lists:
        if any(x & ~y == 0 for y in kept):
            continue
        kept.append(x)
    union = 0
    for x in kept:
        union |= x
    for a in anchors_masks:
        union |= a
    M = reach.mask(getattr(model, "_trusted_edges_for_safety_model", None) or [])
    singles = [1 << idx for idx in _bits(M & ~union)]
    return kept + singles


def _must_cover_mask(model, reach) -> int:
    return reach.mask(getattr(model, "_trusted_edges_for_safety_model", None) or [])


def _exact_by_index(model, reach):
    exact = model._model_exact_flows() if hasattr(model, "_model_exact_flows") else None
    if not exact:
        return None
    return {reach.edge_index[e]: v for e, v in exact.items() if e in reach.edge_index}


def _weight_tolerance(model, exact_idx) -> float:
    if getattr(model, "weight_type", float) is int and all(float(v).is_integer() for v in exact_idx.values()):
        return 0.5
    scale = max([1.0] + [abs(v) for v in exact_idx.values()])
    solver_tolerance = (getattr(model, "solver_options", None) or {}).get("tolerance", 1e-6)
    return max(1e-9 * scale, 10 * solver_tolerance)


def run(model, k: int = None, anchors: list = None, rules: bool = None) -> PropagationResult:
    """Runs the propagation on a model whose pool (`safe_lists`) and anchors (`paths_to_fix`) are known."""
    reach = _reach(model)
    k = model.k if k is None else k
    if anchors is None:
        anchors = list(getattr(model, "paths_to_fix", None) or [])
    anchors_masks = [reach.mask(a) for a in anchors]
    items = _items(model, reach, anchors_masks)
    M = _must_cover_mask(model, reach)
    exact = _exact_by_index(model, reach)
    private = bool(getattr(model, "optimize_with_private_edge_bounds", False)) and exact is not None
    if rules is None:
        rules = bool(getattr(model, "optimize_with_coverage_propagation", False)) or private or _matching_supported(model)
    tol = _weight_tolerance(model, exact) if exact else 0.0
    return propagate(reach, anchors_masks, items, k, M=M, exact=exact, weight_tolerance=tol,
                     private_bounds=private, rules=rules, matching=_matching_supported(model),
                     max_cliques=getattr(model, "matching_propagation_max_cliques", 20),
                     max_items=getattr(model, "matching_propagation_max_items", 200))


def _matching_supported(model):
    if not getattr(model, "optimize_with_matching_propagation", False):
        return False
    if getattr(model, "annotated_mode", False):
        return False
    # Narrow initial domain avoids relying on partial/zero-length coverage or
    # soft witness semantics, which are being audited independently.
    for j in range(len(model.subpath_constraints)):
        if model._subpath_constraint_is_soft(j) or not _is_full_coverage(model, j):
            return False
        terms, required = model._get_subpath_constraint_terms(j)
        if required <= 0 or any(c <= 0 for _, c in terms):
            return False
    return True


def apply(model):
    """
    Called by `AbstractPathModelDAG._apply_safety_optimizations()` after the anchors and their zeros are fixed: A, B,
    C3 and the witnesses (each if its option is on).
    """
    witnesses = getattr(model, "optimize_with_safety_items_as_witnesses", False)
    pruning = getattr(model, "optimize_with_subpath_witness_pruning", False)
    if not (_any_on(model) or witnesses or pruning):
        return
    stats = model.solve_statistics
    reason = _skip_reason(model)
    if reason is not None:
        stats["propagation_status"] = "skipped: " + reason
        if pruning and not model.is_solved():
            _prune_witnesses(model, None)
        return
    start = time.perf_counter()
    res = run(model, rules=_any_on(model))
    model._propagation = res
    stats["propagation_time"] = time.perf_counter() - start
    stats["propagation_k"] = model.k
    stats["propagation_anchors_initial"] = res.p_initial
    stats["propagation_items"] = res.items
    stats["matching_cliques"] = res.matching_cliques
    stats["matching_deleted"] = res.matching_deleted
    stats["matching_time"] = res.matching_time
    if _any_on(model):
        stats["propagation_status"] = res.status
        stats["propagation_rounds"] = res.rounds
    if res.infeasible:
        stats["propagation_infeasible_reason"] = res.infeasible_reason
        if _proves_infeasibility(model):
            _make_infeasible(model)
        else:
            # (error models: the items hold only for the solutions of cost <= U, which the heuristic of U attains;
            # nothing is fixed, see notes/21)
            stats["propagation_status"] = "infeasible (not applied)"
        return
    if _any_on(model):
        _apply_fixings(model, res)
        _record_private(model, res)
    if pruning:
        _prune_witnesses(model, res)
    if witnesses:
        _encode_item_witnesses(model, res)
    stats["propagation_time"] = time.perf_counter() - start


def _proves_infeasibility(model) -> bool:
    # kFlowDecomp: the items hold for every feasible solution
    return _exact_by_index(model, _reach(model)) is not None


def _make_infeasible(model):
    s = model.G_model.source
    v = next(iter(model.G_model.successors(s)))
    model.solver.add_constraint(model.edge_vars[(s, v, 0)] == 0, name="propagation_infeasible_0")
    model.solver.add_constraint(model.edge_vars[(s, v, 0)] == 1, name="propagation_infeasible_1")
    model.solve_statistics["propagation_proved_infeasible"] = 1
    model.solve_statistics["optimizations_applied"].add("optimize_with_coverage_propagation")


def _apply_fixings(model, res: PropagationResult):
    stats = model.solve_statistics
    reach = _reach(model)
    new_ones = new_zeros = 0
    for j in range(res.p):
        for idx in _bits(res.req[j]):
            u, v = reach.edges[idx]
            if (u, v, j) in model.edges_set_to_one:
                continue
            model.solver.add_constraint(model.edge_vars[(u, v, j)] == 1, name=f"prop1_u={u}_v={v}_i={j}")
            if (u, v, j) not in model.edges_set_to_zero:
                model.edges_set_to_one[(u, v, j)] = True
            new_ones += 1
        for idx in _bits(reach.full & ~res.allowed[j]):
            u, v = reach.edges[idx]
            if (u, v, j) in model.edges_set_to_zero:
                continue
            model.solver.add_constraint(model.edge_vars[(u, v, j)] == 0, name=f"prop0_u={u}_v={v}_i={j}")
            if (u, v, j) not in model.edges_set_to_one:
                model.edges_set_to_zero[(u, v, j)] = True
            new_zeros += 1
    # the anchored layers are 0..p-1: the code reading paths_to_fix (symmetry breaking, antichain weights, forced
    # weights, warm starts) sees the final required sets
    if res.p > 0:
        model.paths_to_fix = [reach.sorted_edges(res.req[j]) for j in range(res.p)]
    for j, w in res.weights.items():
        if j not in model._core_fixed_path_weights:
            model._core_fixed_path_weights[j] = w
    stats["propagation_anchors_final"] = res.p
    stats["propagation_rule1"] = res.rule1
    stats["propagation_rule2"] = res.rule2
    stats["propagation_new_ones"] = new_ones
    stats["propagation_new_zeros"] = new_zeros
    stats["edge_variables=1"] = stats.get("edge_variables=1", 0) + new_ones
    stats["edge_variables=0"] = stats.get("edge_variables=0", 0) + new_zeros
    if new_ones or new_zeros or res.rule1 or res.weights:
        stats["optimizations_applied"].add("optimize_with_coverage_propagation")
    if res.weights:
        stats["optimizations_applied"].add("optimize_with_private_edge_bounds")


def _record_private(model, res: PropagationResult):
    stats = model.solve_statistics
    stats["propagation_private_edges"] = sum(len(v) for v in res.private.values())
    stats["propagation_shared_edges"] = res.shared
    stats["propagation_fixed_weights"] = len(res.weights)
    stats["propagation_weight_exclusions"] = res.exclusions
    stats["propagation_subset_ones"] = res.subset_ones
    stats["propagation_subset_zeros"] = res.subset_zeros
    kind = ERROR_KINDS.get(type(model).__name__)
    if kind is None or not getattr(model, "optimize_with_private_edge_bounds", False) or res.p != model.k:
        return
    lb, starts = error_lower_bound(model, res, kind)
    stats["propagation_lower_bound"] = lb
    model._propagation_weight_starts = starts
    if lb > 0:
        stats["optimizations_applied"].add("optimize_with_private_edge_bounds")


# ---------------------------------------------------------------------------------------------------------- B, error models
def _error_terms(model, edge) -> list:
    """(flow value, error scaling) of the edges of self.G attached to the model edge with an error term."""
    if hasattr(model, "_get_error_terms_of_model_edge"):
        return list(model._get_error_terms_of_model_edge(edge))
    ignored = getattr(model, "edges_to_ignore", set())
    additional = set(getattr(model, "additional_edges", []) or [])
    scaling = getattr(model, "edge_error_scaling", {}) or {}
    return [(model.G.edges[e][model.flow_attr], scaling.get(e, 1))
            for e in model.contraction.get_terms(edge) if e not in ignored and e not in additional]


def _weighted_median(points: list) -> float:
    """argmin_w sum c |f - w| over the (f, c) points."""
    points = sorted(points)
    total = sum(c for _, c in points)
    acc = 0.0
    for f, c in points:
        acc += c
        if acc >= total / 2:
            return f
    return points[-1][0]


def error_lower_bound(model, res: PropagationResult, kind: str):
    """B for the error models (all k layers anchored): sum over the layers of the optimal error of their private edges
    alone (independent of the routing of the other layers), plus the constant error of the edges no layer can use.
    Returns (LB, {layer: start weight})."""
    reach = _reach(model)
    k = model.k
    lb = 0.0
    starts = {}
    phi = max(getattr(model, "path_length_factors", None) or [1.0])
    for j, idxs in res.private.items():
        points = []
        for idx in idxs:
            points += [(f, c) for (f, c) in _error_terms(model, reach.edges[idx]) if c > 0]
        if not points:
            continue
        if kind == "abs":
            w = _weighted_median(points)
            lb += sum(c * abs(f - w) for f, c in points)
        elif kind == "squares":
            total = sum(c for _, c in points)
            w = sum(c * f for f, c in points) / total
            lb += sum(c * (f - w) ** 2 for f, c in points)
        else:  # minmax (kMinPathError): min_w max c |f - w| = max over pairs of c_a c_b (f_b - f_a) / (c_a + c_b)
            best, w = 0.0, points[0][0]
            for a in range(len(points)):
                for b in range(len(points)):
                    fa, ca = points[a]
                    fb, cb = points[b]
                    if fb > fa:
                        val = ca * cb * (fb - fa) / (ca + cb)
                        if val > best:
                            best, w = val, (ca * fa + cb * fb) / (ca + cb)
            lb += best / phi
        starts[j] = w
    if kind in ("abs", "squares") and res.p == k:
        used = 0
        for a in res.allowed:
            used |= a
        for idx in _bits(reach.full & ~used):
            for f, c in _error_terms(model, reach.edges[idx]):
                lb += c * (abs(f) if kind == "abs" else f * f)
    return lb, starts


def before_solve(model):
    """Called by `solve()` before the solver runs: the warm-start weights of B (error models)."""
    if not getattr(model, "private_edge_bounds_warm_start", False):
        return
    starts = getattr(model, "_propagation_weight_starts", None)
    weights = getattr(model, "path_weights_vars", None)
    if not starts or not weights or getattr(model, "solver", None) is None:
        return
    values = {}
    for j, w in starts.items():
        if j in weights:
            if getattr(model, "weight_type", float) is int:
                w = round(w)
            values[weights[j]] = w
    model.solver.set_start_values(values)
    model.solve_statistics["propagation_warm_start_weights"] = len(values)


# ---------------------------------------------------------------------------------------------------------- C1, C4
def encode_subpath_constraints(model) -> bool:
    """
    Called at the beginning of `AbstractPathModelDAG._encode_subpath_constraints()`: with C1 or C4, encodes the subpath
    constraints here and returns True; otherwise returns False (the default encoding runs).
    """
    c1 = getattr(model, "optimize_with_disaggregated_subpath_constraints", False)
    c4 = getattr(model, "optimize_with_partial_coverage_mandatory_edges", False)
    if not (c1 or c4) or len(model.subpath_constraints) == 0:
        return False
    solver = model.solver
    model.subpaths_vars = solver.add_variables(model.subpath_indexes, name_prefix="r", lb=0, ub=1, var_type="binary")
    stats = model.solve_statistics
    n_disaggregated = n_mandatory = 0
    for j in range(len(model.subpath_constraints)):
        terms, required = model._get_subpath_constraint_terms(j)
        full = _is_full_coverage(model, j)
        for i in range(model.k):
            r = model.subpaths_vars[(i, j)]
            if c1 and full:
                for ((u, v), coefficient) in terms:
                    if coefficient > 0:
                        solver.add_constraint(model.edge_vars[(u, v, i)] >= r, name=f"7a1_i={i}_j={j}_u={u}_v={v}")
                n_disaggregated += 1 if i == 0 else 0
                continue
            solver.add_constraint(
                solver.quicksum(model.edge_vars[(u, v, i)] * coefficient for ((u, v), coefficient) in terms)
                >= required * r, name=f"7a_i={i}_j={j}")
            if c4 and not full:
                for (u, v) in mandatory_edges(model, j):
                    solver.add_constraint(model.edge_vars[(u, v, i)] >= r, name=f"7a4_i={i}_j={j}_u={u}_v={v}")
                    n_mandatory += 1 if i == 0 else 0
    # 7b (sum_i r[i, j] = 1 with C1, >= 1 otherwise), and with partially used constraints 7b' and 7d (see
    # AbstractPathModelDAG._encode_subpath_constraints_selection)
    model._encode_subpath_constraints_selection(exactly_one=bool(c1))
    if c1 and n_disaggregated:
        stats["optimizations_applied"].add("optimize_with_disaggregated_subpath_constraints")
    if c4 and n_mandatory:
        stats["optimizations_applied"].add("optimize_with_partial_coverage_mandatory_edges")
    stats["subpath_constraints_disaggregated"] = n_disaggregated
    stats["subpath_constraints_mandatory_edges"] = n_mandatory
    return True


# ---------------------------------------------------------------------------------------------------------- C3
def _layer_allowed(model, reach, res) -> list:
    """For every layer, the bitmask of the edges it may use (the propagation's, else the complement of its zeros)."""
    zeros = [0] * model.k
    for (u, v, i) in model.edges_set_to_zero:
        if i < model.k:
            zeros[i] |= reach.bit((u, v))
    return [reach.full & ~zeros[i] for i in range(model.k)]


def _prune_witnesses(model, res):
    """C3: r[i, j] = 0 if the allowed edges of layer i cover less than the required part of constraint j; r[i, j] = 1
    if only layer i can cover it."""
    if len(getattr(model, "subpaths_vars", {}) or {}) == 0:
        return
    reach = _reach(model)
    allowed = _layer_allowed(model, reach, res)
    zeros = ones = 0
    for j in range(len(model.subpath_constraints)):
        terms, required = model._get_subpath_constraint_terms(j)
        eps = 1e-9 * max(1.0, required)
        layers = []
        for i in range(model.k):
            covered = sum(c for (e, c) in terms if allowed[i] & reach.bit(e))
            if covered < required - eps:
                model.solver.add_constraint(model.subpaths_vars[(i, j)] == 0, name=f"c3_0_i={i}_j={j}")
                zeros += 1
            else:
                layers.append(i)
        # (an input constraint that may be left out, flowpaths/utils/subpathused.py, need not be covered at all)
        if len(layers) == 1 and not model._subpath_constraint_is_soft(j):
            model.solver.add_constraint(model.subpaths_vars[(layers[0], j)] == 1, name=f"c3_1_i={layers[0]}_j={j}")
            ones += 1
    stats = model.solve_statistics
    stats["subpath_witness_zeros"] = zeros
    stats["subpath_witness_ones"] = ones
    if zeros or ones:
        stats["optimizations_applied"].add("optimize_with_subpath_witness_pruning")


# ---------------------------------------------------------------------------------------------------------- witnesses
def _encode_item_witnesses(model, res: PropagationResult):
    """notes/19 step 7: the items not in any Req, imposed like subpath constraints on their candidate layers (the
    anchored layers allowing them, and all free layers): one witness per item (sum = 1), x[e, i] >= witness."""
    reach = _reach(model)
    solver = model.solver
    p = res.p
    free = list(range(p, model.k))
    witnesses = {}
    families = []
    n_items = n_rows = 0
    for t, item in enumerate(res.pending):
        layers = sorted(set(j for j in res.pending_cand[t] if j < p) | set(free))
        if not layers:
            continue
        edges = [reach.edges[idx] for idx in _bits(item)]
        if len(edges) == 1:
            (u, v) = edges[0]
            solver.add_constraint(solver.quicksum(model.edge_vars[(u, v, i)] for i in layers) >= 1, name=f"wcov_u={u}_v={v}")
            n_rows += 1
            continue
        vars_t = solver.add_variables([(i, t) for i in layers], name_prefix=f"rw{t}_", lb=0, ub=1, var_type="binary")
        for i in layers:
            for (u, v) in edges:
                solver.add_constraint(model.edge_vars[(u, v, i)] >= vars_t[(i, t)], name=f"w1_i={i}_t={t}_u={u}_v={v}")
                n_rows += 1
            witnesses[(i, t)] = vars_t[(i, t)]
        solver.add_constraint(solver.quicksum(vars_t[(i, t)] for i in layers) == 1, name=f"wsum_t={t}")
        families.append((t, layers, len(edges)))
        n_items += 1
    model._propagation_item_witnesses = (witnesses, families)
    stats = model.solve_statistics
    stats["item_witnesses"] = n_items
    stats["item_witness_rows"] = n_rows
    if n_items or n_rows:
        stats["optimizations_applied"].add("optimize_with_safety_items_as_witnesses")


# ---------------------------------------------------------------------------------------------------------- C5
def apply_witness_order(model):
    """
    C5, called at the end of `create_solver_and_paths()`: for the free layers p..k-1 and the witness families (the
    subpath constraints' r, and the item witnesses), ordered by number of candidate layers and then by length: free layer
    i > p may witness item j only if layer i - 1 witnesses an earlier item. Prefix sums S[i, j] keep it O(k q).
    """
    if not getattr(model, "optimize_with_witness_order_symmetry_breaking", False) or model.is_solved():
        return
    stats = model.solve_statistics
    p = min(len(getattr(model, "paths_to_fix", None) or []), model.k)
    reasons = []
    if getattr(model, "given_weights", None) is not None:
        reasons.append("given weights")
    if getattr(model, "optimize_with_symmetry_breaking_lexicographic_paths", False):
        reasons.append("lexicographic order")
    if model._uses_symmetry_breaking_weight_order():
        reasons.append("weight order")
    if getattr(model, "_cut_order", None) is not None:
        reasons.append("cut order")
    if any(j >= p for j in getattr(model, "_core_fixed_path_weights", {})):
        reasons.append("weights assigned to free layers")
    if reasons:
        stats["witness_order_status"] = "skipped: " + ", ".join(reasons)
        return
    free = list(range(p, model.k))
    if len(free) < 2:
        stats["witness_order_status"] = "skipped: fewer than 2 free layers"
        return
    # the families: (r variables by layer, number of candidate layers, length)
    families = []
    sub = getattr(model, "subpaths_vars", {}) or {}
    for j in range(len(model.subpath_constraints)):
        if (free[0], j) not in sub:
            continue
        terms, _ = model._get_subpath_constraint_terms(j)
        families.append(({i: sub[(i, j)] for i in range(model.k)}, model.k, len(terms)))
    witnesses, item_families = getattr(model, "_propagation_item_witnesses", ({}, []))
    for (t, layers, length) in item_families:
        families.append(({i: witnesses[(i, t)] for i in layers}, len(layers), length))
    if not families:
        stats["witness_order_status"] = "skipped: no witnesses"
        return
    families.sort(key=lambda fam: (fam[1], -fam[2]))
    solver = model.solver
    q = len(families)
    # S[i, j] = sum_{j' <= j} r[i, j'] for the free layers (continuous, in [0, q])
    prefix = solver.add_variables([(i, j) for i in free[:-1] for j in range(q)], name_prefix="wo_S", lb=0, ub=q,
                                  var_type="continuous")
    rows = 0
    for i in free[:-1]:
        for j, (vars_j, _, _) in enumerate(families):
            term = vars_j.get(i, 0)
            if j == 0:
                solver.add_constraint(prefix[(i, j)] == term, name=f"wo_S0_i={i}")
            else:
                solver.add_constraint(prefix[(i, j)] == prefix[(i, j - 1)] + term, name=f"wo_S_i={i}_j={j}")
            rows += 1
    for idx in range(1, len(free)):
        i, prev = free[idx], free[idx - 1]
        for j, (vars_j, _, _) in enumerate(families):
            if i not in vars_j:
                continue
            if j == 0:
                solver.add_constraint(vars_j[i] == 0, name=f"wo_i={i}_j=0")
            else:
                solver.add_constraint(vars_j[i] <= prefix[(prev, j - 1)], name=f"wo_i={i}_j={j}")
            rows += 1
    stats["witness_order_status"] = "applied"
    stats["witness_order_rows"] = rows
    stats["witness_order_families"] = q
    stats["optimizations_applied"].add("optimize_with_witness_order_symmetry_breaking")


# ---------------------------------------------------------------------------------------------------------- MinFlowDecomp
def mfd_k_is_infeasible(mfd, k: int) -> bool:
    """
    MinFlowDecomp, before building the kFlowDecomp model with k paths: the propagation (A, and B if on) on the pool of
    a kFlowDecomp model that builds no ILP (`safe_lists_pool_only`, cached across k). Returns True if it proves that no
    decomposition into k paths exists (then k is skipped). Statistics: `propagation_skipped_k`.
    """
    optimization_options = mfd.optimization_options
    if not (optimization_options.get("optimize_with_coverage_propagation", optimize_with_coverage_propagation)
            or optimization_options.get("optimize_with_private_edge_bounds", optimize_with_private_edge_bounds)
            or optimization_options.get("optimize_with_matching_propagation", False)
            or optimization_options.get("optimize_with_interval_precheck", False)):
        return False
    if not optimization_options.get("propagation_skip_infeasible_k", propagation_skip_infeasible_k):
        return False
    start = time.perf_counter()
    pool = getattr(mfd, "_propagation_pool_model", None)
    # k-dependent lists in the pool (k-cover safety, flowpaths/utils/safetyproducers.py) are safe only for the
    # solutions with the k of their model: the pool is then rebuilt for every k
    if pool is not None and pool is not False and getattr(pool, "_k_dependent_safe_lists", None) and pool.k != k:
        pool = None
    if pool is None:
        import copy
        pool_options = {**mfd._get_optimization_options_with_cache(), "optimize_with_greedy": False,
                        "safe_lists_pool_only": True}
        pool = mfd._new_kflowdecomp_model(k, pool_options, copy.deepcopy(mfd.solver_options))
        if pool.is_solved() or getattr(pool, "safe_lists", None) is None:
            mfd._propagation_pool_model = False
            return False
        if pool.paths_to_fix is None and not pool.optimize_with_safety_as_subpath_constraints:
            pool.paths_to_fix = pool._get_paths_to_fix_from_safe_lists() if pool.safe_lists else []
        mfd._propagation_pool_model = pool
    if pool is False or _skip_reason(pool) is not None:
        return False
    res = run(pool, k=k, anchors=pool.paths_to_fix or [])
    stats = mfd._bounds_statistics
    stats["propagation_precheck_time"] = stats.get("propagation_precheck_time", 0.0) + time.perf_counter() - start
    if res.infeasible:
        stats.setdefault("propagation_skipped_k", []).append(k)
        logger.info(f"{__name__}: the propagation proves k = {k} infeasible ({res.infeasible_reason}); skipping it")
        return True
    stats.setdefault("propagation_precheck", []).append(
        {"k": k, "anchors": res.p, "fixed_weights": len(res.weights), "rule1": res.rule1, "rule2": res.rule2})
    if optimization_options.get("optimize_with_interval_precheck", False):
        from .intervalpropagation import mfd_pool_precheck
        interval_start = time.perf_counter()
        interval = mfd_pool_precheck(pool, res, k)
        elapsed = time.perf_counter() - interval_start
        stats["interval_precheck_time"] = stats.get("interval_precheck_time", 0.0) + elapsed
        stats.setdefault("interval_precheck", []).append({
            "k": k, "status": "unsupported" if interval is None else
            ("infeasible" if interval.infeasible else "undecided"),
            "rounds": 0 if interval is None else interval.rounds, "seconds": elapsed})
        if interval is not None and interval.infeasible:
            stats.setdefault("interval_skipped_k", []).append(k)
            logger.info(f"{__name__}: integer intervals prove k = {k} infeasible ({interval.reason}); skipping it")
            return True
    return False

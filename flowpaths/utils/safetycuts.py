"""
Safety beyond fixing: **excess-flow cuts** and **weight-determining cuts**, implemented once for all models on DAGs
([`AbstractPathModelDAG`](abstract-path-model.md)) and, for the excess-flow cuts, on graphs with cycles
([`AbstractWalkModelDiGraph`](abstract-walk-model.md)). See `notes/11_beyond_fixing_safety.md` §1 and §2.

Both abstract classes inherit `SafetyCutsMixin`. A model gets the features by **declaring** what they need through
small hooks (all optional; a model that declares nothing is unchanged):

- `_exact_flow_edges()`: a dict `{edge of self.G: value}` of the edges whose explained flow (the sum of the weights of the
  paths/walks using the edge, counted with multiplicity) equals `value` in **every feasible solution** of the model.
  Example: in `kFlowDecomp`, all edges not in `edges_to_ignore`.
- `_path_weight_terms()`: a dict `{i: weight of path i}`, whose values are solver variables or numbers (given weights).
- `_edge_weight_product_vars()`: a dict `{(u, v, i): var}` of variables equal to `weight_i * edge_vars[(u, v, i)]` in
  every feasible solution (on edges of the model graph `self.G_model`). Optional; without it, the cuts use weaker
  linear bounds.
- `_path_weight_ub()`: an upper bound on every path weight (default `self.w_max`).
- `supports_symmetry_breaking_weight_order = True` (class attribute): the paths not fixed by the safety optimizations
  are interchangeable (needed only to *assign* the weights determined by a cut to specific paths).
- For the fixed weights to become linear, the model encodes its products `weight_i * edge_var` with
  `self._encode_path_weight_product(...)` instead of `SolverWrapper.add_binary_continuous_product_constraint(...)`.

The core calls `_apply_exact_cut_weights_fixings()` right after the safety optimizations (before the child class encodes
its constraints), and `_finalize_safety_cuts()` once, at the beginning of `solve()` (after the child class has created its
weight variables).

## 1. Excess-flow cuts (`optimize_with_safety_excess_cuts`)

Let $F$ be the exact edges with their values $f$. For a walk $P = (e_1, \\dots, e_\\ell)$ of the model graph whose first
edge is exact, and whose internal nodes $u_1, \\dots, u_{\\ell-1}$ (the heads of $e_1, \\dots, e_{\\ell-1}$) have all their
out-edges exact, define

$$\\mathrm{excess}(P) = f(e_1) - \\sum_{i=1}^{\\ell-1} \\sum_{e' \\in \\delta^+(u_i),\\ e' \\neq e_{i+1}} f(e').$$

With flow conservation this is the excess of Khan et al. (RECOMB 2022), $f(e_1) - \\sum_i (\\mathrm{out}(u_i) - f(e_{i+1}))$.

**Claim.** In every feasible solution (paths or walks $j$ with weights $w_j$), $\\sum_j w_j \\cdot \\mathrm{occ}_j(P) \\geq
\\mathrm{excess}(P)$, where $\\mathrm{occ}_j(P)$ is the number of occurrences of $P$ as consecutive edges of walk $j$ (in a
DAG, $\\mathrm{occ}_j(P) = [\\text{path } j \\supseteq P] \\in \\{0, 1\\}$).

**Proof.** Let $g_i = \\sum_j w_j \\cdot \\mathrm{occ}_j(e_1 \\dots e_i)$. Then $g_1 = f(e_1)$, since $e_1$ is exact. Every
occurrence of $e_1 \\dots e_i$ ends at the internal node $u_i \\neq t$, so the walk continues with an out-edge of $u_i$; if
this is not $e_{i+1}$, it is a traversal of some $e' \\neq e_{i+1}$, and different occurrences give different traversals
(they end at different positions of the walk). The weighted number of traversals of $e'$ is its explained flow, $f(e')$.
Thus $g_{i+1} \\geq g_i - \\sum_{e' \\neq e_{i+1}} f(e')$, and $g_\\ell \\geq \\mathrm{excess}(P)$. $\\square$

The proof uses only the exactness of $e_1$ and of the out-edges of the internal nodes: no flow conservation (so it holds
with ignored edges, whose explained flow is free: such edges are not in $F$, and walks are not extended through their
tails), no restriction on the other constraints (subpath constraints, bounds, ... only remove solutions). Additional starts
and ends are edges from the global source / to the global sink, which are never exact, so a walk is never extended
through a node with an additional end. With cycles, the argument is the (sound) direction of the flowtigs theorem
(Sena et al. 2024, `notes/papers/P19.md`) for $s$-$t$ walks, and it is also quantitative; walks are never extended
through $t$ (no back arc $t \\to s$ is used), so it is sound for $s$-$t$ walks. On the contracted model graph, every
solution uses an original edge exactly as many times as the model edge containing it, so a model edge is exact with
the value of any exact original edge that it contains, and the argument is the same.

**The cut.** For every such $P$ with excess > 0 (the maximal ones, enumerated by `excess_safe_walks()`), and every
layer $j$:
- if a model edge of $P$ is fixed to 0 in layer $j$ (by the safety optimizations), $\\mathrm{occ}_j(P) = 0$: the layer
  is dropped;
- in a DAG, if all edges of $P$ are fixed to 1 in layer $j$, then $w_j \\cdot \\mathrm{occ}_j(P) = w_j$;
- otherwise, a new variable $v_{P,j} \\geq 0$ with $v_{P,j} \\leq \\pi_{e,j}$ for the edges $e \\in P$ with an exact product
  variable $\\pi_{e,j} = w_j x_{e,j}$ (then $\\min_e \\pi_{e,j} = w_j \\min_e x_{e,j} \\geq w_j \\mathrm{occ}_j(P)$), or, without
  product variables, $v_{P,j} \\leq c_j x_{e,j}$ for given weights $c_j$, or $v_{P,j} \\leq W x_{e,j}$ ($W$ the weight bound),
  and in a DAG also $v_{P,j} \\leq w_j$.

and the cut is $\\sum_{\\text{fixed } j} w_j + \\sum_{\\text{free } j} v_{P,j} \\geq \\mathrm{excess}(P)$. Every feasible solution
extends to it (set $v_{P,j}$ to the minimum of its upper bounds, which is at least $w_j \\mathrm{occ}_j(P)$), so no solution
is cut off. If no layer is free (e.g. when $k$ = the number of fixed layers, all pairwise incompatible, and $P$ is inside a
fixed safe path), the cut is linear in the weights: $w_i \\geq \\mathrm{excess}(P)$ (the **linear special case**). With
`safety_excess_cuts_mode = "linear"`, only these cuts (no new variables) are added.

## 2. Weight-determining cuts (`optimize_with_exact_cut_weights`, DAGs only)

Let $C$ be a level cut of the model graph (`stDAG.get_level_cuts()`, the helper also used by MinGenSet's partition
constraints in `MinFlowDecomp`): every $s$-$t$ path crosses exactly one edge of $C$. Let $C^+$ be the exact edges of $C$ with
positive value.

**Claim 1.** If $|C^+| = k$, then in every feasible solution every path crosses exactly one edge of $C^+$, different
paths cross different edges, and the weight of the path crossing $c$ is $f(c)$. **Proof.** Every $c \\in C^+$ has explained
flow $f(c) > 0$, so some path of positive weight crosses it; a path crosses only one edge of $C$, so these are $k$ distinct
paths, i.e. all of them, and each is the only path crossing its edge: its weight is $f(c)$. $\\square$
(This holds also with ignored edges in $C$: no path crosses them.)

Then the core adds, for all layers $j$: $x_{c,j} = 0$ for $c \\in C \\setminus C^+$, $\\sum_j x_{c,j} = 1$ for $c \\in C^+$, and
$w_j = \\sum_{c \\in C^+} f(c) x_{c,j}$ (linear). Moreover, if every fixed layer $i$ (safe list $S_i$) is compatible with
exactly one edge $c_i \\in C^+$ (it cannot use the others, see the fixing to zero), and the free layers are interchangeable,
then the weights are **given**: layer $i$ gets $c_i$, and the free layers get the remaining edges of $C^+$ by increasing
value (consistent with `optimize_with_symmetry_breaking_weight_order`). Layer $j$ then contains $c_j$ (a new safe
edge: $x_{c_j,j} = 1$, and the edges incompatible with $c_j$ are fixed to 0), and $w_j = f(c_j)$ is a constant, so that
the products $w_j x_{e,j}$ become linear (`_encode_path_weight_product`). **Proof.** Given a feasible solution, the fixed
layers cross their unique compatible edges; permuting the free layers (which maps solutions to solutions of the same
cost) makes free layer $j$ cross $c_j$. The assignment is not done with `optimize_with_symmetry_breaking_lexicographic_paths`.

**Claim 2 (partition constraints, $|C^+| < k$).** For every layer $j$, $w_j \\leq \\sum_{c \\in C} u_c x_{c,j}$, where
$u_c = f(c)$ if $c$ is exact and $u_c = W$ otherwise; and, if all edges of $C$ have exact product variables,
$w_j = \\sum_{c \\in C} \\pi_{c,j}$. **Proof.** Path $j$ crosses exactly one $c \\in C$, and $w_j \\leq$ the explained flow of $c$.
This is the "every weight is assigned to exactly one edge of $C$, and the weights on an edge sum to its flow" of MinGenSet
(the second part is already a constraint of the flow models). These are added for at most `exact_cut_weights_max_cuts`
level cuts, those with the most positive exact edges.

**Maximum antichains (`optimize_with_antichain_weights`).** Claim 1 only uses that $C^+$ is an antichain of $k$
positive exact edges (no path contains two of them): it holds for every such antichain, and at $k$ = the width of the
positive exact edges for every maximum antichain (proof and the structure of all maximum antichains in
`flowpaths/utils/antichains.py`). `_apply_antichain_weights()` then calls `_apply_determined_weights()` with the candidate
maximum antichains (one meeting the fixed safe lists, the leftmost, the rightmost, the level cuts with $k$ positive
edges), fixes to 0 the edges compatible with no edge of the chosen antichain, and adds the pairing constraints
(`antichain_weights_pairing`). If no candidate assigns an antichain edge to every fixed layer, the weights may still
be assigned as values (`"given_values"`, `_antichain_value_assignment()`): a fixed layer containing an edge $e$ of some
maximum antichain has weight $f(e)$ (or the common value of its compatible antichain edges), and the free layers get the
remaining values in increasing order (valid by permuting the free layers, as above). If two maximum antichains have different values, $k$ = width is infeasible (MinFlowDecomp
then starts from width + 1).

With cycles, an $s$-$t$ walk can cross an $s$-$t$ cut several times, and no cut is crossed exactly once by every walk
unless its edges are outside the strongly connected components; this is not implemented for the walk models.
"""

import time

import networkx as nx

from . import antichains
from . import preprocessingcache
from .logging import logger

# Excess values at most this relative tolerance (times the largest exact value) are treated as 0
EXCESS_RELATIVE_TOLERANCE = 1e-9

# Defaults of the optimization options
optimize_with_safety_excess_cuts = False
safety_excess_cuts_mode = "general"
safety_excess_cuts_max_paths = 20000
optimize_with_exact_cut_weights = False
exact_cut_weights_max_cuts = 5
optimize_with_antichain_weights = False
antichain_weights_pairing = False

SAFETY_EXCESS_CUTS_MODES = ("general", "linear")


def excess_safe_walks(G, exact_flow: dict, max_walks: int = None, max_length: int = None,
                      tolerance: float = None, recurring: list = None) -> list:
    """
    Enumerates the maximal walks $P$ of `G` (an s-t graph: stDAG or stDiGraph) with $\\mathrm{excess}(P) > 0$, where the
    excess is computed from the exact edges `exact_flow` (dict edge -> value) as in the module documentation: the first
    edge of $P$ is exact, and every internal node of $P$ (never the global source or sink) has all its out-edges exact.

    A walk is maximal if it can be extended neither at the end nor at the beginning with positive excess. Walks with a
    single edge are not returned (their cut is the flow constraint of the edge). The enumeration stops after `max_walks`
    walks, and does not extend walks beyond `max_length` edges (both are needed only with cycles, or for huge graphs).
    Stopping early is sound: fewer cuts are added.

    Returns a list of pairs `(walk, excess)`, where `walk` is a tuple of edges.

    If `recurring` is a list, the *recurring cycles* are not expanded edge by edge (their length can be proportional to
    the flow values): when a walk $C$ that is a cycle (it ends where it starts) can be extended with its own first edge
    with positive excess, its forced continuation around $C$ is computed arithmetically (as in Lemma 13 of the Flowtigs
    paper, see `flowpaths/utils/flowtigs.py`), and the tuple `(C, r, p, excess)` is appended to `recurring`: the walk
    $C^r$ followed by the first `p` edges of $C$ ($r \\geq 1$, $0 \\leq p < |C|$) has positive excess and cannot be extended
    at the end. These walks are then not in the returned list. With `recurring=None` (the default), the enumeration is
    unchanged.
    """
    if len(exact_flow) == 0:
        return []
    scale = max(1.0, max(abs(value) for value in exact_flow.values()))
    if tolerance is None:
        tolerance = EXCESS_RELATIVE_TOLERANCE * scale
    if max_length is None:
        max_length = G.number_of_edges() + 1
    source, sink = G.source, G.sink

    # out_exact[u] = total value of the out-edges of u, if they are all exact (None otherwise)
    out_exact = dict()
    for u in G.nodes():
        if u == sink or u == source:
            out_exact[u] = None
            continue
        out_edges = list(G.out_edges(u))
        if len(out_edges) == 0 or not all(edge in exact_flow for edge in out_edges):
            out_exact[u] = None
        else:
            out_exact[u] = sum(exact_flow[edge] for edge in out_edges)

    def left_extendable(first_edge, excess) -> bool:
        a = first_edge[0]
        if out_exact.get(a) is None:
            return False
        for e0 in G.in_edges(a):
            if e0 in exact_flow and excess + exact_flow[e0] - out_exact[a] > tolerance:
                return True
        return False

    results = []
    seen = set()
    # Budget on the number of explored walks (the enumeration is output-sensitive, but a walk can have many extensions)
    max_steps = None if max_walks is None else 50 * max_walks
    steps = 0
    for e1 in G.edges():
        if e1 not in exact_flow or exact_flow[e1] <= tolerance:
            continue
        stack = [((e1,), exact_flow[e1])]
        while stack:
            walk, excess = stack.pop()
            steps += 1
            if max_steps is not None and steps > max_steps:
                return results
            u = walk[-1][1]
            extended = False
            if out_exact.get(u) is not None and len(walk) < max_length:
                for e in G.out_edges(u):
                    new_excess = excess - (out_exact[u] - exact_flow[e])
                    if new_excess > tolerance:
                        extended = True
                        if recurring is not None and e == walk[0]:
                            recurring.append(_recurring_cycle(walk, excess, out_exact, exact_flow, tolerance))
                            continue
                        stack.append((walk + (e,), new_excess))
            if extended or len(walk) < 2:
                continue
            if left_extendable(walk[0], excess):
                continue
            if walk not in seen:
                seen.add(walk)
                results.append((walk, excess))
                if max_walks is not None and len(results) >= max_walks:
                    return results
    return results


# With zero leakage per round, a recurring cycle is unbounded (then no s-t walk decomposition exists): it is reported
# with this many rounds
RECURRING_UNBOUNDED_ROUNDS = 2


def _recurring_cycle(cycle: tuple, excess: float, out_exact: dict, exact_flow: dict, tolerance: float) -> tuple:
    """
    The maximal continuation of the cycle `cycle` (a walk with positive excess `excess` that ends at the tail of its
    first edge) around itself: `(cycle, r, p, final excess)` (see `excess_safe_walks()`). Appending the edge `cycle[j]`
    lowers the excess by $\\lambda_j = \\mathrm{out}(\\mathrm{tail}(e_j)) - f(e_j) \\geq 0$ (all nodes of the cycle are
    internal, with exact out-edges); a whole round lowers it by $L = \\sum_j \\lambda_j$, so the number of full rounds is
    found by division, and the last (at most two) rounds edge by edge.
    """
    ell = len(cycle)
    lam = [out_exact[e[0]] - exact_flow[e] for e in cycle]
    L = sum(lam)
    if L <= tolerance:
        return (tuple(cycle), RECURRING_UNBOUNDED_ROUNDS, 0, excess)
    jump = max(0, int((excess - tolerance) // L) - 1)
    x = excess - jump * L
    steps = jump * ell
    j = 0
    while x - lam[j % ell] > tolerance:
        x -= lam[j % ell]
        steps += 1
        j += 1
    total = ell + steps
    return (tuple(cycle), total // ell, total % ell, x)


def exact_flows_on_model_graph(contraction, exact_flow: dict) -> dict:
    """
    Maps the exact edges of the original graph to the model graph (see `flowpaths/utils/contraction.py`): a model edge is
    exact with value $f(o)$ if it contains an exact original edge $o$ (every solution uses $o$ exactly as many times as the
    model edge). Model edges containing exact edges with different values are skipped (then the model is infeasible).
    """
    if contraction.is_identity:
        return dict(exact_flow)
    result = dict()
    for model_edge in contraction.graph.edges():
        values = set()
        for original_edge in contraction.get_unitig_edges(model_edge):
            if original_edge in exact_flow and contraction.get_model_edge(original_edge) is not None:
                values.add(exact_flow[original_edge])
        if len(values) == 1:
            result[model_edge] = values.pop()
    return result


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class SafetyCutsMixin:
    """
    The excess-flow cuts and the weight-determining cuts (see the module documentation), inherited by
    `AbstractPathModelDAG` and `AbstractWalkModelDiGraph`. The child classes only implement the hooks below.
    """

    # For the tests only: skip the assignment of the antichain edges to the layers, to exercise the assignment of values
    _antichain_force_value_assignment = False

    # ------------------------------------------------------------------ hooks implemented by the models
    def _exact_flow_edges(self):
        """`{edge of self.G: value}`: the edges whose explained flow equals `value` in every feasible solution, or `None`."""
        return None

    def _path_weight_terms(self):
        """`{i: weight of path i}` (solver variables, or numbers for given weights), or `None`."""
        return None

    def _edge_weight_product_vars(self) -> dict:
        """`{(u, v, i): var}` with `var == weight_i * edge_vars[(u, v, i)]` in every feasible solution (model graph edges)."""
        return {}

    def _path_weight_ub(self):
        """An upper bound on the path weights."""
        return getattr(self, "w_max", None)

    # ------------------------------------------------------------------ options
    def _init_safety_cuts_options(self, optimization_options: dict):
        optimization_options = optimization_options or {}
        self.optimize_with_safety_excess_cuts = optimization_options.get("optimize_with_safety_excess_cuts", optimize_with_safety_excess_cuts)
        self.safety_excess_cuts_mode = optimization_options.get("safety_excess_cuts_mode", safety_excess_cuts_mode)
        self.safety_excess_cuts_max_paths = optimization_options.get("safety_excess_cuts_max_paths", safety_excess_cuts_max_paths)
        self.optimize_with_exact_cut_weights = optimization_options.get("optimize_with_exact_cut_weights", optimize_with_exact_cut_weights)
        self.exact_cut_weights_max_cuts = optimization_options.get("exact_cut_weights_max_cuts", exact_cut_weights_max_cuts)
        self.optimize_with_antichain_weights = optimization_options.get("optimize_with_antichain_weights", optimize_with_antichain_weights)
        self.antichain_weights_pairing = optimization_options.get("antichain_weights_pairing", antichain_weights_pairing)
        if self.safety_excess_cuts_mode not in SAFETY_EXCESS_CUTS_MODES:
            logger.error(f"{__name__}: safety_excess_cuts_mode must be one of {SAFETY_EXCESS_CUTS_MODES}, not {self.safety_excess_cuts_mode!r}")
            raise ValueError(f"safety_excess_cuts_mode must be one of {SAFETY_EXCESS_CUTS_MODES}, not {self.safety_excess_cuts_mode!r}")
        # Set by _apply_exact_cut_weights_fixings(): {layer: fixed weight}, and the linear rows to add in _finalize_safety_cuts()
        self._core_fixed_path_weights = dict()
        self._exact_cut_weight_rows = []
        self._exact_cut_partition_cuts = []
        self._safety_cuts_finalized = False

    # ------------------------------------------------------------------ helpers
    def _safety_cuts_is_dag(self) -> bool:
        import flowpaths.stdag as stdag
        return isinstance(self.G_model, stdag.stDAG)

    def _model_exact_flows(self):
        """The exact edges of the model graph with their values (cached), or `None` if the model declares none."""
        if getattr(self, "_model_exact_flows_cache", None) is not None:
            return self._model_exact_flows_cache
        exact = self._exact_flow_edges()
        if not exact:
            return None
        self._model_exact_flows_cache = exact_flows_on_model_graph(self.contraction, exact)
        return self._model_exact_flows_cache

    def _fixed_layers(self) -> list:
        """The safe lists fixed to the first layers (paths_to_fix on DAGs, walks_to_fix with cycles)."""
        fixed = getattr(self, "paths_to_fix", None)
        if fixed is None:
            fixed = getattr(self, "walks_to_fix", None)
        return list(fixed or [])[: self.k]

    def _layer_zero_edges(self) -> list:
        """For every layer, the set of model edges that it cannot use (fixed to 0, or incompatible with its safe list)."""
        zeros = [set() for _ in range(self.k)]
        for (u, v, i) in self.edges_set_to_zero:
            zeros[i].add((u, v))
        # If the fixing to zero is disabled, the edges incompatible with the fixed safe lists are still implied (DAGs)
        if self._safety_cuts_is_dag() and not getattr(self, "optimize_with_safe_zero_edges", True):
            for i, path in enumerate(self._fixed_layers()):
                if path:
                    zeros[i] |= set(self._fixed_layer_zero_edges(i, path))
        return zeros

    def _fixed_layer_zero_edges(self, i: int, path) -> list:
        """The edges that no s-t path containing the safe list `path` (fixed to layer `i`) can use (DAGs; cached)."""
        return preprocessingcache.cached(
            self._preprocessing_cache, ("zero_edges", tuple(path), self._safety_cache_key()),
            lambda: self._get_edges_to_fix_to_zero(path), anchor=self.G)

    def _encode_path_weight_product(self, i: int, binary_var, weight_var, product_var, lb, ub, name: str, product_ub=None):
        """
        Encodes `product_var == weight_var * binary_var` for path `i`: if the weight of path `i` was fixed by the
        weight-determining cuts, this is the linear `product_var == weight * binary_var`; otherwise the product of
        `SolverWrapper.add_binary_continuous_product_constraint()`.
        """
        if i in self._core_fixed_path_weights:
            self.solver.add_constraint(product_var == self._core_fixed_path_weights[i] * binary_var, name=name + "_fixedw")
            return
        self.solver.add_binary_continuous_product_constraint(
            binary_var=binary_var, continuous_var=weight_var, product_var=product_var,
            lb=lb, ub=ub, name=name, product_ub=product_ub)

    # ------------------------------------------------------------------ §2: weight-determining cuts (before encoding)
    def _apply_exact_cut_weights_fixings(self):
        """
        Called by the core after the safety optimizations, before the child class encodes its constraints. Finds the
        level cuts (see the module documentation); if one has k positive exact edges, fixes the implied edge variables
        and (if possible) the path weights; otherwise records the partition constraints of at most
        `exact_cut_weights_max_cuts` cuts. The rows involving the weight variables are added in `_finalize_safety_cuts()`.
        """
        if not (self.optimize_with_exact_cut_weights or self.optimize_with_antichain_weights) or self.is_solved():
            return
        if not self._safety_cuts_is_dag() or self.given_weights is not None or getattr(self, "allow_empty_paths", False):
            return
        exact = self._model_exact_flows()
        if not exact:
            return
        start_time = time.perf_counter()
        stats = self.solve_statistics
        scale = max(1.0, max(abs(value) for value in exact.values()))
        tolerance = EXCESS_RELATIVE_TOLERANCE * scale

        # Antichain-determined weights (k = width), see flowpaths/utils/antichains.py
        if self.optimize_with_antichain_weights and self._apply_antichain_weights(exact, tolerance):
            stats["antichain_weights_time"] = time.perf_counter() - start_time
            return
        if not self.optimize_with_exact_cut_weights:
            return

        cuts = preprocessingcache.cached(
            self._preprocessing_cache, ("level_cuts", self.contraction.method), self.G_model.get_level_cuts, anchor=self.G)
        best = None
        candidates = []
        for cut in cuts:
            positive = [c for c in cut if c in exact and exact[c] > tolerance]
            if best is None or len(positive) > len(best[1]):
                best = (cut, positive)
            candidates.append((len(positive), cut, positive))
        stats["exact_cut_max_positive_edges"] = len(best[1]) if best is not None else 0
        if best is None or len(best[1]) == 0:
            return
        if len(best[1]) > self.k:
            # No k paths can explain more than k positive edges of a cut crossed once: the model is infeasible
            stats["exact_cut_weights"] = "infeasible"
            logger.debug(f"{__name__}: a level cut has {len(best[1])} > k = {self.k} positive exact edges")

        determined = [(cut, positive) for (n, cut, positive) in candidates if n == self.k]
        if len(determined) > 0:
            self._apply_determined_weights(determined, exact, tolerance)
        elif len(best[1]) <= self.k:
            # Partition constraints of the cuts with the most positive exact edges (distinct cuts)
            chosen, seen = [], set()
            for n, cut, positive in sorted(candidates, key=lambda item: -item[0]):
                key = frozenset(cut)
                if n < 2 or key in seen:
                    continue
                seen.add(key)
                chosen.append(cut)
                if len(chosen) >= self.exact_cut_weights_max_cuts:
                    break
            self._exact_cut_partition_cuts = chosen
            if chosen:
                stats["exact_cut_weights"] = "partition"
                stats["optimizations_applied"].add("optimize_with_exact_cut_weights")
        stats["exact_cut_weights_time"] = time.perf_counter() - start_time

    def _apply_determined_weights(self, determined: list, exact: dict, tolerance: float, antichain=None,
                                  allow_assignment: bool = True):
        """
        Claim 1 of the module documentation, for the first of the candidate cuts `determined` (a list of pairs
        `(cut, positive)`, where `positive` are $k$ positive exact edges, an antichain) for which every fixed layer is
        compatible with exactly one edge of `positive` (else the first one). With `antichain` (the
        `antichains.AntichainStructure` of the model graph), the candidates are maximum antichains (`cut == positive`),
        the edges compatible with no edge of the antichain are fixed to 0 in every layer, and, with
        `antichain_weights_pairing`, the pairing constraints of `flowpaths/utils/antichains.py` §4 are added; the
        statistics are then `antichain_weights*`, else `exact_cut_weights*`.
        """
        stats = self.solve_statistics
        key = "antichain_weights" if antichain is not None else "exact_cut_weights"
        option = "optimize_with_antichain_weights" if antichain is not None else "optimize_with_exact_cut_weights"
        prefix = "xac" if antichain is not None else "xcut"
        fixed_layers = self._fixed_layers()
        n_fixed = len(fixed_layers)
        interchangeable = allow_assignment and getattr(self, "supports_symmetry_breaking_weight_order", False) \
            and not getattr(self, "optimize_with_symmetry_breaking_lexicographic_paths", False)

        # Choose the cut for which the fixed layers are each compatible with a single positive edge, if any
        chosen, assignment, chosen_index = determined[0], None, 0
        for index, (cut, positive) in enumerate(determined):
            compat = []
            for i, path in enumerate(fixed_layers):
                zero = set(self._fixed_layer_zero_edges(i, path)) if path else set()
                compat.append([c for c in positive if c not in zero])
            if all(len(options) == 1 for options in compat) and len({options[0] for options in compat}) == n_fixed:
                chosen, chosen_index = (cut, positive), index
                if interchangeable and not (antichain is not None and self._antichain_force_value_assignment):
                    rest = sorted((c for c in positive if c not in {options[0] for options in compat}), key=lambda c: exact[c])
                    assignment = [options[0] for options in compat] + rest
                break

        cut, positive = chosen
        positive_set = set(positive)
        # No path crosses the other edges of the cut
        for (u, v) in cut:
            if (u, v) in positive_set:
                continue
            for j in range(self.k):
                self._fix_edge_var(u, v, j, 0, prefix + "0")
        incompatible = dict()
        if antichain is not None:
            # Every path contains an edge of the antichain: the edges compatible with none of them are not used
            for c in positive:
                incompatible[c] = self._get_edges_to_fix_to_zero([c])
            unused = set.intersection(*(set(edges) for edges in incompatible.values())) if incompatible else set()
            for (u, v) in unused:
                for j in range(self.k):
                    self._fix_edge_var(u, v, j, 0, prefix + "none")
            stats["antichain_weights_unused_edges"] = len(unused)
        value_weights = None
        if assignment is None and antichain is not None and interchangeable:
            # The weights of the fixed layers may still be known (from their edges in maximum antichains)
            value_weights = self._antichain_value_assignment(positive, exact, fixed_layers, antichain)
        if assignment is not None or value_weights is not None:
            if assignment is not None:
                for j, c in enumerate(assignment):
                    self._core_fixed_path_weights[j] = exact[c]
                    for d in positive:
                        self._fix_edge_var(d[0], d[1], j, 1 if d == c else 0, prefix)
                forced = {j: [c] for j, c in enumerate(assignment)}
            else:
                for j, weight in enumerate(value_weights):
                    self._core_fixed_path_weights[j] = weight
                forced = {j: [] for j in range(self.k)}
                # Every path contains exactly one edge of the antichain, of its weight
                for j in range(self.k):
                    self.solver.add_constraint(
                        self.solver.quicksum(self.edge_vars[(c[0], c[1], j)] for c in positive) == 1,
                        name=f"{prefix}_one_i={j}")
                self._apply_antichain_pairing_given(antichain, exact, set(), forced, edges=positive)
            if antichain is not None and self.antichain_weights_pairing:
                self._apply_antichain_pairing_given(antichain, exact, positive_set, forced)
            for j in range(self.k):
                # Layer j contains the edges forced[j]: the edges incompatible with them are fixed to 0 (as for a safe
                # list; the safe list of a fixed layer already did it for its own edges)
                if not forced[j] or (j < n_fixed and assignment is not None and len(forced[j]) == 1):
                    continue
                if assignment is not None and len(forced[j]) == 1 and forced[j][0] in incompatible:
                    zero_edges = incompatible[forced[j][0]]
                else:
                    edges = forced[j] + ([e for e in fixed_layers[j] if self.G_model.has_edge(*e)] if j < n_fixed else [])
                    edges = antichains.sort_along_path(self.G_model, edges)
                    if not antichains.is_chain(self.G_model, edges):
                        # The layer cannot contain all of them: the model is infeasible (fixed to 1 above)
                        continue
                    zero_edges = self._get_edges_to_fix_to_zero(edges)
                for (u, v) in zero_edges:
                    self._fix_edge_var(u, v, j, 0, prefix + "reach")
            stats[key] = "given" if assignment is not None else "given_values"
        else:
            for c in positive:
                self.solver.add_constraint(
                    self.solver.quicksum(self.edge_vars[(c[0], c[1], j)] for j in range(self.k)) == 1,
                    name=f"{prefix}_once_u={c[0]}_v={c[1]}")
            if antichain is not None:
                # Every path contains exactly one edge of the antichain
                for j in range(self.k):
                    self.solver.add_constraint(
                        self.solver.quicksum(self.edge_vars[(c[0], c[1], j)] for c in positive) == 1,
                        name=f"{prefix}_one_i={j}")
                if self.antichain_weights_pairing and allow_assignment:
                    self._apply_antichain_pairing_determined(antichain, exact, positive)
                if allow_assignment:
                    self._apply_antichain_known_fixed_weights(positive, exact, fixed_layers, antichain)
            # w_j = sum_c f(c) x_{c,j}, added in _finalize_safety_cuts()
            self._exact_cut_weight_rows = [(j, [(c, exact[c]) for c in positive]) for j in range(self.k)]
            stats[key] = "determined"
        stats[key + "_cut_size"] = len(cut)
        stats[key + "_candidate"] = chosen_index
        stats["optimizations_applied"].add(option)
        logger.debug(f"{__name__}: a {'maximum antichain' if antichain is not None else 'level cut'} with k = {self.k} "
                     f"positive exact edges determines the weights ({stats[key]})")

    # ------------------------------------------------------------------ antichain-determined weights (k = width)
    def _antichain_value_tolerance(self, scale: float) -> float:
        solver_tolerance = (getattr(self, "solver_options", None) or {}).get("tolerance", 1e-6)
        return max(EXCESS_RELATIVE_TOLERANCE * scale, 10 * solver_tolerance)

    def _get_antichain_structure(self, exact: dict, tolerance: float):
        scale = max(1.0, max(abs(value) for value in exact.values()))
        value_tolerance = self._antichain_value_tolerance(scale)
        return preprocessingcache.cached(
            self._preprocessing_cache, ("antichain_structure", self.contraction.method, value_tolerance),
            lambda: antichains.compute_antichain_structure(self.G_model, exact, tolerance, value_tolerance), anchor=self.G)

    def _apply_antichain_weights(self, exact: dict, tolerance: float) -> bool:
        """
        `optimize_with_antichain_weights` (see `flowpaths/utils/antichains.py`): if $k$ equals the width $w$ of the
        positive exact edges of the model graph, the weights are those of any maximum antichain; they are assigned to
        the layers (or only determined) by `_apply_determined_weights()` with the candidate antichains: one containing
        an edge of every fixed safe list (if any), the leftmost and the rightmost ones, and the level cuts with $k$
        positive exact edges. Returns `True` if it handled the model ($k \\ge w$ is needed; $k = w$ applies it), and
        `False` if $k > w$ (then the level cuts of `optimize_with_exact_cut_weights` may still apply).
        """
        stats = self.solve_statistics
        structure = self._get_antichain_structure(exact, tolerance)
        if structure is None:
            return False
        stats["antichain_width"] = structure.width
        stats["antichain_consistent"] = structure.consistent
        if structure.width > self.k:
            # k paths cannot explain the edges of an antichain with more than k edges: the model is infeasible
            stats["antichain_weights"] = "infeasible"
            return True
        if structure.width < self.k or structure.width == 0:
            return False
        value_tolerance = self._antichain_value_tolerance(max(1.0, max(abs(value) for value in exact.values())))

        candidates = []
        fixed_layers = self._fixed_layers()
        if fixed_layers:
            # A maximum antichain containing an edge of as many fixed safe lists as possible: weight M + (number of fixed
            # safe lists containing the edge), with M > the number of fixed layers (then it has maximum size)
            bonus = dict()
            for path in fixed_layers:
                for e in set(path):
                    if e in exact and exact[e] > tolerance:
                        bonus[e] = bonus.get(e, 0) + 1
            big = len(fixed_layers) + 1
            weights = {e: big + bonus.get(e, 0) for e in exact if exact[e] > tolerance}
            result = antichains.max_weight_antichain(self.G_model, exact, weights, tolerance)
            if result is not None and len(result[1]) == structure.width:
                candidates.append(result[1])
        candidates += [structure.leftmost, structure.rightmost]
        level_cuts = preprocessingcache.cached(
            self._preprocessing_cache, ("level_cuts", self.contraction.method), self.G_model.get_level_cuts, anchor=self.G)
        for cut in level_cuts:
            positive = [c for c in cut if c in exact and exact[c] > tolerance]
            if len(positive) == self.k:
                candidates.append(positive)
        unique, seen = [], set()
        for candidate in candidates:
            key = frozenset(candidate)
            if key not in seen:
                seen.add(key)
                unique.append((list(candidate), list(candidate)))
        stats["antichain_weights_candidates"] = len(unique)
        stats["antichain_edges"] = len(structure.antichain_edges)
        if not structure.consistent:
            # Two maximum antichains with different values (or a value on two incomparable edges): no solution with
            # k = w paths exists. The weights are only determined (valid rows), without assignment or pairing.
            self._apply_determined_weights(unique[:1], exact, tolerance, antichain=structure, allow_assignment=False)
            stats["antichain_weights"] = "infeasible"
            return True
        self._antichain_value_tolerance_used = value_tolerance
        self._apply_determined_weights(unique, exact, tolerance, antichain=structure)
        return True

    def _antichain_known_fixed_weight(self, i: int, path, positive: list, exact: dict, structure):
        """The weight of fixed layer `i` (safe list `path`) if it is known (see `_antichain_value_assignment()`), else `None`."""
        value_tolerance = self._antichain_value_tolerance_used
        values = [exact[e] for e in path if e in structure.antichain_edges]
        if not values:
            zero = set(self._fixed_layer_zero_edges(i, path)) if path else set()
            values = [exact[c] for c in positive if c not in zero]
        if not values or max(values) - min(values) > value_tolerance:
            return None
        return values[0]

    def _apply_antichain_known_fixed_weights(self, positive: list, exact: dict, fixed_layers: list, structure):
        """
        With determined (not assigned) weights: the fixed layers whose weight is known get it as a constant (linear
        products), and cannot use the edges of maximum antichains with another value. (Valid for each layer on its own,
        without any symmetry argument.)
        """
        value_tolerance = self._antichain_value_tolerance_used
        edges = sorted(set(structure.antichain_edges) | set(positive), key=str)
        num_known = 0
        for i, path in enumerate(fixed_layers):
            value = self._antichain_known_fixed_weight(i, path, positive, exact, structure)
            if value is None:
                continue
            num_known += 1
            self._core_fixed_path_weights[i] = value
            for e in edges:
                if abs(exact[e] - value) > value_tolerance:
                    self._fix_edge_var(e[0], e[1], i, 0, "xacknown0")
        self.solve_statistics["antichain_weights_known_layers"] = num_known

    def _antichain_value_assignment(self, positive: list, exact: dict, fixed_layers: list, structure):
        """
        The weights of the layers when they are known but the edges of the antichain `positive` cannot be assigned to
        the fixed layers: fixed layer $i$ (safe list $S_i$) has weight $f(e)$ for every edge $e \\in S_i$ lying in some
        maximum antichain (by the claim), or the common value of the edges of `positive` compatible with $S_i$; the
        free layers (interchangeable) get the remaining values in increasing order. Returns the list of the $k$ weights,
        or `None` if some fixed layer has no known weight (or the values do not fit, then the model is infeasible).
        """
        value_tolerance = self._antichain_value_tolerance_used
        known = []
        for i, path in enumerate(fixed_layers):
            value = self._antichain_known_fixed_weight(i, path, positive, exact, structure)
            if value is None:
                return None
            known.append(value)
        remaining = sorted(exact[c] for c in positive)
        for value in known:
            index = next((t for t, x in enumerate(remaining) if abs(x - value) <= value_tolerance), None)
            if index is None:
                return None
            remaining.pop(index)
        return known + remaining

    def _apply_antichain_pairing_given(self, structure, exact: dict, skip_edges: set, forced: dict, edges=None):
        """
        Pairing with assigned weights (see `flowpaths/utils/antichains.py` §4) for the edges `edges` (default: those in
        some maximum antichain) not in `skip_edges`; `forced[j]` gets the edges fixed to 1 in layer `j`.
        """
        value_tolerance = self._antichain_value_tolerance_used
        weights = self._core_fixed_path_weights
        num_fixings, num_rows, num_ones = 0, 0, 0
        antichain_edges = skip_edges
        for e in sorted(structure.antichain_edges if edges is None else edges, key=str):
            if e in antichain_edges:
                continue
            layers = [j for j in range(self.k) if abs(weights[j] - exact[e]) <= value_tolerance]
            if not layers:
                continue
            for j in range(self.k):
                if j not in layers:
                    self._fix_edge_var(e[0], e[1], j, 0, "xacpair0")
                    num_fixings += 1
            if len(layers) == 1:
                self._fix_edge_var(e[0], e[1], layers[0], 1, "xacpair1")
                forced[layers[0]].append(e)
                num_ones += 1
            else:
                self.solver.add_constraint(
                    self.solver.quicksum(self.edge_vars[(e[0], e[1], j)] for j in layers) == 1,
                    name=f"xacpair_u={e[0]}_v={e[1]}")
                num_rows += 1
        stats = self.solve_statistics
        stats["antichain_pairing_zero_fixings"] = stats.get("antichain_pairing_zero_fixings", 0) + num_fixings
        stats["antichain_pairing_one_fixings"] = stats.get("antichain_pairing_one_fixings", 0) + num_ones
        stats["antichain_pairing_rows"] = stats.get("antichain_pairing_rows", 0) + num_rows

    def _apply_antichain_pairing_determined(self, structure, exact: dict, antichain: list):
        """Pairing with determined (not assigned) weights (see `flowpaths/utils/antichains.py` §4)."""
        value_tolerance = self._antichain_value_tolerance_used
        antichain_set = set(antichain)
        num_rows = 0
        for e in sorted(structure.antichain_edges, key=str):
            if e in antichain_set:
                continue
            same = [a for a in antichain if abs(exact[a] - exact[e]) <= value_tolerance]
            self.solver.add_constraint(
                self.solver.quicksum(self.edge_vars[(e[0], e[1], j)] for j in range(self.k)) == 1,
                name=f"xacpair_once_u={e[0]}_v={e[1]}")
            num_rows += 1
            for j in range(self.k):
                self.solver.add_constraint(
                    self.edge_vars[(e[0], e[1], j)] <= self.solver.quicksum(self.edge_vars[(a[0], a[1], j)] for a in same),
                    name=f"xacpair_u={e[0]}_v={e[1]}_i={j}")
                num_rows += 1
        self.solve_statistics["antichain_pairing_rows"] = num_rows

    def _fix_edge_var(self, u, v, j: int, value: int, name: str):
        key = (u, v, j)
        if value == 0:
            if key in self.edges_set_to_zero:
                return
            self.solver.add_constraint(self.edge_vars[key] == 0, name=f"{name}_u={u}_v={v}_i={j}")
            if key not in self.edges_set_to_one:
                self.edges_set_to_zero[key] = True
        else:
            if key in self.edges_set_to_one:
                return
            self.solver.add_constraint(self.edge_vars[key] == 1, name=f"{name}_u={u}_v={v}_i={j}")
            if key not in self.edges_set_to_zero:
                self.edges_set_to_one[key] = True

    # ------------------------------------------------------------------ finalization (at the beginning of solve())
    def _finalize_safety_cuts(self):
        """Adds the rows that need the weight variables of the child class (once)."""
        if getattr(self, "_safety_cuts_finalized", True) or self.is_solved():
            return
        self._safety_cuts_finalized = True
        if getattr(self, "solver", None) is None:
            return
        weights = self._path_weight_terms()
        if weights is not None and len(weights) == self.k:
            self._finalize_exact_cut_weights(weights)
            if self.optimize_with_safety_excess_cuts:
                self._apply_safety_excess_cuts(weights)

    def _finalize_exact_cut_weights(self, weights: dict):
        for j, value in self._core_fixed_path_weights.items():
            if not _is_number(weights[j]):
                self.solver.add_constraint(weights[j] == value, name=f"xcut_w_i={j}")
        for j, terms in self._exact_cut_weight_rows:
            if not _is_number(weights[j]):
                self.solver.add_constraint(
                    weights[j] == self.solver.quicksum(value * self.edge_vars[(c[0], c[1], j)] for (c, value) in terms),
                    name=f"xcut_wsum_i={j}")
        if self._exact_cut_partition_cuts:
            exact = self._model_exact_flows()
            products = self._edge_weight_product_vars() or {}
            ub = self._path_weight_ub()
            for index, cut in enumerate(self._exact_cut_partition_cuts):
                for j in range(self.k):
                    if _is_number(weights[j]):
                        continue
                    if ub is not None:
                        self.solver.add_constraint(
                            weights[j] <= self.solver.quicksum(
                                (exact[c] if c in exact else ub) * self.edge_vars[(c[0], c[1], j)] for c in cut),
                            name=f"xcut_part_{index}_i={j}")
                    if all((c[0], c[1], j) in products for c in cut):
                        self.solver.add_constraint(
                            weights[j] == self.solver.quicksum(products[(c[0], c[1], j)] for c in cut),
                            name=f"xcut_partsum_{index}_i={j}")

    # ------------------------------------------------------------------ §1: excess-flow cuts
    def _get_excess_safe_walks(self, exact: dict) -> list:
        return list(preprocessingcache.cached(
            self._preprocessing_cache, ("excess_safe_walks", self.contraction.method, self.safety_excess_cuts_max_paths),
            lambda: excess_safe_walks(self.G_model, exact, max_walks=self.safety_excess_cuts_max_paths), anchor=self.G))

    def _apply_safety_excess_cuts(self, weights: dict):
        """Adds the excess-flow cuts (see the module documentation)."""
        exact = self._model_exact_flows()
        if not exact:
            return
        start_time = time.perf_counter()
        stats = self.solve_statistics
        is_dag = self._safety_cuts_is_dag()
        walks = self._get_excess_safe_walks(exact)
        products = self._edge_weight_product_vars() or {}
        weight_ub = self._path_weight_ub()
        zeros = self._layer_zero_edges()
        ones = [set() for _ in range(self.k)]
        for (u, v, i) in self.edges_set_to_one:
            ones[i].add((u, v))
        scale = max(1.0, max(abs(value) for value in exact.values()))
        slack = EXCESS_RELATIVE_TOLERANCE * scale
        linear_only = self.safety_excess_cuts_mode == "linear"

        num_cuts, num_linear, num_vars, num_rows = 0, 0, 0, 0
        pending = []
        for walk, excess in walks:
            walk_edges = set(walk)
            fixed_terms, free_layers = [], []
            for j in range(self.k):
                if walk_edges & zeros[j]:
                    continue
                if is_dag and walk_edges <= ones[j]:
                    fixed_terms.append(weights[j])
                    continue
                free_layers.append(j)
            if linear_only and free_layers:
                continue
            pending.append((walk, excess, fixed_terms, free_layers))

        index_list = [(p, j) for p, (_, _, _, free_layers) in enumerate(pending) for j in free_layers]
        v_vars = {}
        if index_list:
            min_value = {p: min(exact.get(e, weight_ub if weight_ub is not None else float("inf")) for e in walk)
                         for p, (walk, _, _, _) in enumerate(pending)}
            ubs = {(p, j): min_value[p] for (p, j) in index_list}
            ubs = {key: (value if value != float("inf") else 1e12) for key, value in ubs.items()}
            v_vars = self.solver.add_variables(index_list, name_prefix="excut", lb=0, ub=ubs, var_type="continuous")
            num_vars = len(index_list)

        for p, (walk, excess, fixed_terms, free_layers) in enumerate(pending):
            for j in free_layers:
                v = v_vars[(p, j)]
                bounded = False
                for (u, w) in walk:
                    if (u, w, j) in products:
                        self.solver.add_constraint(v <= products[(u, w, j)], name=f"excut_{p}_{j}_{u}_{w}")
                    elif _is_number(weights[j]):
                        self.solver.add_constraint(v <= weights[j] * self.edge_vars[(u, w, j)], name=f"excut_{p}_{j}_{u}_{w}")
                    elif weight_ub is not None:
                        self.solver.add_constraint(v <= weight_ub * self.edge_vars[(u, w, j)], name=f"excut_{p}_{j}_{u}_{w}")
                    else:
                        continue
                    bounded = True
                    num_rows += 1
                if is_dag and not _is_number(weights[j]):
                    self.solver.add_constraint(v <= weights[j], name=f"excut_{p}_{j}_w")
                    bounded = True
                    num_rows += 1
                if not bounded:
                    logger.error(f"{__name__}: excess cut variable without upper bound")
                    raise RuntimeError("excess cut variable without upper bound")
            lhs = [term for term in fixed_terms] + [v_vars[(p, j)] for j in free_layers]
            constant = sum(term for term in lhs if _is_number(term))
            variables = [term for term in lhs if not _is_number(term)]
            if len(variables) == 0:
                # Only given weights: the cut is a constant inequality (if it is violated, the model is infeasible
                # anyway, by the claim); nothing to add
                if constant < excess - slack - 1e-6 * scale:
                    logger.debug(f"{__name__}: an excess cut is violated by the given weights of the fixed layers")
                continue
            self.solver.add_constraint(
                self.solver.quicksum(variables) >= excess - slack - constant, name=f"excut_{p}")
            num_cuts += 1
            num_rows += 1
            if not free_layers:
                num_linear += 1

        stats["safety_excess_walks"] = len(walks)
        stats["safety_excess_cuts"] = num_cuts
        stats["safety_excess_cuts_linear"] = num_linear
        stats["safety_excess_cuts_vars"] = num_vars
        stats["safety_excess_cuts_rows"] = num_rows
        stats["safety_excess_cuts_time"] = time.perf_counter() - start_time
        if num_cuts > 0:
            stats["optimizations_applied"].add("optimize_with_safety_excess_cuts")
        logger.debug(f"{__name__}: added {num_cuts} excess-flow cuts ({num_linear} linear) from {len(walks)} walks")

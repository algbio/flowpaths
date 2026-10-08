"""
**Flowtigs**: flow-safe walks via the back arc, implemented once for all models with exact flows, on DAGs
([`AbstractPathModelDAG`](abstract-path-model.md)) and on graphs with cycles
([`AbstractWalkModelDiGraph`](abstract-walk-model.md)). See Sena et al., *Flowtigs: safety in flow decompositions for
assembly graphs* (bioRxiv 2023.11.17.567499), and `notes/papers/P19.md`.

Both abstract classes inherit `FlowtigsMixin`. A model gets the feature by declaring the hook `_exact_flow_edges()` of
`flowpaths/utils/safetycuts.py` (`{edge of self.G: value}`: the edges whose explained flow, the sum of the weights of the
paths or walks using the edge, counted with multiplicity, equals `value` in every feasible solution). Today this is
`kFlowDecomp` and `kFlowDecompCycles`, thus also `MinFlowDecomp` and `MinFlowDecompCycles`.

## Options
- `optimize_with_flow_safe_paths` (DAGs; `True` in `kFlowDecomp`): (a) below, i.e. the flow-safe paths of Khan et al.
  (RECOMB 2022), computed from the exact edges only.
- `optimize_with_flowtigs`: the back-arc construction, (a), (b) and (c) below, and the unique-layer propagation, on DAGs
  and on graphs with cycles.
- `flowtigs_max_walks`: the maximum number of walks enumerated by each of the two enumerations (stopping early is
  sound: fewer safe lists).

## The construction
Let $G$ be the $s$-$t$ graph of the model (`stDAG` or `stDiGraph`), with the helper edges $s \\to v$ ($v$ without
in-edges) and $v \\to t$ ($v$ without out-edges), and let every other edge $e$ be exact with value $f(e)$. Let
$d(v) = f_{out}(v) - f_{in}(v)$ over these edges. The back arc is added only if there are no additional starts or ends
(their helper-edge flows are unknown), every edge except the helper edges is exact, no node has both helper edges, and
$d(v) = 0$ at every node without a helper edge. Then:

**Lemma 1.** In every feasible solution, the explained flow of $(s, v)$ is $d(v)$, that of $(v, t)$ is $-d(v)$, and the
total weight is $F = \\sum_v d(v)^+$. *Proof.* Every walk visiting $v \\neq s, t$ enters and leaves it, so the explained
flow is conserved at $v$; if $(s, v)$ is the only helper edge at $v$, it carries $f_{out}(v) - f_{in}(v)$. Every walk
leaves $s$ exactly once ($s$ has no in-edges). $\\square$

Let $G' = G + (t, s)$ with $f'(t, s) = F$ and the helper flows of Lemma 1: $f'$ is a circulation. For every feasible
solution with walks $P_j$ of weight $w_j > 0$ (walks of weight 0 are dropped), the closed walks $D_j = P_j \\cdot (t, s)$
with weights $w_j$ form a decomposition of $(G', f')$ into closed walks: every $D_j$ uses the back arc once, so its
explained flow is $\\sum_j w_j = F$.

**Theorem (Sena et al. 2024, Theorem 1, the sound direction).** If a walk $W$ of $G'$ has $\\mathrm{excess}(W) =
f(e_1) - \\sum_{i=2}^{\\ell} (f_{out}(v_i) - f(e_i)) > 0$ (a *flowtig*), then every decomposition of $(G', f')$ into
closed walks has a closed walk $D$ such that $W$ is a subwalk of $D$ repeated (wrapping around it). The proof maps every
occurrence of $e_1$ in $D$ that does not continue as $W$ to the pair (the index $i$ where it deviates, the position of
the deviating arc in $D$); for a fixed $i$ two occurrences cannot deviate at the same position, so the flow of $e_1$ not
followed by $W$ is at most the leakage of $W$ (`notes/papers/P19.md`, point 1 of the check). It is the argument of
`safetycuts.excess_safe_walks()`, which needs neither conservation nor walks of any special shape. $\\square$

In $D_j$ repeated, consecutive back arcs enclose exactly one copy of $P_j$. Hence, for every maximal flowtig $W$:

- **(a)** if $W$ avoids the back arc, $W$ is a subwalk of the walk $P_j$ itself. These are the maximal walks of positive
  excess of $G$ (with $s$, $t$ never internal), enumerated by `excess_safe_walks()` from the exact edges (so (a) is also
  available without the back arc, e.g. with ignored edges). On DAGs they are the flow-safe paths of Khan et al.
- **(b)** if $W = A \\cdot (t, s) \\cdot B$ crosses the back arc once, then $A$ is a suffix and $B$ a prefix of the *same*
  walk $P_j$: the sequence "$B$, then $A$" is a safe list (fixed to one layer). If $A$ and $B$ share edges, then on DAGs
  they overlap (a suffix of $B$ is a prefix of $A$) and $P_j$ starts with their union; with cycles this case is skipped
  (the overlap is ambiguous). Flowtigs crossing the back arc twice or more contain a whole walk $P_j$, which is in (a).
- **(c)** if $W = C^r C'$ is a *recurring cycle* ($C$ a cycle of $G$, $C'$ a proper prefix of $C$), then $P_j$ contains
  $W$: it uses every edge of $C$ at least $r$ times ($r + 1$ for the edges of $C'$), a lower bound on the multiplicity
  variables of that layer. These walks are enumerated arithmetically (their length depends on the flow values), and
  the safe list is $C \\cdot C'$, with the full multiplicities added when it is fixed.

**Fixing (the core's safe lists).** The lists of (a), (b), (c) are pooled with the other safe lists (dominator sequences,
subpath or subset constraints extended to safe sequences, external safe paths) before the one antichain selection and
the fixing to zero. The selected lists $S_1, \\dots, S_n$ are pairwise incompatible (no $s$-$t$ walk contains two of
them). Given any solution, choose for every $i$ a walk $P_{j_i}$ containing the whole flowtig $W_i$ of $S_i$; the $j_i$
are distinct, and permuting the layers so that $j_i = i$ gives a solution with the same cost that satisfies the fixings
of $S_i$ in layer $i$, the fixing to zero of the edges that no walk containing $S_i$ uses, and the full multiplicities of
$W_i$ (c).

**Unique-layer propagation** (with `optimize_with_flowtigs`). In this permuted solution, a flowtig $W$ that has an edge
fixed to 0 in every layer except layer $i$ (a fixed layer) is contained in walk $i$. So its bounds ($x_{e,i} = 1$ on
DAGs, $x_{e,i} \\geq \\#W(e)$ with cycles) are added to layer $i$, then the edges incompatible with $W$ are fixed to 0 in
layer $i$, and this is repeated (at most `FLOWTIGS_PROPAGATION_ROUNDS` rounds). It applies only when every layer is
fixed, e.g. MinFlowDecomp at k = the number of fixed layers.

**Not complete with cycles.** Decompositions into closed walks may contain free cycles, which $s$-$t$ walk decompositions
cannot. In $s \\to a \\to b \\to a \\to t$ (flow 1), $W = (a, b)(b, a)(a, t)$ has excess 0, yet every $s$-$t$ walk
decomposition contains it. On DAGs, (a) is complete (the flow-safe paths of Khan et al.), but (b) is not: a closed-walk
decomposition of $G'$ may join two $s$-$t$ paths into one closed walk. With the two paths $a \to b$ and $c \to d$ (flow 1),
every $s$-$t$ decomposition has a path starting at $a$ and ending at $b$, but $(b, t)(t, s)(s, a)$ has excess 0 (the closed
walk $s\\,a\\,b\\,t\\,s\\,c\\,d\\,t\\,s$ avoids it). The exact test for "some path starts with $B$ and ends with $A$" is the
sequence excess of $B \\cdot A$ (`flowpaths/research/flowsafesequences.py`), of which the flowtig excess is a lower bound.
"""

import time
from collections import Counter

import networkx as nx

from . import preprocessingcache
from .logging import logger
from .safetycuts import excess_safe_walks, EXCESS_RELATIVE_TOLERANCE

# Defaults of the optimization options
optimize_with_flowtigs = False
flowtigs_max_walks = 20000

# Rounds of the unique-layer propagation
FLOWTIGS_PROPAGATION_ROUNDS = 3


def back_arc_flows(G, exact_flow: dict, tolerance: float = None):
    """
    The flows of the circulation $G + (t, s)$ (see the module documentation): returns `(flows, F, None)`, where `flows`
    maps every edge of `G` and the back arc `(G.sink, G.source)` to its flow and `F` is the total flow, or
    `(None, None, reason)` if the back arc is not added (the flows of the helper edges are unknown, or the flow is not
    conserved).
    """
    source, sink = G.source, G.sink
    if getattr(G, "additional_starts", None) or getattr(G, "additional_ends", None):
        return None, None, "additional starts or ends"
    helper = set(G.source_sink_edges)
    base_edges = [e for e in G.edges() if e not in helper]
    if any(e not in exact_flow for e in base_edges):
        return None, None, "some edges are not exact (ignored)"
    if len(base_edges) == 0:
        return None, None, "no edges"
    if tolerance is None:
        tolerance = EXCESS_RELATIVE_TOLERANCE * max(1.0, max(abs(exact_flow[e]) for e in base_edges))
    d = {v: 0.0 for v in G.nodes()}
    for (u, v) in base_edges:
        d[u] += exact_flow[(u, v)]
        d[v] -= exact_flow[(u, v)]
    flows = {e: exact_flow[e] for e in base_edges}
    for v in G.nodes():
        if v == source or v == sink:
            continue
        has_s, has_t = G.has_edge(source, v), G.has_edge(v, sink)
        if has_s and has_t:
            return None, None, "a node has both helper edges"
        if has_s:
            if d[v] < -tolerance:
                return None, None, "flow not conserved"
            flows[(source, v)] = max(d[v], 0)
        elif has_t:
            if -d[v] < -tolerance:
                return None, None, "flow not conserved"
            flows[(v, sink)] = max(-d[v], 0)
        elif abs(d[v]) > tolerance:
            return None, None, "flow not conserved"
    F = sum(flows[e] for e in G.out_edges(source))
    if abs(F - sum(flows[e] for e in G.in_edges(sink))) > tolerance:
        return None, None, "flow not conserved"
    flows[(sink, source)] = F
    return flows, F, None


def _circulation_graph(G) -> nx.DiGraph:
    """$G + (t, s)$, where the global source and sink are ordinary nodes (for `excess_safe_walks()`)."""
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes())
    H.add_edges_from(G.edges())
    H.add_edge(G.sink, G.source)
    H.source = None
    H.sink = None
    return H


def maximal_flowtigs(G, exact_flow: dict, back_arc: bool = True, max_walks: int = flowtigs_max_walks) -> dict:
    """
    The maximal flowtigs of the $s$-$t$ graph `G` (stDAG or stDiGraph) with the exact edges `exact_flow` (see the module
    documentation). Returns a dict with:

    - `"walks"`: (a), the maximal walks of positive excess avoiding the back arc, as pairs `(walk, excess)` (tuples of
      edges of `G`; recurring cycles excluded);
    - `"recurring"`: (c), tuples `(C, r, p, excess)`: the walk $C^r$ followed by the first `p` edges of $C$;
    - `"pairs"`: (b), tuples `(A, B, excess)` for the maximal flowtigs $A \\cdot (t, s) \\cdot B$ crossing the back arc
      once, with $A$ not starting at $s$ and $B$ not ending at $t$ (empty without the back arc);
    - `"back_arc"`: `None` if the back arc was used, otherwise the reason why not; `"F"`: the total flow.
    """
    result = {"walks": [], "recurring": [], "pairs": [], "back_arc": "not requested", "F": None}
    if not exact_flow:
        result["back_arc"] = "no exact edges"
        return result
    recurring = []
    result["walks"] = excess_safe_walks(G, exact_flow, max_walks=max_walks, recurring=recurring)
    # Rotations of the same recurring cycle are distinct flowtigs; keep them all (distinct walks)
    seen = set()
    for item in recurring:
        key = item[:3]
        if key not in seen:
            seen.add(key)
            result["recurring"].append(item)
    if not back_arc:
        return result
    flows, F, reason = back_arc_flows(G, exact_flow)
    result["back_arc"], result["F"] = reason, F
    if flows is None:
        return result
    source, sink = G.source, G.sink
    back = (sink, source)
    H = _circulation_graph(G)
    walks_H = excess_safe_walks(H, flows, max_walks=max_walks, recurring=[])
    pairs, seen = [], set()
    for walk, excess in walks_H:
        crossings = [i for i, e in enumerate(walk) if e == back]
        if len(crossings) != 1:
            continue
        i = crossings[0]
        A, B = walk[:i], walk[i + 1:]
        if len(A) == 0 or len(B) == 0 or A[0][0] == source or B[-1][1] == sink:
            continue
        if (A, B) not in seen:
            seen.add((A, B))
            pairs.append((A, B, excess))
    result["pairs"] = pairs
    return result


def pair_safe_list(A: tuple, B: tuple, source, sink, is_dag: bool):
    """
    The safe list of a back-arc flowtig $A \\cdot (t, s) \\cdot B$: some walk starts with $B$ and ends with $A$. Returns the
    edges of $B$ followed by those of $A$ (merged if they overlap, on DAGs), without the helper edges at the ends
    (implied by the first and last edges without additional starts or ends), or `None` if the overlap is ambiguous
    (graphs with cycles).
    """
    shared = set(A) & set(B)
    if not shared:
        sequence = list(B) + list(A)
    elif is_dag:
        # A suffix of B is a prefix of A (each edge appears at most once in a path)
        last = B[-1]
        if last not in A:
            return None
        pos = A.index(last)
        if pos + 1 > len(B) or tuple(B[len(B) - pos - 1:]) != tuple(A[:pos + 1]):
            return None
        sequence = list(B) + list(A[pos + 1:])
    else:
        return None
    if len(sequence) > 1 and sequence[0][0] == source:
        sequence = sequence[1:]
    if len(sequence) > 1 and sequence[-1][1] == sink:
        sequence = sequence[:-1]
    return sequence


def recurring_walk_counts(cycle: tuple, r: int, p: int) -> Counter:
    """The multiplicities of the edges in the walk $C^r$ followed by the first `p` edges of $C$."""
    counts = Counter()
    for j, e in enumerate(cycle):
        counts[e] += r + (1 if j < p else 0)
    return counts


class FlowtigsMixin:
    """
    The flowtigs (see the module documentation), inherited by `AbstractPathModelDAG` and `AbstractWalkModelDiGraph`.
    The models declare `_exact_flow_edges()` (see `flowpaths/utils/safetycuts.py`); the core calls
    `_flowtig_safe_lists()` when it pools the safe lists, and `_apply_flowtigs_propagation()` after the fixings.
    """

    def _init_flowtigs_options(self, optimization_options: dict):
        optimization_options = optimization_options or {}
        self.optimize_with_flowtigs = optimization_options.get("optimize_with_flowtigs", optimize_with_flowtigs)
        self.flowtigs_max_walks = optimization_options.get("flowtigs_max_walks", flowtigs_max_walks)

    def _flowtigs_plain_walks_enabled(self) -> bool:
        """Whether (a) is computed (the DAG class also computes it with `optimize_with_flow_safe_paths`)."""
        return bool(self.optimize_with_flowtigs)

    def _flowtigs_is_dag(self) -> bool:
        import flowpaths.stdag as stdag
        return isinstance(self.G, stdag.stDAG)

    def _flowtigs_model_data(self):
        """
        `(lists, full_counts, items)` on the model graph, or `None`: the safe lists of (a), (b), (c) for the pool;
        `{tuple(list): Counter}` with the full multiplicities of the recurring cycles; and the flowtigs as pairs
        `(Counter of model edges, list)` for the unique-layer propagation (only with `optimize_with_flowtigs`).
        The flowtigs are computed on `self.G` and mapped to the model graph (see `flowpaths/utils/contraction.py`).
        """
        plain = self._flowtigs_plain_walks_enabled()
        if not plain and not self.optimize_with_flowtigs:
            return None
        exact = self._exact_flow_edges()
        if not exact:
            return None
        signature = (len(exact), hash(frozenset(exact.items())))
        key = ("flowtigs", plain, bool(self.optimize_with_flowtigs), self.flowtigs_max_walks, self.contraction.method, signature)
        data, stats = preprocessingcache.cached(
            self._preprocessing_cache, key, lambda: self._compute_flowtigs_model_data(exact, plain), anchor=self.G)
        self.solve_statistics.update(stats)
        return data

    def _compute_flowtigs_model_data(self, exact: dict, plain: bool):
        start_time = time.perf_counter()
        is_dag = self._flowtigs_is_dag()
        full = bool(self.optimize_with_flowtigs)
        flowtigs = maximal_flowtigs(self.G, exact, back_arc=full, max_walks=self.flowtigs_max_walks)
        contraction = self.contraction

        def to_model(sequence):
            return list(contraction.map_edge_sequence(list(sequence)))

        def model_counts(counts: Counter) -> Counter:
            if contraction.is_identity:
                return Counter(counts)
            result = Counter()
            for e, m in counts.items():
                model_edge = contraction.get_model_edge(e)
                if model_edge is not None:
                    result[model_edge] = max(result[model_edge], m)
            return result

        lists, full_counts, items = [], {}, []
        for walk, _ in flowtigs["walks"]:
            model = to_model(walk)
            if len(model) > 0:
                lists.append(model)
                if full:
                    items.append((Counter(model), model))
        num_pairs = 0
        if full:
            for A, B, _ in flowtigs["pairs"]:
                sequence = pair_safe_list(A, B, self.G.source, self.G.sink, is_dag)
                if sequence is None:
                    continue
                model = to_model(sequence)
                if len(model) > 0:
                    lists.append(model)
                    items.append((Counter(model), model))
                    num_pairs += 1
            for (cycle, r, p, _) in flowtigs["recurring"]:
                truncated = to_model(list(cycle) + list(cycle[:p]))
                if len(truncated) == 0:
                    continue
                counts = model_counts(recurring_walk_counts(cycle, r, p))
                lists.append(truncated)
                previous = full_counts.get(tuple(truncated), Counter())
                full_counts[tuple(truncated)] = previous | counts
                items.append((counts, truncated))
        stats = {
            "flowtigs_walks": len(flowtigs["walks"]),
            "flowtigs_time": time.perf_counter() - start_time,
        }
        if not is_dag or full:
            stats["flowtigs_recurring"] = len(flowtigs["recurring"])
        if full:
            stats["flowtigs_back_arc"] = "used" if flowtigs["back_arc"] is None else "skipped: " + flowtigs["back_arc"]
            stats["flowtigs_pairs"] = len(flowtigs["pairs"])
            stats["flowtigs_pair_lists"] = num_pairs
        if is_dag and plain:
            stats["flow_safe_paths_time"] = stats["flowtigs_time"]
        return (lists, full_counts, items), stats

    def _flowtig_safe_lists(self) -> list:
        """The safe lists of (a), (b), (c) on the model graph, for the pool of safe lists."""
        data = self._flowtigs_model_data()
        if data is None:
            return []
        lists = data[0]
        if len(lists) > 0:
            if self._flowtigs_is_dag() and self._flowtigs_plain_walks_enabled():
                self.solve_statistics["optimizations_applied"].add("optimize_with_flow_safe_paths")
            if self.optimize_with_flowtigs:
                self.solve_statistics["optimizations_applied"].add("optimize_with_flowtigs")
        return [list(safe_list) for safe_list in lists]

    # ------------------------------------------------------------------ after the fixings
    def _flowtigs_fixed_layers(self) -> list:
        fixed = getattr(self, "paths_to_fix", None)
        if fixed is None:
            fixed = getattr(self, "walks_to_fix", None)
        return list(fixed or [])[: self.k]

    def _flowtigs_add_lower_bound(self, u, v, i: int, m: int, name: str) -> bool:
        """Adds `x_{uv,i} >= m` (`== 1` for edges outside the strongly connected components); returns whether it is new."""
        key = (u, v, i)
        if self._flowtigs_is_dag() or not self.G_model.is_scc_edge(u, v):
            if m != 1 or key in self.edges_set_to_one:
                return False
            self.solver.add_constraint(self.edge_vars[key] == 1, name=f"{name}_u={u}_v={v}_i={i}")
            self.edges_set_to_one[key] = True
            self.solve_statistics["edge_variables=1"] = self.solve_statistics.get("edge_variables=1", 0) + 1
            return True
        if not getattr(self, "optimize_with_safe_sequences_allow_geq_constraints", True):
            return False
        current = self._flowtigs_lower_bounds.get(key, 0)
        if m <= current:
            return False
        self.solver.add_constraint(self.edge_vars[key] >= m, name=f"{name}_u={u}_v={v}_i={i}_geq{m}")
        self._flowtigs_lower_bounds[key] = m
        self.solve_statistics["edge_variables>=1"] = self.solve_statistics.get("edge_variables>=1", 0) + 1
        return True

    def _flowtigs_zero_fixing_enabled(self) -> bool:
        if self._flowtigs_is_dag():
            return bool(getattr(self, "optimize_with_safe_zero_edges", True))
        return bool(getattr(self, "optimize_with_safe_sequences_fix_zero_edges", True))

    def _apply_flowtigs_propagation(self):
        """
        Called by the core after fixing the selected safe lists (and their edges to 0): adds the full multiplicities of the
        selected recurring cycles (c), and the unique-layer propagation (see the module documentation).
        """
        if not self.optimize_with_flowtigs or self.is_solved():
            return
        data = self._flowtigs_model_data()
        if data is None:
            return
        _, full_counts, items = data
        fixed = self._flowtigs_fixed_layers()
        n_fixed = min(len(fixed), self.k)
        if n_fixed == 0:
            return
        start_time = time.perf_counter()
        # Lower bounds already implied by the fixed lists
        self._flowtigs_lower_bounds = dict()
        for i, walk in enumerate(fixed[:n_fixed]):
            for e, m in Counter(walk).items():
                self._flowtigs_lower_bounds[(e[0], e[1], i)] = m
        new_bounds = 0
        # (c) The full multiplicities of the selected recurring cycles
        for i, walk in enumerate(fixed[:n_fixed]):
            counts = full_counts.get(tuple(walk))
            if counts is None:
                continue
            for (u, v), m in counts.items():
                new_bounds += self._flowtigs_add_lower_bound(u, v, i, m, "flowtig_rec")
        # Unique-layer propagation
        zeros = [set() for _ in range(self.k)]
        for (u, v, i) in self.edges_set_to_zero:
            zeros[i].add((u, v))
        fix_zero = self._flowtigs_zero_fixing_enabled()
        done, propagated, new_zeros = set(), 0, 0
        for _ in range(FLOWTIGS_PROPAGATION_ROUNDS):
            changed = False
            for index, (counts, sequence) in enumerate(items):
                if index in done:
                    continue
                candidates = [j for j in range(self.k) if not any(e in zeros[j] for e in counts)]
                if len(candidates) != 1 or candidates[0] >= n_fixed:
                    continue
                j = candidates[0]
                done.add(index)
                added = 0
                for (u, v), m in counts.items():
                    added += self._flowtigs_add_lower_bound(u, v, j, m, "flowtig_layer")
                new_bounds += added
                if added == 0:
                    continue
                propagated += 1
                if not fix_zero:
                    continue
                for (u, v) in self._get_edges_to_fix_to_zero(sequence):
                    if (u, v) in zeros[j] or (u, v, j) in self.edges_set_to_one:
                        continue
                    self.solver.add_constraint(self.edge_vars[(u, v, j)] == 0, name=f"flowtig_fix0_u={u}_v={v}_i={j}")
                    self.edges_set_to_zero[(u, v, j)] = True
                    zeros[j].add((u, v))
                    new_zeros += 1
                    changed = True
            if not changed:
                break
        stats = self.solve_statistics
        stats["flowtigs_propagated"] = propagated
        stats["flowtigs_new_bounds"] = new_bounds
        stats["flowtigs_new_zeros"] = new_zeros
        stats["edge_variables=0"] = stats.get("edge_variables=0", 0) + new_zeros
        stats["flowtigs_propagation_time"] = time.perf_counter() - start_time
        if new_bounds > 0:
            stats["optimizations_applied"].add("optimize_with_flowtigs")

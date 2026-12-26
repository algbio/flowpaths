r"""
Order rules on the path (walk) weights, the option `optimize_with_weight_order_rules` of the flow decomposition models:
`kFlowDecomp`, `kInexactFlowDecomp` and `kFlowDecompCycles` (and thus `MinFlowDecomp`, `MinInexactFlowDecomp` and
`MinFlowDecompCycles`). The text below is for paths in a DAG; the end tells what is different for walks.

The `k` paths $P_0, \dots, P_{k-1}$ (*layers*) of these models are interchangeable, until the safety optimizations fix the
pairwise-incompatible safe lists $L_0, \dots, L_{p-1}$ to the layers $0, \dots, p-1$ (the *anchored* layers). Two symmetries
are left: the *free* layers $p, \dots, k-1$ can be permuted, and a free path that also contains $L_i$ can be swapped with
the path of layer $i$. The rules remove both, by means of the weights $w$:

- `"anchor_heaviest"`: layer $i < p$ is the heaviest path containing $L_i$: if a free path $l$ contains $L_i$, then $w_l \leq w_i$;
- `"free_sorted"`: $w_p \geq w_{p+1} \geq \dots \geq w_{k-1}$;
- `"anchor_lowerbound"`: $w_i \geq E_i / (1 + k - p)$ (rounded up for integer weights) for $i < p$, where $E_i$ is a lower bound
  on the total weight of the paths containing $L_i$;
- `"positive_weights"`: $w_i \geq 1$ for all $i$, only for integer weights and only when it is known that no solution with
  $k - 1$ paths exists (the internal option `no_solution_with_fewer_paths`, set by the loops over $k$ of `MinFlowDecomp`,
  `MinInexactFlowDecomp` and `MinFlowDecompCycles`).

**The first three rules keep every solution, up to the order of the paths.** Take any solution of the model without the
fixing. Every $L_i$ is contained in some path (it is safe), and no path contains two of the lists (they are pairwise
incompatible). So the sets $I_i$ of the paths containing $L_i$ are non-empty and disjoint. Give the number $i$ to a heaviest
path of $I_i$, and the numbers $p, \dots, k-1$ to the other paths, by non-increasing weight. All other constraints, and the
objective, are symmetric in the layers, so this is a solution; it satisfies the fixing (all edges of a path containing
$L_i$ are in the corridor of $L_i$) and the first two rules. For the third one, $I_i$ has total weight at least $E_i$, and at
most $1 + (k - p)$ paths, since no other anchored path contains $L_i$; so its heaviest path has weight at least $E_i / (1 + k - p)$.

*The bound $E_i$.* (a) If all source-to-sink paths through an edge $e$ contain $L_i$, then $E_i$ is at least the (lower bound on
the) flow of $e$. (b) If $L_i = e_1, \dots, e_r$ is contiguous, a path through $e_1$ that does not contain $L_i$ leaves it at an internal
node by another edge $g$, so $E_i$ is at least the flow of $e_1$ minus the (upper bounds on the) flows of all these edges $g$.
Only edges whose flow is constrained are used (not the ignored edges, nor the edges of the global source and sink).

**The fourth rule keeps every solution if no solution with $k - 1$ paths exists.** If $w_i = 0$, then deleting $P_i$ does not
change the explained flows, and every subpath constraint keeps its witness if the witnesses have weight at least 1; and
$k - 1 \geq 1$ if some flow is positive. So a solution with $k - 1$ paths would exist.

**What the rules do not keep**: a solution with a given assignment of its paths to the layers. Code that adds constraints
treating the layers differently (e.g. "path 0 avoids the edge e") must pass `optimize_with_weight_order_rules=False`. Rows
that are the same for every layer are compatible with the rules.

*Encoding.* $D_i \subseteq L_i$ is a small set of edges such that every path through $D_i$ contains $L_i$ (usually one edge). No big
constants are used: with the products $\pi_{e,l} = w_l x_{e,l}$ of the model,
$\sum_{e \in D_i} \pi_{e,l} - (|D_i| - 1) w_l \leq w_i$ (if $l$ contains $L_i$, the left side is $w_l$; otherwise at most $|D_i| - 1$ products are
non-zero, so it is at most 0). (With a big-M form, HiGHS 1.16.1 reported a feasible model infeasible.)
With CP-SAT and $|D_i| = 1$ (DAGs), the row $w_l \leq w_i$ is enforced by the literal $x_{e,l}$ instead.

**Walks (graphs with cycles).** A layer is the vector of the numbers of traversals $x_{e,l}$ of the edges by a walk (several walks
can have the same vector). An edge outside the strongly connected components (SCCs) is traversed at most once by a walk. Every
safe list is the list of the edges that all source-to-sink walks through some edge $c_i$ (its core) contain, in their order.
Say that layer $l$ contains $L_i$ if $x_{c_i,l} \geq 1$; this does not depend on the choice of the walk. Then the proofs above hold:

- every $L_i$ is contained in some layer (its core is a trusted edge: it has positive flow), and in no layer together with
  $L_j$: two lists are incompatible if an edge of one and an edge of the other are incomparable in the condensation, and then
  no walk contains both edges;
- a walk containing $L_i$ satisfies the fixing of layer $i$ ($x = 1$ on the edges of $L_i$ outside the SCCs, $x \geq 1$ on the others,
  $x = 0$ outside the corridor), and the bounds on the traversals are the same for all layers;
- let $e$ be an edge *outside the SCCs* such that all walks through $e$ contain the edges of $L_i$. Then a layer using $e$ uses
  $c_i$, so it contains $L_i$. Since $x_{e,l} \in \{0, 1\}$, the product $\pi_{e,l}$ is $w_l$ or 0, and $\pi_{e,l} \leq w_i$ encodes the first rule
  with $D_i = \{e\} \subseteq L_i$; and the walks through $e$ have total weight exactly the flow of $e$, which bounds $E_i$ from below.
  An edge inside an SCC gives neither: a walk can traverse it several times, so its product can exceed $w_l$, and its flow can
  exceed the total weight of its walks. If $L_i$ has no such edge $e$ with a product, its rows are left out; the numbering remains valid.
  The bound (b) is not needed: if $c_i$ is outside the SCCs, (a) with $e = c_i$ is the exact weight of the walks containing $L_i$;
- the bounds on the traversals do not depend on $k$, so deleting a walk of weight 0 gives a solution of the model with $k - 1$ walks.

The rules are off if the zero-fixings are used without the fixing of the lists (`optimize_with_max_safe_antichain_as_subset_constraints`),
since layer $i$ need not contain $L_i$ then.
"""

import time

import networkx as nx

from .logging import logger
from . import safeselection

RULES = ("anchor_heaviest", "free_sorted", "anchor_lowerbound", "positive_weights")
OPTION = "optimize_with_weight_order_rules"
# With float weights, the lower bounds on the weights are lowered by this value times max(1, bound): the flow values are
# conserved, and the solver satisfies the rows, only up to small errors
FLOAT_MARGIN = 1e-6


def check_options(optimization_options: dict, default=None) -> tuple:
    """The values `(option, rules)` of `optimize_with_weight_order_rules` and `weight_order_rules`; raises ValueError."""
    option = optimization_options.get("optimize_with_weight_order_rules", default)
    if not (option is None or option is True or option is False):
        logger.error(f"{__name__}: {OPTION} must be None, True or False, not {option!r}")
        raise ValueError(f"{OPTION} must be None, True or False, not {option!r}")
    rules = optimization_options.get("weight_order_rules", None)
    if rules is None:
        rules = RULES
    if isinstance(rules, str) or any(rule not in RULES for rule in rules):
        logger.error(f"{__name__}: weight_order_rules must be None or a list of rules among {RULES}, not {rules!r}")
        raise ValueError(f"weight_order_rules must be None or a list of rules among {RULES}, not {rules!r}")
    return option, frozenset(rules)


def _bits(x: int):
    while x:
        low = x & -x
        yield low.bit_length() - 1
        x ^= low


def _edges_through_dag(G, cp) -> list:
    """For every edge of the DAG `G` (in the order of `cp.edges`), the bitset of the edges on all source-to-sink paths through it."""
    order = sorted(G.nodes(), key=cp.position.get)
    index = cp.edge_index
    before, after = {}, {}
    for nodes, result, incident in ((order, before, G.in_edges), (reversed(order), after, G.out_edges)):
        for v in nodes:
            common = None
            for u, x in incident(v):
                mask = result[u if x == v else x] | 1 << index[(u, x)]
                common = mask if common is None else common & mask
            result[v] = common or 0
    return [before[u] | 1 << a | after[v] for a, (u, v) in enumerate(cp.edges)]


def _edges_through_digraph(G, cp) -> list:
    """The same for a graph with cycles, for the edges outside the SCCs (0 for the edges inside): the edges that dominate
    the edge from the source, and to the sink."""
    result = [0] * len(cp.edges)
    for root, reverse in ((G.source, False), (G.sink, True)):
        split = nx.DiGraph()  # every edge is subdivided by a node (its index, in a tuple)
        for a, (u, v) in enumerate(cp.edges):
            tail, head = (v, u) if reverse else (u, v)
            split.add_edge(("node", tail), ("edge", a))
            split.add_edge(("edge", a), ("node", head))
        idom = nx.immediate_dominators(split, ("node", root))
        dominating = {("node", root): 0}
        for start in idom:
            chain = []
            while start not in dominating:
                chain.append(start)
                start = idom[start]
            for x in reversed(chain):
                dominating[x] = dominating[idom[x]] | (1 << x[1] if x[0] == "edge" else 0)
        for a, (u, v) in enumerate(cp.edges):
            if not G.is_scc_edge(u, v):
                result[a] |= dominating.get(("edge", a), 0)
    return result


class _Anchors:
    """The safe lists fixed to the first layers, as bitsets over the edges of the model graph."""

    def __init__(self, G, lists: list):
        self.lists = lists
        self.cp = safeselection.ListCompatibility(G, lists)
        self.edges = self.cp.edges
        # through[a]: the edges contained in every source-to-sink path (walk) through the edge a (0 inside the SCCs)
        self.through = (_edges_through_dag if self.cp.is_dag else _edges_through_digraph)(G, self.cp)

    def pairwise_incompatible(self) -> bool:
        n = len(self.lists)
        return not any(self.cp.compatible(i, j) for i in range(n) for j in range(i + 1, n))

    def generators(self, i: int, allowed) -> list:
        """Edges of the list i for which `allowed` holds, such that every path through all of them contains the list (one
        edge if possible), or `None` if there are none."""
        mask = self.cp.mask[i]
        candidates = [a for a in _bits(mask) if self.through[a] and allowed(self.edges[a])]
        if not self.cp.is_dag:
            # (one edge: a larger set would not contain the core of the list)
            candidates = [a for a in candidates if mask & ~self.through[a] == 0]
        result, rest = [], mask
        while rest:
            best = max(candidates, key=lambda a: (self.through[a] & rest).bit_count(), default=None)
            if best is None or self.through[best] & rest == 0:
                return None
            result.append(self.edges[best])
            rest &= ~self.through[best]
        return result

    def weight_lowerbound(self, i: int, G, flow_bounds: dict):
        """The bound E_i of the module documentation; `flow_bounds[e] = (lb, ub)` for the edges with constrained flow."""
        mask = self.cp.mask[i]
        bound = max((flow_bounds[e][0] for a, e in enumerate(self.edges)
                     if e in flow_bounds and mask & ~self.through[a] == 0), default=0)
        path = self.lists[i]
        if self.cp.is_dag and path[0] in flow_bounds and self.cp.is_contiguous(i):
            leaving = [g for e in path[1:] for g in G.out_edges(e[0]) if g != tuple(e)]
            if all(g in flow_bounds for g in leaving):
                bound = max(bound, flow_bounds[path[0]][0] - sum(flow_bounds[g][1] for g in leaving))
        return bound


def _fixed_lists(model) -> tuple:
    """`(lists, reason)`: the safe lists fixed to the first layers, and `None` or why the rules do not apply."""
    if hasattr(model, "allow_empty_walks"):
        # AbstractWalkModelDiGraph
        if model.optimization_options.get("given_weights", None) is not None:
            return [], "off: given weights"
        if model.allow_empty_walks:
            return [], "off: empty walks"
        if model.optimize_with_max_safe_antichain_as_subset_constraints:
            return [], "off: safe lists as subset constraints"
        fixed = model.optimize_with_safe_sequences and not model.optimize_with_safety_as_subset_constraints
        lists = (getattr(model, "walks_to_fix", None) or []) if fixed else []
    else:
        # AbstractPathModelDAG
        if model.given_weights is not None:
            return [], "off: given weights"
        if model.allow_empty_paths:
            return [], "off: empty paths"
        lists = getattr(model, "paths_to_fix", None) or []
    lists = [[tuple(e) for e in safe_list] for safe_list in lists[:model.k]]
    return lists, "off: empty safe list" if any(len(safe_list) == 0 for safe_list in lists) else None


def apply(model, optimization_options: dict, flow_bounds: dict):
    """
    Adds the rules to `model` (a model with `path_weights_vars` and the products `_model_pi_vars`, already encoded,
    before `solve()`), as decided by its options (`None`: only with integer weights, and with the solvers in the attribute
    `weight_order_rules_default_solvers` of the class of the model).
    `flow_bounds[e] = (lb, ub)` for the edges e of the model graph such that every solution explains a flow between lb and
    ub on e (ub can be infinite); no entry for the other edges. The decision and the number of rows of every rule are in
    `solve_statistics["weight_order_rules"]`.
    """
    start = time.perf_counter()
    option, rules = check_options(optimization_options, type(model).optimize_with_weight_order_rules)
    model._weight_order_rules_applied = False
    is_int = model.weight_type is int
    reason = None
    if option is False:
        reason = f"off: {OPTION} = False"
    elif option is None and model.solver.external_solver not in type(model).weight_order_rules_default_solvers:
        reason = f"off: default with {model.solver.external_solver}"
    elif option is None and not is_int:
        reason = "off: weight_type is not int"
    anchored, anchors = [], None
    if reason is None:
        anchored, reason = _fixed_lists(model)
    if reason is None:
        anchors = _Anchors(model.G_model, anchored)
        if not anchors.pairwise_incompatible():
            reason = "off: compatible safe lists"
    stats = {"decision": "on" if reason is None else reason}
    model.solve_statistics["weight_order_rules"] = stats
    if reason is not None:
        return

    solver, w, k, p = model.solver, model.path_weights_vars, model.k, len(anchored)
    num_free = k - p
    lower = {}

    # The rules that do not apply here, with the reason
    off = {rule: "off: not in weight_order_rules" for rule in RULES if rule not in rules}
    if getattr(model, "optimize_with_symmetry_breaking_lexicographic_paths", False):
        # (it orders the free layers by their edges)
        off.setdefault("free_sorted", "off: lexicographic order")
    if is_int and any(not float(x).is_integer() for bounds in flow_bounds.values() for x in bounds if x != float("inf")):
        off.setdefault("anchor_lowerbound", "off: fractional flow values")
    positive_reason = _positive_weights_gate(model, optimization_options, flow_bounds)
    if positive_reason is not None:
        off.setdefault("positive_weights", positive_reason)
    stats.update(off)

    if "anchor_heaviest" not in off:
        stats["anchor_heaviest"] = _add_anchor_heaviest(model, anchors, stats)
    if "free_sorted" not in off:
        for i in range(p + 1, k):
            solver.add_constraint(w[i - 1] - w[i] >= 0, name=f"weight_order_free_i={i}")
        stats["free_sorted"] = max(0, num_free - 1)
    if "anchor_lowerbound" not in off:
        if is_int:
            flow_bounds = {e: tuple(x if x == float("inf") else int(x) for x in b) for e, b in flow_bounds.items()}
        for i in range(p):
            bound = anchors.weight_lowerbound(i, model.G_model, flow_bounds)
            if is_int:
                bound = -(-bound // (1 + num_free)) if bound > 0 else 0
            else:
                bound = bound / (1 + num_free)
                bound -= FLOAT_MARGIN * max(1, bound)
            if bound > 0:
                lower[i] = bound
        stats["anchor_lowerbound"] = len(lower)
    if "positive_weights" not in off:
        for i in range(k):
            lower[i] = max(1, lower.get(i, 0))
        stats["positive_weights"] = k
    for i, bound in lower.items():
        solver.add_constraint(w[i] >= bound, name=f"weight_order_lb_i={i}")

    model._weight_order_rules_applied = True
    if any(isinstance(stats.get(rule), int) and stats[rule] > 0 for rule in RULES):
        model.solve_statistics["optimizations_applied"].add(OPTION)
    stats["time"] = time.perf_counter() - start


def _positive_weights_gate(model, optimization_options: dict, flow_bounds: dict):
    """`None` if the rule `positive_weights` holds (see the module documentation), else the reason."""
    if not optimization_options.get("no_solution_with_fewer_paths", False):
        return "off: fewer paths not excluded"
    if model.weight_type is not int:
        return "off: weight_type is not int"
    if optimization_options.get("lowerbound_k", None) is not None:
        # a wrong bound of the user would then make the model infeasible
        return "off: lowerbound_k given"
    constraints, min_weight = ((model.num_input_subset_constraints, model._get_subset_constraints_min_weight)
                               if hasattr(model, "allow_empty_walks") else
                               (model.num_input_subpath_constraints, model._get_subpath_constraints_min_weight))
    if constraints > 0 and min_weight(int) < 1:
        return "off: constraints with minimum weight below 1"
    if not any(lb > 0 for lb, _ in flow_bounds.values()):
        return "off: no positive flow"
    return None


def _add_anchor_heaviest(model, anchors: _Anchors, stats: dict) -> int:
    """The rows of the rule `anchor_heaviest`; returns their number."""
    solver, w, pi = model.solver, model.path_weights_vars, model._model_pi_vars
    is_dag = anchors.cp.is_dag
    p, num_rows, skipped = len(anchors.lists), 0, 0
    if p == model.k:
        return 0
    for i in range(p):
        if solver.external_solver == "cpsat" and is_dag:
            # (enforced by the edge variable; it is faster than the row with the product)
            generators = anchors.generators(i, lambda e: True)
            if len(generators) == 1:
                for l in range(p, model.k):
                    solver.add_indicator_constraint(model._model_edge_vars[(*generators[0], l)], 1, w[i] - w[l] >= 0,
                                                    name=f"weight_order_anchor_i={i}_l={l}")
                    num_rows += 1
                continue
        # (only the edges with a product: not the ignored ones)
        generators = anchors.generators(i, lambda e: (*e, p) in pi)
        if generators is None:
            skipped += 1
            continue
        for l in range(p, model.k):
            products = solver.quicksum(pi[(*e, l)] for e in generators)
            if len(generators) > 1:
                products = products - (len(generators) - 1) * w[l]
            solver.add_constraint(products - w[i] <= 0, name=f"weight_order_anchor_i={i}_l={l}")
            num_rows += 1
    if skipped > 0:
        stats["anchor_heaviest_skipped_lists"] = skipped
    return num_rows

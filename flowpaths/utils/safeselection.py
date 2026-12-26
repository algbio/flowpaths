"""
Selection of the safe lists fixed to distinct layers (paths or walks) of the models (option `safe_lists_selection`).

The models fix a set of pairwise-incompatible safe lists to the layers 0, 1, ...: two lists are *compatible* if one
source-to-sink path (walk) contains both. Incompatible safe lists lie in different paths of every solution, and the
layers are interchangeable, so the fixing is sound for any set of pairwise-incompatible safe lists.

- By default (`"antichain"`), the lists are chosen via a maximum-weight edge antichain (Sena & Tomescu, SEA 2024, §3): every edge gets
  the length of the longest safe list through it, and the longest list through each antichain edge is fixed.
  `"largest_antichain"` (the older option `optimize_with_safety_from_largest_antichain`) maximizes the number of
  antichain edges first. These are heuristics for the best set of pairwise-incompatible lists.
- `"incompatible_count"`, `"incompatible_weight"` and `"incompatible_lex"` choose a set of pairwise-incompatible lists
  that is optimal for, respectively, the number of lists, the number of fixed variables (to 1, and to 0 when the
  fix-to-zero is on), and the number of lists and then the number of fixed variables.

Compatibility. In a DAG, two edges are *comparable* if one reaches the other (the head of one reaches the tail of
the other, or they are equal). A set of edges lies on one source-to-sink path iff its edges are pairwise comparable
(sort them topologically and join consecutive ones). So two lists are compatible iff all their edges are pairwise
comparable, and a set of pairwise-compatible lists lies on one path (their union is a chain). With cycles, the same
test is applied to the condensation: edges in one strongly connected component are comparable. This test is exact for
DAGs; for walks, incomparable edges cannot be on one walk, so the incompatibility is sound (a walk might still be
unable to contain two "compatible" lists, which only makes the selection weaker, never unsound).

Exact selection.

- If every list is a contiguous path of a DAG, compatibility is the comparability graph of a partial order (SEA 2024,
  Appendix B, Lemma 11: the dependency relation between safe paths is transitive), and a maximum-weight antichain of
  this order is found by a minimum flow (weighted Dilworth), in polynomial time.
- Otherwise (safe sequences, subpath constraints) transitivity fails, and the selection is a
  maximum-weight clique of the incompatibility graph, found by a branch and bound with a coloring bound (the color
  classes are sets of pairwise-compatible lists), started from the antichain selection and stopped at a time limit;
  the best set found is returned, so the result is never worse than the antichain selection.
- Before that, the lists whose edges are a subset of the edges of another list are removed: every list incompatible
  with the smaller one is incompatible with the larger one, which fixes at least as many variables (to 1, and to 0).

Lower bound. Any set of c pairwise-incompatible lists, each of which lies in some path of *every* feasible solution,
proves that every solution has at least c paths (used by MinFlowDecomp, `use_safe_lists_lowerbound`); with safe
sequences or subpath constraints, c can exceed the width.
"""

import time
import networkx as nx

import flowpaths.utils as utils

ANTICHAIN = "antichain"
LARGEST_ANTICHAIN = "largest_antichain"
INCOMPATIBLE_COUNT = "incompatible_count"
INCOMPATIBLE_WEIGHT = "incompatible_weight"
INCOMPATIBLE_LEX = "incompatible_lex"
SELECTION_METHODS = (ANTICHAIN, LARGEST_ANTICHAIN, INCOMPATIBLE_COUNT, INCOMPATIBLE_WEIGHT, INCOMPATIBLE_LEX)
EXACT_METHODS = (INCOMPATIBLE_COUNT, INCOMPATIBLE_WEIGHT, INCOMPATIBLE_LEX)

# The fraction of the time limit given to the branch and bound (the rest goes to the MIP, if needed)
BRANCH_AND_BOUND_TIME_FRACTION = 0.3

# Defaults of the options (class attributes of the models)
safe_lists_selection = ANTICHAIN
safe_lists_selection_time_limit = 5.0


def check_method(method: str) -> str:
    if method not in SELECTION_METHODS:
        raise ValueError(f"safe_lists_selection must be one of {SELECTION_METHODS}, not {method!r}")
    return method


def resolve_method(optimization_options: dict, model_default: str, model_name: str = "the model") -> tuple:
    """
    The selection method from the options, and the decision as a string (for `solve_statistics["safe_lists_selection"]`):
    `safe_lists_selection` if given; else `"largest_antichain"` if the older option
    `optimize_with_safety_from_largest_antichain` is True; else the default of the model, `model_default`.
    """
    method = optimization_options.get("safe_lists_selection", None)
    if method is not None:
        return check_method(method), f"given: {method}"
    if optimization_options.get("optimize_with_safety_from_largest_antichain", False):
        return LARGEST_ANTICHAIN, "given: largest_antichain (optimize_with_safety_from_largest_antichain)"
    return check_method(model_default), f"default of {model_name}: {model_default}"


def select_from_pool(G: nx.DiGraph, safe_lists: list, initial: list, method: str, with_zeros: bool,
                     time_limit: float = None, stats: dict = None, lengths: list = None) -> list:
    """
    The indices of the safe lists of `safe_lists` (lists of edges of `G`, the graph of the model, with its source and
    sink) to fix to distinct layers, chosen with the exact `method` (one of `EXACT_METHODS`, see `select`), started from
    the indices `initial` (the antichain selection; pairwise incompatible) and never worse than them. Empty lists fix
    nothing and are not chosen. `with_zeros`: whether the model fixes to 0 the edges outside the corridor of a list.
    `lengths[i]`: the length of list i (default: its number of edges; with the unitig contraction, its number of edges
    of the uncontracted graph), which breaks the ties.
    """
    nonempty = [i for i, safe_list in enumerate(safe_lists) if len(safe_list) > 0]
    local = {i: a for a, i in enumerate(nonempty)}
    lists = [safe_lists[i] for i in nonempty]
    cp = ListCompatibility(G, lists)
    list_lengths = [len(safe_list) for safe_list in lists] if lengths is None else [lengths[i] for i in nonempty]
    selected = select(cp, method, list_lengths, with_zeros,
                      [local[i] for i in initial if i in local], time_limit=time_limit, stats=stats)
    return [nonempty[a] for a in selected]


class ListCompatibility:
    """
    Bitset representation of the edges of a graph and of the safe lists on it.

    Every edge of `G` gets a bit. For every node x, `R[x]` is the set of edges whose tail is reachable from x, and
    `B[x]` the set of edges whose head reaches x (both reflexive; with cycles, on the condensation). Then the edges
    comparable with e = (u, v) are `R[v] | B[u] | {e}`, and list j is compatible with list i iff
    `mask[j] & ~comparable[i] == 0`, where `comparable[i]` is the intersection over the edges of list i.

    The corridor of a list (the edges that some path containing the list can use: those after its last node, before its
    first node, or between two consecutive edges) is the complement of the edges fixed to 0 in its layer by
    `_get_edges_to_fix_to_zero` of the models, so `zeros(i) = m - |corridor(i)|`.
    """

    def __init__(self, G: nx.DiGraph, lists: list, deadline: float = None):
        self.G = G
        self.edges = list(G.edges())
        self.edge_index = {e: i for i, e in enumerate(self.edges)}
        self.m = len(self.edges)
        if nx.is_directed_acyclic_graph(G):
            order = getattr(G, "topological_order", None) or list(nx.topological_sort(G))
            self.component = {v: v for v in G.nodes()}
            self.position = {v: p for p, v in enumerate(order)}
            succ = {v: list(G.successors(v)) for v in G.nodes()}
            pred = {v: list(G.predecessors(v)) for v in G.nodes()}
            self.is_dag = True
        else:
            C = nx.condensation(G)
            self.component = C.graph["mapping"]
            order = list(nx.topological_sort(C))
            component_position = {c: p for p, c in enumerate(order)}
            self.position = {v: component_position[c] for v, c in self.component.items()}
            succ = {c: list(C.successors(c)) for c in C.nodes()}
            pred = {c: list(C.predecessors(c)) for c in C.nodes()}
            self.is_dag = False
        out_bits = {c: 0 for c in order}
        in_bits = {c: 0 for c in order}
        for i, (u, v) in enumerate(self.edges):
            out_bits[self.component[u]] |= 1 << i
            in_bits[self.component[v]] |= 1 << i
        self.R = {}
        for c in reversed(order):
            mask = out_bits[c]
            for d in succ[c]:
                mask |= self.R[d]
            self.R[c] = mask
        self.B = {}
        for c in order:
            mask = in_bits[c]
            for d in pred[c]:
                mask |= self.B[d]
            self.B[c] = mask
        self.lists = lists
        self.mask = []
        self.comparable = []
        full = (1 << self.m) - 1
        for lst in lists:
            mask, comp = 0, full
            for (u, v) in lst:
                idx = self.edge_index.get((u, v))
                if idx is None:
                    continue
                mask |= 1 << idx
                comp &= self.R[self.component[v]] | self.B[self.component[u]] | (1 << idx)
            self.mask.append(mask)
            self.comparable.append(comp)

    def compatible(self, i: int, j: int) -> bool:
        return self.mask[j] & ~self.comparable[i] == 0

    def is_contiguous(self, i: int) -> bool:
        lst = self.lists[i]
        return all(a[1] == b[0] for a, b in zip(lst[:-1], lst[1:]))

    def corridor(self, i: int) -> int:
        lst = self.lists[i]
        if len(lst) == 0:
            return 0
        comp = self.component
        corridor = self.mask[i] | self.R[comp[lst[-1][1]]] | self.B[comp[lst[0][0]]]
        for a, b in zip(lst[:-1], lst[1:]):
            if a[1] != b[0] or not self.is_dag:
                corridor |= self.R[comp[a[1]]] & self.B[comp[b[0]]]
        return corridor

    def zeros(self, i: int) -> int:
        """The number of edges fixed to 0 in the layer of list i (see `_get_edges_to_fix_to_zero` of the models)."""
        return self.m - self.corridor(i).bit_count()

    def ones(self, i: int) -> int:
        """The number of distinct edges of list i (the variables fixed to 1 in its layer, on a DAG)."""
        return self.mask[i].bit_count()


def reduce_dominated(cp: ListCompatibility, weights: list, indices: list = None) -> tuple:
    """
    Removes the duplicates and the lists whose edge set is contained in the edge set of another list with at least the
    same weight. Returns `(kept, representative)`, where `representative[i]` is the kept list replacing list i.
    Replacing a list by its representative keeps a set pairwise incompatible (incompatibility is inherited by
    supersets of edges) and does not decrease the weight.
    """
    if indices is None:
        indices = list(range(len(cp.lists)))
    # larger lists first, so that a list is compared only with the kept lists that can contain it
    order = sorted(indices, key=lambda i: (-cp.mask[i].bit_count(), tuple(-x for x in weights[i]) if isinstance(weights[i], tuple) else -weights[i], i))
    kept = []
    representative = {}
    for i in order:
        rep = None
        if cp.mask[i] != 0:
            for j in kept:
                if cp.mask[i] & ~cp.mask[j] == 0 and _dominates(weights[j], weights[i]):
                    rep = j
                    break
        if rep is None:
            kept.append(i)
            representative[i] = i
        else:
            representative[i] = representative[rep]
    return kept, representative


def _dominates(a, b) -> bool:
    if isinstance(a, tuple):
        return all(x >= y for x, y in zip(a, b))
    return a >= b


def _incompatibility_adjacency(cp: ListCompatibility, nodes: list, deadline: float = None) -> list:
    """Adjacency bitsets (over positions in `nodes`) of the incompatibility graph."""
    n = len(nodes)
    adj = [0] * n
    for a in range(n):
        if deadline is not None and a % 64 == 0 and time.perf_counter() > deadline:
            raise TimeoutError
        i = nodes[a]
        comp_i = cp.comparable[i]
        for b in range(a + 1, n):
            if cp.mask[nodes[b]] & ~comp_i != 0:
                adj[a] |= 1 << b
                adj[b] |= 1 << a
    return adj


def _bits(x: int):
    while x:
        low = x & -x
        yield low.bit_length() - 1
        x ^= low


class _Timeout(Exception):
    pass


def max_weight_clique(adj: list, weights: list, initial: list = None, deadline: float = None) -> tuple:
    """
    Maximum-weight clique of the graph with adjacency bitsets `adj` and non-negative integer `weights`, by branch and
    bound with a greedy coloring bound (Tomita-style, weighted). `initial` is a clique to start from (its weight is the
    first lower bound). Returns `(clique, optimal)`; `optimal` is False if the deadline stopped the search (the clique
    is then the best one found).
    """
    n = len(adj)
    best = [list(initial or []), sum(weights[v] for v in (initial or []))]
    nodes_explored = [0]

    # initial order: by weight, then degree (ties), the heaviest first
    def color_bound(P: int):
        # greedy coloring of P into independent sets (in this graph: pairwise-compatible lists); returns the vertices
        # in coloring order with the cumulative bound (sum of the maximum weight of each class up to theirs)
        order, bounds = [], []
        total = 0
        Q = P
        while Q:
            R = Q
            class_max = 0
            members = []
            while R:
                low = R & -R
                v = low.bit_length() - 1
                R &= ~adj[v]
                R ^= low
                Q ^= low
                members.append(v)
                if weights[v] > class_max:
                    class_max = weights[v]
            total += class_max
            for v in members:
                order.append(v)
                bounds.append(total)
        return order, bounds

    def expand(C: list, C_w: int, P: int):
        nodes_explored[0] += 1
        if deadline is not None and nodes_explored[0] % 256 == 0 and time.perf_counter() > deadline:
            raise _Timeout
        order, bounds = color_bound(P)
        for idx in range(len(order) - 1, -1, -1):
            if C_w + bounds[idx] <= best[1]:
                return
            v = order[idx]
            C.append(v)
            new_w = C_w + weights[v]
            NP = P & adj[v]
            if NP:
                expand(C, new_w, NP)
            elif new_w > best[1]:
                best[0], best[1] = list(C), new_w
            C.pop()
            P &= ~(1 << v)

    optimal = True
    try:
        expand([], 0, (1 << n) - 1)
    except _Timeout:
        optimal = False
    except RecursionError:
        optimal = False
    return best[0], optimal


def _clique_cover_of_compatibility(adj: list) -> list:
    """
    Cliques of the complement of the graph `adj` (the compatibility graph: sets of lists on one path) covering all its
    edges, greedily: every clique starts from an uncovered pair and is extended with common neighbours, preferring the
    ones with uncovered pairs to the clique.
    """
    n = len(adj)
    full = (1 << n) - 1
    compat = [(full & ~adj[i]) & ~(1 << i) for i in range(n)]
    uncovered = list(compat)
    cliques = []
    for i in range(n):
        while uncovered[i]:
            low = uncovered[i] & -uncovered[i]
            j = low.bit_length() - 1
            members = [i, j]
            member_mask = (1 << i) | (1 << j)
            cand = compat[i] & compat[j]
            while cand:
                # prefer a candidate with an uncovered pair to a member
                preferred = 0
                for v in members:
                    preferred |= uncovered[v]
                preferred &= cand
                pick = preferred if preferred else cand
                low_v = pick & -pick
                v = low_v.bit_length() - 1
                members.append(v)
                member_mask |= low_v
                cand &= compat[v]
            for v in members:
                uncovered[v] &= ~member_mask
            cliques.append(members)
    return cliques


def max_weight_clique_ilp(adj: list, weights: list, initial: list = None, deadline: float = None,
                          fixed_count: int = None) -> tuple:
    """
    Maximum-weight clique of the graph `adj` (a maximum-weight independent set of the compatibility graph) with a
    HiGHS MIP (1 thread): one binary per vertex, and one row `sum x <= 1` per clique of a greedy clique cover of the
    compatibility graph (its cliques are sets of lists on one path, so the LP bound is close to the chain-cover bound).
    With `fixed_count`, the number of vertices is fixed. Returns `(clique, optimal)`; stopped by the deadline, the best
    solution found (at least `initial`, if feasible) is returned.
    """
    import highspy
    import numpy as np
    n = len(adj)
    if n == 0:
        return [], True
    cliques = _clique_cover_of_compatibility(adj)
    h = highspy.Highs()
    from flowpaths.utils.solverwrapper import SolverWrapper
    h.setOptionValue("mip_heuristic_run_rens", bool(SolverWrapper.highs_run_rens))
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", 0)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 0.5)
    # the presolve of HiGHS spends most of its time on the many clique rows
    h.setOptionValue("presolve", "off")
    if deadline is not None:
        h.setOptionValue("time_limit", max(0.01, deadline - time.perf_counter()))
    inf = highspy.kHighsInf
    h.addCols(n, np.array(weights, dtype=np.float64), np.zeros(n), np.ones(n), 0, np.array([], dtype=np.int32),
              np.array([], dtype=np.int32), np.array([], dtype=np.float64))
    h.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.array([highspy.HighsVarType.kInteger] * n))
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    if cliques:
        starts, index = [], []
        for q in cliques:
            starts.append(len(index))
            index.extend(q)
        h.addRows(len(cliques), np.full(len(cliques), -inf), np.ones(len(cliques)), len(index),
                  np.array(starts, dtype=np.int32), np.array(index, dtype=np.int32), np.ones(len(index)))
    if fixed_count is not None:
        h.addRow(fixed_count, fixed_count, n, np.arange(n, dtype=np.int32), np.ones(n))
    if initial:
        values = np.zeros(n)
        values[list(initial)] = 1.0
        h.setSolution(n, np.arange(n, dtype=np.int32), values)
    SolverWrapper._prepare_highs_scheduler(1)
    h.run()
    status = h.getModelStatus()
    info = h.getInfo()
    optimal = status == highspy.HighsModelStatus.kOptimal
    if info.primal_solution_status == 2:  # feasible
        values = h.getSolution().col_value
        clique = [i for i in range(n) if values[i] > 0.5]
        # the rows cover every compatible pair, so this is a clique; check anyway
        if all(adj[a] >> b & 1 for x, a in enumerate(clique) for b in clique[x + 1:]):
            return clique, optimal
    return list(initial or []), False


def _max_weight_antichain_poset(cp: ListCompatibility, nodes: list, weights: list) -> list:
    """
    Maximum-weight antichain of the order "list i enters a path before list j" on contiguous paths of a DAG (SEA 2024,
    Appendix B, Lemma 11), by the maximum-weight edge antichain of the DAG with an arc i+ -> i- per list (with its
    weight) and an arc i- -> j+ per cover pair i < j. Every list is compatible with its comparable lists only.
    """
    from flowpaths import stdag
    topo_index = {}
    order = getattr(cp.G, "topological_order", None) or list(nx.topological_sort(cp.G))
    for pos, v in enumerate(order):
        topo_index[v] = pos
    # i < j iff compatible and i starts before j (no two compatible contiguous lists start at the same node, once
    # the dominated lists are removed: they would share their first edge, and one would be a prefix of the other)
    key = {i: topo_index[cp.lists[i][0][0]] for i in nodes}
    sorted_nodes = sorted(nodes, key=lambda i: key[i])
    H = nx.DiGraph()
    for i in sorted_nodes:
        H.add_edge(f"{i}+", f"{i}-")
    order_graph = nx.DiGraph()
    order_graph.add_nodes_from(sorted_nodes)
    for a, i in enumerate(sorted_nodes):
        for j in sorted_nodes[a + 1:]:
            if cp.compatible(i, j):
                order_graph.add_edge(i, j)
    reduced = nx.transitive_reduction(order_graph)
    for i, j in reduced.edges():
        H.add_edge(f"{i}-", f"{j}+")
    stH = stdag.stDAG(H)
    weight_function = {(f"{i}+", f"{i}-"): weights[i] for i in sorted_nodes}
    _, antichain = stH.compute_max_edge_antichain(get_antichain=True, weight_function=weight_function)
    return [int(u[:-1]) for (u, v) in antichain]


def select(cp: ListCompatibility, method: str, lengths: list, with_zeros: bool, initial: list,
           time_limit: float = None, stats: dict = None) -> list:
    """
    The indices of a set of pairwise-incompatible lists of `cp`, optimal for `method` (one of `EXACT_METHODS`)
    within `time_limit` seconds, and never worse than the set `initial` (the antichain selection, as indices).
    The result is sorted by decreasing number of fixed variables (ones and zeros), then by decreasing length.

    - `lengths[i]`: the length of list i (its number of edges of the input graph, see `_select_safe_lists_by_antichain`);
      it breaks the ties of the number of fixed variables.
    - `with_zeros`: whether the fix-to-zero is applied (then the fixed variables include the zeros).
    """
    start = time.perf_counter()
    deadline = None if time_limit is None else start + time_limit
    stats = stats if stats is not None else {}
    n_all = len(cp.lists)
    fixed = [cp.ones(i) + (cp.zeros(i) if with_zeros else 0) for i in range(n_all)]
    if method == INCOMPATIBLE_COUNT:
        weights = [1] * n_all
    elif method == INCOMPATIBLE_WEIGHT:
        weights = list(fixed)
    elif method == INCOMPATIBLE_LEX:
        big = sum(fixed) + 1
        weights = [big + f for f in fixed]
    else:
        raise ValueError(f"not an exact selection method: {method!r}")
    # the domination uses the number of fixed variables (and the length), so that it never loses a better list;
    # with the count, a dominated list is replaced by one with at least as many fixed variables
    domination_weights = [(fixed[i], lengths[i]) for i in range(n_all)]
    kept, representative = reduce_dominated(cp, domination_weights)
    initial_rep = []
    for i in initial:
        r = representative[i]
        if r not in initial_rep:
            initial_rep.append(r)
    stats["safe_lists_selection_pool"] = n_all
    stats["safe_lists_selection_reduced"] = len(kept)
    status = "optimal"
    result = list(initial_rep)
    try:
        if cp.is_dag and all(cp.is_contiguous(i) for i in kept):
            stats["safe_lists_selection_algorithm"] = "poset"
            candidate = _max_weight_antichain_poset(cp, kept, weights)
        else:
            stats["safe_lists_selection_algorithm"] = "clique"
            # in the (topological) order of the lists, the greedy coloring of the branch and bound is a first-fit
            # partition into chains of lists, which gives a good bound
            nodes = sorted(kept, key=lambda i: (cp.position[cp.lists[i][0][0]], cp.position[cp.lists[i][-1][1]], i))
            adj = _incompatibility_adjacency(cp, nodes, deadline)
            pos = {i: a for a, i in enumerate(nodes)}
            local_weights = [weights[i] for i in nodes]
            # first the branch and bound, with a part of the time, then (if it did not prove optimality) the MIP
            now = time.perf_counter()
            bb_deadline = None if deadline is None else now + BRANCH_AND_BOUND_TIME_FRACTION * max(0.0, deadline - now)
            clique, optimal = max_weight_clique(adj, local_weights, [pos[i] for i in initial_rep], bb_deadline)
            stats["safe_lists_selection_engine"] = "branch_and_bound"
            if not optimal and (deadline is None or deadline - time.perf_counter() > 0.05):
                ilp_clique, ilp_optimal = max_weight_clique_ilp(adj, local_weights, clique, deadline)
                stats["safe_lists_selection_engine"] = "mip"
                if sum(local_weights[a] for a in ilp_clique) >= sum(local_weights[a] for a in clique):
                    clique = ilp_clique
                optimal = ilp_optimal
            if not optimal:
                status = "time limit"
            candidate = [nodes[a] for a in clique]
        if sum(weights[i] for i in candidate) > sum(weights[i] for i in result):
            result = candidate
    except TimeoutError:
        status = "time limit"
    # sanity: the result is pairwise incompatible
    for a in range(len(result)):
        for b in range(a + 1, len(result)):
            if cp.compatible(result[a], result[b]):
                utils.logger.error(f"{__name__}: the selected safe lists {result[a]} and {result[b]} are compatible; using the antichain selection")
                result = list(initial)
                status = "error"
                break
        if status == "error":
            break
    result.sort(key=lambda i: (-fixed[i], -lengths[i], i))
    stats["safe_lists_selection_status"] = status
    stats["safe_lists_selection_count"] = len(result)
    stats["safe_lists_selection_initial_count"] = len(initial)
    stats["safe_lists_selection_time"] = time.perf_counter() - start
    return result


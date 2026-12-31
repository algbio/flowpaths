"""
A local search for a good solution of `kLeastAbsErrors` and `kLeastSquares` (option `optimize_with_loss_local_search`): it gives an **upper bound** U on the
optimum, from which the flow trust (`flowpaths/utils/flowtrust.py`) derives the edges and paths of all optimal solutions. The closer U is to
the optimum, the more variables are fixed, so the search saves much more time than it costs on hard instances. It never affects the
correctness: the model evaluates the solution itself, and only uses its objective value as U, and the solution as a start for the solver.

**Move.** Take out one of the $k$ paths. Let $r$ be the residual (the flow minus what the other paths explain). The best path $P$ with the
best weight $w$ for this residual minimises $\\sum_{e \\in P} c_e(|r_e - w| - |r_e|)$. For a fixed $w$ this is a shortest path in the DAG. For a
fixed $P$ the cost is convex and piecewise linear in $w$, with breakpoints at the values $r_e$. So **the best pair is found exactly** by one
shortest path for every positive value of the residual (all of them at once, with numpy; with more than `MAX_WEIGHTS` values, only some of them). The search repeats this for every path until no single
path can be improved.

**Moves of two paths.** If no single path can be improved, every pair of paths is tried:

- *Weight transfer:* one path gets $\\delta$ more, the other one $\\delta$ less. The cost is again convex and piecewise linear in $\\delta$, so the best
  $\\delta$ is a weighted median of the residuals.
- *Segment exchange:* between two common nodes, the two paths exchange their subpaths, with the same weights. The change of the cost is a sum over
  the edges between the two nodes, so the best two nodes are found by one pass over the common nodes.

**Kick.** Two or three paths are taken out and put back one after the other, all but the last one with a random value of the residual as weight.
Then the moves are repeated; the new solution is kept if it is not worse (and rarely if it is).

**Squares** (`squared=True`). The same moves, with $c_e((r_e - w)^2 - r_e^2)$. For a fixed path the best $w$ is now the weighted mean of the $r_e$, which need not be
one of them. So after trying the values $r_e$, the weight is replaced by this mean, and the path by the best one for the new weight, as long as this is better. The best
transfer is a weighted mean, too. After every new path, the weights of all paths are replaced by the best ones for these paths (a linear system): one
weight at a time, this takes many small steps.

**Subpath constraints** (`constraints`). Every solution of the search satisfies them; the start must do so, too. If path $i$ is the only one that covers some of
them, the path that replaces it must cover them, too, and gets at least the minimum weight. It contains given edges $R$ (those of the constraints; with partial
coverage, enough of them) if and only if all its edges are comparable to all edges of $R$: one of the two edges can be reached from the other. So the best such path is again a shortest path,
in the graph without the other edges. The moves of two paths are undone if they violate a constraint. In a kick, the constraints that lost their path are
divided among the new paths.
"""

import math
import random
import time

import networkx as nx
import numpy as np

# At most this many weights are tried in one move (otherwise evenly spaced ones among the sorted values)
MAX_WEIGHTS = 256
# The search stops early (stagnation) after at least this many kicks per path, if the second half of all kicks gave no improvement
STAGNATION_KICKS = 10
# With subpath constraints, the search needs a matrix with this many rows and columns
MAX_EDGES_WITH_CONSTRAINTS = 4000


def constraints_of_model(model) -> list:
    """The subpath constraints given as input to `model` (on a DAG), as `LossLocalSearch` takes them (the coverage condition of the model)."""
    result = []
    for constraint in model.subpath_constraints[:model.num_input_subpath_constraints]:
        lengths = {}
        for u, v in constraint:
            by_length = model.subpath_constraints_coverage_length is not None
            lengths[u, v] = lengths.get((u, v), 0) + (model.G[u][v].get(model.length_attr, 1) if by_length else 1)
        coverage = model.subpath_constraints_coverage if model.subpath_constraints_coverage_length is None else model.subpath_constraints_coverage_length
        if len(lengths) > 0:
            result.append((lengths, sum(lengths.values()) * coverage))
    return result


class LossLocalSearch:
    """
    The search on the DAG `G` with one source and one sink. `terms[e] = (f, c)`: the edge `e` costs `c * |f - explained|` (the other edges cost
    nothing), or `c * (f - explained) ** 2` if `squared`; `max_weight`: the largest weight of a path; `integer`: whether the weights must be
    integers.
    """

    def __init__(self, G: nx.DiGraph, source, sink, terms: dict, max_weight: float = float("inf"), integer: bool = True, seed: int = 0,
                 squared: bool = False, constraints: list = (), min_weight: float = 0):
        """`constraints`: pairs `({edge: length}, required length)`; some path of weight at least `min_weight` must contain edges of at least this length."""
        self.edges = list(G.edges)
        self.position = {e: i for i, e in enumerate(self.edges)}
        exact = all(float(x).is_integer() for f, c in terms.values() for x in (f, c))
        if squared:  # (the best weights are means; and no overflow of the squares)
            exact = exact and integer and sum(float(c) * float(f) ** 2 for f, c in terms.values()) * len(terms) < 2 ** 60
        self.squared = squared
        self.loss = np.square if squared else np.abs
        dtype = np.int64 if exact else np.float64
        self.flow = np.array([terms[e][0] if e in terms else 0 for e in self.edges], dtype=dtype)
        self.factor = np.array([terms[e][1] if e in terms else 0 for e in self.edges], dtype=dtype)
        self.max_weight = max_weight
        self.integer = integer
        self.random = random.Random(seed)
        # Only the nodes on source-to-sink paths, in topological order
        useful = (nx.descendants(G, source) | {source}) & (nx.ancestors(G, sink) | {sink})
        order = [v for v in nx.topological_sort(G) if v in useful]
        index = {v: i for i, v in enumerate(order)}
        # For every node, the positions of its incoming edges, and the nodes where these start
        self.incoming = [([self.position[u, v] for u in G.predecessors(v) if u in useful], [index[u] for u in G.predecessors(v) if u in useful])
                         for v in order]
        self.sink = index[sink]
        self.head = [index.get(v, -1) for _, v in self.edges]
        self.marked = np.zeros(len(self.edges), dtype=bool)
        self.kicks = 0
        self.constraints = [({self.position[e]: length for e, length in lengths.items()}, required) for lengths, required in constraints]
        self.min_weight = math.ceil(min_weight - 1e-9) if integer else min_weight
        if self.constraints:
            self._init_constraints(order, index)

    # ------------------------------------------------------------------ subpath constraints
    def _init_constraints(self, order, index):
        self.lengths = np.zeros((len(self.constraints), len(self.edges)))
        for j, (lengths, _) in enumerate(self.constraints):
            for e, length in lengths.items():
                self.lengths[j, e] = length
        self.required_lengths = np.array([required for _, required in self.constraints]) - 1e-6
        # Which nodes reach which ones, and thus which edges can be on a common path
        reach = np.eye(len(order), dtype=bool)
        for v in range(len(order) - 1, -1, -1):
            for w in self._successors(v):
                reach[v] |= reach[w]
        tail = np.array([index.get(u, -1) for u, _ in self.edges])
        head = np.array(self.head)
        useful = (tail >= 0) & (head >= 0)
        after = reach[np.ix_(head, tail)] & useful[:, None] & useful[None, :]
        self.comparable = after | after.T | np.diag(useful)
        self._covered, self._restricted = {}, {}

    def _successors(self, v):
        if not hasattr(self, "_successor_lists"):
            self._successor_lists = [[] for _ in self.incoming]
            for w, (_, nodes) in enumerate(self.incoming):
                for u in nodes:
                    self._successor_lists[u].append(w)
        return self._successor_lists[v]

    def _covers(self, path) -> np.ndarray:
        """For every constraint, whether `path` covers it."""
        key = tuple(path)
        if key not in self._covered:
            if len(self._covered) > 20000:
                self._covered.clear()
            self._covered[key] = self.lengths[:, path].sum(axis=1) >= self.required_lengths
        return self._covered[key]

    def _uncovered(self, solution, without=()) -> np.ndarray:
        """For every constraint, whether no path covers it, except those with an index in `without`."""
        uncovered = np.ones(len(self.constraints), dtype=bool)
        for i, (weight, path) in enumerate(solution):
            if i not in without and weight >= self.min_weight - 1e-12:
                uncovered &= ~self._covers(path)
        return uncovered

    def _choose_edges(self, j, path=None) -> list:
        """Edges of constraint `j` that suffice to cover it: all of them if this is necessary; otherwise a random choice, among those on `path` if given."""
        lengths, _ = self.constraints[j]
        edges = [e for e in lengths if path is None or e in path]
        total = sum(lengths[e] for e in edges)
        self.random.shuffle(edges)
        for e in list(edges):
            if total - lengths[e] >= self.required_lengths[j]:
                total -= lengths[e]
                edges.remove(e)
        return edges

    def _required(self, solution, i) -> tuple:
        """The edges that a path must contain if it replaces path `i`, so that it covers all constraints that only path `i` covers; `None`: no such constraint."""
        only = np.flatnonzero(self._uncovered(solution, (i,)))
        if len(only) == 0:
            return None
        path = set(solution[i][1])
        return tuple(sorted({e for j in only for e in self._choose_edges(j, path)}))

    def _divide(self, solution, removed):
        """
        Divides the constraints that only the paths `removed` cover among them, at random: for each one, the edges that the new path must contain (or `None`). Returns `None` if
        this fails.
        """
        uncovered = np.flatnonzero(self._uncovered(solution, removed)).tolist()
        self.random.shuffle(uncovered)
        old = self.random.random() < 0.5  # (every constraint stays with a path that covered it)
        edges, any_constraint = [[] for _ in removed], [False] * len(removed)
        for j in uncovered:
            order = list(range(len(removed)))
            self.random.shuffle(order)
            for r in order:
                path = solution[removed[r]][1]
                if old and not (solution[removed[r]][0] >= self.min_weight - 1e-12 and self._covers(path)[j]):
                    continue
                new = self._choose_edges(j, set(path) if old else None)
                both = edges[r] + new
                if self.comparable[np.ix_(new, both)].all():
                    edges[r], any_constraint[r] = both, True
                    break
            else:
                return None
        return [tuple(sorted(set(e))) if c else None for e, c in zip(edges, any_constraint)]

    def _incoming(self, required):
        """`self.incoming` with only the edges that can be on a path containing the edges `required`, and the nodes on such paths."""
        if required not in self._restricted:
            if len(self._restricted) > 2000:
                self._restricted.clear()
            allowed = self.comparable[list(required)].all(axis=0).tolist()
            alive, incoming = [], []
            for v, (edges, nodes) in enumerate(self.incoming):
                pairs = [(e, u) for e, u in zip(edges, nodes) if allowed[e] and alive[u]]
                alive.append(len(pairs) > 0 or len(edges) == 0)
                incoming.append(([e for e, _ in pairs], [u for _, u in pairs]))
            self._restricted[required] = incoming
        return self._restricted[required]

    def cost(self, residual) -> float:
        return (self.factor * self.loss(residual)).sum().item()

    def _weights(self, residual):
        """The weights to try: the positive values of the residual on the edges that cost something."""
        weights = residual[(residual > 0) & (self.factor > 0)]
        if self.integer and weights.dtype != np.int64:
            weights = np.concatenate([np.floor(weights), np.ceil(weights)])
        weights = np.unique(weights)
        weights = weights[(weights > 0) & (weights <= self.max_weight)]
        if len(weights) > MAX_WEIGHTS:
            weights = weights[np.linspace(0, len(weights) - 1, MAX_WEIGHTS).astype(int)]
        return weights

    def best_path(self, residual, weights, required=None):
        """`(change of the cost, weight, positions of the edges)` of the best path with a weight in `weights` (that contains the edges `required`)."""
        incoming = self._incoming(required) if required else self.incoming
        change = self.factor[:, None] * (self.loss(residual[:, None] - weights[None, :]) - self.loss(residual)[:, None])
        distance = np.zeros((len(self.incoming), len(weights)), dtype=change.dtype)  # (distance[v, j]: from the source to v, for weight j)
        for v, (edges, nodes) in enumerate(incoming):
            if len(edges) == 1:
                np.add(distance[nodes[0]], change[edges[0]], out=distance[v])
            elif len(edges) > 1:
                (distance[nodes] + change[edges]).min(axis=0, out=distance[v])
        j = int(distance[self.sink].argmin())
        distance, change = distance[:, j].tolist(), change[:, j].tolist()
        path = []
        v = self.sink
        while len(incoming[v][0]) > 0:
            e, v = min(zip(*incoming[v]), key=lambda edge: distance[edge[1]] + change[edge[0]])
            path.append(e)
        return distance[self.sink], weights[j].item(), path[::-1]

    def _mean(self, values, factors):
        """The minimum of `sum(factors * (values - x) ** 2)` (among the integers, for integer weights)."""
        total = factors.sum().item()
        mean = (values * factors).sum().item() / total if total > 0 else 0
        return round(mean) if self.integer else mean

    def _refit(self, solution, residual) -> float:
        """Squares: changes all weights together, to the best ones for the paths (rounded, for integer weights) if this is better. Returns the change."""
        weights = np.array([weight for weight, _ in solution], dtype=np.float64)
        paths = np.zeros((len(solution), len(self.edges)))
        for i, (_, path) in enumerate(solution):
            paths[i, path] = 1
        scaled = paths * self.factor
        matrix, gradient = scaled @ paths.T, scaled @ residual
        change, free = np.zeros(len(solution)), np.ones(len(solution), dtype=bool)
        while free.any():  # (a path whose weight would become negative gets the weight 0, and is not changed any more)
            step = np.zeros(len(solution))
            step[free] = np.linalg.lstsq(matrix[np.ix_(free, free)], (gradient - matrix @ change)[free], rcond=None)[0]
            new = weights + change + step
            negative = free & (new < 0)
            if not negative.any():
                change += step
                break
            change[negative] = -weights[negative]
            free &= ~negative
        new = np.minimum(weights + change, self.max_weight)
        delta = ((np.rint(new) if self.integer else new) - weights).astype(residual.dtype)
        new_residual = residual - (delta @ paths.astype(residual.dtype))
        change = self.cost(new_residual) - self.cost(residual)
        if change >= 0:
            return 0
        residual[:] = new_residual
        for i, d in enumerate(delta.tolist()):
            solution[i] = (solution[i][0] + d, solution[i][1])
        return change

    def _insert(self, solution, i, residual, weights=None, required=None) -> float:
        """
        Path `i` becomes the best one for the residual (weight 0 if none is better than nothing), which is updated. Returns the change. If it must contain the edges
        `required` (not `None`), it has at least the minimum weight.
        """
        forced = weights is not None
        weights = self._weights(residual) if weights is None else weights
        if required is not None:
            weights = np.unique(np.append(weights[weights >= self.min_weight], np.array([self.min_weight], dtype=residual.dtype)))
            if forced:  # (one given weight)
                weights = weights[-1:]
        if len(weights) == 0:
            solution[i] = (0, solution[i][1])
            return 0
        change, weight, path = self.best_path(residual, weights, required)
        while self.squared and not forced:  # (the best weight for the path, then the best path for the weight)
            new_weight = min(self.max_weight, self._mean(residual[path], self.factor[path]))
            if required is not None:
                new_weight = max(self.min_weight, new_weight)
            if new_weight == weight or new_weight <= 0:
                break
            new_change, new_weight, new_path = self.best_path(residual, np.array([new_weight], dtype=residual.dtype), required)
            if new_change >= change - 1e-9 * abs(change):
                break
            change, weight, path = new_change, new_weight, new_path
        if change >= 0 and not forced and required is None:
            solution[i] = (0, path)
            return 0
        solution[i] = (weight, path)
        residual[path] -= weight
        return change

    def _not_in(self, path, other):
        """For every edge of `path` (an array), whether it is not in `other`."""
        self.marked[other] = True
        result = ~self.marked[path]
        self.marked[other] = False
        return result

    def _transfer_weight(self, solution, i, j, residual) -> float:
        """The best transfer of weight from path `j` to path `i` (or back). Returns the change of the cost."""
        (weight_i, path_i), (weight_j, path_j) = solution[i], solution[j]
        only_i, only_j = np.array(path_i), np.array(path_j)
        only_i, only_j = only_i[self._not_in(only_i, only_j)], only_j[self._not_in(only_j, only_i)]
        # delta more on only_i, delta less on only_j: the sum of factor * loss(value - delta)
        values = np.concatenate([residual[only_i], -residual[only_j]])
        factors = np.concatenate([self.factor[only_i], self.factor[only_j]])
        if self.squared:
            delta = self._mean(values, factors)
        else:
            order = values.argsort()
            sums = factors[order].cumsum()
            if len(sums) == 0 or sums[-1] == 0:
                return 0
            delta = values[order[np.searchsorted(sums, sums[-1] / 2)]].item()
            if self.integer and not isinstance(delta, int):
                delta = float(round(delta))
        delta = max(-weight_i, weight_j - self.max_weight, min(weight_j, self.max_weight - weight_i, delta))
        change = (factors * (self.loss(values - delta) - self.loss(values))).sum().item()
        if change >= 0:
            return 0
        residual[only_i] -= delta
        residual[only_j] += delta
        solution[i], solution[j] = (weight_i + delta, path_i), (weight_j - delta, path_j)
        return change

    def _exchange_segment(self, solution, i, j, residual) -> float:
        """The best exchange of the subpaths of the paths `i` and `j` between two common nodes. Returns the change of the cost."""
        (weight_i, path_i), (weight_j, path_j) = solution[i], solution[j]
        delta = weight_i - weight_j
        if delta == 0:
            return 0
        after = {self.head[e]: p for p, e in enumerate(path_i, 1)}
        common = [(0, 0)] + [(after[self.head[e]], p) for p, e in enumerate(path_j, 1) if self.head[e] in after]
        # The change of the cost if the subpaths are exchanged from the source up to every common node
        sums = []
        edges_i, edges_j = np.array(path_i), np.array(path_j)
        for path, other, d in ((edges_i, edges_j, delta), (edges_j, edges_i, -delta)):
            values = residual[path]
            sums.append([0] + (self.factor[path] * self._not_in(path, other) * (self.loss(values + d) - self.loss(values))).cumsum().tolist())
        changes = [sums[0][p] + sums[1][q] for p, q in common]
        best, start, end, highest = 0, 0, 0, 0
        for c in range(1, len(common)):
            if changes[c] - changes[highest] < best:
                best, start, end = changes[c] - changes[highest], highest, c
            if changes[c] > changes[highest]:
                highest = c
        if best >= 0:
            return 0
        (p, q), (p2, q2) = common[start], common[end]
        new_i, new_j = path_i[:p] + path_j[q:q2] + path_i[p2:], path_j[:q] + path_i[p:p2] + path_j[q2:]
        residual[path_i] += weight_i
        residual[path_j] += weight_j
        residual[new_i] -= weight_i
        residual[new_j] -= weight_j
        solution[i], solution[j] = (weight_i, new_i), (weight_j, new_j)
        return best

    def _descend(self, solution, residual, cost, end):
        """The moves of one path and of two paths, until none of them improves the solution. Returns the residual and the cost."""
        pairs = [(i, j) for i in range(len(solution)) for j in range(i)]
        while True:
            residual, cost = self._descend_one_path(solution, residual, cost, end)
            before = cost
            self.random.shuffle(pairs)
            for i, j in pairs:
                if time.perf_counter() >= end:
                    break
                for move in (self._transfer_weight, self._exchange_segment):
                    old = (solution[i], solution[j], residual.copy()) if self.constraints else None
                    change = move(solution, i, j, residual)
                    if change < 0 and self.constraints and self._uncovered(solution).any():
                        solution[i], solution[j], residual[:] = old
                        change = 0
                    cost += change
            if cost >= before - 1e-9 * max(1, abs(cost)) or time.perf_counter() >= end:
                return residual, cost

    def _descend_one_path(self, solution, residual, cost, end):
        """Improves one path after the other, until no single path can be improved. Returns the residual and the cost."""
        todo = list(range(len(solution)))
        self.random.shuffle(todo)
        position = 0
        while position < len(todo) and time.perf_counter() < end:
            i = todo[position]
            old = solution[i]
            without = residual.copy()
            without[old[1]] += old[0]
            required = self._required(solution, i) if self.constraints else None
            new_cost = self.cost(without) + self._insert(solution, i, without, required=required)
            if new_cost < cost - 1e-9 * max(1, abs(cost)):
                residual, cost = without, new_cost
                if self.squared:
                    old = (list(solution), residual.copy()) if self.constraints else None
                    change = self._refit(solution, residual)
                    if self.constraints and self._uncovered(solution).any():
                        solution[:], residual[:] = old
                        change = 0
                    cost += change
                self.random.shuffle(todo)
                position = 0
            else:
                solution[i] = old
                position += 1
        return residual, cost

    def _residual(self, solution):
        residual = self.flow.copy()
        for weight, path in solution:
            residual[path] -= weight
        return residual

    def run(self, k: int, time_limit: float, start: tuple = None, target: float = 0) -> tuple:
        """
        Searches for at most `time_limit` seconds, or until it stagnates, or until the cost is at most `target` (a lower bound). `start`: `(paths, weights)` of a
        solution with at most `k` paths (lists of nodes from the source to the sink). Returns `(cost, paths, weights)`, with `k` paths, or `None` if there are
        constraints that the start does not satisfy.
        """
        end = time.perf_counter() + time_limit
        any_path = self.best_path(self.flow, np.zeros(1, dtype=self.flow.dtype))[2]
        solution = []
        if start is not None:
            if self.flow.dtype == np.int64 and not all(float(weight).is_integer() for weight in start[1]):
                self.flow, self.factor = self.flow.astype(np.float64), self.factor.astype(np.float64)
            number = int if self.flow.dtype == np.int64 else float
            for path, weight in zip(*start):
                solution.append((number(weight), [self.position[e] for e in zip(path, path[1:])]))
        residual = self._residual(solution)
        if self.constraints and self._uncovered(solution).any():
            return None
        while len(solution) < k:
            solution.append((0, any_path))
            self._insert(solution, len(solution) - 1, residual)
        residual, cost = self._descend(solution, residual, self.cost(residual), end)
        best = (cost, list(solution))
        current = (cost, solution, residual)
        self.kicks = last_improvement = 0
        while time.perf_counter() < end and self.kicks < max(STAGNATION_KICKS * k, 2 * last_improvement) and best[0] > target:
            self.kicks += 1
            solution, residual = list(current[1]), current[2].copy()
            removed = self.random.sample(range(k), min(k, self.random.choice((2, 2, 3))))
            required = [None] * len(removed)
            if self.constraints:
                required = self._divide(solution, removed)
                if required is None:
                    continue
            for i in removed:
                residual[solution[i][1]] += solution[i][0]
            for i, edges in zip(removed[:-1], required):
                weights = self._weights(residual)
                if len(weights) > 0:
                    chosen = self.random.randrange(len(weights))
                    self._insert(solution, i, residual, weights[chosen:chosen + 1], edges)
                elif edges is not None:
                    self._insert(solution, i, residual, required=edges)
                else:
                    solution[i] = (0, solution[i][1])
            self._insert(solution, removed[-1], residual, required=required[-1])
            residual, cost = self._descend(solution, residual, self.cost(residual), end)
            if cost < best[0]:
                best = (cost, list(solution))
                last_improvement = self.kicks
            if cost <= current[0] or self.random.random() < 0.02:
                current = (cost, solution, residual)
            if self.kicks % 200 == 0:  # back to the best solution
                current = (best[0], list(best[1]), self._residual(best[1]))
        paths = [[self.edges[path[0]][0]] + [self.edges[e][1] for e in path] for _, path in best[1]]
        return best[0], paths, [weight for weight, _ in best[1]]

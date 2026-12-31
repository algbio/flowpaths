"""
A local search for a good solution of `kLeastAbsErrorsCycles` and `kLeastSquaresCycles` (option `optimize_with_loss_local_search`), as
`flowpaths/utils/losslocalsearch.py` for the models on DAGs. It never affects the correctness: the model evaluates the solution itself.

**Walks as multiplicities.** A walk is stored as the numbers $x_e$ of its traversals of the edges. Such numbers belong to a walk from the source to the
sink if and only if they are conserved at the other nodes, one unit leaves the source, and the used edges are connected (Euler). The search changes
them only by *cycles of the residual graph*: one traversal more of an edge $(u, v)$ is an arc from $u$ to $v$ (if $x_e$ is below its limit), one
traversal less is an arc from $v$ to $u$ (if $x_e$ is above its lower limit, 0 or, for the edges needed by a subset constraint, 1). A cycle of such arcs keeps the
conservation; it can add or remove a cycle of the walk, or replace a part of the walk by another one.

**Best walk for a weight.** Let $r$ be the flow minus what the other walks explain. The cost $c_e |r_e - w x_e|$ (or its square) is convex in $x_e$. So without the
connectivity, the best walk of weight $w$ is a flow of value 1 with convex costs, and a walk is the best one if and only if its residual graph has no
cycle of negative cost. The search cancels negative cycles (found by the algorithm of Bellman and Ford, for many weights at once, with numpy); every cycle is applied as
many times as is best. If the used edges are not connected at the end, every separate part is dropped, or connected by a cheap detour if
this is better. For a fixed walk, the best weight is a weighted median of the $r_e / x_e$ (a weighted mean, for the squares).

**Moves.** All are negative cycles in a residual graph where one unit changes the explained flow by $\\delta$:

- walk $i$ changes: $\\delta = w_i$;
- walk $i$ takes a cycle from walk $j$, which gets the opposite cycle: $\\delta = w_i - w_j$ (the exchange of segments of two paths on a DAG is a special case);
- both walks change in the same way: $\\delta = w_i + w_j$.

They are tried for all walks and pairs at once. Moreover, weight is transferred between two walks, and one walk is replaced by the best one over several weights.

**Kick.** Two or three walks are taken out, and put back one after the other, all but the last one with a random weight. Then the moves are repeated.

**Subset constraints.** A walk that is the only one covering a constraint keeps the needed edges (their lower limit is 1). In a kick, the constraints that lost their walk are divided among
the new walks, which are led through the needed edges by cycles of the residual graph.
"""

import heapq
import math
import random
import time

import networkx as nx
import numpy as np

from . import graphutils

STAGNATION_KICKS = 10
# With constraints of several edges: the kicks without an improvement before a restart
RESTART_KICKS = 12
# The number of weights tried for the replacement of one walk
MAX_WEIGHTS = 24


def constraints_of_model(model) -> list:
    """The subset constraints given as input to `model`: pairs (set of edges, number of edges needed)."""
    return [(set(constraint), len(set(constraint)) * model.subset_constraints_coverage)
            for constraint in model.subset_constraints[:model.num_input_subset_constraints] if len(constraint) > 0]


class WalkLocalSearch:
    """
    The search on the graph `G` with one source and one sink. `terms[e] = (f, c)`: the edge `e` costs `c * |f - explained|`, or `c * (f - explained) ** 2` if `squared`
    (the other edges cost nothing); `limits[e]`: the largest number of traversals of `e` by one walk; `max_weight`: the largest weight; `integer`: whether the weights
    must be integers; `constraints`: pairs `(edges, needed)`, some walk of weight at least `min_weight` must contain `needed` of the edges;
    `patience`: `run()` stops if it found nothing better for this time (seconds) plus the time until the last improvement.
    """

    def __init__(self, G: nx.DiGraph, source, sink, terms: dict, limits: dict, max_weight: float = float("inf"), integer: bool = True, seed: int = 0,
                 squared: bool = False, constraints: list = (), min_weight: float = 0, patience: float = float("inf")):
        self.squared, self.max_weight, self.integer = squared, min(max_weight, 2.0 ** 53), integer
        self.random, self.patience = random.Random(seed), patience
        self.min_weight = math.ceil(min_weight - 1e-9) if integer else min_weight
        useful = (nx.descendants(G, source) | {source}) & (nx.ancestors(G, sink) | {sink})
        H = nx.DiGraph([(u, v) for u, v in G.edges if u in useful and v in useful])
        # The chains: maximal paths whose inner nodes have one incoming and one outgoing edge. All edges of a chain have the same multiplicity
        inner = {v for v in H if v not in (source, sink) and H.in_degree(v) == 1 and H.out_degree(v) == 1 and not H.has_edge(v, v)}
        self.chains, index = [], {}
        for u in H:
            if u in inner:
                continue
            for v in H.successors(u):
                chain = [(u, v)]
                while v in inner:
                    v = next(iter(H.successors(v)))
                    chain.append((chain[-1][1], v))
                self.chains.append(chain)
                for x in (u, v):
                    index.setdefault(x, len(index))
        self.source, self.sink, self.nodes = index[source], index[sink], len(index)
        self.tail = [index[chain[0][0]] for chain in self.chains]
        self.head = [index[chain[-1][1]] for chain in self.chains]
        self.position = {e: i for i, chain in enumerate(self.chains) for e in chain}
        self.number = len(self.chains)
        self.limit = np.array([min(limits[e] for e in chain) for chain in self.chains], dtype=np.int64)
        # The edges that cost something, ordered by their chains
        counted = [(i, *terms[e]) for i, chain in enumerate(self.chains) for e in chain if e in terms]
        self.constant = float(sum(c * (f * f if squared else abs(f)) for e, (f, c) in terms.items() if e not in self.position))  # (edges on no walk)
        self.chain_of = np.array([i for i, _, _ in counted], dtype=np.int64)
        self.flow = np.array([f for _, f, _ in counted], dtype=np.float64)
        self.factor = np.array([c for _, _, c in counted], dtype=np.float64)
        self.first = np.flatnonzero(np.r_[True, self.chain_of[1:] != self.chain_of[:-1]]) if counted else np.zeros(0, dtype=np.int64)
        self.with_cost = self.chain_of[self.first] if counted else np.zeros(0, dtype=np.int64)
        # The arcs of the residual graph: arc a < number is one traversal more of chain a, arc number + a one less; ordered by their heads
        tails, heads = np.array(self.tail + self.head), np.array(self.head + self.tail)
        self.arcs = np.argsort(heads, kind="stable")
        self.arc_tail = tails[self.arcs]
        self.arc_head = heads[self.arcs]
        self.arc_first = np.flatnonzero(np.r_[True, self.arc_head[1:] != self.arc_head[:-1]])  # (every node has an incoming arc)
        self.outgoing, self.arcs_from = [[] for _ in range(self.nodes)], [[] for _ in range(self.nodes)]
        for i, u in enumerate(self.tail):
            self.outgoing[u].append((i, self.head[i]))
            self.arcs_from[u].append((i, self.head[i]))
            self.arcs_from[self.head[i]].append((self.number + i, u))
        self.constraints = [({self.position[e]: sum(1 for x in edges if self.position.get(x) == self.position[e]) for e in edges if e in self.position}, needed)
                            for edges, needed in constraints]
        self.contains = np.zeros((len(self.constraints), self.number))
        for j, (chains, _) in enumerate(self.constraints):
            for i, count in chains.items():
                self.contains[j, i] = count
        self.needed = np.array([needed for _, needed in self.constraints]) - 1e-6
        self.long = [j for j, (chains, _) in enumerate(self.constraints) if len(chains) > 1]
        self.kicks = 0
        self.must = None  # (a mask of chains that some walk must use, see `slacksearch.search_walks`)

    # ------------------------------------------------------------------ costs
    def _loss(self, residual):
        return residual * residual if self.squared else np.abs(residual)

    def cost(self, residual) -> float:
        return self._cost_of(residual) + self.constant

    def _cost_of(self, residual) -> float:
        """`cost`, without the edges on no walk."""
        return float((self.factor * self._loss(residual)).sum())

    def _tolerance(self, cost) -> float:
        return 1e-9 * max(1.0, abs(cost))

    def _explained(self, x):
        """The multiplicities of the edges that cost something."""
        return x[self.chain_of]

    def _chain_costs(self, residual, delta):
        """The change of the cost if the explained flow of a chain grows by `delta`; both may have one more axis (the columns)."""
        if len(self.first) == 0:
            return np.zeros((self.number, *np.shape(delta)))
        if residual.ndim == 1:
            residual = residual[:, None]
        change = self.factor[:, None] * (self._loss(residual - delta) - self._loss(residual))
        result = np.zeros((self.number, change.shape[1]))
        result[self.with_cost] = np.add.reduceat(change, self.first, axis=0)
        return result

    def _best_step(self, values, coefficients, factors):
        """The minimum over t of the sum of `factors * loss(values - t * coefficients)`: a weighted median (or mean)."""
        keep = coefficients != 0
        values, coefficients, factors = values[keep], coefficients[keep], factors[keep]
        if self.squared:
            total = float((factors * coefficients * coefficients).sum())
            return float((factors * coefficients * values).sum()) / total if total > 0 else 0.0
        points, weights = values / coefficients, factors * np.abs(coefficients)
        order = points.argsort()
        sums = weights[order].cumsum()
        if len(sums) == 0 or sums[-1] <= 0:
            return 0.0
        return float(points[order[np.searchsorted(sums, sums[-1] / 2)]])

    def _best_integer_step(self, values, coefficients, factors, low, high):
        """The best integer t in [low, high]."""
        t = self._best_step(values, coefficients, factors)
        options = {int(min(high, max(low, y))) for y in (math.floor(t), math.ceil(t))}
        return min(options, key=lambda y: float((factors * self._loss(values - y * coefficients)).sum()))

    def _best_weight(self, residual, x, low=0.0):
        """The best weight of the walk `x` for the residual without it."""
        x = self._explained(x).astype(np.float64)
        if self.integer:
            return float(self._best_integer_step(residual, x, self.factor, low, math.floor(self.max_weight + 1e-9)))
        return min(self.max_weight, max(low, self._best_step(residual, x, self.factor)))

    # ------------------------------------------------------------------ negative cycles
    def _negative_cycles(self, more, less, tolerance: float, enough: int = None) -> list:
        """
        For every column of the costs `more` and `less` of the arcs (one traversal more or less of every chain; infinite if not allowed), a cycle of
        cost less than `-tolerance`, as `(cost, arcs)`, or `None` if there is none (found by the algorithm of Bellman and Ford from all nodes at once). The search stops when
        `enough` columns have a cycle; the most promising columns come first.
        """
        J = more.shape[1]
        result, found = [None] * J, 0
        columns = np.arange(J)
        costs = np.concatenate([more, less])[self.arcs]
        distance = np.zeros((self.nodes, J))
        last = np.full((self.nodes, J), -1)  # (the last arc of the cheapest walks; a cycle of these arcs has a negative cost)
        numbers = np.arange(len(self.arcs))[:, None]
        check = 2
        for r in range(1, self.nodes + 2):
            options = distance[self.arc_tail] + costs
            new = np.minimum.reduceat(options, self.arc_first, axis=0)
            better = new < distance - tolerance / self.nodes
            last = np.where(better, np.maximum.reduceat(np.where(options == new[self.arc_head], numbers, -1), self.arc_first, axis=0), last)
            distance = np.where(better, new, distance)
            changed = better.any(axis=0)
            if r < check and r <= self.nodes and changed.all():
                continue
            check = r + max(1, r // 2)
            # From every node, follow the last arcs back, at least as many as there are nodes: this ends at a node without such an arc, or in a cycle
            here = np.arange(len(columns))
            back = np.where(last >= 0, self.arc_tail[last], np.arange(self.nodes)[:, None])
            for _ in range(self.nodes.bit_length()):
                back = back[back, here]
            in_cycle = last[back, here] >= 0
            has_cycle = in_cycle.any(axis=0)
            order = np.flatnonzero(has_cycle)
            for j in order[distance[:, order].min(axis=0).argsort()].tolist():
                v = start = int(back[in_cycle[:, j].argmax(), j])
                arcs = []
                while True:
                    a = int(last[v, j])
                    arcs.append(a)
                    v = int(self.arc_tail[a])
                    if v == start:
                        break
                total = float(costs[arcs, j].sum())
                if total < -tolerance:
                    result[columns[j]] = (total, self.arcs[arcs].tolist())
                    found += 1
                    if found == enough:
                        return result
            keep = np.flatnonzero(changed & ~has_cycle)
            if len(keep) == 0:
                break
            if len(keep) < len(columns):
                columns, costs, distance, last = columns[keep], costs[:, keep], distance[:, keep], last[:, keep]
        return result

    def _direction(self, cycle):
        """The change of the multiplicities by the arcs `cycle`."""
        direction = np.zeros(self.number, dtype=np.int64)
        for a in cycle:
            if a < self.number:
                direction[a] += 1
            else:
                direction[a - self.number] -= 1
        return direction

    @staticmethod
    def _largest_step(x, direction, low, high):
        steps = np.concatenate([(high - x)[direction > 0] // direction[direction > 0], (x - low)[direction < 0] // -direction[direction < 0]])
        return int(steps.min()) if len(steps) else 0

    # ------------------------------------------------------------------ one walk
    def _parts(self, x) -> list:
        """The sets of used chains that are connected to each other; the first one contains the source."""
        reached, todo = {self.source}, [self.source]
        used = (x > 0).tolist()
        parts = [set()]
        left = {i for i, u in enumerate(used) if u}
        while True:
            while todo:
                u = todo.pop()
                for i, v in self.outgoing[u]:
                    if used[i]:
                        parts[-1].add(i)
                        if v not in reached:
                            reached.add(v)
                            todo.append(v)
            left -= parts[-1]
            if not left:
                return parts
            # (every other part is conserved at all its nodes, so everything in it is reached from any of its nodes)
            parts.append(set())
            u = self.tail[min(left)]
            reached.add(u)
            todo = [u]

    def _path(self, sources, targets, costs: list, bound: float = float("inf")):
        """A cheapest sequence of arcs from one of the nodes `sources` to one of `targets`, of cost at most `bound`, for the costs (not negative) of the arcs, or `None`."""
        distance, last, heap = {u: 0.0 for u in sources}, {}, [(0.0, u) for u in sources]
        done = set()
        while heap:
            d, u = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            if u in targets:
                arcs = []
                while u in last:
                    a, u = last[u]
                    arcs.append(a)
                return arcs[::-1]
            for a, v in self.arcs_from[u]:
                new = d + costs[a]
                if new <= bound and new < distance.get(v, float("inf")):
                    distance[v] = new
                    last[v] = (a, u)
                    heapq.heappush(heap, (new, v))
        return None

    def _connect(self, x, weight, residual, low):
        """
        Makes the walk `x` of the given weight connected; `residual`: without this walk. Every separate part is dropped, or connected by a detour. Returns `None` if this
        fails.
        """
        parts = self._parts(x)
        for part in parts[1:]:
            if part <= parts[0]:  # (connected by the detour of another part)
                continue
            chains = list(part)
            dropped = x.copy()
            dropped[chains] = 0
            can_drop, bound = not low[chains].any(), float("inf")
            before = residual - weight * self._explained(x)
            if can_drop:  # (the detour must cost less than dropping the part)
                bound = self._cost_of(residual - weight * self._explained(dropped)) - self._cost_of(before)
            if bound > 0:
                # The detour goes from a node of the walk to one of the part, and back; it only adds traversals
                sources, targets, joined = {self.source} | {self.head[i] for i in parts[0]}, {self.tail[i] for i in part}, x.copy()
                for _ in range(2):
                    more = np.maximum(self._chain_costs(residual - weight * self._explained(joined), np.array([weight]))[:, 0], 0)
                    more[joined >= self.limit] = np.inf
                    arcs = self._path(sources, targets, more.tolist() + [float("inf")] * self.number, min(bound, 1e300))
                    if arcs is None:
                        joined = None
                        break
                    joined = joined + self._direction(arcs)
                    sources, targets = {self.head[arcs[-1]]}, {self.tail[arcs[0]]}
                if joined is not None and (joined <= self.limit).all() and (
                        not can_drop or self._cost_of(residual - weight * self._explained(joined)) < self._cost_of(before) + bound):
                    x = joined
                    parts[0] = self._parts(x)[0]
                    continue
            if not can_drop:
                return None
            x = dropped
        return x if len(self._parts(x)) == 1 else None

    def _best_walks(self, residual, start, weights, low, end) -> list:
        """
        For every weight, a good walk for the residual (without any walk in its place), by cancelling negative cycles from the walk `start`. Returns a list of `(cost, weight,
        multiplicities)`; `low`: lower limits of the multiplicities.
        """
        J = len(weights)
        X = np.repeat(start[:, None], J, axis=1)
        weights = np.asarray(weights, dtype=np.float64)
        active = np.flatnonzero(weights > 0)
        R = residual[:, None] - weights * X[self.chain_of]
        tolerance = self._tolerance(self.cost(residual))
        for _ in range(20 * self.nodes):
            if len(active) == 0 or time.perf_counter() >= end:
                break
            Y, w = X[:, active], weights[active]
            more, less = self._chain_costs(R[:, active], w), self._chain_costs(R[:, active], -w)
            more[Y >= self.limit[:, None]] = np.inf
            less[Y <= low[:, None]] = np.inf
            still = []
            for j, cycle in zip(active.tolist(), self._negative_cycles(more, less, tolerance)):
                if cycle is None:
                    continue
                direction = self._direction(cycle[1])
                steps = self._largest_step(X[:, j], direction, low, self.limit)
                d = self._explained(direction)
                step = 1 if steps <= 1 else self._best_integer_step(R[:, j], weights[j] * d, self.factor, 1, steps)
                X[:, j] += step * direction
                R[:, j] -= step * weights[j] * d
                still.append(j)
            active = np.array(still, dtype=np.int64)
        result = []
        for j in range(J):
            x = X[:, j]
            if len(self._parts(x)) > 1:
                x = self._connect(x, weights[j], residual, low)
                if x is None:
                    continue
            result.append((self._cost_of(residual - weights[j] * self._explained(x)), float(weights[j]), x))
        return result

    def _weights(self, residual, x, number):
        """Some weights to try for the residual: its values, also divided by the multiplicities of the walk `x`."""
        values = residual[(residual > 0) & (self.factor > 0)]
        multiplicity = np.maximum(1, self._explained(x))[(residual > 0) & (self.factor > 0)]
        values = np.concatenate([values, (values / multiplicity)[multiplicity > 1]])
        if self.integer:
            values = np.rint(values)
        values = np.unique(values[(values > 0) & (values <= self.max_weight)])
        if len(values) > number:
            values = np.array(sorted(self.random.sample(values.tolist(), number)))
        return values

    def _replace(self, residual, x, weight, low, needs_weight, end, weights=None):
        """
        The best replacement `(cost, weight, multiplicities)` found of the walk `x`, for the residual without it: over several weights (or the given ones); then the weight and
        the walk are improved in turns.
        """
        least = self.min_weight if needs_weight else 0
        given = weights is not None
        if not given:
            weights = np.unique(np.append(self._weights(residual, x, MAX_WEIGHTS), weight))
        weights = np.unique(np.maximum(weights, least))
        found = self._best_walks(residual, x, weights, low, end)
        if not found:
            return None
        best = min(found, key=lambda option: option[0])
        while not given and time.perf_counter() < end:
            new_weight = self._best_weight(residual, best[2], least)
            if new_weight == best[1]:
                break
            cost = self._cost_of(residual - new_weight * self._explained(best[2]))
            if cost < best[0]:
                best = (cost, new_weight, best[2])
            found = self._best_walks(residual, best[2], [new_weight], low, end) if new_weight > 0 else []
            if not found or found[0][0] >= best[0] - self._tolerance(best[0]):
                break
            best = found[0]
        return best

    # ------------------------------------------------------------------ subset constraints
    def _covers(self, X, weights):
        """`[j, i]`: whether walk `i` covers constraint `j`."""
        return (self.contains @ (X > 0) >= self.needed[:, None]) & (weights >= self.min_weight - 1e-12)

    def _satisfied(self, X, weights) -> bool:
        if self.must is not None and not X[self.must].any(axis=1).all():
            return False
        return len(self.constraints) == 0 or bool(self._covers(X, weights).any(axis=1).all())

    def _choose(self, j, x=None) -> list:
        """Chains of constraint `j` that suffice to cover it (among those used by `x`, if given), a random choice if not all are needed."""
        chains = [(i, count) for i, count in self.constraints[j][0].items() if x is None or x[i] > 0]
        total = sum(count for _, count in chains)
        self.random.shuffle(chains)
        result = []
        for i, count in chains:
            if total - count >= self.needed[j]:
                total -= count
            else:
                result.append(i)
        return result

    def _lower_limits(self, X, weights, must=True):
        """
        `(L, needs)`: the lower limits of the multiplicities of all walks, and whether a walk needs the minimum weight, so that the constraints stay satisfied if one walk
        changes. Without `must`: if one walk gets what another one loses (then a chain stays used, but a constraint of several chains may be divided).
        """
        L, needs = np.zeros_like(X), np.zeros(X.shape[1], dtype=bool)
        if must and self.must is not None:
            used = X > 0
            L[used & (self.must & (used.sum(axis=1) == 1))[:, None]] = 1
        if self.constraints:
            covers = self._covers(X, weights)
            for j in np.flatnonzero(covers.sum(axis=1) == 1).tolist():
                i = int(covers[j].argmax())
                needs[i] = True
                if must or len(self.constraints[j][0]) > 1:
                    L[self._choose(j, X[:, i]), i] = 1
        return L, needs

    def _lead_through(self, x, low):
        """Changes the walk `x` by cycles of the residual graph so that it uses all chains with a lower limit 1, or returns `None`."""
        x = x.copy()
        for i in np.flatnonzero(low > x).tolist():
            if x[i] > 0:
                continue
            costs = np.concatenate([np.where(x < self.limit, 1.0, np.inf), np.where(x > np.minimum(low, x), 0.5, np.inf)])
            costs[self.number + i] = np.inf
            arcs = [] if self.head[i] == self.tail[i] else self._path({self.head[i]}, {self.tail[i]}, costs.tolist(), 1e300)
            if arcs is None:
                return None
            x = x + self._direction(arcs + [i])
            if (x < 0).any() or (x > self.limit).any():
                return None
        if (x < low).any():
            return None
        if len(self._parts(x)) > 1:
            x = self._connect(x, 0.0, np.zeros(len(self.flow)), low)
        return x

    # ------------------------------------------------------------------ all walks
    def _descend(self, X, weights, residual, cost, end):
        """The moves, until none of them improves the solution. Changes the arrays `X`, `weights`, `residual`; returns the cost."""
        k = X.shape[1]
        while time.perf_counter() < end:
            cost = self._improve_weights(X, weights, residual, cost)
            new_cost = self._cycle_moves(X, weights, residual, cost, end)
            if self.constraints and new_cost >= cost - self._tolerance(cost):
                new_cost = self._cycle_moves(X, weights, residual, cost, end, True)
            if new_cost < cost - self._tolerance(cost):
                cost = new_cost
                continue
            improved = False
            for i in self.random.sample(range(k), k):
                if time.perf_counter() >= end:
                    break
                low, needs = self._lower_limits(X, weights)
                without = residual + weights[i] * self._explained(X[:, i])
                found = self._replace(without, X[:, i], weights[i], low[:, i], needs[i], end)
                if found is None:
                    continue
                new = without - found[1] * self._explained(found[2])
                new_cost = self.cost(new)
                if new_cost < cost - self._tolerance(cost):
                    X[:, i], weights[i], residual[:], cost = found[2], found[1], new, new_cost
                    improved = True
            if not improved:
                break
        return cost

    def _improve_weights(self, X, weights, residual, cost):
        """The best weights for the walks: one walk, or two walks (a transfer), at a time; for squares, first all together."""
        k = X.shape[1]
        M = self._explained(X).astype(np.float64)
        _, needs = self._lower_limits(X, weights)
        least = np.where(needs, self.min_weight, 0.0)
        if self.squared:
            cost = self._refit(M, weights, residual, cost, least)
        moves = [(i, None) for i in range(k)] + [(i, j) for i in range(k) for j in range(i)]
        self.random.shuffle(moves)
        for i, j in moves:
            direction = M[:, i] if j is None else M[:, i] - M[:, j]
            low = least[i] - weights[i] if j is None else max(least[i] - weights[i], weights[j] - self.max_weight)
            high = self.max_weight - weights[i] if j is None else min(self.max_weight - weights[i], weights[j] - least[j])
            if low > high:
                continue
            if self.integer:
                step = self._best_integer_step(residual, direction, self.factor, math.ceil(low), math.floor(high))
            else:
                step = min(high, max(low, self._best_step(residual, direction, self.factor)))
            if step == 0:
                continue
            new = residual - step * direction
            new_cost = self.cost(new)
            if new_cost < cost - self._tolerance(cost):
                old = weights.copy()
                weights[i] += step
                if j is not None:
                    weights[j] -= step
                if not self._satisfied(X, weights):
                    weights[:] = old
                    continue
                residual[:], cost = new, new_cost
        return cost

    def _refit(self, M, weights, residual, cost, least):
        """Squares: all weights together (rounded, for integer weights), if this is better."""
        scaled = M.T * self.factor
        matrix, gradient = scaled @ M, scaled @ residual
        new, free = weights.copy(), np.ones(len(weights), dtype=bool)
        while free.any():
            step = np.linalg.lstsq(matrix[np.ix_(free, free)], (gradient - matrix @ (new - weights))[free], rcond=None)[0]
            trial = new[free] + step
            if (trial >= least[free]).all():
                new[free] = trial
                break
            index = np.flatnonzero(free)[trial < least[free]]
            new[index] = least[index]
            free[index] = False
        new = np.minimum(new, self.max_weight)
        if self.integer:
            new = np.minimum(np.rint(new), math.floor(self.max_weight + 1e-9))
        new_residual = residual - M @ (new - weights)
        new_cost = self.cost(new_residual)
        if new_cost < cost - self._tolerance(cost):
            weights[:], residual[:] = new, new_residual
            return new_cost
        return cost

    def _cycle_moves(self, X, weights, residual, cost, end, free=False):
        """
        Negative cycles for one walk or two walks: the best cycle found for every walk and pair, applied if it is still an improvement. With `free`, the constraints are only
        checked at the end of a move, so that a constraint can change from one walk to the other.
        """
        k = X.shape[1]
        # (if one walk gets what the other one loses, no chain is left by both)
        limits = lambda: [np.zeros_like(X)] * 2 if free else [self._lower_limits(X, weights, must)[0] for must in (True, False)]
        low, low_exchange = limits()
        can_more, can_less, can_give = X < self.limit[:, None], X > low, X > low_exchange
        first, second = np.triu_indices(k, 1)
        swap = weights[first] < weights[second]
        first, second = np.where(swap, second, first), np.where(swap, first, second)
        differ, both = weights[first] > weights[second], weights[second] > 0
        single = np.flatnonzero(weights > 0)
        delta = np.concatenate([weights[single], (weights[first] - weights[second])[differ], (weights[first] + weights[second])[both]])
        if len(delta) == 0:
            return cost
        more, less = self._chain_costs(residual, delta), self._chain_costs(residual, -delta)
        a, b, c, d = first[differ], second[differ], first[both], second[both]
        more[~np.concatenate([can_more[:, single], can_more[:, a] & can_give[:, b], can_more[:, c] & can_more[:, d]], axis=1)] = np.inf
        less[~np.concatenate([can_less[:, single], can_give[:, a] & can_more[:, b], can_less[:, c] & can_less[:, d]], axis=1)] = np.inf
        moves = [((i, 1),) for i in single.tolist()] + [((i, 1), (j, -1)) for i, j in zip(a.tolist(), b.tolist())] + [((i, 1), (j, 1)) for i, j in zip(c.tolist(), d.tolist())]
        found = [(cycle, move) for cycle, move in zip(self._negative_cycles(more, less, self._tolerance(cost), k), moves) if cycle is not None]
        found.sort(key=lambda option: option[0][0])
        for (_, cycle), move in found:
            if time.perf_counter() >= end:
                break
            direction = self._direction(cycle)
            least = low if sum(sign for _, sign in move) else low_exchange
            step = min(self._largest_step(X[:, i], sign * direction, least[:, i], self.limit) for i, sign in move)
            if step < 1:
                continue
            change = sum(sign * weights[i] for i, sign in move) * self._explained(direction)
            step = 1 if step == 1 else self._best_integer_step(residual, change, self.factor, 1, step)
            if self.cost(residual - step * change) >= cost - self._tolerance(cost):
                continue
            old = X[:, [i for i, _ in move]].copy()
            new, failed = residual.copy(), False
            for i, sign in move:
                without = new + weights[i] * self._explained(X[:, i])
                x = X[:, i] + step * sign * direction
                if len(self._parts(x)) > 1:
                    x = self._connect(x, weights[i], without, least[:, i])
                    if x is None:
                        failed = True
                        break
                X[:, i] = x
                new = without - weights[i] * self._explained(x)
            new_cost = self.cost(new)
            if failed or new_cost >= cost - self._tolerance(cost) or not self._satisfied(X, weights):
                X[:, [i for i, _ in move]] = old
                continue
            residual[:], cost = new, new_cost
            if (self.constraints or self.must is not None) and not free:
                low, low_exchange = limits()
        return cost

    def _kick(self, X, weights, residual, end) -> bool:
        """Takes out two or three walks, and puts them back one after the other. Returns whether the constraints are satisfied."""
        k = X.shape[1]
        removed = self.random.sample(range(k), min(k, self.random.choice((2, 2, 3))))
        moved = self.random.choice(self.long) if self.long and k > 1 and self.random.random() < 0.5 else None  # (a constraint that another walk will cover)
        if moved is not None:
            covering = self.random.choice(np.flatnonzero(self._covers(X, weights)[moved]).tolist())
            removed = [covering] + [i for i in removed if i != covering][:max(1, len(removed) - 1)]
        low, needs = np.zeros((self.number, len(removed)), dtype=np.int64), [False] * len(removed)
        others = np.ones(k, dtype=bool)
        others[removed] = False
        if self.must is not None:  # (a chain stays with a walk that used it)
            for i in np.flatnonzero(self.must & ~X[:, others].any(axis=1)).tolist():
                low[i, self.random.choice([r for r, j in enumerate(removed) if X[i, j] > 0])] = 1
        if self.constraints:
            covers = self._covers(X, weights)
            for j in np.flatnonzero(~covers[:, others].any(axis=1)).tolist():  # (the other constraints stay with a walk that covered them)
                options = [r for r, i in enumerate(removed) if (i != covering if j == moved else covers[j, i])]
                r = self.random.choice(options)
                low[self._choose(j, None if j == moved else X[:, removed[r]]), r] = 1
                needs[r] = True
            if moved is not None:
                for r, i in enumerate(removed):
                    x = self._lead_through(X[:, i], low[:, r])
                    if x is None:
                        return False
                    residual += weights[i] * (self._explained(X[:, i]) - self._explained(x))
                    X[:, i] = x
        for i in removed:
            residual += weights[i] * self._explained(X[:, i])
            weights[i] = 0
        for r, i in enumerate(removed):
            given = None
            if r < len(removed) - 1:
                given = self._weights(residual, X[:, i], 1)
                if len(given) == 0:
                    given = None
            found = self._replace(residual, X[:, i], 0.0, low[:, r], needs[r], end, given)
            if found is None:
                return False
            _, weights[i], X[:, i] = found
            residual -= weights[i] * self._explained(X[:, i])
        return self._satisfied(X, weights)

    def _first_solution(self, k, end):
        """
        Multiplicities and weights of `k` walks that satisfy the constraints, or `None`: every constraint is given to a walk, which is led through its edges, in a random order; first
        to one that already has a constraint, if possible.
        """
        any_walk = self._direction(self._path({self.source}, {self.sink}, [1.0] * self.number + [float("inf")] * self.number, 1e300))
        while True:
            X, low = np.repeat(any_walk[:, None], k, axis=1), np.zeros((self.number, k), dtype=np.int64)
            weights = np.zeros(k)
            for j in self.random.sample(range(len(self.constraints)), len(self.constraints)):
                if self._covers(X, weights)[j].any():
                    i = int(self._covers(X, weights)[j].argmax())
                    low[self._choose(j, X[:, i]), i] = 1
                    continue
                needed = self._choose(j)
                for i in range(min(k, np.count_nonzero(weights) + 1)):
                    new_low = low[:, i].copy()
                    new_low[needed] = 1
                    x = self._lead_through(X[:, i], new_low)
                    if x is not None:
                        X[:, i], low[:, i], weights[i] = x, new_low, max(self.min_weight, 1e-300)
                        break
                else:
                    break
            weights[weights < self.min_weight] = 0
            if self._satisfied(X, weights):
                return X, weights
            if time.perf_counter() >= end:
                return None

    def cover(self, k: int, needed, end):
        """
        Multiplicities of `k` walks that use all chains in the mask `needed`, or `None` if none were found. The chains between the strongly connected components and the
        components with a needed chain are covered by paths (a minimum flow); then every needed chain in a component is added to a walk that visits the component.
        """
        H = nx.DiGraph(zip(self.tail, self.head))
        H.add_nodes_from((self.source, self.sink))
        component = {v: c for c, nodes in enumerate(nx.strongly_connected_components(H)) for v in nodes}
        # The nodes (0, c) and (1, c): entering and leaving the component c; (2, i): the chain i between two components
        D = nx.DiGraph()
        for c in set(component.values()):
            D.add_edge((0, c), (1, c), l=0, u=graphutils.bigNumber, c=0)
        for i, (u, v) in enumerate(zip(self.tail, self.head)):
            if component[u] == component[v]:
                D.edges[(0, component[u]), (1, component[u])]["l"] |= int(needed[i])
            else:
                D.add_edge((1, component[u]), (2, i), l=int(needed[i]), u=graphutils.bigNumber, c=0)
                D.add_edge((2, i), (0, component[v]), l=0, u=graphutils.bigNumber, c=0)
        start, stop = (0, component[self.source]), (1, component[self.sink])
        D.add_edge("s", start, l=0, u=k, c=1)
        flow = graphutils.min_cost_flow(D, "s", stop)[1]
        if flow is None:
            return None
        paths = []
        while flow["s"][start] > 0.5:
            flow["s"][start] -= 1
            u, x, at = start, np.zeros(self.number, dtype=np.int64), self.source
            while True:
                if u[0] == 2:  # (first go to the tail of the chain inside its component)
                    arcs = self._path({at}, {self.tail[u[1]]}, [1.0] * self.number + [float("inf")] * self.number, 1e300)
                    x += self._direction([*arcs, u[1]])
                    at = self.head[u[1]]
                if u == stop:
                    break
                v = next(v for v, units in flow[u].items() if units > 0.5)
                flow[u][v] -= 1
                u = v
            if at != self.sink:
                x += self._direction(self._path({at}, {self.sink}, [1.0] * self.number + [float("inf")] * self.number, 1e300))
            paths.append(x)
        if not 0 < len(paths) <= k:
            return None
        X = np.stack(paths + [paths[0]] * (k - len(paths)), axis=1)
        for i in np.flatnonzero(needed & ~(X > 0).any(axis=1)).tolist():
            if (X[i] > 0).any():  # (on the way to another chain)
                continue
            nodes = {v for v, c in component.items() if c == component[self.tail[i]]}
            visits = [j for j in range(len(paths)) if any(X[a, j] > 0 and (self.tail[a] in nodes or self.head[a] in nodes) for a in range(self.number))]
            for j in self.random.sample(visits, len(visits)):
                low = (needed & (X[:, j] > 0) & (np.count_nonzero(X, axis=1) == 1)).astype(np.int64)  # (the chains covered by this walk only stay)
                low[i] = 1
                x = self._lead_through(X[:, j], low) if time.perf_counter() < end else None
                if x is not None:
                    X[:, j] = x
                    break
            else:
                return None
        return X if (X <= self.limit[:, None]).all() else None

    def multiplicities(self, walk: list):
        """The multiplicities of the chains in a walk (list of nodes from the source to the sink)."""
        x = np.zeros(self.number, dtype=np.int64)
        for e in zip(walk, walk[1:]):
            i = self.position[e]
            if self.chains[i][0] == e:
                x[i] += 1
        return x

    def walk(self, x) -> list:
        """The nodes of a walk with the multiplicities `x` (an Eulerian walk, by the algorithm of Hierholzer)."""
        left = x.tolist()
        outgoing = [list(arcs) for arcs in self.outgoing]
        stack, order = [(self.source, None)], []
        while stack:
            u, i = stack[-1]
            while outgoing[u] and left[outgoing[u][-1][0]] == 0:
                outgoing[u].pop()
            if outgoing[u]:
                j, v = outgoing[u][-1]
                left[j] -= 1
                stack.append((v, j))
            else:
                stack.pop()
                order.append(i)
        chains = [i for i in reversed(order) if i is not None]
        return [self.chains[chains[0]][0][0]] + [v for i in chains for _, v in self.chains[i]]

    def run(self, k: int, time_limit: float, start: tuple = None, target: float = 0) -> tuple:
        """
        Searches for at most `time_limit` seconds, or until it stagnates, or until the cost is at most `target` (a lower bound). `start`: `(walks, weights)` of a
        solution with at most `k` walks (lists of nodes from the source to the sink); without it, the search finds one. Returns `(cost, walks, weights)`, with `k` walks, or
        `None` if there are constraints that the start does not satisfy, or no start was found.
        """
        begin = time.perf_counter()
        end = begin + time_limit
        if start is None:
            first = self._first_solution(k, end)
            if first is None:
                return None
            X, weights = first
        else:
            walks, weights = list(start[0]), list(start[1])
            X = np.stack([self.multiplicities(walk) for walk in walks + [walks[0]] * (k - len(walks))], axis=1)
            weights = np.array(weights + [0] * (k - len(weights)), dtype=np.float64)
        if not self._satisfied(X, weights):
            return None
        residual = self.flow - self._explained(X) @ weights
        best = (self.cost(residual), X.copy(), weights.copy())
        cost = self._descend(X, weights, residual, best[0], end)
        if cost < best[0]:
            best = (cost, X.copy(), weights.copy())
        current = (cost, X, weights, residual)
        self.kicks = last_improvement = last_restart = 0
        improved, known = time.perf_counter(), best[0]
        while time.perf_counter() < end and self.kicks < max(STAGNATION_KICKS * k, 2 * last_improvement) and best[0] > target:
            if best[0] < known:
                improved, known = time.perf_counter(), best[0]
            elif time.perf_counter() - improved > improved - begin + self.patience:
                break
            self.kicks += 1
            if self.long and self.kicks - max(last_improvement, last_restart) > RESTART_KICKS:
                # Another assignment of the constraints to the walks
                last_restart, first = self.kicks, self._first_solution(k, end)
                if first is not None:
                    X, weights = first
                    residual = self.flow - self._explained(X) @ weights
                    current = (self._descend(X, weights, residual, self.cost(residual), end), X, weights, residual)
                    if current[0] < best[0]:
                        best, last_improvement = (current[0], X.copy(), weights.copy()), self.kicks
            X, weights, residual = (array.copy() for array in current[1:])
            if not self._kick(X, weights, residual, end):
                continue
            cost = self._descend(X, weights, residual, self.cost(residual), end)
            if cost < best[0]:
                best = (cost, X.copy(), weights.copy())
                last_improvement = self.kicks
            if cost < current[0] - self._tolerance(cost):
                last_restart = self.kicks
            if cost <= current[0] or self.random.random() < 0.02:
                current = (cost, X, weights, residual)
            if self.kicks % 200 == 0:
                current = (best[0], best[1], best[2], self.flow - self._explained(best[1]) @ best[2])
                last_restart = self.kicks
        number = int if self.integer else float
        return best[0], [self.walk(x) for x in best[1].T], [number(w) for w in best[2]]

"""
A local search for a good solution of `kLeastAbsErrors` (option `optimize_with_loss_local_search`): it gives an **upper bound** U on the
optimum, from which the flow trust (`flowpaths/utils/flowtrust.py`) derives the edges and paths of all optimal solutions. The closer U is to
the optimum, the more variables are fixed, so the search saves much more time than it costs on hard instances. It never affects the
correctness: the model evaluates the solution itself, and only uses its objective value as U, and the solution as a start for the solver.

**Move.** Take out one of the $k$ paths. Let $r$ be the residual (the flow minus what the other paths explain). The best path $P$ with the
best weight $w$ for this residual minimises $\\sum_{e \\in P} c_e(|r_e - w| - |r_e|)$. For a fixed $w$ this is a shortest path in the DAG. For a
fixed $P$ the cost is convex and piecewise linear in $w$, with breakpoints at the values $r_e$. So **the best pair is found exactly** by one
shortest path for every positive value of the residual (all of them at once, with numpy). The search repeats this for every path until no single
path can be improved.

**Kick.** Two or three paths are taken out and put back one after the other, all but the last one with a random value of the residual as weight.
Then the moves are repeated; the new solution is kept if it is not worse (and rarely if it is).
"""

import random
import time

import networkx as nx
import numpy as np

# At most this many weights are tried in one move (otherwise evenly spaced ones among the sorted values)
MAX_WEIGHTS = 256
# The search stops early if the last improvement was before a fraction 1 / STAGNATION_FACTOR of the elapsed time, but not in the first
# STAGNATION_MIN_TIME seconds
STAGNATION_FACTOR = 2.0
STAGNATION_MIN_TIME = 0.3


class LossLocalSearch:
    """
    The search on the DAG `G` with one source and one sink. `terms[e] = (f, c)`: the edge `e` costs `c * |f - explained|` (the other edges cost
    nothing); `max_weight`: the largest weight of a path; `integer`: whether the weights must be integers.
    """

    def __init__(self, G: nx.DiGraph, source, sink, terms: dict, max_weight: float = float("inf"), integer: bool = True, seed: int = 0):
        self.edges = list(G.edges)
        self.position = {e: i for i, e in enumerate(self.edges)}
        exact = all(float(x).is_integer() for f, c in terms.values() for x in (f, c))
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
        self.incoming = [[(self.position[u, v], index[u]) for u in G.predecessors(v) if u in useful] for v in order]
        self.sink = index[sink]
        self.kicks = 0

    def cost(self, residual) -> float:
        return (self.factor * np.abs(residual)).sum().item()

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

    def best_path(self, residual, weights):
        """`(change of the cost, weight, positions of the edges)` of the best path with a weight in `weights`."""
        change = self.factor[:, None] * (np.abs(residual[:, None] - weights[None, :]) - np.abs(residual)[:, None])
        distance = [None] * len(self.incoming)
        choice = [None] * len(self.incoming)
        for v, incoming in enumerate(self.incoming):
            if len(incoming) == 0:
                distance[v] = np.zeros(len(weights), dtype=change.dtype)
            elif len(incoming) == 1:
                e, u = incoming[0]
                distance[v] = distance[u] + change[e]
            else:
                candidates = np.stack([distance[u] + change[e] for e, u in incoming])
                choice[v] = candidates.argmin(axis=0)
                distance[v] = candidates.min(axis=0)
        j = int(distance[self.sink].argmin())
        path = []
        v = self.sink
        while self.incoming[v]:
            e, u = self.incoming[v][0 if choice[v] is None else int(choice[v][j])]
            path.append(e)
            v = u
        return distance[self.sink][j].item(), weights[j].item(), path[::-1]

    def _insert(self, solution, i, residual, weights=None) -> float:
        """Path `i` becomes the best one for the residual (weight 0 if none is better than nothing), which is updated. Returns the change."""
        forced = weights is not None
        weights = self._weights(residual) if weights is None else weights
        if len(weights) == 0:
            solution[i] = (0, solution[i][1])
            return 0
        change, weight, path = self.best_path(residual, weights)
        if change >= 0 and not forced:
            solution[i] = (0, path)
            return 0
        solution[i] = (weight, path)
        residual[path] -= weight
        return change

    def _descend(self, solution, residual, cost, end):
        """Improves one path after the other, until no single path can be improved. Returns the residual and the cost."""
        todo = list(range(len(solution)))
        self.random.shuffle(todo)
        position = 0
        while position < len(todo) and time.perf_counter() < end:
            i = todo[position]
            old = solution[i]
            without = residual.copy()
            without[old[1]] += old[0]
            new_cost = self.cost(without) + self._insert(solution, i, without)
            if new_cost < cost - 1e-9 * max(1, abs(cost)):
                residual, cost = without, new_cost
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
        solution with at most `k` paths (lists of nodes from the source to the sink). Returns `(cost, paths, weights)`, with `k` paths.
        """
        begin = time.perf_counter()
        end = begin + time_limit
        any_path = self.best_path(self.flow, np.zeros(1, dtype=self.flow.dtype))[2]
        solution = []
        if start is not None:
            if self.flow.dtype == np.int64 and not all(float(weight).is_integer() for weight in start[1]):
                self.flow, self.factor = self.flow.astype(np.float64), self.factor.astype(np.float64)
            number = int if self.flow.dtype == np.int64 else float
            for path, weight in zip(*start):
                solution.append((number(weight), [self.position[e] for e in zip(path, path[1:])]))
        residual = self._residual(solution)
        while len(solution) < k:
            solution.append((0, any_path))
            self._insert(solution, len(solution) - 1, residual)
        residual, cost = self._descend(solution, residual, self.cost(residual), end)
        best = (cost, list(solution))
        current = (cost, solution, residual)
        last_improvement = time.perf_counter() - begin
        while time.perf_counter() < min(end, begin + max(STAGNATION_MIN_TIME, STAGNATION_FACTOR * last_improvement)) and best[0] > target:
            self.kicks += 1
            solution, residual = list(current[1]), current[2].copy()
            removed = self.random.sample(range(k), min(k, self.random.choice((2, 2, 3))))
            for i in removed:
                residual[solution[i][1]] += solution[i][0]
            for i in removed[:-1]:
                weights = self._weights(residual)
                if len(weights) > 0:
                    chosen = self.random.randrange(len(weights))
                    self._insert(solution, i, residual, weights[chosen:chosen + 1])
                else:
                    solution[i] = (0, solution[i][1])
            self._insert(solution, removed[-1], residual)
            residual, cost = self._descend(solution, residual, self.cost(residual), end)
            if cost < best[0]:
                best = (cost, list(solution))
                last_improvement = time.perf_counter() - begin
            if cost <= current[0] or self.random.random() < 0.02:
                current = (cost, solution, residual)
            if self.kicks % 200 == 0:  # back to the best solution
                current = (best[0], list(best[1]), self._residual(best[1]))
        paths = [[self.edges[path[0]][0]] + [self.edges[e][1] for e in path] for _, path in best[1]]
        return best[0], paths, [weight for weight, _ in best[1]]

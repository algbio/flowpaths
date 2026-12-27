"""
Flow trust: what every optimal solution of an error model must do, read off the flows of cost at most U
(options `optimize_with_flow_trusted_edges`, `optimize_with_flow_trusted_paths`, `optimize_with_flow_intervals` and
`optimize_with_nearest_flow_certificate` of
[k-Least Absolute Errors](k-least-absolute-errors.md), [k-Least Squares](k-least-squares.md) and their versions with cycles).

**Relaxation.** The flow $x$ explained by $k$ weighted paths (walks) is a non-negative flow of the graph $G$ (conserved at every
node except the global source and sink), integral if the weights are integers. The objective of the solution is
$\\sum_e \\varphi_e(x_e)$, with $\\varphi_e(x) = c_e |f_e - x|$ or $c_e (f_e - x)^2$, plus the (non-negative) penalties of the used
additional edges. Let $\\psi_e \\leq \\varphi_e$ be convex piecewise-linear functions, and let $U \\geq OPT$. Then the explained
flow of every optimal solution is in $F(U)$ = the set of the flows (integral, if the weights are) with
$\\sum_e \\psi_e(x_e) \\leq U$. Therefore, for every edge $e$:

- *trusted edge*: if $x_e > 0$ for all $x \\in F(U)$, then every optimal solution uses $e$ with a path of positive weight;
- *safe path* (acyclic graphs): the excess of a path $P$ is the flow of its first edge minus the flow leaving $P$ at its internal
  nodes. A flow of positive excess on $P$ has $P$ in some path of every decomposition. So if the excess is positive for
  all $x \\in F(U)$, then $P$ is contained in a path of positive weight of every optimal solution;
- *interval*: the explained flow of $e$ is in $[\\min x_e, \\max x_e]$ over $F(U)$;
- *certificate*: if $U = \\min_x \\sum_e \\psi_e(x_e)$ over all flows, then a solution of objective $U$ is optimal, for every $k$.

Neither $k$ nor the constraints of the model are used: they only remove solutions.

**Method.** `NearestFlow` solves $\\min \\sum_e \\psi_e(x_e)$ once, as a convex minimum-cost flow, with successive shortest paths in
the residual network. For an edge $e = (u, v)$ with $x_e > 0$, the cheapest flow with less flow on $e$ is obtained by re-routing
the flow of $e$, by shortest paths from $u$ to $v$ in the residual network without $e$. The lengths $d_1 \\leq d_2 \\leq \\dots$ of the
successive shortest paths do not decrease, so after re-routing a part of the flow, (cost so far) + (rest) $\\cdot d_i$ is a lower
bound of the final cost: usually the first path already exceeds the budget $U$ and proves that $e$ is trusted, and
Dijkstra's algorithm can stop as soon as its radius exceeds the budget. Adding flow to $e$ (upper end of the interval) is
symmetric, with shortest paths from $v$ to $u$. For a path $P$, the condition excess$(P) \\leq 0$ is moved to the cost with a
penalty $p \\geq 0$, which again gives a convex minimum-cost flow, whose minimum is a lower bound for every $p$ (see
`NearestFlow.path_is_safe()`).

**Numerical safety.** All computations are on Python integers: the flow values, scaling factors and breakpoints are finite
floating-point numbers, thus rationals whose denominator is a power of two, and are multiplied by a common denominator. The
minimum cost, the distances and the comparisons with $U$ are exact, and no edge can be trusted because of rounding. (HiGHS is
called only for a start of the nearest flow of functions with many breakpoints; the result is exact from any start.) Only $U$
itself is computed in floating point; it is enlarged by a relative slack before the comparison (see
`objectivebound.objective_upper_bound_with_slack`).

**Time.** Every answer is proven separately, so the computation can stop at any time (`deadline`): the edges already decided stay valid.
"""

import heapq
import math
import time
from bisect import bisect_left, bisect_right
from fractions import Fraction

from .logging import logger

# The nearest flow starts from the solution of a linear program if the costs have at least this many linear pieces
LP_START_MIN_SEGMENTS = 200

# With float weights, the ends of the intervals of the flow are rounded outwards to multiples of (at most) the inverse of this number
INTERVAL_RESOLUTION = 1024

# The largest number of penalties tried for one path (see `NearestFlow.path_is_safe()`)
MAX_PENALTIES = 8


def _exact(value):
    """The exact value of a finite number: an integer, or a Fraction."""
    value = Fraction(value)
    return value.numerator if value.denominator == 1 else value


def _half(value):
    return value // 2 if isinstance(value, int) and value % 2 == 0 else Fraction(value) / 2


# ------------------------------------------------------------------ the cost functions
# A convex piecewise-linear function on x >= 0 is a triple (value at 0, breakpoints, slopes) of exact numbers: the slope is
# slopes[i] between breakpoints[i - 1] and breakpoints[i]; the breakpoints are positive and increasing, the slopes increasing.

def evaluate(function: tuple, x):
    """The value at x >= 0 of a cost function."""
    value, breakpoints, slopes = function
    previous = 0
    for b, s in zip(breakpoints, slopes):
        if b >= x:
            return value + s * (x - previous)
        value += s * (b - previous)
        previous = b
    return value + slopes[-1] * (x - previous)


def absolute_error(flow_value, factor=1) -> tuple:
    """The cost function factor * |flow_value - x|."""
    c, f = _exact(factor), _exact(flow_value)
    return (c * f, [f], [-c, c]) if f > 0 else (0, [], [c])


def tangents_of_square(flow_value, factor, points) -> tuple:
    """
    The maximum of the tangents of factor * (flow_value - x)^2 at the given `points` x (exact numbers, at least one non-negative):
    the tangents at p < q intersect at (p + q) / 2.
    """
    c, f = _exact(factor), _exact(flow_value)
    points = sorted(set(points))
    breakpoints, slopes, value = [], [], 0
    for p, q in zip(points, points[1:] + [None]):
        end = None if q is None else _half(p + q)
        if end is not None and end <= 0:
            continue
        if not slopes:
            value = c * (f * f - p * p)
        slopes.append(2 * c * (p - f))
        if end is not None:
            breakpoints.append(end)
    return value, breakpoints, slopes


def tangent_model_of_square(flow_value, factor, residuals) -> tuple:
    """
    The cost of the least-squares models without Gurobi: factor * the maximum of 0 and of the tangents 2 a d - a^2 of d^2 at the
    `residuals` d = flow_value - x = a (the breakpoints of the model).
    """
    f = _exact(flow_value)
    return tangents_of_square(f, factor, {f - _exact(a) for a in residuals} | {f})


def square_at_integers(flow_value: int, factor, centers, ratio: float, max_value: int) -> tuple:
    """
    For an integer x and an integral `flow_value`: a lower bound of factor * (flow_value - x)^2 at all integers x >= 0. It is the maximum
    of the chords between j and j + 1 of the square, for some integers j. (A chord of a convex function is above it only between
    its ends, and there is no integer strictly between j and j + 1.) The chords at i < j intersect at (i + j + 1) / 2, which is
    an integer if i + j is odd: more chords are added so that all breakpoints are integers. The chords are at 0, and at
    geometrically increasing distances, of the given `ratio`, from the `centers`, up to `max_value`.
    """
    c, f = _exact(factor), int(flow_value)
    starts = {0}
    for center in map(int, centers):
        distance = 0
        while distance <= max(center, max_value - center):
            for j in (center + distance, center - 1 - distance):
                if 0 <= j <= max_value:
                    starts.add(j)
            distance = max(distance + 1, math.floor(distance * ratio))
    breakpoints, slopes, previous = [], [], None
    for start in sorted(starts):
        for j in ((start,) if previous is None or (previous + start) % 2 == 1 else (start - 1, start)):
            if previous is not None:
                breakpoints.append((previous + j + 1) // 2)
            slopes.append(c * (2 * (j - f) + 1))
            previous = j
    return c * f * f, breakpoints, slopes


def square_with_tangents(flow_value, factor, centers, ratio: float, max_value) -> tuple:
    """As `square_at_integers()`, for all x >= 0: tangents of the square."""
    f = _exact(flow_value)
    # The points are multiples of a power of two around a thousandth of `max_value`, so that their denominators are small
    step = Fraction(2) ** (math.frexp(max(float(max_value), 1e-30))[1] - 11)
    points = {f, 0}
    for center in centers:
        center = Fraction(math.floor(Fraction(center) / step)) * step
        distance = Fraction(0)
        while distance <= max(center, max_value - center):
            points.update(x for x in (center + distance, center - distance) if 0 <= x <= max_value)
            distance = max(distance + step, math.floor(distance * Fraction(ratio) / step) * step)
    return tangents_of_square(f, factor, points)


def _interpolate_at_integers(function: tuple) -> tuple:
    """The largest convex function equal to `function` at the integers: the breakpoints of the result are integers."""
    value, breakpoints, slopes = function
    if all(b.denominator == 1 for b in breakpoints):
        return function
    points = sorted({math.floor(b) for b in breakpoints} | {math.ceil(b) for b in breakpoints})
    values, i, previous, current = [], 0, 0, value
    for x in points:
        while i < len(breakpoints) and breakpoints[i] <= x:
            current += slopes[i] * (breakpoints[i] - previous)
            previous = breakpoints[i]
            i += 1
        current += slopes[i] * (x - previous)
        previous = x
        values.append(current)
    new_breakpoints, new_slopes = [], [slopes[0]]
    for j, left in enumerate(points):
        slope = slopes[-1] if j + 1 == len(points) else (values[j + 1] - values[j]) / Fraction(points[j + 1] - left)
        if left == 0:
            new_slopes = [slope]
        elif slope != new_slopes[-1]:
            new_breakpoints.append(left)
            new_slopes.append(slope)
    return value, new_breakpoints, new_slopes


def _add(functions: list) -> tuple:
    """The sum of the functions `(value at 0, breakpoints, slopes)`."""
    if len(functions) == 1:
        return functions[0]
    jumps = {}
    for _, breakpoints, slopes in functions:
        for b, s, t in zip(breakpoints, slopes, slopes[1:]):
            jumps[b] = jumps.get(b, 0) + t - s
    breakpoints = sorted(jumps)
    slopes = [sum(function[2][0] for function in functions)]
    for b in breakpoints:
        slopes.append(slopes[-1] + jumps[b])
    return sum(function[0] for function in functions), breakpoints, slopes


class OutOfTime(Exception):
    """The deadline passed."""


class NearestFlow:
    """
    The flows of a graph with a convex piecewise-linear cost (see the module documentation).

    - `edges`: the edges `(u, v)` of the graph; `source` and `sink` are the only nodes without flow conservation.
    - `costs`: for every edge with a cost, its cost function (see above), which must be non-negative (as the errors are; this also
      implies that the last slope is not negative). The other edges are free.
    - `integer`: whether only the integral flows matter (integer weights). The cost functions are then replaced by their
      interpolations at the integers, so that the answers are about the integral flows.
    - `deadline`: a value of `time.perf_counter()`, after which `OutOfTime` is raised.

    The maximal paths whose internal nodes have one incoming and one outgoing edge carry the same flow on all their edges, and are
    one arc of the network, whose cost is the sum of the costs of its edges.
    """

    def __init__(self, edges, source, sink, costs: dict, integer: bool, deadline: float = float("inf")):
        self.deadline = deadline
        self.integer = integer
        edges = list(edges)
        self._build_network(edges, source, sink)
        functions = []
        for chain in self.chains:
            terms = [_interpolate_at_integers(costs[edge]) if integer else costs[edge] for edge in chain if edge in costs]
            functions.append(_add(terms) if terms else (0, [], [0]))
        # The common denominators of the flows and of the slopes
        flow_scale = cost_scale = 1
        for value, breakpoints, slopes in functions:
            flow_scale = math.lcm(flow_scale, *(b.denominator for b in breakpoints))
            cost_scale = math.lcm(cost_scale, *(s.denominator for s in slopes))
        if not integer:
            # The ends of the intervals are rounded to multiples of 1 / flow_scale
            flow_scale *= INTERVAL_RESOLUTION
        for value, _, _ in functions:
            cost_scale = math.lcm(cost_scale, (value * flow_scale).denominator)
        self.flow_scale, self.cost_scale = flow_scale, cost_scale
        self.scale = flow_scale * cost_scale
        self.value_at_0 = [int(value * self.scale) for value, _, _ in functions]
        self.breakpoints = [[int(b * flow_scale) for b in breakpoints] for _, breakpoints, _ in functions]
        self.slopes = [[int(s * cost_scale) for s in slopes] for _, _, slopes in functions]
        self._solve()

    def _build_network(self, edges, source, sink):
        in_degree, out_degree, out_edges = {}, {}, {}
        for u, v in edges:
            out_degree[u] = out_degree.get(u, 0) + 1
            in_degree[v] = in_degree.get(v, 0) + 1
            out_edges.setdefault(u, []).append((u, v))

        def is_internal(v):
            return v != source and v != sink and in_degree.get(v, 0) == 1 and out_degree.get(v, 0) == 1

        self.chains, seen = [], set()
        for first in [e for e in edges if not is_internal(e[0])] + edges:
            if first in seen:
                continue
            chain = [first]
            seen.add(first)
            while is_internal(chain[-1][1]):
                edge = out_edges[chain[-1][1]][0]
                if edge in seen:
                    break
                chain.append(edge)
                seen.add(edge)
            self.chains.append(chain)
        # The source and the sink are the same node of the network (the flow can circulate)
        index = {source: 0, sink: 0}
        self.tail, self.head = [], []
        for chain in self.chains:
            self.tail.append(index.setdefault(chain[0][0], len(index) - 1))
            self.head.append(index.setdefault(chain[-1][1], len(index) - 1))
        self.num_nodes = len(index) - 1
        self.out_arcs = [[] for _ in range(self.num_nodes)]
        self.in_arcs = [[] for _ in range(self.num_nodes)]
        for a, (u, v) in enumerate(zip(self.tail, self.head)):
            if u != v:
                self.out_arcs[u].append(a)
                self.in_arcs[v].append(a)
        self.arc_of_edge = {edge: a for a, chain in enumerate(self.chains) for edge in chain}

    # ------------------------------------------------------------------ the costs of the arcs
    def _cost(self, a: int, x: int) -> int:
        value, previous = self.value_at_0[a], 0
        slopes = self.slopes[a]
        for b, s in zip(self.breakpoints[a], slopes):
            if b >= x:
                return value + s * (x - previous)
            value += s * (b - previous)
            previous = b
        return value + slopes[-1] * (x - previous)

    def _set_flow(self, state, a: int, x: int):
        """Sets the flow of arc a, and the slopes of its cost to the right and to the left of x (None at 0)."""
        flow, right, left, _ = state
        flow[a] = x
        right[a] = self.slopes[a][bisect_right(self.breakpoints[a], x)]
        left[a] = self.slopes[a][bisect_left(self.breakpoints[a], x)] if x > 0 else None

    def _capacity(self, state, a: int, forward: bool) -> int:
        """How much the flow of a can change at the current marginal cost (None: unbounded)."""
        x, breakpoints = state[0][a], self.breakpoints[a]
        if forward:
            i = bisect_right(breakpoints, x)
            return breakpoints[i] - x if i < len(breakpoints) else None
        i = bisect_left(breakpoints, x)
        return x - (breakpoints[i - 1] if i > 0 else 0)

    # ------------------------------------------------------------------ shortest paths in the residual network
    def _shortest_paths(self, state, sources, target=None, skip: int = -1, limit=None):
        """
        Dijkstra's algorithm from the nodes `sources` in the residual network, without arc `skip`, with the reduced costs w.r.t.
        the potentials of `state`. With a `target`, it stops when the target is settled; with a `limit`, when the
        distance exceeds it. Returns the distances of the settled nodes and the predecessors `node -> (previous node, arc, forward)`.
        """
        if time.perf_counter() > self.deadline:
            raise OutOfTime
        _, right, left, potential = state
        out_arcs, in_arcs, head, tail = self.out_arcs, self.in_arcs, self.head, self.tail
        best = dict.fromkeys(sources, 0)
        previous, settled = {}, {}
        heap = [(0, u) for u in best]
        while heap:
            d, u = heapq.heappop(heap)
            if u in settled:
                continue
            if limit is not None and d > limit:
                break
            settled[u] = d
            if u == target:
                break
            base = d + potential[u]
            for a in out_arcs[u]:
                v = head[a]
                if v not in settled and a != skip:
                    length = base + right[a] - potential[v]
                    if v not in best or length < best[v]:
                        best[v] = length
                        previous[v] = (u, a, True)
                        heapq.heappush(heap, (length, v))
            for a in in_arcs[u]:
                v = tail[a]
                if left[a] is not None and v not in settled and a != skip:
                    length = base - left[a] - potential[v]
                    if v not in best or length < best[v]:
                        best[v] = length
                        previous[v] = (u, a, False)
                        heapq.heappush(heap, (length, v))
        return settled, previous

    def _push(self, state, previous: dict, node: int, amount: int) -> int:
        """Pushes at most `amount` along the path to `node`, as much as its marginal cost allows; returns how much."""
        path = []
        while node in previous:
            node, a, forward = previous[node]
            path.append((a, forward))
            capacity = self._capacity(state, a, forward)
            if capacity is not None and capacity < amount:
                amount = capacity
        for a, forward in path:
            self._set_flow(state, a, state[0][a] + (amount if forward else -amount))
        return amount

    def _start(self) -> tuple:
        """
        Potentials and target flows to start from. With many breakpoints (the least-squares costs), these are the dual and the
        primal solution of the linear program of the nearest flow, solved with HiGHS and rounded. They are only a start: `_solve()`
        is exact from any start, and without a start (`None`) it starts from the potentials 0.
        """
        num_segments = sum(len(slopes) for slopes in self.slopes)
        if num_segments < LP_START_MIN_SEGMENTS or num_segments < 4 * len(self.chains):
            return None
        try:
            import highspy
            import numpy as np
            lengths, costs, starts, index, value = [], [], [0], [], []
            for a, slopes in enumerate(self.slopes):
                previous = 0
                for b, s in zip(self.breakpoints[a] + [None], slopes):
                    lengths.append(highspy.kHighsInf if b is None else (b - previous) / self.flow_scale)
                    costs.append(s / self.cost_scale)
                    previous = b
                    if self.tail[a] != self.head[a]:
                        for node, sign in ((self.tail[a], -1.0), (self.head[a], 1.0)):
                            if node > 0:
                                index.append(node - 1)
                                value.append(sign)
                    starts.append(len(index))
            lp = highspy.HighsLp()
            lp.num_col_, lp.num_row_ = len(costs), self.num_nodes - 1
            lp.col_cost_, lp.col_lower_, lp.col_upper_ = np.array(costs), np.zeros(len(costs)), np.array(lengths)
            lp.row_lower_ = lp.row_upper_ = np.zeros(lp.num_row_)
            lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
            lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = np.array(starts), np.array(index), np.array(value)
            solver = highspy.Highs()
            solver.setOptionValue("output_flag", False)
            solver.setOptionValue("threads", 1)
            solver.setOptionValue("time_limit", max(0.01, min(1e6, self.deadline - time.perf_counter())))
            solver.passModel(lp)
            solver.run()
            if solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                return None
            solution = solver.getSolution()
            potential = [0] + [round(d * self.cost_scale) for d in solution.row_dual]
            flows, column = [], 0
            for slopes in self.slopes:
                flows.append(round(sum(solution.col_value[column:column + len(slopes)]) * self.flow_scale))
                column += len(slopes)
        except Exception as e:  # a start only
            logger.debug(f"{__name__}: no start from the linear program: {type(e).__name__}: {e}")
            return None
        return potential, flows

    def _repair_potentials(self, potential: list, changed: list) -> bool:
        """
        Decreases `potential` until the difference along every arc is at most the last slope of its cost, starting from the nodes
        `changed`. Returns `False` if this is impossible: the cost is then not bounded from below (a cycle of negative last slopes).
        """
        decreased = {}
        while changed:
            if time.perf_counter() > self.deadline:
                raise OutOfTime
            next_changed = set()
            for u in changed:
                for a in self.out_arcs[u]:
                    v = self.head[a]
                    if potential[v] > potential[u] + self.slopes[a][-1]:
                        potential[v] = potential[u] + self.slopes[a][-1]
                        decreased[v] = decreased.get(v, 0) + 1
                        if decreased[v] > 2 * self.num_nodes:
                            return False
                        next_changed.add(v)
            changed = next_changed
        return True

    def _solve(self):
        """The nearest flow (see `_solve_from()`)."""
        m = len(self.chains)
        potential, targets = self._start() or ([0] * self.num_nodes, [0] * m)
        if not self._repair_potentials(potential, range(self.num_nodes)):
            potential = [0] * self.num_nodes
        self.state = self._solve_from(potential, targets)
        self.flow = self.state[0]
        self.cost = sum(self._cost(a, x) for a, x in enumerate(self.flow))

    def _solve_from(self, potential: list, targets: list) -> tuple:
        """
        A flow of minimum cost and its potentials (a new state), from the given potentials (of finite reduced cost on all arcs, see
        `_repair_potentials()`). Start: on every arc the minimizer of its reduced cost closest to `targets`, without flow conservation
        (this is the optimality condition); the excesses are then sent to the deficits along shortest paths, which keeps the condition.
        """
        m = len(self.chains)
        state = ([0] * m, [0] * m, [None] * m, potential)
        excess = [0] * self.num_nodes
        for a in range(m):
            difference = potential[self.head[a]] - potential[self.tail[a]]
            slopes, breakpoints = self.slopes[a], self.breakpoints[a]
            # The minimizers of (cost - difference * x) are between the breakpoints where the slope reaches and exceeds the difference
            first, last = bisect_left(slopes, difference), bisect_right(slopes, difference)
            x = max(targets[a], breakpoints[first - 1] if first > 0 else 0)
            if last < len(slopes):
                x = min(x, breakpoints[last - 1] if last > 0 else 0)
            self._set_flow(state, a, x)
            excess[self.head[a]] += x
            excess[self.tail[a]] -= x
        while True:
            sources = [v for v in range(self.num_nodes) if excess[v] > 0]
            if not sources:
                break
            distance, _ = self._shortest_paths(state, sources)
            # Every node can be reached (every node is on a path from the source to the sink); a node that cannot be is
            # not on a residual path, and keeps valid reduced costs with the largest distance
            farthest = max(distance.values())
            for v in range(self.num_nodes):
                potential[v] += distance.get(v, farthest)
            # The arcs of reduced cost 0 now contain shortest paths to all deficits: breadth-first augmentations on them
            while True:
                previous, reached = self._tight_search(state, [v for v in sources if excess[v] > 0], excess)
                if reached is None:
                    break
                start = reached
                while start in previous:
                    start = previous[start][0]
                amount = self._push(state, previous, reached, min(excess[start], -excess[reached]))
                excess[start] -= amount
                excess[reached] += amount
        return state

    def _tight_search(self, state, sources: list, excess: list):
        """Breadth-first search on the residual arcs of reduced cost 0, from `sources` to a node with a deficit."""
        if time.perf_counter() > self.deadline:
            raise OutOfTime
        _, right, left, potential = state
        previous, seen, queue = {}, set(sources), list(sources)
        for u in queue:
            for a in self.out_arcs[u]:
                v = self.head[a]
                if v not in seen and right[a] + potential[u] == potential[v]:
                    seen.add(v)
                    previous[v] = (u, a, True)
                    if excess[v] < 0:
                        return previous, v
                    queue.append(v)
            for a in self.in_arcs[u]:
                v = self.tail[a]
                if left[a] is not None and v not in seen and potential[u] - left[a] == potential[v]:
                    seen.add(v)
                    previous[v] = (u, a, False)
                    if excess[v] < 0:
                        return previous, v
                    queue.append(v)
        return previous, None

    # ------------------------------------------------------------------ the flows of cost at most a budget
    def lower_bound(self) -> Fraction:
        """The cost of the nearest flow, exactly."""
        return Fraction(self.cost, self.scale)

    def budget(self, upper_bound: float) -> int:
        """`upper_bound` in the units of the costs (rounded down: the costs are integers)."""
        return math.floor(Fraction(upper_bound) * self.scale)

    def end_of_interval(self, a: int, budget: int, increase: bool, stop_at: int = None):
        """
        The largest (`increase`) or smallest flow of arc `a` in a flow of cost at most `budget`, in units of `1 / flow_scale`: exactly
        for integral flows, and rounded outwards by less than one unit otherwise. `None` if it is unbounded. With `stop_at`, the
        computation stops as soon as the answer is known to be not beyond (`increase`: smaller than; otherwise: larger than)
        `stop_at`, or to reach it, and returns `(whether it can be reached, flow)`, where `flow` is a list of the flows of the arcs
        in a flow reaching it (`None` if not). `budget` must be at least the cost of the nearest flow.
        """
        state = self.state
        copied = False
        cost = self.cost
        u, v = (self.head[a], self.tail[a]) if increase else (self.tail[a], self.head[a])
        while True:
            x = state[0][a]
            if not increase and x == 0:
                return (True, state[0]) if stop_at is not None else 0
            if stop_at is not None and (x >= stop_at if increase else x <= stop_at):
                return True, state[0]
            marginal = state[1][a] if increase else -state[2][a]
            # The change is useful only if it costs at most `budget`: at least one unit, or the whole way to stop_at
            needed = 1 if stop_at is None else abs(stop_at - x)
            limit = (budget - cost) // needed - marginal
            potential = state[3]
            reduced_limit = limit - potential[v] + potential[u]
            if reduced_limit < 0:
                settled, previous = {}, {}
            elif u == v:
                settled, previous = {v: 0}, {}
            else:
                settled, previous = self._shortest_paths(state, [u], target=v, skip=a, limit=reduced_limit)
            if v not in settled:
                return (False, None) if stop_at is not None else x
            distance = settled[v]
            marginal += distance + potential[v] - potential[u]
            amount = self._capacity(state, a, increase)
            if stop_at is not None:
                amount = needed if amount is None else min(amount, needed)
            elif marginal > 0:
                affordable = (budget - cost) // marginal
                amount = affordable if amount is None else min(amount, affordable)
            if not copied:
                state = tuple(list(part) for part in state)
                copied = True
            potential = state[3]
            for w in range(self.num_nodes):
                potential[w] += min(settled.get(w, distance), distance)
            if amount is None:
                # The marginal cost is 0 and arc a does not limit the change
                if self._unbounded_path(state, u, v, a):
                    return None
                amount = self._largest_capacity(state, previous, v)
            amount = self._push(state, previous, v, amount)
            self._set_flow(state, a, x + (amount if increase else -amount))
            cost += amount * marginal

    def _unbounded_path(self, state, u, v, skip: int) -> bool:
        """Whether the flow can be increased without limit and at reduced cost 0 on the arcs of some path from u to v."""
        flow, right, _, potential = state
        seen, stack = {u}, [u]
        while stack:
            node = stack.pop()
            if node == v:
                return True
            for a in self.out_arcs[node]:
                w = self.head[a]
                if w not in seen and a != skip and right[a] + potential[node] == potential[w] \
                        and (not self.breakpoints[a] or flow[a] >= self.breakpoints[a][-1]):
                    seen.add(w)
                    stack.append(w)
        return False

    # ------------------------------------------------------------------ paths
    def excess(self, flow: list, path: tuple) -> int:
        """The flow of the first arc of the path, minus the flow leaving the path at its internal nodes."""
        value = flow[path[0]]
        for a, following in zip(path, path[1:]):
            value += flow[following] - sum(flow[b] for b in self.out_arcs[self.head[a]])
        return value

    def path_is_safe(self, path: tuple, budget: int, avoiding: list) -> bool:
        """
        Whether the (Lagrangian) bound proves that every flow of cost at most `budget` has positive excess on the path (a tuple of arcs
        of an acyclic network, with at least two arcs).

        For every penalty p >= 0, L(p) = min (cost + p * excess) over all flows is at most the minimum cost of a flow of excess at
        most 0. So the path is safe if L(p) > budget for some p. L is concave, and its slope at p is the excess of the
        minimizer, which gives a search for its maximum. `avoiding` is a list of flows of cost at most `budget`, to which the flows
        found of excess at most 0 are added.
        """
        if any(self.excess(flow, path) <= 0 for flow in avoiding):
            return False
        slope = self.excess(self.flow, path)
        if slope <= 0:
            return False
        first, last = path[0], {b for a, following in zip(path, path[1:]) for b in self.out_arcs[self.head[a]] if b != following}
        if not last:
            return True     # the path carries the flow of its first arc (the caller knows that this arc is trusted)
        low, high = (0, self.cost, slope), None         # (penalty, L, slope)
        flow, potential = self.flow, self.state[3]
        saved = {a: self.slopes[a] for a in {first} | last}
        try:
            for _ in range(MAX_PENALTIES):
                if high is None:
                    penalty = max(2 * low[0], low[0] + (budget - low[1]) // low[2] + 1)
                elif high[1] is None:
                    penalty = (low[0] + high[0]) // 2
                    if low[1] + low[2] * (high[0] - low[0]) <= budget:
                        return False
                else:
                    # where the tangents at both ends intersect, L is largest
                    penalty = low[0] + (high[1] - low[1] - high[2] * (high[0] - low[0])) // (low[2] - high[2])
                    if low[1] + low[2] * (penalty + 1 - low[0]) <= budget:
                        return False
                if penalty <= low[0]:
                    penalty = low[0] + 1
                if high is not None and penalty >= high[0]:
                    return False
                for a, slopes in saved.items():
                    self.slopes[a] = [s + (penalty if a == first else -penalty) for s in slopes]
                start = list(potential)
                if self._repair_potentials(start, {self.tail[a] for a in saved}):
                    state = self._solve_from(start, flow)
                    value = sum(self._cost(a, x) for a, x in enumerate(state[0]))
                    if value > budget:
                        return True
                    slope = self.excess(state[0], path)
                    if slope <= 0 and value - penalty * slope <= budget:
                        avoiding.append(state[0])
                        return False
                    if slope > 0:
                        low, flow, potential = (penalty, value, slope), state[0], state[3]
                    else:
                        high = (penalty, value, slope)
                else:
                    high = (penalty, None, None)
        finally:
            for a, slopes in saved.items():
                self.slopes[a] = slopes
        return False

    def _largest_capacity(self, state, previous, node) -> int:
        capacities = []
        while node in previous:
            node, a, forward = previous[node]
            capacity = self._capacity(state, a, forward)
            if capacity is not None:
                capacities.append(capacity)
        return max(capacities)


class FlowTrust:
    """
    The trusted and the deleted edges, and the intervals of the explained flow, for upper bounds U on the optimum (see the module
    documentation). `edges` are the edges of the graph, `costs` the cost functions of the edges with a cost.

    Every call takes the time limit in seconds; an edge that is not decided in time is reported as not trusted (not deleted, or with
    the trivial interval), so all answers are valid. The answers for one bound are used for the later ones.
    """

    def __init__(self, edges, source, sink, costs: dict, integer: bool, time_limit: float):
        self.network = NearestFlow(edges, source, sink, costs, integer, time.perf_counter() + time_limit)
        self._trusted = {}      # arc -> the largest budget for which it is known to be trusted
        self._avoidable = {}    # arc -> the smallest budget for which it is known not to be trusted
        self.complete = True

    def _set_time_limit(self, time_limit: float):
        self.network.deadline = time.perf_counter() + time_limit
        self.complete = True

    def trusted_edges(self, upper_bound: float, time_limit: float) -> set:
        """The edges with positive flow in every flow of cost at most `upper_bound` (integral flow, for integer weights)."""
        network = self.network
        budget = network.budget(upper_bound)
        if budget < network.cost:
            return set()        # no flow: `upper_bound` is not an upper bound on the optimum (e.g. an invalid user bound)
        self._set_time_limit(time_limit)
        result = set()
        for a, chain in enumerate(network.chains):
            if network.flow[a] == 0 or self._avoidable.get(a, budget + 1) <= budget:
                continue
            if self._trusted.get(a, -1) < budget:
                try:
                    avoidable, flow = network.end_of_interval(a, budget, increase=False, stop_at=0)
                except OutOfTime:
                    self.complete = False
                    break
                if avoidable:
                    # The flow found proves the same for all arcs that it does not use
                    for b, x in enumerate(flow):
                        if x == 0:
                            self._avoidable[b] = min(budget, self._avoidable.get(b, budget))
                    continue
                self._trusted[a] = budget
            result.update(chain)
        return result

    def intervals(self, upper_bound: float, time_limit: float) -> dict:
        """For every edge, a pair (lower, upper) containing its flow in all flows of cost at most `upper_bound`; the upper end is
        `None` if it is unbounded or not known. Exact Fractions, or integers for integer weights."""
        network = self.network
        budget = network.budget(upper_bound)
        if budget < network.cost:
            return {}
        self._set_time_limit(time_limit)
        margin = 0 if network.integer else 1
        result = {}
        for a, chain in enumerate(network.chains):
            lower, upper = 0, None
            if self.complete:
                try:
                    lower = network.end_of_interval(a, budget, increase=False)
                    lower = Fraction(max(0, lower - margin), network.flow_scale)
                    upper = network.end_of_interval(a, budget, increase=True)
                    upper = None if upper is None else Fraction(upper + margin, network.flow_scale)
                except OutOfTime:
                    self.complete = False
            result.update(dict.fromkeys(chain, (lower, upper)))
        return result

    def safe_paths(self, upper_bound: float, trusted_edges: set, time_limit: float) -> list:
        """
        Paths (lists of edges, from two arcs of the network on) that have positive excess in every flow of cost at most `upper_bound`,
        and thus are in a path of positive weight of every decomposition of all these flows, in an acyclic graph. `trusted_edges` are
        those of `trusted_edges()` for the same bound. A path of positive excess in the nearest flow is in every decomposition of
        it, so the subpaths of the paths of one decomposition are tested, with two pointers.
        """
        network = self.network
        budget = network.budget(upper_bound)
        if budget < network.cost:
            return []
        self._set_time_limit(time_limit)
        trusted = [chain[0] in trusted_edges for chain in network.chains]
        avoiding, known, result = [], {}, []

        def is_safe(path):
            if len(path) == 1:
                return trusted[path[0]]
            if path not in known:
                known[path] = trusted[path[-1]] and network.path_is_safe(path, budget, avoiding)
            return known[path]

        try:
            for path in self._decompose():
                start = end = 0
                reported = 0
                while start < len(path):
                    end = max(end, start + 1)
                    if is_safe(path[start:end]):
                        while end < len(path) and is_safe(path[start:end + 1]):
                            end += 1
                        if end > reported and end > start + 1:
                            result.append(path[start:end])
                            reported = end
                    start += 1
        except OutOfTime:
            self.complete = False
        return [[edge for a in path for edge in network.chains[a]] for path in dict.fromkeys(result)]

    def _decompose(self) -> list:
        """A decomposition of the nearest flow (of an acyclic graph) into paths, always following the arc of largest remaining flow."""
        network = self.network
        rest, paths = list(network.flow), []
        for first in network.out_arcs[0]:
            while rest[first] > 0:
                path = [first]
                while network.head[path[-1]] != 0:
                    path.append(max(network.out_arcs[network.head[path[-1]]], key=lambda a: rest[a]))
                amount = min(rest[a] for a in path)
                for a in path:
                    rest[a] -= amount
                paths.append(tuple(path))
        return paths

    def flow_value(self, edge):
        """The flow of `edge` in the nearest flow."""
        x = self.network.flow[self.network.arc_of_edge[edge]]
        return x if self.network.flow_scale == 1 else Fraction(x, self.network.flow_scale)


# The ratios of the distances of the chords (tangents) of the squares, for the first and the second nearest flow
SQUARE_RATIOS = (1.5, 1.25)


def square_analysis(edges, source, sink, flows: dict, factors: dict, integer: bool, time_limit: float) -> FlowTrust:
    """
    The analysis for the exact least-squares costs factor * (flow - x)^2, with piecewise-linear costs below them (at the integers,
    for integer weights). The pieces are first fine around the flow values. After a first nearest flow, they are also fine around the
    flow of every edge in it, since the flows of interest are near it.
    """
    deadline = time.perf_counter() + time_limit
    edges = list(edges)
    max_value = 2 * math.ceil(max(flows.values(), default=0)) + 2
    use_chords = integer and all(_exact(f).denominator == 1 for f in flows.values())
    square = square_at_integers if use_chords else square_with_tangents

    def analysis(centers, ratio):
        costs = {}
        for e, f in flows.items():
            if time.perf_counter() > deadline:
                raise OutOfTime
            costs[e] = square(f, factors.get(e, 1), centers(e, f), ratio, max_value)
        return FlowTrust(edges, source, sink, costs, integer, deadline - time.perf_counter())

    first = analysis(lambda e, f: [f], SQUARE_RATIOS[0])
    try:
        return analysis(lambda e, f: [f, min(max_value, first.flow_value(e))], SQUARE_RATIOS[1])
    except OutOfTime:
        return first

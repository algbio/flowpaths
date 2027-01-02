"""
Layout of a directed graph, and of paths or walks in it, from left to right, for drawings in which every path is a tube (see `tubemap.py`).

The steps are those of layered graph drawing (Sugiyama, Tagawa and Toda, 1981; Gansner, Koutsofios, North and Vo, 1993), with the paths taken into account:

1. the edges that go back in a depth-first search are set aside, so that the other edges do not form cycles;
2. every node gets a column, such that the edges go to the right and are short;
3. the nodes of every column are ordered, such that few tubes cross. An edge over several columns passes through a *bend* in every column between
   its ends. An edge that goes back leaves its node to the right, turns around, passes through a bend in every column from that of its first node
   to that of its last node, and turns around again;
4. every node and bend gets a height, such that the tubes are as straight as possible, above all the wide ones.

Steps 2 and 4 are linear programs with constraints of the form `x[j] - x[i] >= d`. They are solved with HiGHS.
"""

import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict

import numpy as np


class _Differences:
    """The linear program of minimizing a sum of terms `w * x[i]` and `w * |x[i] + a - x[j] - b|`, such that `x[j] - x[i] >= d` for given `(i, j, d)`"""

    def __init__(self):
        self.costs, self.rows, self.distances = [], [], []

    def variable(self, cost=0.0):
        self.costs.append(cost)
        return len(self.costs) - 1

    def at_least(self, i, j, d):
        self.rows.append((i, j, d))

    def distance(self, i, a, j, b, w):
        self.distances.append((i, a, j, b, w))

    def solve(self):
        import highspy

        # |x[i] + a - x[j] - b| = x[i] + a + x[j] + b - 2 y, for the largest y that is at most x[i] + a and x[j] + b. All variables must be >= 0,
        # so y is shifted by the largest of the numbers a and b.
        costs, rows = list(self.costs), list(self.rows)
        shift = max((max(-a, -b, 0) for _, a, _, b, _ in self.distances), default=0)
        for i, a, j, b, w in self.distances:
            y = len(costs)
            costs.append(-2 * w)
            costs[i] += w
            costs[j] += w
            rows += [(y, i, -a - shift), (y, j, -b - shift)]
        n, m = len(costs), len(rows)
        if m == 0:
            return [0.0] * len(self.costs)
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = n, m
        lp.col_cost_, lp.col_lower_, lp.col_upper_ = np.array(costs, dtype=float), np.zeros(n), np.full(n, highspy.kHighsInf)
        lp.row_lower_, lp.row_upper_ = np.array([d for _, _, d in rows], dtype=float), np.full(m, highspy.kHighsInf)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_ = np.arange(0, 2 * m + 1, 2)
        lp.a_matrix_.index_ = np.array([(i, j) for i, j, _ in rows]).ravel()
        lp.a_matrix_.value_ = np.tile([-1.0, 1.0], m)
        solver = highspy.Highs()
        solver.setOptionValue("output_flag", False)
        solver.passModel(lp)
        solver.run()
        if solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError(f"{__name__}: no layout found for the graph ({solver.getModelStatus()})")
        return list(solver.getSolution().col_value)[:len(self.costs)]


class TubeLayout:
    """
    Columns, orders and heights for the nodes and edges of a directed graph, and for the tubes of paths or walks in it.

    The nodes and the bends are called *items*, and have integer ids: first the nodes, in the given order, and then the bends. The *tube* `(i, k)` is the
    k-th edge of the i-th path, and the *visit* `(i, k)` is its k-th node. So the tube `(i, k)` leaves the node of the visit `(i, k)`, and enters that of the
    visit `(i, k + 1)`. The layout has two steps, because the widths of the tubes usually depend on the columns (through the scale of the drawing):

    - the constructor computes `column` (the column of every item), `back` (the set of edges that go back), `route` (for every edge, the items through
      which it passes), and `turns` (the places where the edges that go back turn around);
    - `place` computes `stack` (for every edge, its tubes from top to bottom at its first node), `visits` (for every node, the visits from top to bottom),
      `top` and `bottom` (the heights of every item), and `port` (for every `(edge, "out")` and `(edge, "in")`, the height of the upper side of the edge at
      its first and last node). Heights grow downwards.
    """

    def __init__(self, nodes: list, edges: list, paths: list = [], starts: list = []):
        self.nodes, self.edges, self.paths = list(nodes), list(edges), [list(p) for p in paths]
        self.item = {v: i for i, v in enumerate(self.nodes)}
        self.out, self.inn = {v: [] for v in self.nodes}, {v: [] for v in self.nodes}
        for e in self.edges:
            self.out[e[0]].append(e)
            self.inn[e[1]].append(e)
        self.steps = [list(zip(p, p[1:])) for p in self.paths]
        self.last = defaultdict(list)  # for every node, the visits that end a path
        for i, p in enumerate(self.paths):
            if p:
                self.last[p[-1]].append((i, len(p) - 1))
        self.tubes = {e: [] for e in self.edges}  # the tubes of every edge; an edge without paths counts as one tube
        for i, steps in enumerate(self.steps):
            for k, e in enumerate(steps):
                self.tubes[e].append((i, k))
        for r, e in enumerate(self.edges):
            if not self.tubes[e]:
                self.tubes[e].append((-1, r))
        self.back = self._find_back_edges(starts)
        self.column = self._find_columns()
        self._add_bends()

    # ------------------------------------------------------------------ columns

    def _find_back_edges(self, starts):
        """The edges that go back in a depth-first search from the sources, for the best of three orders of the edges"""
        roots = [v for v in self.nodes if all(u == v for u, _ in self.inn[v])] + [v for v in starts if v in self.item] + [p[0] for p in self.paths if p]
        roots += sorted(self.nodes, key=lambda v: len(self.inn[v]) - len(self.out[v]))
        best = None
        for key in (lambda e: 0, lambda e: len(self.out[e[1]]), lambda e: -len(self.out[e[1]])):
            out = {v: [w for _, w in sorted(self.out[v], key=key)] for v in self.nodes}
            back, active, seen = set(), set(), set()
            for root in roots:
                if root in seen:
                    continue
                stack = [(root, iter(out[root]))]
                seen.add(root)
                active.add(root)
                while stack:
                    v, successors = stack[-1]
                    for w in successors:
                        if w in active:
                            back.add((v, w))
                        elif w not in seen:
                            seen.add(w)
                            active.add(w)
                            stack.append((w, iter(out[w])))
                            break
                    else:
                        active.discard(v)
                        stack.pop()
            if best is None or len(back) < len(best):
                best = back
        return best

    def _find_columns(self):
        lp = _Differences()
        for _ in self.nodes:
            lp.variable(1e-3 / len(self.nodes))
        for e in self.edges:
            u, v = self.item[e[0]], self.item[e[1]]
            if u == v:
                continue
            if e in self.back:  # other edges lead from v to u
                u, v = v, u
            else:
                lp.at_least(u, v, 1)
            lp.costs[u] -= 1
            lp.costs[v] += 1
        column = [round(x) for x in lp.solve()]
        # A node with as many edges on the left as on the right can move between its neighbours without making the edges longer. It goes to the column with the fewest nodes.
        size, free = Counter(column), []
        for v in self.nodes:
            before, after = ([self.item[e[side]] for e in edges if e not in self.back] for side, edges in ((0, self.inn[v]), (1, self.out[v])))
            if before and after and abs(lp.costs[self.item[v]]) < .5:
                free.append((self.item[v], before, after))
        for _ in range(10):
            moved = False
            free.sort(key=lambda x: -column[x[0]])
            for nodes in (free, free[::-1]):
                for i, before, after in nodes:
                    places = range(max(column[j] for j in before) + 1, min(column[j] for j in after))
                    c = min(places, key=lambda c: (size[c], abs(c - column[i])))
                    if size[c] < size[column[i]] - 1:
                        size[column[i]] -= 1
                        size[c] += 1
                        column[i], moved = c, True
            if not moved:
                break
        return column

    def _add_bends(self):
        self.route, self.edge_of = {}, {}
        self.turns = []  # (node, bend, side): an edge that goes back turns around on the right of its first node, and on the left of its last node
        for e in self.edges:
            u, v = self.item[e[0]], self.item[e[1]]
            a, b = self.column[u], self.column[v]
            bends = []
            for c in range(a, b - 1, -1) if e in self.back else range(a + 1, b):
                bends.append(len(self.column))
                self.edge_of[bends[-1]] = e
                self.column.append(c)
            self.route[e] = [u] + bends + [v]
            if e in self.back:
                self.turns += [(u, bends[0], "right"), (v, bends[-1], "left")]
        self.before, self.after = [[] for _ in self.column], [[] for _ in self.column]  # (item in the previous or next column, edge)
        self.links = [[] for _ in range(max(self.column, default=0))]  # for every gap between two columns: (item, item in the next column, edge)
        for e, route in self.route.items():
            for i, j in zip(route, route[1:]):
                if self.column[i] != self.column[j]:
                    if self.column[i] > self.column[j]:
                        i, j = j, i
                    self.links[self.column[i]].append((i, j, e))
                    self.after[i].append((j, e))
                    self.before[j].append((i, e))
        self.tubes_before, self.tubes_after = ([[(j, tube) for j, e in links for tube in self.tubes[e]] for links in near] for near in (self.before, self.after))
        self.partners = defaultdict(list)
        for i, j, side in self.turns:
            self.partners[i].append((j, side))
            self.partners[j].append((i, side))

    def totals(self, weight: dict, node_weight: dict = {}):
        """For every column, the total weight of its nodes and bends. The weight of a node is the largest of its weight, and of those of its edges on either side."""
        total = [0.0] * (max(self.column, default=-1) + 1)
        for v in self.nodes:
            sides = (sum(weight[e] for e in edges) for edges in (self.out[v], self.inn[v]))
            total[self.column[self.item[v]]] += max(node_weight.get(v, 0), *sides)
        for i, e in self.edge_of.items():
            total[self.column[i]] += weight[e]
        return total

    # ------------------------------------------------------------------ the order of the items in every column, and of the tubes in every edge

    def _find_components(self):
        """The number of the connected component of every item, where the largest component has the number 0 (and will be on top)"""
        self.near = [[] for _ in self.column]
        for route in self.route.values():
            for i, j in zip(route, route[1:]):
                self.near[i].append(j)
                self.near[j].append(i)
        components, known = [], set()
        for root in sorted(range(len(self.nodes)), key=lambda i: (bool(self.before[i]), self.column[i])):
            if root not in known:
                known.add(root)
                component = [root]
                for i in component:
                    for j in self.near[i]:
                        if j not in known:
                            known.add(j)
                            component.append(j)
                components.append(component)
        self.component = [0] * len(self.column)
        for c, component in enumerate(sorted(components, key=lambda x: -len(x))):
            for i in component:
                self.component[i] = c

    def _depth_first(self):
        """The order of the first visits in a depth-first search"""
        # The trunk goes from the heaviest source along the heaviest edges. The other sources, and the other edges of the trunk, go above and below it in turn. Elsewhere, the heavier
        # edges are closer to the trunk.
        def heaviest_first(links):
            return [i for i, _ in sorted(links, key=lambda x: -self.weight[x[1]])]

        roots = sorted(range(len(self.nodes)), key=lambda i: (bool(self.before[i]), self.column[i]))
        sources = sorted((i for i in roots if not self.before[i]), key=lambda i: -self.load[i])
        trunk, i = set(), sources[0] if sources else None
        while i is not None and i not in trunk:
            trunk.add(i)
            i = heaviest_first(self.after[i])[0] if self.after[i] else None
        order, seen = [[] for _ in range(max(self.column, default=-1) + 1)], set()
        for root, side in [(i, -1) for i in sources[1::2][::-1]] + [(i, 1) for i in sources[0::2]] + [(i, 1) for i in roots]:
            stack = [(root, side)]
            while stack:
                i, side = stack.pop()
                if i in seen:
                    continue
                seen.add(i)
                order[self.column[i]].append(i)
                near = heaviest_first(self.before[i] if i >= len(self.nodes) and self.edge_of[i] in self.back else self.after[i])
                if i in trunk:
                    following = [(j, -1) for j in near[1::2][::-1]] + [(j, 1) for j in near[:1] + near[2::2]]
                else:
                    following = [(j, side) for j in (near if side > 0 else near[::-1])]
                stack += reversed(following + [(j, 1) for j, _ in self.partners[i]])
        return order

    def _breadth_first(self, to_right):
        """The order of the first visits in a breadth-first search from the nodes without edges on the left (or on the right)"""
        order, seen = [[] for _ in range(max(self.column, default=-1) + 1)], set()
        nodes = range(len(self.nodes))
        for root in [i for i in nodes if not (self.before[i] if to_right else self.after[i])] + list(nodes):
            if root not in seen:
                seen.add(root)
                found = [root]
                for i in found:
                    order[self.column[i]].append(i)
                    for j in self.near[i]:
                        if j not in seen:
                            seen.add(j)
                            found.append(j)
        return order

    def _rank(self, e, side, position):
        """
        The place of an edge among those that leave ("out") or enter ("in") the same node, from top to bottom. An edge that goes back turns around next to the node, upwards
        or downwards. Of two edges that turn around in the same direction, the one that goes less far is on the outside.
        """
        route = self.route[e]
        node, item = (route[0], route[1]) if side == "out" else (route[-1], route[-2])
        if e in self.back:
            return (0, -position[item]) if position[item] < position[node] else (2, -position[item])
        return (1, position[item])

    def _merge(self, groups, goal, others):
        """
        The visits to a node, from top to bottom. The groups come from the edges on one side of the node, and keep their order. Every other visit (of a path that starts or
        ends at the node) is put between two groups, where it crosses the fewest tubes on the other side of the node, on which `goal` gives the edges from top to bottom.
        """
        groups = [group for group in groups if group]
        for visit in others:
            own, costs = goal(visit), [0]
            for group in groups:  # the change of the number of crossings, if the visit is moved below this group
                costs.append(costs[-1] + (0 if own is None else sum((g > own) - (g < own) for g in map(goal, group) if g is not None)))
            groups.insert(min(range(len(costs)), key=lambda p: (costs[p], -p)), [visit])
        return [visit for group in groups for visit in group]

    def _stacks(self, order, position):
        """
        For the given order of the items, orders the tubes of every edge as they arrive at the first node of the edge (`stack`), and the visits of every node (`visits`).
        Returns the number of crossings of tubes inside the nodes, and their area.
        """
        self.ports_out = {v: sorted(self.out[v], key=lambda e: self._rank(e, "out", position)) for v in self.nodes}
        self.ports_in = {v: sorted(self.inn[v], key=lambda e: self._rank(e, "in", position)) for v in self.nodes}
        rank = {e: r for edges in self.ports_out.values() for r, e in enumerate(edges)}
        self.first = defaultdict(list)  # for every node, the visits that start a path, ordered by where the path goes
        for i in sorted(range(len(self.paths)), key=lambda i: [rank[e] for e in self.steps[i]]):
            if self.paths[i]:
                self.first[self.paths[i][0]].append((i, 0))

        def goal(visit):
            i, k = visit
            return rank[self.steps[i][k]] if k < len(self.steps[i]) else None

        self.stack = {e: list(tubes) for e, tubes in self.tubes.items()}
        for _ in range(2 if self.back else 1):  # twice, because the first time the order in the edges that go back is not known
            crossings, area = 0, 0.0
            for column in order:
                for item in column:
                    if item < len(self.nodes):
                        v = self.nodes[item]
                        groups = [[(i, k + 1) for i, k in self.stack[e] if i >= 0] for e in self.ports_in[v]]
                        self.visits[v] = self._merge(groups, goal, self.first[v])
                        new, above = defaultdict(list), [[0, 0.0] for _ in self.ports_out[v]]  # the number of tubes that are above in the node, and their widths
                        for i, k in self.visits[v]:
                            if k < len(self.steps[i]):
                                e = self.steps[i][k]
                                new[e].append((i, k))
                                for number, widths in above[rank[e] + 1:]:
                                    crossings += number
                                    area += widths * self.width[i, k]
                                above[rank[e]][0] += 1
                                above[rank[e]][1] += self.width[i, k]
                        self.stack.update(new)
        return crossings, round(area, 3)

    def _crossings(self, order, position):
        """The number of crossings of tubes, for the given order of the items, and the area of these crossings (the sum of the products of the widths)"""
        total, area = self._stacks(order, position)
        for links in self.links:
            if len(links) > 1:
                a = np.array([position[i] for i, _, _ in links])
                b = np.array([position[j] for _, j, _ in links])
                w, h = np.array([len(self.tubes[e]) for _, _, e in links]), np.array([self.weight[e] for _, _, e in links])
                crossed = (a[:, None] < a) & (b[:, None] > b)
                total += int(crossed.dot(w).dot(w))
                area += float(crossed.dot(h).dot(h))
        for i, j, side in self.turns:  # the part that goes up or down crosses the edges of the items between
            p, q = sorted((position[i], position[j]))
            near, turning = self.after if side == "right" else self.before, self.edge_of[j]
            between = [e for x in order[self.column[i]][p + 1:q] for _, e in near[x]]
            total += len(self.tubes[turning]) * sum(len(self.tubes[e]) for e in between)
            area += self.weight[turning] * sum(self.weight[e] for e in between)
        return total, round(area, 3)

    def _find_order(self, sweeps, most=3000):
        """Orders the columns, starting from different orders (from only one, if there are more than `most` nodes and bends), and takes the order with the fewest crossings.
        Of two orders with the same number of crossings, the better one is that in which thinner tubes cross."""
        self.load = [max(sum(self.weight[e] for e in self.out[v]), sum(self.weight[e] for e in self.inn[v])) for v in self.nodes]
        self._find_components()
        self.crossings, self.visits, position = (math.inf, 0.0), {}, [0] * len(self.column)
        for start in (self._depth_first, lambda: self._breadth_first(True), lambda: self._breadth_first(False))[:3 if len(self.column) <= most else 1]:
            if self.crossings[0]:
                order = start()
                for column in order:
                    column.sort(key=lambda i: self.component[i])
                self._sweep(order, position, sweeps)
        self._turn_over(position)
        for column in self.order:
            for p, i in enumerate(column):
                position[i] = p
        self._stacks(self.order, position)

    def _turn_over(self, position):
        """
        Turns connected components upside down, which keeps the number of crossings, such that more edges that go back are below their nodes than above them. If this is undecided, then the
        edges that leave the first node (from left to right) with several edges are in the given order. So several drawings of a graph have the same orientation.
        """
        def number(order):
            for column in order:
                for p, i in enumerate(column):
                    position[i] = p

        number(self.order)
        score = defaultdict(lambda: defaultdict(int))  # for every component: the scores of the columns, and of the edges that go back (-1)
        for e in self.back:
            node, bend = self.route[e][:2]
            score[self.component[node]][-1] += 1 if position[bend] > position[node] else -1
        for i, v in enumerate(self.nodes):
            places = [position[self.route[e][1]] for e in self.out[v] if e not in self.back]
            score[self.component[i]][self.column[i]] += sum(1 if p < q else -1 for p, q in zip(places, places[1:]))
        turned = {c for c, x in score.items() if next((x[k] for k in sorted(x) if x[k]), 0) < 0}
        if turned:
            order = [sorted(column, key=lambda i: (self.component[i], -position[i] if self.component[i] in turned else position[i])) for column in self.order]
            number(order)
            crossings = self._crossings(order, position)
            if crossings <= self.crossings:
                self.crossings, self.order = crossings, order

    def _sweep(self, order, position, sweeps):
        """
        Orders the columns from left to right, then from right to left, and so on. The items of a column are ordered by the average height of their tubes in the column
        before. Inside of a node, the tubes have the order in which they come from that column. Keeps the best order in `self.order`.
        """
        n = len(self.nodes)

        def number(column):
            for p, i in enumerate(column):
                position[i] = p

        for column in order:
            number(column)
        best, since = self._crossings(order, position), 0
        if best < self.crossings:
            self.crossings, self.order = best, [list(c) for c in order]
        places = {"out": {}, "in": {}}  # for every tube, its place between 0 (top) and 1 (bottom) inside of its first node, and inside of its last node
        for sweep in range(sweeps):
            if best[0] == 0 or since >= 8:
                break
            to_right = sweep % 2 == 0
            near, place = (self.tubes_before, places["out"]) if to_right else (self.tubes_after, places["in"])
            inner = {}  # the order of the tubes in every edge, as determined by this sweep
            for c in range(len(order)) if to_right else range(len(order) - 1, -1, -1):
                column, value = order[c], {}
                for i in column:
                    heights = [position[j] + place.get(tube, .5) for j, tube in near[i]]
                    if heights:
                        value[i] = sum(heights) / len(heights)
                known = dict(value)
                for i in column:  # a node and the bends next to it, where an edge turns around, stay near each other
                    others = [known[j] + (.01 if position[i] > position[j] else -.01) for j, _ in self.partners[i] if j in known]
                    if others and (i >= n or i not in known):
                        value[i] = (sum(others) + known.get(i, 0)) / (len(others) + (i in known))
                before = len(order[c - 1]) if to_right and c > 0 else len(order[c + 1]) if not to_right and c + 1 < len(order) else 1
                for i in column:
                    value.setdefault(i, (position[i] + .5) * before / len(column))
                column.sort(key=lambda i: (self.component[i], value[i]))
                number(column)
                for i in column:
                    if i < n:
                        self._arrange(self.nodes[i], to_right, position, inner, place)
            self._exchange(order, position, places, sweep % 4 >= 2)
            crossings = self._crossings(order, position)
            since += 1
            if crossings < best:
                best, since = crossings, 0
                if best < self.crossings:
                    self.crossings, self.order = best, [list(c) for c in order]

    def _arrange(self, v, to_right, position, inner, place):
        """Orders the tubes that leave the node to the right (or to the left), as they arrive from the other side"""
        entries = sorted(self.inn[v] if to_right else self.out[v], key=lambda e: self._rank(e, "in" if to_right else "out", position))
        exits = sorted(self.out[v] if to_right else self.inn[v], key=lambda e: self._rank(e, "out" if to_right else "in", position))
        rank = {e: r for r, e in enumerate(exits)}
        shift = 1 if to_right else 0  # from the tubes that arrive to the visits; the tubes that leave are those of the visits, minus 1 - shift

        def leaving(visit):
            i, k = visit[0], visit[1] - (1 - shift)
            return (i, k) if 0 <= k < len(self.steps[i]) else None

        def goal(visit):
            tube = leaving(visit)
            return rank[self.steps[tube[0]][tube[1]]] if tube else None

        groups = [[(i, k + shift) for i, k in inner.get(e, self.tubes[e]) if i >= 0] for e in entries]
        others = self.first[v] if to_right else sorted(self.last[v], key=lambda x: self.visits[v].index(x))
        tubes = [tube for tube in map(leaving, self._merge(groups, goal, others)) if tube]
        new = defaultdict(list)
        for r, (i, k) in enumerate(tubes):
            new[self.steps[i][k]].append((i, k))
            place[i, k] = (r + .5) / len(tubes)
        inner.update(new)

    def _exchange(self, order, position, places, ties, rounds=20):
        """
        Exchanges consecutive items of a column, as long as this leads to fewer crossings. With `ties`, they are also exchanged if the number of crossings stays the same: a crossing of two
        long edges then moves along these edges, and disappears at their ends, or where they cross again.
        """
        changed = set(range(len(order)))  # the columns in which, or next to which, something has changed
        for _ in range(rounds):
            again, total = set(), 0
            for c in sorted(changed):
                column = order[c]
                if len(column) < 2:
                    continue
                known = [[[position[j] + place.get(tube, .5) for j, tube in near[i]] for i in column] for near, place in ((self.tubes_before, places["out"]), (self.tubes_after, places["in"]))]
                known = [[(min(h), max(h), h) if h else (0, 0, h) for h in side] for side in known]
                for p in range(len(column) - 1):
                    if any(side[p][1] > side[p + 1][0] and side[p][2] and side[p + 1][2] for side in known) and self.component[column[p]] == self.component[column[p + 1]]:
                        fewer = 0  # the crossings of the tubes of the two items, minus their number after the exchange
                        for side in known:
                            a, b = side[p][2], sorted(side[p + 1][2])
                            fewer += sum(bisect_left(b, x) + bisect_right(b, x) - len(b) for x in a)
                        if fewer > 0 or ties and fewer == 0:
                            column[p], column[p + 1] = column[p + 1], column[p]
                            position[column[p]], position[column[p + 1]] = p, p + 1
                            for side in known:
                                side[p], side[p + 1] = side[p + 1], side[p]
                            again |= {c - 1, c, c + 1}
                            total += fewer
            changed = {c for c in again if 0 <= c < len(order)}
            if not total:
                break

    # ------------------------------------------------------------------ heights

    def place(self, height: dict, width: dict, above: dict = {}, below: dict = {}, smallest: dict = {}, box: dict = None, box_width: dict = {}, gap: float = 4.0, pad: float = 3.0, space: float = 10.0, sweeps: int = 24):
        """
        Orders the items and the tubes, and computes their heights.

        - `height`: for every edge, its height, which is at least the sum of the widths of its tubes;
        - `width`: for every tube, its width;
        - `above`, `below`, `smallest`: for every node, the free space above it (for its name) and below it, and its smallest height;
        - `box`, `box_width`: for graphs with weights on the nodes, the height of every node, and the width of every visit. The visits are stacked in the node from its top. If the edges
          on one side of the node are higher together, then they also use the space below the node;
        - `gap`: the space between two edges on the same side of a node;
        - `pad`: how much a node is higher than its edges, on both ends;
        - `space`: the space between two nodes of the same column.
        """
        n = len(self.nodes)
        self.weight, self.width = height, width
        self._find_order(sweeps)
        lp = _Differences()
        top, bottom, port = {}, {}, {}  # every height is a pair of a variable and a number that is added to it
        for item, v in enumerate(self.nodes):
            if box is None:
                upper, lower = lp.variable(-1e-2), lp.variable(1e-2)
                lp.at_least(upper, lower, smallest.get(v, 0) + 2 * pad)
                top[item], bottom[item] = (upper, 0.0), (lower, 0.0)
                port.update(self._pile(lp, v, upper, lower, height, width, gap, pad))
            else:
                upper = lp.variable()
                total = max([box[v]] + [sum(height[e] for e in edges if self._has_tubes(e)) for edges in (self.inn[v], self.out[v])])
                top[item], bottom[item] = (upper, 0.0), (upper, total + 2 * pad)
                port.update(self._pile_at_box(lp, v, upper, height, width, total, box[v], box_width, pad))
        straight = self._find_straight_links()
        for item, e in sorted(self.edge_of.items(), key=lambda x: self.column[x[0]]):
            x = top[straight[item]][0] if item in straight else lp.variable()
            top[item], bottom[item] = (x, 0.0), (x, height[e])
        apart = defaultdict(float)  # for two consecutive items in a column
        for column in self.order:
            for i, j in zip(column, column[1:]):
                between = space * (1 if i < n and j < n else .8 if i < n or j < n else .5) + (above.get(self.nodes[j], 0) if j < n else 0) + (below.get(self.nodes[i], 0) if i < n else 0)
                pair = bottom[i][0], top[j][0]
                apart[pair] = max(apart[pair], between + bottom[i][1] - top[j][1])
            if len(column) > 1:
                lp.costs[top[column[0]][0]] -= 1e-2
                lp.costs[bottom[column[-1]][0]] += 1e-2
        for (i, j), d in apart.items():
            lp.at_least(i, j, d)
        for e, route in self.route.items():
            for i, j in zip(route, route[1:]):
                a, b = port[e, "out"] if i < n else top[i], port[e, "in"] if j < n else top[j]
                if a != b:
                    lp.distance(*a, *b, (1 + height[e]) * (1 if i < n and j < n else 1.5 if i < n or j < n else 3))
        x = lp.solve()
        first = min((x[i] + y - (above.get(self.nodes[item], 0) if item < n else 0) for item, (i, y) in top.items()), default=0)
        self.top, self.bottom = ({item: x[i] + y - first for item, (i, y) in heights.items()} for heights in (top, bottom))
        self.port = {key: x[i] + y - first for key, (i, y) in port.items()}

    def _find_straight_links(self, most=3000):
        """
        For layouts with more than `most` nodes and bends: pairs of a bend, and the bend of the same edge in the column before, that get the same height, which makes the linear program
        smaller. These are bends with the same neighbours, and some columns are left out, such that the edges can go up or down there. Two such pairs between the same columns do not
        cross, because otherwise the linear program could have no solution: each of two groups of edges that cross would have to be above the other one.
        """
        n, straight, near, position = len(self.nodes), {}, {}, {}
        step = len(self.column) // most + 1
        if step > 1:
            for column in self.order:
                edges = [None] + [self.edge_of[i] if i >= n else i for i in column] + [None]
                near.update((i, (edges[p], edges[p + 2])) for p, i in enumerate(column))
                position.update((i, p) for p, i in enumerate(column))
            for c, links in enumerate(self.links, 1):
                pairs = [(i, j) for i, j, _ in links if i >= n and j >= n and near[i] == near[j]] if c % step else []
                a, b = (np.array([position[pair[side]] for pair in pairs]) for side in (0, 1))
                crossed = ((a[:, None] < a) != (b[:, None] < b)).any(axis=1)
                straight.update((j, i) for (i, j), x in zip(pairs, crossed) if not x)
        return straight

    def _pile(self, lp, v, upper, lower, height, width, gap, pad):
        """
        The edges on each side of a node form a pile, which can go up and down, and the tubes go straight through the node, if possible. Returns the heights at which the edges
        leave and enter the node, as pairs of a variable and a number.
        """
        port, piles = {}, []
        for side, edges in (("in", self.ports_in[v]), ("out", self.ports_out[v])):
            if edges:
                x, y, centre = lp.variable(), 0.0, {}
                for e in edges:
                    port[e, side], z = (x, y), y
                    for i, k in self.stack[e]:
                        if i >= 0:
                            centre[i, k + (side == "in")] = z + width[i, k] / 2
                            z += width[i, k]
                    y += height[e] + gap
                lp.at_least(upper, x, pad)
                lp.at_least(x, lower, y - gap + pad)
                piles.append((x, y - gap, centre))
        if len(piles) == 2:
            (x, total, centre), (x2, total2, centre2) = piles
            shifts = defaultdict(float)
            for visit in centre.keys() & centre2.keys():
                shifts[round(centre[visit] - centre2[visit], 1)] += width[visit]
            for shift, w in shifts.items():
                lp.distance(x, shift, x2, 0, 1.5 * w)
            if not shifts:
                lp.distance(x, total / 2, x2, total2 / 2, 1.0)
        return port

    def _has_tubes(self, e):
        return self.tubes[e][0][0] >= 0

    def _pile_at_box(self, lp, v, upper, height, width, total, seen, box_width, pad):
        """
        The same for a node with a weight, in which the visits are stacked from its top. Here every edge with tubes can go up and down inside of the height `total`, and its tubes go
        straight to their places in the stack, if possible. The edges without tubes leave and enter the node inside of the height `seen` of its box, in their order.
        """
        port, place, y = {}, {}, pad
        for visit in self.visits[v]:
            place[visit] = y + box_width[visit] / 2
            y += box_width[visit]
        for side, edges in (("in", self.ports_in[v]), ("out", self.ports_out[v])):
            others = sum(not self._has_tubes(e) for e in edges)
            slot = seen / (others + 1)  # the distance between the edges without tubes, which are at equal distances if there are no tubes
            tubes = sum(height[e] for e in edges if self._has_tubes(e))
            if tubes:
                slot = min(slot, 6.0)
            before, d, y, stretch = upper, pad, pad + (0 if tubes else slot / 2), (seen - slot * others) / (tubes or 1)
            for e in edges:
                if not self._has_tubes(e):
                    port[e, side] = (upper, y + (slot - height[e]) / 2)
                    y += slot
                    continue
                x, z, shifts = lp.variable(), 0.0, defaultdict(float)
                for i, k in self.stack[e]:
                    shifts[round(z + width[i, k] / 2 - place[i, k + (side == "in")], 1)] += width[i, k]
                    z += width[i, k]
                for shift, w in shifts.items():
                    lp.distance(x, shift, upper, 0, 1.5 * w)
                lp.at_least(before, x, d)
                port[e, side], before, d = (x, 0.0), x, height[e]
                y += stretch * height[e]
            if before != upper:
                lp.at_least(before, upper, d - pad - total)
        return port

"""
Drawings of a weighted graph, and of paths or walks in it, as weighted tube maps.

Every path is a tube, whose width is the weight of the path. The weight of an edge is the width of a grey pipe, in which the tubes of the paths through the edge are stacked. So
the error of an edge is the part of the pipe that stays empty, or the part of the tubes that does not fit in it. The idea comes from sequence tube maps (Beyer et al.,
Bioinformatics, 2019) and from Sankey diagrams.

The layout is computed by `tubelayout.py`, and the files are written by `tubecanvas.py`, so a drawing does not need other programs or packages.
"""

import math
import os
import re
from collections import Counter, defaultdict

import networkx as nx
import numpy as np

import flowpaths.utils as utils

from .tubecanvas import Curve, PDFCanvas, SVGCanvas, band, box, escape, line, polygon, segments, text_width
from .tubelayout import TubeLayout

THEMES = {
    "light": dict(
        background="#ffffff", ink="#1b1f24", muted="#5b6470", pipe="#e4e7eb", outline="#aeb6c0", node="#6c7580", error="#d6362f", error_text="#d0312a", hatch=.35, start="#2e9e4f", end="#d0312a",
        paths=["#1f6fb2", "#e0a526", "#3aa99a", "#b57edc", "#883c04", "#822f72", "#2a824a", "#5639b1", "#7ab4ea", "#949938", "#d58bb8", "#55c975"]),
    "dark": dict(
        background="#1e2129", ink="#e8eaee", muted="#a7afbb", pipe="#3a404c", outline="#5d6676", node="#a7afbb", error="#f0565b", error_text="#ff7d78", hatch=.7, start="#4cc272", end="#ff7d78",
        paths=["#2f78c8", "#c99214", "#27aea2", "#b780ec", "#954d05", "#983685", "#748729", "#6349c1", "#8cc0ee", "#c98ba9", "#57b86f", "#0b7f90"]),
}

OPTIONS = dict(
    theme="light", scale="linear", show_graph_edges=True, show_edge_weights=None, show_node_weights=None, show_node_names=True, show_path_weights=False, show_path_weight_on_first_edge=True,
    show_errors=True, show_legend=None, show_graph_title=False, color_nodes=False, path_colors=None, transparent=False, vertical_names=None, height=None, width=None, font_size=12)

# how the width of a tube grows with the weight of its path; for "log", the weight is divided by the smallest weight before
SCALES = {"linear": lambda w: w, "sqrt": math.sqrt, "log": lambda w: math.log2(1 + w), "equal": lambda w: 1.0}


def number(x):
    """A weight as text, with at most four digits that are not exact"""
    x = float(x)
    return f"{x:.0f}" if abs(x) >= 1e4 or x == round(x) else f"{x:.4g}"


def _checked(x, name):
    """A weight as a number, which must be finite and not negative (solvers may return -1e-9 instead of 0)"""
    x = float(x)
    if not -1e-6 <= x < math.inf:
        raise ValueError(f"{__name__}: {name} is {x}, but it must be finite and not negative")
    return max(x, 0.0)


class TubeMap:
    """
    A drawing of a graph, and maybe of paths or walks in it. See `flowpaths.utils.draw` for the parameters.
    """

    SMALLEST = 1.6  # the smallest width of a tube, in pixels

    def __init__(self, G: nx.DiGraph, flow_attr: str = None, paths: list = [], weights: list = [], flow_attr_origin: str = "edge", slacks: list = None, lowerbound_attr: str = None,
                 upperbound_attr: str = None, discordance_tolerance: float = None, subpath_constraints: list = [], subset_constraints: list = [], elements_to_ignore: list = [],
                 additional_starts: list = [], additional_ends: list = [], additional_edges: list = [], **options):
        unknown = set(options) - set(OPTIONS)
        if unknown:
            raise ValueError(f"{__name__}: unknown options {sorted(unknown)}; the options are {sorted(OPTIONS)}")
        self.__dict__.update(OPTIONS)
        self.__dict__.update(options)
        if self.theme not in THEMES or self.scale not in SCALES:
            raise ValueError(f"{__name__}: the theme must be one of {list(THEMES)}, and the scale one of {list(SCALES)}")
        paths, weights, slacks = [list(path) for path in paths], list(weights), [] if slacks is None else list(slacks)
        if weights and len(weights) != len(paths) or slacks and len(slacks) != len(paths):
            raise ValueError(f"{__name__}: there must be as many weights (and slacks) as paths, or none")
        for i, path in enumerate(paths, 1):
            for v in path:
                if v not in G:
                    raise ValueError(f"{__name__}: the node {v} of the path number {i} is not in the graph")
        self.G, self.colors = G, THEMES[self.theme]
        self.on_nodes = flow_attr_origin == "node"
        self.paths, self.weights = paths, [_checked(w, f"the weight of the path number {i}") for i, w in enumerate(weights, 1)] or [1.0] * len(paths)
        self.weighted_paths = len(weights) > 0
        if self.paths and not self.weighted_paths:
            self.scale = "equal"
        self.slacks = [_checked(s, f"the slack of the path number {i}") for i, s in enumerate(slacks, 1)] or [0.0] * len(self.paths)
        self.starts, self.ends = set(additional_starts), set(additional_ends)
        self.steps = [list(zip(p, p[1:])) for p in self.paths]
        edges = dict.fromkeys(G.edges())
        self.extra = {tuple(e) for e in additional_edges if tuple(e) not in edges and e[0] in G and e[1] in G}
        edges.update(dict.fromkeys(tuple(e) for e in additional_edges if tuple(e) in self.extra))
        used = dict.fromkeys(e for steps in self.steps for e in steps)
        edges.update(used)
        if not self.show_graph_edges:
            edges = used
        self.edges = list(edges)
        self.tubes, self.visits = defaultdict(list), defaultdict(list)  # the tubes (path, number of the edge) of every edge, and the visits (path, number of the node) of every node
        for i, steps in enumerate(self.steps):
            for k, e in enumerate(steps):
                self.tubes[e].append((i, k))
            for k, v in enumerate(self.paths[i]):
                self.visits[v].append((i, k))

        # the weights of the graph: on the edges, or on the nodes
        self.f, self.interval, self.tolerance = {}, {}, discordance_tolerance is not None
        for x, data in G.nodes(data=True) if self.on_nodes else (((u, v), data) for u, v, data in G.edges(data=True)):
            if upperbound_attr is not None and data.get(upperbound_attr) is not None:
                low, high = _checked(data.get(lowerbound_attr) or 0, f"the lower bound of {x}"), float(data[upperbound_attr])
                self.interval[x] = (low, high if high == math.inf else _checked(high, f"the upper bound of {x}"))
                self.f[x] = self.interval[x][0 if high == math.inf else 1]
            elif flow_attr is not None and data.get(flow_attr) is not None:
                self.f[x] = _checked(data[flow_attr], f"the weight of {x}")
                if discordance_tolerance is not None:
                    self.interval[x] = (self.f[x] * (1 - discordance_tolerance), self.f[x] * (1 + discordance_tolerance))
        if not self.show_graph_edges or (self.paths and not self.weighted_paths):
            self.f, self.interval = {}, {}
        self.ignored = {x for x in elements_to_ignore if x in self.f}
        self.passes = self.visits if self.on_nodes else self.tubes
        self.explained = {x: sum(self.weights[i] for i, _ in self.passes.get(x, ())) for x in self.f}
        self.f.update({x: max(low, self.explained[x]) for x, (low, high) in self.interval.items() if high == math.inf})  # the pipe is as large as necessary
        few = len(self.f) <= 30
        self.show_edge_weights = not self.on_nodes and (few if self.show_edge_weights is None else self.show_edge_weights)
        self.show_node_weights = self.on_nodes and (few if self.show_node_weights is None else self.show_node_weights)
        self.constraints = [list(c) for c in list(subpath_constraints) + list(subset_constraints) if len(c) > 0]

        # the layout: first the columns, which give the scale, and then the order and the heights
        self.layout = TubeLayout(list(G.nodes()), self.edges, self.paths, list(additional_starts))
        self._find_scale()
        self._find_widths()
        size = self.font_size
        labels = {v: self._node_label(v) for v in G} if self.show_node_names else {}
        longest = max((text_width(name + weight, size) for name, weight in labels.values()), default=0)
        self.vertical = bool(labels) and (longest > 4.6 * size if self.vertical_names is None else self.vertical_names)
        length = {v: text_width(name + weight, size) * 1.04 + 4 for v, (name, weight) in labels.items()}  # the names are in bold
        inside = self.vertical and not self.on_nodes
        above = {v: 0 if inside else length[v] + 4 if self.vertical else size * 1.4 for v in labels}
        smallest = {v: length[v] + 2 if inside else 5 for v in labels}
        if self.show_edge_weights:
            above = {v: a + size * .5 for v, a in above.items()}
        self.bar = size + 6 if inside else 26 if self.on_nodes else 6
        self.half_name = {v: size * .75 if self.vertical else length[v] / 2 for v in labels}
        self.pad = 0 if self.on_nodes else 2 if inside else 3
        space = 1.8 * size if self.show_edge_weights else 10  # the weights are written between the edges
        self.layout.place(self.height_of, self.width_of, above, self.below, smallest, self.box_height if self.on_nodes else None, self.box_width, pad=self.pad, space=space)
        self._find_sides()
        self._find_x()
        self._find_curves()

    # ------------------------------------------------------------------ widths and heights

    def _find_scale(self):
        """The number of pixels for a width of 1, such that the fullest column has a suitable height"""
        positive = [w for w in (self.weights if self.paths else self.f.values()) if w > 0]
        self.smallest = min(positive, default=1.0) if self.scale == "log" else 1.0  # of the weights

        def size(x):
            rest = self.f.get(x, 0) - self.explained.get(x, 0)
            return sum(self._grow(self.weights[i]) for i, _ in self.passes.get(x, ())) + (self._grow(rest) if rest > 0 else 0)

        count = self.layout.totals({e: max(len(self.tubes.get(e, ())), 1) for e in self.edges})  # the number of tubes in every column
        if self.on_nodes:
            total = self.layout.totals({e: sum(self._grow(self.weights[i]) for i, _ in self.tubes.get(e, ())) for e in self.edges}, {v: size(v) for v in self.G})
        else:
            total = self.layout.totals({e: size(e) for e in self.edges})
        self.unit = (self.height or min(40 + 12 * max(count, default=0), 320 if self.scale in ("linear", "equal") else 480)) / (max(total, default=0) or 1)

    def _grow(self, w):
        """The width of a weight, relative to the width of the weight 1"""
        return SCALES[self.scale](w / self.smallest)

    def _stretch(self, x):
        """The widths of the tubes through an edge (or node) with a weight, in units of weight. With slacks, every path takes a part of the error, in proportion to its slack."""
        passes = self.passes.get(x, ())
        widths = [self.weights[i] for i, _ in passes]
        slack = sum(self.slacks[i] for i, _ in passes)
        if slack > 0 and x in self.f and x not in self.ignored:
            part = max(-1.0, min(1.0, (self.f[x] - sum(widths)) / slack))
            widths = [max(w + part * self.slacks[i], 0) for w, (i, _) in zip(widths, passes)]
        return widths

    def _tube(self, i, w):
        """The width of a tube of the path i with the weight w, in pixels. Very thin tubes are drawn too wide, but not if the path goes through the same edge many times."""
        return max(self.SMALLEST / self.repeats[i], self.unit * self._grow(w))

    def _level(self, x, weight):
        """How far a weight reaches from the upper side of an edge (or node), in pixels. The tubes come first, and then the rest of the weight; if the weight is smaller than that of the tubes,
        then the difference is measured from their lower side."""
        rest = weight - self.sum[x]
        return max(self.stacked[x] + math.copysign(self.unit * self._grow(abs(rest)) if abs(rest) > 1e-9 * max(weight, 1) else 0, rest), 0)

    def _find_widths(self):
        """The widths of the tubes, and the heights of the pipes, edges and nodes, in pixels"""
        self.width_of, self.box_width, self.pipe, self.box_height, self.below, self.stacked, self.sum = {}, {}, {}, {}, {}, {}, {}
        self.repeats = [max(Counter(steps).values(), default=1) for steps in self.steps]
        for x in self.G if self.on_nodes else self.edges:
            weights = self._stretch(x)
            widths = [self._tube(i, w) for (i, _), w in zip(self.passes.get(x, ()), weights)]
            (self.box_width if self.on_nodes else self.width_of).update(zip(self.passes.get(x, ()), widths))
            self.stacked[x], self.sum[x] = sum(widths), sum(weights)
            if x in self.f and self.scale != "equal":
                self.pipe[x] = max(self._level(x, self.f[x]), 0 if widths else 1.5)
        if self.on_nodes:
            for e in self.edges:
                self.width_of.update({tube: self._tube(tube[0], self.weights[tube[0]]) for tube in self.tubes.get(e, ())})
            self.box_height = {v: max(self.stacked[v], self.pipe.get(v, 0), 3) for v in self.G}
            # the error bars can be lower than the boxes
            self.below = {v: max(self._level(v, high) - self.box_height[v], 0) for v, (_, high) in self.interval.items() if v in self.pipe and high < math.inf}
        self.height_of = {e: max(sum(self.width_of[tube] for tube in self.tubes.get(e, ())), 0 if self.on_nodes else self.pipe.get(e, 0), 1.5) for e in self.edges}

    def _find_sides(self):
        """The two sides of every tube, relative to the centre of its edge, and the heights of the two sides of every visit to a node with a weight"""
        layout = self.layout
        self.sides, self.box_sides = {}, {}
        for e, stack in layout.stack.items():
            y = -self.height_of[e] / 2
            for tube in stack:
                if tube in self.width_of:
                    self.sides[tube] = (y, y + self.width_of[tube])
                    y += self.width_of[tube]
        if self.on_nodes:
            for v, visits in layout.visits.items():
                y = layout.top[layout.item[v]] + self.pad
                for visit in visits:
                    self.box_sides[visit] = (y, y + self.box_width[visit])
                    y += self.box_width[visit]

    def _ends(self, tube, side):
        """The heights of the two sides of a tube where it leaves ("out") or enters ("in") a node"""
        e = self.steps[tube[0]][tube[1]]
        y = self.layout.port[e, side] + self.height_of[e] / 2
        return y + self.sides[tube][0], y + self.sides[tube][1]

    def _ribbons(self, v):
        """For every visit to a node, the two sides of its tube where it enters the node, and where it leaves the node (None at the ends of a path)"""
        for i, k in self.visits.get(v, ()):
            before = self._ends((i, k - 1), "in") if k > 0 else None
            after = self._ends((i, k), "out") if k < len(self.steps[i]) else None
            if self.on_nodes:
                before = self.box_sides[i, k]
            yield i, k, before, after

    # ------------------------------------------------------------------ columns

    @staticmethod
    def _reach(shift, half, slope, most):
        """The smallest width in which a band of the given half width can go up or down by `shift` without folds, and not too steeply"""
        shift, radius = abs(shift), half + 2
        return max(2 * radius if shift >= 2 * radius else math.sqrt(4 * shift * radius - shift ** 2), min(slope * shift, most))

    def _find_tracks(self, links):
        """
        The places of the curves between two columns. Edges that go up (or down) next to each other get different tracks, because steep curves would overlap: the track of the highest
        edge that goes up is the first one, and so is that of the lowest edge that goes down. Returns the width that all the tracks need.
        """
        layout, nodes = self.layout, len(self.layout.nodes)
        groups = {1: [], -1: []}  # the edges that go up, and those that go down
        for i, j, e in links:
            h = self.height_of[e]
            y0 = (layout.port[e, "out"] if i < nodes and e not in layout.back else layout.top[i]) + h / 2
            y1 = (layout.port[e, "in"] if j < nodes and e not in layout.back else layout.top[j]) + h / 2
            if abs(y1 - y0) > .5:
                groups[1 if y1 < y0 else -1].append((y0, y1, h, e))
        tracks, vertical = {1: [], -1: []}, {1: [], -1: []}  # where every curve starts and ends; the place, the two ends and the width of the vertical parts
        for sign, group in groups.items():
            group.sort(key=lambda x: sign * x[0])
            m = len(group)
            start, height, place, turn = (np.zeros(m) for _ in range(4))
            for r, (y0, y1, h, e) in enumerate(group):
                width = self._reach(y1 - y0, h / 2, .6, 60)
                angle = min(2 * math.atan2(abs(y1 - y0), width), math.pi / 2)
                x = width / 2
                if r:
                    apart = (height[:r] + h) / 2 + 2.5
                    angles = np.maximum(turn[:r], angle)
                    passes = sign * (y1 - start[:r]) < apart  # this edge comes to the height at which the other one starts
                    places = place[:r] + np.maximum((apart - np.abs(y0 - start[:r]) * np.cos(angles)) / np.sin(angles), 0)
                    x = max(x, float(places[passes].max(initial=0.0)))
                start[r], height[r], place[r], turn[r] = y0, h, x, angle
                tracks[sign].append((e, x - width / 2, x + width / 2))
                if abs(y1 - y0) > width:
                    vertical[sign].append((x, min(y0, y1) + width / 2, max(y0, y1) - width / 2, h))
        whole = {sign: max((b for _, _, b in group), default=0.0) for sign, group in tracks.items()}
        move = self._find_move(vertical[1], vertical[-1], whole[1], whole[-1])
        if move:  # all the edges that go up, or all those that go down, move to the right
            sign = 1 if move < 0 else -1
            tracks[sign] = [(e, a + abs(move), b + abs(move)) for e, a, b in tracks[sign]]
            whole[1] = whole[-1] = max(whole[sign] + abs(move), whole[-sign])
        for sign, group in tracks.items():
            self.track.update({(e, layout.column[links[0][0]]): (whole[sign], a / whole[sign], b / whole[sign]) for e, a, b in group})
        return max(whole.values())

    @staticmethod
    def _find_move(up, down, width_up, width_down):
        """
        How far the edges that go down must move to the right (or those that go up, if this is negative), such that no vertical part of an edge that goes up is on a vertical part of
        an edge that goes down. The vertical parts are given as `(x, top, bottom, width)`.
        """
        if not up or not down:
            return 0.0
        (x, top, bottom, h), (x2, top2, bottom2, h2) = np.array(up).T[:, :, None], np.array(down).T[:, None, :]
        meet = np.minimum(bottom, bottom2) - np.maximum(top, top2) > 2
        middle, apart = (x - x2)[meet], ((h + h2) / 2 + 3)[meet]  # the moves between middle - apart and middle + apart are not allowed
        moves = np.concatenate([[0.0], middle - apart, middle + apart])
        moves = moves[~(np.abs(moves[:, None] - middle) < apart - 1e-6).any(axis=1)]
        return float(min(moves, key=lambda move: (max(width_up + max(-move, 0), width_down + max(move, 0)), abs(move))))

    def _find_x(self):
        """
        The columns are as wide as the tubes inside of their nodes need, and the gaps between them as wide as the curves of the edges need. Next to a column there is also room for the
        edges that turn around, and for the weights of the paths that start in it.
        """
        layout, size = self.layout, self.font_size
        n, nodes = max(layout.column, default=-1) + 1, len(layout.nodes)
        half = [4.0 + (self.bar / 2 if self.on_nodes or self.vertical else 0)] * n  # half of the width of a column
        for v in layout.nodes:
            c = layout.column[layout.item[v]]
            for i, k, before, after in self._ribbons(v):
                if before and after:
                    width = self._reach((sum(after) - sum(before)) / 2, max(after[1] - after[0], before[1] - before[0]) / 2, .3, 60)
                    half[c] = max(half[c], self.bar / 2 + width if self.on_nodes else width / 2)
        space_left, space_right, self.turn, self.track = [0.0] * n, [0.0] * n, {}, {}
        turns = defaultdict(list)
        for i, j, side in layout.turns:
            e = layout.edge_of[j]
            turns[layout.column[i], side].append((layout.port[e, "out" if side == "right" else "in"], layout.top[j], self.height_of[e], e))
        for (c, side), group in turns.items():  # the edges that turn around, from the nearest to the farthest from the column
            placed = []
            for y0, y1, h, e in sorted(group, key=lambda t: abs(t[0] - t[1])):
                radius = min(abs(y0 - y1) / 2, h / 2 + 8)
                x = max([radius] + [x2 + (h + h2) / 2 + 4 for low, high, x2, h2 in placed if low < max(y0, y1) + h + 3 and min(y0, y1) < high + 3])
                placed.append((min(y0, y1), max(y0, y1) + h, x, h))
                self.turn[e, side] = (x, radius)
                space = space_right if side == "right" else space_left
                space[c] = max(space[c], x + h / 2 + 4)
        names = [0.0] * n  # half of the width of the longest name
        for v in layout.nodes:
            c = layout.column[layout.item[v]]
            names[c] = max(names[c], self.half_name.get(v, 0))
            first = [i for i, k in self.visits.get(v, ()) if k == 0]
            if first and self.weighted_paths and self.show_path_weight_on_first_edge:
                space_left[c] = max(space_left[c], max(text_width(self._path_label(i), size) for i in first) + 16 + self.bar / 2 - half[c])
        need = [14.0 if self.vertical else 3.5 * size if self.show_edge_weights else 22.0] * n
        for c, links in enumerate(layout.links):
            need[c] = max(need[c], self._find_tracks(links), max(text_width("".join(self._weight_label(e)), size) + 12 for _, _, e in links) if self.show_edge_weights else 0)
        self._place_columns(half, need, space_left, space_right, names)
        missing = (self.width or 0) - self.drawing_width
        if missing > 0 and n > 1:  # the narrowest gaps between the columns become wider
            gaps = [end - start for start, end in self.free]
            total, r = missing, 0
            for gap in sorted(gaps[:-1]):
                if total >= r * gap:
                    total, r = total + gap, r + 1
            self._place_columns(half, [max(gap, total / r) for gap in gaps[:-1]] + gaps[-1:], space_left, space_right, names)
        for c, links in enumerate(layout.links[:n - 1] if n else []):
            start, end = self.free[c]
            for _, _, e in links:
                whole, a, b = self.track.get((e, c), (1.0, 0.0, 1.0))  # relative to the space that the edges in the same direction need
                self.track[e, c] = (start + a * (end - start), start + b * (end - start))

    def _place_columns(self, half, need, space_left, space_right, names):
        """The columns one after the other, if half of their widths, the gaps after them, the free space on both sides, and half of the widths of their names are known"""
        n = len(half)
        self.left, self.centre, self.right, self.free, x = [], [], [], [], 8.0  # of every column, and where the curves between a column and the next one start and end
        for c in range(n):
            x += space_left[c]
            if c == 0:
                x = max(x, 8 + names[0] - half[0])
            self.left.append(x)
            self.centre.append(x + half[c])
            self.right.append(x + 2 * half[c])
            start = self.right[c] + space_right[c]
            x = start + need[c]
            if c + 1 < n:  # the names in consecutive columns do not overlap
                x = max(x, self.centre[c] + names[c] + names[c + 1] + 6 - half[c + 1] - space_left[c + 1])
            self.free.append((start, x))
        self.drawing_width = max(self.right[-1] + space_right[-1], self.centre[-1] + names[-1]) + 8 if n else 16.0
        lowest = [y + (self.below.get(self.layout.nodes[item], 0) if item < len(self.layout.nodes) else 0) for item, y in self.layout.bottom.items()]
        self.drawing_height = max(lowest, default=0) + 8

    def _find_curves(self):
        """The centre line of every edge, from the right side of the column of its first node to the left side of the column of its last node"""
        layout, self.curve = self.layout, {}
        for e, route in layout.route.items():
            h = self.height_of[e] / 2
            c, last = layout.column[route[0]], layout.column[route[-1]]
            y, goal = layout.port[e, "out"] + h, layout.port[e, "in"] + h
            curve = self.curve[e] = Curve(self.right[c], y)
            if e not in layout.back:
                for item in route[1:]:
                    c, (start, end) = c + 1, self.track[e, c]
                    y, before = goal if c == last else layout.top[item] + h, y
                    curve.line(start - self.right[c - 1]).shift(end - start, y - before).line(self.left[c] - end)
                    if c < last:
                        curve.line(self.right[c] - self.left[c])
                continue
            bends = [layout.top[item] + h for item in route[1:-1]]
            self._turn_around(curve, *self.turn[e, "right"], bends[0] - y)
            for y, after in zip(bends, bends[1:] + [None]):
                curve.line(self.right[c] - self.left[c])
                if after is not None:
                    start, end = self.track[e, c - 1]
                    curve.line(self.left[c] - end).shift(end - start, y - after).line(start - self.right[c - 1])
                    c -= 1
            self._turn_around(curve, *self.turn[e, "left"], bends[-1] - goal)

    @staticmethod
    def _turn_around(curve, x, radius, turn):
        """Turns to the right-hand side if `turn` is positive, and to the left-hand side otherwise, and goes back to where it started"""
        quarter = math.copysign(math.pi / 2, turn)
        curve.line(x - radius).arc(quarter, radius).line(abs(turn) - 2 * radius).arc(quarter, radius).line(x - radius)

    # ------------------------------------------------------------------ the tube of a path

    def _tube_curves(self, i, first=0, last=None):
        """The upper and the lower side of the tube of a path, from its node number `first` to its node number `last`, as lists of curves"""
        layout, path, steps = self.layout, self.paths[i], self.steps[i]
        last = len(path) - 1 if last is None else last
        sides = ([], [])
        for k in range(first, last + 1):
            c, v = layout.column[layout.item[path[k]]], path[k]
            before = self._ends((i, k - 1), "in") if k > first else None
            after = self._ends((i, k), "out") if k < last else None
            left, right, x = self.left[c], self.right[c], self.centre[c]
            if self.on_nodes:
                here = self.box_sides[i, k]
                if before:
                    self._ribbon(sides, left, x - self.bar / 2, before, here)
                self._ribbon(sides, x - self.bar / 2, x + self.bar / 2, here, here)
                if after:
                    self._ribbon(sides, x + self.bar / 2, right, here, after)
            elif before or after:
                self._ribbon(sides, left if before else x, right if after else x, before or after, after or before)
            if k < last:
                for side in (0, 1):
                    sides[side].append(self.curve[steps[k]].offset(self.sides[i, k][side]))
        return sides

    @staticmethod
    def _ribbon(sides, x0, x1, before, after):
        """The part of a tube between two vertical lines"""
        shift, half0, half1 = (sum(after) - sum(before)) / 2, (before[1] - before[0]) / 2, (after[1] - after[0]) / 2
        centre = Curve(x0, 0).shift(x1 - x0, shift).parts
        for side, sign in ((0, -1), (1, 1)):
            move, radii = after[side] - before[side], None
            if len(centre) > 1 and move * shift > 0:  # almost parallel to the centre line
                direction = math.copysign(1, shift) * sign
                radii = (centre[0][1] - direction * half0, centre[-1][1] + direction * half1)
            sides[side].append(Curve(x0, before[side]).shift(x1 - x0, move, radii))

    # ------------------------------------------------------------------ texts

    def _path_label(self, i):
        return number(self.weights[i]) + (f" ± {number(self.slacks[i])}" if self.slacks[i] else "")

    def _weight_label(self, x):
        """The weight of an edge or node, and the error"""
        if x not in self.f:
            return "", ""
        if x in self.interval:
            low, high = self.interval[x]
            return number(self.f[x]) if self.tolerance or low == high else f"≥ {number(low)}" if high == math.inf else f"{number(low)}–{number(high)}", ""
        error = self.explained[x] - self.f[x]
        shown = self.show_errors and self.paths and x not in self.ignored and not any(self.slacks) and abs(error) > 1e-6 * max(1, self.f[x])
        return number(self.f[x]), ("+" if error > 0 else "−") + number(abs(error)) if shown else ""

    def _node_label(self, v):
        weight = self._weight_label(v)[0] if self.show_node_weights else ""
        return str(v), " " + weight if weight else ""

    def _discordant(self, x):
        low, high = self.interval[x]
        return not low - 1e-6 <= self.explained[x] <= high + 1e-6

    # ------------------------------------------------------------------ the parts of the drawing

    def _draw(self, canvas):
        """Draws everything, and returns the left upper corner, the width and the height of the page"""
        self._draw_graph(canvas)
        self._draw_tubes(canvas)
        if self.paths and self.show_errors:
            self._draw_errors(canvas)
        self._draw_directions(canvas)
        self._draw_intervals(canvas)
        self._draw_constraints(canvas)
        self._draw_nodes(canvas)
        if self.show_edge_weights:
            self._draw_edge_weights(canvas)
        self._draw_path_weights(canvas)
        top, width, height = 0, self.drawing_width, self.drawing_height
        title = self.G.graph.get("id") if self.show_graph_title else None
        if title:
            top, size, title = -2.2 * self.font_size, 1.2 * self.font_size, str(title)
            width = max(width, min(text_width(title, size) * 1.04 + 16, 400))
            if text_width(title, size) * 1.04 + 16 > width:
                while title and text_width(title + "…", size) * 1.04 + 16 > width:
                    title = title[:-1]
                title += "…"
            canvas.text(8, top / 2, title, size, self.colors["ink"], anchor="start", bold=True)
        if self.show_legend or (self.show_legend is None and self.scale in ("sqrt", "log")):
            width, height = self._draw_legend(canvas, width, height)
        return 0, top, width, height - top

    def _to_bars(self, e):
        """The centre line of an edge without tubes goes on to the bars of its nodes"""
        if self.tubes.get(e):
            return self.curve[e]
        side = self.bar / 2 if self.on_nodes else 0
        c, d = (self.layout.column[self.layout.item[v]] for v in e)
        return self.curve[e].extended(self.right[c] - self.centre[c] - side, self.centre[d] - self.left[d] - side)

    def _draw_graph(self, canvas):
        t = self.colors
        for e in self.edges:
            curve, h = self._to_bars(e), self.height_of[e] / 2
            if not self.on_nodes and e in self.pipe:
                dash = (4, 3) if e in self.ignored else None
                canvas.shape(band([curve.offset(-h)], [curve.offset(self.pipe[e] - h)]), fill=t["background"] if dash else t["pipe"], stroke=t["outline"], width=.8, dash=dash, title=self._title(e))
            elif not self.tubes.get(e):
                canvas.shape(line(curve), stroke=t["muted"] if e in self.extra else t["outline"], width=1.5, dash=(5, 4) if e in self.extra else None, title=self._title(e))
        if self.on_nodes:
            for v in self.G:
                if v in self.pipe:
                    canvas.shape(box(*self._box(v), self.bar, self.pipe[v]), fill=t["background"] if v in self.ignored else t["pipe"])

    def _box(self, v):
        """The upper left corner of a node with a weight"""
        item = self.layout.item[v]
        return self.centre[self.layout.column[item]] - self.bar / 2, self.layout.top[item] + self.pad

    def _title(self, x):
        name = " → ".join(map(str, x)) if x in self.curve else str(x)
        if x not in self.f:
            return name
        low, high = self.interval.get(x, (0, math.inf))
        text = f"{name}: " + (f"weight {number(self.f[x])}" if x not in self.interval else f"between {number(low)} and {number(high)}" if high < math.inf else f"at least {number(low)}")
        return text + (f", paths {number(self.explained[x])}" if self.paths and self.weighted_paths else "")

    def _draw_tubes(self, canvas):
        t = self.colors
        for i in sorted(range(len(self.paths)), key=lambda i: -self.weights[i]):
            upper, lower = self._tube_curves(i)
            if upper:
                thinnest = min(self.width_of[i, k] for k in range(len(self.steps[i]))) if self.steps[i] else 5
                label = f"path {i + 1}" + (f", weight {self._path_label(i)}" if self.weighted_paths else "")
                canvas.shape(band(upper, lower), fill=self._path_color(i), stroke=t["background"], width=min(1.2, .3 * thinnest), title=label, attributes=f' class="tube" data-path="{i}"')

    def _path_color(self, i):
        colors = self.path_colors or self.colors["paths"]
        return colors[i % len(colors)]

    def _part(self, x, a, b):
        """The part of an edge or node between two heights, measured from its upper side"""
        if self.on_nodes:
            left, top = self._box(x)
            return box(left, top + a, self.bar, b - a)
        h = self.height_of[x] / 2
        return band([self.curve[x].offset(a - h)], [self.curve[x].offset(b - h)])

    def _draw_errors(self, canvas):
        t = self.colors
        for x, pipe in self.pipe.items():
            stacked = self.stacked[x]
            if x in self.ignored or x in self.interval or abs(stacked - pipe) < .3:
                continue
            if abs(stacked - pipe) < 2.5 and not self.on_nodes:  # a thin line
                middle = self.curve[x].offset((stacked + pipe) / 2 - self.height_of[x] / 2)
                canvas.shape(line(middle), stroke=t["error"], width=max(abs(stacked - pipe), 1), dash=(3, 2) if stacked < pipe else None, title=self._title(x))
            elif stacked > pipe:
                canvas.shape(self._part(x, pipe, stacked), stroke=t["error"], width=1.0, hatch=True, title=self._title(x))
            else:
                canvas.shape(self._part(x, stacked, pipe), fill=t["background"], stroke=t["error"], width=1.0, dash=(3, 2), title=self._title(x))

    def _draw_directions(self, canvas):
        """A small triangle on every edge that goes back"""
        for e in [e for e in self.edges if e in self.layout.back]:
            x, y, angle = self.curve[e].at(.5)
            size = min(5.0, max(self.height_of[e] * .36, 3))
            dx, dy = size * math.cos(angle), size * math.sin(angle)
            canvas.shape(polygon((x + dx, y + dy), (x - .8 * dx - dy, y - .8 * dy + dx), (x - .8 * dx + dy, y - .8 * dy - dx)), fill=self.colors["background"] if self.height_of[e] >= 7 else self.colors["ink"])

    def _draw_intervals(self, canvas):
        t = self.colors
        for x in [x for x in self.pipe if x in self.interval]:
            a, b = (self._level(x, min(weight, self.f[x]) if self.interval[x][1] == math.inf else weight) for weight in self.interval[x])
            if x in self.ignored or b - a < 2:
                continue
            if self.on_nodes:
                left, top = self._box(x)
                points, across = [(left + self.bar / 2, top + a), (left + self.bar / 2, top + b)], (4, 0)
            else:
                h = self.height_of[x] / 2
                points = [self.curve[x].offset(y - h).at(.5)[:2] for y in (a, b)]
                length = math.dist(*points) or 1
                across = (4 * (points[1][1] - points[0][1]) / length, -4 * (points[1][0] - points[0][0]) / length)
            ends = points[:1] if self.interval[x][1] == math.inf else points
            bar = segments(points, *([(px - across[0], py - across[1]), (px + across[0], py + across[1])] for px, py in ends))
            canvas.shape(bar, stroke=t["background"], width=4)
            canvas.shape(bar, stroke=t["ink"], width=1.5)

    def _constraint_runs(self, constraint):
        """The path that contains the largest part of a constraint, and the parts of this path that are in the constraint, as pairs of numbers of its nodes"""
        of_edges = isinstance(constraint[0], (tuple, list)) and constraint[0] not in self.G
        elements = {tuple(x) for x in constraint} if of_edges else set(constraint)
        sequences = self.steps if of_edges else self.paths
        best = max(range(len(self.paths)), key=lambda i: (len(elements & set(sequences[i])), self.weights[i]), default=None)
        if best is None:
            return None, []
        runs = []
        for k, x in enumerate(sequences[best]):
            if x in elements:
                if runs and runs[-1][1] == (k if of_edges else k - 1):
                    runs[-1][1] = k + 1 if of_edges else k
                else:
                    runs.append([k, k + 1 if of_edges else k])
        return best, runs

    def _draw_constraints(self, canvas):
        t = self.colors
        for number_, constraint in enumerate(self.constraints, 1):
            path, runs = self._constraint_runs(constraint)
            shapes, outline = [], 2.0
            if path is not None:
                outline = min(outline, max(.25 * self.unit * self._grow(self.weights[path]), .8))  # thinner around thin tubes
                for first, last in runs:
                    if first < last or self.on_nodes:
                        shapes.append(band(*self._tube_curves(path, first, last)))
            else:  # no paths: the edges or nodes of the graph
                for x in constraint:
                    if x in self.G and self.on_nodes:
                        shapes.append(box(*self._box(x), self.bar, self.box_height[x]))
                    elif not isinstance(x, str) and tuple(x) in self.curve:
                        curve, h = self._to_bars(tuple(x)), self.height_of[tuple(x)] / 2
                        shapes.append(band([curve.offset(-h)], [curve.offset(h)]))
            for shape in shapes:
                canvas.shape(shape, stroke=t["ink"], width=outline, title=f"constraint {number_}")

    def _draw_nodes(self, canvas):
        t, layout, size = self.colors, self.layout, self.font_size
        for v in layout.nodes:
            item = layout.item[v]
            x, top, bottom = self.centre[layout.column[item]], layout.top[item], layout.bottom[item]
            color = (t["start"] if v in self.starts else t["end"] if v in self.ends else None) if self.color_nodes else None
            wrong = self.on_nodes and v in self.interval and self.paths and v not in self.ignored and self._discordant(v)
            if self.on_nodes:
                canvas.shape(box(*self._box(v), self.bar, self.pipe.get(v, self.box_height[v]), 1.5), stroke=color or (t["error"] if wrong else t["node"]), width=2 if color or wrong else 1.1)
            else:
                canvas.shape(box(x - self.bar / 2, top, self.bar, bottom - top, 3), fill=t["background"], stroke=color or t["node"], width=2 if color else 1.2, title=str(v))
            if not self.show_node_names:
                continue
            name, weight = self._node_label(v)
            if self.vertical and not self.on_nodes:
                canvas.text(x, (top + bottom) / 2, name, size, t["ink"], upwards=True)
            elif self.vertical:
                canvas.text(x, top - 4, name + weight, size, t["ink"], anchor="start", upwards=True, halo=t["background"])
            else:
                width = text_width(name, size) * 1.04 + text_width(weight, size)
                y = top - size * .68
                canvas.text(x - width / 2, y, name, size, t["ink"], anchor="start", bold=True, halo=t["background"])
                if weight:
                    canvas.text(x + width / 2, y, weight.strip(), size, t["error_text"] if wrong else t["muted"], anchor="end", halo=t["background"])

    def _draw_edge_weights(self, canvas):
        """Every weight is written next to its edge, at a place where it hides as little as possible"""
        t, size, cell, layout = self.colors, self.font_size, 3.0, self.layout
        used = np.zeros((int(self.drawing_height / cell) + 2, int(self.drawing_width / cell) + 2), dtype=np.float32)

        def area(x0, y0, x1, y1):
            return (slice(max(int(y0 / cell), 0), max(int(y1 / cell), 0) + 1), slice(max(int(x0 / cell), 0), max(int(x1 / cell), 0) + 1))

        for e in self.edges:
            h = self.height_of[e] / 2
            for x, y, angle in self._to_bars(e).sample(cell):
                used[area(x - h * abs(math.sin(angle)), y - h * abs(math.cos(angle)), x + h * abs(math.sin(angle)), y + h * abs(math.cos(angle)))] = 1
        for v in layout.nodes:
            item = layout.item[v]
            x, top = self.centre[layout.column[item]], layout.top[item]
            used[area(x - self.bar / 2, top, x + self.bar / 2, layout.bottom[item])] = 4
            if self.show_node_names and not self.vertical:
                used[area(x - self.half_name[v], top - size * 1.3, x + self.half_name[v], top)] = 4
        for e in sorted((e for e in self.edges if e in self.f), key=lambda e: self.curve[e].length()):
            weight, error = self._weight_label(e)
            width, best = text_width(weight + error, size) + (2 if error else 0), None
            for rank, place in enumerate((.5, .42, .58, .34, .66, .26, .74, .18, .82, .1, .9)):
                x, y, angle = self.curve[e].at(place)
                for side in (-1, 1):
                    away = side * (self.height_of[e] / 2 + abs(math.sin(angle)) * width / 2 + abs(math.cos(angle)) * size * .42 + 2.5)
                    a, b = x - away * math.sin(angle), y + away * math.cos(angle)
                    if b - size / 2 < 0 or b + size / 2 > self.drawing_height:
                        continue
                    where = area(a - width / 2, b - size * .4, a + width / 2, b + size * .4)
                    cost = float(used[where].mean()) + .012 * rank + (.03 if side > 0 else 0)
                    if best is None or cost < best[0]:
                        best = (cost, a, b, where)
            if best:
                _, a, b, where = best
                used[where] = 4
                canvas.text(a - width / 2, b, weight, size, t["muted"], anchor="start", halo=t["background"])
                if error:
                    canvas.text(a + width / 2, b, error, size, t["error_text"], anchor="end", bold=True, halo=t["background"])

    def _draw_path_weights(self, canvas):
        t, size, layout = self.colors, self.font_size, self.layout
        if not self.weighted_paths:
            return
        if self.show_path_weights:  # in every tube that is wide enough
            for i, steps in enumerate(self.steps):
                for k, e in enumerate(steps):
                    a, b = self.sides[i, k]
                    if b - a >= size * .8:
                        x, y, _ = self.curve[e].offset((a + b) / 2).at(.5)
                        canvas.text(x, y, number(self.weights[i]), min(size, (b - a) * .9), _ink_on(self._path_color(i)), bold=True)
        if not self.show_path_weight_on_first_edge:
            return
        columns = defaultdict(list)  # next to the first node of every path
        for v in layout.nodes:
            for i, k in layout.visits.get(v, ()):
                if k == 0:
                    sides = self.box_sides[i, k] if self.on_nodes else self._ends((i, k), "out") if self.steps[i] else (layout.top[layout.item[v]], layout.bottom[layout.item[v]])
                    columns[layout.column[layout.item[v]]].append((sum(sides) / 2, i))
        for c, first in columns.items():
            first.sort()
            x = self.centre[c] - self.bar / 2
            for (y, i), place in zip(first, _spread([y for y, _ in first], size * 1.05)):
                canvas.shape(segments([(x - 1, y), (x - 4, y), (x - 9, place), (x - 11, place)]), stroke=self._path_color(i), width=1.5)
                canvas.text(x - 13, place, self._path_label(i), size, t["ink"], anchor="end", bold=True)

    # ------------------------------------------------------------------ the legend

    def _legend(self):
        """The entries of the legend: the kind of the symbol, its height, and the text"""
        what, entries = "node" if self.on_nodes else "edge", []
        weights = [w for w in (self.weights if self.paths else self.f.values()) if w > 0]
        if self.scale in ("sqrt", "log") and weights:
            powers = range(math.ceil(math.log10(min(weights)) - 1e-9), math.floor(math.log10(max(weights)) + 1e-9) + 1)
            samples = [10.0 ** k for k in powers[::-1][::math.ceil(len(powers) / 5) or 1][::-1]] if len(powers) > 1 else sorted({min(weights), max(weights)})
            name = "logarithmic scale" if self.scale == "log" else "square root scale"
            entries += [("sample", max(self.unit * self._grow(w), self.SMALLEST), number(w) + (f" ({name})" if w == samples[-1] else "")) for w in samples]
        if not self.show_legend:
            return entries
        checked = [x for x in self.pipe if x not in self.ignored and x not in self.interval] if self.paths and self.show_errors else []
        if any(self.stacked[x] < self.pipe[x] - .3 for x in self.pipe.keys() - checked - self.ignored):  # the grey pipe is visible
            entries.append(("pipe", 10, f"weight of the {what}"))
        if checked:
            if any(self.stacked[x] < self.pipe[x] - .3 for x in checked):
                entries.append(("missing", 10, "part without paths"))
            if any(self.stacked[x] > self.pipe[x] + .3 for x in checked):
                entries.append(("excess", 10, "paths above the weight"))
        if any(self.slacks):
            entries.append(("slack", 10, "slack of the path"))
        if self.interval.keys() & self.pipe.keys():
            entries.append(("interval", 12, "allowed weights"))
        if self.constraints:
            entries.append(("constraint", 10, "constraint"))
        if any(e in self.extra for e in self.edges):
            entries.append(("extra", 10, "additional edge"))
        return entries

    def _draw_legend(self, canvas, width, height):
        """Writes the legend below the drawing, in lines, and returns the new width and height of the page"""
        t, size, entries = self.colors, self.font_size, self._legend()
        if not entries:
            return width, height
        x, y, line_height = 8.0, height + 8, max(max(h for _, h, _ in entries), 1.3 * size) + 6
        for kind, h, text in entries:
            needed = 30 + text_width(text, size)
            if x > 8 and x + needed > width - 8:
                x, y = 8.0, y + line_height
            middle = y + line_height / 2
            shape = box(x, middle - h / 2, 22, h)
            if kind == "interval":
                bar = segments([(x + 11, middle - h / 2), (x + 11, middle + h / 2)], [(x + 7, middle - h / 2), (x + 15, middle - h / 2)], [(x + 7, middle + h / 2), (x + 15, middle + h / 2)])
                canvas.shape(bar, stroke=t["ink"], width=1.5)
            elif kind == "extra":
                canvas.shape(segments([(x, middle), (x + 22, middle)]), stroke=t["muted"], width=1.5, dash=(5, 4))
            elif kind == "slack":
                canvas.text(x + 11, middle, "±", 1.2 * size, t["ink"], bold=True)
            else:
                style = {"sample": dict(fill=t["muted"]), "pipe": dict(fill=t["pipe"], stroke=t["outline"], width=.8), "missing": dict(stroke=t["error"], dash=(3, 2)),
                         "excess": dict(stroke=t["error"], hatch=True), "constraint": dict(stroke=t["ink"], width=2)}[kind]
                canvas.shape(shape, **style)
            canvas.text(x + 27, middle, text, size, t["ink"], anchor="start")
            width = max(width, x + needed + 8)
            x += needed + 16
        return width, y + line_height + 4

    # ------------------------------------------------------------------ files

    def svg(self):
        """The drawing as the text of an SVG file"""
        return self._write(SVGCanvas(self.colors))

    def pdf(self):
        """The drawing as the bytes of a PDF file with one page"""
        canvas = PDFCanvas(self.colors)
        content = self._write(canvas)
        if canvas.missing:
            utils.logger.warning(f"{__name__}: the PDF file shows some characters as '?': {' '.join(sorted(canvas.missing))}. SVG and HTML files show them.")
        return content

    def _write(self, canvas):
        return canvas.document(*self._draw(canvas), str(self.G.graph.get("id", "Graph")), self.transparent)

    def html(self):
        """The drawing as the text of a web page, with a table of the paths. A path is highlighted if the mouse is on it, or after a click on it, and the drawing can be enlarged."""
        rows = []
        for i, path in enumerate(self.paths):
            nodes = " → ".join(map(str, path))
            cells = [f'<i style="background:{self._path_color(i)}"></i>{i + 1}'] + ([escape(self._path_label(i))] if self.weighted_paths else []) + [str(len(path))]
            rows.append(f'<tr data-path="{i}">' + "".join(f"<td>{cell}</td>" for cell in cells) + f'<td title="{escape(nodes)}">{escape(nodes)}</td></tr>')
        head = ["path"] + (["weight"] if self.weighted_paths else []) + ["nodes", "sequence of nodes"]
        table = f'<table><tr>{"".join(f"<th>{x}</th>" for x in head)}</tr>{"".join(rows)}</table>' if rows else ""
        title = escape(self.G.graph.get("id", "Graph"))
        size = f"{self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges" + (f", {len(self.paths)} paths" if self.paths else "")
        texts = dict(self.colors, title=title, size=size, table=table, svg=self.svg())
        return re.sub(r"\[\[(\w+)\]\]", lambda match: str(texts[match[1]]), _PAGE)

    def save(self, filename):
        """Writes the drawing to a file. The extension is .svg, .pdf or .html."""
        kind = os.path.splitext(str(filename))[1].lower()
        if kind in (".svg", ".html", ".htm"):
            content = (self.svg() if kind == ".svg" else self.html()).encode("utf-8")
        elif kind == ".pdf":
            content = self.pdf()
        else:
            raise ValueError(f"{__name__}: cannot write {filename}; the extension must be .svg, .pdf or .html")
        with open(filename, "wb") as file:
            file.write(content)
        return self

    def _repr_svg_(self):  # Jupyter shows this
        return self.svg()


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>[[title]]</title><style>
body { margin: 0; font: 14px Helvetica, Arial, sans-serif; color: [[ink]]; background: [[background]]; display: flex; flex-direction: column; height: 100vh }
header { padding: 8px 12px; border-bottom: 1px solid [[outline]]; display: flex; gap: 12px; align-items: center; flex-wrap: wrap }
header b { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 60% } header span { color: [[muted]]; flex: 1 }
button { font: inherit; color: inherit; background: [[pipe]]; border: 1px solid [[outline]]; border-radius: 4px; padding: 3px 10px; cursor: pointer }
#map { flex: 1; overflow: auto; min-height: 0 }
#paths { max-height: 30vh; overflow: auto; border-top: 1px solid [[outline]] }
svg { display: block }
table { border-collapse: collapse; width: 100%; table-layout: fixed; font-variant-numeric: tabular-nums }
th, td { text-align: left; padding: 3px 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-weight: normal; width: 90px }
th { color: [[muted]] } th:last-child, td:last-child { width: auto }
td i { display: inline-block; width: 12px; height: 12px; border-radius: 2px; margin-right: 7px; vertical-align: -1px }
.tube, tr[data-path] { cursor: pointer } .tube { transition: opacity .12s }
.one .tube { opacity: .12 } .one .tube.on { opacity: 1 } tr.on { background: [[pipe]] }
</style></head><body>
<header><b>[[title]]</b><span>[[size]]</span><div><button data-zoom="0.8" title="smaller">−</button> <button data-zoom="1.25" title="larger">+</button> <button data-zoom="fit">whole width</button></div></header>
<div id="map">[[svg]]</div><div id="paths">[[table]]</div>
<script>
const map = document.getElementById("map"), svg = map.querySelector("svg"), width = svg.viewBox.baseVal.width, height = svg.viewBox.baseVal.height;
const parts = [...document.querySelectorAll("[data-path]")];
let chosen = null, zoom = 1;
function show(path) { svg.classList.toggle("one", path !== null); parts.forEach(x => x.classList.toggle("on", x.dataset.path === path)); }
parts.forEach(x => {
  x.addEventListener("mouseenter", () => chosen === null && show(x.dataset.path));
  x.addEventListener("mouseleave", () => chosen === null && show(null));
  x.addEventListener("click", event => { chosen = chosen === x.dataset.path ? null : x.dataset.path; show(chosen); event.stopPropagation(); });
});
document.body.addEventListener("click", event => { if (!event.target.closest("button")) { chosen = null; show(null); } });
function resize(factor, x = map.clientWidth / 2, y = map.clientHeight / 2) {
  const before = zoom; zoom = Math.min(Math.max(zoom * factor, .02), 20);
  svg.setAttribute("width", width * zoom); svg.setAttribute("height", height * zoom);
  map.scrollLeft = (map.scrollLeft + x) * zoom / before - x; map.scrollTop = (map.scrollTop + y) * zoom / before - y;
}
document.querySelectorAll("button").forEach(b => b.addEventListener("click", () => resize(b.dataset.zoom === "fit" ? map.clientWidth / width / zoom : +b.dataset.zoom)));
map.addEventListener("wheel", event => { if (event.ctrlKey || event.metaKey) { event.preventDefault(); const r = map.getBoundingClientRect(); resize(event.deltaY < 0 ? 1.15 : 1 / 1.15, event.clientX - r.left, event.clientY - r.top); } }, { passive: false });
</script></body></html>
"""


def _spread(heights, distance):
    """Heights that are as near as possible to the given ones (which are increasing), and at least `distance` apart"""
    blocks = []  # (sum, number) of the heights, minus their places in an equally spaced row
    for r, y in enumerate(heights):
        blocks.append([y - r * distance, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    places = [total / count for total, count in blocks for _ in range(count)]
    return [y + r * distance for r, y in enumerate(places)]


def _ink_on(color):
    """Black or white, whichever is easier to read on the colour"""
    r, g, b = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return "#14161b" if .2126 * r ** 2.2 + .7152 * g ** 2.2 + .0722 * b ** 2.2 > .2 else "#ffffff"

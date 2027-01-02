"""Weighted tube maps: `flowpaths.utils.draw` with the style "tubes", and the classes `TubeMap` and `TubeLayout`"""

import math
import os
import random
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zlib

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils.tubelayout import TubeLayout
from flowpaths.utils.tubemap import TubeMap

EDGES = ["sa", "sb", "ab", "ac", "bc", "cd", "ct", "dt"]


def graph(weights, edges=EDGES, attr="flow"):
    G = nx.DiGraph()
    for (u, v), w in zip(edges, weights):
        G.add_edge(u, v, **{attr: w})
    return G


def paths(*names):
    return [list(name) for name in names]


FLOW = graph([6, 7, 2, 4, 9, 6, 7, 6])
WITH_ERRORS = graph([3, 7, 3, 4, 10, 4, 8, 3])
CYCLES = graph([7, 10, 3, 3, 4, 3], ["sa", "ab", "ba", "bc", "bt", "ct"])


def text_of(drawing):
    return ["".join(x.itertext()) for x in ET.fromstring(drawing.svg()).iter("{http://www.w3.org/2000/svg}text")]


# ---------------------------------------------------------------------- widths


def test_tubes_fill_the_edges_of_a_flow():
    T = TubeMap(FLOW, "flow", paths("sacdt", "sabcdt", "sbct"), [4, 2, 7])
    for e in T.edges:
        assert T.pipe[e] == pytest.approx(T.unit * FLOW.edges[e]["flow"])
        assert T.stacked[e] == pytest.approx(T.pipe[e])
        sides = sorted(T.sides[tube] for tube in T.tubes[e])
        assert sides[0][0] == pytest.approx(-T.height_of[e] / 2) and sides[-1][1] == pytest.approx(T.height_of[e] / 2)
        assert all(a[1] == pytest.approx(b[0]) for a, b in zip(sides, sides[1:]))
    assert T.width_of[0, 0] == pytest.approx(2 * T.width_of[1, 0])
    assert T.layout.crossings[0] == 0
    assert T._weight_label(("s", "a")) == ("6", "")


def test_errors_of_edges():
    T = TubeMap(WITH_ERRORS, "flow", paths("sact", "sabcdt", "sbct"), [1, 3, 7])
    labels = {"".join(e): T._weight_label(e) for e in T.edges}
    assert labels == {"sa": ("3", "+1"), "sb": ("7", ""), "ab": ("3", ""), "ac": ("4", "−3"), "bc": ("10", ""), "cd": ("4", "−1"), "ct": ("8", ""), "dt": ("3", "")}
    assert T.stacked["s", "a"] - T.pipe["s", "a"] == pytest.approx(T.unit)
    assert T.pipe["a", "c"] - T.stacked["a", "c"] == pytest.approx(3 * T.unit)
    assert "−3" in text_of(T)
    assert "−3" not in text_of(TubeMap(WITH_ERRORS, "flow", paths("sact", "sabcdt", "sbct"), [1, 3, 7], show_errors=False))


def test_slacks_share_the_error():
    T = TubeMap(WITH_ERRORS, "flow", paths("sacdt", "sabct", "sbct"), [3, 2, 7], slacks=[1, 1, 0])
    assert all(T.stacked[e] == pytest.approx(T.pipe[e]) for e in T.edges)  # the slacks explain all errors
    assert (T.width_of[0, 0], T.width_of[1, 0]) == pytest.approx((2 * T.unit, T.unit))  # the edge (s,a) has weight 3 instead of 5
    assert T.width_of[0, 1] == pytest.approx(4 * T.unit)
    assert "3 ± 1" in text_of(T) and "7" in text_of(T)


@pytest.mark.parametrize("scale, ratio", [("linear", 1000), ("sqrt", math.sqrt(1000)), ("log", math.log2(1001)), ("equal", 1)])
def test_scales(scale, ratio):
    G = graph([2002, 2000, 2], ["ab", "bc", "bd"])
    T = TubeMap(G, "flow", paths("abc", "abd"), [2000, 2], scale=scale, height=5000)
    assert T.width_of[0, 0] / T.width_of[1, 0] == pytest.approx(ratio)
    assert all(T.stacked[e] == pytest.approx(T.pipe[e]) for e in T.pipe)  # also in the other scales, there are no errors
    assert any("scale" in text for text in text_of(T)) == (scale in ("sqrt", "log"))


def test_thin_tubes_remain_visible():
    T = TubeMap(graph([100001], ["ab"]), "flow", paths("ab", "ab"), [100000, 1])
    assert T.width_of[1, 0] == T.SMALLEST


def test_weights_on_nodes():
    G = nx.DiGraph([tuple(e) for e in ("sa", "sb", "ac", "bc", "ct")])
    for v, w in dict(s=8, a=5, b=3, c=12, t=8).items():
        G.nodes[v]["flow"] = w
    T = TubeMap(G, "flow", paths("sact", "sbct"), [5, 3], flow_attr_origin="node", discordance_tolerance=0.1)
    assert [v for v in G if T._discordant(v)] == ["c"]
    assert T.pipe["c"] == pytest.approx(12 * T.unit) and T.stacked["c"] == pytest.approx(8 * T.unit)
    assert {"s", "8", "c", "12"} <= set(text_of(T))
    T = TubeMap(G, "flow", paths("sact", "sbct"), [5.4, 3.5], flow_attr_origin="node", discordance_tolerance=0.1)
    assert [v for v in G if T._discordant(v)] == ["s", "b", "c", "t"]  # s, b, t: more than 10% above
    T = TubeMap(G, "flow", paths("sact", "sbct"), [5, 3], flow_attr_origin="node")
    assert T._weight_label("c") == ("12", "−4")


def test_intervals():
    G = nx.DiGraph()
    G.add_edge("a", "b", lb=2, ub=4)
    G.add_edge("b", "c", lb=2, ub=math.inf)
    G.add_edge("b", "d")
    T = TubeMap(G, paths=paths("abc"), weights=[3], lowerbound_attr="lb", upperbound_attr="ub")
    assert {"2–4", "≥ 2"} <= set(text_of(T))
    assert T.pipe["a", "b"] == pytest.approx(4 * T.unit) and T.pipe["b", "c"] == pytest.approx(3 * T.unit)
    G.edges["a", "b"]["lb"] = 4
    T = TubeMap(G, lowerbound_attr="lb", upperbound_attr="ub")
    assert "4" in text_of(T) and "4–4" not in text_of(T)


# ---------------------------------------------------------------------- the layout


def random_case(seed):
    r = random.Random(seed)
    n, cyclic = r.choice([2, 4, 8, 15, 30]), r.random() < 0.5
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for _ in range(r.randint(1, 3 * n)):
        u, v = r.randrange(n), r.randrange(n)
        if cyclic or u != v:
            G.add_edge(*((u, v) if cyclic else (min(u, v), max(u, v))))
    walks = []
    for _ in range(r.choice([0, 1, 3, 8])):
        walk = [r.randrange(n)]
        while len(walk) < 25 and G.out_degree(walk[-1]):
            walk.append(r.choice(list(G.successors(walk[-1]))))
        walks.append(walk)
    weights = [r.choice([1, 5, 30, 2.5]) for _ in walks]
    origin = r.choice(["edge", "node"])
    for data in (data for *_, data in (G.edges(data=True) if origin == "edge" else G.nodes(data=True))):
        data["flow"] = r.randint(0, 40)
    options = dict(scale=r.choice(["linear", "log"]), vertical_names=r.choice([True, False]), width=r.choice([None, 900]), font_size=r.choice([8, 14]))
    return TubeMap(G, "flow", walks, weights, flow_attr_origin=origin, **options)


@pytest.mark.parametrize("seed", range(60))
def test_geometry(seed):
    T = random_case(seed)
    L = T.layout
    for column in L.order:  # the nodes and edges of a column do not overlap
        assert all(L.bottom[i] < L.top[j] + 1e-6 for i, j in zip(column, column[1:]))
    for e, curve in T.curve.items():  # every edge ends at its last node, without folds
        x, y, angle = curve.end()
        assert x == pytest.approx(T.left[L.column[L.item[e[1]]]], abs=1e-3)
        assert y == pytest.approx(L.port[e, "in"] + T.height_of[e] / 2, abs=1e-3)
        assert math.remainder(angle, 2 * math.pi) == pytest.approx(0, abs=1e-6)
        for side in (-1, 1):
            assert all(size >= -1e-6 for _, size in curve.offset(side * T.height_of[e] / 2).parts)
    for v in L.nodes if not T.on_nodes else ():  # the edges on one side of a node do not overlap, and are not higher or lower than the node
        for side, edges in (("out", L.out[v]), ("in", L.inn[v])):
            places = sorted((L.port[e, side], L.port[e, side] + T.height_of[e]) for e in edges)
            assert all(a[1] <= b[0] + 1e-6 for a, b in zip(places, places[1:]))
            assert not places or L.top[L.item[v]] - 1e-6 <= places[0][0] and places[-1][1] <= L.bottom[L.item[v]] + 1e-6
    for v in L.nodes if T.on_nodes else ():  # the boxes have fixed heights, the edges with tubes do not overlap, and those without tubes end at the visible box
        top, bottom, higher = L.top[L.item[v]], L.bottom[L.item[v]], [T.box_height[v]]
        for side, edges in (("out", L.out[v]), ("in", L.inn[v])):
            places = sorted((L.port[e, side], L.port[e, side] + T.height_of[e]) for e in edges if T.tubes.get(e))
            assert all(a[1] <= b[0] + 1e-6 for a, b in zip(places, places[1:]))
            assert not places or top - 1e-6 <= places[0][0] and places[-1][1] <= bottom + 1e-6
            assert all(top - 1 <= L.port[e, side] + T.height_of[e] / 2 <= top + T.box_height[v] + 1 for e in edges if not T.tubes.get(e))
            higher.append(sum(b - a for a, b in places))
        assert bottom - top == pytest.approx(max(higher), abs=1e-3)
    for i in range(len(T.paths)):  # every tube is connected
        for side in T._tube_curves(i):
            for before, after in zip(side, side[1:]):
                assert before.end()[:2] == pytest.approx((after.x, after.y), abs=1e-3)
    assert T.svg().count('class="tube"') == sum(len(path) > 1 or T.on_nodes for path in T.paths)


def test_steep_edges_do_not_hide_each_other():
    G = graph([100, 100, 20, 20], [("a", "x"), ("b", "y"), ("a", "y"), ("b", "x")])
    T = TubeMap(G, "flow")
    places = []
    for e in (("a", "y"), ("b", "x")):  # one goes up, and the other one goes down
        vertical = {round(x, 3) for x, y, angle in T.curve[e].sample(1) if abs(math.cos(angle)) < 1e-6}
        assert vertical
        places.append((min(vertical) - T.height_of[e] / 2, max(vertical) + T.height_of[e] / 2))
    places.sort()
    assert places[0][1] < places[1][0]


def test_straight_edges_of_large_layouts(monkeypatch):
    # Groups of 5 long edges from a and b to aa and bb, such that two groups have to cross. In large layouts, an edge can have the same height in consecutive columns, but
    # if this were required for both groups where they cross, there would be no solution.
    G = nx.DiGraph()
    for u in "ab":
        nx.add_path(G, [u, *((u, i) for i in range(8)), u + u])
        for v in "ab":
            for i in range(5):
                nx.add_path(G, [u, (u, v, i), v + v])
                G.add_edge(("a", 7), (u, v, i))
    monkeypatch.setattr(TubeLayout._find_straight_links, "__defaults__", (1,))  # as if this layout was large
    T = TubeMap(G)
    straight = T.layout._find_straight_links()
    assert len(straight) > 50
    assert all(T.layout.top[i] == T.layout.top[j] for i, j in straight.items())


def test_cycles_and_self_loops():
    T = TubeMap(CYCLES, "flow", paths("sababct", "sabt"), [3, 4])
    assert T.layout.back == {("b", "a")}
    G = CYCLES.copy()
    G.add_edge("c", "c", flow=3)
    T = TubeMap(G, "flow", paths("sababcct", "sabt"), [3, 4])
    assert T.layout.back == {("b", "a"), ("c", "c")}


def test_order_with_few_crossings():
    # two long edges that would cross all others, if they were not above or below them
    G = nx.DiGraph([(i, i + 1) for i in range(10)] + [(0, 10), (1, 9)])
    assert TubeMap(G).layout.crossings[0] == 0
    # of two crossings, the one of thinner tubes is better
    T = TubeMap(WITH_ERRORS, "flow", paths("sact", "sabcdt", "sbct"), [1, 3, 7])
    assert T.layout.crossings == (1, pytest.approx(3 * T.unit ** 2, rel=0.01))


def planar_graph(seed, rows=5, columns=12):
    """Parallel paths, with edges between neighbours that do not cross, and everything in random order"""
    r = random.Random(seed)
    edges = []
    for c in range(columns - 1):
        for a in range(rows):
            edges.append(((a, c), (a, c + 1)))
            if a + 1 < rows and r.random() < 0.35:
                edges.append(((a, c), (a + 1, c + 1)) if r.random() < 0.5 else ((a + 1, c), (a, c + 1)))
    nodes = [(a, c) for a in range(rows) for c in range(columns)]
    r.shuffle(nodes)
    r.shuffle(edges)
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    return G


def test_planar_graphs():
    # this needs all starting orders, and the exchanges (also of ties)
    crossings = [TubeMap(planar_graph(seed)).layout.crossings[0] for seed in range(12)]
    assert sum(c == 0 for c in crossings) >= 11 and max(crossings) <= 7


def test_orientation():
    def above(T, u, v):
        return T.layout.top[T.layout.item[u]] < T.layout.top[T.layout.item[v]]

    solution = dict(paths=paths("sacdt", "sabcdt", "sbct"), weights=[4, 2, 7])
    for weights in ([6, 7, 2, 4, 9, 6, 7, 6], [7, 7, 2, 4, 9, 7, 7, 6]):  # the same with and without paths, and for other weights
        assert all(above(TubeMap(graph(weights), "flow", **x), "a", "b") for x in ({}, solution))
    backwards = graph([6, 7, 6, 9, 4, 2, 7, 6], EDGES[::-1])  # the first edge is on top
    assert all(above(TubeMap(backwards, "flow", **x), "b", "a") for x in ({}, solution))
    edges = list(CYCLES.edges())
    for seed in range(20):  # loops are below
        random.Random(seed).shuffle(edges)
        G = nx.DiGraph()
        G.add_weighted_edges_from([(u, v, CYCLES.edges[u, v]["flow"]) for u, v in edges], "flow")
        for x in ({}, dict(paths=paths("sababct", "sabt"), weights=[3, 4])):
            T = TubeMap(G, "flow", **x)
            assert T.curve["b", "a"].at(0.5)[1] > T.curve["a", "b"].at(0.5)[1]


def test_width_and_height():
    T = TubeMap(FLOW, "flow", paths("sacdt", "sabcdt", "sbct"), [4, 2, 7], width=700, height=130)
    assert T.drawing_width == pytest.approx(700)
    assert 13 * T.unit == pytest.approx(130)
    assert TubeMap(FLOW, "flow", width=10).drawing_width > 100  # a smaller width than necessary has no effect


def test_large_graph_with_long_names():
    G = nx.DiGraph()
    names = [f"chr1:{1000 * i}-{1000 * i + 500}" for i in range(150)]
    for i, v in enumerate(names):
        for j in (i + 1, i + 2, i + 7):
            if j < len(names):
                G.add_edge(v, names[j], flow=10)
    T = TubeMap(G, "flow", [names, names[::2]], [5, 2])
    assert T.vertical and not T.show_edge_weights
    assert 'rotate(-90)' in T.svg()


# ---------------------------------------------------------------------- constraints


@pytest.mark.parametrize("arguments, outlines", [
    (dict(subpath_constraints=[[("a", "c"), ("c", "d")]]), 1),
    (dict(subpath_constraints=[["a", "c", "d"]]), 1),
    (dict(subset_constraints=[[("s", "a"), ("c", "d")]]), 2),  # two separate parts of the same path
    (dict(subpath_constraints=[[("a", "x")]]), 0),
])
def test_constraints(arguments, outlines):
    T = TubeMap(FLOW, "flow", paths("sacdt", "sabcdt", "sbct"), [4, 2, 7], **arguments)
    assert T.svg().count("<title>constraint 1</title>") == outlines
    assert T._constraint_runs(T.constraints[0])[0] == 0 or outlines == 0


def test_constraints_without_paths():
    assert TubeMap(FLOW, "flow", subpath_constraints=[[("a", "c"), ("c", "d")]]).svg().count("<title>constraint 1</title>") == 2


# ---------------------------------------------------------------------- files


@pytest.mark.parametrize("options", [{}, dict(theme="dark", scale="log", show_legend=True, show_path_weights=True, color_nodes=True, show_graph_title=True)])
def test_files(tmp_path, options):
    G = nx.DiGraph(id='a <graph> & "more"')
    G.add_edge("<x>", "a&b", flow=3)
    G.add_edge("a&b", "é(1)\\", flow=3)
    kwargs = dict(flow_attr="flow", paths=[["<x>", "a&b", "é(1)\\"]], weights=[2], additional_starts=["<x>"], draw_options={"style": "tubes", **options})
    for kind in ("svg", "pdf", "html"):
        fp.utils.draw(G, str(tmp_path / f"x.{kind}"), **kwargs)
    root = ET.parse(tmp_path / "x.svg").getroot()
    assert {"<x>", "a&b"} <= {"".join(x.itertext()) for x in root.iter("{http://www.w3.org/2000/svg}text")}
    html = (tmp_path / "x.html").read_text(encoding="utf-8")
    assert "a &lt;graph&gt; &amp;" in html and "[[" not in html and html.count("<svg") == 1

    pdf = (tmp_path / "x.pdf").read_bytes()
    table = pdf[int(re.search(rb"startxref\n(\d+)", pdf)[1]):]
    places = [int(x) for x in re.findall(rb"(\d{10}) 00000 n", table)]
    assert len(places) == 7 and all(pdf[place:].startswith(b"%d 0 obj" % i) for i, place in enumerate(places, 1))
    stream = zlib.decompress(re.search(rb"stream\n(.*)\nendstream", pdf, re.S)[1])
    assert b"\xe9\\(1\\)\\\\" in stream  # the special characters are escaped

    drawing = fp.utils.draw(G, None, **kwargs)
    assert drawing._repr_svg_() == drawing.svg() == (tmp_path / "x.svg").read_text(encoding="utf-8")


@pytest.mark.parametrize("filename, files", [("x", {"x.html", "x.pdf"}), ("x.html", {"x.html", "x.pdf"}), ("x.svg", {"x.html", "x.svg"}), ("x.png", {"x.html", "x.pdf"})])
def test_earlier_style(tmp_path, filename, files):
    """The style "sankey" still draws, and saves a page and a picture as before"""
    fp.utils.draw(FLOW, str(tmp_path / filename), flow_attr="flow", paths=paths("sbct"), weights=[7], draw_options={"style": "sankey", "sankey_arrowlen": 15})
    assert {x.name for x in tmp_path.iterdir()} == files


def test_characters(tmp_path, monkeypatch):
    """SVG and HTML files show all characters. The fonts of a PDF file do not have all of them: there is a warning"""
    messages = []
    monkeypatch.setattr(fp.utils.logger, "warning", messages.append)
    for name, missing in (("gene β-基", "β 基"), ("é−1 → “x”", None)):
        G = nx.DiGraph([("s", name)])
        for kind in ("svg", "html"):
            fp.utils.draw(G, str(tmp_path / f"x.{kind}"), draw_options={"style": "tubes"})
            assert name in (tmp_path / f"x.{kind}").read_text(encoding="utf-8")
        assert not messages
        fp.utils.draw(G, str(tmp_path / "x.pdf"), draw_options={"style": "tubes"})
        assert len(messages) == (missing is not None) and all(f": {missing}. " in message for message in messages)
        messages.clear()


def test_transparent():
    solid, clear = (TubeMap(FLOW, "flow", paths("sbct"), [7], transparent=x) for x in (False, True))
    assert solid.svg().count("<rect") == 1 and clear.svg().count("<rect") == 0
    pages = [zlib.decompress(re.search(rb"stream\n(.*)\nendstream", x.pdf(), re.S)[1]).split(b"\n") for x in (solid, clear)]
    assert pages[0][0] == pages[1][0] and pages[0][3:] == pages[1][1:] and pages[0][2].endswith(b" re f")


def test_without_file_name():
    assert isinstance(fp.utils.draw(FLOW, flow_attr="flow", draw_options={"style": "tubes"}), TubeMap)
    with pytest.raises(ValueError, match="filename"):
        fp.utils.draw(FLOW, flow_attr="flow")


def test_legend():
    def legend(G=WITH_ERRORS, weights=[3, 2, 7], **arguments):
        return [text for _, _, text in TubeMap(G, **dict(dict(flow_attr="flow", paths=paths("sacdt", "sabct", "sbct"), weights=weights, show_legend=True), **arguments))._legend()]

    assert legend(paths=[], weights=[]) == ["weight of the edge"]
    assert legend() == ["part without paths", "paths above the weight"]  # the errors of (a,c) and (s,a)
    assert legend(slacks=[1, 1, 0]) == ["slack of the path"]
    assert legend(show_errors=False) == ["weight of the edge"]
    assert legend(FLOW, paths=paths("sacdt", "sabcdt", "sbct"), weights=[4, 2, 7]) == []  # nothing to explain
    assert legend(additional_edges=[("a", "t")], subpath_constraints=[["s", "a"]], show_errors=False, show_legend=True)[1:] == ["constraint", "additional edge"]
    assert legend(weights=[1, 30, 1000], scale="log", show_legend=None) == ["1", "10", "100", "1000 (logarithmic scale)"]
    assert legend(weights=[1, 30, 1000], show_legend=None) == []


def test_same_file_for_every_hash_seed():
    code = """if True:
        import networkx as nx, hashlib
        from flowpaths.utils.tubemap import TubeMap
        G = nx.DiGraph([("s", "a"), ("a", "b"), ("b", "a"), ("b", "c"), ("c", "a"), ("c", "t"), ("b", "t")])
        for x in G.edges: G.edges[x].update(lb=1, ub=4)
        print(hashlib.sha256(TubeMap(G, paths=[list("sabcabt")], weights=[2], lowerbound_attr="lb", upperbound_attr="ub", show_legend=True).svg().encode()).hexdigest())"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(fp.__file__)))
    outputs = {subprocess.run([sys.executable, "-c", code], env=dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=root), capture_output=True, text=True, check=True).stdout for seed in "123"}
    assert len(outputs) == 1


@pytest.mark.parametrize("arguments, message", [
    (dict(paths=paths("sxt")), "node x"),
    (dict(paths=paths("sbct"), weights=[1, 2]), "as many weights"),
    (dict(paths=paths("sbct"), weights=[1], slacks=[1, 2]), "as many weights"),
    (dict(paths=paths("sbct"), weights=[math.nan]), "finite"),
    (dict(paths=paths("sbct"), weights=[-1]), "not negative"),
    (dict(scale="ln"), "scale"),
    (dict(theme="pink"), "theme"),
    (dict(colour="red"), "unknown options"),
])
def test_invalid_input(arguments, message):
    with pytest.raises(ValueError, match=message):
        TubeMap(FLOW, "flow", **arguments)


def test_empty_input(tmp_path):
    for G in (nx.DiGraph(), nx.empty_graph(3, create_using=nx.DiGraph)):
        for kind in ("svg", "pdf", "html"):
            TubeMap(G).save(tmp_path / f"x.{kind}")
    T = TubeMap(FLOW, "flow", [[], ["s"], ["s", "a"]], [1, 2, 3])
    assert T.svg().count('class="tube"') == 1
    for kind in ("png", "jpg"):
        with pytest.raises(ValueError, match="extension must be .svg, .pdf or .html"):
            TubeMap(FLOW).save(tmp_path / f"x.{kind}")


# ---------------------------------------------------------------------- the solutions of the models


def with_nodes(G):
    """The same graph with the weights on the nodes"""
    H = nx.DiGraph(G.edges())
    for v in G:
        H.nodes[v]["flow"] = max(sum(f for *_, f in G.in_edges(v, data="flow")), sum(f for *_, f in G.out_edges(v, data="flow")))
    return H


def with_intervals(G):
    H = nx.DiGraph()
    for u, v, f in G.edges(data="flow"):
        H.add_edge(u, v, lb=max(f - 2, 0), ub=f + 2)
    return H


CONSTRAINT = [[("a", "c"), ("c", "t")]]
SUBSET = [[("b", "a"), ("b", "t")]]
MODELS = {
    "MinFlowDecomp": (lambda: fp.MinFlowDecomp(FLOW, "flow"), FLOW, {}),
    "MinFlowDecomp with constraints": (lambda: fp.MinFlowDecomp(FLOW, "flow", subpath_constraints=CONSTRAINT), FLOW, dict(subpath_constraints=CONSTRAINT)),
    "MinFlowDecomp on nodes": (lambda: fp.MinFlowDecomp(with_nodes(FLOW), "flow", flow_attr_origin="node"), with_nodes(FLOW), dict(flow_attr_origin="node")),
    "MinFlowDecompCycles": (lambda: fp.MinFlowDecompCycles(CYCLES, "flow"), CYCLES, {}),
    "MinFlowDecompCycles with constraints": (lambda: fp.MinFlowDecompCycles(CYCLES, "flow", subset_constraints=SUBSET), CYCLES, dict(subset_constraints=SUBSET)),
    "kLeastAbsErrors": (lambda: fp.kLeastAbsErrors(WITH_ERRORS, "flow", k=3), WITH_ERRORS, {}),
    "kLeastAbsErrors on nodes": (lambda: fp.kLeastAbsErrors(with_nodes(WITH_ERRORS), "flow", k=3, flow_attr_origin="node"), with_nodes(WITH_ERRORS), dict(flow_attr_origin="node")),
    "kLeastAbsErrorsCycles": (lambda: fp.kLeastAbsErrorsCycles(CYCLES, "flow", k=1), CYCLES, {}),
    "kLeastSquares": (lambda: fp.kLeastSquares(WITH_ERRORS, "flow", k=3, weight_type=int), WITH_ERRORS, {}),
    "kLeastSquaresCycles": (lambda: fp.kLeastSquaresCycles(CYCLES, "flow", k=2, weight_type=int), CYCLES, {}),
    "kMinPathError": (lambda: fp.kMinPathError(WITH_ERRORS, "flow", k=3, weight_type=int), WITH_ERRORS, {}),
    "kMinPathErrorCycles": (lambda: fp.kMinPathErrorCycles(CYCLES, "flow", k=2, weight_type=int), CYCLES, {}),
    "MinInexactFlowDecomp": (lambda: fp.MinInexactFlowDecomp(with_intervals(WITH_ERRORS), "lb", "ub"), with_intervals(WITH_ERRORS), dict(lowerbound_attr="lb", upperbound_attr="ub")),
    "kMinDiscordantNodes": (lambda: fp.kMinDiscordantNodes(with_nodes(WITH_ERRORS), "flow", k=3, discordance_tolerance=0.1), with_nodes(WITH_ERRORS),
                            dict(flow_attr_origin="node", discordance_tolerance=0.1)),
    "MinPathCover": (lambda: fp.MinPathCover(FLOW), FLOW, {}),
    "MinPathCoverCycles": (lambda: fp.MinPathCoverCycles(CYCLES), CYCLES, {}),
}


@pytest.mark.parametrize("name", MODELS)
def test_solutions_of_models(name, tmp_path):
    make, G, arguments = MODELS[name]
    model = make()
    model.solve()
    solution = model.get_solution()
    found = solution["paths"] if "paths" in solution else solution["walks"]
    drawing = fp.utils.draw(G, str(tmp_path / "x.svg"), flow_attr="flow", paths=found, weights=solution.get("weights", []), slacks=solution.get("slacks"),
                            draw_options={"style": "tubes", "show_legend": True}, **arguments)
    ET.parse(tmp_path / "x.svg")
    assert drawing.svg().count('class="tube"') == len(found)
    if name.startswith("MinFlowDecomp") or "slacks" in solution:
        assert all(drawing.stacked[x] == pytest.approx(drawing.pipe[x], abs=0.5) for x in drawing.pipe)
    if name.startswith(("kLeastAbsErrors", "kLeastSquares")):
        errors = {x: abs(drawing.explained[x] - drawing.f[x]) for x in drawing.f}
        objective = sum(error ** (2 if "Squares" in name else 1) for error in errors.values())
        assert objective == pytest.approx(model.get_objective_value(), abs=1e-3)

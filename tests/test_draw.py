"""The constraints in `flowpaths.utils.draw`: sequences of nodes (filled nodes) or of edges (dashed edges). `dot` is not run."""
import networkx as nx
import pytest

import flowpaths as fp

graphviz = pytest.importorskip("graphviz")


@pytest.fixture
def drawing(monkeypatch):
    """Draws a small graph with the given arguments, and returns the lines of its Graphviz source."""
    sources = []
    monkeypatch.setattr(graphviz.Digraph, "render", lambda self, *args, **kwargs: sources.append(self.source))
    G = nx.DiGraph(id="test_graph")
    G.add_weighted_edges_from([("s", "a", 5), ("s", "b", 3), ("a", "c", 5), ("b", "c", 3), ("c", "t", 8)], weight="flow")

    def draw(**kwargs):
        fp.utils.draw(G, "unused.pdf", flow_attr="flow", **kwargs)
        return [line.strip() for line in sources.pop().splitlines()]
    return draw


def _filled(lines):
    return {line.split()[0]: line.split("fillcolor=")[1].split()[0] for line in lines if "fillcolor=" in line}


def _dashed(lines):
    return [line.split(" [")[0] for line in lines if "style=dashed" in line]


def test_constraints_as_nodes(drawing):
    lines = drawing(subpath_constraints=[["s", "a"], ["b", "c"]])
    colors = _filled(lines)
    assert set(colors) == {"s", "a", "b", "c"}
    assert colors["s"] == colors["a"] != colors["b"] == colors["c"]
    assert _dashed(lines) == []


def test_constraints_as_edges(drawing):
    lines = drawing(subpath_constraints=[[("s", "a"), ("a", "c")], [("b", "c")]])
    assert _dashed(lines) == ["s -> a", "a -> c", "b -> c"]
    assert _filled(lines) == {}


def test_constraints_with_paths(drawing):
    paths = [["s", "a", "c", "t"], ["s", "b", "c", "t"]]
    lines = drawing(paths=paths, weights=[5, 3], subpath_constraints=[["a", "c"]])
    assert set(_filled(lines)) == {"a", "c"}
    # every edge of the graph, and then every edge of the paths
    assert sum(" -> " in line for line in lines) == 5 + 6
    with pytest.raises(ValueError):
        drawing(paths=paths, weights=[5])

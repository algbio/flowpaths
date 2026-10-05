import time

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import solverwrapper as sw


def test_wrapper_raises_after_the_build_deadline():
    wrapper = sw.SolverWrapper(build_time_limit=0.0)
    time.sleep(0.01)
    with pytest.raises(sw.ModelBuildTimeLimitError):
        wrapper.add_variables(indexes=[0, 1], name_prefix="x", lb=0, ub=1, var_type="integer")


def test_wrapper_without_build_time_limit_never_raises():
    wrapper = sw.SolverWrapper(time_limit=0.001)
    time.sleep(0.01)
    wrapper.add_variables(indexes=[0, 1], name_prefix="x", lb=0, ub=1, var_type="integer")


def _layered_graph(layers=30, width=6):
    # A flow with many distinct values, so the loop over k builds sizeable models
    G = nx.DiGraph()
    for layer in range(layers):
        for a in range(width):
            for b in range(width):
                if (a + b + layer) % 3 != 0:
                    G.add_edge((layer, a), (layer + 1, b), flow=0)
    for u, v in list(G.edges()):
        G.edges[u, v]["flow"] = 0
    # route unit-ish flows on random-looking paths to keep conservation
    import random
    rng = random.Random(1)
    for p in range(40):
        node = (0, rng.randrange(width))
        w = rng.randint(1, 50)
        for layer in range(layers):
            succ = list(G.successors(node))
            nxt = succ[rng.randrange(len(succ))]
            G.edges[node, nxt]["flow"] += w
            node = nxt
    G.remove_edges_from([(u, v) for u, v, d in G.edges(data=True) if d["flow"] == 0])
    G.remove_nodes_from([v for v in list(G.nodes()) if G.degree(v) == 0])
    return nx.relabel_nodes(G, {v: f"{v[0]}_{v[1]}" for v in G.nodes()})


@pytest.mark.parametrize("model_class", [fp.MinFlowDecomp, fp.MinFlowDecompCycles])
def test_loop_stops_when_a_model_cannot_be_built_in_time(model_class, monkeypatch):
    # The loop over k gives its sub-models a build-time limit equal to the remaining time; a model that cannot be
    # built in time ends the search as a time-out (bug E48: ChicagoSketch, k = 433, ran for > 30 min with a 60 s
    # limit). Simulated here by a deadline that is always exceeded.
    G = _layered_graph()

    def always_late(self, every=1):
        if self._build_deadline is not None:
            raise sw.ModelBuildTimeLimitError("simulated")

    monkeypatch.setattr(sw.SolverWrapper, "_check_build_deadline", always_late)
    model = model_class(G, flow_attr="flow", weight_type=int,
                        optimization_options={"optimize_with_greedy": False, "optimize_with_mfdw": False},
                        solver_options={"time_limit": 30})
    assert model.solve() is False
    assert not model.is_solved()
    assert "build_time_limit_reached_k" in model.solve_statistics


def test_loop_without_time_limit_sets_no_build_deadline():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 5), ("s", "b", 3), ("a", "t", 5), ("b", "t", 3)]:
        G.add_edge(u, v, flow=f)
    model = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=int)
    model.solve()
    assert model.is_solved()

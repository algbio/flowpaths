"""E57: kMinPathError(Cycles).get_lowerbound_k() (used e.g. by NumPathsOptimization) computes the constrained width with
MinPathCover(Cycles); when this stopped at the time limit, stDAG.get_width raised `ValueError: Could not compute
constrained width with MinPathCover`. A lower bound suffices there, so it now falls back to the larger of the width
without the constraints and the last k tried by MinPathCover (every smaller k was proven infeasible)."""
import networkx as nx
import pytest

import flowpaths as fp
from flowpaths import minpathcover as mpc_dag
from flowpaths import minpathcovercycles as mpc_cyc
from flowpaths import stdag, stdigraph


def _dag():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 3), ("s", "b", 2), ("a", "c", 3), ("b", "c", 2), ("c", "t", 5)]:
        G.add_edge(u, v, flow=f)
    return G


def _cyclic():
    G = _dag()
    G.add_edge("c", "a", flow=1)
    G.add_edge("a", "x", flow=1)
    G.add_edge("x", "c", flow=1)
    return G


def _fake_timeout(monkeypatch, cls, proven_k):
    def fake_solve(self):
        self._proven_lowerbound_k = proven_k
        return False
    monkeypatch.setattr(cls, "solve", fake_solve)


def test_dag_get_width_on_failure(monkeypatch):
    st = stdag.stDAG(_dag())
    unconstrained = st.get_width()
    _fake_timeout(monkeypatch, mpc_dag.MinPathCover, unconstrained + 3)
    constraints = [[("s", "a"), ("a", "c")]]
    with pytest.raises(ValueError):
        st.get_width(subpath_constraints=constraints)
    assert st.get_width(subpath_constraints=constraints, on_failure="lower_bound") == unconstrained + 3
    # The width without the constraints, if MinPathCover proved less
    _fake_timeout(monkeypatch, mpc_dag.MinPathCover, None)
    assert st.get_width(subpath_constraints=constraints, on_failure="lower_bound") == unconstrained


def test_cyclic_get_width_on_failure(monkeypatch):
    st = stdigraph.stDiGraph(_cyclic())
    unconstrained = st.get_width()
    _fake_timeout(monkeypatch, mpc_cyc.MinPathCoverCycles, unconstrained + 2)
    constraints = [[("s", "a"), ("a", "c")]]
    with pytest.raises(ValueError):
        st.get_width(subset_constraints=constraints)
    assert st.get_width(subset_constraints=constraints, on_failure="lower_bound") == unconstrained + 2


def test_kminpatherror_lowerbound_with_timeout(monkeypatch):
    G = _dag()
    constraints = [[("s", "a"), ("a", "c")]]
    _fake_timeout(monkeypatch, mpc_dag.MinPathCover, 4)
    model = fp.kMinPathError(G, flow_attr="flow", k=2, subpath_constraints=constraints)
    assert model.get_lowerbound_k() == 4


def test_kminpatherrorcycles_lowerbound_with_timeout(monkeypatch):
    G = _cyclic()
    constraints = [[("s", "a"), ("a", "c")]]
    _fake_timeout(monkeypatch, mpc_cyc.MinPathCoverCycles, 4)
    model = fp.kMinPathErrorCycles(G, flow_attr="flow", k=2, subset_constraints=constraints)
    assert model.get_lowerbound_k() == 4


@pytest.mark.parametrize("cls", [mpc_dag.MinPathCover, mpc_cyc.MinPathCoverCycles])
def test_min_path_cover_proven_lowerbound(cls):
    G = _cyclic() if cls is mpc_cyc.MinPathCoverCycles else _dag()
    model = cls(G, cover_type="edge", solver_options={"threads": 1})
    assert model.get_proven_lowerbound_k() is None
    assert model.solve()
    # Solved: the last k tried is the optimum
    assert model.get_proven_lowerbound_k() == len(model.get_solution()["paths" if cls is mpc_dag.MinPathCover else "walks"])

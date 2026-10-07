import logging

import networkx as nx
import pytest

import flowpaths as fp
import flowpaths.utils.automode as automode


def _graph(flows):
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=flows[0])
    G.add_edge("a", "t", flow=flows[1])
    G.add_edge("s", "b", flow=flows[2])
    G.add_edge("b", "t", flow=flows[3])
    return G


@pytest.fixture(autouse=True)
def _reset_warning():
    automode._integral_float_weights_warned = False
    yield
    automode._integral_float_weights_warned = False


def _warnings(caplog):
    return [r for r in caplog.records if r.levelno == logging.WARNING and "all flow values are integers" in r.message]


def test_warns_once_for_float_weights_with_integral_flows(caplog):
    caplog.set_level(logging.WARNING, logger="flowpaths.utils.logging")
    fp.MinFlowDecomp(_graph([3.0, 3.0, 2.0, 2.0]), flow_attr="flow", weight_type=float)
    assert len(_warnings(caplog)) == 1
    fp.kLeastAbsErrors(_graph([3.0, 3.0, 2.0, 2.0]), flow_attr="flow", k=2, weight_type=float)
    assert len(_warnings(caplog)) == 1  # once per process


def test_no_warning_for_int_weights_or_fractional_flows(caplog):
    caplog.set_level(logging.WARNING, logger="flowpaths.utils.logging")
    fp.MinFlowDecomp(_graph([3, 3, 2, 2]), flow_attr="flow", weight_type=int)
    fp.kLeastAbsErrors(_graph([3.5, 3.5, 2.0, 2.0]), flow_attr="flow", k=2, weight_type=float)
    assert _warnings(caplog) == []


def test_solution_unchanged_by_the_warning():
    G = _graph([3.0, 3.0, 2.0, 2.0])
    mfd = fp.MinFlowDecomp(G, flow_attr="flow", weight_type=float)
    mfd.solve()
    assert mfd.is_solved()
    assert len(mfd.get_solution()["paths"]) == 2
